//! Native lowering of the typed receivers' reductions (feature `jit`).
//!
//! A call `K:sum(buffer, offset, count)` or `K:countGt(buffer, offset, count, threshold)` on a
//! receiver the script annotated with its typed class (`dream_data_Kind_f32`) becomes a loop in
//! Luau's IR: the receiver
//! tag, the buffer tag, the whole non-negative bounds and the span's fit are checked up front;
//! anything unexpected jumps to the binder, which raises the bound method's own error, so
//! native and bound paths cannot disagree about what fails. The loop keeps its byte cursor,
//! end, accumulator, threshold and seen flag in the receiver's scratch words (Luau's IR has no
//! loop-carried values), reads each element with the same `BUFFER_READ*` command
//! `buffer.read<kind>` lowers to, and accumulates in double in element order: the number the
//! bound loop returns, bit for bit.
//!
//! Every member is one operation (`sum`, `min`, `max`, `count`, `any`, `all`) over the elements
//! that satisfy an optional comparison against the threshold. `min`/`max` keep the first
//! least/greatest by `<`/`>`, so a leading NaN stays and later NaNs never replace, as the bound
//! loop does. Comparisons branch on `JUMP_CMP_NUM` with the IEEE condition (equality is
//! `NotEqual` with its branches swapped, since Luau's number compare has no `Equal`), so every
//! NaN comparison is false except `Ne`. `any` and `all` leave the loop at the first deciding
//! element.
//!
//! A contiguous span (the common case, and the only one the JSL bridge emits) gets loops with
//! compile-time steps, unrolled eight elements per pass with one cursor round trip; a strided
//! span gets the simple loop whose step is the payload's stride. Past a measured length a span
//! leaves for the bound method instead, whose loops win once the span pays for the call.

use std::cell::Cell;
use std::ffi::c_int;

use super::layout::{SCRATCH, STRIDE};
use super::{Comparison, KINDS, Kind, Reduction, ReductionOp, Typed};
use crate::native_code::hooks::{NamecallSite, NativeCodeHooks, NativeContext};
use crate::native_code::ir::{IrBlockKind, IrBuilder, IrCmd, IrCondition, IrOp, bytecode_type};
use crate::raw::ffi::{LUA_TBOOLEAN, LUA_TBUFFER, LUA_TNIL, LUA_TNUMBER, LUA_TUSERDATA};

// Per thread: tests compare this before and after, and they run in parallel.
thread_local! {
    static LOWERED: Cell<usize> = const { Cell::new(0) };
}

/// How many call sites the hook has lowered on this thread (a diagnostic for tests).
#[doc(hidden)]
pub fn lowered_sites() -> usize {
    LOWERED.get()
}

/// The hook set; [`super::DataExtension`] registers it.
pub struct KindLowering;

/// The scratch words, by use, all doubles: the byte cursor and its end (whole numbers, since
/// Luau's integer compare wants a constant operand), the accumulator, the threshold, and
/// whether a filtered min/max has seen an element.
const S_CURSOR: i32 = 0;
const S_END: i32 = 1;
const S_ACC: i32 = 2;
const S_THRESHOLD: i32 = 3;
const S_SEEN: i32 = 4;

/// Elements per unrolled pass over a contiguous span.
const UNROLL: usize = 8;

/// `offsetof(Buffer, data)`; the length is the high half of the word at 0.
const BUFFER_LENGTH_WORD: i64 = 0;
/// `offsetof(Udata, data)`: what a `BUFFER_READ*` under the userdata tag adds.
const UDATA_DATA: i64 = crate::native_code::USERDATA_PAYLOAD_OFFSET;

/// A lowered member: a reduction, or a comparison into a selection.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Member {
    Reduce(Reduction),
    Select(Comparison),
}

fn member_of(name: &str) -> Option<Member> {
    if let Some(suffix) = name.strip_prefix("select") {
        return Comparison::ALL.into_iter().find(|comparison| comparison.suffix() == suffix).map(Member::Select);
    }
    reduction_of(name).map(Member::Reduce)
}

fn reduction_of(name: &str) -> Option<Reduction> {
    let (op, rest) = [
        ("sum", ReductionOp::Sum),
        ("min", ReductionOp::Min),
        ("max", ReductionOp::Max),
        ("count", ReductionOp::Count),
        ("any", ReductionOp::Any),
        ("all", ReductionOp::All),
    ]
    .into_iter()
    .find_map(|(prefix, op)| name.strip_prefix(prefix).map(|rest| (op, rest)))?;
    let filter = match rest {
        "" => None,
        suffix => Some(Comparison::ALL.into_iter().find(|comparison| comparison.suffix() == suffix)?),
    };
    match (op, filter) {
        (ReductionOp::Count | ReductionOp::Any | ReductionOp::All, None) => None,
        _ => Some(Reduction { op, filter }),
    }
}

/// The contiguous span length from which a lowered call hands over to the bound method, or `None`
/// to stay in this IR at any length. A bound call costs about 300 cycles more to reach, then runs
/// the vectorized loops in `super::kind_loops`, which these IR loops cannot be. The lengths are
/// measured crossovers across kinds (`cargo bench -- data_receivers`). A filtered integer `sum` is
/// the one member that stays at any length: its comparison table costs more than the IR's branch.
fn longest_inline_span(member: Member, kind: Kind) -> Option<i64> {
    match member {
        Member::Select(_) => Some(128),
        Member::Reduce(Reduction { op: ReductionOp::Sum, filter: None }) => Some(1024),
        Member::Reduce(Reduction { op: ReductionOp::Sum, filter: Some(_) }) => {
            matches!(kind, Kind::F32 | Kind::F64).then_some(512)
        }
        Member::Reduce(Reduction { op: ReductionOp::Min | ReductionOp::Max, filter: None }) => Some(128),
        Member::Reduce(Reduction { op: ReductionOp::Min | ReductionOp::Max, filter: Some(_) }) => Some(512),
        Member::Reduce(Reduction { op: ReductionOp::Count | ReductionOp::Any | ReductionOp::All, .. }) => Some(128),
    }
}

/// The same for a strided span, where the IR steps by a run-time stride through scratch and costs
/// about ten cycles an element. Bound loops pay for their call within about 64 elements, or more
/// where a filter keeps them scalar too.
fn longest_inline_strided_span(member: Member) -> i64 {
    match member {
        Member::Reduce(Reduction { op: ReductionOp::Sum | ReductionOp::Min | ReductionOp::Max, filter: Some(_) }) => {
            256
        }
        _ => 64,
    }
}

/// Arguments including the receiver.
fn params(member: Member) -> c_int {
    match member {
        Member::Reduce(reduction) => {
            if reduction.filter.is_some() {
                5
            } else {
                4
            }
        }
        Member::Select(_) => 6,
    }
}

/// The IR condition for a comparison and whether its branches are swapped: Luau's number
/// compare has no `Equal`, so equality is `NotEqual` with the targets exchanged, which keeps
/// the IEEE rule (NaN is never equal, always not equal).
fn condition(comparison: Comparison) -> (IrCondition, bool) {
    match comparison {
        Comparison::Eq => (IrCondition::NotEqual, true),
        Comparison::Ne => (IrCondition::NotEqual, false),
        Comparison::Lt => (IrCondition::Less, false),
        Comparison::Le => (IrCondition::LessEqual, false),
        Comparison::Gt => (IrCondition::Greater, false),
        Comparison::Ge => (IrCondition::GreaterEqual, false),
    }
}

/// The IR of one lowered site.
struct Emit<'b, 'a> {
    b: &'b mut IrBuilder<'a>,
    receiver: c_int,
    buffer: c_int,
    result: c_int,
    done: IrOp,
}

impl Emit<'_, '_> {
    fn receiver(&mut self) -> IrOp {
        let receiver = self.b.vm_reg(self.receiver);
        self.b.inst(IrCmd::LOAD_POINTER, &[receiver])
    }

    fn buffer(&mut self) -> IrOp {
        let buffer = self.b.vm_reg(self.buffer);
        self.b.inst(IrCmd::LOAD_POINTER, &[buffer])
    }

    fn get_num(&mut self, word: i32) -> IrOp {
        let receiver = self.receiver();
        let offset = self.b.const_int(SCRATCH + word * 8);
        let tag = self.b.const_tag(LUA_TUSERDATA as u8);
        self.b.inst(IrCmd::BUFFER_READF64, &[receiver, offset, tag])
    }

    fn set_num(&mut self, word: i32, value: IrOp) {
        let receiver = self.receiver();
        let offset = self.b.const_int(SCRATCH + word * 8);
        let tag = self.b.const_tag(LUA_TUSERDATA as u8);
        self.b.inst(IrCmd::BUFFER_WRITEF64, &[receiver, offset, value, tag]);
    }

    fn set_const(&mut self, word: i32, value: f64) {
        let value = self.b.const_double(value);
        self.set_num(word, value);
    }

    /// The register's number as a whole non-negative int64, else `otherwise`.
    fn whole(&mut self, register: c_int, otherwise: IrOp) -> (IrOp, IrOp) {
        let register = self.b.vm_reg(register);
        self.b.load_and_check_tag(register, LUA_TNUMBER as u8, otherwise);
        let number = self.b.inst(IrCmd::LOAD_DOUBLE, &[register]);
        let value = self.b.inst(IrCmd::NUM_TO_INT64, &[number]);
        let back = self.b.inst(IrCmd::INT64_TO_NUM, &[value]);
        let equal = self.b.cond(IrCondition::Equal);
        self.b.inst(IrCmd::CHECK_CMP_NUM, &[back, number, equal, otherwise]);
        let zero = self.b.const_int64(0);
        let at_least = self.b.cond(IrCondition::GreaterEqual);
        self.b.inst(IrCmd::CHECK_CMP_INT64, &[value, zero, at_least, otherwise]);
        (value, number)
    }

    /// A checked register's number as int64 (the checks ran in the preamble).
    fn int64_of(&mut self, register: c_int) -> IrOp {
        let register = self.b.vm_reg(register);
        let number = self.b.inst(IrCmd::LOAD_DOUBLE, &[register]);
        self.b.inst(IrCmd::NUM_TO_INT64, &[number])
    }

    /// The buffer's length: the high half of its first word.
    fn buffer_length(&mut self) -> IrOp {
        let buffer = self.buffer();
        let at = self.b.const_int64(BUFFER_LENGTH_WORD - UDATA_DATA);
        let base = self.b.inst(IrCmd::ADD_INT64, &[buffer, at]);
        let zero = self.b.const_int(0);
        let udata = self.b.const_tag(LUA_TUSERDATA as u8);
        let word = self.b.inst(IrCmd::BUFFER_READI64, &[base, zero, udata]);
        let thirty_two = self.b.const_int64(32);
        self.b.inst(IrCmd::BITRSHIFT_INT64, &[word, thirty_two])
    }

    /// The receiver's stride in bytes, a double in its payload.
    fn stride(&mut self) -> IrOp {
        let receiver = self.receiver();
        let at = self.b.const_int(STRIDE);
        let tag = self.b.const_tag(LUA_TUSERDATA as u8);
        self.b.inst(IrCmd::BUFFER_READF64, &[receiver, at, tag])
    }

    /// The byte step between elements: a compile-time constant for a contiguous span, else the
    /// receiver's stride.
    fn step(&mut self, step: Option<i64>) -> IrOp {
        match step {
            Some(size) => self.b.const_double(size as f64),
            None => self.stride(),
        }
    }

    /// The element at the byte cursor (a whole double) as a double.
    fn element(&mut self, kind: Kind, cursor: IrOp) -> IrOp {
        let cursor = self.b.inst(IrCmd::NUM_TO_INT, &[cursor]);
        self.element_at(kind, cursor)
    }

    /// The element at an int byte offset as a double.
    fn element_at(&mut self, kind: Kind, cursor: IrOp) -> IrOp {
        let buffer = self.buffer();
        let tag = self.b.const_tag(LUA_TBUFFER as u8);
        match kind {
            Kind::U8 => {
                let raw = self.b.inst(IrCmd::BUFFER_READU8, &[buffer, cursor, tag]);
                self.b.inst(IrCmd::INT_TO_NUM, &[raw])
            }
            Kind::I8 => {
                let raw = self.b.inst(IrCmd::BUFFER_READI8, &[buffer, cursor, tag]);
                self.b.inst(IrCmd::INT_TO_NUM, &[raw])
            }
            Kind::U16 => {
                let raw = self.b.inst(IrCmd::BUFFER_READU16, &[buffer, cursor, tag]);
                self.b.inst(IrCmd::INT_TO_NUM, &[raw])
            }
            Kind::I16 => {
                let raw = self.b.inst(IrCmd::BUFFER_READI16, &[buffer, cursor, tag]);
                self.b.inst(IrCmd::INT_TO_NUM, &[raw])
            }
            Kind::U32 => {
                let raw = self.b.inst(IrCmd::BUFFER_READI32, &[buffer, cursor, tag]);
                self.b.inst(IrCmd::UINT_TO_NUM, &[raw])
            }
            Kind::I32 => {
                let raw = self.b.inst(IrCmd::BUFFER_READI32, &[buffer, cursor, tag]);
                self.b.inst(IrCmd::INT_TO_NUM, &[raw])
            }
            Kind::F32 => {
                let raw = self.b.inst(IrCmd::BUFFER_READF32, &[buffer, cursor, tag]);
                self.b.inst(IrCmd::FLOAT_TO_NUM, &[raw])
            }
            Kind::F64 => self.b.inst(IrCmd::BUFFER_READF64, &[buffer, cursor, tag]),
        }
    }

    /// Element `k` of an unrolled pass (contiguous, `size` bytes apart) whose cursor has
    /// already advanced by `UNROLL` elements.
    fn unrolled_element(&mut self, kind: Kind, k: usize, size: i64) -> IrOp {
        let cursor = self.get_num(S_CURSOR);
        let base = self.b.inst(IrCmd::NUM_TO_INT, &[cursor]);
        let back = self.b.const_int(-((UNROLL - k) as i64 * size) as i32);
        let offset = self.b.inst(IrCmd::ADD_INT, &[base, back]);
        self.element_at(kind, offset)
    }

    fn jump(&mut self, block: IrOp) {
        self.b.inst(IrCmd::JUMP, &[block]);
    }

    fn block(&mut self) -> IrOp {
        self.b.block(IrBlockKind::Internal)
    }

    /// Stores a number result and leaves.
    fn answer_number(&mut self, value: IrOp) {
        let result = self.b.vm_reg(self.result);
        self.b.inst(IrCmd::STORE_DOUBLE, &[result, value]);
        let tag = self.b.const_tag(LUA_TNUMBER as u8);
        self.b.inst(IrCmd::STORE_TAG, &[result, tag]);
        let done = self.done;
        self.jump(done);
    }

    fn answer_nil(&mut self) {
        let result = self.b.vm_reg(self.result);
        let nil = self.b.const_tag(LUA_TNIL as u8);
        self.b.inst(IrCmd::STORE_TAG, &[result, nil]);
        let done = self.done;
        self.jump(done);
    }

    fn answer_bool(&mut self, value: bool) {
        let result = self.b.vm_reg(self.result);
        let bit = self.b.const_int(i32::from(value));
        self.b.inst(IrCmd::STORE_INT, &[result, bit]);
        let tag = self.b.const_tag(LUA_TBOOLEAN as u8);
        self.b.inst(IrCmd::STORE_TAG, &[result, tag]);
        let done = self.done;
        self.jump(done);
    }

    /// Branches on `value <filter> threshold`: `hit` when it holds, `miss` otherwise.
    fn test(&mut self, comparison: Comparison, value: IrOp, hit: IrOp, miss: IrOp) {
        let threshold = self.get_num(S_THRESHOLD);
        let (test, swapped) = condition(comparison);
        let holds = self.b.cond(test);
        let (yes, no) = if swapped { (miss, hit) } else { (hit, miss) };
        self.b.inst(IrCmd::JUMP_CMP_NUM, &[value, threshold, holds, yes, no]);
    }

    /// What an accepted element does to the accumulator, then on to `next`. `value` must be
    /// recomputable in a fresh block, so it is passed as a closure.
    fn accept(&mut self, member: Reduction, next: IrOp, value: impl Fn(&mut Self) -> IrOp) {
        match member.op {
            ReductionOp::Sum => {
                let acc = self.get_num(S_ACC);
                let value = value(self);
                let total = self.b.inst(IrCmd::ADD_NUM, &[acc, value]);
                self.set_num(S_ACC, total);
                self.jump(next);
            }
            ReductionOp::Count => {
                let acc = self.get_num(S_ACC);
                let one = self.b.const_double(1.0);
                let counted = self.b.inst(IrCmd::ADD_NUM, &[acc, one]);
                self.set_num(S_ACC, counted);
                self.jump(next);
            }
            ReductionOp::Min | ReductionOp::Max => {
                let replace = self.block();
                if member.filter.is_some() {
                    // The first accepted element seeds, whatever it is (a NaN stays).
                    let compare = self.block();
                    let seen = self.get_num(S_SEEN);
                    let zero = self.b.const_double(0.0);
                    let unseen = self.b.cond(IrCondition::NotEqual);
                    self.b.inst(IrCmd::JUMP_CMP_NUM, &[seen, zero, unseen, compare, replace]);
                    self.b.begin_block(compare);
                }
                let acc = self.get_num(S_ACC);
                let value_now = value(self);
                let better =
                    self.b.cond(if member.op == ReductionOp::Min { IrCondition::Less } else { IrCondition::Greater });
                self.b.inst(IrCmd::JUMP_CMP_NUM, &[value_now, acc, better, replace, next]);
                self.b.begin_block(replace);
                let value_now = value(self);
                self.set_num(S_ACC, value_now);
                if member.filter.is_some() {
                    self.set_const(S_SEEN, 1.0);
                }
                self.jump(next);
            }
            ReductionOp::Any => self.answer_bool(true),
            ReductionOp::All => self.jump(next),
        }
    }

    /// What a rejected element does: nothing, except that `all` is decided.
    fn reject(&mut self, member: Reduction, next: IrOp) {
        if member.op == ReductionOp::All {
            self.answer_bool(false);
        } else {
            self.jump(next);
        }
    }

    /// One element: filtered through the comparison when there is one, then accepted.
    fn visit(&mut self, member: Reduction, next: IrOp, value: impl Fn(&mut Self) -> IrOp + Copy) {
        match member.filter {
            Some(comparison) => {
                let hit = self.block();
                let miss = self.block();
                let value_now = value(self);
                self.test(comparison, value_now, hit, miss);
                self.b.begin_block(hit);
                self.accept(member, next, value);
                self.b.begin_block(miss);
                self.reject(member, next);
            }
            None => self.accept(member, next, value),
        }
    }

    /// Leaves for `slow`, the bound method, when the span is at least the member's length.
    fn guard_length(&mut self, longest: i64, count_reg: c_int, slow: IrOp) {
        let count = self.int64_of(count_reg);
        let limit = self.b.const_int64(longest);
        let shorter = self.b.cond(IrCondition::Less);
        self.b.inst(IrCmd::CHECK_CMP_INT64, &[count, limit, shorter, slow]);
    }

    /// From the block already begun, on to the IR loop if the span is short enough for it, and
    /// otherwise to `slow`, the bound method.
    fn hand_over_long_spans(&mut self, member: Member, kind: Kind, step: Option<i64>, count_reg: c_int, slow: IrOp) {
        let Some(size) = step else {
            self.guard_length(longest_inline_strided_span(member), count_reg, slow);
            return;
        };
        let Some(longest) = longest_inline_span(member, kind) else { return };
        let Member::Reduce(reduction @ Reduction { op: ReductionOp::Any | ReductionOp::All, .. }) = member else {
            self.guard_length(longest, count_reg, slow);
            return;
        };
        // A long span that its first few elements decide has no need of the bound call.
        let inline = self.block();
        let first = self.block();
        let hand_over = self.block();
        let count = self.int64_of(count_reg);
        let limit = self.b.const_int64(longest);
        let shorter = self.b.cond(IrCondition::Less);
        self.b.inst(IrCmd::JUMP_CMP_INT64, &[count, limit, shorter, inline, first]);
        self.b.begin_block(first);
        self.first_elements(reduction, kind, size, hand_over);
        // A fallback block must not be a block's only successor, or Luau's liveness analysis goes
        // wrong: so a guard, which at this length always leaves.
        self.b.begin_block(hand_over);
        self.guard_length(longest, count_reg, slow);
        self.jump(inline);
        self.b.begin_block(inline);
    }

    /// The first `UNROLL` elements of a long contiguous span, then on to `next`: enough for an `any`
    /// or `all` that its first elements decide to answer without a call. `next` reads them again.
    fn first_elements(&mut self, member: Reduction, kind: Kind, size: i64, next: IrOp) {
        let chain: Vec<IrOp> = (0..UNROLL).map(|_| self.block()).collect();
        self.jump(chain[0]);
        for k in 0..UNROLL {
            let after = if k + 1 < UNROLL { chain[k + 1] } else { next };
            self.b.begin_block(chain[k]);
            self.visit(member, after, move |emit| {
                let cursor = emit.get_num(S_CURSOR);
                let base = emit.b.inst(IrCmd::NUM_TO_INT, &[cursor]);
                let at = emit.b.const_int((k as i64 * size) as i32);
                let offset = emit.b.inst(IrCmd::ADD_INT, &[base, at]);
                emit.element_at(kind, offset)
            });
        }
    }

    /// The loop for one member over one kind, from the block already begun: the seed for
    /// unfiltered extrema, the unrolled pass (contiguous spans only), the single-step tail,
    /// the result. The cursor and end are set; every block reloads what it uses.
    #[allow(clippy::too_many_lines)]
    fn reduction_loop(&mut self, member: Reduction, kind: Kind, step: Option<i64>, count_reg: c_int) {
        let head = self.block();
        let body = self.block();
        let finish = self.block();
        let extremum = matches!(member.op, ReductionOp::Min | ReductionOp::Max);
        if extremum && member.filter.is_none() {
            // Seed with the first element, or answer nil for an empty span.
            let seed = self.block();
            let empty = self.block();
            let count64 = self.int64_of(count_reg);
            let count_zero = self.b.const_int64(0);
            let is_empty = self.b.cond(IrCondition::Equal);
            self.b.inst(IrCmd::JUMP_CMP_INT64, &[count64, count_zero, is_empty, empty, seed]);
            self.b.begin_block(empty);
            self.answer_nil();
            self.b.begin_block(seed);
            let cursor = self.get_num(S_CURSOR);
            let first = self.element(kind, cursor);
            self.set_num(S_ACC, first);
            let cursor = self.get_num(S_CURSOR);
            let step = self.step(step);
            let next = self.b.inst(IrCmd::ADD_NUM, &[cursor, step]);
            self.set_num(S_CURSOR, next);
            self.jump(head);
        } else {
            self.jump(head);
        }

        self.b.begin_block(head);
        if let Some(size) = step {
            // UNROLL elements per pass with one cursor round trip through scratch (the
            // single-step loop pays one per element, and that latency bounds it). An unfiltered
            // sum folds in one block; everything else branches, which ends an IR block, so it
            // chains one block per element with the cursor already advanced and the accumulator
            // touched only when an element is accepted.
            let unrolled = self.block();
            let single = self.block();
            let span_bytes = (UNROLL as i64 * size) as f64;
            let cursor = self.get_num(S_CURSOR);
            let span = self.b.const_double(span_bytes);
            let reach = self.b.inst(IrCmd::ADD_NUM, &[cursor, span]);
            let end = self.get_num(S_END);
            let fits = self.b.cond(IrCondition::LessEqual);
            self.b.inst(IrCmd::JUMP_CMP_NUM, &[reach, end, fits, unrolled, single]);

            self.b.begin_block(unrolled);
            let cursor = self.get_num(S_CURSOR);
            let span = self.b.const_double(span_bytes);
            let next = self.b.inst(IrCmd::ADD_NUM, &[cursor, span]);
            self.set_num(S_CURSOR, next);
            if member.op == ReductionOp::Sum && member.filter.is_none() {
                let base = self.b.inst(IrCmd::NUM_TO_INT, &[cursor]);
                let mut acc = self.get_num(S_ACC);
                for k in 0..UNROLL {
                    let at = self.b.const_int((k as i64 * size) as i32);
                    let offset = self.b.inst(IrCmd::ADD_INT, &[base, at]);
                    let value = self.element_at(kind, offset);
                    acc = self.b.inst(IrCmd::ADD_NUM, &[acc, value]);
                }
                self.set_num(S_ACC, acc);
                self.jump(head);
            } else {
                let chain: Vec<IrOp> = (0..UNROLL).map(|_| self.block()).collect();
                self.jump(chain[0]);
                for k in 0..UNROLL {
                    let next_block = if k + 1 < UNROLL { chain[k + 1] } else { head };
                    self.b.begin_block(chain[k]);
                    self.visit(member, next_block, move |emit| emit.unrolled_element(kind, k, size));
                }
            }

            self.b.begin_block(single);
        }
        let cursor = self.get_num(S_CURSOR);
        let end = self.get_num(S_END);
        let more = self.b.cond(IrCondition::Less);
        self.b.inst(IrCmd::JUMP_CMP_NUM, &[cursor, end, more, body, finish]);

        self.b.begin_block(body);
        let cursor = self.get_num(S_CURSOR);
        let step_value = self.step(step);
        let next = self.b.inst(IrCmd::ADD_NUM, &[cursor, step_value]);
        self.set_num(S_CURSOR, next);
        // The element now sits one step before the advanced cursor.
        self.visit(member, head, move |emit| {
            let cursor = emit.get_num(S_CURSOR);
            let step_value = emit.step(step);
            let previous = emit.b.inst(IrCmd::SUB_NUM, &[cursor, step_value]);
            emit.element(kind, previous)
        });

        self.b.begin_block(finish);
        match member.op {
            ReductionOp::Sum | ReductionOp::Count => {
                let acc = self.get_num(S_ACC);
                self.answer_number(acc);
            }
            ReductionOp::Min | ReductionOp::Max => {
                if member.filter.is_some() {
                    let some = self.block();
                    let none = self.block();
                    let seen = self.get_num(S_SEEN);
                    let zero = self.b.const_double(0.0);
                    let unseen = self.b.cond(IrCondition::NotEqual);
                    self.b.inst(IrCmd::JUMP_CMP_NUM, &[seen, zero, unseen, some, none]);
                    self.b.begin_block(none);
                    self.answer_nil();
                    self.b.begin_block(some);
                }
                let acc = self.get_num(S_ACC);
                self.answer_number(acc);
            }
            ReductionOp::Any => self.answer_bool(false),
            ReductionOp::All => self.answer_bool(true),
        }
    }
}

/// Which typed receiver a compiler userdata type is, with the tag this VM gave it.
fn typed_receiver(context: &NativeContext<'_>, userdata_type: u8) -> Option<(Kind, crate::userdata::RuntimeTag)> {
    macro_rules! resolve {
        ($($index:literal),*) => {$(
            if context.userdata_type_of::<Typed<$index>>() == Some(userdata_type) {
                return context.tag_of::<Typed<$index>>().map(|tag| (KINDS[$index], tag));
            }
        )*};
    }
    resolve!(0, 1, 2, 3, 4, 5, 6, 7);
    None
}

impl NativeCodeHooks for KindLowering {
    fn userdata_namecall_type(&self, context: &NativeContext<'_>, userdata_type: u8, member: &str) -> u8 {
        if typed_receiver(context, userdata_type).is_none() {
            return bytecode_type::ANY;
        }
        match member_of(member) {
            Some(Member::Reduce(Reduction { op: ReductionOp::Sum | ReductionOp::Count, .. })) => bytecode_type::NUMBER,
            Some(Member::Reduce(Reduction { op: ReductionOp::Any | ReductionOp::All, .. })) => bytecode_type::BOOLEAN,
            Some(Member::Reduce(_) | Member::Select(_)) | None => bytecode_type::ANY,
        }
    }

    fn userdata_namecall(
        &self,
        context: &NativeContext<'_>,
        build: &mut IrBuilder<'_>,
        userdata_type: u8,
        member: &str,
        site: NamecallSite,
    ) -> bool {
        let Some((kind, tag)) = typed_receiver(context, userdata_type) else { return false };
        let Some(member) = member_of(member) else { return false };
        if site.params != params(member) || site.results != 1 {
            return false;
        }

        // The element kind is the receiver's type, known here; the stride is the value's, so
        // one loop pair per site: contiguous (constant steps, unrolled) and strided (simple).
        // Every block reloads what it uses from registers or scratch; IR values do not cross
        // blocks.
        let slow = build.fallback_block(site.pcpos as u32);
        let done = build.block(IrBlockKind::Internal);
        let contiguous = build.block(IrBlockKind::Internal);
        let strided = build.block(IrBlockKind::Internal);
        let offset_reg = site.arg_res_reg + 3;
        let count_reg = site.arg_res_reg + 4;
        let size = kind.size() as i64;

        let mut emit =
            Emit { b: build, receiver: site.source_reg, buffer: site.arg_res_reg + 2, result: site.arg_res_reg, done };
        let receiver = emit.receiver();
        let tag = emit.b.const_int(i32::from(tag));
        emit.b.inst(IrCmd::CHECK_USERDATA_TAG, &[receiver, tag, slow]);
        let buffer_reg = emit.b.vm_reg(emit.buffer);
        emit.b.load_and_check_tag(buffer_reg, LUA_TBUFFER as u8, slow);
        let (offset64, offset_number) = emit.whole(offset_reg, slow);
        let (count64, _) = emit.whole(count_reg, slow);
        let filtered = match member {
            Member::Reduce(reduction) => reduction.filter.is_some(),
            Member::Select(_) => true,
        };
        if filtered {
            let threshold_reg = emit.b.vm_reg(site.arg_res_reg + 5);
            emit.b.load_and_check_tag(threshold_reg, LUA_TNUMBER as u8, slow);
            let threshold = emit.b.inst(IrCmd::LOAD_DOUBLE, &[threshold_reg]);
            emit.set_num(S_THRESHOLD, threshold);
        }
        let selection_reg = site.arg_res_reg + 6;
        if let Member::Select(_) = member {
            // The selection must be a tagged Selection whose length is already `count`; the
            // binder resizes otherwise.
            let Some(selection_tag) = context.tag_of::<super::Selection>() else { return false };
            let selection = emit.b.vm_reg(selection_reg);
            let pointer = emit.b.inst(IrCmd::LOAD_POINTER, &[selection]);
            let selection_tag = emit.b.const_int(i32::from(selection_tag));
            emit.b.inst(IrCmd::CHECK_USERDATA_TAG, &[pointer, selection_tag, slow]);
            let at = emit.b.const_int(super::selection_layout::LEN);
            let udata = emit.b.const_tag(LUA_TUSERDATA as u8);
            let len = emit.b.inst(IrCmd::BUFFER_READI64, &[pointer, at, udata]);
            let count64 = emit.int64_of(count_reg);
            let same = emit.b.cond(IrCondition::Equal);
            emit.b.inst(IrCmd::CHECK_CMP_INT64, &[len, count64, same, slow]);
        }
        // The span must fit: offset + count * stride <= length. Neither count nor stride may
        // exceed the buffer's length (at most 2^30 bytes) before they are multiplied, so the
        // product stays below 2^60 and the sum below 2^61: nothing wraps into a small "end" that
        // fits. Stricter than the binder's last-element rule; a span the binder would accept but
        // this rejects (an empty span with a huge stride, say) takes the slow path, which raises
        // or answers exactly as the binder does.
        let stride = emit.stride();
        let stride64 = emit.b.inst(IrCmd::NUM_TO_INT64, &[stride]);
        let length = emit.buffer_length();
        let within = emit.b.cond(IrCondition::UnsignedLessEqual);
        emit.b.inst(IrCmd::CHECK_CMP_INT64, &[count64, length, within, slow]);
        emit.b.inst(IrCmd::CHECK_CMP_INT64, &[stride64, length, within, slow]);
        let bytes = emit.b.inst(IrCmd::MUL_INT64, &[count64, stride64]);
        let end64 = emit.b.inst(IrCmd::ADD_INT64, &[offset64, bytes]);
        let fits = emit.b.cond(IrCondition::UnsignedLessEqual);
        emit.b.inst(IrCmd::CHECK_CMP_INT64, &[end64, length, fits, slow]);
        let end_number = emit.b.inst(IrCmd::INT64_TO_NUM, &[end64]);
        emit.set_num(S_END, end_number);
        emit.set_num(S_CURSOR, offset_number);
        emit.set_const(S_ACC, 0.0);
        emit.set_const(S_SEEN, 0.0);
        let element = emit.b.const_int64(size);
        let same = emit.b.cond(IrCondition::Equal);
        emit.b.inst(IrCmd::JUMP_CMP_INT64, &[stride64, element, same, contiguous, strided]);

        for (variant, step) in [(contiguous, Some(size)), (strided, None)] {
            emit.b.begin_block(variant);
            emit.hand_over_long_spans(member, kind, step, count_reg, slow);
            match member {
                Member::Reduce(reduction) => emit.reduction_loop(reduction, kind, step, count_reg),
                Member::Select(comparison) => emit.select_loop(comparison, kind, step, count_reg, selection_reg),
            }
        }

        emit.b.begin_block(slow);
        emit.b.namecall_call(site.pcpos);
        emit.jump(done);

        emit.b.begin_block(done);
        LOWERED.set(LOWERED.get() + 1);
        true
    }
}

impl Emit<'_, '_> {
    /// `K:select<cmp>(buffer, offset, count, threshold, selection)`: the selection's length
    /// must already be `count` (the binder resizes otherwise); its words are cleared, then
    /// every element that compares so sets its bit. A contiguous span goes 64 elements per
    /// pass: each hit ORs a compile-time bit into one scratch word and the pass writes that
    /// word once, so no element pays an index or a pointer chase; the tail (and a strided
    /// span) sets bits one at a time, with the element index riding in `S_SEEN`.
    #[allow(clippy::too_many_lines)]
    fn select_loop(
        &mut self,
        comparison: Comparison,
        kind: Kind,
        step: Option<i64>,
        count_reg: c_int,
        selection_reg: c_int,
    ) {
        let clear = self.block();
        let clear_body = self.block();
        let head = self.block();
        let body = self.block();
        let finish = self.block();
        // Clear ceil(count / 64) words, counting words in S_ACC.
        self.set_const(S_ACC, 0.0);
        self.set_const(S_SEEN, 0.0);
        self.jump(clear);

        self.b.begin_block(clear);
        let word = self.get_num(S_ACC);
        let count = self.b.vm_reg(count_reg);
        let count = self.b.inst(IrCmd::LOAD_DOUBLE, &[count]);
        let sixty_four = self.b.const_double(64.0);
        let words = self.b.inst(IrCmd::MUL_NUM, &[word, sixty_four]);
        let more = self.b.cond(IrCondition::Less);
        self.b.inst(IrCmd::JUMP_CMP_NUM, &[words, count, more, clear_body, head]);

        self.b.begin_block(clear_body);
        let word = self.get_num(S_ACC);
        let address = self.word_address(selection_reg, word);
        let zero64 = self.b.const_int64(0);
        let zero = self.b.const_int(0);
        let udata = self.b.const_tag(LUA_TUSERDATA as u8);
        self.b.inst(IrCmd::BUFFER_WRITEI64, &[address, zero, zero64, udata]);
        let one = self.b.const_double(1.0);
        let next = self.b.inst(IrCmd::ADD_NUM, &[word, one]);
        self.set_num(S_ACC, next);
        self.jump(clear);

        self.b.begin_block(head);
        if let Some(size) = step {
            const WORD: usize = 64;
            let pass = self.block();
            let single = self.block();
            let span_bytes = (WORD as i64 * size) as f64;
            let cursor = self.get_num(S_CURSOR);
            let span = self.b.const_double(span_bytes);
            let reach = self.b.inst(IrCmd::ADD_NUM, &[cursor, span]);
            let end = self.get_num(S_END);
            let fits = self.b.cond(IrCondition::LessEqual);
            self.b.inst(IrCmd::JUMP_CMP_NUM, &[reach, end, fits, pass, single]);

            // One word per pass: the cursor advances first, the chain reads each element at a
            // compile-time offset behind it, hits OR a constant bit into the scratch word.
            self.b.begin_block(pass);
            let cursor = self.get_num(S_CURSOR);
            let span = self.b.const_double(span_bytes);
            let next = self.b.inst(IrCmd::ADD_NUM, &[cursor, span]);
            self.set_num(S_CURSOR, next);
            let zero64 = self.b.const_int64(0);
            self.set_int64(S_ACC, zero64);
            let chain: Vec<IrOp> = (0..WORD).map(|_| self.block()).collect();
            let store = self.block();
            self.jump(chain[0]);
            for k in 0..WORD {
                let next_block = if k + 1 < WORD { chain[k + 1] } else { store };
                let hit = self.block();
                self.b.begin_block(chain[k]);
                let value = self.element_behind(kind, WORD - k, size);
                self.test(comparison, value, hit, next_block);
                self.b.begin_block(hit);
                let bits = self.get_int64(S_ACC);
                let flag = self.b.const_int64(1i64 << k);
                let updated = self.b.inst(IrCmd::BITOR_INT64, &[bits, flag]);
                self.set_int64(S_ACC, updated);
                self.jump(next_block);
            }

            self.b.begin_block(store);
            let index = self.get_num(S_SEEN);
            let word = self.b.const_double(1.0 / 64.0);
            let word_number = self.b.inst(IrCmd::MUL_NUM, &[index, word]);
            let address = self.word_address(selection_reg, word_number);
            let bits = self.get_int64(S_ACC);
            let zero = self.b.const_int(0);
            let udata = self.b.const_tag(LUA_TUSERDATA as u8);
            self.b.inst(IrCmd::BUFFER_WRITEI64, &[address, zero, bits, udata]);
            let index = self.get_num(S_SEEN);
            let sixty_four = self.b.const_double(64.0);
            let next_index = self.b.inst(IrCmd::ADD_NUM, &[index, sixty_four]);
            self.set_num(S_SEEN, next_index);
            self.jump(head);

            self.b.begin_block(single);
        }
        let cursor = self.get_num(S_CURSOR);
        let end = self.get_num(S_END);
        let more = self.b.cond(IrCondition::Less);
        self.b.inst(IrCmd::JUMP_CMP_NUM, &[cursor, end, more, body, finish]);

        self.b.begin_block(body);
        let hit = self.block();
        let miss = self.block();
        let cursor = self.get_num(S_CURSOR);
        let value = self.element(kind, cursor);
        let step_value = self.step(step);
        let next = self.b.inst(IrCmd::ADD_NUM, &[cursor, step_value]);
        self.set_num(S_CURSOR, next);
        self.test(comparison, value, hit, miss);

        self.b.begin_block(hit);
        let index = self.get_num(S_SEEN);
        let index64 = self.b.inst(IrCmd::NUM_TO_INT64, &[index]);
        let six = self.b.const_int64(6);
        let word_index = self.b.inst(IrCmd::BITRSHIFT_INT64, &[index64, six]);
        let word_number = self.b.inst(IrCmd::INT64_TO_NUM, &[word_index]);
        let address = self.word_address(selection_reg, word_number);
        let zero = self.b.const_int(0);
        let udata = self.b.const_tag(LUA_TUSERDATA as u8);
        let current = self.b.inst(IrCmd::BUFFER_READI64, &[address, zero, udata]);
        let mask63 = self.b.const_int64(63);
        let bit = self.b.inst(IrCmd::BITAND_INT64, &[index64, mask63]);
        let one64 = self.b.const_int64(1);
        let flag = self.b.inst(IrCmd::BITLSHIFT_INT64, &[one64, bit]);
        let updated = self.b.inst(IrCmd::BITOR_INT64, &[current, flag]);
        let address = self.word_address(selection_reg, word_number);
        self.b.inst(IrCmd::BUFFER_WRITEI64, &[address, zero, updated, udata]);
        self.jump(miss);

        self.b.begin_block(miss);
        let index = self.get_num(S_SEEN);
        let one = self.b.const_double(1.0);
        let next_index = self.b.inst(IrCmd::ADD_NUM, &[index, one]);
        self.set_num(S_SEEN, next_index);
        self.jump(head);

        self.b.begin_block(finish);
        // The selection itself is the result.
        let result = self.b.vm_reg(self.result);
        let selection = self.b.vm_reg(selection_reg);
        let pointer = self.b.inst(IrCmd::LOAD_POINTER, &[selection]);
        self.b.inst(IrCmd::STORE_POINTER, &[result, pointer]);
        let tag = self.b.const_tag(LUA_TUSERDATA as u8);
        self.b.inst(IrCmd::STORE_TAG, &[result, tag]);
        let done = self.done;
        self.jump(done);
    }

    /// A scratch word as an int64 (the same slot `get_num` reads as a double).
    fn get_int64(&mut self, word: i32) -> IrOp {
        let receiver = self.receiver();
        let offset = self.b.const_int(SCRATCH + word * 8);
        let tag = self.b.const_tag(LUA_TUSERDATA as u8);
        self.b.inst(IrCmd::BUFFER_READI64, &[receiver, offset, tag])
    }

    fn set_int64(&mut self, word: i32, value: IrOp) {
        let receiver = self.receiver();
        let offset = self.b.const_int(SCRATCH + word * 8);
        let tag = self.b.const_tag(LUA_TUSERDATA as u8);
        self.b.inst(IrCmd::BUFFER_WRITEI64, &[receiver, offset, value, tag]);
    }

    /// The element `behind` elements (contiguous, `size` bytes apart) before the cursor.
    fn element_behind(&mut self, kind: Kind, behind: usize, size: i64) -> IrOp {
        let cursor = self.get_num(S_CURSOR);
        let base = self.b.inst(IrCmd::NUM_TO_INT, &[cursor]);
        let back = self.b.const_int(-(behind as i64 * size) as i32);
        let offset = self.b.inst(IrCmd::ADD_INT, &[base, back]);
        self.element_at(kind, offset)
    }

    /// The address of word `word` (a whole double) of the selection's bitset, as the pointer
    /// operand of a userdata-tagged read or write at offset 0.
    fn word_address(&mut self, selection_reg: c_int, word: IrOp) -> IrOp {
        let selection = self.b.vm_reg(selection_reg);
        let payload = self.b.inst(IrCmd::LOAD_POINTER, &[selection]);
        let at = self.b.const_int(super::selection_layout::WORDS);
        let udata = self.b.const_tag(LUA_TUSERDATA as u8);
        let words = self.b.inst(IrCmd::BUFFER_READI64, &[payload, at, udata]);
        let word64 = self.b.inst(IrCmd::NUM_TO_INT64, &[word]);
        let three = self.b.const_int64(3);
        let bytes = self.b.inst(IrCmd::BITLSHIFT_INT64, &[word64, three]);
        let address = self.b.inst(IrCmd::ADD_INT64, &[words, bytes]);
        let adjust = self.b.const_int64(-UDATA_DATA);
        self.b.inst(IrCmd::ADD_INT64, &[address, adjust])
    }
}

#[cfg(test)]
mod tests {
    use crate::Runtime;
    use crate::data::{BOUND_RECEIVER_CALLS, DataExtension};
    use crate::extension::{NativeCodePolicy, RuntimePlan, RuntimePolicy};
    use crate::native_code::NativeCodeMode;
    use crate::source::LoadScope;

    /// How many times one lowered call reached the bound method: none means its IR loop ran.
    fn bound_calls(runtime: &Runtime, kind: &str, stride: usize, call: &str, n: usize) -> usize {
        let chunk = format!(
            "--!native\nreturn function() local buf = buffer.create({n} * {stride}) local sel = data.selection({n}) \
             local K: dream_data_Kind_{kind} = data.{kind}({stride}) local got = K:{call} return 0 end",
        )
        .replace("{n}", &n.to_string());
        let stack = runtime.stack();
        let chunk = stack.load_source("=native", &chunk, &runtime.compile_options()).unwrap();
        let function = chunk.invoke::<crate::value::Function, _>(&stack, ()).unwrap();
        let before = BOUND_RECEIVER_CALLS.get();
        function.invoke::<f64, _>(&stack, ()).unwrap();
        BOUND_RECEIVER_CALLS.get() - before
    }

    /// Past its length a span leaves for the bound loops. Below it, and for a member with no length,
    /// the IR loop runs.
    #[test]
    fn calls_leave_the_ir_only_on_long_contiguous_spans() {
        let policy = RuntimePolicy::new()
            .compat_global("@dream/data", "data")
            .native_code(NativeCodePolicy { mode: NativeCodeMode::Eager, ..NativeCodePolicy::default() });
        let plan = RuntimePlan::builder().policy(policy).extension(DataExtension).finalize().unwrap();
        let runtime = Runtime::from_plan(&plan).unwrap();
        if !runtime.native_code().expect("built with native code").is_available() {
            return;
        }
        runtime.sandbox_globals().unwrap();
        let guarded = [
            ("countGt(buf, 0, {n}, 1)", 128),
            ("anyGt(buf, 0, {n}, 1)", 128),
            ("allLt(buf, 0, {n}, 1)", 128),
            ("min(buf, 0, {n})", 128),
            ("max(buf, 0, {n})", 128),
            ("selectGt(buf, 0, {n}, 1, sel)", 128),
            ("sum(buf, 0, {n})", 1024),
        ];
        for (kind, size) in [("u8", 1), ("i16", 2), ("i32", 4), ("f32", 4), ("f64", 8)] {
            for (call, length) in guarded {
                assert_eq!(bound_calls(&runtime, kind, size, call, length - 1), 0, "{kind} {call} below {length}");
                assert_eq!(bound_calls(&runtime, kind, size, call, length), 1, "{kind} {call} at {length}");
                assert_eq!(bound_calls(&runtime, kind, size * 2, call, 63), 0, "{kind} {call} strided below 64");
                assert_eq!(bound_calls(&runtime, kind, size * 2, call, 64), 1, "{kind} {call} strided at 64");
            }
            for call in ["sumGt(buf, 0, {n}, 1)", "minGt(buf, 0, {n}, -1)", "maxLt(buf, 0, {n}, 1)"] {
                assert_eq!(bound_calls(&runtime, kind, size * 2, call, 255), 0, "{kind} {call} strided below 256");
                assert_eq!(bound_calls(&runtime, kind, size * 2, call, 256), 1, "{kind} {call} strided at 256");
            }
            for call in ["minGt(buf, 0, {n}, -1)", "maxLt(buf, 0, {n}, 1)"] {
                assert_eq!(bound_calls(&runtime, kind, size, call, 511), 0, "{kind} {call} below 512");
                assert_eq!(bound_calls(&runtime, kind, size, call, 512), 1, "{kind} {call} at 512");
            }
            // A filtered sum hands over for floats and stays for integers.
            let float = matches!(kind, "f32" | "f64");
            let call = "sumGt(buf, 0, {n}, 1)";
            assert_eq!(bound_calls(&runtime, kind, size, call, 511), 0, "{kind} {call} below 512");
            assert_eq!(bound_calls(&runtime, kind, size, call, 4096), usize::from(float), "{kind} {call} long");
            // The buffer is zeros, so these answer at the first element: a long span needs no call.
            for call in ["anyGt(buf, 0, {n}, -1)", "allLt(buf, 0, {n}, -1)"] {
                assert_eq!(bound_calls(&runtime, kind, size, call, 4096), 0, "{kind} {call} decided first");
            }
        }
    }
}
