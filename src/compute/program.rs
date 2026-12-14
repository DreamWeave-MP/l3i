//! A compiled computation: typed structure and a stage plan, with no input data and no codegen.
//!
//! Planning splits the validated DAG at matrix multiplications. Each run of elementwise nodes
//! becomes one elementwise stage, a short list of kernels over a small register file;
//! constants fold with the same f32 operations the kernels perform. A `Program` is immutable,
//! `Send + Sync`, and can run concurrently against any compatible inputs.
use crate::Result;
use crate::compute::graph::{Instruction, Lease, Map, Pair, Reduce, Step};
#[cfg(test)]
use crate::compute::kernels::How;
use crate::compute::kernels::{self, CHUNK, Element, Isa, Read, Rows, Source};
use crate::compute::storage::{Aligned, Unwritten};
use crate::compute::storage::{Allocation, PreparedSide, ShapeKey};
use crate::compute::{Budget, Executor, Shape, Tensor, View, distance, error, gather, math, reduction};
use std::fmt::Write;
use std::sync::{Arc, Mutex};

/// Fewest multiply-adds worth sharing among workers: below it, waking workers that sleep costs more than
/// the work. Benches `compute_matrix` with `L3I_BENCH_THREADS` hold the measurements.
const PARALLEL_FROM: usize = 1 << 20;
/// Fewest multiply-adds for each worker, once a product is shared. Past [`PARALLEL_FROM`] the workers are
/// woken anyway, so each more costs little: at 128 square eight shares took 24 to 40% less time than
/// four did, with workers that sleep and with workers that don't.
const PER_WORKER: usize = 1 << 18;
/// Most bytes of `b` packed once for every worker of a product to read, which bounds the memory it takes,
/// and the most rows a worker may have for that to pay.
const SHARED_PACKING: usize = 1 << 23;
const SHARED_ROWS: usize = 1000;
/// The most rows for each worker, and fewer than the elements of `b`, for sharing a product by columns.
const COLUMN_ROWS: usize = 64;
const COLUMNS_FROM: usize = 1 << 14;

/// Fewest elements per worker for elementwise work, whose every chunk costs little and whose limit is
/// memory rather than arithmetic.
const PARALLEL_ELEMENTS: usize = 1 << 17;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Add,
    Mul,
    Relu,
    Copy,
    /// `a` and `b`, in that order.
    Pair(Pair),
    Map(Map),
    /// `a` between the constants `b` and `c`.
    Clamp,
    /// `a` where `b` is greater than zero, and `c` elsewhere.
    Keep,
}
impl Kind {
    /// Whether a kernel of this kind is a tile by itself: its loop is compiled for it alone.
    fn alone(self) -> bool {
        matches!(self, Self::Pair(_) | Self::Map(_) | Self::Clamp | Self::Keep)
    }
    /// The step a kernel of this kind is in a tile.
    fn op(self) -> Op {
        match self {
            Self::Add => Op::Add,
            Self::Mul => Op::Mul,
            Self::Relu => Op::Relu,
            Self::Copy => Op::None,
            Self::Pair(operation) => Op::Pair(operation),
            Self::Map(operation) => Op::Map(operation),
            Self::Clamp => Op::Clamp,
            Self::Keep => Op::Keep,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Operand {
    Constant(f32),
    Register(u16),
    Source(u16),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dst {
    Register(u16),
    Output,
}
/// One bulk operation: `dst = kind(a, b, c)` over a chunk. `dst` is never an operand. Operands a kind
/// does not read are the constant zero.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kernel {
    pub(crate) kind: Kind,
    pub(crate) dst: Dst,
    pub(crate) a: Operand,
    pub(crate) b: Operand,
    pub(crate) c: Operand,
}
/// Steps one compiled loop can hold.
pub(crate) const TILE_STEPS: usize = 3;
/// Most sources a tile has: where it starts, and two operands for each of its steps.
pub(crate) const TILE_SOURCES: usize = 1 + 2 * TILE_STEPS;
/// A `Numeric::Fast` tile's limit. Fused loops are compiled for three steps, a multiply-add counting
/// as one, which keeps the number of compiled combinations in proportion.
const FAST_TILE_STEPS: usize = 3;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    None,
    Add,
    Mul,
    Relu,
    /// `value * x + y`, fused. Only in `Numeric::Fast` tiles, or leading a Horner tile, whose steps it
    /// rounds like.
    MulAdd,
    /// `x * y + value`, fused in `Numeric::Fast` tiles. Only the second step, after a multiplication: the
    /// sum of two products.
    AddMul,
    /// `value * x + c` for each of the tile's coefficients in turn: Horner's rule. A tile's only step.
    Horner,
    /// The value and `x`, in that order. A tile's only step, as the three below are.
    Pair(Pair),
    Map(Map),
    /// The value between the constants `x` and `y`.
    Clamp,
    /// The value where `x` is greater than zero, and `y` elsewhere.
    Keep,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct TileStep {
    pub(crate) op: Op,
    pub(crate) x: Operand,
    pub(crate) y: Operand,
}
const NO_STEP: TileStep = TileStep { op: Op::None, x: Operand::Constant(0.0), y: Operand::Constant(0.0) };
/// One compiled loop: `dst = start`, then each step applied to the running value, which stays in
/// a SIMD register. `dst` is never one of the tile's own operands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tile {
    pub(crate) dst: Dst,
    pub(crate) start: Operand,
    pub(crate) steps: [TileStep; TILE_STEPS],
    /// The first `degree` of these are what [`Op::Horner`] adds. Other tiles have none.
    pub(crate) coefficients: [f32; MOST_DEGREE],
    pub(crate) degree: usize,
    /// Whether a sum of two products ends with one more step, a rectifier.
    pub(crate) rectified: bool,
}
impl Tile {
    /// Whether this is a Horner tile beginning from `start * x + y`, with the second step's operands, and
    /// not from `start` itself.
    pub(crate) fn led(&self) -> bool {
        self.degree > 0 && self.steps[1].op == Op::MulAdd
    }
    /// Whether this is a sum of two products.
    pub(crate) fn sums_products(&self) -> bool {
        self.steps[1].op == Op::AddMul
    }
}
/// The multiply-adds one Horner loop can hold. Below the least, an ordinary tile does as well.
pub(crate) const MOST_DEGREE: usize = 8;
pub(crate) const LEAST_DEGREE: usize = 3;
/// A fused elementwise computation of one materialized value.
#[derive(Debug)]
pub(crate) struct Elementwise {
    pub(crate) shape: Shape,
    pub(crate) sources: Vec<Value>,
    pub(crate) tiles: Vec<Tile>,
    /// Empty unless the program is `Numeric::Fast`.
    pub(crate) fast: Vec<Tile>,
    pub(crate) registers: usize,
    /// Operations before tiling: what the work bound charges per element.
    pub(crate) operations: usize,
    /// [`Stage::settles`], where the loop can do it a chunk at a time.
    pub(crate) settles: bool,
}
/// A materialized value: a caller's input, or an earlier stage's result.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Value {
    Slot(u16),
    Temp(u16),
}
#[derive(Clone, Copy, Debug)]
enum RowMap {
    Softmax,
    Normalize { epsilon: f64, center: bool },
}
#[derive(Debug)]
enum Work {
    Elementwise(Elementwise),
    SumRows {
        source: Value,
        shape: Shape,
        columns: usize,
    },
    Reduce {
        source: Value,
        shape: Shape,
        operation: Reduce,
        columns: usize,
    },
    RowMap {
        source: Value,
        shape: Shape,
        operation: RowMap,
    },
    Transpose {
        source: Value,
        shape: Shape,
    },
    MatMul {
        a: Value,
        b: Value,
        shape: Shape,
        inner: usize,
    },
    /// `rows` is how many the table has.
    Gather {
        table: Value,
        indices: Value,
        shape: Shape,
        rows: usize,
    },
    /// `count` is how many updates there are.
    Scatter {
        updates: Value,
        indices: Value,
        shape: Shape,
        count: usize,
    },
    /// `over` is how many rows `above` has.
    Stack {
        above: Value,
        below: Value,
        shape: Shape,
        over: usize,
    },
    /// `first` is the source's row that is this one's first, and `from` how many the source has.
    Slice {
        source: Value,
        shape: Shape,
        first: usize,
        from: usize,
    },
    /// `count` products of `inner` terms an element, one above another in `shape`.
    Each {
        a: Value,
        b: Value,
        shape: Shape,
        inner: usize,
        count: usize,
    },
    /// `cols` is how many columns the rows of either side have.
    Distances {
        x: Value,
        y: Value,
        shape: Shape,
        cols: usize,
    },
}
impl Work {
    fn shape(&self) -> Shape {
        match self {
            Self::Elementwise(e) => e.shape,
            Self::RowMap { shape, .. }
            | Self::SumRows { shape, .. }
            | Self::Reduce { shape, .. }
            | Self::Transpose { shape, .. }
            | Self::Gather { shape, .. }
            | Self::Scatter { shape, .. }
            | Self::Stack { shape, .. }
            | Self::Slice { shape, .. }
            | Self::Each { shape, .. }
            | Self::Distances { shape, .. }
            | Self::MatMul { shape, .. } => *shape,
        }
    }
    /// Whether this stage's result depends on any element of its inputs. An empty result depends
    /// on none, however large an input is, and neither does a nonempty product with no inner
    /// dimension: it is all positive zeros.
    fn reads_inputs(&self) -> bool {
        let (rows, cols) = self.shape().dims();
        rows != 0 && cols != 0 && !matches!(self, Self::MatMul { inner: 0, .. })
    }
    fn sources(&self, mut read: impl FnMut(Value)) {
        match self {
            Self::Elementwise(e) => e.sources.iter().copied().for_each(read),
            Self::RowMap { source, .. }
            | Self::SumRows { source, .. }
            | Self::Reduce { source, .. }
            | Self::Slice { source, .. }
            | Self::Transpose { source, .. } => {
                read(*source);
            }
            Self::MatMul { a, b, .. }
            | Self::Gather { table: a, indices: b, .. }
            | Self::Scatter { updates: a, indices: b, .. }
            | Self::Stack { above: a, below: b, .. }
            | Self::Each { a, b, .. }
            | Self::Distances { x: a, y: b, .. } => {
                read(*a);
                read(*b);
            }
        }
    }
}
#[derive(Debug)]
struct Stage {
    work: Work,
    /// Temporaries nothing later reads, released after this stage to bound peak memory.
    release: Vec<u16>,
    /// False when nothing that reaches the result reads this stage's value: running it could only
    /// spend budget. Its temporary stays unset, and whatever would read it does not.
    live: bool,
    /// The outputs this stage's result is, by position: none where only later stages read it.
    emits: Vec<u16>,
    /// Whether any NaN in the result must be made the one NaN ([`kernels::settle`]): it was computed
    /// rather than moved, and its bits can be seen, by the caller or through a stage that moves them.
    settles: bool,
}

/// A program that is one product of its inputs, with nothing to pack: what [`Program::lone_product`]
/// works out from the shapes on every run, worked out once. A small product's arithmetic costs less than
/// that working out does.
#[derive(Debug)]
struct Lone {
    a: u16,
    b: u16,
    /// How many inputs the program has: one, if the product is of an input with itself. `a` and `b` are
    /// among them.
    slots: usize,
    /// The operands' shapes, and the bytes of each and of the product.
    keys: [ShapeKey; 2],
    bytes: [usize; 3],
    product: kernels::Product,
}
impl Lone {
    #[allow(clippy::many_single_char_names)] // The matmul names are the mathematics'.
    fn of(slots: &[Shape], stages: &[Stage], numeric: Numeric) -> Option<Self> {
        let [Stage { work, .. }] = stages else { return None };
        let Work::MatMul { a: Value::Slot(a), b: Value::Slot(b), .. } = work else { return None };
        // Every input is an operand, so the operands' shapes are all the shapes a run has to check.
        let read = |slot: usize| slot == *a as usize || slot == *b as usize;
        // A product that reads nothing is all zeros or nothing at all, which `execute` answers.
        if !(0..slots.len()).all(read) || !work.reads_inputs() {
            return None;
        }
        let shapes = [slots[*a as usize], slots[*b as usize]];
        let [Shape::Matrix(m, k), Shape::Matrix(_, n)] = shapes else { return None };
        // What `run_into` executes with, on this host for as long as the program lasts.
        let isa = match numeric {
            Numeric::Strict => Isa::detect(),
            Numeric::Fast => Isa::detect_fast(),
        };
        let product = kernels::Product::new(m, k, n, isa)?;
        let keys = [ShapeKey::of(shapes[0])?, ShapeKey::of(shapes[1])?];
        Some(Self { a: *a, b: *b, slots: slots.len(), keys, bytes: product.bytes(), product })
    }

    /// Runs the product if `inputs` and `out` are what it reads and writes, each lying whole and in
    /// order, and says whether it did. Anything else is for [`Program::execute`] to run or to refuse.
    #[inline(always)]
    fn run(&self, inputs: &[View<'_>], out: &mut [u8]) -> bool {
        if inputs.len() != self.slots || out.len() != self.bytes[2] {
            return false;
        }
        // SAFETY: `of` found both slots among the `slots` inputs there are.
        let (a, b) = unsafe { (inputs.get_unchecked(self.a as usize), inputs.get_unchecked(self.b as usize)) };
        let (Some(a), Some(b)) = (a.whole(self.keys[0]), b.whole(self.keys[1])) else { return false };
        // SAFETY: `whole` gives what all the elements of each key's shape can be read from, which are the
        // product's operands, and `out` has just been found to be as long as the product. It is borrowed
        // mutably, so no input shares a byte with it.
        unsafe { self.product.run(a, b, out.as_mut_ptr().cast()) };
        true
    }
    /// [`Program::run_whole`] for this product.
    #[inline(always)]
    fn run_whole(&self, inputs: &[&[u8]], out: &mut [u8]) -> bool {
        if inputs.len() != self.slots || out.len() != self.bytes[2] {
            return false;
        }
        // SAFETY: as in `run`.
        let (a, b) = unsafe { (inputs.get_unchecked(self.a as usize), inputs.get_unchecked(self.b as usize)) };
        if a.len() != self.bytes[0] || b.len() != self.bytes[1] {
            return false;
        }
        // SAFETY: all three have just been found to be as long as the product's, and `out` is borrowed
        // mutably.
        unsafe { self.product.run(a.as_ptr().cast(), b.as_ptr().cast(), out.as_mut_ptr().cast()) };
        true
    }
}
/// A program that is one elementwise loop over its inputs, each of the output's shape: what
/// [`lone_elementwise`] works out from the views on every run, worked out once. Binding sources that
/// might broadcast or need walking, sizing scratch and charging for it cost a small call ten times
/// its arithmetic, and a program like this needs none of them when its inputs lie whole and in order.
#[derive(Debug)]
struct Direct {
    looped: kernels::DirectLoop,
    /// [`Elementwise::settles`].
    settles: bool,
    /// The output's, and so every input's.
    key: ShapeKey,
    bytes: usize,
    /// The slot each of the loop's slice operands reads, in the order it asks for them.
    reads: [u16; TILE_SOURCES],
    /// How many inputs the program has: the loop reads every one. Each of `reads` is one of them.
    slots: usize,
}
impl Direct {
    fn of(slots: &[Shape], stages: &[Stage], numeric: Numeric) -> Option<Self> {
        let [Stage { work: Work::Elementwise(e), .. }] = stages else { return None };
        // What `run_into` executes with, on this host for as long as the program lasts.
        let isa = match numeric {
            Numeric::Strict => Isa::detect(),
            Numeric::Fast => Isa::detect_fast(),
        };
        let fused = isa == Isa::Fma && !e.fast.is_empty();
        let [tile] = (if fused { &e.fast } else { &e.tiles }).as_slice() else { return None };
        let bytes = e.shape.elements().ok()? * 4;
        let key = ShapeKey::of(e.shape)?;
        if tile.dst != Dst::Output || e.sources.len() > TILE_SOURCES || bytes == 0 {
            return None;
        }
        let mut of_source = [0; TILE_SOURCES];
        for (slot, value) in of_source.iter_mut().zip(&e.sources) {
            let Value::Slot(source) = *value else { return None };
            // A source of another shape broadcasts, which the general path binds.
            if slots[source as usize] != e.shape {
                return None;
            }
            *slot = source;
        }
        let looped = kernels::DirectLoop::new(tile, fused, isa);
        let mut reads = [0; TILE_SOURCES];
        for (read, source) in reads.iter_mut().zip(looped.reads()) {
            let Read::Source(source) = source else { return None };
            *read = of_source[*source as usize];
        }
        // A run checks the views the loop reads and no others, so the loop has to read every input.
        let read = |slot: usize| reads[..looped.reads().len()].iter().any(|read| *read as usize == slot);
        let settles = e.settles;
        (0..slots.len()).all(read).then_some(Self { looped, settles, key, bytes, reads, slots: slots.len() })
    }

    /// Runs the loop if `inputs` and `out` are what it reads and writes, each lying whole and in order,
    /// and says whether it did. Anything else is for [`Program::execute`] to run or to refuse.
    #[inline(always)]
    fn run(&self, inputs: &[View<'_>], out: &mut [u8]) -> bool {
        if inputs.len() != self.slots || out.len() != self.bytes {
            return false;
        }
        let source = |read: usize| {
            // SAFETY: `of` kept only slots below `self.slots`, which `inputs` has just been found to have.
            let view = unsafe { inputs.get_unchecked(self.reads[read] as usize) };
            view.whole(self.key)
        };
        // SAFETY: `whole` gives what all the elements of the key's shape can be read from.
        unsafe { self.run_from(source, out) }
    }
    /// The loop over what `source` gives for each of its operands, with `out` as long as the output.
    ///
    /// # Safety
    ///
    /// All that `source` gives is valid for reading as many bytes as `out` has.
    #[inline(always)]
    unsafe fn run_from(&self, source: impl Fn(usize) -> Option<*const Element>, out: &mut [u8]) -> bool {
        let (out, _) = out.as_chunks_mut::<4>();
        // SAFETY: the caller's, and `out` is borrowed mutably, so no source shares a byte with it.
        let Some(found) = (unsafe { self.looped.run(source, out.as_mut_ptr(), out.len()) }) else { return false };
        if found != 0 && self.settles {
            kernels::settle_each(out);
        }
        true
    }
    /// [`Program::run_whole`] for this loop.
    #[inline(always)]
    fn run_whole(&self, inputs: &[&[u8]], out: &mut [u8]) -> bool {
        if inputs.len() != self.slots || out.len() != self.bytes {
            return false;
        }
        let source = |read: usize| {
            // SAFETY: as in `run`.
            let bytes = unsafe { inputs.get_unchecked(self.reads[read] as usize) };
            (bytes.len() == self.bytes).then_some(bytes.as_ptr().cast::<Element>())
        };
        // SAFETY: every source it gives has been found to be `bytes` long, and so has `out`.
        unsafe { self.run_from(source, out) }
    }
}
/// Where a stage of a small program reads or writes: an input, lying whole and in order, or bytes of
/// the run's arena from an offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Slot(u16),
    Arena(usize),
}
/// An operand of a small program's loop that is one row, one column or one element for every row,
/// column or element of the output: copied from the `unit` bytes at `from` over `bytes` of the arena
/// at `at`, where the loop then reads it whole. A row or an element is copied whole, time after time;
/// a column has each of its elements copied `each` times, once for each column of the output.
#[derive(Clone, Copy, Debug)]
struct Tiled {
    from: Place,
    unit: usize,
    each: usize,
    at: usize,
}
impl Tiled {
    /// `count` elements of it, from `source` on.
    ///
    /// # Safety
    ///
    /// `source` is valid for reading `unit` bytes and `to` for writing `count` elements, a multiple of as
    /// many and `each` times that where `each` is not one, neither in the other.
    #[inline(always)]
    unsafe fn fill(&self, source: *const Element, to: *mut Element, count: usize) {
        let unit = self.unit / 4;
        // SAFETY: the caller's. Each copy is of whole elements inside one unit and one row.
        unsafe {
            if unit == 1 {
                let value = *source;
                for at in 0..count {
                    *to.add(at) = value;
                }
                return;
            }
            if self.each != 1 {
                for nth in 0..unit {
                    let value = *source.add(nth);
                    for at in 0..self.each {
                        *to.add(nth * self.each + at) = value;
                    }
                }
                return;
            }
            let mut row = 0;
            while row < count {
                // By hand: the rows of a small layer are shorter than a call to copy one.
                let mut at = 0;
                while unit - at >= 8 {
                    to.add(row + at).cast::<[u8; 32]>().write(source.add(at).cast::<[u8; 32]>().read());
                    at += 8;
                }
                if unit - at >= 4 {
                    to.add(row + at).cast::<[u8; 16]>().write(source.add(at).cast::<[u8; 16]>().read());
                    at += 4;
                }
                while at < unit {
                    *to.add(row + at) = *source.add(at);
                    at += 1;
                }
                row += unit;
            }
        }
    }
}
/// One loop of an elementwise stage: what it reads, and where it writes unless that is the stage's result.
#[derive(Debug)]
struct Link {
    looped: kernels::DirectLoop,
    reads: [Place; TILE_SOURCES],
    /// Which of `reads` are registers: each chunk uses the same one, and not the next of it.
    held: [bool; TILE_SOURCES],
    to: Option<usize>,
}
/// A stage that takes its operands a row at a time, by number or against another's rows.
#[derive(Debug)]
enum Moved {
    /// The rows that `count` indices name of a table of `rows` rows of `cols` columns.
    Gather { table: Place, indices: Place, count: usize, rows: usize, cols: usize },
    /// `count` updates of `cols` columns added to the rows their indices name, of `rows`, with any NaN in the
    /// sums the one NaN if `settles`.
    Scatter { updates: Place, indices: Place, count: usize, rows: usize, cols: usize, settles: bool },
    /// `split` bytes of `above` and then the rest from `below`.
    Stacked { above: Place, below: Place, split: usize },
    /// The source's `all` bytes from `skip` on, as many as the stage's result has.
    Part { source: Place, skip: usize, all: usize },
    /// The squared distances from `rows` rows to `others`, each of `cols` columns, with any NaN the one NaN if
    /// `settles`.
    Apart { x: Place, y: Place, rows: usize, others: usize, cols: usize, isa: Isa, settles: bool },
}
/// What one stage of a small program does.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // A few to a program, read in order on every run, which a box would scatter.
enum Does {
    /// A product, with `bias` added to each of its rows if there is one.
    Product {
        a: Place,
        b: Place,
        bias: Option<Place>,
        product: kernels::Product,
    },
    /// `count` products, one after another in each place.
    Products {
        a: Place,
        b: Place,
        product: kernels::Product,
        count: usize,
    },
    /// Each of `links` in turn over `chunk` elements at a time, after `tiled` is laid out.
    Loop {
        links: Vec<Link>,
        tiled: Vec<Tiled>,
        chunk: usize,
        /// [`Elementwise::settles`].
        settles: bool,
    },
    /// Each row of the source summed or reduced, or mapped with scratch at `at` in the arena.
    Rows {
        source: Place,
        rows: reduction::Rows,
        at: usize,
    },
    Moved(Moved),
    /// The source's rows as the columns of `shape`.
    Turned {
        source: Place,
        shape: Shape,
    },
}
/// One stage of a small program: what it does, into `bytes` of the arena at `to`, or of an output.
#[derive(Debug)]
struct Staged {
    does: Does,
    to: Option<usize>,
    bytes: usize,
    /// The output the result is written to, where it has no place in the arena.
    out: u16,
    /// The outputs the result is copied to from its place in the arena.
    copies: Vec<u16>,
}
impl Staged {
    /// Whether this is a product or a row operation of inputs alone, into an output.
    fn stays_out_of_the_arena(&self) -> bool {
        let from_input = |place: &Place| matches!(place, Place::Slot(_));
        self.to.is_none()
            && match &self.does {
                Does::Product { a, b, bias, .. } => [a, b].into_iter().chain(bias).all(from_input),
                Does::Rows { source, rows, .. } => from_input(source) && rows.room() == 0,
                Does::Products { .. } | Does::Loop { .. } | Does::Turned { .. } | Does::Moved(_) => false,
            }
    }
}
/// Bytes of an arena given out stage by stage, each range for the stages it is alive in: the lowest
/// offset no range still alive holds, on a cache line.
#[derive(Default)]
struct Layout {
    /// Each range's offset, bytes and last stage.
    ranges: Vec<(usize, usize, usize)>,
    bytes: usize,
}
impl Layout {
    /// A range of `bytes` alive from `stage` to `until`. Stages ask in order, so the ranges alive with
    /// it are those whose last stage has not passed.
    fn place(&mut self, bytes: usize, stage: usize, until: usize) -> usize {
        let bytes = bytes.next_multiple_of(64);
        let mut alive: Vec<(usize, usize)> =
            self.ranges.iter().filter(|range| range.2 >= stage).map(|range| (range.0, range.1)).collect();
        alive.sort_unstable();
        let mut at = 0;
        for (offset, held) in alive {
            if at + bytes <= offset {
                break;
            }
            at = at.max(offset + held);
        }
        self.ranges.push((at, bytes, until));
        self.bytes = self.bytes.max(at + bytes);
        at
    }
}
/// A program of stages that each read their operands whole and in order (a product nothing is packed
/// for, elementwise loops, rows summed, mapped or turned), whose temporaries all fit a few thousand
/// bytes: what [`Program::execute`] works out, allocates and binds for every stage of
/// every run, worked out once. A run charges the most its stages hold at once, as `execute` would
/// have by the time it held it, lays the temporaries out on the stack and calls each stage's kernel.
/// A layer of a small network is such a program, and its arithmetic costs less than three allocations.
#[derive(Debug)]
struct Small {
    steps: Vec<Staged>,
    /// Whether the only step is one that [`Staged::stays_out_of_the_arena`].
    alone: bool,
    /// Each input's shape and bytes.
    inputs: Vec<(ShapeKey, usize)>,
    /// Each output's bytes.
    outs: Vec<usize>,
    /// The output's bytes, if there is one, and otherwise more than any output has.
    bytes: usize,
    /// Bytes of the arena, and the most `execute` would have charged at once.
    arena: usize,
    peak: usize,
}
impl Small {
    #[allow(clippy::too_many_lines)] // One pass over the stages, with what each kind needs beside it.
    #[allow(clippy::many_single_char_names)] // The matmul names are the mathematics'.
    fn of(slots: &[Shape], stages: &[Stage], numeric: Numeric) -> Option<Self> {
        // What `run_into` executes with, on this host for as long as the program lasts.
        let isa = match numeric {
            Numeric::Strict => Isa::detect(),
            Numeric::Fast => Isa::detect_fast(),
        };
        let last = stages.len().checked_sub(1)?;
        // A row number that names no row fails a run at its stage, and an output a stage before it wrote
        // would then not be as it was. `execute` holds every output but the last stage's until nothing
        // more can fail, so such a program is left to it.
        let numbered = |stage: &Stage| matches!(stage.work, Work::Gather { .. } | Work::Scatter { .. });
        let written = stages.iter().position(|stage| !stage.emits.is_empty());
        if written.is_some_and(|first| stages[first + 1..].iter().any(numbered)) {
            return None;
        }
        // The last stage each temporary is alive in: the one `execute` releases it after, or the last.
        let mut until = vec![last; stages.len()];
        for (index, stage) in stages.iter().enumerate() {
            for temp in &stage.release {
                until[*temp as usize] = index;
            }
        }
        let shape_of = |value: Value| match value {
            Value::Slot(slot) => slots[slot as usize],
            Value::Temp(temp) => stages[temp as usize].work.shape(),
        };
        // The stages whose results a later stage reads.
        let mut read_later = vec![false; stages.len()];
        for stage in stages {
            stage.work.sources(|value| {
                if let Value::Temp(temp) = value {
                    read_later[temp as usize] = true;
                }
            });
        }
        let mut layout = Layout::default();
        // Where each stage's result lies in the arena, and the bytes `execute` charges for each: it
        // holds every result but the last stage's in a temporary.
        let mut held: Vec<Option<(usize, usize)>> = vec![None; stages.len()];
        let mut charged = vec![0; stages.len()];
        let mut steps = Vec::new();
        let mut peak = 0;
        for (index, stage) in stages.iter().enumerate() {
            // A stage that reads nothing leaves whatever only it reads unmade, and its own result is
            // not arithmetic: `execute` has both.
            if !stage.live || !stage.work.reads_inputs() {
                return None;
            }
            let bytes = stage.work.shape().elements().ok()? * 4;
            // A result that is one output and that no stage reads is written where it goes. Any other
            // lies in the arena, and each output it is has a copy of it from there.
            let direct = stage.emits.len() == 1 && !read_later[index];
            let to = (!direct).then(|| layout.place(bytes, index, until[index]));
            if let Some(at) = to {
                held[index] = Some((at, bytes));
            }
            if index != last {
                charged[index] = bytes;
            }
            let place = |value: Value| match value {
                Value::Slot(slot) => Some(Place::Slot(slot)),
                Value::Temp(temp) => held[temp as usize].map(|(at, _)| Place::Arena(at)),
            };
            // What `execute` charges for this stage beside its result.
            let mut room = 0;
            // The arena's ranges this stage only reads, and those it writes.
            let (mut reads, mut writes) = (Vec::new(), Vec::new());
            writes.extend(to.map(|at| (at, bytes)));
            let mut reading = |place: Place, bytes: usize| {
                if let Place::Arena(at) = place {
                    reads.push((at, bytes));
                }
                place
            };
            let does = match &stage.work {
                Work::MatMul { a, b, .. } => {
                    let (Shape::Matrix(m, k), Shape::Matrix(_, n)) = (shape_of(*a), shape_of(*b)) else { return None };
                    let product = kernels::Product::new(m, k, n, isa)?;
                    let (a, b) = (reading(place(*a)?, m * k * 4), reading(place(*b)?, k * n * 4));
                    Does::Product { a, b, bias: None, product }
                }
                Work::Elementwise(e) => {
                    let fused = isa == Isa::Fma && !e.fast.is_empty();
                    let tiles = if fused { &e.fast } else { &e.tiles };
                    // The last writes the stage's result, and every other a register some later one reads.
                    if tiles.last()?.dst != Dst::Output {
                        return None;
                    }
                    let (rows, cols) = e.shape.dims();
                    let mut sources = Vec::new();
                    let mut tiled = Vec::new();
                    for value in &e.sources {
                        let from = place(*value)?;
                        let shape = shape_of(*value);
                        let (unit, each) = if shape == e.shape {
                            sources.push(reading(from, bytes));
                            continue;
                        } else if shape.elements().ok()? == 1 {
                            (4, 1)
                        } else if shape.dims() == (1, cols) && rows > 1 {
                            // What `execute` walks into scratch a chunk at a time, and charges for.
                            room += (rows * cols).min(CHUNK) * 4;
                            (cols * 4, 1)
                        } else if shape.dims() == (rows, 1) && cols > 1 {
                            // Walked and charged for as a row is.
                            room += (rows * cols).min(CHUNK) * 4;
                            (rows * 4, cols)
                        } else {
                            return None;
                        };
                        let at = layout.place(bytes, index, index);
                        tiled.push(Tiled { from: reading(from, unit), unit, each, at });
                        writes.push((at, bytes));
                        sources.push(Place::Arena(at));
                    }
                    // A chunk at a time if there are registers to fill, as `execute` does and charges for.
                    let chunk = if e.registers == 0 { bytes / 4 } else { (bytes / 4).min(CHUNK) };
                    room += e.registers * chunk * 4;
                    let registers: Vec<usize> =
                        (0..e.registers).map(|_| layout.place(chunk * 4, index, index)).collect();
                    writes.extend(registers.iter().map(|at| (*at, chunk * 4)));
                    let link = |tile: &Tile| {
                        let looped = kernels::DirectLoop::new(tile, fused, isa);
                        let (mut reads, mut held) = ([Place::Arena(0); TILE_SOURCES], [false; TILE_SOURCES]);
                        for (nth, read) in looped.reads().iter().enumerate() {
                            (reads[nth], held[nth]) = match *read {
                                Read::Source(source) => (sources[source as usize], false),
                                Read::Register(register) => (Place::Arena(registers[register as usize]), true),
                            };
                        }
                        let to = match tile.dst {
                            Dst::Register(register) => Some(registers[register as usize]),
                            Dst::Output => None,
                        };
                        Link { looped, reads, held, to }
                    };
                    Does::Loop { links: tiles.iter().map(link).collect(), tiled, chunk, settles: e.settles }
                }
                Work::SumRows { source, columns, .. } => {
                    let (rows, cols) = shape_of(*source).dims();
                    if cols != *columns {
                        return None;
                    }
                    let source = reading(place(*source)?, rows * cols * 4);
                    Does::Rows { source, rows: reduction::Rows::sums(rows, cols, isa), at: 0 }
                }
                Work::Reduce { source, operation, columns, .. } => {
                    let (rows, cols) = shape_of(*source).dims();
                    if cols != *columns {
                        return None;
                    }
                    let source = reading(place(*source)?, rows * cols * 4);
                    Does::Rows { source, rows: reduction::Rows::reduced(*operation, rows, cols, isa), at: 0 }
                }
                Work::Gather { table, indices, shape, rows } => {
                    let (count, cols) = shape.dims();
                    let table = reading(place(*table)?, rows * cols * 4);
                    let indices = reading(place(*indices)?, count * 4);
                    Does::Moved(Moved::Gather { table, indices, count, rows: *rows, cols })
                }
                Work::Scatter { updates, indices, shape, count } => {
                    let (rows, cols) = shape.dims();
                    let updates = reading(place(*updates)?, count * cols * 4);
                    let indices = reading(place(*indices)?, count * 4);
                    let settles = stage.settles;
                    Does::Moved(Moved::Scatter { updates, indices, count: *count, rows, cols, settles })
                }
                Work::Stack { above, below, over, .. } => {
                    let split = over * shape_of(*above).dims().1 * 4;
                    let above = reading(place(*above)?, split);
                    Does::Moved(Moved::Stacked { above, below: reading(place(*below)?, bytes - split), split })
                }
                Work::Slice { source, shape, first, from } => {
                    let row = shape.dims().1 * 4;
                    let all = from * row;
                    Does::Moved(Moved::Part { source: reading(place(*source)?, all), skip: first * row, all })
                }
                Work::Each { a, b, shape, inner, count } => {
                    let (rows, n) = shape.dims();
                    let (m, k) = (rows / count, *inner);
                    // Sums of no terms, which `execute` fills in: no kernel is asked for them.
                    if k == 0 {
                        return None;
                    }
                    let product = kernels::Product::new(m, k, n, isa)?;
                    let (a, b) = (reading(place(*a)?, rows * k * 4), reading(place(*b)?, count * k * n * 4));
                    Does::Products { a, b, product, count: *count }
                }
                Work::Distances { x, y, shape, cols } => {
                    let (rows, others) = shape.dims();
                    let (x, y) = (reading(place(*x)?, rows * cols * 4), reading(place(*y)?, others * cols * 4));
                    Does::Moved(Moved::Apart { x, y, rows, others, cols: *cols, isa, settles: stage.settles })
                }
                Work::RowMap { source, shape, operation } => {
                    let (rows, cols) = shape.dims();
                    let rows = match *operation {
                        RowMap::Softmax => reduction::Rows::softmax(rows, cols, isa),
                        RowMap::Normalize { epsilon, center } => {
                            reduction::Rows::normalized(rows, cols, (epsilon, center), isa)
                        }
                    };
                    // An f64 for each of a softmax row's columns, as `execute` holds and charges.
                    room += rows.scratch();
                    let scratch = rows.room();
                    let at = if scratch == 0 { 0 } else { layout.place(scratch, index, index) };
                    writes.extend((scratch != 0).then_some((at, scratch)));
                    Does::Rows { source: reading(place(*source)?, bytes), rows, at }
                }
                Work::Transpose { source, shape } => {
                    Does::Turned { source: reading(place(*source)?, bytes), shape: *shape }
                }
            };
            // What `stages` relies on to write the arena: no range a stage writes shares a byte with
            // another it writes or with one it only reads. The layout gives that, and this holds it to it.
            // A register is among those written, and the loops that read it are held apart from the one
            // that writes it where they are bound.
            let apart =
                |one: &(usize, usize), other: &(usize, usize)| one.0 + one.1 <= other.0 || other.0 + other.1 <= one.0;
            let alone = |(nth, written): (usize, &(usize, usize))| {
                reads.iter().all(|read| apart(written, read)) && writes[..nth].iter().all(|other| apart(written, other))
            };
            if !writes.iter().enumerate().all(alone) {
                return None;
            }
            // Every temporary alive in this stage, its own among them, and its scratch.
            let alive = (0..=index).filter(|temp| until[*temp] >= index).map(|temp| charged[temp]);
            peak = peak.max(alive.sum::<usize>() + room);
            // What `stages` takes its pointers into the arena from.
            assert!(reads.iter().chain(&writes).all(|(at, bytes)| at + bytes <= layout.bytes));
            let (out, copies) = if direct { (stage.emits[0], Vec::new()) } else { (0, stage.emits.clone()) };
            let step = Staged { does, to, bytes, out, copies };
            // A bias and a rectifier right after the product they are for are one step with it, unless the
            // product is an output too.
            let layer = match (&stage.work, steps.last()) {
                (Work::Elementwise(e), Some(before))
                    if index > 0 && until[index - 1] == index && stages[index - 1].emits.is_empty() =>
                {
                    let temp = u16::try_from(index - 1).ok()?;
                    Self::layer(e, temp, before, &step, &shape_of, &place, isa)
                }
                _ => None,
            };
            if let Some(layer) = layer {
                steps.pop();
                steps.push(layer);
            } else {
                steps.push(step);
            }
        }
        if layout.bytes > kernels::STACK_SCRATCH {
            return None;
        }
        let whole = |shape: &Shape| Some((ShapeKey::of(*shape)?, shape.elements().ok()? * 4));
        let inputs = slots.iter().map(whole).collect::<Option<Vec<_>>>()?;
        // A layer made into one step leaves the room it was laid out unused.
        let alone = matches!(steps.as_slice(), [step] if step.stays_out_of_the_arena());
        let arena = if alone { 0 } else { layout.bytes };
        let mut outs = vec![0; stages.iter().map(|stage| stage.emits.len()).sum()];
        for stage in stages {
            for which in &stage.emits {
                outs[*which as usize] = stage.work.shape().elements().ok()? * 4;
            }
        }
        let bytes = if let [bytes] = outs.as_slice() { *bytes } else { usize::MAX };
        Some(Self { steps, alone, inputs, outs, bytes, arena, peak })
    }

    /// `before`, the product whose result is temporary `temp`, and `after`, the stage `e` that alone reads
    /// it, as one step, if all `e` does is add a row to each of its rows, rectify it or both.
    fn layer(
        e: &Elementwise,
        temp: u16,
        before: &Staged,
        after: &Staged,
        shape_of: &impl Fn(Value) -> Shape,
        place: &impl Fn(Value) -> Option<Place>,
        isa: Isa,
    ) -> Option<Staged> {
        let Does::Product { a, b, bias: None, product } = &before.does else { return None };
        let [tile] = (if e.fast.is_empty() { &e.tiles } else { &e.fast }).as_slice() else { return None };
        let source = |operand: Operand| match operand {
            Operand::Source(source) => Some(e.sources[source as usize]),
            _ => None,
        };
        let is_product = |value: Value| matches!(value, Value::Temp(read) if read == temp);
        let [first, second, third] = tile.steps;
        let start = source(tile.start)?;
        // The row added, if one is, and what is done after that.
        let (added, then, rest) = match first.op {
            Op::Add => {
                let other = source(first.x)?;
                let row = if is_product(start) { other } else { start };
                if !is_product(if is_product(start) { start } else { other }) || is_product(row) {
                    return None;
                }
                let columns = e.shape.dims().1;
                if shape_of(row).dims() != (1, columns) {
                    return None;
                }
                (Some(place(row)?), second.op, third.op)
            }
            Op::Relu if is_product(start) => (None, Op::Relu, second.op),
            _ => return None,
        };
        let rectified = match (then, rest) {
            (Op::Relu, Op::None) => true,
            (Op::None, Op::None) => false,
            _ => return None,
        };
        // The operands were only promised to lie still until the product was made, and the result's place
        // only to be free of what `e` reads.
        let [scales, factors, _] = product.bytes();
        let apart = |place: &Place, bytes: usize| match (place, after.to) {
            (Place::Arena(at), Some(to)) => at + bytes <= to || to + after.bytes <= *at,
            _ => true,
        };
        if !apart(a, scales) || !apart(b, factors) {
            return None;
        }
        let product = product.layer(rectified, isa)?;
        let does = Does::Product { a: *a, b: *b, bias: added, product };
        Some(Staged { does, to: after.to, bytes: after.bytes, out: after.out, copies: after.copies.clone() })
    }

    /// Runs the stages if `inputs` and `out` are what they read and write, each lying whole and in
    /// order, and says how that went. `None` is for [`Program::execute`] to run or to refuse; an error
    /// is the one it would give, with `out` as it was: nothing is written before the charge.
    #[inline(never)]
    fn run(&self, inputs: &[View<'_>], out: &mut [u8], budget: &Budget) -> Option<Result<()>> {
        if inputs.len() != self.inputs.len() || out.len() != self.bytes {
            return None;
        }
        // Weights packed ahead of time are for the kernels that read them packed, which `execute` chooses.
        if inputs.iter().zip(&self.inputs).any(|(view, (key, _))| view.whole(*key).is_none()) {
            return None;
        }
        // SAFETY: the stages read slots of `self.inputs`, which are as many as `inputs`.
        let head = |slot: usize| unsafe { inputs.get_unchecked(slot) }.start();
        let out: *mut Element = out.as_mut_ptr().cast();
        // SAFETY: each input was just found whole, so all the elements of its shape can be read from its start,
        // and `out` is borrowed mutably, so no input shares a byte with it. It is the one output.
        Some(unsafe { self.run_from(head, |_| out, budget) })
    }
    /// [`Self::run`] for any number of outputs.
    fn run_each(&self, inputs: &[View<'_>], outs: &mut [&mut [u8]], budget: &Budget) -> Option<Result<()>> {
        if let [out] = outs {
            return self.run(inputs, out, budget);
        }
        let sized =
            outs.len() == self.outs.len() && outs.iter().zip(&self.outs).all(|(out, bytes)| out.len() == *bytes);
        if inputs.len() != self.inputs.len() || !sized {
            return None;
        }
        if inputs.iter().zip(&self.inputs).any(|(view, (key, _))| view.whole(*key).is_none()) {
            return None;
        }
        // SAFETY: as in `run`.
        let head = |slot: usize| unsafe { inputs.get_unchecked(slot) }.start();
        let mut out = |which: usize| outs[which].as_mut_ptr().cast();
        // SAFETY: as in `run`, for each output, which was just found to be as long as its shape.
        Some(unsafe { self.run_from(head, &mut out, budget) })
    }
    /// [`Program::run_whole`] for these stages.
    #[inline(never)]
    fn run_whole(&self, inputs: &[&[u8]], out: &mut [u8], budget: &Budget) -> Option<Result<()>> {
        if inputs.len() != self.inputs.len() || out.len() != self.bytes {
            return None;
        }
        if inputs.iter().zip(&self.inputs).any(|(input, (_, bytes))| input.len() != *bytes) {
            return None;
        }
        // SAFETY: as in `run`.
        let head = |slot: usize| unsafe { inputs.get_unchecked(slot) }.as_ptr().cast::<Element>();
        let out: *mut Element = out.as_mut_ptr().cast();
        // SAFETY: each input has just been found to be as long as its shape, and `out`, the one output, is
        // borrowed mutably.
        Some(unsafe { self.run_from(head, |_| out, budget) })
    }
    /// The stages over inputs that each begin where `head` says, into outputs that begin where `out` does.
    ///
    /// # Safety
    ///
    /// What `head` gives for an input is valid for reading its bytes, and what `out` gives for an output for
    /// reading and writing its own, all initialized and none of them in another output or an input.
    #[inline(always)]
    unsafe fn run_from(
        &self,
        head: impl Fn(usize) -> *const Element,
        mut out: impl FnMut(usize) -> *mut Element,
        budget: &Budget,
    ) -> Result<()> {
        let charged = charge(budget, self.peak)?;
        let ran = if self.alone {
            // SAFETY: the caller's, for a program that has no arena.
            unsafe { Self::step(&self.steps[0], &head, out(0), std::ptr::NonNull::dangling().as_ptr()) }
        } else {
            // SAFETY: the caller's.
            unsafe { self.roomy(head, out) }
        };
        drop(charged);
        ran
    }
    /// [`Self::stages`] with an arena, apart for the stages that need none not to save the registers it takes.
    ///
    /// # Safety
    ///
    /// [`Self::run_from`]'s.
    #[inline(never)]
    unsafe fn roomy(
        &self,
        head: impl Fn(usize) -> *const Element,
        out: impl FnMut(usize) -> *mut Element,
    ) -> Result<()> {
        // SAFETY: the caller's, and `with_room` gives what it was asked for.
        kernels::with_room(self.arena, |arena| unsafe { self.stages(head, out, arena) })
    }

    /// Every stage in turn into the outputs, its temporaries in `arena`. No stage that could refuse its data, a
    /// row number that names no row, comes after one that writes an output, so a refusal leaves each as it was.
    ///
    /// Every place a stage reads or writes was laid out by `of`, which kept the stages only after checking,
    /// stage by stage, that each range of the arena is inside it and that none a stage writes (its result,
    /// its registers, its tiled operands and its scratch) shares a byte with another it writes or with one
    /// it reads. A range is read only after the stage, or the part of one, that fills it.
    ///
    /// # Safety
    ///
    /// [`Self::run_from`]'s, and `arena` is valid for `self.arena` bytes from a cache line on.
    #[inline(always)]
    unsafe fn stages(
        &self,
        head: impl Fn(usize) -> *const Element,
        mut out: impl FnMut(usize) -> *mut Element,
        arena: *mut u8,
    ) -> Result<()> {
        for step in &self.steps {
            // SAFETY: the caller's, and the result's place in the arena as laid out.
            unsafe {
                let target: *mut Element =
                    if let Some(at) = step.to { arena.add(at).cast() } else { out(step.out as usize) };
                // The outputs were given initialized. The arena was not, and all but a loop may take their results as
                // slices, which have to be.
                if step.to.is_some() && !matches!(step.does, Does::Loop { .. }) {
                    target.write_bytes(0, step.bytes / 4);
                }
                Self::step(step, &head, target, arena)?;
                for which in &step.copies {
                    out(*which as usize).copy_from_nonoverlapping(target, step.bytes / 4);
                }
            }
        }
        Ok(())
    }
    /// One of [`Self::stages`], into `target`.
    ///
    /// # Safety
    ///
    /// [`Self::stages`]'s, and `target` is where `step` goes.
    #[inline(always)]
    unsafe fn step(
        step: &Staged,
        head: &impl Fn(usize) -> *const Element,
        target: *mut Element,
        arena: *mut u8,
    ) -> Result<()> {
        // SAFETY: the caller's, as laid out.
        let room = |at: usize| unsafe { arena.add(at) };
        let from = |place: Place| match place {
            Place::Slot(slot) => head(slot as usize),
            Place::Arena(at) => room(at).cast_const().cast(),
        };
        // The kinds with loops of their own are apart, for the others not to save the registers those take.
        match &step.does {
            // SAFETY: as laid out, each of the product's size.
            Does::Product { a, b, bias, product } => unsafe {
                product.run_layer(from(*a), from(*b), bias.map_or(std::ptr::null(), from), target);
            },
            Does::Products { a, b, product, count } => {
                let (a, b) = (from(*a), from(*b));
                let [scales, factors, results] = product.bytes().map(|bytes| bytes / 4);
                for nth in 0..*count {
                    // SAFETY: as laid out, `count` of each of the product's sizes.
                    unsafe { product.run(a.add(nth * scales), b.add(nth * factors), target.add(nth * results)) };
                }
            }
            Does::Rows { source, rows, at } => {
                // SAFETY: as laid out, and every range of the arena starts on a cache line.
                #[allow(clippy::cast_ptr_alignment)]
                unsafe {
                    rows.run(from(*source), room(*at).cast::<f64>(), target);
                }
            }
            Does::Loop { links, tiled, chunk, settles } => {
                let count = step.bytes / 4;
                for tile in tiled {
                    // SAFETY: as laid out: the copies are as long as the stage's result.
                    unsafe { tile.fill(from(tile.from), room(tile.at).cast(), count) };
                }
                // SAFETY: as laid out.
                unsafe { Self::links(links, (*chunk, count, *settles), &from, target, arena) };
            }
            // SAFETY: as laid out.
            Does::Turned { source, shape } => unsafe { Self::turn(from(*source), *shape, target, step.bytes) },
            // SAFETY: as laid out.
            Does::Moved(moved) => return unsafe { Self::moved(moved, &from, target, step.bytes) },
        }
        Ok(())
    }
    /// `moved` into the `bytes` from `target` on.
    ///
    /// # Safety
    ///
    /// [`Self::step`]'s, for a stage that does it, and `target` is initialized.
    #[inline(never)]
    unsafe fn moved(
        moved: &Moved,
        from: &impl Fn(Place) -> *const Element,
        target: *mut Element,
        bytes: usize,
    ) -> Result<()> {
        // SAFETY: the caller's, for as many bytes as the stage was laid out to read there: no place it reads
        // shares one with its result.
        let read = |place: Place, bytes: usize| unsafe { std::slice::from_raw_parts(from(place), bytes / 4) };
        // SAFETY: the caller's.
        let target = unsafe { std::slice::from_raw_parts_mut(target, bytes / 4) };
        match *moved {
            Moved::Gather { table, indices, count, rows, cols } => {
                let (table, indices) = (read(table, rows * cols * 4), read(indices, count * 4));
                let row = |row: usize, out: &mut [Element]| out.copy_from_slice(&table[row * cols..][..cols]);
                gather::gather(|n| f32::from_le_bytes(indices[n]), count, rows, cols, row, target)?;
            }
            Moved::Scatter { updates, indices, count, rows, cols, settles } => {
                let (updates, indices) = (read(updates, count * cols * 4), read(indices, count * 4));
                let add = |n: usize, sums: &mut [Element]| gather::add_row(sums, &updates[n * cols..][..cols]);
                gather::scatter_add(|n| f32::from_le_bytes(indices[n]), count, rows, cols, add, target)?;
                if settles {
                    kernels::settle(target);
                }
            }
            Moved::Stacked { above, below, split } => {
                let (first, second) = target.split_at_mut(split / 4);
                first.copy_from_slice(read(above, split));
                second.copy_from_slice(read(below, bytes - split));
            }
            Moved::Part { source, skip, all } => {
                target.copy_from_slice(&read(source, all)[skip / 4..][..bytes / 4]);
            }
            Moved::Apart { x, y, rows, others, cols, isa, settles } => {
                let (x, y) = (read(x, rows * cols * 4), read(y, others * cols * 4));
                distance::squared_distances(x, y, cols, target, isa);
                if settles {
                    kernels::settle(target);
                }
            }
        }
        Ok(())
    }
    /// Each of `links` in turn over `chunk` elements at a time, until `target` has its `count`, with any NaN
    /// among those the one NaN if `settles`.
    ///
    /// # Safety
    ///
    /// [`Self::stages`]'s, for a stage it has.
    #[inline(never)]
    unsafe fn links(
        links: &[Link],
        (chunk, count, settles): (usize, usize, bool),
        from: &impl Fn(Place) -> *const Element,
        target: *mut Element,
        arena: *mut u8,
    ) {
        let mut first = 0;
        while first < count {
            let n = chunk.min(count - first);
            // SAFETY: `first` is inside the result, and so inside every operand but a register.
            let into = unsafe { target.add(first) };
            let mut found = 0;
            for link in links {
                let source = |read: usize| {
                    let start = from(link.reads[read]);
                    // SAFETY: as for `into`.
                    Some(if link.held[read] { start } else { unsafe { start.add(first) } })
                };
                // SAFETY: as laid out, and every range of the arena starts on a cache line.
                let to = link.to.map_or(into, |at| unsafe { arena.add(at) }.cast());
                // SAFETY: as laid out: `n` elements from each, a register having `chunk`.
                found |= unsafe { link.looped.run(source, to, n) }.expect("every operand has a place");
            }
            if found != 0 && settles {
                // SAFETY: the `n` elements from `into` on, which the last loop just wrote.
                kernels::settle_each(unsafe { std::slice::from_raw_parts_mut(into, n) });
            }
            first += n;
        }
    }
    /// The rows of `source` as the columns of `shape`, into `target`.
    ///
    /// # Safety
    ///
    /// `source` is valid for reading `bytes`, the matrix's, and `target` for writing them, none in the other.
    #[inline(never)]
    unsafe fn turn(source: *const Element, shape: Shape, target: *mut Element, bytes: usize) {
        // SAFETY: the caller's.
        let (source, target) = unsafe {
            (
                std::slice::from_raw_parts(source.cast::<u8>(), bytes),
                std::slice::from_raw_parts_mut(target.cast::<u8>(), bytes),
            )
        };
        // The source lies by its own rows, which are this shape's columns.
        let strides = [4, shape.dims().0 * 4];
        Source::bind(View::lying(source, shape, 0, strides), shape).materialize(target);
    }
}
/// What a program keeps of how its runs go, where one kind of work is all it is.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // One to a program and read on every run, which a box would add a load to.
enum Route {
    /// Nothing: [`Program::execute`] works it out on every run.
    General,
    Product(Lone),
    Loop(Direct),
    Stages(Small),
}
impl Route {
    fn of(slots: &[Shape], stages: &[Stage], numeric: Numeric) -> Self {
        // One stage is one output, unless that output is asked for more than once.
        let once = stages.iter().map(|stage| stage.emits.len()).sum::<usize>() == 1;
        if once && let Some(lone) = Lone::of(slots, stages, numeric) {
            return Self::Product(lone);
        }
        if once && let Some(direct) = Direct::of(slots, stages, numeric) {
            return Self::Loop(direct);
        }
        Small::of(slots, stages, numeric).map_or(Self::General, Self::Stages)
    }

    /// Runs the program by what it kept, if `inputs` and `outs` are what that reads and writes, and
    /// says how that went: `None` if it did not run, and otherwise what [`Program::execute`] would have
    /// answered.
    fn run(&self, inputs: &[View<'_>], outs: &mut [&mut [u8]], budget: &Budget) -> Option<Result<()>> {
        match (self, outs) {
            (Self::Product(lone), [out]) => lone.run(inputs, out).then_some(Ok(())),
            (Self::Loop(direct), [out]) => direct.run(inputs, out).then_some(Ok(())),
            (Self::Stages(small), outs) => small.run_each(inputs, outs, budget),
            _ => None,
        }
    }
}

/// The validated, reusable computation.
#[derive(Debug)]
pub struct Program {
    _lease: Lease,
    pub(crate) steps: Vec<Step>,
    pub(crate) slots: Vec<Shape>,
    /// The step each output is, in the order they were asked for: what the reference interpreter gives.
    pub(crate) roots: Vec<usize>,
    /// Each output's shape, in that order.
    outputs: Vec<Shape>,
    stages: Vec<Stage>,
    numeric: Numeric,
    route: Route,
    /// Whether a stage is large enough for [`Self::execute`] to share among workers, were enough lent.
    /// A program with none runs one thread's way whatever is lent, which is where its route is.
    shares: bool,
}

/// What a program promises numerically. Chosen at compile time, never implied. The specification is
/// `content/docs/compute-numerics.md`, "The numbers of @dream/compute"; this is a summary of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Numeric {
    /// The one result the specification defines: every add and multiply rounds to f32 separately, in a
    /// defined order, and every NaN that is computed is `0x7fc00000`. The same bits on every CPU.
    #[default]
    Strict,
    /// `a * b + c` may round once, where the host has FMA, and a long dot product may add in lanes
    /// rather than in order. Faster, but results then depend on whether the host has FMA, on how the
    /// plan was tiled and on whether weights were prepared. NaN is as in `Strict`.
    ///
    /// For finite inputs, a sum of `k` products is within `g * A + (1 + g) * k * 2^-150` of the exact
    /// one in either mode, where `A` is the exact `sum(|a[i] * b[i]|)`, `g = k * u / (1 - k * u)` and
    /// `u = 2^-24`, provided `(1 + g) * (A + k * 2^-150)` is at most `f32::MAX`. The error is absolute,
    /// and cancellation can make it large relative to the result. Past the condition partial sums can
    /// overflow, and the result is whatever this mode's order gives: a number, an infinity or NaN.
    Fast,
}

/// One node as an elementwise stage sees it.
#[derive(Clone, Copy)]
enum Planned {
    Constant(f32),
    Register(u16),
    Source(Value),
}

/// Whether `operand` reads register `r`.
fn reads(operand: Operand, r: u16) -> bool {
    matches!(operand, Operand::Register(other) if other == r)
}

/// The tile for a run of `value * x + constant` beginning at `code[index]`, with the same `x` throughout
/// and nothing else reading a value between, and how many kernels it covers.
fn horner(code: &[Kernel], uses: &[usize], index: usize) -> Option<(Tile, usize)> {
    let same = |a: Operand, b: Operand| match (a, b) {
        (Operand::Register(a), Operand::Register(b)) | (Operand::Source(a), Operand::Source(b)) => a == b,
        _ => false,
    };
    let first = code.get(index).filter(|kernel| kernel.kind == Kind::Mul)?;
    let attempt = |start: Operand, x: Operand| {
        let (mut value, mut at, mut degree, mut dst) = (start, index, 0, first.dst);
        let mut coefficients = [0.0; MOST_DEGREE];
        while degree < MOST_DEGREE
            && let Some([mul, add]) = code.get(at..at + 2)
            && mul.kind == Kind::Mul
            && add.kind == Kind::Add
            // Later multiplications read the running value, and the first reads the start.
            && ((at == index) || (same(mul.a, value) && same(mul.b, x)) || (same(mul.b, value) && same(mul.a, x)))
            && let Dst::Register(product) = mul.dst
            && uses[product as usize] == 1
            && let (Operand::Register(read), Operand::Constant(constant))
            | (Operand::Constant(constant), Operand::Register(read)) = (add.a, add.b)
            && read == product
        {
            coefficients[degree] = constant;
            degree += 1;
            at += 2;
            dst = add.dst;
            let Dst::Register(sum) = add.dst else { break };
            if uses[sum as usize] != 1 || reads(x, sum) {
                break;
            }
            value = Operand::Register(sum);
        }
        let steps = [TileStep { op: Op::Horner, x, y: Operand::Constant(0.0) }, NO_STEP, NO_STEP];
        (Tile { dst, start, steps, coefficients, degree, rectified: false }, at - index)
    };
    let (one, other) = (attempt(first.a, first.b), attempt(first.b, first.a));
    let best = if other.0.degree > one.0.degree { other } else { one };
    (best.0.degree >= LEAST_DEGREE).then_some(best)
}

/// The start and leading step with which a Horner tile can take in `before`, if that is one
/// multiplication and one addition whose result only the Horner tile's start reads.
fn lead(before: &Tile, horner: &Tile, uses: &[usize]) -> Option<(Operand, TileStep)> {
    let Dst::Register(r) = before.dst else { return None };
    if uses[r as usize] != 1 || !reads(horner.start, r) {
        return None;
    }
    let [first, second, third] = before.steps;
    let lead = match (first.op, second.op, third.op) {
        (Op::MulAdd, Op::None, _) => first,
        (Op::Mul, Op::Add, Op::None) => TileStep { op: Op::MulAdd, x: first.x, y: second.x },
        _ => return None,
    };
    Some((before.start, lead))
}

/// The sum of two products at `index`, with one more step and a rectifier if they follow, and how many
/// kernels that covers. The second product fuses with the addition in `Numeric::Fast`, as it does in an
/// ordinary tile.
fn products(code: &[Kernel], uses: &[usize], index: usize, numeric: Numeric) -> Option<(Tile, usize)> {
    let [first, second, sum] = code.get(index..index + 3)? else { return None };
    let (Dst::Register(one), Dst::Register(two)) = (first.dst, second.dst) else { return None };
    let kinds = (first.kind, second.kind, sum.kind) == (Kind::Mul, Kind::Mul, Kind::Add);
    let sums = (reads(sum.a, one) && reads(sum.b, two)) || (reads(sum.a, two) && reads(sum.b, one));
    if !kinds || !sums || uses[one as usize] != 1 || uses[two as usize] != 1 {
        return None;
    }
    let (mut dst, mut at) = (sum.dst, index + 3);
    // The next kernel, and what else it reads, if it continues from the value so far and nothing else
    // reads that.
    let next = |dst: Dst, at: usize| -> Option<(&Kernel, Operand)> {
        let Dst::Register(r) = dst else { return None };
        let joins = |kernel: &&Kernel| kernel.kind != Kind::Copy && !kernel.kind.alone() && uses[r as usize] == 1;
        let kernel = code.get(at).filter(joins)?;
        let binary = kernel.kind != Kind::Relu;
        match (reads(kernel.a, r), binary && reads(kernel.b, r)) {
            (true, false) => Some((kernel, if binary { kernel.b } else { Operand::Constant(0.0) })),
            (false, true) => Some((kernel, kernel.a)),
            _ => None,
        }
    };
    let mut third = NO_STEP;
    if horner(code, uses, at).is_none()
        && let Some((kernel, x)) = next(dst, at)
        && kernel.kind != Kind::Relu
    {
        let op = if kernel.kind == Kind::Add { Op::Add } else { Op::Mul };
        third = TileStep { op, x, y: Operand::Constant(0.0) };
        (dst, at) = (kernel.dst, at + 1);
        if numeric == Numeric::Fast
            && op == Op::Mul
            && let Some((kernel, y)) = next(dst, at)
            && kernel.kind == Kind::Add
        {
            third = TileStep { op: Op::MulAdd, x, y };
            (dst, at) = (kernel.dst, at + 1);
        }
    }
    let mut rectified = false;
    if let Some((kernel, _)) = next(dst, at)
        && kernel.kind == Kind::Relu
    {
        rectified = true;
        (dst, at) = (kernel.dst, at + 1);
    }
    let steps = [
        TileStep { op: Op::Mul, x: first.b, y: Operand::Constant(0.0) },
        TileStep { op: Op::AddMul, x: second.a, y: second.b },
        third,
    ];
    let tile = Tile { dst, start: first.a, steps, coefficients: [0.0; MOST_DEGREE], degree: 0, rectified };
    Some((tile, at - index))
}

/// Merges single-operation kernels into tiles wherever one kernel's only reader is the next one.
/// Add and multiply commute, except for the payload of a NaN, which [`kernels::settle`] replaces.
fn tile(code: &[Kernel], numeric: Numeric) -> Vec<Tile> {
    let limit = if numeric == Numeric::Fast { FAST_TILE_STEPS } else { TILE_STEPS };
    let binary = |kernel: &Kernel| matches!(kernel.kind, Kind::Add | Kind::Mul);
    let op = |kernel: &Kernel| kernel.kind.op();
    // Each value is one virtual register here, so its reader count decides whether it can merge. An
    // operand a kind does not read is a constant.
    let mut uses = vec![0usize; code.len()];
    for kernel in code {
        for operand in [kernel.a, kernel.b, kernel.c] {
            if let Operand::Register(r) = operand {
                uses[r as usize] += 1;
            }
        }
    }
    let mut tiles = Vec::with_capacity(code.len());
    let mut index = 0;
    while index < code.len() {
        if let Some((mut tile, covered)) = horner(code, &uses, index) {
            if let Some((start, lead)) = tiles.last().and_then(|before| lead(before, &tile, &uses)) {
                tiles.pop();
                tile.start = start;
                tile.steps[1] = lead;
            }
            tiles.push(tile);
            index += covered;
            continue;
        }
        if let Some((tile, covered)) = products(code, &uses, index, numeric) {
            tiles.push(tile);
            index += covered;
            continue;
        }
        let first = code[index];
        let mut dst = first.dst;
        if first.kind.alone() {
            let steps = [TileStep { op: op(&first), x: first.b, y: first.c }, NO_STEP, NO_STEP];
            tiles.push(Tile {
                dst,
                start: first.a,
                steps,
                coefficients: [0.0; MOST_DEGREE],
                degree: 0,
                rectified: false,
            });
            index += 1;
            continue;
        }
        let mut steps: Vec<TileStep> = Vec::with_capacity(TILE_STEPS);
        if first.kind != Kind::Copy {
            steps.push(TileStep {
                op: op(&first),
                x: if binary(&first) { first.b } else { Operand::Constant(0.0) },
                y: Operand::Constant(0.0),
            });
        }
        while let (Dst::Register(r), Some(next)) = (dst, code.get(index + 1)) {
            if next.kind == Kind::Copy || next.kind.alone() {
                break;
            }
            // The next kernel must read the running value exactly once, and nothing after it may
            // read that value before the register is written again.
            let other = match (reads(next.a, r), binary(next) && reads(next.b, r)) {
                (true, false) => next.b,
                (false, true) => next.a,
                _ => break,
            };
            if uses[r as usize] != 1 || horner(code, &uses, index + 1).is_some() {
                break;
            }
            // A multiply followed by its add fuses, only when asked for.
            let fuses = numeric == Numeric::Fast
                && next.kind == Kind::Add
                && steps.last().is_some_and(|step| step.op == Op::Mul);
            if !fuses && steps.len() == limit {
                break;
            }
            if fuses {
                let last = steps.last_mut().expect("checked above");
                *last = TileStep { op: Op::MulAdd, x: last.x, y: other };
            } else {
                steps.push(TileStep {
                    op: op(next),
                    x: if binary(next) { other } else { Operand::Constant(0.0) },
                    y: Operand::Constant(0.0),
                });
            }
            dst = next.dst;
            index += 1;
        }
        let mut array = [NO_STEP; TILE_STEPS];
        array[..steps.len()].copy_from_slice(&steps);
        tiles.push(Tile {
            dst,
            start: first.a,
            steps: array,
            coefficients: [0.0; MOST_DEGREE],
            degree: 0,
            rectified: false,
        });
        index += 1;
    }
    tiles
}

/// Assigns physical registers to tiled virtual ones, reusing each after its last reader. A
/// destination is chosen before its operands retire, so it is never one of them.
fn allocate(tiles: &mut [Tile]) -> usize {
    let mut last_read = std::collections::HashMap::new();
    for (index, tile) in tiles.iter().enumerate() {
        for operand in operands(tile) {
            if let Operand::Register(r) = operand {
                last_read.insert(r, index);
            }
        }
    }
    let mut physical = std::collections::HashMap::new();
    let mut free: Vec<u16> = Vec::new();
    let mut count = 0usize;
    let rename = |operand: &mut Operand, physical: &std::collections::HashMap<u16, u16>| {
        if let Operand::Register(r) = operand {
            *r = physical[r];
        }
    };
    for (index, tile) in tiles.iter_mut().enumerate() {
        let retiring: Vec<u16> =
            operands(tile).filter_map(|o| if let Operand::Register(r) = o { Some(r) } else { None }).collect();
        rename(&mut tile.start, &physical);
        for step in &mut tile.steps {
            rename(&mut step.x, &physical);
            rename(&mut step.y, &physical);
        }
        if let Dst::Register(virtual_register) = tile.dst {
            let chosen = free.pop().unwrap_or_else(|| {
                count += 1;
                u16::try_from(count - 1).expect("bounded by MAX_NODES")
            });
            physical.insert(virtual_register, chosen);
            tile.dst = Dst::Register(chosen);
        }
        for r in retiring {
            if last_read[&r] == index && !free.contains(&physical[&r]) {
                free.push(physical[&r]);
            }
        }
    }
    count
}
fn operands(tile: &Tile) -> impl Iterator<Item = Operand> + '_ {
    std::iter::once(tile.start).chain(tile.steps.iter().flat_map(|step| [step.x, step.y]))
}

/// What an elementwise instruction gives for constant operands, `None` unless every one it reads is
/// given: the very f32 operation the kernel would perform.
fn folded(op: Instruction, given: [Option<f32>; 3]) -> Option<f32> {
    Some(match (op, given) {
        (Instruction::Add(..), [Some(a), Some(b), _]) => a + b,
        (Instruction::Mul(..), [Some(a), Some(b), _]) => a * b,
        (Instruction::Relu(_), [Some(value), ..]) => {
            if value <= 0.0 {
                0.0
            } else {
                value
            }
        }
        (Instruction::Pair(operation, ..), [Some(a), Some(b), _]) => operation.of(a, b),
        (Instruction::Map(operation, _), [Some(value), ..]) => operation.of(value),
        (Instruction::Clamp(_, least, most), [Some(value), ..]) => math::clamp(value, least, most),
        (Instruction::Keep(..), [Some(value), Some(condition), Some(other)]) => math::keep(value, condition, other),
        _ => return None,
    })
}

/// Plans one materialized elementwise root over the steps it needs.
#[allow(clippy::too_many_lines)] // One linear pass over the nodes; splitting it hides the invariants.
fn plan_elementwise(steps: &[Step], root: usize, boundary: &[Option<Value>], numeric: Numeric) -> Elementwise {
    // Which nodes this stage computes, and each one's last reader, in topological order.
    let mut needed = vec![false; root + 1];
    needed[root] = true;
    for id in (0..=root).rev() {
        if !needed[id] || (id != root && boundary[id].is_some()) {
            continue;
        }
        for operand in steps[id].op.reads().into_iter().flatten() {
            needed[operand] = true;
        }
    }
    let mut planned: Vec<Option<Planned>> = vec![None; root + 1];
    let mut sources: Vec<Value> = Vec::new();
    let mut code = Vec::new();
    let mut virtual_registers = 0u16;
    for id in 0..=root {
        if !needed[id] {
            continue;
        }
        let constant = |p: Option<Planned>| match p {
            Some(Planned::Constant(v)) => Some(v),
            _ => None,
        };
        if let Instruction::Constant(v) = steps[id].op {
            planned[id] = Some(Planned::Constant(v));
            continue;
        }
        let [Some(first), second, third] = steps[id].op.reads() else {
            let value = boundary[id].expect("slots and matmuls are materialized");
            planned[id] = Some(Planned::Source(value));
            continue;
        };
        if id != root
            && let Some(value) = boundary[id]
        {
            planned[id] = Some(Planned::Source(value));
            continue;
        }
        let [second, third] = [second, third].map(|read| read.map(|read| planned[read].expect("topological")));
        let first = planned[first].expect("topological");
        if let Some(value) = folded(steps[id].op, [Some(first), second, third].map(constant)) {
            planned[id] = Some(Planned::Constant(value));
            continue;
        }
        let mut operand = |p: Planned| match p {
            Planned::Constant(v) => Operand::Constant(v),
            Planned::Register(r) => Operand::Register(r),
            Planned::Source(value) => {
                let index = sources.iter().position(|s| match (*s, value) {
                    (Value::Slot(x), Value::Slot(y)) | (Value::Temp(x), Value::Temp(y)) => x == y,
                    _ => false,
                });
                Operand::Source(
                    u16::try_from(index.unwrap_or_else(|| {
                        sources.push(value);
                        sources.len() - 1
                    }))
                    .expect("bounded by MAX_NODES"),
                )
            }
        };
        let a_operand = operand(first);
        let mut b_operand = second.map_or(Operand::Constant(0.0), &mut operand);
        let mut c_operand = third.map_or(Operand::Constant(0.0), &mut operand);
        let dst = if id == root {
            Dst::Output
        } else {
            virtual_registers += 1;
            Dst::Register(virtual_registers - 1)
        };
        let kind = match steps[id].op {
            Instruction::Add(..) => Kind::Add,
            Instruction::Mul(..) => Kind::Mul,
            // Taking a constant away is adding its negation, bit for bit, and an addition joins a tile.
            Instruction::Pair(Pair::Sub, ..) if let Operand::Constant(taken) = b_operand => {
                b_operand = Operand::Constant(-taken);
                Kind::Add
            }
            Instruction::Pair(operation, ..) => Kind::Pair(operation),
            Instruction::Map(operation, _) => Kind::Map(operation),
            Instruction::Clamp(_, least, most) => {
                (b_operand, c_operand) = (Operand::Constant(least), Operand::Constant(most));
                Kind::Clamp
            }
            Instruction::Keep(..) => Kind::Keep,
            _ => Kind::Relu,
        };
        code.push(Kernel { kind, dst, a: a_operand, b: b_operand, c: c_operand });
        if let Dst::Register(r) = dst {
            planned[id] = Some(Planned::Register(r));
        }
    }
    // A root that is itself a constant, a folded expression or an input still fills the output.
    if code.last().is_none_or(|kernel| kernel.dst != Dst::Output) {
        let a = match planned[root].expect("root is planned") {
            Planned::Constant(v) => Operand::Constant(v),
            Planned::Source(value) => {
                sources.push(value);
                Operand::Source(u16::try_from(sources.len() - 1).expect("bounded by MAX_NODES"))
            }
            Planned::Register(r) => Operand::Register(r),
        };
        code.push(Kernel {
            kind: Kind::Copy,
            dst: Dst::Output,
            a,
            b: Operand::Constant(0.0),
            c: Operand::Constant(0.0),
        });
    }
    let mut tiles = tile(&code, Numeric::Strict);
    let mut registers = allocate(&mut tiles);
    let mut fast = if numeric == Numeric::Fast { tile(&code, Numeric::Fast) } else { Vec::new() };
    registers = registers.max(allocate(&mut fast));
    Elementwise { shape: steps[root].shape, sources, tiles, fast, registers, operations: code.len(), settles: false }
}

impl Program {
    #[allow(clippy::too_many_lines)] // Linear passes over one plan; each depends on the one before.
    pub(crate) fn plan(
        steps: Vec<Step>,
        roots: Vec<usize>,
        lease: Lease,
        numeric: Numeric,
        work_limit: usize,
    ) -> Result<Self> {
        // The steps that are outputs. The last of them is one: a step is there for an output to read.
        let mut given = vec![false; steps.len()];
        for root in &roots {
            given[*root] = true;
        }
        assert!(given.last().is_some_and(|last| *last), "the last step is an output");
        // The signature: dense slot ids, one shape each.
        let mut slots: Vec<Option<Shape>> = Vec::new();
        for step in &steps {
            if let Instruction::Slot(id) = step.op {
                if slots.len() <= id {
                    slots.resize(id + 1, None);
                }
                if slots[id].is_some_and(|shape| shape != step.shape) {
                    return Err(error("conflicting slot types"));
                }
                slots[id] = Some(step.shape);
            }
        }
        let slots: Vec<Shape> =
            slots.into_iter().collect::<Option<_>>().ok_or_else(|| error("slot ids must be dense"))?;
        let materialized = materialization_boundaries(&steps, &given);
        let mut boundary: Vec<Option<Value>> = vec![None; steps.len()];
        let mut stages = Vec::new();
        let mut temps = 0u16;
        for id in 0..steps.len() {
            if let Instruction::Slot(slot) = steps[id].op {
                boundary[id] = Some(Value::Slot(u16::try_from(slot).expect("bounded by MAX_NODES")));
                if !given[id] {
                    continue;
                }
            } else if !materialized[id] {
                continue;
            }
            let work = if let Instruction::Normalize(a, epsilon, center) = steps[id].op {
                Work::RowMap {
                    source: boundary[a].expect("operand materialized"),
                    shape: steps[id].shape,
                    operation: RowMap::Normalize { epsilon, center },
                }
            } else if let Instruction::Softmax(a) = steps[id].op {
                Work::RowMap {
                    source: boundary[a].expect("operand materialized"),
                    shape: steps[id].shape,
                    operation: RowMap::Softmax,
                }
            } else if let Instruction::Transpose(a) = steps[id].op {
                Work::Transpose { source: boundary[a].expect("operand materialized"), shape: steps[id].shape }
            } else if let Instruction::SumRows(a) = steps[id].op {
                Work::SumRows {
                    source: boundary[a].expect("operand materialized"),
                    shape: steps[id].shape,
                    columns: steps[a].shape.dims().1,
                }
            } else if let Instruction::Gather(table, indices) = steps[id].op {
                Work::Gather {
                    table: boundary[table].expect("operand materialized"),
                    indices: boundary[indices].expect("operand materialized"),
                    shape: steps[id].shape,
                    rows: steps[table].shape.dims().0,
                }
            } else if let Instruction::ScatterAdd(updates, indices) = steps[id].op {
                Work::Scatter {
                    updates: boundary[updates].expect("operand materialized"),
                    indices: boundary[indices].expect("operand materialized"),
                    shape: steps[id].shape,
                    count: steps[updates].shape.dims().0,
                }
            } else if let Instruction::ConcatRows(above, below) = steps[id].op {
                Work::Stack {
                    above: boundary[above].expect("operand materialized"),
                    below: boundary[below].expect("operand materialized"),
                    shape: steps[id].shape,
                    over: steps[above].shape.dims().0,
                }
            } else if let Instruction::SliceRows(a, first) = steps[id].op {
                Work::Slice {
                    source: boundary[a].expect("operand materialized"),
                    shape: steps[id].shape,
                    first,
                    from: steps[a].shape.dims().0,
                }
            } else if let Instruction::MatMulEach(a, b, count) = steps[id].op {
                Work::Each {
                    a: boundary[a].expect("operand materialized"),
                    b: boundary[b].expect("operand materialized"),
                    shape: steps[id].shape,
                    inner: steps[a].shape.dims().1,
                    count,
                }
            } else if let Instruction::Distances(a, b) = steps[id].op {
                Work::Distances {
                    x: boundary[a].expect("operand materialized"),
                    y: boundary[b].expect("operand materialized"),
                    shape: steps[id].shape,
                    cols: steps[a].shape.dims().1,
                }
            } else if let Instruction::Reduce(operation, a) = steps[id].op {
                Work::Reduce {
                    source: boundary[a].expect("operand materialized"),
                    shape: steps[id].shape,
                    operation,
                    columns: steps[a].shape.dims().1,
                }
            } else if let Instruction::MatMul(a, b) = steps[id].op {
                Work::MatMul {
                    a: boundary[a].expect("operand materialized first"),
                    b: boundary[b].expect("operand materialized first"),
                    shape: steps[id].shape,
                    inner: steps[a].shape.dims().1,
                }
            } else {
                Work::Elementwise(plan_elementwise(&steps, id, &boundary, numeric))
            };
            // An input that is an output is copied to it, and what reads the input still does.
            if !matches!(steps[id].op, Instruction::Slot(_)) {
                boundary[id] = Some(Value::Temp(temps));
            }
            temps += 1;
            // Until the stages that read it are known, this says only whether it computes.
            let settles = match &work {
                Work::Transpose { .. } | Work::Gather { .. } | Work::Stack { .. } | Work::Slice { .. } => false,
                // Its kernels give the one NaN themselves, and never another.
                Work::RowMap { .. } => false,
                Work::Elementwise(_) => !matches!(steps[id].op, Instruction::Slot(_)),
                Work::MatMul { .. }
                | Work::SumRows { .. }
                | Work::Reduce { .. }
                | Work::Scatter { .. }
                | Work::Each { .. }
                | Work::Distances { .. } => true,
            };
            let position =
                |(nth, root): (usize, &usize)| (*root == id).then(|| u16::try_from(nth).expect("bounded by MAX_NODES"));
            let emits = if given[id] { roots.iter().enumerate().filter_map(position).collect() } else { Vec::new() };
            stages.push(Stage { work, release: Vec::new(), live: false, emits, settles });
        }
        // A temporary's number is its stage's index. Stages only read earlier ones, so one backward
        // pass finds everything an output depends on. Input validation is independent of this:
        // `check` holds every slot to its shape, read or not.
        let last = stages.len() - 1;
        for stage in &mut stages {
            stage.live = !stage.emits.is_empty();
        }
        for index in (0..=last).rev() {
            if stages[index].live && stages[index].work.reads_inputs() {
                let mut read = Vec::new();
                stages[index].work.sources(|value| {
                    if let Value::Temp(t) = value {
                        read.push(t as usize);
                    }
                });
                for t in read {
                    stages[t].live = true;
                }
            }
        }
        // Only the caller and the stages that move elements can tell one NaN from another.
        let mut seen: Vec<bool> = stages.iter().map(|stage| !stage.emits.is_empty()).collect();
        for stage in &stages {
            let moved = match stage.work {
                Work::Transpose { source, .. } | Work::Slice { source, .. } => [Some(source), None],
                // A gather's numbers are read and never copied.
                Work::Gather { table, .. } => [Some(table), None],
                Work::Stack { above, below, .. } => [Some(above), Some(below)],
                _ => [None; 2],
            };
            for value in moved.into_iter().flatten() {
                if let Value::Temp(t) = value {
                    seen[t as usize] = true;
                }
            }
        }
        for (stage, seen) in stages.iter_mut().zip(seen) {
            stage.settles &= seen;
            if let Work::Elementwise(e) = &mut stage.work {
                e.settles = stage.settles;
            }
        }
        // Bound the work one invocation may perform, from what the stages actually execute.
        let mut total = 0usize;
        for stage in stages.iter().filter(|stage| stage.live) {
            let (shape, factor) = match &stage.work {
                Work::Elementwise(e) => (e.shape, e.operations),
                Work::RowMap { shape, .. } => (*shape, 6),
                Work::Transpose { shape, .. } => (*shape, 1),
                Work::SumRows { shape, columns, .. } => (*shape, *columns),
                // Each of the row's columns once for each column kept, and six times over where each
                // is exponentiated, as a softmax counts its own.
                Work::Reduce { shape, operation: Reduce::LogSumExp, columns, .. } => {
                    (*shape, columns.saturating_mul(6))
                }
                Work::Reduce { shape, columns, .. } => (*shape, *columns),
                Work::MatMul { shape, inner, .. } | Work::Each { shape, inner, .. } => (*shape, *inner),
                // Each column of each pair of rows, once.
                Work::Distances { shape, cols, .. } => (*shape, *cols),
                // Each element of the result written once.
                Work::Gather { shape, .. }
                | Work::Scatter { shape, .. }
                | Work::Stack { shape, .. }
                | Work::Slice { shape, .. } => (*shape, 1),
            };
            // Each element of a scatter's updates, added once, beside the result it clears.
            let also = match &stage.work {
                Work::Scatter { shape, count, .. } => count.checked_mul(shape.dims().1),
                _ => Some(0),
            };
            total = shape
                .elements()?
                .checked_mul(factor.max(1))
                .and_then(|n| n.checked_add(also?))
                .and_then(|n| total.checked_add(n))
                .filter(|n| *n <= work_limit)
                .ok_or_else(|| error("graph work budget exceeded"))?;
        }
        // Release each temporary after its last reader. An output's is held to the end, where it is
        // copied to its place once nothing more can fail.
        let mut last_reader = vec![None; temps as usize];
        for (index, stage) in stages.iter().enumerate() {
            if stage.live && stage.work.reads_inputs() {
                stage.work.sources(|value| {
                    if let Value::Temp(t) = value {
                        last_reader[t as usize] = Some(index);
                    }
                });
            }
        }
        for (temp, reader) in last_reader.into_iter().enumerate() {
            if let Some(reader) = reader
                && stages[temp].emits.is_empty()
            {
                stages[reader].release.push(u16::try_from(temp).expect("bounded by MAX_NODES"));
            }
        }
        let route = Route::of(&slots, &stages, numeric);
        let shares = stages.iter().any(|stage| match &stage.work {
            Work::Elementwise(e) => e.shape.elements().map_or(true, |elements| elements / PARALLEL_ELEMENTS > 1),
            Work::MatMul { shape, inner, .. } => {
                shape.dims().0.saturating_mul(*inner).saturating_mul(shape.dims().1) >= PARALLEL_FROM
            }
            _ => false,
        });
        let outputs = roots.iter().map(|root| steps[*root].shape).collect();
        Ok(Self { _lease: lease, steps, slots, roots, outputs, stages, numeric, route, shares })
    }

    /// How this program computes the one product it is, if it keeps a route for it: tests only.
    #[cfg(test)]
    pub(crate) fn keeps_a_route(&self) -> Option<&'static str> {
        let Route::Product(lone) = &self.route else { return None };
        Some(match lone.product.how() {
            How::Fixed => "fixed",
            #[cfg(target_arch = "x86_64")]
            How::Planned => "planned",
            #[cfg(target_arch = "x86_64")]
            How::InPlace => "in place",
            #[cfg(target_arch = "x86_64")]
            How::Narrow => "narrow",
            How::Vector => "vector",
            How::Unpacked => "unpacked",
        })
    }

    /// Whether this program is one elementwise loop that keeps its tile: tests only.
    #[cfg(test)]
    pub(crate) fn keeps_its_loop(&self) -> bool {
        matches!(self.route, Route::Loop(_))
    }

    /// Runs by the kept route alone, and says whether it did: tests only.
    #[cfg(test)]
    pub(crate) fn runs_by_its_route(&self, inputs: &[View<'_>], out: &mut [u8]) -> bool {
        matches!(self.route.run(inputs, &mut [out], &Budget::new(usize::MAX)), Some(Ok(())))
    }

    /// The arena's bytes and the charge of a program of several small stages that keeps how each
    /// runs: tests only.
    #[cfg(test)]
    pub(crate) fn keeps_its_stages(&self) -> Option<(usize, usize)> {
        let Route::Stages(small) = &self.route else { return None };
        Some((small.arena, small.peak))
    }

    /// Whether this program is one product whose kernels' calls it planned: tests only.
    #[cfg(test)]
    // Only x86-64 has plans for a program to keep.
    #[cfg_attr(not(target_arch = "x86_64"), allow(clippy::unused_self))]
    pub(crate) fn plans_its_calls(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return matches!(&self.route, Route::Product(lone) if lone.product.how() == How::Planned);
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// The instantiation this program executes with on this host.
    fn isa(&self) -> Isa {
        match self.numeric {
            Numeric::Strict => Isa::detect(),
            Numeric::Fast => Isa::detect_fast(),
        }
    }
    /// Read-only adapter boundary. Plans can only be created by validation.
    ///
    /// With [`Self::roots`] and [`Self::signature`] this is the program as data, for a backend that runs
    /// its own kernels: each step's operation by [`Instruction::name`], the steps it reads by
    /// [`Instruction::operands`], which come before it, and the shape it makes, row-major f32.
    #[must_use]
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
    /// The step each output is, in the order the outputs were asked for.
    #[must_use]
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }
    /// The shapes `run` takes, by position.
    #[must_use]
    pub fn signature(&self) -> &[Shape] {
        &self.slots
    }
    /// The shape of the first output, which is the only one of a program compiled from one expression.
    #[must_use]
    pub fn output_shape(&self) -> Shape {
        self.outputs[0]
    }
    /// The shapes of the outputs, in the order they were asked for.
    #[must_use]
    pub fn outputs(&self) -> &[Shape] {
        &self.outputs
    }
    #[must_use]
    pub fn dump(&self) -> String {
        let mut text = String::new();
        for (index, stage) in self.stages.iter().enumerate() {
            match &stage.work {
                Work::Elementwise(e) => {
                    writeln!(text, "stage {index}: elementwise {:?} registers={}", e.shape, e.registers).unwrap();
                    for (name, tiles) in [("strict", &e.tiles), ("fast", &e.fast)] {
                        for tile in tiles {
                            write!(text, "  {name} {:?} <- {:?}", tile.dst, tile.start).unwrap();
                            for step in tile.steps.iter().take_while(|step| step.op != Op::None) {
                                write!(text, ", {:?} {:?} {:?}", step.op, step.x, step.y).unwrap();
                            }
                            writeln!(text).unwrap();
                        }
                    }
                }
                Work::RowMap { source, shape, operation } => {
                    writeln!(text, "stage {index}: row {operation:?} {shape:?} {source:?}").unwrap();
                }
                Work::SumRows { source, shape, .. } => {
                    writeln!(text, "stage {index}: sum_rows {shape:?} {source:?}").unwrap();
                }
                Work::Reduce { source, shape, operation, .. } => {
                    writeln!(text, "stage {index}: reduce {operation:?} {shape:?} {source:?}").unwrap();
                }
                Work::Gather { table, indices, shape, .. } => {
                    writeln!(text, "stage {index}: gather {shape:?} {table:?} by {indices:?}").unwrap();
                }
                Work::Scatter { updates, indices, shape, .. } => {
                    writeln!(text, "stage {index}: scatter_add {shape:?} {updates:?} by {indices:?}").unwrap();
                }
                Work::Stack { above, below, shape, .. } => {
                    writeln!(text, "stage {index}: concat_rows {shape:?} {above:?} {below:?}").unwrap();
                }
                Work::Slice { source, shape, first, .. } => {
                    writeln!(text, "stage {index}: slice_rows {shape:?} {source:?} from {first}").unwrap();
                }
                Work::Each { a, b, shape, count, .. } => {
                    writeln!(text, "stage {index}: matmul_each {count} {shape:?} {a:?} {b:?}").unwrap();
                }
                Work::Distances { x, y, shape, .. } => {
                    writeln!(text, "stage {index}: squared_distances {shape:?} {x:?} {y:?}").unwrap();
                }
                Work::Transpose { source, shape } => {
                    writeln!(text, "stage {index}: transpose {shape:?} {source:?}").unwrap();
                }
                Work::MatMul { a, b, shape, .. } => {
                    writeln!(text, "stage {index}: matmul {shape:?} {a:?} {b:?}").unwrap();
                }
            }
            if !stage.live {
                writeln!(text, "  (not executed: nothing reaching the result reads it)").unwrap();
            }
            if self.outputs.len() > 1 && !stage.emits.is_empty() {
                writeln!(text, "  (output {:?})", stage.emits).unwrap();
            }
        }
        text
    }

    pub(crate) fn check(&self, inputs: &[View<'_>]) -> Result<()> {
        if inputs.len() != self.slots.len() {
            return Err(error("input slot set mismatch"));
        }
        if inputs.iter().zip(&self.slots).any(|(view, shape)| view.shape != *shape) {
            return Err(error("input slot type/shape mismatch"));
        }
        Ok(())
    }

    /// Runs against `inputs` by position, into a fresh immutable result charged to `budget`.
    pub fn run(&self, inputs: &[&Tensor], budget: &Arc<Budget>) -> Result<Tensor> {
        self.run_on(inputs, budget, None)
    }

    /// [`Self::run`] sharing work among a host's workers, as [`Self::run_into_parallel`] does.
    pub fn run_parallel(&self, inputs: &[&Tensor], budget: &Arc<Budget>, executor: &dyn Executor) -> Result<Tensor> {
        self.run_on(inputs, budget, Some(executor))
    }

    fn run_on(&self, inputs: &[&Tensor], budget: &Arc<Budget>, executor: Option<&dyn Executor>) -> Result<Tensor> {
        let views: kernels::Inline<View<'_>, 8> = inputs.iter().map(|t| t.borrow()).collect();
        self.check(&views)?;
        let [shape] = *self.outputs.as_slice() else {
            return Err(error("a program of several outputs runs by run_each"));
        };
        let mut output = budget.allocate(shape.elements()? * 4)?;
        let executor = executor.filter(|_| self.shares);
        if executor.is_none()
            && let Some(ran) = self.route.run(&views, &mut [&mut output.bytes[..]], budget)
        {
            ran?;
            return Tensor::contiguous(output, shape);
        }
        self.execute(&views, &mut [&mut output.bytes[..]], budget, self.isa(), CHUNK, executor)?;
        Tensor::contiguous(output, shape)
    }

    /// [`Self::run`] for a program of any number of outputs: a fresh result for each, in order. An `Err`
    /// gives none of them. With an `executor`, work is shared among its workers as
    /// [`Self::run_into_parallel`] shares it.
    pub fn run_each(
        &self,
        inputs: &[&Tensor],
        budget: &Arc<Budget>,
        executor: Option<&dyn Executor>,
    ) -> Result<Vec<Tensor>> {
        let views: kernels::Inline<View<'_>, 8> = inputs.iter().map(|t| t.borrow()).collect();
        self.check(&views)?;
        let mut held = Vec::with_capacity(self.outputs.len());
        for shape in &self.outputs {
            held.push(budget.allocate(shape.elements()? * 4)?);
        }
        let mut outs: Vec<&mut [u8]> = held.iter_mut().map(|output| &mut output.bytes[..]).collect();
        self.run_into_each(&views, &mut outs, budget, executor)?;
        drop(outs);
        held.into_iter().zip(&self.outputs).map(|(output, shape)| Tensor::contiguous(output, *shape)).collect()
    }

    /// Whether `outs` are this program's outputs in number and in size.
    fn sized(&self, outs: &[&mut [u8]]) -> Result<()> {
        if outs.len() != self.outputs.len() {
            return Err(error("output set mismatch"));
        }
        for (out, shape) in outs.iter().zip(&self.outputs) {
            if out.len() != shape.elements()? * 4 {
                return Err(error("output byte size mismatch"));
            }
        }
        Ok(())
    }

    /// Runs against borrowed views into caller storage of exactly the output's size. The
    /// caller guarantees `out` overlaps no input, which `&mut` already proves in safe code.
    ///
    /// An `Err` leaves `out` as it was: only the last stage writes to it, and that stage has its
    /// operands, its charge and its scratch before its kernel starts, which cannot fail.
    pub fn run_into(&self, inputs: &[View<'_>], out: &mut [u8], budget: &Arc<Budget>) -> Result<()> {
        // The kinds that cost least first, and here: what else a run might need would have even these save
        // registers and make room on the stack for it.
        let ran = match &self.route {
            Route::Loop(direct) => direct.run(inputs, out),
            Route::Product(lone) => lone.run(inputs, out),
            Route::Stages(small) => {
                if let Some(ran) = small.run(inputs, out, budget) {
                    return ran;
                }
                false
            }
            Route::General => false,
        };
        if ran { Ok(()) } else { self.run_into_by_stages(inputs, out, budget) }
    }
    /// [`Self::run_into`] by the route this program keeps, over inputs that are each all the bytes of their
    /// slot in row-major order. None if the program keeps no route or a length is another: nothing is
    /// written then.
    #[inline(always)]
    pub(crate) fn run_whole(&self, inputs: &[&[u8]], out: &mut [u8], budget: &Budget) -> Option<Result<()>> {
        match &self.route {
            Route::Loop(direct) => direct.run_whole(inputs, out).then_some(Ok(())),
            Route::Product(lone) => lone.run_whole(inputs, out).then_some(Ok(())),
            Route::Stages(small) => small.run_whole(inputs, out, budget),
            Route::General => None,
        }
    }
    /// [`Self::run_into`] for what no route keeps, or kept for other inputs than these.
    #[inline(never)]
    fn run_into_by_stages(&self, inputs: &[View<'_>], out: &mut [u8], budget: &Arc<Budget>) -> Result<()> {
        let outs = &mut [out];
        self.check(inputs)?;
        self.sized(outs)?;
        self.execute(inputs, outs, budget, self.isa(), CHUNK, None)
    }

    /// [`Self::run_into`] for a program of any number of outputs: each into the storage at its position
    /// in `outs`, of exactly its size. No two of `outs` overlap and none overlaps an input, which `&mut`
    /// already proves in safe code. With an `executor`, work is shared as [`Self::run_into_parallel`]
    /// shares it.
    ///
    /// An `Err` leaves every one of `outs` as it was, with [`Self::run_into_parallel`]'s exception. Only
    /// the last stage writes to one of them before nothing more can fail; every other output is held in
    /// a temporary charged to `budget` until then and copied to its place, unless the program is small
    /// enough to have been charged whole before its first stage ran.
    pub fn run_into_each(
        &self,
        inputs: &[View<'_>],
        outs: &mut [&mut [u8]],
        budget: &Arc<Budget>,
        executor: Option<&dyn Executor>,
    ) -> Result<()> {
        let executor = executor.filter(|_| self.shares);
        if executor.is_none()
            && let Some(ran) = self.route.run(inputs, outs, budget)
        {
            return ran;
        }
        self.check(inputs)?;
        self.sized(outs)?;
        self.execute(inputs, outs, budget, self.isa(), CHUNK, executor)
    }

    /// Whether anything in this program is large enough to share among workers.
    pub(crate) fn shares(&self) -> bool {
        self.shares
    }

    /// [`Self::run_into`] sharing work among a host's workers where that pays, with the same result to
    /// the bit: only how the rows and elements are divided changes, never how one is computed. Each
    /// worker's scratch is charged and held before the first of them starts, so an `Err` still leaves
    /// `out` as it was, provided `executor` keeps [`Executor::run`]'s contract. If it skips a task the
    /// `Err` says so and `out` holds no particular value.
    pub fn run_into_parallel(
        &self,
        inputs: &[View<'_>],
        out: &mut [u8],
        budget: &Arc<Budget>,
        executor: &dyn Executor,
    ) -> Result<()> {
        if !self.shares {
            return self.run_into(inputs, out, budget);
        }
        let outs = &mut [out];
        self.check(inputs)?;
        self.sized(outs)?;
        self.execute(inputs, outs, budget, self.isa(), CHUNK, Some(executor))
    }

    /// `run_into` with the kernel instantiation and chunk chosen: tests and sweeps only.
    pub fn run_with(
        &self,
        inputs: &[View<'_>],
        out: &mut [u8],
        budget: &Arc<Budget>,
        isa: Isa,
        chunk: usize,
    ) -> Result<()> {
        self.run_each_with(inputs, &mut [out], budget, isa, chunk)
    }

    /// [`Self::run_with`] for a program of any number of outputs: tests and sweeps only.
    pub fn run_each_with(
        &self,
        inputs: &[View<'_>],
        outs: &mut [&mut [u8]],
        budget: &Arc<Budget>,
        isa: Isa,
        chunk: usize,
    ) -> Result<()> {
        self.check(inputs)?;
        self.sized(outs)?;
        assert!(chunk > 0);
        self.execute(inputs, outs, budget, isa, chunk, None)
    }

    /// Runs a program that is one product needing nothing but its operands, and says whether it was one.
    /// The caller settles its NaNs.
    /// [`Self::execute`] gives the same result, but its setup for every kind of stage costs a small product
    /// more than the arithmetic does.
    #[allow(clippy::many_single_char_names)] // The matmul names are the mathematics'.
    fn lone_product(&self, inputs: &[View<'_>], out: &mut [u8], isa: Isa) -> bool {
        let [Stage { work, .. }] = self.stages.as_slice() else { return false };
        let Work::MatMul { a: Value::Slot(a), b: Value::Slot(b), .. } = work else { return false };
        let (a, b) = (&inputs[*a as usize], &inputs[*b as usize]);
        let ((m, k), n) = (a.shape.dims(), b.shape.dims().1);
        if a.prepared.is_some()
            || b.prepared.is_some()
            || a.strides != [k * 4, 4]
            || b.strides != [n * 4, 4]
            || !work.reads_inputs()
        {
            return false;
        }
        let elements = |view: &View<'_>, count: usize| view.offset..view.offset + count * 4;
        let a = a.bytes[elements(a, m * k)].as_chunks::<4>().0;
        let b = b.bytes[elements(b, k * n)].as_chunks::<4>().0;
        if kernels::matmul_fixed(a, b, (m, k, n), out, isa) {
            return true;
        }
        let tiny = kernels::tiny_by_loop(m, k, n, kernels::has_vectors(isa));
        #[cfg(target_arch = "x86_64")]
        if !tiny && kernels::matmul_in_place(a, b, (m, k, n), out, isa) {
            return true;
        }
        if !tiny && kernels::matmul_scratch(m, k, n, isa) != 0 {
            return false;
        }
        let operands = kernels::Operands { a, b, k, n, stride: n, left: None, right: None };
        kernels::matmul(&operands, out, &mut [], isa);
        true
    }

    #[allow(clippy::many_single_char_names)] // The matmul names are the mathematics'.
    #[allow(clippy::too_many_lines)] // One match, one arm per kind of stage, around their common setup.
    fn execute(
        &self,
        inputs: &[View<'_>],
        outs: &mut [&mut [u8]],
        budget: &Arc<Budget>,
        isa: Isa,
        chunk: usize,
        executor: Option<&dyn Executor>,
    ) -> Result<()> {
        // A strict program never fuses, whatever it is asked to run with.
        let isa = if isa == Isa::Fma && self.numeric == Numeric::Strict { Isa::detect() } else { isa };
        if executor.is_none()
            && let [out] = &mut *outs
            && self.lone_product(inputs, out, isa)
        {
            kernels::settle(out.as_chunks_mut::<4>().0);
            return Ok(());
        }
        if executor.is_none()
            && let [out] = &mut *outs
            && let [Stage { work: Work::Elementwise(e), .. }] = self.stages.as_slice()
        {
            return lone_elementwise(e, inputs, out, budget, isa, chunk);
        }
        // Only a multi-stage program has temporaries; a single stage performs no heap work here.
        let last = self.stages.len() - 1;
        let mut temps: Vec<Option<Tensor>> = Vec::new();
        temps.resize_with(last, || None);
        for (index, stage) in self.stages.iter().enumerate() {
            if !stage.live {
                continue;
            }
            // Only the last stage writes to an output; earlier results are budgeted temporaries.
            let mut allocation = None;
            let shape = stage.work.shape();
            if index != last {
                allocation = Some(budget.allocate(shape.elements()? * 4)?);
            }
            let view_of = |value: Value| match value {
                Value::Slot(s) => inputs[s as usize],
                Value::Temp(t) => temps[t as usize].as_ref().expect("computed before use").borrow(),
            };
            let target: &mut [u8] = match &mut allocation {
                Some(allocation) => &mut allocation.bytes,
                None => &mut *outs[stage.emits[0] as usize],
            };
            match &stage.work {
                // Binds no view, charges no scratch, packs nothing: its operands may never have run.
                work if !work.reads_inputs() => target.fill(0),
                Work::Elementwise(e) => {
                    let sources = kernels::bind_sources(e.sources.iter().map(|v| view_of(*v)), e.shape);
                    let elements = target.len() / 4;
                    let workers =
                        executor.map_or(1, |executor| executor.workers().min(elements / PARALLEL_ELEMENTS).max(1));
                    if let (true, Some(executor)) = (workers > 1, executor) {
                        let needed = kernels::scratch_elements(e, &sources, elements / workers + chunk, chunk) * 4;
                        // Whole chunks to each, so every chunk is the one a single thread would run.
                        let share = (elements / workers).next_multiple_of(chunk);
                        let pieces =
                            target.chunks_mut(share * 4).enumerate().map(|(index, piece)| (index * share, piece));
                        shared(budget, executor, needed, pieces, |first, piece, scratch| {
                            kernels::elementwise(e, &sources, scratch, piece, isa, (first, chunk));
                        })?;
                    } else {
                        let needed = kernels::scratch_elements(e, &sources, elements, chunk) * 4;
                        let _charge = charge(budget, needed)?;
                        kernels::with_scratch(needed, |scratch| {
                            kernels::elementwise(e, &sources, scratch, target, isa, (0, chunk));
                        })?;
                    }
                }
                Work::RowMap { source, shape, operation } => {
                    // Outputs are written in place, and inputs read in place when their columns are
                    // adjacent. What remains is scratch only a row's own arithmetic needs: an f64
                    // per softmax column, and a copy of a row whose columns are spread apart.
                    let rows = Rows::new(view_of(*source));
                    let cols = shape.dims().1;
                    let needed =
                        if matches!(operation, RowMap::Softmax) { reduction::softmax_scratch(cols) } else { 0 };
                    let (copied, exponentials) = (rows.copied_elements(), needed);
                    let _charge = charge(budget, copied * 4 + exponentials * 8)?;
                    let mut copy = kernels::filled_scratch(copied, [0u8; 4])?;
                    let mut exponentials = kernels::filled_scratch(exponentials, 0.0f64)?;
                    let (outputs, _) = target.as_chunks_mut::<4>();
                    for (row, output) in outputs.chunks_exact_mut(cols).enumerate() {
                        let values = rows.row(row, &mut copy);
                        match operation {
                            RowMap::Softmax => reduction::softmax_row(values, output, &mut exponentials, isa),
                            RowMap::Normalize { epsilon, center } => {
                                reduction::normalize_row(values, output, *epsilon, *center, isa);
                            }
                        }
                    }
                }
                Work::Transpose { source, shape } => {
                    let input = view_of(*source);
                    let strides = [input.strides[1], input.strides[0]];
                    let swapped = View::lying(input.bytes, *shape, input.offset, strides);
                    Source::bind(swapped, *shape).materialize(target);
                }
                Work::SumRows { source, shape, columns } => {
                    let input = view_of(*source);
                    let (outputs, _) = target.as_chunks_mut::<4>();
                    if let Some((elements, stride)) = Rows::new(input).evenly_spaced() {
                        reduction::sum_rows(elements, stride, *columns, outputs, isa);
                    } else {
                        for (row, output) in (0..shape.dims().0).zip(outputs) {
                            *output = (0..*columns).fold(0.0f32, |sum, col| sum + input.at(row, col)).to_le_bytes();
                        }
                    }
                }
                Work::Gather { table, indices, shape, rows } => {
                    let (table, indices) = (view_of(*table), view_of(*indices));
                    let row = |row: usize, out: &mut [Element]| {
                        if let Some(elements) = table.row(row) {
                            out.copy_from_slice(elements);
                            return;
                        }
                        for (col, slot) in out.iter_mut().enumerate() {
                            *slot = table.at(row, col).to_le_bytes();
                        }
                    };
                    let (gathered, _) = target.as_chunks_mut::<4>();
                    gather::gather(|n| indices.at(n, 0), shape.dims().0, *rows, shape.dims().1, row, gathered)?;
                }
                Work::Scatter { updates, indices, shape, count } => {
                    let (updates, indices) = (view_of(*updates), view_of(*indices));
                    let (rows, cols) = shape.dims();
                    let add = |n: usize, sums: &mut [Element]| {
                        if let Some(update) = updates.row(n) {
                            gather::add_row(sums, update);
                            return;
                        }
                        for (col, sum) in sums.iter_mut().enumerate() {
                            *sum = (f32::from_le_bytes(*sum) + updates.at(n, col)).to_le_bytes();
                        }
                    };
                    let (sums, _) = target.as_chunks_mut::<4>();
                    gather::scatter_add(|n| indices.at(n, 0), *count, rows, cols, add, sums)?;
                }
                Work::Stack { above, below, shape, over } => {
                    let (first, second) = target.split_at_mut(over * shape.dims().1 * 4);
                    // A part of no rows has nothing to copy, and its view need address nothing.
                    for (part, to) in [(view_of(*above), first), (view_of(*below), second)] {
                        if !to.is_empty() {
                            Source::bind(part, part.shape).materialize(to);
                        }
                    }
                }
                Work::Slice { source, shape, first, .. } => {
                    let input = view_of(*source);
                    // One row lies at the view's start whatever its row stride says, and is its own first.
                    let skipped = if input.shape.dims().0 == 1 { 0 } else { first * input.strides[0] };
                    let part = View::lying(input.bytes, *shape, input.offset + skipped, input.strides);
                    Source::bind(part, *shape).materialize(target);
                }
                Work::Each { a, b, shape, inner, count } => {
                    let (rows, n) = shape.dims();
                    let (m, k) = (rows / count, *inner);
                    let (a, b) = (contiguous(view_of(*a), budget)?, contiguous(view_of(*b), budget)?);
                    let (left, right) = (a.elements(), b.elements());
                    let needed = kernels::matmul_scratch(m, k, n, isa);
                    let _charge = charge(budget, needed)?;
                    kernels::with_scratch(needed, |scratch| {
                        each_product(left, right, (m, k, n), target, |a, b, out| {
                            let operands = kernels::Operands { a, b, k, n, stride: n, left: None, right: None };
                            kernels::matmul(&operands, out, scratch, isa);
                        });
                    })?;
                }
                Work::Distances { x, y, cols, .. } => {
                    let (x, y) = (contiguous(view_of(*x), budget)?, contiguous(view_of(*y), budget)?);
                    let (distances, _) = target.as_chunks_mut::<4>();
                    distance::squared_distances(x.elements(), y.elements(), *cols, distances, isa);
                }
                Work::Reduce { source, operation, columns, .. } => {
                    let input = view_of(*source);
                    let (outputs, _) = target.as_chunks_mut::<4>();
                    if let Some((elements, stride)) = Rows::new(input).evenly_spaced() {
                        reduction::reduce_rows(*operation, elements, stride, *columns, outputs, isa);
                    } else {
                        for (row, output) in outputs.chunks_exact_mut(operation.width()).enumerate() {
                            reduction::reduce_row(*operation, *columns, |col| input.at(row, col), output);
                        }
                    }
                }
                Work::MatMul { a, b, .. } => {
                    let (a, b) = (view_of(*a), view_of(*b));
                    let (m, k, n) = (a.shape.dims().0, a.shape.dims().1, b.shape.dims().1);
                    // Weights packed ahead of time serve the kernels that read packed weights, and
                    // their operand then needs no contiguous form at all.
                    let left =
                        if n == 1 && m > 1 { a.prepared.and_then(|p| p.elements(PreparedSide::Left)) } else { None };
                    let right =
                        if n > 1 && m > 1 { b.prepared.and_then(|p| p.elements(PreparedSide::Right)) } else { None };
                    let a_elements = if left.is_some() { Packed::Borrowed(&[]) } else { contiguous(a, budget)? };
                    let b_elements = if right.is_some() { Packed::Borrowed(&[]) } else { contiguous(b, budget)? };
                    let work = m.saturating_mul(k).saturating_mul(n);
                    let group = if left.is_some() { kernels::PANEL } else { kernels::ROW_GROUP };
                    let workers = match executor {
                        Some(executor) if work >= PARALLEL_FROM => {
                            executor.workers().min(work / PER_WORKER).min(m.div_ceil(group)).max(1)
                        }
                        _ => 1,
                    };
                    if let (true, Some(executor)) = (workers > 1, executor)
                        && right.is_none()
                        && kernels::has_vectors(isa)
                        && let Some(cols) = column_share(m, k, n, workers)
                    {
                        let operands = (a_elements.elements(), b_elements.elements());
                        by_columns(budget, executor, operands, (m, k, n), cols, target, isa)?;
                    } else if let (true, Some(executor)) = (workers > 1, executor) {
                        // The explicit kernels even out any number of rows among their groups.
                        let even = n > 1 && kernels::has_vectors(isa);
                        let rows = m.div_ceil(workers).next_multiple_of(if even { 1 } else { group });
                        let (a_elements, b_elements) = (a_elements.elements(), b_elements.elements());
                        let packs = kernels::matmul_scratch(rows, k, n, isa) > 0;

                        let shares = right.is_none()
                            && rows <= SHARED_ROWS
                            && packs
                            && kernels::prepared_right_elements(k, n) <= SHARED_PACKING / 4;
                        let _packing =
                            charge(budget, if shares { kernels::prepared_right_elements(k, n) * 4 } else { 0 })?;
                        let packed = if shares {
                            Some(pack_among(budget, executor, b_elements, (k, n), workers)?)
                        } else {
                            None
                        };
                        let right = right.or(packed.as_ref().map(|pack| pack.as_chunks::<4>().0));
                        let needed = if right.is_some() { 0 } else { kernels::matmul_scratch(rows, k, n, isa) };
                        let pieces =
                            target.chunks_mut(rows * n * 4).enumerate().map(|(index, piece)| (index * rows, piece));
                        shared(budget, executor, needed, pieces, |row, piece, scratch| {
                            let operands = kernels::Operands {
                                // A row's elements, or its panels: only the side in use is read.
                                a: if left.is_some() { a_elements } else { &a_elements[row * k..] },
                                b: b_elements,
                                k,
                                n,
                                stride: n,
                                left: left.map(|panels| &panels[row * k..]),
                                right,
                            };
                            kernels::matmul(&operands, piece, scratch, isa);
                        })?;
                    } else {
                        let needed = if right.is_some() { 0 } else { kernels::matmul_scratch(m, k, n, isa) };
                        let _charge = charge(budget, needed)?;
                        let operands = kernels::Operands {
                            a: a_elements.elements(),
                            b: b_elements.elements(),
                            k,
                            n,
                            stride: n,
                            left,
                            right,
                        };
                        kernels::with_scratch(needed, |scratch| kernels::matmul(&operands, target, scratch, isa))?;
                    }
                }
            }
            // An elementwise stage did this a chunk at a time.
            if stage.settles && !matches!(stage.work, Work::Elementwise(_)) {
                kernels::settle(target.as_chunks_mut::<4>().0);
            }
            if let Some(allocation) = allocation {
                temps[index] = Some(Tensor::contiguous(allocation, shape)?);
            }
            for temp in &stage.release {
                temps[*temp as usize] = None;
            }
        }
        // Nothing more can fail. Every output but the one the last stage wrote has its copy: of an
        // earlier stage's temporary, or of that output where the last stage is another too.
        for (index, stage) in self.stages.iter().enumerate() {
            for (nth, which) in stage.emits.iter().enumerate() {
                if index != last {
                    let held = temps[index].as_ref().expect("an output is computed").borrow();
                    let out = &mut *outs[*which as usize];
                    out.copy_from_slice(&held.bytes[held.offset..held.offset + out.len()]);
                } else if nth != 0 {
                    let places = [stage.emits[0] as usize, *which as usize];
                    let [written, copy] = outs.get_disjoint_mut(places).expect("each output has its own position");
                    copy.copy_from_slice(written);
                }
            }
        }
        Ok(())
    }
}

/// Runs a program that is one elementwise stage reading only its inputs, on the calling thread.
/// [`Program::execute`] would do the same, after setting up for every kind of stage.
#[inline(never)]
fn lone_elementwise(
    e: &Elementwise,
    inputs: &[View<'_>],
    out: &mut [u8],
    budget: &Arc<Budget>,
    isa: Isa,
    chunk: usize,
) -> Result<()> {
    let view_of = |value: &Value| match value {
        Value::Slot(slot) => inputs[*slot as usize],
        Value::Temp(_) => unreachable!("no stage ran before this one"),
    };
    let sources = kernels::bind_sources(e.sources.iter().map(view_of), e.shape);
    let needed = kernels::scratch_elements(e, &sources, out.len() / 4, chunk) * 4;
    let _charge = charge(budget, needed)?;
    kernels::with_scratch(needed, |scratch| kernels::elementwise(e, &sources, scratch, out, isa, (0, chunk)))
}

/// Runs `work` on disjoint `pieces` of a stage's output among `executor`'s workers, each piece with
/// its own `scratch` bytes. Everything that can fail happens before any piece starts, except a host
/// breaking [`Executor::run`]'s contract by not running a task: that is reported, with whatever the
/// other tasks wrote left in place.
fn shared<P: Send>(
    budget: &Budget,
    executor: &dyn Executor,
    scratch: usize,
    pieces: impl Iterator<Item = (usize, P)>,
    work: impl Fn(usize, P, &mut [u8]) + Sync,
) -> Result<()> {
    let pieces: Vec<(usize, P)> = pieces.collect();
    // One block for all of it, freed where it was allocated: blocks a worker frees go to that thread's
    // arena, and the next run then pays page faults for new ones. Each share starts on a cache line.
    let share = scratch.next_multiple_of(64);
    let total = share.checked_mul(pieces.len()).ok_or_else(|| error("scratch allocation failed"))?;
    let _charge = charge(budget, total)?;
    if total > 0 && !crate::compute::may_allocate(total) {
        return Err(error("scratch allocation failed"));
    }
    // Each worker clears its own, which one thread would otherwise do while the rest wait.
    let mut block = Unwritten::new(total).ok_or_else(|| error("scratch allocation failed"))?;
    let shares = block.bytes().chunks_mut(share.max(1)).map(Some).chain(std::iter::repeat_with(|| None));
    let tasks: Vec<_> =
        pieces.into_iter().zip(shares).map(|((first, piece), bytes)| Mutex::new(Some((first, piece, bytes)))).collect();
    executor.run(tasks.len(), &|index| {
        let task = tasks.get(index).and_then(|task| task.lock().ok()?.take());
        if let Some((first, piece, bytes)) = task {
            let bytes = bytes.unwrap_or_default();
            bytes.fill(std::mem::MaybeUninit::new(0));
            // SAFETY: every byte of it was just written, and the borrow is exclusive.
            work(first, piece, unsafe { &mut *(std::ptr::from_mut(bytes) as *mut [u8]) });
        }
    });
    let finished = tasks.iter().all(|task| task.lock().is_ok_and(|task| task.is_none()));
    if finished { Ok(()) } else { Err(error("the host's executor skipped a task")) }
}

/// The columns each worker takes of a product shared by columns rather than rows: each would have few
/// rows to repay the packing of a large `b`, and this way it packs only the columns it needs. A share of
/// one column would need a kernel that reads `b` as a vector.
fn column_share(m: usize, k: usize, n: usize, workers: usize) -> Option<usize> {
    let cols = n.div_ceil(workers).next_multiple_of(16);
    // In a product as tall as it is wide, narrow shares cost more than packing once does.
    let wide = m <= n / 2 && n >= 32 * workers;
    let splits = m > 1 && m <= COLUMN_ROWS * workers && wide && k.saturating_mul(n) > COLUMNS_FROM;
    (splits && n % cols != 1).then_some(cols)
}
/// `a @ b` shared by columns. Each worker's columns aren't adjacent in the output, so it computes them
/// apart and then copies them in.
#[allow(clippy::many_single_char_names)] // The matmul names are the mathematics'.
fn by_columns(
    budget: &Budget,
    executor: &dyn Executor,
    (a, b): (&[Element], &[Element]),
    (m, k, n): (usize, usize, usize),
    cols: usize,
    target: &mut [u8],
    isa: Isa,
) -> Result<()> {
    let widths = || (0..n).step_by(cols).map(|first| (first, (n - first).min(cols)));
    let mut rows: Vec<Vec<&mut [u8]>> = widths().map(|_| Vec::with_capacity(m)).collect();
    for row in target.chunks_exact_mut(n * 4) {
        for (piece, rows) in row.chunks_mut(cols * 4).zip(&mut rows) {
            rows.push(piece);
        }
    }
    let packing = kernels::matmul_scratch(m, k, cols, isa).next_multiple_of(64);
    shared(
        budget,
        executor,
        packing + m * cols * 4,
        widths().zip(rows).map(|((first, width), rows)| (first, (width, rows))),
        |first, (width, rows), scratch| {
            let (packing, apart) = scratch.split_at_mut(packing);
            let apart = &mut apart[..m * width * 4];
            let operands = kernels::Operands { a, b: &b[first..], k, n: width, stride: n, left: None, right: None };
            kernels::matmul(&operands, apart, packing, isa);
            for (row, values) in rows.into_iter().zip(apart.chunks_exact(width * 4)) {
                row.copy_from_slice(values);
            }
        },
    )
}

/// All of `b`, `k` by `n`, packed once by `workers` workers together for them to share. The caller holds
/// its charge.
fn pack_among(
    budget: &Arc<Budget>,
    executor: &dyn Executor,
    b: &[Element],
    (k, n): (usize, usize),
    workers: usize,
) -> Result<Aligned> {
    let elements = kernels::prepared_right_elements(k, n);
    if !crate::compute::may_allocate(elements * 4) {
        return Err(error("scratch allocation failed"));
    }
    // Unwritten, because clearing it would be one thread's work while the rest wait. Each worker clears
    // what it is about to pack, whose padding the packing itself leaves alone.
    let mut pack = Unwritten::new(elements * 4).ok_or_else(|| error("scratch allocation failed"))?;
    let shares = kernels::packing_shares(k, n, workers);
    let written = std::sync::atomic::AtomicUsize::new(0);
    let mut rest = pack.bytes();
    let pieces = shares.into_iter().map(|(block, elements)| {
        let (piece, after) = std::mem::take(&mut rest).split_at_mut(elements * 4);
        rest = after;
        (block, piece)
    });
    shared(budget, executor, 0, pieces, |block, piece, _| {
        piece.fill(std::mem::MaybeUninit::new(0));
        // SAFETY: every byte of it was just written, and the borrow is exclusive.
        let bytes = unsafe { &mut *(std::ptr::from_mut(piece) as *mut [u8]) };
        kernels::prepare_right_share(b, k, n, block, bytes.as_chunks_mut::<4>().0);
        written.fetch_add(bytes.len(), std::sync::atomic::Ordering::Release);
    })?;
    // Whatever a host did with a task, such as hide its panic, counts for nothing unless it got this far.
    if written.into_inner() != elements * 4 {
        return Err(error("the host's executor skipped a task"));
    }
    // SAFETY: the shares don't overlap, and between them wrote as many bytes as there are.
    Ok(unsafe { pack.written() })
}

/// As many products of these sizes as `out` holds, each by `product`: the left matrices one after
/// another in `a`, the right in `b`. No terms leave each element the `+0` its sum starts from, and no
/// kernel is asked for that. A product of no rows or no columns is no bytes, and nothing is a piece of
/// those.
#[inline(always)]
pub(super) fn each_product(
    left: &[Element],
    right: &[Element],
    (m, k, n): (usize, usize, usize),
    out: &mut [u8],
    mut product: impl FnMut(&[Element], &[Element], &mut [u8]),
) {
    if k == 0 {
        out.fill(0);
        return;
    }
    for (item, out) in out.chunks_exact_mut((m * n * 4).max(1)).enumerate() {
        product(&left[item * m * k..][..m * k], &right[item * k * n..][..k * n], out);
    }
}

/// A charge for what a stage needs beyond its output, which small stages often don't: then the
/// budget's shared counters aren't touched at all.
fn charge(budget: &Budget, bytes: usize) -> Result<Option<crate::compute::storage::Charge<'_>>> {
    if bytes == 0 { Ok(None) } else { budget.charge(bytes).map(Some) }
}

/// Contiguous elements of a view: borrowed when they already are, packed under budget if not.
enum Packed<'a> {
    Borrowed(&'a [Element]),
    Owned(Allocation),
}
impl Packed<'_> {
    fn elements(&self) -> &[Element] {
        match self {
            Self::Borrowed(elements) => elements,
            Self::Owned(pack) => pack.bytes.as_chunks::<4>().0,
        }
    }
}
fn contiguous<'a>(view: View<'a>, budget: &Arc<Budget>) -> Result<Packed<'a>> {
    // One element is contiguous wherever it sits, whatever its strides say.
    if view.shape.elements()? == 1 {
        return Ok(Packed::Borrowed(view.bytes[view.offset..view.offset + 4].as_chunks::<4>().0));
    }
    match Source::bind(view, view.shape) {
        Source::Direct(elements) => Ok(Packed::Borrowed(elements)),
        source => {
            let mut pack = budget.allocate(view.shape.elements()? * 4)?;
            source.materialize(&mut pack.bytes);
            Ok(Packed::Owned(pack))
        }
    }
}

fn materialization_boundaries(steps: &[Step], given: &[bool]) -> Vec<bool> {
    // Materialization boundaries: the outputs, matmuls and their elementwise operands.
    let mut materialized = given.to_vec();
    for step in steps {
        if let Instruction::SumRows(a)
        | Instruction::Reduce(_, a)
        | Instruction::SliceRows(a, _)
        | Instruction::Softmax(a)
        | Instruction::Normalize(a, ..)
        | Instruction::Transpose(a) = step.op
        {
            materialized[a] = true;
        }
        if let Instruction::MatMul(a, b)
        | Instruction::MatMulEach(a, b, _)
        | Instruction::Distances(a, b)
        | Instruction::Gather(a, b)
        | Instruction::ScatterAdd(a, b)
        | Instruction::ConcatRows(a, b) = step.op
        {
            materialized[a] = true;
            materialized[b] = true;
        }
    }
    for (id, step) in steps.iter().enumerate() {
        if matches!(
            step.op,
            Instruction::MatMul(..)
                | Instruction::MatMulEach(..)
                | Instruction::Distances(..)
                | Instruction::Gather(..)
                | Instruction::ScatterAdd(..)
                | Instruction::ConcatRows(..)
                | Instruction::SliceRows(..)
                | Instruction::SumRows(_)
                | Instruction::Reduce(..)
                | Instruction::Softmax(_)
                | Instruction::Transpose(_)
                | Instruction::Normalize(..)
        ) {
            materialized[id] = true;
        }
    }
    // A smaller value that a loop repeats is worked for every element that reads it, which costs
    // nothing to speak of unless it takes an exponential or a logarithm: then it is worked once, as a
    // stage of its own. `varies` is whether a step reads any input, since what does not is folded to
    // a constant and is no stage; `dear` is whether a loop that ends at the step would work one of
    // those functions, itself or in what it does not read from a stage.
    let elementwise = |op: &Instruction| {
        matches!(
            op,
            Instruction::Add(..)
                | Instruction::Mul(..)
                | Instruction::Relu(_)
                | Instruction::Pair(..)
                | Instruction::Map(..)
                | Instruction::Clamp(..)
                | Instruction::Keep(..)
        )
    };
    let (mut varies, mut dear) = (vec![false; steps.len()], vec![false; steps.len()]);
    for (id, step) in steps.iter().enumerate() {
        if !elementwise(&step.op) {
            varies[id] = !matches!(step.op, Instruction::Constant(_));
            continue;
        }
        let read = step.op.reads();
        for operand in read.into_iter().flatten() {
            let smaller = steps[operand].shape.dims() != step.shape.dims();
            if smaller && elementwise(&steps[operand].op) && varies[operand] && dear[operand] {
                materialized[operand] = true;
            }
        }
        varies[id] = read.into_iter().flatten().any(|operand| varies[operand]);
        let costly = matches!(
            step.op,
            Instruction::Map(Map::Exp | Map::Log | Map::Sigmoid | Map::Tanh | Map::Silu | Map::Gelu, _)
        );
        dear[id] = costly || read.into_iter().flatten().any(|operand| !materialized[operand] && dear[operand]);
    }
    materialized
}
