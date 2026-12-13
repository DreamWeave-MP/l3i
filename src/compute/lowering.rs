//! Lower a validated program into existing JSL/Luau and Jess shader frontends.
//! These strings are compiler artifacts, not a new user-authored expression language.
use crate::Result;
use crate::compute::{Instruction, Map, Pair, Program, Reduce, Shape, error};
use std::fmt::Write;

/// A Luau expression for `v`.
fn literal(v: f32) -> String {
    if v.is_nan() {
        "(0/0)".into()
    } else if v == f32::INFINITY {
        "math.huge".into()
    } else if v == f32::NEG_INFINITY {
        "-math.huge".into()
    } else {
        format!("({:?})", f64::from(v))
    }
}
/// A Luau expression for the lesser or the greater of two, as [`crate::compute::math`] defines them:
/// NaN if either is, and between the two zeros the negative for the lesser and the positive for the
/// greater. Luau's own `math.min` and `math.max` promise neither.
fn extreme(a: &str, b: &str, lesser: bool) -> String {
    let beyond = if lesser { '<' } else { '>' };
    format!(
        "(if {a} ~= {a} or {b} ~= {b} then 0/0 elseif {a} {beyond} {b} then {a} elseif {b} {beyond} {a} then {b} \
         elseif {a} == 0 and 1/{a} {beyond} 0 then {a} else {b})"
    )
}

/// Luau functions for the exponential, the logarithm and what is made of them: those of
/// [`crate::compute::math`] and [`crate::compute::reduction::exp_nonpositive`], the same f64
/// operations in the same order, so that each gives the kernels' bits once rounded to f32. Luau's own
/// `math.exp` and `math.log` would give the host's. Two steps are spelled differently and give the
/// same values:
/// - `2^k` is `math.ldexp(1, k)`, where the kernels build its bits. Every `k` reached here is from
///   -174 to 174, where both are exact.
/// - The logarithm takes its fraction and exponent from `math.frexp`, a fraction from a half to one,
///   and doubles a fraction under the root of a half the kernels split at, lowering the exponent. That
///   is the fraction and exponent the kernels' bit arithmetic makes.
///
/// A NaN leaves before `math.ldexp`, which would take it for an integer. The constants are printed
/// from the kernels' own.
fn transcendentals() -> String {
    use crate::compute::math::{GELU_ROOT, HALF_ROOT, INV_LN2, LN2_HI, LN2_LO, SHIFT};
    use crate::compute::reduction::EXP_CUTOFF;
    format!(
        "local INV_LN2, LN2_HI, LN2_LO, SHIFT = {INV_LN2:?}, {LN2_HI:?}, {LN2_LO:?}, {SHIFT:?}
local HALF_ROOT, GELU_ROOT, EXP_CUTOFF = {:?}, {GELU_ROOT:?}, {EXP_CUTOFF:?}
local function l3i_bounded(x: number, limit: number): number
if x > limit then return limit elseif x < -limit then return -limit else return x end
end
local function l3i_exp_parts(x: number): (number, number)
if x ~= x then return x, 1 end
local rounded = x*INV_LN2 + SHIFT
local k = rounded - SHIFT
local r = x - k*LN2_HI - k*LN2_LO
local r2 = r*r
local r4 = r2*r2
local low = (1/2 + r*(1/6)) + r2*(1/24 + r*(1/120))
local middle = (1/720 + r*(1/5040)) + r2*(1/40320 + r*(1/362880))
local high = (1/3628800 + r*(1/39916800)) + r2*(1/479001600 + r*(1/6227020800))
return r + r2*(low + r4*(middle + r4*high)), math.ldexp(1, k)
end
local function l3i_exp_nonpositive(x: number): number
if x < EXP_CUTOFF then return 0 end
local tail, scale = l3i_exp_parts(x)
return (1 + tail)*scale
end
local function l3i_log_wide(wide: number): number
local m, e = math.frexp(wide)
if m < HALF_ROOT then m *= 2 e -= 1 end
local s = (m - 1)/(m + 1)
local z = s*s
local z2 = z*z
local z4 = z2*z2
local low = (1/3 + z*(1/5)) + z2*(1/7 + z*(1/9))
local middle = (1/11 + z*(1/13)) + z2*(1/15 + z*(1/17))
local high = 1/19 + z*(1/21)
local series = low + z4*(middle + z4*high)
local of_mantissa = 2*s + 2*s*(z*series)
return e*LN2_HI + (of_mantissa + e*LN2_LO)
end
local function l3i_exp(x: number): number
local tail, scale = l3i_exp_parts(l3i_bounded(x, 104))
return scale*(1 + tail)
end
local function l3i_log(x: number): number
if x > 0 then
if x == math.huge then return x end
return l3i_log_wide(x)
elseif x == 0 then
return -math.huge
end
return 0/0
end
local function l3i_sigmoid(x: number): number
local tail, scale = l3i_exp_parts(l3i_bounded(-x, 104))
return 1/(1 + scale*(1 + tail))
end
local function l3i_tanh(x: number): number
local tail, scale = l3i_exp_parts(2*l3i_bounded(x, 20))
local t = scale*tail + (scale - 1)
if x == 0 then return x end
return t/(t + 2)
end
local function l3i_silu(x: number): number
local tail, scale = l3i_exp_parts(l3i_bounded(-x, 120))
if x < -120 then return -0.0 end
return x/(1 + scale*(1 + tail))
end
local function l3i_gelu(x: number): number
local w = -2*GELU_ROOT*(x + 0.044715*(x*x*x))
local tail, scale = l3i_exp_parts(l3i_bounded(w, 120))
if w > 120 then return -0.0 end
return x/(1 + scale*(1 + tail))
end
",
        f64::from_bits(HALF_ROOT)
    )
}

/// Luau that adds `term`, an expression of `k`, for `k` from 0 to `count - 1` into `target` as
/// [`crate::compute::reference`]'s `lane_sum` does: four totals in f64, the term for `k` in total
/// `k % 4`, and then the four in order.
fn lane_sum(lines: &mut String, target: &str, count: usize, term: &str) {
    writeln!(
        lines,
        "local {target}: number\ndo\nlocal l0, l1, l2, l3 = 0, 0, 0, 0\nfor k = 0, {} do\nlocal e: number = {term}\n\
         local lane = k % 4\nif lane == 0 then l0 += e elseif lane == 1 then l1 += e elseif lane == 2 then l2 += e else l3 += e end\n\
         end\n{target} = l0 + l1 + l2 + l3\nend",
        i64::try_from(count).expect("bounded") - 1
    )
    .unwrap();
}

/// Whether `op` moves elements and looks at none, which keeps every bit of a NaN.
const fn moves(op: Instruction) -> bool {
    matches!(
        op,
        Instruction::Slot(_)
            | Instruction::Transpose(_)
            | Instruction::SliceRows(..)
            | Instruction::ConcatRows(..)
            | Instruction::Gather(..)
    )
}

/// The refusal of an operation the shader's integer-exact mode has no exact lowering for.
fn unlowered(name: &str) -> String {
    format!("shader integer-exact mode does not lower {name}")
}

impl Program {
    /// Whether a step takes an exponential or a logarithm, so that the source needs
    /// [`transcendentals`].
    fn transcendental(&self) -> bool {
        self.steps.iter().any(|step| match step.op {
            Instruction::Map(operation, _) => operation.approximates(),
            Instruction::Softmax(_) | Instruction::Reduce(Reduce::LogSumExp, _) => true,
            _ => false,
        })
    }

    fn elementwise_slots(&self) -> Result<(Shape, usize)> {
        // The loop writes one value for each element, which is the last step's.
        let [shape] = *self.outputs() else { return Err(error("backend supports one output only")) };
        for step in &self.steps {
            match step.op {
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
                | Instruction::Normalize(..) => {
                    return Err(error("backend supports elementwise input slots only"));
                }
                Instruction::Slot(_) if step.shape != shape => {
                    return Err(error("backend requires equal contiguous slot shapes"));
                }
                _ => (),
            }
        }
        Ok((shape, shape.elements()?))
    }
    /// Luau that works `op` on one element, when it is elementwise: its value as an expression over
    /// `operand(id)` for each value it reads, with any temporaries it needs written to `source` first
    /// under names taken from `id`. Strict f32: every rounding goes through a typed `vector`, which the
    /// native code generator lowers to one conversion. `None` when `op` is not elementwise.
    fn elementwise_value(
        op: Instruction,
        id: usize,
        operand: &dyn Fn(usize) -> String,
        source: &mut String,
    ) -> Result<Option<String>> {
        let rounded = |source: &mut String, name: String, value: String| {
            writeln!(source, "local {name}: vector = vector.create({value},0,0)").unwrap();
            format!("{name}.x")
        };
        Ok(Some(match op {
            Instruction::Add(a, b) => rounded(source, format!("t{id}"), format!("{}+{}", operand(a), operand(b))),
            Instruction::Mul(a, b) => rounded(source, format!("t{id}"), format!("{}*{}", operand(a), operand(b))),
            Instruction::Relu(a) => format!("if {0} <= 0 then 0 else {0}", operand(a)),
            // A double's difference, quotient and square root round to the f32 ones: 53 bits are
            // more than twice 24 and two.
            Instruction::Pair(Pair::Sub, a, b) => {
                rounded(source, format!("t{id}"), format!("{}-{}", operand(a), operand(b)))
            }
            Instruction::Pair(Pair::Div, a, b) => {
                rounded(source, format!("t{id}"), format!("{}/{}", operand(a), operand(b)))
            }
            Instruction::Pair(Pair::Min, a, b) => extreme(&operand(a), &operand(b), true),
            Instruction::Pair(Pair::Max, a, b) => extreme(&operand(a), &operand(b), false),
            Instruction::Map(Map::Abs, a) => format!("math.abs({})", operand(a)),
            Instruction::Map(Map::Sqrt, a) => rounded(source, format!("t{id}"), format!("math.sqrt({})", operand(a))),
            Instruction::Map(Map::Rsqrt, a) => {
                let root = rounded(source, format!("r{id}"), format!("math.sqrt({})", operand(a)));
                rounded(source, format!("t{id}"), format!("1/{root}"))
            }
            // This module's own, as the kernels have: Luau's math library would give the host's bits.
            Instruction::Map(operation, a) => {
                debug_assert!(operation.approximates());
                rounded(source, format!("t{id}"), format!("l3i_{}({})", operation.name(), operand(a)))
            }
            Instruction::Clamp(a, least, most) => {
                writeln!(source, "local m{id}: number = {}", extreme(&operand(a), &literal(least), false)).unwrap();
                extreme(&format!("m{id}"), &literal(most), true)
            }
            Instruction::Keep(a, condition, other) => {
                format!("if {} > 0 then {} else {}", operand(condition), operand(a), operand(other))
            }
            _ => return Ok(None),
        }))
    }

    /// One scalar Luau loop over Luau buffers, compiled by L3i's native code generator, for a program
    /// that is elementwise over slots of one shape; for any other program of one output, a loop for
    /// each step, see [`Self::staged_source`]. Strict f32 either way: the bits of every number are the
    /// strict reference's, NaN's among them: the one NaN from what computes, and the bits it was given
    /// from what only moves elements.
    pub fn native_source(&self) -> Result<String> {
        let Ok((_, n)) = self.elementwise_slots() else { return self.staged_source() };
        let mut source = String::from("--!native\n");
        if self.transcendental() {
            source.push_str(&transcendentals());
        }
        source.push_str("return function(inputs, output: buffer)\n");
        writeln!(source, "assert(buffer.len(output) == {})", n * 4).unwrap();
        for slot in 0..self.slots.len() {
            writeln!(
                source,
                "local s{slot}: buffer = inputs[{}]\nassert(buffer.len(s{slot}) == {} and s{slot} ~= output)",
                slot + 1,
                n * 4
            )
            .unwrap();
        }
        writeln!(source, "for i = 0, {} do", i64::try_from(n).expect("bounded") - 1).unwrap();
        for (id, step) in self.steps.iter().enumerate() {
            let value = match step.op {
                Instruction::Slot(slot) => format!("buffer.readf32(s{slot},i*4)"),
                Instruction::Constant(v) => literal(v),
                op => Self::elementwise_value(op, id, &|a| format!("v{a}"), &mut source)?
                    .expect("validated lowering subset"),
            };
            writeln!(source, "local v{id}: number = {value}").unwrap();
        }
        let root = self.steps.len() - 1;
        match self.steps[root].op {
            // Reading an f32 as a number makes a signaling NaN quiet.
            Instruction::Slot(slot) => {
                writeln!(source, "buffer.writeu32(output,i*4,buffer.readu32(s{slot},i*4))\nend\nend").unwrap();
            }
            _ => writeln!(
                source,
                "if v{root} == v{root} then buffer.writef32(output,i*4,v{root}) else buffer.writeu32(output,i*4,0x7fc00000) end\nend\nend"
            )
            .unwrap(),
        }
        Ok(source)
    }

    /// For each step, whether the bits of any NaN in its value can be seen: it is the output, or what
    /// sees it only moves elements.
    fn seen(&self) -> Vec<bool> {
        let mut seen = vec![false; self.steps.len()];
        seen[self.steps.len() - 1] = true;
        for id in (0..self.steps.len()).rev().filter(|id| moves(self.steps[*id].op)) {
            // A gather's row numbers are read as numbers, and so is nothing else a move reads.
            let operands = self.steps[id].op.operands();
            let moved = if matches!(self.steps[id].op, Instruction::Gather(..)) { &operands[..1] } else { &operands };
            for operand in moved.iter().flatten() {
                seen[*operand] |= seen[id];
            }
        }
        seen
    }

    /// Luau with a loop for each step, each writing its whole value to a buffer of its own before the
    /// next begins; the last writes to `output`. Products and sums of rows add in the reference's order,
    /// one rounding to f32 after each product and each sum, so a program gives the strict reference's
    /// bits. The buffers between steps are made once, when the source is loaded, and so a function it
    /// returns is not to be called again while it runs. An exponential or a logarithm is this module's
    /// own, worked in f64 step for step as the kernels work it (see [`transcendentals`]), so softmax,
    /// `logSumExpRows`, the norms and the six approximations give the reference's bits too.
    #[allow(clippy::too_many_lines)] // One arm for each instruction, as the reference has.
    fn staged_source(&self) -> Result<String> {
        let [shape] = *self.outputs() else { return Err(error("backend supports one output only")) };
        let last = self.steps.len() - 1;
        let mut head = String::from("--!native\n");
        if self.transcendental() {
            head.push_str(&transcendentals());
        }
        let mut body = String::from("return function(inputs, output: buffer)\n");
        writeln!(body, "assert(buffer.len(output) == {})", shape.elements()? * 4).unwrap();
        for (slot, slot_shape) in self.slots.iter().enumerate() {
            writeln!(
                body,
                "local s{slot}: buffer = inputs[{}]\nassert(buffer.len(s{slot}) == {} and s{slot} ~= output)",
                slot + 1,
                slot_shape.elements()? * 4
            )
            .unwrap();
        }
        let seen = self.seen();
        let shapes: Vec<Shape> = self.steps.iter().map(|step| step.shape).collect();
        // Element `row`, `col` of the value step `id` made, for the step reading it: a dimension of one
        // repeats, as it does for every elementwise operation.
        let place = |id: usize, row: &str, col: &str| {
            let (rows, cols) = shapes[id].dims();
            let row = if rows == 1 { "0".to_string() } else { format!("({row})*{cols}") };
            let col = if cols == 1 { "0".to_string() } else { format!("({col})") };
            format!("(b{id},({row}+{col})*4)")
        };
        let read = |id: usize, row: &str, col: &str| format!("buffer.readf32{}", place(id, row, col));
        // The same element as its bits, for a step that moves it: reading an f32 as a number makes a
        // signaling NaN quiet.
        let carried = |id: usize, row: &str, col: &str| format!("buffer.readu32{}", place(id, row, col));
        // The run fails before a step that moves rows by number writes anything, if one of its `count`
        // numbers names no row of `table` rows: a whole number from 0, -0 among them, to one less. A
        // result of no elements is no work, as it is for the kernels, so its numbers are not read.
        let named = |body: &mut String, indices: usize, count: usize, table: usize, elements: usize| {
            if elements == 0 {
                return;
            }
            writeln!(
                body,
                "for n = 0, {} do\nlocal x: number = {}\n\
                 if not (x >= 0 and x < {table} and x == math.floor(x)) then error(\"{}\", 0) end\nend",
                i64::try_from(count).expect("bounded") - 1,
                read(indices, "n", "0"),
                crate::compute::gather::NO_ROW
            )
            .unwrap();
        };
        let mut ranks = false;
        for (id, step) in self.steps.iter().enumerate() {
            let (rows, cols) = step.shape.dims();
            if let Instruction::Slot(slot) = step.op {
                writeln!(body, "local b{id}: buffer = s{slot}").unwrap();
                if id != last {
                    continue;
                }
            } else if id != last {
                writeln!(head, "local b{id}: buffer = buffer.create({})", step.shape.elements()? * 4).unwrap();
            }
            let target = if id == last { "output".to_string() } else { format!("b{id}") };
            let mut lines = String::new();
            // A sum of `count` terms, from zero and in order, each added and rounded to f32.
            let sum = |lines: &mut String, count: usize, term: &str| {
                writeln!(lines, "local s: number = 0\nfor k = 0, {} do", i64::try_from(count).expect("bounded") - 1)
                    .unwrap();
                writeln!(lines, "{term}\nlocal q: vector = vector.create(s+p.x,0,0)\ns = q.x\nend").unwrap();
                "s".to_string()
            };
            let value = match step.op {
                Instruction::Slot(_) => carried(id, "r", "c"),
                Instruction::Constant(v) => literal(v),
                Instruction::MatMul(a, b) => {
                    let inner = shapes[a].dims().1;
                    let term =
                        format!("local p: vector = vector.create({}*{},0,0)", read(a, "r", "k"), read(b, "k", "c"));
                    sum(&mut lines, inner, &term)
                }
                Instruction::MatMulEach(a, b, count) => {
                    let inner = shapes[a].dims().1;
                    writeln!(lines, "local first = r // {} * {inner}", rows / count).unwrap();
                    let term = format!(
                        "local p: vector = vector.create({}*{},0,0)",
                        read(a, "r", "k"),
                        read(b, "first+k", "c")
                    );
                    sum(&mut lines, inner, &term)
                }
                Instruction::Distances(a, b) => {
                    let inner = shapes[a].dims().1;
                    let term = format!(
                        "local d: vector = vector.create({}-{},0,0)\nlocal p: vector = vector.create(d.x*d.x,0,0)",
                        read(a, "r", "k"),
                        read(b, "c", "k")
                    );
                    sum(&mut lines, inner, &term)
                }
                Instruction::SumRows(a) => {
                    let term = format!("local p: vector = vector.create({},0,0)", read(a, "r", "k"));
                    sum(&mut lines, shapes[a].dims().1, &term)
                }
                Instruction::Reduce(operation, a) => {
                    let width = shapes[a].dims().1;
                    match operation {
                        Reduce::Max | Reduce::Min => {
                            let lesser = matches!(operation, Reduce::Min);
                            writeln!(lines, "local m: number = {}\nfor k = 1, {} do", read(a, "r", "0"), width - 1)
                                .unwrap();
                            writeln!(
                                lines,
                                "local x: number = {}\nm = {}\nend",
                                read(a, "r", "k"),
                                extreme("m", "x", lesser)
                            )
                            .unwrap();
                            "m".to_string()
                        }
                        Reduce::Mean => {
                            let term = format!("local p: vector = vector.create({},0,0)", read(a, "r", "k"));
                            let total = sum(&mut lines, width, &term);
                            writeln!(lines, "local mean: vector = vector.create({total}/{width},0,0)").unwrap();
                            "mean.x".to_string()
                        }
                        Reduce::LogSumExp => {
                            // The greatest element, as maxRows has it; an infinity or a NaN is the result.
                            writeln!(
                                lines,
                                "local top: number = {}\nfor k = 1, {last} do",
                                read(a, "r", "0"),
                                last = width - 1
                            )
                            .unwrap();
                            writeln!(
                                lines,
                                "local x: number = {}\ntop = {}\nend",
                                read(a, "r", "k"),
                                extreme("top", "x", false)
                            )
                            .unwrap();
                            let term = format!("l3i_exp_nonpositive({} - top)", read(a, "r", "k"));
                            writeln!(
                                lines,
                                "local l: number = top\nif top == top and top ~= math.huge and top ~= -math.huge then"
                            )
                            .unwrap();
                            lane_sum(&mut lines, "total", width, &term);
                            writeln!(lines, "l = top + l3i_log_wide(total)\nend").unwrap();
                            "l".to_string()
                        }
                        Reduce::ArgMax | Reduce::ArgMin | Reduce::Top(_) => {
                            ranks = true;
                            let greatest = !matches!(operation, Reduce::ArgMin);
                            let place = if matches!(operation, Reduce::Top(_)) { "c" } else { "0" };
                            // The column exactly `place` others stand ahead of.
                            writeln!(
                                lines,
                                "local found = 0\nfor k = 0, {last_column} do\nlocal x: number = {at_k}\nlocal ahead = 0\n\
                                 for o = 0, {last_column} do\nif o ~= k and stands_ahead({at_o}, x, o, k, {greatest}) then ahead += 1 end\nend\n\
                                 if ahead == {place} then found = k break end\nend",
                                last_column = width - 1,
                                at_k = read(a, "r", "k"),
                                at_o = read(a, "r", "o"),
                            )
                            .unwrap();
                            if place == "c" { read(a, "r", "found") } else { "found".to_string() }
                        }
                    }
                }
                Instruction::Transpose(a) => carried(a, "c", "r"),
                Instruction::SliceRows(a, first) => carried(a, &format!("r+{first}"), "c"),
                Instruction::ConcatRows(above, below) => {
                    let over = shapes[above].dims().0;
                    format!(
                        "if r < {over} then {} else {}",
                        carried(above, "r", "c"),
                        carried(below, &format!("r-{over}"), "c")
                    )
                }
                Instruction::Gather(table, indices) => {
                    // Every number names a row, or the run fails before the step writes anything.
                    named(&mut body, indices, rows, shapes[table].dims().0, rows * cols);
                    writeln!(lines, "local x: number = {}", read(indices, "r", "0")).unwrap();
                    carried(table, "x", "c")
                }
                Instruction::ScatterAdd(updates, indices) => {
                    let count = shapes[updates].dims().0;
                    let last_update = i64::try_from(count).expect("bounded") - 1;
                    named(&mut body, indices, count, rows, rows * cols);
                    writeln!(
                        lines,
                        "local s: number = 0\nfor n = 0, {last_update} do\n\
                         if {} == r then\nlocal q: vector = vector.create(s+{},0,0)\ns = q.x\nend\nend",
                        read(indices, "n", "0"),
                        read(updates, "n", "c")
                    )
                    .unwrap();
                    "s".to_string()
                }
                Instruction::Softmax(a) => {
                    let width = shapes[a].dims().1;
                    // What the row decides, worked once, at its first column.
                    writeln!(body, "local nan{id}, positive{id}, top{id}, total{id} = false, 0, -math.huge, 0")
                        .unwrap();
                    writeln!(
                        lines,
                        "if c == 0 then\nnan{id}, positive{id}, top{id} = false, 0, -math.huge\nfor k = 0, {} do\n\
                         local x: number = {}\nif x ~= x then nan{id} = true end\n\
                         if x == math.huge then positive{id} += 1 end\nif x > top{id} then top{id} = x end\nend",
                        width - 1,
                        read(a, "r", "k")
                    )
                    .unwrap();
                    writeln!(lines, "if not nan{id} and positive{id} == 0 and top{id} ~= -math.huge then").unwrap();
                    lane_sum(
                        &mut lines,
                        "sum",
                        width,
                        &format!("l3i_exp_nonpositive({} - top{id})", read(a, "r", "k")),
                    );
                    writeln!(lines, "total{id} = sum\nend\nend\nlocal v: number = {}", read(a, "r", "c")).unwrap();
                    format!(
                        "if nan{id} then 0/0 elseif positive{id} ~= 0 then (if v == math.huge then 1/positive{id} else 0) \
                         elseif top{id} == -math.huge then 0 else l3i_exp_nonpositive(v - top{id})/total{id}"
                    )
                }
                Instruction::Normalize(a, epsilon, center) => {
                    let width = shapes[a].dims().1;
                    writeln!(body, "local mean{id}, root{id} = 0, 0").unwrap();
                    writeln!(lines, "if c == 0 then").unwrap();
                    if center {
                        lane_sum(&mut lines, "sum", width, &read(a, "r", "k"));
                        writeln!(lines, "mean{id} = sum/{width}").unwrap();
                    }
                    let term = format!("({} - mean{id})*({} - mean{id})", read(a, "r", "k"), read(a, "r", "k"));
                    lane_sum(&mut lines, "variance", width, &term);
                    writeln!(lines, "root{id} = math.sqrt(variance/{width} + {epsilon:?})\nend").unwrap();
                    format!("({} - mean{id})/root{id}", read(a, "r", "c"))
                }
                op => Self::elementwise_value(op, id, &|a| read(a, "r", "c"), &mut lines)?
                    .expect("every other instruction is elementwise"),
            };
            let element = format!("{target},(r*{cols}+c)*4");
            let written = if moves(step.op) {
                format!("buffer.writeu32({element},{value})")
            } else if seen[id] {
                format!(
                    "local v: number = {value}\n\
                     if v == v then buffer.writef32({element},v) else buffer.writeu32({element},0x7fc00000) end"
                )
            } else {
                format!("buffer.writef32({element},{value})")
            };
            writeln!(
                body,
                "for r = 0, {} do\nfor c = 0, {} do\n{lines}{written}\nend\nend",
                i64::try_from(rows).expect("bounded") - 1,
                i64::try_from(cols).expect("bounded") - 1
            )
            .unwrap();
        }
        if ranks {
            // Whether `x`, in column `one`, stands ahead of `y`, in column `other`: a NaN ahead of any
            // number, and of two NaNs or two equal numbers the one in the earlier column.
            head.push_str(
                "local function stands_ahead(x: number, y: number, one: number, other: number, greatest: boolean): boolean\n\
                 local strictly, behind\nif x ~= x or y ~= y then\nstrictly = x ~= x and y == y\nbehind = y ~= y and x == x\n\
                 elseif greatest then\nstrictly = x > y\nbehind = y > x\nelse\nstrictly = x < y\nbehind = y < x\nend\n\
                 return strictly or (not behind and one < other)\nend\n",
            );
        }
        body.push_str("end\n");
        Ok(head + &body)
    }

    /// Restricted exact-integer f32 mode: every input is integral in [-64,64], and static
    /// interval bounds prove every operation stays within exact f32 integer range.
    /// Strict arbitrary f32 is explicitly unsupported by this WGSL adapter.
    pub fn shader_source(&self, mode: &str) -> Result<String> {
        if mode != "integer-exact" {
            return Err(error("unsupported shader numerical mode: use integer-exact"));
        }
        let (_, n) = self.elementwise_slots()?;
        let mut bounds = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let bound = match step.op {
                Instruction::Slot(_) => 64.0f64,
                Instruction::Constant(v) if v.is_finite() && v.fract() == 0.0 => f64::from(v.abs()),
                Instruction::Add(a, b) => bounds[a] + bounds[b],
                Instruction::Mul(a, b) => bounds[a] * bounds[b],
                Instruction::Relu(a) => bounds[a],
                Instruction::Pair(Pair::Sub, a, b) => bounds[a] + bounds[b],
                Instruction::Pair(operation, ..) => return Err(error(&unlowered(operation.name()))),
                Instruction::Map(operation, _) => return Err(error(&unlowered(operation.name()))),
                Instruction::Clamp(..) => return Err(error(&unlowered("clamp"))),
                Instruction::Keep(..) => return Err(error(&unlowered("where"))),
                _ => return Err(error("unsupported shader integer-exact graph")),
            };
            if bound > 16_777_216.0 {
                return Err(error("shader integer-exact range exceeded"));
            }
            bounds.push(bound);
        }
        let mut s = String::from(
            "-- Generated from the validated tensor plan. Do not edit.\nlocal shader=require('@jess/shader')\nreturn function(device)\nlocal program=shader.compute({workgroupSize=64,pass={\n",
        );
        for slot in 0..self.slots.len() {
            writeln!(s, "s{slot}=shader.storage(shader.float),").unwrap();
        }
        s.push_str("out=shader.storage(shader.float,'readWrite'),\n},compute=function(input)\nlocal index=input.builtin.globalInvocationId.x\nlocal p=input.pass\nshader.when(shader.less(index,shader.arrayLength(p.out)),function()\n");
        for (id, step) in self.steps.iter().enumerate() {
            let value = match step.op {
                Instruction::Slot(slot) => format!("p.s{slot}[index]"),
                Instruction::Constant(v) => format!("shader.float({v:?})"),
                Instruction::Add(a, b) => format!("v{a}+v{b}"),
                Instruction::Mul(a, b) => format!("v{a}*v{b}"),
                Instruction::Relu(a) => format!("shader.max(v{a},shader.float(0))"),
                Instruction::Pair(Pair::Sub, a, b) => format!("v{a}-v{b}"),
                Instruction::Pair(..) | Instruction::Map(..) | Instruction::Clamp(..) | Instruction::Keep(..) => {
                    unreachable!("refused with the bounds")
                }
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
                | Instruction::Normalize(..) => {
                    unreachable!("validated subset")
                }
            };
            writeln!(s, "local v{id}={value}").unwrap();
        }
        writeln!(
            s,
            "shader.write(p.out,index,v{})\nend)\nend}})\nlocal pipeline=device:pipeline(program)",
            self.steps.len() - 1
        )
        .unwrap();
        // Existing GPU APIs require positive physical allocations. An empty logical tensor
        // retains one padding element, never dispatches and reads back as an empty Lua buffer.
        let bytes = (n * 4).max(4);
        for slot in 0..self.slots.len() {
            writeln!(s, "local g{slot}=device:buffer({bytes},'storage')").unwrap();
        }
        writeln!(s, "local output=device:buffer({bytes},'storage')\nlocal pass=pipeline:bind('pass',{{").unwrap();
        // Jess pass binding order follows sorted declaration keys, not source insertion order:
        // 'out' precedes 's0', 's1', ... . Construct keys in the same lexical order.
        writeln!(s, "[0]=output,").unwrap();
        let mut slots: Vec<usize> = (0..self.slots.len()).collect();
        slots.sort_by_key(|id| format!("s{id}"));
        for (binding, slot) in slots.iter().enumerate() {
            writeln!(s, "[{}]=g{slot},", binding + 1).unwrap();
        }
        s.push_str("})\nreturn function(inputs)\n");
        // Validate every source before enqueueing any writes; failures leave no partial upload.
        for slot in 0..self.slots.len() {
            writeln!(s,"local s{slot}=inputs[{}]\nassert(buffer.len(s{slot})=={},'slot shape mismatch')\nfor i=0,{} do local x=buffer.readf32(s{slot},i*4); assert(x==math.floor(x) and math.abs(x)<=64,'unsupported integer-exact input') end",slot+1,n*4,i64::try_from(n).expect("bounded")-1).unwrap();
        }
        if n == 0 {
            s.push_str("return buffer.create(0)\nend\nend\n");
            return Ok(s);
        }
        for slot in 0..self.slots.len() {
            writeln!(s, "g{slot}:write(0,s{slot})").unwrap();
        }
        writeln!(s,"device:dispatch({{pipeline=pipeline,pass=pass,workgroups={}}})\nreturn output:readLater():wait()\nend\nend",n.div_ceil(64)).unwrap();
        Ok(s)
    }
}
