//! The per-element reference interpreter, kept as the testing oracle and the benchmark baseline. It takes
//! the steps of `content/docs/compute-numerics.md` one at a time, and that page decides where they differ.
//! It dispatches every instruction for every output element through the checked `View::at`,
//! exactly as the first prototype did. It is deliberately not an optimized path.
use crate::Result;
use crate::compute::graph::{Instruction, Map, Pair, Reduce};
use crate::compute::kernels::settled;
use crate::compute::program::Program;
use crate::compute::reduction::{LANES, exp_nonpositive};
use crate::compute::{Budget, Tensor, View, error, math};
use std::sync::Arc;

fn relu(value: f32) -> f32 {
    if value <= 0.0 { 0.0 } else { value }
}
/// The lesser, as the contract words it: NaN if either is, and of two equal values the negative zero.
fn lesser(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == b {
        if a.is_sign_negative() { a } else { b }
    } else if a < b {
        a
    } else {
        b
    }
}
/// The greater: NaN if either is, and of two equal values the positive zero.
fn greater(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == b {
        if a.is_sign_positive() { a } else { b }
    } else if a > b {
        a
    } else {
        b
    }
}
fn pair(operation: Pair, a: f32, b: f32) -> f32 {
    match operation {
        Pair::Sub => a - b,
        Pair::Div => a / b,
        Pair::Min => lesser(a, b),
        Pair::Max => greater(a, b),
    }
}
/// The exact operations in their own words. The approximated ones are their definitions in
/// [`crate::compute::math`], as softmax here is its kernel's exponential: the contract is those bits,
/// which that module's tests hold to the platform's f64 functions.
fn map(operation: Map, value: f32) -> f32 {
    match operation {
        Map::Abs => value.abs(),
        Map::Sqrt => value.sqrt(),
        Map::Rsqrt => 1.0 / value.sqrt(),
        approximated => approximated.of(value),
    }
}
fn kept(value: f32, condition: f32, other: f32) -> f32 {
    if condition > 0.0 { value } else { other }
}
/// One element of what an elementwise instruction or a constant gives, its operands' elements read
/// through `read`, and `None` for any other instruction.
fn element(op: Instruction, read: impl Fn(usize) -> f32) -> Option<f32> {
    Some(match op {
        Instruction::Constant(value) => value,
        Instruction::Add(a, b) => read(a) + read(b),
        Instruction::Mul(a, b) => read(a) * read(b),
        Instruction::Relu(a) => relu(read(a)),
        Instruction::Pair(operation, a, b) => pair(operation, read(a), read(b)),
        Instruction::Map(operation, a) => map(operation, read(a)),
        Instruction::Clamp(a, least, most) => lesser(greater(read(a), least), most),
        Instruction::Keep(a, condition, other) => kept(read(a), read(condition), read(other)),
        Instruction::Slot(_)
        | Instruction::MatMul(..)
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
        | Instruction::Normalize(..) => return None,
    })
}

impl Program {
    /// Evaluates the graph one element at a time. Fused when it has no matmul.
    #[allow(clippy::too_many_lines)] // One arm for each operation.
    pub fn run_reference(&self, inputs: &[View<'_>], budget: &Arc<Budget>) -> Result<Tensor> {
        self.check(inputs)?;
        let [shape] = *self.outputs() else {
            return Err(error("a program of several outputs is evaluated by run_reference_each"));
        };
        // Nothing but inputs and what `element` gives of them.
        let alone = |op: Instruction| matches!(op, Instruction::Slot(_)) || element(op, |_| 0.0).is_some();
        let fused = self.steps.iter().all(|step| alone(step.op));
        if fused {
            let mut output = budget.allocate(shape.elements()? * 4)?;
            self.reference_into(inputs, &mut output.bytes);
            return Tensor::contiguous(output, shape);
        }
        Ok(self.materialized(inputs, budget)?.pop().expect("nonempty compiled graph"))
    }

    /// [`Self::run_reference`] for a program of any number of outputs: each of them, in order, as the
    /// value of its step, with every step evaluated once and whole.
    pub fn run_reference_each(&self, inputs: &[View<'_>], budget: &Arc<Budget>) -> Result<Vec<Tensor>> {
        self.check(inputs)?;
        let values = self.materialized(inputs, budget)?;
        Ok(self.roots.iter().map(|root| values[*root].clone()).collect())
    }

    /// Every step's value, in the increasing-k order the numerical contract specifies.
    fn materialized(&self, inputs: &[View<'_>], budget: &Arc<Budget>) -> Result<Vec<Tensor>> {
        let mut values: Vec<Tensor> = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            if let Instruction::Slot(id) = step.op {
                let view = inputs[id];
                let (rows, cols) = view.shape.dims();
                let mut copy = budget.allocate(view.shape.elements()? * 4)?;
                for row in 0..rows {
                    for col in 0..cols {
                        let at = (row * cols + col) * 4;
                        copy.bytes[at..at + 4].copy_from_slice(&view.at(row, col).to_le_bytes());
                    }
                }
                values.push(Tensor::contiguous(copy, view.shape)?);
                continue;
            }
            let (rows, cols) = step.shape.dims();
            refuse_unnamed(step.op, &values, rows, cols)?;
            let mut output = budget.allocate(step.shape.elements()? * 4)?;
            let value = |id: usize| values[id].borrow();
            // Every other operation computes, and gives one NaN.
            let moves = matches!(
                step.op,
                Instruction::Transpose(_)
                    | Instruction::Gather(..)
                    | Instruction::ConcatRows(..)
                    | Instruction::SliceRows(..)
            );
            for row in 0..rows {
                for col in 0..cols {
                    let elementwise = element(step.op, |id| value(id).at(row, col));
                    let alone = elementwise.or_else(|| moved(step.op, &values, rows, row, col));
                    let result = if let Some(result) = alone {
                        result
                    } else {
                        match step.op {
                            Instruction::Normalize(a, epsilon, center) => {
                                normalize_reference(value(a), row, col, epsilon, center)
                            }
                            Instruction::Softmax(a) => {
                                let input = value(a);
                                let width = input.shape.dims().1;
                                let mut maximum = f64::NEG_INFINITY;
                                let mut positive = 0u32;
                                let mut nan = false;
                                for c in 0..width {
                                    let v = input.at(row, c);
                                    nan |= v.is_nan();
                                    positive += u32::from(v == f32::INFINITY);
                                    maximum = maximum.max(f64::from(v));
                                }
                                let v = input.at(row, col);
                                let probability = if nan {
                                    f64::NAN
                                } else if positive != 0 {
                                    if v == f32::INFINITY { 1.0 / f64::from(positive) } else { 0.0 }
                                } else if maximum == f64::NEG_INFINITY {
                                    0.0
                                } else {
                                    let denominator =
                                        lane_sum(width, |c| exp_nonpositive(f64::from(input.at(row, c)) - maximum));
                                    exp_nonpositive(f64::from(v) - maximum) / denominator
                                };
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    probability as f32
                                }
                            }
                            Instruction::Transpose(a) => value(a).at(col, row),
                            Instruction::SumRows(a) => {
                                let input = value(a);
                                (0..input.shape.dims().1).fold(0.0f32, |acc, c| acc + input.at(row, c))
                            }
                            Instruction::Reduce(operation, a) => reduced(operation, value(a), row, col),
                            Instruction::MatMul(a, b) => {
                                let (a, b) = (value(a), value(b));
                                let mut sum = 0.0f32;
                                for k in 0..a.shape.dims().1 {
                                    sum += a.at(row, k) * b.at(k, col);
                                }
                                sum
                            }
                            _ => unreachable!("an input is already materialized, and the rest are elementwise"),
                        }
                    };
                    let result = if moves { result } else { settled(result) };
                    let at = (row * cols + col) * 4;
                    output.bytes[at..at + 4].copy_from_slice(&result.to_le_bytes());
                }
            }
            values.push(Tensor::contiguous(output, step.shape)?);
        }
        Ok(values)
    }

    /// The fused per-element loop, writing to caller storage: one instruction dispatch for each
    /// node of the graph for each output element.
    pub fn reference_into(&self, inputs: &[View<'_>], out: &mut [u8]) {
        let (rows, cols) = self.output_shape().dims();
        let mut registers = vec![0.0f32; self.steps.len()];
        for row in 0..rows {
            for col in 0..cols {
                for (i, step) in self.steps.iter().enumerate() {
                    let value = match step.op {
                        Instruction::Slot(id) => inputs[id].at(row, col),
                        op => element(op, |id| registers[id]).expect("fused graphs have no matmul"),
                    };
                    registers[i] = if matches!(step.op, Instruction::Slot(_)) { value } else { settled(value) };
                }
                let at = (row * cols + col) * 4;
                out[at..at + 4].copy_from_slice(&registers[registers.len() - 1].to_le_bytes());
            }
        }
    }
}

/// The row kernels' f64 accumulation contract, one element at a time.
/// One element of what an instruction that reads whole rows gives, of a result of `rows` rows: one
/// that moves them, multiplies the matrices they make up or measures them from each other. `None` for
/// any other instruction.
fn moved(op: Instruction, values: &[Tensor], rows: usize, row: usize, col: usize) -> Option<f32> {
    let value = |id: usize| values[id].borrow();
    Some(match op {
        Instruction::Gather(table, indices) => {
            let table = value(table);
            // Every number was found to name a row before the step began.
            numbered(value(indices).at(row, 0), table.shape.dims().0).map_or(f32::NAN, |from| table.at(from, col))
        }
        Instruction::ScatterAdd(updates, indices) => {
            let (updates, indices) = (value(updates), value(indices));
            let count = updates.shape.dims().0;
            let to = |n: usize| numbered(indices.at(n, 0), rows);
            let here = (0..count).filter(|n| to(*n) == Some(row));
            here.fold(0.0f32, |sum, n| sum + updates.at(n, col))
        }
        Instruction::ConcatRows(above, below) => {
            let above = value(above);
            let over = above.shape.dims().0;
            if row < over { above.at(row, col) } else { value(below).at(row - over, col) }
        }
        Instruction::SliceRows(a, first) => value(a).at(first + row, col),
        Instruction::MatMulEach(a, b, count) => {
            let (a, b) = (value(a), value(b));
            let inner = a.shape.dims().1;
            // The product this row is in, and so the first of the right side's rows it meets.
            let first = row / (rows / count) * inner;
            let mut sum = 0.0f32;
            for k in 0..inner {
                sum += a.at(row, k) * b.at(first + k, col);
            }
            sum
        }
        Instruction::Distances(a, b) => {
            let (a, b) = (value(a), value(b));
            let mut sum = 0.0f32;
            for k in 0..a.shape.dims().1 {
                let apart = a.at(row, k) - b.at(col, k);
                sum += apart * apart;
            }
            sum
        }
        _ => return None,
    })
}

/// A refusal if `op` moves rows by number and one of its numbers names no row, found by counting, as
/// `numbered` finds a row. A result of no elements is no work, as the kernels have it, so its
/// numbers are not read.
fn refuse_unnamed(op: Instruction, values: &[Tensor], rows: usize, cols: usize) -> Result<()> {
    let numbers = match op {
        _ if rows * cols == 0 => None,
        Instruction::Gather(table, indices) => Some((indices, values[table].borrow().shape.dims().0)),
        Instruction::ScatterAdd(_, indices) => Some((indices, rows)),
        _ => None,
    };
    if let Some((indices, named)) = numbers {
        let indices = values[indices].borrow();
        if (0..indices.shape.dims().0).any(|n| numbered(indices.at(n, 0), named).is_none()) {
            return Err(crate::compute::error(crate::compute::gather::NO_ROW));
        }
    }
    Ok(())
}

/// The row of `rows` that has the number `index`, found by counting up to it.
fn numbered(index: f32, rows: usize) -> Option<usize> {
    #[allow(clippy::cast_precision_loss, clippy::float_cmp)] // A row number is exact, or it is no row's.
    (0..rows).find(|row| *row as f32 == index)
}

/// Column `col` of what `row` of `input` reduces to, worked out from the row's elements each time.
fn reduced(operation: Reduce, input: View<'_>, row: usize, col: usize) -> f32 {
    let width = input.shape.dims().1;
    let at = |c: usize| input.at(row, c);
    // Where the row's elements stand from the greatest down, or from the least up: a NaN ahead of any
    // number, and of two NaNs or two equal numbers the one in the earlier column.
    let ahead = |one: usize, other: usize, greatest: bool| {
        let (a, b) = (at(one), at(other));
        let strictly = if a.is_nan() || b.is_nan() {
            a.is_nan() && !b.is_nan()
        } else if greatest {
            a > b
        } else {
            a < b
        };
        let behind = if a.is_nan() || b.is_nan() {
            b.is_nan() && !a.is_nan()
        } else if greatest {
            b > a
        } else {
            b < a
        };
        strictly || (!behind && one < other)
    };
    // The column standing `place` from the front: exactly `place` others are ahead of it.
    let standing = |place: usize, greatest: bool| {
        (0..width)
            .find(|c| (0..width).filter(|other| other != c && ahead(*other, *c, greatest)).count() == place)
            .expect("the order is total, so every place has its column")
    };
    #[allow(clippy::cast_precision_loss)] // The graph takes no more columns than f32 counts exactly.
    match operation {
        Reduce::Max => (1..width).fold(at(0), |held, c| greater(held, at(c))),
        Reduce::Min => (1..width).fold(at(0), |held, c| lesser(held, at(c))),
        Reduce::Mean => (0..width).fold(0.0f32, |sum, c| sum + at(c)) / width as f32,
        Reduce::LogSumExp => {
            let maximum = (1..width).fold(at(0), |held, c| greater(held, at(c)));
            if maximum.is_nan() || maximum.is_infinite() {
                return maximum;
            }
            let maximum = f64::from(maximum);
            let total = lane_sum(width, |c| exp_nonpositive(f64::from(at(c)) - maximum));
            #[allow(clippy::cast_possible_truncation)]
            {
                (maximum + math::log_wide(total)) as f32
            }
        }
        Reduce::ArgMax => standing(0, true) as f32,
        Reduce::ArgMin => standing(0, false) as f32,
        Reduce::Top(_) => at(standing(col, true)),
    }
}

fn lane_sum(width: usize, term: impl Fn(usize) -> f64) -> f64 {
    let mut totals = [0.0f64; LANES];
    for c in 0..width {
        totals[c % LANES] += term(c);
    }
    totals[0] + totals[1] + totals[2] + totals[3]
}

/// The first softmax kernel: the platform's `exp`, twice per element and with no scratch. Kept as
/// the baseline the current kernel is measured against, and as a check on it. Its bits depend on
/// the host's math library, which the current kernel's do not.
pub fn softmax_platform_exp(values: &[f32], out: &mut [f32]) {
    assert_eq!(values.len(), out.len());
    if values.is_empty() {
        return;
    }
    if values.iter().any(|v| v.is_nan()) {
        out.fill(f32::NAN);
        return;
    }
    let infinities = values.iter().filter(|v| **v == f32::INFINITY).count();
    if infinities != 0 {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let probability = (1.0 / infinities as f64) as f32;
        for (slot, value) in out.iter_mut().zip(values) {
            *slot = if *value == f32::INFINITY { probability } else { 0.0 };
        }
        return;
    }
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        out.fill(0.0);
        return;
    }
    let max = f64::from(max);
    let total: f64 = values.iter().map(|v| (f64::from(*v) - max).exp()).sum();
    for (slot, value) in out.iter_mut().zip(values) {
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = ((f64::from(*value) - max).exp() / total) as f32;
        }
    }
}

fn normalize_reference(input: View<'_>, row: usize, col: usize, epsilon: f64, center: bool) -> f32 {
    let width = input.shape.dims().1;
    #[allow(clippy::cast_precision_loss)]
    let count = width as f64;
    let mean = if center { lane_sum(width, |c| f64::from(input.at(row, c))) / count } else { 0.0 };
    let variance = lane_sum(width, |c| {
        let d = f64::from(input.at(row, c)) - mean;
        d * d
    });
    #[allow(clippy::cast_possible_truncation)]
    {
        ((f64::from(input.at(row, col)) - mean) / (variance / count + epsilon).sqrt()) as f32
    }
}
