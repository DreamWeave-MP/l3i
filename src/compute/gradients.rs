//! Gradients: each operation's rule against central differences of the operation itself, both
//! worked in f64 by an interpreter written here; the same gradients in f32 every way a program
//! runs; answers worked out by hand; and a small network trained to the same bits everywhere.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]
use super::batched::mixed;
use super::outputs::{Given, every_way};
use super::rowwise::{domain, slot};
use super::tests::isas;
use crate::compute::graph::Instruction;
use crate::compute::kernels::CHUNK;
use crate::compute::*;

/// One step's value in f64, read as an elementwise operation reads it: a dimension of one repeats.
struct Wide {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
}
impl Wide {
    fn at(&self, row: usize, col: usize) -> f64 {
        self.values[(if self.rows == 1 { 0 } else { row }) * self.cols + if self.cols == 1 { 0 } else { col }]
    }
    fn row(&self, row: usize) -> Vec<f64> {
        (0..self.cols).map(|col| self.at(row, col)).collect()
    }
}
/// The row a number names of `rows`, as [`crate::compute::gather::named`] has it.
fn named(number: f64, rows: usize) -> Option<usize> {
    (number >= 0.0 && number.fract() == 0.0 && number < rows as f64).then_some(number as usize)
}
/// One element of what `op` gives of the steps before it, by the operation's definition in f64 and
/// nothing of its kernels. No input here is a NaN, an infinity or a tie, so those rules are left out.
fn element(op: Instruction, steps: &[Wide], row: usize, col: usize) -> f64 {
    let at = |id: usize| steps[id].at(row, col);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    match op {
        Instruction::Constant(value) => f64::from(value),
        Instruction::Add(a, b) => at(a) + at(b),
        Instruction::Mul(a, b) => at(a) * at(b),
        Instruction::Relu(a) => at(a).max(0.0),
        Instruction::Pair(Pair::Sub, a, b) => at(a) - at(b),
        Instruction::Pair(Pair::Div, a, b) => at(a) / at(b),
        Instruction::Pair(Pair::Min, a, b) => at(a).min(at(b)),
        Instruction::Pair(Pair::Max, a, b) => at(a).max(at(b)),
        Instruction::Map(Map::Abs, a) => at(a).abs(),
        Instruction::Map(Map::Sqrt, a) => at(a).sqrt(),
        Instruction::Map(Map::Rsqrt, a) => 1.0 / at(a).sqrt(),
        Instruction::Map(Map::Exp, a) => at(a).exp(),
        Instruction::Map(Map::Log, a) => at(a).ln(),
        Instruction::Map(Map::Sigmoid, a) => sigmoid(at(a)),
        Instruction::Map(Map::Tanh, a) => at(a).tanh(),
        Instruction::Map(Map::Silu, a) => at(a) * sigmoid(at(a)),
        Instruction::Map(Map::Gelu, a) => {
            let x = at(a);
            0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x)).tanh())
        }
        Instruction::Clamp(a, least, most) => at(a).max(f64::from(least)).min(f64::from(most)),
        Instruction::Keep(a, condition, other) => {
            if at(condition) > 0.0 {
                at(a)
            } else {
                at(other)
            }
        }
        Instruction::SumRows(a) => steps[a].row(row).iter().sum(),
        Instruction::Reduce(operation, a) => {
            let values = steps[a].row(row);
            let greatest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let least = values.iter().copied().fold(f64::INFINITY, f64::min);
            match operation {
                Reduce::Max => greatest,
                Reduce::Min => least,
                Reduce::Mean => values.iter().sum::<f64>() / values.len() as f64,
                Reduce::LogSumExp => greatest + values.iter().map(|v| (v - greatest).exp()).sum::<f64>().ln(),
                Reduce::ArgMax => values.iter().position(|v| *v == greatest).unwrap() as f64,
                Reduce::ArgMin => values.iter().position(|v| *v == least).unwrap() as f64,
                Reduce::Top(_) => {
                    let mut sorted = values;
                    sorted.sort_by(|a, b| b.total_cmp(a));
                    sorted[col]
                }
            }
        }
        Instruction::Softmax(a) => {
            let values = steps[a].row(row);
            let greatest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (values[col] - greatest).exp() / values.iter().map(|v| (v - greatest).exp()).sum::<f64>()
        }
        Instruction::Transpose(a) => steps[a].at(col, row),
        Instruction::Normalize(a, epsilon, center) => {
            let values = steps[a].row(row);
            let count = values.len() as f64;
            let mean = if center { values.iter().sum::<f64>() / count } else { 0.0 };
            let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count;
            (values[col] - mean) / (variance + epsilon).sqrt()
        }
        Instruction::MatMul(a, b) => (0..steps[a].cols).map(|k| steps[a].at(row, k) * steps[b].at(k, col)).sum(),
        Instruction::Gather(table, indices) => {
            named(steps[indices].at(row, 0), steps[table].rows).map_or(f64::NAN, |from| steps[table].at(from, col))
        }
        Instruction::ConcatRows(above, below) => {
            let over = steps[above].rows;
            if row < over { steps[above].at(row, col) } else { steps[below].at(row - over, col) }
        }
        Instruction::SliceRows(a, first) => steps[a].at(first + row, col),
        Instruction::MatMulEach(a, b, count) => {
            let (m, k) = (steps[a].rows / count, steps[a].cols);
            (0..k).map(|inner| steps[a].at(row, inner) * steps[b].at(row / m * k + inner, col)).sum()
        }
        Instruction::Distances(a, b) => {
            (0..steps[a].cols).map(|c| (steps[a].at(row, c) - steps[b].at(col, c)).powi(2)).sum()
        }
        Instruction::Slot(_) | Instruction::ScatterAdd(..) => unreachable!("these are whole steps"),
    }
}
/// Every output of `program` in f64, from inputs in f64.
fn wide(program: &Program, inputs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut steps: Vec<Wide> = Vec::with_capacity(program.steps.len());
    for step in &program.steps {
        let (rows, cols) = step.shape.dims();
        let mut values = vec![0.0; rows * cols];
        match step.op {
            Instruction::Slot(id) => values.copy_from_slice(&inputs[id]),
            Instruction::ScatterAdd(updates, indices) => {
                for update in 0..steps[updates].rows {
                    match named(steps[indices].at(update, 0), rows) {
                        Some(to) => {
                            for col in 0..cols {
                                values[to * cols + col] += steps[updates].at(update, col);
                            }
                        }
                        None => values.fill(f64::NAN),
                    }
                }
            }
            op => {
                for (at, value) in values.iter_mut().enumerate() {
                    *value = element(op, &steps, at / cols, at % cols);
                }
            }
        }
        steps.push(Wide { rows, cols, values });
    }
    program.roots.iter().map(|root| steps[*root].values.clone()).collect()
}

/// What an input of a case holds.
#[derive(Clone, Copy)]
enum Kind {
    /// Either sign, from a quarter to two and a bit in size: clear of zero, where `relu` and `abs` turn.
    Any,
    /// From a half to two and a half.
    Positive,
    /// These row numbers, which nothing is differentiated for.
    Numbers(&'static [f32]),
}
fn values(kind: Kind, count: usize, seed: u32) -> Vec<f32> {
    let spread = mixed(count, seed);
    match kind {
        Kind::Any => spread.iter().map(|v| v / 2.0 + 0.25f32.copysign(*v)).collect(),
        Kind::Positive => spread.iter().map(|v| v.abs() / 2.0 + 0.5).collect(),
        Kind::Numbers(numbers) => numbers.to_vec(),
    }
}
/// How far an element is moved either way for a central difference.
const STEP: f64 = 1.0e-5;
type Build = fn(&[Expr]) -> crate::Result<Expr>;
type Case = (&'static str, &'static [(usize, usize, Kind)], Build);

/// The gradients of `build`'s expression for every input that is not row numbers, seeded with
/// weights of the expression's own shape: against central differences of the weighted sum of the
/// expression in f64, and in f32 every way a program runs against the same gradients in f64.
fn differentiated((name, given, build): Case) {
    let domain = domain();
    let slots: Vec<Expr> =
        given.iter().enumerate().map(|(id, (rows, cols, _))| slot(id, *rows, *cols, &domain)).collect();
    let y = build(&slots).unwrap();
    let (rows, cols) = y.shape().dims();
    let seed = slot(given.len(), rows, cols, &domain);
    let asked: Vec<usize> = (0..given.len()).filter(|id| !matches!(given[*id].2, Kind::Numbers(_))).collect();
    let wrt: Vec<&Expr> = asked.iter().map(|id| &slots[*id]).collect();
    let gradients = y.gradients(&wrt, Some(&seed)).unwrap();
    for (gradient, of) in gradients.iter().zip(&wrt) {
        assert_eq!(gradient.shape(), of.shape(), "{name}");
    }
    let mut inputs: Vec<Vec<f32>> =
        given.iter().enumerate().map(|(id, (rows, cols, kind))| values(*kind, rows * cols, 11 + id as u32)).collect();
    inputs.push(values(Kind::Any, rows * cols, 97));
    let exact: Vec<Vec<f64>> = inputs.iter().map(|input| input.iter().map(|v| f64::from(*v)).collect()).collect();
    // The expression beside its gradients, as a script compiles them: it reads every input.
    let outputs: Vec<&Expr> = std::iter::once(&y).chain(&gradients).collect();
    let program = Expr::compile_each(&outputs, Numeric::Strict).unwrap();
    let forward = y.compile().unwrap();
    let weighed = |inputs: &[Vec<f64>]| -> f64 {
        wide(&forward, inputs)[0].iter().zip(&exact[given.len()]).map(|(value, weight)| value * weight).sum()
    };
    let derived = wide(&program, &exact);
    for (nth, id) in asked.iter().enumerate() {
        for element in 0..exact[*id].len() {
            let moved = |by: f64| {
                let mut inputs = exact.clone();
                inputs[*id][element] += by;
                weighed(&inputs)
            };
            let (slope, rule) = ((moved(STEP) - moved(-STEP)) / (2.0 * STEP), derived[1 + nth][element]);
            assert!(
                (slope - rule).abs() <= 1.0e-6 * (1.0 + slope.abs()),
                "{name}: input {id} element {element}: the rule gives {rule} and the differences {slope}"
            );
        }
    }
    let shaped: Vec<Given<'_>> = inputs
        .iter()
        .zip(given.iter().map(|(rows, cols, _)| (*rows, *cols)).chain([(rows, cols)]))
        .map(|(values, (rows, cols))| (values.as_slice(), rows, cols))
        .collect();
    let ran = every_way(&outputs, &shaped, Numeric::Strict);
    for (nth, id) in asked.iter().enumerate() {
        for (element, (got, want)) in ran[1 + nth].iter().zip(&derived[1 + nth]).enumerate() {
            assert!(
                (f64::from(*got) - want).abs() <= 1.0e-4 * (1.0 + want.abs()),
                "{name}: input {id} element {element}: {got} in f32 for {want}"
            );
        }
    }
}

/// What the specification's table gives an operand: written there as operations on the operands and
/// the adjoint, and written again here the same way.
type Part = fn(&[Expr; 3]) -> crate::Result<Expr>;

/// Every gradient has the bits of the operations the specification names for it, in its order. The
/// tests above hold the rules to the slopes; this holds their roundings, their zeros and their NaNs.
#[test]
#[allow(clippy::too_many_lines)] // One line for each row of the specification's table.
fn a_gradient_has_the_bits_of_the_operations_the_specification_names() {
    fn one(like: &Expr) -> Expr {
        Expr::constant(1.0, like.domain()).unwrap()
    }
    fn zero(like: &Expr) -> Expr {
        Expr::constant(0.0, like.domain()).unwrap()
    }
    fn less(a: &Expr, b: &Expr) -> crate::Result<Expr> {
        a.pair(Pair::Sub, b)
    }
    fn over(a: &Expr, b: &Expr) -> crate::Result<Expr> {
        a.pair(Pair::Div, b)
    }
    // The value of the operands `a` and `b`, the operand a gradient is for, and the part it is given.
    let cases: &[(&str, Build, usize, Part)] = &[
        ("add", |s| s[0].add(&s[1]), 1, |[_, _, g]| Ok(g.clone())),
        ("sub to a", |s| less(&s[0], &s[1]), 0, |[_, _, g]| Ok(g.clone())),
        ("sub to b", |s| less(&s[0], &s[1]), 1, |[_, _, g]| g.scale(-1.0)),
        ("mul to a", |s| s[0].mul(&s[1]), 0, |[_, b, g]| g.mul(b)),
        ("mul to b", |s| s[0].mul(&s[1]), 1, |[a, _, g]| g.mul(a)),
        ("mul by itself", |s| s[0].mul(&s[0]), 0, |[a, _, g]| g.mul(a)?.add(&g.mul(a)?)),
        ("div to a", |s| over(&s[0], &s[1]), 0, |[_, b, g]| over(g, b)),
        ("div to b", |s| over(&s[0], &s[1]), 1, |[a, b, g]| over(&g.mul(&over(a, b)?)?, b)?.scale(-1.0)),
        ("min to a", |s| s[0].pair(Pair::Min, &s[1]), 0, |[a, b, g]| g.keep(&less(b, a)?, &zero(a))),
        ("min to b", |s| s[0].pair(Pair::Min, &s[1]), 1, |[a, b, g]| zero(a).keep(&less(b, a)?, g)),
        ("max to a", |s| s[0].pair(Pair::Max, &s[1]), 0, |[a, b, g]| g.keep(&less(a, b)?, &zero(a))),
        ("max to b", |s| s[0].pair(Pair::Max, &s[1]), 1, |[a, b, g]| zero(a).keep(&less(a, b)?, g)),
        ("relu", |s| s[0].relu(), 0, |[a, _, g]| g.keep(a, &zero(a))),
        (
            "clamp",
            |s| s[0].clamp(-0.5, 0.75),
            0,
            |[a, _, g]| {
                let (least, most) = (one(a).scale(-0.5)?, one(a).scale(0.75)?);
                zero(a).keep(&less(&least, a)?, &zero(a).keep(&less(a, &most)?, g)?)
            },
        ),
        ("abs", |s| s[0].map(Map::Abs), 0, |[a, _, g]| g.keep(a, &g.scale(-1.0)?.keep(&a.scale(-1.0)?, &zero(a))?)),
        ("where to a", |s| s[0].keep(&s[1], &s[1]), 0, |[a, c, g]| g.keep(c, &zero(a))),
        ("where to b", |s| s[0].keep(&s[0], &s[1]), 1, |[a, _, g]| zero(a).keep(a, g)),
        ("sqrt", |s| s[0].map(Map::Sqrt), 0, |[a, _, g]| over(&g.scale(0.5)?, &a.map(Map::Sqrt)?)),
        (
            "rsqrt",
            |s| s[0].map(Map::Rsqrt),
            0,
            |[a, _, g]| {
                let y = a.map(Map::Rsqrt)?;
                g.mul(&y)?.mul(&y)?.mul(&y)?.scale(-0.5)
            },
        ),
        ("exp", |s| s[0].map(Map::Exp), 0, |[a, _, g]| g.mul(&a.map(Map::Exp)?)),
        ("log", |s| s[0].map(Map::Log), 0, |[a, _, g]| over(g, a)),
        (
            "sigmoid",
            |s| s[0].map(Map::Sigmoid),
            0,
            |[a, _, g]| {
                let y = a.map(Map::Sigmoid)?;
                g.mul(&y)?.mul(&less(&one(a), &y)?)
            },
        ),
        (
            "tanh",
            |s| s[0].map(Map::Tanh),
            0,
            |[a, _, g]| {
                let y = a.map(Map::Tanh)?;
                g.mul(&less(&one(a), &y.mul(&y)?)?)
            },
        ),
        (
            "silu",
            |s| s[0].map(Map::Silu),
            0,
            |[a, _, g]| {
                let s = a.map(Map::Sigmoid)?;
                g.mul(&s)?.mul(&one(a).add(&a.mul(&less(&one(a), &s)?)?)?)
            },
        ),
        (
            "gelu",
            |s| s[0].map(Map::Gelu),
            0,
            |[a, _, g]| {
                let (c, k) = (f32::from_bits(0x3fcc_422a), 0.044_715f32);
                let q = a.mul(a)?;
                let s = a.add(&a.mul(&q)?.scale(k)?)?.scale(c)?.map(Map::Sigmoid)?;
                let slope = one(a).add(&q.scale(3.0 * k)?)?.scale(c)?;
                g.mul(&s.add(&a.mul(&s)?.mul(&less(&one(a), &s)?)?.mul(&slope)?)?)
            },
        ),
        (
            "logSumExpRows",
            |s| s[0].reduce(Reduce::LogSumExp)?.mul(&s[1]),
            0,
            |[a, b, g]| g.mul(b)?.sum_rows()?.mul(&a.softmax()?),
        ),
        (
            "softmax",
            |s| s[0].softmax(),
            0,
            |[a, _, g]| {
                let y = a.softmax()?;
                let w = g.mul(&y)?;
                less(&w, &y.mul(&w.sum_rows()?)?)
            },
        ),
        (
            "rmsNorm",
            |s| s[0].normalize(1.0e-5, false),
            0,
            |[a, _, g]| {
                let y = a.normalize(1.0e-5, false)?;
                let s = a.mul(a)?.reduce(Reduce::Mean)?.add(&one(a).scale(1.0e-5)?)?.map(Map::Sqrt)?;
                over(&less(g, &y.mul(&g.mul(&y)?.reduce(Reduce::Mean)?)?)?, &s)
            },
        ),
        (
            "layerNorm",
            |s| s[0].normalize(1.0e-5, true),
            0,
            |[a, _, g]| {
                let y = a.normalize(1.0e-5, true)?;
                let d = less(a, &a.reduce(Reduce::Mean)?)?;
                let s = d.mul(&d)?.reduce(Reduce::Mean)?.add(&one(a).scale(1.0e-5)?)?.map(Map::Sqrt)?;
                let inner = less(g, &y.mul(&g.mul(&y)?.reduce(Reduce::Mean)?)?)?;
                over(&less(&inner, &g.reduce(Reduce::Mean)?)?, &s)
            },
        ),
        (
            "matmul",
            |s| s[0].matmul(&s[1].transpose()?)?.matmul(&s[1]),
            0,
            |[_, b, g]| g.matmul(&b.transpose()?)?.matmul(&b.transpose()?.transpose()?),
        ),
        (
            "matmul to b",
            |s| s[0].matmul(&s[0].transpose()?)?.matmul(&s[1]),
            1,
            |[a, _, g]| a.matmul(&a.transpose()?)?.transpose()?.matmul(g),
        ),
        (
            "squaredDistances to b",
            |s| s[0].squared_distances(&s[1])?.matmul(&s[0]),
            1,
            |[a, b, g]| {
                let g = g.matmul(&a.transpose()?)?.transpose()?;
                less(&b.mul(&g.sum_rows()?)?, &g.matmul(a)?)?.scale(2.0)
            },
        ),
        (
            "squaredDistances",
            |s| s[0].squared_distances(&s[1])?.matmul(&s[1]),
            0,
            |[a, b, g]| {
                let g = g.matmul(&b.transpose()?)?;
                less(&a.mul(&g.sum_rows()?)?, &g.matmul(b)?)?.scale(2.0)
            },
        ),
        (
            "maxRows",
            |s| s[0].reduce(Reduce::Max)?.mul(&s[1]),
            0,
            |[a, b, g]| {
                let t = zero(a).keep(&less(&a.reduce(Reduce::Max)?, a)?, &one(a))?;
                over(&g.mul(b)?.sum_rows()?.mul(&t)?, &t.sum_rows()?)
            },
        ),
        (
            "minRows",
            |s| s[0].reduce(Reduce::Min)?.mul(&s[1]),
            0,
            |[a, b, g]| {
                let t = zero(a).keep(&less(a, &a.reduce(Reduce::Min)?)?, &one(a))?;
                over(&g.mul(b)?.sum_rows()?.mul(&t)?, &t.sum_rows()?)
            },
        ),
        (
            "meanRows",
            |s| s[0].reduce(Reduce::Mean)?.mul(&s[1]),
            0,
            |[a, b, g]| over(&g.mul(b)?.sum_rows()?, &one(a).scale(5.0)?),
        ),
        // Over the columns first, and then over the rows.
        (
            "one element repeated",
            |s| s[0].mul(&s[1].sum_rows()?.transpose()?.sum_rows()?),
            1,
            |[a, _, g]| g.mul(a)?.sum_rows()?.transpose()?.sum_rows(),
        ),
        (
            "a row repeated",
            |s| s[0].mul(&s[1].slice_rows(0, 1)?),
            1,
            |[a, _, g]| {
                let part = g.mul(a)?.transpose()?.sum_rows()?.transpose()?;
                part.concat_rows(&zero(a).keep(&a.slice_rows(1, 3)?, &zero(a))?)
            },
        ),
    ];
    let domain = domain();
    let s = [slot(0, 4, 5, &domain), slot(1, 4, 5, &domain), slot(2, 4, 5, &domain)];
    let finite = |seed| mixed(20, seed).iter().map(|value| value * 0.3).collect::<Vec<f32>>();
    // Rows of ordinary values, then each value with a special meaning in each operand, two rows of them
    // apart from the rest, since a row's normalization or sum gives a NaN to the whole row.
    let special = [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0e-42, f32::MAX, -f32::MAX, 0.75, -0.5];
    let placed = |seed, by: usize| {
        let mut values = finite(seed);
        for (at, value) in values[10..].iter_mut().enumerate() {
            *value = special[(at * 3 + by) % special.len()];
        }
        values
    };
    for (first, second, third) in [
        (finite(3), finite(5), finite(7)),
        (placed(3, 0), finite(5), finite(7)),
        (finite(3), placed(5, 1), finite(7)),
        (finite(3), finite(5), placed(7, 2)),
        (placed(3, 4), placed(5, 5), placed(7, 9)),
    ] {
        let inputs: [Given<'_>; 3] = [(&first, 4, 5), (&second, 4, 5), (&third, 4, 5)];
        for (name, build, of, part) in cases {
            let value = build(&s).unwrap();
            let gradient = value.gradients(&[&s[*of]], Some(&s[2])).unwrap().pop().unwrap();
            let named = part(&s).unwrap().keep(&s[0], &part(&s).unwrap()).unwrap();
            // Beside what reads every slot, as a program has to.
            let read = s[0].add(&s[1]).unwrap().add(&s[2]).unwrap();
            let whole = gradient.keep(&s[0], &gradient).unwrap();
            let got = every_way(&[&read, &whole, &named], &inputs, Numeric::Strict);
            let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got[1]), bits(&got[2]), "{name}, of {first:?}, {second:?} and {third:?}");
        }
    }
}

const WHOLE: (usize, usize, Kind) = (3, 4, Kind::Any);
const ROW: (usize, usize, Kind) = (1, 4, Kind::Any);
const COLUMN: (usize, usize, Kind) = (3, 1, Kind::Any);
const ABOVE_ZERO: (usize, usize, Kind) = (3, 4, Kind::Positive);

#[test]
fn every_elementwise_rule_is_the_slope_of_its_operation_whatever_is_repeated() {
    let cases: &[Case] = &[
        ("add of a row", &[WHOLE, ROW], |s| s[0].add(&s[1])),
        ("add of a column", &[WHOLE, COLUMN], |s| s[0].add(&s[1])),
        ("add of one element", &[WHOLE, (1, 1, Kind::Any)], |s| s[1].add(&s[0])),
        ("add of a row and a column", &[ROW, COLUMN], |s| s[0].add(&s[1])),
        ("mul", &[WHOLE, ROW], |s| s[0].mul(&s[1])),
        ("mul by itself", &[WHOLE], |s| s[0].mul(&s[0])),
        ("scale", &[WHOLE], |s| s[0].scale(-2.5)),
        ("sub", &[COLUMN, ROW], |s| s[0].pair(Pair::Sub, &s[1])),
        ("div", &[WHOLE, (1, 4, Kind::Positive)], |s| s[0].pair(Pair::Div, &s[1])),
        ("div into a row", &[ROW, ABOVE_ZERO], |s| s[0].pair(Pair::Div, &s[1])),
        ("min", &[WHOLE, WHOLE], |s| s[0].pair(Pair::Min, &s[1])),
        ("min with a row", &[ROW, WHOLE], |s| s[0].pair(Pair::Min, &s[1])),
        ("max", &[WHOLE, ROW], |s| s[0].pair(Pair::Max, &s[1])),
        ("relu", &[WHOLE], |s| s[0].relu()),
        ("abs", &[WHOLE], |s| s[0].map(Map::Abs)),
        ("sqrt", &[ABOVE_ZERO], |s| s[0].map(Map::Sqrt)),
        ("rsqrt", &[ABOVE_ZERO], |s| s[0].map(Map::Rsqrt)),
        ("exp", &[WHOLE], |s| s[0].map(Map::Exp)),
        ("log", &[ABOVE_ZERO], |s| s[0].map(Map::Log)),
        ("sigmoid", &[WHOLE], |s| s[0].map(Map::Sigmoid)),
        ("tanh", &[WHOLE], |s| s[0].map(Map::Tanh)),
        ("silu", &[WHOLE], |s| s[0].map(Map::Silu)),
        ("gelu", &[WHOLE], |s| s[0].map(Map::Gelu)),
        ("clamp", &[WHOLE], |s| s[0].clamp(-0.9, 1.1)),
        ("keep", &[WHOLE, WHOLE, ROW], |s| s[0].keep(&s[1], &s[2])),
        ("keep of a row by a column", &[ROW, COLUMN, WHOLE], |s| s[0].keep(&s[1], &s[2])),
    ];
    for case in cases {
        differentiated(*case);
    }
}

#[test]
fn every_rule_for_rows_and_products_is_the_slope_of_its_operation() {
    let cases: &[Case] = &[
        ("sumRows", &[WHOLE], |s| s[0].sum_rows()),
        ("meanRows", &[WHOLE], |s| s[0].reduce(Reduce::Mean)),
        ("logSumExpRows", &[WHOLE], |s| s[0].reduce(Reduce::LogSumExp)),
        ("maxRows", &[WHOLE], |s| s[0].reduce(Reduce::Max)),
        ("minRows", &[WHOLE], |s| s[0].reduce(Reduce::Min)),
        ("argmaxRows", &[WHOLE, COLUMN], |s| s[0].reduce(Reduce::ArgMax)?.mul(&s[1])),
        ("argminRows", &[WHOLE, COLUMN], |s| s[0].reduce(Reduce::ArgMin)?.mul(&s[1])),
        ("softmax", &[WHOLE], |s| s[0].softmax()),
        ("transpose", &[WHOLE], |s| s[0].transpose()),
        ("normalize about the mean", &[WHOLE], |s| s[0].normalize(1.0e-5, true)),
        ("normalize by the root mean square", &[WHOLE], |s| s[0].normalize(1.0e-5, false)),
        ("matmul", &[WHOLE, (4, 2, Kind::Any)], |s| s[0].matmul(&s[1])),
        ("gather", &[(5, 3, Kind::Any), (4, 1, Kind::Numbers(&[3.0, 0.0, 3.0, 1.0]))], |s| s[0].gather(&s[1])),
        ("scatterAdd", &[(4, 3, Kind::Any), (4, 1, Kind::Numbers(&[2.0, 0.0, 2.0, 4.0]))], |s| {
            s[0].scatter_add(&s[1], 5)
        }),
        ("concatRows", &[(2, 3, Kind::Any), (3, 3, Kind::Any)], |s| s[0].concat_rows(&s[1])),
        ("sliceRows from the middle", &[(5, 3, Kind::Any)], |s| s[0].slice_rows(1, 3)),
        ("sliceRows from the top", &[(5, 3, Kind::Any)], |s| s[0].slice_rows(0, 2)),
        ("sliceRows to the end", &[(5, 3, Kind::Any)], |s| s[0].slice_rows(3, 2)),
        ("sliceRows of every row", &[(5, 3, Kind::Any)], |s| s[0].slice_rows(0, 5)),
        ("matmulEach", &[(4, 3, Kind::Any), (6, 2, Kind::Any)], |s| s[0].matmul_each(&s[1], 2)),
        ("matmulEach of one", &[(2, 3, Kind::Any), (3, 2, Kind::Any)], |s| s[0].matmul_each(&s[1], 1)),
        ("squaredDistances", &[WHOLE, (2, 4, Kind::Any)], |s| s[0].squared_distances(&s[1])),
        ("squaredDistances from itself", &[WHOLE], |s| s[0].squared_distances(&s[0])),
    ];
    for case in cases {
        differentiated(*case);
    }
}

#[test]
fn rules_compose_through_what_is_shared_repeated_and_reduced() {
    let cases: &[Case] = &[
        // A layer, its softmax and the log of that: what a classifier's loss is made of.
        ("a layer", &[WHOLE, (4, 2, Kind::Any), (1, 2, Kind::Any)], |s| {
            s[0].matmul(&s[1])?.add(&s[2])?.map(Map::Tanh)?.softmax()?.map(Map::Log)
        }),
        // One value read three times over.
        ("a value shared", &[WHOLE], |s| {
            let squared = s[0].mul(&s[0])?;
            squared.add(&s[0])?.map(Map::Sigmoid)?.mul(&squared)
        }),
        // A column and a row that only an addition spreads, then turned: no adjoint here is the
        // shape of its node until something needs it whole.
        ("a mean added to a row and turned", &[WHOLE, ROW], |s| s[0].reduce(Reduce::Mean)?.add(&s[1])?.transpose()),
        ("a greatest element multiplied out", &[WHOLE, (1, 2, Kind::Any)], |s| s[0].reduce(Reduce::Max)?.matmul(&s[1])),
        ("sums of sums", &[WHOLE], |s| s[0].sum_rows()?.transpose()?.sum_rows()),
        ("a slice of a product joined to its operand", &[(4, 3, Kind::Any), (3, 3, Kind::Any)], |s| {
            s[0].matmul(&s[1])?.slice_rows(1, 2)?.concat_rows(&s[1])
        }),
        (
            "rows gathered, normalized and measured",
            &[(5, 3, Kind::Any), (4, 1, Kind::Numbers(&[4.0, 1.0, 1.0, 0.0]))],
            |s| {
                let rows = s[0].gather(&s[1])?.normalize(1.0e-3, true)?;
                rows.squared_distances(&s[0])
            },
        ),
        // Each rule that needs its adjoint whole, given one a column wide.
        ("a sum with a row, its rows summed", &[WHOLE, ROW], |s| s[0].add(&s[1])?.sum_rows()),
        ("a sum with a column, its rows summed", &[WHOLE, COLUMN], |s| s[0].add(&s[1])?.sum_rows()),
        ("a product's rows summed", &[WHOLE, (4, 2, Kind::Any)], |s| s[0].matmul(&s[1])?.sum_rows()),
        ("a turned matrix's rows summed", &[WHOLE], |s| s[0].transpose()?.sum_rows()),
        ("gathered rows summed", &[(5, 3, Kind::Any), (4, 1, Kind::Numbers(&[3.0, 0.0, 3.0, 1.0]))], |s| {
            s[0].gather(&s[1])?.sum_rows()
        }),
        ("scattered rows summed", &[(4, 3, Kind::Any), (4, 1, Kind::Numbers(&[2.0, 0.0, 2.0, 4.0]))], |s| {
            s[0].scatter_add(&s[1], 5)?.sum_rows()
        }),
        ("joined rows summed", &[(2, 3, Kind::Any), (3, 3, Kind::Any)], |s| s[0].concat_rows(&s[1])?.sum_rows()),
        ("sliced rows summed", &[(5, 3, Kind::Any)], |s| s[0].slice_rows(1, 3)?.sum_rows()),
        ("many products' rows summed", &[(4, 3, Kind::Any), (6, 2, Kind::Any)], |s| {
            s[0].matmul_each(&s[1], 2)?.sum_rows()
        }),
        ("distances' rows summed", &[WHOLE, (2, 4, Kind::Any)], |s| s[0].squared_distances(&s[1])?.sum_rows()),
        ("the greatest of a row about its mean", &[WHOLE], |s| s[0].normalize(1.0e-3, true)?.reduce(Reduce::Max)),
        ("the greatest of a row by its root mean square", &[WHOLE], |s| {
            s[0].normalize(1.0e-3, false)?.reduce(Reduce::Max)
        }),
        ("the greatest of a softmax", &[WHOLE], |s| s[0].softmax()?.reduce(Reduce::Max)),
        // And given one a row high, which rows that are gathered, scattered, joined or measured
        // cannot take as it came: there is one row of it for all of theirs.
        ("gathered rows' columns summed", &[(5, 3, Kind::Any), (4, 1, Kind::Numbers(&[3.0, 0.0, 3.0, 1.0]))], |s| {
            s[0].gather(&s[1])?.transpose()?.sum_rows()
        }),
        ("scattered rows' columns summed", &[(4, 3, Kind::Any), (4, 1, Kind::Numbers(&[2.0, 0.0, 2.0, 4.0]))], |s| {
            s[0].scatter_add(&s[1], 5)?.transpose()?.sum_rows()
        }),
        ("joined rows' columns summed", &[(2, 3, Kind::Any), (3, 3, Kind::Any)], |s| {
            s[0].concat_rows(&s[1])?.transpose()?.sum_rows()
        }),
        ("distances' columns summed", &[WHOLE, (2, 4, Kind::Any)], |s| {
            s[0].squared_distances(&s[1])?.transpose()?.sum_rows()
        }),
        // A normalized row takes its adjoint as it came, whatever its shape: a row, and one element.
        ("the columns of rows about their means summed", &[WHOLE], |s| {
            s[0].normalize(1.0e-3, true)?.transpose()?.sum_rows()
        }),
        ("the columns of rows by their root mean squares summed", &[WHOLE], |s| {
            s[0].normalize(1.0e-3, false)?.transpose()?.sum_rows()
        }),
        ("rows about their means summed whole", &[WHOLE], |s| {
            s[0].normalize(1.0e-3, true)?.sum_rows()?.transpose()?.sum_rows()
        }),
        ("rows by their root mean squares summed whole", &[WHOLE], |s| {
            s[0].normalize(1.0e-3, false)?.sum_rows()?.transpose()?.sum_rows()
        }),
    ];
    for case in cases {
        differentiated(*case);
    }
}

fn floats_of(expressions: &[&Expr], inputs: &[Given<'_>]) -> Vec<Vec<f32>> {
    every_way(expressions, inputs, Numeric::Strict)
}

#[test]
fn a_gradient_is_the_answer_worked_by_hand_for_inputs_and_for_what_lies_between() {
    let domain = domain();
    // y = x w + b is {-0.5, -0.5}, and the value is the sum of its squares, 0.5.
    let (x, w, b) = (slot(0, 2, 2, &domain), slot(1, 2, 1, &domain), slot(2, 1, 1, &domain));
    let y = x.matmul(&w).unwrap().add(&b).unwrap();
    let value = y.mul(&y).unwrap().transpose().unwrap().sum_rows().unwrap();
    let gradients = value.gradients(&[&x, &w, &b, &y, &value], None).unwrap();
    let inputs: [Given<'_>; 3] = [(&[1.0, 2.0, 3.0, 4.0], 2, 2), (&[1.0, -1.0], 2, 1), (&[0.5], 1, 1)];
    let outputs: Vec<&Expr> = std::iter::once(&value).chain(&gradients).collect();
    let ran = floats_of(&outputs, &inputs);
    assert_eq!(ran[0], [0.5]);
    assert_eq!(ran[1], [-1.0, 1.0, -1.0, 1.0], "for x: twice y, times each weight");
    assert_eq!(ran[2], [-4.0, -6.0], "for w: each column of x, times twice y");
    assert_eq!(ran[3], [-2.0], "for b: the sum of twice y");
    assert_eq!(ran[4], [-1.0, -1.0], "for y, which is not an input: twice itself");
    assert_eq!(ran[5], [1.0], "for the value itself");
    assert_eq!(value.gradient(&w).unwrap().shape(), Shape::Matrix(2, 1));

    // What the value is not made of gets zeros in its own shape, and so does everything behind a row's number.
    let apart = slot(3, 3, 2, &domain);
    let numbered = x.reduce(Reduce::ArgMax).unwrap().transpose().unwrap().sum_rows().unwrap();
    let nothing = value.gradients(&[&apart], None).unwrap();
    let flat = numbered.gradients(&[&x], None).unwrap();
    let all: [Given<'_>; 4] = [inputs[0], inputs[1], inputs[2], (&[9.0; 6], 3, 2)];
    let ran = floats_of(&[&value, &nothing[0], &flat[0]], &all);
    assert_eq!(ran[1], [0.0; 6]);
    assert_eq!(ran[2], [0.0; 4]);

    // A seed continues a derivative: each element of y weighed by its seed, and a seed of one
    // element weighs them all alike.
    let seed = slot(3, 2, 1, &domain);
    let seeded = y.gradients(&[&w, &b], Some(&seed)).unwrap();
    let ran = floats_of(&[&y, &seeded[0], &seeded[1]], &[inputs[0], inputs[1], inputs[2], (&[10.0, 100.0], 2, 1)]);
    assert_eq!(ran[1], [310.0, 420.0]);
    assert_eq!(ran[2], [110.0]);
    let alike = slot(3, 1, 1, &domain);
    let seeded = y.gradients(&[&w], Some(&alike)).unwrap();
    let ran = floats_of(&[&y, &seeded[0]], &[inputs[0], inputs[1], inputs[2], (&[10.0], 1, 1)]);
    assert_eq!(ran[1], [40.0, 60.0]);
}

/// The mean layerNorm takes of an adjoint of one column is that column. Three of this one added in order
/// and divided by three round to the next f32, so a mean of it repeated leaves something over. The rows
/// are even about zero, so the rest of the rule leaves the adjoint as it is.
#[test]
fn the_mean_of_an_adjoint_of_one_column_is_that_column() {
    let domain = domain();
    let (x, seed) = (slot(0, 2, 3, &domain), slot(1, 2, 1, &domain));
    let gradient = x.normalize(1.0e-5, true).unwrap().gradients(&[&x], Some(&seed)).unwrap().pop().unwrap();
    let g = f32::from_bits(0x3fc0_0002);
    assert_eq!(((g + g + g) / 3.0).to_bits(), 0x3fc0_0003, "or this shows nothing");
    let ran = floats_of(&[&gradient], &[(&[-1.0, 0.0, 1.0, -2.0, 0.0, 2.0], 2, 3), (&[g, g], 2, 1)]);
    assert_eq!(ran[0], [0.0; 6]);
}

#[test]
fn corners_take_the_side_the_contract_names() {
    let domain = domain();
    let (x, z) = (slot(0, 1, 4, &domain), slot(1, 1, 4, &domain));
    let total = |e: Expr| e.sum_rows().unwrap();
    let both = |e: &Expr| e.gradients(&[&x, &z], None).unwrap();
    let inputs: [Given<'_>; 2] = [(&[0.0, -0.0, 2.0, -3.0], 1, 4), (&[0.0, 1.0, 2.0, -3.0], 1, 4)];
    let ran = |value: &Expr, gradients: &[Expr]| {
        // Beside a value that reads both inputs, as a program has to.
        let read = x.add(&z).unwrap();
        let outputs: Vec<&Expr> = [value, &read].into_iter().chain(gradients).collect();
        floats_of(&outputs, &inputs)[2..].to_vec()
    };
    // Flat at zero.
    let rectified = total(x.relu().unwrap());
    assert_eq!(ran(&rectified, &both(&rectified)), [[0.0, 0.0, 1.0, 0.0], [0.0; 4]]);
    let size = total(x.map(Map::Abs).unwrap());
    assert_eq!(ran(&size, &both(&size)), [[0.0, 0.0, 1.0, -1.0], [0.0; 4]]);
    // Equal operands pass to the second, and the two zeros are equal.
    let least = total(x.pair(Pair::Min, &z).unwrap());
    assert_eq!(ran(&least, &both(&least)), [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0]]);
    let greatest = total(x.pair(Pair::Max, &z).unwrap());
    assert_eq!(ran(&greatest, &both(&greatest)), [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]);
    // A bound is inside it.
    let held = total(x.clamp(-3.0, 2.0).unwrap());
    assert_eq!(ran(&held, &both(&held)), [[1.0, 1.0, 1.0, 1.0], [0.0; 4]]);
    let tight = total(x.clamp(-1.0, 1.0).unwrap());
    assert_eq!(ran(&tight, &both(&tight)), [[1.0, 1.0, 0.0, 0.0], [0.0; 4]]);
    // Equal elements of a row share what its greatest or its least is given.
    let top = z.reduce(Reduce::Max).unwrap();
    assert_eq!(ran(&top, &both(&top)), [[0.0; 4], [0.0, 0.0, 1.0, 0.0]]);
    let level = x.scale(0.0).unwrap().add(&z.scale(0.0).unwrap()).unwrap();
    let low = level.reduce(Reduce::Min).unwrap();
    let shared = low.gradients(&[&level], None).unwrap();
    assert_eq!(floats_of(&[&low, &shared[0]], &inputs)[1], [0.25; 4]);
    // A condition chooses and is given nothing.
    let chosen = total(x.keep(&z, &x.scale(3.0).unwrap()).unwrap());
    assert_eq!(ran(&chosen, &both(&chosen)), [[3.0, 1.0, 1.0, 3.0], [0.0; 4]]);
}

#[test]
fn a_gradient_is_refused_where_it_has_no_meaning() {
    let (domain, other) = (domain(), domain());
    let x = slot(0, 2, 3, &domain);
    let refusal = |result: crate::Result<Vec<Expr>>| result.expect_err("refused").to_string();
    // More than one element has no gradient of its own, and a seed has its shape or repeats to it.
    assert!(refusal(x.gradients(&[&x], None)).contains("takes a seed"));
    assert!(refusal(x.sum_rows().unwrap().gradients(&[&x], None)).contains("takes a seed"));
    assert!(refusal(x.gradients(&[&x], Some(&slot(1, 3, 2, &domain)))).contains("broadcast"));
    assert!(refusal(x.gradients(&[&x], Some(&slot(1, 4, 3, &domain)))).contains("broadcast"));
    assert!(
        refusal(x.sum_rows().unwrap().gradients(&[&x], Some(&slot(1, 2, 3, &domain)))).contains("seed takes the shape")
    );
    assert!(x.gradients(&[&x], Some(&slot(1, 1, 3, &domain))).is_ok());
    assert!(x.gradients(&[&x], Some(&Expr::constant(2.0, domain.clone()).unwrap())).is_ok());
    // Nothing crosses a domain: not what is asked about, and not the seed.
    let foreign = slot(0, 2, 3, &other);
    let one = x.sum_rows().unwrap().transpose().unwrap().sum_rows().unwrap();
    assert!(refusal(one.gradients(&[&foreign], None)).contains("cross-domain"));
    assert!(refusal(x.gradients(&[&x], Some(&foreign))).contains("cross-domain"));
    // The greatest few of a row have no rule, and are refused only where a gradient goes through them.
    let few = x.reduce(Reduce::Top(2)).unwrap().sum_rows().unwrap().transpose().unwrap().sum_rows().unwrap();
    assert!(refusal(few.gradients(&[&x], None)).contains("topRows has no gradient"));
    let beside = slot(1, 1, 1, &domain);
    assert!(few.add(&beside).unwrap().gradients(&[&beside], None).is_ok());
    // Nor are they refused for being what the gradient is of, when nothing asked about is in them.
    let seed = Expr::constant(1.0, domain.clone()).unwrap();
    assert!(x.reduce(Reduce::Top(2)).unwrap().gradients(&[&beside], Some(&seed)).is_ok());
    assert!(
        refusal(x.reduce(Reduce::Top(2)).unwrap().gradients(&[&x], Some(&seed))).contains("topRows has no gradient")
    );
    // A value of no elements passes nothing back, whatever its rule would ask of it: a mean of no columns here.
    let (narrow, level) = (slot(2, 3, 0, &domain), slot(3, 1, 1, &domain));
    let through = narrow.normalize(1.0e-5, true).unwrap().sum_rows().unwrap().add(&level).unwrap();
    let total = through.transpose().unwrap().sum_rows().unwrap();
    let given = total.gradients(&[&narrow, &level], None).unwrap();
    assert_eq!((given[0].shape(), given[1].shape()), (Shape::Matrix(3, 0), Shape::Matrix(1, 1)));
    // No gradients asked for is none given.
    assert!(one.gradients(&[], None).unwrap().is_empty());
    // The gradient's nodes are charged to the domain like any others, and a domain with no room refuses them.
    let small = Domain::new(8, 4);
    let a = slot(0, 2, 2, &small);
    let value = a.map(Map::Gelu).unwrap().sum_rows().unwrap().transpose().unwrap().sum_rows().unwrap();
    assert!(refusal(value.gradients(&[&a], None)).contains("graph budget"));
    assert_eq!(small.live_nodes(), 5, "what a refused gradient made is released");
}

/// A network of one hidden layer learning three classes from four features by gradient descent:
/// the loss falls, and after twenty steps every weight is the same bits on every instantiation,
/// and the bits this test was written with, which is what makes them the same on every machine.
#[test]
fn a_small_network_trains_to_the_same_bits_everywhere() {
    let domain = domain();
    let (examples, features, hidden, classes) = (8, 4, 6, 3);
    let x = slot(0, examples, features, &domain);
    let targets = slot(1, examples, classes, &domain);
    let weights = [
        slot(2, features, hidden, &domain),
        slot(3, 1, hidden, &domain),
        slot(4, hidden, classes, &domain),
        slot(5, 1, classes, &domain),
    ];
    let layer = x.matmul(&weights[0]).unwrap().add(&weights[1]).unwrap().map(Map::Tanh).unwrap();
    let scores = layer.matmul(&weights[2]).unwrap().add(&weights[3]).unwrap();
    // Cross-entropy: the log of the sum of e to each score, less the score of the class that is right.
    let right = targets.mul(&scores).unwrap().sum_rows().unwrap();
    let each = scores.reduce(Reduce::LogSumExp).unwrap().pair(Pair::Sub, &right).unwrap();
    let loss = each.transpose().unwrap().reduce(Reduce::Mean).unwrap();
    let wrt: Vec<&Expr> = weights.iter().collect();
    let gradients = loss.gradients(&wrt, None).unwrap();
    let stepped: Vec<Expr> = weights
        .iter()
        .zip(&gradients)
        .map(|(weight, gradient)| weight.pair(Pair::Sub, &gradient.scale(0.5).unwrap()).unwrap())
        .collect();
    let outputs: Vec<&Expr> = std::iter::once(&loss).chain(&stepped).collect();
    let program = Expr::compile_each(&outputs, Numeric::Strict).unwrap();
    // A step is a small program that keeps how its stages run: no rule leaves a stage that route refuses.
    if cfg!(target_arch = "x86_64") && Isa::detect_fast() == Isa::Fma {
        assert!(program.keeps_its_stages().is_some(), "{}", program.dump());
    }
    let budget = Budget::new(1 << 22);

    let given = mixed(examples * features, 21);
    let mut classed = vec![0.0f32; examples * classes];
    for example in 0..examples {
        // The class is which of three ranges the example's first two features sum into.
        let sum = given[example * features] + given[example * features + 1];
        let class = if sum < -1.5 {
            0
        } else if sum < 1.5 {
            1
        } else {
            2
        };
        classed[example * classes + class] = 1.0;
    }
    let shapes = [(features, hidden), (1, hidden), (hidden, classes), (1, classes)];
    let begun: Vec<Vec<f32>> = shapes
        .iter()
        .enumerate()
        .map(|(nth, (rows, cols))| mixed(rows * cols, 31 + nth as u32).iter().map(|v| v / 8.0).collect())
        .collect();
    let bytes = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let mut trained: Vec<(Vec<u32>, f32, f32)> = Vec::new();
    for isa in isas() {
        let (data, labels) = (bytes(&given), bytes(&classed));
        let mut held: Vec<Vec<u8>> = begun.iter().map(|values| bytes(values)).collect();
        let (mut first, mut last) = (f32::NAN, f32::NAN);
        for step in 0..20 {
            let mut loss = vec![0u8; 4];
            let mut next: Vec<Vec<u8>> = held.iter().map(|weights| vec![0u8; weights.len()]).collect();
            {
                fn view(bytes: &[u8], (rows, cols): (usize, usize)) -> View<'_> {
                    View::contiguous(bytes, Shape::Matrix(rows, cols)).unwrap()
                }
                let mut inputs = vec![view(&data, (examples, features)), view(&labels, (examples, classes))];
                inputs.extend(held.iter().zip(shapes).map(|(bytes, shape)| view(bytes, shape)));
                let mut outs: Vec<&mut [u8]> =
                    std::iter::once(loss.as_mut_slice()).chain(next.iter_mut().map(Vec::as_mut_slice)).collect();
                program.run_each_with(&inputs, &mut outs, &budget, isa, CHUNK).unwrap();
            }
            last = f32::from_le_bytes(loss.try_into().unwrap());
            if step == 0 {
                first = last;
            }
            held = next;
        }
        let bits = held.iter().flat_map(|weights| super::tests::floats(weights)).map(f32::to_bits).collect();
        trained.push((bits, first, last));
    }
    let (bits, first, last) = &trained[0];
    assert!(last < &(first * 0.5), "the loss fell from {first} to {last}");
    for (other, ..) in &trained[1..] {
        assert_eq!(other, bits, "every instantiation trains to the same weights");
    }
    // FNV-1a over the weights' bits, least byte first.
    let hash = bits
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3));
    let pinned = (0xa463_9751_ab42_f581_u64, 0x3f90_5a36_u32, 0x3d8d_1548_u32);
    assert_eq!((hash, first.to_bits(), last.to_bits()), pinned, "the weights' hash, the first loss and the last");
}

/// A gradient through `gather` or `scatterAdd` passes back by the other, and a row number that names
/// no row fails the run of the gradient as it fails a run of the value, writing no output.
#[test]
fn a_gradient_through_a_row_number_that_names_no_row_fails_its_run() {
    let domain = domain();
    let (table, numbers) = (slot(0, 4, 3, &domain), slot(1, 3, 1, &domain));
    let gathered = table.gather(&numbers).unwrap().sum_rows().unwrap().transpose().unwrap().sum_rows().unwrap();
    let scattered = table.slice_rows(0, 3).unwrap().scatter_add(&numbers, 4).unwrap().mul(&table).unwrap();
    let scattered = scattered.sum_rows().unwrap().transpose().unwrap().sum_rows().unwrap();
    let values: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
    for (name, value) in [("gather", &gathered), ("scatterAdd", &scattered)] {
        let gradient = value.gradient(&table).unwrap();
        let program = Expr::compile_each(&[value, &gradient], Numeric::Strict).unwrap();
        let budget = Budget::new(1 << 20);
        for bad in [4.0, -1.0, 1.5, f32::NAN] {
            let tensors = [
                super::adversarial::laid_out(&values, 4, 3, 1, false),
                super::adversarial::laid_out(&[2.0, bad, 0.0], 3, 1, 1, false),
            ];
            let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
            let mut outs: Vec<Vec<u8>> =
                program.outputs().iter().map(|shape| vec![0x55u8; shape.elements().unwrap() * 4]).collect();
            let mut each: Vec<&mut [u8]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
            let message = program.run_into_each(&views, &mut each, &budget, None).unwrap_err().to_string();
            assert!(message.contains("a row number names no row"), "{name} {bad}: {message}");
            assert!(outs.iter().flatten().all(|byte| *byte == 0x55), "{name} {bad}: an output was written");
        }
        // Numbers that name rows give the gradient every way alike.
        every_way(&[value, &gradient], &[(&values, 4, 3), (&[2.0, 0.0, 2.0], 3, 1)], Numeric::Strict);
    }
}
