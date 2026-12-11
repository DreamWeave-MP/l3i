//! Reverse-mode differentiation of an expression, as expressions.
//!
//! A gradient is built from the operations a script already has, so it compiles, runs and rounds as
//! any other program does: under [`crate::compute::Numeric::Strict`] it is the same bits on every
//! instantiation. Nothing here evaluates anything.
//!
//! Each node of the expression gets an adjoint: the derivative of the whole with respect to it, an
//! expression that broadcasts to the node's shape. The walk goes from the expression back to its
//! operands, each rule below adding to an operand's adjoint what its node passes back.
use super::{Expr, Map, Node, Op, Pair, Reduce};
use crate::Result;
use crate::compute::{Shape, error};
use std::collections::HashMap;
use std::sync::Arc;

/// Twice the square root of two over pi: the slope of the argument of the sigmoid that
/// [`crate::compute::math::gelu`] is `x` times.
#[allow(clippy::cast_possible_truncation)] // Rounded once, from the constant that function uses.
const GELU_SLOPE: f32 = (2.0 * 0.797_884_560_802_865_4_f64) as f32;
/// The weight of the cube in that argument.
const GELU_CUBE: f32 = 0.044_715;

type Index = HashMap<*const Node, usize>;

/// The expressions `op` reads.
fn operands(op: &Op) -> [Option<&Expr>; 3] {
    match op {
        Op::Slot(_) | Op::Constant(_) => [None, None, None],
        Op::Relu(a)
        | Op::Map(_, a)
        | Op::Clamp(a, ..)
        | Op::SumRows(a)
        | Op::Reduce(_, a)
        | Op::Softmax(a)
        | Op::Transpose(a)
        | Op::Normalize(a, ..)
        | Op::SliceRows(a, _) => [Some(a), None, None],
        Op::Add(a, b)
        | Op::Mul(a, b)
        | Op::Pair(_, a, b)
        | Op::MatMul(a, b)
        | Op::Gather(a, b)
        | Op::ScatterAdd(a, b)
        | Op::ConcatRows(a, b)
        | Op::MatMulEach(a, b, _)
        | Op::Distances(a, b) => [Some(a), Some(b), None],
        Op::Keep(a, condition, other) => [Some(a), Some(condition), Some(other)],
    }
}

/// Numbers every node `expr` is made of, each after the nodes it reads.
fn number<'a>(expr: &'a Expr, index: &mut Index, order: &mut Vec<&'a Expr>) {
    let key = Arc::as_ptr(&expr.0);
    if index.contains_key(&key) {
        return;
    }
    for operand in operands(&expr.0.op).into_iter().flatten() {
        number(operand, index, order);
    }
    index.insert(key, order.len());
    order.push(expr);
}

/// `value` in the shape of `like`, which it broadcasts to: itself if it has that shape, and
/// otherwise a selection between itself and itself, which reads `like` for its shape alone.
fn spread(value: &Expr, like: &Expr) -> Result<Expr> {
    if value.0.shape.dims() == like.0.shape.dims() { Ok(value.clone()) } else { value.keep(like, value) }
}

struct Walk {
    index: Index,
    /// Whether a node is, or is made of, something a gradient was asked for.
    wanted: Vec<bool>,
    adjoints: Vec<Option<Expr>>,
    zero: Expr,
    one: Expr,
}
impl Walk {
    fn place(&self, expr: &Expr) -> usize {
        self.index[&Arc::as_ptr(&expr.0)]
    }
    fn wants(&self, operand: &Expr) -> bool {
        self.wanted[self.place(operand)]
    }
    /// Adds what `part` makes to the adjoint of `operand`, if anything asked for is made of it. The
    /// part broadcasts to the operand's shape.
    fn give(&mut self, operand: &Expr, part: impl FnOnce() -> Result<Expr>) -> Result<()> {
        let at = self.place(operand);
        if self.wanted[at] {
            let part = part()?;
            self.adjoints[at] = Some(match self.adjoints[at].take() {
                Some(sum) => sum.add(&part)?,
                None => part,
            });
        }
        Ok(())
    }
    /// [`Self::give`] from an elementwise `node`, whose operand may be smaller than it: what the
    /// node repeated of the operand, the operand is given the sum of.
    fn share(&mut self, node: &Expr, operand: &Expr, part: impl FnOnce() -> Result<Expr>) -> Result<()> {
        let ((rows, cols), (own_rows, own_cols)) = (node.0.shape.dims(), operand.0.shape.dims());
        self.give(operand, || {
            let mut part = part()?;
            if (rows, cols) != (own_rows, own_cols) {
                part = spread(&part, node)?;
                if own_cols != cols {
                    part = part.sum_rows()?;
                }
                if own_rows != rows {
                    part = part.transpose()?.sum_rows()?.transpose()?;
                }
            }
            Ok(part)
        })
    }

    /// Passes `adjoint`, the derivative with respect to `node`, back to what `node` reads.
    // One arm for each operation, each its whole rule, in the letters the rule is written in.
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    fn back(&mut self, node: &Expr, adjoint: &Expr) -> Result<()> {
        let (zero, one) = (self.zero.clone(), self.one.clone());
        let domain = || node.0.lease.domain.clone();
        let (y, g) = (node, adjoint);
        match &node.0.op {
            Op::Slot(_) | Op::Constant(_) => {}
            Op::Add(a, b) => {
                self.share(node, a, || Ok(g.clone()))?;
                self.share(node, b, || Ok(g.clone()))?;
            }
            Op::Mul(a, b) => {
                self.share(node, a, || g.mul(b))?;
                self.share(node, b, || g.mul(a))?;
            }
            // Flat where it gives zero, and at zero itself.
            Op::Relu(a) => self.share(node, a, || g.keep(a, &zero))?,
            Op::Pair(Pair::Sub, a, b) => {
                self.share(node, a, || Ok(g.clone()))?;
                self.share(node, b, || g.scale(-1.0))?;
            }
            // y = a / b: 1 / b to a, and -y / b to b.
            Op::Pair(Pair::Div, a, b) => {
                self.share(node, a, || g.pair(Pair::Div, b))?;
                self.share(node, b, || g.mul(y)?.pair(Pair::Div, b)?.scale(-1.0))?;
            }
            // To the operand that was taken: the first where it is strictly the lesser or the
            // greater, and the second elsewhere, equal values and NaNs among them.
            Op::Pair(operation @ (Pair::Min | Pair::Max), a, b) => {
                let first = if *operation == Pair::Min { b.pair(Pair::Sub, a)? } else { a.pair(Pair::Sub, b)? };
                self.share(node, a, || g.keep(&first, &zero))?;
                self.share(node, b, || zero.keep(&first, g))?;
            }
            // The sign of the operand, and nothing at zero.
            Op::Map(Map::Abs, a) => {
                self.share(node, a, || g.keep(a, &g.scale(-1.0)?.keep(&a.scale(-1.0)?, &zero)?))?;
            }
            // y = sqrt(a): 1 / (2 y).
            Op::Map(Map::Sqrt, a) => self.share(node, a, || g.scale(0.5)?.pair(Pair::Div, y))?,
            // y = a^(-1/2): -y^3 / 2.
            Op::Map(Map::Rsqrt, a) => self.share(node, a, || g.mul(y)?.mul(y)?.mul(y)?.scale(-0.5))?,
            Op::Map(Map::Exp, a) => self.share(node, a, || g.mul(y))?,
            Op::Map(Map::Log, a) => self.share(node, a, || g.pair(Pair::Div, a))?,
            // y (1 - y).
            Op::Map(Map::Sigmoid, a) => self.share(node, a, || g.mul(y)?.mul(&one.pair(Pair::Sub, y)?))?,
            // 1 - y^2.
            Op::Map(Map::Tanh, a) => self.share(node, a, || g.mul(&one.pair(Pair::Sub, &y.mul(y)?)?))?,
            // y = a s for s the sigmoid of a: s (1 + a (1 - s)).
            Op::Map(Map::Silu, a) => self.share(node, a, || {
                let s = a.map(Map::Sigmoid)?;
                g.mul(&s)?.mul(&one.add(&a.mul(&one.pair(Pair::Sub, &s)?)?)?)
            })?,
            // y = a s for s the sigmoid of u = SLOPE (a + CUBE a^3): s + a s (1 - s) SLOPE (1 + 3 CUBE a^2).
            Op::Map(Map::Gelu, a) => self.share(node, a, || {
                let square = a.mul(a)?;
                let s = a.add(&a.mul(&square)?.scale(GELU_CUBE)?)?.scale(GELU_SLOPE)?.map(Map::Sigmoid)?;
                let inner = one.add(&square.scale(3.0 * GELU_CUBE)?)?.scale(GELU_SLOPE)?;
                let slope = s.add(&a.mul(&s)?.mul(&one.pair(Pair::Sub, &s)?)?.mul(&inner)?)?;
                g.mul(&slope)
            })?,
            // Passed where the operand is from the least to the most, both included, and where it is a NaN.
            Op::Clamp(a, least, most) => self.share(node, a, || {
                let (least, most) = (Expr::constant(*least, domain())?, Expr::constant(*most, domain())?);
                zero.keep(&least.pair(Pair::Sub, a)?, &zero.keep(&a.pair(Pair::Sub, &most)?, g)?)
            })?,
            // To whichever was taken. The condition is given nothing: it chooses, and its slope is zero.
            Op::Keep(a, condition, other) => {
                self.share(node, a, || g.keep(condition, &zero))?;
                self.share(node, other, || zero.keep(condition, g))?;
            }
            // Each element of a row had the same part in its sum.
            Op::SumRows(a) => self.give(a, || Ok(g.clone()))?,
            Op::Reduce(Reduce::Mean, a) => {
                #[allow(clippy::cast_precision_loss)] // A mean has no more columns than f32 counts exactly.
                let count = a.0.shape.dims().1 as f32;
                self.give(a, || g.pair(Pair::Div, &Expr::constant(count, domain())?))?;
            }
            // The softmax of the row.
            Op::Reduce(Reduce::LogSumExp, a) => self.give(a, || g.mul(&a.softmax()?))?,
            // To the elements that are the row's greatest or least, in equal shares.
            Op::Reduce(operation @ (Reduce::Max | Reduce::Min), a) => self.give(a, || {
                let short = if *operation == Reduce::Max { y.pair(Pair::Sub, a)? } else { a.pair(Pair::Sub, y)? };
                let taken = zero.keep(&short, &one)?;
                g.mul(&taken)?.pair(Pair::Div, &taken.sum_rows()?)
            })?,
            // A column's number does not change with a small change of the row.
            Op::Reduce(Reduce::ArgMax | Reduce::ArgMin, _) => {}
            Op::Reduce(Reduce::Top(_), a) => {
                if self.wants(a) {
                    return Err(error("topRows has no gradient"));
                }
            }
            // g y - y (the row's sum of g y).
            Op::Softmax(a) => self.give(a, || {
                let weighed = g.mul(y)?;
                weighed.pair(Pair::Sub, &y.mul(&weighed.sum_rows()?)?)
            })?,
            // What repeats to y, turned, repeats to the operand, so the adjoint is turned as it came. One
            // element turned is itself.
            Op::Transpose(a) => {
                self.give(a, || if g.0.shape.dims() == (1, 1) { Ok(g.clone()) } else { g.transpose() })?;
            }
            // y = d / s, for d the row less its mean where it is centered and s the root of the mean
            // of d squared and epsilon: (g - y mean(g y) - mean(g)) / s, the last term where centered.
            // Every term here repeats a smaller adjoint to the row itself, and the mean of an adjoint
            // that is one column is that column.
            Op::Normalize(a, epsilon, center) => self.give(a, || {
                let d = if *center { a.pair(Pair::Sub, &a.reduce(Reduce::Mean)?)? } else { a.clone() };
                #[allow(clippy::cast_possible_truncation)] // The nearest f32 to the epsilon the node was given.
                let epsilon = Expr::constant(*epsilon as f32, domain())?;
                let s = d.mul(&d)?.reduce(Reduce::Mean)?.add(&epsilon)?.map(Map::Sqrt)?;
                let mut inner = g.pair(Pair::Sub, &y.mul(&g.mul(y)?.reduce(Reduce::Mean)?)?)?;
                if *center {
                    inner = inner.pair(Pair::Sub, &g.reduce(Reduce::Mean)?)?;
                }
                inner.pair(Pair::Div, &s)
            })?,
            Op::MatMul(a, b) => {
                self.give(a, || spread(g, y)?.matmul(&b.transpose()?))?;
                self.give(b, || a.transpose()?.matmul(&spread(g, y)?))?;
            }
            // Each row gathered gives its part back to the row it was. The numbers are given nothing.
            Op::Gather(table, indices) => {
                self.give(table, || spread(g, y)?.scatter_add(indices, table.0.shape.dims().0))?;
            }
            // Each update reached the row its number names, and is given that row's part.
            Op::ScatterAdd(updates, indices) => self.give(updates, || spread(g, y)?.gather(indices))?,
            Op::ConcatRows(above, below) => {
                let (over, under) = (above.0.shape.dims().0, below.0.shape.dims().0);
                self.give(above, || spread(g, y)?.slice_rows(0, over))?;
                self.give(below, || spread(g, y)?.slice_rows(over, under))?;
            }
            // The rows that were kept, with zeros for the rows above and below them.
            Op::SliceRows(a, first) => self.give(a, || {
                let (rows, kept) = (a.0.shape.dims().0, y.0.shape.dims().0);
                let mut padded = spread(g, y)?;
                if *first != 0 {
                    padded = spread(&zero, &a.slice_rows(0, *first)?)?.concat_rows(&padded)?;
                }
                let after = first + kept;
                if after != rows {
                    padded = padded.concat_rows(&spread(&zero, &a.slice_rows(after, rows - after)?)?)?;
                }
                Ok(padded)
            })?,
            // Each product as `MatMul` passes back, its pair and its part sliced out and the results
            // one above another again.
            Op::MatMulEach(a, b, count) => {
                let (m, k) = (a.0.shape.dims().0 / count, a.0.shape.dims().1);
                let stacked = |each: &dyn Fn(&Expr, &Expr, &Expr) -> Result<Expr>| {
                    let g = spread(g, y)?;
                    let mut whole: Option<Expr> = None;
                    for nth in 0..*count {
                        let (left, right) = (a.slice_rows(nth * m, m)?, b.slice_rows(nth * k, k)?);
                        let part = each(&left, &right, &g.slice_rows(nth * m, m)?)?;
                        whole = Some(match whole {
                            Some(above) => above.concat_rows(&part)?,
                            None => part,
                        });
                    }
                    Ok(whole.expect("matmulEach takes at least one product"))
                };
                self.give(a, || stacked(&|_, right, part| part.matmul(&right.transpose()?)))?;
                self.give(b, || stacked(&|left, _, part| left.transpose()?.matmul(part)))?;
            }
            // y[i][j] is the sum of (a[i] - b[j])^2: to a[i], twice the sum over j of g[i][j] (a[i] - b[j]),
            // which is a[i] times the row's sum of g less g times b; and to b[j] the same the other way.
            Op::Distances(a, b) => {
                self.give(a, || {
                    let g = spread(g, y)?;
                    a.mul(&g.sum_rows()?)?.pair(Pair::Sub, &g.matmul(b)?)?.scale(2.0)
                })?;
                self.give(b, || {
                    let turned = spread(g, y)?.transpose()?;
                    b.mul(&turned.sum_rows()?)?.pair(Pair::Sub, &turned.matmul(a)?)?.scale(2.0)
                })?;
            }
        }
        Ok(())
    }
}

impl Expr {
    /// The derivative of this expression with respect to each of `wrt`, in order, as expressions of
    /// the same domain: each has the shape of what it is the derivative for, but that the derivative
    /// for a scalar is a matrix of one element. Compile them with [`Self::compile_each`], beside
    /// this expression if its value is wanted too, and what they share is computed once.
    ///
    /// `seed` is the derivative of some further value with respect to this expression, which this
    /// then continues: it broadcasts to this expression's shape. With no seed this expression has
    /// one element, and the gradients are its own.
    ///
    /// Anything may be asked about: an input, a constant, or an expression between. What this
    /// expression is not made of gets zeros.
    ///
    /// The rules are the calculus of each operation where it has a slope, and where it has a corner
    /// they choose: `relu` and `abs` pass nothing at zero; `min` and `max` of two pass to the second
    /// operand where the two are equal; `clamp` passes at its bounds; `maxRows` and `minRows` share
    /// equally among equal elements. Row numbers pass nothing back: not `argmaxRows` and
    /// `argminRows`, and not the numbers `gather` and `scatterAdd` read. A selection's condition
    /// passes nothing back. `topRows` has no gradient, and asking for one through it is an error.
    /// Where an operand is a NaN or an infinity the gradient is whatever the arithmetic above gives.
    pub fn gradients(&self, wrt: &[&Self], seed: Option<&Self>) -> Result<Vec<Self>> {
        let domain = self.0.lease.domain.clone();
        for other in wrt.iter().chain(&seed) {
            self.same_domain(other)?;
        }
        let (zero, one) = (Self::constant(0.0, domain.clone())?, Self::constant(1.0, domain)?);
        let seed = match seed {
            Some(seed) if self.0.shape.broadcast(seed.0.shape)?.dims() == self.0.shape.dims() => seed.clone(),
            Some(_) => return Err(error("a gradient's seed takes the shape of what it is the gradient of")),
            None if self.0.shape.dims() == (1, 1) => one.clone(),
            None => return Err(error("a gradient of more than one element takes a seed")),
        };
        let (mut index, mut order) = (Index::new(), Vec::new());
        number(self, &mut index, &mut order);
        let asked: Vec<Option<usize>> = wrt.iter().map(|w| index.get(&Arc::as_ptr(&w.0)).copied()).collect();
        let mut wanted = vec![false; order.len()];
        for at in asked.iter().flatten() {
            wanted[*at] = true;
        }
        // Each node is numbered after what it reads, so one pass in order reaches everything.
        for (at, node) in order.iter().enumerate() {
            let reads = |operand: &Self| wanted[index[&Arc::as_ptr(&operand.0)]];
            wanted[at] = wanted[at] || operands(&node.0.op).into_iter().flatten().any(reads);
        }
        let mut walk = Walk { index, wanted, adjoints: vec![None; order.len()], zero: zero.clone(), one };
        *walk.adjoints.last_mut().expect("the expression itself is numbered") = Some(seed);
        // Last to first, every node's adjoint is whole before it is passed back.
        for (at, node) in order.iter().enumerate().rev() {
            // A node of no elements passes nothing back: nothing it read is in it.
            if let Some(adjoint) = walk.adjoints[at].clone()
                && node.0.shape.elements()? != 0
            {
                walk.back(node, &adjoint)?;
            }
        }
        // In the very shape of what it is for, where that is a matrix: a scalar's has one element.
        let gradient = |(of, at): (&&Self, Option<usize>)| {
            let adjoint = at.and_then(|at| walk.adjoints[at].as_ref()).unwrap_or(&zero);
            if adjoint.0.shape == of.0.shape || of.0.shape == Shape::Scalar {
                Ok(adjoint.clone())
            } else {
                adjoint.keep(of, adjoint)
            }
        };
        wrt.iter().zip(asked).map(gradient).collect()
    }
    /// [`Self::gradients`] with respect to one expression and with no seed.
    pub fn gradient(&self, wrt: &Self) -> Result<Self> {
        Ok(self.gradients(&[wrt], None)?.pop().expect("one gradient was asked for"))
    }
}
