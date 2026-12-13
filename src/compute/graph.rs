//! Typed expression nodes: structure and shapes only. Nodes never hold input data.
use crate::Result;
use crate::compute::program::{Numeric, Program};
use crate::compute::{Limits, Shape, error};
use std::collections::HashMap;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

mod gradient;
mod training;
pub use training::AdamW;

/// Largest compiled graph, and the longest path through it. Mechanical: plans number their values
/// in `u16` and validation recurses once per level.
pub(crate) const MAX_NODES: usize = 1024;

/// Host-owned accounting domain. Every limit here belongs to its caller; nothing is process-wide.
#[derive(Debug)]
pub struct Domain {
    nodes: AtomicUsize,
    plans: AtomicUsize,
    node_limit: usize,
    plan_limit: usize,
    limits: Limits,
    denials: AtomicUsize,
}
impl Domain {
    /// These node and program counts, and [`Limits::default`].
    #[must_use]
    pub fn new(node_limit: usize, plan_limit: usize) -> Arc<Self> {
        Self::with_limits(node_limit, plan_limit, Limits::default())
    }
    /// These node and program counts, and what the host allows one graph.
    #[must_use]
    pub fn with_limits(node_limit: usize, plan_limit: usize, limits: Limits) -> Arc<Self> {
        Arc::new(Self {
            nodes: AtomicUsize::new(0),
            plans: AtomicUsize::new(0),
            node_limit,
            plan_limit,
            limits,
            denials: AtomicUsize::new(0),
        })
    }
    pub(crate) fn limits(&self) -> Limits {
        self.limits
    }
    /// How many requests the limits have refused. See [`crate::compute::Budget::denials`].
    #[must_use]
    pub fn denials(&self) -> usize {
        self.denials.load(Ordering::Relaxed)
    }
    #[must_use]
    pub fn live_plans(&self) -> usize {
        self.plans.load(Ordering::Relaxed)
    }
    #[must_use]
    pub fn live_nodes(&self) -> usize {
        self.nodes.load(Ordering::Relaxed)
    }
}

#[derive(Debug)]
pub(crate) struct Lease {
    domain: Arc<Domain>,
    plan: bool,
}
impl Lease {
    pub(crate) fn acquire(domain: Arc<Domain>, plan: bool) -> Result<Self> {
        let (counter, limit) =
            if plan { (&domain.plans, domain.plan_limit) } else { (&domain.nodes, domain.node_limit) };
        counter.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < limit).then_some(n + 1)).map_err(|_| {
            domain.denials.fetch_add(1, Ordering::Relaxed);
            error("domain graph budget exhausted")
        })?;
        Ok(Self { domain, plan })
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let counter = if self.plan { &self.domain.plans } else { &self.domain.nodes };
        counter.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Debug)]
enum Op {
    Slot(usize),
    Constant(f32),
    Add(Expr, Expr),
    Mul(Expr, Expr),
    Relu(Expr),
    Pair(Pair, Expr, Expr),
    Map(Map, Expr),
    Clamp(Expr, f32, f32),
    Keep(Expr, Expr, Expr),
    SumRows(Expr),
    Reduce(Reduce, Expr),
    Softmax(Expr),
    Transpose(Expr),
    Normalize(Expr, f64, bool),
    MatMul(Expr, Expr),
    /// A table and the numbers of the rows wanted of it.
    Gather(Expr, Expr),
    /// Updates and the number of the row each is added to.
    ScatterAdd(Expr, Expr),
    /// The rows above and the rows below.
    ConcatRows(Expr, Expr),
    /// A matrix and the first of its rows that is kept.
    SliceRows(Expr, usize),
    /// Left matrices one above another, right matrices one above another, and how many of each.
    MatMulEach(Expr, Expr, usize),
    /// Rows, and the rows each is measured to.
    Distances(Expr, Expr),
}
/// What each row of a matrix reduces to, other than its sum: one column, but for [`Self::Top`], which
/// keeps as many as it names. What each computes is in [`crate::compute::reduction`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduce {
    /// The greatest element: NaN if any is, and `+0` of the two zeros.
    Max,
    /// The least element: NaN if any is, and `-0` of the two zeros.
    Min,
    /// The sum in column order from `+0`, divided by the number of columns.
    Mean,
    /// The logarithm of the sum of e to each element.
    LogSumExp,
    /// The column of the first NaN, or with none the column of the first greatest element.
    ArgMax,
    /// The column of the first NaN, or with none the column of the first least element.
    ArgMin,
    /// This many of the row's elements from the greatest down, NaNs first, equal ones in column order.
    Top(usize),
}
impl Reduce {
    /// Every reduction that takes no count.
    pub const PLAIN: [Self; 6] = [Self::Max, Self::Min, Self::Mean, Self::LogSumExp, Self::ArgMax, Self::ArgMin];
    /// The name a script calls it by.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Max => "maxRows",
            Self::Min => "minRows",
            Self::Mean => "meanRows",
            Self::LogSumExp => "logSumExpRows",
            Self::ArgMax => "argmaxRows",
            Self::ArgMin => "argminRows",
            Self::Top(_) => "topRows",
        }
    }
    /// The columns each row reduces to.
    #[must_use]
    pub const fn width(self) -> usize {
        match self {
            Self::Top(count) => count,
            _ => 1,
        }
    }
}
/// The most columns whose count, and each of whose numbers, an f32 holds exactly.
pub const EXACT_COLUMNS: usize = 1 << 24;
/// The most rows each of whose numbers an f32 holds exactly.
pub const EXACT_ROWS: usize = EXACT_COLUMNS;
/// An elementwise operation of two values that is not addition or multiplication. What each computes
/// is [`Pair::of`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pair {
    Sub,
    Div,
    Min,
    Max,
}
impl Pair {
    pub const ALL: [Self; 4] = [Self::Sub, Self::Div, Self::Min, Self::Max];
}
/// An elementwise operation of one value. What each computes is [`Map::of`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Map {
    Abs,
    Sqrt,
    Rsqrt,
    Exp,
    Log,
    Sigmoid,
    Tanh,
    Silu,
    Gelu,
}
impl Map {
    pub const ALL: [Self; 9] =
        [Self::Abs, Self::Sqrt, Self::Rsqrt, Self::Exp, Self::Log, Self::Sigmoid, Self::Tanh, Self::Silu, Self::Gelu];
    /// Whether this is computed in f64 by a fixed sequence of operations and rounded to f32 once, to
    /// within [`crate::compute::math::ULPS`] of an f32 ulp, where the others are exact or rounded as
    /// IEEE 754 says.
    #[must_use]
    pub const fn approximates(self) -> bool {
        !matches!(self, Self::Abs | Self::Sqrt | Self::Rsqrt)
    }
}
#[derive(Debug)]
struct Node {
    lease: Lease,
    shape: Shape,
    op: Op,
    depth: usize,
}
/// One immutable typed value in a computation. Cloning shares the node.
#[derive(Clone, Debug)]
pub struct Expr(Arc<Node>);
impl Expr {
    fn new(shape: Shape, op: Op, depth: usize, domain: Arc<Domain>) -> Result<Self> {
        shape.within(domain.limits.elements)?;
        if depth > MAX_NODES {
            return Err(error("graph depth budget exceeded"));
        }
        Ok(Self(Arc::new(Node { shape, op, depth, lease: Lease::acquire(domain, false)? })))
    }
    /// The domain this was made in, for a test that makes more of one.
    #[cfg(all(test, feature = "compute-testing"))]
    pub(super) fn domain(&self) -> Arc<Domain> {
        self.0.lease.domain.clone()
    }
    /// The shape of this value.
    #[must_use]
    pub fn shape(&self) -> Shape {
        self.0.shape
    }
    /// Input position `id` of the compiled program. Ids must be dense when compiled.
    pub fn slot(id: usize, shape: Shape, domain: Arc<Domain>) -> Result<Self> {
        if id >= MAX_NODES {
            return Err(error("slot id budget exceeded"));
        }
        Self::new(shape, Op::Slot(id), 1, domain)
    }
    /// One number for every element. A NaN is the one NaN arithmetic gives, whichever it was.
    pub fn constant(value: f32, domain: Arc<Domain>) -> Result<Self> {
        Self::new(Shape::Scalar, Op::Constant(crate::compute::kernels::settled(value)), 1, domain)
    }
    fn same_domain(&self, rhs: &Self) -> Result<()> {
        if Arc::ptr_eq(&self.0.lease.domain, &rhs.0.lease.domain) {
            Ok(())
        } else {
            Err(error("cross-domain graph composition denied"))
        }
    }
    fn binary(&self, rhs: &Self, shape: Shape, op: Op) -> Result<Self> {
        self.same_domain(rhs)?;
        Self::new(shape, op, 1 + self.0.depth.max(rhs.0.depth), self.0.lease.domain.clone())
    }
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, self.0.shape.broadcast(rhs.0.shape)?, Op::Add(self.clone(), rhs.clone()))
    }
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary(rhs, self.0.shape.broadcast(rhs.0.shape)?, Op::Mul(self.clone(), rhs.clone()))
    }
    pub fn relu(&self) -> Result<Self> {
        Self::new(self.0.shape, Op::Relu(self.clone()), 1 + self.0.depth, self.0.lease.domain.clone())
    }
    /// `operation` of this and `rhs`, in that order, with dimension-one broadcasting.
    pub fn pair(&self, operation: Pair, rhs: &Self) -> Result<Self> {
        self.binary(rhs, self.0.shape.broadcast(rhs.0.shape)?, Op::Pair(operation, self.clone(), rhs.clone()))
    }
    /// `operation` of each element.
    pub fn map(&self, operation: Map) -> Result<Self> {
        Self::new(self.0.shape, Op::Map(operation, self.clone()), 1 + self.0.depth, self.0.lease.domain.clone())
    }
    /// Each element times `factor`: a multiplication by that constant.
    pub fn scale(&self, factor: f32) -> Result<Self> {
        self.mul(&Self::constant(factor, self.0.lease.domain.clone())?)
    }
    /// Each element held between two constants: [`crate::compute::math::clamp`].
    pub fn clamp(&self, least: f32, most: f32) -> Result<Self> {
        Self::new(self.0.shape, Op::Clamp(self.clone(), least, most), 1 + self.0.depth, self.0.lease.domain.clone())
    }
    /// This where `condition` is greater than zero and `other` elsewhere, the three broadcast together:
    /// [`crate::compute::math::keep`].
    pub fn keep(&self, condition: &Self, other: &Self) -> Result<Self> {
        self.same_domain(condition)?;
        self.same_domain(other)?;
        let shape = self.0.shape.broadcast(condition.0.shape)?.broadcast(other.0.shape)?;
        let depth = 1 + self.0.depth.max(condition.0.depth).max(other.0.depth);
        let op = Op::Keep(self.clone(), condition.clone(), other.clone());
        Self::new(shape, op, depth, self.0.lease.domain.clone())
    }
    /// Accurate RMS or population layer normalization; epsilon is finite and positive.
    pub fn normalize(&self, epsilon: f64, center: bool) -> Result<Self> {
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(error("normalization epsilon must be finite and positive"));
        }
        Self::new(
            self.0.shape,
            Op::Normalize(self.clone(), epsilon, center),
            1 + self.0.depth,
            self.0.lease.domain.clone(),
        )
    }
    /// Accurate softmax independently across each row; see [`crate::compute::reduction::softmax`].
    pub fn softmax(&self) -> Result<Self> {
        Self::new(self.0.shape, Op::Softmax(self.clone()), 1 + self.0.depth, self.0.lease.domain.clone())
    }
    /// Exchanges rows and columns. Copies bits and does no arithmetic.
    pub fn transpose(&self) -> Result<Self> {
        let (rows, cols) = self.0.shape.dims();
        Self::new(Shape::Matrix(cols, rows), Op::Transpose(self.clone()), 1 + self.0.depth, self.0.lease.domain.clone())
    }
    /// Ordered f32 sum across columns, retaining one column per row.
    pub fn sum_rows(&self) -> Result<Self> {
        let (rows, _) = self.0.shape.dims();
        Self::new(Shape::Matrix(rows, 1), Op::SumRows(self.clone()), 1 + self.0.depth, self.0.lease.domain.clone())
    }
    /// Each row reduced as `operation` says, to one column or to as many as it keeps. A row needs a
    /// column to reduce; a mean and a column's number need no more columns than an f32 counts
    /// exactly, [`EXACT_COLUMNS`]; and the greatest of a row are from one to all of it.
    pub fn reduce(&self, operation: Reduce) -> Result<Self> {
        let (rows, cols) = self.0.shape.dims();
        let name = operation.name();
        if cols == 0 {
            return Err(error(&format!("{name} needs a row of at least one column")));
        }
        match operation {
            Reduce::Top(count) if count == 0 || count > cols => {
                return Err(error("topRows keeps from one to all of a row's columns"));
            }
            Reduce::Mean | Reduce::ArgMax | Reduce::ArgMin if cols > EXACT_COLUMNS => {
                return Err(error(&format!("{name} takes at most {EXACT_COLUMNS} columns, which f32 counts exactly")));
            }
            _ => {}
        }
        let shape = Shape::Matrix(rows, operation.width());
        Self::new(shape, Op::Reduce(operation, self.clone()), 1 + self.0.depth, self.0.lease.domain.clone())
    }
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        let (Shape::Matrix(m, k), Shape::Matrix(k2, n)) = (self.0.shape, rhs.0.shape) else {
            return Err(error("matmul requires rank two"));
        };
        if k != k2 {
            return Err(error("matmul inner dimensions differ"));
        }
        let shape = Shape::Matrix(m, n);
        shape
            .elements()?
            .checked_mul(k)
            .filter(|n| *n <= self.0.lease.domain.limits.work)
            .ok_or_else(|| error("matmul work budget exceeded"))?;
        self.binary(rhs, shape, Op::MatMul(self.clone(), rhs.clone()))
    }
    /// The rows of this table that `indices` names, in the order it names them: one column of row
    /// numbers, counted from zero, and as many rows out as it has. A number that names no row, as a
    /// NaN, a fraction, a negative or one past the last row does, fails the run, having written
    /// nothing. See [`crate::compute::gather::named`].
    pub fn gather(&self, indices: &Self) -> Result<Self> {
        let (Shape::Matrix(rows, cols), Shape::Matrix(count, 1)) = (self.0.shape, indices.0.shape) else {
            return Err(error("gather takes a matrix and one column of row numbers"));
        };
        if rows > EXACT_ROWS {
            return Err(error(&format!(
                "gather takes a table of at most {EXACT_ROWS} rows, which f32 numbers exactly"
            )));
        }
        self.binary(indices, Shape::Matrix(count, cols), Op::Gather(self.clone(), indices.clone()))
    }
    /// A matrix of `rows` rows in which each row of these updates is added to the row `indices` names
    /// for it: from `+0`, one update after another in their own order, each addition rounded. If any
    /// number names no row, the run fails, having written nothing.
    pub fn scatter_add(&self, indices: &Self, rows: usize) -> Result<Self> {
        let (Shape::Matrix(count, cols), Shape::Matrix(numbered, 1)) = (self.0.shape, indices.0.shape) else {
            return Err(error("scatterAdd takes a matrix and one column of row numbers"));
        };
        if count != numbered {
            return Err(error("scatterAdd takes one row number for each row of updates"));
        }
        if rows > EXACT_ROWS {
            return Err(error(&format!("scatterAdd makes at most {EXACT_ROWS} rows, which f32 numbers exactly")));
        }
        self.binary(indices, Shape::Matrix(rows, cols), Op::ScatterAdd(self.clone(), indices.clone()))
    }
    /// This matrix's rows and then `below`'s, which has as many columns.
    pub fn concat_rows(&self, below: &Self) -> Result<Self> {
        let (Shape::Matrix(above, cols), Shape::Matrix(under, same)) = (self.0.shape, below.0.shape) else {
            return Err(error("concatRows takes two matrices"));
        };
        if cols != same {
            return Err(error("concatRows takes matrices of as many columns as each other"));
        }
        let rows = above.checked_add(under).ok_or_else(|| error("concatRows makes more rows than can be counted"))?;
        self.binary(below, Shape::Matrix(rows, cols), Op::ConcatRows(self.clone(), below.clone()))
    }
    /// `count` of this matrix's rows from row `first`, counted from zero.
    pub fn slice_rows(&self, first: usize, count: usize) -> Result<Self> {
        let Shape::Matrix(rows, cols) = self.0.shape else {
            return Err(error("sliceRows takes a matrix"));
        };
        if first.checked_add(count).is_none_or(|end| end > rows) {
            return Err(error("sliceRows takes rows the matrix has"));
        }
        let shape = Shape::Matrix(count, cols);
        Self::new(shape, Op::SliceRows(self.clone(), first), 1 + self.0.depth, self.0.lease.domain.clone())
    }
    /// `count` products in one. This value is `count` left matrices one above another, `rhs` is as
    /// many right matrices one above another, and the result is their products one above another: the
    /// first left matrix by the first right, the second by the second. Each is the product
    /// [`Self::matmul`] gives of its pair, to the bit under [`Numeric::Strict`].
    pub fn matmul_each(&self, rhs: &Self, count: usize) -> Result<Self> {
        let (Shape::Matrix(left, inner), Shape::Matrix(right, cols)) = (self.0.shape, rhs.0.shape) else {
            return Err(error("matmulEach takes two matrices"));
        };
        if count == 0 {
            return Err(error("matmulEach takes at least one product"));
        }
        if !left.is_multiple_of(count) || !right.is_multiple_of(count) {
            return Err(error("matmulEach takes rows that divide evenly among its products"));
        }
        if right / count != inner {
            return Err(error("matmulEach inner dimensions differ"));
        }
        let shape = Shape::Matrix(left, cols);
        shape
            .elements()?
            .checked_mul(inner)
            .filter(|n| *n <= self.0.lease.domain.limits.work)
            .ok_or_else(|| error("matmulEach work budget exceeded"))?;
        self.binary(rhs, shape, Op::MatMulEach(self.clone(), rhs.clone(), count))
    }
    /// The squared distance from each row of this matrix to each row of `other`, which has as many
    /// columns: a row for each row here and a column for each row there. Each is the sum over the
    /// columns, in increasing order from `+0`, of the square of the two elements' difference, with the
    /// difference, the square and each addition rounded to f32: the bits `sub`, `mul` by itself and
    /// `sum_rows` give of the two rows, under either numerical mode.
    pub fn squared_distances(&self, other: &Self) -> Result<Self> {
        let (Shape::Matrix(rows, cols), Shape::Matrix(others, same)) = (self.0.shape, other.0.shape) else {
            return Err(error("squaredDistances takes two matrices"));
        };
        if cols != same {
            return Err(error("squaredDistances takes matrices of as many columns as each other"));
        }
        let shape = Shape::Matrix(rows, others);
        shape
            .elements()?
            .checked_mul(cols)
            .filter(|n| *n <= self.0.lease.domain.limits.work)
            .ok_or_else(|| error("squaredDistances work budget exceeded"))?;
        self.binary(other, shape, Op::Distances(self.clone(), other.clone()))
    }
    /// Validates the DAG into a [`Program`]. The result retains no node and no input data.
    pub fn compile(&self) -> Result<Program> {
        self.compile_with(Numeric::Strict)
    }
    /// [`Self::compile`] under an explicit numerical mode.
    pub fn compile_with(&self, numeric: Numeric) -> Result<Program> {
        Self::compile_each(&[self], numeric)
    }
    /// Validates the DAGs of `outputs` into one [`Program`] that gives each of them, in order, having
    /// computed whatever they share once. An expression may be given more than once.
    pub fn compile_each(outputs: &[&Self], numeric: Numeric) -> Result<Program> {
        type Ids = HashMap<*const Node, usize>;
        fn visit(expr: &Expr, ids: &mut Ids, steps: &mut Vec<Step>) -> Result<usize> {
            let key = Arc::as_ptr(&expr.0);
            if let Some(id) = ids.get(&key) {
                return Ok(*id);
            }
            let op = match &expr.0.op {
                Op::Slot(id) => Instruction::Slot(*id),
                Op::Constant(v) => Instruction::Constant(*v),
                Op::Add(a, b) => Instruction::Add(visit(a, ids, steps)?, visit(b, ids, steps)?),
                Op::Mul(a, b) => Instruction::Mul(visit(a, ids, steps)?, visit(b, ids, steps)?),
                Op::MatMul(a, b) => Instruction::MatMul(visit(a, ids, steps)?, visit(b, ids, steps)?),
                Op::Normalize(a, epsilon, center) => Instruction::Normalize(visit(a, ids, steps)?, *epsilon, *center),
                Op::Softmax(a) => Instruction::Softmax(visit(a, ids, steps)?),
                Op::Transpose(a) => Instruction::Transpose(visit(a, ids, steps)?),
                Op::SumRows(a) => Instruction::SumRows(visit(a, ids, steps)?),
                Op::Reduce(operation, a) => Instruction::Reduce(*operation, visit(a, ids, steps)?),
                Op::Gather(table, indices) => {
                    Instruction::Gather(visit(table, ids, steps)?, visit(indices, ids, steps)?)
                }
                Op::ScatterAdd(updates, indices) => {
                    Instruction::ScatterAdd(visit(updates, ids, steps)?, visit(indices, ids, steps)?)
                }
                Op::ConcatRows(above, below) => {
                    Instruction::ConcatRows(visit(above, ids, steps)?, visit(below, ids, steps)?)
                }
                Op::SliceRows(a, first) => Instruction::SliceRows(visit(a, ids, steps)?, *first),
                Op::MatMulEach(a, b, count) => {
                    Instruction::MatMulEach(visit(a, ids, steps)?, visit(b, ids, steps)?, *count)
                }
                Op::Distances(a, b) => Instruction::Distances(visit(a, ids, steps)?, visit(b, ids, steps)?),
                Op::Relu(a) => Instruction::Relu(visit(a, ids, steps)?),
                Op::Pair(operation, a, b) => {
                    Instruction::Pair(*operation, visit(a, ids, steps)?, visit(b, ids, steps)?)
                }
                Op::Map(operation, a) => Instruction::Map(*operation, visit(a, ids, steps)?),
                Op::Clamp(a, least, most) => Instruction::Clamp(visit(a, ids, steps)?, *least, *most),
                Op::Keep(a, condition, other) => {
                    Instruction::Keep(visit(a, ids, steps)?, visit(condition, ids, steps)?, visit(other, ids, steps)?)
                }
            };
            if steps.len() >= MAX_NODES {
                return Err(error("graph node budget exceeded"));
            }
            steps.push(Step { shape: expr.0.shape, op });
            ids.insert(key, steps.len() - 1);
            Ok(steps.len() - 1)
        }
        let Some(first) = outputs.first() else { return Err(error("a program takes at least one output")) };
        if outputs.len() > MAX_NODES {
            return Err(error("program output budget exceeded"));
        }
        let (mut steps, mut ids, mut roots) = (Vec::new(), Ids::new(), Vec::with_capacity(outputs.len()));
        for output in outputs {
            first.same_domain(output)?;
            roots.push(visit(output, &mut ids, &mut steps)?);
        }
        let domain = &first.0.lease.domain;
        Program::plan(steps, roots, Lease::acquire(domain.clone(), true)?, numeric, domain.limits().work)
    }
}

/// Validated f32 operations, independent of any execution backend.
#[derive(Clone, Copy, Debug)]
pub enum Instruction {
    Slot(usize),
    Constant(f32),
    Add(usize, usize),
    Mul(usize, usize),
    Relu(usize),
    Pair(Pair, usize, usize),
    Map(Map, usize),
    /// A value, and the least and the most it may be.
    Clamp(usize, f32, f32),
    /// A value, the condition that keeps it and the value elsewhere.
    Keep(usize, usize, usize),
    SumRows(usize),
    /// A reduction of each row of a value.
    Reduce(Reduce, usize),
    Softmax(usize),
    Transpose(usize),
    Normalize(usize, f64, bool),
    MatMul(usize, usize),
    /// A table and the numbers of the rows wanted of it.
    Gather(usize, usize),
    /// Updates and the number of the row each is added to. The step's shape has how many rows there are.
    ScatterAdd(usize, usize),
    /// The rows above and the rows below.
    ConcatRows(usize, usize),
    /// A value and the first of its rows that is kept. The step's shape has how many are.
    SliceRows(usize, usize),
    /// Left matrices one above another in one value, right matrices in another, and how many of each:
    /// their products, one above another.
    MatMulEach(usize, usize, usize),
    /// The squared distance from each row of one value to each row of another.
    Distances(usize, usize),
}
impl Instruction {
    /// The name a script calls this by, which is the name `@jess/tensor` gives the same operation:
    /// `slot` and `constant` for what a program is given, `where` for [`Self::Keep`], and `rmsNorm` or
    /// `layerNorm` for [`Self::Normalize`] as it centres or does not.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Slot(_) => "slot",
            Self::Constant(_) => "constant",
            Self::Add(..) => "add",
            Self::Mul(..) => "mul",
            Self::Relu(_) => "relu",
            Self::Pair(operation, ..) => operation.name(),
            Self::Map(operation, _) => operation.name(),
            Self::Clamp(..) => "clamp",
            Self::Keep(..) => "where",
            Self::SumRows(_) => "sumRows",
            Self::Reduce(operation, _) => operation.name(),
            Self::Softmax(_) => "softmax",
            Self::Transpose(_) => "transpose",
            Self::Normalize(_, _, true) => "layerNorm",
            Self::Normalize(_, _, false) => "rmsNorm",
            Self::MatMul(..) => "matmul",
            Self::Gather(..) => "gather",
            Self::ScatterAdd(..) => "scatterAdd",
            Self::ConcatRows(..) => "concatRows",
            Self::SliceRows(..) => "sliceRows",
            Self::MatMulEach(..) => "matmulEach",
            Self::Distances(..) => "squaredDistances",
        }
    }
    /// The steps this reads, in the order its variant names them; a slot and a constant read none.
    /// What else it carries (a constant, bounds, a count, a first row, an epsilon) is in the variant.
    #[must_use]
    pub const fn operands(self) -> [Option<usize>; 3] {
        match self {
            Self::Slot(_) | Self::Constant(_) => [None; 3],
            Self::Add(a, b)
            | Self::Mul(a, b)
            | Self::Pair(_, a, b)
            | Self::MatMul(a, b)
            | Self::Gather(a, b)
            | Self::ScatterAdd(a, b)
            | Self::ConcatRows(a, b)
            | Self::MatMulEach(a, b, _)
            | Self::Distances(a, b) => [Some(a), Some(b), None],
            Self::Relu(a)
            | Self::Map(_, a)
            | Self::Clamp(a, ..)
            | Self::SumRows(a)
            | Self::Reduce(_, a)
            | Self::Softmax(a)
            | Self::Transpose(a)
            | Self::Normalize(a, ..)
            | Self::SliceRows(a, _) => [Some(a), None, None],
            Self::Keep(kept, condition, other) => [Some(kept), Some(condition), Some(other)],
        }
    }
    /// The values an elementwise operation reads, in order. Other instructions read none this way.
    pub(crate) fn reads(self) -> [Option<usize>; 3] {
        match self {
            Self::Add(a, b) | Self::Mul(a, b) | Self::Pair(_, a, b) => [Some(a), Some(b), None],
            Self::Relu(a) | Self::Map(_, a) | Self::Clamp(a, ..) => [Some(a), None, None],
            Self::Keep(a, condition, other) => [Some(a), Some(condition), Some(other)],
            Self::Slot(_)
            | Self::Constant(_)
            | Self::SumRows(_)
            | Self::Reduce(..)
            | Self::Softmax(_)
            | Self::Transpose(_)
            | Self::Normalize(..)
            | Self::MatMul(..)
            | Self::Gather(..)
            | Self::ScatterAdd(..)
            | Self::ConcatRows(..)
            | Self::SliceRows(..)
            | Self::MatMulEach(..)
            | Self::Distances(..) => [None; 3],
        }
    }
}
/// One typed value in the validated topological plan.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub shape: Shape,
    pub op: Instruction,
}
