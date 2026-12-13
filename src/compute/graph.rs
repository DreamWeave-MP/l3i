//! Typed expression nodes: structure and shapes only. Nodes never hold input data.
use crate::Result;
use crate::compute::program::{Numeric, Program};
use crate::compute::{Limits, Shape, error};
use std::collections::HashMap;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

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
    SumRows(Expr),
    Softmax(Expr),
    Transpose(Expr),
    Normalize(Expr, f64, bool),
    MatMul(Expr, Expr),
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
    /// Validates the DAG into a [`Program`]. The result retains no node and no input data.
    pub fn compile(&self) -> Result<Program> {
        self.compile_with(Numeric::Strict)
    }
    /// [`Self::compile`] under an explicit numerical mode.
    pub fn compile_with(&self, numeric: Numeric) -> Result<Program> {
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
                Op::Relu(a) => Instruction::Relu(visit(a, ids, steps)?),
            };
            if steps.len() >= MAX_NODES {
                return Err(error("graph node budget exceeded"));
            }
            steps.push(Step { shape: expr.0.shape, op });
            ids.insert(key, steps.len() - 1);
            Ok(steps.len() - 1)
        }
        let mut steps = Vec::new();
        visit(self, &mut Ids::new(), &mut steps)?;
        let domain = &self.0.lease.domain;
        Program::plan(steps, Lease::acquire(domain.clone(), true)?, numeric, domain.limits().work)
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
    SumRows(usize),
    Softmax(usize),
    Transpose(usize),
    Normalize(usize, f64, bool),
    MatMul(usize, usize),
}
/// One typed value in the validated topological plan.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub shape: Shape,
    pub op: Instruction,
}
