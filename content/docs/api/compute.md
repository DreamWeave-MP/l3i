+++
title = "Compute"
description = "The Rust side of @dream/compute: expressions, programs and how they run, tensors and budgets, the extension and its limits, a host's worker threads, integer matrices, random fills, spectra and checkpoints."
weight = 255

[extra]
kind = "api"
+++

Module `l3i::compute`, feature `compute`. The same engine `@dream/compute` gives scripts, for a host
that builds programs itself, shares tensors with scripts or lends its threads.
[Built-in extensions](@/docs/builtin-extensions.md#dream-compute) is the guide from the script's side, and
[The numbers of @dream/compute](@/docs/compute-numerics.md) says what every result is, to the bit.

```rust
use l3i::compute::{Budget, Domain, Expr, Shape, Tensor, View};

fn main() -> l3i::Result<()> {
    let domain = Domain::new(1024, 64);          // live expression nodes, live programs
    let budget = Budget::new(16 << 20);          // bytes of tensors and scratch

    // y = relu(W x), with W 2x3 and x 3x1.
    let w = Expr::slot(0, Shape::Matrix(2, 3), domain.clone())?;
    let x = Expr::slot(1, Shape::Matrix(3, 1), domain)?;
    let program = w.matmul(&x)?.relu()?.compile()?;

    let bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let weights = Tensor::import(&bytes(&[1.0, 2.0, 3.0, -1.0, -2.0, -3.0]), Shape::Matrix(2, 3), &budget)?;
    let input = bytes(&[1.0, 1.0, 1.0]);
    let mut out = [0; 8];
    program.run_into(&[weights.borrow(), View::contiguous(&input, Shape::Matrix(3, 1))?], &mut out, &budget)?;
    assert_eq!(out[..], bytes(&[6.0, 0.0]));
    Ok(())
}
```

An expression holds structure and shapes. A program is an expression checked and planned once. A
tensor is data. None of them keeps the others alive, and all of them are `Send` and `Sync`, so one
program serves every thread.

Every element is an `f32`, and bytes are little-endian and row-major.

## Domain and Limits

{{ api_signature(value="struct Domain") }}

Counts the expression nodes and programs alive, against limits its maker chose. Nothing is
process-wide.

| Method | Meaning |
|---|---|
| `fn new(node_limit: usize, plan_limit: usize) -> Arc<Self>` | With `Limits::default()` |
| `fn with_limits(node_limit: usize, plan_limit: usize, limits: Limits) -> Arc<Self>` | |
| `fn live_nodes(&self) -> usize`, `fn live_plans(&self) -> usize` | |
| `fn denials(&self) -> usize` | How many requests the limits have refused |

{{ api_signature(value="struct Limits { pub elements: usize, pub work: usize }") }}

What one tensor and one run may be: elements in a value and in each of its dimensions (default
1,048,576), and scalar operations in one run (default 67,108,864). They are policy for untrusted
scripts, not limits of the engine.

## Expr

{{ api_signature(value="struct Expr") }}

One immutable value in a computation. Cloning shares the node. Every operation checks its shapes
and returns an error that says what disagreed. Where two shapes meet elementwise, a dimension of one
repeats.

| Method | Meaning |
|---|---|
| `fn slot(id: usize, shape: Shape, domain: Arc<Domain>) -> Result<Self>` | Input number `id`. A program's ids are `0, 1, 2, ...` with none left out |
| `fn constant(value: f32, domain: Arc<Domain>) -> Result<Self>` | One number for every element |
| `fn shape(&self) -> Shape` | |
| `fn add(&self, rhs: &Self) -> Result<Self>`, `fn mul(&self, rhs: &Self) -> Result<Self>` | |
| `fn pair(&self, operation: Pair, rhs: &Self) -> Result<Self>` | `Pair::Sub`, `Div`, `Min` or `Max` |
| `fn map(&self, operation: Map) -> Result<Self>` | `Map::Abs`, `Sqrt`, `Rsqrt`, `Exp`, `Log`, `Sigmoid`, `Tanh`, `Silu` or `Gelu` |
| `fn relu(&self) -> Result<Self>`, `fn scale(&self, factor: f32) -> Result<Self>` | |
| `fn clamp(&self, least: f32, most: f32) -> Result<Self>` | |
| `fn keep(&self, condition: &Self, other: &Self) -> Result<Self>` | This where `condition` is greater than zero, `other` elsewhere. Scripts call it `where` |
| `fn sum_rows(&self) -> Result<Self>` | Each row's sum, in column order |
| `fn reduce(&self, operation: Reduce) -> Result<Self>` | `Reduce::Max`, `Min`, `Mean`, `LogSumExp`, `ArgMax`, `ArgMin` or `Top(count)` of each row |
| `fn softmax(&self) -> Result<Self>` | Of each row |
| `fn normalize(&self, epsilon: f64, center: bool) -> Result<Self>` | Layer normalization of each row when `center`, RMS normalization otherwise |
| `fn transpose(&self) -> Result<Self>` | |
| `fn matmul(&self, rhs: &Self) -> Result<Self>` | |
| `fn matmul_each(&self, rhs: &Self, count: usize) -> Result<Self>` | `count` products at once, the matrices stacked one above another on both sides and in the result |
| `fn squared_distances(&self, other: &Self) -> Result<Self>` | From each row here to each row there |
| `fn gather(&self, indices: &Self) -> Result<Self>` | The rows a column of row numbers names |
| `fn scatter_add(&self, indices: &Self, rows: usize) -> Result<Self>` | Each row added to the row its number names, in a matrix of `rows` rows |
| `fn concat_rows(&self, below: &Self) -> Result<Self>`, `fn slice_rows(&self, first: usize, count: usize) -> Result<Self>` | |

A run whose row numbers name a row that isn't there fails, having written nothing. An f32 counts
exactly up to 2^24, so `EXACT_ROWS` is the most rows a table of row numbers can address, and
`EXACT_COLUMNS` the most columns `Mean`, `ArgMax` and `ArgMin` take.

### Gradients and training

Each of these builds an ordinary expression, so a whole training step is one program.

| Method | Meaning |
|---|---|
| `fn gradients(&self, wrt: &[&Self], seed: Option<&Self>) -> Result<Vec<Self>>` | The gradient of this value with respect to each of `wrt`. Without a seed this value has one element |
| `fn gradient(&self, wrt: &Self) -> Result<Self>` | With respect to one, without a seed |
| `fn cross_entropy(&self, targets: &Self) -> Result<Self>` | The mean over rows of scores against target distributions |
| `fn logistic_loss(&self, labels: &Self) -> Result<Self>` | The mean, over elements, of scores against labels from 0 to 1 |
| `fn mean_squared_error(&self, targets: &Self) -> Result<Self>` | |
| `fn softplus(&self) -> Result<Self>` | |
| `fn sgd(&self, gradient: &Self, rate: &Self) -> Result<Self>` | This weight after a step |
| `fn momentum(&self, gradient: &Self, velocity: &Self, rate: &Self, momentum: f32) -> Result<(Self, Self)>` | The weight and the velocity after a step |
| `fn adamw(&self, gradient: &Self, first: &Self, second: &Self, step: &Self, rate: &Self, set: &AdamW) -> Result<[Self; 3]>` | The weight and both running means after a step. `step` counts from one |

{{ api_signature(value="struct AdamW { pub decay: f32, pub beta1: f32, pub beta2: f32, pub epsilon: f32 }") }}

The default is `0.01`, `0.9`, `0.999` and `1e-8`.

### Compiling

| Method | Meaning |
|---|---|
| `fn compile(&self) -> Result<Program>` | Under `Numeric::Strict` |
| `fn compile_with(&self, numeric: Numeric) -> Result<Program>` | |
| `fn compile_each(outputs: &[&Self], numeric: Numeric) -> Result<Program>` | One program that gives each output, computing what they share once |

{{ api_signature(value="enum Numeric { Strict, Fast }") }}

`Strict`, the default, gives the same bits on every CPU. `Fast` may round `a * b + c` once and add a
long dot product in lanes, so its results depend on the CPU.

## Program

{{ api_signature(value="struct Program") }}

A validated computation. It holds no expression and no data. Inputs are given by position, with
the shapes `signature()` lists.

| Method | Meaning |
|---|---|
| `fn run(&self, inputs: &[&Tensor], budget: &Arc<Budget>) -> Result<Tensor>` | Into a new tensor charged to `budget` |
| `fn run_into(&self, inputs: &[View<'_>], out: &mut [u8], budget: &Arc<Budget>) -> Result<()>` | Into the caller's bytes, of exactly the output's size. An `Err` leaves `out` as it was |
| `fn run_each(&self, inputs: &[&Tensor], budget: &Arc<Budget>, executor: Option<&dyn Executor>) -> Result<Vec<Tensor>>` | Every output of a program that has several |
| `fn run_into_each(&self, inputs: &[View<'_>], outs: &mut [&mut [u8]], budget: &Arc<Budget>, executor: Option<&dyn Executor>) -> Result<()>` | The same into the caller's bytes |
| `fn run_parallel(&self, inputs: &[&Tensor], budget: &Arc<Budget>, executor: &dyn Executor) -> Result<Tensor>` | `run` on a host's workers, with the same bits |
| `fn run_into_parallel(&self, inputs: &[View<'_>], out: &mut [u8], budget: &Arc<Budget>, executor: &dyn Executor) -> Result<()>` | `run_into` on a host's workers |
| `fn signature(&self) -> &[Shape]` | The inputs' shapes |
| `fn outputs(&self) -> &[Shape]`, `fn output_shape(&self) -> Shape` | Every output's shape; the first's |
| `fn steps(&self) -> &[Step]`, `fn roots(&self) -> &[usize]` | The program as data, below |
| `fn dump(&self) -> String` | The plan as text, for a person |

`run` and `run_into` are for a program of one output. `run_with` and `run_each_with` choose the kernel
(`Isa`) and the elements per dispatch, for tests and sweeps.

{{ api_signature(value="trait Executor: Send + Sync + Debug { fn workers(&self) -> usize; fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)); }") }}

A host's threads, lent to a run. The engine has none of its own. `workers` is how many tasks can
usefully run at once. `run` calls `task(i)` once for each `i` below `tasks`, on any threads, and
returns when all have returned; the calling thread may take some itself. Skipping a task can't
break memory safety: the run reports an error, and that is the one error that can leave an output partly
written.

### A program as data

A backend with kernels of its own reads the plan instead of running it.

{{ api_signature(value="struct Step { pub shape: Shape, pub op: Instruction }") }}

{{ api_signature(value="enum Instruction") }}

`Slot`, `Constant`, `Add`, `Mul`, `Relu`, `Pair`, `Map`, `Clamp`, `Keep`, `SumRows`, `Reduce`,
`Softmax`, `Transpose`, `Normalize`, `MatMul`, `Gather`, `ScatterAdd`, `ConcatRows`, `SliceRows`,
`MatMulEach` and `Distances`. Each names the earlier steps it reads.

| Method | Meaning |
|---|---|
| `const fn name(self) -> &'static str` | The name scripts call it by |
| `const fn operands(self) -> [Option<usize>; 3]` | The steps it reads, in order |

`roots()` gives the step each output is. `Pair`, `Map` and `Reduce` have `name()` too, and `Pair::ALL`,
`Map::ALL` and `Reduce::PLAIN` list them. `Pair::of(a, b)` and `Map::of(value)` compute one element as
the strict kernels do, and `compute::math` has the functions behind them.

## Tensors

{{ api_signature(value="enum Shape { Scalar, Matrix(usize, usize) }") }}

`fn elements(self) -> Result<usize>`; `fn dims(self) -> (usize, usize)`, where a scalar is one by one.

{{ api_signature(value="struct Tensor") }}

Immutable elements and a shape. Cloning shares them.

| Method | Meaning |
|---|---|
| `fn import(bytes: &[u8], shape: Shape, budget: &Arc<Budget>) -> Result<Self>` | A copy, charged to `budget` |
| `fn import_view(bytes: &BufferView<'_>, shape: Shape, budget: &Arc<Budget>) -> Result<Self>` | The same from a Luau buffer |
| `fn from_storage(owner: Arc<dyn Storage>, shape: Shape, offset: usize, strides: [usize; 2]) -> Result<Self>` | Over memory the host owns, without a copy. Its bytes are the host's to account for |
| `fn view(&self, shape: Shape, offset: usize, strides: [usize; 2]) -> Result<Self>` | Another shape over elements of this one, offset and strides in bytes. It can only reach elements this tensor has |
| `fn prepare_right(&self, budget: &Arc<Budget>) -> Result<Self>`, `fn prepare_left(&self, budget: &Arc<Budget>) -> Result<Self>` | The same elements, also packed for repeated products as the right operand; or as the left operand of a product with one column |
| `fn prepared_bytes(&self) -> usize` | What the packing holds |
| `fn borrow(&self) -> View<'_>`, `fn readback(&self) -> Result<Vec<u8>>` | A view for `run_into`; a copy |
| `fn shape(&self) -> Shape`, `fn shares_storage(&self, other: &Self) -> bool` | |

{{ api_signature(value="trait Storage: Send + Sync + Debug { fn bytes(&self) -> &[u8]; }") }}

Memory a host lends to tensors. It must stay where it is, and unchanged, for as long as the owner lives.

{{ api_signature(value="struct View<'a>") }}

A borrowed input. `fn contiguous(bytes: &[u8], shape: Shape) -> Result<View<'_>>`, `fn shape(&self) ->
Shape`, `fn at(&self, row: usize, col: usize) -> f32`.

{{ api_signature(value="struct Budget") }}

The bytes of native memory tensors, packings and runs may hold. `fn new(limit: usize) -> Arc<Self>`,
`fn with_elements(limit: usize, elements: usize) -> Arc<Self>` (the most elements in one tensor), and
`limit()`, `used()`, `peak()`, `allocations()` and `denials()`. A host whose tensors can be held by
garbage alone compares `denials()` around a failed call, collects and tries again, as the script module does.

## The extension

Module `l3i::compute::script`.

{{ api_signature(value="struct ComputeExtension") }}

| Constructor | Meaning |
|---|---|
| `ComputeExtension::default()` | Each runtime gets a domain and a budget of its own, with `ComputeLimits::default()` |
| `fn new(limits: ComputeLimits) -> Self` | The same with other limits |
| `fn shared(budget: Arc<Budget>, domain: Arc<Domain>) -> Self` | Every runtime of the plan charges these, which the host can read and use too |
| `fn with_executor(self, executor: Arc<dyn Executor>) -> Self` | Scripts' programs use the host's workers where sharing pays, with the same bits |

{{ api_signature(value="struct ComputeLimits { pub memory_bytes: usize, pub graph_nodes: usize, pub programs: usize, pub graph: Limits }") }}

64 MiB, 4096 nodes, 512 programs and `Limits::default()`. Luau's memory limit can't see native
tensors, so this is what bounds them.

| Userdata | What a host does with it |
|---|---|
| `ScriptTensor` | `fn new(tensor: Tensor, budget: Arc<Budget>) -> Self` hands a script a tensor; `fn tensor(&self) -> &Tensor` takes one from an argument |
| `ScriptProgram` | `fn program(&self) -> &Program`, `fn budget(&self) -> &Arc<Budget>` |
| `ScriptExpression`, `ScriptIntegerMatrix` | Opaque |

## Integer matrices

Module `l3i::compute::quantized`: weights of 8 or 4 bits times 8-bit activations, summed exactly and
rounded once.

{{ api_signature(value="struct Matrix") }}

| Method | Meaning |
|---|---|
| `fn int8(weights: &[i8], cols: usize, scales: &[f64], budget: &Arc<Budget>) -> Result<Self>` | One scale for each row |
| `fn int4(weights: &[u8], cols: usize, groups: Groups<'_>, budget: &Arc<Budget>) -> Result<Self>` | Two weights to a byte, low nibble first, each row on a whole byte |
| `fn matvec(&self, input: &[i8], input_scale: f64, out: &mut [f32]) -> Result<()>` | Allocates nothing. Refuses before it writes anything |
| `fn rows(&self) -> usize`, `fn cols(&self) -> usize`, `fn bytes(&self) -> usize` | |

{{ api_signature(value="struct Groups<'a> { pub rows: usize, pub scales: &'a [f64] }") }}

One scale for every `rows` rows; the last group may be shorter.

`matvec` and `matvec_i4` do one product without preparing a matrix, and `dot` and `dot_i4` give the
exact integer sum as an `i64`. Each has a `_with` form that takes an `IntegerIsa` (`Baseline` or
`Native`), as `Matrix::int8_with` and `int4_with` do. The bits are the same on every one.

## Random fills

Module `l3i::compute::random`. The seed and the counter fix every bit, on every machine.

| Function | Meaning |
|---|---|
| `fn uniform(out: &mut [u8], seed: u64, counter: u64, least: f32, most: f32) -> Result<u64>` | Fills `out` with f32 values and returns the counter the next fill starts at |
| `fn normal(out: &mut [u8], seed: u64, counter: u64, mean: f32, deviation: f32) -> Result<u64>` | |
| `fn after(counter: u64, bytes: usize) -> Result<u64>` | The counter after a fill of `bytes` |
| `fn philox(counter: [u32; 4], key: [u32; 2]) -> [u32; 4]` | One block of Philox4x32-10 |

## Spectra

Module `l3i::compute::spectral`.

| Item | Meaning |
|---|---|
| `fn rfft(samples: &[f32], n: usize, out: &mut [f32]) -> Result<()>` | The transform of each row of `n` samples, a power of two: `bins(n)` complex bins a row, real and imaginary parts interleaved |
| `fn magnitudes(spectrum: &[f32], out: &mut [f32]) -> Result<()>` | Each bin's magnitude |
| `const fn bins(n: usize) -> usize` | `n / 2 + 1` |
| `const MAX_SAMPLES: usize` | 1,048,576 |

## Checkpoints

Module `l3i::compute::checkpoint`: named matrices and a SHA-256 of all of them, in one block of bytes.

| Item | Meaning |
|---|---|
| `fn save(entries: &[Entry<'_>]) -> Result<Vec<u8>>` | In any order; what is written is the same |
| `fn load(bytes: &[u8]) -> Result<Checkpoint<'_>>` | Copies nothing. Refuses anything whose hash or layout is wrong |
| `fn hex(hash: &[u8; 32]) -> String` | |
| `const MAGIC: [u8; 8]`, `const HASH_BYTES: usize` | `L3ICKPT1`; 32 |

{{ api_signature(value="struct Entry<'a> { pub name: &'a str, pub rows: usize, pub cols: usize, pub bytes: &'a [u8] }") }}

`fn shape(&self) -> Shape`, and `fn view(&self) -> Result<View<'a>>` to run a program on the matrix where it lies.

{{ api_signature(value="struct Checkpoint<'a>") }}

`fn entries(&self) -> &[Entry<'a>]`, ordered by name; `fn get(&self, name: &str) -> Option<&Entry<'a>>`;
`fn hash(&self) -> [u8; 32]`. The hash finds damage. It does not say who wrote the file.

## For tests and benches

Feature `compute-testing` adds what the engine is checked with, and nothing a host needs:
`compute::reference` (the per-element interpreter and `Program::run_reference`), `compute::lowering`
(`Program::native_source` and `Program::shader_source`) and `compute::forward` (a synthetic forward pass).
