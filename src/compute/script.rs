//! The `@dream/compute` extension: typed f32 graphs, reusable programs and immutable tensors from
//! Luau, over a native memory budget and graph limits the host chooses.
//!
//! Every script value carries the budget it charges, so a call reaches its accounting without a
//! lookup and a value can never be charged to another runtime's domain. Constructors are bound per
//! runtime in [`ComputeExtension::install`](crate::extension::Extension::install), which is where a
//! runtime gets its own domain or joins the one the host shares between them.

use std::borrow::Cow;
use std::sync::Arc;

use crate::bind::{Call, ParamItem, StackResults, VarArgs};
use crate::compute::kernels::Inline;
use crate::compute::{
    AdamW, Budget, Domain, Executor, Expr, Limits, Map, Numeric, Pair, Program, Reduce, Shape, Tensor, View,
    checkpoint, quantized, random, spectral,
};
use crate::convert::{BufferView, Exact, FromView, NewBuffer, new_buffer};
use crate::error::{Error, Result};
use crate::extension::{Extension, ExtensionDescriptor, InstallContext, ModuleInstaller, TagPolicy, UserdataBuilder};
use crate::stack::{Scope, ValueView};
use crate::userdata::{Owned, Userdata, push_owned};

const EXTENSION_ID: &str = "dream.compute";
const MODULE: &str = "@dream/compute";

/// What one domain may hold. Native tensors are invisible to Luau's memory limit, so this is what
/// bounds them.
#[derive(Clone, Copy, Debug)]
pub struct ComputeLimits {
    /// Live tensors, prepared weights, temporaries and scratch, in bytes.
    pub memory_bytes: usize,
    /// Live expression nodes.
    pub graph_nodes: usize,
    /// Live compiled programs.
    pub programs: usize,
    /// What one tensor and one run of a program may be. Raise these only for trusted scripts, and
    /// with `memory_bytes` to match: a run can do this much work however little memory it holds.
    pub graph: Limits,
}

impl Default for ComputeLimits {
    fn default() -> Self {
        Self { memory_bytes: 64 << 20, graph_nodes: 4096, programs: 512, graph: Limits::default() }
    }
}

#[derive(Clone, Debug)]
enum Resources {
    PerRuntime(ComputeLimits),
    Shared(Arc<Budget>, Arc<Domain>),
}

/// The extension. By default every runtime from a plan gets its own [`ComputeLimits::default`].
#[derive(Clone, Debug)]
pub struct ComputeExtension {
    resources: Resources,
    executor: Option<Arc<dyn Executor>>,
}

impl Default for ComputeExtension {
    fn default() -> Self {
        Self::new(ComputeLimits::default())
    }
}

impl ComputeExtension {
    /// Every runtime from the plan gets its own domain with these limits.
    #[must_use]
    pub fn new(limits: ComputeLimits) -> Self {
        Self { resources: Resources::PerRuntime(limits), executor: None }
    }

    /// Every runtime from the plan charges this one domain, which the host can also read and share
    /// with its own work.
    #[must_use]
    pub fn shared(budget: Arc<Budget>, domain: Arc<Domain>) -> Self {
        Self { resources: Resources::Shared(budget, domain), executor: None }
    }

    /// Lends these workers to every program scripts run, where sharing the work pays. Each worker's
    /// scratch counts against the domain's memory, and results are the same to the bit. Without this a
    /// run stays on the thread that called it. `runInto`'s promise that a call that raises leaves its
    /// output alone relies on `executor` keeping [`Executor::run`]'s contract.
    #[must_use]
    pub fn with_executor(mut self, executor: Arc<dyn Executor>) -> Self {
        self.executor = Some(executor);
        self
    }
}

/// An immutable tensor as scripts hold it. Hosts wrap their own, such as one over shared storage.
/// Cloning retains the owner, never the payload.
#[derive(Clone, Debug)]
pub struct ScriptTensor {
    tensor: Tensor,
    budget: Arc<Budget>,
}
/// An expression as scripts hold it.
#[derive(Debug)]
pub struct ScriptExpression {
    expression: Expr,
    budget: Arc<Budget>,
    domain: Arc<Domain>,
    executor: Option<Arc<dyn Executor>>,
}
/// A compiled program as scripts hold it.
#[derive(Debug)]
pub struct ScriptProgram {
    program: Program,
    budget: Arc<Budget>,
    /// The host's workers, if it lent any and this program has work to share among them.
    executor: Option<Arc<dyn Executor>>,
    /// Each input's shape and its bytes, which every `runInto` would otherwise work out again.
    slots: Box<[(Shape, usize)]>,
    /// Whether the program has one output, which is the call that takes one buffer for it.
    single: bool,
}

/// An integer matrix prepared for products, as scripts hold it.
#[derive(Debug)]
pub struct ScriptIntegerMatrix {
    matrix: quantized::Matrix,
}

// SAFETY: these own native payloads with no Lua references, and their destructors only release
// memory and adjust atomic counters, so a GC finalizer running them never calls the Lua API.
unsafe impl Userdata for ScriptTensor {
    const NAME: &'static str = "dream.compute.Tensor";
}
// SAFETY: as for `ScriptTensor`.
unsafe impl Userdata for ScriptExpression {
    const NAME: &'static str = "dream.compute.Expression";
}
// SAFETY: as for `ScriptTensor`.
unsafe impl Userdata for ScriptProgram {
    const NAME: &'static str = "dream.compute.Program";
}
// SAFETY: as for `ScriptTensor`.
unsafe impl Userdata for ScriptIntegerMatrix {
    const NAME: &'static str = "dream.compute.IntegerMatrix";
}

impl ScriptTensor {
    /// Wraps `tensor` for a script. Further results of operating on it charge `budget`.
    #[must_use]
    pub fn new(tensor: Tensor, budget: Arc<Budget>) -> Self {
        Self { tensor, budget }
    }
    #[must_use]
    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }
}
impl ScriptExpression {
    fn new(
        call: &Call<'_>,
        budget: &Arc<Budget>,
        domain: &Arc<Domain>,
        executor: Option<&Arc<dyn Executor>>,
        build: impl FnMut() -> Result<Expr>,
    ) -> Result<Owned<Self>> {
        let expression = retrying(call, || domain.denials(), build)?;
        Ok(Owned(Self { expression, budget: budget.clone(), domain: domain.clone(), executor: executor.cloned() }))
    }
    fn derive(&self, call: &Call<'_>, build: impl FnMut() -> Result<Expr>) -> Result<Owned<Self>> {
        Self::new(call, &self.budget, &self.domain, self.executor.as_ref(), build)
    }
    fn compile(&self, call: &Call<'_>, numeric: Numeric) -> Result<Owned<ScriptProgram>> {
        Self::compile_each(call, &[self], numeric)
    }
    /// One program giving each of `outputs`, which charges what the first of them charges.
    fn compile_each(call: &Call<'_>, outputs: &[&Self], numeric: Numeric) -> Result<Owned<ScriptProgram>> {
        let Some(first) = outputs.first() else { return Err(Error::runtime("a program takes at least one output")) };
        let expressions: Inline<&Expr, 8> = outputs.iter().map(|output| &output.expression).collect();
        let program = retrying(call, || first.domain.denials(), || Expr::compile_each(&expressions, numeric))?;
        let sized = |shape: &Shape| Ok((*shape, shape.elements()? * 4));
        let slots = program.signature().iter().map(sized).collect::<Result<_>>()?;
        let single = program.outputs().len() == 1;
        let executor = first.executor.clone().filter(|_| program.shares());
        Ok(Owned(ScriptProgram { program, budget: first.budget.clone(), executor, slots, single }))
    }
}
impl ScriptProgram {
    #[must_use]
    pub fn program(&self) -> &Program {
        &self.program
    }
    #[must_use]
    pub fn budget(&self) -> &Arc<Budget> {
        &self.budget
    }
    /// Into `out`, on the host's workers if it lent any and they help.
    fn run_into(&self, inputs: &[View<'_>], out: &mut [u8]) -> Result<()> {
        match &self.executor {
            Some(executor) => self.program.run_into_parallel(inputs, out, &self.budget, executor.as_ref()),
            None => self.program.run_into(inputs, out, &self.budget),
        }
    }
}

/// Native values look small to Luau's collector, so garbage can hold a limit without ever
/// triggering a cycle. When a limit refuses `body`, collect once and retry.
fn retrying<R>(call: &Call<'_>, denials: impl Fn() -> usize, mut body: impl FnMut() -> Result<R>) -> Result<R> {
    let before = denials();
    let first = body();
    if first.is_err() && denials() != before {
        call.collect_garbage();
        return body();
    }
    first
}

fn collecting<R>(call: &Call<'_>, budget: &Budget, body: impl FnMut() -> Result<R>) -> Result<R> {
    retrying(call, || budget.denials(), body)
}

/// Whether two byte ranges share a byte. An empty range shares none. A range's end never overflows,
/// because a slice cannot extend past the end of the address space.
fn overlaps(a: &[u8], b: &[u8]) -> bool {
    let (a, b) = (a.as_ptr_range(), b.as_ptr_range());
    a.start != a.end && b.start != b.end && a.start < b.end && b.start < a.end
}

/// [`run_buffers_into`] for a program that keeps how it runs, given what it reads.
/// None if it didn't: nothing was written, and what is wrong, if anything is, is for [`run_buffers_into`]
/// to say.
#[inline(always)]
fn run_buffers_at_once(
    program: &ScriptProgram,
    out: &mut BufferView<'_>,
    given: [Option<&BufferView<'_>>; 3],
) -> Option<Result<()>> {
    let mut held: [&[u8]; 3] = [&[]; 3];
    let mut count = 0;
    // SAFETY: as in `run_buffers_into`: nothing runs Lua or writes another view before this returns, and
    // the exclusive slice is made only after every input was found to share no byte with it.
    unsafe {
        for input in given {
            let Some(input) = input else { break };
            let bytes = input.bytes_unchecked();
            if overlaps(bytes, out.bytes_unchecked()) {
                return None;
            }
            held[count] = bytes;
            count += 1;
        }
        if given[count..].iter().any(Option::is_some) {
            return None;
        }
        program.program.run_whole(&held[..count], out.bytes_mut_unchecked(), &program.budget)
    }
}

/// `program:runInto(out, a, b, ...)`: Luau buffers, borrowed for this call and never retained. The
/// first few arrive as separate parameters so that the usual call collects nothing.
fn run_buffers_into(
    program: &ScriptProgram,
    out: &mut BufferView<'_>,
    first: [Option<&BufferView<'_>>; 3],
    rest: &[BufferView<'_>],
) -> Result<()> {
    let slots = &program.slots;
    let given = first.iter().take_while(|input| input.is_some()).count();
    let contiguous = first[given..].iter().all(Option::is_none) && (given == first.len() || rest.is_empty());
    if !contiguous || given + rest.len() != slots.len() {
        return Err(Error::runtime("input slot set mismatch"));
    }
    // SAFETY: no Lua runs and no other view writes between here and the end of `run_into` below.
    // The exclusive slice is only made after every input's byte range is shown disjoint from it,
    // so this holds for any `BufferView`, including sub-ranges of one buffer. Inputs only read, so
    // they may overlap each other.
    unsafe {
        let target = out.bytes_unchecked();
        if rest.is_empty() {
            // The usual call: its few views in place, with nothing to grow.
            let mut views = [View::UNFILLED; 3];
            for ((view, input), slot) in views.iter_mut().zip(first).zip(slots.iter()) {
                let Some(input) = input else { break };
                *view = whole(input, target, slot)?;
            }
            return program.run_into(&views[..given], out.bytes_mut_unchecked());
        }
        let mut views: Inline<View<'_>, 8> = Inline::new();
        for (input, slot) in first.iter().flatten().copied().chain(rest).zip(slots.iter()) {
            views.push(whole(input, target, slot)?);
        }
        program.run_into(&views, out.bytes_mut_unchecked())
    }
}
/// The most bytes a Luau buffer has (`MAX_BUFFER_SIZE`).
const LARGEST_BUFFER: usize = 1 << 30;

/// `compute.save(tensors)`: the checkpoint of a table of tensors by name, as a new buffer, and its hash
/// as the hexadecimal digits a record cites. The elements are written where the buffer lies and copied
/// nowhere else, so they are memory Luau counts: one tensor can be under any number of names. What else
/// this holds is a list no longer than the table.
fn save_tensors(call: &Call<'_>, tensors: ValueView<'_>) -> Result<StackResults> {
    let table = tensors.as_table()?;
    let mut frame = call.frame();
    // To hold a tensor is to copy none of it.
    let mut held: Vec<(String, Tensor)> = Vec::new();
    table.for_each(&frame, |_, name, tensor| {
        // A key that is not a string is refused as it is: nothing here converts it where it lies.
        let name = <&str>::from_view(name).map_err(|_| Error::runtime("save takes a table of tensors by name"))?;
        let tensor = <&ScriptTensor as ParamItem>::read_slot(tensor)?;
        held.push((name.to_owned(), tensor.tensor.clone()));
        Ok(())
    })?;
    let mut unsaved = Vec::with_capacity(held.len());
    for (name, tensor) in &held {
        let (rows, cols) = tensor.shape().dims();
        let size = tensor.shape().elements()? * 4;
        let elements = move |out: &mut [u8]| tensor.copy_to(out);
        unsaved.push(checkpoint::Unsaved { name, rows, cols, size, elements });
    }
    let size = checkpoint::measure(&mut unsaved)?;
    if size > LARGEST_BUFFER {
        return Err(Error::runtime("a checkpoint is larger than a buffer can be"));
    }
    let mut buffer = new_buffer(&frame, size)?;
    // SAFETY: this call has just made the buffer, and nothing else has a view of it.
    let hash = checkpoint::write(&unsaved, unsafe { buffer.bytes_mut_unchecked() });
    frame.push(checkpoint::hex(&hash).as_str())?;
    frame.release();
    Ok(StackResults)
}

/// `compute.load(bytes)`: a table of new tensors by name, each a copy charged to `budget` until it is
/// collected, and the checkpoint's hash. Nothing is made unless the whole checkpoint reads.
fn load_tensors(call: &Call<'_>, budget: &Arc<Budget>, bytes: &BufferView<'_>) -> Result<StackResults> {
    // SAFETY: nothing writes the buffer while this slice lives. This call runs no script, what it
    // pushes are new values, a collection it asks for runs destructors that never call the Lua API,
    // and the argument's slot keeps the buffer where it is.
    let read = checkpoint::load(unsafe { bytes.bytes_unchecked() })?;
    let mut frame = call.frame();
    let table = frame.push_table(0, read.entries().len().min(1024))?;
    for entry in read.entries() {
        let tensor = collecting(call, budget, || Tensor::import(entry.bytes, entry.shape(), budget))?;
        push_owned(&frame, ScriptTensor { tensor, budget: budget.clone() })?;
        table.raw_set(&frame, entry.name)?;
    }
    frame.push(checkpoint::hex(&read.hash()).as_str())?;
    frame.release();
    Ok(StackResults)
}

/// A buffer's bytes as the signed bytes they are to the integer kernels.
fn signed(bytes: &[u8]) -> &[i8] {
    // SAFETY: i8 and u8 have one size and one alignment, and every byte is a value of each.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), bytes.len()) }
}

/// A buffer of little-endian f64 as the scales it holds: where they lie when the bytes are aligned
/// for them and this machine is little-endian, as a Luau buffer is on every machine this is built
/// for, and as a copy otherwise.
fn doubles(bytes: &[u8]) -> Result<Cow<'_, [f64]>> {
    let (eights, odd) = bytes.as_chunks::<8>();
    if !odd.is_empty() {
        return Err(Error::runtime("an integer product's scales are a buffer of whole f64 elements"));
    }
    // SAFETY: every eight bytes are a value of f64, and `align_to` gives as its middle only what is
    // aligned for one.
    let (before, scales, after) = unsafe { bytes.align_to::<f64>() };
    if cfg!(target_endian = "little") && before.is_empty() && after.is_empty() {
        return Ok(Cow::Borrowed(scales));
    }
    let mut copied = Vec::new();
    copied.try_reserve_exact(eights.len()).map_err(|_| Error::runtime("compute allocation failed"))?;
    copied.extend(eights.iter().map(|eight| f64::from_le_bytes(*eight)));
    Ok(Cow::Owned(copied))
}

/// A buffer of little-endian f32 as the values it holds: where they lie when aligned on a little-endian
/// machine, which a Luau buffer always is here, and as a copy otherwise.
fn floats<'a>(bytes: &'a [u8], what: &str) -> Result<Cow<'a, [f32]>> {
    let (fours, odd) = bytes.as_chunks::<4>();
    if !odd.is_empty() {
        return Err(Error::runtime(format!("{what} is a buffer of whole f32 elements")));
    }
    // SAFETY: every four bytes are a value of f32, and `align_to` gives as its middle only what is
    // aligned for one.
    let (before, values, _) = unsafe { bytes.align_to::<f32>() };
    if cfg!(target_endian = "little") && before.is_empty() && values.len() == fours.len() {
        return Ok(Cow::Borrowed(values));
    }
    let mut copied = Vec::new();
    copied.try_reserve_exact(fours.len()).map_err(|_| Error::runtime("compute allocation failed"))?;
    copied.extend(fours.iter().map(|four| f32::from_le_bytes(*four)));
    Ok(Cow::Owned(copied))
}

/// `compute.rfft` and `compute.magnitudes`: `work` writes `out`, a buffer of little-endian f32, from
/// `input`'s f32, or refuses having written nothing. The output shares no byte with the input.
fn spectral_into(
    out: &mut BufferView<'_>,
    input: &BufferView<'_>,
    work: impl FnOnce(&[f32], &mut [f32]) -> Result<()>,
) -> Result<()> {
    // SAFETY: no Lua runs and nothing else writes either buffer while these slices live: the kernels
    // are arithmetic that calls nothing, and each view's slot keeps its buffer where it is. The output's
    // bytes are read here only for where they lie.
    let (input, target) = unsafe { (input.bytes_unchecked(), out.bytes_unchecked()) };
    if overlaps(input, target) {
        return Err(Error::runtime("a spectrum's output is not its input"));
    }
    let input = floats(input, "a spectrum's input")?;
    // SAFETY: as above, and the output was just shown to share no byte with the input.
    let target = floats_mut(unsafe { out.bytes_mut_unchecked() })?;
    work(&input, target)?;
    // The kernels write this machine's f32, and a buffer holds little-endian ones.
    for value in target {
        *value = f32::from_bits(value.to_bits().to_le());
    }
    Ok(())
}

/// The spectra of rows of samples, and the magnitudes of their bins, over buffers.
fn install_spectral(module: &mut ModuleInstaller<'_>) -> Result<()> {
    module.function("rfft", |mut out: BufferView<'_>, samples: BufferView<'_>, n: Option<Exact<usize>>| {
        let n = n.map_or(samples.len() / 4, |n| n.0);
        spectral_into(&mut out, &samples, |samples, out| spectral::rfft(samples, n, out))
    })?;
    module.function("magnitudes", |mut out: BufferView<'_>, spectrum: BufferView<'_>| {
        spectral_into(&mut out, &spectrum, spectral::magnitudes)
    })?;
    Ok(())
}

/// A buffer of f32 as the elements a kernel over buffers writes.
fn floats_mut(bytes: &mut [u8]) -> Result<&mut [f32]> {
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::runtime("a kernel's output is a buffer of whole f32 elements"));
    }
    // SAFETY: every four bytes are a value of f32, and `align_to_mut` gives as its middle only what
    // is aligned for one.
    let (before, floats, after) = unsafe { bytes.align_to_mut::<f32>() };
    if before.is_empty() && after.is_empty() {
        Ok(floats)
    } else {
        Err(Error::runtime("a kernel's output is not aligned for f32"))
    }
}

/// `compute.matvecInt8` and `compute.matvecInt4`: `product` writes `out`, a buffer of little-endian
/// f32, from the weights, the input and the scales, or refuses having written nothing. The output
/// shares no byte with an operand.
fn integer_product(
    out: &mut BufferView<'_>,
    weights: &BufferView<'_>,
    input: &BufferView<'_>,
    scales: &BufferView<'_>,
    product: impl FnOnce(&mut [f32], &[u8], &[i8], &[f64]) -> Result<()>,
) -> Result<()> {
    // SAFETY: no Lua runs and nothing else writes a buffer while these slices live: the kernels are
    // arithmetic that calls nothing, and each view's slot keeps its buffer where it is. The output's
    // bytes are read here only for where they lie.
    let (weights, input, scales, target) = unsafe {
        (weights.bytes_unchecked(), input.bytes_unchecked(), scales.bytes_unchecked(), out.bytes_unchecked())
    };
    if [weights, input, scales].iter().any(|operand| overlaps(operand, target)) {
        return Err(Error::runtime("an integer product's output is not one of its operands"));
    }
    let scales = doubles(scales)?;
    // SAFETY: as above, and the output was just shown to share no byte with any other slice here.
    let floats = floats_mut(unsafe { out.bytes_mut_unchecked() })?;
    product(floats, weights, signed(input), &scales)?;
    // The kernels write this machine's f32, and a buffer holds little-endian ones.
    for value in floats {
        *value = f32::from_bits(value.to_bits().to_le());
    }
    Ok(())
}

/// The last counter a script is given: past 2^53 a number no longer holds every integer.
const LAST_COUNTER: u64 = 1 << 53;

/// A random fill of the whole of `out` from `counter`, for a script: the counter after it, as a number.
/// A fill whose next counter a number could not hold exactly is refused before anything is written.
fn filled(out: &mut BufferView<'_>, counter: u64, fill: impl FnOnce(&mut [u8]) -> Result<u64>) -> Result<f64> {
    if random::after(counter, out.len())? > LAST_COUNTER {
        return Err(Error::runtime("a random fill's counter passes 2^53, the last a number holds exactly"));
    }
    // SAFETY: no Lua runs and nothing else reads or writes the buffer while this slice lives: `out` is
    // the only view of a buffer this call was given, and the fill is arithmetic that calls nothing.
    let next = fill(unsafe { out.bytes_mut_unchecked() })?;
    #[allow(clippy::cast_precision_loss)] // At most 2^53, which a number holds exactly.
    Ok(next as f64)
}
/// `program:runInto(out, ..., a, b, ...)` for a program of several outputs, from its arguments as they
/// arrive: a buffer for each output, then one for each input, all borrowed for this call and never
/// retained. Kept out of the call for one output, which it would otherwise cost the moves.
#[cold]
#[inline(never)]
fn run_buffers_listed<'a>(
    program: &ScriptProgram,
    call: &Call<'_>,
    mut out: BufferView<'a>,
    mut named: [Option<BufferView<'a>>; 3],
    mut rest: Vec<BufferView<'a>>,
) -> Result<()> {
    // A buffer left out ends the list, as it does where there is one output.
    let leading = named.iter().take_while(|buffer| buffer.is_some()).count();
    if named[leading..].iter().any(Option::is_some) || (leading != named.len() && !rest.is_empty()) {
        return Err(Error::runtime("output and input set mismatch"));
    }
    let slots = &program.slots;
    let count = program.program.outputs().len();
    collecting(call, &program.budget, || {
        if 1 + leading + rest.len() != count + slots.len() {
            return Err(Error::runtime("output and input set mismatch"));
        }
        // The first `count` buffers are the outputs, wherever among the named ones and the others that ends.
        let (named_outs, named_inputs) = named.split_at_mut(leading.min(count - 1));
        let (rest_outs, rest_inputs) = rest.split_at_mut((count - 1).saturating_sub(leading));
        // SAFETY: no Lua runs and no other view writes between here and the end of `run_into_each` below.
        // An exclusive slice is only made after every output's byte range is shown disjoint from every
        // other output's and from every input's, and after the shared slices the outputs were compared
        // by are done with, so this holds for any `BufferView`, including sub-ranges of one buffer.
        // Inputs only read, so they may overlap each other.
        unsafe {
            // Filled where it lies: a list of views is large to hand back from a block.
            let mut views: Inline<View<'_>, 8> = Inline::new();
            {
                let outs: Inline<&[u8], 8> = std::iter::once(&out)
                    .chain(named_outs.iter().flatten())
                    .chain(rest_outs.iter())
                    .map(|out| out.bytes_unchecked())
                    .collect();
                for (nth, target) in outs.iter().enumerate() {
                    if outs[..nth].iter().any(|other| overlaps(other, target)) {
                        return Err(Error::runtime("output buffer aliases another output"));
                    }
                }
                for (input, (shape, bytes)) in named_inputs.iter().flatten().chain(rest_inputs.iter()).zip(slots.iter())
                {
                    let held = input.bytes_unchecked();
                    if outs.iter().any(|out| overlaps(held, out)) {
                        return Err(Error::runtime("output buffer aliases an input"));
                    }
                    if held.len() != *bytes {
                        return Err(Error::runtime("input byte size mismatch"));
                    }
                    views.push(View::lying(held, *shape, 0, [shape.dims().1 * 4, 4]));
                }
            }
            // A few outputs are listed on the stack, and more than that in a list of their own.
            let outs = std::iter::once(&mut out)
                .chain(named_outs.iter_mut().flatten())
                .chain(rest_outs.iter_mut())
                .map(|out| out.bytes_mut_unchecked());
            let mut few: [&mut [u8]; 4] = [&mut [], &mut [], &mut [], &mut []];
            let mut many = Vec::new();
            let targets: &mut [&mut [u8]] = if count <= few.len() {
                for (place, out) in few.iter_mut().zip(outs) {
                    *place = out;
                }
                &mut few[..count]
            } else {
                many.extend(outs);
                &mut many
            };
            program.program.run_into_each(&views, targets, &program.budget, program.executor.as_deref())
        }
    })
}
/// The whole of `input` as the input of `shape` it has to be `bytes` long for, once it is shown to
/// share no byte with `target`.
///
/// # Safety
///
/// [`BufferView::bytes_unchecked`]'s, for as long as the view is used.
#[inline(always)]
unsafe fn whole<'a>(input: &'a BufferView<'_>, target: &[u8], (shape, bytes): &(Shape, usize)) -> Result<View<'a>> {
    // SAFETY: the caller's.
    let held = unsafe { input.bytes_unchecked() };
    if overlaps(held, target) {
        return Err(Error::runtime("output buffer aliases an input"));
    }
    if held.len() != *bytes {
        return Err(Error::runtime("input byte size mismatch"));
    }
    Ok(View::lying(held, *shape, 0, [shape.dims().1 * 4, 4]))
}

fn describe_tensor(d: &mut ExtensionDescriptor) {
    let mut tensor = d.userdata::<ScriptTensor>(ScriptTensor::NAME);
    tensor
        .tag(TagPolicy::Preferred)
        .doc("Immutable f32 elements with a shape. Views share them; nothing can write them.");
    tensor
        .method("read", |t: &ScriptTensor| t.tensor.readback().map(NewBuffer))
        .signature("(self): buffer")
        .doc("A new buffer of the elements in row-major order, little-endian.");
    tensor
        .method(
            "view",
            |t: &ScriptTensor,
             rows: Exact<usize>,
             cols: Exact<usize>,
             offset: Exact<usize>,
             row_stride: Exact<usize>,
             col_stride: Exact<usize>| {
                let shape = Shape::Matrix(rows.0, cols.0);
                t.budget.admit(shape)?;
                let view = t.tensor.view(shape, offset.0, [row_stride.0, col_stride.0])?;
                Ok::<_, Error>(Owned(ScriptTensor { tensor: view, budget: t.budget.clone() }))
            },
        )
        .signature("(self, rows: number, cols: number, offset: number, rowStride: number, colStride: number): dream_compute_Tensor")
        .doc("A view of elements this tensor already holds, addressed in bytes from its first element, without copying. Addressing anything it does not hold raises.");
    tensor
        .method("prepareRight", |t: &ScriptTensor, call: &Call<'_>| {
            let prepared = collecting(call, &t.budget, || t.tensor.prepare_right(&t.budget))?;
            Ok::<_, Error>(Owned(ScriptTensor { tensor: prepared, budget: t.budget.clone() }))
        })
        .signature("(self): dream_compute_Tensor")
        .doc("The same elements, also packed ahead of time as the right operand of matrix products, charged until the last tensor sharing the packing is collected.");
    tensor
        .method("prepareLeft", |t: &ScriptTensor, call: &Call<'_>| {
            let prepared = collecting(call, &t.budget, || t.tensor.prepare_left(&t.budget))?;
            Ok::<_, Error>(Owned(ScriptTensor { tensor: prepared, budget: t.budget.clone() }))
        })
        .signature("(self): dream_compute_Tensor")
        .doc("The same elements, also packed ahead of time as the left operand of a matrix times a vector, charged the same way.");
}

fn describe_expression(d: &mut ExtensionDescriptor) {
    let mut expression = d.userdata::<ScriptExpression>(ScriptExpression::NAME);
    expression
        .tag(TagPolicy::Never)
        .doc("A typed computation over input slots. Holds structure and shapes, never data.");
    macro_rules! binary {
        ($name:literal, $method:ident, $doc:literal) => {
            expression
                .method($name, |a: &ScriptExpression, call: &Call<'_>, b: &ScriptExpression| {
                    a.derive(call, || a.expression.$method(&b.expression))
                })
                .signature("(self, other: dream_compute_Expression): dream_compute_Expression")
                .doc($doc);
        };
    }
    macro_rules! unary {
        ($name:literal, $method:ident, $doc:literal) => {
            expression
                .method($name, |a: &ScriptExpression, call: &Call<'_>| a.derive(call, || a.expression.$method()))
                .signature("(self): dream_compute_Expression")
                .doc($doc);
        };
    }
    binary!("add", add, "Elementwise sum, with dimension-one broadcasting.");
    binary!("mul", mul, "Elementwise product, with dimension-one broadcasting.");
    binary!("matmul", matmul, "The matrix product.");
    unary!("relu", relu, "Each element clamped below at +0.");
    describe_elementwise(&mut expression);
    unary!(
        "softmax",
        softmax,
        "Each row's softmax, computed in f64: exp(x - largest) over the sum of those, divided and rounded once to f32."
    );
    unary!("sumRows", sum_rows, "Each row's sum, added in column order from +0, as a one-column matrix.");
    for operation in Reduce::PLAIN {
        let doc = match operation {
            Reduce::Max => {
                "Each row's greatest element, as a one-column matrix: NaN if the row has one, and +0 of the two zeros."
            }
            Reduce::Min => {
                "Each row's least element, as a one-column matrix: NaN if the row has one, and -0 of the two zeros."
            }
            Reduce::Mean => {
                "Each row's sum, added in column order from +0, over its number of columns, as a one-column matrix."
            }
            Reduce::LogSumExp => {
                "Each row's log of the sum of e to each element, as a one-column matrix, without the overflow the sum itself would have."
            }
            Reduce::ArgMax => {
                "The column, counted from 0, of each row's first NaN, or with none of its first greatest element, as a one-column matrix."
            }
            Reduce::ArgMin => {
                "The column, counted from 0, of each row's first NaN, or with none of its first least element, as a one-column matrix."
            }
            Reduce::Top(_) => unreachable!("it takes a count"),
        };
        expression
            .method(operation.name(), move |a: &ScriptExpression, call: &Call<'_>| {
                a.derive(call, || a.expression.reduce(operation))
            })
            .signature("(self): dream_compute_Expression")
            .doc(doc);
    }
    expression
        .method("topRows", |a: &ScriptExpression, call: &Call<'_>, count: Exact<usize>| {
            a.derive(call, || a.expression.reduce(Reduce::Top(count.0)))
        })
        .signature("(self, count: number): dream_compute_Expression")
        .doc("This many of each row's elements from the greatest down, as a matrix that many columns wide: NaNs first, and equal elements in column order.");
    unary!("transpose", transpose, "Rows and columns exchanged.");
    describe_rows(&mut expression);
    describe_gradients(&mut expression);
    describe_training(&mut expression);
    expression
        .method("rmsNorm", |a: &ScriptExpression, call: &Call<'_>, epsilon: f64| {
            a.derive(call, || a.expression.normalize(epsilon, false))
        })
        .signature("(self, epsilon: number): dream_compute_Expression")
        .doc("Each row divided by its root mean square, with epsilon added under the root.");
    expression
        .method("layerNorm", |a: &ScriptExpression, call: &Call<'_>, epsilon: f64| {
            a.derive(call, || a.expression.normalize(epsilon, true))
        })
        .signature("(self, epsilon: number): dream_compute_Expression")
        .doc("Each row centered, then divided by its standard deviation, with epsilon added under the root.");
    expression
        .method("compile", |a: &ScriptExpression, call: &Call<'_>| a.compile(call, Numeric::Strict))
        .signature("(self): dream_compute_Program")
        .doc(
            "A reusable program with separately rounded f32 arithmetic in a defined order: the same bits on every CPU, NaN included.",
        );
    expression
        .method("compileFast", |a: &ScriptExpression, call: &Call<'_>| a.compile(call, Numeric::Fast))
        .signature("(self): dream_compute_Program")
        .doc("A reusable program that may fuse multiply-add where the CPU has it and reorder the additions of long dot products. Results can differ from compile's and between CPUs with and without FMA. For finite inputs whose partial sums cannot overflow, both stay within one absolute error bound of the exact result, which the documentation gives; past that they can disagree completely.");
}

/// The operations that move whole rows.
fn describe_rows(expression: &mut UserdataBuilder<'_, ScriptExpression>) {
    expression
        .method("gather", |a: &ScriptExpression, call: &Call<'_>, indices: &ScriptExpression| {
            a.derive(call, || a.expression.gather(&indices.expression))
        })
        .signature("(self, indices: dream_compute_Expression): dream_compute_Expression")
        .doc("The rows of this table that a column of row numbers, counted from 0, names, in its order. A number that names no row fails the run, having written nothing.");
    expression
        .method(
            "scatterAdd",
            |a: &ScriptExpression, call: &Call<'_>, indices: &ScriptExpression, rows: Exact<usize>| {
                a.derive(call, || a.expression.scatter_add(&indices.expression, rows.0))
            },
        )
        .signature("(self, indices: dream_compute_Expression, rows: number): dream_compute_Expression")
        .doc("A matrix of this many rows in which each row here is added to the row its number names, from +0 in this matrix's row order. A number that names no row fails the run, having written nothing.");
    expression
        .method("concatRows", |a: &ScriptExpression, call: &Call<'_>, below: &ScriptExpression| {
            a.derive(call, || a.expression.concat_rows(&below.expression))
        })
        .signature("(self, below: dream_compute_Expression): dream_compute_Expression")
        .doc("This matrix's rows and then another's, which has as many columns.");
    expression
        .method("sliceRows", |a: &ScriptExpression, call: &Call<'_>, first: Exact<usize>, count: Exact<usize>| {
            a.derive(call, || a.expression.slice_rows(first.0, count.0))
        })
        .signature("(self, first: number, count: number): dream_compute_Expression")
        .doc("This many of the matrix's rows from the row numbered first, counted from 0.");
    expression
        .method(
            "matmulEach",
            |a: &ScriptExpression, call: &Call<'_>, b: &ScriptExpression, count: Exact<usize>| {
                a.derive(call, || a.expression.matmul_each(&b.expression, count.0))
            },
        )
        .signature("(self, other: dream_compute_Expression, count: number): dream_compute_Expression")
        .doc("This many products in one stage: this matrix is that many left matrices one above another, other as many right matrices, and the result their products one above another.");
    expression
        .method("squaredDistances", |a: &ScriptExpression, call: &Call<'_>, b: &ScriptExpression| {
            a.derive(call, || a.expression.squared_distances(&b.expression))
        })
        .signature("(self, other: dream_compute_Expression): dream_compute_Expression")
        .doc("The squared distance from each row of this matrix to each row of other: a row for each row here, a column for each row there.");
}

/// An expression for each of the gradients of `of` for `wrt`, in order, each charged as `of` is.
fn push_gradients(
    of: &ScriptExpression,
    call: &Call<'_>,
    seed: Option<&ScriptExpression>,
    wrt: &[&ScriptExpression],
) -> Result<StackResults> {
    let asked: Inline<&Expr, 8> = wrt.iter().map(|wrt| &wrt.expression).collect();
    let seed = seed.map(|seed| &seed.expression);
    let gradients = retrying(call, || of.domain.denials(), || of.expression.gradients(&asked, seed))?;
    call.stack().check(gradients.len())?;
    push_each(of, call, gradients)
}

/// Gradients, as expressions.
fn describe_gradients(expression: &mut UserdataBuilder<'_, ScriptExpression>) {
    expression
        .method("gradient", |of: &ScriptExpression, call: &Call<'_>, wrt: VarArgs<&ScriptExpression>| {
            push_gradients(of, call, None, &wrt.values)
        })
        .signature("(self, ...: dream_compute_Expression): ...dream_compute_Expression")
        .doc("The derivative of this expression of one element with respect to each expression given, in order: an expression for each, in its shape. Compile them beside this one with compute.compile.");
    expression
        .method(
            "gradientFrom",
            |of: &ScriptExpression, call: &Call<'_>, seed: &ScriptExpression, wrt: VarArgs<&ScriptExpression>| {
                push_gradients(of, call, Some(seed), &wrt.values)
            },
        )
        .signature("(self, seed: dream_compute_Expression, ...: dream_compute_Expression): ...dream_compute_Expression")
        .doc("gradient for an expression of any shape, continued from seed: the derivative of some further value with respect to this expression, in its shape or repeating to it.");
}

/// Each of `made`, an expression charged as `of` is, pushed in order.
fn push_each(of: &ScriptExpression, call: &Call<'_>, made: impl IntoIterator<Item = Expr>) -> Result<StackResults> {
    for expression in made {
        let (budget, domain, executor) = (of.budget.clone(), of.domain.clone(), of.executor.clone());
        push_owned(call, ScriptExpression { expression, budget, domain, executor })?;
    }
    Ok(StackResults)
}

/// Losses and the steps of optimizers, as expressions.
fn describe_training(expression: &mut UserdataBuilder<'_, ScriptExpression>) {
    expression
        .method("softplus", |a: &ScriptExpression, call: &Call<'_>| a.derive(call, || a.expression.softplus()))
        .signature("(self): dream_compute_Expression")
        .doc("The log of one more than e to each element, written so that a large element does not overflow.");
    macro_rules! loss {
        ($name:literal, $build:ident, $doc:literal) => {
            expression
                .method($name, |a: &ScriptExpression, call: &Call<'_>, b: &ScriptExpression| {
                    a.derive(call, || a.expression.$build(&b.expression))
                })
                .signature("(self, targets: dream_compute_Expression): dream_compute_Expression")
                .doc($doc);
        };
    }
    loss!(
        "crossEntropy",
        cross_entropy,
        "The mean over rows, as one element, of each row's cross-entropy against the same row of targets: the sum of each target times what its score is short of the log of the sum of e to the row's scores."
    );
    loss!(
        "logisticLoss",
        logistic_loss,
        "The mean over every element, as one element, of the logistic loss of each score against its label from 0 to 1: the score's softplus less the score times the label."
    );
    loss!(
        "meanSquaredError",
        mean_squared_error,
        "The mean over every element, as one element, of the squared difference from the same element of targets."
    );
    expression
        .method(
            "sgd",
            |weight: &ScriptExpression, call: &Call<'_>, gradient: &ScriptExpression, rate: &ScriptExpression| {
                weight.derive(call, || weight.expression.sgd(&gradient.expression, &rate.expression))
            },
        )
        .signature(
            "(self, gradient: dream_compute_Expression, rate: dream_compute_Expression): dream_compute_Expression",
        )
        .doc("This weight after a step of gradient descent: less rate, an expression of one element, times gradient.");
    expression
        .method(
            "momentum",
            |weight: &ScriptExpression,
             call: &Call<'_>,
             gradient: &ScriptExpression,
             velocity: &ScriptExpression,
             rate: &ScriptExpression,
             momentum: f32| {
                let step = || weight.expression.momentum(&gradient.expression, &velocity.expression, &rate.expression, momentum);
                let (next, speed) = retrying(call, || weight.domain.denials(), step)?;
                call.stack().check(2)?;
                push_each(weight, call, [next, speed])
            },
        )
        .signature("(self, gradient: dream_compute_Expression, velocity: dream_compute_Expression, rate: dream_compute_Expression, momentum: number): (dream_compute_Expression, dream_compute_Expression)")
        .doc("This weight and its velocity after a step of gradient descent with momentum: the velocity is momentum times what it was and the gradient, and the weight is less rate times that.");
    expression
        .method(
            "adamw",
            |weight: &ScriptExpression,
             call: &Call<'_>,
             gradient: &ScriptExpression,
             first: &ScriptExpression,
             second: &ScriptExpression,
             step: &ScriptExpression,
             rate: &ScriptExpression,
             settings: VarArgs<Option<f32>>| {
                // A function is bound with eight parameters at most, so the four settings come as the
                // rest: the decay, the two parts kept and the epsilon, each the usual one where it is nil.
                let usual = AdamW::default();
                let [decay, beta1, beta2, epsilon] = match *settings.values {
                    [] => [None; 4],
                    [decay] => [decay, None, None, None],
                    [decay, beta1] => [decay, beta1, None, None],
                    [decay, beta1, beta2] => [decay, beta1, beta2, None],
                    [decay, beta1, beta2, epsilon] => [decay, beta1, beta2, epsilon],
                    _ => return Err(Error::runtime("adamw takes a decay, two parts kept and an epsilon at most")),
                };
                let set = AdamW {
                    decay: decay.unwrap_or(usual.decay),
                    beta1: beta1.unwrap_or(usual.beta1),
                    beta2: beta2.unwrap_or(usual.beta2),
                    epsilon: epsilon.unwrap_or(usual.epsilon),
                };
                let stepped = || {
                    weight.expression.adamw(
                        &gradient.expression,
                        &first.expression,
                        &second.expression,
                        &step.expression,
                        &rate.expression,
                        &set,
                    )
                };
                let made = retrying(call, || weight.domain.denials(), stepped)?;
                call.stack().check(3)?;
                push_each(weight, call, made)
            },
        )
        .signature("(self, gradient: dream_compute_Expression, first: dream_compute_Expression, second: dream_compute_Expression, step: dream_compute_Expression, rate: dream_compute_Expression, decay: number?, beta1: number?, beta2: number?, epsilon: number?): (dream_compute_Expression, dream_compute_Expression, dream_compute_Expression)")
        .doc("This weight and the running means of its gradient and of the gradient's square after a step of AdamW. step is the number of this step, counted from one, and rate the learning rate, each an expression of one element. decay is 0.01, beta1 0.9, beta2 0.999 and epsilon 1e-8 unless given.");
}

/// The elementwise operations beyond `add`, `mul` and `relu`.
fn describe_elementwise(expression: &mut UserdataBuilder<'_, ScriptExpression>) {
    macro_rules! pair {
        ($operation:expr, $doc:literal) => {
            expression
                .method($operation.name(), |a: &ScriptExpression, call: &Call<'_>, b: &ScriptExpression| {
                    a.derive(call, || a.expression.pair($operation, &b.expression))
                })
                .signature("(self, other: dream_compute_Expression): dream_compute_Expression")
                .doc($doc);
        };
    }
    macro_rules! map {
        ($operation:expr, $doc:literal) => {
            expression
                .method($operation.name(), |a: &ScriptExpression, call: &Call<'_>| {
                    a.derive(call, || a.expression.map($operation))
                })
                .signature("(self): dream_compute_Expression")
                .doc($doc);
        };
    }
    pair!(Pair::Sub, "Elementwise difference, with dimension-one broadcasting.");
    pair!(
        Pair::Div,
        "Elementwise quotient, with dimension-one broadcasting. A division by zero gives an infinity, and zero by zero NaN."
    );
    pair!(
        Pair::Min,
        "The lesser of each two elements, with dimension-one broadcasting: NaN if either is, and -0 of the two zeros."
    );
    pair!(
        Pair::Max,
        "The greater of each two elements, with dimension-one broadcasting: NaN if either is, and +0 of the two zeros."
    );
    map!(Map::Abs, "Each element's magnitude.");
    map!(Map::Sqrt, "Each element's square root, rounded once: NaN below zero.");
    map!(
        Map::Rsqrt,
        "One over each element's square root, the root and the quotient each rounded: an infinity at zero, NaN below it."
    );
    map!(Map::Exp, "e to each element, within 0.500001 of an f32 ulp and the same bits on every CPU.");
    map!(
        Map::Log,
        "Each element's natural logarithm, within 0.500001 of an f32 ulp and the same bits on every CPU: -inf at zero, NaN below it."
    );
    map!(Map::Sigmoid, "1 / (1 + e^-x) of each element, within 0.500001 of an f32 ulp and the same bits on every CPU.");
    map!(Map::Tanh, "Each element's hyperbolic tangent, within 0.500001 of an f32 ulp and the same bits on every CPU.");
    map!(Map::Silu, "x * sigmoid(x) of each element, within 0.500001 of an f32 ulp and the same bits on every CPU.");
    map!(
        Map::Gelu,
        "The tanh approximation of GELU, 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), of each element, within 0.500001 of an f32 ulp of that and the same bits on every CPU."
    );
    expression
        .method("scale", |a: &ScriptExpression, call: &Call<'_>, factor: f32| {
            a.derive(call, || a.expression.scale(factor))
        })
        .signature("(self, factor: number): dream_compute_Expression")
        .doc("Each element times a constant.");
    expression
        .method("clamp", |a: &ScriptExpression, call: &Call<'_>, least: f32, most: f32| {
            a.derive(call, || a.expression.clamp(least, most))
        })
        .signature("(self, least: number, most: number): dream_compute_Expression")
        .doc("Each element held between two constants: min(max(x, least), most), so the upper one where they cross, and NaN for a NaN element or bound.");
    expression
        .method(
            "where",
            |a: &ScriptExpression, call: &Call<'_>, condition: &ScriptExpression, other: &ScriptExpression| {
                a.derive(call, || a.expression.keep(&condition.expression, &other.expression))
            },
        )
        .signature("(self, condition: dream_compute_Expression, other: dream_compute_Expression): dream_compute_Expression")
        .doc("This where the condition is greater than zero and the other value elsewhere, which is where the condition is zero, negative or NaN. The three broadcast together.");
}

fn describe_program(d: &mut ExtensionDescriptor) {
    let mut program = d.userdata::<ScriptProgram>(ScriptProgram::NAME);
    program
        .tag(TagPolicy::Preferred)
        .doc("A validated computation, compiled once and run on any inputs of its slots' shapes.");
    program
        .method("run", |p: &ScriptProgram, call: &Call<'_>, tensors: VarArgs<&ScriptTensor>| {
            let tensors: Inline<&Tensor, 8> = tensors.values.iter().map(|t| &t.tensor).collect();
            if p.program.outputs().len() == 1 {
                let result = collecting(call, &p.budget, || match &p.executor {
                    Some(executor) => p.program.run_parallel(&tensors, &p.budget, executor.as_ref()),
                    None => p.program.run(&tensors, &p.budget),
                })?;
                push_owned(call, ScriptTensor { tensor: result, budget: p.budget.clone() })?;
                return Ok::<_, Error>(StackResults);
            }
            let results =
                collecting(call, &p.budget, || p.program.run_each(&tensors, &p.budget, p.executor.as_deref()))?;
            call.stack().check(results.len())?;
            for tensor in results {
                push_owned(call, ScriptTensor { tensor, budget: p.budget.clone() })?;
            }
            Ok(StackResults)
        })
        .signature("(self, ...: dream_compute_Tensor): ...dream_compute_Tensor")
        .doc("Runs on tensors, one per slot in order, giving a new tensor for each output, charged until collected.");
    program
        .method(
            "runInto",
            |p: &ScriptProgram,
             call: &Call<'_>,
             mut out: BufferView<'_>,
             first: Option<BufferView<'_>>,
             second: Option<BufferView<'_>>,
             third: Option<BufferView<'_>>,
             rest: VarArgs<BufferView<'_>>| {
                if !p.single {
                    return run_buffers_listed(p, call, out, [first, second, third], rest.values);
                }
                let given = [first.as_ref(), second.as_ref(), third.as_ref()];
                collecting(call, &p.budget, || {
                    // What a program keeps runs on this thread, so one with work for workers goes to them.
                    let alone = rest.values.is_empty() && p.executor.is_none();
                    let ran = if alone { run_buffers_at_once(p, &mut out, given) } else { None };
                    ran.unwrap_or_else(|| run_buffers_into(p, &mut out, given, &rest.values))
                })
            },
        )
        .signature("(self, out: buffer, ...: buffer)")
        .doc("Runs on buffers of little-endian f32, writing to out. A program of several outputs takes a buffer for each, in order, before its inputs. Then one buffer per slot in order. Nothing is retained. Raises if an output overlaps an input or another output. A call that raises leaves every output as it was.");
    program
        .method(
            "runTensorsInto",
            |p: &ScriptProgram, call: &Call<'_>, mut out: BufferView<'_>, tensors: VarArgs<&ScriptTensor>| {
                let views: Inline<View<'_>, 8> = tensors.values.iter().map(|t| t.tensor.borrow()).collect();
                collecting(call, &p.budget, || {
                    // SAFETY: the exclusive slice is only made once every tensor's bytes are shown
                    // disjoint from it. `Storage` is the host's and can hold any bytes, so that isn't
                    // assumed. No Lua runs while it is alive.
                    let target = unsafe {
                        let target = out.bytes_unchecked();
                        if views.iter().any(|view| overlaps(view.bytes, target)) {
                            return Err(Error::runtime("output buffer aliases an input"));
                        }
                        out.bytes_mut_unchecked()
                    };
                    p.run_into(&views, target)
                })
            },
        )
        .signature("(self, out: buffer, ...: dream_compute_Tensor)")
        .doc("Runs a program of one output on tensors, writing to out. A call that raises leaves out as it was.");
}

/// `matrix:matvecInto(out, input, inputScale)`.
fn matvec_into(
    matrix: &ScriptIntegerMatrix,
    mut out: BufferView<'_>,
    input: BufferView<'_>,
    input_scale: f64,
) -> Result<()> {
    // SAFETY: no Lua runs and nothing else writes either buffer while these slices live: the kernel is
    // arithmetic that calls nothing, and each view's slot keeps its buffer where it is. The output's
    // bytes are read here only for where they lie.
    let (input, target) = unsafe { (input.bytes_unchecked(), out.bytes_unchecked()) };
    if overlaps(input, target) {
        return Err(Error::runtime("an integer product's output is not its input"));
    }
    // SAFETY: as above, and the output was just shown to share no byte with the input. The matrix holds
    // a copy of its weights, which no buffer is.
    let floats = floats_mut(unsafe { out.bytes_mut_unchecked() })?;
    matrix.matrix.matvec(signed(input), input_scale, floats)?;
    // The kernels write this machine's f32, and a buffer holds little-endian ones.
    for value in floats {
        *value = f32::from_bits(value.to_bits().to_le());
    }
    Ok(())
}

fn describe_integer(d: &mut ExtensionDescriptor) {
    let mut matrix = d.userdata::<ScriptIntegerMatrix>(ScriptIntegerMatrix::NAME);
    matrix
        .tag(TagPolicy::Preferred)
        .doc("A copy of a matrix of signed bytes or four-bit weights with its scales, laid out and checked once for products with many vectors. Nothing can write it.");
    matrix
        .method("matvecInto", matvec_into)
        .signature("(self, out: buffer, input: buffer, inputScale: number)")
        .doc("This matrix times a vector of signed bytes, into a buffer of f32: the bits matvecInt8 or matvecInt4 gives for the same weights, sooner. Raises, having written nothing, unless the sizes agree, inputScale is positive and finite and so is its product with every scale.");
}

/// `compute.prepareInt8` and `compute.prepareInt4`, whose matrices charge `budget`.
fn install_prepared(module: &mut ModuleInstaller<'_>, budget: &Arc<Budget>) -> Result<()> {
    let int8_budget = budget.clone();
    module.function(
        "prepareInt8",
        move |call: &Call<'_>, weights: BufferView<'_>, cols: Exact<usize>, scales: BufferView<'_>| {
            let matrix = collecting(call, &int8_budget, || {
                // SAFETY: no Lua runs and nothing writes either buffer while these slices live.
                let (weights, scales) = unsafe { (weights.bytes_unchecked(), scales.bytes_unchecked()) };
                quantized::Matrix::int8(signed(weights), cols.0, &doubles(scales)?, &int8_budget)
            })?;
            Ok::<_, Error>(Owned(ScriptIntegerMatrix { matrix }))
        },
    )?;
    let int4_budget = budget.clone();
    module.function(
        "prepareInt4",
        move |call: &Call<'_>,
              weights: BufferView<'_>,
              cols: Exact<usize>,
              scales: BufferView<'_>,
              group_rows: Exact<u64>| {
            // More rows than this machine addresses are more than any matrix has: one group.
            let rows = usize::try_from(group_rows.0).unwrap_or(usize::MAX);
            let matrix = collecting(call, &int4_budget, || {
                // SAFETY: as above.
                let (weights, scales) = unsafe { (weights.bytes_unchecked(), scales.bytes_unchecked()) };
                let groups = quantized::Groups { rows, scales: &doubles(scales)? };
                quantized::Matrix::int4(weights, cols.0, groups, &int4_budget)
            })?;
            Ok::<_, Error>(Owned(ScriptIntegerMatrix { matrix }))
        },
    )?;
    Ok(())
}

/// The integer kernels over buffers: exact dot products, and products of a matrix and a vector.
fn install_integer(module: &mut ModuleInstaller<'_>) -> Result<()> {
    #[allow(clippy::cast_precision_loss)] // A sum of at most 2^30 products of at most 2^14 each.
    module.function("dotInt8", |left: BufferView<'_>, right: BufferView<'_>| {
        if left.len() != right.len() {
            return Err(Error::runtime("dotInt8 takes two buffers of one length"));
        }
        // SAFETY: no Lua runs and nothing writes either buffer while these slices live.
        let (left, right) = unsafe { (left.bytes_unchecked(), right.bytes_unchecked()) };
        Ok(quantized::dot(signed(left), signed(right)) as f64)
    })?;
    #[allow(clippy::cast_precision_loss)] // As above.
    module.function("dotInt4", |packed: BufferView<'_>, input: BufferView<'_>| {
        if packed.len() != input.len().div_ceil(2) {
            return Err(Error::runtime("dotInt4 takes a byte of weights for every two of input"));
        }
        // SAFETY: no Lua runs and nothing writes either buffer while these slices live.
        let (packed, input) = unsafe { (packed.bytes_unchecked(), input.bytes_unchecked()) };
        Ok(quantized::dot_i4(packed, signed(input)) as f64)
    })?;
    module.function(
        "matvecInt8",
        |mut out: BufferView<'_>,
         weights: BufferView<'_>,
         input: BufferView<'_>,
         scales: BufferView<'_>,
         input_scale: f64| {
            integer_product(&mut out, &weights, &input, &scales, |out, weights, input, scales| {
                quantized::matvec(signed(weights), input, scales, input_scale, out)
            })
        },
    )?;
    module.function(
        "matvecInt4",
        |mut out: BufferView<'_>,
         weights: BufferView<'_>,
         input: BufferView<'_>,
         scales: BufferView<'_>,
         group_rows: Exact<u64>,
         input_scale: f64| {
            // More rows than this machine addresses are more than any output has: one group.
            let rows = usize::try_from(group_rows.0).unwrap_or(usize::MAX);
            integer_product(&mut out, &weights, &input, &scales, |out, weights, input, scales| {
                quantized::matvec_i4(weights, input, quantized::Groups { rows, scales }, input_scale, out)
            })
        },
    )?;
    Ok(())
}

impl Extension for ComputeExtension {
    fn id(&self) -> &'static str {
        EXTENSION_ID
    }

    fn describe(&self, d: &mut ExtensionDescriptor) -> Result<()> {
        describe_tensor(d);
        describe_expression(d);
        describe_program(d);
        describe_integer(d);
        let module = d.module(MODULE);
        module.doc("Typed f32 computations compiled once and run on native kernels, with no runtime code generation.");
        module
            .installed("slot")
            .signature("(slot: number, rows: number, cols: number) -> dream_compute_Expression")
            .doc("Input number slot, counted from 0, with this shape.")
            .installed("constant")
            .signature("(value: number) -> dream_compute_Expression")
            .doc("A constant that broadcasts to any shape.")
            .installed("compile")
            .signature("(...dream_compute_Expression) -> dream_compute_Program")
            .doc("One program giving each expression's value, in order, with what they share computed once. Strict, as an expression's own compile is.")
            .installed("compileFast")
            .signature("(...dream_compute_Expression) -> dream_compute_Program")
            .doc("compile, with fused multiply-adds where the host has them.")
            .installed("f32")
            .signature("(bytes: buffer, rows: number, cols: number) -> dream_compute_Tensor")
            .doc("A tensor holding a copy of a buffer's little-endian f32 elements in row-major order, charged until collected.")
            .installed("rfft")
            .signature("(out: buffer, samples: buffer, n: number?) -> ()")
            .doc("The forward transform of each row of n samples (all of them if n is left out), n a power of two from 2 to 2^20, as n/2 + 1 complex bins a row, real and imaginary parts interleaved as f32. Unnormalized, with e^(-2πi·k·t/n), and the same bits on every machine. Raises, having written nothing, unless the sizes agree.")
            .installed("magnitudes")
            .signature("(out: buffer, spectrum: buffer) -> ()")
            .doc("The magnitude of each complex bin of a spectrum, real and imaginary parts interleaved, as f32: sqrt(re² + im²) worked in f64 and rounded once.")
            .installed("save")
            .signature("(tensors: { [string]: dream_compute_Tensor }) -> (buffer, string)")
            .doc("A checkpoint of the tensors under their names, as a new buffer, and its SHA-256 as 64 hexadecimal digits. The same names, shapes and elements are the same bytes and the same hash, in whatever order the table gives them.")
            .installed("load")
            .signature("(bytes: buffer) -> ({ [string]: dream_compute_Tensor }, string)")
            .doc("The tensors of a checkpoint by name, each a copy charged until collected, and the checkpoint's hash. Raises, having made nothing, unless every byte is what its hash says and the layout holds.")
            .installed("dotInt8")
            .signature("(left: buffer, right: buffer) -> number")
            .doc("The exact sum of the products of two buffers of signed bytes of one length.")
            .installed("dotInt4")
            .signature("(packed: buffer, input: buffer) -> number")
            .doc("The exact sum of the products of signed four-bit weights, two to a byte with the low half first, and a buffer of signed bytes. A byte of weights for every two of input.")
            .installed("matvecInt8")
            .signature("(out: buffer, weights: buffer, input: buffer, scales: buffer, inputScale: number) -> ()")
            .doc("A matrix of signed bytes, a row after a row, times a vector of signed bytes, into a buffer of f32. Each row's exact sum is multiplied by that row's scale, from a buffer of f64, times inputScale, and rounded once. Raises, having written nothing, unless the sizes agree and every scale is positive and finite.")
            .installed("matvecInt4")
            .signature("(out: buffer, weights: buffer, input: buffer, scales: buffer, groupRows: number, inputScale: number) -> ()")
            .doc("As matvecInt8 for weights of four bits, two to a byte with the low half first and each row beginning a byte, with one scale for every groupRows rows, the last group as short as the rows leave it.")
            .installed("prepareInt8")
            .signature("(weights: buffer, cols: number, scales: buffer) -> dream_compute_IntegerMatrix")
            .doc("A copy of rows of cols signed bytes, with a scale for each row from a buffer of f64, ready for products with many vectors, charged until collected. At most 65,536 columns. Raises unless the sizes agree and every scale is positive and finite.")
            .installed("prepareInt4")
            .signature("(weights: buffer, cols: number, scales: buffer, groupRows: number) -> dream_compute_IntegerMatrix")
            .doc("As prepareInt8 for weights of four bits, laid out and grouped as matvecInt4 takes them.")
            .installed("uniform")
            .signature("(out: buffer, seed: number, counter: number, least: number?, most: number?) -> number")
            .doc("Fills a buffer of little-endian f32 with values spread evenly from least, 0 unless given, up to most, 1 unless given, and gives the counter the next fill may begin at. The values are a function of the seed and the counter alone, the same on every machine: Philox4x32-10, a block of four elements to each counter.")
            .installed("normal")
            .signature("(out: buffer, seed: number, counter: number, mean: number?, deviation: number?) -> number")
            .doc("Fills a buffer of little-endian f32 with values from the normal distribution of this mean, 0 unless given, and standard deviation, 1 unless given, and gives the counter the next fill may begin at. A function of the seed and the counter alone, the same on every machine, and unrelated to the uniform fill of the same two.")
            .installed("used")
            .signature("() -> number")
            .doc("Native bytes live in this domain right now.")
            .installed("limit")
            .signature("() -> number")
            .doc("The native bytes this domain may hold.");
        Ok(())
    }

    fn install(&self, context: &mut InstallContext<'_>) -> Result<()> {
        let executor = self.executor.clone();
        let (budget, domain) = match &self.resources {
            Resources::PerRuntime(limits) => (
                Budget::with_elements(limits.memory_bytes, limits.graph.elements),
                Domain::with_limits(limits.graph_nodes, limits.programs, limits.graph),
            ),
            Resources::Shared(budget, domain) => (budget.clone(), domain.clone()),
        };
        let module = context.module(MODULE)?;
        let (slot_budget, slot_domain, slot_executor) = (budget.clone(), domain.clone(), executor.clone());
        module.function(
            "slot",
            move |call: &Call<'_>, slot: Exact<usize>, rows: Exact<usize>, cols: Exact<usize>| {
                ScriptExpression::new(call, &slot_budget, &slot_domain, slot_executor.as_ref(), || {
                    Expr::slot(slot.0, Shape::Matrix(rows.0, cols.0), slot_domain.clone())
                })
            },
        )?;
        let constant_budget = budget.clone();
        module.function("constant", move |call: &Call<'_>, value: f32| {
            ScriptExpression::new(call, &constant_budget, &domain, executor.as_ref(), || {
                Expr::constant(value, domain.clone())
            })
        })?;
        for (name, numeric) in [("compile", Numeric::Strict), ("compileFast", Numeric::Fast)] {
            module.function(name, move |call: &Call<'_>, outputs: VarArgs<&ScriptExpression>| {
                ScriptExpression::compile_each(call, &outputs.values, numeric)
            })?;
        }
        let import_budget = budget.clone();
        module.function(
            "f32",
            move |call: &Call<'_>, bytes: BufferView<'_>, rows: Exact<usize>, cols: Exact<usize>| {
                let shape = Shape::Matrix(rows.0, cols.0);
                let tensor = collecting(call, &import_budget, || Tensor::import_view(&bytes, shape, &import_budget))?;
                Ok::<_, Error>(Owned(ScriptTensor { tensor, budget: import_budget.clone() }))
            },
        )?;
        install_integer(module)?;
        install_prepared(module, &budget)?;
        install_spectral(module)?;
        module.function("save", save_tensors)?;
        let load_budget = budget.clone();
        module
            .function("load", move |call: &Call<'_>, bytes: BufferView<'_>| load_tensors(call, &load_budget, &bytes))?;
        module.function(
            "uniform",
            |mut out: BufferView<'_>, seed: Exact<u64>, counter: Exact<u64>, least: Option<f32>, most: Option<f32>| {
                let (least, most) = (least.unwrap_or(0.0), most.unwrap_or(1.0));
                filled(&mut out, counter.0, |bytes| random::uniform(bytes, seed.0, counter.0, least, most))
            },
        )?;
        module.function(
            "normal",
            |mut out: BufferView<'_>,
             seed: Exact<u64>,
             counter: Exact<u64>,
             mean: Option<f32>,
             deviation: Option<f32>| {
                let (mean, deviation) = (mean.unwrap_or(0.0), deviation.unwrap_or(1.0));
                filled(&mut out, counter.0, |bytes| random::normal(bytes, seed.0, counter.0, mean, deviation))
            },
        )?;
        let used_budget = budget.clone();
        #[allow(clippy::cast_precision_loss)] // A byte count far below 2^53.
        module.function("used", move || used_budget.used() as f64)?;
        #[allow(clippy::cast_precision_loss)] // As above.
        module.function("limit", move || budget.limit() as f64)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{doubles, floats, floats_mut, overlaps, signed};
    use std::borrow::Cow;

    /// What the integer kernels are handed from a script's buffers: signed bytes as they lie, scales
    /// where they lie when they are aligned and as the same values when they are not, and an output
    /// only of whole elements that are aligned.
    #[test]
    fn buffers_reach_the_integer_kernels_as_what_they_hold() {
        assert_eq!(signed(&[0, 1, 127, 128, 255]), [0, 1, 127, -128, -1]);
        let values = [0.5f64, -3.25, f64::MIN_POSITIVE, 1.0e300];
        // Eight-aligned storage with a byte to spare before and after what is read.
        let mut storage = [0u64; 6];
        // SAFETY: any bytes are values of u8, and the length is the array's.
        let bytes = unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), 48) };
        for start in [0usize, 1, 4, 8] {
            for (nth, value) in values.iter().enumerate() {
                bytes[start + nth * 8..][..8].copy_from_slice(&value.to_le_bytes());
            }
            let read = doubles(&bytes[start..start + 32]).unwrap();
            assert_eq!(*read, values, "from {start}");
            let borrowed = matches!(read, Cow::Borrowed(_));
            assert_eq!(borrowed, cfg!(target_endian = "little") && start.is_multiple_of(8), "from {start}");
        }
        assert!(doubles(&bytes[..0]).unwrap().is_empty());
        // A spectrum's samples, from every start: borrowed where aligned, the same values copied where not.
        let samples = [0.5f32, -3.25, f32::MIN_POSITIVE, 1.0e30];
        for start in [0usize, 1, 2, 3, 4] {
            for (nth, value) in samples.iter().enumerate() {
                bytes[start + nth * 4..][..4].copy_from_slice(&value.to_le_bytes());
            }
            let read = floats(&bytes[start..start + 16], "samples").unwrap();
            assert_eq!(*read, samples, "from {start}");
            let borrowed = matches!(read, Cow::Borrowed(_));
            assert_eq!(borrowed, cfg!(target_endian = "little") && start.is_multiple_of(4), "from {start}");
        }
        assert!(floats(&bytes[..7], "samples").unwrap_err().to_string().contains("samples is a buffer of whole f32"));
        for odd in [1, 7, 9, 31] {
            let message = doubles(&bytes[..odd]).unwrap_err().to_string();
            assert!(message.contains("whole f64"), "{message}");
        }
        for (start, len, want) in [
            (0usize, 8usize, None),
            (4, 12, None),
            (8, 0, None),
            (0, 7, Some("whole f32")),
            (0, 2, Some("whole f32")),
            (1, 8, Some("not aligned")),
            (2, 4, Some("not aligned")),
            (3, 12, Some("not aligned")),
        ] {
            let got = floats_mut(&mut bytes[start..start + len]).map(|floats| floats.len());
            match want {
                None => assert_eq!(got.unwrap(), len / 4, "from {start}"),
                Some(part) => assert!(got.unwrap_err().to_string().contains(part), "from {start} for {len}"),
            }
        }
        // What is written through the elements is the buffer's bytes.
        floats_mut(&mut bytes[8..16]).unwrap().copy_from_slice(&[1.5, -2.0]);
        assert_eq!(bytes[8..16], [1.5f32.to_ne_bytes(), (-2.0f32).to_ne_bytes()].concat());
    }

    /// Sub-ranges with different starts still count: start-address equality would miss these.
    #[test]
    fn overlap_is_a_range_check() {
        let bytes = [0u8; 16];
        assert!(overlaps(&bytes[0..12], &bytes[4..8]), "contained, different start");
        assert!(overlaps(&bytes[0..8], &bytes[4..12]), "partial");
        assert!(overlaps(&bytes[4..12], &bytes[0..8]), "partial, other order");
        assert!(overlaps(&bytes, &bytes), "identical");
        assert!(!overlaps(&bytes[0..8], &bytes[8..16]), "adjacent");
        assert!(!overlaps(&bytes[8..16], &bytes[0..8]), "adjacent, other order");
        assert!(!overlaps(&bytes[4..4], &bytes), "empty");
        assert!(!overlaps(&bytes, &bytes[4..4]), "empty, other side");
    }
}
