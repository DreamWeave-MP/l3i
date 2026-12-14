//! The execution kernels: fixed loops compiled ahead of time for every short sequence of steps,
//! once for the baseline target and once for each SIMD instantiation. Nothing here is generated
//! at run time, and nothing dispatches per element: dynamic dispatch happens once per tile per
//! [`CHUNK`]. A tile holds its running value in a SIMD register across its steps, so a chain costs
//! one store per tile rather than one per operation.
//!
//! Operands are `[u8; 4]` little-endian elements, so input and output may sit at any byte
//! offset, the same safe code serves registers, Luau buffers and host storage, and LLVM still
//! vectorizes through the byte conversions (`vmovups`, `vaddps`). There is no `unsafe` beyond
//! calling a SIMD instantiation after detecting it.
//!
//! Floating point: strict tiles use only plain Rust `+`, `*` and `<=`. Rust grants LLVM no
//! contraction or reassociation, so each add and multiply rounds to f32 separately on every
//! instantiation, and matmul keeps its additions in increasing `k` for every output element. Only
//! a program compiled with [`crate::compute::Numeric::Fast`] uses `mul_add`, and only where asked.
//! `content/docs/compute-numerics.md` is the specification. Its one arithmetic NaN is the exception to
//! "the same operations give the same bits": a kernel may leave any NaN, and `settle` replaces it
//! where a stage's bits can be seen.
// `inline(always)` is the mechanism: it is how a body gets compiled under each instantiation's
// target features. The matmul names (a, b, m, k, n, p) are the mathematics'.
#![allow(clippy::inline_always, clippy::many_single_char_names, clippy::items_after_statements)]
use crate::compute::lanes::{self, Lanes, One};
use crate::compute::program::{Dst, Elementwise, MOST_DEGREE, Op, Operand, TILE_SOURCES, TILE_STEPS, Tile, TileStep};
use crate::compute::{Map, Pair, Shape, View, math};

/// Elements per dispatch. `benches/compute-results` holds the sweep behind this value.
pub const CHUNK: usize = 1024;
/// Inner-dimension rows per matmul pass, ascending so each element's addition order is intact. One
/// column block of a pass (`K_BLOCK * NR * 4` bytes) is half of a 32 KiB first-level cache, and a
/// longer pass reads and writes the output fewer times.
const K_BLOCK: usize = 256;

/// Which instantiation of the kernels executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Baseline,
    Avx2,
    /// Hardware fused multiply-add: AVX2 and FMA on `x86_64`, the baseline itself on `aarch64`. Executes
    /// a `Numeric::Fast` program's fused tiles; strict programs run as the best strict instantiation.
    Fma,
}
impl Isa {
    /// The best instantiation a strict program can use here.
    #[must_use]
    pub fn detect() -> Self {
        if Self::Avx2.available() { Self::Avx2 } else { Self::Baseline }
    }
    /// The best instantiation a `Numeric::Fast` program can use here.
    #[must_use]
    pub fn detect_fast() -> Self {
        if Self::Fma.available() { Self::Fma } else { Self::detect() }
    }
    /// Whether this host can execute this instantiation.
    #[must_use]
    pub fn available(self) -> bool {
        match self {
            Self::Baseline => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => std::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            Self::Fma => std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
            #[cfg(target_arch = "aarch64")]
            Self::Fma => true,
            #[cfg(not(target_arch = "x86_64"))]
            _ => false,
        }
    }
}

pub(crate) type Element = [u8; 4];

#[inline(always)]
fn read(element: Element) -> f32 {
    f32::from_le_bytes(element)
}
#[inline(always)]
pub(super) fn relu(value: f32) -> f32 {
    if value <= 0.0 { 0.0 } else { value }
}

/// The one NaN arithmetic gives: quiet, positive, no payload. `inf - inf` is the negative one on x86-64,
/// and which operand's payload survives an addition depends on the order LLVM gave them.
pub(crate) const ARITHMETIC_NAN: f32 = f32::from_bits(0x7fc0_0000);
/// `value`, with any NaN made the one NaN.
#[inline(always)]
pub(crate) fn settled(value: f32) -> f32 {
    if value.is_nan() { ARITHMETIC_NAN } else { value }
}
/// Makes every NaN in `out` the one NaN. Whether a value is NaN never depends on another NaN's payload,
/// so a stage that computes needs this once, over its result, and only if something can read the bits:
/// the caller, or a later stage that moves elements. Almost no result holds one, so this looks for any
/// first and writes nothing without.
#[inline(always)]
pub(crate) fn settle(out: &mut [Element]) {
    if any_nan(out) {
        settle_each(out);
    }
}
/// [`settle`] for values lying as `f32`s.
pub(crate) fn settle_floats(out: &mut [f32]) {
    // An `Element` is little-endian wherever it is.
    if cfg!(target_endian = "big") {
        for value in out {
            *value = settled(*value);
        }
        return;
    }
    // SAFETY: an `Element` is four bytes of any value with an alignment of one, so every `f32` is one
    // and every four bytes written back are an `f32`. The slice covers the same memory, and `out` stays
    // mutably borrowed for as long as it lives.
    settle(unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<Element>(), out.len()) });
}
#[cold]
#[inline(never)]
pub(crate) fn settle_each(out: &mut [Element]) {
    for slot in out {
        *slot = settled(read(*slot)).to_le_bytes();
    }
}
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn any_nan(out: &[Element]) -> bool {
    use std::arch::x86_64::{
        __m128, _mm_cmpunord_ps, _mm_cmpunord_ss, _mm_load_ss, _mm_loadu_ps, _mm_movemask_ps, _mm_or_ps, _mm_setzero_ps,
    };
    if out.len() >= WIDE_SCAN && Isa::Avx2.available() {
        // SAFETY: the host has AVX2.
        return unsafe { any_nan_avx2(out) };
    }
    let (pairs, rest) = out.as_chunks::<8>();
    // SAFETY: SSE2 is part of x86-64. Each load is of four elements of `half`, which has four, or of one
    // element of `rest`, and none needs alignment.
    unsafe {
        let load = |half: &[Element]| -> __m128 {
            debug_assert!(half.len() >= 4);
            _mm_loadu_ps(half.as_ptr().cast())
        };
        let mut found = _mm_setzero_ps();
        for pair in pairs {
            // A comparison is unordered if either side is NaN, so one looks at two vectors.
            found = _mm_or_ps(found, _mm_cmpunord_ps(load(&pair[..4]), load(&pair[4..])));
        }
        // One element at a time, as a loop's tail wrote them: a load over several stores still in flight
        // waits for them all.
        let one = |element: &Element| _mm_load_ss(std::ptr::from_ref(element).cast());
        let (twos, last) = rest.as_chunks::<2>();
        for [left, right] in twos {
            found = _mm_or_ps(found, _mm_cmpunord_ss(one(left), one(right)));
        }
        if let [last] = last {
            found = _mm_or_ps(found, _mm_cmpunord_ss(one(last), one(last)));
        }
        _mm_movemask_ps(found) != 0
    }
}
/// The fewest elements worth a call for wider vectors.
#[cfg(target_arch = "x86_64")]
const WIDE_SCAN: usize = 64;
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn any_nan_avx2(out: &[Element]) -> bool {
    use std::arch::x86_64::{
        _CMP_UNORD_Q, _mm256_cmp_ps, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_or_ps, _mm256_setzero_ps,
    };
    let (blocks, rest) = out.as_chunks::<32>();
    let mut found = [_mm256_setzero_ps(); 2];
    for block in blocks {
        for (half, found) in found.iter_mut().enumerate() {
            let (low, high) = (&block[half * 16..][..8], &block[half * 16 + 8..][..8]);
            // SAFETY: each load is of one slice's eight elements, and neither needs alignment.
            let (low, high) = unsafe { (_mm256_loadu_ps(low.as_ptr().cast()), _mm256_loadu_ps(high.as_ptr().cast())) };
            *found = _mm256_or_ps(*found, _mm256_cmp_ps::<_CMP_UNORD_Q>(low, high));
        }
    }
    let rest = rest.iter().fold(false, |any, value| any | read(*value).is_nan());
    rest || _mm256_movemask_ps(_mm256_or_ps(found[0], found[1])) != 0
}
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn any_nan(out: &[Element]) -> bool {
    out.iter().fold(false, |any, value| any | read(*value).is_nan())
}

/// A view resolved against the output's shape, ready to be read chunk by chunk.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Source<'a> {
    /// Output-order elements in memory: read in place, no copy.
    Direct(&'a [Element]),
    /// One value for every output element.
    Splat(f32),
    /// Anything else: walked into a scratch register per chunk.
    Walk(Walk<'a>),
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Walk<'a> {
    bytes: &'a [u8],
    offset: usize,
    row_stride: usize,
    col_stride: usize,
    cols: usize,
    register: usize,
}
impl<'a> Source<'a> {
    /// Applies dimension-one broadcasting by zeroing that dimension's stride. The caller
    /// guarantees `view` broadcasts to `output`.
    pub(crate) fn bind(view: View<'a>, output: Shape) -> Self {
        let (view_rows, view_cols) = view.shape.dims();
        let (rows, cols) = output.dims();
        let row_stride = if view_rows == 1 { 0 } else { view.strides[0] };
        let col_stride = if view_cols == 1 { 0 } else { view.strides[1] };
        let count = rows * cols;
        if count == 0 {
            return Self::Direct(&[]);
        }
        if (rows == 1 || row_stride == 0) && (cols == 1 || col_stride == 0) {
            return Self::Splat(read(view.bytes[view.offset..view.offset + 4].try_into().expect("validated view")));
        }
        if (rows == 1 || row_stride == cols * 4) && (cols == 1 || col_stride == 4) {
            return Self::Direct(view.bytes[view.offset..view.offset + count * 4].as_chunks::<4>().0);
        }
        Self::Walk(Walk { bytes: view.bytes, offset: view.offset, row_stride, col_stride, cols, register: 0 })
    }
    /// Copies every output-order element to `out` (row-major f32, little-endian).
    pub(crate) fn materialize(self, out: &mut [u8]) {
        let (out, _) = out.as_chunks_mut::<4>();
        match self {
            Self::Direct(elements) => out.copy_from_slice(elements),
            Self::Splat(value) => out.fill(value.to_le_bytes()),
            Self::Walk(walk) => walk.fill(0, out),
        }
    }
}
/// A view read one row at a time, in its own shape. A row whose columns are adjacent in memory is
/// borrowed in place, even when the rows themselves are spread apart.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    walk: Walk<'a>,
    adjacent: bool,
}
impl<'a> Rows<'a> {
    pub(crate) fn new(view: View<'a>) -> Self {
        let (rows, cols) = view.shape.dims();
        let row_stride = if rows == 1 { 0 } else { view.strides[0] };
        let col_stride = if cols == 1 { 4 } else { view.strides[1] };
        let walk = Walk { bytes: view.bytes, offset: view.offset, row_stride, col_stride, cols, register: 0 };
        Self { walk, adjacent: col_stride == 4 }
    }
    /// Elements of scratch [`Self::row`] needs for each row.
    pub(crate) fn copied_elements(&self) -> usize {
        if self.adjacent { 0 } else { self.walk.cols }
    }
    /// One row: in place when its columns are adjacent, otherwise copied to `scratch`.
    #[inline(always)]
    pub(crate) fn row<'s>(&self, row: usize, scratch: &'s mut [Element]) -> &'s [Element]
    where
        'a: 's,
    {
        let Walk { bytes, offset, row_stride, cols, .. } = self.walk;
        if self.adjacent {
            let at = offset + row * row_stride;
            bytes[at..at + cols * 4].as_chunks::<4>().0
        } else {
            self.walk.fill(row * cols, scratch);
            scratch
        }
    }
    /// All rows' elements and the distance between rows in elements, when rows are adjacent runs a
    /// whole number of elements apart.
    pub(crate) fn evenly_spaced(&self) -> Option<(&'a [Element], usize)> {
        let Walk { bytes, offset, row_stride, .. } = self.walk;
        (self.adjacent && row_stride.is_multiple_of(4)).then(|| (bytes[offset..].as_chunks::<4>().0, row_stride / 4))
    }
}

impl Walk<'_> {
    /// Fills `out` with the elements from output position `start`, in row-major order.
    #[inline(always)]
    fn fill(&self, start: usize, out: &mut [Element]) {
        let (mut row, mut col) = (start / self.cols, start % self.cols);
        let mut out = out;
        while !out.is_empty() {
            let take = (self.cols - col).min(out.len());
            let (run, rest) = out.split_at_mut(take);
            out = rest;
            let at = self.offset + row * self.row_stride + col * self.col_stride;
            match self.col_stride {
                0 => run.fill(self.bytes[at..at + 4].try_into().expect("validated view")),
                4 => run.copy_from_slice(self.bytes[at..at + take * 4].as_chunks::<4>().0),
                stride => {
                    let span = &self.bytes[at..at + (take - 1) * stride + 4];
                    // Strides below four overlap, so this indexes rather than splits the span.
                    for (index, slot) in run.iter_mut().enumerate() {
                        *slot = span[index * stride..index * stride + 4].try_into().expect("validated view");
                    }
                }
            }
            row += 1;
            col = 0;
        }
    }
}

/// An operand as bound for a run: which forms it can take never changes between chunks.
#[derive(Clone, Copy)]
enum Bound<'a> {
    Direct(&'a [Element]),
    Register(usize),
    Walked(usize),
    Value(f32),
}
impl Bound<'_> {
    #[inline(always)]
    fn value(self) -> f32 {
        if let Self::Value(value) = self { value } else { 0.0 }
    }
}
/// Where this chunk's operands live. Registers are split around the destination, which is never
/// an operand of its own tile (the planner guarantees it), so both borrows are safe.
struct Frame<'a> {
    boundary: usize,
    before: &'a [Element],
    after: &'a [Element],
    walked: &'a [Element],
    width: usize,
    start: usize,
    len: usize,
}
impl<'a> Frame<'a> {
    #[inline(always)]
    fn slice(&self, bound: Bound<'a>) -> &'a [Element] {
        match bound {
            Bound::Direct(elements) => &elements[self.start..self.start + self.len],
            Bound::Register(r) => {
                if r < self.boundary {
                    &self.before[r * self.width..][..self.len]
                } else {
                    &self.after[(r - self.boundary - 1) * self.width..][..self.len]
                }
            }
            Bound::Walked(r) => &self.walked[r * self.width..][..self.len],
            Bound::Value(_) => &[],
        }
    }
}

/// What a tile's loop is given beside its slices: its operands that are constants, by operand. One that is
/// a slice is zero here.
#[derive(Clone, Copy)]
struct Constants {
    /// Whether the loop writes the output, where what it says of a NaN is heeded.
    marks: bool,
    start: f32,
    x: [f32; TILE_STEPS],
    y: [f32; TILE_STEPS],
    coefficients: [f32; MOST_DEGREE],
}
/// The compiled loop for one tile: so many elements written at the first argument, from its constants
/// and where each of its operands that is a slice begins. Those are in the order start, then each step's
/// `x` and `y`. The first two come as arguments, which travel in registers, and the third on are read
/// through the last. Says whether it wrote a NaN, by something other than zero: any NaN, not the one NaN.
///
/// # Safety
///
/// Every slice operand is valid for reading that many elements and the first argument for writing them,
/// with no element of one in the other. The last argument is valid for reading one pointer for each slice
/// operand past the second. The host has the instructions the loop was compiled for.
type KernelFn =
    unsafe fn(*mut Element, usize, &Constants, *const Element, *const Element, *const *const Element) -> u32;

/// A tile with its loop chosen and its operands sorted into constants and slices.
#[derive(Clone, Copy)]
struct Ready<'a> {
    kernel: KernelFn,
    constants: Constants,
    /// The first `count` are the slices, in the order the loop takes them.
    slices: [Bound<'a>; TILE_SOURCES],
    count: usize,
}
impl<'a> Ready<'a> {
    #[inline(always)]
    fn new(
        kernel: KernelFn,
        marks: bool,
        start: Bound<'a>,
        x: [Bound<'a>; TILE_STEPS],
        y: [Bound<'a>; TILE_STEPS],
        coefficients: [f32; MOST_DEGREE],
    ) -> Self {
        let constants =
            Constants { marks, start: start.value(), x: x.map(Bound::value), y: y.map(Bound::value), coefficients };
        let mut slices = [Bound::Value(0.0); TILE_SOURCES];
        let mut count = 0;
        for operand in [start, x[0], y[0], x[1], y[1], x[2], y[2]] {
            if is_slice(operand) {
                slices[count] = operand;
                count += 1;
            }
        }
        Self { kernel, constants, slices, count }
    }
    /// The tile over one chunk: `into` from the operands `frame` finds. See [`KernelFn`] for what it says.
    #[inline(always)]
    fn run(&self, frame: &Frame<'a>, into: &mut [Element]) -> u32 {
        let mut heads = [std::ptr::null::<Element>(); TILE_SOURCES];
        for (head, operand) in heads.iter_mut().zip(&self.slices[..self.count]) {
            let slice = frame.slice(*operand);
            assert_eq!(slice.len(), into.len(), "an operand is the chunk's elements long");
            *head = slice.as_ptr();
        }
        // SAFETY: each of the `count` slices the loop takes is as long as `into`, which is borrowed mutably
        // and so shares nothing with them, and `heads` outlives the call. `elementwise` chose the loop
        // after `Isa::available` confirmed its instructions, on a host whose features do not change.
        unsafe {
            (self.kernel)(into.as_mut_ptr(), into.len(), &self.constants, heads[0], heads[1], heads.as_ptr().add(2))
        }
    }
}

/// The loop that begins with this step, under one set of target features. A method of the step and not of
/// [`Arch`] because rustc compiles a trait's method where its type is defined: as `Arch`'s, every one of these
/// thousands of loops was in one codegen unit, and an unoptimized build spent minutes on it alone.
macro_rules! chain {
    ($run:ident, $arch:ident $(, $feature:literal)?) => {
        /// # Safety
        ///
        /// [`KernelFn`]'s.
        $(#[target_feature(enable = $feature)])?
        unsafe fn $run<S: Start, B: Step, C: Step>(
            out: *mut Element,
            n: usize,
            constants: &Constants,
            first: *const Element,
            second: *const Element,
            rest: *const *const Element,
        ) -> u32 {
            let &Constants { start, x: [ax, bx, cx], y: [ay, by, cy], .. } = constants;
            let mut feeds = Feeds { first, second, rest, taken: 0 };
            // SAFETY: the caller's: these are the slices the loop was chosen for, in order.
            unsafe {
                let start = feeds.next(S::SLICE, start);
                let (ax, ay) = (feeds.next(Self::SX, ax), feeds.next(Self::SY, ay));
                let (bx, by) = (feeds.next(B::SX, bx), feeds.next(B::SY, by));
                let (cx, cy) = (feeds.next(C::SX, cx), feeds.next(C::SY, cy));
                let steps = std::marker::PhantomData::<(S, Self, B, C)>;
                sweep::<$arch>(out, n, constants.marks, &Fused { start, x: [ax, bx, cx], y: [ay, by, cy], steps })
            }
        }
    };
}
/// One operation of a fused loop, applied to the running value. Zero-sized: every combination of
/// these is a separately compiled loop.
trait Step: Sized {
    /// Which operands this step reads as slices. One it doesn't is a constant, if it reads it at all.
    const SX: bool;
    const SY: bool;
    fn apply<V: Lanes>(acc: V, x: V, y: V) -> V;
    chain!(run_base, Base);
    #[cfg(target_arch = "x86_64")]
    chain!(run_avx2, Avx2, "avx2");
    #[cfg(target_arch = "x86_64")]
    chain!(run_fma, Fma, "avx2,fma");
}
/// Defines a step. In a debug build, one that other steps follow is defined `in` a module of its own, which is
/// where rustc compiles the loops that begin with it. An optimized build has far less code to
/// generate, and units drawn this way cost some of its other kernels a few instructions.
macro_rules! step {
    ($name:ident in $module:ident, $($step:tt)*) => {
        #[cfg(debug_assertions)]
        mod $module {
            pub(super) struct $name;
        }
        #[cfg(debug_assertions)]
        use $module::$name;
        #[cfg(not(debug_assertions))]
        struct $name;
        step!(impl $name, $($step)*);
    };
    ($name:ident, $($step:tt)*) => {
        struct $name;
        step!(impl $name, $($step)*);
    };
    (impl $name:ident, $sx:literal, $sy:literal, |$acc:ident, $x:ident, $y:ident| $body:expr) => {
        impl Step for $name {
            const SX: bool = $sx;
            const SY: bool = $sy;
            #[inline(always)]
            #[allow(unused_variables)]
            fn apply<V: Lanes>($acc: V, $x: V, $y: V) -> V {
                $body
            }
        }
    };
}
step!(Nop in nop, false, false, |acc, x, y| acc);
step!(AddS in add_s, true, false, |acc, x, y| acc.add(x));
step!(AddV in add_v, false, false, |acc, x, y| acc.add(x));
step!(MulS in mul_s, true, false, |acc, x, y| acc.mul(x));
step!(MulV in mul_v, false, false, |acc, x, y| acc.mul(x));
step!(Relu in relu, false, false, |acc, x, y| acc.relu());
// Operations that are a tile by themselves: the running value is the tile's start, and no other step
// follows. Compiling these into every combination of three steps would multiply the loops by each.
step!(SubS, true, false, |acc, x, y| acc.each(x, y, |a, x, _| a - x));
step!(SubV, false, false, |acc, x, y| acc.each(x, y, |a, x, _| a - x));
step!(DivS, true, false, |acc, x, y| acc.each(x, y, |a, x, _| a / x));
step!(DivV, false, false, |acc, x, y| acc.each(x, y, |a, x, _| a / x));
step!(MinS, true, false, |acc, x, y| acc.each(x, y, |a, x, _| math::min(a, x)));
step!(MinV, false, false, |acc, x, y| acc.each(x, y, |a, x, _| math::min(a, x)));
step!(MaxS, true, false, |acc, x, y| acc.each(x, y, |a, x, _| math::max(a, x)));
step!(MaxV, false, false, |acc, x, y| acc.each(x, y, |a, x, _| math::max(a, x)));
step!(Abs, false, false, |acc, x, y| acc.each(x, y, |a, _, _| math::abs(a)));
step!(Sqrt, false, false, |acc, x, y| acc.each(x, y, |a, _, _| a.sqrt()));
step!(Rsqrt, false, false, |acc, x, y| acc.each(x, y, |a, _, _| math::rsqrt(a)));
step!(Exp, false, false, |acc, x, y| acc.each(x, y, |a, _, _| math::exp(a)));
step!(Log, false, false, |acc, x, y| acc.each(x, y, |a, _, _| math::log(a)));
step!(Sigmoid, false, false, |acc, x, y| acc.each(x, y, |a, _, _| math::sigmoid(a)));
step!(Tanh, false, false, |acc, x, y| acc.each(x, y, |a, _, _| math::tanh(a)));
step!(Silu, false, false, |acc, x, y| acc.each(x, y, |a, _, _| math::silu(a)));
step!(Gelu, false, false, |acc, x, y| acc.each(x, y, |a, _, _| math::gelu(a)));
step!(Clamp, false, false, |acc, x, y| acc.each(x, y, math::clamp));
// The value where `x` is greater than zero, and `y` elsewhere.
step!(KeepSS, true, true, |acc, x, y| acc.each(x, y, math::keep));
step!(KeepSV, true, false, |acc, x, y| acc.each(x, y, math::keep));
step!(KeepVS, false, true, |acc, x, y| acc.each(x, y, math::keep));
step!(KeepVV, false, false, |acc, x, y| acc.each(x, y, math::keep));
// `Numeric::Fast` only: a fused multiply-add, under an instantiation that has the instruction.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
step!(MaSS in ma_ss, true, true, |acc, x, y| acc.mul_add(x, y));
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
step!(MaSV in ma_sv, true, false, |acc, x, y| acc.mul_add(x, y));
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
step!(MaVS in ma_vs, false, true, |acc, x, y| acc.mul_add(x, y));
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
step!(MaVV in ma_vv, false, false, |acc, x, y| acc.mul_add(x, y));

/// Whether an operand of a loop is a slice.
trait Start {
    const SLICE: bool;
}
struct FromSlice;
impl Start for FromSlice {
    const SLICE: bool = true;
}
struct FromValue;
impl Start for FromValue {
    const SLICE: bool = false;
}

/// One operand of a loop: where its elements begin, or the value standing for all of them.
#[derive(Clone, Copy)]
struct Feed {
    at: *const Element,
    value: f32,
}
impl Feed {
    /// The operand's lanes from element `i` on.
    ///
    /// # Safety
    ///
    /// The host has `V`'s instructions, and if `slice`, `at` is valid for reading elements up to `i` and
    /// `V::COUNT` more.
    #[inline(always)]
    unsafe fn lanes<V: Lanes>(self, slice: bool, i: usize) -> V {
        // SAFETY: the caller's.
        unsafe { if slice { V::load(self.at.add(i)) } else { V::splat(self.value) } }
    }
}
/// A loop's slice operands, handed out in the order [`KernelFn`] takes them.
struct Feeds {
    first: *const Element,
    second: *const Element,
    rest: *const *const Element,
    taken: usize,
}
impl Feeds {
    /// The next slice operand if this one is a slice, and `value` if not.
    ///
    /// # Safety
    ///
    /// A loop asks for as many slices as it was chosen for, and `rest` is as [`KernelFn`] says.
    #[inline(always)]
    unsafe fn next(&mut self, slice: bool, value: f32) -> Feed {
        if !slice {
            return Feed { at: std::ptr::null(), value };
        }
        let at = match self.taken {
            0 => self.first,
            1 => self.second,
            // SAFETY: the caller's: `rest` has a pointer for each slice past the second.
            past => unsafe { *self.rest.add(past - 2) },
        };
        self.taken += 1;
        Feed { at, value }
    }
}

/// What a loop computes: its result's lanes from element `i` on.
trait Body {
    /// # Safety
    ///
    /// As for [`Feed::lanes`], for every operand.
    unsafe fn lanes<V: Lanes>(&self, i: usize) -> V;
}
/// `start`, then up to three steps, with the running value in a register throughout.
struct Fused<S, A, B, C> {
    start: Feed,
    x: [Feed; TILE_STEPS],
    y: [Feed; TILE_STEPS],
    steps: std::marker::PhantomData<(S, A, B, C)>,
}
impl<S: Start, A: Step, B: Step, C: Step> Body for Fused<S, A, B, C> {
    #[inline(always)]
    unsafe fn lanes<V: Lanes>(&self, i: usize) -> V {
        // SAFETY: the caller's.
        unsafe {
            let v = self.start.lanes::<V>(S::SLICE, i);
            let v = A::apply(v, self.x[0].lanes(A::SX, i), self.y[0].lanes(A::SY, i));
            let v = B::apply(v, self.x[1].lanes(B::SX, i), self.y[1].lanes(B::SY, i));
            C::apply(v, self.x[2].lanes(C::SX, i), self.y[2].lanes(C::SY, i))
        }
    }
}
/// `v * x + c`, rounded once if `FUSED`.
#[inline(always)]
fn multiply_add<V: Lanes, const FUSED: bool>(v: V, x: V, c: V) -> V {
    if FUSED { v.mul_add(x, c) } else { v.mul(x).add(c) }
}
/// `v = v * x + c` for each coefficient, with `v` and `x` in registers throughout.
struct Horner<S, X, const FUSED: bool, const DEGREE: usize> {
    start: Feed,
    x: Feed,
    coefficients: [f32; DEGREE],
    operands: std::marker::PhantomData<(S, X)>,
}
impl<S: Start, X: Start, const FUSED: bool, const DEGREE: usize> Body for Horner<S, X, FUSED, DEGREE> {
    #[inline(always)]
    unsafe fn lanes<V: Lanes>(&self, i: usize) -> V {
        // SAFETY: the caller's.
        unsafe {
            let x = self.x.lanes::<V>(X::SLICE, i);
            let mut v = self.start.lanes::<V>(S::SLICE, i);
            for c in self.coefficients {
                v = multiply_add::<V, FUSED>(v, x, V::splat(c));
            }
            v
        }
    }
}
/// [`Horner`] beginning from `start * c + y`, rounded as its own steps are.
struct Led<S, C, Y, X, const FUSED: bool, const DEGREE: usize> {
    start: Feed,
    c: Feed,
    y: Feed,
    x: Feed,
    coefficients: [f32; DEGREE],
    operands: std::marker::PhantomData<(S, C, Y, X)>,
}
impl<S: Start, C: Start, Y: Start, X: Start, const FUSED: bool, const DEGREE: usize> Body
    for Led<S, C, Y, X, FUSED, DEGREE>
{
    #[inline(always)]
    unsafe fn lanes<V: Lanes>(&self, i: usize) -> V {
        // SAFETY: the caller's.
        unsafe {
            let x = self.x.lanes::<V>(X::SLICE, i);
            let (start, c, y) = (self.start.lanes(S::SLICE, i), self.c.lanes(C::SLICE, i), self.y.lanes(Y::SLICE, i));
            let mut v = multiply_add::<V, FUSED>(start, c, y);
            for c in self.coefficients {
                v = multiply_add::<V, FUSED>(v, x, V::splat(c));
            }
            v
        }
    }
}
/// `start * x + c * d`, then one more step, then a rectifier if `RECTIFIED`.
struct Products<S, X, C, D, T, const FUSED: bool, const RECTIFIED: bool> {
    start: Feed,
    x: Feed,
    c: Feed,
    d: Feed,
    third: [Feed; 2],
    operands: std::marker::PhantomData<(S, X, C, D, T)>,
}
impl<S: Start, X: Start, C: Start, D: Start, T: Step, const FUSED: bool, const RECTIFIED: bool> Body
    for Products<S, X, C, D, T, FUSED, RECTIFIED>
{
    #[inline(always)]
    unsafe fn lanes<V: Lanes>(&self, i: usize) -> V {
        // SAFETY: the caller's.
        unsafe {
            let one = self.start.lanes::<V>(S::SLICE, i).mul(self.x.lanes(X::SLICE, i));
            let v = multiply_add::<V, FUSED>(self.c.lanes(C::SLICE, i), self.d.lanes(D::SLICE, i), one);
            let v = T::apply(v, self.third[0].lanes(T::SX, i), self.third[1].lanes(T::SY, i));
            if RECTIFIED { v.relu() } else { v }
        }
    }
}

/// Writes `body`'s `n` elements: the widest vectors first, four to a pass while that many remain, then
/// one vector of each narrower width its length has left over, so that no element is computed twice and
/// a later loop over the same length loads exactly what was stored.
///
/// The result is looked at for NaN while it is still in registers. Reading it back would wait for the
/// stores, which for a few elements takes as long as everything else here. A loop that only fills a
/// register needn't look, and over many elements doesn't without `marks`: what a later step makes of them is
/// looked at then.
///
/// # Safety
///
/// [`KernelFn`]'s, and the host has the instructions of each of `R`'s vectors.
#[inline(always)]
unsafe fn sweep<R: Arch>(out: *mut Element, n: usize, marks: bool, body: &impl Body) -> u32 {
    /// # Safety
    ///
    /// [`sweep`]'s, with `V::COUNT` elements left from `i` on.
    #[inline(always)]
    unsafe fn one<V: Lanes>(out: *mut Element, i: usize, body: &impl Body) -> V {
        // SAFETY: the caller's.
        unsafe {
            let v = body.lanes::<V>(i);
            v.store(out.add(i));
            v
        }
    }
    let wide = R::Wide::COUNT;
    let (mut i, mut found) = (0, 0);
    // SAFETY: each vector is computed and stored only where that many elements are left.
    unsafe {
        if n >= 4 * wide {
            let mut seen = R::Wide::splat(0.0);
            while n - i >= 4 * wide {
                let a = one::<R::Wide>(out, i, body);
                let b = one::<R::Wide>(out, i + wide, body);
                let c = one::<R::Wide>(out, i + 2 * wide, body);
                let d = one::<R::Wide>(out, i + 3 * wide, body);
                // The same on every pass, so compiled as two loops.
                if marks {
                    seen = seen.or(a.unordered(b).or(c.unordered(d)));
                }
                i += 4 * wide;
            }
            found = seen.any();
        }
        while n - i >= wide {
            let v = one::<R::Wide>(out, i, body);
            found |= v.unordered(v).any();
            i += wide;
        }
        if wide > R::Narrow::COUNT && n - i >= R::Narrow::COUNT {
            let v = one::<R::Narrow>(out, i, body);
            found |= v.unordered(v).any();
            i += R::Narrow::COUNT;
        }
        if i == n {
            return found;
        }
        if n - i >= R::Pair::COUNT {
            let v = one::<R::Pair>(out, i, body);
            found |= v.unordered(v).any();
            i += R::Pair::COUNT;
        }
        if i < n {
            let v = one::<One>(out, i, body);
            found |= v.unordered(v).any();
        }
    }
    found
}

/// Every loop under one set of target features. Each is a [`KernelFn`], and is called as one.
trait Arch {
    /// Vectors of at least four lanes, of four, and of two.
    type Wide: Lanes;
    type Narrow: Lanes;
    type Pair: Lanes;
    /// The loop over `S`, then the steps `A`, `B` and `C`.
    fn run<S: Start, A: Step, B: Step, C: Step>() -> KernelFn;
    /// # Safety
    ///
    /// [`KernelFn`]'s.
    unsafe fn horner<S: Start, X: Start, const FUSED: bool, const DEGREE: usize>(
        out: *mut Element,
        n: usize,
        constants: &Constants,
        first: *const Element,
        second: *const Element,
        rest: *const *const Element,
    ) -> u32;
    /// # Safety
    ///
    /// [`KernelFn`]'s.
    unsafe fn led<S: Start, C: Start, Y: Start, X: Start, const FUSED: bool, const DEGREE: usize>(
        out: *mut Element,
        n: usize,
        constants: &Constants,
        first: *const Element,
        second: *const Element,
        rest: *const *const Element,
    ) -> u32;
    /// # Safety
    ///
    /// [`KernelFn`]'s.
    unsafe fn products<S: Start, X: Start, C: Start, D: Start, T: Step, const FUSED: bool, const RECTIFIED: bool>(
        out: *mut Element,
        n: usize,
        constants: &Constants,
        first: *const Element,
        second: *const Element,
        rest: *const *const Element,
    ) -> u32;
}
/// Implements [`Arch`] for a set of vectors, under the target features they need.
macro_rules! arch {
    ($name:ident, $run:ident, $wide:ty, $narrow:ty, $pair:ty $(, $feature:literal)?) => {
        impl Arch for $name {
            type Wide = $wide;
            type Narrow = $narrow;
            type Pair = $pair;
            #[inline(always)]
            fn run<S: Start, A: Step, B: Step, C: Step>() -> KernelFn {
                A::$run::<S, B, C>
            }
            $(#[target_feature(enable = $feature)])?
            unsafe fn horner<S: Start, X: Start, const FUSED: bool, const DEGREE: usize>(
                out: *mut Element,
                n: usize,
                constants: &Constants,
                first: *const Element,
                second: *const Element,
                rest: *const *const Element,
            ) -> u32 {
                let coefficients = *constants.coefficients.first_chunk().expect("at most the most a tile holds");
                let mut feeds = Feeds { first, second, rest, taken: 0 };
                let operands = std::marker::PhantomData::<(S, X)>;
                // SAFETY: the caller's: these are the slices the loop was chosen for, in order.
                unsafe {
                    let start = feeds.next(S::SLICE, constants.start);
                    let x = feeds.next(X::SLICE, constants.x[0]);
                    sweep::<Self>(out, n, constants.marks, &Horner::<S, X, FUSED, DEGREE> { start, x, coefficients, operands })
                }
            }
            $(#[target_feature(enable = $feature)])?
            unsafe fn led<S: Start, C: Start, Y: Start, X: Start, const FUSED: bool, const DEGREE: usize>(
                out: *mut Element,
                n: usize,
                constants: &Constants,
                first: *const Element,
                second: *const Element,
                rest: *const *const Element,
            ) -> u32 {
                let coefficients = *constants.coefficients.first_chunk().expect("at most the most a tile holds");
                let mut feeds = Feeds { first, second, rest, taken: 0 };
                let operands = std::marker::PhantomData::<(S, C, Y, X)>;
                // SAFETY: the caller's: these are the slices the loop was chosen for, in order.
                unsafe {
                    let start = feeds.next(S::SLICE, constants.start);
                    let x = feeds.next(X::SLICE, constants.x[0]);
                    let c = feeds.next(C::SLICE, constants.x[1]);
                    let y = feeds.next(Y::SLICE, constants.y[1]);
                    let body = Led::<S, C, Y, X, FUSED, DEGREE> { start, c, y, x, coefficients, operands };
                    sweep::<Self>(out, n, constants.marks, &body)
                }
            }
            $(#[target_feature(enable = $feature)])?
            unsafe fn products<
                S: Start,
                X: Start,
                C: Start,
                D: Start,
                T: Step,
                const FUSED: bool,
                const RECTIFIED: bool,
            >(
                out: *mut Element,
                n: usize,
                constants: &Constants,
                first: *const Element,
                second: *const Element,
                rest: *const *const Element,
            ) -> u32 {
                let mut feeds = Feeds { first, second, rest, taken: 0 };
                let operands = std::marker::PhantomData::<(S, X, C, D, T)>;
                // SAFETY: the caller's: these are the slices the loop was chosen for, in order.
                unsafe {
                    let start = feeds.next(S::SLICE, constants.start);
                    let x = feeds.next(X::SLICE, constants.x[0]);
                    let c = feeds.next(C::SLICE, constants.x[1]);
                    let d = feeds.next(D::SLICE, constants.y[1]);
                    let third = [feeds.next(T::SX, constants.x[2]), feeds.next(T::SY, constants.y[2])];
                    let body = Products::<S, X, C, D, T, FUSED, RECTIFIED> { start, x, c, d, third, operands };
                    sweep::<Self>(out, n, constants.marks, &body)
                }
            }
        }
    };
}
/// What every host of this architecture has.
struct Base;
#[cfg(target_arch = "x86_64")]
arch!(Base, run_base, lanes::x86::Four, lanes::x86::Four, lanes::x86::Two);
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
arch!(Base, run_base, lanes::arm::Four, lanes::arm::Four, lanes::arm::Two);
#[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
arch!(Base, run_base, lanes::Array<4>, lanes::Array<4>, lanes::Array<2>);
#[cfg(target_arch = "x86_64")]
struct Avx2;
#[cfg(target_arch = "x86_64")]
arch!(Avx2, run_avx2, lanes::x86::Eight, lanes::x86::Four, lanes::x86::Two, "avx2");
#[cfg(target_arch = "x86_64")]
struct Fma;
#[cfg(target_arch = "x86_64")]
arch!(Fma, run_fma, lanes::x86::EightFused, lanes::x86::FourFused, lanes::x86::TwoFused, "avx2,fma");

/// What loop a step needs, once a run's bindings say which operands are slices.
#[derive(Clone, Copy)]
struct Form {
    op: Op,
    x: bool,
    y: bool,
}

/// Evaluates `$body` with `$T` naming the step type for `$form`.
macro_rules! with_step {
    ($form:expr, $T:ident => $body:expr, plain) => {
        match ($form.op, $form.x) {
            (Op::None, _) => {
                type $T = Nop;
                $body
            }
            (Op::Add, true) => {
                type $T = AddS;
                $body
            }
            (Op::Add, false) => {
                type $T = AddV;
                $body
            }
            (Op::Mul, true) => {
                type $T = MulS;
                $body
            }
            (Op::Mul, false) => {
                type $T = MulV;
                $body
            }
            (Op::Relu, _) => {
                type $T = Relu;
                $body
            }
            (Op::MulAdd | Op::AddMul | Op::Horner, _) => unreachable!("not a step of a strict tile's loop"),
            (Op::Pair(_) | Op::Map(_) | Op::Clamp | Op::Keep, _) => unreachable!("a tile by itself"),
        }
    };
    ($form:expr, $T:ident => $body:expr, fused) => {
        match ($form.op, $form.x, $form.y) {
            (Op::None, _, _) => {
                type $T = Nop;
                $body
            }
            (Op::Add, true, _) => {
                type $T = AddS;
                $body
            }
            (Op::Add, false, _) => {
                type $T = AddV;
                $body
            }
            (Op::Mul, true, _) => {
                type $T = MulS;
                $body
            }
            (Op::Mul, false, _) => {
                type $T = MulV;
                $body
            }
            (Op::Relu, _, _) => {
                type $T = Relu;
                $body
            }
            (Op::MulAdd, true, true) => {
                type $T = MaSS;
                $body
            }
            (Op::MulAdd, true, false) => {
                type $T = MaSV;
                $body
            }
            (Op::MulAdd, false, true) => {
                type $T = MaVS;
                $body
            }
            (Op::MulAdd, false, false) => {
                type $T = MaVV;
                $body
            }
            (Op::AddMul | Op::Horner | Op::Pair(_) | Op::Map(_) | Op::Clamp | Op::Keep, _, _) => {
                unreachable!("chosen before any step is")
            }
        }
    };
}

/// The compiled loop for a tile whose one step is an operation that is a tile by itself, and `None` for
/// any other tile. `Numeric::Fast` tiles use it too: none of these has a multiplication to fuse.
fn select_alone<R: Arch>(start: bool, form: Form) -> Option<KernelFn> {
    fn of<R: Arch, T: Step>(start: bool) -> KernelFn {
        if start { R::run::<FromSlice, T, Nop, Nop>() } else { R::run::<FromValue, T, Nop, Nop>() }
    }
    Some(match (form.op, form.x, form.y) {
        (Op::Pair(Pair::Sub), true, _) => of::<R, SubS>(start),
        (Op::Pair(Pair::Sub), false, _) => of::<R, SubV>(start),
        (Op::Pair(Pair::Div), true, _) => of::<R, DivS>(start),
        (Op::Pair(Pair::Div), false, _) => of::<R, DivV>(start),
        (Op::Pair(Pair::Min), true, _) => of::<R, MinS>(start),
        (Op::Pair(Pair::Min), false, _) => of::<R, MinV>(start),
        (Op::Pair(Pair::Max), true, _) => of::<R, MaxS>(start),
        (Op::Pair(Pair::Max), false, _) => of::<R, MaxV>(start),
        (Op::Map(Map::Abs), ..) => of::<R, Abs>(start),
        (Op::Map(Map::Sqrt), ..) => of::<R, Sqrt>(start),
        (Op::Map(Map::Rsqrt), ..) => of::<R, Rsqrt>(start),
        (Op::Map(Map::Exp), ..) => of::<R, Exp>(start),
        (Op::Map(Map::Log), ..) => of::<R, Log>(start),
        (Op::Map(Map::Sigmoid), ..) => of::<R, Sigmoid>(start),
        (Op::Map(Map::Tanh), ..) => of::<R, Tanh>(start),
        (Op::Map(Map::Silu), ..) => of::<R, Silu>(start),
        (Op::Map(Map::Gelu), ..) => of::<R, Gelu>(start),
        (Op::Clamp, ..) => of::<R, Clamp>(start),
        (Op::Keep, true, true) => of::<R, KeepSS>(start),
        (Op::Keep, true, false) => of::<R, KeepSV>(start),
        (Op::Keep, false, true) => of::<R, KeepVS>(start),
        (Op::Keep, false, false) => of::<R, KeepVV>(start),
        (Op::None | Op::Add | Op::Mul | Op::Relu | Op::MulAdd | Op::AddMul | Op::Horner, ..) => return None,
    })
}

/// Chooses the compiled loop for a Horner tile.
fn select_horner<R: Arch, const FUSED: bool>(start: bool, x: bool, degree: usize) -> KernelFn {
    fn of<R: Arch, S: Start, X: Start, const FUSED: bool>(degree: usize) -> KernelFn {
        match degree {
            3 => R::horner::<S, X, FUSED, 3>,
            4 => R::horner::<S, X, FUSED, 4>,
            5 => R::horner::<S, X, FUSED, 5>,
            6 => R::horner::<S, X, FUSED, 6>,
            7 => R::horner::<S, X, FUSED, 7>,
            8 => R::horner::<S, X, FUSED, 8>,
            _ => unreachable!("the planner's least and most degree"),
        }
    }
    match (start, x) {
        (true, true) => of::<R, FromSlice, FromSlice, FUSED>(degree),
        (true, false) => of::<R, FromSlice, FromValue, FUSED>(degree),
        (false, true) => of::<R, FromValue, FromSlice, FUSED>(degree),
        (false, false) => of::<R, FromValue, FromValue, FUSED>(degree),
    }
}

/// Chooses the compiled loop for a Horner tile that begins with a multiplication and an addition. Their
/// factors commute, so a lone slice among them is always the start.
fn select_led<R: Arch, const FUSED: bool>((s, c, y): (bool, bool, bool), x: bool, degree: usize) -> KernelFn {
    fn of<R: Arch, S: Start, C: Start, Y: Start, X: Start, const FUSED: bool>(degree: usize) -> KernelFn {
        match degree {
            3 => R::led::<S, C, Y, X, FUSED, 3>,
            4 => R::led::<S, C, Y, X, FUSED, 4>,
            5 => R::led::<S, C, Y, X, FUSED, 5>,
            6 => R::led::<S, C, Y, X, FUSED, 6>,
            7 => R::led::<S, C, Y, X, FUSED, 7>,
            8 => R::led::<S, C, Y, X, FUSED, 8>,
            _ => unreachable!("the planner's least and most degree"),
        }
    }
    fn with_x<R: Arch, S: Start, C: Start, Y: Start, const FUSED: bool>(x: bool, degree: usize) -> KernelFn {
        if x { of::<R, S, C, Y, FromSlice, FUSED>(degree) } else { of::<R, S, C, Y, FromValue, FUSED>(degree) }
    }
    fn with_y<R: Arch, S: Start, C: Start, const FUSED: bool>(y: bool, x: bool, degree: usize) -> KernelFn {
        if y { with_x::<R, S, C, FromSlice, FUSED>(x, degree) } else { with_x::<R, S, C, FromValue, FUSED>(x, degree) }
    }
    match (s, c) {
        (true, true) => with_y::<R, FromSlice, FromSlice, FUSED>(y, x, degree),
        (true, false) => with_y::<R, FromSlice, FromValue, FUSED>(y, x, degree),
        (false, false) => with_y::<R, FromValue, FromValue, FUSED>(y, x, degree),
        (false, true) => unreachable!("swapped when bound"),
    }
}

/// Chooses the compiled loop for a sum of two products. Each one's factors commute, so a lone slice among
/// them is always the first.
fn select_products_plain<R: Arch>(a: (bool, bool), b: (bool, bool), third: Form, rectified: bool) -> KernelFn {
    fn of<R: Arch, S: Start, X: Start, C: Start, D: Start>(third: Form, rectified: bool) -> KernelFn {
        if rectified {
            with_step!(third, T => R::products::<S, X, C, D, T, false, true>, plain)
        } else {
            with_step!(third, T => R::products::<S, X, C, D, T, false, false>, plain)
        }
    }
    fn second<R: Arch, S: Start, X: Start>(b: (bool, bool), third: Form, rectified: bool) -> KernelFn {
        match b {
            (true, true) => of::<R, S, X, FromSlice, FromSlice>(third, rectified),
            (true, false) => of::<R, S, X, FromSlice, FromValue>(third, rectified),
            (false, false) => of::<R, S, X, FromValue, FromValue>(third, rectified),
            (false, true) => unreachable!("swapped when bound"),
        }
    }
    match a {
        (true, true) => second::<R, FromSlice, FromSlice>(b, third, rectified),
        (true, false) => second::<R, FromSlice, FromValue>(b, third, rectified),
        (false, false) => second::<R, FromValue, FromValue>(b, third, rectified),
        (false, true) => unreachable!("swapped when bound"),
    }
}
/// [`select_products_plain`] for `Numeric::Fast` tiles.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_products_fused<R: Arch>(a: (bool, bool), b: (bool, bool), third: Form, rectified: bool) -> KernelFn {
    fn of<R: Arch, S: Start, X: Start, C: Start, D: Start>(third: Form, rectified: bool) -> KernelFn {
        if rectified {
            with_step!(third, T => R::products::<S, X, C, D, T, true, true>, fused)
        } else {
            with_step!(third, T => R::products::<S, X, C, D, T, true, false>, fused)
        }
    }
    fn second<R: Arch, S: Start, X: Start>(b: (bool, bool), third: Form, rectified: bool) -> KernelFn {
        match b {
            (true, true) => of::<R, S, X, FromSlice, FromSlice>(third, rectified),
            (true, false) => of::<R, S, X, FromSlice, FromValue>(third, rectified),
            (false, false) => of::<R, S, X, FromValue, FromValue>(third, rectified),
            (false, true) => unreachable!("swapped when bound"),
        }
    }
    match a {
        (true, true) => second::<R, FromSlice, FromSlice>(b, third, rectified),
        (true, false) => second::<R, FromSlice, FromValue>(b, third, rectified),
        (false, false) => second::<R, FromValue, FromValue>(b, third, rectified),
        (false, true) => unreachable!("swapped when bound"),
    }
}

/// Chooses the compiled loop for a strict tile: up to three steps.
fn select_strict<R: Arch>(start: bool, f: [Form; TILE_STEPS]) -> KernelFn {
    fn third<R: Arch, S: Start, A: Step, B: Step>(f: [Form; TILE_STEPS]) -> KernelFn {
        with_step!(f[2], C => R::run::<S, A, B, C>(), plain)
    }
    fn second<R: Arch, S: Start, A: Step>(f: [Form; TILE_STEPS]) -> KernelFn {
        if f[1].op == Op::None {
            return R::run::<S, A, Nop, Nop>();
        }
        with_step!(f[1], B => third::<R, S, A, B>(f), plain)
    }
    fn first<R: Arch, S: Start>(f: [Form; TILE_STEPS]) -> KernelFn {
        if f[0].op == Op::None {
            return R::run::<S, Nop, Nop, Nop>();
        }
        with_step!(f[0], A => second::<R, S, A>(f), plain)
    }
    if start { first::<R, FromSlice>(f) } else { first::<R, FromValue>(f) }
}

/// Chooses the compiled loop for a `Numeric::Fast` tile: up to three steps, multiply-adds counting once.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn select_fast<R: Arch>(start: bool, f: [Form; TILE_STEPS]) -> KernelFn {
    fn third<R: Arch, S: Start, A: Step, B: Step>(f: [Form; TILE_STEPS]) -> KernelFn {
        with_step!(f[2], C => R::run::<S, A, B, C>(), fused)
    }
    fn second<R: Arch, S: Start, A: Step>(f: [Form; TILE_STEPS]) -> KernelFn {
        if f[1].op == Op::None {
            return R::run::<S, A, Nop, Nop>();
        }
        with_step!(f[1], B => third::<R, S, A, B>(f), fused)
    }
    fn first<R: Arch, S: Start>(f: [Form; TILE_STEPS]) -> KernelFn {
        if f[0].op == Op::None {
            return R::run::<S, Nop, Nop, Nop>();
        }
        with_step!(f[0], A => second::<R, S, A>(f), fused)
    }
    if start { first::<R, FromSlice>(f) } else { first::<R, FromValue>(f) }
}

/// Chooses a loop from which factors of each product are slices, the third step and the rectifier.
type SelectProducts = fn((bool, bool), (bool, bool), Form, bool) -> KernelFn;
#[inline(always)]
fn bound<'a>(operand: Operand, sources: &[Source<'a>]) -> Bound<'a> {
    match operand {
        Operand::Constant(value) => Bound::Value(value),
        Operand::Register(r) => Bound::Register(r as usize),
        Operand::Source(s) => match &sources[s as usize] {
            Source::Direct(elements) => Bound::Direct(elements),
            Source::Splat(value) => Bound::Value(*value),
            Source::Walk(walk) => Bound::Walked(walk.register),
        },
    }
}
fn is_slice(bound: Bound<'_>) -> bool {
    !matches!(bound, Bound::Value(_))
}
/// [`bind_tile`] for a sum of two products. Apart, so binding other tiles doesn't pay for it.
#[inline(never)]
fn bind_products<'a>(tile: &Tile, bound: impl Fn(Operand) -> Bound<'a>, select: SelectProducts) -> Ready<'a> {
    let [one, two, third] = tile.steps;
    // Each product's lone slice goes first.
    let pair = |a: Operand, b: Operand| {
        let (a, b) = (bound(a), bound(b));
        if is_slice(a) { (a, b) } else { (b, a) }
    };
    let ((start, x), (c, d)) = (pair(tile.start, one.x), pair(two.x, two.y));
    let unused = Bound::Value(0.0);
    let tx = if third.op == Op::None { unused } else { bound(third.x) };
    let ty = if third.op == Op::MulAdd { bound(third.y) } else { unused };
    let form = Form { op: third.op, x: is_slice(tx), y: is_slice(ty) };
    let kernel = select((is_slice(start), is_slice(x)), (is_slice(c), is_slice(d)), form, tile.rectified);
    Ready::new(kernel, tile.dst == Dst::Output, start, [x, c, tx], [unused, d, ty], tile.coefficients)
}

/// The compiled loop for `tile` and its operands, as `bound` binds them. Always inlined: a small call
/// would pay for handing the result back through memory.
#[inline(always)]
fn bind_tile<'a, R: Arch, const FUSED: bool>(
    tile: &Tile,
    bound: impl Fn(Operand) -> Bound<'a>,
    select: impl Fn(bool, [Form; TILE_STEPS]) -> KernelFn,
) -> Ready<'a> {
    // Most tiles leave steps unused, and most steps leave `y` unused: those bind nothing at all.
    let step = |step: TileStep| {
        let unused = Bound::Value(0.0);
        let x = if matches!(step.op, Op::None | Op::Relu | Op::Map(_)) { unused } else { bound(step.x) };
        let y = if matches!(step.op, Op::MulAdd | Op::Clamp | Op::Keep) { bound(step.y) } else { unused };
        (Form { op: step.op, x: is_slice(x), y: is_slice(y) }, x, y)
    };
    let (a, b, c) = (step(tile.steps[0]), step(tile.steps[1]), step(tile.steps[2]));
    let (mut start, mut x, y) = (bound(tile.start), [a.1, b.1, c.1], [a.2, b.2, c.2]);
    let kernel = if tile.led() {
        if !is_slice(start) {
            std::mem::swap(&mut start, &mut x[1]);
        }
        let forms = (is_slice(start), is_slice(x[1]), is_slice(y[1]));
        select_led::<R, FUSED>(forms, a.0.x, tile.degree)
    } else if tile.degree > 0 {
        select_horner::<R, FUSED>(is_slice(start), a.0.x, tile.degree)
    } else if let Some(alone) = select_alone::<R>(is_slice(start), a.0) {
        alone
    } else {
        select(is_slice(start), [a.0, b.0, c.0])
    };
    Ready::new(kernel, tile.dst == Dst::Output, start, x, y, tile.coefficients)
}
/// The chunk loop, shared by every instantiation: one indirect call per tile per chunk. Loops and
/// operands are bound once, here, because a run's bindings cannot change between chunks.
fn elementwise_loop<R: Arch, const FUSED: bool>(
    tiles: &[Tile],
    registers_used: usize,
    sources: &[Source<'_>],
    scratch: &mut [Element],
    out: &mut [Element],
    (first, chunk, settles): (usize, usize, bool),
    (select, select_products): (impl Fn(bool, [Form; TILE_STEPS]) -> KernelFn, SelectProducts),
) {
    let bound = |operand: Operand| bound(operand, sources);
    let bind = |tile: &Tile| bind_tile::<R, FUSED>(tile, bound, &select);
    let any_walk = sources.iter().any(|source| matches!(source, Source::Walk(_)));
    let width = out.len().min(chunk);
    let (registers, walked) = scratch.split_at_mut(registers_used * width);
    // One chunk's worth has nothing to gain from binding ahead, and a small call pays for copying a
    // list of bindings about, however few it holds.
    if out.len() <= chunk {
        if any_walk {
            for source in sources {
                if let Source::Walk(walk) = source {
                    walk.fill(first, &mut walked[walk.register * width..][..width]);
                }
            }
        }
        let mut found = 0;
        for tile in tiles {
            let place = (&mut *registers, registers_used, width);
            found |= if tile.sums_products() {
                run_tile(&bind_products(tile, bound, select_products), tile.dst, place, walked, first, out)
            } else {
                run_tile(&bind(tile), tile.dst, place, walked, first, out)
            };
        }
        if found != 0 && settles {
            settle_each(out);
        }
        return;
    }
    let bound_tiles: Vec<(Ready<'_>, Dst)> = tiles
        .iter()
        .map(|tile| {
            let ready = if tile.sums_products() { bind_products(tile, bound, select_products) } else { bind(tile) };
            (ready, tile.dst)
        })
        .collect();
    let mut start = first;
    for out_chunk in out.chunks_mut(chunk) {
        let len = out_chunk.len();
        if any_walk {
            for source in sources {
                if let Source::Walk(walk) = source {
                    walk.fill(start, &mut walked[walk.register * width..][..len]);
                }
            }
        }
        let mut found = 0;
        for (ready, dst) in &bound_tiles {
            found |= run_tile(ready, *dst, (registers, registers_used, width), walked, start, out_chunk);
        }
        // While the chunk is still in the first-level cache.
        if found != 0 && settles {
            settle_each(out_chunk);
        }
        start += len;
    }
}
/// One tile over one chunk, with registers split around where it writes. Says whether it left a NaN in
/// the output, as [`KernelFn`] does: one in a register can still be rectified or selected away.
#[inline(always)]
fn run_tile(
    ready: &Ready<'_>,
    dst: Dst,
    (registers, registers_used, width): (&mut [Element], usize, usize),
    walked: &[Element],
    start: usize,
    out_chunk: &mut [Element],
) -> u32 {
    let len = out_chunk.len();
    match dst {
        Dst::Output => {
            let frame = Frame { boundary: registers_used, before: registers, after: &[], walked, width, start, len };
            ready.run(&frame, out_chunk)
        }
        Dst::Register(r) => {
            let r = r as usize;
            let (before, rest) = registers.split_at_mut(r * width);
            let (register, after) = rest.split_at_mut(width);
            let frame = Frame { boundary: r, before, after, walked, width, start, len };
            ready.run(&frame, &mut register[..len]);
            0
        }
    }
}

/// Most scratch that stays on the stack. The allocator's aligned path costs hundreds of cycles, as
/// much as the arithmetic of a small run.
pub(crate) const STACK_SCRATCH: usize = 8192;
#[repr(align(64))]
struct StackScratch(std::mem::MaybeUninit<[u8; STACK_SCRATCH]>);
/// `body` with room on the stack for `bytes`, at most [`STACK_SCRATCH`], none of it initialized. It starts on
/// a cache line.
#[inline(always)]
pub(crate) fn with_room<R>(bytes: usize, body: impl FnOnce(*mut u8) -> R) -> R {
    /// Apart, so that only a run using the room makes it.
    #[inline(never)]
    fn roomy<R>(body: impl FnOnce(*mut u8) -> R) -> R {
        let mut room = StackScratch(std::mem::MaybeUninit::uninit());
        body(room.0.as_mut_ptr().cast())
    }
    assert!(bytes <= STACK_SCRATCH);
    if bytes == 0 { body(std::ptr::NonNull::<StackScratch>::dangling().as_ptr().cast()) } else { roomy(body) }
}
/// Scratch lives only for the charged call. No thread-local allocation survives its budget.
/// The planner writes every register before reading it.
pub(crate) fn with_scratch<R>(bytes: usize, body: impl FnOnce(&mut [u8]) -> R) -> crate::Result<R> {
    if bytes == 0 {
        return Ok(body(&mut []));
    }
    if bytes <= STACK_SCRATCH { Ok(on_stack(bytes, body)) } else { on_heap(bytes, body) }
}
/// Apart from [`with_scratch`], so that only a run using the buffer makes room for it.
#[inline(never)]
fn on_stack<R>(bytes: usize, body: impl FnOnce(&mut [u8]) -> R) -> R {
    let mut scratch = StackScratch(std::mem::MaybeUninit::uninit());
    assert!(bytes <= STACK_SCRATCH);
    // SAFETY: the prefix is inside the buffer, as just checked, and every byte of it is initialized
    // before the slice exists. The borrow ends with `body`, before the buffer does.
    let prefix = unsafe {
        let start = scratch.0.as_mut_ptr().cast::<u8>();
        start.write_bytes(0, bytes);
        std::slice::from_raw_parts_mut(start, bytes)
    };
    body(prefix)
}
fn on_heap<R>(bytes: usize, body: impl FnOnce(&mut [u8]) -> R) -> crate::Result<R> {
    if bytes > 0 && !crate::compute::may_allocate(bytes) {
        return Err(crate::compute::error("scratch allocation failed"));
    }
    let mut scratch = crate::compute::storage::Aligned::zeroed(bytes)
        .ok_or_else(|| crate::compute::error("scratch allocation failed"))?;
    Ok(body(&mut scratch))
}
/// `len` copies of `value`, reporting allocation failure. Touches the heap only when `len` is not 0.
pub(crate) fn filled_scratch<T: Clone>(len: usize, value: T) -> crate::Result<Vec<T>> {
    let mut scratch = Vec::new();
    if len > 0 && !crate::compute::may_allocate(len * size_of::<T>()) {
        return Err(crate::compute::error("scratch allocation failed"));
    }
    scratch.try_reserve_exact(len).map_err(|_| crate::compute::error("scratch allocation failed"))?;
    scratch.resize(len, value);
    Ok(scratch)
}

/// Scratch elements one elementwise stage needs for `count` output elements.
pub(crate) fn scratch_elements(stage: &Elementwise, sources: &[Source<'_>], count: usize, chunk: usize) -> usize {
    let walked = sources.iter().filter(|s| matches!(s, Source::Walk(_))).count();
    (stage.registers + walked) * count.min(chunk)
}

/// A short list held inline, so the common small plan binds without touching the heap, spilling for
/// the rare long one.
pub(crate) struct Inline<T: Copy, const N: usize> {
    items: [std::mem::MaybeUninit<T>; N],
    len: usize,
    spilled: Vec<T>,
}
impl<T: Copy, const N: usize> Inline<T, N> {
    pub(crate) fn new() -> Self {
        Self { items: [std::mem::MaybeUninit::uninit(); N], len: 0, spilled: Vec::new() }
    }
    #[inline]
    pub(crate) fn push(&mut self, item: T) {
        if self.spilled.is_empty() && self.len < N {
            self.items[self.len].write(item);
            self.len += 1;
        } else {
            if self.spilled.is_empty() {
                let held: &[T] = self;
                self.spilled = held.to_vec();
            }
            self.spilled.push(item);
        }
    }
}
impl<T: Copy, const N: usize> FromIterator<T> for Inline<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        let mut list = Self::new();
        for item in items {
            list.push(item);
        }
        list
    }
}
impl<T: Copy, const N: usize> std::ops::Deref for Inline<T, N> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        if self.spilled.is_empty() {
            // SAFETY: `push` initialized the first `len` items, and `len <= N`.
            unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast::<T>(), self.len) }
        } else {
            &self.spilled
        }
    }
}

/// Resolves every view against `shape` and numbers the walked ones.
#[inline(always)] // A small call pays for returning the list, most of it unused, by copying it.
pub(crate) fn bind_sources<'a>(views: impl Iterator<Item = View<'a>>, shape: Shape) -> Inline<Source<'a>, 8> {
    let mut walked = 0;
    let mut list = Inline::new();
    for view in views {
        let mut source = Source::bind(view, shape);
        if let Source::Walk(walk) = &mut source {
            walk.register = walked;
            walked += 1;
        }
        list.push(source);
    }
    list
}

/// Runs one elementwise stage into row-major `out`, which holds the output from element `first` on,
/// with kernels of `isa`.
pub(crate) fn elementwise(
    stage: &Elementwise,
    sources: &[Source<'_>],
    scratch: &mut [u8],
    out: &mut [u8],
    isa: Isa,
    (first, chunk): (usize, usize),
) {
    let (out, _) = out.as_chunks_mut::<4>();
    let (scratch, _) = scratch.as_chunks_mut::<4>();
    if out.is_empty() {
        return;
    }
    assert!(isa.available(), "{isa:?} is not available on this host");
    let r = stage.registers;
    let span = (first, chunk, stage.settles);
    match (isa, stage.fast.is_empty()) {
        #[cfg(target_arch = "x86_64")]
        (Isa::Fma, false) => {
            elementwise_loop::<Fma, true>(
                &stage.fast,
                r,
                sources,
                scratch,
                out,
                span,
                (select_fast::<Fma>, select_products_fused::<Fma>),
            );
        }
        // AArch64's baseline already has the instruction `mul_add` compiles to.
        #[cfg(target_arch = "aarch64")]
        (Isa::Fma, false) => {
            elementwise_loop::<Base, true>(
                &stage.fast,
                r,
                sources,
                scratch,
                out,
                span,
                (select_fast::<Base>, select_products_fused::<Base>),
            );
        }
        #[cfg(target_arch = "x86_64")]
        (Isa::Avx2 | Isa::Fma, _) => {
            elementwise_loop::<Avx2, false>(
                &stage.tiles,
                r,
                sources,
                scratch,
                out,
                span,
                (select_strict::<Avx2>, select_products_plain::<Avx2>),
            );
        }
        _ => elementwise_loop::<Base, false>(
            &stage.tiles,
            r,
            sources,
            scratch,
            out,
            span,
            (select_strict::<Base>, select_products_plain::<Base>),
        ),
    }
}

/// What a tile's slice operand is, whatever it lies in on a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Read {
    Source(u16),
    Register(u16),
}
/// One tile with its loop chosen when its program is compiled, for sources that lie in the output's order:
/// what [`elementwise`] works out on every run.
#[derive(Clone, Copy)]
pub(crate) struct DirectLoop {
    kernel: KernelFn,
    /// How many slice operands the loop takes.
    count: usize,
    constants: Constants,
    /// What each of the loop's slice operands is, `count` of them.
    reads: [Read; TILE_SOURCES],
}
impl std::fmt::Debug for DirectLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectLoop").field("reads", &&self.reads[..self.count]).finish_non_exhaustive()
    }
}
impl DirectLoop {
    /// The loop for `tile` on this host for as long as the program lasts. `fused` says the tile is a
    /// `Numeric::Fast` one, which `Isa::Fma` alone runs.
    pub(crate) fn new(tile: &Tile, fused: bool, isa: Isa) -> Self {
        // Each operand stands in as a slice whose length says which it is, so that whatever order the
        // binding puts them in can be read back from it.
        static MARKS: [Element; TILE_SOURCES] = [[0; 4]; TILE_SOURCES];
        fn bind<R: Arch, const FUSED: bool>(
            tile: &Tile,
            held: &[Option<Read>],
            (select, select_products): (impl Fn(bool, [Form; TILE_STEPS]) -> KernelFn, SelectProducts),
        ) -> Ready<'static> {
            let marked = |read: Read| {
                let nth = held.iter().position(|operand| *operand == Some(read)).expect("one of the tile's");
                Bound::Direct(&MARKS[..nth])
            };
            let bound = |operand: Operand| match operand {
                Operand::Constant(value) => Bound::Value(value),
                Operand::Source(source) => marked(Read::Source(source)),
                Operand::Register(register) => marked(Read::Register(register)),
            };
            if tile.sums_products() {
                bind_products(tile, bound, select_products)
            } else {
                bind_tile::<R, FUSED>(tile, bound, &select)
            }
        }
        assert!(isa.available(), "{isa:?} is not available on this host");
        let [one, two, three] = tile.steps;
        let held = [tile.start, one.x, one.y, two.x, two.y, three.x, three.y].map(|operand| match operand {
            Operand::Constant(_) => None,
            Operand::Source(source) => Some(Read::Source(source)),
            Operand::Register(register) => Some(Read::Register(register)),
        });
        let Ready { kernel, constants, slices, count } = match (isa, fused) {
            #[cfg(target_arch = "x86_64")]
            (Isa::Fma, true) => bind::<Fma, true>(tile, &held, (select_fast::<Fma>, select_products_fused::<Fma>)),
            #[cfg(target_arch = "aarch64")]
            (Isa::Fma, true) => bind::<Base, true>(tile, &held, (select_fast::<Base>, select_products_fused::<Base>)),
            #[cfg(target_arch = "x86_64")]
            (Isa::Avx2 | Isa::Fma, _) => {
                bind::<Avx2, false>(tile, &held, (select_strict::<Avx2>, select_products_plain::<Avx2>))
            }
            _ => bind::<Base, false>(tile, &held, (select_strict::<Base>, select_products_plain::<Base>)),
        };
        let mut reads = [Read::Source(0); TILE_SOURCES];
        for (read, operand) in reads.iter_mut().zip(&slices[..count]) {
            let Bound::Direct(mark) = operand else { unreachable!("a slice here is an operand's mark") };
            *read = held[mark.len()].expect("marked because it is one");
        }
        Self { kernel, count, constants, reads }
    }

    /// What each of the tile's slice operands is, in the order [`DirectLoop::run`] asks.
    pub(crate) fn reads(&self) -> &[Read] {
        &self.reads[..self.count]
    }

    /// The tile's first `n` elements into `out`, over what `source` gives for each of
    /// [`DirectLoop::reads`]. None if it gives nothing for one of them, when nothing runs. Otherwise what
    /// [`KernelFn`] says, if the tile writes the output, and 0 if it fills a register.
    ///
    /// # Safety
    ///
    /// `out` is valid for writing `n` elements, and all that `source` gives for reading as many, none of
    /// them in `out`.
    #[inline(always)]
    pub(crate) unsafe fn run(
        &self,
        source: impl Fn(usize) -> Option<*const Element>,
        out: *mut Element,
        n: usize,
    ) -> Option<u32> {
        let none = std::ptr::null();
        let first = if self.count > 0 { source(0)? } else { none };
        let second = if self.count > 1 { source(1)? } else { none };
        let mut rest = std::mem::MaybeUninit::<[*const Element; TILE_SOURCES - 2]>::uninit();
        for past in 2..self.count {
            let at = source(past)?;
            // SAFETY: `count` is at most `TILE_SOURCES`, so this is one of the places.
            unsafe { rest.as_mut_ptr().cast::<*const Element>().add(past - 2).write(at) };
        }
        // SAFETY: the caller's, for the `count` slices the loop takes, of which those past the second are
        // in `rest`, which outlives the call. `new` chose the loop after `Isa::available` confirmed its
        // instructions, on a host whose features do not change.
        Some(unsafe { (self.kernel)(out, n, &self.constants, first, second, rest.as_ptr().cast()) })
    }
}

/// Output rows and columns one matmul microkernel holds in registers, and the narrower column
/// block short remainders use. Both fit in sixteen 256-bit registers and in thirty-two NEON ones.
const MR: usize = 6;
const NR: usize = 16;
const NR_NARROW: usize = 8;
/// Columns per packed pass, so one pass of `b` (`K_BLOCK * N_BLOCK * 4` bytes, 96 KiB) fits well inside
/// the smallest second-level cache this targets. `k` still ascends for every element, inside each pass.
const N_BLOCK: usize = 96;
/// The most columns a pass of a short inner dimension covers. Wider ones pack more than they reuse.
const N_BLOCK_SHORT: usize = 256;
/// [`N_BLOCK`] for an inner dimension shorter than [`K_BLOCK`]: as many more columns as keep a pass the
/// same size, up to a limit. A narrow pass would move along the output too often for so few products.
const fn column_block(k: usize) -> usize {
    if k * N_BLOCK_SHORT <= K_BLOCK * N_BLOCK { N_BLOCK_SHORT } else { K_BLOCK * N_BLOCK / min(k, K_BLOCK) / NR * NR }
}
const fn min(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

/// The width a remainder of `columns < NR` packs to: its lanes past `columns` hold zeros and their
/// results are discarded, so a remainder costs one fixed kernel and never a scalar loop.
const fn remainder_width(columns: usize) -> usize {
    if columns == 0 {
        0
    } else if columns <= NR_NARROW {
        NR_NARROW
    } else {
        NR
    }
}

/// Where one kernel's output block sits: `rows` rows of `cols <= WIDTH` elements each.
#[derive(Clone, Copy)]
struct Block {
    base: usize,
    stride: usize,
    cols: usize,
    /// Whether the block's sums start at +0, whatever `out` holds, rather than at what is there.
    fresh: bool,
}

/// Accumulates one `ROWS x WIDTH` output block over ascending rows of `b`, with the block held in
/// SIMD registers throughout. `scales` holds `ROWS` runs of `a`, read in place, one element for each
/// of the `rows` rows of `b`; broadcasting straight from `a` costs what a packed copy would, without
/// the copy. Every
/// element still adds its products in increasing `k`, starting from what the previous block left,
/// so strict results are bit-identical to the triple loop. With `FUSED`, each product and add round
/// once instead, which only `Numeric::Fast` asks for.
///
/// Only fixed-size arrays touch the block between its load and its store, which keeps most of it in
/// registers: LLVM cannot split an array that a variable index reaches. The largest block still
/// leaves a row on the stack, so x86 has [`fused_block`] and [`strict_block`].
#[inline(always)]
fn at_unchecked(run: &[Element], p: usize) -> f32 {
    debug_assert!(p < run.len());
    // SAFETY: `micro` asserts each run has `rows` elements, and `p` counts up from 0 below `rows`.
    read(unsafe { *run.get_unchecked(p) })
}

#[inline(always)]
fn micro<const FUSED: bool, const ROWS: usize, const WIDTH: usize>(
    scales: [&[Element]; ROWS],
    rows: usize,
    factors: impl Iterator<Item = [Element; WIDTH]>,
    out: &mut [Element],
    at: Block,
) {
    for run in scales {
        assert_eq!(run.len(), rows);
    }
    let mut block = [[0.0f32; WIDTH]; ROWS];
    if !at.fresh {
        for (r, row) in block.iter_mut().enumerate() {
            let mut source = [[0u8; 4]; WIDTH];
            source[..at.cols].copy_from_slice(&out[at.base + r * at.stride..][..at.cols]);
            *row = source.map(read);
        }
    }
    for (p, factor) in (0..rows).zip(factors) {
        let factor: [f32; WIDTH] = factor.map(read);
        for (row, run) in block.iter_mut().zip(&scales) {
            // A checked index here would keep a compare and a branch for each row of each product.
            let scale = at_unchecked(run, p);
            for (value, f) in row.iter_mut().zip(&factor) {
                *value = if FUSED { scale.mul_add(*f, *value) } else { *value + scale * *f };
            }
        }
    }
    for (r, row) in block.iter().enumerate() {
        let target = row.map(f32::to_le_bytes);
        out[at.base + r * at.stride..][..at.cols].copy_from_slice(&target[..at.cols]);
    }
}

/// The block kernels: `ROWS` rows by `VECTORS` vectors of eight, at once in registers. LLVM kept one
/// row of [`micro`]'s largest block on the stack, reading it back through failed store-forwards.
#[cfg(target_arch = "x86_64")]
macro_rules! block_kernel {
    ($name:ident, $features:literal, $step:path, $depth:expr) => {
        // Never inlined, as every copy of a kernel is large.
        #[inline(never)]
        #[target_feature(enable = $features)]
        #[allow(clippy::cast_ptr_alignment)] // Every access below tolerates any alignment.
        fn $name<const ROWS: usize, const VECTORS: usize, const MASKED: bool, const STRIP: bool>(
            scales: ScaleRows<'_>,
            factors: FactorRows<'_>,
            out: &mut [Element],
            at: Block,
        ) {
            use std::arch::x86_64::{
                __m256, _mm256_loadu_ps, _mm256_maskload_ps, _mm256_maskstore_ps, _mm256_set1_ps, _mm256_setzero_ps,
                _mm256_storeu_ps,
            };
            const UNROLL: usize = 4;
            // A `depth` other than zero is the only one this copy computes: known while compiling, its
            // products need no count.
            let rows = if $depth > 0 { $depth } else { scales.rows };
            assert!(rows == scales.rows);
            let width = VECTORS * 8;
            let read = if MASKED { at.cols } else { width };
            assert!(at.cols + 8 > width && at.cols <= width);
            // Without `STRIP` the compiler keeps no count of blocks or groups, which costs a single short
            // block a lot. With it one call computes many, as its checks cost as much as a short block.
            let (blocks, advance) = if STRIP { (factors.blocks, factors.advance) } else { (1, 0) };
            let groups = if STRIP { scales.groups } else { 1 };
            assert!(STRIP || (factors.blocks == 1 && scales.groups == 1));
            assert!(groups >= 1);
            let lines = groups.saturating_mul(ROWS) - 1;
            assert!(lines.saturating_mul(scales.step).saturating_add(rows) <= scales.elements.len());
            // Only a lone block may be narrower than a whole one.
            assert!(blocks == 1 || (blocks > 1 && at.cols == width));
            let past = (blocks - 1).saturating_mul(advance);
            assert!(rows == 0 || past.saturating_add((rows - 1) * factors.step + read) <= factors.elements.len());
            assert!(
                (blocks - 1)
                    .saturating_mul(width)
                    .saturating_add(lines.saturating_mul(at.stride))
                    .saturating_add(at.base + at.cols)
                    <= out.len()
            );
            let first = out[at.base..].as_mut_ptr().cast::<f32>();
            let a = scales.elements.as_ptr().cast::<f32>();
            let last = VECTORS - 1;
            let whole = at.cols == width;
            let mask = lane_mask(at.cols - last * 8);
            // SAFETY: the assertions put `groups` times `ROWS` rows of `cols` elements, `stride` apart,
            // inside `out`, for each of `blocks` blocks `width` apart, whose factors start `advance`
            // apart, and put `rows` rows of factors, `step` apart, inside `elements`, and for each row of
            // output `rows` scales, its first `step` after the row before's. Only the last vector can
            // reach past `cols`, and there the mask keeps every access to `out`, and with `MASKED` every
            // read of a factor, from touching those lanes. Every access tolerates any alignment, and x86
            // is little-endian, so these are the f32s `read` would give. `f` only leaves `elements` after the last row of them.
            unsafe {
                let offsets: [usize; ROWS] = std::array::from_fn(|r| r * scales.step);
                for group in 0..groups {
                    let row = a.add(group * ROWS * scales.step);
                    let s: [*const f32; ROWS] = std::array::from_fn(|r| opaque(row.add(offsets[r])));
                    for index in 0..blocks {
                        let s = if $depth > 0 && VECTORS == 3 { s.map(pinned) } else { s };
                        let base = first.add(group * ROWS * at.stride + index * width);
                        let target = |r: usize, v: usize| base.add(r * at.stride + v * 8);
                        let mut block = [[_mm256_setzero_ps(); VECTORS]; ROWS];
                        if !at.fresh {
                            for (r, row) in block.iter_mut().enumerate() {
                                for (v, sums) in row.iter_mut().enumerate() {
                                    *sums = if v < last || whole {
                                        _mm256_loadu_ps(target(r, v))
                                    } else {
                                        _mm256_maskload_ps(target(r, v), mask)
                                    };
                                }
                            }
                        }
                        let mut f = factors.elements.as_ptr().cast::<f32>().wrapping_add(index * advance);
                        let load = |f: *const f32| -> [__m256; VECTORS] {
                            std::array::from_fn(|v| {
                                if MASKED && v == last {
                                    _mm256_maskload_ps(f.add(v * 8), mask)
                                } else {
                                    _mm256_loadu_ps(f.add(v * 8))
                                }
                            })
                        };
                        macro_rules! product {
                            ($p:expr) => {
                                let factor = load(f);
                                for r in 0..ROWS {
                                    let x = _mm256_set1_ps(s[r].add($p).read_unaligned());
                                    for v in 0..VECTORS {
                                        block[r][v] = $step(x, factor[v], block[r][v]);
                                    }
                                }
                                f = f.wrapping_add(factors.step);
                            };
                        }
                        let mut p = 0;
                        while p + UNROLL <= rows {
                            product!(p);
                            product!(p + 1);
                            product!(p + 2);
                            product!(p + 3);
                            p += UNROLL;
                        }
                        while p < rows {
                            product!(p);
                            p += 1;
                        }
                        for (r, row) in block.iter().enumerate() {
                            for (v, sums) in row.iter().enumerate() {
                                if v < last || whole {
                                    _mm256_storeu_ps(target(r, v), *sums);
                                } else {
                                    _mm256_maskstore_ps(target(r, v), mask, *sums);
                                }
                            }
                        }
                    }
                }
            }
        }
    };
}
/// The same pointer, from nowhere the compiler can see. Otherwise it finds that the rows of scales are
/// evenly spaced, and rebuilds their addresses from one register every iteration.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn opaque(pointer: *const f32) -> *const f32 {
    let mut same = pointer;
    // SAFETY: there are no instructions, so nothing changes.
    unsafe { std::arch::asm!("/* {} */", inlateout(reg) same, options(pure, readonly, nostack, preserves_flags)) };
    same
}
/// [`opaque`] where the compiler can't move it either: once per block, it keeps the broadcasts of a
/// kernel compiled for its depth inside the block. Otherwise they're the same for every block of a strip,
/// and the compiler makes them all before the first and keeps them on the stack. That repays a strip of
/// blocks two vectors wide, 4 to 6% at 200x8x32 and 64x4x64, but a kernel three vectors wide computes a
/// single block, and pays 9 to 15% at 1000x8x24 and 1000x4x24.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pinned(pointer: *const f32) -> *const f32 {
    let mut same = pointer;
    // SAFETY: there are no instructions, so nothing changes.
    unsafe { std::arch::asm!("/* {} */", inlateout(reg) same, options(readonly, nostack, preserves_flags)) };
    same
}
/// The first `lanes` of eight.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn lane_mask(lanes: usize) -> std::arch::x86_64::__m256i {
    // Read from a table: every kernel call needs one, and computing it costs a short block's arithmetic.
    const WINDOW: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
    let window = &WINDOW[8 - lanes..][..8];
    // SAFETY: thirty-two bytes, read without an alignment requirement.
    unsafe { std::arch::x86_64::_mm256_loadu_si256(window.as_ptr().cast()) }
}
/// Rows of factors, `step` elements apart: adjacent when packed, a column block of `b` when not.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct FactorRows<'a> {
    elements: &'a [Element],
    step: usize,
    /// How many column blocks, and the elements from one's first row to the next's.
    blocks: usize,
    advance: usize,
}
/// The scales of `groups` row groups: for each output row a run of `rows`, starting `step` after the
/// one before.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct ScaleRows<'a> {
    elements: &'a [Element],
    step: usize,
    rows: usize,
    groups: usize,
}
/// Calls a kernel on a strip of two blocks with too few factors or too little output for the second.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn short_strip_reaches_the_kernel(factors: usize, output: usize) {
    let scale = [[0u8; 4]; 12];
    let scales = ScaleRows { elements: &scale, step: 2, rows: 2, groups: 1 };
    let (elements, mut out) = (vec![[0u8; 4]; factors], vec![[0u8; 4]; output]);
    let at = Block { base: 0, stride: 32, cols: 16, fresh: false };
    let factors = FactorRows { elements: &elements, step: 32, blocks: 2, advance: 16 };
    // SAFETY: the caller confirmed these features. A call the kernel doesn't refuse is within bounds.
    unsafe { fused_block::<6, 2, false, true>(scales, factors, &mut out, at) };
}
/// Calls a kernel on two row groups with too few scales or too little output for the second.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn short_groups_reach_the_kernel(scales: usize, output: usize) {
    let (scales, mut out) = (vec![[0u8; 4]; scales], vec![[0u8; 4]; output]);
    let scales = ScaleRows { elements: &scales, step: 3, rows: 2, groups: 2 };
    let elements = [[0u8; 4]; 32];
    let at = Block { base: 0, stride: 16, cols: 16, fresh: false };
    let factors = FactorRows { elements: &elements, step: 16, blocks: 1, advance: 0 };
    // SAFETY: the caller confirmed these features. A call the kernel doesn't refuse is within bounds.
    unsafe { fused_block::<6, 2, false, true>(scales, factors, &mut out, at) };
}
/// Calls a kernel with one row of factors too few, which no caller does: its bounds must hold anyway.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn short_factors_reach_the_kernel() {
    let scale = [[0u8; 4]; 12];
    let scales = ScaleRows { elements: &scale, step: 2, rows: 2, groups: 1 };
    let elements = [[0u8; 4]; 16];
    let mut out = [[0u8; 4]; 96];
    let at = Block { base: 0, stride: 16, cols: 16, fresh: false };
    let factors = FactorRows { elements: &elements, step: 16, blocks: 1, advance: 0 };
    // SAFETY: the caller confirmed these features, and the kernel's assertion stops it before it reads.
    unsafe { fused_block::<6, 2, false, false>(scales, factors, &mut out, at) };
}
/// One rounding per product and sum.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn fused_step(
    scale: std::arch::x86_64::__m256,
    factor: std::arch::x86_64::__m256,
    sum: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    std::arch::x86_64::_mm256_fmadd_ps(scale, factor, sum)
}
/// A rounding for the product and another for the sum, with no contraction: intrinsics are exact.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn strict_step(
    scale: std::arch::x86_64::__m256,
    factor: std::arch::x86_64::__m256,
    sum: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_mul_ps};
    _mm256_add_ps(sum, _mm256_mul_ps(scale, factor))
}
#[cfg(target_arch = "x86_64")]
block_kernel!(fused_block, "avx2,fma", fused_step, 0);
// Fused strips of whole blocks for passes 32, 64, 128 and 256 deep, the last a whole `K_BLOCK`: 1 to 4%
// fewer cycles there, 32 square and 1024 square included. A copy for 16 cost 16 square 14%. Copies for
// 4, 8 and 16 deep serve only strips of four groups or more, where a block's setup costs about as much as
// its products: 5 to 20% fewer cycles, 200x8x32, 64x4x64 and 1000x4x16 among them.
#[cfg(target_arch = "x86_64")]
block_kernel!(fused_block4, "avx2,fma", fused_step, 4);
#[cfg(target_arch = "x86_64")]
block_kernel!(fused_block8, "avx2,fma", fused_step, 8);
#[cfg(target_arch = "x86_64")]
block_kernel!(fused_block16, "avx2,fma", fused_step, 16);
#[cfg(target_arch = "x86_64")]
block_kernel!(fused_block32, "avx2,fma", fused_step, 32);
#[cfg(target_arch = "x86_64")]
block_kernel!(fused_block64, "avx2,fma", fused_step, 64);
#[cfg(target_arch = "x86_64")]
block_kernel!(fused_block128, "avx2,fma", fused_step, 128);
#[cfg(target_arch = "x86_64")]
block_kernel!(fused_block256, "avx2,fma", fused_step, 256);
#[cfg(target_arch = "x86_64")]
block_kernel!(strict_block, "avx2", strict_step, 0);

/// Groups of four rows across whole blocks of 24 columns, fused, their sums starting at +0, with the
/// registers chosen by hand: twelve sums, three vectors of factors and one broadcast fill all sixteen,
/// where the compiler spills a sum. Every group runs one block before the next block starts, so the
/// block's factors stay near. The same multiply-adds in the same order: the same bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines)] // The asm is the kernel: one line per instruction, as with `fused_held`.
fn fused_fours_wide(scales: ScaleRows<'_>, factors: FactorRows<'_>, out: &mut [Element], at: Block) {
    const ROWS: usize = 4;
    let ScaleRows { rows, groups, step, .. } = scales;
    let FactorRows { blocks, advance, .. } = factors;
    assert!(rows > 0 && groups > 0 && blocks > 0 && at.fresh && at.cols == WIDE);
    let lines = groups * ROWS - 1;
    assert!(lines.saturating_mul(step).saturating_add(rows) <= scales.elements.len());
    let past = (blocks - 1).saturating_mul(advance);
    assert!(past.saturating_add((rows - 1) * factors.step + WIDE) <= factors.elements.len());
    let last = (blocks - 1).saturating_mul(WIDE).saturating_add(lines.saturating_mul(at.stride));
    assert!(last.saturating_add(at.base + WIDE) <= out.len());
    let first = out[at.base..].as_mut_ptr();
    // The asm's own: blocks left, groups, rows, the first scale and the advance in bytes.
    let mut state = [blocks, groups, rows, scales.elements.as_ptr() as usize, advance * 4];
    // SAFETY: the assertions put every row of scales, `rows` long and `step` apart, inside `elements`;
    // each block's `rows` rows of 24 factors, `step` apart and `advance` after the block before, inside
    // theirs; and each block's groups of four rows of 24 sums, `stride` apart and 24 after the block
    // before, inside `out`. Steps are in elements, made bytes here. The features were confirmed
    // by whoever set `vectors`, as for every kernel here.
    unsafe {
        std::arch::asm!(
            "5:",
            "mov {ag}, [{st} + 24]",
            "mov {o}, {ob}",
            "mov {gi}, [{st} + 8]",
            "2:",
            "vxorps ymm0, ymm0, ymm0",
            "vxorps ymm1, ymm1, ymm1",
            "vxorps ymm2, ymm2, ymm2",
            "vxorps ymm3, ymm3, ymm3",
            "vxorps ymm4, ymm4, ymm4",
            "vxorps ymm5, ymm5, ymm5",
            "vxorps ymm6, ymm6, ymm6",
            "vxorps ymm7, ymm7, ymm7",
            "vxorps ymm8, ymm8, ymm8",
            "vxorps ymm9, ymm9, ymm9",
            "vxorps ymm10, ymm10, ymm10",
            "vxorps ymm11, ymm11, ymm11",
            "mov {pa}, {ag}",
            "lea {pa3}, [{ag} + {s} * 2]",
            "add {pa3}, {s}",
            "mov {pb}, {b}",
            "mov {cnt}, [{st} + 16]",
            "3:",
            "vmovups ymm12, [{pb}]",
            "vmovups ymm13, [{pb} + 32]",
            "vmovups ymm14, [{pb} + 64]",
            "vbroadcastss ymm15, [{pa}]",
            "vfmadd231ps ymm0, ymm15, ymm12",
            "vfmadd231ps ymm1, ymm15, ymm13",
            "vfmadd231ps ymm2, ymm15, ymm14",
            "vbroadcastss ymm15, [{pa} + {s}]",
            "vfmadd231ps ymm3, ymm15, ymm12",
            "vfmadd231ps ymm4, ymm15, ymm13",
            "vfmadd231ps ymm5, ymm15, ymm14",
            "vbroadcastss ymm15, [{pa} + {s} * 2]",
            "vfmadd231ps ymm6, ymm15, ymm12",
            "vfmadd231ps ymm7, ymm15, ymm13",
            "vfmadd231ps ymm8, ymm15, ymm14",
            "vbroadcastss ymm15, [{pa3}]",
            "vfmadd231ps ymm9, ymm15, ymm12",
            "vfmadd231ps ymm10, ymm15, ymm13",
            "vfmadd231ps ymm11, ymm15, ymm14",
            "add {pa}, 4",
            "add {pa3}, 4",
            "add {pb}, {bs}",
            "dec {cnt}",
            "jnz 3b",
            "vmovups [{o}], ymm0",
            "vmovups [{o} + 32], ymm1",
            "vmovups [{o} + 64], ymm2",
            "vmovups [{o} + {os}], ymm3",
            "vmovups [{o} + {os} + 32], ymm4",
            "vmovups [{o} + {os} + 64], ymm5",
            "vmovups [{o} + {os} * 2], ymm6",
            "vmovups [{o} + {os} * 2 + 32], ymm7",
            "vmovups [{o} + {os} * 2 + 64], ymm8",
            "lea {pa3}, [{o} + {os} * 2]",
            "add {pa3}, {os}",
            "vmovups [{pa3}], ymm9",
            "vmovups [{pa3} + 32], ymm10",
            "vmovups [{pa3} + 64], ymm11",
            "lea {ag}, [{ag} + {s} * 4]",
            "lea {o}, [{o} + {os} * 4]",
            "dec {gi}",
            "jnz 2b",
            "add {ob}, 96",
            "add {b}, [{st} + 32]",
            "dec qword ptr [{st}]",
            "jnz 5b",
            ob = inout(reg) first => _,
            b = inout(reg) factors.elements.as_ptr() => _,
            st = in(reg) state.as_mut_ptr(),
            ag = out(reg) _,
            o = out(reg) _,
            gi = out(reg) _,
            s = in(reg) step * 4,
            bs = in(reg) factors.step * 4,
            os = in(reg) at.stride * 4,
            pa = out(reg) _,
            pa3 = out(reg) _,
            pb = out(reg) _,
            cnt = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

/// What an asm kernel is told besides where its operands lie: sizes of steps in bytes and counts, each
/// kernel's own.
#[cfg(target_arch = "x86_64")]
type Steps = [usize; 18];
/// Steps that begin with `head`; the rest are zeros.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn steps<const N: usize>(head: [usize; N]) -> Steps {
    let mut steps = [0; 18];
    steps[..N].copy_from_slice(&head);
    steps
}
/// An asm kernel.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    BroadFour,
    BroadEight,
    BroadSixteen,
    BroadAny,
    BroadFourFar,
    BroadOne,
    BroadTwo,
    BroadThree,
    BroadOneFar,
    BroadTwoFar,
    BroadThreeFar,
    Tall,
    Wide,
    Narrow,
}
/// One call of an asm kernel: the elements from the start of the scales, of the factors and of the sums
/// to the first it reads and writes, and its steps.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Call {
    kernel: Kernel,
    at: [usize; 3],
    steps: Steps,
}
#[cfg(target_arch = "x86_64")]
impl Call {
    /// # Safety
    /// `avx2` and `fma` are available, and every block this call's steps lead to from these starts has its
    /// scales and factors readable and its sums writable.
    #[inline(always)]
    unsafe fn run(&self, a: *const Element, b: *const Element, o: *mut Element) {
        let [scales, factors, sums] = self.at;
        // SAFETY: the caller's.
        unsafe {
            let (a, b, o) = (a.add(scales), b.add(factors), o.add(sums));
            match self.kernel {
                Kernel::BroadFour => broad_four(a, b, o, &self.steps),
                Kernel::BroadEight => broad_eight(a, b, o, &self.steps),
                Kernel::BroadSixteen => broad_sixteen(a, b, o, &self.steps),
                Kernel::BroadAny => broad_any(a, b, o, &self.steps),
                Kernel::BroadFourFar => broad_four_far(a, b, o, &self.steps),
                Kernel::BroadOne => broad_deep_one(a, b, o, &self.steps),
                Kernel::BroadTwo => broad_deep_two(a, b, o, &self.steps),
                Kernel::BroadThree => broad_deep_three(a, b, o, &self.steps),
                Kernel::BroadOneFar => broad_deep_one_far(a, b, o, &self.steps),
                Kernel::BroadTwoFar => broad_deep_two_far(a, b, o, &self.steps),
                Kernel::BroadThreeFar => broad_deep_three_far(a, b, o, &self.steps),
                Kernel::Tall => tall_asm(a, b, o, &self.steps),
                Kernel::Wide => wide_asm(a, b, o, &self.steps),
                Kernel::Narrow => narrow_asm(a, b, o, &self.steps),
            }
        }
    }
}
/// The rows an asm kernel computes, in elements: `m` rows of `rows` scales, each `step` after the one
/// before; for each of `blocks` column blocks `rows` rows of factors `factor_step` apart, a block's first
/// `advance` after the one before's; and rows of sums `stride` apart.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Extent {
    m: usize,
    rows: usize,
    step: usize,
    factor_step: usize,
    advance: usize,
    blocks: usize,
    stride: usize,
}
#[cfg(target_arch = "x86_64")]
impl Extent {
    /// Refuses rows whose blocks of `width` columns reach past this many scales, factors or sums, the
    /// first sum being at `base`.
    #[inline(always)]
    fn check(&self, width: usize, scales: usize, factors: usize, sums: usize, base: usize) {
        let Self { m, rows, step, factor_step, advance, blocks, stride } = *self;
        assert!(rows > 0 && m > 0 && blocks > 0);
        assert!((m - 1).saturating_mul(step).saturating_add(rows) <= scales);
        let past = (blocks - 1).saturating_mul(advance).saturating_add((rows - 1).saturating_mul(factor_step));
        assert!(past.saturating_add(width) <= factors);
        let last = (blocks - 1).saturating_mul(width).saturating_add((m - 1).saturating_mul(stride));
        assert!(last.saturating_add(base).saturating_add(width) <= sums);
    }
}

/// One product of a kernel that walks down a block: its vectors of factors from `$b`, each into a
/// register, then each row's scale, `$at` bytes along the row, into the row's sums.
#[cfg(target_arch = "x86_64")]
macro_rules! block_product {
    ($at:literal, $b:literal, [$(($factor:literal, $from:literal)),+], [$(($row:literal, $scale:literal, [$(($sum:literal, $by:literal)),+])),+]) => {
        concat!(
            $("vmovups ymm", $factor, ", [", $b, $from, "]\n",)+
            $(
                "vbroadcastss ymm", $scale, ", [", $row, " + ", $at, "]\n",
                $("vfmadd231ps ymm", $sum, ", ymm", $scale, ", ymm", $by, "\n",)+
            )+
        )
    };
}
/// Four products of such a kernel, at those bytes along the rows, and the factors moved past them.
#[cfg(target_arch = "x86_64")]
macro_rules! block_four {
    ($first:literal, $second:literal, $third:literal, $fourth:literal, $factors:tt, $rows:tt) => {
        concat!(
            block_product!($first, "{pk}", $factors, $rows),
            block_product!($second, "{pk} + {bs}", $factors, $rows),
            block_product!($third, "{pk} + {bs}*2", $factors, $rows),
            block_product!($fourth, "{pk} + {bs3}", $factors, $rows),
            "lea {pk}, [{pk} + {bs}*4]\n",
        )
    };
}
/// The asm of such a kernel for every group of one size: `steps` counts them `$count` bytes in, and their
/// labels start with `$t`. `$factors` is each vector of factors: its register and where it is in a row.
/// Each row is where its scales are, where its sums go, the register its scale is broadcast to, and
/// its sums: each one's register, its factors' and where it goes in the row. The products come eight to
/// a turn of the loop, then four if there are four, then one to a turn. `a3` is the fourth row of scales,
/// then of sums.
#[cfg(target_arch = "x86_64")]
macro_rules! block_groups_of {
    ($t:literal, $count:literal, [$(($factor:literal, $from:literal)),+], [$(($row:literal, $out:literal, $scale:literal, [$(($sum:literal, $by:literal, $to:literal)),+])),+]) => {
        concat!(
            "mov {n}, [{st} + ", $count, "]\n",
            "test {n}, {n}\n",
            "jz ", $t, "9f\n",
            "push {n}\n",
            ".p2align 5\n",
            $t, "0:\n",
            $($("vxorps ymm", $sum, ", ymm", $sum, ", ymm", $sum, "\n",)+)+
            "lea {a3}, [{ag} + {s}*2]\n",
            "add {a3}, {s}\n",
            "mov {n}, [{st} + 48]\n",
            "test {n}, {n}\n",
            "jz ", $t, "2f\n",
            $t, "1:\n",
            block_four!("0", "4", "8", "12", [$(($factor, $from)),+], [$(($row, $scale, [$(($sum, $by)),+])),+]),
            block_four!("16", "20", "24", "28", [$(($factor, $from)),+], [$(($row, $scale, [$(($sum, $by)),+])),+]),
            "add {ag}, 32\n",
            "add {a3}, 32\n",
            "dec {n}\n",
            "jnz ", $t, "1b\n",
            $t, "2:\n",
            "mov {n}, [{st} + 56]\n",
            "test {n}, 4\n",
            "jz ", $t, "3f\n",
            block_four!("0", "4", "8", "12", [$(($factor, $from)),+], [$(($row, $scale, [$(($sum, $by)),+])),+]),
            "add {ag}, 16\n",
            "add {a3}, 16\n",
            $t, "3:\n",
            "and {n}, 3\n",
            "jz ", $t, "5f\n",
            $t, "4:\n",
            block_product!("0", "{pk}", [$(($factor, $from)),+], [$(($row, $scale, [$(($sum, $by)),+])),+]),
            "add {pk}, {bs}\n",
            "add {ag}, 4\n",
            "add {a3}, 4\n",
            "dec {n}\n",
            "jnz ", $t, "4b\n",
            $t, "5:\n",
            "lea {a3}, [{o} + {os}*2]\n",
            "add {a3}, {os}\n",
            $($("vmovups [", $out, $to, "], ymm", $sum, "\n",)+)+
            "add {ag}, {da}\n",
            "add {pk}, {db}\n",
            "add {o}, {d}\n",
            "dec qword ptr [rsp]\n",
            "jnz ", $t, "0b\n",
            "pop {n}\n",
            $t, "9:\n",
        )
    };
}
/// Columns of a block three vectors wide, for the kernel that walks down one.
#[cfg(target_arch = "x86_64")]
const WIDE_DOWN: usize = 24;
/// Every row of a fresh fused pass down one block of 24 columns, in groups of four rows, then of three
/// and of two, as many of each as `steps` says: up to twelve sums, three vectors of factors and one
/// broadcast fill the sixteen registers, chosen by hand. The same multiply-adds in the same order: the
/// same bits.
///
/// # Safety
/// `avx2` and `fma` are available. `steps` is as for [`tall_asm`], for groups of four rows, with the
/// groups of four, three and two rows last. Every row they lead to has its scales and factors readable
/// and its sums writable.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn wide_asm(a: *const Element, b: *const Element, o: *mut Element, steps: &Steps) {
    let [s, bs, os, da, db, d, ..] = *steps;
    // SAFETY: the caller's.
    unsafe {
        std::arch::asm!(
            "lea {bs3}, [{bs} + {bs}*2]",
            block_groups_of!("2", "80", [("12", ""), ("13", " + 32"), ("14", " + 64")], [
                ("{ag}", "{o}", "15", [("0", "12", ""), ("1", "13", " + 32"), ("2", "14", " + 64")]),
                ("{ag} + {s}", "{o} + {os}", "15", [("3", "12", ""), ("4", "13", " + 32"), ("5", "14", " + 64")]),
                ("{ag} + {s}*2", "{o} + {os}*2", "15", [("6", "12", ""), ("7", "13", " + 32"), ("8", "14", " + 64")]),
                ("{a3}", "{a3}", "15", [("9", "12", ""), ("10", "13", " + 32"), ("11", "14", " + 64")])
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            block_groups_of!("3", "88", [("12", ""), ("13", " + 32"), ("14", " + 64")], [
                ("{ag}", "{o}", "15", [("0", "12", ""), ("1", "13", " + 32"), ("2", "14", " + 64")]),
                ("{ag} + {s}", "{o} + {os}", "15", [("3", "12", ""), ("4", "13", " + 32"), ("5", "14", " + 64")]),
                ("{ag} + {s}*2", "{o} + {os}*2", "15", [("6", "12", ""), ("7", "13", " + 32"), ("8", "14", " + 64")])
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            block_groups_of!("4", "96", [("12", ""), ("13", " + 32"), ("14", " + 64")], [
                ("{ag}", "{o}", "15", [("0", "12", ""), ("1", "13", " + 32"), ("2", "14", " + 64")]),
                ("{ag} + {s}", "{o} + {os}", "15", [("3", "12", ""), ("4", "13", " + 32"), ("5", "14", " + 64")])
            ]),
            "vzeroupper",
            st = in(reg) steps.as_ptr(),
            ag = inout(reg) a => _,
            a3 = out(reg) _,
            s = in(reg) s,
            pk = inout(reg) b => _,
            bs = in(reg) bs,
            bs3 = out(reg) _,
            o = inout(reg) o => _,
            os = in(reg) os,
            n = out(reg) _,
            da = inout(reg) da => _,
            db = in(reg) db,
            d = inout(reg) d => _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        );
    }
}
/// One product of the kernel one vector wide: its factors into a register, then each row's scale, `$at`
/// bytes along the row, into the row's sum.
#[cfg(target_arch = "x86_64")]
macro_rules! narrow_product {
    ($at:literal, $b:literal, [$(($row:literal, $sum:literal, $scale:literal)),+]) => {
        concat!(
            "vmovups ymm8, [", $b, "]\n",
            $(
                "vbroadcastss ymm", $scale, ", [", $row, " + ", $at, "]\n",
                "vfmadd231ps ymm", $sum, ", ymm", $scale, ", ymm8\n",
            )+
        )
    };
}
/// Four products of that kernel, at those bytes along the rows, and the factors moved past them.
#[cfg(target_arch = "x86_64")]
macro_rules! narrow_four {
    ($first:literal, $second:literal, $third:literal, $fourth:literal, $rows:tt) => {
        concat!(
            narrow_product!($first, "{pk}", $rows),
            narrow_product!($second, "{pk} + {bs}", $rows),
            narrow_product!($third, "{pk} + {bs}*2", $rows),
            narrow_product!($fourth, "{pk} + {bs3}", $rows),
            "lea {pk}, [{pk} + {bs}*4]\n",
        )
    };
}
/// [`block_groups_of`] for the kernel one vector wide: each row is where its scales are, where its sum
/// goes, its sum's register and its broadcast's. `a6` is the seventh row, as `a3` is the fourth, and
/// what the factors step back by comes from `steps`, for want of a register.
#[cfg(target_arch = "x86_64")]
macro_rules! narrow_groups_of {
    ($t:literal, $count:literal, [$(($row:literal, $out:literal, $sum:literal, $scale:literal)),+]) => {
        concat!(
            "mov {n}, [{st} + ", $count, "]\n",
            "test {n}, {n}\n",
            "jz ", $t, "9f\n",
            "push {n}\n",
            ".p2align 5\n",
            $t, "0:\n",
            $("vxorps ymm", $sum, ", ymm", $sum, ", ymm", $sum, "\n",)+
            "lea {a3}, [{ag} + {s}*2]\n",
            "add {a3}, {s}\n",
            "lea {a6}, [{a3} + {s}*2]\n",
            "add {a6}, {s}\n",
            "mov {n}, [{st} + 48]\n",
            "test {n}, {n}\n",
            "jz ", $t, "2f\n",
            $t, "1:\n",
            narrow_four!("0", "4", "8", "12", [$(($row, $sum, $scale)),+]),
            narrow_four!("16", "20", "24", "28", [$(($row, $sum, $scale)),+]),
            "add {ag}, 32\n",
            "add {a3}, 32\n",
            "add {a6}, 32\n",
            "dec {n}\n",
            "jnz ", $t, "1b\n",
            $t, "2:\n",
            "mov {n}, [{st} + 56]\n",
            "test {n}, 4\n",
            "jz ", $t, "3f\n",
            narrow_four!("0", "4", "8", "12", [$(($row, $sum, $scale)),+]),
            "add {ag}, 16\n",
            "add {a3}, 16\n",
            "add {a6}, 16\n",
            $t, "3:\n",
            "and {n}, 3\n",
            "jz ", $t, "5f\n",
            $t, "4:\n",
            narrow_product!("0", "{pk}", [$(($row, $sum, $scale)),+]),
            "add {pk}, {bs}\n",
            "add {ag}, 4\n",
            "add {a3}, 4\n",
            "add {a6}, 4\n",
            "dec {n}\n",
            "jnz ", $t, "4b\n",
            $t, "5:\n",
            "lea {a3}, [{o} + {os}*2]\n",
            "add {a3}, {os}\n",
            "lea {a6}, [{a3} + {os}*2]\n",
            "add {a6}, {os}\n",
            $("vmovups [", $out, "], ymm", $sum, "\n",)+
            "add {ag}, {da}\n",
            "add {pk}, [{st} + 32]\n",
            "add {o}, {d}\n",
            "dec qword ptr [rsp]\n",
            "jnz ", $t, "0b\n",
            "pop {n}\n",
            $t, "9:\n",
        )
    };
}
/// Columns of a block one vector wide.
#[cfg(target_arch = "x86_64")]
const NARROW: usize = 8;
/// Every row of a fresh fused pass down one block of 8 columns, in groups of eight rows, then of seven
/// and so on down to one, as many of each as `steps` says: eight sums are as many as the multipliers
/// keep up with, each waiting four cycles for the one before. The same multiply-adds in the same order:
/// the same bits.
///
/// # Safety
/// `avx2` and `fma` are available. `steps` is as for [`tall_asm`], for groups of eight rows, with the
/// groups of eight rows down to one last. Every row they lead to has its scales and factors readable
/// and its sums writable.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn narrow_asm(a: *const Element, b: *const Element, o: *mut Element, steps: &Steps) {
    let [s, bs, os, da, _, d, ..] = *steps;
    // SAFETY: the caller's.
    unsafe {
        std::arch::asm!(
            "lea {bs3}, [{bs} + {bs}*2]",
            narrow_groups_of!("2", "80", [
                ("{ag}", "{o}", "0", "9"),
                ("{ag} + {s}", "{o} + {os}", "1", "10"),
                ("{ag} + {s}*2", "{o} + {os}*2", "2", "11"),
                ("{a3}", "{a3}", "3", "12"),
                ("{a3} + {s}", "{a3} + {os}", "4", "13"),
                ("{a3} + {s}*2", "{a3} + {os}*2", "5", "14"),
                ("{a6}", "{a6}", "6", "15"),
                ("{a6} + {s}", "{a6} + {os}", "7", "9")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            narrow_groups_of!("3", "88", [
                ("{ag}", "{o}", "0", "9"),
                ("{ag} + {s}", "{o} + {os}", "1", "10"),
                ("{ag} + {s}*2", "{o} + {os}*2", "2", "11"),
                ("{a3}", "{a3}", "3", "12"),
                ("{a3} + {s}", "{a3} + {os}", "4", "13"),
                ("{a3} + {s}*2", "{a3} + {os}*2", "5", "14"),
                ("{a6}", "{a6}", "6", "15")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            narrow_groups_of!("4", "96", [
                ("{ag}", "{o}", "0", "9"),
                ("{ag} + {s}", "{o} + {os}", "1", "10"),
                ("{ag} + {s}*2", "{o} + {os}*2", "2", "11"),
                ("{a3}", "{a3}", "3", "12"),
                ("{a3} + {s}", "{a3} + {os}", "4", "13"),
                ("{a3} + {s}*2", "{a3} + {os}*2", "5", "14")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            narrow_groups_of!("5", "104", [
                ("{ag}", "{o}", "0", "9"),
                ("{ag} + {s}", "{o} + {os}", "1", "10"),
                ("{ag} + {s}*2", "{o} + {os}*2", "2", "11"),
                ("{a3}", "{a3}", "3", "12"),
                ("{a3} + {s}", "{a3} + {os}", "4", "13")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            narrow_groups_of!("6", "112", [
                ("{ag}", "{o}", "0", "9"),
                ("{ag} + {s}", "{o} + {os}", "1", "10"),
                ("{ag} + {s}*2", "{o} + {os}*2", "2", "11"),
                ("{a3}", "{a3}", "3", "12")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            narrow_groups_of!("7", "120", [
                ("{ag}", "{o}", "0", "9"),
                ("{ag} + {s}", "{o} + {os}", "1", "10"),
                ("{ag} + {s}*2", "{o} + {os}*2", "2", "11")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            narrow_groups_of!("8", "128", [
                ("{ag}", "{o}", "0", "9"),
                ("{ag} + {s}", "{o} + {os}", "1", "10")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            narrow_groups_of!("9", "136", [
                ("{ag}", "{o}", "0", "9")
            ]),
            "vzeroupper",
            st = in(reg) steps.as_ptr(),
            ag = inout(reg) a => _,
            a3 = out(reg) _,
            a6 = out(reg) _,
            s = in(reg) s,
            pk = inout(reg) b => _,
            bs = in(reg) bs,
            bs3 = out(reg) _,
            o = inout(reg) o => _,
            os = in(reg) os,
            n = out(reg) _,
            da = inout(reg) da => _,
            d = inout(reg) d => _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        );
    }
}
/// The call of a kernel that walks down one block `width` columns wide, for `rows` rows `depth` deep
/// whose scales, factors and sums are these elements apart: two rows or more unless the block is 8
/// columns. The rows go in as few groups as the kernel's largest allows, as even as they come: sizes
/// one apart at most.
#[cfg(target_arch = "x86_64")]
fn down_call(width: usize, rows: usize, depth: usize, [step, factor_step, stride]: [usize; 3]) -> Call {
    let (kernel, most) = match width {
        WIDE_DOWN => (Kernel::Wide, 4),
        TALL => (Kernel::Tall, 6),
        _ => (Kernel::Narrow, 8),
    };
    assert!(rows >= 2 || rows == 1 && width == NARROW);
    let (s, bs, os) = (step * 4, factor_step * 4, stride * 4);
    let (down, back) = ((most * s).wrapping_sub(depth * 4), 0usize.wrapping_sub(depth * bs));
    let mut steps = steps([s, bs, os, down, back, most * os, depth / 8, depth % 8, s, os]);
    let groups = rows.div_ceil(most);
    let size = rows / groups;
    let larger = rows - size * groups;
    steps[10 + most - size] = groups - larger;
    if larger > 0 {
        steps[9 + most - size] = larger;
    }
    Call { kernel, at: [0; 3], steps }
}
/// The blocks that cover `n` columns, eight or more: where each starts and how wide it is. They are as
/// few vectors as hold the columns, in blocks of 32 and 24 where those divide them and one of 16 or 8
/// where they don't; the last ends with the columns, over the one before where they are no whole number
/// of vectors: the same sums twice, to the bit.
#[cfg(target_arch = "x86_64")]
fn column_blocks(n: usize) -> Vec<(usize, usize)> {
    let vectors = n.div_ceil(8);
    let widths = match vectors {
        1 => vec![NARROW],
        2 if n < TALL => vec![NARROW, NARROW],
        2 => vec![TALL],
        3 if n < WIDE_DOWN => vec![TALL, NARROW],
        3 => vec![WIDE_DOWN],
        4 if n < BROAD => vec![TALL, TALL],
        5 => vec![WIDE_DOWN, TALL],
        _ => {
            let threes = 3 * vectors % 4;
            let mut widths = vec![BROAD; (vectors - 3 * threes) / 4];
            widths.resize(widths.len() + threes, WIDE_DOWN);
            widths
        }
    };
    let last = widths.len() - 1;
    let mut column = 0;
    widths
        .into_iter()
        .enumerate()
        .map(|(index, width)| {
            assert!(width <= n);
            let start = if index == last { n - width } else { column };
            column += width;
            (start, width)
        })
        .collect()
}
/// Most rows a plan's kernels walk down one block before the next, where there are several: with more,
/// their scales and sums leave the first-level cache between one block and the next.
#[cfg(target_arch = "x86_64")]
const STRETCH: usize = 48;

/// Columns of a block four vectors wide.
#[cfg(target_arch = "x86_64")]
const BROAD: usize = 32;
/// One product of a broad kernel for three rows: their broadcasts, and each of four vectors of factors
/// into three sums. `$at` is the product's place among the scales and `$b` the address of its factors.
#[cfg(target_arch = "x86_64")]
macro_rules! broad_three {
    ($at:literal, $b:literal) => {
        concat!(
            "vbroadcastss ymm12, [{ag} + ",
            $at,
            "]\n",
            "vbroadcastss ymm13, [{ag} + {s} + ",
            $at,
            "]\n",
            "vbroadcastss ymm14, [{ag} + {s}*2 + ",
            $at,
            "]\n",
            "vmovups ymm15, [",
            $b,
            "]\n",
            "vfmadd231ps ymm0, ymm12, ymm15\n",
            "vfmadd231ps ymm4, ymm13, ymm15\n",
            "vfmadd231ps ymm8, ymm14, ymm15\n",
            "vmovups ymm15, [",
            $b,
            " + 32]\n",
            "vfmadd231ps ymm1, ymm12, ymm15\n",
            "vfmadd231ps ymm5, ymm13, ymm15\n",
            "vfmadd231ps ymm9, ymm14, ymm15\n",
            "vmovups ymm15, [",
            $b,
            " + 64]\n",
            "vfmadd231ps ymm2, ymm12, ymm15\n",
            "vfmadd231ps ymm6, ymm13, ymm15\n",
            "vfmadd231ps ymm10, ymm14, ymm15\n",
            "vmovups ymm15, [",
            $b,
            " + 96]\n",
            "vfmadd231ps ymm3, ymm12, ymm15\n",
            "vfmadd231ps ymm7, ymm13, ymm15\n",
            "vfmadd231ps ymm11, ymm14, ymm15",
        )
    };
}
/// The lines the next group of three rows writes its sums to, asked for before this group's products:
/// its rows are the three after this group's, down a block or across the blocks alike. `n` is free here.
/// Sums that have left the first-level cache each wait on their line coming back before they are
/// stored, and a shallow product stores faster than the lines come: the store buffer fills and the
/// multipliers stop. Asked for a group ahead, the lines are there. Where the sums stay in the cache
/// the asking is eight instructions a group for nothing, several percent of a shallow product.
#[cfg(target_arch = "x86_64")]
macro_rules! broad_far {
    () => {
        concat!(
            "lea {n}, [{o} + {os}*2]\n",
            "prefetchw [{n} + {os}]\n",
            "prefetchw [{n} + {os} + 64]\n",
            "prefetchw [{o} + {os}*4]\n",
            "prefetchw [{o} + {os}*4 + 64]\n",
            "lea {n}, [{n} + {os}*2]\n",
            "prefetchw [{n} + {os}]\n",
            "prefetchw [{n} + {os} + 64]",
        )
    };
}
/// [`broad_three`] for two rows.
#[cfg(target_arch = "x86_64")]
macro_rules! broad_two {
    ($at:literal, $b:literal) => {
        concat!(
            "vbroadcastss ymm12, [{ag} + ",
            $at,
            "]\n",
            "vbroadcastss ymm13, [{ag} + {s} + ",
            $at,
            "]\n",
            "vmovups ymm15, [",
            $b,
            "]\n",
            "vfmadd231ps ymm0, ymm12, ymm15\n",
            "vfmadd231ps ymm4, ymm13, ymm15\n",
            "vmovups ymm15, [",
            $b,
            " + 32]\n",
            "vfmadd231ps ymm1, ymm12, ymm15\n",
            "vfmadd231ps ymm5, ymm13, ymm15\n",
            "vmovups ymm15, [",
            $b,
            " + 64]\n",
            "vfmadd231ps ymm2, ymm12, ymm15\n",
            "vfmadd231ps ymm6, ymm13, ymm15\n",
            "vmovups ymm15, [",
            $b,
            " + 96]\n",
            "vfmadd231ps ymm3, ymm12, ymm15\n",
            "vfmadd231ps ymm7, ymm13, ymm15",
        )
    };
}
/// The asm of a broad kernel around the products of one block of three rows and of one of two: `steps[8]`
/// blocks of three rows and then `steps[9]` of two, each `da`, `db` and `do` bytes after the one before in
/// the scales, the factors and the sums. Those steps are the caller's, so one kernel walks down a
/// block's groups or across a group's blocks, and they sit in registers: added from memory they cost each
/// block three cycles. The groups of two take `steps[10]` and `steps[11]` off `da` and `do` first.
/// All of that happens `steps[12]` times, the scales, the factors and the sums moving on by `steps[13]`,
/// `steps[14]` and `steps[15]` bytes between: every group's blocks in one call, where one call would
/// otherwise go across each group's.
#[cfg(target_arch = "x86_64")]
macro_rules! broad_asm {
    ($name:ident, $steps:ident, [$($three:expr),+ $(,)?], [$($two:expr),+ $(,)?], [$($operands:tt)*]) => {
        /// # Safety
        /// `avx2` and `fma` are available. `steps` is the bytes from one row to the next of scales, of
        /// factors and of sums, then `da`, `db` and `do`, then how many times eight products a block has
        /// and how many more, then what [`broad_asm`] says. Every block they lead to has its scales and
        /// factors readable and its sums writable, as [`fused_broad`] lays them out.
        #[inline(never)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $name(a: *const Element, b: *const Element, o: *mut Element, $steps: &Steps) {
            let &[s, bs, os, da, db, d, ..] = $steps;
            // SAFETY: the caller's.
            unsafe {
                std::arch::asm!(
                    "lea {bs3}, [{bs} + {bs}*2]",
                    "push qword ptr [{st} + 96]",
                    "90:",
                    "mov {cnt}, [{st} + 64]",
                    "test {cnt}, {cnt}",
                    "jz 20f",
                    ".p2align 5",
                    "2:",
                    "vxorps ymm0, ymm0, ymm0",
                    "vxorps ymm1, ymm1, ymm1",
                    "vxorps ymm2, ymm2, ymm2",
                    "vxorps ymm3, ymm3, ymm3",
                    "vxorps ymm4, ymm4, ymm4",
                    "vxorps ymm5, ymm5, ymm5",
                    "vxorps ymm6, ymm6, ymm6",
                    "vxorps ymm7, ymm7, ymm7",
                    "vxorps ymm8, ymm8, ymm8",
                    "vxorps ymm9, ymm9, ymm9",
                    "vxorps ymm10, ymm10, ymm10",
                    "vxorps ymm11, ymm11, ymm11",
                    $($three,)+
                    "vmovups [{o}], ymm0",
                    "vmovups [{o} + 32], ymm1",
                    "vmovups [{o} + 64], ymm2",
                    "vmovups [{o} + 96], ymm3",
                    "vmovups [{o} + {os}], ymm4",
                    "vmovups [{o} + {os} + 32], ymm5",
                    "vmovups [{o} + {os} + 64], ymm6",
                    "vmovups [{o} + {os} + 96], ymm7",
                    "vmovups [{o} + {os}*2], ymm8",
                    "vmovups [{o} + {os}*2 + 32], ymm9",
                    "vmovups [{o} + {os}*2 + 64], ymm10",
                    "vmovups [{o} + {os}*2 + 96], ymm11",
                    "add {ag}, {da}",
                    "add {pk}, {db}",
                    "add {o}, {d}",
                    "dec {cnt}",
                    "jnz 2b",
                    "20:",
                    "mov {cnt}, [{st} + 72]",
                    "test {cnt}, {cnt}",
                    "jz 29f",
                    "sub {da}, [{st} + 80]",
                    "sub {d}, [{st} + 88]",
                    ".p2align 5",
                    "22:",
                    "vxorps ymm0, ymm0, ymm0",
                    "vxorps ymm1, ymm1, ymm1",
                    "vxorps ymm2, ymm2, ymm2",
                    "vxorps ymm3, ymm3, ymm3",
                    "vxorps ymm4, ymm4, ymm4",
                    "vxorps ymm5, ymm5, ymm5",
                    "vxorps ymm6, ymm6, ymm6",
                    "vxorps ymm7, ymm7, ymm7",
                    $($two,)+
                    "vmovups [{o}], ymm0",
                    "vmovups [{o} + 32], ymm1",
                    "vmovups [{o} + 64], ymm2",
                    "vmovups [{o} + 96], ymm3",
                    "vmovups [{o} + {os}], ymm4",
                    "vmovups [{o} + {os} + 32], ymm5",
                    "vmovups [{o} + {os} + 64], ymm6",
                    "vmovups [{o} + {os} + 96], ymm7",
                    "add {ag}, {da}",
                    "add {pk}, {db}",
                    "add {o}, {d}",
                    "dec {cnt}",
                    "jnz 22b",
                    "29:",
                    "add {ag}, [{st} + 104]",
                    "add {pk}, [{st} + 112]",
                    "add {o}, [{st} + 120]",
                    "dec qword ptr [rsp]",
                    "jnz 90b",
                    "pop {cnt}",
                    "vzeroupper",
                    st = in(reg) $steps.as_ptr(),
                    ag = inout(reg) a => _,
                    s = in(reg) s,
                    pk = inout(reg) b => _,
                    bs = in(reg) bs,
                    bs3 = out(reg) _,
                    o = inout(reg) o => _,
                    os = in(reg) os,
                    cnt = out(reg) _,
                    da = inout(reg) da => _,
                    db = in(reg) db,
                    d = inout(reg) d => _,
                    $($operands)*
                    out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                    out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
                    out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                );
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
broad_asm!(broad_deep_one, steps, [broad_three!("0", "{pk}")], [broad_two!("0", "{pk}")], []);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_deep_one_far,
    steps,
    [broad_far!(), broad_three!("0", "{pk}")],
    [broad_two!("0", "{pk}")],
    [n = out(reg) _,]
);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_deep_two,
    steps,
    [broad_three!("0", "{pk}"), broad_three!("4", "{pk} + {bs}")],
    [broad_two!("0", "{pk}"), broad_two!("4", "{pk} + {bs}")],
    []
);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_deep_two_far,
    steps,
    [broad_far!(), broad_three!("0", "{pk}"), broad_three!("4", "{pk} + {bs}")],
    [broad_two!("0", "{pk}"), broad_two!("4", "{pk} + {bs}")],
    [n = out(reg) _,]
);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_deep_three,
    steps,
    [broad_three!("0", "{pk}"), broad_three!("4", "{pk} + {bs}"), broad_three!("8", "{pk} + {bs}*2")],
    [broad_two!("0", "{pk}"), broad_two!("4", "{pk} + {bs}"), broad_two!("8", "{pk} + {bs}*2")],
    []
);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_deep_three_far,
    steps,
    [broad_far!(), broad_three!("0", "{pk}"), broad_three!("4", "{pk} + {bs}"), broad_three!("8", "{pk} + {bs}*2")],
    [broad_two!("0", "{pk}"), broad_two!("4", "{pk} + {bs}"), broad_two!("8", "{pk} + {bs}*2")],
    [n = out(reg) _,]
);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_four,
    steps,
    [
        broad_three!("0", "{pk}"),
        broad_three!("4", "{pk} + {bs}"),
        broad_three!("8", "{pk} + {bs}*2"),
        broad_three!("12", "{pk} + {bs3}"),
    ],
    [
        broad_two!("0", "{pk}"),
        broad_two!("4", "{pk} + {bs}"),
        broad_two!("8", "{pk} + {bs}*2"),
        broad_two!("12", "{pk} + {bs3}"),
    ],
    []
);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_four_far,
    steps,
    [
        broad_far!(),
        broad_three!("0", "{pk}"),
        broad_three!("4", "{pk} + {bs}"),
        broad_three!("8", "{pk} + {bs}*2"),
        broad_three!("12", "{pk} + {bs3}"),
    ],
    [
        broad_two!("0", "{pk}"),
        broad_two!("4", "{pk} + {bs}"),
        broad_two!("8", "{pk} + {bs}*2"),
        broad_two!("12", "{pk} + {bs3}"),
    ],
    [n = out(reg) _,]
);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_eight,
    steps,
    [
        broad_three!("0", "{pk}"),
        broad_three!("4", "{pk} + {bs}"),
        broad_three!("8", "{pk} + {bs}*2"),
        broad_three!("12", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_three!("16", "{pk}"),
        broad_three!("20", "{pk} + {bs}"),
        broad_three!("24", "{pk} + {bs}*2"),
        broad_three!("28", "{pk} + {bs3}"),
    ],
    [
        broad_two!("0", "{pk}"),
        broad_two!("4", "{pk} + {bs}"),
        broad_two!("8", "{pk} + {bs}*2"),
        broad_two!("12", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_two!("16", "{pk}"),
        broad_two!("20", "{pk} + {bs}"),
        broad_two!("24", "{pk} + {bs}*2"),
        broad_two!("28", "{pk} + {bs3}"),
    ],
    []
);
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_sixteen,
    steps,
    [
        broad_three!("0", "{pk}"),
        broad_three!("4", "{pk} + {bs}"),
        broad_three!("8", "{pk} + {bs}*2"),
        broad_three!("12", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_three!("16", "{pk}"),
        broad_three!("20", "{pk} + {bs}"),
        broad_three!("24", "{pk} + {bs}*2"),
        broad_three!("28", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_three!("32", "{pk}"),
        broad_three!("36", "{pk} + {bs}"),
        broad_three!("40", "{pk} + {bs}*2"),
        broad_three!("44", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_three!("48", "{pk}"),
        broad_three!("52", "{pk} + {bs}"),
        broad_three!("56", "{pk} + {bs}*2"),
        broad_three!("60", "{pk} + {bs3}"),
    ],
    [
        broad_two!("0", "{pk}"),
        broad_two!("4", "{pk} + {bs}"),
        broad_two!("8", "{pk} + {bs}*2"),
        broad_two!("12", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_two!("16", "{pk}"),
        broad_two!("20", "{pk} + {bs}"),
        broad_two!("24", "{pk} + {bs}*2"),
        broad_two!("28", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_two!("32", "{pk}"),
        broad_two!("36", "{pk} + {bs}"),
        broad_two!("40", "{pk} + {bs}*2"),
        broad_two!("44", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_two!("48", "{pk}"),
        broad_two!("52", "{pk} + {bs}"),
        broad_two!("56", "{pk} + {bs}*2"),
        broad_two!("60", "{pk} + {bs3}"),
    ],
    []
);
// Any depth: eight products to a turn, then four if there are four, then one to a turn. This one walks
// the scales too.
#[cfg(target_arch = "x86_64")]
broad_asm!(
    broad_any,
    steps,
    [
        "mov {n}, [{st} + 48]",
        "test {n}, {n}",
        "jz 5f",
        "4:",
        broad_three!("0", "{pk}"),
        broad_three!("4", "{pk} + {bs}"),
        broad_three!("8", "{pk} + {bs}*2"),
        broad_three!("12", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_three!("16", "{pk}"),
        broad_three!("20", "{pk} + {bs}"),
        broad_three!("24", "{pk} + {bs}*2"),
        broad_three!("28", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        "add {ag}, 32",
        "dec {n}",
        "jnz 4b",
        "5:",
        "mov {n}, [{st} + 56]",
        "test {n}, 4",
        "jz 6f",
        broad_three!("0", "{pk}"),
        broad_three!("4", "{pk} + {bs}"),
        broad_three!("8", "{pk} + {bs}*2"),
        broad_three!("12", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        "add {ag}, 16",
        "6:",
        "and {n}, 3",
        "jz 8f",
        "7:",
        broad_three!("0", "{pk}"),
        "add {ag}, 4",
        "add {pk}, {bs}",
        "dec {n}",
        "jnz 7b",
        "8:",
    ],
    [
        "mov {n}, [{st} + 48]",
        "test {n}, {n}",
        "jz 35f",
        "34:",
        broad_two!("0", "{pk}"),
        broad_two!("4", "{pk} + {bs}"),
        broad_two!("8", "{pk} + {bs}*2"),
        broad_two!("12", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        broad_two!("16", "{pk}"),
        broad_two!("20", "{pk} + {bs}"),
        broad_two!("24", "{pk} + {bs}*2"),
        broad_two!("28", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        "add {ag}, 32",
        "dec {n}",
        "jnz 34b",
        "35:",
        "mov {n}, [{st} + 56]",
        "test {n}, 4",
        "jz 36f",
        broad_two!("0", "{pk}"),
        broad_two!("4", "{pk} + {bs}"),
        broad_two!("8", "{pk} + {bs}*2"),
        broad_two!("12", "{pk} + {bs3}"),
        "lea {pk}, [{pk} + {bs}*4]",
        "add {ag}, 16",
        "36:",
        "and {n}, 3",
        "jz 38f",
        "37:",
        broad_two!("0", "{pk}"),
        "add {ag}, 4",
        "add {pk}, {bs}",
        "dec {n}",
        "jnz 37b",
        "38:",
    ],
    [n = out(reg) _,]
);
/// Most groups a broad kernel walks down before it takes them across the next block: with more, their
/// scales and sums leave the first-level cache between one block and the next.
#[cfg(target_arch = "x86_64")]
const BROAD_NEAR: usize = 16;
/// Every row of a fresh fused pass across whole blocks of 32 columns, in groups of three rows and, for
/// what three doesn't divide, one or two groups of two: twelve sums, three broadcasts and one vector of
/// factors fill the sixteen registers, chosen by hand, and a block costs its multiply-adds, broadcasts,
/// loads and stores and a handful of instructions more. Passes 4, 8 and 16 deep have their products
/// written out; any other counts them eight at a time. `scales.groups` is the rows. The same
/// multiply-adds in the same order: the same bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn fused_broad(scales: ScaleRows<'_>, factors: FactorRows<'_>, out: &mut [Element], at: Block) {
    let ScaleRows { rows, groups: m, step, .. } = scales;
    let FactorRows { blocks, advance, .. } = factors;
    let tile = Extent { m, rows, step, factor_step: factors.step, advance, blocks, stride: at.stride };
    assert!(m >= 2 && at.fresh && at.cols == BROAD);
    tile.check(BROAD, scales.elements.len(), factors.elements.len(), out.len(), at.base);
    let first = out[at.base..].as_mut_ptr();
    let (a, b) = (scales.elements.as_ptr(), factors.elements.as_ptr());
    // SAFETY: the check put every row of scales, `rows` long and `step` apart, inside `elements`; each
    // block's `rows` rows of 32 factors, `step` apart and `advance` after the block before, inside theirs;
    // and each row's 32 sums for each block, `stride` after the row before and 32 after the block before,
    // inside `out`. The calls are of whole groups, `m` rows in all, across whole blocks. The features
    // were confirmed by whoever set `vectors`, as for every kernel here.
    broad_calls(tile, |call| unsafe { call.run(a, b, first) });
}
/// Whether sums these many bytes in all are asked for a group ahead, in a product `depth` deep: where
/// they are more than the first-level cache holds, and the product is shallow enough to store them
/// faster than their lines come back. Measured: `saturation/broad-selection.txt`.
#[cfg(target_arch = "x86_64")]
const fn asks_ahead(sums: usize, depth: usize) -> bool {
    depth <= 4 && sums > 32 << 10
}
/// Whether the broad kernels go across each group's blocks, not down each block's groups, by
/// measurement. Sums asked for ahead come back in time only if their group follows at once. Deep
/// products over four blocks or more reread fewer factors across. Otherwise it is across while the
/// groups are few to a block, down once they are many: shallow products over many blocks sooner.
#[cfg(target_arch = "x86_64")]
const fn goes_across(threes: usize, blocks: usize, depth: usize, far: bool) -> bool {
    if far || depth >= 4 && blocks >= 4 {
        true
    } else if depth <= 3 && blocks > 4 {
        threes <= blocks
    } else {
        threes <= 2 * blocks
    }
}
/// [`fused_broad`]'s calls for these rows, two or more: one for every group where there is one block;
/// across each group's blocks in one call where [`goes_across`] says so; and down each block's groups
/// otherwise, some groups at a time. The kernel is the one for the depth, which asks for its sums
/// ahead where [`asks_ahead`] says so.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn broad_calls(tile: Extent, mut call: impl FnMut(Call)) {
    let Extent { m, rows, step, factor_step, advance, blocks, stride } = tile;
    let threes = if m % 3 == 1 { m / 3 - 1 } else { m / 3 };
    let twos = (m - 3 * threes) / 2;
    let (s, bs, os) = (step * 4, factor_step * 4, stride * 4);
    // What a kernel moves the scales and the factors by itself, in bytes: all its rows of factors but
    // the last four where its products are written out.
    let far = asks_ahead(m * os, rows);
    let (kernel, walked, read) = match (rows, far) {
        (1, false) => (Kernel::BroadOne, 0, 0),
        (2, false) => (Kernel::BroadTwo, 0, 0),
        (3, false) => (Kernel::BroadThree, 0, 0),
        (4, false) => (Kernel::BroadFour, 0, 0),
        (1, true) => (Kernel::BroadOneFar, 0, 0),
        (2, true) => (Kernel::BroadTwoFar, 0, 0),
        (3, true) => (Kernel::BroadThreeFar, 0, 0),
        (4, true) => (Kernel::BroadFourFar, 0, 0),
        (8, _) => (Kernel::BroadEight, 0, 4 * bs),
        (16, _) => (Kernel::BroadSixteen, 0, 12 * bs),
        _ => (Kernel::BroadAny, rows * 4, rows * bs),
    };
    let back = 0usize.wrapping_sub(read);
    let (eights, more) = (rows / 8, rows % 8);
    let down = (3 * s).wrapping_sub(walked);
    if blocks == 1 {
        let steps = steps([s, bs, os, down, back, 3 * os, eights, more, threes, twos, s, os, 1]);
        call(Call { kernel, at: [0; 3], steps });
    } else if !goes_across(threes, blocks, rows, far) {
        let mut group = 0;
        while group < threes {
            // The last stretch takes up to half as many again, and the groups of two with it.
            let left = threes - group;
            let (count, twos) = if left <= BROAD_NEAR + BROAD_NEAR / 2 { (left, twos) } else { (BROAD_NEAR, 0) };
            let steps = steps([s, bs, os, down, back, 3 * os, eights, more, count, twos, s, os, 1]);
            for block in 0..blocks {
                let at = [group * 3 * step, block * advance, group * 3 * stride + block * BROAD];
                call(Call { kernel, at, steps });
            }
            group += count;
        }
    } else {
        let (leave, along) = (0usize.wrapping_sub(walked), (advance * 4).wrapping_sub(read));
        // Every group of three in one call: after a group's blocks, the scales and the sums go down
        // three rows and the factors and the sums back to the first block.
        let back = 0usize.wrapping_sub(blocks * advance * 4);
        let next = (3 * os).wrapping_sub(blocks * BROAD * 4);
        if threes > 0 {
            let across =
                steps([s, bs, os, leave, along, BROAD * 4, eights, more, blocks, 0, 0, 0, threes, 3 * s, back, next]);
            call(Call { kernel, at: [0; 3], steps: across });
        }
        let across = steps([s, bs, os, leave, along, BROAD * 4, eights, more, 0, blocks, 0, 0, 1]);
        for row in (threes * 3..threes * 3 + twos * 2).step_by(2) {
            call(Call { kernel, at: [row * step, 0, row * stride], steps: across });
        }
    }
}

/// Whether a fresh fused pass of `m` rows, `rows` products deep, takes the last of its `cols` columns in
/// blocks of 32. It does where they are all its columns, unless groups of four rows take them all in
/// blocks of 24, which cost as little. It does where they leave eight, for rows that three divides
/// well, unless groups of four take most of them, or the eight would cost too much: from the rows
/// [`held`] takes, past the depth it holds one vector's factors at. Other widths leave too many columns
/// to slower kernels, and lose what the blocks gain.
#[cfg(target_arch = "x86_64")]
fn broad_takes(m: usize, rows: usize, cols: usize) -> bool {
    let fours = (8..=FOURS_UP_TO).contains(&m) && m.is_multiple_of(4) && cols >= 2 * WIDE;
    match cols % BROAD {
        0 => cols > 0 && m >= 2 && !(fours && cols.is_multiple_of(WIDE)),
        8 => cols > BROAD && (m == 3 || m >= 6) && !fours && (m < HELD_FROM || rows <= 12),
        _ => false,
    }
}

/// Calls [`fused_broad`] on five rows two deep across two blocks, with too few scales, factors or outputs
/// for the last of them, or just enough.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn short_broad_reaches_the_kernel(scales: usize, factors: usize, output: usize) {
    let (scales, elements, mut out) = (vec![[0u8; 4]; scales], vec![[0u8; 4]; factors], vec![[0u8; 4]; output]);
    let scales = ScaleRows { elements: &scales, step: 2, rows: 2, groups: 5 };
    let at = Block { base: 0, stride: 64, cols: BROAD, fresh: true };
    let factors = FactorRows { elements: &elements, step: 64, blocks: 2, advance: BROAD };
    // SAFETY: the caller confirmed these features. A call the kernel doesn't refuse is within bounds.
    unsafe { fused_broad(scales, factors, &mut out, at) };
}

/// Columns of a block two vectors wide, as [`NR`], for the kernel that walks down one.
#[cfg(target_arch = "x86_64")]
const TALL: usize = 16;
/// The fewest rows [`fused_tall`] takes: fewer run as fast or faster through the kernels compiled for
/// them.
#[cfg(target_arch = "x86_64")]
const TALL_FROM: usize = 7;
/// One product of a tall kernel: two vectors of factors from `$b`, then each row's scale, `$at` bytes
/// along the row, into the row's two sums.
#[cfg(target_arch = "x86_64")]
macro_rules! tall_product {
    ($at:literal, $b:literal, [$(($row:literal, $scale:literal, $low:literal, $high:literal)),+]) => {
        concat!(
            "vmovups ymm12, [", $b, "]\n",
            "vmovups ymm13, [", $b, " + 32]\n",
            $(
                "vbroadcastss ymm", $scale, ", [", $row, " + ", $at, "]\n",
                "vfmadd231ps ymm", $low, ", ymm", $scale, ", ymm12\n",
                "vfmadd231ps ymm", $high, ", ymm", $scale, ", ymm13\n",
            )+
        )
    };
}
/// Four products of a tall kernel, at those bytes along the rows, and the factors moved past them.
#[cfg(target_arch = "x86_64")]
macro_rules! tall_four {
    ($first:literal, $second:literal, $third:literal, $fourth:literal, $rows:tt) => {
        concat!(
            tall_product!($first, "{pk}", $rows),
            tall_product!($second, "{pk} + {bs}", $rows),
            tall_product!($third, "{pk} + {bs}*2", $rows),
            tall_product!($fourth, "{pk} + {bs3}", $rows),
            "lea {pk}, [{pk} + {bs}*4]\n",
        )
    };
}
/// The asm of a tall kernel for every group of one size: `steps` counts them `$count` bytes in, and their
/// labels start with `$t`. Each row is where its scales are, where its sums go, the register its scale
/// is broadcast to, and its two sums. The products come eight to a turn of the loop, then four if there
/// are four, then one to a turn. `a3` is the fourth row of scales, then of sums.
#[cfg(target_arch = "x86_64")]
macro_rules! tall_groups_of {
    ($t:literal, $count:literal, [$(($row:literal, $out:literal, $scale:literal, $low:literal, $high:literal)),+]) => {
        concat!(
            "mov {n}, [{st} + ", $count, "]\n",
            "test {n}, {n}\n",
            "jz ", $t, "9f\n",
            "push {n}\n",
            ".p2align 5\n",
            $t, "0:\n",
            $(
                "vxorps ymm", $low, ", ymm", $low, ", ymm", $low, "\n",
                "vxorps ymm", $high, ", ymm", $high, ", ymm", $high, "\n",
            )+
            "lea {a3}, [{ag} + {s}*2]\n",
            "add {a3}, {s}\n",
            "mov {n}, [{st} + 48]\n",
            "test {n}, {n}\n",
            "jz ", $t, "2f\n",
            $t, "1:\n",
            tall_four!("0", "4", "8", "12", [$(($row, $scale, $low, $high)),+]),
            tall_four!("16", "20", "24", "28", [$(($row, $scale, $low, $high)),+]),
            "add {ag}, 32\n",
            "add {a3}, 32\n",
            "dec {n}\n",
            "jnz ", $t, "1b\n",
            $t, "2:\n",
            "mov {n}, [{st} + 56]\n",
            "test {n}, 4\n",
            "jz ", $t, "3f\n",
            tall_four!("0", "4", "8", "12", [$(($row, $scale, $low, $high)),+]),
            "add {ag}, 16\n",
            "add {a3}, 16\n",
            $t, "3:\n",
            "and {n}, 3\n",
            "jz ", $t, "5f\n",
            $t, "4:\n",
            tall_product!("0", "{pk}", [$(($row, $scale, $low, $high)),+]),
            "add {pk}, {bs}\n",
            "add {ag}, 4\n",
            "add {a3}, 4\n",
            "dec {n}\n",
            "jnz ", $t, "4b\n",
            $t, "5:\n",
            "lea {a3}, [{o} + {os}*2]\n",
            "add {a3}, {os}\n",
            $(
                "vmovups [", $out, "], ymm", $low, "\n",
                "vmovups [", $out, " + 32], ymm", $high, "\n",
            )+
            "add {ag}, {da}\n",
            "add {pk}, {db}\n",
            "add {o}, {d}\n",
            "dec qword ptr [rsp]\n",
            "jnz ", $t, "0b\n",
            "pop {n}\n",
            $t, "9:\n",
        )
    };
}
/// Every row of a fresh fused pass down one block of 16 columns, in groups of six rows, then of five,
/// four and three, as many of each as `steps` says: up to twelve sums, two vectors of factors and
/// two broadcasts in turn fill the sixteen registers, chosen by hand, and a group costs its
/// multiply-adds, broadcasts, loads and stores and a handful of instructions more. The same
/// multiply-adds in the same order: the same bits.
///
/// # Safety
/// `avx2` and `fma` are available. `steps` is the bytes from one row to the next of scales, of factors
/// and of sums; from one group of six rows to the next in the scales, less the four bytes a product
/// walks them; what the products walk the factors, negated; from one group of six to the next in the
/// sums; how many times eight products a group has and how many more; the first and the third again,
/// which each smaller size of group takes off its steps; and the groups of six, five, four and three
/// rows, which the kernel counts down. Every row they lead to has its scales and factors readable
/// and its sums writable, as [`fused_tall`] lays them out.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
unsafe fn tall_asm(a: *const Element, b: *const Element, o: *mut Element, steps: &Steps) {
    let [s, bs, os, da, db, d, ..] = *steps;
    // SAFETY: the caller's.
    unsafe {
        std::arch::asm!(
            "lea {bs3}, [{bs} + {bs}*2]",
            tall_groups_of!("2", "80", [
                ("{ag}", "{o}", "14", "0", "1"),
                ("{ag} + {s}", "{o} + {os}", "15", "2", "3"),
                ("{ag} + {s}*2", "{o} + {os}*2", "14", "4", "5"),
                ("{a3}", "{a3}", "15", "6", "7"),
                ("{a3} + {s}", "{a3} + {os}", "14", "8", "9"),
                ("{a3} + {s}*2", "{a3} + {os}*2", "15", "10", "11")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            tall_groups_of!("3", "88", [
                ("{ag}", "{o}", "14", "0", "1"),
                ("{ag} + {s}", "{o} + {os}", "15", "2", "3"),
                ("{ag} + {s}*2", "{o} + {os}*2", "14", "4", "5"),
                ("{a3}", "{a3}", "15", "6", "7"),
                ("{a3} + {s}", "{a3} + {os}", "14", "8", "9")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            tall_groups_of!("4", "96", [
                ("{ag}", "{o}", "14", "0", "1"),
                ("{ag} + {s}", "{o} + {os}", "15", "2", "3"),
                ("{ag} + {s}*2", "{o} + {os}*2", "14", "4", "5"),
                ("{a3}", "{a3}", "15", "6", "7")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            tall_groups_of!("5", "104", [
                ("{ag}", "{o}", "14", "0", "1"),
                ("{ag} + {s}", "{o} + {os}", "15", "2", "3"),
                ("{ag} + {s}*2", "{o} + {os}*2", "14", "4", "5")
            ]),
            "sub {da}, [{st} + 64]",
            "sub {d}, [{st} + 72]",
            tall_groups_of!("6", "112", [("{ag}", "{o}", "14", "0", "1"), ("{ag} + {s}", "{o} + {os}", "15", "2", "3")]),
            "vzeroupper",
            st = in(reg) steps.as_ptr(),
            ag = inout(reg) a => _,
            a3 = out(reg) _,
            s = in(reg) s,
            pk = inout(reg) b => _,
            bs = in(reg) bs,
            bs3 = out(reg) _,
            o = inout(reg) o => _,
            os = in(reg) os,
            n = out(reg) _,
            da = inout(reg) da => _,
            db = in(reg) db,
            d = inout(reg) d => _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        );
    }
}
/// How `m` rows, seven or more, divide into groups of six, five, four and three: as many sixes as leave
/// no group under four rows, which only seven rows have to. A sum waits four cycles for the one before it, so fewer
/// than eight of them leave the multipliers idle.
#[cfg(target_arch = "x86_64")]
const fn tall_groups(m: usize) -> [usize; 4] {
    let sixes = m / 6;
    match (m % 6, sixes) {
        (0, _) => [sixes, 0, 0, 0],
        (1, 1) => [0, 0, 1, 1],
        (1, _) => [sixes - 2, 1, 2, 0],
        (2, _) => [sixes - 1, 0, 2, 0],
        (3, _) => [sixes - 1, 1, 1, 0],
        (4, _) => [sixes, 0, 1, 0],
        _ => [sixes, 1, 0, 0],
    }
}
/// Every row of a fresh fused pass down one whole block of 16 columns, in one call: see [`tall_asm`].
/// `scales.groups` is the rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn fused_tall(scales: ScaleRows<'_>, factors: FactorRows<'_>, out: &mut [Element], at: Block) {
    let ScaleRows { rows, groups: m, step, .. } = scales;
    let tile =
        Extent { m, rows, step, factor_step: factors.step, advance: TALL, blocks: factors.blocks, stride: at.stride };
    assert!(m >= TALL_FROM && factors.blocks == 1 && at.fresh && at.cols == TALL);
    tile.check(TALL, scales.elements.len(), factors.elements.len(), out.len(), at.base);
    let first = out[at.base..].as_mut_ptr();
    // SAFETY: the check put every row of scales, `rows` long and `step` apart, inside `elements`; `rows`
    // rows of 16 factors, `step` apart, inside theirs; and each row's 16 sums, `stride` after the row
    // before, inside `out`. The call's groups are `m` rows in all. The features were confirmed by whoever
    // set `vectors`, as for every kernel here.
    tall_call(tile, |call| unsafe { call.run(scales.elements.as_ptr(), factors.elements.as_ptr(), first) });
}
/// [`fused_tall`]'s call for these rows, seven or more, of one block.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn tall_call(tile: Extent, mut call: impl FnMut(Call)) {
    let Extent { m, rows, step, factor_step, stride, .. } = tile;
    let (s, bs, os) = (step * 4, factor_step * 4, stride * 4);
    let [sixes, fives, fours, threes] = tall_groups(m);
    assert_eq!(6 * sixes + 5 * fives + 4 * fours + 3 * threes, m);
    let (down, back) = ((6 * s).wrapping_sub(rows * 4), 0usize.wrapping_sub(rows * bs));
    let steps = steps([s, bs, os, down, back, 6 * os, rows / 8, rows % 8, s, os, sixes, fives, fours, threes]);
    call(Call { kernel: Kernel::Tall, at: [0; 3], steps });
}

/// Calls [`fused_tall`] on seven rows two deep, with too few scales, factors or outputs for the last of
/// them, or just enough.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn short_tall_reaches_the_kernel(scales: usize, factors: usize, output: usize) {
    let (scales, elements, mut out) = (vec![[0u8; 4]; scales], vec![[0u8; 4]; factors], vec![[0u8; 4]; output]);
    let scales = ScaleRows { elements: &scales, step: 2, rows: 2, groups: 7 };
    let at = Block { base: 0, stride: TALL, cols: TALL, fresh: true };
    let factors = FactorRows { elements: &elements, step: TALL, blocks: 1, advance: TALL };
    // SAFETY: the caller confirmed these features. A call the kernel doesn't refuse is within bounds.
    unsafe { fused_tall(scales, factors, &mut out, at) };
}

/// Products at most three vectors wide and a few deep, with every factor held in a register for all of
/// `a`: each output row is then its scales' broadcasts, the multiply-adds and its stores, with no block to
/// set up. Each sum starts at +0 and adds its products in order, as in the block kernels.
#[cfg(target_arch = "x86_64")]
macro_rules! held_kernel {
    ($name:ident, $features:literal, $step:path) => {
        #[inline(never)]
        #[target_feature(enable = $features)]
        #[allow(clippy::cast_ptr_alignment)] // Every access below tolerates any alignment.
        fn $name<const DEPTH: usize, const VECTORS: usize>(
            scales: ScaleRows<'_>,
            factors: FactorRows<'_>,
            out: &mut [Element],
            at: Block,
        ) {
            use std::arch::x86_64::{_mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps};
            let m = scales.groups;
            assert!(m > 0 && DEPTH > 0 && scales.rows == DEPTH && at.fresh && at.cols == VECTORS * 8);
            assert!((m - 1).saturating_mul(scales.step).saturating_add(DEPTH) <= scales.elements.len());
            assert!((DEPTH - 1) * factors.step + VECTORS * 8 <= factors.elements.len());
            assert!((m - 1).saturating_mul(at.stride).saturating_add(at.base + at.cols) <= out.len());
            let b = factors.elements.as_ptr().cast::<f32>();
            let a = scales.elements.as_ptr().cast::<f32>();
            let first = out[at.base..].as_mut_ptr().cast::<f32>();
            let mut held = [[_mm256_setzero_ps(); VECTORS]; DEPTH];
            for (p, row) in held.iter_mut().enumerate() {
                for (v, factor) in row.iter_mut().enumerate() {
                    // SAFETY: the second assertion puts `DEPTH` rows of `VECTORS` vectors, `step` apart,
                    // inside `elements`.
                    *factor = unsafe { _mm256_loadu_ps(b.add(p * factors.step + v * 8)) };
                }
            }
            for row in 0..m {
                // SAFETY: the assertions put each of the `m` rows of `DEPTH` scales, `step` apart, inside
                // `elements`, and each of the `m` rows of sums, `stride` apart, inside `out`.
                unsafe {
                    let s = a.add(row * scales.step);
                    let mut sums = [_mm256_setzero_ps(); VECTORS];
                    for (p, factors) in held.iter().enumerate() {
                        let scale = _mm256_set1_ps(s.add(p).read_unaligned());
                        for (sum, factor) in sums.iter_mut().zip(factors) {
                            *sum = $step(scale, *factor, *sum);
                        }
                    }
                    let o = first.add(row * at.stride);
                    for (v, sum) in sums.into_iter().enumerate() {
                        _mm256_storeu_ps(o.add(v * 8), sum);
                    }
                }
            }
        }
    };
}
#[cfg(target_arch = "x86_64")]
held_kernel!(fused_held, "avx2,fma", fused_step);
#[cfg(target_arch = "x86_64")]
held_kernel!(strict_held, "avx2", strict_step);

/// The fewest rows [`held`] takes.
#[cfg(target_arch = "x86_64")]
const HELD_FROM: usize = 8;
/// Whether [`held`] has a kernel for a pass of `cols` columns, `depth` deep.
#[cfg(target_arch = "x86_64")]
fn held_holds(cols: usize, depth: usize) -> bool {
    cols.is_multiple_of(8) && matches!((cols / 8, depth), (1, 1..=12) | (2, 1..=6) | (3, 1..=4))
}
/// Runs a fresh pass of `m` rows by `cols`, a whole number of vectors, through [`fused_held`] or
/// [`strict_held`] where its factors fit in registers beside the sums and a broadcast; answers whether it
/// did.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn held<const FUSED: bool, F: Factors>(pass: Pass<'_>, factors: F, out: &mut [Element], m: usize, cols: usize) -> bool {
    let Pass { a, k, start, rows, first, n, .. } = pass;
    if start != 0 || !held_holds(cols, rows) {
        return false;
    }
    let at = Block { base: first, stride: n, cols, fresh: true };
    let scales = ScaleRows { elements: a, step: k, rows, groups: m };
    let factors = factors.rows(0, cols, 1);
    macro_rules! pick {
        ($(($v:literal, $d:literal)),* $(,)?) => {
            match (cols / 8, rows) {
                $(($v, $d) if FUSED => fused_held::<$d, $v>(scales, factors, out, at),)*
                $(($v, $d) => strict_held::<$d, $v>(scales, factors, out, at),)*
                _ => return false,
            }
        };
    }
    // SAFETY: `vectors` is only set where `Isa::available` confirmed the kernels' features, with `FUSED`
    // only for `Isa::Fma`, as in `group`.
    unsafe {
        pick!(
            (1, 1),
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 6),
            (1, 7),
            (1, 8),
            (1, 9),
            (1, 10),
            (1, 11),
            (1, 12),
            (2, 1),
            (2, 2),
            (2, 3),
            (2, 4),
            (2, 5),
            (2, 6),
            (3, 1),
            (3, 2),
            (3, 3),
            (3, 4),
        );
    }
    true
}

/// One pass's view of `b`: `WIDTH` elements per row of `b`, from column `column` of the pass, padded
/// with zeros past `cols`.
trait Factors: Copy {
    fn column<const WIDTH: usize>(self, column: usize, cols: usize) -> impl Iterator<Item = [Element; WIDTH]>;
    /// Whether the lanes past `cols` can't be read, as they belong to something else or to nothing.
    #[cfg(target_arch = "x86_64")]
    const UNPADDED: bool;
    /// The rows of `blocks` column blocks of `width` columns from column `column`, as they lie in memory.
    #[cfg(target_arch = "x86_64")]
    fn rows(&self, column: usize, width: usize, blocks: usize) -> FactorRows<'_>;
}
/// Rows of `b` read in place: no copy, for the products too short to repay one.
#[derive(Clone, Copy)]
struct InPlace<'a> {
    b: &'a [Element],
    n: usize,
    first_column: usize,
    start: usize,
    end: usize,
}
impl Factors for InPlace<'_> {
    #[cfg(target_arch = "x86_64")]
    const UNPADDED: bool = true;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn rows(&self, column: usize, width: usize, blocks: usize) -> FactorRows<'_> {
        let elements = &self.b[self.start * self.n + self.first_column + column..];
        FactorRows { elements, step: self.n, blocks, advance: width }
    }
    #[inline(always)]
    fn column<const WIDTH: usize>(self, column: usize, cols: usize) -> impl Iterator<Item = [Element; WIDTH]> {
        (self.start..self.end).map(move |p| {
            let mut row = [[0u8; 4]; WIDTH];
            row[..cols].copy_from_slice(&self.b[p * self.n + self.first_column + column..][..cols]);
            row
        })
    }
}
/// One pass of `b`, packed by column block: each block's rows are adjacent, at `rows` elements per
/// column of the pass.
#[derive(Clone, Copy)]
struct Packed<'a> {
    pack: &'a [Element],
    rows: usize,
}
impl Factors for Packed<'_> {
    #[cfg(target_arch = "x86_64")]
    const UNPADDED: bool = false;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn rows(&self, column: usize, width: usize, blocks: usize) -> FactorRows<'_> {
        let advance = self.rows * width;
        FactorRows { elements: &self.pack[column * self.rows..][..advance * blocks], step: width, blocks, advance }
    }
    #[inline(always)]
    fn column<const WIDTH: usize>(self, column: usize, _cols: usize) -> impl Iterator<Item = [Element; WIDTH]> {
        self.pack[column * self.rows..][..self.rows * WIDTH].as_chunks::<WIDTH>().0.iter().copied()
    }
}
/// Packs rows `start..end` of columns `first..first + cols` of `b` for [`Packed`].
fn pack_pass(b: &[Element], n: usize, first: usize, cols: usize, start: usize, end: usize, pack: &mut [Element]) {
    let rows = end - start;
    let whole = cols / NR * NR;
    let tail = remainder_width(cols - whole);
    let (blocks, rest) = pack[..rows * (whole + tail)].split_at_mut(rows * whole);
    for (block, target) in blocks.chunks_exact_mut(rows * NR).enumerate() {
        for (p, row) in (start..end).zip(target.as_chunks_mut::<NR>().0) {
            row.copy_from_slice(&b[p * n + first + block * NR..][..NR]);
        }
    }
    if tail != 0 {
        for (p, row) in (start..end).zip(rest.chunks_exact_mut(tail)) {
            // The lanes past `cols` are computed and discarded, so whatever they hold can't matter.
            row[..cols - whole].copy_from_slice(&b[p * n + first + whole..][..cols - whole]);
        }
    }
}

/// What every kernel of one pass over `b` shares.
#[derive(Clone, Copy)]
struct Pass<'a> {
    a: &'a [Element],
    k: usize,
    start: usize,
    rows: usize,
    first: usize,
    n: usize,
    /// Whether this instantiation may call the explicit x86 kernels.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    vectors: bool,
}
/// One `ROWS x WIDTH` block of the output, or with the explicit kernels `groups` rows of `blocks` each.
#[inline(always)]
// Only the explicit kernels count blocks and groups, and they are x86-64's.
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
fn group<const FUSED: bool, const ROWS: usize, const WIDTH: usize, F: Factors>(
    pass: Pass<'_>,
    factors: F,
    out: &mut [Element],
    row: usize,
    (column, cols): (usize, usize),
    (blocks, groups): (usize, usize),
) {
    let Pass { a, k, start, rows, first, n, .. } = pass;
    let at = Block { base: row * n + first + column, stride: n, cols, fresh: start == 0 };
    #[cfg(target_arch = "x86_64")]
    if pass.vectors {
        let unpadded = F::UNPADDED && cols < WIDTH;
        let factors = factors.rows(column, WIDTH, blocks);
        let scales = ScaleRows { elements: &a[row * k + start..], step: k, rows, groups };
        // SAFETY: `vectors` is only set by `one_pass`, `matmul_avx2` and `matmul_fma`, which
        // `matmul_in_place` and `matmul` reach only after `Isa::available` confirms their features, with
        // `FUSED` only for `Isa::Fma`.
        unsafe {
            if FUSED && WIDTH == NR && !unpadded && matches!(rows, 4 | 8 | 16) && groups >= 4 {
                match rows {
                    4 => fused_block4::<ROWS, 2, false, true>(scales, factors, out, at),
                    8 => fused_block8::<ROWS, 2, false, true>(scales, factors, out, at),
                    _ => fused_block16::<ROWS, 2, false, true>(scales, factors, out, at),
                }
                return;
            }
            if FUSED && WIDTH == NR && !unpadded && matches!(rows, 32 | 64 | 128 | 256) {
                match rows {
                    32 => fused_block32::<ROWS, 2, false, true>(scales, factors, out, at),
                    64 => fused_block64::<ROWS, 2, false, true>(scales, factors, out, at),
                    128 => fused_block128::<ROWS, 2, false, true>(scales, factors, out, at),
                    _ => fused_block256::<ROWS, 2, false, true>(scales, factors, out, at),
                }
                return;
            }
            if groups > 1 || blocks > 1 {
                // Only full groups come in numbers, so the kernels for more of fewer rows need no code.
                match (FUSED, WIDTH == NR, unpadded) {
                    (true, true, false) => fused_block::<ROWS, 2, false, true>(scales, factors, out, at),
                    (false, true, false) => strict_block::<ROWS, 2, false, true>(scales, factors, out, at),
                    _ if ROWS < MR => unreachable!("a strip of whole blocks, or full groups"),
                    (true, true, true) => fused_block::<MR, 2, true, true>(scales, factors, out, at),
                    (true, false, false) => fused_block::<MR, 1, false, true>(scales, factors, out, at),
                    (true, false, true) => fused_block::<MR, 1, true, true>(scales, factors, out, at),
                    (false, true, true) => strict_block::<MR, 2, true, true>(scales, factors, out, at),
                    (false, false, false) => strict_block::<MR, 1, false, true>(scales, factors, out, at),
                    (false, false, true) => strict_block::<MR, 1, true, true>(scales, factors, out, at),
                }
                return;
            }
            match (FUSED, WIDTH == NR, unpadded) {
                (true, true, false) => fused_block::<ROWS, 2, false, false>(scales, factors, out, at),
                (true, true, true) => fused_block::<ROWS, 2, true, false>(scales, factors, out, at),
                (true, false, false) => fused_block::<ROWS, 1, false, false>(scales, factors, out, at),
                (true, false, true) => fused_block::<ROWS, 1, true, false>(scales, factors, out, at),
                (false, true, false) => strict_block::<ROWS, 2, false, false>(scales, factors, out, at),
                (false, true, true) => strict_block::<ROWS, 2, true, false>(scales, factors, out, at),
                (false, false, false) => strict_block::<ROWS, 1, false, false>(scales, factors, out, at),
                (false, false, true) => strict_block::<ROWS, 1, true, false>(scales, factors, out, at),
            }
        }
        return;
    }
    let scales: [&[Element]; ROWS] = std::array::from_fn(|r| &a[(row + r) * k + start..][..rows]);
    micro::<FUSED, ROWS, WIDTH>(scales, rows, factors.column::<WIDTH>(column, cols), out, at);
}
/// `groups` row groups, one unless the explicit kernels compute them, across every column block of the pass. This order keeps the group's runs of `a`
/// and its stretch of `out` in the first-level cache, while `b`'s packed blocks stream from the
/// second. The other order, one block of `b` across all rows, measured 15% slower at 256x256x256:
/// `a` and `out` then take the misses, and `out`'s are scattered.
#[inline(always)]
fn row_block<const FUSED: bool, const ROWS: usize, F: Factors>(
    pass: Pass<'_>,
    factors: F,
    out: &mut [Element],
    row: usize,
    cols: usize,
    groups: usize,
) {
    let whole = cols / NR * NR;
    // One call for the whole strip: each call's checks and setup cost as much as several rows of `b`.
    let strip = if pass.vectors { whole } else { NR };
    if whole > 0 {
        for column in (0..whole).step_by(strip) {
            group::<FUSED, ROWS, NR, F>(pass, factors, out, row, (column, NR), (strip / NR, groups));
        }
    }
    let tail = cols - whole;
    match remainder_width(tail) {
        0 => {}
        NR_NARROW => group::<FUSED, ROWS, NR_NARROW, F>(pass, factors, out, row, (whole, tail), (1, groups)),
        _ => group::<FUSED, ROWS, NR, F>(pass, factors, out, row, (whole, tail), (1, groups)),
    }
}
/// Columns of a strip three vectors wide.
#[cfg(target_arch = "x86_64")]
const WIDE: usize = 24;
/// The last `width` columns of a pass read in place, 17 to [`WIDE`] from column `column`, in groups of
/// three rows, and the one or two rows left over as a block and a narrow block. A whole block and a narrow one beside it
/// leave the narrow one six sums, too few to keep fused multiply-adds coming, where three rows across
/// three vectors keep nine. Four or five rows keep the blocks: a group of three and one or two rows cost
/// them 11 to 19%. A fresh fused pass of 8 rows or more, a whole block wide, runs four rows at a time
/// instead, in [`fused_fours_wide`], with the leftover rows as blocks: 10 to 31% fewer cycles from 12 to
/// 1000 rows. Nine to 15 rows not a multiple of four keep the threes, which fit them better.
#[cfg(target_arch = "x86_64")]
#[inline(always)] // Called, it gives back most of what it gains at six rows.
fn threes_by_wide<const FUSED: bool, F: Factors>(
    pass: Pass<'_>,
    factors: F,
    out: &mut [Element],
    m: usize,
    (column, width): (usize, usize),
) {
    let Pass { a, k, start, rows, first, n, .. } = pass;
    let at = Block { base: first + column, stride: n, cols: width, fresh: start == 0 };
    if FUSED && width == WIDE && start == 0 && rows > 0 && m >= 8 && (m.is_multiple_of(4) || m >= 16) {
        let scales = ScaleRows { elements: &a[start..], step: k, rows, groups: m / 4 };
        // SAFETY: as below.
        unsafe { fused_fours_wide(scales, factors.rows(column, WIDE, 1), out, at) };
        let row = m / 4 * 4;
        let (whole, narrow) = ((column, NR), (column + NR, NR_NARROW));
        match m - row {
            1 => {
                group::<FUSED, 1, NR, F>(pass, factors, out, row, whole, (1, 1));
                group::<FUSED, 1, NR_NARROW, F>(pass, factors, out, row, narrow, (1, 1));
            }
            2 => {
                group::<FUSED, 2, NR, F>(pass, factors, out, row, whole, (1, 1));
                group::<FUSED, 2, NR_NARROW, F>(pass, factors, out, row, narrow, (1, 1));
            }
            3 => {
                group::<FUSED, 3, NR, F>(pass, factors, out, row, whole, (1, 1));
                group::<FUSED, 3, NR_NARROW, F>(pass, factors, out, row, narrow, (1, 1));
            }
            _ => {}
        }
        return;
    }
    let scales = ScaleRows { elements: &a[start..], step: k, rows, groups: m / 3 };
    let wide = factors.rows(column, WIDE, 1);
    // SAFETY: `vectors` is only set where `Isa::available` confirmed the kernels' features, with `FUSED`
    // only for `Isa::Fma`, as in `group`.
    unsafe {
        // The copies for short passes, for as many rows as `group` gives them: 5 to 15% at 1000x4x24,
        // 1000x8x24 and 200x8x40. The one for 16 cost 100x16x24 3.5%.
        // A narrower block masks the last vector's reads.
        match (FUSED && m >= 24 && matches!(rows, 4 | 8), width == WIDE) {
            (true, true) if rows == 4 => fused_block4::<3, 3, false, true>(scales, wide, out, at),
            (true, true) => fused_block8::<3, 3, false, true>(scales, wide, out, at),
            (true, false) if rows == 4 => fused_block4::<3, 3, true, true>(scales, wide, out, at),
            (true, false) => fused_block8::<3, 3, true, true>(scales, wide, out, at),
            (false, true) if FUSED => fused_block::<3, 3, false, true>(scales, wide, out, at),
            (false, false) if FUSED => fused_block::<3, 3, true, true>(scales, wide, out, at),
            (false, true) => strict_block::<3, 3, false, true>(scales, wide, out, at),
            (false, false) => strict_block::<3, 3, true, true>(scales, wide, out, at),
        }
    }
    let row = m / 3 * 3;
    let (whole, narrow) = ((column, NR), (column + NR, width - NR));
    match m - row {
        1 => {
            group::<FUSED, 1, NR, F>(pass, factors, out, row, whole, (1, 1));
            group::<FUSED, 1, NR_NARROW, F>(pass, factors, out, row, narrow, (1, 1));
        }
        2 => {
            group::<FUSED, 2, NR, F>(pass, factors, out, row, whole, (1, 1));
            group::<FUSED, 2, NR_NARROW, F>(pass, factors, out, row, narrow, (1, 1));
        }
        _ => {}
    }
}
/// The most rows a pass runs through [`fused_fours_wide`] across all its columns.
#[cfg(target_arch = "x86_64")]
const FOURS_UP_TO: usize = 48;
/// Every row group of one pass over `b`, `cols` columns wide.
#[inline(always)]
fn whole_pass<const FUSED: bool, F: Factors>(pass: Pass<'_>, factors: F, out: &mut [Element], m: usize, cols: usize) {
    #[cfg(target_arch = "x86_64")]
    let cols = if FUSED && pass.vectors && F::UNPADDED && pass.start == 0 && broad_takes(m, pass.rows, cols) {
        let blocks = cols / BROAD;
        let column = cols - blocks * BROAD;
        let Pass { a, k, rows, first, n, .. } = pass;
        let at = Block { base: first + column, stride: n, cols: BROAD, fresh: true };
        let scales = ScaleRows { elements: a, step: k, rows, groups: m };
        // SAFETY: `vectors` is only set where `Isa::available` confirmed the kernels' features, with `FUSED`
        // only for `Isa::Fma`, as in `group`.
        unsafe { fused_broad(scales, factors.rows(column, BROAD, blocks), out, at) };
        column
    } else {
        cols
    };
    #[cfg(target_arch = "x86_64")]
    if pass.vectors && F::UNPADDED && m >= HELD_FROM && held::<FUSED, F>(pass, factors, out, m, cols) {
        return;
    }
    // One block of 16 columns that [`held`] left, from seven rows: every row in one call.
    #[cfg(target_arch = "x86_64")]
    if FUSED && pass.vectors && F::UNPADDED && pass.start == 0 && m >= TALL_FROM && cols == TALL {
        let Pass { a, k, rows, first, n, .. } = pass;
        let at = Block { base: first, stride: n, cols: TALL, fresh: true };
        let scales = ScaleRows { elements: a, step: k, rows, groups: m };
        // SAFETY: `vectors` is only set where `Isa::available` confirmed the kernels' features, with `FUSED`
        // only for `Isa::Fma`, as in `group`.
        unsafe { fused_tall(scales, factors.rows(0, TALL, 1), out, at) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    // Groups of four across every whole block of 24 columns, the columns before them as below: 5 to 25%
    // fewer cycles from 8 to 48 rows, 64x4x64 9% more.
    let cols = if FUSED
        && pass.vectors
        && F::UNPADDED
        && pass.start == 0
        && (8..=FOURS_UP_TO).contains(&m)
        && m.is_multiple_of(4)
        && cols >= 2 * WIDE
    {
        let blocks = cols / WIDE;
        let column = cols - blocks * WIDE;
        let Pass { a, k, rows, first, n, .. } = pass;
        let at = Block { base: first + column, stride: n, cols: WIDE, fresh: true };
        let scales = ScaleRows { elements: a, step: k, rows, groups: m / 4 };
        // SAFETY: `vectors` is only set where `Isa::available` confirmed the kernels' features, with `FUSED`
        // only for `Isa::Fma`, as in `group`.
        unsafe { fused_fours_wide(scales, factors.rows(column, WIDE, blocks), out, at) };
        column
    } else {
        cols
    };
    #[cfg(target_arch = "x86_64")]
    let cols =
        if pass.vectors && F::UNPADDED && (1..=NR_NARROW).contains(&(cols % NR)) && cols > NR && (m == 3 || m >= 6) {
            let width = NR + cols % NR;
            threes_by_wide::<FUSED, F>(pass, factors, out, m, (cols - width, width));
            cols - width
        } else {
            cols
        };
    if cols == 0 {
        return;
    }
    // One or three rows left over: fives in place of the last full groups, in one call. `row_groups` would
    // make two calls for groups of three to five, and three have too few sums to fill the CPU.
    let fives = MR - m % MR;
    if pass.vectors && cols >= 2 * NR && cols.is_multiple_of(NR) && matches!(m % MR, 1 | 3) && m >= 5 * fives {
        let whole = m - 5 * fives;
        if whole > 0 {
            row_block::<FUSED, MR, F>(pass, factors, out, 0, cols, whole / MR);
        }
        row_block::<FUSED, 5, F>(pass, factors, out, whole, cols, fives);
        return;
    }
    let [whole, first, second] = if pass.vectors { row_groups(m, cols) } else { [m / MR * MR, m % MR, 0] };
    // One kernel call for every full row group, where that keeps each group's leftover columns with it.
    // Products read in place are few enough columns to visit the groups twice.
    #[cfg(target_arch = "x86_64")]
    let tall = pass.vectors && (F::UNPADDED || cols < NR || cols.is_multiple_of(NR));
    #[cfg(not(target_arch = "x86_64"))]
    let tall = false;
    if tall {
        if whole > 0 {
            row_block::<FUSED, MR, F>(pass, factors, out, 0, cols, whole / MR);
        }
    } else {
        for row in (0..whole).step_by(MR) {
            row_block::<FUSED, MR, F>(pass, factors, out, row, cols, 1);
        }
    }
    for (row, rows) in [(whole, first), (whole + first, second)] {
        match rows {
            0 => {}
            1 => row_block::<FUSED, 1, F>(pass, factors, out, row, cols, 1),
            2 => row_block::<FUSED, 2, F>(pass, factors, out, row, cols, 1),
            3 => row_block::<FUSED, 3, F>(pass, factors, out, row, cols, 1),
            4 => row_block::<FUSED, 4, F>(pass, factors, out, row, cols, 1),
            // Two groups of four alike take one call.
            8 => row_block::<FUSED, 4, F>(pass, factors, out, row, cols, 2),
            _ => row_block::<FUSED, 5, F>(pass, factors, out, row, cols, 1),
        }
    }
}
/// How `m` rows divide into groups: rows in full groups, then two more groups. Each sum waits for the
/// one before it, four cycles for a fused multiply-add, and a group of fewer than four rows hasn't
/// enough sums in flight to fill them. So what is left over is evened out with the last full group. Four rows leave no
/// sums to spare, so a single column block spreads them too. Across a strip of blocks that cost 3 to 8%.
const fn row_groups(m: usize, cols: usize) -> [usize; 3] {
    match (m >= MR, m % MR) {
        (true, 1) => [m - 7, 4, 3],
        (true, 2) if cols >= 2 * NR && cols.is_multiple_of(NR) => [m - 8, 8, 0],
        (true, 2) => [m - 8, 4, 4],
        (true, 3) => [m - 9, 5, 4],
        (true, 4) if cols <= NR => [m - 10, 5, 5],
        (_, rest) => [m - rest, rest, 0],
    }
}

/// Most elements of `b` a single row reads by [`panels`]. Past them, columns `PANEL` apart in rows far
/// apart defeat the prefetcher, and streaming whole rows costs less: 12% less at 1x256x256, 28% at
/// 1x1000x1024.
const PANELS_UP_TO: usize = 16_384;
/// `PANEL` columns of one output row from `column`, held in registers across every row of `b` and
/// stored once. Each element still adds its products in increasing `k`: the bits streaming gives, 13 to
/// 41% sooner at 1x64x64, 1x128x128 and 1x64x192.
#[inline(always)]
fn panel<const FUSED: bool, const PANEL: usize>(
    a: &[Element],
    b: &[Element],
    n: usize,
    column: usize,
    out: &mut [Element],
) {
    let mut sums = [0.0f32; PANEL];
    for (row, scale) in b.chunks_exact(n).zip(a) {
        let (scale, factors) = (read(*scale), &row[column..][..PANEL]);
        for l in 0..PANEL {
            sums[l] = if FUSED { scale.mul_add(read(factors[l]), sums[l]) } else { sums[l] + scale * read(factors[l]) };
        }
    }
    for (slot, sum) in out[column..][..PANEL].iter_mut().zip(sums) {
        *slot = sum.to_le_bytes();
    }
}
/// [`ragged`] in AVX2, with its sums in registers: `V` vectors of eight, the last one ragged when `width`
/// isn't whole vectors. Loads and stores past `width` are masked, so nothing outside the row is read or
/// written, and each lane adds the same products in the same order as the generic version.
///
/// # Safety
/// `avx2` and `fma` must be available, whether `FUSED` or not. `width` is at most `8 * V`, and
/// `column + width` is inside every row of `b` and inside `out`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::cast_ptr_alignment)] // Every access below tolerates any alignment.
unsafe fn ragged_avx<const FUSED: bool, const V: usize>(
    a: &[Element],
    b: &[Element],
    n: usize,
    column: usize,
    width: usize,
    out: &mut [Element],
) {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_maskload_ps, _mm256_maskstore_ps,
        _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let (full, rest) = (width / 8, width % 8);
    let mask = lane_mask(if rest == 0 { 8 } else { rest });
    let mut sums: [__m256; V] = [_mm256_setzero_ps(); V];
    for (row, scale) in b.chunks_exact(n).zip(a) {
        let x = _mm256_set1_ps(read(*scale));
        let base = row[column..].as_ptr().cast::<f32>();
        for (v, sum) in sums.iter_mut().enumerate() {
            // SAFETY: the caller's bounds put `full` whole vectors, and `rest` masked lanes, inside `row`.
            let factor: __m256 = if v < full {
                unsafe { _mm256_loadu_ps(base.add(v * 8)) }
            } else {
                unsafe { _mm256_maskload_ps(base.add(v * 8), mask) }
            };
            *sum = if FUSED { _mm256_fmadd_ps(x, factor, *sum) } else { _mm256_add_ps(*sum, _mm256_mul_ps(x, factor)) };
        }
    }
    let target = out[column..].as_mut_ptr().cast::<f32>();
    for (v, sum) in sums.into_iter().enumerate() {
        if v < full {
            // SAFETY: as above, for the stores.
            unsafe { _mm256_storeu_ps(target.add(v * 8), sum) };
        } else if v == full && rest > 0 {
            // SAFETY: as above, for the masked store.
            unsafe { _mm256_maskstore_ps(target.add(v * 8), mask, sum) };
        }
    }
    let _ = rest;
}
/// Runs a product's ragged panels in [`ragged_avx`] when the CPU has the features; answers whether it did.
#[cfg(target_arch = "x86_64")]
fn ragged_vectors<const FUSED: bool>(a: &[Element], b: &[Element], n: usize, out: &mut [Element]) -> bool {
    // Both, strict or not: they are what `ragged_avx` is compiled for.
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return false;
    }
    let mut column = 0;
    while column < n {
        let width = (n - column).min(RAGGED_MAX);
        // SAFETY: the features were checked above; `width` fits its vectors, and `column + width <= n`
        // keeps every access inside `b`'s rows, `a` and `out`.
        unsafe {
            match width.div_ceil(8) {
                1 => ragged_avx::<FUSED, 1>(a, b, n, column, width, out),
                2 => ragged_avx::<FUSED, 2>(a, b, n, column, width, out),
                3 => ragged_avx::<FUSED, 3>(a, b, n, column, width, out),
                4 => ragged_avx::<FUSED, 4>(a, b, n, column, width, out),
                5 => ragged_avx::<FUSED, 5>(a, b, n, column, width, out),
                6 => ragged_avx::<FUSED, 6>(a, b, n, column, width, out),
                7 => ragged_avx::<FUSED, 7>(a, b, n, column, width, out),
                8 => ragged_avx::<FUSED, 8>(a, b, n, column, width, out),
                _ => ragged_avx::<FUSED, 9>(a, b, n, column, width, out),
            }
        }
        column += width;
    }
    true
}
#[cfg(not(target_arch = "x86_64"))]
fn ragged_vectors<const FUSED: bool>(_: &[Element], _: &[Element], _: usize, _: &mut [Element]) -> bool {
    false
}
/// The most columns [`ragged`] takes in one panel: nine vectors of sums.
const RAGGED_MAX: usize = 72;
/// `width` columns from `column` (at most `SIZE`, a whole number of vectors), as one panel of `SIZE`
/// sums: lanes past `width` read no factor and their sums are never stored.
#[inline(always)]
fn ragged<const FUSED: bool, const SIZE: usize>(
    a: &[Element],
    b: &[Element],
    n: usize,
    column: usize,
    width: usize,
    out: &mut [Element],
) {
    let mut sums = [0.0f32; SIZE];
    let (vectors, _) = sums.as_chunks_mut::<8>();
    for (row, scale) in b.chunks_exact(n).zip(a) {
        let scale = read(*scale);
        // Whole vectors of the row's factors, then its ragged vector zero-padded: a fixed-size loop over
        // each, which the compiler can keep in registers. Lanes past `width` get zero factors and are
        // never stored.
        let (whole, rest) = row[column..column + width].as_chunks::<8>();
        for (sums, factors) in vectors.iter_mut().zip(whole) {
            for (sum, factor) in sums.iter_mut().zip(factors) {
                let factor = read(*factor);
                *sum = if FUSED { scale.mul_add(factor, *sum) } else { *sum + scale * factor };
            }
        }
        if !rest.is_empty() {
            let mut padded: [Element; 8] = [[0; 4]; 8];
            padded[..rest.len()].copy_from_slice(rest);
            let sums = &mut vectors[whole.len()];
            for (sum, factor) in sums.iter_mut().zip(padded) {
                let factor = read(factor);
                *sum = if FUSED { scale.mul_add(factor, *sum) } else { *sum + scale * factor };
            }
        }
    }
    for (slot, sum) in out[column..column + width].iter_mut().zip(sums) {
        *slot = sum.to_le_bytes();
    }
}
/// One output row, streaming `b` by rows. Four rows at a time hold each output in a register across
/// four products, instead of loading and storing it for each one.
#[inline(always)]
fn stream_row<const FUSED: bool>(a: &[Element], b: &[Element], n: usize, out: &mut [Element]) {
    let term = |sum: f32, scale: f32, factor: Element| {
        if FUSED { scale.mul_add(read(factor), sum) } else { sum + scale * read(factor) }
    };
    const STREAM_ROWS: usize = 4;
    const STREAM_WIDTH: usize = 8;
    // Whole vectors only: a column left over would be one chain of dependent sums, alone where streaming
    // overlaps it with the others, 4 to 30% slower at 1x64x2, 1x200x81 and 1x300x50.
    if a.len() * n <= PANELS_UP_TO && n.is_multiple_of(8) {
        let mut column = 0;
        while column < n {
            let width = [64, 32, 16, 8].into_iter().find(|width| *width <= n - column).unwrap_or(8);
            match width {
                64 => panel::<FUSED, 64>(a, b, n, column, out),
                32 => panel::<FUSED, 32>(a, b, n, column, out),
                16 => panel::<FUSED, 16>(a, b, n, column, out),
                _ => panel::<FUSED, 8>(a, b, n, column, out),
            }
            column += width;
        }
        return;
    }
    // Widths that aren't whole vectors: up to nine vectors of sums in one panel, the last one ragged. A
    // short tail of its own is a single chain of dependent sums; nine chains keep the units busy. Each
    // valid lane still adds its products in increasing `k`, from +0, as in every panel.
    if a.len() * n <= PANELS_UP_TO && !n.is_multiple_of(8) && n >= 8 {
        if ragged_vectors::<FUSED>(a, b, n, out) {
            return;
        }
        {
            let mut column = 0;
            while column < n {
                let width = (n - column).min(RAGGED_MAX);
                match width.next_multiple_of(8) {
                    8 => ragged::<FUSED, 8>(a, b, n, column, width, out),
                    16 => ragged::<FUSED, 16>(a, b, n, column, width, out),
                    24 => ragged::<FUSED, 24>(a, b, n, column, width, out),
                    32 => ragged::<FUSED, 32>(a, b, n, column, width, out),
                    40 => ragged::<FUSED, 40>(a, b, n, column, width, out),
                    48 => ragged::<FUSED, 48>(a, b, n, column, width, out),
                    56 => ragged::<FUSED, 56>(a, b, n, column, width, out),
                    64 => ragged::<FUSED, 64>(a, b, n, column, width, out),
                    _ => ragged::<FUSED, 72>(a, b, n, column, width, out),
                }
                column += width;
            }
            return;
        }
    }
    out.fill([0; 4]);
    let (scales, rest) = a.as_chunks::<STREAM_ROWS>();
    let mut rows = b.chunks_exact(n);
    for scale in scales {
        let s = scale.map(read);
        let lanes: [&[Element]; STREAM_ROWS] = std::array::from_fn(|_| rows.next().expect("k rows of n columns"));
        let (blocks, tail) = out.as_chunks_mut::<STREAM_WIDTH>();
        let [r0, r1, r2, r3] = lanes.map(|lane| lane.as_chunks::<STREAM_WIDTH>());
        for ((((block, x0), x1), x2), x3) in blocks.iter_mut().zip(r0.0).zip(r1.0).zip(r2.0).zip(r3.0) {
            let (mut sums, x0, x1, x2, x3) = (block.map(read), *x0, *x1, *x2, *x3);
            for l in 0..STREAM_WIDTH {
                sums[l] = term(term(term(term(sums[l], s[0], x0[l]), s[1], x1[l]), s[2], x2[l]), s[3], x3[l]);
            }
            *block = sums.map(f32::to_le_bytes);
        }
        for ((((slot, x0), x1), x2), x3) in tail.iter_mut().zip(r0.1).zip(r1.1).zip(r2.1).zip(r3.1) {
            *slot = term(term(term(term(read(*slot), s[0], *x0), s[1], *x1), s[2], *x2), s[3], *x3).to_le_bytes();
        }
    }
    for (scale, row) in rest.iter().zip(rows) {
        let scale = read(*scale);
        for (slot, factor) in out.iter_mut().zip(row) {
            *slot = term(read(*slot), scale, *factor).to_le_bytes();
        }
    }
}

/// Elements in the lanes of [`relaxed_dot`], and the shortest row it pays for: the ordered kernel
/// overlaps four rows in the pipeline, which beats combining lanes for every row until then.
const RELAXED_LANES: usize = 32;
const RELAXED_FROM: usize = 64;

/// A dot product under `Numeric::Fast`, accumulated in fixed lanes and combined in a fixed order.
/// The lane count is not the vector width, so this gives the same bits on every fusing CPU. Rounding
/// differs from an ordered sum's but stays within the bound both have, which
/// [`crate::compute::Numeric::Fast`] states with its terms and its condition.
#[inline(always)]
fn relaxed_dot(a: &[Element], b: &[Element]) -> f32 {
    let (left, left_tail) = a.as_chunks::<RELAXED_LANES>();
    let (right, right_tail) = b.as_chunks::<RELAXED_LANES>();
    let mut lanes = [[0.0f32; 8]; 4];
    for (x, y) in left.iter().zip(right) {
        for (r, lane) in lanes.iter_mut().enumerate() {
            for (l, sum) in lane.iter_mut().enumerate() {
                *sum = read(x[r * 8 + l]).mul_add(read(y[r * 8 + l]), *sum);
            }
        }
    }
    let [l0, l1, l2, l3] = lanes;
    let s: [f32; 8] = std::array::from_fn(|l| (l0[l] + l2[l]) + (l1[l] + l3[l]));
    let total = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
    left_tail.iter().zip(right_tail).fold(total, |sum, (x, y)| read(*x).mul_add(read(*y), sum))
}

/// One output column: independent ordered sums, four at once, overlapping in the pipeline.
#[inline(always)]
fn column_rows<const FUSED: bool>(a: &[Element], b: &[Element], k: usize, out: &mut [Element]) {
    if FUSED && k >= RELAXED_FROM {
        for (slot, row) in out.iter_mut().zip(a.chunks_exact(k)) {
            *slot = relaxed_dot(row, b).to_le_bytes();
        }
        return;
    }
    const ROWS: usize = 4;
    let term = |sum: f32, left: Element, right: f32| {
        if FUSED { read(left).mul_add(right, sum) } else { sum + read(left) * right }
    };
    let (groups, rest) = out.as_chunks_mut::<ROWS>();
    let mut rows = a.chunks_exact(k);
    for group in groups {
        let mut next = || &rows.next().expect("m rows of k columns")[..b.len()];
        let lanes = [next(), next(), next(), next()];
        let mut sums = [0.0f32; ROWS];
        for (p, weight) in b.iter().enumerate() {
            let weight = read(*weight);
            for (sum, lane) in sums.iter_mut().zip(&lanes) {
                *sum = term(*sum, lane[p], weight);
            }
        }
        *group = sums.map(f32::to_le_bytes);
    }
    for (slot, row) in rest.iter_mut().zip(rows) {
        let sum = row.iter().zip(b).fold(0.0f32, |sum, (left, right)| term(sum, *left, read(*right)));
        *slot = sum.to_le_bytes();
    }
}

/// Fewest rows for [`column_eights_avx2`] and [`column_eights_fma`], a vector of sums, and fewest
/// products a row: one block of columns.
#[cfg(target_arch = "x86_64")]
const COLUMN_ROWS: usize = 8;
#[cfg(target_arch = "x86_64")]
const COLUMN_BLOCK: usize = 4;
/// Whether one output column of `m` rows, each of `k` products, is computed eight rows at once. A fused
/// row long enough for [`relaxed_dot`] keeps its bits, which are another order's.
#[cfg(target_arch = "x86_64")]
const fn column_by_eights(m: usize, k: usize, fused: bool) -> bool {
    m >= COLUMN_ROWS && k >= COLUMN_BLOCK && !(fused && k >= RELAXED_FROM)
}
/// One output column, eight rows at once: [`column_rows`]' sums, each still adding its products in
/// increasing `k` from +0, so the same bits. `a` lies by rows and a vector of sums wants a column of it,
/// which four columns of eight rows give when turned in registers: eight shuffles for thirty-two
/// products, against a load, a product and a sum for each one, a row at a time. The last columns of a
/// row and the last rows of the column are computed by a block moved back to end with them, over
/// elements already read, which changes no sum.
#[cfg(target_arch = "x86_64")]
macro_rules! column_kernel {
    ($name:ident, $features:literal, $fused:literal) => {
        /// Says whether it wrote a NaN, as [`KernelFn`] does.
        ///
        /// # Safety
        ///
        /// [`ProductFn`]'s, for one column of at least [`COLUMN_ROWS`] rows, each of at least
        /// [`COLUMN_BLOCK`] products.
        #[target_feature(enable = $features)]
        #[allow(clippy::cast_ptr_alignment)] // Every access below tolerates any alignment.
        unsafe fn $name(
            out: *mut Element,
            a: *const Element,
            b: *const Element,
            _: *const Element,
            product: &Product,
        ) -> u32 {
            use std::arch::x86_64::{
                __m256, _CMP_UNORD_Q, _mm_loadu_ps, _mm256_castps128_ps256, _mm256_cmp_ps, _mm256_insertf128_ps,
                _mm256_movemask_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_shuffle_ps, _mm256_storeu_ps,
                _mm256_unpackhi_ps, _mm256_unpacklo_ps,
            };
            const ROWS: usize = COLUMN_ROWS;
            const BLOCK: usize = COLUMN_BLOCK;
            let &Product { m, k, .. } = product;
            debug_assert!(m >= ROWS && k >= BLOCK);
            let (rows, weights, target) = (a.cast::<f32>(), b.cast::<f32>(), out.cast::<f32>());
            let mut group = 0;
            let mut found = 0;
            loop {
                // The last eight rows, where fewer are left.
                let first = group.min(m - ROWS);
                // SAFETY: the caller's: `a` has `m` rows of `k` elements, `b` has `k` weights and `out`
                // room for `m` sums. `first + 8 <= m` and every `at + 4 <= k`, so every row read
                // is one of the `m`, every element read of it and every weight one of its `k`, and the
                // eight sums stored are inside `out`. Every access tolerates any alignment, and x86 is
                // little-endian, so these are the f32s `read` would give.
                unsafe {
                    // The first row of each half of the eight, and from each its rows by the same four steps,
                    // which leaves the addresses to the instructions: eight pointers would live on the stack.
                    let (upper, lower) = (rows.add(first * k), rows.add((first + 4) * k));
                    let steps = [0, k, 2 * k, 3 * k];
                    // Four columns from `at` on, each of the eight rows: row `r` goes in the low half of a
                    // vector and row `r + 4` in the high, and four such vectors turn inside their halves.
                    let turned = |at: usize| -> [__m256; BLOCK] {
                        let (upper, lower) = (upper.add(at), lower.add(at));
                        let lines: [__m256; 4] = std::array::from_fn(|r| {
                            let (low, high) = (_mm_loadu_ps(upper.add(steps[r])), _mm_loadu_ps(lower.add(steps[r])));
                            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(low), high)
                        });
                        let even = _mm256_unpacklo_ps(lines[0], lines[1]);
                        let odd = _mm256_unpackhi_ps(lines[0], lines[1]);
                        let more = _mm256_unpacklo_ps(lines[2], lines[3]);
                        let last = _mm256_unpackhi_ps(lines[2], lines[3]);
                        [
                            _mm256_shuffle_ps::<0x44>(even, more),
                            _mm256_shuffle_ps::<0xee>(even, more),
                            _mm256_shuffle_ps::<0x44>(odd, last),
                            _mm256_shuffle_ps::<0xee>(odd, last),
                        ]
                    };
                    let weight = |index: usize| _mm256_set1_ps(weights.add(index).read_unaligned());
                    let mut sums = _mm256_setzero_ps();
                    let mut done = 0;
                    while done + BLOCK <= k {
                        for (lane, column) in turned(done).into_iter().enumerate() {
                            sums = column_step::<$fused>(sums, column, weight(done + lane));
                        }
                        done += BLOCK;
                    }
                    if done < k {
                        // The last four columns: those before `done` are added already.
                        let at = k - BLOCK;
                        for (lane, column) in turned(at).into_iter().enumerate() {
                            if at + lane >= done {
                                sums = column_step::<$fused>(sums, column, weight(at + lane));
                            }
                        }
                    }
                    _mm256_storeu_ps(target.add(first), sums);
                    found |= _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(sums, sums));
                }
                if first + ROWS >= m {
                    return found.cast_unsigned();
                }
                group += ROWS;
            }
        }
    };
}
/// `sum + left * right`, rounded once if `FUSED` and twice if not, as [`column_rows`] rounds it.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn column_step<const FUSED: bool>(
    sum: std::arch::x86_64::__m256,
    left: std::arch::x86_64::__m256,
    right: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_mul_ps};
    // SAFETY: only the kernels above call this, each with the features its `FUSED` needs.
    unsafe { if FUSED { _mm256_fmadd_ps(left, right, sum) } else { _mm256_add_ps(sum, _mm256_mul_ps(left, right)) } }
}
#[cfg(target_arch = "x86_64")]
column_kernel!(column_eights_avx2, "avx2", false);
#[cfg(target_arch = "x86_64")]
column_kernel!(column_eights_fma, "avx2,fma", true);

/// One packing pass per block of rows of `b` and per block of its columns, in the order `matmul_body`
/// reads them.
fn passes(k: usize, n: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    let widest = column_block(k);
    (0..n).step_by(widest).flat_map(move |first| {
        let cols = (n - first).min(widest);
        (0..k).step_by(K_BLOCK).map(move |start| (start, (start + K_BLOCK).min(k), first, cols))
    })
}
fn pass_elements(start: usize, end: usize, cols: usize) -> usize {
    (end - start) * (cols / NR * NR + remainder_width(cols % NR))
}
/// Elements [`prepare_right`] writes for a `k x n` operand.
pub(crate) fn prepared_right_elements(k: usize, n: usize) -> usize {
    if k == 0 {
        return 0;
    }
    passes(k, n).map(|(start, end, _, cols)| pass_elements(start, end, cols)).sum()
}
/// Packs all of `b`, every pass adjacent, in the order `matmul_body` reads them.
pub(crate) fn prepare_right(b: &[Element], k: usize, n: usize, mut pack: &mut [Element]) {
    if k == 0 {
        return;
    }
    for (start, end, first, cols) in passes(k, n) {
        let (pass, rest) = pack.split_at_mut(pass_elements(start, end, cols));
        pack_pass(b, n, first, cols, start, end, pass);
        pack = rest;
    }
}
/// The column blocks of every pass, in the order a whole packing holds them.
fn packed_blocks(k: usize, n: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    passes(k, n).flat_map(|(start, end, first, cols)| {
        (0..cols).step_by(NR).map(move |column| (start, end, first + column, (cols - column).min(NR)))
    })
}
/// Where `shares` workers packing all of `b` together divide it: each one's first column block, and
/// how many elements it writes. Shares that would be empty are left out.
pub(crate) fn packing_shares(k: usize, n: usize, shares: usize) -> Vec<(usize, usize)> {
    let total = prepared_right_elements(k, n);
    let mut divided: Vec<(usize, usize)> = Vec::with_capacity(shares);
    let mut before = 0;
    for (index, (start, end, _, cols)) in packed_blocks(k, n).enumerate() {
        let elements = pass_elements(start, end, cols);
        if divided.len() * total <= before * shares {
            divided.push((index, 0));
        }
        divided.last_mut().expect("the first block starts a share").1 += elements;
        before += elements;
    }
    divided
}
/// Packs one worker's share, from column block `block` until `pack` is full.
pub(crate) fn prepare_right_share(b: &[Element], k: usize, n: usize, block: usize, mut pack: &mut [Element]) {
    for (start, end, first, cols) in packed_blocks(k, n).skip(block) {
        if pack.is_empty() {
            break;
        }
        let (this, rest) = pack.split_at_mut(pass_elements(start, end, cols));
        pack_pass(b, n, first, cols, start, end, this);
        pack = rest;
    }
}
/// Rows of `a` per column panel, one lane each.
pub(crate) const PANEL: usize = NR;
/// Rows of `a` per row group of the block kernels. Sharing a product out at a multiple of this, or of
/// [`PANEL`] for prepared panels, gives each worker the same kernels a single thread would run.
pub(crate) const ROW_GROUP: usize = MR;
/// Elements [`prepare_left`] writes for an `m x k` operand.
pub(crate) const fn prepared_left_elements(m: usize, k: usize) -> usize {
    (m / PANEL * PANEL + remainder_width(m % PANEL)) * k
}
/// Packs `a` as column panels: for each panel of rows and each column of `a`, one lane per row.
pub(crate) fn prepare_left(a: &[Element], m: usize, k: usize, panels: &mut [Element]) {
    if k == 0 {
        return;
    }
    let whole = m / PANEL * PANEL;
    let mut rest = panels;
    let mut row = 0;
    while row < m {
        let lanes = if row < whole { PANEL } else { remainder_width(m - whole) };
        let (panel, after) = rest.split_at_mut(lanes * k);
        for (p, column) in panel.chunks_exact_mut(lanes).enumerate() {
            for (lane, slot) in column.iter_mut().enumerate() {
                *slot = if row + lane < m { a[(row + lane) * k + p] } else { [0; 4] };
            }
        }
        rest = after;
        row += lanes;
    }
}
/// A weight matrix in column panels times one column: every strict addition of every row happens in
/// increasing `k`, across SIMD lanes rather than one register per row.
#[inline(always)]
fn panels_times_column<const FUSED: bool>(panels: &[Element], b: &[Element], k: usize, out: &mut [Element]) {
    let m = out.len();
    let whole = m / PANEL * PANEL;
    let tail = m - whole;
    for start in (0..k).step_by(K_BLOCK) {
        let end = (start + K_BLOCK).min(k);
        let rows = end - start;
        let scales = [&b[start..end]];
        let fresh = start == 0;
        for row in (0..whole).step_by(PANEL) {
            let columns = &panels[row * k + start * PANEL..][..rows * PANEL];
            let factors = columns.as_chunks::<PANEL>().0.iter().copied();
            let at = Block { base: row, stride: 0, cols: PANEL, fresh };
            micro::<FUSED, 1, PANEL>(scales, rows, factors, out, at);
        }
        let last = &panels[whole * k..];
        let at = Block { base: whole, stride: 0, cols: tail, fresh };
        match remainder_width(tail) {
            0 => {}
            NR_NARROW => {
                let columns = &last[start * NR_NARROW..][..rows * NR_NARROW];
                micro::<FUSED, 1, NR_NARROW>(scales, rows, columns.as_chunks::<NR_NARROW>().0.iter().copied(), out, at);
            }
            _ => {
                let columns = &last[start * NR..][..rows * NR];
                micro::<FUSED, 1, NR>(scales, rows, columns.as_chunks::<NR>().0.iter().copied(), out, at);
            }
        }
    }
}

/// Bytes of scratch `matmul` needs: one pass of `b`, packed by column block. Nothing when the call
/// does no packing, which includes every product with no elements or no inner dimension and every
/// product with a single row group to read the packing.
pub(crate) fn matmul_scratch(m: usize, k: usize, n: usize, isa: Isa) -> usize {
    let vectors = has_vectors(isa);
    // The textbook loop packs nothing, and allocating for it would cost more than it does.
    if tiny_by_loop(m, k, n, vectors) || reads_in_place(m, k, n, vectors) || n <= 1 {
        return 0;
    }
    let block = column_block(k);
    let widest = if n >= block { block } else { n / NR * NR + remainder_width(n % NR) };
    k.min(K_BLOCK) * widest * 4
}

/// Most elements of `b` a product reads where they are, however often: they all fit the first-level
/// cache, so a packing would only copy them from one place in it to another.
const IN_PLACE: usize = 8192;
/// Most elements of `b` a product reads where they are when it reads them few times, and the most
/// products it may do that for: past either, packing costs less than reading rows spread out.
const IN_PLACE_BRIEFLY: usize = 40_960;
const BRIEF_PRODUCTS: usize = 3 << 19;
/// Whether a product packs nothing, because `b` is small or a packing would be read too few times to
/// repay it. Only the explicit kernels read a partial column block of `b` in place at no extra cost,
/// so without them only a single row group does.
fn reads_in_place(m: usize, k: usize, n: usize, vectors: bool) -> bool {
    let elements = k.saturating_mul(n);
    m <= MR
        || vectors
            && (elements <= IN_PLACE || elements <= IN_PLACE_BRIEFLY && m.saturating_mul(elements) <= BRIEF_PRODUCTS)
}
/// Whether `isa` has the explicit kernels.
pub(crate) const fn has_vectors(isa: Isa) -> bool {
    cfg!(target_arch = "x86_64") && matches!(isa, Isa::Avx2 | Isa::Fma)
}

/// Most scalar products a plain loop beats the block machinery at, whose setup and partial blocks
/// cost more than this many multiply-adds.
const TINY_PRODUCT: usize = 512;
/// The same where the explicit kernels are: they take over almost at once.
const TINIEST_PRODUCT: usize = 16;
/// Whether a product packs nothing for being so small. The textbook loop computes it, unless it is one row
/// or one column: those have their own kernels, with their own bits for a long `k` under `Numeric::Fast`.
pub(crate) fn tiny_by_loop(m: usize, k: usize, n: usize, vectors: bool) -> bool {
    let products = m.saturating_mul(k).saturating_mul(n);
    let most = if vectors && m > 1 && n > 1 { TINIEST_PRODUCT } else { TINY_PRODUCT };
    products <= most
}
/// A small product by the textbook loop, each element adding its products in increasing `k`.
#[inline(always)]
fn tiny_product<const FUSED: bool>(a: &[Element], b: &[Element], k: usize, n: usize, out: &mut [Element]) {
    out.fill([0; 4]);
    for (row, sums) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
        for (scale, factors) in row.iter().zip(b.chunks_exact(n)) {
            let scale = read(*scale);
            for (sum, factor) in sums.iter_mut().zip(factors) {
                let value = read(*sum);
                let factor = read(*factor);
                *sum = (if FUSED { scale.mul_add(factor, value) } else { value + scale * factor }).to_le_bytes();
            }
        }
    }
}
/// [`tiny_product`] for sizes known while compiling, each row of sums in one vector `V` of `N` lanes and
/// each sum built in the same order from the same zero: so the same bits, with no loops left to count.
/// Says whether it wrote a NaN, as [`KernelFn`] does.
///
/// # Safety
///
/// The host has `V`'s instructions, `a` is valid for reading `M * K` elements and `b` for `K * N`, and
/// `out` for writing `M * N`, none of which is in the other two.
#[inline(always)]
unsafe fn fixed_product<V: Lanes, const FUSED: bool, const M: usize, const K: usize>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
) -> u32 {
    // SAFETY: the caller's: `V::COUNT` is `N`.
    unsafe {
        let factors: [V; K] = std::array::from_fn(|p| V::load(b.add(p * V::COUNT)));
        let sums: [V; M] = std::array::from_fn(|i| {
            let mut sum = V::splat(0.0);
            for (p, factor) in factors.into_iter().enumerate() {
                let scale = V::splat(read(*a.add(i * K + p)));
                sum = if FUSED { scale.mul_add(factor, sum) } else { sum.add(scale.mul(factor)) };
            }
            sum.store(out.add(i * V::COUNT));
            sum
        });
        let mut marks = sums[0].unordered(sums[1 % M]);
        for i in (2..M).step_by(2) {
            marks = marks.or(sums[i].unordered(sums[(i + 1).min(M - 1)]));
        }
        marks.any()
    }
}
/// The vector of `N` lanes a fixed product's rows are, among an instantiation's.
trait Row<const N: usize>: Arch {
    type Lanes: Lanes;
}
macro_rules! rows {
    ($name:ident, $three:ty) => {
        impl Row<2> for $name {
            type Lanes = <$name as Arch>::Pair;
        }
        impl Row<3> for $name {
            type Lanes = $three;
        }
        impl Row<4> for $name {
            type Lanes = <$name as Arch>::Narrow;
        }
    };
}
#[cfg(target_arch = "x86_64")]
rows!(Base, lanes::x86::Three);
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
rows!(Base, lanes::arm::Three);
#[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
rows!(Base, lanes::Array<3>);
#[cfg(target_arch = "x86_64")]
rows!(Avx2, lanes::x86::Three);
#[cfg(target_arch = "x86_64")]
rows!(Fma, lanes::x86::ThreeFused);
/// # Safety
///
/// [`ProductFn`]'s.
unsafe fn fixed_base<const M: usize, const K: usize, const N: usize>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    _: *const Element,
    _: &Product,
) -> u32
where
    Base: Row<N>,
{
    // SAFETY: the caller's.
    unsafe { fixed_product::<<Base as Row<N>>::Lanes, false, M, K>(out, a, b) }
}
/// # Safety
///
/// [`ProductFn`]'s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fixed_avx2<const M: usize, const K: usize, const N: usize>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    _: *const Element,
    _: &Product,
) -> u32
where
    Avx2: Row<N>,
{
    // SAFETY: the caller's.
    unsafe { fixed_product::<<Avx2 as Row<N>>::Lanes, false, M, K>(out, a, b) }
}
/// # Safety
///
/// [`ProductFn`]'s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fixed_fma<const M: usize, const K: usize, const N: usize>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    _: *const Element,
    _: &Product,
) -> u32
where
    Fma: Row<N>,
{
    // SAFETY: the caller's.
    unsafe { fixed_product::<<Fma as Row<N>>::Lanes, true, M, K>(out, a, b) }
}
/// Eight square, fused: one vector of sums for each row.
///
/// # Safety
///
/// [`ProductFn`]'s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fixed_eight(out: *mut Element, a: *const Element, b: *const Element, _: *const Element, _: &Product) -> u32 {
    // SAFETY: the caller's.
    unsafe { fixed_product::<lanes::x86::EightFused, true, 8, 8>(out, a, b) }
}

/// Which kernel computes a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum How {
    /// The loop compiled for its size.
    Fixed,
    /// The asm kernels' calls, planned.
    #[cfg(target_arch = "x86_64")]
    Planned,
    /// One pass of the block kernels over `b` where it lies.
    #[cfg(target_arch = "x86_64")]
    InPlace,
    /// Whole rows of few columns in registers.
    #[cfg(target_arch = "x86_64")]
    Narrow,
    /// The kernel for one row or one column.
    Vector,
    /// [`matmul`] with nothing to pack into: the textbook loop, or passes over a `b` small enough to read
    /// where it lies.
    Unpacked,
}
/// A product into the first argument from `a` and `b`, all whole and in row-major order, of the sizes it
/// was made for. Says whether it wrote a NaN, as [`KernelFn`] does.
///
/// # Safety
///
/// `a` is valid for reading the product's `m * k` elements and `b` for `k * n`, and the first argument
/// for writing `m * n`, none of which is in the other two. The host has the instructions the product was
/// made for. The fourth argument is null, or, for a product that is a [`Product::layer`], may be valid for
/// reading a row of `n` elements that are not in the first either.
pub(super) type ProductFn = unsafe fn(*mut Element, *const Element, *const Element, *const Element, &Product) -> u32;
/// A product that packs nothing, with its kernel chosen for its size: choosing one for a small product
/// costs more than its arithmetic does.
#[derive(Debug)]
pub(crate) struct Product {
    kernel: ProductFn,
    m: usize,
    k: usize,
    n: usize,
    how: How,
    /// Whether each sum is rectified before it is written: for [`Product::layer`], which only x86-64 has.
    #[cfg(target_arch = "x86_64")]
    rectified: bool,
    #[cfg(target_arch = "x86_64")]
    plan: Option<Planned>,
}
impl Product {
    /// The kernel `Program::lone_product` would compute this product by with `isa`, in its order, if that
    /// packs nothing.
    pub(crate) fn new(m: usize, k: usize, n: usize, isa: Isa) -> Option<Self> {
        assert!(isa.available(), "{isa:?} is not available on this host");
        let of = |kernel: ProductFn, how: How| {
            Some(Self {
                kernel,
                m,
                k,
                n,
                how,
                #[cfg(target_arch = "x86_64")]
                rectified: false,
                #[cfg(target_arch = "x86_64")]
                plan: None,
            })
        };
        if let Some(fixed) = fixed_loop(m, k, n, isa) {
            return of(fixed, How::Fixed);
        }
        #[cfg(target_arch = "x86_64")]
        if m > 1
            && super::narrow::soonest(m, k, n, isa)
            && let Some(narrow) = super::narrow::narrow_loop(m, k, n, isa)
        {
            return of(narrow, How::Narrow);
        }
        #[cfg(target_arch = "x86_64")]
        if lone_in_place(m, k, n, isa) {
            if isa == Isa::Fma
                && let Some(plan) = Planned::new(m, k, n)
            {
                let how = How::Planned;
                return Some(Self { kernel: planned_product, m, k, n, how, rectified: false, plan: Some(plan) });
            }
            return of(if isa == Isa::Fma { in_place::<true> } else { in_place::<false> }, How::InPlace);
        }
        if matmul_scratch(m, k, n, isa) != 0 {
            return None;
        }
        if let Some(vector) = vector_loop(m, k, n, isa) {
            return of(vector, How::Vector);
        }
        of(
            match isa {
                Isa::Baseline => unpacked::<0>,
                Isa::Avx2 => unpacked::<1>,
                Isa::Fma => unpacked::<2>,
            },
            How::Unpacked,
        )
    }
    #[cfg(test)]
    pub(crate) fn how(&self) -> How {
        self.how
    }
    /// The same product for [`Product::run_layer`]: with a row added to each of its rows, if a run gives one,
    /// and then each element rectified if `rectified`. None where no kernel does that while the sums are
    /// still in registers.
    #[cfg_attr(not(target_arch = "x86_64"), allow(clippy::unused_self))] // No such kernel, whatever this is.
    pub(crate) fn layer(&self, rectified: bool, isa: Isa) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            let &Self { m, k, n, .. } = self;
            let kernel = super::narrow::narrow_loop(m, k, n, isa)?;
            Some(Self { kernel, m, k, n, how: How::Narrow, rectified, plan: None })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rectified, isa);
            None
        }
    }
    #[cfg(target_arch = "x86_64")]
    pub(super) fn rectified(&self) -> bool {
        self.rectified
    }
    /// The rows, the products to a sum and the columns.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn sizes(&self) -> (usize, usize, usize) {
        (self.m, self.k, self.n)
    }
    /// The bytes of `a`, of `b` and of the product.
    pub(crate) fn bytes(&self) -> [usize; 3] {
        let Self { m, k, n, .. } = *self;
        [m * k * 4, k * n * 4, m * n * 4]
    }
    /// The product into `out`, with any NaN the one NaN.
    ///
    /// # Safety
    ///
    /// `a` and `b` are valid for reading the product's [`Product::bytes`] and `out` for reading and writing
    /// them, and none of `out`'s is in the other two.
    #[inline(always)]
    pub(crate) unsafe fn run(&self, a: *const Element, b: *const Element, out: *mut Element) {
        // SAFETY: the caller's.
        unsafe { self.run_layer(a, b, std::ptr::null(), out) };
    }
    /// [`Product::run`] with `bias` added to each row, unless it is null.
    ///
    /// # Safety
    ///
    /// [`Product::run`]'s. If `bias` isn't null, the product is a [`Product::layer`] and `bias` is valid for
    /// reading a row of it, none of which is in `out`.
    #[inline(always)]
    pub(crate) unsafe fn run_layer(
        &self,
        a: *const Element,
        b: *const Element,
        bias: *const Element,
        out: *mut Element,
    ) {
        // SAFETY: the caller's. `new` found `isa` available, on a host whose features do not change.
        let found = unsafe { (self.kernel)(out, a, b, bias, self) };
        if found != 0 {
            // SAFETY: the caller's, and the kernel wrote every element.
            settle_each(unsafe { std::slice::from_raw_parts_mut(out, self.m * self.n) });
        }
    }
    /// The operands and the output as slices.
    ///
    /// # Safety
    ///
    /// [`ProductFn`]'s, for as long as the slices are used.
    #[inline(always)]
    unsafe fn slices<'a>(
        &self,
        out: *mut Element,
        a: *const Element,
        b: *const Element,
    ) -> (&'a mut [Element], &'a [Element], &'a [Element]) {
        let Self { m, k, n, .. } = *self;
        // SAFETY: the caller's.
        unsafe {
            (
                std::slice::from_raw_parts_mut(out, m * n),
                std::slice::from_raw_parts(a, m * k),
                std::slice::from_raw_parts(b, k * n),
            )
        }
    }
}
/// # Safety
///
/// [`ProductFn`]'s.
#[cfg(target_arch = "x86_64")]
unsafe fn planned_product(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    _: *const Element,
    product: &Product,
) -> u32 {
    let plan = product.plan.as_ref().expect("made with one");
    // SAFETY: the caller's: the plan was made for the product's sizes.
    unsafe {
        plan.walk(a, b, out);
        u32::from(any_nan(std::slice::from_raw_parts(out, product.m * product.n)))
    }
}
/// # Safety
///
/// [`ProductFn`]'s.
#[cfg(target_arch = "x86_64")]
unsafe fn in_place<const FUSED: bool>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    _: *const Element,
    product: &Product,
) -> u32 {
    // SAFETY: the caller's.
    let (out, a, b) = unsafe { product.slices(out, a, b) };
    // `lone_in_place` found the instantiation available, which the kernels this reaches rely on.
    one_pass::<FUSED>(a, b, (product.m, product.k, product.n, product.n), out);
    u32::from(any_nan(out))
}
/// By [`matmul`] with the `ISA`th instantiation.
///
/// # Safety
///
/// [`ProductFn`]'s.
unsafe fn unpacked<const ISA: usize>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    _: *const Element,
    product: &Product,
) -> u32 {
    // SAFETY: the caller's.
    let (out, a, b) = unsafe { product.slices(out, a, b) };
    let operands = Operands { a, b, k: product.k, n: product.n, stride: product.n, left: None, right: None };
    matmul(&operands, out.as_flattened_mut(), &mut [], [Isa::Baseline, Isa::Avx2, Isa::Fma][ISA]);
    u32::from(any_nan(out))
}
/// By a kernel for one row or one column, over slices.
macro_rules! vector_product {
    ($(#[$about:meta])* $name:ident, |$a:ident, $b:ident, $k:ident, $n:ident, $out:ident| $body:expr) => {
        $(#[$about])*
        /// # Safety
        ///
        /// [`ProductFn`]'s.
        unsafe fn $name(
            out: *mut Element,
            a: *const Element,
            b: *const Element,
            _: *const Element,
            product: &Product,
        ) -> u32 {
            // SAFETY: the caller's.
            let ($out, $a, $b) = unsafe { product.slices(out, a, b) };
            let ($k, $n) = (product.k, product.n);
            $body;
            u32::from(any_nan($out))
        }
    };
}
fn whole<'a>(a: &'a [Element], b: &'a [Element], k: usize, n: usize) -> Operands<'a> {
    Operands { a, b, k, n, stride: n, left: None, right: None }
}
vector_product!(vector_plain, |a, b, k, n, out| vector_body::<false>(&whole(a, b, k, n), out));
#[cfg(target_arch = "aarch64")]
vector_product!(vector_fused, |a, b, k, n, out| vector_body::<true>(&whole(a, b, k, n), out));
// SAFETY: `vector_loop` names each of the four below only for an instantiation found available.
#[cfg(target_arch = "x86_64")]
vector_product!(vector_strict, |a, b, k, n, out| unsafe { vector_avx2(&whole(a, b, k, n), out) });
#[cfg(target_arch = "x86_64")]
vector_product!(vector_fused, |a, b, k, n, out| unsafe { vector_fma(&whole(a, b, k, n), out) });
/// One row by `b`, `COUNT` vectors of sums wide and each held in a register down every row of `b`: the bits
/// [`stream_row`] gives, each sum adding its products in increasing `k` from +0. Says whether it wrote a
/// NaN, as [`KernelFn`] does.
///
/// # Safety
///
/// The host has `V`'s instructions, `a` is valid for reading `k` elements and `b` for `k` rows of
/// `COUNT * V::COUNT`, and `out` for writing one such row, none of which is in the other two.
#[inline(always)]
unsafe fn row_sums<V: Lanes, const COUNT: usize, const FUSED: bool>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    k: usize,
) -> u32 {
    // SAFETY: the caller's: every vector is one of a row's `COUNT`.
    unsafe {
        let mut sums = [V::splat(0.0); COUNT];
        for p in 0..k {
            let (scale, row) = (V::splat(read(*a.add(p))), b.add(p * COUNT * V::COUNT));
            for (v, sum) in sums.iter_mut().enumerate() {
                let factor = V::load(row.add(v * V::COUNT));
                *sum = if FUSED { scale.mul_add(factor, *sum) } else { sum.add(scale.mul(factor)) };
            }
        }
        let mut marks = sums[0].unordered(sums[COUNT - 1]);
        for (v, sum) in sums.into_iter().enumerate() {
            sum.store(out.add(v * V::COUNT));
            if v % 2 == 1 && v + 1 < COUNT {
                marks = marks.or(sum.unordered(sums[v + 1]));
            }
        }
        marks.any()
    }
}
/// [`row_sums`] under the target features its vectors need.
macro_rules! row_kernel {
    ($name:ident, $fused:literal $(, $feature:literal)?) => {
        /// # Safety
        ///
        /// [`ProductFn`]'s, for a row of `COUNT` vectors of `V`.
        $(#[target_feature(enable = $feature)])?
        unsafe fn $name<V: Lanes, const COUNT: usize>(
            out: *mut Element,
            a: *const Element,
            b: *const Element,
            _: *const Element,
            product: &Product,
        ) -> u32 {
            // SAFETY: the caller's.
            unsafe { row_sums::<V, COUNT, $fused>(out, a, b, product.k) }
        }
    };
}
row_kernel!(row_base, false);
#[cfg(target_arch = "aarch64")]
row_kernel!(row_base_fused, true);
#[cfg(target_arch = "x86_64")]
row_kernel!(row_avx2, false, "avx2");
#[cfg(target_arch = "x86_64")]
row_kernel!(row_fma, true, "avx2,fma");
/// One row whose last vector of `V` is ragged.
///
/// # Safety
///
/// [`ProductFn`]'s, for a row of at most `V` vectors of eight, on a host with AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
unsafe fn row_ragged<const FUSED: bool, const V: usize>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    _: *const Element,
    product: &Product,
) -> u32 {
    // SAFETY: the caller's: the whole row is one panel.
    unsafe {
        let (out, a, b) = product.slices(out, a, b);
        ragged_avx::<FUSED, V>(a, b, product.n, 0, product.n, out);
        u32::from(any_nan(out))
    }
}
/// The loop for a row of few enough columns that one vector or a few hold all its sums, with `isa`.
fn row_loop(k: usize, n: usize, isa: Isa) -> Option<ProductFn> {
    /// The loop of `$n / $lanes` vectors, for a row of up to eight.
    macro_rules! whole_vectors {
        ($loop:ident, $lanes:ty, $count:expr) => {
            match $count {
                1 => $loop::<$lanes, 1>,
                2 => $loop::<$lanes, 2>,
                3 => $loop::<$lanes, 3>,
                4 => $loop::<$lanes, 4>,
                5 => $loop::<$lanes, 5>,
                6 => $loop::<$lanes, 6>,
                7 => $loop::<$lanes, 7>,
                _ => $loop::<$lanes, 8>,
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    macro_rules! ragged_vectors {
        ($fused:literal) => {
            match n.div_ceil(8) {
                1 => row_ragged::<$fused, 1>,
                2 => row_ragged::<$fused, 2>,
                3 => row_ragged::<$fused, 3>,
                4 => row_ragged::<$fused, 4>,
                5 => row_ragged::<$fused, 5>,
                6 => row_ragged::<$fused, 6>,
                7 => row_ragged::<$fused, 7>,
                8 => row_ragged::<$fused, 8>,
                _ => row_ragged::<$fused, 9>,
            }
        };
    }
    if k * n > PANELS_UP_TO || n < 2 {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        use lanes::x86::{Eight, EightFused, Four, FourFused, Three, ThreeFused, Two, TwoFused};
        let eights = n.is_multiple_of(8) && n <= 64;
        let ragged = n <= RAGGED_MAX && is_x86_feature_detected!("fma");
        match (isa, n) {
            (Isa::Avx2, 2) => return Some(row_avx2::<Two, 1>),
            (Isa::Avx2, 3) => return Some(row_avx2::<Three, 1>),
            (Isa::Avx2, 4) => return Some(row_avx2::<Four, 1>),
            (Isa::Avx2, _) if eights => return Some(whole_vectors!(row_avx2, Eight, n / 8)),
            (Isa::Avx2, _) if ragged => return Some(ragged_vectors!(false)),
            (Isa::Fma, 2) => return Some(row_fma::<TwoFused, 1>),
            (Isa::Fma, 3) => return Some(row_fma::<ThreeFused, 1>),
            (Isa::Fma, 4) => return Some(row_fma::<FourFused, 1>),
            (Isa::Fma, _) if eights => return Some(whole_vectors!(row_fma, EightFused, n / 8)),
            (Isa::Fma, _) if ragged => return Some(ragged_vectors!(true)),
            (Isa::Avx2 | Isa::Fma, _) => return None,
            (Isa::Baseline, _) => {}
        }
    }
    let whole = n.is_multiple_of(4) && n <= 32;
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Fma {
        return match n {
            2 => Some(row_base_fused::<<Base as Row<2>>::Lanes, 1>),
            3 => Some(row_base_fused::<<Base as Row<3>>::Lanes, 1>),
            _ if whole => Some(whole_vectors!(row_base_fused, <Base as Arch>::Wide, n / 4)),
            _ => None,
        };
    }
    let _ = isa;
    match n {
        2 => Some(row_base::<<Base as Row<2>>::Lanes, 1>),
        3 => Some(row_base::<<Base as Row<3>>::Lanes, 1>),
        _ if whole => Some(whole_vectors!(row_base, <Base as Arch>::Wide, n / 4)),
        _ => None,
    }
}
/// The kernel for a product of one row or one column with `isa`, if this is one: [`matmul`]'s bits.
fn vector_loop(m: usize, k: usize, n: usize, isa: Isa) -> Option<ProductFn> {
    if m == 0 || k == 0 || n == 0 || (m != 1 && n != 1) {
        return None;
    }
    if m == 1
        && let Some(row) = row_loop(k, n, isa)
    {
        return Some(row);
    }
    #[cfg(target_arch = "x86_64")]
    {
        // Eight rows or more are a column: one row or one column is all that came this far.
        let eights = column_by_eights(m, k, isa == Isa::Fma);
        match isa {
            Isa::Avx2 => return Some(if eights { column_eights_avx2 } else { vector_strict }),
            Isa::Fma => return Some(if eights { column_eights_fma } else { vector_fused }),
            Isa::Baseline => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Fma {
        return Some(vector_fused);
    }
    Some(vector_plain)
}
/// A product of the few smallest sizes, by a loop compiled for that size, and whether it was one. It
/// gives the bits [`matmul`] gives, but skips its dispatch and the textbook loop's counting. One row or
/// one column has kernels of its own.
#[inline(always)]
pub(crate) fn matmul_fixed(
    a: &[Element],
    b: &[Element],
    (m, k, n): (usize, usize, usize),
    out: &mut [u8],
    isa: Isa,
) -> bool {
    // A range first: every other product pays only for these comparisons.
    if !fixed_size(m, k, n, isa) {
        return false;
    }
    let Some(product) = Product::new(m, k, n, isa).filter(|product| product.how == How::Fixed) else { return false };
    assert_eq!([a.len() * 4, b.len() * 4, out.len()], product.bytes(), "a product runs on operands of its sizes");
    // SAFETY: the lengths were just asserted, and `out` is borrowed mutably.
    unsafe { product.run(a.as_ptr(), b.as_ptr(), out.as_mut_ptr().cast()) };
    true
}
/// The loop compiled for a product of this size with `isa`, if there is one. A fused loop for a size exists
/// only where the fused instruction is a target feature.
fn fixed_loop(m: usize, k: usize, n: usize, isa: Isa) -> Option<ProductFn> {
    fn wide<const M: usize, const K: usize>(n: usize, isa: Isa) -> Option<ProductFn> {
        Some(match (isa, n) {
            #[cfg(target_arch = "x86_64")]
            (Isa::Avx2, 2) => fixed_avx2::<M, K, 2>,
            #[cfg(target_arch = "x86_64")]
            (Isa::Avx2, 3) => fixed_avx2::<M, K, 3>,
            #[cfg(target_arch = "x86_64")]
            (Isa::Avx2, 4) => fixed_avx2::<M, K, 4>,
            #[cfg(target_arch = "x86_64")]
            (Isa::Fma, 2) => fixed_fma::<M, K, 2>,
            #[cfg(target_arch = "x86_64")]
            (Isa::Fma, 3) => fixed_fma::<M, K, 3>,
            #[cfg(target_arch = "x86_64")]
            (Isa::Fma, 4) => fixed_fma::<M, K, 4>,
            (_, 2) => fixed_base::<M, K, 2>,
            (_, 3) => fixed_base::<M, K, 3>,
            (_, 4) => fixed_base::<M, K, 4>,
            _ => return None,
        })
    }
    fn deep<const M: usize>(k: usize, n: usize, isa: Isa) -> Option<ProductFn> {
        match k {
            1 => wide::<M, 1>(n, isa),
            2 => wide::<M, 2>(n, isa),
            3 => wide::<M, 3>(n, isa),
            4 => wide::<M, 4>(n, isa),
            _ => None,
        }
    }
    if !fixed_size(m, k, n, isa) || isa == Isa::Fma && !cfg!(target_arch = "x86_64") {
        return None;
    }
    match m {
        2 => deep::<2>(k, n, isa),
        3 => deep::<3>(k, n, isa),
        4 => deep::<4>(k, n, isa),
        // Fused only, as `fixed_size` said.
        #[cfg(target_arch = "x86_64")]
        _ => Some(fixed_eight),
        #[cfg(not(target_arch = "x86_64"))]
        _ => None,
    }
}
/// Whether a product is of a size [`matmul_fixed`] has a loop for.
#[inline(always)]
fn fixed_size(m: usize, k: usize, n: usize, isa: Isa) -> bool {
    let small = (2..=4).contains(&m) && (1..=4).contains(&k) && (2..=4).contains(&n);
    small || ((m, k, n) == (8, 8, 8) && isa == Isa::Fma)
}

/// A product of one pass over `b` where it lies. Apart from the general body, which first computes what
/// every kind of product might need: more work than a small product's arithmetic.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn one_pass<const FUSED: bool>(
    a: &[Element],
    b: &[Element],
    (m, k, n, stride): (usize, usize, usize, usize),
    out: &mut [Element],
) {
    let pass = Pass { a, k, start: 0, rows: k, first: 0, n, vectors: true };
    let factors = InPlace { b, n: stride, first_column: 0, start: 0, end: k };
    whole_pass::<FUSED, _>(pass, factors, out, m, n);
}

/// One row or one column: [`Operands::is_vector`]. Prepared weights never come with a single row, except
/// as the last piece of work shared out, which the blocks compute.
#[inline(always)]
fn vector_body<const FUSED: bool>(operands: &Operands<'_>, out: &mut [Element]) {
    let &Operands { a, b, k, n, left, stride, .. } = operands;
    assert_eq!(stride, n);
    if n == 1 {
        if let Some(panels) = left {
            return panels_times_column::<FUSED>(panels, b, k, out);
        }
        return column_rows::<FUSED>(a, b, k, out);
    }
    stream_row::<FUSED>(a, b, n, out);
}
/// The row-major `a @ b` kernel. Each pass of `b` covers ascending `k`, so each output element sees
/// its products in increasing `k` whichever order its neighbours are computed in.
#[inline(always)]
fn matmul_body<const FUSED: bool>(
    operands: &Operands<'_>,
    out: &mut [Element],
    scratch: &mut [Element],
    vectors: bool,
) {
    let &Operands { a, b, k, n, left, right, stride } = operands;
    let m = out.len() / n;
    // Only the blocks below read `b` by its own stride: some columns of a wider one are never so few.
    assert!(stride == n || vectors);
    if operands.is_vector(out) {
        return vector_body::<FUSED>(operands, out);
    }
    if stride == n && tiny_by_loop(m, k, n, vectors) && left.is_none() && right.is_none() {
        return tiny_product::<FUSED>(a, b, k, n, out);
    }
    #[cfg(target_arch = "x86_64")]
    if vectors && right.is_none() && k <= K_BLOCK && n <= column_block(k) && reads_in_place(m, k, n, vectors) {
        return one_pass::<FUSED>(a, b, (m, k, n, stride), out);
    }
    let mut prepared = right;
    for (start, end, first, cols) in passes(k, n) {
        let pass = Pass { a, k, start, rows: end - start, first, n, vectors };
        if prepared.is_none() && reads_in_place(m, k, n, vectors) {
            let factors = InPlace { b, n: stride, first_column: first, start, end };
            whole_pass::<FUSED, _>(pass, factors, out, m, cols);
            continue;
        }
        let pack: &[Element] = if let Some(weights) = prepared {
            let (this, rest) = weights.split_at(pass_elements(start, end, cols));
            prepared = Some(rest);
            this
        } else {
            pack_pass(b, stride, first, cols, start, end, scratch);
            scratch
        };
        whole_pass::<FUSED, _>(pass, Packed { pack, rows: end - start }, out, m, cols);
    }
}
/// A matmul's inputs: contiguous operands, unless weights packed ahead of time stand in for one.
pub(crate) struct Operands<'a> {
    pub(crate) a: &'a [Element],
    pub(crate) b: &'a [Element],
    pub(crate) k: usize,
    pub(crate) n: usize,
    /// Elements from one row of `b` to the next, more than `n` when these are some of its columns.
    pub(crate) stride: usize,
    pub(crate) left: Option<&'a [Element]>,
    pub(crate) right: Option<&'a [Element]>,
}
impl Operands<'_> {
    /// Whether the product is one row or one column, which no block kernel computes.
    fn is_vector(&self, out: &[Element]) -> bool {
        self.n == 1 || (out.len() == self.n && self.right.is_none())
    }
}
/// One column by [`column_eights_avx2`] or [`column_eights_fma`], which [`column_by_eights`] said it is for.
/// Any NaN is the caller's to settle.
#[cfg(target_arch = "x86_64")]
fn column_eights(operands: &Operands<'_>, out: &mut [Element], isa: Isa) {
    let &Operands { a, b, k, .. } = operands;
    let product = Product::new(out.len(), k, 1, isa).expect("a column packs nothing");
    let [scales, factors, _] = product.bytes();
    // A worker given some of the rows has all of those from its first on.
    assert!(a.len() * 4 >= scales && b.len() * 4 >= factors, "a column of its operands' sizes");
    // SAFETY: the lengths were just asserted, and `out` is borrowed mutably.
    unsafe { product.run(a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };
}
/// One row or one column, in a function of its own: its short loops otherwise lose up to a tenth to where
/// the block kernels' code happens to put them.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn vector_avx2(operands: &Operands<'_>, out: &mut [Element]) {
    if operands.n == 1 && operands.left.is_none() && column_by_eights(out.len(), operands.k, false) {
        return column_eights(operands, out, Isa::Avx2);
    }
    vector_body::<false>(operands, out);
}
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn vector_fma(operands: &Operands<'_>, out: &mut [Element]) {
    if operands.n == 1 && operands.left.is_none() && column_by_eights(out.len(), operands.k, true) {
        return column_eights(operands, out, Isa::Fma);
    }
    vector_body::<true>(operands, out);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn matmul_avx2(operands: &Operands<'_>, out: &mut [Element], scratch: &mut [Element]) {
    if operands.is_vector(out) {
        return vector_avx2(operands, out);
    }
    matmul_body::<false>(operands, out, scratch, true);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn matmul_fma(operands: &Operands<'_>, out: &mut [Element], scratch: &mut [Element]) {
    if operands.is_vector(out) {
        return vector_fma(operands, out);
    }
    matmul_body::<true>(operands, out, scratch, true);
}
/// `aarch64` always has the fused instruction, so its fused instantiation needs no target feature.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn matmul_fma(operands: &Operands<'_>, out: &mut [Element], scratch: &mut [Element]) {
    matmul_body::<true>(operands, out, scratch, false);
}
#[inline(never)]
fn matmul_baseline(operands: &Operands<'_>, out: &mut [Element], scratch: &mut [Element]) {
    matmul_body::<false>(operands, out, scratch, false);
}

/// Whether a program that is this product alone computes it with [`run_lone_in_place`] on this host: one
/// pass of the block kernels over `b` where it lies, for a product no smaller kernel takes first.
#[cfg(target_arch = "x86_64")]
pub(crate) fn lone_in_place(m: usize, k: usize, n: usize, isa: Isa) -> bool {
    let vectors = has_vectors(isa);
    isa.available()
        && vectors
        && !fixed_size(m, k, n, isa)
        && !tiny_by_loop(m, k, n, vectors)
        && m > 1
        && n > 1
        && k <= K_BLOCK
        && n <= column_block(k)
        && reads_in_place(m, k, n, true)
}
/// Most calls a product's plan holds: more are a product whose arithmetic dwarfs their planning.
#[cfg(target_arch = "x86_64")]
const PLANNED_CALLS: usize = 64;
/// Whether the general path computes this product sooner than its plan would, as measured over rows,
/// depths and widths on an i7-10870H (`benches/compute-results/saturation/planner-sweep.txt`). A sum
/// waits four cycles for the one before it, so a pass over fewer than eight sums leaves the multipliers
/// idle, and a plan makes one pass for each block of columns.
#[cfg(target_arch = "x86_64")]
fn sooner_unplanned(m: usize, k: usize, n: usize) -> bool {
    match n {
        // Many rows a few products deep, whose factors `held` keeps in registers.
        NARROW => k <= 3 && m >= 17,
        TALL => k <= 3 && m >= 13,
        WIDE_DOWN => k <= 3 && m >= 9 || k == 4 && m >= 21,
        // Short of two vectors: two blocks of one, each pass with a sum to a row, where the general
        // path's one pass has two. Seven and eight rows fill a block's one group.
        _ if n < TALL => {
            k > match m {
                ..=6 => 6,
                7 | 8 => 48,
                _ => 16,
            }
        }
        // Short of three: a block of two and one of one, which only the general path's groups of
        // three rows beat, and only on deep products.
        _ if n < WIDE_DOWN => m == 3 && k >= 16 || m == 9 && k >= 32,
        _ => false,
    }
}
/// The asm kernels' calls for a whole fused product read in place, planned once. Choosing a small
/// product's kernels and their steps costs more than its arithmetic does.
#[cfg(target_arch = "x86_64")]
#[derive(Debug)]
pub(crate) struct Planned {
    /// The elements of `a`, of `b` and of the product.
    #[cfg(test)]
    sizes: [usize; 3],
    calls: Box<[Call]>,
}
#[cfg(target_arch = "x86_64")]
impl Planned {
    /// The plan for a product [`lone_in_place`] answers for under `Isa::Fma`, if the asm kernels compute
    /// all of it in few calls and sooner than the general path would.
    pub(crate) fn new(m: usize, k: usize, n: usize) -> Option<Self> {
        if sooner_unplanned(m, k, n) { None } else { Self::tiled(m, k, n) }
    }

    /// The asm kernels' calls for a product [`lone_in_place`] answers for under `Isa::Fma`, eight
    /// columns or more, whichever path is sooner: blocks of columns that cover its width, each walked
    /// down its rows.
    #[allow(clippy::many_single_char_names)] // The matmul names are the mathematics'.
    fn tiled(m: usize, k: usize, n: usize) -> Option<Self> {
        if !lone_in_place(m, k, n, Isa::Fma) || n < NARROW {
            return None;
        }
        let sizes = [m * k, k * n, m * n];
        let [scales, factors, sums] = sizes;
        let blocks = column_blocks(n);
        let mut calls = Vec::new();
        // Blocks of 32 columns side by side take their rows as `fused_broad` has them.
        let broad =
            blocks.iter().take_while(|&&(column, width)| width == BROAD && column.is_multiple_of(BROAD)).count();
        if broad > 0 {
            let tile = Extent { m, rows: k, step: k, factor_step: n, advance: BROAD, blocks: broad, stride: n };
            tile.check(BROAD, scales, factors, sums, 0);
            broad_calls(tile, |call| calls.push(call));
        }
        let rest = &blocks[broad..];
        let mut row = 0;
        while row < m && !rest.is_empty() {
            // The last stretch takes up to half as many rows again.
            let left = m - row;
            let rows = if rest.len() == 1 || left <= STRETCH + STRETCH / 2 { left } else { STRETCH };
            for &(column, width) in rest {
                let at = [row * k, column, row * n + column];
                let tile = Extent { m: rows, rows: k, step: k, factor_step: n, advance: width, blocks: 1, stride: n };
                assert!(at[0] <= scales && at[1] <= factors && at[2] <= sums);
                tile.check(width, scales - at[0], factors - at[1], sums - at[2], 0);
                if width == BROAD {
                    broad_calls(tile, |call| calls.push(Call { at, ..call }));
                } else {
                    calls.push(Call { at, ..down_call(width, rows, k, [k, n, n]) });
                }
            }
            row += rows;
        }
        (calls.len() <= PLANNED_CALLS).then(|| Self {
            #[cfg(test)]
            sizes,
            calls: calls.into(),
        })
    }

    /// The product of `a` and `b`, which are what the plan was made for.
    #[cfg(test)]
    pub(crate) fn run(&self, a: &[Element], b: &[Element], out: &mut [u8]) {
        let (out, _) = out.as_chunks_mut::<4>();
        assert_eq!([a.len(), b.len(), out.len()], self.sizes, "a plan runs on operands of its sizes");
        // SAFETY: the sizes were just asserted, and `out` is borrowed mutably.
        unsafe { self.walk(a.as_ptr(), b.as_ptr(), out.as_mut_ptr()) };
    }
    /// # Safety
    ///
    /// `a`, `b` and `out` have the elements the plan was made for, to read and to write, and `out` shares
    /// none with the others.
    #[inline(always)]
    unsafe fn walk(&self, a: *const Element, b: *const Element, out: *mut Element) {
        for call in &self.calls {
            // SAFETY: `new` found `avx2` and `fma` on this host, and checked each call's rows against
            // operands of the caller's sizes: every block lies inside them.
            unsafe { call.run(a, b, out) };
        }
    }
}
/// The product by the tiling of it alone, whether or not a program would plan it: whether it has one.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn tiled_product(m: usize, k: usize, n: usize, a: &[Element], b: &[Element], out: &mut [u8]) -> bool {
    Planned::tiled(m, k, n).map(|plan| plan.run(a, b, out)).is_some()
}
/// The kernels a product's tiling calls, in order, by name.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn tiled_kernels(m: usize, k: usize, n: usize) -> Option<Vec<String>> {
    Planned::tiled(m, k, n).map(|plan| plan.calls.iter().map(|call| format!("{:?}", call.kernel)).collect())
}
/// Runs the plan for seven rows eight deep by 16 columns on operands of these sizes.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn a_plan_runs_on(scales: usize, factors: usize, output: usize) {
    let (a, b, mut out) = (vec![[0u8; 4]; scales], vec![[0u8; 4]; factors], vec![0u8; output * 4]);
    Planned::new(7, 8, 16).expect("a block of 16 columns from seven rows is planned").run(&a, &b, &mut out);
}
/// [`matmul`] of a whole product, if the block kernels compute it in one pass over `b` where it lies, and
/// whether they do. Asking first keeps its setup for every other kind of product out of a small one.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn matmul_in_place(
    a: &[Element],
    b: &[Element],
    (m, k, n): (usize, usize, usize),
    out: &mut [u8],
    isa: Isa,
) -> bool {
    let one =
        has_vectors(isa) && m > 1 && n > 1 && k <= K_BLOCK && n <= column_block(k) && reads_in_place(m, k, n, true);
    if one {
        assert!(isa.available(), "{isa:?} is not available on this host");
        let (out, _) = out.as_chunks_mut::<4>();
        // Availability was just asserted, which the kernels these reach rely on.
        if isa == Isa::Fma {
            one_pass::<true>(a, b, (m, k, n, n), out);
        } else {
            one_pass::<false>(a, b, (m, k, n, n), out);
        }
    }
    one
}

/// `a @ b` into row-major `out`, which holds at least one element and for which `k` is not zero:
/// [`crate::compute::Program`] answers those products without calling this. Operands are contiguous elements
/// (`packed` by the caller when their views are not); `+0` starts every element, and no zero is
/// skipped: `0 * inf` is NaN. `Isa::Fma` fuses, so `execute` only passes it for a `Numeric::Fast` program.
pub(crate) fn matmul(operands: &Operands<'_>, out: &mut [u8], scratch: &mut [u8], isa: Isa) {
    let (out, _) = out.as_chunks_mut::<4>();
    let (scratch, _) = scratch.as_chunks_mut::<4>();
    assert!(isa.available(), "{isa:?} is not available on this host");
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: availability was just asserted.
        Isa::Avx2 => unsafe { matmul_avx2(operands, out, scratch) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: availability was just asserted.
        Isa::Fma => unsafe { matmul_fma(operands, out, scratch) },
        #[cfg(target_arch = "aarch64")]
        Isa::Fma => matmul_fma(operands, out, scratch),
        _ => matmul_baseline(operands, out, scratch),
    }
}
