//! A quantized matrix prepared once for products with many vectors: its scales checked, and its weights
//! copied to where the kernels want them. The same bits as [`matvec`](super::matvec) and
//! [`matvec_i4`](super::matvec_i4) give for the same weights.
//!
//! Rows go eight at a time, a panel, with their weights interleaved: two or four columns of the first
//! row, the same columns of the second, and so on to the eighth. One vector of weights against one
//! group of activations repeated across it then gives each row's sum its own lane. A kernel over plain
//! rows spends most of its instructions on what that leaves out: adding each row's sum across its lanes.

use std::sync::Arc;

use super::{Groups, IntegerIsa, scaled, valid_scale, valid_scales};
use crate::compute::storage::{Allocation, Budget};
use crate::compute::{Shape, error};

/// Rows of a panel, the last of which is filled out with rows of zeros.
const ROWS: usize = 8;
/// What a panel begins with: its rows' scales, as f64, and then for [`Layout::Quads`] what each row's
/// total has to lose, as i32, all in this machine's order of bytes.
const HEAD: usize = ROWS * 8 + ROWS * 4;
/// Panels begin on multiples of this, so that no load of weights or scales crosses a cache line.
const ALIGNED: usize = 32;
/// The most columns. A row's total is at most 2^14 for each, so 2^30, and an i32 holds it exactly.
const MAX_COLS: usize = 1 << 16;
/// Columns whose activations the native kernels hold ready at a time, on the stack.
#[cfg(target_arch = "x86_64")]
const BLOCK: usize = 1024;
/// The most bytes of weights kept as i16. These spare the kernel a widening for twice the memory, which
/// is the faster choice until the weights leave the nearest caches.
const WORDS_LIMIT: usize = 64 << 10;

/// How a panel's weights lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// Two columns of each row at a time, as i16. Only the AVX2 kernels read this.
    Words,
    /// Two columns of each row at a time, as i8.
    Pairs,
    /// Four columns of each row at a time, as i8, for weights from -8 to 7.
    Quads,
}
impl Layout {
    /// Columns of a row that lie together.
    const fn step(self) -> usize {
        match self {
            Self::Words | Self::Pairs => 2,
            Self::Quads => 4,
        }
    }
    const fn element(self) -> usize {
        match self {
            Self::Words => 2,
            Self::Pairs | Self::Quads => 1,
        }
    }
    /// Bytes of a panel's weights for this many columns.
    const fn weights(self, cols: usize) -> usize {
        cols.next_multiple_of(self.step()) * ROWS * self.element()
    }
}

/// Weights of int8 or int4 and their scales, ready for [`matvec`](Self::matvec). Immutable, and
/// independent of the slices it was made from. Its bytes are charged to a [`Budget`] until it is dropped.
#[derive(Debug)]
pub struct Matrix {
    /// A panel after another, each [`Self::stride`] bytes.
    data: Allocation,
    stride: usize,
    rows: usize,
    cols: usize,
    /// The greatest scale: an activation scale whose product with it is finite suits them all.
    greatest: f64,
    layout: Layout,
    /// Shown to be available when this was made.
    isa: IntegerIsa,
}

impl Matrix {
    /// Rows of `cols` int8 weights, with a scale for each row.
    pub fn int8(weights: &[i8], cols: usize, scales: &[f64], budget: &Arc<Budget>) -> crate::Result<Self> {
        Self::int8_with(weights, cols, scales, budget, IntegerIsa::detect())
    }
    /// [`int8`](Self::int8) on a chosen instantiation.
    pub fn int8_with(
        weights: &[i8],
        cols: usize,
        scales: &[f64],
        budget: &Arc<Budget>,
        isa: IntegerIsa,
    ) -> crate::Result<Self> {
        if !(1..=MAX_COLS).contains(&cols)
            || !weights.len().is_multiple_of(cols)
            || weights.len() / cols != scales.len()
            || !valid_scales(scales, 1.0)
        {
            return Err(error("invalid int8 matrix dimensions or scales"));
        }
        let words = cfg!(target_arch = "x86_64")
            && isa == IntegerIsa::Native
            && scales.len().div_ceil(ROWS).saturating_mul(Layout::Words.weights(cols)) <= WORDS_LIMIT;
        let layout = if words { Layout::Words } else { Layout::Pairs };
        Self::filled(layout, [scales.len(), cols], |row| scales[row], |row, col| weights[row * cols + col], budget, isa)
    }
    /// Rows of `cols` packed int4 weights, `cols.div_ceil(2)` bytes a row, low nibble first, with a scale
    /// for each group of rows. They take a byte each here, twice what they did packed.
    pub fn int4(weights: &[u8], cols: usize, groups: Groups<'_>, budget: &Arc<Budget>) -> crate::Result<Self> {
        Self::int4_with(weights, cols, groups, budget, IntegerIsa::detect())
    }
    /// [`int4`](Self::int4) on a chosen instantiation.
    pub fn int4_with(
        weights: &[u8],
        cols: usize,
        groups: Groups<'_>,
        budget: &Arc<Budget>,
        isa: IntegerIsa,
    ) -> crate::Result<Self> {
        let packed = cols.div_ceil(2);
        if !(1..=MAX_COLS).contains(&cols)
            || !weights.len().is_multiple_of(packed)
            || groups.rows == 0
            || (weights.len() / packed).div_ceil(groups.rows) != groups.scales.len()
            || !valid_scales(groups.scales, 1.0)
        {
            return Err(error("invalid int4 matrix dimensions or scales"));
        }
        let weight = |row: usize, col: usize| {
            let byte = weights[row * packed + col / 2];
            if col.is_multiple_of(2) { super::nibble::<false>(byte) } else { super::nibble::<true>(byte) }
        };
        let scale = |row: usize| groups.scales[row / groups.rows];
        Self::filled(Layout::Quads, [weights.len() / packed, cols], scale, weight, budget, isa)
    }
    fn filled(
        layout: Layout,
        [rows, cols]: [usize; 2],
        scale: impl Fn(usize) -> f64,
        weight: impl Fn(usize, usize) -> i8,
        budget: &Arc<Budget>,
        isa: IntegerIsa,
    ) -> crate::Result<Self> {
        assert!(isa.available());
        budget.admit(Shape::Matrix(rows, cols))?;
        let stride = (HEAD + layout.weights(cols)).next_multiple_of(ALIGNED);
        let bytes = rows.div_ceil(ROWS).checked_mul(stride).ok_or_else(|| error("an integer matrix is too large"))?;
        let mut data = budget.allocate(bytes)?;
        let (step, element) = (layout.step(), layout.element());
        let mut greatest = 0.0f64;
        for (first, panel) in (0..rows).step_by(ROWS).zip(data.bytes.chunks_exact_mut(stride)) {
            let (head, lanes) = panel.split_at_mut(HEAD);
            let (scales, less) = head.split_at_mut(ROWS * 8);
            for r in 0..ROWS.min(rows - first) {
                let row = first + r;
                greatest = greatest.max(scale(row));
                scales.as_chunks_mut::<8>().0[r] = scale(row).to_ne_bytes();
                let mut total = 0i32;
                for col in 0..cols {
                    let value = weight(row, col);
                    total += i32::from(value);
                    let at = ((col / step * ROWS + r) * step + col % step) * element;
                    if element == 2 {
                        lanes[at..at + 2].copy_from_slice(&i16::from(value).to_ne_bytes());
                    } else {
                        lanes[at] = value.cast_unsigned();
                    }
                }
                if layout == Layout::Quads {
                    // The AVX2 kernel adds 128 to every activation. At most 2^16 weights of at most 2^3.
                    less.as_chunks_mut::<4>().0[r] = (128 * total).to_ne_bytes();
                }
            }
        }
        Ok(Self { data, stride, rows, cols, greatest, layout, isa })
    }
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Budgeted bytes this holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.bytes.len()
    }
    /// The product with `input`, whose elements are each worth `input_scale`: each row's exact sum times
    /// that row's scale times `input_scale`, rounded once. Refuses before writing anything, and allocates
    /// nothing.
    pub fn matvec(&self, input: &[i8], input_scale: f64, out: &mut [f32]) -> crate::Result<()> {
        // A product with the greatest scale that is finite is finite with every other.
        if input.len() != self.cols
            || out.len() != self.rows
            || !valid_scale(input_scale, 1.0)
            || self.greatest * input_scale > f64::MAX
        {
            return Err(error("invalid integer matrix-vector dimensions or scale"));
        }
        match self.isa {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `filled` asserted that this instantiation is available, and the sizes were just checked.
            IntegerIsa::Native => unsafe {
                match self.layout {
                    Layout::Words => avx2::run::<{ avx2::WORDS }>(self, input, input_scale, out),
                    Layout::Pairs => avx2::run::<{ avx2::PAIRS }>(self, input, input_scale, out),
                    Layout::Quads => avx2::run::<{ avx2::QUADS }>(self, input, input_scale, out),
                }
            },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: as above.
            IntegerIsa::Native => unsafe { run_dotprod(self, input, input_scale, out) },
            _ => run_baseline(self, input, input_scale, out),
        }
        Ok(())
    }
}

/// The scales a panel begins with.
#[inline(always)]
fn scales_of(panel: &[u8]) -> [f64; ROWS] {
    let scales = panel[..ROWS * 8].as_chunks::<8>().0;
    std::array::from_fn(|r| f64::from_ne_bytes(scales[r]))
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
fn run_dotprod(matrix: &Matrix, input: &[i8], input_scale: f64, out: &mut [f32]) {
    run_body(matrix, input, input_scale, out);
}
/// Out of line, so that the AVX2 kernels' callers do not carry its frame.
#[cold]
#[inline(never)]
fn run_baseline(matrix: &Matrix, input: &[i8], input_scale: f64, out: &mut [f32]) {
    run_body(matrix, input, input_scale, out);
}
#[inline(always)]
fn run_body(matrix: &Matrix, input: &[i8], input_scale: f64, out: &mut [f32]) {
    if matrix.layout.step() == 2 {
        run_steps::<2>(matrix, input, input_scale, out);
    } else {
        run_steps::<4>(matrix, input, input_scale, out);
    }
}
/// [`Matrix::matvec`] in plain loops, over weights kept as i8 with `STEP` columns of a row together.
#[inline(always)]
fn run_steps<const STEP: usize>(matrix: &Matrix, input: &[i8], input_scale: f64, out: &mut [f32]) {
    for (panel, out) in matrix.data.bytes.chunks_exact(matrix.stride).zip(out.chunks_mut(ROWS)) {
        let mut totals = [0i32; ROWS];
        for (group, weights) in input.chunks(STEP).zip(panel[HEAD..].chunks_exact(ROWS * STEP)) {
            for (total, row) in totals.iter_mut().zip(weights.as_chunks::<STEP>().0) {
                for (weight, activation) in row.iter().zip(group) {
                    *total += i32::from(weight.cast_signed()) * i32::from(*activation);
                }
            }
        }
        for ((out, total), scale) in out.iter_mut().zip(totals).zip(scales_of(panel)) {
            *out = scaled(i64::from(total), scale, input_scale);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m128, __m128i, __m256i, _mm_load_si128, _mm_loadu_si128, _mm_set_epi64x, _mm_set1_epi8, _mm_storeu_ps,
        _mm_storeu_si128, _mm_xor_si128, _mm256_add_epi16, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_load_si256,
        _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm256_sub_epi32,
    };
    use std::mem::MaybeUninit;

    use super::super::scaled_halves;
    use super::{ALIGNED, BLOCK, HEAD, Layout, Matrix, ROWS};

    pub(super) const WORDS: u8 = 0;
    pub(super) const PAIRS: u8 = 1;
    pub(super) const QUADS: u8 = 2;
    const fn layout(code: u8) -> Layout {
        match code {
            WORDS => Layout::Words,
            PAIRS => Layout::Pairs,
            _ => Layout::Quads,
        }
    }
    /// Steps of [`Layout::Quads`] whose sums an i16 holds: each adds two products of at most 8 * 255.
    const NARROW: usize = 8;
    /// The activations of a block, as [`ready`] leaves them: four bytes for each step.
    type Ready = [MaybeUninit<__m256i>; BLOCK / 16];

    /// [`Matrix::matvec`], two panels at a time, which share the activations a step repeats.
    ///
    /// These kernels go by pointer: at a game's sizes the checks slices make at every step cost several
    /// times the arithmetic.
    ///
    /// # Safety
    /// `input` is as long as the matrix has columns and `out` as it has rows, and its layout is this one.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn run<const LAYOUT: u8>(matrix: &Matrix, input: &[i8], input_scale: f64, out: &mut [f32]) {
        let (stride, bytes) = (matrix.stride, &matrix.data.bytes);
        debug_assert!(layout(LAYOUT) == matrix.layout && input.len() == matrix.cols && out.len() == matrix.rows);
        debug_assert!(bytes.len() == matrix.rows.div_ceil(ROWS) * stride && stride.is_multiple_of(ALIGNED));
        debug_assert!(stride >= HEAD + matrix.layout.weights(matrix.cols));
        debug_assert!(bytes.as_ptr().addr().is_multiple_of(ALIGNED));
        let mut held: Ready = [const { MaybeUninit::uninit() }; BLOCK / 16];
        if input.len() > BLOCK {
            // SAFETY: as here.
            return unsafe { run_long::<LAYOUT>(matrix, input, input_scale, out, &mut held) };
        }
        // One block's activations serve every panel.
        ready::<LAYOUT>(input, &mut held);
        let steps = input.len().div_ceil(const { layout(LAYOUT).step() });
        let mut at = bytes.as_ptr();
        let mut rest = out;
        // SAFETY: `filled` made a panel for every eight rows and one for what is left, `stride` apart,
        // each with its head and weights for every column, on multiples of `ALIGNED`: the allocation
        // starts on one of 64. More than eight rows left are two panels left, and any are one.
        unsafe {
            while rest.len() > ROWS {
                let totals = accumulate::<LAYOUT, 2>(at.add(HEAD), stride, &held, steps, [_mm256_setzero_si256(); 2]);
                let now;
                (now, rest) = rest.split_at_mut(rest.len().min(2 * ROWS));
                finish::<LAYOUT, 2>(at, stride, totals, input_scale, now);
                at = at.wrapping_add(2 * stride);
            }
            if !rest.is_empty() {
                let totals = accumulate::<LAYOUT, 1>(at.add(HEAD), stride, &held, steps, [_mm256_setzero_si256()]);
                finish::<LAYOUT, 1>(at, stride, totals, input_scale, rest);
            }
        }
    }
    /// [`run`] for rows longer than a block, whose activations are made ready again for each two panels.
    ///
    /// # Safety
    /// [`run`]'s.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn run_long<const LAYOUT: u8>(
        matrix: &Matrix,
        input: &[i8],
        input_scale: f64,
        out: &mut [f32],
        held: &mut Ready,
    ) {
        let layout = const { layout(LAYOUT) };
        let stride = matrix.stride;
        for (pair, out) in out.chunks_mut(2 * ROWS).enumerate() {
            let at = matrix.data.bytes.as_ptr().wrapping_add(pair * 2 * stride);
            let mut totals = [_mm256_setzero_si256(); 2];
            for (nth, part) in input.chunks(BLOCK).enumerate() {
                ready::<LAYOUT>(part, held);
                let steps = part.len().div_ceil(layout.step());
                // SAFETY: as in `run`. The weights of `nth` whole blocks come before this one's.
                unsafe {
                    let weights = at.add(HEAD + nth * layout.weights(BLOCK));
                    if out.len() > ROWS {
                        totals = accumulate::<LAYOUT, 2>(weights, stride, held, steps, totals);
                    } else {
                        [totals[0]] = accumulate::<LAYOUT, 1>(weights, stride, held, steps, [totals[0]]);
                    }
                }
            }
            // SAFETY: as in `run`.
            unsafe {
                if out.len() > ROWS {
                    finish::<LAYOUT, 2>(at, stride, totals, input_scale, out);
                } else {
                    finish::<LAYOUT, 1>(at, stride, [totals[0]], input_scale, out);
                }
            }
        }
    }
    /// Scales each panel's totals into `out`: eight rows for each panel, the last perhaps fewer.
    ///
    /// # Safety
    /// `PANELS` panels start at `at`, `stride` apart, each on a multiple of [`ALIGNED`].
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_ptr_alignment)] // Panels are aligned as `ALIGNED` says, and their scales come first.
    unsafe fn finish<const LAYOUT: u8, const PANELS: usize>(
        at: *const u8,
        stride: usize,
        totals: [__m256i; PANELS],
        input_scale: f64,
        out: &mut [f32],
    ) {
        for (nth, (total, out)) in totals.into_iter().zip(out.chunks_mut(ROWS)).enumerate() {
            // SAFETY: a panel begins with eight f64 and then eight i32, and is aligned for both.
            let (scales, less) = unsafe {
                let head = at.add(nth * stride);
                (&*head.cast::<[f64; ROWS]>(), head.add(ROWS * 8).cast::<__m256i>())
            };
            let total = if LAYOUT == QUADS {
                // SAFETY: as above.
                _mm256_sub_epi32(total, unsafe { _mm256_load_si256(less) })
            } else {
                total
            };
            let [low, high] = scaled_halves(total, scales, input_scale);
            if let Some(eight) = out.first_chunk_mut::<ROWS>() {
                // SAFETY: four f32 of an array of eight from each start; these stores tolerate any alignment.
                unsafe {
                    _mm_storeu_ps(eight.as_mut_ptr(), low);
                    _mm_storeu_ps(eight[4..].as_mut_ptr(), high);
                }
            } else {
                some_of(low, high, out);
            }
        }
    }
    /// The first of eight results, as many as `out` takes. Not inlined: a copy of any length beside one
    /// of eight has the compiler call `memmove` for both.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn some_of(low: __m128, high: __m128, out: &mut [f32]) {
        let mut results = [0.0f32; ROWS];
        // SAFETY: four f32 of an array of eight from each start; these stores tolerate any alignment.
        unsafe {
            _mm_storeu_ps(results.as_mut_ptr(), low);
            _mm_storeu_ps(results[4..].as_mut_ptr(), high);
        }
        out.copy_from_slice(&results[..out.len()]);
    }
    /// Fewer than sixteen bytes with zeros after them, as two halves, low half first.
    #[inline(always)]
    fn padded(part: &[i8]) -> (u64, u64) {
        let four = |x: &[i8; 4]| u64::from(u32::from_le_bytes(x.map(i8::cast_unsigned)));
        let eight = |x: &[i8; 8]| u64::from_le_bytes(x.map(i8::cast_unsigned));
        // The first bytes and the last, which overlap where there are too few to fill both.
        if let (Some(first), Some(last)) = (part.first_chunk::<8>(), part.last_chunk::<8>()) {
            // The last eight less those among the first. Shifted twice, as none may be left.
            let shared = 16 - part.len();
            (eight(first), eight(last) >> (shared * 4) >> (shared * 4))
        } else if let (Some(first), Some(last)) = (part.first_chunk::<4>(), part.last_chunk::<4>()) {
            (four(first) | four(last) << ((part.len() - 4) * 8), 0)
        } else {
            let byte = |at: usize| part.get(at).map_or(0, |x| u64::from(x.cast_unsigned()) << (at * 8));
            (byte(0) | byte(1) | byte(2), 0)
        }
    }
    /// Makes a block's activations ready: widened to i16 for a layout of two columns, and with 128 added
    /// to each, as unsigned bytes, for one of four. The last step is filled out; its weights there are 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_ptr_alignment)] // Every load and store below tolerates any alignment.
    fn ready<const LAYOUT: u8>(part: &[i8], held: &mut Ready) {
        assert!(part.len() <= BLOCK);
        let start = held.as_mut_ptr();
        let put = |nth: usize, sixteen: __m128i| {
            // SAFETY: `nth` is under `BLOCK / 16`, as a block has at most `BLOCK` activations, sixteen to
            // each, so the sixteen or thirty-two bytes written are within `held`.
            unsafe {
                if LAYOUT == QUADS {
                    let offset = _mm_xor_si128(sixteen, _mm_set1_epi8(i8::MIN));
                    _mm_storeu_si128(start.cast::<__m128i>().add(nth), offset);
                } else {
                    _mm256_storeu_si256(start.cast::<__m256i>().add(nth), _mm256_cvtepi8_epi16(sixteen));
                }
            }
        };
        let (blocks, tail) = part.as_chunks::<16>();
        for (nth, block) in blocks.iter().enumerate() {
            // SAFETY: sixteen bytes of an array that long.
            put(nth, unsafe { _mm_loadu_si128(block.as_ptr().cast::<__m128i>()) });
        }
        if !tail.is_empty() {
            let (low, high) = padded(tail);
            put(blocks.len(), _mm_set_epi64x(high.cast_signed(), low.cast_signed()));
        }
    }
    /// `totals` and each row's products over `steps` steps, in its lane of its panel's.
    ///
    /// # Safety
    /// `steps` is at most a block's, and `held` has that many ready. `PANELS` panels' weights for as many
    /// steps start at `weights`, `stride` apart, each on a multiple of [`ALIGNED`].
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_ptr_alignment)] // The caller's to keep.
    unsafe fn accumulate<const LAYOUT: u8, const PANELS: usize>(
        weights: *const u8,
        stride: usize,
        held: &Ready,
        steps: usize,
        totals: [__m256i; PANELS],
    ) -> [__m256i; PANELS] {
        let size = const { ROWS * layout(LAYOUT).step() * layout(LAYOUT).element() };
        // SAFETY: the four bytes of a step under `steps`, which are ready.
        let activations = |step: usize| unsafe { _mm256_set1_epi32(held.as_ptr().cast::<i32>().add(step).read()) };
        let mut sums = totals;
        if LAYOUT == QUADS {
            for first in (0..steps).step_by(NARROW) {
                let mut words = [_mm256_setzero_si256(); PANELS];
                for step in first..(first + NARROW).min(steps) {
                    let x = activations(step);
                    for (panel, words) in words.iter_mut().enumerate() {
                        // SAFETY: the `size` bytes of a step under `steps` in one of the caller's panels,
                        // aligned as they are, since `size` is thirty-two.
                        let w = unsafe { _mm256_load_si256(weights.add(panel * stride + step * size).cast()) };
                        *words = _mm256_add_epi16(*words, _mm256_maddubs_epi16(x, w));
                    }
                }
                for (sum, words) in sums.iter_mut().zip(words) {
                    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(words, _mm256_set1_epi16(1)));
                }
            }
        } else {
            for step in 0..steps {
                let x = activations(step);
                for (panel, sum) in sums.iter_mut().enumerate() {
                    // SAFETY: as above, where `size` is the sixteen or thirty-two bytes loaded.
                    let w = unsafe {
                        let at = weights.add(panel * stride + step * size);
                        if LAYOUT == WORDS {
                            _mm256_load_si256(at.cast::<__m256i>())
                        } else {
                            _mm256_cvtepi8_epi16(_mm_load_si128(at.cast::<__m128i>()))
                        }
                    };
                    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(x, w));
                }
            }
        }
        sums
    }
}

#[cfg(test)]
mod tests {
    use super::super::{matvec_i4_with, matvec_with};
    use super::*;

    fn isas() -> Vec<IntegerIsa> {
        [IntegerIsa::Baseline, IntegerIsa::Native].into_iter().filter(|isa| isa.available()).collect()
    }
    fn generator(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }
    /// The products of one shape, prepared, against the plain kernels' baseline, which the tests beside
    /// them hold to an exact oracle. `fill` gives each weight and activation as any byte.
    fn agree(rows: usize, cols: usize, group: usize, mut fill: impl FnMut() -> u8, what: &str) {
        let budget = Budget::new(64 << 20);
        let weights: Vec<i8> = (0..rows * cols).map(|_| fill().cast_signed()).collect();
        // A pad nibble keeps whatever is there: it is no weight.
        let packed: Vec<u8> = (0..rows * cols.div_ceil(2)).map(|_| fill()).collect();
        let input: Vec<i8> = (0..cols).map(|_| fill().cast_signed()).collect();
        let scales: Vec<f64> = (0u32..).take(rows).map(|row| 0.001 + f64::from(row * 37 % 101) / 7919.0).collect();
        let groups = Groups { rows: group, scales: &scales[..rows.div_ceil(group)] };
        let (mut want, mut want4) = (vec![f32::NAN; rows], vec![f32::NAN; rows]);
        matvec_with(&weights, &input, &scales, 0.0137, &mut want, IntegerIsa::Baseline).unwrap();
        matvec_i4_with(&packed, &input, groups, 0.0137, &mut want4, IntegerIsa::Baseline).unwrap();
        for isa in isas() {
            let mut out = vec![f32::NAN; rows];
            let int8 = Matrix::int8_with(&weights, cols, &scales, &budget, isa).unwrap();
            assert_eq!((int8.rows(), int8.cols()), (rows, cols));
            int8.matvec(&input, 0.0137, &mut out).unwrap();
            assert_eq!(bits(&out), bits(&want), "int8 {rows}x{cols} {what} {isa:?} {:?}", int8.layout);
            let int4 = Matrix::int4_with(&packed, cols, groups, &budget, isa).unwrap();
            out.fill(f32::NAN);
            int4.matvec(&input, 0.0137, &mut out).unwrap();
            assert_eq!(bits(&out), bits(&want4), "int4 {rows}x{cols} by {group} {what} {isa:?}");
        }
    }
    /// Every count of rows up to two pairs of panels and a part, with every short length of row, each
    /// end of a step, of sixteen activations, of the sums an i16 holds and of a block.
    #[test]
    fn a_prepared_matrix_gives_the_plain_kernels_bits() {
        let mut next = generator(0x9e37_79b9_7f4a_7c15);
        for rows in 1..=35 {
            for cols in (1..=40).chain([63, 64, 65]) {
                agree(rows, cols, rows % 5 + 1, || next().to_le_bytes()[3], "random");
            }
        }
        for rows in [1, 8, 9, 16, 24] {
            for cols in [255, 1023, 1024, 1025, 1026, 1039, 2048, 2051] {
                agree(rows, cols, 3, || next().to_le_bytes()[3], "random");
            }
        }
    }
    /// The bytes whose products are greatest and least, as weights, as nibbles and as activations.
    #[test]
    fn the_greatest_totals_stay_exact() {
        for byte in [0x80, 0x7f, 0x88, 0x77, 0xff, 0x00, 0x08, 0x70] {
            for other in [0x80, 0x7f, 0x00] {
                for (rows, cols) in [(8, 12), (9, 64), (17, 1024), (3, 1040), (9, MAX_COLS)] {
                    let mut left = rows * cols + rows * cols.div_ceil(2);
                    let fill = || {
                        let at_weights = left > 0;
                        left = left.saturating_sub(1);
                        if at_weights { byte } else { other }
                    };
                    agree(rows, cols, 2, fill, &format!("{byte:#x} by {other:#x}"));
                }
            }
        }
    }
    /// Small int8 matrices keep their weights as i16 under AVX2 and large ones as i8: both are reached,
    /// on either side of the limit, with the same bits.
    #[test]
    fn both_ways_of_keeping_int8_weights_agree() {
        let mut next = generator(0x0123_4567_89ab_cdef);
        let budget = Budget::new(1 << 20);
        for (rows, want) in [(128usize, Layout::Words), (129, Layout::Pairs)] {
            agree(rows, 256, 4, || next().to_le_bytes()[5], "at the limit");
            if cfg!(target_arch = "x86_64") && IntegerIsa::Native.available() {
                let (weights, scales) = (vec![1i8; rows * 256], vec![1.0; rows]);
                let native = Matrix::int8_with(&weights, 256, &scales, &budget, IntegerIsa::Native).unwrap();
                assert_eq!(native.layout, want, "{rows} rows");
                let plain = Matrix::int8_with(&weights, 256, &scales, &budget, IntegerIsa::Baseline).unwrap();
                assert_eq!(plain.layout, Layout::Pairs);
            }
        }
    }
    /// What it holds is charged until it is dropped, and a budget without the room refuses it.
    #[test]
    fn its_bytes_are_charged_until_it_is_dropped() {
        let budget = Budget::new(1024);
        let made = Matrix::int8_with(&[1; 96], 12, &[1.0; 8], &budget, IntegerIsa::Baseline).unwrap();
        assert_eq!((made.bytes(), budget.used()), (192, 192));
        drop(made);
        assert_eq!(budget.used(), 0);
        assert!(Matrix::int8(&[1; 2048], 16, &[1.0; 128], &budget).is_err());
        assert_eq!((budget.used(), budget.denials()), (0, 1));
        let few = Budget::with_elements(1 << 20, 95);
        assert!(Matrix::int8(&[1; 96], 12, &[1.0; 8], &few).is_err(), "more elements than one matrix may have");
    }
    #[test]
    fn what_is_not_a_matrix_is_refused() {
        let budget = Budget::new(1 << 24);
        let int8 = |weights: usize, cols: usize, scales: &[f64]| Matrix::int8(&vec![1; weights], cols, scales, &budget);
        assert!(int8(6, 3, &[1.0; 2]).is_ok());
        assert!(int8(0, 3, &[]).is_ok(), "no rows");
        for (weights, cols, scales) in
            [(6, 0, &[1.0; 2][..]), (0, 0, &[]), (7, 3, &[1.0; 2]), (6, 3, &[1.0]), (6, 3, &[1.0; 3])]
        {
            assert!(int8(weights, cols, scales).is_err(), "{weights} by {cols}");
        }
        assert!(int8(MAX_COLS, MAX_COLS, &[1.0]).is_ok());
        assert!(int8(MAX_COLS + 1, MAX_COLS + 1, &[1.0]).is_err());
        let int4 = |weights: usize, cols: usize, rows: usize, scales: &[f64]| {
            Matrix::int4(&vec![1; weights], cols, Groups { rows, scales }, &budget)
        };
        assert!(int4(6, 3, 2, &[1.0; 2]).is_ok(), "three rows of two bytes, in two groups");
        assert!(int4(6, 3, usize::MAX, &[1.0]).is_ok(), "one group, however long it claims to be");
        assert!(int4(0, 3, 1, &[]).is_ok(), "no rows");
        for (weights, cols, rows, scales) in [
            (6, 0, 2, &[1.0; 2][..]),
            (5, 3, 1, &[1.0; 2]),
            (6, 3, 0, &[1.0; 2]),
            (6, 3, 2, &[1.0; 1]),
            (6, 3, 2, &[1.0; 3]),
        ] {
            assert!(int4(weights, cols, rows, scales).is_err(), "{weights} by {cols} in {rows}");
        }
        assert!(int4(MAX_COLS / 2 + 1, MAX_COLS + 1, 1, &[1.0]).is_err());
        for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY] {
            for at in [0usize, 8] {
                let mut scales = [1.0; 9];
                scales[at] = bad;
                assert!(int8(9, 1, &scales).is_err(), "{bad} at {at}");
                assert!(int4(9, 1, 1, &scales).is_err(), "int4 {bad} at {at}");
            }
        }
    }
    /// An input or an output of another length, or an activation scale that does not suit every row's, is
    /// refused with nothing written. Scales that fit only together do fit.
    #[test]
    fn a_product_that_does_not_fit_writes_nothing() {
        let budget = Budget::new(1 << 20);
        for isa in isas() {
            let mut scales = [1.0; 9];
            scales[4] = 1e300;
            let matrix = Matrix::int8_with(&[1; 27], 3, &scales, &budget, isa).unwrap();
            let mut out = [7.0f32; 10];
            for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e10] {
                assert!(matrix.matvec(&[1; 3], bad, &mut out[..9]).is_err(), "{bad}");
            }
            assert!(matrix.matvec(&[1; 2], 1.0, &mut out[..9]).is_err());
            assert!(matrix.matvec(&[1; 4], 1.0, &mut out[..9]).is_err());
            assert!(matrix.matvec(&[1; 3], 1.0, &mut out[..8]).is_err());
            assert!(matrix.matvec(&[1; 3], 1.0, &mut out).is_err());
            assert_eq!(out, [7.0; 10]);
            let row = [-128i8; 3];
            let matrix = Matrix::int8_with(&row, 3, &[1e305], &budget, isa).unwrap();
            matrix.matvec(&row, 1e-305, &mut out[..1]).unwrap();
            assert!((out[0] - 49152.0).abs() < 0.01, "the scales multiply each other first: {}", out[0]);
            assert_eq!(out[1..], [7.0; 9]);
        }
    }
}
