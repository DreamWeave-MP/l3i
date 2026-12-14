//! Row kernels: ordered sums, accurate softmax and accurate normalization. Nothing here allocates
//! or generates code, and every instantiation produces the same bits, because the kernels use only
//! IEEE addition, multiplication, division, square root and narrowing, in the order
//! `content/docs/compute-numerics.md` fixes. A rearrangement that is closer to the true value, or as
//! close, is still wrong here: the reference interpreter takes the same steps one at a time.
//!
//! Sums over a row's f64 values accumulate into `LANES` independent totals by index modulo
//! `LANES`, then add those in lane order. That order is part of the contract: it is what lets the
//! loops vectorize without reassociation, and it loses no accuracy to a single ordered sum.
// `inline(always)` is how a body gets compiled under each instantiation's target features.
#![allow(clippy::inline_always, clippy::cast_possible_truncation, clippy::cast_precision_loss)]
use crate::compute::graph::Reduce;
use crate::compute::kernels::{ARITHMETIC_NAN, Element, Isa, settle_each, settled};
use crate::compute::math;

/// Independent f64 accumulators per row.
pub(crate) const LANES: usize = 4;
/// Below this `x`, [`exp_nonpositive`] returns +0. `exp(-104)` is under half the smallest f32
/// subnormal, and every softmax denominator is at least one, so such a probability rounds to +0
/// and a million such terms cannot move the denominator.
pub(crate) const EXP_CUTOFF: f64 = -104.0;

/// One element as a kernel sees it: an `f32`, or little-endian bytes at any alignment.
pub(crate) trait Lane: Copy {
    fn get(self) -> f32;
    fn put(value: f32) -> Self;
}
impl Lane for f32 {
    #[inline(always)]
    fn get(self) -> f32 {
        self
    }
    #[inline(always)]
    fn put(value: f32) -> Self {
        value
    }
}
impl Lane for Element {
    #[inline(always)]
    fn get(self) -> f32 {
        f32::from_le_bytes(self)
    }
    #[inline(always)]
    fn put(value: f32) -> Self {
        value.to_le_bytes()
    }
}

/// `e^x` for `x <= 0`, within about one f64 ulp on `[EXP_CUTOFF, 0]` and +0 below it.
///
/// Branchless, so it vectorizes at any width, and built only from IEEE operations, so unlike the
/// platform's `exp` it returns the same bits on every host. Cody-Waite reduction to
/// `|r| <= ln(2)/2`, then the degree-13 Taylor polynomial, whose truncation error there is about
/// 4e-18, then a scale by `2^k` assembled from the bits of the rounded quotient.
#[inline(always)]
#[must_use]
pub fn exp_nonpositive(x: f64) -> f64 {
    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    const LN2_HI: f64 = 6.931_471_803_691_238e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    // Adding 1.5 * 2^52 rounds to an integer, kept in the low mantissa bits. This is the one
    // float-to-integer step AVX2 can do across all lanes at once.
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    let rounded = x * INV_LN2 + SHIFT;
    let k = rounded - SHIFT;
    let r = x - k * LN2_HI - k * LN2_LO;
    // Estrin's scheme, not Horner's: the terms group into a short dependency chain, so a pipeline
    // overlaps neighbouring vectors, and the leading `1 + r` is added last, where it keeps the
    // rounding of everything smaller to under an ulp of the result.
    let r2 = r * r;
    let r4 = r2 * r2;
    let low = (1.0 / 2.0 + r * (1.0 / 6.0)) + r2 * (1.0 / 24.0 + r * (1.0 / 120.0));
    let middle = (1.0 / 720.0 + r * (1.0 / 5_040.0)) + r2 * (1.0 / 40_320.0 + r * (1.0 / 362_880.0));
    let high =
        (1.0 / 3_628_800.0 + r * (1.0 / 39_916_800.0)) + r2 * (1.0 / 479_001_600.0 + r * (1.0 / 6_227_020_800.0));
    let p = 1.0 + (r + r2 * (low + r4 * (middle + r4 * high)));
    // Only the low twelve bits survive the shift, which hold `k + 1023` for every `x` in range.
    let scale = f64::from_bits(rounded.to_bits().wrapping_add(1023) << 52);
    if x < EXP_CUTOFF { 0.0 } else { p * scale }
}

/// What a row's special values decide, before any arithmetic.
enum RowClass {
    Nan,
    Infinities(usize),
    AllMasked,
    Finite(f32),
}
#[inline(always)]
fn classify<L: Lane>(values: &[L]) -> RowClass {
    const WIDTH: usize = 8;
    // Separate loops, as in `softmax_body`. A NaN never compares greater, so `max` skips it.
    let any_nan = values.iter().fold(0u32, |any, value| any | u32::from(value.get().to_bits() << 1 > 0xff00_0000));
    let mut max = [f32::NEG_INFINITY; WIDTH];
    let (blocks, rest) = values.as_chunks::<WIDTH>();
    for block in blocks {
        for i in 0..WIDTH {
            let value = block[i].get();
            max[i] = if value > max[i] { value } else { max[i] };
        }
    }
    for (i, value) in rest.iter().enumerate() {
        let value = value.get();
        max[i] = if value > max[i] { value } else { max[i] };
    }
    if any_nan != 0 {
        RowClass::Nan
    } else if max.contains(&f32::INFINITY) {
        let count = values.iter().filter(|value| value.get() == f32::INFINITY).count();
        RowClass::Infinities(count)
    } else {
        let max = max.iter().copied().fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
        if max == f32::NEG_INFINITY { RowClass::AllMasked } else { RowClass::Finite(max) }
    }
}

/// The f64 elements of scratch one softmax row of `len` columns needs.
#[must_use]
pub const fn softmax_scratch(len: usize) -> usize {
    len.next_multiple_of(LANES)
}

/// The sum of `values` under the contract's accumulation order.
#[inline(always)]
fn lane_total(values: &[f64]) -> f64 {
    let mut totals = [0.0f64; LANES];
    let (blocks, rest) = values.as_chunks::<LANES>();
    for block in blocks {
        for lane in 0..LANES {
            totals[lane] += block[lane];
        }
    }
    for (lane, value) in rest.iter().enumerate() {
        totals[lane] += *value;
    }
    totals[0] + totals[1] + totals[2] + totals[3]
}

#[inline(always)]
fn softmax_body<L: Lane>(values: &[L], out: &mut [L], exponentials: &mut [f64]) {
    assert_eq!(values.len(), out.len());
    let max = match classify(values) {
        RowClass::Nan => return out.fill(L::put(ARITHMETIC_NAN)),
        RowClass::AllMasked => return out.fill(L::put(0.0)),
        RowClass::Infinities(count) => {
            #[allow(clippy::cast_precision_loss)] // Past 2^53 infinities, the share isn't a number f32 has either.
            let share = L::put((1.0 / count as f64) as f32);
            for (slot, value) in out.iter_mut().zip(values) {
                *slot = if value.get() == f32::INFINITY { share } else { L::put(0.0) };
            }
            return;
        }
        RowClass::Finite(max) => f64::from(max),
    };
    // Plain loops, because each one vectorizes alone and a loop doing all of it does not. Padding
    // to whole vectors means no element takes the scalar remainder, which short rows would feel.
    // Whatever the padding holds is exponentiated and never read.
    let padded = &mut exponentials[..softmax_scratch(values.len())];
    for (value, target) in values.iter().zip(padded.iter_mut()) {
        *target = f64::from(value.get()) - max;
    }
    for target in padded.iter_mut() {
        *target = exp_nonpositive(*target);
    }
    let exponentials = &padded[..values.len()];
    let total = lane_total(exponentials);
    quotients(exponentials, total, out);
}

/// Each of `terms` divided by `total` in f64 and then rounded to f32, for terms that are +0 or at least
/// `exp(EXP_CUTOFF)` and a total from 1 to the longest row's.
///
/// A product with one reciprocal is several times faster and not the same: it rounds once more, which
/// reaches the f32 where the quotient lies against a rounding midpoint. So this takes two products, with
/// a reciprocal a little low and one a little high. Let `t / total` be the exact quotient. `1.0 / total`
/// is within `2^-53` of its own, relatively, and so is each rounding after it, so `low` is under and
/// `high` over the exact reciprocal by at least `2^-51 - 2^-52 - 2^-100`. Then `t * low <= t / total <=
/// t * high` exactly, and rounding keeps that order, to f64 and again to f32. Where the two ends agree,
/// the divided result is between them and is the same f32. Where any in the row disagree, about one
/// element in `2^27`, the row is divided.
#[inline(always)]
fn quotients<L: Lane>(terms: &[f64], total: f64, out: &mut [L]) {
    const APART: f64 = 4.440_892_098_500_626e-16; // 2^-51
    let inverse = 1.0 / total;
    let (low, high) = (inverse * (1.0 - APART), inverse * (1.0 + APART));
    let mut apart = 0;
    for (slot, term) in out.iter_mut().zip(terms) {
        let (under, over) = ((*term * low) as f32, (*term * high) as f32);
        apart |= under.to_bits() ^ over.to_bits();
        *slot = L::put(under);
    }
    if apart != 0 {
        divided(terms, total, out);
    }
}
#[cold]
#[inline(never)]
fn divided<L: Lane>(terms: &[f64], total: f64, out: &mut [L]) {
    for (slot, term) in out.iter_mut().zip(terms) {
        *slot = L::put((*term / total) as f32);
    }
}

#[inline(always)]
fn normalize_body<L: Lane>(values: &[L], out: &mut [L], epsilon: f64, center: bool) {
    assert_eq!(values.len(), out.len());
    let count = values.len() as f64;
    let (blocks, rest) = values.as_chunks::<LANES>();
    let mean = if center {
        let mut totals = [0.0f64; LANES];
        for block in blocks {
            for lane in 0..LANES {
                totals[lane] += f64::from(block[lane].get());
            }
        }
        for (lane, value) in rest.iter().enumerate() {
            totals[lane] += f64::from(value.get());
        }
        (totals[0] + totals[1] + totals[2] + totals[3]) / count
    } else {
        0.0
    };
    let mut totals = [0.0f64; LANES];
    for block in blocks {
        for lane in 0..LANES {
            let deviation = f64::from(block[lane].get()) - mean;
            totals[lane] += deviation * deviation;
        }
    }
    for (lane, value) in rest.iter().enumerate() {
        let deviation = f64::from(value.get()) - mean;
        totals[lane] += deviation * deviation;
    }
    let variance = (totals[0] + totals[1] + totals[2] + totals[3]) / count;
    let divisor = (variance + epsilon).sqrt();
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = L::put(((f64::from(value.get()) - mean) / divisor) as f32);
    }
    // Any NaN or infinity in the row makes the variance one, and a finite row's is finite: the square of
    // an f32, times any row's width, is far inside f64. So a finite divisor has divided only numbers.
    if !divisor.is_finite() {
        for slot in out {
            *slot = L::put(settled(slot.get()));
        }
    }
}

/// Rows at once in [`sum_rows_body`]. Each sum keeps its order and its one rounding per addition,
/// but independent sums overlap in the pipeline where one sum's additions must wait for each other.
const SUM_ROWS: usize = 8;
/// Writes the ordered sum of each `cols`-wide row of `rows` to `out`, rows `stride` elements apart.
#[inline(always)]
fn sum_rows_body(rows: &[Element], stride: usize, cols: usize, out: &mut [Element]) {
    // No columns reads nothing, and an empty view's stride names rows that need not exist.
    if cols == 0 {
        out.fill(0.0f32.to_le_bytes());
        return;
    }
    let row = |index: usize| &rows[index * stride..][..cols];
    let (groups, rest) = out.as_chunks_mut::<SUM_ROWS>();
    let mut first = 0;
    for group in groups {
        let lanes: [&[Element]; SUM_ROWS] = std::array::from_fn(|lane| row(first + lane));
        let mut sums = [0.0f32; SUM_ROWS];
        #[allow(clippy::needless_range_loop)] // The same column of every lane, in increasing order.
        for col in 0..cols {
            for lane in 0..SUM_ROWS {
                sums[lane] += f32::from_le_bytes(lanes[lane][col]);
            }
        }
        for (slot, sum) in group.iter_mut().zip(sums) {
            *slot = sum.to_le_bytes();
        }
        first += SUM_ROWS;
    }
    for (slot, index) in rest.iter_mut().zip(first..) {
        *slot = ordered_sum(row(index)).to_le_bytes();
    }
}

/// Ordered f32 reduction, with one rounding after every addition. Starts at +0.
#[inline(always)]
pub(crate) fn ordered_sum<L: Lane>(values: &[L]) -> f32 {
    values.iter().fold(0.0, |acc, value| acc + value.get())
}

#[inline(never)]
fn softmax_baseline(values: &[Element], out: &mut [Element], exponentials: &mut [f64]) {
    softmax_body(values, out, exponentials);
}
#[inline(never)]
fn normalize_baseline(values: &[Element], out: &mut [Element], epsilon: f64, center: bool) {
    normalize_body(values, out, epsilon, center);
}
#[inline(never)]
fn sum_rows_baseline(rows: &[Element], stride: usize, cols: usize, out: &mut [Element]) {
    sum_rows_body(rows, stride, cols, out);
}
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Element, LANES, Reduce, Rows, divided, normalize_body, reduce_rows_body, softmax_body, sum_rows_body};
    use std::arch::x86_64::{
        __m128, __m128i, __m256d, _CMP_LT_OQ, _mm_blendv_ps, _mm_castps_pd, _mm_castsi128_ps, _mm_cmpneq_ps,
        _mm_cmpunord_ps, _mm_cvtss_f32, _mm_loadu_ps, _mm_loadu_si128, _mm_maskload_ps, _mm_max_ps, _mm_movehl_ps,
        _mm_movemask_ps, _mm_or_ps, _mm_set1_ps, _mm_setzero_ps, _mm_shuffle_ps, _mm_store_ss, _mm_storel_pd,
        _mm_storeu_ps, _mm256_add_epi64, _mm256_add_pd, _mm256_andnot_pd, _mm256_castpd_si256, _mm256_castsi256_pd,
        _mm256_cmp_pd, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_slli_epi64, _mm256_storeu_pd, _mm256_sub_pd,
    };
    /// Most elements of a row [`short_softmaxes`] takes.
    pub(super) const SHORT: usize = 16;
    #[target_feature(enable = "avx2")]
    pub(super) fn softmax(values: &[Element], out: &mut [Element], exponentials: &mut [f64]) {
        softmax_body(values, out, exponentials);
    }
    #[target_feature(enable = "avx2")]
    pub(super) fn normalize(values: &[Element], out: &mut [Element], epsilon: f64, center: bool) {
        normalize_body(values, out, epsilon, center);
    }
    #[target_feature(enable = "avx2")]
    pub(super) fn sum_rows(rows: &[Element], stride: usize, cols: usize, out: &mut [Element]) {
        sum_rows_body(rows, stride, cols, out);
    }
    /// # Safety
    ///
    /// [`super::RowsFn`]'s.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sums(out: *mut Element, source: *const Element, _: *mut f64, rows: &Rows) -> u32 {
        // SAFETY: the caller's.
        unsafe { super::sums_body(out, source, rows) }
    }
    /// # Safety
    ///
    /// [`super::RowsFn`]'s.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn softmaxes(out: *mut Element, source: *const Element, scratch: *mut f64, rows: &Rows) -> u32 {
        // SAFETY: the caller's.
        unsafe { super::softmaxes_body(out, source, scratch, rows, |values, out, terms| softmax(values, out, terms)) }
    }
    /// [`super::exp_nonpositive`] of each, by the same operations in the same order.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn exp_nonpositive(x: __m256d) -> __m256d {
        let (add, mul, sub, all) = (_mm256_add_pd, _mm256_mul_pd, _mm256_sub_pd, _mm256_set1_pd);
        let shift = all(6_755_399_441_055_744.0);
        let rounded = add(mul(x, all(std::f64::consts::LOG2_E)), shift);
        let k = sub(rounded, shift);
        let r = sub(sub(x, mul(k, all(6.931_471_803_691_238e-1))), mul(k, all(1.908_214_929_270_587_7e-10)));
        let r2 = mul(r, r);
        let r4 = mul(r2, r2);
        // `(a + r * b) + r2 * (c + r * d)`
        let four = |[a, b, c, d]: [f64; 4]| {
            add(add(all(1.0 / a), mul(r, all(1.0 / b))), mul(r2, add(all(1.0 / c), mul(r, all(1.0 / d)))))
        };
        let low = four([2.0, 6.0, 24.0, 120.0]);
        let middle = four([720.0, 5_040.0, 40_320.0, 362_880.0]);
        let high = four([3_628_800.0, 39_916_800.0, 479_001_600.0, 6_227_020_800.0]);
        let p = add(all(1.0), add(r, mul(r2, add(low, mul(r4, add(middle, mul(r4, high)))))));
        let exponent = _mm256_add_epi64(_mm256_castpd_si256(rounded), _mm256_set1_epi64x(1023));
        let scale = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(exponent));
        _mm256_andnot_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(x, all(super::EXP_CUTOFF)), mul(p, scale))
    }
    /// A row with a NaN or no finite largest element, whose result is no arithmetic.
    #[cold]
    #[inline(never)]
    fn special(values: &[Element], out: &mut [Element]) {
        softmax_body(values, out, &mut [0.0; SHORT]);
    }
    /// The first `count` lanes, one to three. In pieces, since a masked store is dozens of times slower on some
    /// hosts.
    ///
    /// # Safety
    ///
    /// `to` is valid for writing `count` elements.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_ptr_alignment)] // Every access below tolerates any alignment.
    unsafe fn store_some(to: *mut f32, values: __m128, count: usize) {
        // SAFETY: the caller's.
        unsafe {
            if count == 1 {
                return _mm_store_ss(to, values);
            }
            _mm_storel_pd(to.cast(), _mm_castps_pd(values));
            if count == 3 {
                _mm_store_ss(to.add(2), _mm_movehl_ps(values, values));
            }
        }
    }
    /// [`softmaxes`] of rows of at most [`SHORT`] elements, each row's terms in registers or on the stack. A
    /// row's last few are read beside negative infinities, whose terms are +0 and change no total.
    ///
    /// # Safety
    ///
    /// [`super::RowsFn`]'s, for rows of 1 to [`SHORT`] elements. It uses no scratch.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_ptr_alignment)] // Every access below tolerates any alignment.
    pub(super) unsafe fn short_softmaxes(out: *mut Element, source: *const Element, _: *mut f64, rows: &Rows) -> u32 {
        static WINDOW: [i32; 2 * LANES] = [-1, -1, -1, -1, 0, 0, 0, 0];
        const APART: f64 = 4.440_892_098_500_626e-16; // 2^-51, as in `quotients`
        let cols = rows.cols;
        let last = (cols - 1) / LANES;
        let none = _mm_set1_ps(f32::NEG_INFINITY);
        // SAFETY: the caller's. A row's last group has 1 to `LANES` elements, so the window starts 0 to
        // `LANES - 1` elements in; every whole group is inside the row, and the masks of the last one leave
        // out what is past it. `terms` has a group for each of at most `SHORT` elements.
        unsafe {
            let past = (last + 1) * LANES - cols;
            let mask: __m128i = _mm_loadu_si128(WINDOW.as_ptr().add(past).cast());
            for row in 0..rows.rows {
                let (source, out) = (source.add(row * cols).cast::<f32>(), out.add(row * cols).cast::<f32>());
                let group = |at: usize| -> __m128 {
                    let values = source.add(at * LANES);
                    if at < last {
                        _mm_loadu_ps(values)
                    } else {
                        _mm_blendv_ps(none, _mm_maskload_ps(values, mask), _mm_castsi128_ps(mask))
                    }
                };
                let (mut largest, mut unordered) = (none, _mm_setzero_ps());
                for at in 0..=last {
                    let values = group(at);
                    largest = _mm_max_ps(values, largest);
                    unordered = _mm_or_ps(unordered, _mm_cmpunord_ps(values, values));
                }
                let pairs = _mm_max_ps(largest, _mm_movehl_ps(largest, largest));
                let max = _mm_cvtss_f32(_mm_max_ps(pairs, _mm_shuffle_ps::<1>(pairs, pairs)));
                if _mm_movemask_ps(unordered) != 0 || !max.is_finite() {
                    special(
                        std::slice::from_raw_parts(source.cast(), cols),
                        std::slice::from_raw_parts_mut(out.cast(), cols),
                    );
                    continue;
                }
                let max = _mm256_set1_pd(f64::from(max));
                let (mut terms, mut totals) = ([_mm256_setzero_pd(); SHORT / LANES], _mm256_setzero_pd());
                for (at, term) in terms[..=last].iter_mut().enumerate() {
                    *term = exp_nonpositive(_mm256_sub_pd(_mm256_cvtps_pd(group(at)), max));
                    totals = _mm256_add_pd(totals, *term);
                }
                let mut lanes = [0.0f64; LANES];
                _mm256_storeu_pd(lanes.as_mut_ptr(), totals);
                let total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
                let inverse = 1.0 / total;
                let (low, high) = (_mm256_set1_pd(inverse * (1.0 - APART)), _mm256_set1_pd(inverse * (1.0 + APART)));
                let mut apart = _mm_setzero_ps();
                for (at, term) in terms[..=last].iter().enumerate() {
                    let under = _mm256_cvtpd_ps(_mm256_mul_pd(*term, low));
                    let over = _mm256_cvtpd_ps(_mm256_mul_pd(*term, high));
                    apart = _mm_or_ps(apart, _mm_cmpneq_ps(under, over));
                    let target = out.add(at * LANES);
                    if at < last || past == 0 {
                        _mm_storeu_ps(target, under);
                    } else {
                        store_some(target, under, LANES - past);
                    }
                }
                if _mm_movemask_ps(apart) != 0 {
                    let terms = std::slice::from_raw_parts(terms.as_ptr().cast::<f64>(), cols);
                    divided(terms, total, std::slice::from_raw_parts_mut(out.cast::<Element>(), cols));
                }
            }
        }
        0
    }
    #[target_feature(enable = "avx2")]
    pub(super) fn reduce_rows(operation: Reduce, rows: &[Element], stride: usize, cols: usize, out: &mut [Element]) {
        reduce_rows_body(operation, rows, stride, cols, out);
    }
    /// # Safety
    ///
    /// [`super::RowsFn`]'s.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn reductions(out: *mut Element, source: *const Element, _: *mut f64, rows: &Rows) -> u32 {
        // SAFETY: the caller's.
        unsafe {
            super::reductions_body(out, source, rows, |operation, rows, cols, out| {
                reduce_rows(operation, rows, cols, cols, out);
            })
        }
    }
    /// # Safety
    ///
    /// [`super::RowsFn`]'s.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn normalizations(out: *mut Element, source: *const Element, _: *mut f64, rows: &Rows) -> u32 {
        // SAFETY: the caller's.
        unsafe {
            super::normalizations_body(out, source, rows, |values, out, epsilon, center| {
                normalize(values, out, epsilon, center);
            })
        }
    }
}

/// One softmax row on `isa`. FMA is never used here, so all instantiations agree bit for bit.
pub(crate) fn softmax_row(values: &[Element], out: &mut [Element], exponentials: &mut [f64], isa: Isa) {
    assert!(isa.available(), "{isa:?} is not available on this host");
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: availability was just asserted, and both x86 instantiations include AVX2.
        Isa::Avx2 | Isa::Fma => unsafe { x86::softmax(values, out, exponentials) },
        _ => softmax_baseline(values, out, exponentials),
    }
}
/// One normalization row on `isa`, with `epsilon` already validated. See [`softmax_row`].
pub(crate) fn normalize_row(values: &[Element], out: &mut [Element], epsilon: f64, center: bool, isa: Isa) {
    assert!(isa.available(), "{isa:?} is not available on this host");
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as for `softmax_row`.
        Isa::Avx2 | Isa::Fma => unsafe { x86::normalize(values, out, epsilon, center) },
        _ => normalize_baseline(values, out, epsilon, center),
    }
}
/// Ordered sums of evenly spaced contiguous rows on `isa`. See [`softmax_row`].
pub(crate) fn sum_rows(rows: &[Element], stride: usize, cols: usize, out: &mut [Element], isa: Isa) {
    assert!(isa.available(), "{isa:?} is not available on this host");
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as for `softmax_row`.
        Isa::Avx2 | Isa::Fma => unsafe { x86::sum_rows(rows, stride, cols, out) },
        _ => sum_rows_baseline(rows, stride, cols, out),
    }
}

/// The columns of a row whose exponentials are taken at once, in a block on the stack: whole vectors
/// of f64, so a column's lane is its number modulo [`LANES`] in every block.
const GATHER: usize = 32;

/// Where an element stands among all f32 values, as an integer: greater for a greater element, with
/// `-0` just under `+0`, a NaN with its sign bit clear above `+inf` and one with it set under `-inf`.
/// It is its own inverse. Integers are what every instantiation takes the greatest of in one
/// instruction a lane and without a thought for a zero's sign.
#[inline(always)]
fn key(bits: u32) -> i32 {
    let bits = bits.cast_signed();
    bits ^ ((bits >> 31) & i32::MAX)
}
/// Whether these are the bits of a NaN.
#[inline(always)]
fn nan(bits: u32) -> bool {
    bits << 1 > 0xff00_0000
}
/// Where an element stands from the greatest down, or from the least up, as an integer that is
/// greater for one that stands ahead: a NaN ahead of any number, and the two zeros level, as equal
/// elements are.
#[inline(always)]
fn rank(value: f32, greatest: bool) -> i32 {
    let bits = value.to_bits();
    // The two zeros as one. No number has the key that a NaN is given here, nor that key turned
    // over: both are the keys of NaNs.
    let among = key(if bits == 0x8000_0000 { 0 } else { bits });
    if nan(bits) {
        i32::MAX
    } else if greatest {
        among
    } else {
        !among
    }
}
/// A row's greatest element, or its least: NaN if it has one, and of the two zeros the positive, or
/// the negative. Keys are integers, so the order they are compared in changes nothing, and a long
/// row is compared many at once.
#[inline(always)]
fn extreme(cols: usize, at: impl Fn(usize) -> f32, greatest: bool) -> f32 {
    let (mut any, mut held) = (false, key(at(0).to_bits()));
    for col in 0..cols {
        let bits = at(col).to_bits();
        any |= nan(bits);
        held = if greatest { held.max(key(bits)) } else { held.min(key(bits)) };
    }
    if any { f32::NAN } else { f32::from_bits(key(held.cast_unsigned()).cast_unsigned()) }
}
/// The column of the first of a row's elements that none stands ahead of, as [`rank`] has them stand.
#[inline(always)]
fn foremost(cols: usize, at: impl Fn(usize) -> f32, greatest: bool) -> usize {
    let (mut first, mut held) = (0, rank(at(0), greatest));
    for col in 1..cols {
        let next = rank(at(col), greatest);
        // Only one that stands ahead: of equals the first stays.
        (first, held) = if next > held { (col, next) } else { (first, held) };
    }
    first
}
/// The logarithm of the sum of e to each of a row's `cols` elements, as `max + ln(sum of e^(x - max))`,
/// which neither overflows nor loses the small terms a sum of exponentials itself would. A NaN gives
/// NaN, `+inf` gives itself, and a row of nothing but `-inf` gives that. The row is read through `at`,
/// wherever its elements lie.
///
/// The exponentials are [`exp_nonpositive`] of differences in f64, added in f64 into [`LANES`] totals
/// by column modulo `LANES`, and those in lane order, as a softmax adds its own. The total is at least
/// one, its logarithm is [`math::log_wide`], and the sum with the maximum is rounded to f32 once. So
/// the result is the f32 nearest the exact value to within a few f64 ulps of the larger of `max` and
/// the logarithm: where those two nearly cancel, that is more than half an ulp of the small result.
#[inline(always)]
fn log_sum_exp(cols: usize, at: impl Fn(usize) -> f32) -> f32 {
    let most = extreme(cols, &at, true);
    if !most.is_finite() {
        return most;
    }
    let most = f64::from(most);
    let mut totals = [0.0f64; LANES];
    for col in 0..cols {
        totals[col % LANES] += exp_nonpositive(f64::from(at(col)) - most);
    }
    (most + math::log_wide(totals[0] + totals[1] + totals[2] + totals[3])) as f32
}
/// [`log_sum_exp`] of a row lying whole, with the same operations on the same values in the same
/// order, a vector of exponentials at once.
#[inline(always)]
fn log_sum_exp_whole<L: Lane>(values: &[L]) -> f32 {
    let most = extreme(values.len(), |col| values[col].get(), true);
    if !most.is_finite() {
        return most;
    }
    let most = f64::from(most);
    let mut totals = [0.0f64; LANES];
    for values in values.chunks(GATHER) {
        // Past the row's last column `-inf`, whose exponential is `+0` and adds nothing to a total,
        // which is never `-0`.
        let mut terms = [f64::NEG_INFINITY; GATHER];
        let (blocks, rest) = values.as_chunks::<LANES>();
        for (terms, block) in terms.as_chunks_mut::<LANES>().0.iter_mut().zip(blocks) {
            for lane in 0..LANES {
                terms[lane] = f64::from(block[lane].get()) - most;
            }
        }
        for (term, value) in terms[blocks.len() * LANES..].iter_mut().zip(rest) {
            *term = f64::from(value.get()) - most;
        }
        // Plain loops over whole vectors, as in `softmax_body`. `GATHER` is whole vectors, so a
        // column's lane is its number modulo `LANES` in every block.
        let terms = &mut terms[..values.len().next_multiple_of(LANES)];
        for term in terms.iter_mut() {
            *term = exp_nonpositive(*term);
        }
        for block in terms.as_chunks::<LANES>().0 {
            for lane in 0..LANES {
                totals[lane] += block[lane];
            }
        }
    }
    (most + math::log_wide(totals[0] + totals[1] + totals[2] + totals[3])) as f32
}

/// A row's `count` elements that stand foremost from the greatest down, in that order, into `out`.
#[inline(always)]
fn top<L: Lane>(count: usize, cols: usize, at: impl Fn(usize) -> f32, out: &mut [L]) {
    // The foremost so far, in order, at the start of `out`. Each element goes in ahead of those it
    // stands ahead of, which move down one, and the last falls off once `count` are held.
    for col in 0..cols {
        let value = at(col);
        let standing = rank(value, true);
        let ahead = |held: L| standing > rank(held.get(), true);
        let mut place = if col < count {
            col
        } else if ahead(out[count - 1]) {
            count - 1
        } else {
            continue;
        };
        while place > 0 && ahead(out[place - 1]) {
            out[place] = out[place - 1];
            place -= 1;
        }
        out[place] = L::put(value);
    }
}

/// One row reduced: its `cols` elements, at least one, read through `at` wherever they lie, and `out`
/// as wide as the reduction. See [`Reduce`] for what each gives.
#[inline(always)]
pub(crate) fn reduce_row<L: Lane>(operation: Reduce, cols: usize, at: impl Fn(usize) -> f32, out: &mut [L]) {
    match operation {
        Reduce::Max => out[0] = L::put(extreme(cols, at, true)),
        Reduce::Min => out[0] = L::put(extreme(cols, at, false)),
        // The count is exact: the graph takes no more columns than f32 counts.
        Reduce::Mean => out[0] = L::put((0..cols).fold(0.0f32, |sum, col| sum + at(col)) / cols as f32),
        Reduce::LogSumExp => out[0] = L::put(log_sum_exp(cols, at)),
        Reduce::ArgMax => out[0] = L::put(foremost(cols, at, true) as f32),
        Reduce::ArgMin => out[0] = L::put(foremost(cols, at, false) as f32),
        Reduce::Top(count) => top(count, cols, at, out),
    }
}

/// Each `cols`-wide row of `rows` reduced into `out`, rows `stride` elements apart: what [`reduce_row`]
/// gives for each, to the bit.
#[inline(always)]
fn reduce_rows_body(operation: Reduce, rows: &[Element], stride: usize, cols: usize, out: &mut [Element]) {
    if operation == Reduce::Mean {
        // The ordered sums, several rows at once as `sum_rows_body` adds them, and each divided.
        sum_rows_body(rows, stride, cols, out);
        for slot in out {
            *slot = (f32::from_le_bytes(*slot) / cols as f32).to_le_bytes();
        }
        return;
    }
    for (index, out) in out.chunks_exact_mut(operation.width()).enumerate() {
        let row = &rows[index * stride..][..cols];
        if operation == Reduce::LogSumExp {
            out[0] = log_sum_exp_whole(row).to_le_bytes();
        } else {
            reduce_row(operation, cols, |col| f32::from_le_bytes(row[col]), out);
        }
    }
}
#[inline(never)]
fn reduce_rows_baseline(operation: Reduce, rows: &[Element], stride: usize, cols: usize, out: &mut [Element]) {
    reduce_rows_body(operation, rows, stride, cols, out);
}
/// Reductions of evenly spaced contiguous rows on `isa`, each of at least one column. See [`softmax_row`].
pub(crate) fn reduce_rows(
    operation: Reduce,
    rows: &[Element],
    stride: usize,
    cols: usize,
    out: &mut [Element],
    isa: Isa,
) {
    assert!(isa.available(), "{isa:?} is not available on this host");
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: as for `softmax_row`.
        Isa::Avx2 | Isa::Fma => unsafe { x86::reduce_rows(operation, rows, stride, cols, out) },
        _ => reduce_rows_baseline(operation, rows, stride, cols, out),
    }
}
/// Writes what a whole matrix's rows give to the first argument, from the second, and says whether that
/// holds a NaN that isn't the one NaN.
///
/// # Safety
///
/// The second is valid for reading the matrix's `rows * cols` elements, the first for reading and writing the
/// result's, and the third, aligned for an f64, for `room` bytes of both. None shares a byte with another. The host
/// has the instructions the kernel was compiled for.
type RowsFn = unsafe fn(*mut Element, *const Element, *mut f64, &Rows) -> u32;
/// A row operation over a whole matrix lying in order, its kernel chosen once.
#[derive(Debug)]
#[allow(clippy::struct_field_names)] // A matrix's rows are its rows.
pub(crate) struct Rows {
    kernel: RowsFn,
    rows: usize,
    cols: usize,
    /// Of a normalization.
    epsilon: f64,
    center: bool,
    /// Of a reduction.
    reduce: Option<Reduce>,
    /// Bytes of scratch a run is charged for, and of those its kernel uses.
    scratch: usize,
    room: usize,
    /// Elements of the result.
    results: usize,
}
impl Rows {
    /// The ordered sum of each row. See [`sum_rows`].
    pub(crate) fn sums(rows: usize, cols: usize, isa: Isa) -> Self {
        assert!(isa.available(), "{isa:?} is not available on this host");
        let kernel: RowsFn = match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::Fma if rows >= SUM_ROWS => x86::sums,
            _ if rows < SUM_ROWS => few_sums,
            _ => sums,
        };
        Self { kernel, rows, cols, epsilon: 0.0, center: false, reduce: None, scratch: 0, room: 0, results: rows }
    }
    /// Each row, of at least one column, reduced. See [`reduce_rows`].
    pub(crate) fn reduced(operation: Reduce, rows: usize, cols: usize, isa: Isa) -> Self {
        assert!(isa.available(), "{isa:?} is not available on this host");
        let kernel: RowsFn = match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::Fma => x86::reductions,
            _ => reductions,
        };
        let results = rows * operation.width();
        Self { kernel, rows, cols, epsilon: 0.0, center: false, reduce: Some(operation), scratch: 0, room: 0, results }
    }
    /// Each row's softmax. See [`softmax_row`].
    pub(crate) fn softmax(rows: usize, cols: usize, isa: Isa) -> Self {
        assert!(isa.available(), "{isa:?} is not available on this host");
        let scratch = softmax_scratch(cols) * size_of::<f64>();
        let (kernel, room): (RowsFn, usize) = match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::Fma if (1..=x86::SHORT).contains(&cols) => (x86::short_softmaxes, 0),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::Fma => (x86::softmaxes, scratch),
            _ => (softmaxes, scratch),
        };
        Self { kernel, rows, cols, epsilon: 0.0, center: false, reduce: None, scratch, room, results: rows * cols }
    }
    /// Each row normalized, with `epsilon` already validated. See [`normalize_row`].
    pub(crate) fn normalized(rows: usize, cols: usize, (epsilon, center): (f64, bool), isa: Isa) -> Self {
        assert!(isa.available(), "{isa:?} is not available on this host");
        let kernel: RowsFn = match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::Fma => x86::normalizations,
            _ => normalizations,
        };
        Self { kernel, rows, cols, epsilon, center, reduce: None, scratch: 0, room: 0, results: rows * cols }
    }
    /// Bytes of scratch a run is charged for: what a row by itself takes, whatever this kernel does.
    pub(crate) fn scratch(&self) -> usize {
        self.scratch
    }
    /// Bytes of scratch [`Self::run`] needs, aligned for an f64.
    pub(crate) fn room(&self) -> usize {
        self.room
    }
    /// The rows of `source` into `out`, with any NaN the one NaN.
    ///
    /// # Safety
    ///
    /// [`RowsFn`]'s.
    #[inline(always)]
    pub(crate) unsafe fn run(&self, source: *const Element, scratch: *mut f64, out: *mut Element) {
        // SAFETY: the caller's. The constructors found the instantiation available.
        let found = unsafe { (self.kernel)(out, source, scratch, self) };
        if found != 0 {
            // SAFETY: the caller's, and the kernel wrote every one.
            settle_each(unsafe { std::slice::from_raw_parts_mut(out, self.results) });
        }
    }
}
/// [`sum_rows_body`] of rows with nothing between them.
///
/// # Safety
///
/// [`RowsFn`]'s.
#[inline(always)]
unsafe fn sums_body(out: *mut Element, source: *const Element, rows: &Rows) -> u32 {
    let &Rows { rows, cols, .. } = rows;
    // SAFETY: the caller's, for a row and a column the matrix has.
    let read = |row: usize, col: usize| f32::from_le_bytes(unsafe { *source.add(row * cols + col) });
    let (mut first, mut found) = (0, 0);
    while rows - first >= SUM_ROWS {
        let mut sums = [0.0f32; SUM_ROWS];
        for col in 0..cols {
            for (lane, sum) in sums.iter_mut().enumerate() {
                *sum += read(first + lane, col);
            }
        }
        for (lane, sum) in sums.into_iter().enumerate() {
            // SAFETY: the caller's: one of the `rows` results.
            unsafe { *out.add(first + lane) = sum.to_le_bytes() };
            found |= u32::from(sum.is_nan());
        }
        first += SUM_ROWS;
    }
    // SAFETY: the caller's: the rows that are left.
    found | unsafe { last_sums(out.add(first), source.add(first * cols), rows - first, cols) }
}
/// The ordered sum of each of `rows` rows, one after another.
///
/// # Safety
///
/// [`RowsFn`]'s, for a matrix of `rows` by `cols`.
#[inline(always)]
unsafe fn last_sums(out: *mut Element, source: *const Element, rows: usize, cols: usize) -> u32 {
    let mut found = 0;
    for row in 0..rows {
        let mut sum = 0.0f32;
        for col in 0..cols {
            // SAFETY: the caller's, for a row and a column the matrix has.
            sum += f32::from_le_bytes(unsafe { *source.add(row * cols + col) });
        }
        // SAFETY: the caller's: one of the `rows` results.
        unsafe { *out.add(row) = sum.to_le_bytes() };
        found |= u32::from(sum.is_nan());
    }
    found
}
/// [`sums`] of fewer rows than it takes at once.
///
/// # Safety
///
/// [`RowsFn`]'s.
unsafe fn few_sums(out: *mut Element, source: *const Element, _: *mut f64, rows: &Rows) -> u32 {
    // SAFETY: the caller's.
    unsafe { last_sums(out, source, rows.rows, rows.cols) }
}
/// `row` for each row of a matrix of at least one column, and of the result. It is a function of its own, taking
/// slices: that is what tells the compiler that a row and its result are apart, without which neither kernel's
/// loops become vectors.
///
/// # Safety
///
/// [`RowsFn`]'s.
#[inline(always)]
unsafe fn each_row(
    out: *mut Element,
    source: *const Element,
    rows: &Rows,
    mut row: impl FnMut(&[Element], &mut [Element]),
) {
    for at in 0..rows.rows {
        // SAFETY: the caller's, and nothing else refers to this row of the result.
        unsafe {
            let values = std::slice::from_raw_parts(source.add(at * rows.cols), rows.cols);
            row(values, std::slice::from_raw_parts_mut(out.add(at * rows.cols), rows.cols));
        }
    }
}
/// # Safety
///
/// [`RowsFn`]'s.
#[inline(always)]
unsafe fn softmaxes_body(
    out: *mut Element,
    source: *const Element,
    scratch: *mut f64,
    rows: &Rows,
    row: impl Fn(&[Element], &mut [Element], &mut [f64]),
) -> u32 {
    let length = softmax_scratch(rows.cols);
    // SAFETY: the caller's: `scratch` is room for `length`, every one written before the slice is made.
    let exponentials = unsafe {
        for at in 0..length {
            scratch.add(at).write(0.0);
        }
        std::slice::from_raw_parts_mut(scratch, length)
    };
    // SAFETY: the caller's.
    unsafe { each_row(out, source, rows, |values, out| row(values, out, exponentials)) };
    0
}
/// # Safety
///
/// [`RowsFn`]'s.
#[inline(always)]
unsafe fn normalizations_body(
    out: *mut Element,
    source: *const Element,
    rows: &Rows,
    row: impl Fn(&[Element], &mut [Element], f64, bool),
) -> u32 {
    // SAFETY: the caller's.
    unsafe { each_row(out, source, rows, |values, out| row(values, out, rows.epsilon, rows.center)) };
    0
}
/// `reduce` of a reduction's whole matrix, its columns and its results.
///
/// # Safety
///
/// [`RowsFn`]'s.
#[inline(always)]
unsafe fn reductions_body(
    out: *mut Element,
    source: *const Element,
    rows: &Rows,
    reduce: impl Fn(Reduce, &[Element], usize, &mut [Element]),
) -> u32 {
    let operation = rows.reduce.expect("made by `Rows::reduced`");
    // SAFETY: the caller's: the matrix's elements, and the result's, which nothing else refers to.
    let (values, results) = unsafe {
        (std::slice::from_raw_parts(source, rows.rows * rows.cols), std::slice::from_raw_parts_mut(out, rows.results))
    };
    reduce(operation, values, rows.cols, results);
    results.iter().fold(0, |found, value| found | u32::from(f32::from_le_bytes(*value).is_nan()))
}
/// # Safety
///
/// [`RowsFn`]'s.
unsafe fn reductions(out: *mut Element, source: *const Element, _: *mut f64, rows: &Rows) -> u32 {
    // SAFETY: the caller's.
    unsafe {
        reductions_body(out, source, rows, |operation, rows, cols, out| {
            reduce_rows_baseline(operation, rows, cols, cols, out);
        })
    }
}
/// # Safety
///
/// [`RowsFn`]'s.
unsafe fn sums(out: *mut Element, source: *const Element, _: *mut f64, rows: &Rows) -> u32 {
    // SAFETY: the caller's.
    unsafe { sums_body(out, source, rows) }
}
/// # Safety
///
/// [`RowsFn`]'s.
unsafe fn softmaxes(out: *mut Element, source: *const Element, scratch: *mut f64, rows: &Rows) -> u32 {
    // SAFETY: the caller's.
    unsafe { softmaxes_body(out, source, scratch, rows, softmax_baseline) }
}
/// # Safety
///
/// [`RowsFn`]'s.
unsafe fn normalizations(out: *mut Element, source: *const Element, _: *mut f64, rows: &Rows) -> u32 {
    // SAFETY: the caller's.
    unsafe { normalizations_body(out, source, rows, normalize_baseline) }
}

/// Ordered f32 reduction, with one rounding after every addition. Starts at +0.
#[must_use]
pub fn sum(values: &[f32]) -> f32 {
    settled(ordered_sum(values))
}

/// Stable softmax of one row. `exponentials` is scratch of at least [`softmax_scratch`] elements.
///
/// Any NaN poisons the row. Positive infinities share probability equally; all negative infinities
/// (an all-masked row) produce zeros. Empty rows produce an empty result. Finite rows subtract the
/// row's maximum in f64, take [`exp_nonpositive`] once per element, accumulate in f64 and round each
/// quotient to f32. This accurate contract is distinct from strict-f32 arithmetic.
pub fn softmax(values: &[f32], out: &mut [f32], exponentials: &mut [f64]) {
    softmax_body(values, out, exponentials);
}

/// Accurate row normalization, without affine weights. Uses f64 statistics and f32 outputs.
/// `center` selects population layer normalization; false selects RMS normalization.
/// Nonfinite inputs propagate through IEEE arithmetic, and every NaN result is the one NaN. Empty rows
/// are accepted.
/// Epsilon must be finite and strictly positive; validation happens before any output write.
pub fn normalize(values: &[f32], out: &mut [f32], epsilon: f64, center: bool) -> crate::Result<()> {
    if values.len() != out.len() || !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(crate::compute::error("normalization requires matching lengths and finite positive epsilon"));
    }
    if !values.is_empty() {
        normalize_body(values, out, epsilon, center);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn softmax_alloc(values: &[f32], out: &mut [f32]) {
        softmax(values, out, &mut vec![0.0; softmax_scratch(values.len())]);
    }

    #[test]
    fn ordered_sum_keeps_cancellation_and_zero_contract() {
        assert_eq!(sum(&[]).to_bits(), 0);
        assert_eq!(sum(&[-0.0]).to_bits(), 0);
        assert_eq!(sum(&[16_777_216.0, 1.0, -16_777_216.0]).to_bits(), 0);
        assert_eq!(sum(&[f32::INFINITY, f32::NEG_INFINITY]).to_bits(), 0x7fc0_0000);
        assert_eq!(sum(&[f32::from_bits(1), f32::from_bits(1)]).to_bits(), 2);
    }

    #[test]
    fn softmax_degenerate_and_extreme_rows() {
        let mut empty = [];
        softmax_alloc(&[], &mut empty);
        let mut out = [0.0; 3];
        softmax_alloc(&[f32::NEG_INFINITY; 3], &mut out);
        assert!(out.iter().all(|v| v.to_bits() == 0));
        softmax_alloc(&[f32::INFINITY, 0.0, f32::INFINITY], &mut out);
        assert_eq!(out.map(f32::to_bits), [0.5f32.to_bits(), 0, 0.5f32.to_bits()]);
        softmax_alloc(&[0.0, f32::NAN, 1.0], &mut out);
        assert_eq!(out.map(f32::to_bits), [0x7fc0_0000; 3]);
        normalize(&[0.0, f32::from_bits(0xffc0_0001), 1.0], &mut out, 1e-5, true).unwrap();
        assert_eq!(out.map(f32::to_bits), [0x7fc0_0000; 3]);
        softmax_alloc(&[f32::MAX, 0.0, -f32::MAX], &mut out);
        assert_eq!(out.map(f32::to_bits), [1.0f32.to_bits(), 0, 0]);
    }

    /// Terms built so that their quotients lie on an f32 rounding midpoint or within a few f64 ulps of
    /// one, among the normal and the subnormal f32s: the bracket must never settle for other bits than
    /// the division's, and a plain reciprocal must give some.
    #[test]
    fn quotients_are_divisions_at_rounding_midpoints() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut reciprocal_differs = 0u32;
        for _ in 0..100_000 {
            let total = 1.0 + (next() >> 12) as f64 * 2f64.powi(-52 + (next() % 20) as i32);
            let terms: [f64; 8] = std::array::from_fn(|_| {
                // Any f32 from the smallest subnormal up to 1, and the point halfway to the next.
                let bits = (next() % 0x3f80_0000) as u32;
                let middle = f64::midpoint(f64::from(f32::from_bits(bits)), f64::from(f32::from_bits(bits + 1)));
                let term = (middle * total).min(1.0);
                let moved = f64::from_bits(term.to_bits() + next() % 9 - 4).min(1.0);
                if moved < exp_nonpositive(EXP_CUTOFF) { 0.0 } else { moved }
            });
            let mut out = [0.0f32; 8];
            quotients(&terms, total, &mut out);
            for (term, actual) in terms.iter().zip(out) {
                let expected = (term / total) as f32;
                assert_eq!(actual.to_bits(), expected.to_bits(), "{term:e} / {total:e}");
                reciprocal_differs += u32::from(((term * (1.0 / total)) as f32).to_bits() != expected.to_bits());
            }
        }
        assert!(reciprocal_differs > 1000, "the terms must be ones a reciprocal gets wrong: {reciprocal_differs}");
    }

    #[test]
    fn softmax_matches_independent_unshifted_reference_and_translation() {
        for n in [1, 7, 16, 33, 4097] {
            let input: Vec<f32> = (0..n).map(|i| (i % 31) as f32 * 0.25 - 4.0).collect();
            let denominator: f64 = input.iter().map(|v| f64::from(*v).exp()).sum();
            let mut out = vec![0.0; n];
            softmax_alloc(&input, &mut out);
            for (value, actual) in input.iter().zip(&out) {
                let expected = f64::from(*value).exp() / denominator;
                assert!((f64::from(*actual) - expected).abs() <= expected * 1e-7);
            }
            let shifted: Vec<f32> = input.iter().map(|v| v + 1024.0).collect();
            let mut translated = vec![0.0; n];
            softmax_alloc(&shifted, &mut translated);
            assert_eq!(out, translated);
        }
    }

    #[test]
    fn normalization_validates_before_writing_and_handles_extremes() {
        let mut out = [42.0; 2];
        for epsilon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(normalize(&[1.0, 2.0], &mut out, epsilon, true).is_err());
            assert_eq!(out.map(f32::to_bits), [42.0f32.to_bits(); 2]);
        }
        normalize(&[f32::MAX, -f32::MAX], &mut out, 1e-5, true).unwrap();
        assert_eq!(out.map(f32::to_bits), [1.0f32.to_bits(), (-1.0f32).to_bits()]);
        normalize(&[2.0, 2.0], &mut out, 1e-5, true).unwrap();
        assert_eq!(out.map(f32::to_bits), [0; 2]);
        normalize(&[], &mut [], 1e-5, false).unwrap();
    }

    #[test]
    fn normalization_matches_analytic_rows() {
        let mut out = [0.0; 2];
        normalize(&[3.0, 4.0], &mut out, 0.5, false).unwrap();
        for (actual, numerator) in out.into_iter().zip([3.0, 4.0]) {
            assert!((f64::from(actual) - numerator / 13.0f64.sqrt()).abs() < 1e-7);
        }
        normalize(&[1.0, 3.0], &mut out, 3.0, true).unwrap();
        assert_eq!(out.map(f32::to_bits), [(-0.5f32).to_bits(), 0.5f32.to_bits()]);
    }
}
