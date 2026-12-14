//! Experimental symmetric int8 and packed int4 matrix-vector arithmetic. Quantization policy belongs
//! to the host. Weights and activations are signed, zero point zero. Accumulation is exact: a partial
//! sum of 2^16 products of int8 fits i32 even for -128 * -128, and totals are i64. Output applies
//! explicit positive finite f64 scales and rounds once to f32. This is not strict-f32 tensor matmul
//! semantics, and how well a real model survives quantizing is the host's to establish.
//!
//! The kernels are plain loops under each instruction set's features, which is enough: LLVM gives
//! `vpmovsxbw` and `vpmaddwd` under AVX2, and `sdot` under the AArch64 dot-product extension.
#![allow(clippy::inline_always)] // It is how a body gets compiled under each set of target features.
use crate::compute::error;

mod matrix;
pub use matrix::Matrix;

/// Longest slice whose i64 total can't overflow, at 2^14 per element.
const MAX_ELEMENTS: usize = 1 << 48;
/// Products per i32 partial sum: at most 2^14 each, so 2^30 in all, and a horizontal sum this rarely.
const PARTIAL: usize = 1 << 16;

/// Which instantiation of the integer kernels runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegerIsa {
    Baseline,
    /// AVX2 on `x86_64`, the dot-product extension on `aarch64`.
    Native,
}
impl IntegerIsa {
    #[must_use]
    pub fn detect() -> Self {
        if Self::Native.available() { Self::Native } else { Self::Baseline }
    }
    #[must_use]
    pub fn available(self) -> bool {
        match self {
            Self::Baseline => true,
            #[cfg(target_arch = "x86_64")]
            Self::Native => std::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "aarch64")]
            Self::Native => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            Self::Native => false,
        }
    }
}

#[inline(always)]
fn dot_body(left: &[i8], right: &[i8]) -> i64 {
    left.chunks(PARTIAL)
        .zip(right.chunks(PARTIAL))
        .map(|(a, b)| {
            let partial: i32 = a.iter().zip(b).map(|(x, y)| i32::from(*x) * i32::from(*y)).sum();
            i64::from(partial)
        })
        .sum()
}
/// One nibble's signed value, the low one when `high` is false.
#[inline(always)]
fn nibble<const HIGH: bool>(byte: u8) -> i8 {
    let shifted = if HIGH { byte } else { byte << 4 };
    i8::from_ne_bytes([shifted]) >> 4
}
/// Packed int4 weights, low nibble first, against int8 activations. A trailing odd activation reads
/// the last byte's low nibble.
#[inline(always)]
fn dot_i4_body(packed: &[u8], input: &[i8]) -> i64 {
    let (pairs, odd) = input.as_chunks::<2>();
    // Each product is at most 2^10, so these partials can't overflow either.
    let mut total: i64 = pairs
        .chunks(PARTIAL)
        .zip(packed.chunks(PARTIAL))
        .map(|(pairs, bytes)| {
            let partial: i32 = pairs
                .iter()
                .zip(bytes)
                .map(|(pair, byte)| {
                    i32::from(nibble::<false>(*byte)) * i32::from(pair[0])
                        + i32::from(nibble::<true>(*byte)) * i32::from(pair[1])
                })
                .sum();
            i64::from(partial)
        })
        .sum();
    if let [last] = odd {
        total += i64::from(nibble::<false>(packed[pairs.len()])) * i64::from(*last);
    }
    total
}
/// One output row: its exact sum scaled and rounded once. The scales multiply each other first, so
/// that scales only representable together stay representable.
#[inline(always)]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn scaled(accumulator: i64, scale: f64, input_scale: f64) -> f32 {
    // Exact in f64 up to 2^53, which takes 2^39 of the largest product.
    (accumulator as f64 * (scale * input_scale)) as f32
}
#[inline(always)]
fn matvec_body(weights: &[i8], input: &[i8], scales: &[f64], input_scale: f64, out: &mut [f32]) {
    if input.is_empty() {
        out.fill(0.0);
        return;
    }
    for ((row, out), scale) in weights.chunks_exact(input.len()).zip(out.iter_mut()).zip(scales) {
        *out = scaled(dot_body(row, input), *scale, input_scale);
    }
}
#[inline(always)]
fn matvec_i4_body(
    dot: impl Fn(&[u8], &[i8]) -> i64,
    weights: &[u8],
    input: &[i8],
    groups: Groups<'_>,
    input_scale: f64,
    out: &mut [f32],
) {
    if input.is_empty() {
        out.fill(0.0);
        return;
    }
    let stride = input.len().div_ceil(2);
    for (group, (rows, scale)) in weights.chunks(stride * groups.rows).zip(groups.scales).enumerate() {
        let first = group * groups.rows;
        for (row, out) in rows.chunks_exact(stride).zip(&mut out[first..]) {
            *out = scaled(dot(row, input), *scale, input_scale);
        }
    }
}

macro_rules! instantiate {
    ($dot:ident, $dot_i4:ident, $matvec:ident, $matvec_i4:ident $(, $features:literal)?) => {
        $(#[target_feature(enable = $features)])?
        fn $dot(left: &[i8], right: &[i8]) -> i64 {
            dot_body(left, right)
        }
        $(#[target_feature(enable = $features)])?
        fn $dot_i4(packed: &[u8], input: &[i8]) -> i64 {
            dot_i4_body(packed, input)
        }
        $(#[target_feature(enable = $features)])?
        fn $matvec(weights: &[i8], input: &[i8], scales: &[f64], input_scale: f64, out: &mut [f32]) {
            matvec_body(weights, input, scales, input_scale, out);
        }
        $(#[target_feature(enable = $features)])?
        fn $matvec_i4(weights: &[u8], input: &[i8], groups: Groups<'_>, input_scale: f64, out: &mut [f32]) {
            matvec_i4_body(|row, input| dot_i4_body(row, input), weights, input, groups, input_scale, out);
        }
    };
}
instantiate!(dot_baseline, dot_i4_baseline, matvec_baseline, matvec_i4_baseline);
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)] // Every load below tolerates any alignment.
fn dot_native(left: &[i8], right: &[i8]) -> i64 {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_hadd_epi32, _mm_loadu_si128, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16,
        _mm256_setzero_si256,
    };
    let mut total = 0i64;
    for (a, b) in left.chunks(PARTIAL).zip(right.chunks(PARTIAL)) {
        let (a_blocks, a_tail) = a.as_chunks::<64>();
        let (b_blocks, b_tail) = b.as_chunks::<64>();
        // Four chains overlap in the pipeline. A chain gains 2^15 at most per 16 elements, and a
        // partial is 2^16 elements, so no lane comes near overflowing.
        let mut sums = [_mm256_setzero_si256(); 4];
        for (x, y) in a_blocks.iter().zip(b_blocks) {
            for (lane, sum) in sums.iter_mut().enumerate() {
                let at = lane * 16;
                // SAFETY: `at + 16 <= 64` bytes of each block; these loads tolerate any alignment.
                let (p, q) = unsafe {
                    (
                        _mm_loadu_si128(x[at..].as_ptr().cast::<__m128i>()),
                        _mm_loadu_si128(y[at..].as_ptr().cast::<__m128i>()),
                    )
                };
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(_mm256_cvtepi8_epi16(p), _mm256_cvtepi8_epi16(q)));
            }
        }
        let [s0, s1, s2, s3] = sums;
        let all = _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3));
        let wide = _mm_add_epi32(_mm256_castsi256_si128(all), _mm256_extracti128_si256::<1>(all));
        let pairs = _mm_hadd_epi32(wide, wide);
        total += i64::from(_mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs)));
        total += dot_body(a_tail, b_tail);
    }
    total
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)] // Every load below tolerates any alignment.
fn dot_i4_native(packed: &[u8], input: &[i8]) -> i64 {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_and_si128, _mm_cvtsi128_si32, _mm_hadd_epi32, _mm_loadl_epi64, _mm_loadu_si128,
        _mm_set1_epi8, _mm_setr_epi8, _mm_shuffle_epi8, _mm_srli_epi16, _mm_unpacklo_epi8, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16,
        _mm256_setzero_si256,
    };
    let signed = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1);
    let (values, value_tail) = input.as_chunks::<16>();
    let (bytes, byte_tail) = packed.split_at(values.len() * 8);
    let bytes = bytes.as_chunks::<8>().0;
    // A lane gains 2^11 at most per 16 elements, so the chain would need 2^20 blocks to overflow.
    let mut total = 0i64;
    for (bytes, values) in bytes.chunks(1 << 16).zip(values.chunks(1 << 16)) {
        let mut sum = _mm256_setzero_si256();
        for (packed, x) in bytes.iter().zip(values) {
            // SAFETY: 8 and 16 bytes of arrays that long; these loads tolerate any alignment.
            let (packed, x) = unsafe {
                (_mm_loadl_epi64(packed.as_ptr().cast::<__m128i>()), _mm_loadu_si128(x.as_ptr().cast::<__m128i>()))
            };
            let mask = _mm_set1_epi8(0x0f);
            let low = _mm_and_si128(packed, mask);
            let high = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
            let weights = _mm_shuffle_epi8(signed, _mm_unpacklo_epi8(low, high));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_cvtepi8_epi16(weights), _mm256_cvtepi8_epi16(x)));
        }
        let wide = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
        let pairs = _mm_hadd_epi32(wide, wide);
        total += i64::from(_mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs)));
    }
    total + dot_i4_body(byte_tail, value_tail)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn matvec_native(weights: &[i8], input: &[i8], scales: &[f64], input_scale: f64, out: &mut [f32]) {
    if input.is_empty() {
        out.fill(0.0);
        return;
    }
    if input.len() < 16 {
        matvec_short_native(weights, input, scales, input_scale, out);
        return;
    }
    // Rows go eight at a time, and the last group of fewer as one too: the activations are widened once
    // for every row of a group, and the group's sums are gathered across in one go.
    for first in (0..out.len()).step_by(SHARED) {
        let count = (out.len() - first).min(SHARED);
        let totals = rows_native(weights, first, count, input);
        for (r, total) in totals.into_iter().take(count).enumerate() {
            out[first + r] = scaled(total, scales[first + r], input_scale);
        }
    }
}
/// Rows of int8 weights one pass over the activations serves, which are then widened once for all.
#[cfg(target_arch = "x86_64")]
const SHARED: usize = 8;
/// [`dot_native`] of `count` rows of `weights` from row `first`, each as long as `input`: the first
/// `count` of the totals, the rest 0.
///
/// Activations short of a block of sixteen are widened from a copy padded with zeros, so a row's
/// sixteen bytes from where its own short tail begins may run on into the next row's: each byte past
/// the tail meets a zero. Only a row too near the end of `weights` for that is copied.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)] // Every load below tolerates any alignment.
fn rows_native(weights: &[i8], first: usize, count: usize, input: &[i8]) -> [i64; SHARED] {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16, _mm256_setzero_si256,
    };
    let k = input.len();
    let row = |r: usize| &weights[(first + r) * k..][..k];
    let (blocks, tail) = input.as_chunks::<16>();
    let whole = blocks.len() * 16;
    let mut totals = [0i64; SHARED];
    for start in (0..blocks.len()).step_by(PARTIAL / 16) {
        // A lane gains 2^15 at most per block and there are 2^12 of them, so none comes near overflowing.
        let mut sums = [_mm256_setzero_si256(); SHARED];
        for (at, block) in blocks.iter().enumerate().skip(start).take(PARTIAL / 16) {
            // SAFETY: sixteen bytes of an array that long; these loads tolerate any alignment.
            let x = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(block.as_ptr().cast::<__m128i>()) });
            for (r, sum) in sums.iter_mut().enumerate().take(count) {
                // SAFETY: bytes `at * 16` to `at * 16 + 16` of a row of `k >= whole` bytes; the load
                // tolerates any alignment.
                let w = unsafe { _mm_loadu_si128(row(r)[at * 16..].as_ptr().cast::<__m128i>()) };
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(_mm256_cvtepi8_epi16(w), x));
            }
        }
        for (total, sum) in totals.iter_mut().zip(across(sums)) {
            *total += i64::from(sum);
        }
    }
    if !tail.is_empty() {
        let mut padded = [0i8; 16];
        padded[..tail.len()].copy_from_slice(tail);
        // SAFETY: a local array of sixteen bytes; the load tolerates any alignment.
        let x = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(padded.as_ptr().cast::<__m128i>()) });
        // Fewer than sixteen products of at most 2^14 each: no lane comes near overflowing.
        let mut sums = [_mm256_setzero_si256(); SHARED];
        for (r, sum) in sums.iter_mut().enumerate().take(count) {
            let at = (first + r) * k + whole;
            let w = if at + 16 <= weights.len() {
                // SAFETY: `at + 16 <= weights.len()`, checked above; the load tolerates any alignment.
                unsafe { _mm_loadu_si128(weights[at..].as_ptr().cast::<__m128i>()) }
            } else {
                let mut copied = [0i8; 16];
                copied[..tail.len()].copy_from_slice(&row(r)[whole..]);
                // SAFETY: a local array of sixteen bytes; the load tolerates any alignment.
                unsafe { _mm_loadu_si128(copied.as_ptr().cast::<__m128i>()) }
            };
            *sum = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w), x);
        }
        for (total, sum) in totals.iter_mut().zip(across(sums)) {
            *total += i64::from(sum);
        }
    }
    totals
}
/// [`matvec_native`] for rows shorter than a block of sixteen, eight rows at a time: one widening of
/// the activations, padded with zeros, for every row; a multiply-add of each row's sixteen bytes from
/// its start, which may run on into the next row's, each byte past the row meeting a zero; and the eight
/// rows' totals scaled together. A row too near the end of `weights` for sixteen bytes is copied.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)] // Every load below tolerates any alignment.
fn matvec_short_native(weights: &[i8], input: &[i8], scales: &[f64], input_scale: f64, out: &mut [f32]) {
    use std::arch::x86_64::{__m128i, __m256i, _mm_loadu_si128, _mm256_cvtepi8_epi16, _mm256_madd_epi16};
    let k = input.len();
    // The activations after sixteen zeros: from byte 16 they are padded with zeros after, and from byte
    // `k` with zeros before, ending where a row's last sixteen bytes end.
    let mut padded = [0i8; 32];
    padded[16..16 + k].copy_from_slice(input);
    // SAFETY: sixteen bytes from 16 and from `k < 16` of a local array of 32; these loads tolerate any
    // alignment.
    let (x, x_end) = unsafe {
        (
            _mm256_cvtepi8_epi16(_mm_loadu_si128(padded[16..].as_ptr().cast::<__m128i>())),
            _mm256_cvtepi8_epi16(_mm_loadu_si128(padded[k..].as_ptr().cast::<__m128i>())),
        )
    };
    // Row `row`'s products, in lanes that each hold a sum of two, fewer than sixteen products of at most
    // 2^14 each in all, so that every total fits an i32 exactly. A row with sixteen bytes from its start
    // reads them; one at the end reads the sixteen ending where it does, against `x_end`.
    let products = |row: usize| -> __m256i {
        let at = row * k;
        if at + 16 <= weights.len() {
            // SAFETY: `at + 16 <= weights.len()`, checked above; the load tolerates any alignment.
            _mm256_madd_epi16(
                _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(weights[at..].as_ptr().cast::<__m128i>()) }),
                x,
            )
        } else if at + k >= 16 {
            // SAFETY: bytes `at + k - 16` to `at + k <= weights.len()`; the load tolerates any alignment.
            let w = unsafe { _mm_loadu_si128(weights[at + k - 16..].as_ptr().cast::<__m128i>()) };
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(w), x_end)
        } else {
            short_row_copied(&weights[at..at + k], x)
        }
    };
    let mut first = 0;
    while out.len() - first >= SHARED {
        // Where the group's last row has sixteen bytes from its start, every row of it has: one check,
        // and eight loads with no choice among them.
        let sums: [__m256i; SHARED] = if (first + SHARED - 1) * k + 16 <= weights.len() {
            std::array::from_fn(|r| {
                // SAFETY: row `first + r` starts at most at `(first + SHARED - 1) * k`, and sixteen bytes
                // from there are in `weights`, checked above; the load tolerates any alignment.
                let w = unsafe { _mm_loadu_si128(weights[(first + r) * k..].as_ptr().cast::<__m128i>()) };
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(w), x)
            })
        } else {
            std::array::from_fn(|r| products(first + r))
        };
        let each: &[f64; SHARED] = scales[first..first + SHARED].try_into().expect("eight scales");
        out[first..first + SHARED].copy_from_slice(&scaled_eight(across_vector(sums), each, input_scale));
        first += SHARED;
    }
    let count = out.len() - first;
    if count > 0 {
        let sums: [__m256i; SHARED] = std::array::from_fn(|r| {
            if r < count { products(first + r) } else { std::arch::x86_64::_mm256_setzero_si256() }
        });
        let mut each = [0.0f64; SHARED];
        each[..count].copy_from_slice(&scales[first..]);
        out[first..].copy_from_slice(&scaled_eight(across_vector(sums), &each, input_scale)[..count]);
    }
}
/// The products of a row of weights too short for sixteen bytes on either side of it: in a matrix of
/// fewer than sixteen bytes in all, so out of the way of every other.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cold]
#[allow(clippy::cast_ptr_alignment)] // The load below tolerates any alignment.
fn short_row_copied(row: &[i8], x: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm256_cvtepi8_epi16, _mm256_madd_epi16};
    let mut copied = [0i8; 16];
    copied[..row.len()].copy_from_slice(row);
    // SAFETY: a local array of sixteen bytes; the load tolerates any alignment.
    _mm256_madd_epi16(_mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(copied.as_ptr().cast::<__m128i>()) }), x)
}
/// Eight exact totals, each as [`scaled`] makes it: the total as an f64, times its scale times
/// `input_scale`, in that order, and rounded once to f32, four at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn scaled_eight(totals: std::arch::x86_64::__m256i, scales: &[f64; SHARED], input_scale: f64) -> [f32; SHARED] {
    use std::arch::x86_64::_mm_storeu_ps;
    let [low, high] = scaled_halves(totals, scales, input_scale);
    let mut out = [0.0f32; SHARED];
    // SAFETY: four f32 of an array of eight from each start; these stores tolerate any alignment.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), low);
        _mm_storeu_ps(out[4..].as_mut_ptr(), high);
    }
    out
}
/// [`scaled_eight`] as two vectors, the first four and the rest.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn scaled_halves(
    totals: std::arch::x86_64::__m256i,
    scales: &[f64; SHARED],
    input_scale: f64,
) -> [std::arch::x86_64::__m128; 2] {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_cvtepi32_pd, _mm256_cvtpd_ps, _mm256_extracti128_si256, _mm256_loadu_pd,
        _mm256_mul_pd, _mm256_set1_pd,
    };
    let factor = _mm256_set1_pd(input_scale);
    // SAFETY: four f64 of an array of eight from each start; these loads tolerate any alignment.
    let (low_scales, high_scales) =
        unsafe { (_mm256_loadu_pd(scales.as_ptr()), _mm256_loadu_pd(scales[4..].as_ptr())) };
    let low = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(totals)), _mm256_mul_pd(low_scales, factor));
    let high =
        _mm256_mul_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(totals)), _mm256_mul_pd(high_scales, factor));
    [_mm256_cvtpd_ps(low), _mm256_cvtpd_ps(high)]
}
/// The sum of each of eight vectors of eight i32 lanes, each of which fits one, in lane order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn across_vector(sums: [std::arch::x86_64::__m256i; SHARED]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{_mm256_add_epi32, _mm256_hadd_epi32, _mm256_permute2x128_si256};
    let [s0, s1, s2, s3, s4, s5, s6, s7] = sums;
    // Within each half: pairs, then quarters, so that lane `r` of a half holds that half's sum of row `r`.
    let low = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
    let high = _mm256_hadd_epi32(_mm256_hadd_epi32(s4, s5), _mm256_hadd_epi32(s6, s7));
    _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(low, high), _mm256_permute2x128_si256::<0x31>(low, high))
}
/// [`across_vector`] as an array.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)] // The store below tolerates any alignment.
fn across(sums: [std::arch::x86_64::__m256i; SHARED]) -> [i32; SHARED] {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256};
    let mut out = [0i32; SHARED];
    // SAFETY: thirty-two bytes of a local array of eight i32; the store tolerates any alignment.
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), across_vector(sums)) };
    out
}
/// The sum of eight i32 lanes that fits one.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn lanes(sum: std::arch::x86_64::__m256i) -> i64 {
    use std::arch::x86_64::{
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_hadd_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
    };
    let wide = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
    let pairs = _mm_hadd_epi32(wide, wide);
    i64::from(_mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs)))
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn matvec_i4_native(weights: &[u8], input: &[i8], groups: Groups<'_>, input_scale: f64, out: &mut [f32]) {
    if input.is_empty() {
        out.fill(0.0);
        return;
    }
    if input.len() <= 16 {
        matvec_i4_short_native(weights, input, groups, input_scale, out);
        return;
    }
    if input.len() < 64 {
        for first in (0..out.len()).step_by(SHARED) {
            let count = (out.len() - first).min(SHARED);
            let mut each = [0.0f64; SHARED];
            for (r, scale) in each.iter_mut().enumerate().take(count) {
                *scale = groups.scales[(first + r) / groups.rows];
            }
            let results = scaled_eight(rows_i4_short(weights, first, count, input), &each, input_scale);
            out[first..first + count].copy_from_slice(&results[..count]);
        }
        return;
    }
    if out.len() < SHARED_I4 {
        matvec_i4_body(|row, input| dot_i4_native(row, input), weights, input, groups, input_scale, out);
        return;
    }
    let stride = input.len().div_ceil(2);
    let whole = input.len() / 64 * 64;
    // What offsetting every weight by eight adds to every row.
    let offset = 8 * input[..whole].iter().map(|x| i64::from(*x)).sum::<i64>();
    let mut row = 0;
    while out.len() - row >= SHARED_I4 {
        let totals =
            rows_i4::<SHARED_I4>(std::array::from_fn(|r| &weights[(row + r) * stride..][..stride]), input, offset);
        for (r, total) in totals.into_iter().enumerate() {
            out[row + r] = scaled(total, groups.scales[(row + r) / groups.rows], input_scale);
        }
        row += SHARED_I4;
    }
    for at in row..out.len() {
        let total = dot_i4_native(&weights[at * stride..][..stride], input);
        out[at] = scaled(total, groups.scales[at / groups.rows], input_scale);
    }
}
/// [`matvec_i4_native`] for rows of at most sixteen activations, eight packed bytes, eight rows at a
/// time: one widening of the activations, padded with zeros, for every row; each row's eight bytes from
/// its start, which may run on into the next row's, each nibble past the row (its pad nibble among them)
/// meeting a zero; and the eight rows' totals scaled together. A row too near the end of `weights` for
/// eight bytes reads the eight that end where it does, against the activations moved to meet them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)] // Every load below tolerates any alignment.
fn matvec_i4_short_native(weights: &[u8], input: &[i8], groups: Groups<'_>, input_scale: f64, out: &mut [f32]) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadl_epi64, _mm_loadu_si128, _mm256_cvtepi8_epi16, _mm256_madd_epi16,
        _mm256_setzero_si256,
    };
    let (k, stride) = (input.len(), input.len().div_ceil(2));
    // The activations after sixteen zeros: from byte 16 they are padded with zeros after, and from byte
    // `2 * stride` with zeros before, ending with the last nibble of a row's last eight bytes.
    let mut padded = [0i8; 32];
    padded[16..16 + k].copy_from_slice(input);
    // SAFETY: sixteen bytes from 16 and from `2 * stride <= 16` of a local array of 32; these loads
    // tolerate any alignment.
    let (x, x_end) = unsafe {
        (
            _mm256_cvtepi8_epi16(_mm_loadu_si128(padded[16..].as_ptr().cast::<__m128i>())),
            _mm256_cvtepi8_epi16(_mm_loadu_si128(padded[2 * stride..].as_ptr().cast::<__m128i>())),
        )
    };
    // Eight packed bytes' nibbles times the activations they meet: fewer than sixteen products of at
    // most 2^10, exact in an i32.
    let products =
        |bytes: __m128i, x: __m256i| -> __m256i { _mm256_madd_epi16(_mm256_cvtepi8_epi16(signed_nibbles(bytes)), x) };
    let row_products = |row: usize| -> __m256i {
        let at = row * stride;
        if at + 8 <= weights.len() {
            // SAFETY: `at + 8 <= weights.len()`, checked above; the load reads eight bytes and tolerates
            // any alignment.
            products(unsafe { _mm_loadl_epi64(weights[at..].as_ptr().cast::<__m128i>()) }, x)
        } else if at + stride >= 8 {
            // SAFETY: bytes `at + stride - 8` to `at + stride <= weights.len()`; the load reads eight
            // bytes and tolerates any alignment.
            products(unsafe { _mm_loadl_epi64(weights[at + stride - 8..].as_ptr().cast::<__m128i>()) }, x_end)
        } else {
            let mut copied = [0u8; 16];
            copied[..stride].copy_from_slice(&weights[at..at + stride]);
            // SAFETY: a local array of sixteen bytes; the load tolerates any alignment.
            products(unsafe { _mm_loadu_si128(copied.as_ptr().cast::<__m128i>()) }, x)
        }
    };
    // The group of each row, counted as the rows go rather than divided out for each.
    let (mut group, mut left) = (0, groups.rows);
    let mut first = 0;
    while first < out.len() {
        let count = (out.len() - first).min(SHARED);
        let sums: [__m256i; SHARED] = if count == SHARED && (first + SHARED - 1) * stride + 8 <= weights.len() {
            // Where the group's last row has eight bytes from its start, every row of it has.
            std::array::from_fn(|r| {
                // SAFETY: row `first + r` starts at most at `(first + SHARED - 1) * stride`, and eight
                // bytes from there are in `weights`, checked above; the load reads eight bytes and
                // tolerates any alignment.
                products(unsafe { _mm_loadl_epi64(weights[(first + r) * stride..].as_ptr().cast::<__m128i>()) }, x)
            })
        } else {
            std::array::from_fn(|r| if r < count { row_products(first + r) } else { _mm256_setzero_si256() })
        };
        // A run of rows at a time shares one scale: a group of four rows takes two runs, not eight steps.
        let mut each = [0.0f64; SHARED];
        let mut r = 0;
        while r < count {
            let run = left.min(count - r);
            each[r..r + run].fill(groups.scales[group]);
            (r, left) = (r + run, left - run);
            if left == 0 {
                (group, left) = (group + 1, groups.rows);
            }
        }
        let results = scaled_eight(across_vector(sums), &each, input_scale);
        if count == SHARED {
            out[first..first + SHARED].copy_from_slice(&results);
        } else {
            out[first..first + count].copy_from_slice(&results[..count]);
        }
        first += count;
    }
}
/// [`dot_i4_native`] of `count` rows of `weights` from row `first`, for fewer than 64 activations, each
/// exact in an i32: the first `count` lanes of the totals, the rest 0.
///
/// Sixteen activations at a time are widened from a copy padded with zeros. Eight packed bytes become
/// their sixteen nibbles in activation order, low nibble first, and a table gives each its sign. Eight
/// bytes from where a row's own run begins may go on into the next row, or into its own pad nibble:
/// each such nibble meets a zero. Only a row too near the end of `weights` for that is copied.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)] // Every load below tolerates any alignment.
fn rows_i4_short(weights: &[u8], first: usize, count: usize, input: &[i8]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16,
        _mm256_setzero_si256,
    };
    let (k, stride) = (input.len(), input.len().div_ceil(2));
    // Fewer than 64 products of at most 2^10 each: no lane comes near overflowing.
    let mut sums = [_mm256_setzero_si256(); SHARED];
    for (block, part) in input.chunks(16).enumerate() {
        let mut padded = [0i8; 16];
        padded[..part.len()].copy_from_slice(part);
        // SAFETY: a local array of sixteen bytes; the load tolerates any alignment.
        let x = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(padded.as_ptr().cast::<__m128i>()) });
        for (r, sum) in sums.iter_mut().enumerate().take(count) {
            let at = (first + r) * stride + block * 8;
            let bytes = if at + 8 <= weights.len() {
                // SAFETY: `at + 8 <= weights.len()`, checked above; the load reads eight bytes and
                // tolerates any alignment.
                unsafe { _mm_loadl_epi64(weights[at..].as_ptr().cast::<__m128i>()) }
            } else {
                let own = &weights[at..(first + r + 1) * stride];
                let mut copied = [0u8; 16];
                copied[..own.len()].copy_from_slice(own);
                // SAFETY: a local array of sixteen bytes; the load tolerates any alignment.
                unsafe { _mm_loadu_si128(copied.as_ptr().cast::<__m128i>()) }
            };
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(_mm256_cvtepi8_epi16(signed_nibbles(bytes)), x));
        }
    }
    debug_assert!(k < 64);
    across_vector(sums)
}
/// The low eight of `bytes` as their sixteen nibbles in activation order, low nibble first, each with
/// its sign: 8 to 15 stand for -8 to -1.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn signed_nibbles(bytes: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_set1_epi8, _mm_setr_epi8, _mm_shuffle_epi8, _mm_srli_epi16, _mm_unpacklo_epi8,
    };
    let mask = _mm_set1_epi8(0x0f);
    let nibbles = _mm_unpacklo_epi8(_mm_and_si128(bytes, mask), _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask));
    _mm_shuffle_epi8(_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1), nibbles)
}
/// Rows of int4 weights one pass over the activations serves.
#[cfg(target_arch = "x86_64")]
const SHARED_I4: usize = 4;
/// [`dot_i4_native`] of each of `rows`, packed as long as `input` needs. `vpmaddubsw` wants one unsigned
/// side, so every weight has eight added to it, and `offset` is what that adds to a row's total: eight
/// times the activations' sum over whole blocks of 64.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)] // Every load below tolerates any alignment.
fn rows_i4<const ROWS: usize>(rows: [&[u8]; ROWS], input: &[i8], offset: i64) -> [i64; ROWS] {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_permute4x64_epi64, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_unpackhi_epi64, _mm256_unpacklo_epi64,
        _mm256_xor_si256,
    };
    // Four blocks of sums of two products at most 15 * 128 each stay inside an i16: 30720.
    const NARROW: usize = 4;
    let (blocks, tail) = input.as_chunks::<64>();
    let row_blocks = rows.map(|row| row[..input.len().div_ceil(2)].as_chunks::<32>().0);
    let (mask, eight, ones) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(0x88u8.cast_signed()), _mm256_set1_epi16(1));
    let apart = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
    );
    let mut totals = [-offset; ROWS];
    for first in (0..blocks.len()).step_by(PARTIAL / 64) {
        let end = (first + PARTIAL / 64).min(blocks.len());
        let mut sums = [_mm256_setzero_si256(); ROWS];
        for narrow in (first..end).step_by(NARROW) {
            let mut words = [_mm256_setzero_si256(); ROWS];
            for at in narrow..(narrow + NARROW).min(end) {
                // SAFETY: the first and second half of sixty-four bytes; these loads tolerate any alignment.
                let (low, high) = unsafe {
                    let start = blocks[at].as_ptr().cast::<__m256i>();
                    (_mm256_loadu_si256(start), _mm256_loadu_si256(start.add(1)))
                };
                // Activations at even positions meet low nibbles and those at odd ones meet high nibbles.
                let (low, high) = (_mm256_shuffle_epi8(low, apart), _mm256_shuffle_epi8(high, apart));
                let even = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_unpacklo_epi64(low, high));
                let odd = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_unpackhi_epi64(low, high));
                for (words, row) in words.iter_mut().zip(&row_blocks) {
                    // SAFETY: thirty-two bytes of an array that long; the load tolerates any alignment.
                    let packed = unsafe { _mm256_loadu_si256(row[at].as_ptr().cast::<__m256i>()) };
                    // Flipping a nibble's sign bit adds eight to its value.
                    let packed = _mm256_xor_si256(packed, eight);
                    let p = _mm256_maddubs_epi16(_mm256_and_si256(packed, mask), even);
                    let q = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask), odd);
                    *words = _mm256_add_epi16(*words, _mm256_add_epi16(p, q));
                }
            }
            for (sum, words) in sums.iter_mut().zip(words) {
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(words, ones));
            }
        }
        for (total, sum) in totals.iter_mut().zip(sums) {
            *total += lanes(sum);
        }
    }
    for (total, row) in totals.iter_mut().zip(rows) {
        *total += dot_i4_body(&row[blocks.len() * 32..], tail);
    }
    totals
}
#[cfg(target_arch = "aarch64")]
instantiate!(dot_native, dot_i4_native, matvec_native, matvec_i4_native, "dotprod");

/// `$native` when `$isa` is the native instantiation, which `$isa.available()` must already confirm.
macro_rules! dispatch {
    ($isa:expr, $native:expr, $baseline:expr) => {
        match $isa {
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            // SAFETY: every caller asserts this instantiation is available before dispatching.
            IntegerIsa::Native => unsafe { $native },
            _ => $baseline,
        }
    };
}

/// Exact integer dot product of equal lengths, with no temporary allocation.
#[must_use]
pub fn dot(left: &[i8], right: &[i8]) -> i64 {
    dot_with(left, right, IntegerIsa::detect())
}
/// [`dot`] on a chosen instantiation.
#[must_use]
pub fn dot_with(left: &[i8], right: &[i8], isa: IntegerIsa) -> i64 {
    assert_eq!(left.len(), right.len());
    assert!(left.len() <= MAX_ELEMENTS);
    assert!(isa.available());
    dispatch!(isa, dot_native(left, right), dot_baseline(left, right))
}
/// Exact product of packed int4 weights, low nibble first, with int8 activations. `packed` holds
/// `input.len().div_ceil(2)` bytes.
#[must_use]
pub fn dot_i4(packed: &[u8], input: &[i8]) -> i64 {
    dot_i4_with(packed, input, IntegerIsa::detect())
}
/// [`dot_i4`] on a chosen instantiation.
#[must_use]
pub fn dot_i4_with(packed: &[u8], input: &[i8], isa: IntegerIsa) -> i64 {
    assert_eq!(packed.len(), input.len().div_ceil(2));
    assert!(input.len() <= MAX_ELEMENTS);
    assert!(isa.available());
    dispatch!(isa, dot_i4_native(packed, input), dot_i4_baseline(packed, input))
}

/// Whether `scale` is finite and positive and its product with `input_scale` is finite, for an
/// `input_scale` already known to be finite and positive. Then that is a scale above zero, which no NaN
/// is, whose product is at most the greatest f64: an infinite scale makes an infinite product. Two
/// comparisons and a product, with no branch, where asking each for `is_finite` has the compiler
/// classify each scale's bits.
#[allow(clippy::needless_bitwise_bool)] // Both sides are cheap; no branch lets the scales' loop vectorize.
fn valid_scale(scale: f64, input_scale: f64) -> bool {
    (scale > 0.0) & (scale * input_scale <= f64::MAX)
}
/// Whether every one of `scales` is a [`valid_scale`], each checked whatever the others are.
fn valid_scales(scales: &[f64], input_scale: f64) -> bool {
    scales.iter().fold(true, |valid, scale| valid & valid_scale(*scale, input_scale))
}

/// Matrix-vector product with one scale per weight row and one activation scale.
/// Validates all dimensions and scales before writing output. No allocation or worker creation.
pub fn matvec(weights: &[i8], input: &[i8], scales: &[f64], input_scale: f64, out: &mut [f32]) -> crate::Result<()> {
    matvec_with(weights, input, scales, input_scale, out, IntegerIsa::detect())
}
/// [`matvec`] on a chosen instantiation.
pub fn matvec_with(
    weights: &[i8],
    input: &[i8],
    scales: &[f64],
    input_scale: f64,
    out: &mut [f32],
    isa: IntegerIsa,
) -> crate::Result<()> {
    if weights.len() > MAX_ELEMENTS
        || input.len() > MAX_ELEMENTS
        || out.len().checked_mul(input.len()) != Some(weights.len())
        || scales.len() != out.len()
        || !valid_scale(input_scale, 1.0)
        || !valid_scales(scales, input_scale)
    {
        return Err(error("invalid int8 matrix-vector dimensions or scales"));
    }
    assert!(isa.available());
    dispatch!(
        isa,
        matvec_native(weights, input, scales, input_scale, out),
        matvec_baseline(weights, input, scales, input_scale, out)
    );
    Ok(())
}

/// One scale per `rows` consecutive weight rows, the last group possibly shorter.
#[derive(Clone, Copy, Debug)]
pub struct Groups<'a> {
    pub rows: usize,
    pub scales: &'a [f64],
}

/// Packed int4 weights, `input.len().div_ceil(2)` bytes per row, low nibble first, times int8
/// activations: half the weight memory of int8, for one scale per group of rows.
pub fn matvec_i4(
    weights: &[u8],
    input: &[i8],
    groups: Groups<'_>,
    input_scale: f64,
    out: &mut [f32],
) -> crate::Result<()> {
    matvec_i4_with(weights, input, groups, input_scale, out, IntegerIsa::detect())
}
/// [`matvec_i4`] on a chosen instantiation.
pub fn matvec_i4_with(
    weights: &[u8],
    input: &[i8],
    groups: Groups<'_>,
    input_scale: f64,
    out: &mut [f32],
    isa: IntegerIsa,
) -> crate::Result<()> {
    let stride = input.len().div_ceil(2);
    let wanted_groups = if groups.rows == 0 { None } else { Some(out.len().div_ceil(groups.rows)) };
    if input.len() > MAX_ELEMENTS
        || out.len().checked_mul(stride) != Some(weights.len())
        || wanted_groups != Some(groups.scales.len())
        || !valid_scale(input_scale, 1.0)
        || !valid_scales(groups.scales, input_scale)
    {
        return Err(error("invalid int4 matrix-vector dimensions or scales"));
    }
    assert!(isa.available());
    // A group longer than the output is one whole group, however long it claims to be. Past here its
    // bytes are at most `weights.len()`, which the check above has shown is a real length, or one
    // stride when there are no rows at all, so they can't overflow or come to nothing.
    let groups = Groups { rows: groups.rows.min(out.len().max(1)), scales: groups.scales };
    dispatch!(
        isa,
        matvec_i4_native(weights, input, groups, input_scale, out),
        matvec_i4_baseline(weights, input, groups, input_scale, out)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Every instantiation this host has: a test that passes on one has said nothing about another.
    fn isas() -> Vec<IntegerIsa> {
        [IntegerIsa::Baseline, IntegerIsa::Native].into_iter().filter(|isa| isa.available()).collect()
    }
    fn oracle(left: &[i8], right: &[i8]) -> i128 {
        left.iter().zip(right).map(|(x, y)| i128::from(*x) * i128::from(*y)).sum()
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
    #[test]
    fn exact_accumulation_covers_blocks_and_signed_extremes() {
        for isa in isas() {
            // Past every vector width and either side of the partial's end.
            for len in
                [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4095, 4096, 4097, 65_535, 65_536, 65_537, 1_048_576]
            {
                let (lowest, highest) = (vec![-128i8; len], vec![127i8; len]);
                let count = i64::try_from(len).unwrap();
                assert_eq!(dot_with(&lowest, &lowest, isa), count * 16384, "{len} {isa:?}");
                assert_eq!(dot_with(&lowest, &highest, isa), count * -16256, "{len} {isa:?}");
                assert_eq!(dot_with(&highest, &highest, isa), count * 16129, "{len} {isa:?}");
                let alternating: Vec<i8> = (0..len).map(|i| if i % 2 == 0 { -128 } else { 127 }).collect();
                assert_eq!(i128::from(dot_with(&alternating, &lowest, isa)), oracle(&alternating, &lowest), "{len}");
            }
            let a: Vec<i8> = (-128..=127).cycle().take(8193).collect();
            let b: Vec<i8> = (-128..=127).rev().cycle().take(8193).collect();
            assert_eq!(i128::from(dot_with(&a, &b, isa)), oracle(&a, &b), "{isa:?}");
        }
    }
    /// More than one partial's worth of the largest product, so an overflowing partial shows.
    #[test]
    fn long_chains_of_the_largest_product_stay_exact() {
        for isa in isas() {
            let len = 3 * PARTIAL + 5;
            let lowest = vec![-128i8; len];
            assert_eq!(dot_with(&lowest, &lowest, isa), i64::try_from(len).unwrap() * 16384);
        }
    }
    #[test]
    fn deterministic_random_products_match_i128_oracle() {
        let mut next = generator(0x1234_5678_9abc_def1);
        let mut sample = move || i8::from_ne_bytes([next().to_ne_bytes()[3]]);
        for columns in [0, 1, 7, 16, 31, 128, 4097] {
            let input: Vec<i8> = (0..columns).map(|_| sample()).collect();
            let weights: Vec<i8> = (0..3 * columns).map(|_| sample()).collect();
            let scales = [0.125, 0.5, 2.0];
            for isa in isas() {
                let mut output = [f32::NAN; 3];
                matvec_with(&weights, &input, &scales, 0.25, &mut output, isa).unwrap();
                for row in 0..3 {
                    let exact: i128 = oracle(&weights[row * columns..(row + 1) * columns], &input);
                    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                    let expected = (exact as f64 * scales[row] * 0.25) as f32;
                    assert_eq!(output[row].to_bits(), expected.to_bits());
                }
            }
        }
    }
    /// Short rows scale eight totals at a time, which must round as one row's [`scaled`] does: scales
    /// with every bit of their fractions in use, an activation scale that is not a power of two, and
    /// products that round, for every short length and every count of rows up to two groups and more.
    #[test]
    fn short_rows_scale_each_total_as_one_row_does() {
        let mut next = generator(0x0dd5_ca1e_5eed_1234);
        let mut sample = move || next();
        for cols in 1..=20usize {
            for rows in 1..=19usize {
                let weights: Vec<i8> =
                    (0..rows * cols).map(|_| i8::from_ne_bytes([sample().to_ne_bytes()[2]])).collect();
                let nibbles: Vec<i8> = (0..rows * cols).map(|_| i8::try_from(sample() % 16).unwrap() - 8).collect();
                let input: Vec<i8> = (0..cols).map(|_| i8::from_ne_bytes([sample().to_ne_bytes()[5]])).collect();
                #[allow(clippy::cast_precision_loss)]
                let scales: Vec<f64> =
                    (0..rows).map(|_| (sample() >> 11) as f64 / 9_007_199_254_740_993.0 + 1e-3).collect();
                let input_scale = 0.013_7;
                let packed: Vec<u8> = nibbles.chunks(cols).flat_map(packed_i4).collect();
                for isa in isas() {
                    let mut out = vec![0.0f32; rows];
                    matvec_with(&weights, &input, &scales, input_scale, &mut out, isa).unwrap();
                    for (row, got) in out.iter().enumerate() {
                        let exact = i64::try_from(oracle(&weights[row * cols..][..cols], &input)).unwrap();
                        let want = scaled(exact, scales[row], input_scale);
                        assert_eq!(got.to_bits(), want.to_bits(), "int8 {rows}x{cols} row {row} {isa:?}");
                    }
                    let groups = Groups { rows: 2, scales: &scales[..rows.div_ceil(2)] };
                    matvec_i4_with(&packed, &input, groups, input_scale, &mut out, isa).unwrap();
                    for (row, got) in out.iter().enumerate() {
                        let exact = i64::try_from(oracle(&nibbles[row * cols..][..cols], &input)).unwrap();
                        let want = scaled(exact, scales[row / 2], input_scale);
                        assert_eq!(got.to_bits(), want.to_bits(), "int4 {rows}x{cols} row {row} {isa:?}");
                    }
                }
            }
        }
    }
    /// The scales multiply each other first. Ordinary values can't show it, because an f64 rounding
    /// difference almost never survives conversion to f32, but scales that only fit once they have
    /// met each other can. Rows shorter than sixteen and rows longer take different paths, on each set
    /// of instructions.
    #[test]
    fn the_scales_multiply_each_other_first() {
        for columns in [1usize, 17] {
            let mut row = vec![0i8; columns];
            row[0] = -128;
            for isa in isas() {
                let mut out = [f32::NAN];
                matvec_with(&row, &row, &[1e305], 1e-305, &mut out, isa).unwrap();
                assert!((out[0] - 16384.0).abs() < 0.01, "{columns} {isa:?}: one at a time overflows: {}", out[0]);
                matvec_with(&row, &row, &[1e-305], 1e-20, &mut out, isa).unwrap();
                assert_eq!(out[0], 0.0, "{columns} {isa:?}: the product underflows to zero at f32, as it should");
            }
        }
    }
    /// A scale of zero, one whose product with the activation scale overflows, and an activation scale of
    /// zero are each refused, among valid scales and wherever they stand, with nothing written.
    #[test]
    fn a_zero_scale_or_an_overflowing_product_is_refused_and_writes_nothing() {
        for bad in [0.0, -0.0, 1e300] {
            for at in [0usize, 3, 8] {
                let mut scales = [1.0f64; 9];
                scales[at] = bad;
                for isa in isas() {
                    let mut out = [7.0f32; 9];
                    assert!(matvec_with(&[1i8; 9], &[1], &scales, 1e10, &mut out, isa).is_err(), "{bad} at {at}");
                    let groups = Groups { rows: 1, scales: &scales };
                    assert!(
                        matvec_i4_with(&[1u8; 9], &[1], groups, 1e10, &mut out, isa).is_err(),
                        "int4 {bad} at {at}"
                    );
                    assert_eq!(out, [7.0; 9], "{bad} at {at}: nothing written");
                }
            }
        }
        for isa in isas() {
            let mut out = [7.0f32];
            assert!(matvec_with(&[1], &[1], &[1.0], 0.0, &mut out, isa).is_err());
            assert!(matvec_i4_with(&[1], &[1], Groups { rows: 1, scales: &[1.0] }, 0.0, &mut out, isa).is_err());
            assert_eq!(out, [7.0]);
        }
    }
    /// Worked by hand from the specification: the sums are whole, and the bits are what its one formula
    /// gives.
    #[test]
    fn each_element_has_the_bits_the_specification_gives() {
        // 2^24 + 1, 2^24 + 3 and their negations: each halfway between two f32s, and rounded to the
        // even one.
        let budget = crate::compute::Budget::new(1 << 20);
        let mut input = vec![-128i8; 2049];
        input[2048] = 1;
        let rows = [(-64i8, 1i8), (-64, 3), (64, -1), (64, -3)];
        let weights: Vec<i8> = rows.iter().flat_map(|(most, last)| [vec![*most; 2048], vec![*last]].concat()).collect();
        for isa in isas() {
            let mut out = [f32::NAN; 4];
            matvec_with(&weights, &input, &[1.0; 4], 1.0, &mut out, isa).unwrap();
            assert_eq!(out.map(f32::to_bits), [0x4b80_0000, 0x4b80_0002, 0xcb80_0000, 0xcb80_0002], "{isa:?}");
            let prepared = Matrix::int8_with(&weights, 2049, &[1.0; 4], &budget, isa).unwrap();
            out.fill(f32::NAN);
            prepared.matvec(&input, 1.0, &mut out).unwrap();
            assert_eq!(out.map(f32::to_bits), [0x4b80_0000, 0x4b80_0002, 0xcb80_0000, 0xcb80_0002], "prepared {isa:?}");
        }
        // A sum, two scales and the element.
        for (sum, scale, input_scale, want) in [
            // Nothing is +0, and less than nothing that rounds to it is -0: in f32, and in the scales.
            (0i8, 1.0f64, 1.0f64, 0x0000_0000u32),
            (-3, 1.0e-50, 1.0, 0x8000_0000),
            (-3, f64::from_bits(1), 0.5, 0x8000_0000),
            (3, f64::from_bits(1), 0.5, 0x0000_0000),
            // Half the least subnormal rounds to zero, and three halves of it to two.
            (1, f64::from_bits(0x3690_0000_0000_0000), 1.0, 0x0000_0000),
            (3, f64::from_bits(0x3690_0000_0000_0000), 1.0, 0x0000_0002),
            // Past the largest f32, and past the largest f64.
            (1, 1.0e39, 1.0, 0x7f80_0000),
            (-128, 1.0e308, 1.0, 0xff80_0000),
        ] {
            for isa in isas() {
                let mut out = [f32::NAN];
                matvec_with(&[sum], &[1], &[scale], input_scale, &mut out, isa).unwrap();
                assert_eq!(out[0].to_bits(), want, "int8 {sum} {scale:e} {input_scale:e} {isa:?}");
                let prepared = Matrix::int8_with(&[sum], 1, &[scale], &budget, isa).unwrap();
                prepared.matvec(&[1], input_scale, &mut out).unwrap();
                assert_eq!(out[0].to_bits(), want, "prepared int8 {sum} {scale:e} {input_scale:e} {isa:?}");
                if (-8..8).contains(&sum) {
                    let groups = Groups { rows: 1, scales: &[scale] };
                    let packed = packed_i4(&[sum]);
                    matvec_i4_with(&packed, &[1], groups, input_scale, &mut out, isa).unwrap();
                    assert_eq!(out[0].to_bits(), want, "int4 {sum} {scale:e} {input_scale:e} {isa:?}");
                    let prepared = Matrix::int4_with(&packed, 1, groups, &budget, isa).unwrap();
                    prepared.matvec(&[1], input_scale, &mut out).unwrap();
                    assert_eq!(out[0].to_bits(), want, "prepared int4 {sum} {scale:e} {input_scale:e} {isa:?}");
                }
            }
        }
    }

    /// Three times 2^24 + 1 and 2^24 + 3, which no f32 is. Rounding the sum first gives `0x4c40_0000`
    /// and `0x4c40_0003`.
    #[test]
    fn a_sum_past_what_f32_counts_is_scaled_whole() {
        let mut input = vec![-128i8; 2049];
        input[2048] = 1;
        let weights = [[vec![-64i8; 2048], vec![1]].concat(), [vec![-64i8; 2048], vec![3]].concat()].concat();
        for isa in isas() {
            let mut out = [f32::NAN; 2];
            matvec_with(&weights, &input, &[3.0; 2], 1.0, &mut out, isa).unwrap();
            assert_eq!(out.map(f32::to_bits), [0x4c40_0001, 0x4c40_0002], "{isa:?}");
            let budget = crate::compute::Budget::new(1 << 20);
            let prepared = Matrix::int8_with(&weights, 2049, &[3.0; 2], &budget, isa).unwrap();
            out.fill(f32::NAN);
            prepared.matvec(&input, 1.0, &mut out).unwrap();
            assert_eq!(out.map(f32::to_bits), [0x4c40_0001, 0x4c40_0002], "prepared {isa:?}");
        }
    }

    /// Results a f32 can't tell from the exact product, for scales that aren't powers of two.
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn results_stay_within_one_place_of_the_exact_dequantized_value() {
        let mut next = generator(0x0123_4567_89ab_cdef);
        for columns in [1usize, 15, 16, 17, 4097] {
            let weights: Vec<i8> = (0..columns).map(|_| i8::from_ne_bytes([next().to_ne_bytes()[1]])).collect();
            let input: Vec<i8> = (0..columns).map(|_| i8::from_ne_bytes([next().to_ne_bytes()[2]])).collect();
            let (numerator, denominator) = (next() % 9973 + 1, next() % 9967 + 1);
            let scale = numerator as f64 / denominator as f64;
            let exact = oracle(&weights, &input);
            let mut out = [f32::NAN];
            matvec(&weights, &input, &[scale], 1.0, &mut out).unwrap();
            // The exact accumulator, from i128 rather than the kernel's accumulation.
            let expected = exact as f64 * numerator as f64 / denominator as f64;
            let place = f64::from(f32::EPSILON) * expected.abs().max(f64::from(f32::MIN_POSITIVE));
            assert!((f64::from(out[0]) - expected).abs() <= place, "{columns}: {} vs {expected}", out[0]);
        }
    }
    #[test]
    fn scales_and_validation_are_explicit() {
        let mut out = [9.0; 2];
        matvec(&[1, 2, -3, 4], &[2, -1], &[0.5, 0.25], 0.5, &mut out).unwrap();
        assert_eq!(out.map(f32::to_bits), [0, (-1.25f32).to_bits()]);
        let before = out;
        assert!(matvec(&[1, 2, -3, 4], &[2, -1], &[0.5, f64::NAN], 0.5, &mut out).is_err());
        assert_eq!(out, before);
        assert!(matvec(&[1], &[1, 2], &[1.0; 2], 1.0, &mut out).is_err());
        matvec(&[], &[], &[1.0; 2], 1.0, &mut out).unwrap();
        assert_eq!(out.map(f32::to_bits), [0; 2]);
    }

    /// Weights in `-8..=7` packed as `dot_i4` reads them, with their int8 forms for an oracle.
    fn packed_i4(values: &[i8]) -> Vec<u8> {
        let mut packed = vec![0u8; values.len().div_ceil(2)];
        for (index, value) in values.iter().enumerate() {
            assert!((-8..=7).contains(value));
            let nibble = value.to_ne_bytes()[0] & 0x0f;
            packed[index / 2] |= if index % 2 == 0 { nibble } else { nibble << 4 };
        }
        packed
    }
    /// Rows that share a pass over the activations, and those left over, at every tail and at the
    /// values that come nearest to overflowing.
    #[test]
    fn rows_that_share_a_pass_match_the_i128_oracle() {
        let mut next = generator(0x5eed_0f5a_11ed_4a55);
        // Short rows, as a game's layers have, are a padded tail of their own: every length below a
        // block, and a block and a tail.
        let short = 1..=33;
        for cols in short.chain([63, 64, 65, 127, 128, 191, 255, 256, 257, 320, 1000]) {
            for rows in 1..=19usize {
                for extreme in [None, Some((-8i8, -128i8)), Some((7, -128)), Some((7, 127)), Some((-8, 127))] {
                    let mut value = |extreme: Option<i8>, low: i8, span: u64| {
                        extreme.unwrap_or_else(|| low.wrapping_add(i8::try_from(next() % span).unwrap_or(0)))
                    };
                    let narrow: Vec<i8> = (0..rows * cols).map(|_| value(extreme.map(|e| e.0), -8, 16)).collect();
                    let wide: Vec<i8> = (0..rows * cols)
                        .map(|_| value(extreme.map(|e| if e.0 < 0 { -128 } else { 127 }), -60, 120))
                        .collect();
                    let input: Vec<i8> = (0..cols).map(|_| value(extreme.map(|e| e.1), -64, 127)).collect();
                    // A scale a group of three rows shares, each a power of two, which loses nothing.
                    let scales: Vec<f64> = (0..rows).map(|row| f64::from(1u32 << (row % 5))).collect();
                    let grouped: Vec<f64> = (0..rows.div_ceil(3)).map(|group| f64::from(1u32 << (group % 5))).collect();
                    let packed: Vec<u8> = narrow.chunks(cols).flat_map(packed_i4).collect();
                    for isa in isas() {
                        let mut out = vec![0.0f32; rows];
                        matvec_with(&wide, &input, &scales, 1.0, &mut out, isa).unwrap();
                        for (row, got) in out.iter().enumerate() {
                            let exact = oracle(&wide[row * cols..][..cols], &input) as f64;
                            assert_eq!(*got, (exact * scales[row]) as f32, "int8 {rows}x{cols} {extreme:?} {row}");
                        }
                        let groups = Groups { rows: 3, scales: &grouped };
                        matvec_i4_with(&packed, &input, groups, 1.0, &mut out, isa).unwrap();
                        for (row, got) in out.iter().enumerate() {
                            let exact = oracle(&narrow[row * cols..][..cols], &input) as f64;
                            assert_eq!(*got, (exact * grouped[row / 3]) as f32, "int4 {rows}x{cols} {extreme:?} {row}");
                        }
                    }
                }
            }
        }
        // Past one partial sum, whose i32 lanes must be emptied on the way.
        let cols = 3 * PARTIAL + 70;
        let (wide, input) = (vec![-128i8; cols * 8], vec![-128i8; cols]);
        let packed: Vec<u8> = vec![0x77; cols / 2 * 4];
        for isa in isas() {
            let mut out = [0.0f32; 8];
            matvec_with(&wide, &input, &[1.0; 8], 1.0, &mut out, isa).unwrap();
            assert_eq!(out, [(cols as f64 * 16384.0) as f32; 8]);
            let mut out = [0.0f32; 4];
            matvec_i4_with(&packed, &input, Groups { rows: 4, scales: &[1.0] }, 1.0, &mut out, isa).unwrap();
            assert_eq!(out, [(cols as f64 * -896.0) as f32; 4]);
        }
    }

    #[test]
    fn packed_int4_weights_mean_what_their_int8_forms_mean() {
        let mut next = generator(0x0dd5_eed5_0000_0001);
        let extremes: [(i8, i8); 4] = [(-8, -128), (7, 127), (-8, 127), (7, -128)];
        for len in [0usize, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 4097, 2 * PARTIAL + 3] {
            for isa in isas() {
                for (weight, activation) in extremes {
                    let (weights, input) = (vec![weight; len], vec![activation; len]);
                    assert_eq!(i128::from(dot_i4_with(&packed_i4(&weights), &input, isa)), oracle(&weights, &input));
                }
                let weights: Vec<i8> =
                    (0..len).map(|_| i8::from_ne_bytes([next().to_ne_bytes()[1] & 0xf]) - 8).collect();
                let input: Vec<i8> = (0..len).map(|_| i8::from_ne_bytes([next().to_ne_bytes()[2]])).collect();
                assert_eq!(
                    i128::from(dot_i4_with(&packed_i4(&weights), &input, isa)),
                    oracle(&weights, &input),
                    "{len} {isa:?}"
                );
            }
        }
    }
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn grouped_scales_apply_to_their_own_rows_and_the_short_last_group() {
        let mut next = generator(0x5eed_0000_0000_0001);
        for (rows, group, columns) in [(1usize, 1usize, 1usize), (7, 3, 5), (8, 4, 33), (9, 2, 64), (3, 8, 17)] {
            let weights: Vec<i8> =
                (0..rows * columns).map(|_| i8::from_ne_bytes([next().to_ne_bytes()[1] & 0xf]) - 8).collect();
            let input: Vec<i8> = (0..columns).map(|_| i8::from_ne_bytes([next().to_ne_bytes()[2]])).collect();
            let packed: Vec<u8> = weights.chunks_exact(columns).flat_map(packed_i4).collect();
            let scales: Vec<f64> = (0..rows.div_ceil(group)).map(|g| 0.1 + g as f64 * 0.37).collect();
            for isa in isas() {
                let mut out = vec![f32::NAN; rows];
                let groups = Groups { rows: group, scales: &scales };
                matvec_i4_with(&packed, &input, groups, 0.3, &mut out, isa).unwrap();
                for (row, actual) in out.iter().enumerate() {
                    let exact = oracle(&weights[row * columns..(row + 1) * columns], &input);
                    let expected = (exact as f64 * (scales[row / group] * 0.3)) as f32;
                    assert_eq!(actual.to_bits(), expected.to_bits(), "{rows}x{columns}, row {row} {isa:?}");
                }
            }
        }
    }
    /// One scale for everything is a real request however large the group is said to be, and a size
    /// whose bytes overflow must not become a panic or a wrong group.
    #[test]
    fn a_group_longer_than_the_output_is_one_group() {
        let (weights, input) = ([0x21u8, 0x43, 0x65, 0x07], [1i8, 1, 1, 1]);
        for isa in isas() {
            for rows in [2, 3, 1 << 62, 1 << 63, usize::MAX] {
                let mut out = [f32::NAN; 2];
                let groups = Groups { rows, scales: &[0.5] };
                matvec_i4_with(&weights, &input, groups, 1.0, &mut out, isa).unwrap();
                assert_eq!(out, [5.0, 9.0], "{rows} {isa:?}");
            }
            // The size reported first: two bytes a row, wrapping to no bytes at all.
            let mut one = [f32::NAN];
            matvec_i4_with(&[0x11; 2], &input, Groups { rows: 1 << 63, scales: &[1.0] }, 1.0, &mut one, isa).unwrap();
            assert_eq!(one, [4.0]);
            // No rows need no scales, whatever size their groups would have been.
            for rows in [1, 1 << 63, usize::MAX] {
                let none = Groups { rows, scales: &[] };
                matvec_i4_with(&[], &input, none, 1.0, &mut [], isa).unwrap();
            }
            // A size can't excuse the wrong number of scales.
            let mut out = [f32::NAN; 2];
            let extra = Groups { rows: 1 << 63, scales: &[1.0, 1.0] };
            assert!(matvec_i4_with(&weights, &input, extra, 1.0, &mut out, isa).is_err());
            assert!(out.iter().all(|value| value.is_nan()));
        }
    }
    #[test]
    fn int4_validation_refuses_before_writing() {
        let mut out = [9.0f32; 2];
        let good = Groups { rows: 1, scales: &[1.0, 1.0] };
        assert!(matvec_i4(&[0; 2], &[1, 2], good, 1.0, &mut out).is_ok());
        out = [9.0; 2];
        assert!(matvec_i4(&[0; 3], &[1, 2], good, 1.0, &mut out).is_err(), "too many weights");
        assert!(matvec_i4(&[0; 1], &[1, 2], good, 1.0, &mut out).is_err(), "too few weights");
        assert!(matvec_i4(&[0; 2], &[1, 2], Groups { rows: 0, scales: &[] }, 1.0, &mut out).is_err(), "empty group");
        assert!(
            matvec_i4(&[0; 2], &[1, 2], Groups { rows: 1, scales: &[1.0] }, 1.0, &mut out).is_err(),
            "a scale short"
        );
        assert!(
            matvec_i4(&[0; 2], &[1, 2], Groups { rows: 1, scales: &[1.0, -1.0] }, 1.0, &mut out).is_err(),
            "negative scale"
        );
        assert!(matvec_i4(&[0; 2], &[1, 2], good, f64::NAN, &mut out).is_err(), "NaN activation scale");
        assert_eq!(out, [9.0; 2]);
    }
}
