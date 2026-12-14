//! The least a tiny operation can cost here: each `overhead` shape written by hand for that shape alone,
//! behind one call through a pointer. No lengths, no bounds, no choice of kernel, only the contract's
//! arithmetic in the contract's order, the store, and the test for a NaN the contract makes every
//! operation settle. What a program costs above its floor is what L3i adds.
use core::arch::x86_64::{
    __m128, __m128d, __m256, __m256d, _CMP_LE_OQ, _CMP_UNORD_Q, _mm_add_pd, _mm_add_ps, _mm_add_ss, _mm_andnot_ps,
    _mm_cmple_ps, _mm_cmpneq_ps, _mm_cmpunord_ps, _mm_cvtsd_f64, _mm_cvtss_f32, _mm_fmadd_ps, _mm_load_ss,
    _mm_loadu_ps, _mm_max_ps, _mm_movehdup_ps, _mm_movehl_ps, _mm_moveldup_ps, _mm_movelh_ps, _mm_movemask_ps,
    _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps, _mm_shuffle_ps, _mm_store_ss, _mm_storeu_ps, _mm_ucomineq_ss,
    _mm_unpackhi_pd, _mm256_add_ps, _mm256_andnot_ps, _mm256_castpd_ps, _mm256_castpd256_pd128, _mm256_castps_pd,
    _mm256_castps128_ps256, _mm256_castps256_ps128, _mm256_cmp_ps, _mm256_cvtpd_ps, _mm256_cvtps_pd,
    _mm256_extractf128_pd, _mm256_fmadd_ps, _mm256_insertf128_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_movemask_ps,
    _mm256_mul_pd, _mm256_mul_ps, _mm256_permute2f128_ps, _mm256_set1_pd, _mm256_set1_ps, _mm256_setzero_ps,
    _mm256_storeu_pd, _mm256_storeu_ps, _mm256_sub_pd, _mm256_unpackhi_pd, _mm256_unpackhi_ps, _mm256_unpacklo_pd,
    _mm256_unpacklo_ps,
};
use l3i::compute::reduction::exp_nonpositive;

/// Writes one result from up to three inputs, and says whether it holds a NaN.
pub type Floor = unsafe fn(*mut f32, *const f32, *const f32, *const f32) -> i32;

/// The floor for a row of `overhead`, on a host that has what it needs.
pub fn of(name: &str) -> Option<Floor> {
    if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")) {
        return None;
    }
    Some(match name {
        "add_1x4" => add_4,
        "chain_1x4" => chain_4,
        "add_1x12" => add_12,
        "sum_rows_1x4" => sum_4,
        "softmax_1x4" => softmax_4,
        "matmul_2x2x2" => square_2,
        "matmul_8x12x1" => column_8x12::<false>,
        "matmul_8x12x1_fast" => column_8x12::<true>,
        "matmul_1x12x8" => row_12x8::<false>,
        "matmul_1x12x8_fast" => row_12x8::<true>,
        "matmul_8x12x4" => heads_8x12x4::<false>,
        "matmul_8x12x4_fast" => heads_8x12x4::<true>,
        "dense_8x12x12" => dense_8x12x12::<false>,
        "dense_8x12x12_fast" => dense_8x12x12::<true>,
        _ => return None,
    })
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn step_4<const FUSED: bool>(sum: __m128, a: __m128, b: __m128) -> __m128 {
    if FUSED { _mm_fmadd_ps(a, b, sum) } else { _mm_add_ps(sum, _mm_mul_ps(a, b)) }
}
#[inline]
#[target_feature(enable = "avx2,fma")]
fn step_8<const FUSED: bool>(sum: __m256, a: __m256, b: __m256) -> __m256 {
    if FUSED { _mm256_fmadd_ps(a, b, sum) } else { _mm256_add_ps(sum, _mm256_mul_ps(a, b)) }
}
/// A NaN is not at most zero, so it is kept, and -0 gives +0, which `maxps` would not.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn relu_4(a: __m128) -> __m128 {
    _mm_andnot_ps(_mm_cmple_ps(a, _mm_setzero_ps()), a)
}
#[inline]
#[target_feature(enable = "avx2,fma")]
fn relu_8(a: __m256) -> __m256 {
    _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(a, _mm256_setzero_ps()), a)
}
#[inline]
#[target_feature(enable = "avx2,fma")]
fn nan_4(a: __m128, b: __m128) -> i32 {
    _mm_movemask_ps(_mm_cmpunord_ps(a, b))
}
#[inline]
#[target_feature(enable = "avx2,fma")]
fn nan_8(a: __m256, b: __m256) -> i32 {
    _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(a, b))
}

/// # Safety
///
/// AVX2 and FMA, and pointers valid for four elements.
#[target_feature(enable = "avx2,fma")]
unsafe fn add_4(out: *mut f32, x: *const f32, y: *const f32, _: *const f32) -> i32 {
    // SAFETY: the caller's.
    let sum = unsafe { _mm_add_ps(_mm_loadu_ps(x), _mm_loadu_ps(y)) };
    // SAFETY: the caller's.
    unsafe { _mm_storeu_ps(out, sum) };
    nan_4(sum, sum)
}
/// # Safety
///
/// As for [`add_4`].
#[target_feature(enable = "avx2,fma")]
unsafe fn chain_4(out: *mut f32, x: *const f32, y: *const f32, _: *const f32) -> i32 {
    // SAFETY: the caller's.
    let sum = unsafe { _mm_add_ps(_mm_loadu_ps(x), _mm_loadu_ps(y)) };
    let kept = relu_4(sum);
    // SAFETY: the caller's.
    unsafe { _mm_storeu_ps(out, kept) };
    nan_4(kept, kept)
}
/// # Safety
///
/// AVX2 and FMA, and pointers valid for twelve elements.
#[target_feature(enable = "avx2,fma")]
unsafe fn add_12(out: *mut f32, x: *const f32, y: *const f32, _: *const f32) -> i32 {
    // SAFETY: the caller's.
    unsafe {
        let low = _mm256_add_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(y));
        let high = _mm_add_ps(_mm_loadu_ps(x.add(8)), _mm_loadu_ps(y.add(8)));
        _mm256_storeu_ps(out, low);
        _mm_storeu_ps(out.add(8), high);
        nan_8(low, _mm256_castps128_ps256(high)) | nan_4(high, high)
    }
}
/// # Safety
///
/// AVX2 and FMA, `x` valid for four elements and `out` for one.
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_4(out: *mut f32, x: *const f32, _: *const f32, _: *const f32) -> i32 {
    let mut sum = _mm_setzero_ps();
    for column in 0..4 {
        // SAFETY: the caller's.
        sum = _mm_add_ss(sum, unsafe { _mm_load_ss(x.add(column)) });
    }
    // SAFETY: the caller's.
    unsafe { _mm_store_ss(out, sum) };
    _mm_ucomineq_ss(sum, sum)
}
/// A finite row's. The one test finds a NaN, an infinity and a quotient too near a rounding midpoint to be
/// taken from a reciprocal, all of which the contract has settled another way.
///
/// # Safety
///
/// As for [`add_4`].
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_4(out: *mut f32, x: *const f32, _: *const f32, _: *const f32) -> i32 {
    const APART: f64 = 4.440_892_098_500_626e-16; // 2^-51
    // SAFETY: the caller's.
    let values = unsafe { _mm_loadu_ps(x) };
    let pairs = _mm_max_ps(values, _mm_movehl_ps(values, values));
    let max = _mm_cvtss_f32(_mm_max_ps(pairs, _mm_shuffle_ps::<1>(pairs, pairs)));
    let mut terms = [0.0f64; 4];
    let below: __m256d = _mm256_sub_pd(_mm256_cvtps_pd(values), _mm256_set1_pd(f64::from(max)));
    // SAFETY: `terms` is four doubles.
    unsafe { _mm256_storeu_pd(terms.as_mut_ptr(), below) };
    for term in &mut terms {
        *term = exp_nonpositive(*term);
    }
    // SAFETY: as above.
    let terms = unsafe { _mm256_loadu_pd(terms.as_ptr()) };
    let (first, last): (__m128d, __m128d) = (_mm256_castpd256_pd128(terms), _mm256_extractf128_pd::<1>(terms));
    let two = _mm_add_pd(first, _mm_unpackhi_pd(first, first));
    let total = _mm_cvtsd_f64(_mm_add_pd(_mm_add_pd(two, last), _mm_unpackhi_pd(last, last)));
    let inverse = 1.0 / total;
    let under = _mm256_cvtpd_ps(_mm256_mul_pd(terms, _mm256_set1_pd(inverse * (1.0 - APART))));
    let over = _mm256_cvtpd_ps(_mm256_mul_pd(terms, _mm256_set1_pd(inverse * (1.0 + APART))));
    // SAFETY: the caller's.
    unsafe { _mm_storeu_ps(out, under) };
    _mm_movemask_ps(_mm_cmpneq_ps(under, over))
}
/// Both rows at once.
///
/// # Safety
///
/// As for [`add_4`].
#[target_feature(enable = "avx2,fma")]
unsafe fn square_2(out: *mut f32, a: *const f32, b: *const f32, _: *const f32) -> i32 {
    // SAFETY: the caller's.
    let (a, b) = unsafe { (_mm_loadu_ps(a), _mm_loadu_ps(b)) };
    let first = step_4::<false>(_mm_setzero_ps(), _mm_moveldup_ps(a), _mm_movelh_ps(b, b));
    let sums = step_4::<false>(first, _mm_movehdup_ps(a), _mm_movehl_ps(b, b));
    // SAFETY: the caller's.
    unsafe { _mm_storeu_ps(out, sums) };
    nan_4(sums, sums)
}
/// # Safety
///
/// AVX2 and FMA, `a` valid for 12 elements, `b` for 96 and `out` for 8.
#[target_feature(enable = "avx2,fma")]
unsafe fn row_12x8<const FUSED: bool>(out: *mut f32, a: *const f32, b: *const f32, _: *const f32) -> i32 {
    let mut sums = _mm256_setzero_ps();
    for k in 0..12 {
        // SAFETY: the caller's.
        sums = unsafe { step_8::<FUSED>(sums, _mm256_set1_ps(*a.add(k)), _mm256_loadu_ps(b.add(k * 8))) };
    }
    // SAFETY: the caller's.
    unsafe { _mm256_storeu_ps(out, sums) };
    nan_8(sums, sums)
}
/// Eight sums at once, four products from each row at a time, turned so each vector holds one `k`.
///
/// # Safety
///
/// AVX2 and FMA, `a` valid for 96 elements, `b` for 12 and `out` for 8.
#[target_feature(enable = "avx2,fma")]
unsafe fn column_8x12<const FUSED: bool>(out: *mut f32, a: *const f32, b: *const f32, _: *const f32) -> i32 {
    let mut sums = _mm256_setzero_ps();
    for block in 0..3 {
        // SAFETY: the caller's: rows `row` and `row + 4`, four elements from `block * 4`.
        let pair = |row: usize| unsafe {
            let (low, high) = (a.add(row * 12 + block * 4), a.add((row + 4) * 12 + block * 4));
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_loadu_ps(low)), _mm_loadu_ps(high))
        };
        let (r0, r1, r2, r3) = (pair(0), pair(1), pair(2), pair(3));
        let (t0, t1) = (_mm256_unpacklo_ps(r0, r1), _mm256_unpackhi_ps(r0, r1));
        let (t2, t3) = (_mm256_unpacklo_ps(r2, r3), _mm256_unpackhi_ps(r2, r3));
        let [t0, t1, t2, t3] = [t0, t1, t2, t3].map(|half| _mm256_castps_pd(half));
        let turned = [
            _mm256_unpacklo_pd(t0, t2),
            _mm256_unpackhi_pd(t0, t2),
            _mm256_unpacklo_pd(t1, t3),
            _mm256_unpackhi_pd(t1, t3),
        ];
        for (lane, column) in turned.into_iter().enumerate() {
            // SAFETY: the caller's.
            let weight = unsafe { _mm256_set1_ps(*b.add(block * 4 + lane)) };
            sums = step_8::<FUSED>(sums, _mm256_castpd_ps(column), weight);
        }
    }
    // SAFETY: the caller's.
    unsafe { _mm256_storeu_ps(out, sums) };
    nan_8(sums, sums)
}
/// Two rows to a vector, all eight at once.
///
/// # Safety
///
/// AVX2 and FMA, `a` valid for 96 elements, `b` for 48 and `out` for 32.
#[target_feature(enable = "avx2,fma")]
unsafe fn heads_8x12x4<const FUSED: bool>(out: *mut f32, a: *const f32, b: *const f32, _: *const f32) -> i32 {
    let mut sums = [_mm_setzero_ps(); 8];
    for k in 0..12 {
        // SAFETY: the caller's.
        let factors = unsafe { _mm_loadu_ps(b.add(k * 4)) };
        for (row, sum) in sums.iter_mut().enumerate() {
            // SAFETY: the caller's.
            *sum = step_4::<FUSED>(*sum, unsafe { _mm_set1_ps(*a.add(row * 12 + k)) }, factors);
        }
    }
    let mut found = 0;
    for (pair, rows) in sums.as_chunks::<2>().0.iter().enumerate() {
        // SAFETY: the caller's.
        unsafe {
            _mm_storeu_ps(out.add(pair * 8), rows[0]);
            _mm_storeu_ps(out.add(pair * 8 + 4), rows[1]);
        }
        found |= nan_4(rows[0], rows[1]);
    }
    found
}
/// Four rows at a time, with the bias and the rectifier before the sums leave their registers.
///
/// # Safety
///
/// AVX2 and FMA, `a` valid for 96 elements, `b` for 144, `bias` for 12 and `out` for 96.
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_8x12x12<const FUSED: bool>(out: *mut f32, a: *const f32, b: *const f32, bias: *const f32) -> i32 {
    let mut found = 0;
    for group in 0..2 {
        let (mut wide, mut narrow) = ([_mm256_setzero_ps(); 4], [_mm_setzero_ps(); 4]);
        for k in 0..12 {
            // SAFETY: the caller's.
            let (first, rest) = unsafe { (_mm256_loadu_ps(b.add(k * 12)), _mm_loadu_ps(b.add(k * 12 + 8))) };
            for row in 0..4 {
                // SAFETY: the caller's.
                let scale = unsafe { _mm256_set1_ps(*a.add((group * 4 + row) * 12 + k)) };
                wide[row] = step_8::<FUSED>(wide[row], scale, first);
                narrow[row] = step_4::<FUSED>(narrow[row], _mm256_castps256_ps128(scale), rest);
            }
        }
        for row in 0..4 {
            // SAFETY: the caller's.
            unsafe {
                let target = out.add((group * 4 + row) * 12);
                let first = relu_8(_mm256_add_ps(wide[row], _mm256_loadu_ps(bias)));
                let rest = relu_4(_mm_add_ps(narrow[row], _mm_loadu_ps(bias.add(8))));
                _mm256_storeu_ps(target, first);
                _mm_storeu_ps(target.add(8), rest);
                found |= nan_8(first, _mm256_permute2f128_ps::<0>(_mm256_castps128_ps256(rest), first));
            }
        }
    }
    found
}
