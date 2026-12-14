//! Products of few enough columns that whole rows of sums stay in registers from +0 to their last product:
//! nothing packed, no pass over the output first and no second look at it for NaN. A layer of a small
//! network is such a product, and the arithmetic is nearly all of what one of these runs.
//!
//! Every sum adds its products one at a time in increasing `k` from +0, so the bits are the textbook loop's.
use super::kernels::{Element, Isa, Product, ProductFn};
use super::lanes::{Lanes, One, x86};

/// Most columns: three vectors of sums to a row.
const COLUMNS: usize = 24;
/// Most products to a sum: past these the block kernels' own loops win back what they spend on starting.
const DEPTH: usize = 64;

/// `ROWS` rows of the product, each of `WIDE` vectors of `V` and then one of `T`, with `bias` added to each
/// unless it is null and then rectified if `rectified`. Says whether it wrote a NaN, as [`ProductFn`] does.
///
/// # Safety
///
/// The host has both types' instructions. `a` is valid for reading `ROWS` rows of `k` elements, `b` for `k`
/// rows of `WIDE * V::COUNT + T::COUNT`, and `out` for writing `ROWS` such rows, none of them in the others.
/// `bias` is null or valid for reading one such row, none of it in `out`.
#[inline(always)]
#[allow(clippy::many_single_char_names)] // The matmul names are the mathematics'.
unsafe fn block<V: Lanes, T: Lanes, const WIDE: usize, const ROWS: usize, const FUSED: bool>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    k: usize,
    (bias, rectified): (*const Element, bool),
) -> u32 {
    #[inline(always)]
    fn step<L: Lanes, const FUSED: bool>(sum: L, scale: L, factor: L) -> L {
        if FUSED { scale.mul_add(factor, sum) } else { sum.add(scale.mul(factor)) }
    }
    let n = WIDE * V::COUNT + T::COUNT;
    // SAFETY: the caller's: `row` and `p` are below the rows and products there are, and every vector is one
    // of those a row of `n` elements divides into.
    unsafe {
        let mut wide = [[V::splat(0.0); WIDE]; ROWS];
        let mut last = [T::splat(0.0); ROWS];
        for p in 0..k {
            let factors = b.add(p * n);
            for row in 0..ROWS {
                let scale = f32::from_le_bytes(*a.add(row * k + p));
                for (v, sum) in wide[row].iter_mut().enumerate() {
                    *sum = step::<V, FUSED>(*sum, V::splat(scale), V::load(factors.add(v * V::COUNT)));
                }
                last[row] = step::<T, FUSED>(last[row], T::splat(scale), T::load(factors.add(WIDE * V::COUNT)));
            }
        }
        // What a layer does next, as the steps after a product do it to a whole result: the same operations on
        // the same numbers, and any NaN among them settled once at the end.
        if !bias.is_null() {
            for row in 0..ROWS {
                for (v, sum) in wide[row].iter_mut().enumerate() {
                    *sum = sum.add(V::load(bias.add(v * V::COUNT)));
                }
                last[row] = last[row].add(T::load(bias.add(WIDE * V::COUNT)));
            }
        }
        if rectified {
            for row in 0..ROWS {
                wide[row] = wide[row].map(V::relu);
                last[row] = last[row].relu();
            }
        }
        let (mut wide_marks, mut last_marks) = (V::splat(0.0), T::splat(0.0));
        for row in 0..ROWS {
            let target = out.add(row * n);
            for (v, sum) in wide[row].into_iter().enumerate() {
                sum.store(target.add(v * V::COUNT));
                wide_marks = wide_marks.or(sum.unordered(sum));
            }
            last[row].store(target.add(WIDE * V::COUNT));
            last_marks = last_marks.or(last[row].unordered(last[row]));
        }
        if WIDE > 0 { wide_marks.any() | last_marks.any() } else { last_marks.any() }
    }
}
/// The whole product: `MOST` rows at a time, as many as keep every sum in a register, and what is left in
/// one or two blocks as even as they come. A row alone would wait on its own sums for as long as several
/// rows take together.
///
/// # Safety
///
/// [`ProductFn`]'s, for a product of `WIDE * V::COUNT + T::COUNT` columns, and the host has both types'
/// instructions.
#[inline(always)]
#[allow(clippy::many_single_char_names)] // As above.
unsafe fn rows<V: Lanes, T: Lanes, const WIDE: usize, const MOST: usize, const FUSED: bool>(
    mut out: *mut Element,
    mut a: *const Element,
    b: *const Element,
    bias: *const Element,
    product: &Product,
) -> u32 {
    let (m, k, n) = product.sizes();
    let then = (bias, product.rectified());
    let (mut left, mut found) = (m, 0);
    // SAFETY: the caller's: each block is of rows that are left.
    unsafe {
        while left > 0 {
            let rows = match left {
                left if left <= MOST => left,
                left if left < 2 * MOST => left.div_ceil(2),
                _ => MOST,
            };
            found |= match rows {
                1 => block::<V, T, WIDE, 1, FUSED>(out, a, b, k, then),
                2 => block::<V, T, WIDE, 2, FUSED>(out, a, b, k, then),
                3 => block::<V, T, WIDE, 3, FUSED>(out, a, b, k, then),
                4 if MOST >= 6 => block::<V, T, WIDE, 4, FUSED>(out, a, b, k, then),
                5 if MOST >= 6 => block::<V, T, WIDE, 5, FUSED>(out, a, b, k, then),
                6 if MOST >= 6 => block::<V, T, WIDE, 6, FUSED>(out, a, b, k, then),
                7 if MOST >= 8 => block::<V, T, WIDE, 7, FUSED>(out, a, b, k, then),
                8 if MOST >= 8 => block::<V, T, WIDE, 8, FUSED>(out, a, b, k, then),
                _ => unreachable!("no more than the most rows"),
            };
            (out, a, left) = (out.add(rows * n), a.add(rows * k), left - rows);
        }
    }
    found
}
/// # Safety
///
/// [`rows`]'s, on a host with AVX2.
#[target_feature(enable = "avx2")]
unsafe fn plain<T: Lanes, const WIDE: usize, const MOST: usize>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    bias: *const Element,
    product: &Product,
) -> u32 {
    // SAFETY: the caller's.
    unsafe { rows::<x86::Eight, T, WIDE, MOST, false>(out, a, b, bias, product) }
}
/// # Safety
///
/// [`rows`]'s, on a host with AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
unsafe fn fused<T: Lanes, const WIDE: usize, const MOST: usize>(
    out: *mut Element,
    a: *const Element,
    b: *const Element,
    bias: *const Element,
    product: &Product,
) -> u32 {
    // SAFETY: the caller's.
    unsafe { rows::<x86::EightFused, T, WIDE, MOST, true>(out, a, b, bias, product) }
}
/// Whether these loops are the soonest for a product alone, as measured against the block kernels over 2 to 64
/// rows, 2 to 256 products and 2 to 24 columns. Those spend more on starting, and least where every row is
/// whole vectors.
pub(super) fn soonest(m: usize, k: usize, n: usize, isa: Isa) -> bool {
    let whole = n.is_multiple_of(8);
    match isa {
        Isa::Baseline => false,
        Isa::Fma if whole => (m <= 5 && k <= 24) || (m <= 32 && k <= 3 && n <= 16),
        Isa::Fma => k <= 48 && (n <= 16 || m <= 16),
        // The kernel that holds a shallow product's factors instead of its sums.
        Isa::Avx2 if whole && k <= 3 => m <= if n == 8 { 32 } else { 5 },
        Isa::Avx2 => k <= if n > 16 && m > 6 { 24 } else { DEPTH },
    }
}
/// The loop for a product of more than one column, with `isa`, if it is one of these.
pub(super) fn narrow_loop(m: usize, k: usize, n: usize, isa: Isa) -> Option<ProductFn> {
    /// By the elements of a row past its whole vectors, one to eight of them.
    macro_rules! by_last {
        ($loop:ident, $wide:literal, $most:literal, $two:ident, $three:ident, $four:ident, $five:ident, $six:ident,
         $seven:ident, $eight:ident) => {
            match n - $wide * 8 {
                1 => $loop::<One, $wide, $most>,
                2 => $loop::<x86::$two, $wide, $most>,
                3 => $loop::<x86::$three, $wide, $most>,
                4 => $loop::<x86::$four, $wide, $most>,
                5 => $loop::<x86::$five, $wide, $most>,
                6 => $loop::<x86::$six, $wide, $most>,
                7 => $loop::<x86::$seven, $wide, $most>,
                _ => $loop::<x86::$eight, $wide, $most>,
            }
        };
    }
    if m == 0 || !(2..=COLUMNS).contains(&n) || !(1..=DEPTH).contains(&k) {
        return None;
    }
    Some(match (isa, (n - 1) / 8) {
        (Isa::Baseline, _) => return None,
        (Isa::Avx2, 0) => by_last!(plain, 0, 8, Two, Three, Four, Five, Six, Seven, Eight),
        (Isa::Avx2, 1) => by_last!(plain, 1, 6, Two, Three, Four, Five, Six, Seven, Eight),
        (Isa::Avx2, _) => by_last!(plain, 2, 3, Two, Three, Four, Five, Six, Seven, Eight),
        (Isa::Fma, 0) => {
            by_last!(fused, 0, 8, TwoFused, ThreeFused, FourFused, FiveFused, SixFused, SevenFused, EightFused)
        }
        (Isa::Fma, 1) => {
            by_last!(fused, 1, 6, TwoFused, ThreeFused, FourFused, FiveFused, SixFused, SevenFused, EightFused)
        }
        (Isa::Fma, _) => {
            by_last!(fused, 2, 3, TwoFused, ThreeFused, FourFused, FiveFused, SixFused, SevenFused, EightFused)
        }
    })
}
