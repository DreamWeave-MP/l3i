//! What each elementwise operation is, one element at a time: the definitions the kernels compile into
//! their loops and a plan folds constants with. Each uses only IEEE operations in an order the source
//! fixes, so every instantiation gives the same bits. `content/docs/compute-numerics.md` has the formulas.
//! The bits of a NaN are the exception here: these leave whichever the arithmetic gave, and the program
//! that runs them makes it the one NaN ([`crate::compute::kernels::settle`]).
//!
//! The exponential, the logarithm and what is made of them ([`exp`], [`log`], [`sigmoid`], [`tanh`],
//! [`silu`], [`gelu`]) are computed in f64, to within a few f64 ulps, and rounded to f32 once. The
//! result is within [`ULPS`] of an f32 ulp of the exact value: the nearest f32, unless the exact value
//! lies within a few parts in 2^29 of the midpoint of two, when it may be the other. The platform's
//! math library is not used, because its results differ from host to host. Each body is branchless, its
//! choices made by [`select_unpredictable`] between values already computed, so a loop of it vectorizes
//! at any width.
// `inline(always)` is how a body gets compiled under each instantiation's target features.
#![allow(clippy::inline_always, clippy::cast_possible_truncation)]
use crate::compute::graph::{Map, Pair};
use std::hint::select_unpredictable;

/// The most an approximated operation's result differs from the exact value, in f32 ulps of it.
pub const ULPS: f64 = 0.500_001;
pub(crate) const INV_LN2: f64 = std::f64::consts::LOG2_E;
/// `ln(2)` in two parts, the first with enough trailing zeros that a multiple of it is exact.
pub(crate) const LN2_HI: f64 = 6.931_471_803_691_238e-1;
pub(crate) const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
/// Adding 1.5 * 2^52 rounds to an integer, kept in the low mantissa bits.
pub(crate) const SHIFT: f64 = 6_755_399_441_055_744.0;
/// The high word of the square root of a half, with the low word zero: where [`log_wide`] halves a
/// fraction.
pub(crate) const HALF_ROOT: u64 = 0x3fe6_a09e_0000_0000;
/// The square root of two over pi, of [`gelu`].
pub(crate) const GELU_ROOT: f64 = 0.797_884_560_802_865_4;

/// `x`, or the nearer of `-limit` and `limit` where it is beyond them. NaN stays NaN.
#[inline(always)]
fn bounded(x: f64, limit: f64) -> f64 {
    if x > limit {
        limit
    } else if x < -limit {
        -limit
    } else {
        x
    }
}

/// `e^x` in two parts, `(tail, scale)` with `e^x = scale * (1 + tail)`, for `|x| <= 700`: `scale` is
/// `2^k` for the integer `k` nearest `x / ln(2)`, and `tail` is `e^r - 1` for what is left, an `r` of
/// at most `ln(2) / 2` in magnitude, by the degree-13 Taylor polynomial, whose truncation error there
/// is about 4e-18. The reduction and the polynomial are those of
/// [`crate::compute::reduction::exp_nonpositive`], which softmax keeps for itself so that its bits
/// do not depend on this.
#[inline(always)]
fn exp_parts(x: f64) -> (f64, f64) {
    let rounded = x * INV_LN2 + SHIFT;
    let k = rounded - SHIFT;
    let r = x - k * LN2_HI - k * LN2_LO;
    let r2 = r * r;
    let r4 = r2 * r2;
    let low = (1.0 / 2.0 + r * (1.0 / 6.0)) + r2 * (1.0 / 24.0 + r * (1.0 / 120.0));
    let middle = (1.0 / 720.0 + r * (1.0 / 5_040.0)) + r2 * (1.0 / 40_320.0 + r * (1.0 / 362_880.0));
    let high =
        (1.0 / 3_628_800.0 + r * (1.0 / 39_916_800.0)) + r2 * (1.0 / 479_001_600.0 + r * (1.0 / 6_227_020_800.0));
    let tail = r + r2 * (low + r4 * (middle + r4 * high));
    // Only the low twelve bits survive the shift, which hold `k + 1023` for every `x` in range.
    let scale = f64::from_bits(rounded.to_bits().wrapping_add(1023) << 52);
    (tail, scale)
}

/// `e^x`: `+0` below about -103.98, where the exact value is under half the least subnormal, and
/// `+inf` above about 88.72, where it is past the greatest f32.
#[inline(always)]
#[must_use]
pub fn exp(x: f32) -> f32 {
    exp_wide(x) as f32
}
/// [`exp`] before its one rounding to f32. The six of these are apart so that a test can hold every step
/// to the specification: an f32 hides nearly any change to the f64 steps before it.
#[inline(always)]
pub(crate) fn exp_wide(x: f32) -> f64 {
    // `e^-104` rounds to zero and `e^104` to infinity, as everything beyond them does.
    let (tail, scale) = exp_parts(bounded(f64::from(x), 104.0));
    scale * (1.0 + tail)
}

/// The natural logarithm of a positive, finite, normal `wide`, within a few f64 ulps of it. Of anything
/// else it gives a value that means nothing.
///
/// The value is `m * 2^e` with `m` between the square roots of a half and of two, so that
/// `ln(m) = 2 atanh(s)` for `s = (m - 1) / (m + 1)`, at most 0.1716 in magnitude, by the series in odd
/// powers of `s` through the 21st, whose truncation error is under 1e-18 of the result. A value near
/// one has `e = 0`, so nothing cancels.
#[inline(always)]
#[must_use]
pub fn log_wide(wide: f64) -> f64 {
    const ONE: u64 = 0x3ff0_0000_0000_0000;
    // Adding the distance from the root of a half to one carries into the exponent exactly when the
    // mantissa is the root of two or more, which is when `m` is to be halved and `e` raised.
    let bits = wide.to_bits().wrapping_add(ONE - HALF_ROOT);
    // The exponent as an f64, by way of 2^52 plus it, which AVX2 can do across all lanes at once.
    let exponent = f64::from_bits(0x4330_0000_0000_0000 | (bits >> 52)) - (4_503_599_627_370_496.0 + 1023.0);
    let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff).wrapping_add(HALF_ROOT));
    let s = (mantissa - 1.0) / (mantissa + 1.0);
    let z = s * s;
    let z2 = z * z;
    let z4 = z2 * z2;
    let low = (1.0 / 3.0 + z * (1.0 / 5.0)) + z2 * (1.0 / 7.0 + z * (1.0 / 9.0));
    let middle = (1.0 / 11.0 + z * (1.0 / 13.0)) + z2 * (1.0 / 15.0 + z * (1.0 / 17.0));
    let high = 1.0 / 19.0 + z * (1.0 / 21.0);
    let series = low + z4 * (middle + z4 * high);
    let of_mantissa = 2.0 * s + 2.0 * s * (z * series);
    exponent * LN2_HI + (of_mantissa + exponent * LN2_LO)
}

/// The natural logarithm: `-inf` at either zero, NaN below zero, `+inf` at `+inf`. Elsewhere it is
/// [`log_wide`] of the value, rounded once.
#[inline(always)]
#[must_use]
pub fn log(x: f32) -> f32 {
    // Exact, and normal even where `x` is subnormal.
    let finite = log_wide(f64::from(x));
    // What that made of a zero, a negative, an infinity or a NaN is not used.
    let above = select_unpredictable(x == f32::INFINITY, f32::INFINITY, finite as f32);
    let rest = select_unpredictable(x == 0.0, f32::NEG_INFINITY, f32::NAN);
    select_unpredictable(x > 0.0, above, rest)
}

/// `1 / (1 + e^-x)`: `+0` below about -103.98 and one above about 17.33.
#[inline(always)]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    sigmoid_wide(x) as f32
}
/// [`sigmoid`] before its one rounding to f32.
#[inline(always)]
pub(crate) fn sigmoid_wide(x: f32) -> f64 {
    let (tail, scale) = exp_parts(bounded(-f64::from(x), 104.0));
    1.0 / (1.0 + scale * (1.0 + tail))
}

/// The hyperbolic tangent, as `t / (t + 2)` for `t = e^2x - 1`: a zero gives itself, and beyond about
/// 9.01 either way the result is one or minus one.
#[inline(always)]
#[must_use]
pub fn tanh(x: f32) -> f32 {
    tanh_wide(x) as f32
}
/// [`tanh`] before its one rounding to f32.
#[inline(always)]
pub(crate) fn tanh_wide(x: f32) -> f64 {
    let wide = f64::from(x);
    // Past 20 the quotient is one to the last bit of an f64.
    let (tail, scale) = exp_parts(2.0 * bounded(wide, 20.0));
    // `e^2x - 1` without the cancellation of subtracting: where `scale` is one this is `tail` itself.
    let t = scale * tail + (scale - 1.0);
    let quotient = t / (t + 2.0);
    select_unpredictable(wide == 0.0, wide, quotient)
}

/// `x * sigmoid(x)`, as `x / (1 + e^-x)` rounded once: `-0` at `-0` and below about -108.7, where the
/// exact value is under half the least subnormal.
#[inline(always)]
#[must_use]
pub fn silu(x: f32) -> f32 {
    silu_wide(x) as f32
}
/// [`silu`] before its one rounding to f32.
#[inline(always)]
pub(crate) fn silu_wide(x: f32) -> f64 {
    let wide = f64::from(x);
    let (tail, scale) = exp_parts(bounded(-wide, 120.0));
    let quotient = wide / (1.0 + scale * (1.0 + tail));
    select_unpredictable(wide < -120.0, -0.0, quotient)
}

/// The tanh approximation of the Gaussian error linear unit,
/// `0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`, as `x / (1 + e^-2u)` for that tangent's
/// argument `u`, which is the same value without the cancellation of `1 + tanh` below zero. `-0` at
/// `-0` and below about -10.8.
#[inline(always)]
#[must_use]
pub fn gelu(x: f32) -> f32 {
    gelu_wide(x) as f32
}
/// [`gelu`] before its one rounding to f32.
#[inline(always)]
pub(crate) fn gelu_wide(x: f32) -> f64 {
    let wide = f64::from(x);
    let w = -2.0 * GELU_ROOT * (wide + 0.044_715 * (wide * wide * wide));
    let (tail, scale) = exp_parts(bounded(w, 120.0));
    let quotient = wide / (1.0 + scale * (1.0 + tail));
    select_unpredictable(w > 120.0, -0.0, quotient)
}

/// The lesser of two values: NaN if either is, and `-0` of the two zeros.
#[inline(always)]
#[must_use]
pub fn min(a: f32, b: f32) -> f32 {
    // Values neither less than the other are equal or the two zeros, and `|` keeps a sign either has.
    let equal = f32::from_bits(a.to_bits() | b.to_bits());
    let lesser = select_unpredictable(a < b, a, select_unpredictable(b < a, b, equal));
    select_unpredictable(a.is_nan() | b.is_nan(), f32::NAN, lesser)
}

/// The greater of two values: NaN if either is, and `+0` of the two zeros.
#[inline(always)]
#[must_use]
pub fn max(a: f32, b: f32) -> f32 {
    // As for `min`, and `&` keeps only a sign both have.
    let equal = f32::from_bits(a.to_bits() & b.to_bits());
    let greater = select_unpredictable(a > b, a, select_unpredictable(b > a, b, equal));
    select_unpredictable(a.is_nan() | b.is_nan(), f32::NAN, greater)
}

/// `min(max(value, least), most)`: `most` where the bounds cross, and NaN for a NaN value or bound.
#[inline(always)]
#[must_use]
pub fn clamp(value: f32, least: f32, most: f32) -> f32 {
    min(max(value, least), most)
}

/// `value` where `condition` is greater than zero, and `other` elsewhere: for a zero of either sign
/// and for NaN.
#[inline(always)]
#[must_use]
pub fn keep(value: f32, condition: f32, other: f32) -> f32 {
    select_unpredictable(condition > 0.0, value, other)
}

/// The magnitude: the sign bit cleared, a NaN's too.
#[inline(always)]
#[must_use]
pub fn abs(value: f32) -> f32 {
    f32::from_bits(value.to_bits() & 0x7fff_ffff)
}

/// One over the square root, each rounded: `+inf` at `+0`, `-inf` at `-0`, NaN below zero.
#[inline(always)]
#[must_use]
pub fn rsqrt(value: f32) -> f32 {
    1.0 / value.sqrt()
}

impl Pair {
    /// This operation of `a` and `b`, in that order.
    #[inline(always)]
    #[must_use]
    pub fn of(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Sub => a - b,
            Self::Div => a / b,
            Self::Min => min(a, b),
            Self::Max => max(a, b),
        }
    }
    /// The method's name, as scripts spell it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sub => "sub",
            Self::Div => "div",
            Self::Min => "min",
            Self::Max => "max",
        }
    }
}

impl Map {
    /// This operation of `value`.
    #[inline(always)]
    #[must_use]
    pub fn of(self, value: f32) -> f32 {
        match self {
            Self::Abs => abs(value),
            Self::Sqrt => value.sqrt(),
            Self::Rsqrt => rsqrt(value),
            Self::Exp => exp(value),
            Self::Log => log(value),
            Self::Sigmoid => sigmoid(value),
            Self::Tanh => tanh(value),
            Self::Silu => silu(value),
            Self::Gelu => gelu(value),
        }
    }
    /// The method's name, as scripts spell it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Abs => "abs",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sigmoid => "sigmoid",
            Self::Tanh => "tanh",
            Self::Silu => "silu",
            Self::Gelu => "gelu",
        }
    }
}
