//! What each elementwise operation is, one element at a time: the definitions the kernels compile into
//! their loops and a plan folds constants with. Each uses only IEEE operations in an order the source
//! fixes, so every instantiation gives the same bits. A NaN result is the one NaN `f32::NAN` names
//! where an operation chooses it, and whatever the arithmetic gives where it does not.
// `inline(always)` is how a body gets compiled under each instantiation's target features.
#![allow(clippy::inline_always)]
use crate::compute::graph::{Map, Pair};

/// The lesser of two values: NaN if either is, and `-0` of the two zeros.
#[inline(always)]
#[must_use]
pub fn min(a: f32, b: f32) -> f32 {
    // Values neither less than the other are equal or the two zeros, and `|` keeps a sign either has.
    let lesser = if a < b {
        a
    } else if b < a {
        b
    } else {
        f32::from_bits(a.to_bits() | b.to_bits())
    };
    if a.is_nan() || b.is_nan() { f32::NAN } else { lesser }
}

/// The greater of two values: NaN if either is, and `+0` of the two zeros.
#[inline(always)]
#[must_use]
pub fn max(a: f32, b: f32) -> f32 {
    // As for `min`, and `&` keeps only a sign both have.
    let greater = if a > b {
        a
    } else if b > a {
        b
    } else {
        f32::from_bits(a.to_bits() & b.to_bits())
    };
    if a.is_nan() || b.is_nan() { f32::NAN } else { greater }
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
    if condition > 0.0 { value } else { other }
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
        }
    }
    /// The method's name, as scripts spell it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Abs => "abs",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
        }
    }
}
