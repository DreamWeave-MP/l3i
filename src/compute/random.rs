//! Random fills that are a function of a seed and a counter, and of nothing else.
//!
//! The generator is Philox4x32-10 (Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as easy
//! as 1, 2, 3", SC11): a block of four 32-bit words for each 128-bit counter under a 64-bit key, with
//! no state between blocks. A fill's seed is the key, and its counter numbers the blocks, so an
//! element depends only on the seed, on the block `counter + i / 4` and on its place in that block.
//! Fills of whole blocks laid end to end are one fill, whatever made them and in whatever order,
//! which is what lets initialisation and dropout be repeated exactly and be divided among threads.
//!
//! Everything here is integer arithmetic and f64 additions, multiplications, divisions and square
//! roots, each rounded once and none fused: a fill is the same bits on every machine.

use crate::Result;
use crate::compute::error;

const ROUNDS: usize = 10;
const MULTIPLIERS: [u32; 2] = [0xD251_1F53, 0xCD9E_8D57];
/// What the key grows by between rounds: the golden ratio's and the square root of three's bits.
const WEYL: [u32; 2] = [0x9E37_79B9, 0xBB67_AE85];

/// The third word of a fill's counter, which keeps a uniform and a normal fill of one seed and
/// counter from reading the same block.
const UNIFORM: u32 = 0;
const NORMAL: u32 = 1;

/// A 64-bit value as its low and high words.
#[allow(clippy::cast_possible_truncation)] // Each half is taken whole.
const fn halves(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

/// One block of Philox4x32-10: the words for `counter` under `key`, as Random123 gives them.
#[must_use]
pub fn philox(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (mut c, mut k) = (counter, key);
    for round in 0..ROUNDS {
        if round != 0 {
            k = [k[0].wrapping_add(WEYL[0]), k[1].wrapping_add(WEYL[1])];
        }
        let [low0, high0] = halves(u64::from(MULTIPLIERS[0]) * u64::from(c[0]));
        let [low1, high1] = halves(u64::from(MULTIPLIERS[1]) * u64::from(c[2]));
        c = [high1 ^ c[1] ^ k[0], low1, high0 ^ c[3] ^ k[1], low0];
    }
    c
}

/// The counter after a fill of `bytes` bytes that began at `counter`: one block for every four
/// elements, and one for what is left over.
pub fn after(counter: u64, bytes: usize) -> Result<u64> {
    if !bytes.is_multiple_of(4) {
        return Err(error("a random fill takes a buffer of whole f32 elements"));
    }
    counter
        .checked_add(bytes.div_ceil(16) as u64)
        .ok_or_else(|| error("a random fill's counter passes what 64 bits hold"))
}

/// Fills `out` with `of` each word of the blocks from `counter` on, in order, as little-endian f32.
fn fill(out: &mut [u8], seed: u64, counter: u64, stream: u32, of: impl Fn(u32) -> f32) -> Result<u64> {
    let next = after(counter, out.len())?;
    let key = halves(seed);
    for (block, bytes) in (counter..next).zip(out.chunks_mut(16)) {
        let [low, high] = halves(block);
        let words = philox([low, high, stream, 0], key);
        for (word, element) in words.iter().zip(bytes.as_chunks_mut::<4>().0) {
            *element = of(*word).to_le_bytes();
        }
    }
    Ok(next)
}

/// Fills `out`, little-endian f32, with values spread evenly from `least` up to `most`, and gives
/// the counter the next fill may begin at.
///
/// Each element is `least + (most - least) u` worked in f64 and rounded once, where `u` is the top
/// 24 bits of its word over 2^24: one of 2^24 values from 0 up to but not 1, so that with the bounds
/// 0 and 1 every element is exact. No element is below `least` or above `most`. Rounding can make one
/// `most` itself, where the bounds are far from zero for how far apart they are.
///
/// Refused, with nothing written: bytes that are not whole elements, a bound that is not finite,
/// bounds out of order, and a counter that the fill would carry past 64 bits.
pub fn uniform(out: &mut [u8], seed: u64, counter: u64, least: f32, most: f32) -> Result<u64> {
    if !(least.is_finite() && most.is_finite() && least <= most) {
        return Err(error("uniform takes a least and a most that are finite and in order"));
    }
    let (least, width) = (f64::from(least), f64::from(most) - f64::from(least));
    #[allow(clippy::cast_possible_truncation)] // Rounded to the nearest f32, which is the contract.
    let of = |word: u32| (least + width * (f64::from(word >> 8) * TO_UNIT)) as f32;
    fill(out, seed, counter, UNIFORM, of)
}

/// Fills `out`, little-endian f32, with values from the normal distribution of this `mean` and
/// standard `deviation`, and gives the counter the next fill may begin at.
///
/// Each element is `mean + deviation z` worked in f64 and rounded once, where `z` is the standard
/// normal's quantile at its word's place among the 2^32, `(word + 0.5) / 2^32`. So an element is a
/// rising function of its word, a word and its complement give `z` and `-z` exactly, and no `z` is
/// further out than the 6.338 the first and last words give. The quantile is Wichura's algorithm
/// AS 241 to sixteen digits, with a logarithm of this module's own: see [the module](self).
///
/// Refused, with nothing written: bytes that are not whole elements, a mean or a deviation that is
/// not finite, a deviation below zero, and a counter that the fill would carry past 64 bits.
pub fn normal(out: &mut [u8], seed: u64, counter: u64, mean: f32, deviation: f32) -> Result<u64> {
    if !(mean.is_finite() && deviation.is_finite() && deviation >= 0.0) {
        return Err(error("normal takes a mean that is finite and a deviation that is finite and zero or more"));
    }
    let (mean, deviation) = (f64::from(mean), f64::from(deviation));
    #[allow(clippy::cast_possible_truncation)] // Rounded to the nearest f32, which is the contract.
    let of = |word: u32| (mean + deviation * quantile(word)) as f32;
    fill(out, seed, counter, NORMAL, of)
}

/// 2^-24: what the top 24 bits of a word are multiplied by to lie from 0 up to 1.
const TO_UNIT: f64 = 1.0 / 16_777_216.0;
/// 2^-32: what a word and a half is multiplied by to lie strictly between 0 and 1.
const TO_PLACE: f64 = 1.0 / 4_294_967_296.0;

/// Wichura's coefficients, as published (Algorithm AS 241, Applied Statistics 37, 1988, routine
/// PPND16), each list from the constant term up. The first pair is for the middle of the
/// distribution, in `0.180625 - q^2`; the second for its tails, in `sqrt(-ln(p)) - 1.6`. The
/// published third pair, for a tail probability below e^-25, is never reached: the least here is
/// 2^-33.
#[allow(clippy::excessive_precision, clippy::unreadable_literal)] // The digits are the published ones.
mod wichura {
    pub(super) const MIDDLE: ([f64; 8], [f64; 8]) = (
        [
            3.3871328727963666080,
            1.3314166789178437745e2,
            1.9715909503065514427e3,
            1.3731693765509461125e4,
            4.5921953931549871457e4,
            6.7265770927008700853e4,
            3.3430575583588128105e4,
            2.5090809287301226727e3,
        ],
        [
            1.0,
            4.2313330701600911252e1,
            6.8718700749205790830e2,
            5.3941960214247511077e3,
            2.1213794301586595867e4,
            3.9307895800092710610e4,
            2.8729085735721942674e4,
            5.2264952788528545610e3,
        ],
    );
    pub(super) const TAIL: ([f64; 8], [f64; 8]) = (
        [
            1.42343711074968357734,
            4.63033784615654529590,
            5.76949722146069140550,
            3.64784832476320460504,
            1.27045825245236838258,
            2.41780725177450611770e-1,
            2.27238449892691845833e-2,
            7.74545014278341407640e-4,
        ],
        [
            1.0,
            2.05319162663775882187,
            1.67638483018380384940,
            6.89767334985100004550e-1,
            1.48103976427480074590e-1,
            1.51986665636164571966e-2,
            5.47593808499534494600e-4,
            1.05075007164441684324e-9,
        ],
    );
}

/// A polynomial at `x`, its coefficients from the constant term up: each step one multiplication
/// and one addition, each rounded.
fn polynomial(coefficients: &[f64; 8], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, coefficient| sum * x + coefficient)
}

/// The standard normal's quantile at `word`'s place among the 2^32 words.
fn quantile(word: u32) -> f64 {
    // The middle of the word's share, so that no word is a probability of zero or of one, and a word
    // and its complement are as far from a half as each other, exactly.
    let p = (f64::from(word) + 0.5) * TO_PLACE;
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180_625 - q * q;
        return q * polynomial(&wichura::MIDDLE.0, r) / polynomial(&wichura::MIDDLE.1, r);
    }
    let r = (-ln(if q < 0.0 { p } else { 1.0 - p })).sqrt() - 1.6;
    let z = polynomial(&wichura::TAIL.0, r) / polynomial(&wichura::TAIL.1, r);
    if q < 0.0 { -z } else { z }
}

/// One over each odd number from 1 to 19: the coefficients of `atanh(s) / s` in `s^2`.
const ODD: [f64; 10] =
    [1.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0, 1.0 / 11.0, 1.0 / 13.0, 1.0 / 15.0, 1.0 / 17.0, 1.0 / 19.0];

/// The natural logarithm of a positive, normal `x`, by a fixed sequence of operations each rounded
/// once, which the platform's own logarithm is not promised to be: the exponent times `ln 2`, and
/// for the rest, brought between the square roots of a half and of two, twice the inverse hyperbolic
/// tangent of `(m - 1) / (m + 1)` from ten terms of its series. What the series leaves out is
/// below three parts in 10^17 of it, an eleventh term changes nothing that the tests here can see,
/// and the whole is within two units in the last place.
fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    #[allow(clippy::cast_possible_truncation)] // Eleven bits.
    let mut exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let series = ODD.iter().rev().fold(0.0, |sum, coefficient| sum * s2 + coefficient);
    f64::from(exponent) * std::f64::consts::LN_2 + 2.0 * s * series
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::float_cmp)]
mod tests {
    use super::*;

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }
    fn uniforms(count: usize, seed: u64, counter: u64, least: f32, most: f32) -> Vec<f32> {
        let mut bytes = vec![0u8; count * 4];
        assert_eq!(uniform(&mut bytes, seed, counter, least, most).unwrap(), counter + count.div_ceil(4) as u64);
        floats(&bytes)
    }
    fn normals(count: usize, seed: u64, counter: u64, mean: f32, deviation: f32) -> Vec<f32> {
        let mut bytes = vec![0u8; count * 4];
        assert_eq!(normal(&mut bytes, seed, counter, mean, deviation).unwrap(), counter + count.div_ceil(4) as u64);
        floats(&bytes)
    }
    /// The words a fill reads, by the block function alone.
    fn words(count: usize, seed: u64, counter: u64, stream: u32) -> Vec<u32> {
        (0..count)
            .map(|i| {
                let block = counter + (i / 4) as u64;
                philox([block as u32, (block >> 32) as u32, stream, 0], [seed as u32, (seed >> 32) as u32])[i % 4]
            })
            .collect()
    }
    fn hash(values: &[f32]) -> u64 {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    }

    /// The share of the standard normal below `z`, for `z` at or below zero, by means that share
    /// nothing with the quantile: half the complementary error function of `-z / sqrt(2)`, from a
    /// series of positive terms near the middle and a continued fraction in the tail.
    fn below(z: f64) -> f64 {
        let x = -z / std::f64::consts::SQRT_2;
        let root_pi = std::f64::consts::PI.sqrt();
        if x < 2.5 {
            // erf(x) = 2 / sqrt(pi) e^(-x^2) (x + 2 x^3 / 3 + 4 x^5 / 15 + ...).
            let (mut term, mut sum, mut n) = (x, x, 0.0);
            while term > sum * 1.0e-18 {
                n += 1.0;
                term *= 2.0 * x * x / (2.0 * n + 1.0);
                sum += term;
            }
            return 0.5 * (1.0 - 2.0 / root_pi * (-x * x).exp() * sum);
        }
        // erfc(x) = e^(-x^2) / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...)))).
        let mut tail = x;
        for k in (1..=400).rev() {
            tail = x + f64::from(k) / 2.0 / tail;
        }
        0.5 * (-x * x).exp() / root_pi / tail
    }

    #[test]
    fn philox_gives_the_published_answers() {
        // Random123's known answers for philox4x32 at ten rounds (tests/kat_vectors): a counter and a
        // key of zeros, of ones, and of the digits of pi.
        assert_eq!(philox([0; 4], [0; 2]), [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);
        assert_eq!(philox([u32::MAX; 4], [u32::MAX; 2]), [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]);
        assert_eq!(
            philox([0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344], [0xa409_3822, 0x299f_31d0]),
            [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
        );
    }

    #[test]
    fn a_uniform_fill_is_each_words_top_bits_in_order() {
        for (count, seed, counter) in [
            (0, 0, 0),
            (1, 0, 0),
            (4, 0, 0),
            (5, 7, 3),
            (96, 0x1234_5678_9abc_def0, 0xffff_fffe),
            (23, u64::MAX, 1 << 40),
        ] {
            let got = uniforms(count, seed, counter, 0.0, 1.0);
            let want = words(count, seed, counter, UNIFORM);
            for (i, (value, word)) in got.iter().zip(&want).enumerate() {
                // Exact: 24 bits over 2^24 is an f32.
                assert_eq!(f64::from(*value), f64::from(word >> 8) / 16_777_216.0, "element {i} of {count}");
                assert!((0.0..1.0).contains(value));
            }
        }
        // The first block of seed 0 at counter 0 is the published block of zeros.
        assert_eq!(uniforms(4, 0, 0, 0.0, 1.0)[0].to_bits(), (0x0066_27e8 as f32 / 16_777_216.0).to_bits());
        // Between bounds: the same in f64, rounded once, and never outside them.
        for (least, most) in [(-1.0f32, 1.0f32), (2.5, 2.5), (-3.0e38, 3.0e38), (1.0e8, 1.0e8 + 8.0), (-0.0, 1.0e-40)] {
            let got = uniforms(64, 9, 2, least, most);
            let want = words(64, 9, 2, UNIFORM);
            for (value, word) in got.iter().zip(&want) {
                let unit = f64::from(word >> 8) / 16_777_216.0;
                let exact = f64::from(least) + (f64::from(most) - f64::from(least)) * unit;
                assert_eq!(value.to_bits(), (exact as f32).to_bits(), "{least} to {most}");
                assert!(*value >= least && *value <= most, "{least} to {most}");
            }
        }
        // The top 24 bits and no others: a word's low byte changes nothing, its ninth bit does.
        let unit = |word: u32| (0.0 + 1.0 * (f64::from(word >> 8) * TO_UNIT)) as f32;
        assert_eq!(unit(0xff), 0.0);
        assert_eq!(unit(0x100), 1.0 / 16_777_216.0);
        assert_eq!(unit(u32::MAX), 1.0 - 1.0 / 16_777_216.0);
    }

    #[test]
    fn fills_laid_end_to_end_are_one_fill() {
        for normal_fill in [false, true] {
            let make = |count: usize, counter: u64| {
                if normal_fill {
                    normals(count, 42, counter, 0.5, 2.0)
                } else {
                    uniforms(count, 42, counter, -1.0, 3.0)
                }
            };
            let whole = make(40, 1000);
            // Whole blocks, in any order: each begins where the one before it ended.
            let parts: Vec<f32> = [make(8, 1000), make(12, 1002), make(4, 1005), make(16, 1006)].concat();
            assert_eq!(
                whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                parts.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            // A fill that ends within a block leaves the rest of the block unread, and the next
            // counter is past it.
            let short = make(6, 1000);
            assert_eq!(
                short.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                whole[..6].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            // Another seed, and the high half of a seed, give other values.
            for other in [43u64, 42 + (1 << 32)] {
                let mut bytes = vec![0u8; 160];
                if normal_fill {
                    normal(&mut bytes, other, 1000, 0.5, 2.0).unwrap()
                } else {
                    uniform(&mut bytes, other, 1000, -1.0, 3.0).unwrap()
                };
                assert!(floats(&bytes).iter().zip(&whole).filter(|(a, b)| a.to_bits() == b.to_bits()).count() < 4);
            }
            // A counter past 32 bits reads its high half.
            assert!(make(40, 1 << 32).iter().zip(&make(40, 0)).filter(|(a, b)| a.to_bits() == b.to_bits()).count() < 4);
        }
        // A uniform and a normal fill of one seed and counter read different blocks.
        assert_ne!(words(4, 42, 1000, UNIFORM), words(4, 42, 1000, NORMAL));
        let (u, z) = (uniforms(4096, 42, 1000, 0.0, 1.0), normals(4096, 42, 1000, 0.0, 1.0));
        let together: f64 = u.iter().zip(&z).map(|(u, z)| (f64::from(*u) - 0.5) * f64::from(*z)).sum::<f64>() / 4096.0;
        // Were they one block's words, this would be near 0.28, the covariance of a uniform and its quantile.
        assert!(together.abs() < 0.03, "{together}");
    }

    #[test]
    fn the_logarithm_is_the_platforms_to_a_few_units_in_the_last_place() {
        let (mut worst, mut beside) = (0.0f64, 0.0f64);
        let error = |x: f64| ((ln(x) - x.ln()) / x.ln()).abs();
        let mut check = |x: f64| worst = worst.max(error(x));
        // Every probability a tail can have, by its exponent and across its fraction, and the ends.
        for exponent in -33..=-3 {
            for step in 0..=4096 {
                check((1.0 + f64::from(step) / 4096.0) * 2.0f64.powi(exponent));
            }
        }
        for x in [0.075, TO_PLACE * 0.5, std::f64::consts::SQRT_2 / 16.0, std::f64::consts::FRAC_1_SQRT_2 / 8.0] {
            check(x);
        }
        assert!(worst < 2.5 * f64::EPSILON, "{worst}");
        // From a half to two, where the exponent's part is nothing or little and the series is nearly
        // the whole answer: here a term too few shows. Not at one itself, where the answer is nothing.
        for step in (0..=60_000).filter(|step: &i32| (step - 20_000).abs() > 40) {
            beside = beside.max(error(0.5 + f64::from(step) / 40_000.0));
        }
        assert!(beside < 3.5 * f64::EPSILON, "{beside}");
        // Exact where it can be.
        assert_eq!(ln(1.0), 0.0);
        assert_eq!(ln(0.5), -std::f64::consts::LN_2);
    }

    #[test]
    fn the_quantile_is_the_normal_distributions() {
        // Words across the whole range, thick at both ends, at the seams between the middle and the
        // tails, and at random.
        let seam = (0.075 * 4_294_967_296.0) as u32;
        let mut tried: Vec<u32> = (0..4096).chain((0..4096).map(|i| i * 1_048_573)).collect();
        tried.extend((seam - 64)..(seam + 64));
        tried.extend(words(4096, 5, 0, NORMAL));
        tried.push(1 << 31);
        tried.push((1 << 31) - 1);
        for word in tried {
            let (z, mirrored) = (quantile(word), quantile(!word));
            // A word and its complement are a value and its negation, to the bit.
            assert_eq!(z.to_bits(), (-mirrored).to_bits(), "word {word:#x}");
            let (low, p) =
                (if word < 1 << 31 { z } else { mirrored }, (f64::from(word.min(!word)) + 0.5) / 4_294_967_296.0);
            assert!(low < 0.0);
            let area = below(low);
            assert!((area / p - 1.0).abs() < 1.0e-10, "word {word:#x}: {low} has {area} below it, not {p}");
        }
        // Rising with the word, through both seams, and as far out as the docs say and no further.
        let mut last = f64::NEG_INFINITY;
        for word in (0..=u32::MAX)
            .step_by(65_521)
            .chain([seam - 1, seam, seam + 1, !seam - 1, !seam, !seam + 1, u32::MAX])
            .collect::<std::collections::BTreeSet<_>>()
        {
            let z = quantile(word);
            assert!(z > last, "word {word:#x}");
            last = z;
        }
        assert!((quantile(0) + 6.338).abs() < 0.0005 && (quantile(u32::MAX) - 6.338).abs() < 0.0005, "{}", quantile(0));
        assert_eq!(quantile(1 << 31), -quantile((1 << 31) - 1));
        assert!(quantile(1 << 31) > 0.0 && quantile(1 << 31) < 1.0e-9);
    }

    #[test]
    fn a_normal_fill_is_each_words_quantile_scaled_and_rounded_once() {
        for (mean, deviation) in [(0.0f32, 1.0f32), (3.0, 0.25), (-1.0e6, 1.0e-3), (7.0, 0.0), (0.0, 3.0e37)] {
            let got = normals(67, 11, 5, mean, deviation);
            for (value, word) in got.iter().zip(words(67, 11, 5, NORMAL)) {
                let exact = f64::from(mean) + f64::from(deviation) * quantile(word);
                assert_eq!(value.to_bits(), (exact as f32).to_bits(), "{mean} and {deviation}");
                assert!(value.is_finite());
            }
        }
    }

    #[test]
    fn long_fills_have_their_distributions_moments() {
        const COUNT: usize = 1 << 20;
        let count = COUNT as f64;
        let moments = |values: &[f32]| {
            let mean = values.iter().map(|v| f64::from(*v)).sum::<f64>() / count;
            let about = |power: i32| values.iter().map(|v| (f64::from(*v) - mean).powi(power)).sum::<f64>() / count;
            let variance = about(2);
            (mean, variance, about(3) / variance.powf(1.5), about(4) / (variance * variance))
        };
        // Each bound is five standard errors of the moment for this many independent values.
        let (mean, variance, skew, kurtosis) = moments(&uniforms(COUNT, 2026, 0, 0.0, 1.0));
        assert!((mean - 0.5).abs() < 5.0 * (1.0 / 12.0 / count).sqrt(), "{mean}");
        assert!((variance - 1.0 / 12.0).abs() < 5.0 * (1.0 / 180.0 / count).sqrt(), "{variance}");
        assert!(skew.abs() < 5.0 * (6.0 / count).sqrt() && (kurtosis - 1.8).abs() < 0.02, "{skew} {kurtosis}");
        let mut shares = [0usize; 16];
        for value in uniforms(COUNT, 2026, 0, 0.0, 1.0) {
            shares[(value * 16.0) as usize] += 1;
        }
        let spread = 5.0 * (count * (1.0 / 16.0) * (15.0 / 16.0)).sqrt();
        assert!(shares.iter().all(|share| (*share as f64 - count / 16.0).abs() < spread), "{shares:?}");
        let (mean, variance, skew, kurtosis) = moments(&normals(COUNT, 2026, 0, 0.0, 1.0));
        assert!(mean.abs() < 5.0 / count.sqrt(), "{mean}");
        assert!((variance - 1.0).abs() < 5.0 * (2.0 / count).sqrt(), "{variance}");
        assert!(skew.abs() < 5.0 * (6.0 / count).sqrt(), "{skew}");
        assert!((kurtosis - 3.0).abs() < 5.0 * (24.0 / count).sqrt(), "{kurtosis}");
        // Neighbours are unrelated: the mean product of one value and the next.
        let values = normals(COUNT, 2026, 0, 0.0, 1.0);
        let lagged = values.windows(2).map(|pair| f64::from(pair[0]) * f64::from(pair[1])).sum::<f64>() / count;
        assert!(lagged.abs() < 5.0 / count.sqrt(), "{lagged}");
    }

    #[test]
    fn fills_are_the_same_bits_everywhere() {
        // The bits this test was written with, which is what makes them the same on every machine.
        // The quantile itself before it is rounded to an f32, which would hide a last bit: at both far
        // ends, across the seams between the middle and the tails, and through the middle.
        let seams = ((0.07 * 4_294_967_296.0) as u32..(0.08 * 4_294_967_296.0) as u32).step_by(167_773);
        let words = (0..64u32).chain(seams).chain((0..64).map(|i| (1 << 31) - i * 33_000_001));
        let exact = words.flat_map(|word| [quantile(word), quantile(!word)]).fold(0xcbf2_9ce4_8422_2325, |h, z| {
            z.to_le_bytes().iter().fold(h, |h, byte| (h ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3))
        });
        let got =
            (hash(&uniforms(4099, 0x00c0_ffee, 12, -2.0, 5.0)), hash(&normals(4099, 0x00c0_ffee, 12, 1.0, 3.0)), exact);
        assert_eq!(got, PINNED, "{got:#x?}");
    }
    const PINNED: (u64, u64, u64) = (0xe3fa_b089_c159_1977, 0x6550_5fe8_ff52_010e, 0xd37c_9db6_bb36_d3ed);

    /// Bits from an implementation of the specification's text that shares nothing with this one: a
    /// seed whose halves differ, and a counter that carries into its high word after one block.
    #[test]
    fn fills_have_the_bits_the_specification_gives() {
        let (seed, counter) = (0x0123_4567_89ab_cdef, 0xffff_ffff);
        let bits = |values: Vec<f32>| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(uniforms(7, seed, counter, -0.3, 1.7)),
            [0xbe79_9324, 0x3f62_1d9a, 0x3ef9_8caf, 0x3dbe_9dea, 0x3fb2_dac7, 0x3ecd_db63, 0x3f6d_c074]
        );
        assert_eq!(
            bits(normals(7, seed, counter, 0.1, 0.7)),
            [0x3f7a_f965, 0x3ed8_23fd, 0xbeca_4f7b, 0x3f7b_fc8a, 0xbf0c_f95a, 0x3da6_dbef, 0xbd16_8331]
        );
        // The first and last words, either side of the seam between the tail and the middle, and
        // either side of a half.
        for (word, z) in [
            (0x0000_0000, 0xc019_5a11_98fc_f3d4),
            (0x0000_0001, 0xc018_aa6c_7fe0_7fde),
            (0x1333_3332, 0xbff7_0852_2723_041a),
            (0x1333_3333, 0xbff7_0852_26b1_fc71),
            (0x4000_0000, 0xbfe5_956b_8720_30ba),
            (0x7fff_ffff, 0xbdf4_0d93_1ff6_2707),
            (0x8000_0000, 0x3df4_0d93_1ff6_2707),
            (0xffff_ffff, 0x4019_5a11_98fc_f3d4),
        ] {
            assert_eq!(quantile(word).to_bits(), z, "word {word:#x}");
        }
        // Where the exact value is beyond every f32, and nowhere a NaN.
        let beyond = normals(4099, 3, 0, 0.0, f32::MAX);
        assert!(beyond.contains(&f32::INFINITY) && beyond.contains(&f32::NEG_INFINITY));
        assert!(!beyond.iter().any(|value| value.is_nan()));
    }

    #[test]
    fn a_fill_is_refused_with_nothing_written() {
        let refusal = |result: Result<u64>| result.expect_err("refused").to_string();
        let mut bytes = [0xa5u8; 24];
        for length in [1, 2, 3, 5, 23] {
            assert!(refusal(uniform(&mut bytes[..length], 0, 0, 0.0, 1.0)).contains("whole f32 elements"));
            assert!(refusal(normal(&mut bytes[..length], 0, 0, 0.0, 1.0)).contains("whole f32 elements"));
        }
        for (least, most) in
            [(1.0, 0.0), (f32::NAN, 1.0), (0.0, f32::NAN), (f32::NEG_INFINITY, 0.0), (0.0, f32::INFINITY)]
        {
            assert!(refusal(uniform(&mut bytes, 0, 0, least, most)).contains("finite and in order"));
        }
        for (mean, deviation) in
            [(f32::NAN, 1.0), (f32::INFINITY, 1.0), (0.0, f32::NAN), (0.0, f32::INFINITY), (0.0, -1.0e-30)]
        {
            assert!(refusal(normal(&mut bytes, 0, 0, mean, deviation)).contains("zero or more"));
        }
        // Six elements are two blocks: the last counter that leaves room for them is two short of the end.
        assert!(refusal(uniform(&mut bytes, 0, u64::MAX - 1, 0.0, 1.0)).contains("64 bits"));
        assert!(refusal(normal(&mut bytes, 0, u64::MAX, 0.0, 1.0)).contains("64 bits"));
        assert!(bytes.iter().all(|byte| *byte == 0xa5));
        assert_eq!(uniform(&mut bytes, 0, u64::MAX - 2, 0.0, 1.0).unwrap(), u64::MAX);
        assert_eq!(after(u64::MAX, 0).unwrap(), u64::MAX);
        assert_eq!((after(7, 4).unwrap(), after(7, 16).unwrap(), after(7, 20).unwrap()), (8, 8, 9));
        // No elements is no blocks, and a fill of them is not an error.
        assert_eq!(normal(&mut [], 3, 9, 0.0, 1.0).unwrap(), 9);
    }
}
