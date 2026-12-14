//! Spectra of real signals: a forward FFT of rows of samples, and the magnitudes of its bins.
//!
//! The transform is unnormalized, with `e^(-2πi·k·t/n)`: an impulse is 1 in every bin, a constant `c`
//! is `n·c` at bin 0, and a cosine on bin `k` is `n/2` there, as `@jess/tensor`'s spectrum is. A row
//! of `n` samples, `n` a power of two from 2 to 2^20, gives `n/2 + 1` bins, Nyquist one of its own.
//!
//! Everything is worked in f64 and each output rounded once to f32. The twiddles are this module's own
//! sine and cosine, fixed polynomials on an eighth of the circle reached by exact symmetries, so the
//! only operations anywhere are IEEE additions, multiplications and square roots, none fused: a row
//! gives the same bits on every machine.
use crate::Result;
use crate::compute::error;
use crate::compute::kernels::{ARITHMETIC_NAN, settle_floats};

/// The longest row: a power of two, so that a call's scratch of `24·n` bytes stays at 24 MiB.
pub const MAX_SAMPLES: usize = 1 << 20;

/// `sin θ` and `cos θ` for `θ` from 0 to π/4: Taylor polynomials to the term past which nothing is
/// left at that end, 1e-19 and below.
fn sin_cos_eighth(theta: f64) -> (f64, f64) {
    let t2 = theta * theta;
    // sin θ / θ = 1 - θ²/3! + θ⁴/5! - ... - θ^18/19!; cos θ = 1 - θ²/2! + ... + θ^20/20!.
    let mut sine = 0.0;
    let mut cosine = 0.0;
    let (mut s_term, mut c_term) = (1.0f64, 1.0f64);
    let mut s_coefficients = [0.0f64; 10];
    let mut c_coefficients = [0.0f64; 11];
    for (k, slot) in s_coefficients.iter_mut().enumerate() {
        *slot = s_term;
        let next = f64::from(u32::try_from(2 * k + 2).expect("small") * u32::try_from(2 * k + 3).expect("small"));
        s_term = -s_term / next;
    }
    for (k, slot) in c_coefficients.iter_mut().enumerate() {
        *slot = c_term;
        let next = f64::from(u32::try_from(2 * k + 1).expect("small") * u32::try_from(2 * k + 2).expect("small"));
        c_term = -c_term / next;
    }
    for coefficient in s_coefficients.iter().rev() {
        sine = sine * t2 + coefficient;
    }
    for coefficient in c_coefficients.iter().rev() {
        cosine = cosine * t2 + coefficient;
    }
    (theta * sine, cosine)
}

/// `cos(2πk/n)` and `sin(2πk/n)` for `k` from 0 up to `n/2`, `n` a power of two of at least 2. The
/// angle is brought to an eighth of the circle with whole numbers, so the symmetries are exact.
fn turn(k: usize, n: usize) -> (f64, f64) {
    #[allow(clippy::cast_precision_loss)] // Both are at most 2^20.
    let angle = |numerator: usize| std::f64::consts::TAU * (numerator as f64 / n as f64);
    if k == 0 {
        return (1.0, 0.0);
    }
    if 2 * k == n {
        return (-1.0, 0.0);
    }
    // Past a quarter: cos(a) = -sin(a - τ/4), sin(a) = cos(a - τ/4).
    if 4 * k > n {
        let (cosine, sine) = turn(k - n / 4, n);
        return (-sine, cosine);
    }
    if 4 * k == n {
        return (0.0, 1.0);
    }
    // An eighth is on the diagonal: both are the square root of a half, rounded once.
    if 8 * k == n {
        return (std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2);
    }
    // Past an eighth: cos(a) = sin(τ/4 - a), sin(a) = cos(τ/4 - a).
    if 8 * k > n {
        let (sine, cosine) = sin_cos_eighth(angle(n / 4 - k));
        return (sine, cosine);
    }
    let (sine, cosine) = sin_cos_eighth(angle(k));
    (cosine, sine)
}

fn checked_length(n: usize) -> Result<()> {
    if !(2..=MAX_SAMPLES).contains(&n) || !n.is_power_of_two() {
        return Err(error("a spectrum is of a power of two of samples from 2 to 2^20"));
    }
    Ok(())
}

/// The bins a row of `n` samples gives.
#[must_use]
pub const fn bins(n: usize) -> usize {
    n / 2 + 1
}

/// The forward transform of each row of `n` samples in `samples`, as `bins(n)` complex bins a row,
/// real and imaginary parts interleaved, into `out`. Nothing is written unless every size agrees.
pub fn rfft(samples: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
    checked_length(n)?;
    if !samples.len().is_multiple_of(n) {
        return Err(error("a spectrum's samples are whole rows of its length"));
    }
    let rows = samples.len() / n;
    if Some(out.len()) != rows.checked_mul(2 * bins(n)) {
        return Err(error("a spectrum's output is two f32 for each bin of each row"));
    }
    if rows == 0 {
        return Ok(());
    }
    // A row's complex values, and then each twiddle's cosine and sine, worked once for every row.
    let mut scratch: Vec<f64> = Vec::new();
    if !crate::compute::may_allocate(3 * n * 8) || scratch.try_reserve_exact(3 * n).is_err() {
        return Err(error("spectrum allocation failed"));
    }
    scratch.resize(3 * n, 0.0);
    let (work, twiddles) = scratch.split_at_mut(2 * n);
    for (k, pair) in twiddles.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (cosine, sine) = turn(k, n);
        *pair = [cosine, sine];
    }
    let bits = n.trailing_zeros();
    for (row, bins_out) in samples.chunks_exact(n).zip(out.chunks_exact_mut(2 * bins(n))) {
        // Each sample to its bit-reversed place, as a complex number with no imaginary part.
        for (t, sample) in row.iter().enumerate() {
            let at = t.reverse_bits() >> (usize::BITS - bits);
            work[2 * at] = f64::from(*sample);
            work[2 * at + 1] = 0.0;
        }
        // Butterflies, the shortest first: each pair is a and b·w, then a + b·w and a - b·w.
        let mut half = 1;
        while half < n {
            let stride = n / (2 * half);
            for start in (0..n).step_by(2 * half) {
                for j in 0..half {
                    let [cosine, sine] = twiddles.as_chunks::<2>().0[j * stride];
                    // e^(-iθ) = cos θ - i·sin θ.
                    let (wr, wi) = (cosine, -sine);
                    let (a, b) = (start + j, start + j + half);
                    let (br, bi) = (work[2 * b], work[2 * b + 1]);
                    let (tr, ti) = (br * wr - bi * wi, br * wi + bi * wr);
                    let (ar, ai) = (work[2 * a], work[2 * a + 1]);
                    work[2 * a] = ar + tr;
                    work[2 * a + 1] = ai + ti;
                    work[2 * b] = ar - tr;
                    work[2 * b + 1] = ai - ti;
                }
            }
            half *= 2;
        }
        if poisoned(work[0]) {
            bins_out.fill(ARITHMETIC_NAN);
            continue;
        }
        #[allow(clippy::cast_possible_truncation)] // One rounding to f32 is the contract.
        for (bin, pair) in bins_out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            *pair = [work[2 * bin] as f32, work[2 * bin + 1] as f32];
        }
    }
    Ok(())
}

/// Whether the row whose bin 0 has this real part held a NaN or an infinity, which leaves no bin of it
/// known. That part is the sum of the samples, and a sum in f64 of 2^20 finite f32s is finite, while
/// no sum that takes in a NaN or an infinity is.
fn poisoned(sum: f64) -> bool {
    !sum.is_finite()
}

/// The magnitude of each complex bin of `spectrum`, real and imaginary parts interleaved, into `out`:
/// `sqrt(re² + im²)` worked in f64, which neither overflows nor underflows for any f32, rounded once.
pub fn magnitudes(spectrum: &[f32], out: &mut [f32]) -> Result<()> {
    let (pairs, odd) = spectrum.as_chunks::<2>();
    if !odd.is_empty() || pairs.len() != out.len() {
        return Err(error("magnitudes take two f32 for each one they give"));
    }
    #[allow(clippy::cast_possible_truncation)] // One rounding to f32 is the contract.
    for ([re, im], magnitude) in pairs.iter().zip(out.iter_mut()) {
        let (re, im) = (f64::from(*re), f64::from(*im));
        *magnitude = (re * re + im * im).sqrt() as f32;
    }
    settle_floats(out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transform worked the slow way, in f64 with the platform's own sine and cosine.
    fn oracle(row: &[f32]) -> Vec<(f64, f64)> {
        let n = row.len();
        (0..bins(n))
            .map(|k| {
                row.iter().enumerate().fold((0.0, 0.0), |(re, im), (t, x)| {
                    #[allow(clippy::cast_precision_loss)]
                    let angle = -std::f64::consts::TAU * ((k * t) % n) as f64 / n as f64;
                    (re + f64::from(*x) * angle.cos(), im + f64::from(*x) * angle.sin())
                })
            })
            .collect()
    }
    fn transform(row: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; 2 * bins(row.len())];
        rfft(row, row.len(), &mut out).unwrap();
        out
    }
    fn generator(seed: u64) -> impl FnMut() -> f32 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            {
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            }
        }
    }

    #[test]
    fn the_twiddles_are_the_circle_to_a_unit_in_the_last_place() {
        for n in [2usize, 4, 8, 16, 64, 1024, 1 << 20] {
            for k in (0..=n / 2).step_by((n / 2048).max(1)) {
                let (cosine, sine) = turn(k, n);
                #[allow(clippy::cast_precision_loss)]
                let angle = std::f64::consts::TAU * k as f64 / n as f64;
                assert!((cosine - angle.cos()).abs() <= 2.0 * f64::EPSILON, "cos {k}/{n}: {cosine}");
                assert!((sine - angle.sin()).abs() <= 2.0 * f64::EPSILON, "sin {k}/{n}: {sine}");
            }
        }
        // The exact ones are exact.
        assert_eq!(turn(0, 8), (1.0, 0.0));
        assert_eq!(turn(2, 8), (0.0, 1.0));
        assert_eq!(turn(4, 8), (-1.0, 0.0));
        let (c, s) = turn(1, 8);
        assert_eq!(c, s, "an eighth is on the diagonal");
    }

    #[test]
    fn a_transform_is_the_slow_one_within_its_rounding() {
        let mut next = generator(17);
        for n in [2usize, 4, 8, 16, 32, 64, 128, 512, 2048] {
            let row: Vec<f32> = (0..n).map(|_| next()).collect();
            let got = transform(&row);
            let want = oracle(&row);
            let scale: f64 = row.iter().map(|x| f64::from(x.abs())).sum();
            #[allow(clippy::cast_precision_loss)]
            let bound = scale * (f64::from(n.trailing_zeros()) + 2.0) * f64::EPSILON * 4.0;
            for (bin, ((re, im), [gr, gi])) in want.iter().zip(got.as_chunks::<2>().0).enumerate() {
                // The f64 sum to within its bound, then one rounding to f32.
                for (w, g) in [(re, gr), (im, gi)] {
                    let allowed = bound + w.abs() * f64::from(f32::EPSILON) / 2.0 + f64::from(f32::MIN_POSITIVE);
                    assert!((f64::from(*g) - w).abs() <= allowed, "n {n} bin {bin}: {g} for {w}");
                }
            }
        }
    }

    #[test]
    fn an_impulse_a_constant_a_cosine_and_alternating_signs_come_out_exactly() {
        for n in [2usize, 8, 64, 1024] {
            let mut impulse = vec![0.0f32; n];
            impulse[0] = 1.0;
            assert!(transform(&impulse).as_chunks::<2>().0.iter().all(|pair| *pair == [1.0, 0.0]), "impulse {n}");
            let constant = vec![0.75f32; n];
            let got = transform(&constant);
            #[allow(clippy::cast_precision_loss)]
            let total = 0.75 * n as f32;
            assert_eq!(got[..2], [total, 0.0], "constant {n}");
            assert!(got[2..].iter().all(|x| x.abs() <= 1e-5 * total), "constant {n}: {got:?}");
            let alternating: Vec<f32> = (0..n).map(|t| if t % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let got = transform(&alternating);
            #[allow(clippy::cast_precision_loss)]
            let at_nyquist = n as f32;
            assert_eq!(got[2 * (n / 2)..], [at_nyquist, 0.0], "alternating {n}");
        }
        // A cosine on bin k is n/2 there and nearly nothing elsewhere.
        let n = 256;
        for k in [1usize, 5, 64, 127] {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let row: Vec<f32> =
                (0..n).map(|t| (std::f64::consts::TAU * (k * t) as f64 / n as f64).cos() as f32).collect();
            let mut magnitude = vec![0.0; bins(n)];
            magnitudes(&transform(&row), &mut magnitude).unwrap();
            assert!((magnitude[k] - 128.0).abs() < 1e-3, "bin {k}: {}", magnitude[k]);
            assert!(magnitude.iter().enumerate().all(|(bin, m)| bin == k || *m < 1e-3), "bin {k}");
        }
        // An impulse of any size comes back as itself.
        for size in [1e20f32, 1e-30, f32::MAX, f32::from_bits(1)] {
            let mut impulse = vec![0.0f32; 16];
            impulse[0] = size;
            let mut magnitude = vec![0.0; bins(16)];
            magnitudes(&transform(&impulse), &mut magnitude).unwrap();
            assert!(magnitude.iter().all(|m| *m == size), "{size}: {magnitude:?}");
        }
    }

    #[test]
    fn each_row_is_a_transform_of_its_own() {
        let mut next = generator(5);
        let (n, rows) = (32, 3);
        let samples: Vec<f32> = (0..n * rows).map(|_| next()).collect();
        let mut out = vec![0.0; rows * 2 * bins(n)];
        rfft(&samples, n, &mut out).unwrap();
        for row in 0..rows {
            assert_eq!(out[row * 2 * bins(n)..][..2 * bins(n)], transform(&samples[row * n..][..n]), "row {row}");
        }
        // Energy is kept: Parseval for a real row, the inner bins counted twice.
        let row = &samples[..n];
        let spectrum = transform(row);
        let pairs = spectrum.as_chunks::<2>().0;
        let energy: f64 = pairs
            .iter()
            .enumerate()
            .map(|(bin, [re, im])| {
                let power = f64::from(*re).powi(2) + f64::from(*im).powi(2);
                if bin == 0 || bin == n / 2 { power } else { 2.0 * power }
            })
            .sum();
        #[allow(clippy::cast_precision_loss)]
        let samples_energy = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() * n as f64;
        assert!((energy / samples_energy - 1.0).abs() < 1e-5, "{energy} {samples_energy}");
    }

    #[test]
    fn a_spectrum_is_the_same_bits_everywhere() {
        let mut next = generator(2026);
        let samples: Vec<f32> = (0..4096).map(|_| next()).collect();
        let mut out = vec![0.0; 2 * bins(4096)];
        rfft(&samples, 4096, &mut out).unwrap();
        let mut magnitude = vec![0.0; bins(4096)];
        magnitudes(&out, &mut magnitude).unwrap();
        let hash = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
        };
        assert_eq!((hash(&out), hash(&magnitude)), PINNED, "{:#x} {:#x}", hash(&out), hash(&magnitude));
    }
    // Pinned on x86-64; the same under QEMU on aarch64 is what says the bits are everywhere's.
    #[cfg(feature = "compute-testing")]
    #[test]
    fn the_scratch_is_asked_for_and_a_refusal_writes_nothing() {
        let mut asked = Vec::new();
        let mut out = vec![9.0f32; 2 * bins(64)];
        crate::compute::with_allocation_hook(
            |bytes| {
                asked.push(bytes);
                false
            },
            || {
                let message = rfft(&[1.0; 64], 64, &mut out).unwrap_err().to_string();
                assert!(message.contains("allocation failed"), "{message}");
            },
        );
        assert_eq!(asked, [64 * 24]);
        assert!(out.iter().all(|x| *x == 9.0));
    }
    const PINNED: (u64, u64) = (0x73f3_7c0b_22f0_6c1c, 0x639d_5acf_fc0b_09b1);

    #[test]
    fn what_does_not_fit_is_refused_with_nothing_written() {
        let mut out = vec![9.0f32; 10];
        for (samples, n, want) in [
            (vec![0.0; 8], 3, "power of two"),
            (vec![0.0; 1], 1, "power of two"),
            (vec![0.0; 8], 0, "power of two"),
            (vec![0.0; 8], 1 << 21, "power of two"),
            (vec![0.0; 12], 8, "whole rows"),
            (vec![0.0; 16], 8, "two f32 for each bin"),
            (vec![0.0; 4], 8, "whole rows"),
        ] {
            let message = rfft(&samples, n, &mut out).unwrap_err().to_string();
            assert!(message.contains(want), "{n}: {message}");
            assert!(out.iter().all(|x| *x == 9.0));
        }
        // An output a bin short for each row, or a bin over.
        for len in [8, 12, 18, 22] {
            let mut out = vec![9.0f32; len];
            let message = rfft(&[0.0; 16], 8, &mut out).unwrap_err().to_string();
            assert!(message.contains("two f32 for each bin") && out.iter().all(|x| *x == 9.0), "{len}: {message}");
        }
        // No rows is no work.
        rfft(&[], 8, &mut []).unwrap();
        assert!(magnitudes(&[1.0, 2.0, 3.0], &mut [0.0]).unwrap_err().to_string().contains("two f32"));
        assert!(magnitudes(&[1.0, 2.0], &mut [0.0, 0.0]).is_err());
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// Bits from an implementation of the specification's text that shares nothing with this one: each
    /// row's samples, its bins and their magnitudes.
    #[test]
    fn a_spectrum_has_the_bits_the_specification_gives() {
        let wide = [
            3.0e38, 1.0e-40, -0.0, 3.1e38, 1.0e20, -1.0e-30, 2.5e38, 1.0, 3.0e38, 0.0, 1.0e-45, 2.2e38, -1.0e38, 7.0,
            0.1, 1.0e30,
        ];
        let sixteen = [0.1, 0.2, -0.3, 0.7, -1.1, 1.3, 0.9, -0.6, 0.33, -0.21, 1.7, 2.3, -0.9, 0.05, -1.9, 0.4];
        let cases: [(&[f32], &[u32], &[u32]); 6] = [
            (&[0.1, -0.7], &[0xbf19_9999, 0, 0x3f4c_cccd, 0], &[0x3f19_9999, 0x3f4c_cccd]),
            (&[-0.0, -0.0], &[0, 0, 0x8000_0000, 0], &[0, 0]),
            (
                &[0.1, 0.2, -0.3, 0.7, -1.1, 1.3, 0.9, -0.6],
                &[
                    0x3f99_9998,
                    0,
                    0xbefe_7e27,
                    0x3f87_7f81,
                    0xbfcc_cccd,
                    0xbfb3_3333,
                    0x4039_695f,
                    0xbfab_b3b2,
                    0xc000_0000,
                    0,
                ],
                &[0x3f99_9998, 0x3f95_b11a, 0x4008_10dd, 0x404c_52aa, 0x4000_0000],
            ),
            (&[-0.0; 8], &[0; 10], &[0; 5]),
            (
                &sixteen,
                &[
                    0x403e_147b,
                    0,
                    0xc05a_5faf,
                    0x3e3b_dbd5,
                    0xbf4b_5e3f,
                    0xc06c_de70,
                    0x40ca_c6ae,
                    0xbeb5_85b2,
                    0xbffc_28f6,
                    0x3fba_e147,
                    0xbc0b_b7bd,
                    0x3f96_a289,
                    0x40b4_f0e7,
                    0x3f8c_a987,
                    0xc075_833c,
                    0x3f6a_3210,
                    0xc0a9_eb85,
                    0,
                ],
                &[
                    0x403e_147b,
                    0x405a_b06e,
                    0x4072_438e,
                    0x40cb_17dd,
                    0x401c_ee39,
                    0x3f96_a38c,
                    0x40b8_5398,
                    0x407c_65b9,
                    0x40a9_eb85,
                ],
            ),
            // Sums past the largest f32, beside the least of them all.
            (
                &wide,
                &[
                    0x7f80_0000,
                    0,
                    0xfed6_2985,
                    0xff80_0000,
                    0x7f74_adad,
                    0xfebb_ba57,
                    0x7e8c_e004,
                    0xfdfe_cbb0,
                    0x7f3c_1440,
                    0x7f80_0000,
                    0x7f43_8be7,
                    0x7ea7_57b3,
                    0x7f80_0000,
                    0xff80_0000,
                    0xff1e_e726,
                    0x7f11_ab4e,
                    0x7f25_8276,
                    0,
                ],
                &[
                    0x7f80_0000,
                    0x7f80_0000,
                    0x7f80_0000,
                    0x7e9a_9b66,
                    0x7f80_0000,
                    0x7f54_b203,
                    0x7f80_0000,
                    0x7f57_9175,
                    0x7f25_8276,
                ],
            ),
        ];
        for (row, spectrum, sizes) in cases {
            let got = transform(row);
            let mut magnitude = vec![0.0; bins(row.len())];
            magnitudes(&got, &mut magnitude).unwrap();
            assert_eq!((bits(&got), bits(&magnitude)), (spectrum.to_vec(), sizes.to_vec()), "{row:?}");
        }
    }

    /// One sample that is not finite leaves no bin of its row known and no other row changed.
    #[test]
    fn a_row_that_is_not_finite_is_the_one_nan_and_no_other_row_is() {
        for n in [2usize, 4, 8, 16, 64, 512] {
            let mut next = generator(n as u64);
            let samples: Vec<f32> = (0..3 * n).map(|_| next()).collect();
            for poison in [0x7f80_0000u32, 0xff80_0000, 0x7fc0_0000, 0xffc1_2345, 0x7f80_0001, 0xffbf_ffff] {
                for at in [0, 1, n / 2, n - 1] {
                    let mut row = samples.clone();
                    row[n + at] = f32::from_bits(poison);
                    // The infinity's opposite, whose sum with it is no infinity.
                    if at == 1 {
                        row[n] = -f32::from_bits(poison);
                    }
                    let mut out = vec![0.0; 3 * 2 * bins(n)];
                    rfft(&row, n, &mut out).unwrap();
                    let (first, rest) = out.split_at(2 * bins(n));
                    let (middle, last) = rest.split_at(2 * bins(n));
                    assert!(bits(middle).iter().all(|b| *b == 0x7fc0_0000), "{n} {poison:#x} at {at}: {middle:?}");
                    assert_eq!(bits(first), bits(&transform(&samples[..n])), "{n} {poison:#x} at {at}");
                    assert_eq!(bits(last), bits(&transform(&samples[2 * n..])), "{n} {poison:#x} at {at}");
                }
            }
        }
        // Finite samples never make one, however large.
        for n in [2usize, 8, 64] {
            let row: Vec<f32> = (0..n).map(|t| if t % 3 == 0 { -f32::MAX } else { f32::MAX }).collect();
            assert!(!transform(&row).iter().any(|x| x.is_nan()), "{n}");
        }
        // A magnitude: a NaN in either part, whatever the other, and an infinity in either.
        let (nan, inf) = (f32::from_bits(0xffc1_2345), f32::INFINITY);
        let mut sizes = [0.0; 7];
        magnitudes(&[nan, 0.0, 1.0, nan, nan, inf, -inf, nan, -inf, 2.0, 0.0, -inf, -0.0, -0.0], &mut sizes).unwrap();
        assert_eq!(bits(&sizes), [0x7fc0_0000, 0x7fc0_0000, 0x7fc0_0000, 0x7fc0_0000, 0x7f80_0000, 0x7f80_0000, 0]);
    }
}
