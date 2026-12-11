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

/// The longest row: a power of two, so that a call's scratch of `32·n` bytes (`16·n` up to 4,096) stays at 32 MiB.
pub const MAX_SAMPLES: usize = 1 << 20;

/// The Taylor coefficients of `sin θ / θ` in `θ²` (`first` 2) or of `cos θ` (`first` 1), `N` of them,
/// each the one before divided by minus the next two whole numbers, in IEEE arithmetic at compile time.
#[allow(clippy::cast_precision_loss)] // Products of whole numbers below 2^10: exact.
const fn coefficients<const N: usize>(first: usize) -> [f64; N] {
    let mut out = [0.0f64; N];
    let mut term = 1.0f64;
    let mut k = 0;
    while k < N {
        out[k] = term;
        term = -term / ((2 * k + first) * (2 * k + first + 1)) as f64;
        k += 1;
    }
    out
}
/// `sin θ / θ = 1 - θ²/3! + θ⁴/5! - ... - θ^18/19!`.
const SINE: [f64; 10] = coefficients::<10>(2);
/// `cos θ = 1 - θ²/2! + ... + θ^20/20!`.
const COSINE: [f64; 11] = coefficients::<11>(1);

/// `sin θ` and `cos θ` for `θ` from 0 to π/4: Taylor polynomials to the term past which nothing is
/// left at that end, 1e-19 and below. A `const fn`, worked the same at compile time as at run time:
/// IEEE additions and multiplications, each rounded once, either way.
const fn sin_cos_eighth(theta: f64) -> (f64, f64) {
    let t2 = theta * theta;
    let mut sine = 0.0;
    let mut k = SINE.len();
    while k > 0 {
        k -= 1;
        sine = sine * t2 + SINE[k];
    }
    let mut cosine = 0.0;
    let mut k = COSINE.len();
    while k > 0 {
        k -= 1;
        cosine = cosine * t2 + COSINE[k];
    }
    (theta * sine, cosine)
}

/// `2π·numerator/n`, the division exact for `n` a power of two.
#[allow(clippy::cast_precision_loss)] // Both are at most 2^20.
const fn angle(numerator: usize, n: usize) -> f64 {
    std::f64::consts::TAU * (numerator as f64 / n as f64)
}

/// `cos(2πk/n)` and `sin(2πk/n)` for `k` from 0 up to `n/2`, `n` a power of two of at least 2. The
/// angle is brought to an eighth of the circle with whole numbers, so the symmetries are exact.
///
/// Every step scales with `k` and `n` together: `turn(k·m, n·m)` is `turn(k, n)` to the bit for `m` a
/// power of two, which lets one table serve every length.
const fn turn(k: usize, n: usize) -> (f64, f64) {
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
        let (sine, cosine) = sin_cos_eighth(angle(n / 4 - k, n));
        return (sine, cosine);
    }
    let (sine, cosine) = sin_cos_eighth(angle(k, n));
    (cosine, sine)
}

/// The longest row whose twiddles all come from [`STAGES`].
const TABLED: usize = 4096;
/// Each stage's twiddles in a run of their own, for every row up to [`TABLED`] samples: the stage that
/// pairs values `half` apart takes entries `half` to `2·half` of each, the cosine and minus the sine
/// of `2πj/(2·half)`. Worked at compile time by [`turn`], as a longer row's are at run time.
static STAGES: ([f64; TABLED], [f64; TABLED]) = stages();
#[allow(clippy::large_stack_arrays)] // Only ever evaluated at compile time, for the static above.
const fn stages() -> ([f64; TABLED], [f64; TABLED]) {
    let (mut wr, mut wi) = ([0.0; TABLED], [0.0; TABLED]);
    let mut half = 1;
    while half < TABLED {
        let mut j = 0;
        while j < half {
            let (cosine, sine) = turn(j, 2 * half);
            // e^(-iθ) = cos θ - i·sin θ.
            (wr[half + j], wi[half + j]) = (cosine, -sine);
            j += 1;
        }
        half *= 2;
    }
    (wr, wi)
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
    // A row's real and imaginary parts, then, for a row longer than `TABLED`, each stage's twiddles laid
    // out as in `STAGES`: the last stage's `n/2` worked here, each earlier stage's every so many of them.
    let tabled = n <= TABLED;
    let length = if tabled { 2 * n } else { 4 * n };
    let mut scratch: Vec<f64> = Vec::new();
    if !crate::compute::may_allocate(length * 8) || scratch.try_reserve_exact(length).is_err() {
        return Err(error("spectrum allocation failed"));
    }
    scratch.resize(length, 0.0);
    let (work, twiddles) = scratch.split_at_mut(2 * n);
    let (re, im) = work.split_at_mut(n);
    let (wr, wi): (&[f64], &[f64]) = if tabled {
        (&STAGES.0[..n], &STAGES.1[..n])
    } else {
        let (wr, wi) = twiddles.split_at_mut(n);
        for j in 0..n / 2 {
            let (cosine, sine) = turn(j, n);
            (wr[n / 2 + j], wi[n / 2 + j]) = (cosine, -sine);
        }
        let mut half = n / 4;
        while half >= 1 {
            let stride = n / (2 * half);
            for j in 0..half {
                (wr[half + j], wi[half + j]) = (wr[n / 2 + j * stride], wi[n / 2 + j * stride]);
            }
            half /= 2;
        }
        (wr, wi)
    };
    let bits = n.trailing_zeros();
    for (row, bins_out) in samples.chunks_exact(n).zip(out.chunks_exact_mut(2 * bins(n))) {
        // Each sample to its bit-reversed place, as a complex number with no imaginary part.
        for (t, sample) in row.iter().enumerate() {
            let at = t.reverse_bits() >> (usize::BITS - bits);
            re[at] = f64::from(*sample);
            im[at] = 0.0;
        }
        // Butterflies, the shortest first: each pair is a and b·w, then a + b·w and a - b·w, the same
        // operations in the same order in every lane, so a vector of lanes rounds as one lane does.
        let mut half = 1;
        while half < n {
            let (wr, wi) = (&wr[half..2 * half], &wi[half..2 * half]);
            for (re, im) in re.chunks_exact_mut(2 * half).zip(im.chunks_exact_mut(2 * half)) {
                let (ar, br) = re.split_at_mut(half);
                let (ai, bi) = im.split_at_mut(half);
                for (((((ar, ai), br), bi), wr), wi) in
                    ar.iter_mut().zip(ai.iter_mut()).zip(br.iter_mut()).zip(bi.iter_mut()).zip(wr).zip(wi)
                {
                    let (tr, ti) = (*br * wr - *bi * wi, *br * wi + *bi * wr);
                    let (xr, xi) = (*ar, *ai);
                    (*ar, *ai, *br, *bi) = (xr + tr, xi + ti, xr - tr, xi - ti);
                }
            }
            half *= 2;
        }
        #[allow(clippy::cast_possible_truncation)] // One rounding to f32 is the contract.
        for (bin, pair) in bins_out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            *pair = [re[bin] as f32, im[bin] as f32];
        }
    }
    Ok(())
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
        assert_eq!(asked, [64 * 16]);
        assert!(out.iter().all(|x| *x == 9.0));
    }
    /// Every length's twiddles are the table's: `turn(j·n/(2·half), n)` is entry `half + j`, to the bit,
    /// so a row up to `TABLED` reads what a row past it works out.
    #[test]
    fn the_table_is_every_length_s_own_twiddles() {
        let mut n = 2;
        while n <= MAX_SAMPLES {
            let mut half = 1;
            while half < n.min(TABLED) {
                let stride = n / (2 * half);
                for j in (0..half).step_by((half / 64).max(1)) {
                    let (cosine, sine) = turn(j * stride, n);
                    assert_eq!(
                        (STAGES.0[half + j].to_bits(), STAGES.1[half + j].to_bits()),
                        (cosine.to_bits(), (-sine).to_bits()),
                        "{n} {half} {j}"
                    );
                }
                half *= 2;
            }
            n *= 2;
        }
    }
    /// Rows past the table work their twiddles out, and give the bits #86 pinned for them, worked there
    /// before the table existed: three rows of 16,384.
    #[test]
    fn rows_past_the_table_keep_their_bits() {
        let mut state = 0x5eed_u64;
        let samples: Vec<f32> = (0..3 * 16384)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                #[allow(clippy::cast_precision_loss)]
                let value = ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                value
            })
            .collect();
        let mut out = vec![0.0; 3 * 2 * bins(16384)];
        rfft(&samples, 16384, &mut out).unwrap();
        let hash = out
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        assert_eq!(hash, 0x6eb5_415d_8964_f292, "{hash:#x}");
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
        // A NaN in a row is NaN in every bin it reaches.
        let mut row = vec![0.0f32; 8];
        row[3] = f32::NAN;
        assert!(transform(&row).iter().any(|x| x.is_nan()));
    }
}
