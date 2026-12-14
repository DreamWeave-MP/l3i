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

/// The longest row: a power of two, so that a call's scratch of `32·n` bytes (`24·n` up to 4,096
/// samples) stays at 32 MiB.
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

/// The longest row whose twiddles all come from [`TURNS`].
const TABLED: usize = 4096;
/// Each stage's twiddles in a run of their own, for every row up to [`TABLED`] samples: the stage that
/// joins transforms of `half` samples takes entries `half/2` to `half` of each, the cosine and minus the
/// sine of `2πj/(2·half)` for `j` up to `half/2`. Worked at compile time by [`turn`], as a longer row's
/// are at run time.
static TURNS: ([f64; TABLED / 2], [f64; TABLED / 2]) = turns();
#[allow(clippy::large_stack_arrays)] // Only ever evaluated at compile time, for the static above.
const fn turns() -> ([f64; TABLED / 2], [f64; TABLED / 2]) {
    let (mut wr, mut wi) = ([0.0; TABLED / 2], [0.0; TABLED / 2]);
    let mut run = 1;
    while run < TABLED / 2 {
        let mut j = 0;
        while j < run {
            let (cosine, sine) = turn(j, 4 * run);
            // e^(-iθ) = cos θ - i·sin θ.
            (wr[run + j], wi[run + j]) = (cosine, -sine);
            j += 1;
        }
        run *= 2;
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
    if n == 2 {
        #[allow(clippy::cast_possible_truncation)] // One rounding to f32 is the contract.
        for (row, bins_out) in samples.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<4>().0) {
            let (a, b) = (f64::from(row[0]), f64::from(row[1]) + 0.0);
            *bins_out = if poisoned(a + b) { [ARITHMETIC_NAN; 4] } else { [(a + b) as f32, 0.0, (a - b) as f32, 0.0] };
        }
        return Ok(());
    }
    // Two sets of real and imaginary parts, each stage read from one and written to the other, and for a
    // row longer than `TABLED` its twiddles, laid out as in `TURNS`.
    let tabled = n <= TABLED;
    let part = n / 4 * 3;
    let length = if tabled { 4 * part } else { 4 * part + n };
    let mut scratch: Vec<f64> = Vec::new();
    if !crate::compute::may_allocate(length * 8) || scratch.try_reserve_exact(length).is_err() {
        return Err(error("spectrum allocation failed"));
    }
    scratch.resize(length, 0.0);
    let (work, twiddles) = scratch.split_at_mut(4 * part);
    let (wr, wi): (&[f64], &[f64]) = if tabled {
        (&TURNS.0, &TURNS.1)
    } else {
        let (wr, wi) = twiddles.split_at_mut(n / 2);
        for j in 0..n / 4 {
            let (cosine, sine) = turn(j, n);
            (wr[n / 4 + j], wi[n / 4 + j]) = (cosine, -sine);
        }
        // Each earlier stage's are every other one of the next's.
        for at in (1..n / 4).rev() {
            (wr[at], wi[at]) = (wr[2 * at], wi[2 * at]);
        }
        (wr, wi)
    };
    let wide = wide_transforms();
    for (row, bins_out) in samples.chunks_exact(n).zip(out.chunks_exact_mut(2 * bins(n))) {
        transform_row(row, work, wr, wi, bins_out, wide);
    }
    Ok(())
}

/// Four f64 lanes, with the orders the last two stages read and write in. Every operation is one IEEE
/// operation a lane, none fused, so each implementation gives the bits of every other.
trait Lanes: Copy {
    fn load(from: &[f64; 4]) -> Self;
    fn store(self, to: &mut [f64; 4]);
    fn splat(value: f64) -> Self;
    /// `[a, a, b, b]`.
    fn twice(from: &[f64; 2]) -> Self;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    /// The even values and the odd ones of eight in a row.
    fn alternate(low: Self, high: Self) -> (Self, Self);
    /// The even pairs and the odd ones of four pairs in a row.
    fn alternate_pairs(low: Self, high: Self) -> (Self, Self);
    /// Last lane first.
    fn reversed(self) -> Self;
    /// Last pair first, each in its own order.
    fn reversed_pairs(self) -> Self;
}
/// [`Lanes`] as the compiler makes them for the baseline.
#[derive(Clone, Copy)]
struct Plain([f64; 4]);
impl Lanes for Plain {
    #[inline(always)]
    fn load(from: &[f64; 4]) -> Self {
        Self(*from)
    }
    #[inline(always)]
    fn store(self, to: &mut [f64; 4]) {
        *to = self.0;
    }
    #[inline(always)]
    fn splat(value: f64) -> Self {
        Self([value; 4])
    }
    #[inline(always)]
    fn twice([a, b]: &[f64; 2]) -> Self {
        Self([*a, *a, *b, *b])
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane] + other.0[lane]))
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane] - other.0[lane]))
    }
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane] * other.0[lane]))
    }
    #[inline(always)]
    fn alternate(Self(low): Self, Self(high): Self) -> (Self, Self) {
        (Self([low[0], low[2], high[0], high[2]]), Self([low[1], low[3], high[1], high[3]]))
    }
    #[inline(always)]
    fn alternate_pairs(Self(low): Self, Self(high): Self) -> (Self, Self) {
        (Self([low[0], low[1], high[0], high[1]]), Self([low[2], low[3], high[2], high[3]]))
    }
    #[inline(always)]
    fn reversed(self) -> Self {
        let [a, b, c, d] = self.0;
        Self([d, c, b, a])
    }
    #[inline(always)]
    fn reversed_pairs(self) -> Self {
        let [a, b, c, d] = self.0;
        Self([c, d, a, b])
    }
}
/// [`Lanes`] as one AVX2 vector. Made only under [`transform_avx2`], which runs only where AVX2 does:
/// that is the invariant every block below relies on.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx2(std::arch::x86_64::__m256d);
#[cfg(target_arch = "x86_64")]
impl Lanes for Avx2 {
    #[inline(always)]
    fn load(from: &[f64; 4]) -> Self {
        // SAFETY: AVX2 is present, as the type says; four f64 of an array that long, at any alignment.
        Self(unsafe { std::arch::x86_64::_mm256_loadu_pd(from.as_ptr()) })
    }
    #[inline(always)]
    fn store(self, to: &mut [f64; 4]) {
        // SAFETY: AVX2 is present, as the type says; four f64 of an array that long, at any alignment.
        unsafe { std::arch::x86_64::_mm256_storeu_pd(to.as_mut_ptr(), self.0) }
    }
    #[inline(always)]
    fn splat(value: f64) -> Self {
        // SAFETY: AVX2 is present, as the type says.
        Self(unsafe { std::arch::x86_64::_mm256_set1_pd(value) })
    }
    #[inline(always)]
    fn twice([a, b]: &[f64; 2]) -> Self {
        // SAFETY: AVX2 is present, as the type says.
        Self(unsafe { std::arch::x86_64::_mm256_setr_pd(*a, *a, *b, *b) })
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        // SAFETY: AVX2 is present, as the type says.
        Self(unsafe { std::arch::x86_64::_mm256_add_pd(self.0, other.0) })
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        // SAFETY: AVX2 is present, as the type says.
        Self(unsafe { std::arch::x86_64::_mm256_sub_pd(self.0, other.0) })
    }
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        // SAFETY: AVX2 is present, as the type says.
        Self(unsafe { std::arch::x86_64::_mm256_mul_pd(self.0, other.0) })
    }
    #[inline(always)]
    fn alternate(low: Self, high: Self) -> (Self, Self) {
        use std::arch::x86_64::{_mm256_permute2f128_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd};
        // SAFETY: AVX2 is present, as the type says.
        unsafe {
            let first = _mm256_permute2f128_pd::<0x20>(low.0, high.0);
            let second = _mm256_permute2f128_pd::<0x31>(low.0, high.0);
            (Self(_mm256_unpacklo_pd(first, second)), Self(_mm256_unpackhi_pd(first, second)))
        }
    }
    #[inline(always)]
    fn alternate_pairs(low: Self, high: Self) -> (Self, Self) {
        use std::arch::x86_64::_mm256_permute2f128_pd;
        // SAFETY: AVX2 is present, as the type says.
        unsafe {
            (Self(_mm256_permute2f128_pd::<0x20>(low.0, high.0)), Self(_mm256_permute2f128_pd::<0x31>(low.0, high.0)))
        }
    }
    #[inline(always)]
    fn reversed(self) -> Self {
        // SAFETY: AVX2 is present, as the type says.
        Self(unsafe { std::arch::x86_64::_mm256_permute4x64_pd::<0b00_01_10_11>(self.0) })
    }
    #[inline(always)]
    fn reversed_pairs(self) -> Self {
        // SAFETY: AVX2 is present, as the type says.
        Self(unsafe { std::arch::x86_64::_mm256_permute4x64_pd::<0b01_00_11_10>(self.0) })
    }
}
/// A butterfly and its mirror image in four lanes: `a + b·w`, which is bin `j` of a transform, and the
/// conjugate of `a - b·w`, which is bin `half - j`.
#[inline(always)]
fn butterflies<L: Lanes>([ar, ai, br, bi]: [L; 4], wr: L, wi: L) -> [L; 4] {
    let (tr, ti) = (br.mul(wr).sub(bi.mul(wi)), br.mul(wi).add(bi.mul(wr)));
    [ar.add(tr), ai.add(ti), ar.sub(tr), ti.sub(ai)]
}
/// One row of at least four samples to its bins. `work` is two sets of real and imaginary parts, each of
/// three quarters of `n`.
///
/// These are the butterflies of the textbook radix-two transform, decimated in time, less half of them.
/// The samples are real, so bin `half - j` of every transform on the way is the conjugate of bin `j`;
/// and as [`turn`]'s symmetries are exact, so is that: working both gives the same bits twice. Only bins
/// 0 to `half` are kept, and bins 0 and `half` are real. Each stage reads one set and writes the other,
/// `stride` transforms side by side, so no sample is ever put in bit-reversed order and a twiddle serves
/// a whole run of lanes.
#[inline(always)]
#[allow(clippy::many_single_char_names)] // Four samples and their count.
fn transform_body<L: Lanes>(samples: &[f32], work: &mut [f64], wr: &[f64], wi: &[f64], out: &mut [f32]) {
    let n = samples.len();
    let part = n / 4 * 3;
    let (from, to) = work.split_at_mut(2 * part);
    let (mut from_r, mut from_i) = from.split_at_mut(part);
    let (mut to_r, mut to_i) = to.split_at_mut(part);
    // The first two stages, whose twiddles are 1 and -i. Adding zero gives -0 the sign that a product
    // with 1 - 0i or with -i would, and no real value after these stages is -0 again.
    {
        let quarter = n / 4;
        let (x0, rest) = samples.split_at(quarter);
        let (x1, rest) = rest.split_at(quarter);
        let (x2, x3) = rest.split_at(quarter);
        let (r0, rest) = from_r.split_at_mut(quarter);
        let (r1, r2) = rest.split_at_mut(quarter);
        let (x3, r2, i1) = (&x3[..quarter], &mut r2[..quarter], &mut from_i[quarter..2 * quarter]);
        for k in 0..quarter {
            let (a, b) = (f64::from(x0[k]), f64::from(x2[k]) + 0.0);
            let (c, d) = (f64::from(x1[k]), f64::from(x3[k]) + 0.0);
            let (even, odd) = (a + b, c + d);
            r0[k] = even + odd;
            r2[k] = even - odd;
            r1[k] = (a - b) + 0.0;
            i1[k] = 0.0 - (c - d);
        }
    }
    let mut half = 4;
    while half < n {
        let stride = n / (2 * half);
        let middle = half / 2;
        // Bins 0 and `half`, from two real values.
        {
            let (a, b) = from_r[..2 * stride].split_at(stride);
            let (low, high) = to_r.split_at_mut(half * stride);
            let (low, high) = (&mut low[..stride], &mut high[..stride]);
            for k in 0..stride {
                low[k] = a[k] + b[k];
                high[k] = a[k] - b[k];
            }
        }
        // Bin `half/2`, from two real values and the twiddle -i.
        {
            let (a, b) = from_r[2 * stride * middle..][..2 * stride].split_at(stride);
            let (re, im) = (&mut to_r[middle * stride..][..stride], &mut to_i[middle * stride..][..stride]);
            re.copy_from_slice(a);
            for k in 0..stride {
                im[k] = 0.0 - b[k];
            }
        }
        let (wr, wi) = (&wr[middle..half], &wi[middle..half]);
        match stride {
            1 => last_stage::<L>(from_r, from_i, to_r, to_i, wr, wi),
            2 => stage_before_last::<L>(from_r, from_i, to_r, to_i, wr, wi),
            _ => {
                // Bin `j` of each transform from the front, its mirror image from the back.
                let rows = 2 * stride..2 * stride * middle;
                let (low_r, high_r) = mirrored(to_r, stride, middle);
                let (low_i, high_i) = mirrored(to_i, stride, middle);
                let read = from_r[rows.clone()].chunks_exact(2 * stride).zip(from_i[rows].chunks_exact(2 * stride));
                let low = low_r.chunks_exact_mut(stride).zip(low_i.chunks_exact_mut(stride));
                let high = high_r.rchunks_exact_mut(stride).zip(high_i.rchunks_exact_mut(stride));
                let twiddles = wr[1..].iter().zip(&wi[1..]);
                for ((((xr, xi), (low_r, low_i)), (high_r, high_i)), (wr, wi)) in read.zip(low).zip(high).zip(twiddles)
                {
                    let (wr, wi) = (L::splat(*wr), L::splat(*wi));
                    let ((ar, br), (ai, bi)) = (xr.split_at(stride), xi.split_at(stride));
                    let groups = stride / 4;
                    let [ar, ai, br, bi] = [ar, ai, br, bi].map(|part| &part.as_chunks::<4>().0[..groups]);
                    let [low_r, low_i, high_r, high_i] =
                        [low_r, low_i, high_r, high_i].map(|part| &mut part.as_chunks_mut::<4>().0[..groups]);
                    for k in 0..groups {
                        let a = [L::load(&ar[k]), L::load(&ai[k]), L::load(&br[k]), L::load(&bi[k])];
                        let [lr, li, hr, hi] = butterflies(a, wr, wi);
                        lr.store(&mut low_r[k]);
                        li.store(&mut low_i[k]);
                        hr.store(&mut high_r[k]);
                        hi.store(&mut high_i[k]);
                    }
                }
            }
        }
        (from_r, to_r) = (to_r, from_r);
        (from_i, to_i) = (to_i, from_i);
        half *= 2;
    }
    // Asked of the sum before it is rounded: a sum of finite samples may be past the largest f32.
    if poisoned(from_r[0]) {
        out.fill(ARITHMETIC_NAN);
        return;
    }
    // Bins 0 and `n/2` of real samples are real.
    (from_i[0], from_i[n / 2]) = (0.0, 0.0);
    let (re, im) = (&from_r[..bins(n)], &from_i[..bins(n)]);
    #[allow(clippy::cast_possible_truncation)] // One rounding to f32 is the contract.
    for ((pair, re), im) in out.as_chunks_mut::<2>().0.iter_mut().zip(re).zip(im) {
        *pair = [*re as f32, *im as f32];
    }
}
/// Bins 1 to `half/2` and their mirror images in the stage before the last, two transforms side by side:
/// bins two at a time, the first by itself, as `half/2` is a power of two and so leaves one over.
#[inline(always)]
fn stage_before_last<L: Lanes>(
    from_r: &[f64],
    from_i: &[f64],
    to_r: &mut [f64],
    to_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let middle = wr.len();
    let half = 2 * middle;
    for k in 0..2 {
        let a = [from_r[4 + k], from_i[4 + k], from_r[6 + k], from_i[6 + k]];
        let [lr, li, hr, hi] = butterfly(a, wr[1], wi[1]);
        (to_r[2 + k], to_i[2 + k]) = (lr, li);
        (to_r[2 * (half - 1) + k], to_i[2 * (half - 1) + k]) = (hr, hi);
    }
    grouped::<L, 2>(from_r, from_i, to_r, to_i, wr, wi);
}
/// Bins 1 to `half/2` and their mirror images in the last stage, one transform: the first three by
/// themselves and then four at a time.
#[inline(always)]
fn last_stage<L: Lanes>(from_r: &[f64], from_i: &[f64], to_r: &mut [f64], to_i: &mut [f64], wr: &[f64], wi: &[f64]) {
    let middle = wr.len();
    let half = 2 * middle;
    for j in 1..middle.min(4) {
        let a = [from_r[2 * j], from_i[2 * j], from_r[2 * j + 1], from_i[2 * j + 1]];
        let [lr, li, hr, hi] = butterfly(a, wr[j], wi[j]);
        (to_r[j], to_i[j]) = (lr, li);
        (to_r[half - j], to_i[half - j]) = (hr, hi);
    }
    grouped::<L, 1>(from_r, from_i, to_r, to_i, wr, wi);
}
/// The bins of a stage of `STRIDE` transforms side by side, one or two, from bin `4 / STRIDE` to `half/2`,
/// and their mirror images: four lanes at a time, `4 / STRIDE` bins of each.
#[inline(always)]
fn grouped<L: Lanes, const STRIDE: usize>(
    from_r: &[f64],
    from_i: &[f64],
    to_r: &mut [f64],
    to_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let middle = wr.len();
    let (first, half) = (4 / STRIDE, 2 * middle);
    if middle <= first {
        return;
    }
    let groups = middle / first - 1;
    let [xr, xi] = [from_r, from_i].map(|part| &part[8..8 + 8 * groups].as_chunks::<8>().0[..groups]);
    let [cosines, sines] = [wr, wi].map(|run| &run[first..first + first * groups]);
    let ((low_r, high_r), (low_i, high_i)) =
        (to_r.split_at_mut(half / 2 * STRIDE), to_i.split_at_mut(half / 2 * STRIDE));
    let [low_r, low_i] = [low_r, low_i].map(|part| &mut part[4..].as_chunks_mut::<4>().0[..groups]);
    // The mirror images fill the bins from `half/2 + 1` up, the last group's first.
    let [high_r, high_i] = [high_r, high_i].map(|part| &mut part[STRIDE..].as_chunks_mut::<4>().0[..groups]);
    // No closure touches a vector from here on: one would be compiled without the caller's AVX2.
    for group in 0..groups {
        let ((ar, br), (ai, bi)) = (apart::<L, STRIDE>(&xr[group]), apart::<L, STRIDE>(&xi[group]));
        let (wr, wi) = if STRIDE == 1 {
            (L::load(&cosines.as_chunks::<4>().0[group]), L::load(&sines.as_chunks::<4>().0[group]))
        } else {
            (L::twice(&cosines.as_chunks::<2>().0[group]), L::twice(&sines.as_chunks::<2>().0[group]))
        };
        let [lr, li, hr, hi] = butterflies([ar, ai, br, bi], wr, wi);
        lr.store(&mut low_r[group]);
        li.store(&mut low_i[group]);
        let (hr, hi) =
            if STRIDE == 1 { (hr.reversed(), hi.reversed()) } else { (hr.reversed_pairs(), hi.reversed_pairs()) };
        hr.store(&mut high_r[groups - 1 - group]);
        hi.store(&mut high_i[groups - 1 - group]);
    }
}
/// Eight values in a row as what `STRIDE` transforms side by side take for `a` and for `b`.
#[inline(always)]
fn apart<L: Lanes, const STRIDE: usize>(from: &[f64; 8]) -> (L, L) {
    let (low, high) = from.split_at(4);
    let low = L::load(low.first_chunk().expect("four of eight"));
    let high = L::load(high.first_chunk().expect("four of eight"));
    if STRIDE == 1 { L::alternate(low, high) } else { L::alternate_pairs(low, high) }
}
/// The rows of bins 1 to `middle` of `to`, and those of their mirror images, `middle + 1` to `2·middle`,
/// each row `stride` long.
#[inline(always)]
fn mirrored(to: &mut [f64], stride: usize, middle: usize) -> (&mut [f64], &mut [f64]) {
    let (low, high) = to[..2 * middle * stride].split_at_mut(middle * stride);
    (&mut low[stride..], &mut high[stride..])
}
/// [`butterflies`] of one lane.
#[inline(always)]
fn butterfly([ar, ai, br, bi]: [f64; 4], wr: f64, wi: f64) -> [f64; 4] {
    let (tr, ti) = (br * wr - bi * wi, br * wi + bi * wr);
    [ar + tr, ai + ti, ar - tr, ti - ai]
}
fn transform_baseline(samples: &[f32], work: &mut [f64], wr: &[f64], wi: &[f64], out: &mut [f32]) {
    transform_body::<Plain>(samples, work, wr, wi, out);
}
/// [`transform_body`] compiled for AVX2, four lanes at a time, with no fused operation enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn transform_avx2(samples: &[f32], work: &mut [f64], wr: &[f64], wi: &[f64], out: &mut [f32]) {
    transform_body::<Avx2>(samples, work, wr, wi, out);
}
/// Whether this machine runs [`transform_avx2`].
fn wide_transforms() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
/// [`transform_body`], as built for AVX2 where `wide` says so, else for the baseline.
fn transform_row(samples: &[f32], work: &mut [f64], wr: &[f64], wi: &[f64], out: &mut [f32], wide: bool) {
    #[cfg(target_arch = "x86_64")]
    if wide {
        assert!(wide_transforms());
        // SAFETY: the function needs only AVX2, which this machine has, asserted above.
        unsafe { transform_avx2(samples, work, wr, wi, out) };
        return;
    }
    let _ = wide;
    transform_baseline(samples, work, wr, wi, out);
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
    /// The whole radix-two transform, as #86 worked it: every sample a complex number put in bit-reversed
    /// order, every bin of every stage worked, every twiddle a [`turn`] of its own.
    fn textbook(row: &[f32]) -> Vec<f32> {
        let n = row.len();
        let bits = n.trailing_zeros();
        let mut work = vec![(0.0f64, 0.0f64); n];
        for (t, sample) in row.iter().enumerate() {
            work[t.reverse_bits() >> (usize::BITS - bits)] = (f64::from(*sample), 0.0);
        }
        let mut half = 1;
        while half < n {
            for start in (0..n).step_by(2 * half) {
                for j in 0..half {
                    let (cosine, sine) = turn(j * (n / (2 * half)), n);
                    let (wr, wi) = (cosine, -sine);
                    let ((ar, ai), (br, bi)) = (work[start + j], work[start + j + half]);
                    let (tr, ti) = (br * wr - bi * wi, br * wi + bi * wr);
                    work[start + j] = (ar + tr, ai + ti);
                    work[start + j + half] = (ar - tr, ai - ti);
                }
            }
            half *= 2;
        }
        #[allow(clippy::cast_possible_truncation)]
        work[..bins(n)].iter().flat_map(|(re, im)| [*re as f32, *im as f32]).collect()
    }
    /// A row by one build of the transform, with its twiddles worked as a long row's are.
    fn built(row: &[f32], wide: bool) -> Vec<f32> {
        let n = row.len();
        let (mut wr, mut wi) = (vec![0.0; n / 2], vec![0.0; n / 2]);
        let mut run = 1;
        while run < n / 2 {
            for j in 0..run {
                let (cosine, sine) = turn(j, 4 * run);
                (wr[run + j], wi[run + j]) = (cosine, -sine);
            }
            run *= 2;
        }
        // What a row before this one might have left behind.
        let mut work = vec![f64::NAN; n / 4 * 12];
        let mut out = vec![0.0; 2 * bins(n)];
        transform_row(row, &mut work, &wr, &wi, &mut out, wide);
        out
    }
    /// Half the butterflies, in another order, give every bit of the whole transform, the signs of its
    /// zeros too: every length to 2^14 on every build, for samples that cancel and samples that do not.
    #[test]
    fn half_the_butterflies_give_the_textbook_s_bits() {
        let mut next = generator(77);
        let mut n = 2usize;
        while n <= 1 << 14 {
            let mut rows: Vec<Vec<f32>> = vec![
                (0..n).map(|_| next()).collect(),
                (0..n).map(|_| (next() * 3.0).round()).collect(),
                (0..n).map(|_| if next() > 0.8 { next() } else { -0.0 }).collect(),
                (0..n).map(|_| next() * 1e38).collect(),
                (0..n).map(|_| next() * 1e-42).collect(),
                vec![0.0; n],
                vec![-0.0; n],
                vec![0.75; n],
                (0..n).map(|t| if t % 2 == 0 { 1.0 } else { -1.0 }).collect(),
                (0..n).map(|t| if t % 4 < 2 { 1.0 } else { -1.0 }).collect(),
            ];
            for at in [0, 1, n / 2, n - 1] {
                for value in [1.0f32, -1.0] {
                    let mut impulse = vec![0.0f32; n];
                    impulse[at] = value;
                    rows.push(impulse);
                }
            }
            for (which, row) in rows.iter().enumerate() {
                let want = textbook(row);
                let check = |got: &[f32], by: &str| {
                    for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(got.to_bits(), want.to_bits(), "{by}: n {n} row {which} value {at}: {got} {want}");
                    }
                };
                check(&transform(row), "rfft");
                if n >= 4 {
                    check(&built(row, false), "baseline");
                    if wide_transforms() {
                        check(&built(row, true), "wide");
                    }
                }
            }
            n *= 2;
        }
    }
    /// The table's twiddles are every length's own: what a row past it works out is `turn(j·s, n)`.
    #[test]
    fn the_table_is_every_length_s_own_twiddles() {
        let mut n = 4;
        while n <= MAX_SAMPLES {
            let mut run = 1;
            while 4 * run <= n.min(TABLED) {
                for j in 0..run {
                    let (cosine, sine) = turn(j * (n / (4 * run)), n);
                    let table = (TURNS.0[run + j].to_bits(), TURNS.1[run + j].to_bits());
                    assert_eq!(table, (cosine.to_bits(), (-sine).to_bits()), "{n} {run} {j}");
                }
                run *= 2;
            }
            n *= 2;
        }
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
