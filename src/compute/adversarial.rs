//! Row-stage and composition tests against oracles that share no code or formula with the kernels.
#![allow(clippy::many_single_char_names, clippy::cast_precision_loss, clippy::float_cmp)]
use crate::compute::*;
use std::sync::Arc;

pub(crate) fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(crate) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// What arithmetic gives where an oracle's own gives `value`: every NaN is the numbers page's one NaN.
pub(crate) fn one_nan(value: f32) -> f32 {
    if value.is_nan() { f32::from_bits(0x7fc0_0000) } else { value }
}
pub(crate) fn all_one_nan(values: &[f32]) -> bool {
    values.iter().all(|value| value.to_bits() == 0x7fc0_0000)
}

/// A tensor `shape` over storage holding `values` at every `spacing`-th element, read through a
/// transposed walk when `transposed`: the same logical values in a very different memory layout.
pub(crate) fn laid_out(values: &[f32], rows: usize, cols: usize, spacing: usize, transposed: bool) -> Tensor {
    let mut storage = vec![f32::NAN; (rows * cols).max(1) * spacing];
    for row in 0..rows {
        for col in 0..cols {
            let at = if transposed { col * rows + row } else { row * cols + col };
            storage[at * spacing] = values[row * cols + col];
        }
    }
    let strides = if transposed { [spacing * 4, rows * spacing * 4] } else { [cols * spacing * 4, spacing * 4] };
    Tensor::from_storage(Arc::new(Vector(bytes_of(&storage))), Shape::Matrix(rows, cols), 0, strides).unwrap()
}
#[derive(Debug)]
pub(crate) struct Vector(pub(crate) Vec<u8>);
impl Storage for Vector {
    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

#[test]
fn transpose_copies_bits_across_layouts_and_composes() {
    let budget = Budget::new(1 << 24);
    let domain = Domain::new(1024, 1024);
    for (rows, cols) in [(0, 3), (3, 0), (1, 1), (1, 7), (7, 1), (3, 5), (64, 33)] {
        let values: Vec<f32> =
            (0..rows * cols).map(|i| if i == 2 { f32::NAN } else { (i as f32 - 3.0) * -0.5 }).collect();
        let program =
            Expr::slot(0, Shape::Matrix(rows, cols), domain.clone()).unwrap().transpose().unwrap().compile().unwrap();
        assert_eq!(program.output_shape(), Shape::Matrix(cols, rows));
        for (spacing, transposed) in [(1, false), (2, false), (1, true), (3, true)] {
            let input = laid_out(&values, rows, cols, spacing, transposed);
            let result = floats(&program.run(&[&input], &budget).unwrap().readback().unwrap());
            for row in 0..rows {
                for col in 0..cols {
                    let (actual, expected) = (result[col * rows + row], values[row * cols + col]);
                    assert_eq!(actual.to_bits(), expected.to_bits(), "{rows}x{cols} ({row},{col})");
                }
            }
        }
    }
    // Twice is the identity, a product with its own transpose is symmetric, and neither needs more
    // than the planned temporaries.
    let values: Vec<f32> = (0..12).map(|i| i as f32 * 0.25 + 1.0).collect();
    let input = laid_out(&values, 3, 4, 1, false);
    let x = Expr::slot(0, Shape::Matrix(3, 4), domain).unwrap();
    let twice = x.transpose().unwrap().transpose().unwrap().compile().unwrap();
    assert_eq!(floats(&twice.run(&[&input], &budget).unwrap().readback().unwrap()), values);
    let gram = x.matmul(&x.transpose().unwrap()).unwrap().compile().unwrap();
    let product = floats(&gram.run(&[&input], &budget).unwrap().readback().unwrap());
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(product[i * 3 + j], product[j * 3 + i]);
        }
    }
    assert!(gram.native_source().is_ok(), "the generated Luau has products");
    assert!(gram.shader_source("integer-exact").is_err(), "the shader has none");
    assert_eq!(budget.used(), 0);
}

/// Double-double arithmetic: an oracle with about 100 bits, independent of every kernel here.
mod oracle {
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Dd(pub(crate) f64, pub(crate) f64);
    fn two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        let v = s - a;
        Dd(s, (a - (s - v)) + (b - v))
    }
    fn quick_two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        Dd(s, b - (s - a))
    }
    fn two_prod(a: f64, b: f64) -> Dd {
        let p = a * b;
        Dd(p, a.mul_add(b, -p))
    }
    impl Dd {
        pub(crate) fn from(value: f64) -> Self {
            Self(value, 0.0)
        }
        pub(crate) fn add(self, o: Self) -> Self {
            let s = two_sum(self.0, o.0);
            let t = two_sum(self.1, o.1);
            let r = quick_two_sum(s.0, s.1 + t.0);
            quick_two_sum(r.0, r.1 + t.1)
        }
        pub(crate) fn neg(self) -> Self {
            Self(-self.0, -self.1)
        }
        pub(crate) fn sub(self, o: Self) -> Self {
            self.add(o.neg())
        }
        pub(crate) fn mul(self, o: Self) -> Self {
            let p = two_prod(self.0, o.0);
            quick_two_sum(p.0, p.1 + self.0 * o.1 + self.1 * o.0)
        }
        pub(crate) fn div(self, o: Self) -> Self {
            let q1 = self.0 / o.0;
            let r = self.sub(o.mul(Self::from(q1)));
            let q2 = r.0 / o.0;
            let r = r.sub(o.mul(Self::from(q2)));
            let q3 = r.0 / o.0;
            let q = quick_two_sum(q1, q2);
            q.add(Self::from(q3))
        }
        pub(crate) fn sqrt(self) -> Self {
            if self.0 == 0.0 {
                return Self::from(0.0);
            }
            let x = 1.0 / self.0.sqrt();
            let approximate = self.0 * x;
            Self::from(approximate)
                .add(self.sub(Self::from(approximate).mul(Self::from(approximate))).mul(Self::from(x * 0.5)))
        }
        pub(crate) fn value(self) -> f64 {
            self.0 + self.1
        }
    }
    /// ln(2) to double-double precision.
    const LN2: Dd = Dd(std::f64::consts::LN_2, 2.319_046_813_846_299_6e-17);

    /// `e^x`, by reduction and a Taylor series with exact double-double coefficients, for finite
    /// `x` in the f64 exponent range. Shares nothing with `exp_nonpositive` or the platform's.
    pub(crate) fn exp(x: Dd) -> Dd {
        #[allow(clippy::cast_possible_truncation)]
        let k = (x.0 / std::f64::consts::LN_2).round() as i32;
        let r = x.sub(LN2.mul(Dd::from(f64::from(k))));
        // A further reduction by 2^8 makes the series short and the squarings cheap.
        let scaled = r.mul(Dd::from(1.0 / 256.0));
        let mut term = Dd::from(1.0);
        let mut sum = Dd::from(1.0);
        for i in 1..=14 {
            term = term.mul(scaled).div(Dd::from(f64::from(i)));
            sum = sum.add(term);
        }
        for _ in 0..8 {
            sum = sum.mul(sum);
        }
        let scale = Dd::from(2.0f64.powi(k / 2)).mul(Dd::from(2.0f64.powi(k - k / 2)));
        sum.mul(scale)
    }
}
use oracle::{Dd, exp as dd_exp};

/// How many representable f32 values separate two numbers of any sign. A NaN only matches its own bits.
fn ulps32(a: f32, b: f32) -> u64 {
    if a.is_nan() || b.is_nan() {
        return if a.to_bits() == b.to_bits() { 0 } else { u64::MAX };
    }
    let key = |v: f32| {
        let bits = v.to_bits();
        if bits >> 31 == 0 { i64::from(bits) } else { -i64::from(bits & 0x7fff_ffff) }
    };
    key(a).abs_diff(key(b))
}
fn ulps64(a: f64, b: f64) -> u64 {
    let key = |v: f64| {
        let bits = v.to_bits();
        if bits >> 63 == 0 { i128::from(bits) } else { -i128::from(bits & 0x7fff_ffff_ffff_ffff) }
    };
    u64::try_from(key(a).abs_diff(key(b))).unwrap()
}

/// The exact softmax of a row of finite values, or of the row's special-value rule.
fn softmax_oracle(row: &[f32]) -> Vec<f32> {
    if row.is_empty() {
        return Vec::new();
    }
    if row.iter().any(|v| v.is_nan()) {
        return vec![one_nan(f32::NAN); row.len()];
    }
    let infinities = row.iter().filter(|v| **v == f32::INFINITY).count();
    if infinities != 0 {
        return row.iter().map(|v| if *v == f32::INFINITY { 1.0 / infinities as f32 } else { 0.0 }).collect();
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return vec![0.0; row.len()];
    }
    let exponents: Vec<Option<Dd>> = row
        .iter()
        .map(|v| {
            let difference = f64::from(*v) - f64::from(max);
            (difference > -700.0).then(|| dd_exp(Dd::from(difference)))
        })
        .collect();
    let total = exponents.iter().flatten().fold(Dd::from(0.0), |acc, e| acc.add(*e));
    #[allow(clippy::cast_possible_truncation)]
    exponents.iter().map(|e| e.map_or(0.0, |e| e.div(total).value() as f32)).collect()
}

/// The exact normalization of a row, by double-double statistics.
fn normalize_oracle(row: &[f32], epsilon: f64, center: bool) -> Vec<f32> {
    let n = Dd::from(row.len() as f64);
    let values: Vec<Dd> = row.iter().map(|v| Dd::from(f64::from(*v))).collect();
    let mean = if center { values.iter().fold(Dd::from(0.0), |a, v| a.add(*v)).div(n) } else { Dd::from(0.0) };
    let variance = values
        .iter()
        .fold(Dd::from(0.0), |a, v| {
            let d = v.sub(mean);
            a.add(d.mul(d))
        })
        .div(n);
    let divisor = variance.add(Dd::from(epsilon)).sqrt();
    #[allow(clippy::cast_possible_truncation)]
    values.iter().map(|v| v.sub(mean).div(divisor).value() as f32).collect()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// A row drawn from one adversarial family, chosen by `kind`.
    fn row(&mut self, width: usize, kind: usize) -> Vec<f32> {
        (0..width)
            .map(|_| {
                let u = self.unit();
                match kind {
                    0 => u * 8.0 - 4.0,
                    1 => u * 600.0 - 300.0,
                    // Nearly constant: every pair differs in the last few bits.
                    2 => f32::from_bits(1.0f32.to_bits() + (self.next() & 7) as u32),
                    3 => (u - 0.5) * 2.0 * f32::MAX,
                    4 => f32::from_bits((self.next() & 0xff) as u32) * if u < 0.5 { 1.0 } else { -1.0 },
                    5 => {
                        if u < 0.5 {
                            0.0
                        } else {
                            -0.0
                        }
                    }
                    // A large common offset, where a premature f32 subtraction would lose bits.
                    6 => 1.0e6 + u * 16.0,
                    _ => {
                        // Around the exponential's cutoff.
                        -104.0 + u * 2.0 - if u < 0.1 { 0.0 } else { 1.0 }
                    }
                }
            })
            .collect()
    }
}

const WIDTHS: [usize; 18] = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257];
const FAMILIES: usize = 8;

fn strict_isas() -> Vec<Isa> {
    [Isa::Baseline, Isa::Avx2, Isa::Fma].into_iter().filter(|isa| isa.available()).collect()
}

/// Runs `program` on `values` in every layout and instantiation, asserting all agree to the bit and
/// returning that result.
fn run_every_way(program: &Program, values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let budget = Budget::new(1 << 26);
    let mut answer: Option<Vec<f32>> = None;
    for (spacing, transposed) in [(1, false), (2, false), (1, true), (3, true)] {
        let input = laid_out(values, rows, cols, spacing, transposed);
        for isa in strict_isas() {
            let mut out = vec![0x55u8; program.output_shape().elements().unwrap() * 4];
            program.run_with(&[input.borrow()], &mut out, &budget, isa, CHUNK).unwrap();
            let result = floats(&out);
            if let Some(answer) = &answer {
                for (a, b) in result.iter().zip(answer) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{spacing} {transposed} {isa:?}");
                }
            } else {
                answer = Some(result);
            }
        }
    }
    assert_eq!(budget.used(), 0);
    answer.expect("at least one instantiation")
}

#[test]
fn deterministic_exponential_is_within_one_ulp_of_an_independent_oracle() {
    use crate::compute::reduction::{EXP_CUTOFF, exp_nonpositive};
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut worst = 0;
    let mut check = |x: f64| {
        let actual = exp_nonpositive(x);
        let expected = dd_exp(Dd::from(x)).value();
        let distance = ulps64(actual, expected);
        worst = worst.max(distance);
        assert!(distance <= 1, "{x}: {actual:e} vs {expected:e}, {distance} ulps");
        assert!(ulps64(actual, x.exp()) <= 3, "{x}: {actual:e} vs the platform's {:e}", x.exp());
    };
    for _ in 0..200_000 {
        check(-f64::from(rng.unit()) * 104.0);
    }
    // Every reduction boundary, and just either side of it.
    for k in 0..=150 {
        let boundary = -(f64::from(k) + 0.5) * std::f64::consts::LN_2;
        for x in [boundary, boundary + 1e-12, boundary - 1e-12] {
            if (EXP_CUTOFF..=0.0).contains(&x) {
                check(x);
            }
        }
    }
    for x in [EXP_CUTOFF, -1e-300, -f64::from(f32::from_bits(1)), -1.0, -0.5] {
        check(x);
    }
    assert_eq!(exp_nonpositive(0.0).to_bits(), 1.0f64.to_bits());
    assert_eq!(exp_nonpositive(-0.0).to_bits(), 1.0f64.to_bits());
    for x in [EXP_CUTOFF - 1e-9, -1000.0, -1e300, f64::NEG_INFINITY] {
        assert_eq!(exp_nonpositive(x).to_bits(), 0, "{x}");
    }
    // The cutoff's claim itself: below half the smallest subnormal, for any denominator of at least 1.
    let last = dd_exp(Dd::from(EXP_CUTOFF)).value();
    assert!(last < f64::from(f32::from_bits(1)) / 2.0, "{last:e}");
    println!("worst exponential distance: {worst} ulps");
}

#[test]
fn softmax_stays_within_one_f32_ulp_of_the_oracle_in_every_layout() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let (mut elements, mut inexact) = (0usize, 0usize);
    for width in WIDTHS {
        for rows in [1, 3, 8] {
            for kind in 0..FAMILIES {
                let values: Vec<f32> = (0..rows).flat_map(|_| rng.row(width, kind)).collect();
                let shape = Shape::Matrix(rows, width);
                let program = Expr::slot(0, shape, domain.clone()).unwrap().softmax().unwrap().compile().unwrap();
                let actual = run_every_way(&program, &values, rows, width);
                for (row, (input, result)) in values.chunks(width).zip(actual.chunks(width)).enumerate() {
                    let expected = softmax_oracle(input);
                    for (column, (a, e)) in result.iter().zip(&expected).enumerate() {
                        let distance = ulps32(*a, *e);
                        assert!(distance <= 1, "width {width} kind {kind} ({row},{column}): {a:e} vs {e:e}");
                        elements += 1;
                        inexact += usize::from(distance != 0);
                    }
                    let total: f64 = result.iter().map(|v| f64::from(*v)).sum();
                    assert!((total - 1.0).abs() < width as f64 * 1e-7, "total {total}");
                    // Probability follows its logit.
                    for i in 1..width {
                        assert!(!(input[i - 1] < input[i] && result[i - 1] > result[i]), "{input:?}");
                    }
                }
            }
        }
    }
    // Almost every result is the correctly rounded one, not merely near it.
    assert!(inexact * 1000 < elements, "{inexact} of {elements} differ from the correctly rounded result");
}

#[test]
fn softmax_special_rows_share_a_matrix_without_contaminating_each_other() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let (nan, inf, ninf, small) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(1));
    let rows: [[f32; 5]; 8] = [
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [nan, 2.0, 3.0, 4.0, 5.0],
        [1.0, 2.0, 3.0, 4.0, nan],
        [inf, 2.0, inf, 4.0, inf],
        [inf, nan, 1.0, ninf, 0.0],
        [ninf, ninf, ninf, ninf, ninf],
        [ninf, 1.0, ninf, ninf, ninf],
        [f32::MAX, -f32::MAX, small, -small, 0.0],
    ];
    let values: Vec<f32> = rows.iter().flatten().copied().collect();
    let shape = Shape::Matrix(8, 5);
    let program = Expr::slot(0, shape, domain).unwrap().softmax().unwrap().compile().unwrap();
    let actual = run_every_way(&program, &values, 8, 5);
    for (input, result) in rows.iter().zip(actual.chunks(5)) {
        for (a, e) in result.iter().zip(softmax_oracle(input)) {
            assert_eq!(ulps32(*a, e), 0, "{input:?}: {a:e} vs {e:e}");
        }
    }
}

#[test]
fn zero_strides_and_gaps_repeat_exactly_what_they_address() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 20);
    let base: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
    let owner = Tensor::from_storage(Arc::new(Vector(bytes_of(&base))), Shape::Matrix(3, 4), 0, [16, 4]).unwrap();
    // Every row the same row; every column the same column; one element repeated everywhere.
    let cases: [(Shape, usize, [usize; 2], Vec<f32>); 3] = [
        (Shape::Matrix(5, 4), 16, [0, 4], (0..5).flat_map(|_| base[4..8].to_vec()).collect()),
        (Shape::Matrix(3, 6), 4, [16, 0], (0..3).flat_map(|r| [base[r * 4 + 1]; 6]).collect()),
        (Shape::Matrix(3, 3), 8, [0, 0], vec![base[2]; 9]),
    ];
    for (shape, offset, strides, logical) in cases {
        let view = Tensor::from_storage(owner.owner.clone(), shape, offset, strides).unwrap();
        let (rows, cols) = shape.dims();
        let x = Expr::slot(0, shape, domain.clone()).unwrap();
        for isa in strict_isas() {
            let run = |program: &Program| {
                let mut out = vec![0u8; program.output_shape().elements().unwrap() * 4];
                program.run_with(&[view.borrow()], &mut out, &budget, isa, CHUNK).unwrap();
                floats(&out)
            };
            let softmax = run(&x.softmax().unwrap().compile().unwrap());
            let normalized = run(&x.normalize(1e-5, true).unwrap().compile().unwrap());
            let sums = run(&x.sum_rows().unwrap().compile().unwrap());
            for (row, input) in logical.chunks(cols).enumerate() {
                let (a, b) = (&softmax[row * cols..][..cols], &normalized[row * cols..][..cols]);
                for (x, y) in a.iter().zip(softmax_oracle(input)) {
                    assert!(ulps32(*x, y) <= 1);
                }
                for (x, y) in b.iter().zip(normalize_oracle(input, 1e-5, true)) {
                    assert!(ulps32(*x, y) <= 1);
                }
                assert_eq!(sums[row], input.iter().fold(0.0f32, |s, v| s + v));
            }
            assert_eq!(rows, logical.len() / cols);
        }
    }
    assert_eq!(budget.used(), 0);
}

#[test]
fn normalization_stays_near_the_oracle_in_every_layout() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let mut rng = Rng(0xfeed_face_cafe_beef);
    for width in WIDTHS {
        for rows in [1, 3, 8] {
            for kind in 0..FAMILIES {
                for (epsilon, center) in [(1e-5, true), (1e-5, false), (1e-300, true), (4.0, false), (1e30, true)] {
                    let values: Vec<f32> = (0..rows).flat_map(|_| rng.row(width, kind)).collect();
                    let shape = Shape::Matrix(rows, width);
                    let program = Expr::slot(0, shape, domain.clone())
                        .unwrap()
                        .normalize(epsilon, center)
                        .unwrap()
                        .compile()
                        .unwrap();
                    let actual = run_every_way(&program, &values, rows, width);
                    for (input, result) in values.chunks(width).zip(actual.chunks(width)) {
                        let expected = normalize_oracle(input, epsilon, center);
                        for (a, e) in result.iter().zip(&expected) {
                            // f64 statistics: within an f32 ulp, or within f64 cancellation error
                            // of the row's scale where the true mean nearly vanished.
                            let close = (f64::from(*a) - f64::from(*e)).abs() < 1e-9;
                            assert!(
                                ulps32(*a, *e) <= 1 || close,
                                "width {width} kind {kind} eps {epsilon} center {center}: {a:e} vs {e:e}"
                            );
                            assert!(a.is_finite(), "bounded output for finite input: {input:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn normalization_special_cases_are_exact() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let run = |values: &[f32], rows: usize, cols: usize, epsilon: f64, center: bool| {
        let shape = Shape::Matrix(rows, cols);
        let program =
            Expr::slot(0, shape, domain.clone()).unwrap().normalize(epsilon, center).unwrap().compile().unwrap();
        run_every_way(&program, values, rows, cols)
    };
    // Zero variance: a centered constant is exactly zero, positive; RMS of zeros keeps zero's sign.
    assert_eq!(run(&[7.5; 9], 1, 9, 1e-5, true).iter().map(|v| v.to_bits()).sum::<u32>(), 0);
    assert_eq!(
        run(&[0.0, -0.0, 0.0], 1, 3, 1e-5, false).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0, (-0.0f32).to_bits(), 0]
    );
    // Without centering, the epsilon alone bounds a tiny row, and the denominator is exactly this.
    let tiny = run(&[1e-30, -1e-30], 1, 2, 1.0, false);
    assert_eq!(tiny, [1e-30, -1e-30]);
    // IEEE propagation of nonfinite inputs.
    let centered = run(&[1.0, f32::INFINITY, 2.0], 1, 3, 1e-5, true);
    assert!(all_one_nan(&centered));
    let rms = run(&[1.0, f32::INFINITY, -2.0], 1, 3, 1e-5, false);
    assert_eq!(rms[0].to_bits(), 0);
    assert!(all_one_nan(&rms[1..2]));
    assert_eq!(rms[2].to_bits(), (-0.0f32).to_bits());
    assert!(all_one_nan(&run(&[1.0, f32::NAN, 2.0], 1, 3, 1e-5, true)));
    // A NaN row does not reach the next row.
    let two = run(&[f32::NAN, 1.0, 3.0, 1.0], 2, 2, 3.0, true);
    assert!(all_one_nan(&two[..2]));
    assert_eq!(&two[2..], [0.5, -0.5]);
    // Rejected before any graph exists.
    let x = Expr::slot(0, Shape::Matrix(1, 1), domain.clone()).unwrap();
    for epsilon in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(x.normalize(epsilon, true).is_err(), "{epsilon}");
    }
    assert!(x.normalize(f64::MIN_POSITIVE / 8.0, true).is_ok(), "a subnormal epsilon is positive");
}

#[test]
fn row_sums_are_ordered_across_group_boundaries_and_layouts() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let mut rng = Rng(0x7777_1234_dead_0001);
    for rows in [1, 2, 7, 8, 9, 15, 16, 17, 64] {
        for width in [0, 1, 2, 3, 8, 33, 129] {
            for kind in 0..FAMILIES {
                let values: Vec<f32> = (0..rows).flat_map(|_| rng.row(width, kind)).collect();
                let shape = Shape::Matrix(rows, width);
                let program = Expr::slot(0, shape, domain.clone()).unwrap().sum_rows().unwrap().compile().unwrap();
                let actual = run_every_way(&program, &values, rows, width);
                for row in 0..rows {
                    let expected = (0..width).fold(0.0f32, |sum, col| sum + values[row * width + col]);
                    assert_eq!(actual[row].to_bits(), expected.to_bits(), "{rows}x{width} kind {kind} row {row}");
                }
            }
        }
    }
    // Order is observable: these only cancel when added left to right.
    let (big, one) = (16_777_216.0f32, 1.0f32);
    let values = [big, one, one, -big, -big, one, one, big];
    let program = Expr::slot(0, Shape::Matrix(2, 4), domain).unwrap().sum_rows().unwrap().compile().unwrap();
    assert_eq!(run_every_way(&program, &values, 2, 4), [0.0, 2.0]);
}

/// What a row reduces to, by rules written apart from the kernels': whole-row scans and a stable
/// sort, with the log of a sum of exponentials from the host's `exp` and `ln_1p` in f64.
fn reduce_oracle(operation: Reduce, row: &[f32]) -> Vec<f64> {
    let nan = row.iter().position(|v| v.is_nan());
    let greatest = row.iter().copied().max_by(f32::total_cmp).unwrap();
    let least = row.iter().copied().min_by(f32::total_cmp).unwrap();
    let first = |wanted: f32| row.iter().position(|v| *v == wanted).unwrap() as f64;
    match operation {
        Reduce::Max => vec![nan.map_or(f64::from(greatest), |_| f64::NAN)],
        Reduce::Min => vec![nan.map_or(f64::from(least), |_| f64::NAN)],
        Reduce::Mean => vec![f64::from(row.iter().fold(0.0f32, |sum, v| sum + v) / row.len() as f32)],
        Reduce::ArgMax => vec![nan.map_or_else(|| first(greatest), |at| at as f64)],
        Reduce::ArgMin => vec![nan.map_or_else(|| first(least), |at| at as f64)],
        Reduce::LogSumExp => {
            if nan.is_some() || greatest.is_infinite() {
                return vec![nan.map_or(f64::from(greatest), |_| f64::NAN)];
            }
            // Everything but one greatest element, so that element's own term is exactly one.
            let at = row.iter().position(|v| *v == greatest).unwrap();
            let most = f64::from(greatest);
            let rest: f64 =
                row.iter().enumerate().filter(|(i, _)| *i != at).map(|(_, v)| (f64::from(*v) - most).exp()).sum();
            vec![most + rest.ln_1p()]
        }
        Reduce::Top(count) => {
            let mut sorted = row.to_vec();
            // Stable, so NaNs and equal numbers keep their column order.
            sorted.sort_by(|a, b| match (a.is_nan(), b.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (false, false) => b.partial_cmp(a).unwrap(),
            });
            sorted[..count].iter().map(|v| f64::from(*v)).collect()
        }
    }
}
/// Whether `actual` is what the oracle gives: to the bit but for a log of a sum of exponentials, which
/// is within an f32 ulp of the oracle's and a few f64 ulps of the row's greatest element.
fn reduced_as(operation: Reduce, actual: f32, expected: f64, row: &[f32]) -> bool {
    if expected.is_nan() {
        return all_one_nan(&[actual]);
    }
    #[allow(clippy::cast_possible_truncation)]
    let narrow = expected as f32;
    if operation != Reduce::LogSumExp || narrow.is_infinite() {
        return actual.to_bits() == narrow.to_bits();
    }
    let most = row.iter().fold(0.0f64, |most, v| most.max(f64::from(v.abs())));
    let ulp = f64::from(f32::from_bits(narrow.abs().to_bits() + 1)) - f64::from(narrow.abs());
    (f64::from(actual) - expected).abs() <= ulp * 0.500_001 + (most + 1.0) * 8.0 * f64::EPSILON
}

#[test]
fn row_reductions_match_their_oracles_in_every_layout_and_by_every_path() {
    let domain = Domain::new(1 << 12, 1 << 16);
    let budget = Budget::new(1 << 20);
    let mut rng = Rng(0x5eed_0f0f_1234_4321);
    for rows in [1, 2, 9] {
        for width in [1, 2, 3, 4, 5, 7, 8, 9, 17, 33, 65] {
            // Each family alone, then with a NaN, an infinity of either sign and zeros of both set in.
            for kind in 0..FAMILIES * 2 {
                let mut values: Vec<f32> = (0..rows).flat_map(|_| rng.row(width, kind % FAMILIES)).collect();
                if kind >= FAMILIES {
                    for (nth, special) in
                        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, f32::NAN].iter().enumerate()
                    {
                        // A different few of them in each row, and none in the last.
                        let (row, col) = ((rng.next() as usize) % rows, (rng.next() as usize) % width);
                        if row + 1 < rows || rows == 1 && nth % 2 == kind % 2 {
                            values[row * width + col] = *special;
                        }
                    }
                }
                let counts = [1, width.min(3), width];
                let tops = counts.iter().map(|count| Reduce::Top(*count));
                for operation in Reduce::PLAIN.into_iter().chain(tops) {
                    let x = Expr::slot(0, Shape::Matrix(rows, width), domain.clone()).unwrap();
                    let program = x.reduce(operation).unwrap().compile().unwrap();
                    let kept = operation.width();
                    assert_eq!(program.output_shape(), Shape::Matrix(rows, kept));
                    let actual = run_every_way(&program, &values, rows, width);
                    let label = format!("{operation:?} {rows}x{width} kind {kind}");
                    for (row, input) in values.chunks(width).enumerate() {
                        let expected = reduce_oracle(operation, input);
                        for (got, want) in actual[row * kept..][..kept].iter().zip(expected) {
                            assert!(
                                reduced_as(operation, *got, want, input),
                                "{label} row {row}: {got:e} for {want:e}"
                            );
                        }
                    }
                    // The kept route and the reference give the general path's bits.
                    let same = |other: &[f32]| other.iter().zip(&actual).all(|(a, b)| a.to_bits() == b.to_bits());
                    let input = laid_out(&values, rows, width, 1, false);
                    let mut out = vec![0x55u8; rows * kept * 4];
                    program.run_into(&[input.borrow()], &mut out, &budget).unwrap();
                    assert!(same(&floats(&out)), "{label} by its kept stages");
                    let reference = program.run_reference(&[input.borrow()], &budget).unwrap();
                    assert!(same(&floats(&reference.readback().unwrap())), "{label} by the reference");
                }
            }
        }
    }
    assert_eq!(budget.used(), 0);
}

#[test]
fn row_reductions_keep_their_rules_for_special_values_and_refuse_what_has_no_answer() {
    // Room for a row wider than f32 counts.
    let domain = Domain::with_limits(1 << 12, 1 << 12, Limits { elements: 1 << 25, work: 1 << 30 });
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let reduce = |operation: Reduce, row: &[f32]| {
        let x = Expr::slot(0, Shape::Matrix(1, row.len()), domain.clone()).unwrap();
        run_every_way(&x.reduce(operation).unwrap().compile().unwrap(), row, 1, row.len())
    };
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    // Of the two zeros the greatest is the positive and the least the negative, wherever they lie,
    // and the first of them is where either is.
    for row in [[0.0, -0.0], [-0.0, 0.0]] {
        assert_eq!(bits(&reduce(Reduce::Max, &row)), bits(&[0.0]));
        assert_eq!(bits(&reduce(Reduce::Min, &row)), bits(&[-0.0]));
        assert_eq!(reduce(Reduce::ArgMax, &row), [0.0]);
        assert_eq!(reduce(Reduce::ArgMin, &row), [0.0]);
        assert_eq!(bits(&reduce(Reduce::Top(2), &row)), bits(&row), "equal elements stay in column order");
    }
    // A NaN is the greatest and the least, and where the first of them is, is where both are.
    let row = [1.0, nan, 3.0, nan, -2.0];
    assert!(all_one_nan(&[reduce(Reduce::Max, &row)[0]]) && all_one_nan(&[reduce(Reduce::Min, &row)[0]]));
    assert!(all_one_nan(&[reduce(Reduce::Mean, &row)[0]]) && all_one_nan(&[reduce(Reduce::LogSumExp, &row)[0]]));
    assert_eq!(reduce(Reduce::ArgMax, &row), [1.0]);
    assert_eq!(reduce(Reduce::ArgMin, &row), [1.0]);
    let top = reduce(Reduce::Top(4), &row);
    assert!(all_one_nan(&top[..2]) && top[2..] == [3.0, 1.0]);
    // A NaN with its sign bit set is a NaN like any other, and the one NaN is what it gives.
    let row = [1.0, f32::from_bits(0xffc0_0001), 3.0];
    assert!(all_one_nan(&[reduce(Reduce::Max, &row)[0]]) && all_one_nan(&[reduce(Reduce::Min, &row)[0]]));
    assert!(all_one_nan(&[reduce(Reduce::Top(1), &row)[0]]) && all_one_nan(&[reduce(Reduce::LogSumExp, &row)[0]]));
    assert_eq!(reduce(Reduce::ArgMax, &row), [1.0]);
    assert_eq!(reduce(Reduce::ArgMin, &row), [1.0]);
    // Infinities are elements like any other, and opposite ones have no mean.
    let row = [-inf, 5.0, inf, 5.0, inf];
    assert_eq!(reduce(Reduce::Max, &row), [inf]);
    assert_eq!(reduce(Reduce::Min, &row), [-inf]);
    assert_eq!(reduce(Reduce::ArgMax, &row), [2.0]);
    assert_eq!(reduce(Reduce::ArgMin, &row), [0.0]);
    assert_eq!(reduce(Reduce::Top(5), &row), [inf, inf, 5.0, 5.0, -inf]);
    assert_eq!(reduce(Reduce::LogSumExp, &row), [inf]);
    assert!(all_one_nan(&[reduce(Reduce::Mean, &row)[0]]));
    assert_eq!(reduce(Reduce::LogSumExp, &[-inf, -inf]), [-inf]);
    assert_eq!(reduce(Reduce::LogSumExp, &[-inf, 2.5, -inf]), [2.5]);
    // One element is its own log of a sum, to the bit, and sums that would overflow or vanish do not.
    for value in [0.0, -0.0, 1.0e-40, -3.25, f32::MAX, f32::MIN] {
        assert_eq!(bits(&reduce(Reduce::LogSumExp, &[value])), bits(&[value + 0.0]));
    }
    let doubled = std::f64::consts::LN_2;
    #[allow(clippy::cast_possible_truncation)]
    for value in [1000.0f32, -1000.0, 3.0e38, -3.0e38, 0.0] {
        assert_eq!(reduce(Reduce::LogSumExp, &[value, value]), [(f64::from(value) + doubled) as f32]);
    }
    // A mean divides the ordered f32 sum once: these cancel only when added left to right.
    let big = 16_777_216.0f32;
    assert_eq!(reduce(Reduce::Mean, &[big, 1.0, 1.0, -big]), [0.0]);
    assert_eq!(reduce(Reduce::Mean, &[f32::MAX, f32::MAX]), [inf], "the sum overflows before it is divided");
    assert_eq!(reduce(Reduce::Mean, &[f32::MIN_POSITIVE / 2.0; 3]), [f32::MIN_POSITIVE / 2.0]);
    // What has no answer is refused when the graph is built, by name.
    let slot = |rows: usize, cols: usize| Expr::slot(0, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let refused = |graph: crate::Result<Expr>| graph.expect_err("refused").to_string();
    for operation in Reduce::PLAIN.into_iter().chain([Reduce::Top(1)]) {
        let message = refused(slot(3, 0).reduce(operation));
        assert!(message.contains(operation.name()) && message.contains("at least one column"), "{message}");
        assert!(slot(0, 3).reduce(operation).is_ok(), "no rows reduce to no rows");
    }
    for count in [0, 5, usize::MAX] {
        assert!(refused(slot(2, 4).reduce(Reduce::Top(count))).contains("from one to all"));
    }
    assert!(slot(2, 4).reduce(Reduce::Top(4)).is_ok());
    for operation in [Reduce::Mean, Reduce::ArgMax, Reduce::ArgMin] {
        let message = refused(slot(1, EXACT_COLUMNS + 1).reduce(operation));
        assert!(message.contains(operation.name()) && message.contains("16777216"), "{message}");
        assert!(slot(1, EXACT_COLUMNS).reduce(operation).is_ok());
    }
    for operation in [Reduce::Max, Reduce::Min, Reduce::LogSumExp, Reduce::Top(2)] {
        assert!(slot(1, EXACT_COLUMNS + 1).reduce(operation).is_ok(), "these count no columns");
    }
    // The shader has no row stage: it refuses a reduction rather than lower around it, even one of a
    // single column, whose result has its input's shape. The generated Luau has every reduction but the
    // one that takes an exponential, which it refuses by name.
    for operation in Reduce::PLAIN.into_iter().chain([Reduce::Top(1)]) {
        let program = slot(4, 1).reduce(operation).unwrap().compile().unwrap();
        let shader = program.shader_source("integer-exact");
        assert!(refused(shader.map(|_| slot(1, 1))).contains("elementwise"), "{operation:?}");
        let native = program.native_source();
        if operation == Reduce::LogSumExp {
            assert!(refused(native.map(|_| slot(1, 1))).contains("does not lower logSumExp"));
        } else {
            assert!(native.is_ok(), "{operation:?}");
        }
    }
}

#[test]
fn row_reductions_read_whole_rows_wherever_each_starts() {
    let base: Vec<f32> = (0..40).map(|i| ((i * 29) % 40) as f32 * 0.5 - 7.0).collect();
    let owner: Arc<dyn Storage> = Arc::new(Vector(bytes_of(&base)));
    let budget = Budget::new(1 << 16);
    // Rows apart, rows that overlap, one row over and over, rows end to end from an offset, and two far apart.
    for (rows, cols, offset, stride) in [(4, 6, 8, 40), (5, 8, 0, 8), (3, 7, 12, 0), (6, 5, 4, 20), (2, 12, 16, 96)] {
        let shape = Shape::Matrix(rows, cols);
        let view = Tensor::from_storage(owner.clone(), shape, offset, [stride, 4]).unwrap();
        let logical: Vec<f32> =
            (0..rows).flat_map(|row| base[(offset + row * stride) / 4..][..cols].to_vec()).collect();
        for operation in Reduce::PLAIN.into_iter().chain([Reduce::Top(cols.min(3))]) {
            let x = Expr::slot(0, shape, Domain::new(8, 8)).unwrap();
            let program = x.reduce(operation).unwrap().compile().unwrap();
            let expected = run_every_way(&program, &logical, rows, cols);
            let label = format!("{operation:?} {rows}x{cols} from {offset} every {stride}");
            let same = |out: &[u8]| floats(out).iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits());
            let mut out = vec![0x55u8; expected.len() * 4];
            program.run_into(&[view.borrow()], &mut out, &budget).unwrap();
            assert!(same(&out), "{label}");
            for isa in strict_isas() {
                out.fill(0x55);
                program.run_with(&[view.borrow()], &mut out, &budget, isa, CHUNK).unwrap();
                assert!(same(&out), "{label} on {isa:?}");
            }
        }
    }
}

#[test]
fn row_reductions_charge_nothing_and_count_their_work() {
    let values: Vec<f32> = (0..64).map(|i| (i * 37 % 64) as f32 * 0.25 - 3.0).collect();
    let (contiguous, spread) = (laid_out(&values, 8, 8, 1, false), laid_out(&values, 8, 8, 2, false));
    let turned = laid_out(&values, 8, 8, 1, true);
    for operation in Reduce::PLAIN.into_iter().chain([Reduce::Top(3)]) {
        let x = Expr::slot(0, Shape::Matrix(8, 8), Domain::new(1 << 12, 1 << 12)).unwrap();
        let program = x.reduce(operation).unwrap().compile().unwrap();
        let denied = Budget::new(0);
        let mut first = None;
        for input in [&contiguous, &spread, &turned] {
            let mut out = vec![0x55u8; 8 * operation.width() * 4];
            program.run_into(&[input.borrow()], &mut out, &denied).unwrap();
            assert_eq!(first.get_or_insert_with(|| out.clone()), &out, "{operation:?}");
        }
        assert_eq!((denied.peak(), denied.allocations()), (0, 0), "{operation:?}");
        // Each kept column reads the whole row once, and an exponential counts as a softmax's does.
        let work = 8 * operation.width() * 8 * if operation == Reduce::LogSumExp { 6 } else { 1 };
        let build = |work: usize| {
            let domain = Domain::with_limits(8, 8, Limits { elements: 1 << 12, work });
            Expr::slot(0, Shape::Matrix(8, 8), domain).unwrap().reduce(operation).unwrap().compile()
        };
        assert!(build(work).is_ok(), "{operation:?} at its work");
        let message = build(work - 1).expect_err("refused").to_string();
        assert!(message.contains("work budget"), "{message}");
    }
}

#[test]
fn zero_budget_runs_what_needs_no_scratch_and_refuses_what_does() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let values: Vec<f32> = (0..64).map(|i| i as f32 * 0.25).collect();
    let shape = Shape::Matrix(8, 8);
    let x = Expr::slot(0, shape, domain).unwrap();
    let (contiguous, spread) = (laid_out(&values, 8, 8, 1, false), laid_out(&values, 8, 8, 2, false));
    let denied = Budget::new(0);
    let mut out = vec![0x55u8; 64 * 4];
    for center in [true, false] {
        let program = x.normalize(1e-5, center).unwrap().compile().unwrap();
        program.run_into(&[contiguous.borrow()], &mut out, &denied).unwrap();
        assert!(program.run_into(&[spread.borrow()], &mut out, &denied).is_err(), "a spread row must be copied");
    }
    let sums = x.sum_rows().unwrap().compile().unwrap();
    for input in [&contiguous, &spread] {
        sums.run_into(&[input.borrow()], &mut out[..32], &denied).unwrap();
    }
    assert_eq!(denied.peak(), 0);
    // Softmax's scratch is exactly what it charges, and one byte less is refused before any write.
    let softmax = x.softmax().unwrap().compile().unwrap();
    let needed = crate::compute::reduction::softmax_scratch(8) * 8;
    let mut untouched = vec![0x55u8; 64 * 4];
    assert!(softmax.run_into(&[contiguous.borrow()], &mut untouched, &Budget::new(needed - 1)).is_err());
    assert!(untouched.iter().all(|byte| *byte == 0x55));
    let enough = Budget::new(needed);
    softmax.run_into(&[contiguous.borrow()], &mut untouched, &enough).unwrap();
    assert_eq!((enough.peak(), enough.used()), (needed, 0));
    let spread_needed = needed + 8 * 4;
    assert!(softmax.run_into(&[spread.borrow()], &mut untouched, &Budget::new(spread_needed - 1)).is_err());
    softmax.run_into(&[spread.borrow()], &mut untouched, &Budget::new(spread_needed)).unwrap();
}

#[test]
fn a_nan_of_either_sign_and_any_payload_poisons_softmax() {
    let domain = Domain::new(16, 16);
    let program = Expr::slot(0, Shape::Matrix(1, 5), domain).unwrap().softmax().unwrap().compile().unwrap();
    for bits in [0x7fc0_0000u32, 0xffc0_0000, 0x7f80_0001, 0xff80_0001, 0x7fff_ffff, 0xffff_ffff] {
        let values = [1.0, f32::from_bits(bits), 3.0, 4.0, 5.0];
        assert!(all_one_nan(&run_every_way(&program, &values, 1, 5)), "{bits:#x}");
    }
}

#[test]
fn softmax_scratch_pads_to_whole_vectors() {
    use crate::compute::reduction::softmax_scratch;
    assert_eq!([0, 1, 4, 5, 7, 8, 9].map(softmax_scratch), [0, 4, 4, 8, 8, 8, 12]);
}

/// Rows a whole number of bytes apart that is not a whole number of elements still address exactly
/// the bytes they say. Sums must not treat them as evenly spaced elements.
#[test]
fn row_strides_that_split_elements_read_the_addressed_bytes() {
    let domain = Domain::new(64, 64);
    let budget = Budget::new(1 << 16);
    let bytes: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37) | 0x40).collect();
    let tensor = Tensor::from_storage(Arc::new(Vector(bytes.clone())), Shape::Matrix(5, 3), 1, [6, 4]).unwrap();
    let element = |row: usize, col: usize| {
        let at = 1 + row * 6 + col * 4;
        f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    };
    let x = Expr::slot(0, Shape::Matrix(5, 3), domain).unwrap();
    let sums = floats(&x.sum_rows().unwrap().compile().unwrap().run(&[&tensor], &budget).unwrap().readback().unwrap());
    let normalized = floats(
        &x.normalize(1e-5, true).unwrap().compile().unwrap().run(&[&tensor], &budget).unwrap().readback().unwrap(),
    );
    for row in 0..5 {
        let logical = [element(row, 0), element(row, 1), element(row, 2)];
        assert_eq!(sums[row].to_bits(), (0..3).fold(0.0f32, |s, c| s + logical[c]).to_bits(), "{row}");
        for (a, e) in normalized[row * 3..][..3].iter().zip(normalize_oracle(&logical, 1e-5, true)) {
            assert!(ulps32(*a, e) <= 1, "{row}: {a:e} vs {e:e}");
        }
    }
}

/// Scratch stays charged for as long as it lives. A guard dropped early would still pass every
/// single-threaded check, so this makes concurrent runs race for exactly one stage's worth.
#[test]
fn row_scratch_stays_charged_while_other_threads_contend_for_the_budget() {
    let width = 1 << 16;
    let domain = Domain::new(64, 64);
    let values: Vec<f32> = (0..width).map(|i| (i % 97) as f32 * 0.25).collect();
    let input = laid_out(&values, 1, width, 1, false);
    let program = Expr::slot(0, Shape::Matrix(1, width), domain).unwrap().softmax().unwrap().compile().unwrap();
    let budget = Budget::new(crate::compute::reduction::softmax_scratch(width) * 8);
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let mut out = vec![0u8; width * 4];
                barrier.wait();
                for _ in 0..200 {
                    // Either it fails cleanly, or it succeeded alone with the whole budget.
                    let _ = program.run_into(&[input.borrow()], &mut out, &budget);
                }
            });
        }
    });
    assert_eq!(budget.used(), 0);
    assert!(budget.denials() > 0, "four threads never overlapped on one stage's budget");
    assert!(budget.peak() <= crate::compute::reduction::softmax_scratch(width) * 8);
}

fn ordered_product(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, fused: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                let (x, y) = (a[i * k + p], b[p * n + j]);
                sum = if fused { x.mul_add(y, sum) } else { sum + x * y };
            }
            out[i * n + j] = one_nan(sum);
        }
    }
    out
}

/// Groups of four rows across 24 columns about each of their bounds: 8 rows, other multiples of four,
/// 9 to 15 rows that keep groups of three, one to three rows left over from 16 up, and later passes;
/// then across many blocks, with none to 23 columns before them, and past the most rows.
const FOURS_WIDE: [(usize, usize, usize); 19] = [
    (8, 5, 48),
    (48, 7, 49),
    (52, 4, 48),
    (44, 9, 72),
    (12, 3, 50),
    (16, 300, 48),
    (8, 16, 67),
    (8, 1, 24),
    (12, 3, 40),
    (16, 7, 24),
    (17, 5, 24),
    (18, 9, 24),
    (19, 2, 56),
    (20, 300, 24),
    (13, 4, 24),
    (32, 256, 24),
    (26, 264, 40),
    (26, 264, 24),
    (25, 520, 24),
];

/// Factors held in registers, about each bound: the most deep for one, two and three vectors and one
/// deeper, the fewest rows and one fewer, a second pass a few deep, and a width not whole vectors.
const HELD: [(usize, usize, usize); 10] = [
    (8, 12, 8),
    (8, 13, 8),
    (9, 6, 16),
    (9, 7, 16),
    (10, 4, 24),
    (10, 5, 24),
    (7, 4, 8),
    (8, 260, 8),
    (40, 9, 8),
    (12, 3, 20),
];

/// One row whose width isn't whole vectors: one panel of up to nine vectors with a ragged last one, and
/// wider than that, two panels.
const RAGGED_ROW: [(usize, usize, usize); 8] =
    [(1, 64, 100), (1, 64, 73), (1, 64, 72), (1, 40, 9), (1, 3, 15), (1, 64, 150), (1, 300, 50), (1, 200, 81)];

/// Blocks of 32 columns in groups of three rows, about each of their bounds: the fewest rows, each
/// number left over from three, each depth with its products written out, depths counted eight, four and
/// one at a time, columns before the blocks, groups walked down a block in more than one stretch and
/// walked across blocks, and a later pass.
const BROAD: [(usize, usize, usize); 24] = [
    (2, 8, 32),
    (3, 8, 32),
    (4, 8, 32),
    (5, 8, 32),
    (7, 8, 32),
    (6, 4, 32),
    (10, 4, 64),
    (7, 16, 32),
    (8, 16, 64),
    (5, 9, 32),
    (4, 12, 64),
    (9, 23, 33),
    (10, 8, 63),
    (100, 8, 64),
    (79, 4, 96),
    (76, 16, 64),
    (8, 5, 96),
    (200, 8, 32),
    (64, 4, 64),
    (100, 16, 32),
    (32, 32, 32),
    (6, 300, 32),
    (5, 520, 64),
    (2, 1, 128),
];

/// One block of 16 columns walked down in groups of six rows and fewer: the fewest rows and one fewer,
/// each number of rows six leaves, depths counted eight, four and one at a time and past what the held
/// kernel takes, a later pass, and many groups.
const TALL: [(usize, usize, usize); 16] = [
    (6, 8, 16),
    (7, 7, 16),
    (7, 1, 16),
    (8, 7, 16),
    (9, 8, 16),
    (10, 9, 16),
    (11, 12, 16),
    (12, 16, 16),
    (13, 23, 16),
    (14, 7, 16),
    (15, 13, 16),
    (16, 16, 16),
    (19, 31, 16),
    (200, 8, 16),
    (7, 300, 16),
    (13, 520, 16),
];

/// Every boundary the kernels branch on, in each dimension: row groups, narrow and wide column
/// blocks, packing passes and column passes. Results must be the ordered triple loop's, to the bit.
#[test]
fn matmul_every_kernel_boundary_matches_the_ordered_triple_loop() {
    let domain = Domain::new(1 << 14, 1 << 14);
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let sign = |rng: &mut Rng| {
        let u = rng.unit();
        (u * 2.0 - 1.0) * 1.000_001
    };
    let shapes = [1usize, 2, 3, 4, 5, 6, 7, 11, 12, 13]
        .into_iter()
        .flat_map(|m| [1usize, 2, 3, 4, 5, 127, 128, 129].map(|k| (m, k)))
        .flat_map(|(m, k)| [2usize, 3, 4, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33].map(|n| (m, k, n)))
        .chain([
            // One row in panels of every width, up to the most elements of `b` they read, and past it.
            (1, 70, 64),
            (1, 3, 200),
            (1, 40, 96),
            (1, 128, 128),
            (1, 129, 128),
            // Strips of four groups or more, a few products deep.
            (24, 4, 32),
            (25, 8, 33),
            (31, 16, 17),
            (37, 8, 48),
            // and with a partial strip of more than eight columns, whose last row ends `b`.
            (37, 8, 29),
            (49, 4, 13),
            (43, 16, 45),
            // Eight columns past a strip: the last 24 in groups of three rows, after whole strips, and
            // a whole pass deep.
            (7, 5, 40),
            (8, 33, 56),
            (11, 200, 40),
            (12, 256, 24),
            (6, 64, 24),
            (27, 4, 24),
            (25, 5, 24),
            (25, 4, 17),
            (27, 8, 35),
            (26, 8, 23),
            (26, 8, 40),
            (31, 8, 56),
            // Sizes with loops compiled for them, and their neighbours.
            (8, 8, 8),
            (8, 8, 7),
            (8, 7, 8),
            (7, 8, 8),
            (7, 3, 255),
            (7, 3, 256),
            (7, 3, 257),
            (7, 130, 272),
            (7, 300, 513),
            (2, 3, 513),
            // Around where a product stops reading `b` in place: at any number of rows, and at few.
            (9, 64, 128),
            (9, 64, 129),
            (7, 160, 256),
            (7, 160, 257),
            (192, 128, 64),
            (193, 128, 65),
            // Around the longest inner pass, the narrowest column pass and where a pass starts to widen.
            (7, 255, 97),
            (13, 256, 95),
            (7, 256, 96),
            (8, 257, 97),
            (6, 257, 112),
            (7, 513, 193),
            (7, 95, 257),
            (7, 96, 256),
            (7, 97, 273),
            (9, 200, 129),
            (1, 4097, 3),
            (1, 5, 257),
        ])
        .chain(FOURS_WIDE)
        .chain(HELD)
        .chain(RAGGED_ROW)
        .chain(BROAD)
        .chain(TALL);
    let budget = Budget::new(1 << 24);
    for (m, k, n) in shapes {
        let a: Vec<f32> = (0..m * k).map(|_| sign(&mut rng)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| sign(&mut rng)).collect();
        let (ta, tb) = (laid_out(&a, m, k, 1, false), laid_out(&b, k, n, 1, false));
        let x = Expr::slot(0, ta.shape(), domain.clone()).unwrap();
        let y = Expr::slot(1, tb.shape(), domain.clone()).unwrap();
        let strict = ordered_product(&a, &b, m, k, n, false);
        let program = x.matmul(&y).unwrap().compile().unwrap();
        for isa in strict_isas() {
            let mut out = vec![0x55u8; m * n * 4];
            program.run_with(&[ta.borrow(), tb.borrow()], &mut out, &budget, isa, CHUNK).unwrap();
            same_bits(&out, &strict, &format!("{m}x{k}x{n} {isa:?}"));
        }
        // And by the route or the plan a lone product keeps, where it keeps one.
        let mut out = vec![0x55u8; m * n * 4];
        program.run_into(&[ta.borrow(), tb.borrow()], &mut out, &budget).unwrap();
        same_bits(&out, &strict, &format!("{m}x{k}x{n} as the host runs it"));
        if Isa::Fma.available() {
            let fused = ordered_product(&a, &b, m, k, n, true);
            let program = x.matmul(&y).unwrap().compile_with(Numeric::Fast).unwrap();
            let mut out = vec![0x55u8; m * n * 4];
            program.run_with(&[ta.borrow(), tb.borrow()], &mut out, &budget, Isa::Fma, CHUNK).unwrap();
            same_bits(&out, &fused, &format!("fused {m}x{k}x{n}"));
            let mut out = vec![0x55u8; m * n * 4];
            program.run_into(&[ta.borrow(), tb.borrow()], &mut out, &budget).unwrap();
            same_bits(&out, &fused, &format!("fused {m}x{k}x{n} as the host runs it"));
        }
    }
    assert_eq!(budget.used(), 0);
}
/// Refuses `out` unless its elements are `want`'s to the bit.
fn same_bits(out: &[u8], want: &[f32], label: &str) {
    for (i, (p, q)) in floats(out).iter().zip(want).enumerate() {
        assert_eq!(p.to_bits(), q.to_bits(), "{label} element {i}");
    }
}

/// Padding lanes hold zeros that meet whatever `a` holds, so a NaN or infinity in `a` makes NaN in
/// a discarded lane. It must stay discarded, and a stale output element must not survive.
#[test]
fn matmul_remainder_padding_never_reaches_a_real_element() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 20);
    for (m, k, n) in [(7, 5, 9), (7, 5, 3), (13, 3, 25), (2, 3, 3), (6, 129, 17), (3, 4, 2)] {
        let a = vec![f32::INFINITY; m * k];
        let b = vec![0.0f32; k * n];
        let finite = vec![1.0f32; m * k];
        let weights: Vec<f32> = (0..k * n).map(|i| i as f32).collect();
        let (ta, tb) = (laid_out(&a, m, k, 1, false), laid_out(&b, k, n, 1, false));
        let (fa, fb) = (laid_out(&finite, m, k, 1, false), laid_out(&weights, k, n, 1, false));
        let x = Expr::slot(0, ta.shape(), domain.clone()).unwrap();
        let p = x.matmul(&Expr::slot(1, tb.shape(), domain.clone()).unwrap()).unwrap().compile().unwrap();
        let mut out = vec![0x55u8; m * n * 4];
        // An infinity times a real zero is a real NaN.
        p.run_into(&[ta.borrow(), tb.borrow()], &mut out, &budget).unwrap();
        assert!(all_one_nan(&floats(&out)), "{m}x{k}x{n}");
        // Infinite scales against nonzero weights never see the padding's zeros as output.
        let mut ones = vec![0x55u8; m * n * 4];
        p.run_into(&[fa.borrow(), fb.borrow()], &mut ones, &budget).unwrap();
        assert!(floats(&ones).iter().all(|v| v.is_finite()), "{m}x{k}x{n}");
    }
}

/// The elements of a strided parent are the only ones its views may reach. Byte intervals would allow
/// every rejection below.
#[test]
fn views_are_element_capabilities_not_byte_intervals() {
    let base: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let owner: Arc<dyn Storage> = Arc::new(Vector(bytes_of(&base)));
    // Every second element of a 2x12 block: rows 48 bytes apart, columns 8 apart, 6 columns.
    let gapped = Tensor::from_storage(owner.clone(), Shape::Matrix(2, 6), 0, [48, 8]).unwrap();
    let matrix = |r, c| Shape::Matrix(r, c);

    // Inside the parent's elements: subsets, reorderings, and repeats of them.
    for (shape, offset, strides, expected) in [
        (matrix(1, 3), 8, [0, 8], vec![2.0, 4.0, 6.0]),
        (matrix(2, 2), 0, [48, 16], vec![0.0, 4.0, 12.0, 16.0]),
        (matrix(3, 2), 0, [8, 48], vec![0.0, 12.0, 2.0, 14.0, 4.0, 16.0]),
        (matrix(2, 2), 8, [0, 0], vec![2.0; 4]),
        (matrix(4, 1), 48, [8, 0], vec![12.0, 14.0, 16.0, 18.0]),
    ] {
        let view = gapped.view(shape, offset, strides).unwrap();
        assert_eq!(floats(&view.readback().unwrap()), expected, "{shape:?} {offset} {strides:?}");
    }
    // Refused though every byte is inside the parent's interval: gaps, split elements, widening.
    for (shape, offset, strides, what) in [
        (matrix(1, 3), 0, [0, 4], "adjacent elements span a gap"),
        (matrix(1, 1), 4, [0, 0], "a single element in a gap"),
        (matrix(1, 1), 2, [0, 0], "bytes across two elements"),
        (matrix(1, 1), 48 + 4, [0, 0], "a gap in the second row"),
        (matrix(2, 1), 0, [44, 0], "a row stride landing in a gap"),
        (matrix(1, 2), 88, [0, 8], "running past the last element"),
        (matrix(2, 1), 40, [4, 0], "a row stride from the last element of a row into a gap"),
    ] {
        assert!(gapped.view(shape, offset, strides).is_err(), "{what}");
    }

    // A child can never recover what its own parent gave up.
    let row = gapped.view(matrix(1, 3), 8, [0, 8]).unwrap();
    assert!(row.view(matrix(1, 1), 24, [0, 0]).is_err(), "past the row");
    assert!(row.view(matrix(1, 2), 0, [0, 4]).is_err(), "into a gap");
    assert_eq!(floats(&row.view(matrix(1, 1), 16, [0, 0]).unwrap().readback().unwrap()), [6.0]);

    // A contiguous parent: any whole-element walk inside it, but not across its elements.
    let whole = Tensor::from_storage(owner.clone(), matrix(4, 6), 0, [24, 4]).unwrap();
    assert!(whole.view(matrix(2, 6), 24, [24, 4]).is_ok());
    assert!(whole.view(matrix(6, 4), 0, [4, 24]).is_ok(), "transposed");
    assert!(whole.view(matrix(1, 1), 1, [0, 0]).is_err(), "unaligned");
    assert!(whole.view(matrix(2, 2), 4, [6, 4]).is_err(), "row stride splits elements");
    assert!(whole.view(matrix(1, 2), 92, [0, 4]).is_err(), "past the end");

    // A repeated row addresses only that row.
    let repeated = Tensor::from_storage(owner.clone(), matrix(5, 3), 0, [0, 4]).unwrap();
    assert!(repeated.view(matrix(2, 3), 0, [0, 4]).is_ok());
    assert!(repeated.view(matrix(1, 1), 12, [0, 0]).is_err(), "the next row was never granted");
    // A transposed parent's elements, addressed along its own walk.
    let transposed = Tensor::from_storage(owner.clone(), matrix(3, 2), 0, [8, 48]).unwrap();
    assert!(transposed.view(matrix(1, 2), 8, [0, 48]).is_ok());
    assert!(transposed.view(matrix(1, 2), 4, [0, 48]).is_err());

    // Steps that collide have no one reading of an address: only the parent itself re-derives.
    let colliding = Tensor::from_storage(owner.clone(), matrix(3, 3), 0, [8, 4]).unwrap();
    assert!(colliding.view(matrix(3, 3), 0, [8, 4]).is_ok());
    assert!(colliding.view(matrix(1, 1), 0, [0, 0]).is_err());
    let overlapping = Tensor::from_storage(owner.clone(), matrix(1, 3), 0, [0, 2]).unwrap();
    assert!(overlapping.view(matrix(1, 1), 2, [0, 0]).is_err());

    // An empty view grants nothing, wherever it says it is, as long as it stays in bounds.
    assert!(gapped.view(matrix(0, 3), 4, [0, 4]).is_ok());
    let empty = gapped.view(matrix(0, 3), 4, [0, 4]).unwrap();
    assert!(empty.view(matrix(1, 1), 0, [0, 0]).is_err(), "an empty parent has no elements");
    // The host's entry stays free to describe any bytes: it is the trusted root.
    assert!(Tensor::from_storage(owner, matrix(1, 1), 2, [0, 0]).is_ok());
}

fn prepared_shapes() -> Vec<(usize, usize, usize)> {
    let mut shapes = vec![(7, 3, 2), (7, 129, 17), (13, 300, 33), (7, 130, 257), (64, 128, 128), (9, 5, 513)];
    for m in [2, 3, 8, 15, 16, 17, 31, 32, 33, 40, 48, 49] {
        for k in [1, 2, 127, 128, 129, 300] {
            shapes.push((m, k, 1));
        }
    }
    for m in [2, 6, 7, 12, 13] {
        for n in [2, 8, 9, 16, 17, 25] {
            shapes.push((m, 129, n));
        }
    }
    shapes
}

/// Packed weights are an optimization and nothing else: the same bits, in both modes, on every
/// instantiation and from any layout of the weights.
#[test]
fn prepared_weights_change_no_bit_in_any_mode_or_layout() {
    let domain = Domain::new(1 << 14, 1 << 14);
    let mut rng = Rng(0x1357_9bdf_0246_8ace);
    let mut value = move || (rng.unit() * 2.0 - 1.0) * 1.000_001;
    let budget = Budget::new(1 << 26);
    let isas: Vec<Isa> = strict_isas();
    for (m, k, n) in prepared_shapes() {
        let a: Vec<f32> = (0..m * k).map(|_| value()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| value()).collect();
        let (x, y) = (
            Expr::slot(0, Shape::Matrix(m, k), domain.clone()).unwrap(),
            Expr::slot(1, Shape::Matrix(k, n), domain.clone()).unwrap(),
        );
        let (strict, fused) = (ordered_product(&a, &b, m, k, n, false), ordered_product(&a, &b, m, k, n, true));
        for (spacing, transposed) in [(1, false), (2, true)] {
            let (ta, tb) = (laid_out(&a, m, k, spacing, transposed), laid_out(&b, k, n, spacing, transposed));
            let (pa, pb) = if n == 1 {
                (ta.prepare_left(&budget).unwrap(), tb.clone())
            } else {
                (ta.clone(), tb.prepare_right(&budget).unwrap())
            };
            assert!(pa.prepared_bytes() + pb.prepared_bytes() > 0);
            assert!(ta.shares_storage(&pa) && tb.shares_storage(&pb), "no copy of the elements");
            let views = [pa.borrow(), pb.borrow()];
            let program = x.matmul(&y).unwrap().compile().unwrap();
            for isa in &isas {
                let denied = Budget::new(if spacing == 1 { 0 } else { (m * k + k * n) * 4 });
                let mut out = vec![0x55u8; m * n * 4];
                program.run_with(&views, &mut out, &denied, *isa, CHUNK).unwrap();
                for (i, (p, q)) in floats(&out).iter().zip(&strict).enumerate() {
                    assert_eq!(p.to_bits(), q.to_bits(), "{m}x{k}x{n} {spacing} {isa:?} element {i}");
                }
            }
            if Isa::Fma.available() {
                let program = x.matmul(&y).unwrap().compile_with(Numeric::Fast).unwrap();
                let mut out = vec![0x55u8; m * n * 4];
                program.run_with(&views, &mut out, &budget, Isa::Fma, CHUNK).unwrap();
                for (i, (p, q)) in floats(&out).iter().zip(&fused).enumerate() {
                    assert_eq!(p.to_bits(), q.to_bits(), "fused {m}x{k}x{n} {spacing} element {i}");
                }
            }
        }
    }
    assert_eq!(budget.used(), 0, "the last tensor sharing a packing releases its charge");
}

#[test]
fn prepared_weights_are_charged_while_they_live_and_refused_past_the_budget() {
    let domain = Domain::new(64, 64);
    let setup = Budget::new(1 << 24);
    let (m, k, n) = (16, 300, 200);
    let bytes: Vec<u8> = (0..k * n).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let weights = Tensor::import(&bytes, Shape::Matrix(k, n), &setup).unwrap();
    let left = Tensor::import(&vec![1u8; m * k * 4], Shape::Matrix(m, k), &setup).unwrap();
    let held = setup.used();

    // The exact size is refused one byte short, cleanly, and the charge is exact when it fits.
    let size = crate::compute::kernels::prepared_right_elements(k, n) * 4;
    let tight = Budget::new(size - 1);
    assert!(weights.prepare_right(&tight).is_err());
    assert_eq!(tight.used(), 0);
    let budget = Budget::new(size);
    let prepared = weights.prepare_right(&budget).unwrap();
    assert_eq!((budget.used(), prepared.prepared_bytes()), (size, size));

    // Packing's scratch is what preparation saves: the product needs no budget beyond it, while
    // the same product without it does. Derived views give the packing up and pay again.
    let program = Expr::slot(0, left.shape(), domain.clone())
        .unwrap()
        .matmul(&Expr::slot(1, weights.shape(), domain).unwrap())
        .unwrap()
        .compile()
        .unwrap();
    let mut out = vec![0u8; m * n * 4];
    program.run_into(&[left.borrow(), prepared.borrow()], &mut out, &Budget::new(0)).unwrap();
    assert!(program.run_into(&[left.borrow(), weights.borrow()], &mut out, &Budget::new(0)).is_err());
    let derived = prepared.view(prepared.shape(), 0, [n * 4, 4]).unwrap();
    assert_eq!(derived.prepared_bytes(), 0);
    assert!(program.run_into(&[left.borrow(), derived.borrow()], &mut out, &Budget::new(0)).is_err());

    // A clone shares the packing; it stays charged until the last holder drops, and no longer.
    let clone = prepared.clone();
    drop(prepared);
    assert_eq!(budget.used(), size);
    program.run_into(&[left.borrow(), clone.borrow()], &mut out, &Budget::new(0)).unwrap();
    drop(clone);
    drop(derived);
    assert_eq!(budget.used(), 0);

    // A packing for the other side, or a product with a shape it doesn't serve, costs what a plain
    // operand costs and gives the same bits.
    let wrong_side = weights.prepare_left(&setup).unwrap();
    let mut plain = vec![0u8; m * n * 4];
    program.run_into(&[left.borrow(), weights.borrow()], &mut plain, &setup).unwrap();
    program.run_into(&[left.borrow(), wrong_side.borrow()], &mut out, &setup).unwrap();
    assert_eq!(out, plain);
    drop(wrong_side);
    assert_eq!(setup.used(), held);
}

/// One program and one packing shared by threads, under one budget, with every result checked.
#[test]
fn prepared_weights_serve_concurrent_runs() {
    let domain = Domain::new(64, 64);
    let budget = Budget::new(1 << 24);
    let (m, k) = (48, 129);
    let a: Vec<f32> = (0..m * k).map(|i| (i % 19) as f32 * 0.25 - 2.0).collect();
    let b: Vec<f32> = (0..k).map(|i| (i % 7) as f32 * 0.5 - 1.5).collect();
    let (ta, tb) = (laid_out(&a, m, k, 1, false), laid_out(&b, k, 1, 1, false));
    let prepared = ta.prepare_left(&budget).unwrap();
    let program = Expr::slot(0, ta.shape(), domain.clone())
        .unwrap()
        .matmul(&Expr::slot(1, tb.shape(), domain).unwrap())
        .unwrap()
        .compile()
        .unwrap();
    let expected = ordered_product(&a, &b, m, k, 1, false);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..200 {
                    let mut out = vec![0x55u8; m * 4];
                    program.run_into(&[prepared.borrow(), tb.borrow()], &mut out, &budget).unwrap();
                    assert_eq!(floats(&out), expected);
                }
            });
        }
    });
    drop(prepared);
    assert_eq!(budget.used(), 0);
}

/// Valid views with no elements, over storage they cannot index into: every stride here would
/// land outside it, and none of it may be read. The second owner has bytes the view never names.
fn empty_views(rows: usize, cols: usize) -> Vec<Tensor> {
    let shape = Shape::Matrix(rows, cols);
    let mut views = Vec::new();
    for strides in [[0, 0], [0, 4], [4, 0], [8, 4], [7, 3], [1000, 1], [usize::MAX, usize::MAX]] {
        for (bytes, offset) in [(0, 0), (16, 8), (16, 16)] {
            let owner = Arc::new(Vector(vec![0x55; bytes]));
            views.push(Tensor::from_storage(owner, shape, offset, strides).unwrap());
        }
    }
    views
}

fn assert_positive_zeros(out: &[u8], context: &str) {
    assert!(out.iter().all(|byte| *byte == 0), "{context}: {out:?}");
}

#[test]
fn zero_width_row_sums_read_nothing_at_the_kernel() {
    for isa in strict_isas() {
        for rows in [0, 1, 2, 7, 8, 9, 17] {
            for stride in [0, 1, 2, 1000] {
                let mut out = vec![[0x55; 4]; rows];
                crate::compute::reduction::sum_rows(&[], stride, 0, &mut out, isa);
                assert!(out.iter().all(|sum| *sum == [0; 4]), "{isa:?} {rows} rows, stride {stride}");
            }
        }
    }
}

#[test]
fn empty_inputs_spend_nothing_and_answer_identically_every_way() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let exhausted = Budget::new(0);
    let funded = Budget::new(1 << 16);
    for (rows, cols) in [(2, 0), (9, 0), (17, 0), (0, 3), (0, 0), (1, 0), (0, 1)] {
        let x = Expr::slot(0, Shape::Matrix(rows, cols), domain.clone()).unwrap();
        let sum = x.sum_rows().unwrap();
        let programs = [
            sum.compile().unwrap(),
            sum.compile_with(Numeric::Fast).unwrap(),
            x.relu().unwrap().compile().unwrap(),
            x.softmax().unwrap().compile().unwrap(),
            x.normalize(1.0, true).unwrap().compile().unwrap(),
            x.transpose().unwrap().compile().unwrap(),
            x.softmax().unwrap().sum_rows().unwrap().compile().unwrap(),
            x.normalize(1.0, false).unwrap().sum_rows().unwrap().compile().unwrap(),
            x.transpose().unwrap().sum_rows().unwrap().compile().unwrap(),
        ];
        for view in empty_views(rows, cols) {
            for program in &programs {
                let context = format!("{rows}x{cols} {:?}", view.borrow());
                for isa in strict_isas() {
                    let mut out = vec![0x55; program.output_shape().elements().unwrap() * 4];
                    program.run_with(&[view.borrow()], &mut out, &exhausted, isa, CHUNK).unwrap();
                    assert_positive_zeros(&out, &context);
                }
                let reference = program.run_reference(&[view.borrow()], &funded).unwrap();
                assert_positive_zeros(&reference.readback().unwrap(), &context);
            }
            assert_eq!(view.readback().unwrap(), Vec::<u8>::new());
        }
    }
    assert_eq!((exhausted.used(), exhausted.allocations(), funded.used()), (0, 0, 0));
}

#[test]
fn empty_matrix_products_read_no_operand_however_it_is_laid_out() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let exhausted = Budget::new(0);
    // A spread operand would need packing if it were read at all.
    let spread = laid_out(&[1.0; 12], 4, 3, 3, true);
    let (slot_a, slot_b) = (Shape::Matrix(4, 0), Shape::Matrix(0, 5));
    let inner = Expr::slot(0, slot_a, domain.clone())
        .unwrap()
        .matmul(&Expr::slot(1, slot_b, domain.clone()).unwrap())
        .unwrap()
        .compile()
        .unwrap();
    for (a, b) in empty_views(4, 0).iter().zip(empty_views(0, 5).iter()) {
        let mut out = vec![0x55; 4 * 5 * 4];
        inner.run_into(&[a.borrow(), b.borrow()], &mut out, &exhausted).unwrap();
        assert_positive_zeros(&out, "no inner dimension");
    }
    let no_columns = Expr::slot(0, Shape::Matrix(4, 3), domain.clone())
        .unwrap()
        .matmul(&Expr::slot(1, Shape::Matrix(3, 0), domain.clone()).unwrap())
        .unwrap()
        .compile()
        .unwrap();
    for b in empty_views(3, 0) {
        no_columns.run_into(&[spread.borrow(), b.borrow()], &mut [], &exhausted).unwrap();
    }
    let no_rows = Expr::slot(0, Shape::Matrix(0, 4), domain.clone())
        .unwrap()
        .matmul(&Expr::slot(1, Shape::Matrix(4, 3), domain).unwrap())
        .unwrap()
        .compile()
        .unwrap();
    for a in empty_views(0, 4) {
        no_rows.run_into(&[a.borrow(), spread.borrow()], &mut [], &exhausted).unwrap();
    }
    assert_eq!((exhausted.used(), exhausted.allocations()), (0, 0));
}

#[test]
fn preparing_empty_weights_holds_nothing_and_still_multiplies() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let exhausted = Budget::new(0);
    let product = Expr::slot(0, Shape::Matrix(3, 0), domain.clone())
        .unwrap()
        .matmul(&Expr::slot(1, Shape::Matrix(0, 2), domain).unwrap())
        .unwrap()
        .compile()
        .unwrap();
    for (a, b) in empty_views(3, 0).iter().zip(empty_views(0, 2).iter()) {
        let (left, right) = (a.prepare_left(&exhausted).unwrap(), b.prepare_right(&exhausted).unwrap());
        assert_eq!((left.prepared_bytes(), right.prepared_bytes()), (0, 0));
        let mut out = vec![0x55; 3 * 2 * 4];
        product.run_into(&[left.borrow(), right.borrow()], &mut out, &exhausted).unwrap();
        assert_positive_zeros(&out, "prepared, no inner dimension");
    }
    assert_eq!((exhausted.used(), exhausted.allocations()), (0, 0));
}

/// The exact sum of exact f32 products, and the sum of their magnitudes, by compensated f64.
fn exact_dot(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut sum, mut compensation, mut magnitude) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let term = f64::from(*x) * f64::from(*y);
        magnitude += term.abs();
        let next = sum + term;
        compensation += if sum.abs() >= term.abs() { (sum - next) + term } else { (term - next) + sum };
        sum = next;
    }
    (sum + compensation, magnitude)
}

fn fast_dot(a: &[f32], b: &[f32], m: usize, k: usize) -> Vec<f32> {
    let budget = Budget::new(1 << 26);
    let domain = Domain::new(1 << 12, 1 << 12);
    let x = Expr::slot(0, Shape::Matrix(m, k), domain.clone()).unwrap();
    let y = Expr::slot(1, Shape::Matrix(k, 1), domain).unwrap();
    let program = x.matmul(&y).unwrap().compile_with(Numeric::Fast).unwrap();
    let ta = Tensor::import(&bytes_of(a), Shape::Matrix(m, k), &budget).unwrap();
    let tb = Tensor::import(&bytes_of(b), Shape::Matrix(k, 1), &budget).unwrap();
    floats(&program.run(&[&ta, &tb], &budget).unwrap().readback().unwrap())
}

/// Fast products may reorder additions, within the error any order of a sum can have.
#[test]
fn fast_dot_products_stay_within_the_bound_of_a_sum_in_any_order() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for k in [63, 64, 65, 95, 96, 97, 127, 128, 129, 257, 1000, 4096] {
        let rows = 3;
        for kind in 0..FAMILIES {
            let a: Vec<f32> = (0..rows).flat_map(|_| rng.row(k, kind)).collect();
            let b = rng.row(k, kind);
            if a.iter().chain(&b).any(|v| !v.is_finite() || v.abs() > 1e15) {
                continue;
            }
            let result = fast_dot(&a, &b, rows, k);
            for (row, actual) in a.chunks_exact(k).zip(&result) {
                let (exact, magnitude) = exact_dot(row, &b);
                let bound = super::audit::dot_bound(k, k, magnitude);
                let error = (f64::from(*actual) - exact).abs();
                assert!(error <= bound, "k {k} kind {kind}: {actual} vs {exact}, error {error} over {bound}");
            }
        }
    }
}

/// Every element reaches the result, wherever it falls among the lanes and the tail.
#[test]
fn fast_dot_products_read_every_element_exactly_once() {
    for k in [64, 65, 95, 96, 97, 128, 129, 300] {
        for at in 0..k {
            let mut a = vec![0.0f32; k];
            let mut b = vec![0.0f32; k];
            a[at] = 3.0;
            b[at] = 5.0;
            assert_eq!(fast_dot(&a, &b, 1, k), [15.0], "k {k}, element {at}");
            // A lone NaN or infinity reaches the result from any lane too.
            a[at] = f32::NAN;
            assert!(all_one_nan(&fast_dot(&a, &b, 1, k)), "k {k}, NaN at {at}");
            a[at] = f32::INFINITY;
            assert_eq!(fast_dot(&a, &b, 1, k), [f32::INFINITY], "k {k}, infinity at {at}");
        }
    }
}

/// The lanes are fixed, not the vector width, so these bits are a contract across fusing CPUs.
#[test]
fn fast_dot_products_combine_lanes_in_their_documented_order() {
    if !Isa::Fma.available() && !cfg!(target_arch = "aarch64") {
        return;
    }
    let mut rng = Rng(0xfeed_0000_1234_5678);
    let k = 32 * 5 + 7;
    let a = rng.row(k, 0);
    let b = rng.row(k, 0);
    let (mut lanes, split) = ([0.0f32; 32], k / 32 * 32);
    for (i, (x, y)) in a[..split].iter().zip(&b[..split]).enumerate() {
        lanes[i % 32] = x.mul_add(*y, lanes[i % 32]);
    }
    let per_column: Vec<f32> = (0..8).map(|l| (lanes[l] + lanes[16 + l]) + (lanes[8 + l] + lanes[24 + l])).collect();
    let s = &per_column;
    let total = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
    let want = a[split..].iter().zip(&b[split..]).fold(total, |sum, (x, y)| x.mul_add(*y, sum));
    assert_eq!(fast_dot(&a, &b, 1, k)[0].to_bits(), want.to_bits());
}

/// Huge terms that absorb small ones unless paired first: another combining order answers 2.
#[test]
fn fast_dot_product_lane_order_is_observable_and_fixed() {
    if !Isa::Fma.available() && !cfg!(target_arch = "aarch64") {
        return;
    }
    let big = 1e8f32;
    let b = vec![1.0f32; 64];
    for placed in [[0, 4, 2, 6], [1, 5, 3, 7], [0, 16, 8, 24], [3, 19, 11, 27]] {
        let mut a = vec![0.0f32; 64];
        (a[placed[0]], a[placed[1]], a[placed[2]], a[placed[3]]) = (big, 1.0, -big, 1.0);
        assert_eq!(fast_dot(&a, &b, 1, 64), [0.0], "{placed:?}");
    }
}

/// A plain loop and the block kernels answer every tiny shape identically, in both modes.
#[test]
fn tiny_products_match_the_block_kernels_across_their_threshold() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 24);
    let mut rng = Rng(0xabad_1dea_5eed_0001);
    for (m, k, n) in [
        (1, 1, 1),
        (2, 2, 2),
        (3, 1, 2),
        (1, 7, 3),
        (8, 8, 8),
        (9, 8, 8),
        (7, 9, 8),
        (2, 63, 4),
        (1, 63, 8),
        (8, 63, 1),
        (2, 4, 64),
        (1, 1, 512),
        (1, 1, 513),
    ] {
        let a = rng.row(m * k, 0);
        let b = rng.row(k * n, 0);
        let mut ordered = vec![0.0f32; m * n];
        let mut fused = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                for p in 0..k {
                    let (x, y) = (a[i * k + p], b[p * n + j]);
                    ordered[i * n + j] += x * y;
                    fused[i * n + j] = x.mul_add(y, fused[i * n + j]);
                }
            }
        }
        let (ta, tb) = (
            Tensor::import(&bytes_of(&a), Shape::Matrix(m, k), &budget).unwrap(),
            Tensor::import(&bytes_of(&b), Shape::Matrix(k, n), &budget).unwrap(),
        );
        let product = Expr::slot(0, Shape::Matrix(m, k), domain.clone())
            .unwrap()
            .matmul(&Expr::slot(1, Shape::Matrix(k, n), domain.clone()).unwrap())
            .unwrap();
        let strict = floats(&product.compile().unwrap().run(&[&ta, &tb], &budget).unwrap().readback().unwrap());
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&strict), bits(&ordered), "{m}x{k}x{n} strict");
        if Isa::Fma.available() {
            let fast = floats(
                &product.compile_with(Numeric::Fast).unwrap().run(&[&ta, &tb], &budget).unwrap().readback().unwrap(),
            );
            assert_eq!(bits(&fast), bits(&fused), "{m}x{k}x{n} fast");
        }
    }
}

/// Past its inline capacity a list keeps every item, in order.
#[test]
fn inline_lists_spill_without_losing_or_reordering_anything() {
    for count in [0usize, 1, 7, 8, 9, 16, 100] {
        let list: crate::compute::kernels::Inline<usize, 8> = (0..count).collect();
        assert_eq!(&*list, (0..count).collect::<Vec<_>>().as_slice(), "{count}");
    }
    // Programs with more sources than the inline capacity bind them all.
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 20);
    let mut expression = Expr::slot(0, Shape::Matrix(1, 1), domain.clone()).unwrap();
    for slot in 1..12 {
        expression = expression.add(&Expr::slot(slot, Shape::Matrix(1, 1), domain.clone()).unwrap()).unwrap();
    }
    let program = expression.compile().unwrap();
    let inputs: Vec<Tensor> = (0..12)
        .map(|i| Tensor::import(&(1u32 << i).cast_float_bytes(), Shape::Matrix(1, 1), &budget).unwrap())
        .collect();
    let refs: Vec<&Tensor> = inputs.iter().collect();
    assert_eq!(floats(&program.run(&refs, &budget).unwrap().readback().unwrap()), [4095.0]);
}

trait CastFloatBytes {
    fn cast_float_bytes(self) -> [u8; 4];
}
impl CastFloatBytes for u32 {
    #[allow(clippy::cast_precision_loss)]
    fn cast_float_bytes(self) -> [u8; 4] {
        (self as f32).to_le_bytes()
    }
}

/// A NaN with its sign bit set is still a NaN, whichever payload it carries.
#[test]
fn softmax_notices_nans_of_either_sign() {
    for bits in [0x7fc0_0000u32, 0xffc0_0000, 0x7f80_0001, 0xff80_0001, 0xffff_ffff] {
        // Beside an infinity arithmetic wouldn't spread the NaN, so only noticing it can.
        for other in [2.0, f32::INFINITY, f32::NEG_INFINITY] {
            let values = [1.0, f32::from_bits(bits), other];
            let (mut out, mut exponentials) =
                ([0.0f32; 3], vec![0.0f64; crate::compute::reduction::softmax_scratch(3)]);
            crate::compute::reduction::softmax(&values, &mut out, &mut exponentials);
            assert!(all_one_nan(&out), "{bits:#x} beside {other}: {out:?}");
        }
    }
}

/// A program of one product takes a shorter way when its operands lie in order. Wherever they start,
/// and however else they lie, the answer is the ordered triple loop's, to the bit.
#[test]
fn a_lone_product_reads_its_operands_wherever_they_lie() {
    let domain = Domain::new(1 << 10, 1 << 10);
    let budget = Budget::new(1 << 24);
    let mut rng = Rng(0x10ae_0000_0000_0001);
    // In order but past other elements, then spread out, then transposed.
    let layouts = |values: &[f32], rows: usize, cols: usize| {
        let mut shifted = vec![f32::NAN; 3];
        shifted.extend_from_slice(values);
        shifted.push(f32::NAN);
        let shape = Shape::Matrix(rows, cols);
        let shifted = Tensor::from_storage(Arc::new(Vector(bytes_of(&shifted))), shape, 12, [cols * 4, 4]).unwrap();
        [shifted, laid_out(values, rows, cols, 2, false), laid_out(values, rows, cols, 1, true)]
    };
    // The last row needs scratch, so it never takes the shorter way.
    for (m, k, n) in [(2, 2, 2), (3, 5, 9), (8, 8, 8), (13, 16, 33), (9, 64, 129), (7, 300, 97)] {
        let (a, b) = (rng.row(m * k, 0), rng.row(k * n, 0));
        let x = Expr::slot(0, Shape::Matrix(m, k), domain.clone()).unwrap();
        let y = Expr::slot(1, Shape::Matrix(k, n), domain.clone()).unwrap();
        let program = x.matmul(&y).unwrap().compile().unwrap();
        let expected: Vec<u32> = ordered_product(&a, &b, m, k, n, false).iter().map(|v| v.to_bits()).collect();
        for (i, left) in layouts(&a, m, k).iter().enumerate() {
            for (j, right) in layouts(&b, k, n).iter().enumerate() {
                let mut out = vec![0x55u8; m * n * 4];
                program.run_into(&[left.borrow(), right.borrow()], &mut out, &budget).unwrap();
                let actual: Vec<u32> = floats(&out).iter().map(|v| v.to_bits()).collect();
                assert_eq!(actual, expected, "{m}x{k}x{n} layouts {i} and {j}");
            }
        }
    }
    // A long column's sum has an order of its own under `Fast`, which the shorter way must keep.
    for (m, k, n) in [(9, 70, 1), (16, 300, 1), (1, 70, 20)] {
        let (a, b) = (rng.row(m * k, 0), rng.row(k * n, 0));
        let x = Expr::slot(0, Shape::Matrix(m, k), domain.clone()).unwrap();
        let y = Expr::slot(1, Shape::Matrix(k, n), domain.clone()).unwrap();
        let program = x.matmul(&y).unwrap().compile_with(Numeric::Fast).unwrap();
        let answers = layouts(&a, m, k).map(|left| {
            let mut out = vec![0x55u8; m * n * 4];
            let right = Tensor::import(&bytes_of(&b), Shape::Matrix(k, n), &budget).unwrap();
            program.run_into(&[left.borrow(), right.borrow()], &mut out, &budget).unwrap();
            out
        });
        assert_eq!(answers[0], answers[1], "{m}x{k}x{n}");
        assert_eq!(answers[0], answers[2], "{m}x{k}x{n}");
    }
    assert_eq!(budget.used(), 0);
}

/// Weights prepared for one kind of product still answer every other kind, from their elements.
#[test]
fn prepared_weights_serve_products_they_were_not_packed_for() {
    let domain = Domain::new(1 << 10, 1 << 10);
    let budget = Budget::new(1 << 24);
    let mut rng = Rng(0x0dd5_eed5_0000_0001);
    for (m, k, n) in [(3, 5, 2), (20, 30, 40), (1, 70, 1), (9, 70, 1), (1, 70, 20), (20, 30, 1)] {
        let a = rng.row(m * k, 0);
        let b = rng.row(k * n, 0);
        let (shape_a, shape_b) = (Shape::Matrix(m, k), Shape::Matrix(k, n));
        let product = Expr::slot(0, shape_a, domain.clone())
            .unwrap()
            .matmul(&Expr::slot(1, shape_b, domain.clone()).unwrap())
            .unwrap();
        let program = product.compile().unwrap();
        let (ta, tb) = (
            Tensor::import(&bytes_of(&a), shape_a, &budget).unwrap(),
            Tensor::import(&bytes_of(&b), shape_b, &budget).unwrap(),
        );
        let plain = program.run(&[&ta, &tb], &budget).unwrap().readback().unwrap();
        for (left, right) in [
            (ta.prepare_left(&budget).unwrap(), tb.clone()),
            (ta.prepare_right(&budget).unwrap(), tb.clone()),
            (ta.clone(), tb.prepare_left(&budget).unwrap()),
            (ta.clone(), tb.prepare_right(&budget).unwrap()),
        ] {
            assert_eq!(program.run(&[&left, &right], &budget).unwrap().readback().unwrap(), plain, "{m}x{k}x{n}");
        }
    }
}

/// A parent with adjacent columns and gaps between rows: every byte of the gap is inside its
/// interval, and none of it is an element.
#[test]
fn views_cannot_reach_the_gap_between_a_parents_rows() {
    let owner: Arc<dyn Storage> = Arc::new(Vector(bytes_of(&(0..16).map(|i| i as f32).collect::<Vec<_>>())));
    let parent = Tensor::from_storage(owner, Shape::Matrix(2, 3), 0, [48, 4]).unwrap();
    let one = Shape::Matrix(1, 1);
    for offset in [12, 16, 44] {
        assert!(parent.view(one, offset, [0, 0]).is_err(), "offset {offset} is in the gap");
    }
    assert!(parent.view(Shape::Matrix(1, 4), 0, [0, 4]).is_err(), "a run past the row's three elements");
    assert!(parent.view(Shape::Matrix(1, 2), 8, [0, 4]).is_err(), "a run that starts inside and leaves");
    assert_eq!(floats(&parent.view(one, 8, [0, 0]).unwrap().readback().unwrap()), [2.0]);
    assert_eq!(floats(&parent.view(one, 48, [0, 0]).unwrap().readback().unwrap()), [12.0]);
    assert_eq!(floats(&parent.view(Shape::Matrix(2, 1), 4, [48, 0]).unwrap().readback().unwrap()), [1.0, 13.0]);
}

/// The page's bound, which is relative: rows near each other and far apart, against the exact distance
/// worked out as `a * a - 2 * a * b + b * b`, whose terms f64 holds whole.
#[test]
fn a_squared_distance_honours_its_bound_against_exact_arithmetic() {
    let (budget, domain) = (Budget::new(1 << 20), Domain::new(1 << 12, 1 << 12));
    let mut rng = Rng(0x0dd5_eed5_1234_9876);
    for cols in [1, 2, 3, 8, 17, 64, 65, 200] {
        for kind in 0..4 {
            let mut unit = || (rng.next() >> 40) as f32 / (1 << 24) as f32 - 0.5;
            let x: Vec<f32> = (0..cols).map(|_| unit() * 64.0).collect();
            // Within a millionth, a thousandth and one of each other, and nowhere near.
            let apart = [1.0e-6, 1.0e-3, 1.0, 1.0e6][kind];
            let y: Vec<f32> = x.iter().map(|value| value + unit() * apart).collect();
            let slot = |id: usize| Expr::slot(id, Shape::Matrix(1, cols), domain.clone()).unwrap();
            let program = slot(0).squared_distances(&slot(1)).unwrap().compile().unwrap();
            let (from, to) = (laid_out(&x, 1, cols, 1, false), laid_out(&y, 1, cols, 1, false));
            let mut out = [0u8; 4];
            program.run_into(&[from.borrow(), to.borrow()], &mut out, &budget).unwrap();
            let doubled = y.iter().map(|value| -2.0 * value);
            let left: Vec<f32> = x.iter().chain(&x).chain(&y).copied().collect();
            let right: Vec<f32> = x.iter().copied().chain(doubled).chain(y.iter().copied()).collect();
            let (exact, _) = exact_dot(&left, &right);
            let roundings = (cols + 2) as f64 * 2f64.powi(-24);
            let growth = roundings / (1.0 - roundings);
            let bound = growth * exact + (1.0 + growth) * cols as f64 * 2f64.powi(-150);
            let error = (f64::from(floats(&out)[0]) - exact).abs();
            // The exact value's own error is some f64 ulps of the greatest term.
            assert!(error <= bound + 1.0e-9 * bound + 1.0e-25, "{cols} columns, kind {kind}: {error:e} over {bound:e}");
        }
    }
}
