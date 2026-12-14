//! Conformance to `content/docs/compute-numerics.md`: results written out as bits, worked out from that
//! page and not from any kernel, and demanded of every way a program can run. The rounding midpoints
//! of softmax and normalization came from a second implementation of the page that shares no code with
//! this crate. A fixture here that fails means the engine is wrong, the reference interpreter included.
#![allow(clippy::many_single_char_names, clippy::cast_precision_loss)]
use super::adversarial::{bytes_of, floats, laid_out};
use super::parallel::Backward;
use crate::compute::*;

/// The one NaN arithmetic gives, as the page writes it.
const NAN: u32 = 0x7fc0_0000;
/// NaNs an operation can be handed: quiet, signaling, of either sign, with and without a payload.
const NANS: [u32; 8] = [NAN, 0xffc0_0000, 0x7fc0_0001, 0xffff_ffff, 0x7f80_0001, 0xff80_0001, 0x7fbf_ffff, 0xffc1_2345];
const ONE: u32 = 0x3f80_0000;
const INF: u32 = 0x7f80_0000;

fn values(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|bits| f32::from_bits(*bits)).collect()
}
fn bits_of(bytes: &[u8]) -> Vec<u32> {
    floats(bytes).iter().map(|value| value.to_bits()).collect()
}
fn hex(bits: &[u32]) -> Vec<String> {
    bits.iter().map(|bits| format!("{bits:#010x}")).collect()
}
fn domain() -> std::sync::Arc<Domain> {
    Domain::new(1 << 12, 1 << 12)
}
fn slot(id: usize, shape: (usize, usize), domain: &std::sync::Arc<Domain>) -> Expr {
    Expr::slot(id, Shape::Matrix(shape.0, shape.1), domain.clone()).unwrap()
}

/// Every instantiation this host has that `numeric` may run on.
fn isas(numeric: Numeric) -> Vec<Isa> {
    let every: &[Isa] = match numeric {
        Numeric::Strict => &[Isa::Baseline, Isa::Avx2],
        Numeric::Fast => &[Isa::Baseline, Isa::Avx2, Isa::Fma],
    };
    every.iter().copied().filter(|isa| isa.available()).collect()
}

/// `(bits, (rows, cols))` for each slot.
type Input<'a> = (&'a [u32], (usize, usize));

/// What `expr` gives by every way there is to run it, each labelled: by its kept route, into a new
/// tensor, on each instantiation in small chunks and large, over every layout, with weights prepared,
/// shared among workers and, for a strict program, by the reference interpreter.
fn every_way(expr: &Expr, inputs: &[Input<'_>], numeric: Numeric) -> Vec<(String, Vec<u32>)> {
    let budget = Budget::new(1 << 28);
    let program = expr.compile_with(numeric).unwrap();
    let size = program.output_shape().elements().unwrap() * 4;
    let mut results = Vec::new();
    for (spacing, transposed) in [(1, false), (2, false), (1, true), (3, true)] {
        let tensors: Vec<Tensor> = inputs
            .iter()
            .map(|(bits, (rows, cols))| laid_out(&values(bits), *rows, *cols, spacing, transposed))
            .collect();
        let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
        let layout = format!("{numeric:?} spacing {spacing} transposed {transposed}");
        let mut record = |label: String, run: &dyn Fn(&mut [u8])| {
            let mut out = vec![0x55u8; size];
            run(&mut out);
            results.push((format!("{layout} {label}"), bits_of(&out)));
        };
        record("by its route".into(), &|out| program.run_into(&views, out, &budget).unwrap());
        record("into a tensor".into(), &|out| {
            let references: Vec<&Tensor> = tensors.iter().collect();
            out.copy_from_slice(&program.run(&references, &budget).unwrap().readback().unwrap());
        });
        for isa in isas(numeric) {
            for chunk in [7, CHUNK] {
                record(format!("{isa:?} chunk {chunk}"), &|out| {
                    program.run_with(&views, out, &budget, isa, chunk).unwrap();
                });
            }
        }
        for workers in [2, 5] {
            record(format!("{workers} workers"), &|out| {
                program.run_into_parallel(&views, out, &budget, &Backward(workers)).unwrap();
            });
        }
        let prepared = |left: bool| -> Vec<Tensor> {
            let one = |t: &Tensor| if left { t.prepare_left(&budget) } else { t.prepare_right(&budget) };
            tensors.iter().map(|t| one(t).unwrap()).collect()
        };
        for left in [true, false] {
            let packed = prepared(left);
            let packed: Vec<View<'_>> = packed.iter().map(Tensor::borrow).collect();
            record(format!("prepared, left {left}"), &|out| program.run_into(&packed, out, &budget).unwrap());
        }
        if numeric == Numeric::Strict {
            record("by the reference".into(), &|out| {
                out.copy_from_slice(&program.run_reference(&views, &budget).unwrap().readback().unwrap());
            });
        }
    }
    assert_eq!(budget.used(), 0);
    results
}
fn conforms(expr: &Expr, inputs: &[Input<'_>], expected: &[u32], label: &str) {
    for (way, actual) in every_way(expr, inputs, Numeric::Strict) {
        assert!(actual == expected, "{label}: {way}\n  gave {:?}\n  want {:?}", hex(&actual), hex(expected));
    }
}
/// [`conforms`] for a result that fast mode may not change.
fn conforms_in_both_modes(expr: &Expr, inputs: &[Input<'_>], expected: &[u32], label: &str) {
    conforms(expr, inputs, expected, label);
    for (way, actual) in every_way(expr, inputs, Numeric::Fast) {
        assert!(actual == expected, "{label}: {way}\n  gave {:?}\n  want {:?}", hex(&actual), hex(expected));
    }
}

/// Rows whose quotient lies against a rounding midpoint, so that multiplying by a reciprocal, which
/// rounds once more, gives the element named last the neighboring bits.
const SOFTMAX_MIDPOINTS: [(&[u32], &[u32], usize); 4] = [
    // From the review of the engine, where the reference and the kernels disagreed on it.
    (&[0x0000_0000, 0xc0e8_49ea, 0xb1fe_d4a3], &[0x3eff_e8f2, 0x39b8_6e4d, 0x3eff_e8f2], 1),
    (&[0x0000_0000, 0xb11d_a929, 0xc0da_b2a5], &[0x3eff_dcc1, 0x3eff_dcc1, 0x3a0c_fc49], 2),
    (
        &[0x0000_0000, 0xff80_0000, 0xb097_8984, 0xff80_0000, 0xc348_0000, 0xc04b_50d1],
        &[0x3efa_c4e6, 0, 0x3efa_c4e6, 0, 0, 0x3ca7_634c],
        5,
    ),
    (
        &[0x0000_0000, 0xff80_0000, 0xb0e8_5d07, 0xff80_0000, 0xc348_0000, 0xbe6e_63b6],
        &[0x3eb7_5c58, 0, 0x3eb7_5c58, 0, 0, 0x3e91_4750],
        5,
    ),
];

#[test]
fn softmax_divides_at_rounding_midpoints() {
    let domain = domain();
    for (row, expected, decisive) in SOFTMAX_MIDPOINTS {
        let cols = row.len();
        for rows in [1, 3] {
            let expr = slot(0, (rows, cols), &domain).softmax().unwrap();
            conforms_in_both_modes(&expr, &[(&row.repeat(rows), (rows, cols))], &expected.repeat(rows), "softmax");
        }
        // The public kernel, and the fixture's own claim: a reciprocal gives other bits here.
        let input = values(row);
        let mut out = vec![0.0; cols];
        let mut exponentials = vec![0.0; reduction::softmax_scratch(cols)];
        reduction::softmax(&input, &mut out, &mut exponentials);
        assert_eq!(hex(&out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()), hex(expected), "reduction::softmax");
        let largest = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let terms: Vec<f64> =
            input.iter().map(|v| reduction::exp_nonpositive(f64::from(*v) - f64::from(largest))).collect();
        let inverse = 1.0 / sum4(&terms);
        #[allow(clippy::cast_possible_truncation)]
        let multiplied = ((terms[decisive] * inverse) as f32).to_bits();
        assert_eq!(multiplied.abs_diff(expected[decisive]), 1, "the fixture must tell the two apart");
    }
}
/// The page's four-lane sum, written as it writes it.
fn sum4(terms: &[f64]) -> f64 {
    let mut lanes = [0.0f64; 4];
    for (j, term) in terms.iter().enumerate() {
        lanes[j % 4] += term;
    }
    ((lanes[0] + lanes[1]) + lanes[2]) + lanes[3]
}

/// `(center, epsilon, row, expected)`: the last element's quotient lies against a rounding midpoint.
type Normalized = (bool, f64, &'static [u32], &'static [u32]);
const NORMALIZED_MIDPOINTS: [Normalized; 5] = [
    (
        false,
        0.499_998_957_012_561_36,
        &[0xc073_ebc7, 0x406f_3b37, 0x400a_2546],
        &[0xbf8f_8789, 0x3f8c_c518, 0x3f22_93b0],
    ),
    (
        false,
        0.499_998_969_194_370_7,
        &[
            0x4007_b5f6,
            0xc02a_be27,
            0x40c5_f6c6,
            0x4086_6fb8,
            0xbf5e_cefa,
            0x40b7_cf81,
            0x3f88_8f10,
            0xbee8_7184,
            0xbf8e_e642,
        ],
        &[
            0x3f1c_6eac,
            0xbf44_d035,
            0x3fe4_30dc,
            0x3f9a_f69e,
            0xbe80_6a19,
            0x3fd3_e05c,
            0x3e9d_68ec,
            0xbe05_f7ad,
            0xbea4_b7f6,
        ],
    ),
    (
        true,
        0.499_999_087_389_715_77,
        &[0x40bb_25d4, 0x3dcb_41a6, 0x408f_213f, 0x3f37_add6, 0x40b4_7f74, 0xc073_5792],
        &[0x3f84_9aa5, 0xbf14_7aee, 0x3f26_3a31, 0xbecf_fc5f, 0x3f7a_413e, 0xbfd6_9bce],
    ),
    (
        true,
        0.499_999_966_834_59,
        &[0xc06b_9010, 0x40b1_397b, 0xbe9d_7d5e, 0x40fc_e204, 0x40b0_2c19, 0x40b8_706e],
        &[0xbfdd_c632, 0x3f01_9b09, 0xbf69_d703, 0x3f8a_4ca8, 0x3eff_1f54, 0x3f0f_9f64],
    ),
    (
        true,
        0.499_999_073_737_996,
        &[0xc024_9b0c, 0x40fe_d6d5, 0x407c_c309, 0xbfdc_f618, 0x402a_5077, 0x3ee4_92dd],
        &[0xbf99_0f17, 0x3fd8_e14b, 0x3f17_d9d4, 0xbf76_ba47, 0x3e75_8817, 0xbebc_4bf4],
    ),
];

#[test]
fn normalization_divides_at_rounding_midpoints() {
    let domain = domain();
    for (center, epsilon, row, expected) in NORMALIZED_MIDPOINTS {
        let cols = row.len();
        for rows in [1, 3] {
            let expr = slot(0, (rows, cols), &domain).normalize(epsilon, center).unwrap();
            conforms_in_both_modes(&expr, &[(&row.repeat(rows), (rows, cols))], &expected.repeat(rows), "normalize");
        }
        let mean = if center {
            sum4(&values(row).iter().map(|v| f64::from(*v)).collect::<Vec<_>>()) / cols as f64
        } else {
            0.0
        };
        let deviations: Vec<f64> = values(row).iter().map(|v| f64::from(*v) - mean).collect();
        let variance = sum4(&deviations.iter().map(|d| d * d).collect::<Vec<_>>()) / cols as f64;
        let inverse = 1.0 / (variance + epsilon).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let multiplied = ((deviations[cols - 1] * inverse) as f32).to_bits();
        assert_eq!(multiplied.abs_diff(expected[cols - 1]), 1, "the fixture must tell the two apart");
    }
}

/// The exponential's constants and a few of its values, as bits.
#[test]
fn the_exponential_has_the_bits_the_page_gives_it() {
    // x = -1 and x = -0.5 are within an ulp of the true value, whose bits these are or neighbor.
    for (x, expected) in [(0.0, 0x3ff0_0000_0000_0000u64), (-0.0, 0x3ff0_0000_0000_0000)] {
        assert_eq!(reduction::exp_nonpositive(x).to_bits(), expected, "{x}");
    }
    for x in [-104.000_000_000_000_01, -1e300, f64::NEG_INFINITY] {
        assert_eq!(reduction::exp_nonpositive(x).to_bits(), 0, "{x}");
    }
    // The page's steps, written again from its constants.
    let page = |x: f64| {
        const SHIFT: f64 = 6_755_399_441_055_744.0;
        let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
        let c = |n: u32| 1.0 / factorial(n);
        let k = (x * f64::from_bits(0x3ff7_1547_652b_82fe) + SHIFT) - SHIFT;
        let r = (x - k * f64::from_bits(0x3fe6_2e42_fee0_0000)) - k * f64::from_bits(0x3dea_39ef_3579_3c76);
        let (r2, r4) = (r * r, (r * r) * (r * r));
        let quarter = |n: u32| (c(n) + r * c(n + 1)) + r2 * (c(n + 2) + r * c(n + 3));
        (1.0 + (r + r2 * (quarter(2) + r4 * (quarter(6) + r4 * quarter(10))))) * 2f64.powf(k)
    };
    for step in 0..=104_000 {
        let x = -f64::from(step) / 1000.0;
        assert_eq!(reduction::exp_nonpositive(x).to_bits(), page(x).to_bits(), "{x}");
    }
}

/// Every operation that computes, as a graph over slot 0 (and 1), whose every output element is NaN
/// when slot 0 is all NaN.
fn computing(shape: (usize, usize), domain: &std::sync::Arc<Domain>) -> Vec<(&'static str, Expr)> {
    let (rows, cols) = shape;
    let (x, y) = (slot(0, shape, domain), slot(1, shape, domain));
    let constant = |value: f32| Expr::constant(value, domain.clone()).unwrap();
    let turned = slot(1, shape, domain).transpose().unwrap();
    let mut graphs = vec![
        ("add", x.add(&y).unwrap()),
        ("add, NaN second", y.add(&x).unwrap()),
        ("mul", x.mul(&y).unwrap()),
        ("mul, NaN second", y.mul(&x).unwrap()),
        ("relu", x.relu().unwrap()),
        ("mul then add", x.mul(&y).unwrap().add(&constant(2.0)).unwrap()),
        ("add then relu", y.add(&x).unwrap().relu().unwrap()),
        ("sumRows", x.sum_rows().unwrap()),
        ("softmax", x.softmax().unwrap()),
        ("rmsNorm", x.normalize(1e-5, false).unwrap()),
        ("layerNorm", x.normalize(1e-5, true).unwrap()),
        ("matmul, NaN left", x.matmul(&turned).unwrap()),
        ("matmul, NaN right", slot(1, shape, domain).matmul(&x.transpose().unwrap()).unwrap()),
        // Moving elements after computing them, where the bits the move copies are the computed ones.
        ("transposed sum", x.add(&y).unwrap().transpose().unwrap()),
        ("transposed twice", x.mul(&y).unwrap().transpose().unwrap().transpose().unwrap()),
        ("transposed product", x.matmul(&turned).unwrap().transpose().unwrap()),
        ("transposed sumRows", x.sum_rows().unwrap().transpose().unwrap()),
        ("transposed layerNorm", x.normalize(1e-5, true).unwrap().transpose().unwrap()),
    ];
    // Horner runs and sums of products have kernels of their own.
    let mut polynomial = x.mul(&y).unwrap().add(&constant(0.5)).unwrap();
    for coefficient in [0.25, 1.5, -2.0, 0.75] {
        polynomial = polynomial.mul(&y).unwrap().add(&constant(coefficient)).unwrap();
    }
    graphs.push(("polynomial", polynomial));
    graphs.push(("sum of products", y.mul(&y).unwrap().add(&x.mul(&y).unwrap()).unwrap()));
    // A constant and a row broadcast.
    graphs.push(("broadcast constant", x.add(&constant(1.0)).unwrap()));
    assert!(rows > 0 && cols > 0);
    graphs
}

#[test]
fn every_operation_that_computes_gives_the_one_nan() {
    let domain = domain();
    for shape in [(1, 1), (1, 3), (2, 5), (3, 8), (9, 17), (33, 2)] {
        let count = shape.0 * shape.1;
        // Each element another NaN, so no row and no lane sees one alone.
        for turn in [0, 3] {
            let x: Vec<u32> = (0..count).map(|i| NANS[(i + turn) % NANS.len()]).collect();
            let y: Vec<u32> = (0..count).map(|i| (1.0 + i as f32).to_bits()).collect();
            for (name, expr) in computing(shape, &domain) {
                let size = expr.compile().unwrap().output_shape().elements().unwrap();
                // Only graphs naming slot 1 have it.
                let slots = expr.compile().unwrap().signature().len();
                let inputs: &[Input<'_>] = &[(&x, shape), (&y, shape)];
                conforms_in_both_modes(&expr, &inputs[..slots], &vec![NAN; size], &format!("{name} {shape:?}"));
            }
        }
    }
}

/// The NaN a CPU makes itself has a sign that depends on the CPU. None of it shows.
#[test]
fn nans_that_arithmetic_makes_are_the_one_nan() {
    let domain = domain();
    let (negative_inf, zero) = (0xff80_0000u32, 0u32);
    for cols in [1, 2, 4, 7, 8, 9, 16, 33, 1100] {
        let shape = (1, cols);
        let infinite = vec![INF; cols];
        let (x, y) = (slot(0, shape, &domain), slot(1, shape, &domain));
        let against = |other: u32| vec![other; cols];
        let wide = vec![NAN; cols];
        let sum = x.add(&y).unwrap();
        conforms_in_both_modes(&sum, &[(&infinite, shape), (&against(negative_inf), shape)], &wide, "inf - inf");
        let product = x.mul(&y).unwrap();
        conforms_in_both_modes(&product, &[(&infinite, shape), (&against(zero), shape)], &wide, "inf * 0");
        conforms_in_both_modes(&product, &[(&infinite, shape), (&against(1 << 31), shape)], &wide, "inf * -0");
        let dot = x.matmul(&y.transpose().unwrap()).unwrap();
        conforms_in_both_modes(&dot, &[(&infinite, shape), (&against(zero), shape)], &[NAN], "inf . 0");
        let centered = slot(0, shape, &domain).normalize(1e-5, true).unwrap();
        conforms_in_both_modes(&centered, &[(&infinite, shape)], &wide, "a layerNorm of infinities");
        let rms = slot(0, shape, &domain).normalize(1e-5, false).unwrap();
        conforms_in_both_modes(&rms, &[(&infinite, shape)], &wide, "an rmsNorm of infinities");
        if cols > 1 {
            let mut opposed = infinite.clone();
            opposed[cols / 2] = negative_inf;
            let total = slot(0, shape, &domain).sum_rows().unwrap();
            conforms_in_both_modes(&total, &[(&opposed, shape)], &[NAN], "a sum of both infinities");
        }
    }
}

/// One NaN among numbers: only what reads it becomes one, at every place a kernel's loops divide.
#[test]
fn a_lone_nan_reaches_only_what_reads_it() {
    let domain = domain();
    for cols in [3, 8, 15, 16, 17, 37] {
        let (x, y) = (slot(0, (2, cols), &domain), slot(1, (2, cols), &domain));
        for at in 0..2 * cols {
            let mut a = vec![ONE; 2 * cols];
            a[at] = NANS[at % NANS.len()];
            let b = vec![ONE; 2 * cols];
            let mut expected = vec![2.0f32.to_bits(); 2 * cols];
            expected[at] = NAN;
            let inputs: [Input<'_>; 2] = [(&a, (2, cols)), (&b, (2, cols))];
            conforms_in_both_modes(&x.add(&y).unwrap(), &inputs, &expected, "a lone NaN in a sum");
            let mut products = vec![(cols as f32).to_bits(); 4];
            products[at / cols * 2] = NAN;
            products[at / cols * 2 + 1] = NAN;
            let product = x.matmul(&y.transpose().unwrap()).unwrap();
            conforms_in_both_modes(&product, &inputs, &products, "a lone NaN in a product");
        }
    }
}

/// Moving elements changes no bit of any of them, signaling NaNs included.
#[test]
fn operations_that_move_elements_keep_every_bit() {
    let domain = domain();
    let mut elements = NANS.to_vec();
    elements.extend([0, 1 << 31, 1, 0x8000_0001, INF, 0xff80_0000, ONE, 0x7f7f_ffff]);
    for (rows, cols) in [(1, 16), (16, 1), (2, 8), (3, 5), (8, 9)] {
        let input: Vec<u32> = (0..rows * cols).map(|i| elements[(i * 7 + 3) % elements.len()]).collect();
        let x = slot(0, (rows, cols), &domain);
        conforms_in_both_modes(&x, &[(&input, (rows, cols))], &input, "a slot");
        let turned: Vec<u32> = (0..rows * cols).map(|i| input[i % rows * cols + i / rows]).collect();
        let transpose = x.transpose().unwrap();
        conforms_in_both_modes(&transpose, &[(&input, (rows, cols))], &turned, "transpose");
        conforms_in_both_modes(&transpose.transpose().unwrap(), &[(&input, (rows, cols))], &input, "twice");
    }
    // A view is one too.
    let budget = Budget::new(1 << 16);
    let tensor = Tensor::import(&bytes_of(&values(&elements)), Shape::Matrix(4, 4), &budget).unwrap();
    assert_eq!(bits_of(&tensor.readback().unwrap()), elements);
}

/// A constant computes: it is a number first, and a program holds the one NaN for it from the start,
/// as whoever reads its steps will see. So does folding one at compile time.
#[test]
fn constants_and_what_folds_to_one_give_the_one_nan() {
    let domain = domain();
    let constant = |bits: u32| Expr::constant(f32::from_bits(bits), domain.clone()).unwrap();
    for bits in NANS {
        let x = constant(bits);
        let Instruction::Constant(held) = x.compile().unwrap().steps[0].op else { panic!("a constant is its step") };
        assert_eq!(held.to_bits(), NAN, "a constant of {bits:#010x} as a step");
        conforms_in_both_modes(&x, &[], &[NAN], "a constant");
        conforms_in_both_modes(&x.transpose().unwrap(), &[], &[NAN], "a transposed constant");
        conforms_in_both_modes(&x.add(&constant(ONE)).unwrap(), &[], &[NAN], "a folded sum");
        conforms_in_both_modes(&x.relu().unwrap(), &[], &[NAN], "a folded relu");
    }
    let opposed = constant(INF).add(&constant(0xff80_0000)).unwrap();
    conforms_in_both_modes(&opposed, &[], &[NAN], "folded inf - inf");
    conforms_in_both_modes(&opposed.transpose().unwrap(), &[], &[NAN], "folded, then transposed");
    conforms_in_both_modes(&constant(INF).mul(&constant(0)).unwrap(), &[], &[NAN], "folded inf * 0");
}

/// The row functions a host calls itself, outside any program, keep the same rule.
#[test]
fn the_public_row_functions_give_the_one_nan() {
    for bits in NANS {
        for cols in [1, 3, 8, 13] {
            let mut row = vec![1.0f32; cols];
            row[cols - 1] = f32::from_bits(bits);
            assert_eq!(reduction::sum(&row).to_bits(), NAN, "{bits:#010x} at the end of {cols}");
            let mut out = vec![0.0f32; cols];
            reduction::softmax(&row, &mut out, &mut vec![0.0; reduction::softmax_scratch(cols)]);
            assert_eq!(bits_of(&bytes_of(&out)), vec![NAN; cols], "softmax of {bits:#010x} at the end of {cols}");
            for center in [true, false] {
                out.fill(0.0);
                reduction::normalize(&row, &mut out, 1e-5, center).unwrap();
                assert_eq!(bits_of(&bytes_of(&out)), vec![NAN; cols], "{center} of {bits:#010x} at the end of {cols}");
            }
        }
    }
    let opposed = [f32::INFINITY, 1.0, f32::NEG_INFINITY];
    assert_eq!(reduction::sum(&opposed).to_bits(), NAN, "inf - inf");
}

/// `(a, b, a + b, a * b)`: ties go to even, subnormals stay, and overflow is an infinity.
#[test]
fn one_rounding_of_a_sum_and_of_a_product() {
    const CASES: [[u32; 4]; 14] = [
        // 1 + 2^-24 is a tie and 1 is even; 1 + 2^-23 + 2^-24 is a tie and the value above is even.
        [ONE, 0x3380_0000, ONE, 0x3380_0000],
        [0x3f80_0001, 0x3380_0000, 0x3f80_0002, 0x3380_0001],
        // Just past the tie: 1 + (2^-24 + 2^-47).
        [ONE, 0x3380_0001, 0x3f80_0001, 0x3380_0001],
        // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24, a tie whose even neighbor is below.
        [0x3f80_0800, 0x3f80_0800, 0x4000_0800, 0x3f80_1000],
        // Half the smallest subnormal, a tie, goes to zero; three halves of it goes to two of it.
        [0x0000_0001, 0x3f00_0000, 0x3f00_0000, 0x0000_0000],
        [0x0000_0003, 0x3f00_0000, 0x3f00_0000, 0x0000_0002],
        [0x8000_0001, 0x3f00_0000, 0x3f00_0000, 0x8000_0000],
        // Subnormals add exactly, and cross into the normal range.
        [0x007f_ffff, 0x0000_0001, 0x0080_0000, 0x0000_0000],
        // The largest finite value, its double and its square.
        [0x7f7f_ffff, 0x7f7f_ffff, INF, INF],
        // It plus half its last place is a tie that rounds away, to infinity. Just below, it stays.
        [0x7f7f_ffff, 0x7300_0000, INF, INF],
        [0x7f7f_ffff, 0x72ff_ffff, 0x7f7f_ffff, INF],
        // Zeros.
        [0x8000_0000, 0x8000_0000, 0x8000_0000, 0x0000_0000],
        [0x8000_0000, 0x0000_0000, 0x0000_0000, 0x8000_0000],
        [ONE, 0xbf80_0000, 0x0000_0000, 0xbf80_0000],
    ];
    let domain = domain();
    // Repeated, so each case meets whole vectors and tails.
    for repeats in [1, 2, 3] {
        let cols = CASES.len() * repeats;
        let column = |index: usize| -> Vec<u32> { CASES.iter().cycle().take(cols).map(|case| case[index]).collect() };
        let (a, b) = (column(0), column(1));
        let inputs: [Input<'_>; 2] = [(&a, (1, cols)), (&b, (1, cols))];
        let (x, y) = (slot(0, (1, cols), &domain), slot(1, (1, cols), &domain));
        conforms_in_both_modes(&x.add(&y).unwrap(), &inputs, &column(2), "add");
        conforms_in_both_modes(&x.mul(&y).unwrap(), &inputs, &column(3), "mul");
    }
}

/// A product rounds, then the sum does, in increasing `k`: an input for each other way there is.
#[test]
fn strict_sums_keep_their_order_and_their_roundings() {
    let domain = domain();
    let big = 16_777_216.0f32.to_bits();
    let negative = (-16_777_216.0f32).to_bits();
    // ((2^24 + 1) + 1) - 2^24: each 1 is a tie that rounds away. Any other grouping keeps one.
    let dot = slot(0, (1, 4), &domain).matmul(&slot(1, (4, 1), &domain)).unwrap();
    conforms(&dot, &[(&[big, ONE, ONE, negative], (1, 4)), (&[ONE; 4], (4, 1))], &[0], "an ordered product");
    conforms(&dot, &[(&[ONE, ONE, big, negative], (1, 4)), (&[ONE; 4], (4, 1))], &[0x4000_0000], "in this order");
    let sum = slot(0, (1, 4), &domain).sum_rows().unwrap();
    conforms_in_both_modes(&sum, &[(&[big, ONE, ONE, negative], (1, 4))], &[0], "an ordered sum");
    // -1 + (1 + 2^-23)(1 - 2^-23): the product alone rounds to 1. Fused, -2^-46 is left.
    let two = slot(0, (1, 2), &domain).matmul(&slot(1, (2, 1), &domain)).unwrap();
    let inputs: [Input<'_>; 2] = [(&[0xbf80_0000, 0x3f80_0001], (1, 2)), (&[ONE, 0x3f7f_fffe], (2, 1))];
    conforms(&two, &inputs, &[0], "two roundings");
    // Sums start at +0: no term at all, and terms that are all -0.
    for k in [0, 1, 5, 8, 64, 100] {
        let zeros = vec![1u32 << 31; k];
        let product = slot(0, (1, k), &domain).matmul(&slot(1, (k, 1), &domain)).unwrap();
        conforms_in_both_modes(&product, &[(&zeros, (1, k)), (&vec![ONE; k], (k, 1))], &[0], "a product of zeros");
        let sum = slot(0, (1, k), &domain).sum_rows().unwrap();
        conforms_in_both_modes(&sum, &[(&zeros, (1, k))], &[0], "a sum of zeros");
    }
}

/// The smallest subnormal times a half is 2^-150 exactly and rounds to zero: an error no multiple of
/// the term's size allows for, which is what the bound's second term is.
#[test]
fn underflow_is_an_absolute_error() {
    let domain = domain();
    for k in [1, 7, 64, 200] {
        let (a, b) = (vec![0x0000_0001u32; k], vec![0x3f00_0000u32; k]);
        let dot = slot(0, (1, k), &domain).matmul(&slot(1, (k, 1), &domain)).unwrap();
        let exact = k as f64 * 2f64.powi(-150);
        conforms(&dot, &[(&a, (1, k)), (&b, (k, 1))], &[0], "products that underflow");
        for (way, actual) in every_way(&dot, &[(&a, (1, k)), (&b, (k, 1))], Numeric::Fast) {
            let error = (f64::from(f32::from_bits(actual[0])) - exact).abs();
            let relative = k as f64 * 2f64.powi(-24) * exact;
            assert!(error > relative, "{way} k {k}: a relative bound alone would do");
            assert!(error <= exact * (1.0 + 1e-4), "{way} k {k}: {error:e}");
        }
    }
}

/// What fast mode gives where no bound holds is still the page's: a number, an infinity or the one NaN.
#[test]
fn fast_sums_past_their_bound_give_what_the_page_allows() {
    let domain = domain();
    let (largest, opposite) = (0x7f7f_ffffu32, 0xff7f_ffffu32);
    let alternating: Vec<u32> = (0..64).map(|i| if i % 2 == 0 { largest } else { opposite }).collect();
    let ones = vec![ONE; 64];
    let dot = slot(0, (1, 64), &domain).matmul(&slot(1, (64, 1), &domain)).unwrap();
    let inputs: [Input<'_>; 2] = [(&alternating, (1, 64)), (&ones, (64, 1))];
    conforms(&dot, &inputs, &[0], "each pair cancels");
    for (way, actual) in every_way(&dot, &inputs, Numeric::Fast) {
        assert!([0, NAN, INF, 0xff80_0000].contains(&actual[0]), "{way}: {:#010x}", actual[0]);
    }
    // One kind of infinity among terms within the bound, at every place: that infinity, in both modes.
    for at in [0, 1, 31, 32, 63, 64, 69] {
        for infinity in [INF, 0xff80_0000] {
            let mut a = vec![ONE; 70];
            a[at] = infinity;
            let dot = slot(0, (1, 70), &domain).matmul(&slot(1, (70, 1), &domain)).unwrap();
            let inputs: [Input<'_>; 2] = [(&a, (1, 70)), (&vec![ONE; 70], (70, 1))];
            conforms_in_both_modes(&dot, &inputs, &[infinity], "one infinity");
        }
    }
}
