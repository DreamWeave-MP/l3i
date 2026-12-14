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
    // Row 0, for each row: a finite `y` times zero.
    let numbers = y.scale(0.0).unwrap().sum_rows().unwrap();
    let (sum, product) = (x.add(&y).unwrap(), x.mul(&y).unwrap());
    let mut graphs = vec![
        ("add", x.add(&y).unwrap()),
        ("add, NaN second", y.add(&x).unwrap()),
        ("mul", x.mul(&y).unwrap()),
        ("mul, NaN second", y.mul(&x).unwrap()),
        ("relu", x.relu().unwrap()),
        ("mul then add", x.mul(&y).unwrap().add(&constant(2.0)).unwrap()),
        ("add then relu", y.add(&x).unwrap().relu().unwrap()),
        ("sumRows", x.sum_rows().unwrap()),
        ("maxRows", x.reduce(Reduce::Max).unwrap()),
        ("minRows", x.reduce(Reduce::Min).unwrap()),
        ("meanRows", x.reduce(Reduce::Mean).unwrap()),
        ("logSumExpRows", x.reduce(Reduce::LogSumExp).unwrap()),
        ("topRows", x.reduce(Reduce::Top(cols.min(3))).unwrap()),
        ("transposed topRows", x.reduce(Reduce::Top(cols)).unwrap().transpose().unwrap()),
        // Rows moved after computing them, and added.
        ("a slice of a sum", sum.slice_rows(rows - 1, 1).unwrap()),
        ("a sum over a product", sum.concat_rows(&product).unwrap()),
        ("rows gathered from a sum", sum.gather(&numbers).unwrap()),
        ("moved three times", sum.gather(&numbers).unwrap().concat_rows(&sum).unwrap().transpose().unwrap()),
        ("matmulEach, NaN left", x.matmul_each(&turned, 1).unwrap()),
        ("matmulEach, NaN right", slot(1, shape, domain).matmul_each(&x.transpose().unwrap(), 1).unwrap()),
        ("squaredDistances", x.squared_distances(&y).unwrap()),
        ("squaredDistances, NaN second", y.squared_distances(&x).unwrap()),
        ("scatterAdd", x.scatter_add(&numbers, 1).unwrap()),
        ("scatterAdd, then sliced", x.scatter_add(&numbers, 1).unwrap().slice_rows(0, 1).unwrap()),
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
    // Every elementwise operation computes, the ones that only choose or clear a sign among them.
    for operation in Pair::ALL {
        graphs.push((operation.name(), x.pair(operation, &y).unwrap()));
        graphs.push((operation.name(), y.pair(operation, &x).unwrap()));
    }
    for operation in Map::ALL {
        graphs.push((operation.name(), x.map(operation).unwrap()));
    }
    graphs.push(("clamp", x.clamp(-1.0, 1.0).unwrap()));
    graphs.push(("scale", x.scale(3.0).unwrap()));
    graphs.push(("where, chosen", x.keep(&y, &constant(1.0)).unwrap()));
    graphs.push(("where, by a NaN", y.keep(&x, &x).unwrap()));
    graphs.push(("where, then moved", x.keep(&y, &y).unwrap().transpose().unwrap()));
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
            let mean = slot(0, shape, &domain).reduce(Reduce::Mean).unwrap();
            conforms_in_both_modes(&mean, &[(&opposed, shape)], &[NAN], "a mean of both infinities");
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
        // Whole rows, the last first.
        let given: [Input<'_>; 1] = [(&input, (rows, cols))];
        let last = &input[(rows - 1) * cols..];
        let sliced = x.slice_rows(rows - 1, 1).unwrap();
        conforms_in_both_modes(&sliced, &given, last, "sliceRows");
        let stacked = sliced.concat_rows(&x).unwrap();
        conforms_in_both_modes(&stacked, &given, &[last, &input].concat(), "concatRows");
        let numbers = [((rows - 1) as f32).to_bits(), 1 << 31];
        let gathered = x.gather(&slot(1, (2, 1), &domain)).unwrap();
        let expected = [last, &input[..cols]].concat();
        conforms_in_both_modes(&gathered, &[(&input, (rows, cols)), (&numbers, (2, 1))], &expected, "gather");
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
        for operation in Pair::ALL {
            conforms_in_both_modes(&x.pair(operation, &constant(ONE)).unwrap(), &[], &[NAN], operation.name());
            conforms_in_both_modes(&constant(ONE).pair(operation, &x).unwrap(), &[], &[NAN], operation.name());
        }
        for operation in Map::ALL {
            conforms_in_both_modes(&x.map(operation).unwrap(), &[], &[NAN], operation.name());
        }
        conforms_in_both_modes(&x.keep(&constant(ONE), &constant(ONE)).unwrap(), &[], &[NAN], "a folded where");
        let bound = constant(ONE).clamp(f32::from_bits(bits), 1.0).unwrap();
        conforms_in_both_modes(&bound, &[], &[NAN], "a folded clamp");
        // Bounds that are NaN, and a value that is not.
        let shape = (1, 11);
        let ones = [ONE; 11];
        for (least, most) in [(f32::from_bits(bits), 1.0), (-1.0, f32::from_bits(bits))] {
            let clamped = slot(0, shape, &domain).clamp(least, most).unwrap();
            conforms_in_both_modes(&clamped, &[(&ones, shape)], &[NAN; 11], "a clamp to NaN");
        }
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

/// The approximated operations as the page words them, one step at a time, before the rounding to f32.
mod page {
    use crate::compute::Map;

    const LN2_HIGH: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LOW: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

    fn factorial(n: u32) -> f64 {
        (2..=n).map(f64::from).product()
    }
    /// `tail(x)` and `scale(x)`.
    fn parts(x: f64) -> (f64, f64) {
        let one_over = |n: u32| 1.0 / factorial(n);
        let q = x * f64::from_bits(0x3ff7_1547_652b_82fe) + 6_755_399_441_055_744.0;
        let k = q - 6_755_399_441_055_744.0;
        let r = (x - k * LN2_HIGH) - k * LN2_LOW;
        let (r2, r4) = (r * r, (r * r) * (r * r));
        let low = (one_over(2) + r * one_over(3)) + r2 * (one_over(4) + r * one_over(5));
        let middle = (one_over(6) + r * one_over(7)) + r2 * (one_over(8) + r * one_over(9));
        let high = (one_over(10) + r * one_over(11)) + r2 * (one_over(12) + r * one_over(13));
        #[allow(clippy::cast_possible_truncation)]
        (r + r2 * (low + r4 * (middle + r4 * high)), 2f64.powi(k as i32))
    }
    fn exp(x: f64) -> f64 {
        let (tail, scale) = parts(x);
        (1.0 + tail) * scale
    }
    fn hold(x: f64, limit: f64) -> f64 {
        if x > limit {
            limit
        } else if x < -limit {
            -limit
        } else {
            x
        }
    }
    /// The logarithm of a finite `x` above zero.
    fn log(x: f64) -> f64 {
        let least = f64::from_bits(0x3fe6_a09e_0000_0000);
        let (mut m, mut e) = (x, 0.0);
        while m >= 2.0 * least {
            (m, e) = (m / 2.0, e + 1.0);
        }
        while m < least {
            (m, e) = (m * 2.0, e - 1.0);
        }
        let s = (m - 1.0) / (m + 1.0);
        let z = s * s;
        let (z2, z4) = (z * z, (z * z) * (z * z));
        let low = (1.0 / 3.0 + z * (1.0 / 5.0)) + z2 * (1.0 / 7.0 + z * (1.0 / 9.0));
        let middle = (1.0 / 11.0 + z * (1.0 / 13.0)) + z2 * (1.0 / 15.0 + z * (1.0 / 17.0));
        let high = 1.0 / 19.0 + z * (1.0 / 21.0);
        let p = 2.0 * s + (2.0 * s) * (z * (low + z4 * (middle + z4 * high)));
        e * LN2_HIGH + (p + e * LN2_LOW)
    }
    pub(super) fn of(operation: Map, x: f32) -> f64 {
        let x = f64::from(x);
        match operation {
            Map::Exp => exp(hold(x, 104.0)),
            Map::Log => log(x),
            Map::Sigmoid => 1.0 / (1.0 + exp(hold(-x, 104.0))),
            Map::Tanh if x == 0.0 => x,
            Map::Tanh => {
                let (tail, scale) = parts(2.0 * hold(x, 20.0));
                let t = scale * tail + (scale - 1.0);
                t / (t + 2.0)
            }
            Map::Silu if x < -120.0 => -0.0,
            Map::Silu => x / (1.0 + exp(hold(-x, 120.0))),
            Map::Gelu => {
                let cubed = f64::from_bits(0x3fa6_e4e2_6d48_01f7) * ((x * x) * x);
                let w = f64::from_bits(0xbff9_8845_33d4_3651) * (x + cubed);
                if w > 120.0 { -0.0 } else { x / (1.0 + exp(hold(w, 120.0))) }
            }
            exact => unreachable!("{exact:?} is not approximated"),
        }
    }
}

/// Every f64 step shows here: rounded to f32, nearly any change to one would not.
#[test]
fn approximated_operations_take_the_pages_steps_before_they_round() {
    type Wide = fn(f32) -> f64;
    let operations: [(Map, Wide); 6] = [
        (Map::Exp, math::exp_wide),
        (Map::Log, |x| math::log_wide(f64::from(x))),
        (Map::Sigmoid, math::sigmoid_wide),
        (Map::Tanh, math::tanh_wide),
        (Map::Silu, math::silu_wide),
        (Map::Gelu, math::gelu_wide),
    ];
    let mut random = super::tests::Random(0x2545_f491_4f6c_dd1d);
    let mut samples = values(&[0, 1 << 31, 1, 0x8000_0001, 0x007f_ffff, 0x0080_0000, 0x7f7f_ffff, 0xff7f_ffff]);
    // The edges where an operation holds its argument or gives a zero outright.
    samples.extend([20.0f32, 104.0, 120.0, 10.8].iter().flat_map(|edge| {
        (-40i32..40).flat_map(move |step| {
            let near = f32::from_bits(edge.to_bits().wrapping_add_signed(step));
            [near, -near]
        })
    }));
    for _ in 0..40_000 {
        #[allow(clippy::cast_possible_truncation)]
        let bits = random.next() as u32;
        samples.push(f32::from_bits(bits));
        // Any sign and mantissa, from 2^-12 to 2^8, where the functions do their work.
        samples.push(f32::from_bits(bits & 0x807f_ffff | (115 + (bits >> 23) % 20) << 23));
    }
    for (operation, wide) in operations {
        for &x in samples.iter().filter(|x| x.is_finite() && (operation != Map::Log || **x > 0.0)) {
            let (given, page) = (wide(x), page::of(operation, x));
            assert_eq!(given.to_bits(), page.to_bits(), "{operation:?} of {x:e} ({:#010x})", x.to_bits());
            #[allow(clippy::cast_possible_truncation)]
            let rounded = page as f32;
            assert_eq!(operation.of(x).to_bits(), rounded.to_bits(), "{operation:?} of {x:e}, rounded");
        }
    }
}

/// Bits from a program written in another language from the page alone.
#[test]
#[allow(clippy::too_many_lines)] // Most of them are the fixtures.
fn approximated_operations_have_the_pages_bits() {
    const INPUTS: [u32; 13] = [
        ONE,
        0xbf80_0000,
        0x3f00_0000,
        0xc020_0000,
        0x40e0_0000,
        0xc110_0000,
        0x3a83_126f,
        0xc2c8_0000,
        0x42b0_0000,
        0x3f31_7218,
        0xbeaa_aaab,
        0x0000_0007,
        0x4188_0000,
    ];
    const RESULTS: [(Map, [u32; 13]); 5] = [
        (
            Map::Exp,
            [
                0x402d_f854,
                0x3ebc_5ab2,
                0x3fd3_094c,
                0x3da8_1c2e,
                0x4489_1443,
                0x3901_6791,
                0x3f80_20c9,
                0x0000_001b,
                0x7ef8_82b7,
                0x4000_0000,
                0x3f37_6e98,
                ONE,
                0x4bb8_49a4,
            ],
        ),
        (
            Map::Sigmoid,
            [
                0x3f3b_26a8,
                0x3e89_b2b1,
                0x3f1f_597f,
                0x3d9b_5b89,
                0x3f7f_c44b,
                0x3901_637b,
                0x3f00_1062,
                0x0000_001b,
                ONE,
                0x3f2a_aaab,
                0x3ed5_b95c,
                0x3f00_0000,
                0x3f7f_ffff,
            ],
        ),
        (
            Map::Tanh,
            [
                0x3f42_f7d6,
                0xbf42_f7d6,
                0x3eec_9a9f,
                0xbf7c_92c1,
                0x3f7f_ffe4,
                0xbf7f_ffff,
                0x3a83_126c,
                0xbf80_0000,
                ONE,
                0x3f19_999a,
                0xbea4_9d52,
                0x0000_0007,
                ONE,
            ],
        ),
        (
            Map::Silu,
            [
                0x3f3b_26a8,
                0xbe89_b2b1,
                0x3e9f_597f,
                0xbe42_326b,
                0x40df_cbc2,
                0xba91_8fea,
                0x3a03_2336,
                0x8000_0a5f,
                0x42b0_0000,
                0x3eec_9820,
                0xbe0e_7b93,
                0x0000_0004,
                0x4188_0000,
            ],
        ),
        (
            Map::Gelu,
            [
                0x3f57_585c,
                0xbe22_9e91,
                0x3eb1_016d,
                0xbc77_23ff,
                0x40e0_0000,
                0x9129_6a98,
                0x3a03_2d35,
                0x8000_0000,
                0x42b0_0000,
                0x3f06_1daf,
                0xbdfc_3687,
                0x0000_0004,
                0x4188_0000,
            ],
        ),
    ];
    const POSITIVE: [u32; 12] = [
        0x0000_0001,
        0x007f_ffff,
        0x3f80_0001,
        0x3f7f_ffff,
        0x3f35_04f3,
        0x3f35_04f4,
        0x3fb5_04f3,
        0x3fb5_04f4,
        0x4000_0000,
        0x4120_0000,
        0x7f7f_ffff,
        0x3dcc_cccd,
    ];
    const LOGARITHMS: [u32; 12] = [
        0xc2ce_8ed0,
        0xc2ae_ac50,
        0x33ff_ffff,
        0xb380_0000,
        0xbeb1_7219,
        0xbeb1_7216,
        0x3eb1_7217,
        0x3eb1_721a,
        0x3f31_7218,
        0x4013_5d8e,
        0x42b1_7218,
        0xc013_5d8e,
    ];
    let domain = domain();
    for (operation, expected) in RESULTS {
        let expr = slot(0, (1, 13), &domain).map(operation).unwrap();
        conforms_in_both_modes(&expr, &[(&INPUTS, (1, 13))], &expected, operation.name());
    }
    let logarithm = slot(0, (1, 12), &domain).map(Map::Log).unwrap();
    conforms_in_both_modes(&logarithm, &[(&POSITIVE, (1, 12))], &LOGARITHMS, "log");
}

/// Where taking a constant from a product may round once, and where no subtraction may.
#[test]
fn only_a_constant_taken_from_a_product_may_fuse() {
    let domain = domain();
    // (1 + 2^-12)^2 is 1 + 2^-11 + 2^-24, whose last term the product's rounding loses.
    let (inputs, shape) = ([0x3f80_0800u32; 9], (1, 9));
    let x = slot(0, shape, &domain);
    let square = x.mul(&x).unwrap();
    let (twice, once) = (0x0000_0000u32, 0x3380_0000u32);
    let taken = Expr::constant(f32::from_bits(0x3f80_1000), domain.clone()).unwrap();
    let constant = square.pair(Pair::Sub, &taken).unwrap();
    conforms(&constant, &[(&inputs, shape)], &[twice; 9], "a product less a constant");
    for (way, actual) in every_way(&constant, &[(&inputs, shape)], Numeric::Fast) {
        assert!(actual.iter().all(|bits| [twice, once].contains(bits)), "{way}: {:?}", hex(&actual));
    }
    let other = [0x3f80_1000u32; 9];
    let varying = square.pair(Pair::Sub, &slot(1, shape, &domain)).unwrap();
    conforms_in_both_modes(&varying, &[(&inputs, shape), (&other, shape)], &[twice; 9], "a product less a slot");
    let reversed = taken.pair(Pair::Sub, &square).unwrap();
    conforms_in_both_modes(&reversed, &[(&inputs, shape)], &[twice; 9], "a constant less a product");
}

/// Bits from a program written in another language from the page alone. In all but three of these the
/// greatest element and the logarithm nearly cancel, so the result is made of their last f64 bits and a
/// step taken any other way shows.
#[test]
fn the_log_of_a_sum_of_exponentials_has_the_pages_bits() {
    const ROWS: [(&[u32], u32); 7] = [
        (&[0xbf31_7218; 2], 0xb102_e308),
        (&[0xbf8c_9f54; 3], 0xb2aa_5f9f),
        (&[0xc000_0000, 0xbf80_0000, 0xbfc0_0000, 0xbf00_0000, 0xc040_0000], 0x3ea5_e4c7),
        (&[0x447a_0000, 0x447a_0000, 0xff80_0000], 0x447a_2c5d),
        (
            &[
                0x3f80_0000,
                0x4000_0000,
                0x4040_0000,
                0x4080_0000,
                0x40a0_0000,
                0x40c0_0000,
                0x40e0_0000,
                0x4100_0000,
                0x4110_0000,
            ],
            0x4117_563a,
        ),
        (&[0xbf8c_9f54, 0xbf8c_9f53, 0xbf8c_9f55], 0xb2aa_5f9c),
        (&[0xc005_1592; 8], 0xb1c4_548d),
    ];
    let domain = domain();
    for (row, expected) in ROWS {
        for rows in [1, 3] {
            let expr = slot(0, (rows, row.len()), &domain).reduce(Reduce::LogSumExp).unwrap();
            let input = row.repeat(rows);
            conforms_in_both_modes(&expr, &[(&input, (rows, row.len()))], &vec![expected; rows], "logSumExpRows");
        }
    }
}

/// A row past one block of exponentials, where the greatest element and the logarithm cancel until the
/// last places of the `f64` total show. Lanes added in pairs, one running sum, and lanes that start
/// again in a later block each give `0x3110_ba8a`.
#[test]
fn the_log_of_a_wide_rows_sum_keeps_its_lanes() {
    const COLUMNS: u16 = 40;
    let base = f32::from_bits(0xc035_ecbb);
    let row: Vec<u32> = (0..COLUMNS).map(|col| (base + -f32::from(col * 34 % 41) / 20.0).to_bits()).collect();
    let domain = domain();
    for rows in [1, 3] {
        let shape = (rows, row.len());
        let expr = slot(0, shape, &domain).reduce(Reduce::LogSumExp).unwrap();
        conforms_in_both_modes(&expr, &[(&row.repeat(rows), shape)], &vec![0x3110_ba88; rows], "a wide logSumExpRows");
    }
}

/// What a reduction chooses, and the two roundings and the order of a mean.
#[test]
fn row_reductions_choose_and_round_as_the_page_says() {
    const MINUS: u32 = 1 << 31;
    const LESS_INF: u32 = 0xff80_0000;
    // 2^24 + 1 + 1 - 2^24 is 0 from the left. (1 + 2^-24) / 2 loses the last term before it is halved.
    let cases: &[(Reduce, &[u32], &[u32])] = &[
        (Reduce::Mean, &[0x4b80_0000, ONE, ONE, 0xcb80_0000], &[0]),
        (Reduce::Mean, &[ONE, 0x3380_0000], &[0x3f00_0000]),
        (Reduce::Mean, &[ONE, ONE, 0], &[0x3f2a_aaab]),
        (Reduce::Mean, &[0x7f7f_ffff, 0x7f7f_ffff], &[INF]),
        (Reduce::Mean, &[MINUS, MINUS], &[0]),
        (Reduce::Mean, &[1, 0], &[0]),
        (Reduce::Max, &[MINUS, 0, MINUS], &[0]),
        (Reduce::Min, &[0, MINUS, 0], &[MINUS]),
        (Reduce::Max, &[LESS_INF, 0x8000_0001], &[0x8000_0001]),
        (Reduce::Min, &[INF, 1, 2], &[1]),
        (Reduce::ArgMax, &[MINUS, 0, ONE, ONE], &[0x4000_0000]),
        (Reduce::ArgMax, &[MINUS, 0], &[0]),
        (Reduce::ArgMin, &[0, MINUS], &[0]),
        (Reduce::ArgMax, &[INF, 0xffc1_2345, 0x7f80_0001], &[ONE]),
        (Reduce::ArgMin, &[LESS_INF, 0xffc1_2345, 0x7f80_0001], &[ONE]),
        (Reduce::Top(4), &[MINUS, 0xff80_0001, 0, INF, 0x7fc0_0001], &[NAN, NAN, INF, MINUS]),
        (Reduce::Top(2), &[0, MINUS, LESS_INF], &[0, MINUS]),
        (Reduce::LogSumExp, &[LESS_INF, LESS_INF], &[LESS_INF]),
        (Reduce::LogSumExp, &[LESS_INF, INF], &[INF]),
        (Reduce::LogSumExp, &[MINUS], &[0]),
    ];
    let domain = domain();
    for (operation, row, expected) in cases {
        for rows in [1, 2, 5] {
            let expr = slot(0, (rows, row.len()), &domain).reduce(*operation).unwrap();
            let label = format!("{operation:?} of {:?}", hex(row));
            conforms_in_both_modes(&expr, &[(&row.repeat(rows), (rows, row.len()))], &expected.repeat(rows), &label);
        }
    }
}

/// Updates are added from `+0` in their own order, and a row none names is `+0`.
#[test]
fn scattered_rows_are_added_in_the_order_of_the_updates() {
    const MINUS: u32 = 1 << 31;
    const BIG: u32 = 0x4b80_0000;
    const LESS: u32 = 0xcb80_0000;
    let domain = domain();
    // 2^24, 1, 1 and -2^24 add to 0 in this order and to 2 with the last one second. The second column
    // is one update of -0, which +0 takes in, and the third a NaN with a payload.
    let updates = [
        BIG,
        0,
        0, //
        ONE,
        MINUS,
        0xffc1_2345, //
        ONE,
        0,
        0, //
        LESS,
        0,
        0, //
        BIG,
        MINUS,
        0, //
        LESS,
        MINUS,
        0, //
        ONE,
        MINUS,
        0, //
        ONE,
        MINUS,
        1,
    ];
    let numbers = [0, 0, 0, 0, ONE, ONE, ONE, ONE];
    let expected = [0, 0, NAN, 0x4000_0000, 0, 1, 0, 0, 0];
    let inputs: [Input<'_>; 2] = [(&updates, (8, 3)), (&numbers, (8, 1))];
    let expr = slot(0, (8, 3), &domain).scatter_add(&slot(1, (8, 1), &domain), 3).unwrap();
    conforms_in_both_modes(&expr, &inputs, &expected, "scatterAdd");
}

/// Three roundings a column, in order, and the same bits in both modes, where a product would fuse.
#[test]
fn squared_distances_round_each_difference_square_and_sum() {
    let domain = domain();
    // Columns of `x - y`, and the result worked out by hand.
    let cases: &[(&[u32], &[u32], u32)] = &[
        // (1 + 2^-12)^2 is 1 + 2^-11 + 2^-24, whose last term the square's rounding loses before 2^-24
        // is added to it, a tie that goes down to the even neighbor. Fused, it is 1 + 2^-11 + 2^-23.
        (&[0x3980_0000, 0x3f80_0800], &[0, 0], 0x3f80_1000),
        // 1 - 2^-25 is a tie between 1 and the value below, and goes to 1.
        (&[ONE], &[0x3300_0000], ONE),
        // 2^-75 squared is half the least subnormal, a tie, and goes to +0.
        (&[0x1a00_0000; 3], &[0; 3], 0),
        // 2^64 squared overflows.
        (&[0x5f80_0000], &[0], INF),
        (&[1 << 31], &[0], 0),
        (&[INF], &[INF], NAN),
        (&[INF], &[0xff80_0000], INF),
        (&[0x4040_0000, 0x4080_0000], &[0, 0], 0x41c8_0000),
    ];
    for (x, y, expected) in cases {
        let cols = x.len();
        for (rows, others) in [(1, 1), (3, 2), (2, 9)] {
            let expr = slot(0, (rows, cols), &domain).squared_distances(&slot(1, (others, cols), &domain)).unwrap();
            let (from, to) = (x.repeat(rows), y.repeat(others));
            let inputs: [Input<'_>; 2] = [(&from, (rows, cols)), (&to, (others, cols))];
            conforms_in_both_modes(&expr, &inputs, &vec![*expected; rows * others], "squaredDistances");
        }
    }
}
