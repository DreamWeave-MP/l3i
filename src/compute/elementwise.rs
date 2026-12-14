//! The elementwise operations beyond addition, multiplication and the rectifier: each one's special
//! values as the contract words them, in every form an operand takes and every way a program runs.
#![allow(clippy::float_cmp)]
use super::tests::{assert_same, domain, floats, isas, read, tensor};
use crate::compute::*;

const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;
/// A subnormal.
const TINY: f32 = f32::MIN_POSITIVE / 8.0;
/// Elements of a whole operand: two vectors of eight and a remainder.
const WIDTH: usize = 19;

/// How one operand reaches an operation: a slot of the output's shape, a slot of one element that
/// broadcasts, or a constant of the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Whole,
    One,
    Constant,
}
/// Every way to give `count` operands.
fn forms(count: usize) -> Vec<Vec<Form>> {
    let mut all = vec![Vec::new()];
    for _ in 0..count {
        all = all
            .into_iter()
            .flat_map(|given| {
                [Form::Whole, Form::One, Form::Constant].map(|form| given.iter().copied().chain([form]).collect())
            })
            .collect();
    }
    all
}
fn every_isa() -> Vec<Isa> {
    let mut all = isas();
    all.extend(Isa::Fma.available().then_some(Isa::Fma));
    all
}

/// `build` of `values`, each given in its form, run every way a program runs: the reference, the kept
/// route, and each instantiation's kernels a chunk of several sizes at a time, strict and fast. Every
/// element of every result is `expected`, bit for bit, and `NAN` here is the one NaN arithmetic gives.
fn check(name: &str, build: &dyn Fn(&[Expr]) -> Expr, values: &[f32], given: &[Form], expected: f32) {
    let budget = Budget::new(1 << 20);
    let domain = domain();
    let mut tensors = Vec::new();
    let mut operands = Vec::new();
    for (value, form) in values.iter().zip(given) {
        let shape = match form {
            Form::Whole => Shape::Matrix(1, WIDTH),
            Form::One => Shape::Matrix(1, 1),
            Form::Constant => {
                operands.push(Expr::constant(*value, domain.clone()).unwrap());
                continue;
            }
        };
        operands.push(Expr::slot(tensors.len(), shape, domain.clone()).unwrap());
        tensors.push(tensor(&vec![*value; shape.elements().unwrap()], shape, &budget));
    }
    let root = build(&operands);
    let context = format!("{name}{values:?} as {given:?}");
    let refs: Vec<&Tensor> = tensors.iter().collect();
    let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
    for numeric in [Numeric::Strict, Numeric::Fast] {
        let program = root.compile_with(numeric).unwrap();
        let expected = vec![expected; program.output_shape().elements().unwrap()];
        let reference = program.run_reference(&views, &budget).unwrap();
        assert_same(&read(&reference), &expected, &format!("{context}: the reference, {numeric:?}"));
        assert_same(&read(&program.run(&refs, &budget).unwrap()), &expected, &format!("{context}: run, {numeric:?}"));
        for isa in every_isa() {
            for chunk in [1, 3, 8, CHUNK] {
                let mut out = vec![0x55u8; expected.len() * 4];
                program.run_with(&views, &mut out, &budget, isa, chunk).unwrap();
                assert_same(&floats(&out), &expected, &format!("{context}: {isa:?}, {chunk} at a time, {numeric:?}"));
            }
        }
    }
}

fn pairs(operation: Pair, rows: &[(f32, f32, f32)]) {
    for &(a, b, expected) in rows {
        for given in forms(2) {
            check(operation.name(), &|x| x[0].pair(operation, &x[1]).unwrap(), &[a, b], &given, expected);
        }
    }
}
fn maps(operation: Map, rows: &[(f32, f32)]) {
    for &(value, expected) in rows {
        for given in forms(1) {
            check(operation.name(), &|x| x[0].map(operation).unwrap(), &[value], &given, expected);
        }
    }
}

#[test]
fn differences_and_quotients_are_the_ieee_ones_in_every_form() {
    pairs(
        Pair::Sub,
        &[
            (1.0, 0.75, 0.25),
            (1.0, 1.0, 0.0),
            (-0.0, 0.0, -0.0),
            (0.0, -0.0, 0.0),
            (0.0, 0.0, 0.0),
            (-0.0, -0.0, 0.0),
            (INF, INF, NAN),
            (INF, -INF, INF),
            (NAN, 1.0, NAN),
            (1.0, NAN, NAN),
            // A tie rounds to the even neighbour, and the largest difference overflows.
            (16_777_216.0, -1.0, 16_777_216.0),
            (f32::MAX, -f32::MAX, INF),
            (f32::MIN_POSITIVE, TINY, 7.0 * TINY),
        ],
    );
    pairs(
        Pair::Div,
        &[
            (6.0, 3.0, 2.0),
            (1.0, 3.0, 1.0 / 3.0),
            (1.0, 0.0, INF),
            (-1.0, 0.0, -INF),
            (1.0, -0.0, -INF),
            (0.0, 0.0, NAN),
            (0.0, 5.0, 0.0),
            (-0.0, 5.0, -0.0),
            (INF, INF, NAN),
            (1.0, INF, 0.0),
            (-1.0, INF, -0.0),
            (NAN, 1.0, NAN),
            (1.0, NAN, NAN),
            (f32::MIN_POSITIVE, 8.0, TINY),
            (f32::MAX, 0.5, INF),
        ],
    );
}

#[test]
fn the_lesser_and_the_greater_give_nan_for_nan_and_order_the_zeros_in_every_form() {
    pairs(
        Pair::Min,
        &[
            (1.0, 2.0, 1.0),
            (2.0, 1.0, 1.0),
            (3.0, 3.0, 3.0),
            (-0.0, 0.0, -0.0),
            (0.0, -0.0, -0.0),
            (0.0, 0.0, 0.0),
            (-0.0, -0.0, -0.0),
            (NAN, 1.0, NAN),
            (1.0, NAN, NAN),
            (NAN, NAN, NAN),
            (NAN, INF, NAN),
            (-INF, NAN, NAN),
            (-INF, INF, -INF),
            (INF, 1.0, 1.0),
            (TINY, -TINY, -TINY),
        ],
    );
    pairs(
        Pair::Max,
        &[
            (1.0, 2.0, 2.0),
            (2.0, 1.0, 2.0),
            (3.0, 3.0, 3.0),
            (-0.0, 0.0, 0.0),
            (0.0, -0.0, 0.0),
            (0.0, 0.0, 0.0),
            (-0.0, -0.0, -0.0),
            (NAN, 1.0, NAN),
            (1.0, NAN, NAN),
            (NAN, NAN, NAN),
            (NAN, -INF, NAN),
            (INF, NAN, NAN),
            (-INF, INF, INF),
            (-INF, 1.0, 1.0),
            (TINY, -TINY, TINY),
        ],
    );
}

#[test]
fn magnitudes_and_roots_keep_the_contracts_words_in_every_form() {
    maps(Map::Abs, &[(1.5, 1.5), (-1.5, 1.5), (-0.0, 0.0), (0.0, 0.0), (-INF, INF), (NAN, NAN), (-TINY, TINY)]);
    // Only the sign goes, here. A program then gives the one NaN, as `conformance` has it.
    assert_eq!(math::abs(f32::from_bits(0xffc0_0001)).to_bits(), 0x7fc0_0001);
    maps(
        Map::Sqrt,
        &[
            (4.0, 2.0),
            (0.25, 0.5),
            (2.0, std::f32::consts::SQRT_2),
            (0.0, 0.0),
            (-0.0, -0.0),
            (-1.0, NAN),
            (-TINY, NAN),
            (INF, INF),
            (-INF, NAN),
            (NAN, NAN),
            // 2^-128, a subnormal, has the root 2^-64.
            (f32::MIN_POSITIVE / 4.0, 2.0f32.powi(-64)),
        ],
    );
    maps(
        Map::Rsqrt,
        &[
            (4.0, 0.5),
            (0.25, 2.0),
            // The root rounds, and then the quotient does: not the nearest value to the exact one.
            (2.0, 1.0 / std::f32::consts::SQRT_2),
            (0.0, INF),
            (-0.0, -INF),
            (-1.0, NAN),
            (INF, 0.0),
            (-INF, NAN),
            (NAN, NAN),
        ],
    );
}

#[test]
fn a_bound_and_a_scale_keep_the_contracts_words_in_every_form() {
    let rows = [
        // (value, least, most, expected)
        (0.5, 0.0, 1.0, 0.5),
        (-2.0, 0.0, 1.0, 0.0),
        (2.0, 0.0, 1.0, 1.0),
        (INF, 0.0, 1.0, 1.0),
        (-INF, 0.0, 1.0, 0.0),
        (3.0, -INF, INF, 3.0),
        // Bounds that cross give the upper one, whatever the value.
        (0.5, 1.0, 0.0, 0.0),
        (5.0, 1.0, 0.0, 0.0),
        (-5.0, 1.0, 0.0, 0.0),
        // A NaN value or bound gives NaN.
        (NAN, 0.0, 1.0, NAN),
        (0.5, NAN, 1.0, NAN),
        (0.5, 0.0, NAN, NAN),
        // The zeros are ordered: the greater of them is +0 and the lesser -0.
        (-0.0, 0.0, 1.0, 0.0),
        (0.0, -0.0, 1.0, 0.0),
        (-0.0, -1.0, -0.0, -0.0),
        (0.0, -1.0, -0.0, -0.0),
    ];
    for (value, least, most, expected) in rows {
        for given in forms(1) {
            let name = format!("clamp({least:?}, {most:?})");
            check(&name, &|x| x[0].clamp(least, most).unwrap(), &[value], &given, expected);
        }
    }
    let scaled = [
        (2.0, 3.0, 6.0),
        (-0.0, 2.0, -0.0),
        (INF, 0.0, NAN),
        (TINY, 3.0, 3.0 * TINY),
        (1.000_000_1, 0.999_999_9, 1.000_000_1f32 * 0.999_999_9f32),
    ];
    for (value, factor, expected) in scaled {
        for given in forms(1) {
            check(&format!("scale({factor:?})"), &|x| x[0].scale(factor).unwrap(), &[value], &given, expected);
        }
    }
}

#[test]
fn a_value_is_kept_only_where_its_condition_is_greater_than_zero_in_every_form() {
    let rows = [
        // (value, condition, other, expected)
        (1.0, 1.0, 2.0, 1.0),
        (1.0, TINY, 2.0, 1.0),
        (1.0, INF, 2.0, 1.0),
        (1.0, 0.0, 2.0, 2.0),
        (1.0, -0.0, 2.0, 2.0),
        (1.0, NAN, 2.0, 2.0),
        (1.0, -1.0, 2.0, 2.0),
        (1.0, -INF, 2.0, 2.0),
        (1.0, -TINY, 2.0, 2.0),
        // What is not chosen does not reach the result.
        (NAN, 0.0, 2.0, 2.0),
        (1.0, 1.0, NAN, 1.0),
        (NAN, 1.0, 2.0, NAN),
        (1.0, 0.0, NAN, NAN),
        // What is chosen arrives bit for bit.
        (-0.0, 1.0, 0.0, -0.0),
        (0.0, -1.0, -0.0, -0.0),
    ];
    for (value, condition, other, expected) in rows {
        for given in forms(3) {
            check("where", &|x| x[0].keep(&x[1], &x[2]).unwrap(), &[value, condition, other], &given, expected);
        }
    }
}

/// Three operands of three shapes, against a loop written here.
#[test]
fn a_selection_broadcasts_its_three_operands_together() {
    let budget = Budget::new(1 << 20);
    let domain = domain();
    let (rows, cols) = (3, 5);
    let value: Vec<f32> = (0..rows * cols).map(|i| i as f32 + 0.5).collect();
    let condition = [1.0, -1.0, 0.0];
    let other: Vec<f32> = (0..cols).map(|i| -(i as f32) - 1.0).collect();
    let tensors = [
        tensor(&value, Shape::Matrix(rows, cols), &budget),
        tensor(&condition, Shape::Matrix(rows, 1), &budget),
        tensor(&other, Shape::Matrix(1, cols), &budget),
    ];
    let slot = |id: usize| Expr::slot(id, tensors[id].shape(), domain.clone()).unwrap();
    let program = slot(0).keep(&slot(1), &slot(2)).unwrap().compile().unwrap();
    assert_eq!(program.output_shape(), Shape::Matrix(rows, cols));
    let mut expected = Vec::new();
    for row in 0..rows {
        for col in 0..cols {
            expected.push(if condition[row] > 0.0 { value[row * cols + col] } else { other[col] });
        }
    }
    let refs: Vec<&Tensor> = tensors.iter().collect();
    assert_same(&read(&program.run(&refs, &budget).unwrap()), &expected, "run");
    let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
    assert_same(&read(&program.run_reference(&views, &budget).unwrap()), &expected, "the reference");
    // The condition's shape alone can be the output's.
    let wide = Expr::slot(0, Shape::Matrix(1, 1), domain.clone())
        .unwrap()
        .keep(
            &Expr::slot(1, Shape::Matrix(2, 3), domain.clone()).unwrap(),
            &Expr::constant(7.0, domain.clone()).unwrap(),
        )
        .unwrap();
    assert_eq!(wide.compile().unwrap().output_shape(), Shape::Matrix(2, 3));
}

#[test]
fn operands_that_cannot_broadcast_or_belong_elsewhere_are_refused() {
    let domain = domain();
    let elsewhere = super::tests::domain();
    let slot = |id: usize, rows: usize, cols: usize| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let (a, b, c) = (slot(0, 2, 3), slot(1, 3, 2), slot(2, 2, 3));
    for operation in Pair::ALL {
        assert!(a.pair(operation, &b).is_err(), "{operation:?}");
        let foreign = Expr::slot(1, Shape::Matrix(2, 3), elsewhere.clone()).unwrap();
        assert!(a.pair(operation, &foreign).is_err(), "{operation:?} across domains");
    }
    assert!(a.keep(&b, &c).is_err());
    assert!(a.keep(&c, &b).is_err());
    assert!(b.keep(&a, &c).is_err());
    let foreign = Expr::slot(1, Shape::Matrix(2, 3), elsewhere.clone()).unwrap();
    assert!(a.keep(&foreign, &c).is_err());
    assert!(a.keep(&c, &foreign).is_err());
    assert!(foreign.keep(&a, &c).is_err());
    // What was refused holds no node, and a scale holds two: its constant and its product.
    let before = domain.live_nodes();
    let scaled = a.scale(2.0).unwrap();
    assert_eq!(domain.live_nodes(), before + 2);
    drop(scaled);
    assert_eq!(domain.live_nodes(), before);
}

/// Each of these operations is a loop by itself: it joins no tile, and alone it is the program's kept
/// route. Taking a constant away is the exception, being an addition.
#[test]
fn an_operation_is_a_tile_by_itself_and_alone_it_keeps_its_loop() {
    let budget = Budget::new(1 << 20);
    let domain = domain();
    let shape = Shape::Matrix(2, 6);
    let slot = |id: usize| Expr::slot(id, shape, domain.clone()).unwrap();
    let (x, y, z) = (slot(0), slot(1), slot(2));
    let tiles =
        |program: &Program| program.dump().lines().filter(|line| line.trim_start().starts_with("strict")).count();
    let values: Vec<f32> = (0..12).map(|i| i as f32 - 5.5).collect();
    let held = tensor(&values, shape, &budget);
    let mut alone: Vec<(String, Expr, usize)> = Vec::new();
    for operation in Pair::ALL {
        alone.push((operation.name().into(), x.pair(operation, &y).unwrap(), 2));
    }
    for operation in Map::ALL {
        alone.push((operation.name().into(), x.map(operation).unwrap(), 1));
    }
    alone.push(("clamp".into(), x.clamp(-1.0, 1.0).unwrap(), 1));
    alone.push(("where".into(), x.keep(&y, &z).unwrap(), 3));
    for (name, root, inputs) in alone {
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = root.compile_with(numeric).unwrap();
            assert_eq!(tiles(&program), 1, "{name}:\n{}", program.dump());
            assert!(program.keeps_its_loop(), "{name}, {numeric:?}");
            let views = vec![held.borrow(); inputs];
            let mut out = vec![0x55u8; 48];
            assert!(program.runs_by_its_route(&views, &mut out), "{name}, {numeric:?}");
            let reference = program.run_reference(&views, &budget).unwrap();
            assert_same(&floats(&out), &read(&reference), &format!("{name}, {numeric:?}"));
        }
    }
    // Between other operations it is a loop of its own, and so are those on either side of it.
    let between = x.add(&y).unwrap().pair(Pair::Sub, &z).unwrap().mul(&x).unwrap().relu().unwrap().compile().unwrap();
    assert_eq!(tiles(&between), 3, "{}", between.dump());
    let after = x.add(&y).unwrap().mul(&z).unwrap().map(Map::Abs).unwrap().compile().unwrap();
    assert_eq!(tiles(&after), 2, "{}", after.dump());
    // After a sum of two products, which is a tile of a kind of its own, it is still a loop of its
    // own and not that tile's last step.
    let products = x.mul(&y).unwrap().add(&z.mul(&x).unwrap()).unwrap();
    let mut following: Vec<(String, Expr)> = Vec::new();
    for operation in Pair::ALL {
        following.push((operation.name().into(), products.pair(operation, &y).unwrap()));
    }
    for operation in Map::ALL {
        following.push((operation.name().into(), products.map(operation).unwrap()));
    }
    following.push(("clamp".into(), products.clamp(-1.0, 1.0).unwrap()));
    following.push(("where".into(), products.keep(&y, &z).unwrap()));
    for (name, root) in following {
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = root.compile_with(numeric).unwrap();
            assert_eq!(tiles(&program), 2, "{name} after two products:\n{}", program.dump());
            // Fused, the products round differently from the reference: only the strict ones are its bits.
            if numeric == Numeric::Strict {
                let views = vec![held.borrow(); 3];
                let mut out = vec![0x55u8; 48];
                program.run_into(&views, &mut out, &budget).unwrap();
                let reference = program.run_reference(&views, &budget).unwrap();
                assert_same(&floats(&out), &read(&reference), &format!("{name} after two products"));
            }
        }
    }
    // A constant taken away is its negation added, which joins what is around it.
    let two = Expr::constant(2.0, domain.clone()).unwrap();
    let taken = x.mul(&y).unwrap().pair(Pair::Sub, &two).unwrap().relu().unwrap().compile().unwrap();
    assert_eq!(tiles(&taken), 1, "{}", taken.dump());
    assert!(taken.dump().contains("Add Constant(-2.0)"), "{}", taken.dump());
    // A constant something is taken from stays a difference.
    let from = two.pair(Pair::Sub, &x).unwrap().relu().unwrap().compile().unwrap();
    assert_eq!(tiles(&from), 2, "{}", from.dump());
}

#[test]
fn lowering_takes_these_operations_and_the_shader_names_what_it_refuses() {
    let domain = domain();
    let shape = Shape::Matrix(1, 8);
    let slot = |id: usize| Expr::slot(id, shape, domain.clone()).unwrap();
    let (x, y, z) = (slot(0), slot(1), slot(2));
    let mut refused: Vec<(&str, Expr)> = vec![
        ("div", x.pair(Pair::Div, &y).unwrap()),
        ("min", x.pair(Pair::Min, &y).unwrap()),
        ("max", x.pair(Pair::Max, &y).unwrap()),
        ("clamp", x.clamp(0.0, 1.0).unwrap()),
        ("where", x.keep(&y, &z).unwrap()),
    ];
    for operation in Map::ALL {
        refused.push((operation.name(), x.map(operation).unwrap()));
    }
    for (name, root) in refused {
        let program = root.compile().unwrap();
        // The generated Luau has every operation, and works an approximation by this module's own
        // functions, never by Luau's math library; a program without one carries none of them.
        let approximated = Map::ALL.iter().any(|operation| operation.approximates() && operation.name() == name);
        let source = program.native_source().unwrap();
        assert_eq!(source.contains(&format!("l3i_{name}(")), approximated, "{name}");
        assert_eq!(source.contains("local function l3i_exp_parts"), approximated, "{name}");
        assert!(!source.contains("math.exp") && !source.contains("math.log"), "{name}");
        let refusal = program.shader_source("integer-exact").unwrap_err().to_string();
        assert!(refusal.contains(&format!("does not lower {name}")), "{name}: {refusal}");
    }
    // A difference of whole numbers is exact, so the shader takes it, within its range.
    let difference = x.pair(Pair::Sub, &y).unwrap();
    // An elementwise program over slots of one shape is one loop, reading its inputs where they are,
    // not a loop for each step with a buffer for each.
    let source = difference.compile().unwrap().native_source().unwrap();
    assert!(!source.contains("buffer.create") && !source.contains("local b0"), "{source}");
    assert!(difference.compile().unwrap().shader_source("integer-exact").unwrap().contains("v0-v1"));
    let mut wide = difference;
    for _ in 0..18 {
        wide = wide.pair(Pair::Sub, &wide.clone()).unwrap();
    }
    assert!(wide.compile().unwrap().shader_source("integer-exact").is_err(), "64 * 2^19 is past 2^24");
}

/// The platform's f64 function for each approximated operation, each within an f64 ulp or so of the
/// exact value: thirty bits finer than what is held to it.
fn oracle(operation: Map, x: f64) -> f64 {
    match operation {
        Map::Exp => x.exp(),
        Map::Log => x.ln(),
        Map::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        Map::Tanh => x.tanh(),
        // The limit below, which the quotient does not reach by itself.
        Map::Silu | Map::Gelu if x == f64::NEG_INFINITY => -0.0,
        Map::Silu => x / (1.0 + (-x).exp()),
        Map::Gelu => {
            let u = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
            x / (1.0 + (-2.0 * u).exp())
        }
        Map::Abs | Map::Sqrt | Map::Rsqrt => unreachable!("exact"),
    }
}
/// The distance between neighbouring f32 values at `value`.
fn ulp(value: f64) -> f64 {
    let magnitude = value.abs();
    if magnitude < f64::from(f32::MIN_POSITIVE) {
        2f64.powi(-149)
    } else {
        #[allow(clippy::cast_possible_truncation)]
        2f64.powi(magnitude.log2().floor() as i32 - 23)
    }
}
fn approximated() -> impl Iterator<Item = Map> {
    Map::ALL.into_iter().filter(|operation| operation.approximates())
}

/// Bit patterns of every kind, values across the range where each function does its work, values near
/// zero and every f32 near one, where a logarithm cancels if it is going to.
#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn approximated_operations_stay_within_their_bound_of_the_platforms_f64_functions() {
    let mut random = super::tests::Random(0x9e37_79b9_7f4a_7c15);
    let mut samples: Vec<f32> = Vec::new();
    let unit = |random: &mut super::tests::Random| (random.next() >> 11) as f64 / (1u64 << 53) as f64;
    for _ in 0..150_000 {
        samples.push(f32::from_bits(random.next() as u32));
        samples.push(((unit(&mut random) - 0.5) * 240.0) as f32);
        samples.push(((unit(&mut random) - 0.5) * 4.0) as f32);
    }
    samples.extend((0..100_000u32).map(|step| f32::from_bits(0x3f80_0000 - 50_000 + step)));
    samples.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, f32::MIN, f32::MIN_POSITIVE]);
    samples.extend([1e-45, -1e-45, 88.722_84, 88.722_85, -103.972_08, -103.278_93, 104.0, -104.0, 120.0, -120.0]);
    for operation in approximated() {
        let mut worst = (0.0f64, 0.0f32);
        for &x in &samples {
            let (got, want) = (operation.of(x), oracle(operation, f64::from(x)));
            let context = || format!("{}({x:e}) is {got:e} for {want:e}", operation.name());
            let nearest = want as f32;
            if want.is_nan() || nearest.is_infinite() || nearest == 0.0 {
                // NaN for NaN, and an infinity or a zero of the same sign exactly where the exact value
                // rounds to one.
                assert!((got.is_nan() && want.is_nan()) || got.to_bits() == nearest.to_bits(), "{}", context());
                continue;
            }
            let error = (f64::from(got) - want).abs() / ulp(want);
            assert!(error <= math::ULPS, "{}: {error} ulps", context());
            if error > worst.0 {
                worst = (error, x);
            }
        }
        // Nothing here is far from correctly rounded, and something comes close to the half.
        assert!(worst.0 > 0.499, "{}: {worst:?}", operation.name());
    }
    // The textbook form of gelu, where its `1 + tanh` does not cancel.
    for &x in samples.iter().filter(|x| **x > -1.0 && **x < 20.0 && **x != 0.0) {
        let wide = f64::from(x);
        let inner = (2.0 / std::f64::consts::PI).sqrt() * (wide + 0.044_715 * wide.powi(3));
        let want = 0.5 * wide * (1.0 + inner.tanh());
        let error = (f64::from(math::gelu(x)) - want).abs() / ulp(want);
        assert!(error <= 0.5001, "gelu({x:e}): {error} ulps of 0.5 x (1 + tanh(...))");
    }
}

#[test]
fn approximated_operations_keep_the_contracts_words_for_special_values_in_every_form() {
    let least = f32::from_bits(1);
    maps(
        Map::Exp,
        &[
            (0.0, 1.0),
            (-0.0, 1.0),
            (1.0, std::f32::consts::E),
            (INF, INF),
            (-INF, 0.0),
            (NAN, NAN),
            (1000.0, INF),
            (89.0, INF),
            (-200.0, 0.0),
            (-104.0, 0.0),
            // Under the least subnormal and over half of it.
            (-103.5, least),
        ],
    );
    maps(
        Map::Log,
        &[
            (1.0, 0.0),
            (0.0, -INF),
            (-0.0, -INF),
            (-1.0, NAN),
            (-TINY, NAN),
            (INF, INF),
            (-INF, NAN),
            (NAN, NAN),
            (4.0, 2.0 * std::f32::consts::LN_2),
            (0.5, -std::f32::consts::LN_2),
        ],
    );
    maps(Map::Sigmoid, &[(0.0, 0.5), (-0.0, 0.5), (INF, 1.0), (-INF, 0.0), (NAN, NAN), (40.0, 1.0), (-200.0, 0.0)]);
    maps(
        Map::Tanh,
        &[
            (0.0, 0.0),
            (-0.0, -0.0),
            (INF, 1.0),
            (-INF, -1.0),
            (NAN, NAN),
            (30.0, 1.0),
            (-30.0, -1.0),
            // A subnormal is its own tangent.
            (TINY, TINY),
            (-TINY, -TINY),
        ],
    );
    for operation in [Map::Silu, Map::Gelu] {
        maps(
            operation,
            &[
                (0.0, 0.0),
                (-0.0, -0.0),
                (INF, INF),
                (-INF, -0.0),
                (NAN, NAN),
                (-200.0, -0.0),
                // Half of a subnormal, which is exact.
                (TINY, TINY / 2.0),
                (-TINY, -TINY / 2.0),
            ],
        );
    }
}

/// A loop over many elements is the one element's definition, bit for bit, however it is compiled and
/// however many elements it takes at a time.
#[test]
fn approximated_operations_give_one_elements_bits_on_every_instantiation() {
    let budget = Budget::new(1 << 24);
    let domain = domain();
    let mut random = super::tests::Random(0x0123_4567_89ab_cdef);
    let count = 3001;
    let values: Vec<f32> = (0..count)
        .map(|index| match index % 4 {
            0 => random.value(),
            1 => random.moderate(),
            2 => random.moderate() * 16.0,
            _ => random.moderate() * 128.0,
        })
        .collect();
    let shape = Shape::Matrix(1, count);
    let held = tensor(&values, shape, &budget);
    let slot = Expr::slot(0, shape, domain.clone()).unwrap();
    for operation in approximated() {
        // A program gives the one NaN, where the function alone may give back the one it was given.
        let expected: Vec<f32> =
            values.iter().map(|value| crate::compute::kernels::settled(operation.of(*value))).collect();
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = slot.map(operation).unwrap().compile_with(numeric).unwrap();
            assert!(program.keeps_its_loop());
            for isa in every_isa() {
                for chunk in [7, 256, CHUNK] {
                    let mut out = vec![0x55u8; count * 4];
                    program.run_with(&[held.borrow()], &mut out, &budget, isa, chunk).unwrap();
                    let context = format!("{}: {isa:?}, {chunk} at a time, {numeric:?}", operation.name());
                    assert_same(&floats(&out), &expected, &context);
                }
            }
            assert_same(&read(&program.run(&[&held], &budget).unwrap()), &expected, operation.name());
        }
    }
}
