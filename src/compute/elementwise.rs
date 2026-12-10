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
/// element of every result is `expected`, bit for bit unless it is NaN.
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
    // A NaN keeps its payload and loses its sign.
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
        assert!(program.native_source().is_ok(), "{name}");
        let refusal = program.shader_source("integer-exact").unwrap_err().to_string();
        assert!(refusal.contains(&format!("does not lower {name}")), "{name}: {refusal}");
    }
    // A difference of whole numbers is exact, so the shader takes it, within its range.
    let difference = x.pair(Pair::Sub, &y).unwrap();
    assert!(difference.compile().unwrap().native_source().is_ok());
    assert!(difference.compile().unwrap().shader_source("integer-exact").unwrap().contains("v0-v1"));
    let mut wide = difference;
    for _ in 0..18 {
        wide = wide.pair(Pair::Sub, &wide.clone()).unwrap();
    }
    assert!(wide.compile().unwrap().shader_source("integer-exact").is_err(), "64 * 2^19 is past 2^24");
}
