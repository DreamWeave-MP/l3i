//! Many products in one stage and the squared distances between two sets of rows, against the
//! products and the sums they are defined to equal, every way a program runs.
#![allow(clippy::cast_precision_loss, clippy::float_cmp, clippy::many_single_char_names)]
use super::adversarial::laid_out;
use super::rowwise::{domain, every_way, slot};
use super::tests::{assert_same, floats};
use crate::compute::kernels::CHUNK;
use crate::compute::*;
use std::sync::Arc;

const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;

/// `count` values of either sign and many magnitudes, the same for the same `seed`.
pub(super) fn mixed(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let next = |_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / (1 << 24) as f32 - 0.5) * 8.0
    };
    (0..count).map(next).collect()
}
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn many_products_in_one_stage_are_each_the_product_of_its_pair() {
    let domain = domain();
    let sizes = [(4, 4, 4), (1, 12, 8), (8, 12, 1), (3, 5, 2), (2, 64, 20), (12, 12, 12), (1, 1, 1), (9, 3, 17)];
    for (m, k, n) in sizes {
        for count in [1, 2, 5, 16] {
            let (left, right) = (mixed(count * m * k, 7), mixed(count * k * n, 11));
            let (a, b) = (slot(0, count * m, k, &domain), slot(1, count * k, n, &domain));
            let program = a.matmul_each(&b, count).unwrap().compile().unwrap();
            assert_eq!(program.output_shape(), Shape::Matrix(count * m, n));
            let got = every_way(&program, &[(&left, count * m, k), (&right, count * k, n)]);
            // The pair alone, as a program of one product, and the textbook's ordered sum.
            let one = slot(0, m, k, &domain).matmul(&slot(1, k, n, &domain)).unwrap().compile().unwrap();
            for item in 0..count {
                let (l, r) = (&left[item * m * k..][..m * k], &right[item * k * n..][..k * n]);
                let alone = every_way(&one, &[(l, m, k), (r, k, n)]);
                let name = format!("{count} of {m}x{k}x{n}, product {item}");
                assert_eq!(bits(&got[item * m * n..][..m * n]), bits(&alone), "{name}");
                for (at, value) in alone.iter().enumerate() {
                    let (row, col) = (at / n, at % n);
                    let sum = (0..k).fold(0.0f32, |sum, inner| sum + l[row * k + inner] * r[inner * n + col]);
                    assert_eq!(value.to_bits(), sum.to_bits(), "{name} at {row}, {col}");
                }
            }
        }
    }
    // Products of no rows, of no columns and of no terms: the last are `+0` in every element.
    for (m, k, n) in [(0, 3, 2), (3, 2, 0), (3, 0, 2), (0, 0, 0)] {
        let count = 3;
        let (left, right) = (mixed(count * m * k, 7), mixed(count * k * n, 11));
        let (a, b) = (slot(0, count * m, k, &domain), slot(1, count * k, n, &domain));
        let program = a.matmul_each(&b, count).unwrap().compile().unwrap();
        let got = every_way(&program, &[(&left, count * m, k), (&right, count * k, n)]);
        assert_eq!(bits(&got), vec![0; count * m * n], "{m}x{k}x{n}");
        // As one product of the same sizes is.
        let one = slot(0, m, k, &domain).matmul(&slot(1, k, n, &domain)).unwrap().compile().unwrap();
        let alone = every_way(&one, &[(&left[..m * k], m, k), (&right[..k * n], k, n)]);
        assert_eq!(bits(&alone), vec![0; m * n], "one {m}x{k}x{n}");
    }
    // A program does not run a stage of no elements, so what cuts a batch's bytes into its products
    // is asked here: for no rows and for no columns it makes no product, and cuts no piece of none.
    for sizes in [(0, 3, 2), (3, 2, 0)] {
        crate::compute::program::each_product(&[], &[], sizes, &mut [], |_, _, _| unreachable!("a product of nothing"));
    }
    // One product keeps a NaN and an infinity to itself.
    let left = [1.0, 2.0, NAN, 1.0, INF, 0.0];
    let right = [1.0, 1.0, 5.0, 5.0, 0.0, 2.0];
    let program = slot(0, 3, 2, &domain).matmul_each(&slot(1, 6, 1, &domain), 3).unwrap().compile().unwrap();
    let got = every_way(&program, &[(&left, 3, 2), (&right, 6, 1)]);
    assert_eq!(got[0], 3.0);
    assert!(got[1].is_nan() && got[2].is_nan(), "a NaN, and an infinity times zero: {got:?}");
}

#[test]
fn squared_distances_are_ordered_sums_of_squared_differences() {
    let domain = domain();
    for cols in [0, 1, 2, 3, 8, 12, 40, 64, 65, 130] {
        for (rows, others) in [(1, 1), (3, 7), (8, 8), (2, 9), (5, 17), (1, 32), (9, 16), (0, 4), (4, 0), (0, 0)] {
            let (x, y) = (mixed(rows * cols, 3), mixed(others * cols, 5));
            let (a, b) = (slot(0, rows, cols, &domain), slot(1, others, cols, &domain));
            let program = a.squared_distances(&b).unwrap().compile().unwrap();
            assert_eq!(program.output_shape(), Shape::Matrix(rows, others));
            let got = every_way(&program, &[(&x, rows, cols), (&y, others, cols)]);
            // Measured the other way, each pair is as far apart: a difference's sign is all that changes.
            let turned = slot(0, others, cols, &domain).squared_distances(&slot(1, rows, cols, &domain)).unwrap();
            let back = every_way(&turned.compile().unwrap(), &[(&y, others, cols), (&x, rows, cols)]);
            for row in 0..rows {
                for other in 0..others {
                    let mut sum = 0.0f32;
                    for col in 0..cols {
                        let apart = x[row * cols + col] - y[other * cols + col];
                        sum += apart * apart;
                    }
                    let name = format!("{rows}x{others} of {cols}, {row} to {other}");
                    assert_eq!(got[row * others + other].to_bits(), sum.to_bits(), "{name}");
                    assert_eq!(back[other * rows + row].to_bits(), sum.to_bits(), "{name}, turned");
                }
            }
        }
    }
    // The bits of the three operations it stands for, on rows a pair at a time.
    let (cols, rows, others) = (12, 3, 9);
    let (x, y) = (mixed(rows * cols, 13), mixed(others * cols, 17));
    let fused = slot(0, rows, cols, &domain).squared_distances(&slot(1, others, cols, &domain)).unwrap();
    let got = every_way(&fused.compile().unwrap(), &[(&x, rows, cols), (&y, others, cols)]);
    let apart = slot(0, 1, cols, &domain).pair(Pair::Sub, &slot(1, 1, cols, &domain)).unwrap();
    let spelled = apart.mul(&apart).unwrap().sum_rows().unwrap().compile().unwrap();
    for row in 0..rows {
        for other in 0..others {
            let pair: [(&[f32], usize, usize); 2] =
                [(&x[row * cols..][..cols], 1, cols), (&y[other * cols..][..cols], 1, cols)];
            assert_eq!(
                every_way(&spelled, &pair)[0].to_bits(),
                got[row * others + other].to_bits(),
                "{row} to {other}"
            );
        }
    }
}

#[test]
fn squared_distances_keep_their_rules_for_special_values() {
    let domain = domain();
    let big = 2.0e19f32;
    let x = [1.0, -0.0, NAN, 0.0, INF, 0.0, big, 0.0, 1.0e-30, 0.0];
    let y = [1.0, 0.0, INF, 0.0, -INF, 3.0, -big, 0.0, 0.0, 0.0, 0.0, NAN];
    let program = slot(0, 5, 2, &domain).squared_distances(&slot(1, 6, 2, &domain)).unwrap().compile().unwrap();
    let got = every_way(&program, &[(&x, 5, 2), (&y, 6, 2)]);
    let at = |row: usize, other: usize| got[row * 6 + other];
    // A row is no distance from one equal to it, whichever zeros they hold, and that is `+0`.
    assert_eq!(at(0, 0).to_bits(), 0);
    // A NaN in either row is a NaN, and so is an infinity measured from itself.
    let one_nan = |value: f32| value.to_bits() == 0x7fc0_0000;
    assert!((0..6).all(|other| one_nan(at(1, other))) && (0..5).all(|row| one_nan(at(row, 5))));
    assert!(one_nan(at(2, 1)));
    // An infinity is infinitely far from everything else, and a square too great for f32 is too.
    assert_eq!((at(2, 0), at(2, 2), at(0, 1), at(0, 2)), (INF, INF, INF, INF));
    assert_eq!((at(3, 3), at(3, 0), at(4, 3)), (INF, INF, INF));
    // A square too small for f32 is `+0`, and nothing is ever negative.
    assert_eq!(at(4, 4).to_bits(), 0);
    assert!(got.iter().all(|value| value.is_nan() || value.is_sign_positive()), "{got:?}");
    // Rows near each other keep their distance, which the squared lengths' difference rounds away: by
    // that form these two, more than half a unit apart, are the same row.
    let near = [1000.5f32, 2000.25, 1000.0, 2000.0];
    let program = slot(0, 1, 2, &domain).squared_distances(&slot(1, 1, 2, &domain)).unwrap().compile().unwrap();
    let got = every_way(&program, &[(&near[..2], 1, 2), (&near[2..], 1, 2)])[0];
    assert_eq!(got, 0.5 * 0.5 + 0.25 * 0.25);
    let lengths = |row: &[f32]| row[0] * row[0] + row[1] * row[1];
    let rounded = lengths(&near[..2]) + lengths(&near[2..]) - 2.0 * (near[0] * near[2] + near[1] * near[3]);
    assert_eq!(rounded, 0.0);
}

#[test]
fn pairs_between_other_stages_keep_a_small_programs_route() {
    let domain = domain();
    let (points, centers) = (mixed(8 * 12, 23), mixed(4 * 12, 29));
    let (transforms, frames) = (mixed(16 * 4, 31), mixed(16 * 4, 37));
    let (p, c) = (slot(0, 8, 12, &domain), slot(1, 4, 12, &domain));
    // A k-means step's shape: each point's distance to each center, the nearest, and that center's row.
    let nearest = p.squared_distances(&c).unwrap().reduce(Reduce::ArgMin).unwrap();
    let assigned = c.gather(&nearest).unwrap().pair(Pair::Sub, &p).unwrap();
    // Four transforms applied to four frames, and what comes of it held at zero.
    let (t, f) = (slot(0, 16, 4, &domain), slot(1, 16, 4, &domain));
    let moved = t.matmul_each(&f, 4).unwrap().relu().unwrap().matmul_each(&f, 4).unwrap();
    let clustered: [(&[f32], usize, usize); 2] = [(&points, 8, 12), (&centers, 4, 12)];
    let framed: [(&[f32], usize, usize); 2] = [(&transforms, 16, 4), (&frames, 16, 4)];
    for (name, graph, inputs) in [
        ("the nearest center", nearest, clustered),
        ("a point's center", assigned, clustered),
        // Distances that an elementwise stage reads are a stage of their own before it.
        ("the distances' roots", p.squared_distances(&c).unwrap().map(Map::Sqrt).unwrap(), clustered),
        ("frames moved twice", moved, framed),
    ] {
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = graph.compile_with(numeric).unwrap();
            if cfg!(target_arch = "x86_64") && Isa::detect_fast() == Isa::Fma {
                assert!(program.keeps_its_stages().is_some(), "{name} {numeric:?}:\n{}", program.dump());
            }
            let strict = every_way(&graph.compile().unwrap(), &inputs);
            // Its own route allocates nothing and is charged what the general path is.
            let tensors: Vec<Tensor> = inputs.iter().map(|(v, r, c)| laid_out(v, *r, *c, 1, false)).collect();
            let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
            let (general, kept) = (Budget::new(1 << 20), Budget::new(1 << 20));
            let size = program.output_shape().elements().unwrap() * 4;
            let (mut want, mut out) = (vec![0u8; size], vec![0x55u8; size]);
            program.run_with(&views, &mut want, &general, Isa::detect(), CHUNK).unwrap();
            program.run_into(&views, &mut out, &kept).unwrap();
            if program.keeps_its_stages().is_some() {
                assert_eq!(
                    (kept.peak(), kept.allocations(), kept.used()),
                    (general.peak(), 0, 0),
                    "{name} {numeric:?}"
                );
            }
            if numeric == Numeric::Strict {
                assert_same(&floats(&out), &strict, name);
            } else {
                // Fused multiplications move a product's last bits, and nothing here moves a distance's.
                for (fast, strict) in floats(&out).iter().zip(&strict) {
                    assert!((fast - strict).abs() <= 1.0e-4 * strict.abs().max(1.0), "{name}: {fast} for {strict}");
                }
            }
        }
    }
    // Distances alone are the same bits compiled either way.
    let alone = p.squared_distances(&c).unwrap();
    let tensors = [laid_out(&points, 8, 12, 1, false), laid_out(&centers, 4, 12, 1, false)];
    let views = [tensors[0].borrow(), tensors[1].borrow()];
    let budget = Budget::new(1 << 20);
    let (mut strict, mut fast) = (vec![0u8; 8 * 4 * 4], vec![0u8; 8 * 4 * 4]);
    alone.compile().unwrap().run_into(&views, &mut strict, &budget).unwrap();
    alone.compile_with(Numeric::Fast).unwrap().run_into(&views, &mut fast, &budget).unwrap();
    assert_eq!(strict, fast);
}

#[test]
fn pairs_count_their_work_and_charge_only_for_what_they_copy() {
    let limited = |work: usize| Domain::with_limits(16, 16, Limits { elements: 1 << 12, work });
    type Build = fn(&Arc<Domain>) -> crate::Result<Expr>;
    let cases: [(&str, Build, usize); 2] = [
        ("matmulEach", |d| slot(0, 6, 4, d).matmul_each(&slot(1, 12, 5, d), 3), 6 * 5 * 4),
        ("squaredDistances", |d| slot(0, 6, 4, d).squared_distances(&slot(1, 12, 4, d)), 6 * 12 * 4),
    ];
    let (first, second) = (mixed(6 * 4, 41), mixed(12 * 5, 43));
    for (name, build, work) in cases {
        let program = build(&limited(work)).unwrap().compile().unwrap();
        let message = build(&limited(work - 1)).and_then(|graph| graph.compile()).expect_err("refused").to_string();
        assert!(message.contains("work budget"), "{name}: {message}");
        let others = program.signature()[1].dims().1;
        let denied = Budget::new(0);
        let mut whole = None;
        for spacing in [1, 2] {
            let tensors =
                [laid_out(&first, 6, 4, spacing, false), laid_out(&second[..12 * others], 12, others, spacing, false)];
            let views = [tensors[0].borrow(), tensors[1].borrow()];
            let mut out = vec![0x55u8; program.output_shape().elements().unwrap() * 4];
            if spacing == 1 {
                // Inputs lying whole are read where they lie.
                program.run_into(&views, &mut out, &denied).unwrap();
                assert_eq!((denied.peak(), denied.allocations()), (0, 0), "{name}");
            } else {
                // Rows apart are brought together first, which is a charge, refused before anything is written.
                assert!(program.run_into(&views, &mut out, &denied).is_err(), "{name}");
                assert!(out.iter().all(|byte| *byte == 0x55), "{name}: wrote before it was refused");
                program.run_into(&views, &mut out, &Budget::new(1 << 12)).unwrap();
            }
            assert_eq!(whole.get_or_insert_with(|| out.clone()), &out, "{name} spaced {spacing}");
        }
    }
    // Two stages count together, where each alone is under the limit.
    let twice: [(&str, Build, usize); 2] = [
        (
            "matmulEach",
            |d| slot(0, 6, 2, d).matmul_each(&slot(1, 6, 2, d), 3)?.matmul_each(&slot(1, 6, 2, d), 3),
            2 * (6 * 2 * 2),
        ),
        (
            "squaredDistances",
            |d| slot(0, 4, 3, d).squared_distances(&slot(1, 4, 3, d))?.squared_distances(&slot(2, 2, 4, d)),
            4 * 4 * 3 + 4 * 2 * 4,
        ),
    ];
    for (name, build, work) in twice {
        build(&limited(work)).unwrap().compile().unwrap();
        let message = build(&limited(work - 1)).unwrap().compile().expect_err("refused").to_string();
        assert!(message.contains("work budget"), "{name} twice: {message}");
    }
}

#[test]
fn pairs_are_refused_where_their_shapes_do_not_pair() {
    let domain = domain();
    let refused = |graph: crate::Result<Expr>, part: &str| {
        let message = graph.expect_err("refused").to_string();
        assert!(message.contains(part), "{message}");
    };
    let (a, b) = (slot(0, 6, 4, &domain), slot(1, 12, 5, &domain));
    let scalar = Expr::constant(1.0, domain.clone()).unwrap();
    assert!(a.matmul_each(&b, 3).is_ok());
    refused(a.matmul_each(&b, 0), "at least one product");
    refused(a.matmul_each(&b, 4), "divide evenly");
    refused(a.matmul_each(&b, 5), "divide evenly");
    refused(a.matmul_each(&slot(1, 8, 5, &domain), 3), "divide evenly");
    refused(a.matmul_each(&b, 2), "inner dimensions differ");
    refused(a.matmul_each(&b, 6), "inner dimensions differ");
    refused(a.matmul_each(&b, usize::MAX), "divide evenly");
    refused(a.matmul_each(&scalar, 1), "matmulEach takes two matrices");
    refused(scalar.matmul_each(&b, 1), "matmulEach takes two matrices");
    // One product is a product: what `matmul` takes and nothing else.
    assert!(slot(0, 6, 4, &domain).matmul_each(&slot(1, 4, 5, &domain), 1).is_ok());
    refused(a.matmul_each(&b, 1), "inner dimensions differ");
    refused(a.squared_distances(&b), "as many columns as each other");
    refused(a.squared_distances(&scalar), "squaredDistances takes two matrices");
    refused(scalar.squared_distances(&a), "squaredDistances takes two matrices");
    assert!(a.squared_distances(&slot(1, 1, 4, &domain)).is_ok());
    // The limits on elements and work hold what these make, as they hold a product.
    let small = Domain::with_limits(16, 16, Limits { elements: 16, work: 1 << 20 });
    refused(slot(0, 5, 2, &small).squared_distances(&slot(1, 4, 2, &small)), "budget");
    refused(slot(0, 4, 1, &small).matmul_each(&slot(1, 1, 5, &small), 1), "budget");
    let idle = Domain::with_limits(16, 16, Limits { elements: 1 << 12, work: 47 });
    refused(slot(0, 4, 3, &idle).squared_distances(&slot(1, 4, 3, &idle)), "work budget");
    refused(slot(0, 8, 3, &idle).matmul_each(&slot(1, 12, 2, &idle), 4), "work budget");
    assert!(slot(0, 4, 3, &idle).squared_distances(&slot(1, 3, 3, &idle)).is_ok());
    // Other domains' expressions are not paired with these.
    let other = Domain::new(16, 16);
    refused(a.squared_distances(&slot(1, 2, 4, &other)), "cross-domain");
    refused(a.matmul_each(&slot(1, 12, 5, &other), 3), "cross-domain");
    // The generated Luau has products (`tests/compute/lowering.jsl` runs it); the shader refuses them,
    // even where the result has its input's shape.
    let same = slot(0, 3, 3, &domain);
    for graph in [same.squared_distances(&same).unwrap(), same.matmul_each(&same, 1).unwrap()] {
        let program = graph.compile().unwrap();
        assert!(program.native_source().is_ok(), "{}", program.dump());
        let refusal = program.shader_source("integer-exact").expect_err("refused").to_string();
        assert!(refusal.contains("elementwise"), "{}", program.dump());
    }
}
