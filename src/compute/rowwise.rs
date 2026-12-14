//! Rows moved whole: `gather`, `scatterAdd`, `concatRows` and `sliceRows` against answers worked out
//! here by hand or by plain loops, every way a program runs.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)]
use super::adversarial::laid_out;
use super::tests::{assert_same, floats, isas, read};
use crate::compute::kernels::CHUNK;
use crate::compute::*;
use std::sync::Arc;

const NAN: f32 = f32::NAN;
const INF: f32 = f32::INFINITY;

pub(super) fn domain() -> Arc<Domain> {
    Domain::new(1 << 12, 1 << 12)
}
pub(super) fn slot(id: usize, rows: usize, cols: usize, domain: &Arc<Domain>) -> Expr {
    Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap()
}
/// `rows` rows of `cols` columns, each element telling its row and its column apart from every other.
fn table(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|i| (i / cols.max(1)) as f32 * 10.0 + (i % cols.max(1)) as f32 + 0.5).collect()
}

/// `program` run every way one runs, on inputs given as their values, rows and columns: the
/// reference, its own route over inputs lying whole, and every strict instantiation's general path
/// over each layout. All agree to the bit, and that result is returned.
pub(super) fn every_way(program: &Program, inputs: &[(&[f32], usize, usize)]) -> Vec<f32> {
    let budget = Budget::new(1 << 22);
    let laid = |spacing: usize, transposed: bool| -> Vec<Tensor> {
        inputs.iter().map(|(values, rows, cols)| laid_out(values, *rows, *cols, spacing, transposed)).collect()
    };
    let whole = laid(1, false);
    let views: Vec<View<'_>> = whole.iter().map(Tensor::borrow).collect();
    let expected = read(&program.run_reference(&views, &budget).unwrap());
    let mut out = vec![0x55u8; program.output_shape().elements().unwrap() * 4];
    program.run_into(&views, &mut out, &budget).unwrap();
    assert_same(&floats(&out), &expected, "by its own route");
    for (spacing, transposed) in [(1, false), (2, false), (1, true), (3, true)] {
        let tensors = laid(spacing, transposed);
        let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
        for isa in isas() {
            out.fill(0x55);
            program.run_with(&views, &mut out, &budget, isa, CHUNK).unwrap();
            assert_same(&floats(&out), &expected, &format!("spaced {spacing}, turned {transposed}, {isa:?}"));
        }
    }
    assert_eq!(budget.used(), 0);
    expected
}

/// `program` run every way one runs, on inputs given as their values, rows and columns, each refusing
/// them because a row number names no row: with the output as it was, and nothing left charged.
fn refused_every_way(program: &Program, inputs: &[(&[f32], usize, usize)]) {
    let budget = Budget::new(1 << 22);
    let refused = |ran: crate::Result<()>, how: &str| {
        let message = ran.expect_err(how).to_string();
        // The words the documentation promises, not the constant that holds them.
        assert!(message.contains("a row number names no row"), "{how}: {message}");
    };
    let mut out = vec![0x55u8; program.output_shape().elements().unwrap() * 4];
    for (spacing, transposed) in [(1, false), (2, false), (1, true), (3, true)] {
        let tensors: Vec<Tensor> =
            inputs.iter().map(|(values, rows, cols)| laid_out(values, *rows, *cols, spacing, transposed)).collect();
        let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
        let how = format!("spaced {spacing}, turned {transposed}");
        refused(program.run_reference(&views, &budget).map(drop), &format!("the reference, {how}"));
        refused(program.run(&tensors.iter().collect::<Vec<_>>(), &budget).map(drop), &format!("run, {how}"));
        refused(program.run_into(&views, &mut out, &budget), &format!("by its own route, {how}"));
        assert!(out.iter().all(|byte| *byte == 0x55), "by its own route, {how}: the output was written");
        for isa in isas() {
            refused(program.run_with(&views, &mut out, &budget, isa, CHUNK), &format!("{how}, {isa:?}"));
            assert!(out.iter().all(|byte| *byte == 0x55), "{how}, {isa:?}: the output was written");
        }
    }
    assert_eq!(budget.used(), 0);
}

#[test]
fn a_number_names_a_row_only_if_it_is_whole_and_the_table_has_it() {
    use crate::compute::gather::named;
    assert_eq!(named(0.0, 5), Some(0));
    assert_eq!(named(-0.0, 5), Some(0));
    assert_eq!(named(4.0, 5), Some(4));
    for none in [5.0, -1.0, 0.5, 3.999_999_8, 4.000_000_5, NAN, -NAN, INF, -INF, 1.0e30, -1.0e30, f32::MIN_POSITIVE] {
        assert_eq!(named(none, 5), None, "{none}");
    }
    assert_eq!(named(0.0, 0), None, "a table of no rows has none to name");
    // The last row f32 numbers, and tables wider than that, whose size no f32 has: nothing past the end is named.
    assert_eq!(named(16_777_215.0, EXACT_ROWS), Some(EXACT_ROWS - 1));
    assert_eq!(named(16_777_216.0, EXACT_ROWS), None);
    for rows in [EXACT_ROWS + 1, EXACT_ROWS + 2, EXACT_ROWS + 3, (1 << 31) + 129, usize::MAX] {
        let size = rows as f32;
        for index in [size, f32::from_bits(size.to_bits() + 1), f32::from_bits(size.to_bits() - 1), 16_777_216.0] {
            assert!(named(index, rows).is_none_or(|row| row < rows && row as f32 == index), "{index} of {rows}");
        }
        assert_eq!(named(16_777_215.0, rows), Some(EXACT_ROWS - 1));
    }
}

#[test]
fn gather_copies_the_rows_its_numbers_name_and_refuses_any_that_names_none() {
    let domain = domain();
    let above = f32::from_bits(4.0f32.to_bits() + 1);
    let indices = [3.0, 0.0, 0.0, 4.0, -0.0, 2.0, 1.0];
    for cols in [1, 3, 8, 33] {
        let values = table(5, cols);
        let program = slot(0, 5, cols, &domain).gather(&slot(1, indices.len(), 1, &domain)).unwrap().compile().unwrap();
        assert_eq!(program.output_shape(), Shape::Matrix(indices.len(), cols));
        let gathered = every_way(&program, &[(&values, 5, cols), (&indices, indices.len(), 1)]);
        for (n, index) in indices.iter().enumerate() {
            let row = [0.0, 1.0, 2.0, 3.0, 4.0].iter().position(|row| row == index).unwrap();
            for col in 0..cols {
                let got = gathered[n * cols + col];
                assert_eq!(got.to_bits(), values[row * cols + col].to_bits(), "index {index} col {col}");
            }
        }
        // One number that names no row, wherever it is, and every way of running fails with nothing written.
        for bad in [NAN, 1.5, -1.0, 5.0, INF, -INF, above, 1.0e30, f32::MIN_POSITIVE] {
            for at in [0, 3, 6] {
                let mut indices = indices;
                indices[at] = bad;
                refused_every_way(&program, &[(&values, 5, cols), (&indices, indices.len(), 1)]);
            }
        }
    }
    // Bits are copied, whatever they are: a NaN's payload, a zero's sign, a subnormal.
    let odd = [f32::from_bits(0x7fc1_2345), -0.0, f32::from_bits(1), f32::from_bits(0xff80_0001)];
    let program = slot(0, 2, 2, &domain).gather(&slot(1, 2, 1, &domain)).unwrap().compile().unwrap();
    let budget = Budget::new(1 << 12);
    let (tensor, numbers) = (laid_out(&odd, 2, 2, 1, false), laid_out(&[1.0, 0.0], 2, 1, 1, false));
    for spread in [false, true] {
        let tensor = if spread { laid_out(&odd, 2, 2, 2, false) } else { tensor.clone() };
        let mut out = vec![0u8; 16];
        program.run_into(&[tensor.borrow(), numbers.borrow()], &mut out, &budget).unwrap();
        let bits: Vec<u32> = floats(&out).iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits, [odd[2].to_bits(), odd[3].to_bits(), odd[0].to_bits(), odd[1].to_bits()]);
    }
    // A table of no rows has none to name, no numbers gather no rows, and a result of no elements is
    // no work, so its numbers are not read.
    let none = slot(0, 0, 3, &domain).gather(&slot(1, 2, 1, &domain)).unwrap().compile().unwrap();
    refused_every_way(&none, &[(&[], 0, 3), (&[0.0, 1.0], 2, 1)]);
    let unasked = slot(0, 5, 3, &domain).gather(&slot(1, 0, 1, &domain)).unwrap().compile().unwrap();
    assert_eq!(every_way(&unasked, &[(&table(5, 3), 5, 3), (&[], 0, 1)]), [0.0_f32; 0]);
    let narrow = slot(0, 5, 0, &domain).gather(&slot(1, 2, 1, &domain)).unwrap().compile().unwrap();
    assert_eq!(every_way(&narrow, &[(&[], 5, 0), (&[0.0, 9.0], 2, 1)]), [0.0_f32; 0]);
    // No program runs a stage whose result has no elements, so the kernel is asked here: no columns are no rows to copy.
    crate::compute::gather::gather(|_| 0.0, 2, 5, 0, |_, _| unreachable!("no row has an element"), &mut []).unwrap();
    let refusal = crate::compute::gather::gather(|_| 9.0, 2, 5, 0, |_, _| unreachable!(), &mut []).unwrap_err();
    assert!(refusal.to_string().contains("a row number names no row"));
}

#[test]
fn scatter_add_sums_each_rows_updates_in_their_own_order_from_positive_zero() {
    let domain = domain();
    let big = 16_777_216.0f32;
    // Row 1's updates cancel only when added in the order they come in, and row 2 has none.
    let updates = [big, 1.0, 1.0, -0.0, 7.0, 2.0, 1.0, -0.0, -big, 3.0, 0.5, 4.0, 1.0, -0.0];
    let indices = [1.0, 1.0, 0.0, 3.0, 1.0, -0.0, 1.0];
    let program = slot(0, 7, 2, &domain).scatter_add(&slot(1, 7, 1, &domain), 4).unwrap().compile().unwrap();
    assert_eq!(program.output_shape(), Shape::Matrix(4, 2));
    let sums = every_way(&program, &[(&updates, 7, 2), (&indices, 7, 1)]);
    let expected = [7.5, 6.0, ((big + 1.0) + -big) + 1.0, 4.0, 0.0, 0.0, 1.0, 0.0];
    assert_eq!(sums.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.map(f32::to_bits));
    assert_eq!(sums[2], 1.0, "added in any other order this is 0 or 2");
    // A row nothing is added to is +0, and one that only -0 is added to is +0 too: the sum starts there.
    assert!(sums[3].is_sign_positive() && sums[4].is_sign_positive() && sums[7].is_sign_positive());
    // One number that names no row, wherever it is, and every way of running fails with nothing written.
    for bad in [NAN, 4.0, -1.0, 2.5, INF] {
        for at in [0, 3, 6] {
            let mut indices = indices;
            indices[at] = bad;
            refused_every_way(&program, &[(&updates, 7, 2), (&indices, 7, 1)]);
        }
    }
    // No updates leave every row +0, no rows have none to name, and no columns are no elements.
    let empty = slot(0, 0, 2, &domain).scatter_add(&slot(1, 0, 1, &domain), 3).unwrap().compile().unwrap();
    let zeros = every_way(&empty, &[(&[], 0, 2), (&[], 0, 1)]);
    assert_eq!(zeros.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), [0; 6]);
    let nowhere = slot(0, 2, 2, &domain).scatter_add(&slot(1, 2, 1, &domain), 0).unwrap().compile().unwrap();
    assert_eq!(every_way(&nowhere, &[(&[1.0; 4], 2, 2), (&[0.0, 0.0], 2, 1)]), [0.0_f32; 0]);
    let narrow = slot(0, 2, 0, &domain).scatter_add(&slot(1, 2, 1, &domain), 3).unwrap().compile().unwrap();
    assert_eq!(every_way(&narrow, &[(&[], 2, 0), (&[0.0, 7.0], 2, 1)]), [0.0_f32; 0]);
    // It is the gradient of a gather: scattering what was gathered adds each table row once for each time it was named.
    let (rows, cols) = (4, 3);
    let values = table(rows, cols);
    let numbers = [2.0, 0.0, 2.0, 2.0, 1.0];
    let (t, i) = (slot(0, rows, cols, &domain), slot(1, numbers.len(), 1, &domain));
    let back = t.gather(&i).unwrap().scatter_add(&i, rows).unwrap().compile().unwrap();
    let summed = every_way(&back, &[(&values, rows, cols), (&numbers, numbers.len(), 1)]);
    for row in 0..rows {
        let times = numbers.iter().filter(|n| **n == row as f32).count();
        for col in 0..cols {
            let once = values[row * cols + col];
            assert_eq!(summed[row * cols + col], (0..times).fold(0.0f32, |sum, _| sum + once), "row {row}");
        }
    }
}

#[test]
fn rows_are_joined_end_to_end_and_taken_from_any_run_of_them() {
    let domain = domain();
    for cols in [1, 3, 8] {
        for (above, below) in [(2, 3), (1, 1), (0, 4), (4, 0), (0, 0), (9, 16)] {
            let (first, second) = (table(above, cols), table(below + 2, cols)[2 * cols..].to_vec());
            let joined = slot(0, above, cols, &domain).concat_rows(&slot(1, below, cols, &domain)).unwrap();
            let program = joined.compile().unwrap();
            assert_eq!(program.output_shape(), Shape::Matrix(above + below, cols));
            let got = every_way(&program, &[(&first, above, cols), (&second, below, cols)]);
            assert_eq!(got, [first.clone(), second.clone()].concat(), "{above} over {below} of {cols}");
        }
        let rows = 7;
        let values = table(rows, cols);
        for (first, count) in [(0, 7), (0, 1), (6, 1), (2, 3), (3, 0), (7, 0), (0, 0)] {
            let program = slot(0, rows, cols, &domain).slice_rows(first, count).unwrap().compile().unwrap();
            assert_eq!(program.output_shape(), Shape::Matrix(count, cols));
            let got = every_way(&program, &[(&values, rows, cols)]);
            assert_eq!(got, values[first * cols..(first + count) * cols], "{count} from {first} of {cols}");
        }
    }
    // One row is its own first however its view says rows are spaced, and a slice of a slice counts from the slice.
    let one = slot(0, 1, 4, &domain).slice_rows(0, 1).unwrap().compile().unwrap();
    assert_eq!(every_way(&one, &[(&[1.0, 2.0, 3.0, 4.0], 1, 4)]), [1.0, 2.0, 3.0, 4.0]);
    let values = table(9, 2);
    let nested = slot(0, 9, 2, &domain).slice_rows(2, 6).unwrap().slice_rows(1, 3).unwrap().compile().unwrap();
    assert_eq!(every_way(&nested, &[(&values, 9, 2)]), values[6..12]);
    // What is taken apart goes back together, and both compose with arithmetic on either side.
    let x = slot(0, 9, 2, &domain);
    let (top, rest) = (x.slice_rows(0, 4).unwrap(), x.slice_rows(4, 5).unwrap());
    let whole = top.concat_rows(&rest).unwrap().compile().unwrap();
    assert_eq!(every_way(&whole, &[(&values, 9, 2)]), values);
    let swapped = rest.relu().unwrap().concat_rows(&top.add(&top).unwrap()).unwrap().sum_rows().unwrap();
    let got = every_way(&swapped.compile().unwrap(), &[(&values, 9, 2)]);
    let expected: Vec<f32> = (4..9)
        .map(|row| values[row * 2] + values[row * 2 + 1])
        .chain((0..4).map(|row| (values[row * 2] * 2.0) + (values[row * 2 + 1] * 2.0)))
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn loops_on_either_side_of_moved_rows_are_run_apart_from_them() {
    let domain = domain();
    let (rows, cols) = (4, 3);
    let values = table(rows, cols);
    let numbers = [1.0, 0.0, 1.5, 0.5];
    let (t, i) = (slot(0, rows, cols, &domain), slot(1, rows, 1, &domain));
    // A table doubled and numbers doubled, to rows 2, 0, 3 and 1: each a loop made before its rows move.
    let (twice, doubled) = (t.add(&t).unwrap(), i.add(&i).unwrap());
    let inputs: [(&[f32], usize, usize); 2] = [(&values, rows, cols), (&numbers, rows, 1)];
    let row = |row: usize| -> Vec<f32> { values[row * cols..][..cols].iter().map(|v| v + v).collect() };
    let run =
        |graph: crate::Result<Expr>, slots: usize| every_way(&graph.unwrap().compile().unwrap(), &inputs[..slots]);
    assert_eq!(run(twice.gather(&doubled), 2), [row(2), row(0), row(3), row(1)].concat());
    assert_eq!(run(twice.scatter_add(&doubled, rows), 2), [row(1), row(3), row(0), row(2)].concat());
    assert_eq!(run(twice.slice_rows(1, 2), 1), [row(1), row(2)].concat());
    let all: Vec<f32> = (0..rows).flat_map(row).collect();
    assert_eq!(run(twice.concat_rows(&t.relu().unwrap()), 1), [all.clone(), values.clone()].concat());
    // And a loop reads what was moved, which is not the program's result.
    let plus = |moved: Vec<f32>, add: &[f32]| -> Vec<f32> { moved.iter().zip(add).map(|(a, b)| a + b).collect() };
    let gathered = twice.gather(&doubled).unwrap().add(&t);
    assert_eq!(run(gathered, 2), plus([row(2), row(0), row(3), row(1)].concat(), &values));
    let scattered = twice.scatter_add(&doubled, rows).unwrap().add(&t);
    assert_eq!(run(scattered, 2), plus([row(1), row(3), row(0), row(2)].concat(), &values));
    let sliced = twice.slice_rows(1, 2).unwrap().add(&t.slice_rows(2, 2).unwrap());
    assert_eq!(run(sliced, 1), plus([row(1), row(2)].concat(), &values[2 * cols..]));
    let joined = twice.slice_rows(0, 1).unwrap().concat_rows(&t.slice_rows(1, 3).unwrap()).unwrap().add(&t);
    assert_eq!(run(joined, 1), plus([row(0), values[cols..].to_vec()].concat(), &values));
    // One column may be both what is moved and what numbers its rows.
    let (column, same) = ([2.0, 0.0, 1.0], slot(0, 3, 1, &domain));
    let one: [(&[f32], usize, usize); 1] = [(&column, 3, 1)];
    assert_eq!(every_way(&same.gather(&same).unwrap().compile().unwrap(), &one), [1.0, 2.0, 0.0]);
    assert_eq!(every_way(&same.scatter_add(&same, 3).unwrap().compile().unwrap(), &one), [0.0, 1.0, 2.0]);
    assert_eq!(every_way(&same.concat_rows(&same).unwrap().compile().unwrap(), &one), [column, column].concat());
}

#[test]
fn rows_moved_between_other_stages_keep_a_small_programs_route() {
    let domain = domain();
    let (steps, width, items) = (6, 4, 5);
    let (embedding, weights) = (table(items, width), table(width, 3));
    let numbers = [4.0, 0.0, 2.0, 2.0, 3.0, 1.0];
    let (e, i, w) = (slot(0, items, width, &domain), slot(1, steps, 1, &domain), slot(2, width, 3, &domain));
    // A scorer's shape: rows looked up by number, a layer over them, and each row's softmax.
    let scored = e.gather(&i).unwrap().matmul(&w).unwrap().softmax().unwrap();
    let pieces = scored.slice_rows(1, 4).unwrap().concat_rows(&scored.slice_rows(0, 1).unwrap()).unwrap();
    // Scattered back by numbers held to the rows there are.
    let last = Expr::constant(4.0, domain.clone()).unwrap();
    let back = scored.scatter_add(&i.pair(Pair::Min, &last).unwrap(), items).unwrap();
    let inputs: [(&[f32], usize, usize); 3] = [(&embedding, items, width), (&numbers, steps, 1), (&weights, width, 3)];
    for (name, graph) in [("a scorer", scored), ("its rows rearranged", pieces), ("its rows scattered back", back)] {
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = graph.compile_with(numeric).unwrap();
            if cfg!(target_arch = "x86_64") && Isa::detect_fast() == Isa::Fma {
                assert!(program.keeps_its_stages().is_some(), "{name} {numeric:?}:\n{}", program.dump());
            }
            if numeric == Numeric::Strict {
                let got = every_way(&program, &inputs);
                assert_eq!(got.len(), program.output_shape().elements().unwrap());
                // A fifth number that names no row fails the run between the other stages too.
                let mut bad = numbers;
                bad[4] = 9.0;
                refused_every_way(&program, &[(&embedding, items, width), (&bad, steps, 1), (&weights, width, 3)]);
            }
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
                assert_same(&floats(&out), &floats(&want), name);
            }
        }
    }
}

#[test]
fn rows_moved_alone_charge_nothing_and_count_each_element_once() {
    let limited = |work: usize| Domain::with_limits(16, 16, Limits { elements: 1 << 12, work });
    let (t, n) = (table(6, 4), [4.0, 0.0, 3.0]);
    type Build = fn(&Arc<Domain>) -> crate::Result<Expr>;
    let cases: [(&str, Build, usize); 4] = [
        ("gather", |d| slot(0, 6, 4, d).gather(&slot(1, 3, 1, d)), 3 * 4),
        ("scatterAdd", |d| slot(0, 6, 4, d).slice_rows(0, 3)?.scatter_add(&slot(1, 3, 1, d), 5), 3 * 4 + 5 * 4 + 3 * 4),
        ("concatRows", |d| slot(0, 6, 4, d).concat_rows(&slot(0, 6, 4, d)), 12 * 4),
        ("sliceRows", |d| slot(0, 6, 4, d).slice_rows(1, 4), 4 * 4),
    ];
    for (name, build, work) in cases {
        let program = build(&limited(work)).unwrap().compile().unwrap();
        let message = build(&limited(work - 1)).unwrap().compile().expect_err("refused").to_string();
        assert!(message.contains("work budget"), "{name}: {message}");
        let denied = Budget::new(0);
        let slots = program.signature().len();
        let mut first = None;
        for spacing in [1, 2] {
            let tensors = [laid_out(&t, 6, 4, spacing, false), laid_out(&n, 3, 1, spacing, false)];
            let views: Vec<View<'_>> = tensors.iter().take(slots).map(Tensor::borrow).collect();
            let mut out = vec![0x55u8; program.output_shape().elements().unwrap() * 4];
            // A lone stage of these needs no temporary; `scatterAdd` here has a slice before it, which does.
            if name == "scatterAdd" {
                assert!(program.run_into(&views, &mut out, &denied).is_err(), "its slice is a temporary");
                assert!(out.iter().all(|byte| *byte == 0x55), "{name}: wrote before it was refused");
                program.run_into(&views, &mut out, &Budget::new(1 << 12)).unwrap();
            } else {
                program.run_into(&views, &mut out, &denied).unwrap();
                assert_eq!((denied.peak(), denied.allocations()), (0, 0), "{name}");
            }
            assert_eq!(first.get_or_insert_with(|| out.clone()), &out, "{name} spaced {spacing}");
        }
    }
}

#[test]
fn rows_are_not_moved_by_what_cannot_number_or_hold_them() {
    let domain = domain();
    let refused = |graph: crate::Result<Expr>, part: &str| {
        let message = graph.expect_err("refused").to_string();
        assert!(message.contains(part), "{message}");
    };
    let (t, column, wide) = (slot(0, 4, 3, &domain), slot(1, 2, 1, &domain), slot(1, 2, 2, &domain));
    let scalar = Expr::constant(1.0, domain.clone()).unwrap();
    // Numbers are one column, and neither side is a constant.
    refused(t.gather(&wide), "gather takes a matrix and one column");
    refused(t.gather(&slot(1, 1, 2, &domain)), "gather takes a matrix and one column");
    refused(t.gather(&scalar), "gather takes a matrix and one column");
    refused(scalar.gather(&column), "gather takes a matrix and one column");
    refused(t.scatter_add(&wide, 4), "scatterAdd takes a matrix and one column");
    refused(scalar.scatter_add(&column, 4), "scatterAdd takes a matrix and one column");
    refused(t.scatter_add(&scalar, 4), "scatterAdd takes a matrix and one column");
    refused(t.scatter_add(&column, 4), "one row number for each row");
    assert!(t.scatter_add(&slot(1, 4, 1, &domain), 0).is_ok());
    // Joined rows have as many columns as each other, and a slice stays inside its matrix.
    refused(t.concat_rows(&wide), "as many columns as each other");
    refused(t.concat_rows(&scalar), "concatRows takes two matrices");
    refused(scalar.concat_rows(&t), "concatRows takes two matrices");
    refused(scalar.slice_rows(0, 1), "sliceRows takes a matrix");
    for (first, count) in [(0, 5), (4, 1), (5, 0), (usize::MAX, 1), (1, usize::MAX), (usize::MAX, usize::MAX)] {
        refused(t.slice_rows(first, count), "rows the matrix has");
    }
    assert!(t.slice_rows(4, 0).is_ok() && t.slice_rows(0, 4).is_ok());
    // A row past what f32 numbers is not gathered or made, where a host's limits would let it be.
    let roomy = Domain::with_limits(16, 16, Limits { elements: 1 << 26, work: 1 << 30 });
    let tall = |rows: usize| slot(0, rows, 1, &roomy);
    refused(tall(EXACT_ROWS + 1).gather(&slot(1, 2, 1, &roomy)), "16777216 rows");
    assert!(tall(EXACT_ROWS).gather(&slot(1, 2, 1, &roomy)).is_ok());
    refused(tall(2).scatter_add(&slot(1, 2, 1, &roomy), EXACT_ROWS + 1), "16777216 rows");
    assert!(tall(2).scatter_add(&slot(1, 2, 1, &roomy), EXACT_ROWS).is_ok());
    // The limits on elements hold what these make, as they hold everything else.
    let small = Domain::with_limits(16, 16, Limits { elements: 16, work: 1 << 20 });
    refused(slot(0, 2, 4, &small).scatter_add(&slot(1, 2, 1, &small), 5), "budget");
    refused(slot(0, 4, 4, &small).concat_rows(&slot(1, 1, 4, &small)), "budget");
    refused(slot(0, 4, 4, &small).gather(&slot(1, 5, 1, &small)), "budget");
    // Other domains' expressions are not joined to these.
    let other = slot(1, 2, 1, &Domain::new(16, 16));
    refused(t.gather(&other), "cross-domain");
    refused(t.concat_rows(&slot(1, 2, 3, &Domain::new(16, 16))), "cross-domain");
    // The generated Luau moves rows (`tests/compute/lowering.jsl` runs it); the shader refuses, even
    // where the result has its input's shape.
    let same = slot(0, 3, 1, &domain);
    let graphs = [
        same.gather(&same).unwrap(),
        same.scatter_add(&same, 3).unwrap(),
        same.slice_rows(0, 3).unwrap(),
        slot(0, 3, 1, &domain).slice_rows(0, 1).unwrap().concat_rows(&same.slice_rows(1, 2).unwrap()).unwrap(),
    ];
    for graph in graphs {
        let program = graph.compile().unwrap();
        assert!(program.native_source().is_ok(), "{}", program.dump());
        let refusal = program.shader_source("integer-exact").expect_err("refused").to_string();
        assert!(refusal.contains("elementwise"), "{}", program.dump());
    }
}
