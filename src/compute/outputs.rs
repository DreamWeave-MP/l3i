//! Programs of several outputs: each output is the value of its expression, every way a program
//! runs, and a run that fails writes none of them.
#![allow(clippy::cast_precision_loss, clippy::float_cmp, clippy::many_single_char_names)]
use super::adversarial::laid_out;
use super::batched::mixed;
use super::rowwise::{domain, slot};
use super::tests::{assert_same, floats, isas, read};
use crate::compute::kernels::CHUNK;
use crate::compute::*;
use std::sync::Arc;

pub(super) type Given<'a> = (&'a [f32], usize, usize);

fn laid(inputs: &[Given<'_>], spacing: usize, transposed: bool) -> Vec<Tensor> {
    inputs.iter().map(|(values, rows, cols)| laid_out(values, *rows, *cols, spacing, transposed)).collect()
}
/// A buffer for each output, filled with a byte no result here is made of.
fn untouched(program: &Program) -> Vec<Vec<u8>> {
    program.outputs().iter().map(|shape| vec![0x55u8; shape.elements().unwrap() * 4]).collect()
}
fn each(outs: &mut [Vec<u8>]) -> Vec<&mut [u8]> {
    outs.iter_mut().map(Vec::as_mut_slice).collect()
}

/// `program` run every way one runs, on inputs given as their values, rows and columns: the
/// reference, its own route over inputs lying whole, fresh tensors, and every strict instantiation's
/// general path over each layout. All agree to the bit on every output, and those
/// are returned. An output whose expression reads every input is also what that expression's
/// own program gives.
pub(super) fn every_way(outputs: &[&Expr], inputs: &[Given<'_>], numeric: Numeric) -> Vec<Vec<f32>> {
    let program = Expr::compile_each(outputs, numeric).unwrap();
    let budget = Budget::new(1 << 24);
    let whole = laid(inputs, 1, false);
    let views: Vec<View<'_>> = whole.iter().map(Tensor::borrow).collect();
    let expected: Vec<Vec<f32>> = program.run_reference_each(&views, &budget).unwrap().iter().map(read).collect();
    assert_eq!(expected.len(), outputs.len());
    for (nth, output) in outputs.iter().enumerate() {
        assert_eq!(expected[nth].len(), program.outputs()[nth].elements().unwrap());
        let Ok(alone) = output.compile_with(numeric) else { continue };
        if numeric == Numeric::Strict && alone.signature() == program.signature() {
            assert_eq!(alone.output_shape(), program.outputs()[nth]);
            let mut out = vec![0x55u8; expected[nth].len() * 4];
            alone.run_into(&views, &mut out, &budget).unwrap();
            assert_same(&expected[nth], &floats(&out), &format!("output {nth} by its own program"));
        }
    }
    let agrees = |outs: &[Vec<u8>], context: &str| {
        for (nth, out) in outs.iter().enumerate() {
            assert_same(&floats(out), &expected[nth], &format!("output {nth} {context}"));
        }
    };
    let mut outs = untouched(&program);
    program.run_into_each(&views, &mut each(&mut outs), &budget, None).unwrap();
    agrees(&outs, "by its own route");
    let tensors: Vec<&Tensor> = whole.iter().collect();
    let fresh = program.run_each(&tensors, &budget, None).unwrap();
    assert_eq!(fresh.len(), outputs.len());
    for (nth, tensor) in fresh.iter().enumerate() {
        assert_eq!(tensor.shape(), program.outputs()[nth]);
        assert_same(&read(tensor), &expected[nth], &format!("output {nth} as a tensor"));
    }
    drop(fresh);
    if numeric == Numeric::Strict {
        for (spacing, transposed) in [(1, false), (2, false), (1, true), (3, true)] {
            let tensors = laid(inputs, spacing, transposed);
            let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
            for isa in isas() {
                outs = untouched(&program);
                program.run_each_with(&views, &mut each(&mut outs), &budget, isa, CHUNK).unwrap();
                agrees(&outs, &format!("spaced {spacing}, turned {transposed}, {isa:?}"));
            }
        }
    }
    assert_eq!(budget.used(), 0);
    expected
}

/// A layer of `rows` rows from `inner` columns to `cols`: its inputs, and by plain loops in the order
/// the contract gives, the product, the layer and the sum of each of the layer's rows.
#[allow(clippy::type_complexity)]
fn layer(rows: usize, inner: usize, cols: usize) -> ([Vec<f32>; 3], [Vec<f32>; 3]) {
    let (x, w, b) = (mixed(rows * inner, 3), mixed(inner * cols, 5), mixed(cols, 7));
    let mut product = vec![0.0f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            for k in 0..inner {
                product[row * cols + col] += x[row * inner + k] * w[k * cols + col];
            }
        }
    }
    let rectified: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let sum = product[i] + b[i % cols];
            if sum <= 0.0 { 0.0 } else { sum }
        })
        .collect();
    let sums = rectified.chunks(cols).map(|row| row.iter().fold(0.0f32, |sum, value| sum + value)).collect();
    ([x, w, b], [product, rectified, sums])
}

#[test]
fn every_output_is_its_expressions_value_in_the_order_asked_and_as_often() {
    let domain = domain();
    let (rows, inner, cols) = (3, 4, 5);
    let ([x, w, b], [product, rectified, sums]) = layer(rows, inner, cols);
    let inputs: [Given<'_>; 3] = [(&x, rows, inner), (&w, inner, cols), (&b, 1, cols)];
    let input = slot(0, rows, inner, &domain);
    let pre = input.matmul(&slot(1, inner, cols, &domain)).unwrap();
    let hidden = pre.add(&slot(2, 1, cols, &domain)).unwrap().relu().unwrap();
    let summed = hidden.sum_rows().unwrap();
    let constant = Expr::constant(2.5, domain.clone()).unwrap();
    // Every order of the three, so each is the last step, is read by a later stage, or is neither.
    let named: [(&Expr, &[f32]); 3] = [(&pre, &product), (&hidden, &rectified), (&summed, &sums)];
    for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        let outputs: Vec<&Expr> = order.iter().map(|nth| named[*nth].0).collect();
        let program = Expr::compile_each(&outputs, Numeric::Strict).unwrap();
        let shapes: Vec<Shape> =
            order.iter().map(|nth| [(rows, cols), (rows, cols), (rows, 1)][*nth]).map(matrix).collect();
        assert_eq!(program.outputs(), shapes, "{order:?}");
        assert_eq!(program.output_shape(), shapes[0]);
        assert_eq!(program.signature().len(), 3);
        // A program this small keeps how its stages run, whatever it is asked for.
        assert!(program.keeps_its_stages().is_some(), "{order:?}");
        let got = every_way(&outputs, &inputs, Numeric::Strict);
        for (place, nth) in order.iter().enumerate() {
            assert_same(&got[place], named[*nth].1, &format!("{order:?} output {place}"));
        }
    }
    // One output on its own, the same one twice, twice around another, an input, and a constant.
    for outputs in [
        vec![&hidden],
        vec![&hidden, &hidden],
        vec![&summed, &pre, &summed, &pre, &summed],
        vec![&input, &hidden, &input],
        vec![&hidden, &input],
        vec![&constant, &summed],
        vec![&summed, &constant, &constant],
    ] {
        let got = every_way(&outputs, &inputs, Numeric::Strict);
        for (place, output) in outputs.iter().enumerate() {
            let expected: &[f32] = match () {
                () if std::ptr::eq(*output, &raw const pre) => &product,
                () if std::ptr::eq(*output, &raw const hidden) => &rectified,
                () if std::ptr::eq(*output, &raw const summed) => &sums,
                () if std::ptr::eq(*output, &raw const input) => &x,
                () => &[2.5],
            };
            assert_same(&got[place], expected, &format!("output {place} of {}", outputs.len()));
        }
    }
}
fn matrix((rows, cols): (usize, usize)) -> Shape {
    Shape::Matrix(rows, cols)
}

#[test]
fn outputs_of_every_kind_of_stage_agree_with_the_reference_however_they_are_shared() {
    let domain = domain();
    let (a, b) = (mixed(6 * 4, 11), mixed(6 * 4, 13));
    let indices = [5.0f32, 0.0, 2.0, 2.0];
    let inputs: [Given<'_>; 3] = [(&a, 6, 4), (&b, 6, 4), (&indices, 4, 1)];
    let (x, y, which) = (slot(0, 6, 4, &domain), slot(1, 6, 4, &domain), slot(2, 4, 1, &domain));
    let sum = x.add(&y).unwrap();
    let scaled = sum.mul(&x).unwrap();
    let turned = y.transpose().unwrap();
    let gram = x.matmul(&turned).unwrap();
    let soft = sum.softmax().unwrap();
    let picked = scaled.gather(&which).unwrap();
    let apart = x.squared_distances(&picked).unwrap();
    let most = soft.reduce(Reduce::ArgMax).unwrap();
    let joined = picked.concat_rows(&x.slice_rows(1, 2).unwrap()).unwrap();
    let all = [&sum, &scaled, &turned, &gram, &soft, &picked, &apart, &most, &joined, &which];
    // Each with every other, in both orders, beside one that reads every input, and all of them at
    // once, forwards and backwards.
    for first in all {
        for second in all {
            every_way(&[first, second, &picked], &inputs, Numeric::Strict);
        }
    }
    let forwards = every_way(&all, &inputs, Numeric::Strict);
    let reversed: Vec<&Expr> = all.iter().rev().copied().collect();
    let backwards = every_way(&reversed, &inputs, Numeric::Strict);
    for (nth, output) in forwards.iter().enumerate() {
        assert_same(output, &backwards[all.len() - 1 - nth], &format!("output {nth}"));
    }
    // Two loops that share a loop: the second reads the first's rounded result, as its own program does.
    assert_eq!(forwards[1], forwards[0].iter().zip(&a).map(|(sum, x)| sum * x).collect::<Vec<f32>>());
    // Outputs that are empty, or all zeros for want of an inner dimension, beside one that is neither.
    let none = slot(0, 0, 4, &domain).matmul(&slot(1, 4, 3, &domain)).unwrap();
    let zeros = slot(2, 2, 0, &domain).matmul(&slot(3, 0, 3, &domain)).unwrap();
    let some = slot(1, 4, 3, &domain).relu().unwrap();
    let w = mixed(12, 17);
    let given: [Given<'_>; 4] = [(&[], 0, 4), (&w, 4, 3), (&[], 2, 0), (&[], 0, 3)];
    for outputs in [[&none, &zeros, &some], [&some, &none, &zeros], [&zeros, &some, &none]] {
        let got = every_way(&outputs, &given, Numeric::Strict);
        for (place, output) in outputs.iter().enumerate() {
            if std::ptr::eq(*output, &raw const none) {
                assert_eq!(got[place].len(), 0);
            } else if std::ptr::eq(*output, &raw const zeros) {
                assert_eq!(got[place].iter().map(|zero| zero.to_bits()).collect::<Vec<_>>(), [0; 6]);
            } else {
                assert_eq!(got[place], w.iter().map(|w| w.max(0.0)).collect::<Vec<f32>>());
            }
        }
    }
}

#[test]
fn an_output_is_the_value_the_rest_of_a_fast_program_reads() {
    let domain = domain();
    let (rows, cols) = (4, 9);
    let (a, b, c) = (mixed(rows * cols, 21), mixed(rows * cols, 23), mixed(rows * cols, 25));
    let inputs: [Given<'_>; 3] = [(&a, rows, cols), (&b, rows, cols), (&c, rows, cols)];
    let slots = [0, 1, 2].map(|id| slot(id, rows, cols, &domain));
    let product = slots[0].mul(&slots[1]).unwrap();
    let sum = product.add(&slots[2]).unwrap();
    // Alone, a fast program may fuse the product into the sum. Asked for the product too, it rounds
    // the product once, gives that, and adds to that: no output is a value the others did not read.
    let got = every_way(&[&product, &sum], &inputs, Numeric::Fast);
    let rounded: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a * b).collect();
    assert_eq!(got[0], rounded);
    assert_eq!(got[1], rounded.iter().zip(&c).map(|(product, c)| product + c).collect::<Vec<f32>>());
    let strict = every_way(&[&product, &sum], &inputs, Numeric::Strict);
    assert_eq!(got, strict);
}

#[test]
fn a_run_that_fails_writes_no_output_and_one_that_succeeds_writes_them_all() {
    let domain = domain();
    // A small layer, which keeps its stages and is charged whole before the first runs, and one too
    // large to, whose stages are charged as they come.
    for (rows, inner, cols, kept) in [(3, 4, 5, true), (40, 30, 70, false)] {
        let ([x, w, b], [product, rectified, sums]) = layer(rows, inner, cols);
        let inputs: [Given<'_>; 3] = [(&x, rows, inner), (&w, inner, cols), (&b, 1, cols)];
        let pre = slot(0, rows, inner, &domain).matmul(&slot(1, inner, cols, &domain)).unwrap();
        let hidden = pre.add(&slot(2, 1, cols, &domain)).unwrap().relu().unwrap();
        let summed = hidden.sum_rows().unwrap();
        let program = Expr::compile_each(&[&pre, &hidden, &summed], Numeric::Strict).unwrap();
        assert_eq!(program.keeps_its_stages().is_some(), kept);
        let expected = [&product, &rectified, &sums];
        // Whole and in order for the kept route, and turned so that the general path has to pack too.
        for transposed in [false, true] {
            let tensors = laid(&inputs, 1, transposed);
            let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
            let enough = Budget::new(1 << 24);
            let held = enough.used();
            let mut outs = untouched(&program);
            program.run_into_each(&views, &mut each(&mut outs), &enough, None).unwrap();
            // Both temporaries are held to the end, so the least that is enough is no less than their size.
            let temporaries = (product.len() + rectified.len()) * 4;
            let (mut refused, mut least) = (0, None);
            let step = if kept { 1 } else { 97 };
            for limit in (0..temporaries + 4096).step_by(step).chain([usize::MAX]) {
                let budget = Budget::new(limit.saturating_add(held));
                let before = budget.used();
                outs = untouched(&program);
                let ran = if limit % 2 == 0 {
                    program.run_into_each(&views, &mut each(&mut outs), &budget, None)
                } else {
                    program.run_each_with(&views, &mut each(&mut outs), &budget, Isa::detect(), CHUNK)
                };
                assert_eq!(budget.used(), before, "limit {limit}");
                match ran {
                    Ok(()) => {
                        least.get_or_insert(limit);
                        for (nth, out) in outs.iter().enumerate() {
                            assert_same(&floats(out), expected[nth], &format!("limit {limit} output {nth}"));
                        }
                    }
                    Err(error) => {
                        refused += 1;
                        assert!(least.is_none(), "limit {limit} refused after a lower one was enough");
                        assert!(error.to_string().contains("budget"), "{error}");
                        assert!(outs.iter().flatten().all(|byte| *byte == 0x55), "limit {limit} wrote an output");
                    }
                }
            }
            let least = least.expect("the largest limit is enough");
            assert!(refused > 0 && least >= temporaries, "refused {refused}, least {least} of {temporaries}");
        }
    }
}

#[test]
fn outputs_are_held_to_their_number_their_sizes_and_their_program() {
    let domain = domain();
    let x = slot(0, 2, 3, &domain);
    let (doubled, summed) = (x.add(&x).unwrap(), x.sum_rows().unwrap());
    let program = Expr::compile_each(&[&doubled, &summed], Numeric::Strict).unwrap();
    let budget = Budget::new(1 << 20);
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = laid_out(&values, 2, 3, 1, false);
    let views = [tensor.borrow()];
    let refused = |ran: crate::Result<()>, message: &str| {
        let error = ran.expect_err(message).to_string();
        assert!(error.contains(message), "{error} is not {message}");
    };
    // A buffer too few, one too many, and each of the two too small or too large, by either path:
    // nothing is written.
    let mut outs = [vec![0x55u8; 28], vec![0x55u8; 28], vec![0x55u8; 8]];
    for general in [false, true] {
        let mut run = |sizes: &[usize], message: &str| {
            let mut given: Vec<&mut [u8]> = outs.iter_mut().zip(sizes).map(|(out, size)| &mut out[..*size]).collect();
            let ran = if general {
                program.run_each_with(&views, &mut given, &budget, Isa::detect(), CHUNK)
            } else {
                program.run_into_each(&views, &mut given, &budget, None)
            };
            refused(ran, message);
        };
        run(&[24], "output set mismatch");
        run(&[], "output set mismatch");
        run(&[24, 8, 8], "output set mismatch");
        run(&[20, 8], "output byte size mismatch");
        run(&[24, 4], "output byte size mismatch");
        run(&[8, 8], "output byte size mismatch");
        run(&[28, 8], "output byte size mismatch");
        run(&[24, 12], "output byte size mismatch");
    }
    assert!(outs.iter().flatten().all(|byte| *byte == 0x55));
    // What takes one output refuses a program of two, and writes nothing.
    refused(program.run_into(&views, &mut outs[0][..24], &budget), "output set mismatch");
    refused(program.run_with(&views, &mut outs[0][..24], &budget, Isa::detect(), CHUNK), "output set mismatch");
    // Nor does it take one stage asked for twice, though the stage alone would keep a route for one
    // buffer: a loop, and a product.
    let square = slot(0, 2, 2, &domain).matmul(&slot(1, 2, 2, &domain)).unwrap();
    let pair = [laid_out(&values[..4], 2, 2, 1, false), laid_out(&values[2..], 2, 2, 1, false)];
    let pair = [pair[0].borrow(), pair[1].borrow()];
    assert!(square.compile().unwrap().keeps_a_route().is_some() && doubled.compile().unwrap().keeps_its_loop());
    for (twice, views, size) in [(&doubled, &views[..], 24), (&square, &pair[..], 16)] {
        let both = Expr::compile_each(&[twice, twice], Numeric::Strict).unwrap();
        assert!(both.keeps_a_route().is_none() && !both.keeps_its_loop());
        refused(both.run_into(views, &mut outs[0][..size], &budget), "output set mismatch");
        let (first, second) = outs.split_at_mut(1);
        both.run_into_each(views, &mut [&mut first[0][..size], &mut second[0][..size]], &budget, None).unwrap();
        assert!(first[0][..size] == second[0][..size] && first[0][..size].iter().any(|byte| *byte != 0x55));
        first[0][..size].fill(0x55);
        second[0][..size].fill(0x55);
    }
    assert!(outs.iter().flatten().all(|byte| *byte == 0x55));
    // An input that is an output is copied to it, and the stages that read the input still do.
    let copied = Expr::compile_each(&[&x, &doubled, &summed], Numeric::Strict).unwrap();
    assert!(!copied.dump().contains("Temp(0)"), "{}", copied.dump());
    assert!(copied.keeps_its_stages().is_some());
    assert!(program.run(&[&tensor], &budget).expect_err("two outputs").to_string().contains("run_each"));
    assert!(
        program.run_reference(&views, &budget).expect_err("two outputs").to_string().contains("run_reference_each")
    );
    // The inputs are checked before anything is allocated, as they are for one output.
    assert!(program.run_each(&[], &budget, None).expect_err("no input").to_string().contains("slot set mismatch"));
    assert_eq!(budget.used(), 0);
    // Neither generated source has a second result to write: both refuse, though every step is elementwise.
    let twice = Expr::compile_each(&[&doubled, &doubled.relu().unwrap()], Numeric::Strict).unwrap();
    for source in [twice.native_source(), twice.shader_source("integer-exact")] {
        assert!(source.expect_err("two outputs").to_string().contains("one output only"));
    }
    assert!(doubled.compile().unwrap().native_source().is_ok());
    // No outputs is no program, and one domain's expressions make no program with another's.
    assert!(Expr::compile_each(&[], Numeric::Strict).expect_err("none").to_string().contains("at least one output"));
    let other = slot(0, 2, 3, &super::rowwise::domain());
    let crossed = Expr::compile_each(&[&doubled, &other], Numeric::Strict).expect_err("two domains").to_string();
    assert!(crossed.contains("cross-domain"), "{crossed}");
    // The shapes each slot was given are held to across outputs, as they are within one.
    let narrower = slot(0, 2, 2, &domain);
    let conflict = Expr::compile_each(&[&doubled, &narrower], Numeric::Strict).expect_err("two shapes").to_string();
    assert!(conflict.contains("conflicting slot types"), "{conflict}");
    // A program says which stage is which output only when it has more than one.
    assert!(program.dump().contains("(output [0])") && program.dump().contains("(output [1])"));
    assert!(!doubled.compile().unwrap().dump().contains("output"));
}

#[test]
fn every_output_counts_toward_a_programs_work_and_its_nodes() {
    let limited = |work: usize| Domain::with_limits(64, 16, Limits { elements: 1 << 12, work });
    // Two products of 6x5 from four terms each: 120 multiply-adds apiece.
    let build = |domain: &Arc<Domain>, both: bool| {
        let (a, b, c) = (slot(0, 6, 4, domain), slot(1, 4, 5, domain), slot(2, 4, 5, domain));
        let (first, second) = (a.matmul(&b).unwrap(), a.matmul(&c).unwrap());
        if both {
            Expr::compile_each(&[&first, &second], Numeric::Strict)
        } else {
            Expr::compile_each(&[&first, &first], Numeric::Strict)
        }
    };
    assert!(build(&limited(240), true).is_ok());
    let over = build(&limited(239), true).expect_err("refused").to_string();
    assert!(over.contains("work budget"), "{over}");
    // The same output asked for twice is computed once.
    assert!(build(&limited(120), false).is_ok());
    // What the outputs share is a node once, and what they do not is a node each.
    let domain = Domain::with_limits(1 << 12, 16, Limits { elements: 1 << 12, work: 1 << 20 });
    let x = slot(0, 2, 2, &domain);
    let mut chain = vec![x.relu().unwrap()];
    while chain.len() < 1022 {
        chain.push(chain.last().unwrap().add(&x).unwrap());
    }
    let whole: Vec<&Expr> = chain.iter().collect();
    // The slot and 1,022 steps over it, every one an output: 1,023 nodes.
    let program = Expr::compile_each(&whole, Numeric::Strict).unwrap();
    assert_eq!((program.outputs().len(), program.steps().len()), (1022, 1023));
    // One more step that nothing else is part of is one node too many, last or first.
    let apart = x.softmax().unwrap();
    let other = x.transpose().unwrap();
    for outputs in [[&whole[..], &[&apart, &other]].concat(), [&[&apart, &other], &whole[..]].concat()] {
        let over = Expr::compile_each(&outputs, Numeric::Strict).expect_err("too many nodes").to_string();
        assert!(over.contains("node budget"), "{over}");
    }
    // An output asked for again is no node, but outputs are counted too.
    let again: Vec<&Expr> = std::iter::repeat_n(&chain[0], 1024).collect();
    assert_eq!(Expr::compile_each(&again, Numeric::Strict).unwrap().outputs().len(), 1024);
    let once_more: Vec<&Expr> = std::iter::repeat_n(&chain[0], 1025).collect();
    let over = Expr::compile_each(&once_more, Numeric::Strict).expect_err("too many outputs").to_string();
    assert!(over.contains("output budget"), "{over}");
}

/// One scoped thread for each task.
#[derive(Debug)]
struct Threads(usize);
impl Executor for Threads {
    fn workers(&self) -> usize {
        self.0
    }
    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        std::thread::scope(|scope| {
            for index in 0..tasks {
                scope.spawn(move || task(index));
            }
        });
    }
}

#[test]
fn outputs_shared_among_workers_are_the_bits_one_thread_gives() {
    let domain = Domain::with_limits(64, 16, Limits { elements: 1 << 22, work: 1 << 30 });
    // A product and a loop over it, each large enough to share.
    let (rows, inner, cols) = (700, 40, 640);
    let (x, w, b) = (mixed(rows * inner, 31), mixed(inner * cols, 33), mixed(cols, 35));
    let pre = slot(0, rows, inner, &domain).matmul(&slot(1, inner, cols, &domain)).unwrap();
    let hidden = pre.add(&slot(2, 1, cols, &domain)).unwrap().relu().unwrap();
    let summed = hidden.sum_rows().unwrap();
    let program = Expr::compile_each(&[&hidden, &pre, &summed], Numeric::Strict).unwrap();
    let budget = Budget::new(1 << 28);
    let tensors = laid(&[(&x, rows, inner), (&w, inner, cols), (&b, 1, cols)], 1, false);
    let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
    let mut alone = untouched(&program);
    program.run_into_each(&views, &mut each(&mut alone), &budget, None).unwrap();
    for workers in [2, 3, 8] {
        let mut shared = untouched(&program);
        program.run_into_each(&views, &mut each(&mut shared), &budget, Some(&Threads(workers))).unwrap();
        assert!(shared == alone, "{workers} workers");
        let inputs: Vec<&Tensor> = tensors.iter().collect();
        let fresh = program.run_each(&inputs, &budget, Some(&Threads(workers))).unwrap();
        for (nth, tensor) in fresh.iter().enumerate() {
            assert!(tensor.readback().unwrap() == alone[nth], "{workers} workers, output {nth}");
        }
    }
    assert_eq!(budget.used(), 0);
}

/// A program as data, for a backend that runs its own kernels: every instruction by the name a script
/// calls it, what it reads before it, the shape it makes, and which steps are the outputs.
#[test]
fn a_program_is_its_steps_by_name_and_its_outputs_by_step() {
    let domain = domain();
    let (x, w, picks) = (slot(0, 4, 3, &domain), slot(1, 3, 3, &domain), slot(2, 2, 1, &domain));
    let one = Expr::constant(0.5, domain.clone()).unwrap();
    let product = x.matmul(&w).unwrap();
    let elementwise = product
        .add(&one)
        .unwrap()
        .mul(&x)
        .unwrap()
        .relu()
        .unwrap()
        .pair(Pair::Sub, &x)
        .unwrap()
        .map(Map::Abs)
        .unwrap()
        .clamp(-1.0, 1.0)
        .unwrap()
        .keep(&x, &product)
        .unwrap();
    let outputs = [
        elementwise.clone(),
        x.sum_rows().unwrap(),
        x.reduce(Reduce::Top(2)).unwrap(),
        x.softmax().unwrap(),
        x.transpose().unwrap(),
        x.normalize(1e-5, true).unwrap(),
        x.normalize(1e-5, false).unwrap(),
        x.gather(&picks).unwrap(),
        x.slice_rows(1, 2).unwrap().scatter_add(&picks, 4).unwrap(),
        x.concat_rows(&x).unwrap(),
        x.matmul_each(&w.concat_rows(&w).unwrap(), 2).unwrap(),
        x.squared_distances(&x).unwrap(),
    ];
    let program = Expr::compile_each(&outputs.iter().collect::<Vec<_>>(), Numeric::Strict).unwrap();
    let steps = program.steps();
    let mut names: Vec<&str> = steps.iter().map(|step| step.op.name()).collect();
    names.sort_unstable();
    names.dedup();
    let mut every = vec![
        "slot",
        "constant",
        "add",
        "mul",
        "relu",
        "sub",
        "abs",
        "clamp",
        "where",
        "matmul",
        "sumRows",
        "topRows",
        "softmax",
        "transpose",
        "layerNorm",
        "rmsNorm",
        "gather",
        "sliceRows",
        "scatterAdd",
        "concatRows",
        "matmulEach",
        "squaredDistances",
    ];
    every.sort_unstable();
    assert_eq!(names, every);
    for (id, step) in steps.iter().enumerate() {
        let read: Vec<usize> = step.op.operands().into_iter().flatten().collect();
        // What a step reads comes before it; a slot and a constant read nothing.
        assert!(read.iter().all(|operand| *operand < id), "{} at {id} reads {read:?}", step.op.name());
        assert_eq!(read.is_empty(), matches!(step.op, Instruction::Slot(_) | Instruction::Constant(_)));
        // The elementwise ones read what the planner's own list says they read.
        if step.op.reads().iter().any(Option::is_some) {
            assert_eq!(step.op.operands(), step.op.reads());
        }
    }
    // The outputs are steps, in the order asked, with the shapes asked.
    assert_eq!(program.roots().len(), outputs.len());
    for (root, (shape, output)) in program.roots().iter().zip(program.outputs().iter().zip(&outputs)) {
        assert_eq!(steps[*root].shape, *shape);
        assert_eq!(*shape, output.shape());
    }
    assert_eq!(program.signature(), [Shape::Matrix(4, 3), Shape::Matrix(3, 3), Shape::Matrix(2, 1)]);
    // Each name is the method a script calls.
    let names: Vec<&str> =
        [Reduce::Max, Reduce::ArgMin].iter().map(|operation| Instruction::Reduce(*operation, 0).name()).collect();
    assert_eq!(names, ["maxRows", "argminRows"]);
    assert_eq!([Map::Gelu, Map::Rsqrt].map(|operation| Instruction::Map(operation, 0).name()), ["gelu", "rsqrt"]);
    assert_eq!(Instruction::Pair(Pair::Div, 0, 0).name(), "div");
}

/// A row number that names no row fails the run with every output as it was, even one a stage before
/// the failing one has made, every way a program runs.
#[test]
fn a_row_number_that_names_no_row_writes_no_output() {
    let domain = domain();
    let (t, numbers) = (slot(0, 4, 3, &domain), slot(1, 2, 1, &domain));
    // The first output is made before the gather or the scatter, which a later stage reads.
    let early = t.relu().unwrap();
    let gathered = t.gather(&numbers).unwrap().add(&early.slice_rows(0, 2).unwrap()).unwrap();
    let scattered = early.slice_rows(1, 2).unwrap().scatter_add(&numbers, 4).unwrap().add(&early).unwrap();
    for numeric in [Numeric::Strict, Numeric::Fast] {
        for outputs in [[&early, &gathered], [&gathered, &early], [&early, &scattered], [&scattered, &early]] {
            let program = Expr::compile_each(&outputs, numeric).unwrap();
            let values: Vec<f32> = (0..12).map(|i| i as f32 - 5.0).collect();
            let budget = Budget::new(1 << 20);
            for bad in [4.0, -1.0, 0.5, f32::NAN] {
                let tensors = laid(&[(&values, 4, 3), (&[1.0, bad], 2, 1)], 1, false);
                let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
                let refused = |ran: crate::Result<()>, how: &str| {
                    assert!(ran.expect_err(how).to_string().contains("a row number names no row"), "{how}");
                };
                let mut outs = untouched(&program);
                refused(program.run_into_each(&views, &mut each(&mut outs), &budget, None), "by its own route");
                assert!(outs.iter().flatten().all(|byte| *byte == 0x55), "{numeric:?} {bad}: an output was written");
                for isa in isas() {
                    refused(program.run_each_with(&views, &mut each(&mut outs), &budget, isa, CHUNK), "general");
                    assert!(outs.iter().flatten().all(|byte| *byte == 0x55), "{isa:?} {bad}: an output was written");
                }
                let tensors: Vec<&Tensor> = tensors.iter().collect();
                refused(program.run_each(&tensors, &budget, None).map(drop), "as tensors");
                refused(program.run_reference_each(&views, &budget).map(drop), "the reference");
            }
            assert_eq!(budget.used(), 0);
            // Numbers that name rows run every way to the same bits.
            every_way(&outputs, &[(&values, 4, 3), (&[1.0, 3.0], 2, 1)], numeric);
        }
    }
}

/// Each output computed gives the one NaN, wherever among the stages it is and whatever reads it, and
/// each that only moves elements keeps their bits.
/// A small program's output that is given twice, and read again, is settled before any copy of it.
#[test]
fn a_copied_output_gives_the_one_nan() {
    let domain = domain();
    for bits in [0xffc1_2345u32, 0x7f80_0001, 0xffff_ffff] {
        let given = [f32::from_bits(bits), 1.0, 2.0, 3.0];
        let sums = slot(0, 2, 2, &domain).sum_rows().unwrap();
        let outputs = [&sums, &sums.scale(2.0).unwrap(), &sums];
        for numeric in [Numeric::Strict, Numeric::Fast] {
            assert!(Expr::compile_each(&outputs, numeric).unwrap().keeps_its_stages().is_some());
            let got = every_way(&outputs, &[(&given, 2, 2)], numeric);
            for (output, finite) in got.iter().zip([5.0f32, 10.0, 5.0]) {
                let output: Vec<u32> = output.iter().map(|value| value.to_bits()).collect();
                assert_eq!(output, [0x7fc0_0000, finite.to_bits()], "{bits:#010x} {numeric:?}");
            }
        }
    }
}

#[test]
fn every_output_gives_the_one_nan_unless_it_moves_another() {
    const ONE_NAN: u32 = 0x7fc0_0000;
    let domain = domain();
    let kept = [0xffc1_2345u32, 0x7f80_0001, 0xffff_ffff, 0x7fc0_0000, 0xff80_0001];
    for cols in [1, 5, 40] {
        let elements: Vec<u32> = (0..cols).map(|at| kept[at % kept.len()]).collect();
        let (given, ones) = (elements.iter().map(|bits| f32::from_bits(*bits)).collect::<Vec<_>>(), vec![1.0; cols]);
        let (x, y) = (slot(0, 1, cols, &domain), slot(1, 1, cols, &domain));
        let sum = x.add(&y).unwrap();
        let outputs = [
            &sum,
            &x,
            &sum.relu().unwrap(),
            &sum.transpose().unwrap(),
            &x.transpose().unwrap(),
            &sum,
            &sum.sum_rows().unwrap(),
            &x.matmul(&y.transpose().unwrap()).unwrap(),
            &x.slice_rows(0, 1).unwrap(),
        ];
        let moved = [1, 4, 8];
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let got = every_way(&outputs, &[(&given, 1, cols), (&ones, 1, cols)], numeric);
            for (nth, output) in got.iter().enumerate() {
                let bits: Vec<u32> = output.iter().map(|value| value.to_bits()).collect();
                let want = if moved.contains(&nth) { elements.clone() } else { vec![ONE_NAN; bits.len()] };
                assert_eq!(bits, want, "output {nth} of {cols} columns, {numeric:?}");
            }
        }
    }
}
