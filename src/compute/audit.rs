//! The engine's promises under deliberate failure and at memory's edges: `Err` leaves caller storage
//! alone, charges cover what they account for, kernels stay inside what they were given, and a Fast
//! dot product honours its error bound against exact arithmetic.
#![allow(clippy::many_single_char_names, clippy::cast_precision_loss, clippy::cast_possible_wrap)]
use super::adversarial::{Vector, all_one_nan, bytes_of, floats, laid_out, one_nan};
use crate::compute::kernels::Inline;
use crate::compute::*;
use std::sync::Arc;

/// Every shape of failure a program can meet needs one of these: elementwise with walked sources,
/// each row stage, a product packing `b`, a strided product packing its operands, and several stages.
fn programs() -> Vec<(&'static str, Program, Vec<Tensor>)> {
    let domain = Domain::new(1 << 12, 1 << 12);
    let values: Vec<f32> = (0..144).map(|i| (i % 23) as f32 * 0.25 - 2.0).collect();
    let slot = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let square = slot(0, 12, 12);
    let walked = laid_out(&values, 12, 12, 2, true);
    let plain = laid_out(&values, 12, 12, 1, false);
    // More of `b` than any product reads in place.
    let many: Vec<f32> = (0..256 * 192).map(|i| (i % 23) as f32 * 0.25 - 2.0).collect();
    let wide = laid_out(&many[..48 * 48], 48, 48, 2, true);
    vec![
        (
            "walked elementwise",
            square.add(&slot(1, 12, 12)).unwrap().relu().unwrap().compile().unwrap(),
            vec![walked.clone(), plain.clone()],
        ),
        (
            // Two walked sources and a register, a chunk of each: more scratch than the stack holds.
            "walked elementwise on the heap",
            {
                let (x, y) = (slot(0, 48, 48), slot(1, 48, 48));
                let shared = x.add(&y).unwrap().relu().unwrap();
                shared.mul(&shared).unwrap().add(&shared.mul(&y).unwrap()).unwrap().compile().unwrap()
            },
            vec![wide.clone(), wide],
        ),
        ("softmax with spread columns", square.softmax().unwrap().compile().unwrap(), vec![walked.clone()]),
        (
            "normalize with spread columns",
            square.normalize(1e-5, true).unwrap().compile().unwrap(),
            vec![walked.clone()],
        ),
        (
            "packed product",
            slot(0, 7, 256).matmul(&slot(1, 256, 192)).unwrap().compile().unwrap(),
            vec![laid_out(&many[..7 * 256], 7, 256, 1, false), laid_out(&many, 256, 192, 1, false)],
        ),
        (
            "strided product",
            square.matmul(&slot(1, 12, 12)).unwrap().compile().unwrap(),
            vec![walked.clone(), walked.clone()],
        ),
        (
            "stages",
            square
                .matmul(&slot(1, 12, 12))
                .unwrap()
                .add(&square)
                .unwrap()
                .transpose()
                .unwrap()
                .softmax()
                .unwrap()
                .compile_with(Numeric::Fast)
                .unwrap(),
            vec![walked, plain],
        ),
    ]
}

/// A budget too small at any size refuses, with the caller's output untouched and everything returned.
#[test]
fn a_refused_budget_leaves_the_output_untouched_at_every_limit() {
    for (name, program, inputs) in programs() {
        let views: Vec<View<'_>> = inputs.iter().map(Tensor::borrow).collect();
        let size = program.output_shape().elements().unwrap() * 4;
        let (mut want, roomy) = (vec![0u8; size], Budget::new(1 << 24));
        program.run_into(&views, &mut want, &roomy).unwrap();
        assert_eq!(roomy.used(), 0, "{name}");
        let peak = roomy.peak();
        assert!(peak > 0, "{name} never asks for anything, so this test proves nothing");
        // Every four bytes where there are few of them, and a thousand limits where there are many.
        let step = (peak / 1024).next_multiple_of(4).max(4);
        for limit in (0..=peak).step_by(step).chain([peak - 1, peak]) {
            let budget = Budget::new(limit);
            let mut out = vec![0xa5u8; size];
            match program.run_into(&views, &mut out, &budget) {
                Ok(()) => assert!(out == want, "{name} at {limit} of {peak}: a wrong result"),
                Err(_) => {
                    assert!(out.iter().all(|byte| *byte == 0xa5), "{name} at {limit} of {peak}: wrote before failing");
                    assert!(budget.denials() > 0, "{name} at {limit} of {peak}");
                }
            }
            assert_eq!(budget.used(), 0, "{name} at {limit} of {peak}: kept a charge");
        }
        let mut out = vec![0xa5u8; size];
        assert!(program.run_into(&views, &mut out, &Budget::new(peak)).is_ok(), "{name} needs more than its peak");
        assert!(out == want, "{name}");
    }
}

/// The allocator itself refusing the nth request behaves the same way, for every n.
#[test]
fn a_refused_allocation_leaves_the_output_untouched_wherever_it_happens() {
    for (name, program, inputs) in programs() {
        let views: Vec<View<'_>> = inputs.iter().map(Tensor::borrow).collect();
        let size = program.output_shape().elements().unwrap() * 4;
        let mut want = vec![0u8; size];
        program.run_into(&views, &mut want, &Budget::new(1 << 24)).unwrap();
        let mut failures = 0;
        for fail_at in 0.. {
            let budget = Budget::new(1 << 24);
            let mut out = vec![0xa5u8; size];
            let mut seen = 0;
            let result = with_allocation_hook(
                |_| {
                    seen += 1;
                    seen - 1 != fail_at
                },
                || program.run_into(&views, &mut out, &budget),
            );
            assert_eq!(budget.used(), 0, "{name}, request {fail_at}: kept a charge");
            if result.is_ok() {
                assert!(out == want, "{name}");
                break;
            }
            failures += 1;
            assert!(out.iter().all(|byte| *byte == 0xa5), "{name}, request {fail_at}: wrote before failing");
        }
        assert!(failures > 0 || name == "walked elementwise", "{name} allocated nothing, so this test proves nothing");
    }
}

/// `run` keeps nothing of a failed attempt either, and a later attempt starts clean.
#[test]
fn a_failed_run_returns_every_charge_and_the_next_one_works() {
    for (name, program, inputs) in programs() {
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let budget = Budget::new(1 << 24);
        let want = program.run(&refs, &budget).unwrap().readback().unwrap();
        let after_first = budget.used();
        assert_eq!(after_first, 0, "{name}");
        let mut seen = 0;
        let refused = with_allocation_hook(
            |_| {
                seen += 1;
                false
            },
            || program.run(&refs, &budget),
        );
        assert!(refused.is_err(), "{name}");
        assert_eq!(budget.used(), 0, "{name}");
        assert_eq!(program.run(&refs, &budget).unwrap().readback().unwrap(), want, "{name}");
    }
}

/// Every piece of scratch and temporary memory is under its charge by the time it exists.
#[test]
fn every_allocation_during_a_run_is_already_charged() {
    for (name, program, inputs) in programs() {
        let views: Vec<View<'_>> = inputs.iter().map(Tensor::borrow).collect();
        let mut out = vec![0u8; program.output_shape().elements().unwrap() * 4];
        let budget = Budget::new(1 << 24);
        let (mut requests, mut largest) = (0, 0usize);
        with_allocation_hook(
            |bytes| {
                let used = budget.used();
                assert!(used >= bytes, "{name}: {bytes} bytes allocated with {used} charged");
                requests += usize::from(bytes > 0);
                largest = largest.max(bytes);
                true
            },
            || program.run_into(&views, &mut out, &budget),
        )
        .unwrap();
        assert!(requests > 0 || name == "walked elementwise", "{name} allocated nothing, so this test proves nothing");
        assert!(largest <= budget.peak(), "{name}");
        assert_eq!(budget.used(), 0, "{name}");
    }
}

/// What no host policy can permit: sizes this crate's arithmetic couldn't represent are refused
/// before anything is allocated, and a huge graph that compiles costs nothing until it is run.
#[test]
fn no_policy_lifts_what_the_arithmetic_can_represent() {
    let anything = Limits { elements: usize::MAX, work: usize::MAX };
    let domain = Domain::with_limits(64, 8, anything);
    let huge = |rows, cols| Expr::slot(0, Shape::Matrix(rows, cols), domain.clone());
    assert!(Shape::Matrix(usize::MAX, 2).elements().is_err());
    assert!(Shape::Matrix(1 << 40, 1 << 40).elements().is_err(), "the product overflows");
    assert!(Shape::Matrix(usize::MAX, 0).elements().is_err(), "a zero doesn't excuse the other side");
    assert!(huge(1 << 58, 1).is_err(), "past what bytes can address");
    assert!(huge(1 << 30, 1 << 30).is_err());
    let budget = Budget::with_elements(1 << 20, usize::MAX);
    assert!(Tensor::import(&[], Shape::Matrix(1 << 58, 1), &budget).is_err());
    // Work that overflows when counted.
    let a = huge(1 << 28, 1 << 28).unwrap();
    let b = huge(1 << 28, 1 << 28).unwrap();
    assert!(a.matmul(&b).is_err());
    // Work the count can hold: compiling allocates nothing, and running asks the budget first.
    let big = huge(1 << 28, 1 << 20).unwrap().relu().unwrap().compile().unwrap();
    assert_eq!(budget.used(), 0);
    let empty: [u8; 0] = [];
    let input = View::contiguous(&empty, Shape::Matrix(0, 0)).unwrap();
    assert!(big.run_into(&[input], &mut [], &budget).is_err(), "the wrong shape, caught before any size");
    let out = big.run(&[], &budget);
    assert!(out.is_err(), "no input");
    assert_eq!(budget.peak(), 0);
    // Under a host's limits, the same sizes are refused sooner.
    let cautious = Domain::new(64, 8);
    assert!(Expr::slot(0, Shape::Matrix(1 << 20, 2), cautious.clone()).is_err());
    assert!(Expr::slot(0, Shape::Matrix(1 << 21, 0), cautious).is_err());
}

/// The work a plan counts reaches the policy for every kind of stage, whichever limit it comes from.
#[test]
fn the_work_limit_counts_what_each_stage_executes() {
    let shape = Shape::Matrix(64, 64);
    let limited = |work| Domain::with_limits(64, 8, Limits { elements: 1 << 20, work });
    let elementwise = |domain: Arc<Domain>| {
        let x = Expr::slot(0, shape, domain).unwrap();
        x.add(&x).unwrap().relu().unwrap().compile().is_ok()
    };
    assert!(elementwise(limited(64 * 64 * 2)));
    assert!(!elementwise(limited(64 * 64 * 2 - 1)));
    let product = |domain: Arc<Domain>| {
        let x = Expr::slot(0, shape, domain).unwrap();
        x.matmul(&x).map(|_| ()).is_ok()
    };
    assert!(product(limited(64 * 64 * 64)));
    assert!(!product(limited(64 * 64 * 64 - 1)));
    let rows = |domain: Arc<Domain>| Expr::slot(0, shape, domain).unwrap().softmax().unwrap().compile().is_ok();
    assert!(rows(limited(64 * 64 * 6)));
    assert!(!rows(limited(64 * 64 * 6 - 1)));
}

/// A product the textbook loop answers asks the budget for nothing and allocates nothing.
#[test]
fn a_tiny_product_needs_no_scratch() {
    let domain = Domain::new(16, 16);
    let shape = Shape::Matrix(8, 8);
    let values: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let tensor = laid_out(&values, 8, 8, 1, false);
    let slot = Expr::slot(0, shape, domain).unwrap();
    let program = slot.matmul(&slot).unwrap().compile().unwrap();
    let mut out = vec![0u8; 64 * 4];
    let nothing = Budget::new(0);
    with_allocation_hook(
        |bytes| panic!("{bytes} bytes for a product that packs nothing"),
        || program.run_into(&[tensor.borrow()], &mut out, &nothing),
    )
    .unwrap();
    assert_eq!(floats(&out)[0], (0..8).map(|p| (p * p * 8) as f32).sum::<f32>());
}

/// The explicit kernels check what they read before reading it, whatever their callers promise.
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "factors.step")]
fn a_full_size_kernel_refuses_too_few_factors() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_factors_reach_the_kernel();
}

/// Two rows of 32 factors and six rows of 32 outputs are what a strip of two blocks needs.
#[test]
#[cfg(target_arch = "x86_64")]
fn a_strip_that_fits_exactly_is_accepted() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_strip_reaches_the_kernel(64, 192);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "factors.elements.len()")]
fn a_strip_refuses_too_few_factors_for_its_last_block() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_strip_reaches_the_kernel(63, 192);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "out.len()")]
fn a_strip_refuses_too_little_output_for_its_last_block() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_strip_reaches_the_kernel(64, 191);
}

/// Two groups of six rows, 3 scales apart, read 35 scales: the last row needs only two. They fill 192 outputs.
#[test]
#[cfg(target_arch = "x86_64")]
fn row_groups_that_fit_exactly_are_accepted() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_groups_reach_the_kernel(35, 192);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "scales.elements.len()")]
fn row_groups_refuse_too_few_scales_for_the_last() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_groups_reach_the_kernel(34, 192);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "out.len()")]
fn row_groups_refuse_too_little_output_for_the_last() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_groups_reach_the_kernel(35, 191);
}

/// Five rows two deep and two apart read 10 scales; across two blocks of 32 columns, 64 apart, they read
/// 128 factors and fill 320 outputs.
#[test]
#[cfg(target_arch = "x86_64")]
fn broad_blocks_that_fit_exactly_are_accepted() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_broad_reaches_the_kernel(10, 128, 320);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "<= scales")]
fn broad_blocks_refuse_too_few_scales_for_the_last_row() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_broad_reaches_the_kernel(9, 128, 320);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "<= factors")]
fn broad_blocks_refuse_too_few_factors_for_the_last_block() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_broad_reaches_the_kernel(10, 127, 320);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "<= sums")]
fn broad_blocks_refuse_too_little_output_for_the_last_block() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_broad_reaches_the_kernel(10, 128, 319);
}

/// Seven rows two deep and two apart read 14 scales; down one block of 16 columns they read 32 factors
/// and fill 112 outputs.
#[test]
#[cfg(target_arch = "x86_64")]
fn a_tall_block_that_fits_exactly_is_accepted() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_tall_reaches_the_kernel(14, 32, 112);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "<= scales")]
fn a_tall_block_refuses_too_few_scales_for_the_last_row() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_tall_reaches_the_kernel(13, 32, 112);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "<= factors")]
fn a_tall_block_refuses_too_few_factors_for_the_last_product() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_tall_reaches_the_kernel(14, 31, 112);
}
#[test]
#[cfg(target_arch = "x86_64")]
#[should_panic(expected = "<= sums")]
fn a_tall_block_refuses_too_little_output_for_the_last_row() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    crate::compute::kernels::short_tall_reaches_the_kernel(14, 32, 111);
}

/// Everything the engine allocates starts on a cache line, at any size and when empty.
#[test]
fn engine_buffers_start_on_a_cache_line() {
    let budget = Budget::new(1 << 24);
    for bytes in [0usize, 1, 4, 63, 64, 65, 4096, 1 << 17, 1 << 20] {
        let allocation = budget.allocate(bytes).unwrap();
        assert!(allocation.bytes.as_ptr().addr().is_multiple_of(64), "{bytes} bytes");
        assert_eq!(allocation.bytes.len(), bytes);
        assert!(allocation.bytes.iter().all(|byte| *byte == 0), "{bytes} bytes aren't zeroed");
    }
    let mut seen = None;
    crate::compute::kernels::with_scratch(1024, |scratch| seen = Some(scratch.as_ptr().addr())).unwrap();
    assert!(seen.unwrap().is_multiple_of(64));
}

/// Bytes that must survive a kernel, around a region it may write.
const GUARD: usize = 64;
struct Guarded {
    bytes: Vec<u8>,
    start: usize,
    len: usize,
}
impl Guarded {
    fn new(len: usize, misalign: usize) -> Self {
        Self { bytes: vec![0xa5; GUARD + misalign + len + GUARD], start: GUARD + misalign, len }
    }
    fn out(&mut self) -> &mut [u8] {
        &mut self.bytes[self.start..self.start + self.len]
    }
    fn assert_guards(&self, label: &str) {
        let (before, rest) = self.bytes.split_at(self.start);
        let after = &rest[self.len..];
        assert!(before.iter().chain(after).all(|byte| *byte == 0xa5), "{label}: wrote outside its output");
    }
}

/// Exactly the shapes either side of every block boundary, at every misalignment of operands and
/// output, under each instantiation: bit-identical to a textbook loop and never outside the output.
#[test]
fn products_stay_inside_misaligned_outputs_and_match_the_textbook_at_every_boundary() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 26);
    let mut state = 0x6a09_e667_f3bc_c908_u64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
    };
    for &m in &[1usize, 2, 5, 6, 7, 11, 12, 13, 18, 37] {
        for &k in &[1usize, 2, 63, 64, 127, 128, 129, 255, 257] {
            for &n in &[1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255, 256, 257] {
                let misalign = (m + k + n) % 4;
                let a: Vec<f32> = (0..m * k).map(|_| unit()).collect();
                let b: Vec<f32> = (0..k * n).map(|_| unit()).collect();
                // Storage with the operands starting at a byte offset no f32 could sit at.
                let tensor = |values: &[f32], rows, cols, shift: usize| {
                    let mut bytes = vec![0u8; shift];
                    bytes.extend_from_slice(&bytes_of(values));
                    let strides = [cols * 4, 4];
                    Tensor::from_storage(Arc::new(Vector(bytes)), Shape::Matrix(rows, cols), shift, strides).unwrap()
                };
                let (ta, tb) = (tensor(&a, m, k, 3 - misalign), tensor(&b, k, n, misalign));
                let product = Expr::slot(0, Shape::Matrix(m, k), domain.clone())
                    .unwrap()
                    .matmul(&Expr::slot(1, Shape::Matrix(k, n), domain.clone()).unwrap())
                    .unwrap();
                let oracle = |fused: bool| {
                    let mut sums = vec![0.0f32; m * n];
                    for i in 0..m {
                        for j in 0..n {
                            for p in 0..k {
                                let (x, y) = (a[i * k + p], b[p * n + j]);
                                let sum = sums[i * n + j];
                                sums[i * n + j] = if fused { x.mul_add(y, sum) } else { sum + x * y };
                            }
                        }
                    }
                    sums
                };
                let prepared = [
                    (ta.clone(), tb.clone()),
                    (ta.clone(), tb.prepare_right(&budget).unwrap()),
                    (ta.prepare_left(&budget).unwrap(), tb.clone()),
                ];
                let strict = product.compile().unwrap();
                let fast = product.compile_with(Numeric::Fast).unwrap();
                let (strict_want, fused_want) = (oracle(false), oracle(true));
                for (left, right) in &prepared {
                    let views = [left.borrow(), right.borrow()];
                    for isa in [Isa::Baseline, Isa::Avx2, Isa::Fma].into_iter().filter(|isa| isa.available()) {
                        let label = format!("{m}x{k}x{n} {isa:?}");
                        let mut out = Guarded::new(m * n * 4, misalign);
                        strict.run_with(&views, out.out(), &budget, isa, CHUNK).unwrap();
                        out.assert_guards(&label);
                        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&floats(out.out())), bits(&strict_want), "strict {label}");
                        // Dot products long enough to reorder are `relaxed_dot`'s tests' business.
                        let mut out = Guarded::new(m * n * 4, misalign);
                        fast.run_with(&views, out.out(), &budget, isa, CHUNK).unwrap();
                        out.assert_guards(&label);
                        if isa == Isa::Fma && (n > 1 || k < 64 || left.prepared_bytes() > 0 && m > 1) {
                            assert_eq!(bits(&floats(out.out())), bits(&fused_want), "fast {label}");
                        } else if isa != Isa::Fma {
                            assert_eq!(bits(&floats(out.out())), bits(&strict_want), "fast {label}");
                        }
                    }
                }
            }
        }
    }
}

/// The explicit kernels at the smallest products that reach them, small enough for Miri to run:
/// `MIRIFLAGS=-Zmiri-disable-isolation RUSTFLAGS='-Ctarget-feature=+avx2,+fma' cargo +nightly miri test`.
#[test]
fn the_full_size_kernels_at_their_smallest_stay_inside_what_they_were_given() {
    // Under those flags Miri must really be walking the explicit kernels, not the baseline.
    #[cfg(all(miri, target_feature = "fma"))]
    assert!(Isa::Fma.available() && Isa::Avx2.available());
    let domain = Domain::new(16, 16);
    let budget = Budget::new(1 << 20);
    for (m, k, n) in [(6, 3, 16), (7, 3, 16), (12, 2, 17), (6, 1, 32), (13, 2, 33)] {
        let a: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.5 - 2.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| i as f32 * 0.25 - 1.0).collect();
        let shift = |values: &[f32], rows, cols| {
            let mut bytes = vec![0u8; 1];
            bytes.extend_from_slice(&bytes_of(values));
            Tensor::from_storage(Arc::new(Vector(bytes)), Shape::Matrix(rows, cols), 1, [cols * 4, 4]).unwrap()
        };
        let (ta, tb) = (shift(&a, m, k), shift(&b, k, n));
        let prepared = tb.prepare_right(&budget).unwrap();
        let product = Expr::slot(0, Shape::Matrix(m, k), domain.clone())
            .unwrap()
            .matmul(&Expr::slot(1, Shape::Matrix(k, n), domain.clone()).unwrap())
            .unwrap();
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = product.compile_with(numeric).unwrap();
            for right in [&tb, &prepared] {
                let mut out = Guarded::new(m * n * 4, 1);
                program.run_into(&[ta.borrow(), right.borrow()], out.out(), &budget).unwrap();
                out.assert_guards("smallest");
                for i in 0..m {
                    for j in 0..n {
                        let want: f32 = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                        let got = floats(out.out())[i * n + j];
                        assert!((got - want).abs() <= 1e-3, "{m}x{k}x{n}: {got} against {want}");
                    }
                }
            }
        }
    }
}

/// Products of every kind, and how a strict and a fused program of each computes it by a kept route, on
/// a host with the explicit kernels and the fused instruction: the loops compiled for a size, those for a few
/// columns that keep their sums in registers where they were measured soonest, one pass of
/// the block kernels over `b` where it lies, their planned calls, and [`kernels::matmul`] with nothing to
/// pack into, for the textbook loop, one row, one column and products too deep or too wide for one pass.
/// A product that has to pack `b` keeps none.
type Kept = Option<&'static str>;
const LONE: [((usize, usize, usize), Kept, Kept); 33] = [
    ((2, 2, 2), Some("fixed"), Some("fixed")),
    ((4, 4, 4), Some("fixed"), Some("fixed")),
    ((8, 8, 8), Some("narrow"), Some("fixed")),
    ((4, 5, 4), Some("narrow"), Some("narrow")),
    ((8, 12, 4), Some("narrow"), Some("narrow")),
    ((17, 2, 8), Some("narrow"), Some("narrow")),
    ((1, 1, 1), Some("vector"), Some("vector")),
    ((2, 1, 8), Some("narrow"), Some("narrow")),
    ((8, 12, 1), Some("vector"), Some("vector")),
    ((8, 8, 1), Some("vector"), Some("vector")),
    ((32, 32, 1), Some("vector"), Some("vector")),
    ((1, 12, 8), Some("vector"), Some("vector")),
    ((1, 8, 8), Some("vector"), Some("vector")),
    ((1, 32, 32), Some("vector"), Some("vector")),
    ((2, 300, 8), Some("unpacked"), Some("unpacked")),
    ((64, 300, 64), Some("unpacked"), Some("unpacked")),
    ((64, 64, 300), Some("unpacked"), Some("unpacked")),
    ((8, 200, 250), None, None),
    ((100, 64, 256), None, None),
    ((300, 64, 300), None, None),
    ((64, 64, 200), Some("in place"), Some("planned")),
    ((2, 2, 8), Some("narrow"), Some("narrow")),
    ((2, 2, 32), Some("in place"), Some("planned")),
    ((3, 5, 17), Some("narrow"), Some("narrow")),
    ((6, 3, 16), Some("in place"), Some("narrow")),
    ((7, 4, 16), Some("narrow"), Some("planned")),
    ((9, 8, 32), Some("in place"), Some("planned")),
    ((5, 16, 40), Some("in place"), Some("planned")),
    ((8, 8, 64), Some("in place"), Some("planned")),
    ((12, 4, 56), Some("in place"), Some("planned")),
    ((24, 24, 24), Some("narrow"), Some("planned")),
    ((13, 2, 33), Some("in place"), Some("planned")),
    ((4, 200, 40), Some("in place"), Some("planned")),
];
/// Whether a view is what a kept route is for: its elements in row-major order with nothing between them, and
/// nothing packed ahead for them. A dimension of one takes no step, whatever its stride says.
fn lies_whole(view: &View<'_>) -> bool {
    let (rows, cols) = view.shape.dims();
    (rows == 1 || view.strides[0] == cols * 4) && (cols == 1 || view.strides[1] == 4) && view.prepared.is_none()
}
/// A program that is one product keeps its route, and takes it only for operands lying whole and in
/// order: the general path's bits either way, its refusals unchanged, nothing written outside the output
/// and nothing written at all when a run is refused.
#[test]
fn a_lone_product_takes_its_kept_route_only_for_what_it_was_made_for() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 24);
    let values = |count: usize, seed: usize| -> Vec<f32> {
        (0..count).map(|i| ((i * 7 + seed) % 23) as f32 * 0.37 - 2.3).collect()
    };
    let shifted = |values: &[f32], rows, cols, shift: usize| {
        let mut bytes = vec![0u8; shift];
        bytes.extend_from_slice(&bytes_of(values));
        Tensor::from_storage(Arc::new(Vector(bytes)), Shape::Matrix(rows, cols), shift, [cols * 4, 4]).unwrap()
    };
    let slot = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let bits = |bytes: &[u8]| floats(bytes).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for ((m, k, n), strict, fused) in LONE {
        let (a, b) = (values(m * k, 1), values(k * n, 5));
        let (ta, tb) = (shifted(&a, m, k, 1), shifted(&b, k, n, 3));
        let product = slot(0, m, k).matmul(&slot(1, k, n)).unwrap();
        for (numeric, how) in [(Numeric::Strict, strict), (Numeric::Fast, fused)] {
            let program = product.compile_with(numeric).unwrap();
            let isa = if numeric == Numeric::Fast { Isa::detect_fast() } else { Isa::detect() };
            let label = format!("{m}x{k}x{n} {numeric:?}");
            // On any host a product keeps a route exactly where nothing has to be packed for it.
            let kept = program.keeps_a_route().is_some();
            assert_eq!(kept, kernels::matmul_scratch(m, k, n, isa) == 0, "{label}");
            if cfg!(target_arch = "x86_64") && Isa::detect_fast() == Isa::Fma {
                assert_eq!(program.keeps_a_route(), how, "{label}");
            }
            // The general path, which an instantiation named by the caller always takes.
            let general = |views: &[View<'_>]| {
                let mut want = vec![0u8; m * n * 4];
                program.run_with(views, &mut want, &budget, isa, CHUNK).unwrap();
                bits(&want)
            };
            let views = [ta.borrow(), tb.borrow()];
            let want = general(&views);
            let mut out = Guarded::new(m * n * 4, 1);
            program.run_into(&views, out.out(), &budget).unwrap();
            out.assert_guards(&label);
            assert_eq!(bits(out.out()), want, "{label}");
            let mut routed = Guarded::new(m * n * 4, 3);
            assert_eq!(program.runs_by_its_route(&views, routed.out()), kept, "{label}");
            routed.assert_guards(&label);
            assert!(!kept || bits(routed.out()) == want, "{label} by its route");
            let made = program.run(&[&ta, &tb], &budget).unwrap();
            let made = made.borrow();
            assert_eq!(bits(&made.bytes[made.offset..made.offset + m * n * 4]), want, "{label} into a new tensor");
            // Operands the route was not made for: spread apart, or packed ahead of time.
            let spread = (laid_out(&a, m, k, 2, false), laid_out(&b, k, n, 3, false));
            let packed = (ta.prepare_left(&budget).unwrap(), tb.prepare_right(&budget).unwrap());
            for (left, right) in [(&spread.0, &tb), (&ta, &spread.1), (&packed.0, &tb), (&ta, &packed.1)] {
                let views = [left.borrow(), right.borrow()];
                let mut out = Guarded::new(m * n * 4, 2);
                program.run_into(&views, out.out(), &budget).unwrap();
                out.assert_guards(&label);
                assert_eq!(bits(out.out()), general(&views), "{label} with other operands");
                let mut untouched = vec![0xa5u8; m * n * 4];
                let ran = program.runs_by_its_route(&views, &mut untouched);
                assert_eq!(ran, kept && views.iter().all(lies_whole), "{label} with other operands");
                assert!(!ran || bits(&untouched) == general(&views), "{label} with other operands by its route");
                assert!(ran || untouched.iter().all(|byte| *byte == 0xa5), "{label}: a route not taken wrote");
            }
            // What every run refuses, without a byte written.
            let taller = shifted(&values((m + 1) * k, 2), m + 1, k, 0);
            let deeper = shifted(&values((k + 1) * n, 3), k + 1, n, 0);
            let mut untouched = vec![0xa5u8; m * n * 4 + 4];
            let size = m * n * 4;
            assert!(program.run_into(&views[..1], &mut untouched[..size], &budget).is_err(), "{label}");
            assert!(program.run_into(&[views[0], views[1], views[1]], &mut untouched[..size], &budget).is_err());
            assert!(
                program.run_into(&[taller.borrow(), views[1]], &mut untouched[..size], &budget).is_err(),
                "{label}"
            );
            assert!(
                program.run_into(&[views[0], deeper.borrow()], &mut untouched[..size], &budget).is_err(),
                "{label}"
            );
            assert!(program.run_into(&views, &mut untouched[..size - 4], &budget).is_err(), "{label}");
            assert!(program.run_into(&views, &mut untouched, &budget).is_err(), "{label}");
            assert!(untouched.iter().all(|byte| *byte == 0xa5), "{label}: a refused run wrote");
        }
    }
    // A product that reads nothing keeps no route: every run of it gives zeros, or nothing at all.
    for (m, k, n) in [(0, 3, 4), (3, 0, 4), (3, 4, 0)] {
        let product = slot(0, m, k).matmul(&slot(1, k, n)).unwrap();
        for numeric in [Numeric::Strict, Numeric::Fast] {
            assert_eq!(product.compile_with(numeric).unwrap().keeps_a_route(), None, "{m}x{k}x{n} {numeric:?}");
        }
    }
    // An input multiplied by itself is one input, and a second is refused.
    let (square, values) = (slot(0, 12, 12), values(144, 9));
    let program = square.matmul(&square).unwrap().compile_with(Numeric::Fast).unwrap();
    let tensor = shifted(&values, 12, 12, 2);
    let (mut want, mut out) = (vec![0u8; 576], Guarded::new(576, 3));
    program.run_with(&[tensor.borrow()], &mut want, &budget, Isa::detect_fast(), CHUNK).unwrap();
    program.run_into(&[tensor.borrow()], out.out(), &budget).unwrap();
    out.assert_guards("a square");
    assert_eq!(bits(out.out()), bits(&want));
    assert!(program.run_into(&[tensor.borrow(), tensor.borrow()], out.out(), &budget).is_err());
    assert_eq!(bits(out.out()), bits(&want), "a refused run wrote");
}

/// Products either side of what a fused program plans its kernels' calls for, and whether it does:
/// blocks of 32 columns, across them in one call and down them, where one call too many is not kept; blocks of other widths
/// beside them; the smallest products, which loops take; many rows a few products deep in 8, 16 and 24
/// columns, which the kernel that holds their factors takes; and ragged widths under 24 columns too
/// deep for their rows.
const PLANNED: [((usize, usize, usize), bool); 48] = [
    ((2, 2, 32), true),
    ((3, 4, 32), true),
    ((200, 8, 32), true),
    ((5, 8, 64), true),
    ((3, 4, 96), true),
    ((9, 16, 32), true),
    ((100, 4, 64), true),
    ((1563, 1, 64), true),
    ((2000, 4, 64), true),
    ((1560, 5, 64), true),
    ((1563, 5, 64), false),
    ((12, 4, 48), true),
    ((3, 4, 40), true),
    ((7, 4, 40), true),
    ((7, 8, 16), true),
    ((3, 5, 16), false),
    ((7, 8, 24), true),
    ((2, 2, 8), false),
    ((2, 1, 8), false),
    ((8, 8, 8), false),
    ((2, 2, 7), false),
    ((16, 3, 8), false),
    ((17, 3, 8), false),
    ((17, 4, 8), true),
    ((12, 3, 16), false),
    ((13, 3, 16), false),
    ((13, 4, 16), true),
    ((8, 3, 24), true),
    ((9, 3, 24), false),
    ((20, 4, 24), true),
    ((21, 4, 24), false),
    ((21, 5, 24), true),
    ((6, 6, 12), false),
    ((6, 7, 12), false),
    ((7, 48, 9), false),
    ((8, 48, 12), false),
    ((8, 49, 12), false),
    ((9, 16, 15), false),
    ((9, 17, 9), false),
    ((100, 16, 12), false),
    ((100, 17, 12), false),
    ((3, 15, 20), false),
    ((3, 16, 20), false),
    ((4, 64, 20), true),
    ((9, 31, 23), false),
    ((9, 32, 17), false),
    ((10, 64, 17), true),
    ((3, 64, 25), true),
];
/// A program that is one loop over inputs of its output's shape keeps that loop, and takes it only for
/// inputs lying whole and in order: the general path's bits either way, at every length around a chunk,
/// its refusals unchanged, nothing written outside the output and nothing written at all when a run is
/// refused.
#[test]
#[allow(clippy::too_many_lines)] // One program after another, each checked the same way.
fn a_lone_loop_takes_its_kept_route_only_for_inputs_lying_whole_and_in_order() {
    let budget = Budget::new(1 << 24);
    let values = |count: usize, seed: usize| -> Vec<f32> {
        (0..count).map(|i| ((i * 7 + seed * 5) % 23) as f32 * 0.37 - 2.3).collect()
    };
    let shifted = |values: &[f32], shape: Shape, shift: usize| {
        let mut bytes = vec![0u8; shift];
        bytes.extend_from_slice(&bytes_of(values));
        bytes.extend_from_slice(&[0u8; 5]);
        Tensor::from_storage(Arc::new(Vector(bytes)), shape, shift, [shape.dims().1 * 4, 4]).unwrap()
    };
    let bits = |bytes: &[u8]| floats(bytes).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut kept_once = 0;
    for (rows, cols) in [(1, 1), (1, 4), (3, 7), (1, 1023), (4, 256), (5, 205), (1, 2500)] {
        let domain = Domain::new(1 << 10, 1 << 10);
        let whole = Shape::Matrix(rows, cols);
        let slot = |id, shape| Expr::slot(id, shape, domain.clone()).unwrap();
        let number = |value| Expr::constant(value, domain.clone()).unwrap();
        let (x, y, z, w) = (slot(0, whole), slot(1, whole), slot(2, whole), slot(3, whole));
        let (single, row) = (slot(1, Shape::Matrix(1, 1)), slot(1, Shape::Matrix(1, cols)));
        let polynomial =
            [0.25, -0.5, 0.125, 0.75].iter().fold(x.clone(), |v, c| v.mul(&x).unwrap().add(&number(*c)).unwrap());
        let long = [&y, &z, &w, &y, &z, &w, &y].iter().fold(x.clone(), |v, o| v.add(o).unwrap().relu().unwrap());
        // Each graph, the shapes of its inputs and whether it is one loop over inputs of the output's shape.
        let cases: Vec<(&str, Expr, Vec<Shape>, bool)> = vec![
            ("a sum", x.add(&y).unwrap(), vec![whole; 2], true),
            ("a product and a sum", x.mul(&y).unwrap().add(&z).unwrap(), vec![whole; 3], true),
            ("a rectifier", x.relu().unwrap(), vec![whole], true),
            ("a constant", x.add(&number(0.5)).unwrap(), vec![whole], true),
            ("a square", x.mul(&x).unwrap(), vec![whole], true),
            ("three steps", x.add(&y).unwrap().relu().unwrap().mul(&x).unwrap(), vec![whole; 2], true),
            ("two products", x.mul(&y).unwrap().add(&z.mul(&w).unwrap()).unwrap(), vec![whole; 4], true),
            ("a polynomial", polynomial, vec![whole], true),
            ("inputs read out of order", z.mul(&y).unwrap().add(&x).unwrap().relu().unwrap(), vec![whole; 3], true),
            ("one value for all", x.add(&single).unwrap(), vec![whole, Shape::Matrix(1, 1)], rows * cols == 1),
            ("one row for all", x.add(&row).unwrap(), vec![whole, Shape::Matrix(1, cols)], rows == 1),
            ("more than one loop", long, vec![whole; 4], false),
        ];
        for (name, graph, shapes, kept) in cases {
            for numeric in [Numeric::Strict, Numeric::Fast] {
                let program = graph.compile_with(numeric).unwrap();
                let isa = if numeric == Numeric::Fast { Isa::detect_fast() } else { Isa::detect() };
                let label = format!("{name} {rows}x{cols} {numeric:?}");
                assert_eq!(program.keeps_its_loop(), kept, "{label}");
                kept_once += usize::from(kept);
                let size = rows * cols * 4;
                let data: Vec<Vec<f32>> =
                    shapes.iter().enumerate().map(|(i, shape)| values(shape.elements().unwrap(), i + 1)).collect();
                let tensors: Vec<Tensor> =
                    data.iter().zip(&shapes).enumerate().map(|(i, (v, shape))| shifted(v, *shape, i + 1)).collect();
                // The general path, which an instantiation named by the caller always takes.
                let general = |views: &[View<'_>]| {
                    let mut want = vec![0u8; size];
                    program.run_with(views, &mut want, &budget, isa, CHUNK).unwrap();
                    bits(&want)
                };
                let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
                let want = general(&views);
                let mut out = Guarded::new(size, 1);
                program.run_into(&views, out.out(), &budget).unwrap();
                out.assert_guards(&label);
                assert_eq!(bits(out.out()), want, "{label}");
                let mut routed = Guarded::new(size, 3);
                // Several loops, or an operand repeated for every row or element, are kept as stages are.
                let kept = kept || program.keeps_its_stages().is_some();
                assert_eq!(program.runs_by_its_route(&views, routed.out()), kept, "{label}");
                routed.assert_guards(&label);
                assert!(!kept || bits(routed.out()) == want, "{label} by its route");
                let made = program.run(&tensors.iter().collect::<Vec<_>>(), &budget).unwrap();
                let made = made.borrow();
                assert_eq!(bits(&made.bytes[made.offset..made.offset + size]), want, "{label} into a new tensor");
                // Inputs the route was not made for: each in turn spread apart, or lying by columns.
                for other in 0..shapes.len() {
                    let (r, c) = shapes[other].dims();
                    for transposed in [false, true] {
                        let moved = laid_out(&data[other], r, c, 2, transposed);
                        let mut views = views.clone();
                        views[other] = moved.borrow();
                        let mut out = Guarded::new(size, 2);
                        program.run_into(&views, out.out(), &budget).unwrap();
                        out.assert_guards(&label);
                        assert_eq!(bits(out.out()), want, "{label} with input {other} laid out otherwise");
                        let mut untouched = vec![0xa5u8; size];
                        let ran = program.runs_by_its_route(&views, &mut untouched);
                        assert_eq!(ran, kept && views.iter().all(lies_whole), "{label} with input {other}");
                        assert!(!ran || bits(&untouched) == want, "{label} with input {other} by its route");
                        assert!(ran || untouched.iter().all(|byte| *byte == 0xa5), "{label}: a route not taken wrote");
                    }
                }
                // What every run refuses, without a byte written.
                let mut untouched = vec![0xa5u8; size + 4];
                let taller = shifted(&values((rows + 1) * cols, 2), Shape::Matrix(rows + 1, cols), 0);
                let reshaped = shifted(&data[0], Shape::Matrix(cols, rows), 0);
                let more: Vec<View<'_>> = views.iter().copied().chain([views[0]]).collect();
                assert!(program.run_into(&views[1..], &mut untouched[..size], &budget).is_err(), "{label}");
                assert!(program.run_into(&more, &mut untouched[..size], &budget).is_err(), "{label}");
                // The second has as many elements, lying whole and in order, in rows of another length.
                for first in [Some(&taller), (rows != cols).then_some(&reshaped)].into_iter().flatten() {
                    let mut views = views.clone();
                    views[0] = first.borrow();
                    assert!(program.run_into(&views, &mut untouched[..size], &budget).is_err(), "{label}");
                }
                assert!(program.run_into(&views, &mut untouched[..size - 4], &budget).is_err(), "{label}");
                assert!(program.run_into(&views, &mut untouched, &budget).is_err(), "{label}");
                assert!(untouched.iter().all(|byte| *byte == 0xa5), "{label}: a refused run wrote");
            }
        }
    }
    assert_eq!(kept_once, 7 * 2 * 9 + 2 + 2 * 4, "every kind of loop was kept at every length");
}

// A program of several small stages keeps how each runs and where its temporaries lie, and takes that
/// only for inputs lying whole and in order: the general path's bits, its charge and its refusals either
/// way, with no allocation, nothing written outside the output and nothing at all by a refused run.
#[test]
#[allow(clippy::too_many_lines)] // One walk over every kind of small program, with what each has to keep.
fn a_small_program_takes_its_kept_stages_only_for_inputs_lying_whole_and_in_order() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let matrix = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let values = |count: usize, seed: usize, special: bool| -> Vec<f32> {
        let value = |i: usize| match (special, (i * 5 + seed) % 11) {
            (true, 0) => f32::NAN,
            (true, 3) => f32::INFINITY,
            (true, 6) => -0.0,
            (true, 8) => f32::MIN_POSITIVE / 4.0,
            _ => ((i * 7 + seed) % 23) as f32 * 0.37 - 2.3,
        };
        (0..count).map(value).collect()
    };
    let whole = |values: &[f32], shape: Shape, shift: usize| {
        let mut bytes = vec![0u8; shift];
        bytes.extend_from_slice(&bytes_of(values));
        Tensor::from_storage(Arc::new(Vector(bytes)), shape, shift, [shape.dims().1 * 4, 4]).unwrap()
    };
    let same = |got: &[u8], want: &[u8]| {
        let (got, want) = (floats(got), floats(want));
        let alike = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
        got.len() == want.len() && got.iter().zip(&want).all(alike)
    };
    let untouched = |bytes: &[u8]| bytes.iter().all(|byte| *byte == 0xa5);
    // Each kind of program, the shapes of its inputs and whether it keeps its stages.
    let graphs = |m: usize, k: usize, n: usize| -> Vec<(&'static str, Expr, Vec<Shape>, bool)> {
        let (x, w) = (matrix(0, m, k), matrix(1, k, n));
        let (mk, kn, mn, row) = (Shape::Matrix(m, k), Shape::Matrix(k, n), Shape::Matrix(m, n), Shape::Matrix(1, n));
        let (nk, nn) = (Shape::Matrix(n, k), Shape::Matrix(n, n));
        let product = x.matmul(&w).unwrap();
        let layer = product.add(&matrix(2, 1, n)).unwrap().relu().unwrap();
        let twice = product.matmul(&matrix(2, n, n)).unwrap();
        let thrice = twice.matmul(&matrix(2, n, n)).unwrap();
        let scalar = Expr::slot(2, Shape::Scalar, domain.clone()).unwrap();
        let constant = |value| Expr::constant(value, domain.clone()).unwrap();
        vec![
            ("a layer", layer.clone(), vec![mk, kn, row], true),
            ("a product and an addend", product.add(&matrix(2, m, n)).unwrap(), vec![mk, kn, mn], true),
            (
                "two layers",
                layer.matmul(&matrix(3, n, k)).unwrap().add(&matrix(4, 1, k)).unwrap(),
                vec![mk, kn, row, nk, Shape::Matrix(1, k)],
                true,
            ),
            ("three products", product.matmul(&matrix(2, n, k)).unwrap().matmul(&w).unwrap(), vec![mk, kn, nk], true),
            ("two products summed", product.add(&matrix(2, m, k).matmul(&w).unwrap()).unwrap(), vec![mk, kn, mk], true),
            (
                "a product read by three stages",
                thrice.add(&product.mul(&twice).unwrap()).unwrap(),
                vec![mk, kn, nn],
                true,
            ),
            (
                "a scaled layer",
                product.mul(&scalar).unwrap().add(&matrix(3, 1, n)).unwrap(),
                vec![mk, kn, Shape::Scalar, row],
                true,
            ),
            (
                "a loop before a product",
                x.add(&matrix(2, m, k)).unwrap().relu().unwrap().matmul(&w).unwrap(),
                vec![mk, kn, mk],
                true,
            ),
            (
                "a row made by a product",
                matrix(0, 1, k).matmul(&w).unwrap().add(&matrix(2, m, n)).unwrap(),
                vec![Shape::Matrix(1, k), kn, mn],
                true,
            ),
            (
                "a layer with constants",
                product.mul(&constant(0.5)).unwrap().add(&constant(1.0)).unwrap().relu().unwrap(),
                vec![mk, kn],
                true,
            ),
            // A column for every column of the output is laid out an element at a time, whether it is
            // an input or a stage's result.
            ("a column addend", product.add(&matrix(2, m, 1)).unwrap(), vec![mk, kn, Shape::Matrix(m, 1)], true),
            // A row's tangent is a stage of its own before the loop that repeats it.
            (
                "a product and a row's tangent",
                product.add(&matrix(2, 1, n).map(Map::Tanh).unwrap()).unwrap(),
                vec![mk, kn, row],
                true,
            ),
            (
                "a product about its rows' means",
                product.pair(Pair::Sub, &product.reduce(Reduce::Mean).unwrap()).unwrap(),
                vec![mk, kn],
                true,
            ),
            ("a transposed product", product.transpose().unwrap(), vec![mk, kn], true),
            ("a layer and a softmax", layer.softmax().unwrap(), vec![mk, kn, row], true),
            ("a layer summed by rows", layer.sum_rows().unwrap(), vec![mk, kn, row], true),
            ("a normalized product", product.normalize(1e-5, true).unwrap(), vec![mk, kn], true),
            ("a product of a softmax", x.softmax().unwrap().matmul(&w).unwrap(), vec![mk, kn], true),
            (
                "rows summed and added to",
                product.sum_rows().unwrap().add(&matrix(2, m, 1)).unwrap(),
                vec![mk, kn, Shape::Matrix(m, 1)],
                true,
            ),
            (
                "a product of a transposed input",
                matrix(0, k, m).transpose().unwrap().matmul(&w).unwrap(),
                vec![Shape::Matrix(k, m), kn],
                true,
            ),
            ("a softmax", x.softmax().unwrap(), vec![mk], true),
            ("a normalization", x.normalize(1e-3, false).unwrap(), vec![mk], true),
            ("rows summed", x.sum_rows().unwrap(), vec![mk], true),
            ("a transposition", x.transpose().unwrap(), vec![mk], true),
            // A row added to a row is an operand of the output's shape, and a loop alone a shorter route.
            (
                "a loop with a row",
                x.add(&matrix(1, 1, k)).unwrap().relu().unwrap(),
                vec![mk, Shape::Matrix(1, k)],
                m != 1,
            ),
            // A stage of several loops keeps each, and a register for what one leaves for the next.
            ("a layer and a sigmoid", layer.map(Map::Sigmoid).unwrap(), vec![mk, kn, row], true),
            (
                "a bounded difference of a product",
                product.pair(Pair::Sub, &matrix(2, m, n)).unwrap().clamp(-1.0, 1.0).unwrap(),
                vec![mk, kn, mn],
                true,
            ),
            (
                "a product kept where an input is positive",
                product.map(Map::Tanh).unwrap().keep(&matrix(2, m, n), &matrix(3, 1, n)).unwrap(),
                vec![mk, kn, mn, row],
                true,
            ),
            // Four loops take turns with two registers.
            (
                "a product through four loops",
                (product.pair(Pair::Sub, &matrix(2, m, n)).unwrap().map(Map::Abs).unwrap())
                    .map(Map::Sqrt)
                    .unwrap()
                    .clamp(0.25, 2.0)
                    .unwrap(),
                vec![mk, kn, mn],
                true,
            ),
            (
                "loops before a product",
                x.pair(Pair::Div, &matrix(2, m, k)).unwrap().map(Map::Abs).unwrap().matmul(&w).unwrap(),
                vec![mk, kn, mk],
                true,
            ),
            // Rows reduced, alone and between other stages.
            ("a layer's greatest", layer.reduce(Reduce::Max).unwrap(), vec![mk, kn, row], true),
            ("the greatest of a product", product.reduce(Reduce::Top(n.min(2))).unwrap(), vec![mk, kn], true),
            (
                "a product's log of sums added to",
                product.reduce(Reduce::LogSumExp).unwrap().add(&matrix(2, m, 1)).unwrap(),
                vec![mk, kn, Shape::Matrix(m, 1)],
                true,
            ),
            ("where rows are greatest", x.reduce(Reduce::ArgMax).unwrap(), vec![mk], true),
            // Rows moved whole, between other stages.
            (
                "a product's rows gathered",
                product.gather(&matrix(2, 3, 1)).unwrap(),
                vec![mk, kn, Shape::Matrix(3, 1)],
                true,
            ),
            (
                "a product scattered",
                product.scatter_add(&matrix(2, m, 1), 4).unwrap(),
                vec![mk, kn, Shape::Matrix(m, 1)],
                true,
            ),
            ("a product over itself", product.concat_rows(&product.relu().unwrap()).unwrap(), vec![mk, kn], true),
            ("a layer's first row", layer.slice_rows(0, 1).unwrap(), vec![mk, kn, row], true),
            // A batch of one product, and a product's rows measured from each other.
            ("one product of a batch held at zero", x.matmul_each(&w, 1).unwrap().relu().unwrap(), vec![mk, kn], true),
            (
                "a product's rows from its rows held at zero",
                product.squared_distances(&product.relu().unwrap()).unwrap(),
                vec![mk, kn],
                true,
            ),
        ]
    };
    // Where every product of these shapes keeps a route, which the expectations above take for granted.
    let every_product_kept = cfg!(target_arch = "x86_64") && Isa::detect_fast() == Isa::Fma;
    let (mut kept_once, mut charged_once) = (0, 0);
    let shapes = [(1, 1, 1), (2, 2, 2), (8, 12, 12), (8, 12, 1), (1, 12, 8), (3, 5, 7), (5, 4, 9), (16, 16, 16)];
    let mut cases = Vec::new();
    for (m, k, n) in shapes.into_iter().chain([(4, 24, 24), (7, 3, 2)]) {
        cases.extend(
            graphs(m, k, n).into_iter().map(|case| (format!("{} {m}x{k}x{n}", case.0), case.1, case.2, case.3)),
        );
    }
    // A row for more elements than one chunk of the loop, which is what a run is charged for it.
    let chunks = graphs(40, 4, 48).swap_remove(8);
    cases.push((format!("{} over two chunks", chunks.0), chunks.1, chunks.2, true));
    // And a column for as many.
    let across = matrix(0, 40, 4).sum_rows().unwrap().add(&matrix(1, 40, 48)).unwrap();
    cases.push(("a column over two chunks".into(), across, vec![Shape::Matrix(40, 4), Shape::Matrix(40, 48)], true));
    // Temporaries that fill the stack's scratch to the byte are kept, and four bytes more are not.
    for (rows, fits) in [(32, true), (33, false)] {
        let graph = matrix(0, rows, 4).matmul(&matrix(1, 4, 64)).unwrap().relu().unwrap();
        cases.push((format!("{rows} rows of 64"), graph, vec![Shape::Matrix(rows, 4), Shape::Matrix(4, 64)], fits));
    }
    for (name, graph, slots, expected) in cases {
        for (numeric, special) in [(Numeric::Strict, false), (Numeric::Strict, true), (Numeric::Fast, false)] {
            let program = graph.compile_with(numeric).unwrap();
            let isa = if numeric == Numeric::Fast { Isa::detect_fast() } else { Isa::detect() };
            let label = format!("{name} {numeric:?}");
            let kept = program.keeps_its_stages();
            assert!(expected || kept.is_none(), "{label}");
            if every_product_kept {
                assert_eq!(kept.is_some(), expected, "{label}");
            }
            let size = program.output_shape().elements().unwrap() * 4;
            // Row numbers name rows, of the product's or of the four scattered to: one that names none fails
            // the run, which `rowwise` tests every way.
            let moved = name.starts_with("a product's rows gathered") || name.starts_with("a product scattered");
            let table = slots[0].dims().0.min(4);
            let filled = |slot: usize, shape: Shape| {
                let count = shape.elements().unwrap();
                if moved && slot == 2 {
                    return (0..count).map(|n| (n % table) as f32).collect();
                }
                values(count, slot * 3 + 1, special)
            };
            let inputs: Vec<Tensor> =
                slots.iter().enumerate().map(|(slot, shape)| whole(&filled(slot, *shape), *shape, slot % 4)).collect();
            let views: Vec<View<'_>> = inputs.iter().map(Tensor::borrow).collect();
            // The general path, which an instantiation named by the caller always takes.
            let general = |views: &[View<'_>], budget: &Arc<Budget>| {
                let mut want = vec![0u8; size];
                program.run_with(views, &mut want, budget, isa, CHUNK).map(|()| want)
            };
            let roomy = Budget::new(1 << 24);
            let want = general(&views, &roomy).unwrap();
            let (needed, budget) = (roomy.peak(), Budget::new(1 << 24));
            let mut out = Guarded::new(size, 1);
            program.run_into(&views, out.out(), &budget).unwrap();
            out.assert_guards(&label);
            assert!(same(out.out(), &want), "{label}");
            let mut routed = Guarded::new(size, 3);
            // One loop over inputs of its own shape keeps that loop, as one row of one row is.
            let ran = program.runs_by_its_route(&views, routed.out());
            assert_eq!(ran, kept.is_some() || program.keeps_its_loop(), "{label}");
            routed.assert_guards(&label);
            assert!(!ran || same(routed.out(), &want), "{label} by its route");
            if let Some((arena, charge)) = kept {
                kept_once += 1;
                // The same charge as the general path's most, and not one allocation for it.
                charged_once += usize::from(needed > 0);
                assert_eq!((budget.peak(), budget.allocations(), budget.used()), (needed, 0, 0), "{label}");
                assert!(charge == needed && arena <= 8192, "{label}: {charge} of {needed}, {arena}");
                // Refused wherever the general path is, the same way: once, with nothing written.
                let step = (needed / 40).next_multiple_of(4).max(4);
                for limit in (0..needed).step_by(step).chain(needed.checked_sub(1)) {
                    let (tight, mut out) = (Budget::new(limit), vec![0xa5u8; size]);
                    assert!(program.run_into(&views, &mut out, &tight).is_err(), "{label} at {limit}");
                    assert!(untouched(&out), "{label} at {limit}: wrote before failing");
                    assert_eq!((tight.denials(), tight.used()), (1, 0), "{label} at {limit}");
                    let tight = Budget::new(limit);
                    assert!(general(&views, &tight).is_err(), "{label} at {limit}: newly refused");
                    assert_eq!((tight.denials(), tight.used()), (1, 0), "{label} at {limit}");
                }
                let (exact, mut out) = (Budget::new(needed), vec![0xa5u8; size]);
                program.run_into(&views, &mut out, &exact).unwrap();
                assert!(same(&out, &want) && exact.denials() == 0, "{label} at its charge");
            }
            let made = program.run(&inputs.iter().collect::<Vec<_>>(), &budget).unwrap();
            let made = made.borrow();
            assert!(same(&made.bytes[made.offset..made.offset + size], &want), "{label} into a new tensor");
            let routed = kept.is_some() || program.keeps_its_loop();
            // Each input in turn spread apart, which one row or one column may be and still lie whole.
            for other in 0..inputs.len() {
                let Shape::Matrix(rows, cols) = slots[other] else { continue };
                let spread = laid_out(&filled(other, slots[other]), rows, cols, 2, false);
                let mut views = views.clone();
                views[other] = spread.borrow();
                let mut out = Guarded::new(size, 2);
                program.run_into(&views, out.out(), &budget).unwrap();
                out.assert_guards(&label);
                assert!(same(out.out(), &general(&views, &roomy).unwrap()), "{label} with input {other} spread");
                let mut refused = vec![0xa5u8; size];
                let ran = program.runs_by_its_route(&views, &mut refused);
                assert_eq!(ran, routed && views.iter().all(lies_whole), "{label} with input {other} spread");
                assert!(!ran || same(&refused, &general(&views, &roomy).unwrap()), "{label}: spread, by its route");
                assert!(ran || untouched(&refused), "{label}: stages not taken wrote");
                // Packed ahead of time, for the kernels that read it packed.
                let packed = [inputs[other].prepare_left(&roomy), inputs[other].prepare_right(&roomy)];
                for packed in packed.map(Result::unwrap) {
                    let mut views = views.clone();
                    views[other] = packed.borrow();
                    let mut out = Guarded::new(size, 2);
                    program.run_into(&views, out.out(), &budget).unwrap();
                    out.assert_guards(&label);
                    assert!(same(out.out(), &general(&views, &roomy).unwrap()), "{label} with input {other} packed");
                    let mut refused = vec![0xa5u8; size];
                    assert!(!program.runs_by_its_route(&views, &mut refused), "{label} with input {other} packed");
                    assert!(untouched(&refused), "{label}: stages not taken wrote");
                }
            }
            // What every run refuses, without a byte written.
            let mut refused = vec![0xa5u8; size + 4];
            let Shape::Matrix(rows, cols) = slots[0] else { unreachable!() };
            let taller = whole(&values((rows + 1) * cols, 2, false), Shape::Matrix(rows + 1, cols), 0);
            let mut longer = views.clone();
            longer.push(views[0]);
            let mut other = views.clone();
            other[0] = taller.borrow();
            assert!(program.run_into(&views[1..], &mut refused[..size], &budget).is_err(), "{label}");
            assert!(program.run_into(&longer, &mut refused[..size], &budget).is_err(), "{label}");
            assert!(program.run_into(&other, &mut refused[..size], &budget).is_err(), "{label}");
            assert!(program.run_into(&views, &mut refused, &budget).is_err(), "{label}");
            assert!(program.run_into(&views, &mut refused[..size - 4], &budget).is_err(), "{label}");
            assert!(untouched(&refused), "{label}: a refused run wrote");
            for views in [&views[1..], &longer, &other] {
                assert!(!program.runs_by_its_route(views, &mut refused[..size]), "{label}");
            }
            assert!(!program.runs_by_its_route(&views, &mut refused), "{label}");
            assert!(!program.runs_by_its_route(&views, &mut refused[..size - 4]), "{label}");
            assert!(untouched(&refused), "{label}: stages not taken wrote");
        }
    }
    if every_product_kept {
        assert_eq!((kept_once, charged_once), (3 * (10 * 39 + 1 + 8 + 1 + 1), 3 * (10 * 35 + 1 + 8 + 1 + 1)));
    }
}

/// One output column is each row's products added in increasing `k` from +0, however many rows are
/// computed at once and however the last of them and of their columns are reached: the textbook's bits
/// at every row count and depth around the kernels' blocks, by the kept route and by the general path,
/// strict and fused, with nothing written past the column. A fused row long enough to be summed in lanes
/// keeps the bits it has as a product of its own.
#[test]
fn one_column_matches_the_ordered_sums_at_every_row_count_and_depth() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 24);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as u32
    };
    // Mostly ordinary values of either sign, with zeros of either sign, and now and then an infinity.
    let mut value = |special: bool| match next() % 29 {
        0 => 0.0,
        1 => -0.0,
        2 if special => f32::INFINITY,
        3 if special => f32::NEG_INFINITY,
        bits => (bits as f32 - 14.0) * 0.173 + (next() % 1000) as f32 * 1e-4,
    };
    let slot = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let column = |program: &Program, a: &[f32], b: &[f32], m: usize, k: usize, isa: Option<Isa>| {
        let (ta, tb) = (laid_out(a, m, k, 1, false), laid_out(b, k, 1, 1, false));
        let mut out = Guarded::new(m * 4, 1 + m % 3);
        match isa {
            Some(isa) => program.run_with(&[ta.borrow(), tb.borrow()], out.out(), &budget, isa, CHUNK).unwrap(),
            None => program.run_into(&[ta.borrow(), tb.borrow()], out.out(), &budget).unwrap(),
        }
        out.assert_guards(&format!("{m}x{k}x1"));
        floats(out.out()).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let rows = (1..=20).chain([31, 32, 33]);
    for (m, k) in rows.flat_map(|m| (1..=13).chain([16, 17, 63, 64, 65, 96]).map(move |k| (m, k))) {
        for special in [false, true] {
            let a: Vec<f32> = (0..m * k).map(|_| value(special)).collect();
            let b: Vec<f32> = (0..k).map(|_| value(special)).collect();
            let product = slot(0, m, k).matmul(&slot(1, k, 1)).unwrap();
            for numeric in [Numeric::Strict, Numeric::Fast] {
                let program = product.compile_with(numeric).unwrap();
                let isa = if numeric == Numeric::Fast { Isa::detect_fast() } else { Isa::detect() };
                let fused = isa == Isa::Fma;
                let label = format!("{m}x{k}x1 {numeric:?} special {special}");
                let lanes = fused && k >= 64;
                let want: Vec<u32> = if lanes {
                    // Each row as a product of its own, which no kernel of several rows computes.
                    let alone = slot(0, 1, k).matmul(&slot(1, k, 1)).unwrap().compile_with(numeric).unwrap();
                    a.chunks_exact(k).map(|row| column(&alone, row, &b, 1, k, Some(isa))[0]).collect()
                } else {
                    let term = |sum: f32, (x, y): (&f32, &f32)| if fused { x.mul_add(*y, sum) } else { sum + x * y };
                    a.chunks_exact(k)
                        .map(|row| row.iter().zip(&b).fold(0.0f32, term))
                        .map(|sum| one_nan(sum).to_bits())
                        .collect()
                };
                assert_eq!(column(&program, &a, &b, m, k, None), want, "{label} by its route");
                assert_eq!(column(&program, &a, &b, m, k, Some(isa)), want, "{label} by the general path");
            }
        }
    }
}

/// A fused program that is one product plans its kernels' calls where they compute all of it in few
/// calls, a strict one never, and either way the product is the general path's to the bit, inside its
/// output.
#[test]
fn a_fused_lone_product_plans_its_calls_where_the_asm_kernels_compute_all_of_it() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 24);
    let fma = cfg!(target_arch = "x86_64") && Isa::Fma.available();
    let values = |count: usize, seed: usize| -> Vec<f32> {
        (0..count).map(|i| ((i * 11 + seed) % 29) as f32 * 0.31 - 4.1).collect()
    };
    let bits = |bytes: &[u8]| floats(bytes).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for ((m, k, n), planned) in PLANNED {
        let (ta, tb) = (laid_out(&values(m * k, 3), m, k, 1, false), laid_out(&values(k * n, 7), k, n, 1, false));
        let slot = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
        let product = slot(0, m, k).matmul(&slot(1, k, n)).unwrap();
        let views = [ta.borrow(), tb.borrow()];
        assert!(!product.compile().unwrap().plans_its_calls(), "{m}x{k}x{n}: a strict program has no fused calls");
        let program = product.compile_with(Numeric::Fast).unwrap();
        assert_eq!(program.plans_its_calls(), planned && fma, "{m}x{k}x{n}");
        let mut want = vec![0u8; m * n * 4];
        program.run_with(&views, &mut want, &budget, Isa::detect_fast(), CHUNK).unwrap();
        let mut out = Guarded::new(m * n * 4, 1);
        program.run_into(&views, out.out(), &budget).unwrap();
        out.assert_guards(&format!("{m}x{k}x{n}"));
        assert_eq!(bits(out.out()), bits(&want), "{m}x{k}x{n}");
    }
}
/// Which kernel a plan calls for blocks of 32 columns, and how often: the one for the depth; the one
/// that asks for its sums ahead where they are more than the first-level cache holds and the product
/// is at most four deep; one call across every group's blocks, or one down each block's groups for
/// every stretch of them, as measured. No result shows any of this: every choice gives the same bits.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_plan_calls_the_broad_kernel_and_the_order_measured_soonest() {
    if !Isa::Fma.available() {
        return;
    }
    let cases: [((usize, usize, usize), &str, usize); 35] = [
        // Twelve rows are four groups, no more than two to a block: across, in one call.
        ((12, 1, 64), "BroadOne", 1),
        ((12, 2, 64), "BroadTwo", 1),
        ((12, 3, 64), "BroadThree", 1),
        ((12, 4, 64), "BroadFour", 1),
        ((12, 5, 64), "BroadAny", 1),
        ((12, 8, 64), "BroadEight", 1),
        ((12, 16, 64), "BroadSixteen", 1),
        ((12, 17, 64), "BroadAny", 1),
        // One group more than two to a block: down each block.
        ((15, 2, 64), "BroadTwo", 2),
        ((18, 2, 96), "BroadTwo", 1),
        ((21, 2, 96), "BroadTwo", 3),
        ((24, 3, 128), "BroadThree", 1),
        ((27, 3, 128), "BroadThree", 4),
        // Groups of two rows go across one at a time.
        ((14, 2, 96), "BroadTwo", 2),
        ((16, 2, 96), "BroadTwo", 3),
        // One block: one call, whatever its rows.
        ((100, 3, 32), "BroadThree", 1),
        ((7, 9, 32), "BroadAny", 1),
        // Four blocks or more: deep products across whatever their rows, shallow ones down sooner.
        ((36, 3, 128), "BroadThree", 4),
        ((36, 4, 128), "BroadFour", 1),
        ((60, 12, 128), "BroadAny", 1),
        ((60, 12, 96), "BroadAny", 3),
        ((78, 12, 96), "BroadAny", 6),
        ((18, 3, 192), "BroadThree", 1),
        ((21, 3, 192), "BroadThree", 6),
        ((21, 4, 192), "BroadFour", 1),
        ((30, 2, 160), "BroadTwo", 5),
        ((15, 2, 160), "BroadTwo", 1),
        // More sums than the first-level cache holds, 32 KiB: asked for ahead, across in one call.
        ((128, 2, 64), "BroadTwo", 6),
        ((129, 1, 64), "BroadOneFar", 1),
        ((129, 2, 64), "BroadTwoFar", 1),
        ((129, 3, 64), "BroadThreeFar", 1),
        ((129, 4, 64), "BroadFourFar", 1),
        ((129, 5, 64), "BroadAny", 6),
        ((300, 3, 32), "BroadThreeFar", 1),
        ((300, 8, 128), "BroadEight", 1),
    ];
    for ((m, k, n), kernel, calls) in cases {
        let got = kernels::tiled_kernels(m, k, n).expect("a product the kernels tile");
        assert_eq!(got, vec![kernel.to_owned(); calls], "{m}x{k}x{n}");
    }
}
/// A plan runs only on operands of the sizes it was made for: its calls were checked against no others.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_plan_runs_on_operands_of_its_sizes() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    kernels::a_plan_runs_on(56, 128, 112);
}
#[cfg(target_arch = "x86_64")]
#[test]
#[should_panic(expected = "operands of its sizes")]
fn a_plan_refuses_too_few_scales() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    kernels::a_plan_runs_on(55, 128, 112);
}
#[cfg(target_arch = "x86_64")]
#[test]
#[should_panic(expected = "operands of its sizes")]
fn a_plan_refuses_too_few_factors() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    kernels::a_plan_runs_on(56, 127, 112);
}
#[cfg(target_arch = "x86_64")]
#[test]
#[should_panic(expected = "operands of its sizes")]
fn a_plan_refuses_too_little_output() {
    assert!(Isa::Fma.available(), "this host can't run the kernel under test");
    kernels::a_plan_runs_on(56, 128, 111);
}

/// Every tiling a plan makes of a small product: each kind of block alone and beside the others, the
/// last one over the one before, every size of row group, and stretches of rows; to the textbook's bits
/// and inside the output. The tiling is run for every product it covers, the ones a program leaves to
/// the general path too.
#[cfg(target_arch = "x86_64")]
#[test]
fn planned_tilings_match_the_textbook_at_every_width_and_row_count() {
    if !Isa::Fma.available() {
        return;
    }
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 24);
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
    };
    let rows = (2..=20).chain([25, 49, 73, 97, 150]);
    for m in rows {
        for k in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 32, 33, 48, 49] {
            for n in (8..=72).chain([80, 96, 100, 127, 128]) {
                let a: Vec<f32> = (0..m * k).map(|_| unit()).collect();
                let b: Vec<f32> = (0..k * n).map(|_| unit()).collect();
                let (ta, tb) = (laid_out(&a, m, k, 1, false), laid_out(&b, k, n, 1, false));
                let product = Expr::slot(0, Shape::Matrix(m, k), domain.clone())
                    .unwrap()
                    .matmul(&Expr::slot(1, Shape::Matrix(k, n), domain.clone()).unwrap())
                    .unwrap();
                let program = product.compile_with(Numeric::Fast).unwrap();
                let narrow = n <= 24 && super::narrow::soonest(m, k, n, Isa::Fma);
                // The textbook loop takes the smallest, and a loop of its own size 8x8x8. The general
                // path is sooner where few rows leave a block's pass waiting on its own sums.
                let held = match n {
                    8 => k <= 3 && m >= 17,
                    16 => k <= 3 && m >= 13,
                    24 => k <= 3 && m >= 9 || k == 4 && m >= 21,
                    _ => false,
                };
                let deepest = if m <= 6 {
                    6
                } else if m <= 8 {
                    48
                } else {
                    16
                };
                let ragged = (9..16).contains(&n) && k > deepest
                    || (17..24).contains(&n) && (m == 3 && k >= 16 || m == 9 && k >= 32);
                let tiled = m * k * n > 16 && (m, k, n) != (8, 8, 8);
                let name = format!("{m}x{k}x{n}");
                assert_eq!(program.plans_its_calls(), tiled && !narrow && !held && !ragged, "{name}");
                let want: Vec<u32> = (0..m * n)
                    .map(|at| {
                        let (i, j) = (at / n, at % n);
                        (0..k).fold(0.0f32, |sum, p| a[i * k + p].mul_add(b[p * n + j], sum)).to_bits()
                    })
                    .collect();
                let bits = |bytes: &[u8]| floats(bytes).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let mut out = Guarded::new(m * n * 4, (m + n) % 4);
                program.run_into(&[ta.borrow(), tb.borrow()], out.out(), &budget).unwrap();
                out.assert_guards(&name);
                assert_eq!(bits(out.out()), want, "{name}");
                // The tiling itself, where the program left the product to the general path.
                let elements = |values: &[f32]| values.iter().map(|v| v.to_le_bytes()).collect::<Vec<_>>();
                let mut out = Guarded::new(m * n * 4, (m + k) % 4);
                assert_eq!(kernels::tiled_product(m, k, n, &elements(&a), &elements(&b), out.out()), tiled, "{name}");
                out.assert_guards(&name);
                if tiled {
                    assert_eq!(bits(out.out()), want, "{name}, tiled");
                }
            }
        }
    }
}

/// Every element type the engine keeps inline, at the edges of the inline capacity.
#[test]
fn inline_lists_hold_any_copy_type_across_their_spill() {
    fn check<T: Copy + PartialEq + std::fmt::Debug, const N: usize>(make: impl Fn(usize) -> T) {
        for count in [0, 1, N.saturating_sub(1), N, N + 1, N + 2, 2 * N + 3] {
            let want: Vec<T> = (0..count).map(&make).collect();
            let collected: Inline<T, N> = want.iter().copied().collect();
            assert_eq!(&*collected, want.as_slice());
            let mut pushed: Inline<T, N> = Inline::new();
            for (index, item) in want.iter().enumerate() {
                pushed.push(*item);
                assert_eq!(pushed.len(), index + 1);
                assert_eq!(&pushed[..=index], &want[..=index]);
            }
        }
    }
    check::<usize, 8>(|i| i);
    check::<u8, 1>(|i| i.to_le_bytes()[0]);
    check::<(), 3>(|_| ());
    check::<u16, 0>(|i| i.to_le_bytes()[0].into());
    check::<[u64; 9], 2>(|i| [i as u64; 9]);
    check::<&str, 4>(|i| if i % 2 == 0 { "even" } else { "odd" });
}

/// The exact sum of exact f32 products: fixed point in two's complement, its least significant bit
/// 2^-298, the smallest product's. Shares nothing with floating point until `to_f64`.
struct Exact([u64; 11]);
impl Exact {
    fn new() -> Self {
        Self([0; 11])
    }
    /// `value`'s integer mantissa and binary exponent.
    fn parts(value: f32) -> (i64, i32) {
        let bits = value.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32;
        let fraction = i64::from(bits & 0x007f_ffff);
        let (mantissa, scale) = if exponent == 0 { (fraction, -149) } else { (fraction | 0x0080_0000, exponent - 150) };
        (if bits >> 31 == 1 { -mantissa } else { mantissa }, scale)
    }
    fn add_scaled(&mut self, mantissa: i64, scale: i32) {
        let shift = usize::try_from(scale + 298).expect("no product is smaller");
        let (limb, bit) = (shift / 64, shift % 64);
        let wide = i128::from(mantissa) << bit;
        let pieces = [wide as u64, (wide >> 64) as u64];
        let fill = if wide < 0 { u64::MAX } else { 0 };
        let mut carry = false;
        for index in limb..self.0.len() {
            let piece = pieces.get(index - limb).copied().unwrap_or(fill);
            let (sum, first) = self.0[index].overflowing_add(piece);
            let (sum, second) = sum.overflowing_add(u64::from(carry));
            self.0[index] = sum;
            carry = first || second;
        }
    }
    fn add_product(&mut self, x: f32, y: f32) {
        let (mx, sx) = Self::parts(x);
        let (my, sy) = Self::parts(y);
        self.add_scaled(mx * my, sx + sy);
    }
    fn subtract(&mut self, value: f32) {
        let (mantissa, scale) = Self::parts(value);
        self.add_scaled(-mantissa, scale);
    }
    /// The magnitude, rounded: good enough for an error to compare with a bound.
    fn magnitude(&self) -> f64 {
        let negative = self.0[10] >> 63 == 1;
        let mut limbs = self.0;
        if negative {
            let mut carry = true;
            for limb in &mut limbs {
                let (flipped, overflow) = (!*limb).overflowing_add(u64::from(carry));
                *limb = flipped;
                carry = overflow;
            }
        }
        let mut total = 0.0f64;
        for limb in limbs.iter().rev() {
            total = total * 18_446_744_073_709_551_616.0 + *limb as f64;
        }
        total * 2f64.powi(-298)
    }
}

#[test]
fn the_exact_accumulator_is_exact() {
    let mut sum = Exact::new();
    sum.add_product(1e30, 1e8);
    sum.add_product(-1e30, 1e8);
    assert_eq!(sum.magnitude(), 0.0);
    sum.add_product(f32::from_bits(1), f32::from_bits(1));
    assert_eq!(sum.magnitude(), 2f64.powi(-298));
    sum.add_product(1.5, 1.5);
    assert_eq!(sum.magnitude(), 2.25);
    sum.add_product(-3.0, 2.0);
    assert_eq!(sum.magnitude(), 3.75);
    sum.add_scaled(1, -298);
    sum.subtract(-3.75);
    assert_eq!(sum.magnitude(), 2f64.powi(-297), "the smallest bits are still there");
}

/// Adversarial dot products. Each pair is `a` then `b`, of length `k`.
fn dot_families(k: usize, rng: &mut impl FnMut() -> u32) -> Vec<(&'static str, Vec<f32>, Vec<f32>)> {
    let unit = |rng: &mut dyn FnMut() -> u32| (rng() >> 8) as f32 / (1u32 << 24) as f32;
    let sign = |i: usize| if i.is_multiple_of(2) { 1.0f32 } else { -1.0 };
    let mut families = Vec::new();
    let mut row = |name, f: &mut dyn FnMut(usize) -> (f32, f32)| {
        let (a, b): (Vec<f32>, Vec<f32>) = (0..k).map(f).unzip();
        families.push((name, a, b));
    };
    // Nearly everything cancels, leaving what was small.
    let mut r = |i: usize| {
        let x = unit(rng) * 4.0 + 1.0;
        (if i < k / 2 { x } else { -1.0 }, 1.0 + (i as f32) * 1e-3)
    };
    row("cancellation", &mut r);
    let mut r = |i: usize| (sign(i) * 1.0e15 * (1.0 + unit(rng) * 1e-5), 1.0e15);
    row("alternating huge", &mut r);
    let mut r = |i: usize| {
        let exponent = (rng() % 180) as i32 - 90;
        (sign(i) * 2f32.powi(exponent) * (1.0 + unit(rng)), 2f32.powi(-exponent / 2))
    };
    row("exponents apart", &mut r);
    let mut r = |i: usize| (f32::from_bits(1 + rng() % 0x007f_ffff) * sign(i), 1.0 + unit(rng));
    row("subnormal terms", &mut r);
    let mut r = |i: usize| (f32::from_bits(1 + rng() % 0x007f_ffff) * sign(i), f32::from_bits(1 + rng() % 0x007f_ffff));
    row("products below every float", &mut r);
    let mut r = |i: usize| (sign(i) * 1e-23 * (1.0 + unit(rng)), 1e-22 * (1.0 + unit(rng)));
    row("products at the edge of underflow", &mut r);
    let mut r = |_| (1.0 + unit(rng), 1.0 + unit(rng));
    row("all positive", &mut r);
    let mut r = |i: usize| (if i.is_multiple_of(7) { 3.0e3 } else { 1e-3 } * sign(i), 1.0 + unit(rng));
    row("spikes", &mut r);
    let mut r = |i: usize| (if i.is_multiple_of(3) { -0.0 } else { 0.0 }, sign(i));
    row("signed zeros", &mut r);
    families
}

/// `(rows of a concatenated, b)` through a one-column product compiled `numeric`, on `tensors`.
fn product_column(a: &[f32], b: &[f32], rows: usize, numeric: Numeric, prepare: bool, isa: Isa) -> Vec<f32> {
    let k = b.len();
    let budget = Budget::new(1 << 28);
    let domain = Domain::new(16, 16);
    let (shape_a, shape_b) = (Shape::Matrix(rows, k), Shape::Matrix(k, 1));
    let program = Expr::slot(0, shape_a, domain.clone())
        .unwrap()
        .matmul(&Expr::slot(1, shape_b, domain).unwrap())
        .unwrap()
        .compile_with(numeric)
        .unwrap();
    let ta = Tensor::import(&bytes_of(a), shape_a, &budget).unwrap();
    let ta = if prepare { ta.prepare_left(&budget).unwrap() } else { ta };
    let tb = Tensor::import(&bytes_of(b), shape_b, &budget).unwrap();
    let mut out = vec![0u8; rows * 4];
    program.run_with(&[ta.borrow(), tb.borrow()], &mut out, &budget, isa, CHUNK).unwrap();
    floats(&out)
}

/// The numbers page's bound on a sum of products whose terms each pass through `depth` fused or plain
/// operations, with no first-order approximation: relative error on the exact magnitude, plus half a
/// subnormal step for each product that underflows, which later additions round along with the rest.
pub(super) fn dot_bound(depth: usize, k: usize, magnitude: f64) -> f64 {
    let unit = 2f64.powi(-24);
    let growth = depth as f64 * unit / (1.0 - depth as f64 * unit);
    growth * magnitude + (1.0 + growth) * k as f64 * 2f64.powi(-150)
}

/// Against exact arithmetic, for lengths either side of everything `relaxed_dot` divides by: the depth
/// of its fixed tree (one per pass over the lanes, five to combine them, one per tail element) rather
/// than the `k` an ordered sum has, plus what no relative bound covers, products below every float.
#[test]
fn every_path_of_a_dot_product_honours_its_bound_against_exact_arithmetic() {
    let mut state = 0x243f_6a88_u32;
    let mut rng = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for k in [1, 2, 31, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 257, 1000, 4097, 65_536 + 13] {
        for (name, a, b) in dot_families(k, &mut rng) {
            let mut exact = Exact::new();
            let mut magnitude = Exact::new();
            for (x, y) in a.iter().zip(&b) {
                exact.add_product(*x, *y);
                magnitude.add_product(x.abs(), y.abs());
            }
            let magnitude = magnitude.magnitude();
            let most = magnitude + dot_bound(k, k, magnitude);
            assert!(most <= f64::from(f32::MAX), "{name}: partial sums may overflow, which the bound excludes");
            let lanes_depth = k / 32 + 5 + k % 32;
            let check = |result: f32, depth: usize, label: &str| {
                let mut error = Exact::new();
                error.0 = exact.0;
                error.subtract(result);
                let (error, bound) = (error.magnitude(), dot_bound(depth, k, magnitude));
                assert!(error <= bound, "{name} k={k} {label}: {result}, error {error:e} over {bound:e}");
            };
            let isas = [Isa::Baseline, Isa::Avx2, Isa::Fma];
            for isa in isas.into_iter().filter(|isa| isa.available()) {
                let label = format!("{isa:?}");
                check(product_column(&a, &b, 1, Numeric::Strict, false, isa)[0], k, &format!("strict {label}"));
                let relaxed = isa == Isa::Fma && k >= 64;
                let depth = if relaxed { lanes_depth } else { k };
                check(product_column(&a, &b, 1, Numeric::Fast, false, isa)[0], depth, &format!("fast {label}"));
                // A prepared panel is ordered, on two rows so that the panel kernel runs at all.
                let two: Vec<f32> = a.iter().chain(&a).copied().collect();
                for value in product_column(&two, &b, 2, Numeric::Fast, true, isa) {
                    check(value, k, &format!("fast prepared {label}"));
                }
            }
        }
    }
}

/// `sumRows` in both modes against exact arithmetic: the same bound, with no term for underflow, since
/// adding two f32 values loses nothing below the smallest subnormal.
#[test]
fn a_row_sum_honours_its_bound_against_exact_arithmetic() {
    let mut state = 0x9e37_79b9_u32;
    let mut rng = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let budget = Budget::new(1 << 24);
    let domain = Domain::new(1 << 10, 1 << 10);
    for k in [1, 2, 7, 8, 9, 64, 1000, 65_549] {
        // Every family's terms, and the same scaled among the subnormals.
        for (name, a, _) in dot_families(k, &mut rng) {
            for scale in [1.0f32, 2f32.powi(-126)] {
                let row: Vec<f32> = a.iter().map(|v| v * scale).collect();
                let (mut exact, mut magnitude) = (Exact::new(), Exact::new());
                for value in &row {
                    exact.add_product(*value, 1.0);
                    magnitude.add_product(value.abs(), 1.0);
                }
                let shape = Shape::Matrix(1, k);
                let input = Tensor::import(&bytes_of(&row), shape, &budget).unwrap();
                let sum = Expr::slot(0, shape, domain.clone()).unwrap().sum_rows().unwrap();
                for numeric in [Numeric::Strict, Numeric::Fast] {
                    let program = sum.compile_with(numeric).unwrap();
                    let result = floats(&program.run(&[&input], &budget).unwrap().readback().unwrap())[0];
                    let mut error = Exact::new();
                    error.0 = exact.0;
                    error.subtract(result);
                    let unit = k as f64 * 2f64.powi(-24);
                    let bound = unit / (1.0 - unit) * magnitude.magnitude();
                    assert!(error.magnitude() <= bound, "{name} k={k} scale {scale:e} {numeric:?}: {result}");
                }
            }
        }
    }
}

/// Past `f32::MAX` partial sums overflow, and where they do depends on the order, so the bound stops
/// holding. A reordered sum's answer there is its own, fixed by its tree: infinities that meet make NaN
/// where an ordered sum of the same terms stays finite. This records that, as the contract says.
#[test]
fn past_overflow_a_reordered_sum_answers_for_its_own_order() {
    if !Isa::Fma.available() && !cfg!(target_arch = "aarch64") {
        return;
    }
    let big = f32::MAX;
    // Two of each lane's terms fill it; the next lane over holds their negation.
    let a: Vec<f32> = (0..64).map(|i| if i % 2 == 0 { big } else { -big }).collect();
    let b = vec![1.0f32; 64];
    assert!(all_one_nan(&product_column(&a, &b, 1, Numeric::Fast, false, Isa::Fma)), "lanes overflowed apart");
    let ordered = product_column(&a, &b, 1, Numeric::Strict, false, Isa::detect())[0];
    assert_eq!(ordered, 0.0, "in order, each pair cancels before the next");
    // Nothing is lost when no sum overflows: all of this is exact.
    let halves: Vec<f32> = a.iter().map(|v| v / 64.0).collect();
    assert_eq!(product_column(&halves, &b, 1, Numeric::Fast, false, Isa::Fma)[0], 0.0);
}

/// NaN and infinity reach the answer on every path, and zeros keep the ordered sum's sign.
#[test]
fn special_values_mean_the_same_on_every_path_of_a_dot_product() {
    let isas = [Isa::Baseline, Isa::Avx2, Isa::Fma];
    for k in [8, 64, 65, 97, 300] {
        for isa in isas.into_iter().filter(|isa| isa.available()) {
            for numeric in [Numeric::Strict, Numeric::Fast] {
                for prepare in [false, true] {
                    let run = |a: &[f32], b: &[f32]| {
                        let two: Vec<f32> = a.iter().chain(a).copied().collect();
                        product_column(&two, b, 2, numeric, prepare, isa)[0]
                    };
                    let (ones, zeros) = (vec![1.0f32; k], vec![0.0f32; k]);
                    for at in [0, 1, k / 2, k - 1] {
                        let mut a = ones.clone();
                        a[at] = f32::NAN;
                        assert!(all_one_nan(&[run(&a, &ones)]), "NaN {k} {isa:?} {numeric:?} {prepare}");
                        a[at] = f32::INFINITY;
                        assert_eq!(run(&a, &ones), f32::INFINITY, "inf {k} {isa:?} {numeric:?} {prepare}");
                        assert!(all_one_nan(&[run(&a, &zeros)]), "inf*0 {k} {isa:?} {numeric:?} {prepare}");
                        let mut opposed = a.clone();
                        opposed[(at + 1) % k] = f32::NEG_INFINITY;
                        assert!(all_one_nan(&[run(&opposed, &ones)]), "inf-inf {k} {isa:?} {numeric:?} {prepare}");
                    }
                    // Every sum starts from +0, and +0 + -0 is +0.
                    let negative = vec![-0.0f32; k];
                    assert_eq!(run(&negative, &ones).to_bits(), 0, "zeros {k} {isa:?} {numeric:?} {prepare}");
                }
            }
        }
    }
}

/// A polynomial beginning from `s * c + y`, for every mix of elements and single values, against the same
/// steps done one at a time. When the result also reads that beginning, it must still be right.
#[test]
fn polynomials_led_by_a_product_and_a_sum_match_their_steps() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 24);
    let (rows, cols) = (3, 431);
    let count = rows * cols;
    let values = |seed: usize| -> Vec<f32> { (0..count).map(|i| ((i * seed) % 97) as f32 * 0.021 - 1.0).collect() };
    let data: Vec<Vec<f32>> = [1, 5, 7, 11].map(values).to_vec();
    let coefficient = |step: usize| (step as f32 * 0.7).sin();
    // One bit each for `s`, `c`, `y` and `x`: elements, or one value for all of them.
    for mix in 0..16usize {
        let single = |which: usize| mix >> which & 1 == 1;
        let at = |which: usize, i: usize| if single(which) { data[which][3] } else { data[which][i] };
        let tensors: Vec<Tensor> = (0..4)
            .map(|which| {
                if single(which) {
                    laid_out(&[data[which][3]], 1, 1, 1, false)
                } else {
                    laid_out(&data[which], rows, cols, 1, false)
                }
            })
            .collect();
        let slots: Vec<Expr> = (0..4)
            .map(|which| {
                let shape = if single(which) { Shape::Matrix(1, 1) } else { Shape::Matrix(rows, cols) };
                Expr::slot(which, shape, domain.clone()).unwrap()
            })
            .collect();
        for degree in 3..=8 {
            for variant in ["plain", "swapped", "shared", "rectified", "later"] {
                let (swapped, shared) = (variant == "swapped", variant == "shared");
                let product = if swapped { slots[1].mul(&slots[0]) } else { slots[0].mul(&slots[1]) }.unwrap();
                let led = if swapped { slots[2].add(&product) } else { product.add(&slots[2]) }.unwrap();
                // What the polynomial starts from: that, something more done to it, or another value.
                let mut graph = match variant {
                    "rectified" => led.relu().unwrap(),
                    "later" => slots[0].clone(),
                    _ => led.clone(),
                };
                for step in 0..degree {
                    let c = Expr::constant(coefficient(step), domain.clone()).unwrap();
                    graph = graph.mul(&slots[3]).unwrap().add(&c).unwrap();
                }
                if shared || variant == "later" {
                    // In this order the beginning is computed first, right before the polynomial.
                    graph = led.mul(&graph).unwrap();
                }
                for numeric in [Numeric::Strict, Numeric::Fast] {
                    let program = graph.compile_with(numeric).unwrap();
                    let size = program.output_shape().elements().unwrap();
                    for isa in [Isa::Baseline, Isa::Avx2, Isa::Fma].into_iter().filter(|isa| isa.available()) {
                        let fused = numeric == Numeric::Fast && isa == Isa::Fma;
                        let step = |v: f32, x: f32, c: f32| if fused { v.mul_add(x, c) } else { v * x + c };
                        let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
                        let mut out = vec![0x5au8; size * 4];
                        program.run_with(&views, &mut out, &budget, isa, CHUNK).unwrap();
                        for (i, got) in floats(&out).iter().enumerate() {
                            let led = step(at(0, i), at(1, i), at(2, i));
                            let begin = match variant {
                                "rectified" if led <= 0.0 => 0.0,
                                "later" => at(0, i),
                                _ => led,
                            };
                            let mut want = (0..degree).fold(begin, |v, n| step(v, at(3, i), coefficient(n)));
                            if shared || variant == "later" {
                                want *= led;
                            }
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "mix {mix:04b} degree {degree} {variant} {numeric:?} {isa:?} {i}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Horner's rule at every length, whatever `x` is bound to, against the same steps done one at a time.
/// A partial sum that something else reads ends the run, and its value must still be right.
#[test]
fn polynomials_match_their_steps_at_every_length_and_for_every_kind_of_operand() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 24);
    let (rows, cols) = (3, 431);
    let count = rows * cols;
    let shape = Shape::Matrix(rows, cols);
    let x: Vec<f32> = (0..count).map(|i| (i % 97) as f32 * 0.021 - 1.0).collect();
    let y: Vec<f32> = (0..count).map(|i| (i % 53) as f32 * 0.037 - 1.0).collect();
    let ty = laid_out(&y, rows, cols, 1, false);
    let scalar = laid_out(&[0.75], 1, 1, 1, false);
    let coefficient = |step: usize| (step as f32 * 0.7).sin();
    for (kind, tx, x_shape) in [
        ("direct", laid_out(&x, rows, cols, 1, false), shape),
        ("walked", laid_out(&x, rows, cols, 2, true), shape),
        ("splat", scalar, Shape::Matrix(1, 1)),
    ] {
        let x_at = |i: usize| if kind == "splat" { 0.75 } else { x[i] };
        for degree in 1..=19 {
            // Where the partial sum is also read by the result, and whether `x` is a computed value.
            for shared in [None, Some(1), Some(4), Some(degree)] {
                for computed in [false, true] {
                    let slot = Expr::slot(0, x_shape, domain.clone()).unwrap();
                    let start = Expr::slot(1, shape, domain.clone()).unwrap();
                    let base = if computed { slot.add(&start).unwrap().relu().unwrap() } else { slot };
                    let mut graph = start.clone();
                    let mut kept = None;
                    for step in 0..degree {
                        let c = Expr::constant(coefficient(step), domain.clone()).unwrap();
                        // Both orders of each operation, since they commute.
                        graph = if step % 2 == 0 { graph.mul(&base).unwrap() } else { base.mul(&graph).unwrap() };
                        // At the end it's the last product that is read again, not the last sum.
                        if shared == Some(step + 1) && step + 1 == degree {
                            kept = Some(graph.clone());
                        }
                        graph = if step % 3 == 0 { graph.add(&c).unwrap() } else { c.add(&graph).unwrap() };
                        if shared == Some(step + 1) && step + 1 < degree {
                            kept = Some(graph.clone());
                        }
                    }
                    if let Some(kept) = &kept {
                        graph = graph.mul(kept).unwrap();
                    }
                    for numeric in [Numeric::Strict, Numeric::Fast] {
                        let program = graph.compile_with(numeric).unwrap();
                        for isa in [Isa::Baseline, Isa::Avx2, Isa::Fma].into_iter().filter(|isa| isa.available()) {
                            let fused = numeric == Numeric::Fast && isa == Isa::Fma;
                            let want: Vec<f32> = (0..count)
                                .map(|i| {
                                    let sum = x_at(i) + y[i];
                                    let base = if !computed {
                                        x_at(i)
                                    } else if sum > 0.0 {
                                        sum
                                    } else {
                                        0.0
                                    };
                                    let (mut value, mut kept) = (y[i], None);
                                    for step in 0..degree {
                                        let c = coefficient(step);
                                        let again = shared == Some(step + 1);
                                        let product = value * base;
                                        // A product with another reader is rounded before its add.
                                        let alone = !(again && step + 1 == degree);
                                        value = if fused && alone { value.mul_add(base, c) } else { product + c };
                                        if again {
                                            kept = Some(if alone { value } else { product });
                                        }
                                    }
                                    kept.map_or(value, |kept| value * kept)
                                })
                                .collect();
                            let mut out = vec![0x5au8; count * 4];
                            program.run_with(&[tx.borrow(), ty.borrow()], &mut out, &budget, isa, CHUNK).unwrap();
                            for (i, (got, want)) in floats(&out).iter().zip(&want).enumerate() {
                                assert_eq!(
                                    got.to_bits(),
                                    want.to_bits(),
                                    "{kind} degree {degree} shared {shared:?} computed {computed} {numeric:?} {isa:?} {i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Every three steps a loop can hold, from a slice and from one value, against the same steps done one
/// element at a time.
#[test]
fn every_three_steps_in_one_loop_match_the_steps_one_at_a_time() {
    #[derive(Clone, Copy, PartialEq)]
    enum Does {
        Add,
        Mul,
        Relu,
    }
    let budget = Budget::new(1 << 24);
    let count = 43;
    let shape = Shape::Matrix(1, count);
    let values = |seed: f32| -> Vec<f32> { (0..count).map(|i| (i as f32 * seed).sin()).collect() };
    let (x, y, z) = (values(0.7), values(1.3), values(2.1));
    let one = [0.45f32];
    let tensors = [&x, &y, &z].map(|values| laid_out(values, 1, count, 1, false));
    let single = laid_out(&one, 1, 1, 1, false);
    let constant = [0.3f32, -0.7];
    // Each form is one or two operations, each reading a slice (`true`) or a constant.
    let forms: [&[(Does, bool)]; 9] = [
        &[(Does::Add, true)],
        &[(Does::Add, false)],
        &[(Does::Mul, true)],
        &[(Does::Mul, false)],
        &[(Does::Relu, false)],
        &[(Does::Mul, true), (Does::Add, true)],
        &[(Does::Mul, true), (Does::Add, false)],
        &[(Does::Mul, false), (Does::Add, true)],
        &[(Does::Mul, false), (Does::Add, false)],
    ];
    for chosen in 0..9usize.pow(3) {
        let steps: Vec<(Does, bool)> =
            [chosen / 81, chosen / 9 % 9, chosen % 9].iter().flat_map(|form| forms[*form].iter().copied()).collect();
        for from_value in [false, true] {
            let domain = Domain::new(64, 64);
            let slot = |id, shape| Expr::slot(id, shape, domain.clone()).unwrap();
            let start = if from_value { slot(0, Shape::Matrix(1, 1)) } else { slot(0, shape) };
            let operands = [slot(1, shape), slot(2, shape)];
            let mut graph = start;
            for (index, (does, slice)) in steps.iter().enumerate() {
                let operand = if *slice {
                    operands[index % 2].clone()
                } else {
                    Expr::constant(constant[index % 2], domain.clone()).unwrap()
                };
                graph = match does {
                    Does::Add => graph.add(&operand).unwrap(),
                    Does::Mul => graph.mul(&operand).unwrap(),
                    Does::Relu => graph.relu().unwrap(),
                };
            }
            // Reads both slots, so that every chain has the same inputs and shape.
            graph = graph.relu().unwrap().add(&operands[0]).unwrap().relu().unwrap().add(&operands[1]).unwrap();
            let inputs = [if from_value { &single } else { &tensors[0] }, &tensors[1], &tensors[2]];
            let views: Vec<View<'_>> = inputs.iter().map(|tensor| tensor.borrow()).collect();
            for numeric in [Numeric::Strict, Numeric::Fast] {
                let program = graph.compile_with(numeric).unwrap();
                for isa in [Isa::Baseline, Isa::Avx2, Isa::Fma].into_iter().filter(|isa| isa.available()) {
                    let fused = numeric == Numeric::Fast && isa == Isa::Fma;
                    let mut out = vec![0x5au8; count * 4];
                    program.run_with(&views, &mut out, &budget, isa, CHUNK).unwrap();
                    for (i, got) in floats(&out).iter().enumerate() {
                        let relu = |value: f32| if value > 0.0 { value } else { 0.0 };
                        let operand = |index: usize, slice: bool| match (slice, index % 2) {
                            (true, 0) => y[i],
                            (true, _) => z[i],
                            (false, which) => constant[which],
                        };
                        let mut value = if from_value { one[0] } else { x[i] };
                        let mut index = 0;
                        while let Some((does, slice)) = steps.get(index) {
                            let first = operand(index, *slice);
                            match (does, steps.get(index + 1)) {
                                (Does::Mul, Some((Does::Add, slice))) if fused => {
                                    value = value.mul_add(first, operand(index + 1, *slice));
                                    index += 1;
                                }
                                (Does::Mul, _) => value *= first,
                                (Does::Add, _) => value += first,
                                (Does::Relu, _) => value = relu(value),
                            }
                            index += 1;
                        }
                        let want = relu(relu(value) + y[i]) + z[i];
                        assert_eq!(got.to_bits(), want.to_bits(), "{chosen} {from_value} {numeric:?} {isa:?} {i}");
                    }
                }
            }
        }
    }
}

/// A sum of two products, for every mix of elements and single values and everything that may follow it,
/// against the same steps done one at a time. Values something else reads too must stay right.
#[test]
fn sums_of_two_products_match_their_steps() {
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 24);
    let (rows, cols) = (3, 431);
    let count = rows * cols;
    let values = |seed: usize| -> Vec<f32> { (0..count).map(|i| ((i * seed) % 97) as f32 * 0.021 - 1.0).collect() };
    let data: Vec<Vec<f32>> = [1, 5, 7, 11, 13, 17].map(values).to_vec();
    // One bit each for the four factors and what the steps after them read: elements, or a single value.
    for mix in 0..64usize {
        let single = |which: usize| mix >> which & 1 == 1;
        let at = |which: usize, i: usize| if single(which) { data[which][3] } else { data[which][i] };
        let tensors: Vec<Tensor> = (0..6)
            .map(|which| {
                if single(which) {
                    laid_out(&[data[which][3]], 1, 1, 1, false)
                } else {
                    laid_out(&data[which], rows, cols, 1, false)
                }
            })
            .collect();
        let slots: Vec<Expr> = (0..6)
            .map(|which| {
                let shape = if single(which) { Shape::Matrix(1, 1) } else { Shape::Matrix(rows, cols) };
                Expr::slot(which, shape, domain.clone()).unwrap()
            })
            .collect();
        let constant = |value: f32| Expr::constant(value, domain.clone()).unwrap();
        for after in ["", "+", "*", "*+", "c+", "c*", "c*+", "polynomial"] {
            // Each program names only the inputs it reads.
            let used = match after {
                "*+" => 6,
                "+" | "*" | "polynomial" => 5,
                _ => 4,
            };
            for shared in ["", "first", "second", "sum", "third"] {
                for variant in 0..4 {
                    let (swapped, rectified) = (variant & 1 == 1, variant & 2 == 2);
                    let one = slots[0].mul(&slots[1]).unwrap();
                    let two = if swapped { slots[3].mul(&slots[2]) } else { slots[2].mul(&slots[3]) }.unwrap();
                    let sum = one.add(&two).unwrap();
                    let third = match after {
                        "+" => slots[4].add(&sum),
                        "*" => sum.mul(&slots[4]),
                        "*+" => slots[5].add(&slots[4].mul(&sum).unwrap()),
                        "c+" => sum.add(&constant(0.25)),
                        "c*" => constant(0.75).mul(&sum),
                        "c*+" => sum.mul(&constant(0.75)).unwrap().add(&constant(0.25)),
                        "polynomial" => (0..3).try_fold(sum.clone(), |v, _| v.mul(&slots[4])?.add(&constant(0.25))),
                        _ => Ok(sum.clone()),
                    }
                    .unwrap();
                    let mut graph = if rectified { third.relu().unwrap() } else { third.clone() };
                    graph = match shared {
                        "first" => graph.mul(&one).unwrap(),
                        "second" => graph.mul(&two).unwrap(),
                        "sum" => graph.mul(&sum).unwrap(),
                        "third" => graph.mul(&third).unwrap(),
                        _ => graph,
                    };
                    for numeric in [Numeric::Strict, Numeric::Fast] {
                        let program = graph.compile_with(numeric).unwrap();
                        let size = program.output_shape().elements().unwrap();
                        for isa in [Isa::Baseline, Isa::Avx2, Isa::Fma].into_iter().filter(|isa| isa.available()) {
                            let fused = numeric == Numeric::Fast && isa == Isa::Fma;
                            let step = |v: f32, x: f32, c: f32| if fused { v.mul_add(x, c) } else { v * x + c };
                            let views: Vec<View<'_>> = tensors[..used].iter().map(Tensor::borrow).collect();
                            let mut out = vec![0x5au8; size * 4];
                            program.run_with(&views, &mut out, &budget, isa, CHUNK).unwrap();
                            for (i, got) in floats(&out).iter().enumerate() {
                                let (one, two) = (at(0, i) * at(1, i), at(2, i) * at(3, i));
                                // A product read twice is never fused away.
                                let sum = if shared == "second" { one + two } else { step(at(2, i), at(3, i), one) };
                                let third = match after {
                                    "+" => sum + at(4, i),
                                    "*" => sum * at(4, i),
                                    "*+" => step(sum, at(4, i), at(5, i)),
                                    "c+" => sum + 0.25,
                                    "c*" => sum * 0.75,
                                    "c*+" => step(sum, 0.75, 0.25),
                                    "polynomial" => (0..3).fold(sum, |v, _| step(v, at(4, i), 0.25)),
                                    _ => sum,
                                };
                                let mut want = if rectified && third <= 0.0 { 0.0 } else { third };
                                want *= match shared {
                                    "first" => one,
                                    "second" => two,
                                    "sum" => sum,
                                    "third" => third,
                                    _ => 1.0,
                                };
                                assert_eq!(
                                    got.to_bits(),
                                    want.to_bits(),
                                    "{mix:06b} {after} {shared} {variant} {numeric:?} {isa:?} at {i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
