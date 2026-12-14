//! Native benchmarks: the attribution ladder, the chunk sweep and the workload matrix.
//!
//! Every row is `SAMPLES` timed samples, each long enough to swamp the clock, reported as
//! median, minimum and p90. Each row states its contract: where output goes and what allocates.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
#[cfg(l3i_compare)]
mod cubecl;
// Counts cycles with the CPU's counter, which only Linux gives this binary.
#[cfg(target_os = "linux")]
mod elementwise;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod floor;
#[path = "../../tests/compute/host.rs"]
mod host;
#[cfg(any(l3i_compare, l3i_matrix))]
mod matrix;

use crate::counting_alloc::{ALLOCATED as BYTES, ALLOCATIONS};
use l3i::compute::forward::Model;
use l3i::compute::reduction::exp_nonpositive;
use l3i::compute::reference::softmax_platform_exp;
use l3i::compute::{Budget, CHUNK, Domain, Expr, Isa, Limits, Numeric, Program, Shape, Storage, Tensor, View};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const SAMPLES: usize = 31;
const SAMPLE_TIME: Duration = Duration::from_millis(3);

/// Times `body`, returning per-call microseconds as (median, min, p90).
fn sample(mut body: impl FnMut()) -> (f64, f64, f64) {
    let mut iterations = 1usize;
    loop {
        let start = Instant::now();
        for _ in 0..iterations {
            body();
        }
        let elapsed = start.elapsed();
        if elapsed >= SAMPLE_TIME || iterations >= 1 << 24 {
            break;
        }
        let scale = (SAMPLE_TIME.as_secs_f64() / elapsed.as_secs_f64().max(1e-9)).clamp(1.5, 16.0);
        iterations = ((iterations as f64 * scale) as usize).max(iterations + 1);
    }
    let mut times: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..iterations {
                body();
            }
            start.elapsed().as_secs_f64() * 1e6 / iterations as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    (times[SAMPLES / 2], times[0], times[SAMPLES * 9 / 10])
}

fn row(label: &str, n: usize, body: impl FnMut()) -> f64 {
    let (median, min, p90) = sample(body);
    let per_element = if n == 0 { 0.0 } else { median * 1000.0 / n as f64 };
    println!(
        "{label:<46} n={n:<8} median_us={median:<12.3} min_us={min:<12.3} p90_us={p90:<12.3} ns_per_element={per_element:.3}"
    );
    median
}

fn floats(bytes: &[u8]) -> &[[u8; 4]] {
    bytes.as_chunks::<4>().0
}
fn fixture(n: usize) -> (Vec<u8>, Vec<u8>) {
    let a: Vec<u8> = (0..n).flat_map(|i| ((i % 101) as f32 - 50.0).to_le_bytes()).collect();
    let b: Vec<u8> = (0..n).flat_map(|i| ((i % 13) as f32 - 6.0).to_le_bytes()).collect();
    (a, b)
}
fn domain() -> Arc<Domain> {
    Domain::new(1 << 16, 1 << 12)
}
/// `relu(x + y + 2)`, over any shapes.
fn workload(x: Shape, y: Shape, domain: &Arc<Domain>) -> Program {
    let (x, y) = (Expr::slot(0, x, domain.clone()).unwrap(), Expr::slot(1, y, domain.clone()).unwrap());
    x.add(&y).unwrap().add(&Expr::constant(2.0, domain.clone()).unwrap()).unwrap().relu().unwrap().compile().unwrap()
}
#[inline(always)]
fn relu(v: f32) -> f32 {
    if v <= 0.0 { 0.0 } else { v }
}

// ---------------------------------------------------------------------------------------------
// Handwritten loops: what the compiler achieves with no graph at all. The fused AVX2 loops are the
// ceiling any generated machine code could reach, so they bound what a JIT could buy.
// ---------------------------------------------------------------------------------------------
#[inline(always)]
fn fused_f32_body(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        *out = relu(*a + *b + 2.0);
    }
}
#[inline(never)]
fn fused_f32_baseline(a: &[f32], b: &[f32], out: &mut [f32]) {
    fused_f32_body(a, b, out);
}
#[inline(always)]
fn fused_bytes_body(a: &[[u8; 4]], b: &[[u8; 4]], out: &mut [[u8; 4]]) {
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        *out = relu(f32::from_le_bytes(*a) + f32::from_le_bytes(*b) + 2.0).to_le_bytes();
    }
}
#[inline(never)]
fn fused_bytes_baseline(a: &[[u8; 4]], b: &[[u8; 4]], out: &mut [[u8; 4]]) {
    fused_bytes_body(a, b, out);
}
/// A 16-operation chain, the longest handwritten fused comparison.
#[inline(always)]
fn fused_chain_body(a: &[[u8; 4]], b: &[[u8; 4]], out: &mut [[u8; 4]]) {
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        let (x, y) = (f32::from_le_bytes(*a), f32::from_le_bytes(*b));
        let mut v = x + y;
        v = relu(v * 0.5 + x);
        v = relu(v * 0.5 + y);
        v = relu(v * 0.5 + x);
        v = relu(v * 0.5 + y);
        v = relu(v * 0.5 + x);
        *out = v.to_le_bytes();
    }
}
#[inline(never)]
fn fused_chain_baseline(a: &[[u8; 4]], b: &[[u8; 4]], out: &mut [[u8; 4]]) {
    fused_chain_body(a, b, out);
}
/// Three monomorphic passes over the whole array: `dream.data`'s composition with no per-element
/// kind dispatch, answering what fusion itself buys.
#[inline(always)]
fn three_pass_body(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((a, b), out) in a.iter().zip(b).zip(&mut *out) {
        *out = *a + *b;
    }
    for out in &mut *out {
        *out += 2.0;
    }
    for out in &mut *out {
        *out = relu(*out);
    }
}
#[inline(never)]
fn three_pass_baseline(a: &[f32], b: &[f32], out: &mut [f32]) {
    three_pass_body(a, b, out);
}
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{fused_bytes_body, fused_chain_body, fused_f32_body, three_pass_body};
    #[target_feature(enable = "avx2")]
    pub fn fused_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        fused_f32_body(a, b, out);
    }
    #[target_feature(enable = "avx2")]
    pub fn fused_bytes(a: &[[u8; 4]], b: &[[u8; 4]], out: &mut [[u8; 4]]) {
        fused_bytes_body(a, b, out);
    }
    #[target_feature(enable = "avx2")]
    pub fn fused_chain(a: &[[u8; 4]], b: &[[u8; 4]], out: &mut [[u8; 4]]) {
        fused_chain_body(a, b, out);
    }
    #[target_feature(enable = "avx2")]
    pub fn three_pass(a: &[f32], b: &[f32], out: &mut [f32]) {
        three_pass_body(a, b, out);
    }
}

#[derive(Debug)]
struct Bytes(Vec<u8>);
impl Storage for Bytes {
    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// Fused per-element dispatch over direct slices: the cost of dispatch alone, without `at`.
#[derive(Clone, Copy)]
enum Mini {
    Slot(usize),
    Constant(f32),
    Add(usize, usize),
    Relu(usize),
}
#[inline(never)]
fn dispatch_only(code: &[Mini], inputs: [&[f32]; 2], out: &mut [f32]) {
    let mut registers = [0.0f32; 8];
    for (i, out) in out.iter_mut().enumerate() {
        for (r, op) in code.iter().enumerate() {
            registers[r] = match *op {
                Mini::Slot(s) => inputs[s][i],
                Mini::Constant(v) => v,
                Mini::Add(a, b) => registers[a] + registers[b],
                Mini::Relu(a) => relu(registers[a]),
            };
        }
        *out = registers[code.len() - 1];
    }
}

fn attribution() {
    println!("\n# Attribution ladder: relu(a+b+2), n=65536, preallocated output unless stated");
    let n = 65536;
    let (a, b) = fixture(n);
    let (fa, fb): (Vec<f32>, Vec<f32>) = (
        floats(&a).iter().map(|e| f32::from_le_bytes(*e)).collect(),
        floats(&b).iter().map(|e| f32::from_le_bytes(*e)).collect(),
    );
    let mut out = vec![0.0f32; n];
    let mut out_bytes = vec![0u8; n * 4];
    let domain = domain();
    let budget = Budget::new(1 << 30);
    let shape = Shape::Matrix(1, n);
    let program = workload(shape, shape, &domain);
    let views = [View::contiguous(&a, shape).unwrap(), View::contiguous(&b, shape).unwrap()];

    row("rust_fused_f32_baseline", n, || fused_f32_baseline(black_box(&fa), black_box(&fb), black_box(&mut out)));
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: this benchmark requires an AVX2 host; Isa::detect is asserted first.
        assert_eq!(Isa::detect(), Isa::Avx2);
        row("rust_fused_f32_avx2", n, || unsafe {
            avx2::fused_f32(black_box(&fa), black_box(&fb), black_box(&mut out));
        });
        row("rust_fused_bytes_avx2", n, || unsafe {
            avx2::fused_bytes(
                black_box(floats(&a)),
                black_box(floats(&b)),
                black_box(out_bytes.as_chunks_mut::<4>().0),
            );
        });
        row("rust_three_pass_monomorphic_avx2", n, || unsafe {
            avx2::three_pass(black_box(&fa), black_box(&fb), black_box(&mut out));
        });
    }
    row("rust_fused_bytes_baseline", n, || {
        fused_bytes_baseline(black_box(floats(&a)), black_box(floats(&b)), black_box(out_bytes.as_chunks_mut::<4>().0));
    });
    row("rust_three_pass_monomorphic_baseline", n, || {
        three_pass_baseline(black_box(&fa), black_box(&fb), black_box(&mut out));
    });
    let code = [Mini::Slot(0), Mini::Slot(1), Mini::Add(0, 1), Mini::Constant(2.0), Mini::Add(2, 3), Mini::Relu(4)];
    row("dispatch_per_element_direct_slices", n, || {
        dispatch_only(black_box(&code), [black_box(&fa), black_box(&fb)], black_box(&mut out));
    });
    let (va, vb) = (views[0], views[1]);
    row("fused_checked_view_indexing_no_dispatch", n, || {
        let (va, vb) = (black_box(va), black_box(vb));
        for (i, slot) in out_bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *slot = relu(va.at(0, i) + vb.at(0, i) + 2.0).to_le_bytes();
        }
    });
    row("reference_interpreter_preallocated", n, || {
        program.reference_into(black_box(&views), black_box(&mut out_bytes));
    });
    row("reference_interpreter_with_result_alloc", n, || {
        black_box(program.run_reference(black_box(&views), &budget).unwrap());
    });
    for isa in [Isa::Baseline, Isa::detect()] {
        row(&format!("chunked_{isa:?}_preallocated"), n, || {
            program.run_with(black_box(&views), black_box(&mut out_bytes), &budget, isa, CHUNK).unwrap();
        });
    }
    let (ta, tb) = (Tensor::import(&a, shape, &budget).unwrap(), Tensor::import(&b, shape, &budget).unwrap());
    row("chunked_detected_with_result_alloc", n, || {
        black_box(program.run(black_box(&[&ta, &tb]), &budget).unwrap());
    });
    row("zero_filled_result_allocation_alone", n, || {
        black_box(Tensor::import(&a, shape, &budget).unwrap());
    });

    println!("\n# Chunk sweep: relu(a+b+2) and a 16-operation chain, preallocated");
    let chain = chain_program(shape, &domain);
    for chunk in [16, 64, 256, 512, 1024, 2048, 4096, 16384] {
        row(&format!("chunk_{chunk}_workload"), n, || {
            program.run_with(black_box(&views), black_box(&mut out_bytes), &budget, Isa::detect(), chunk).unwrap();
        });
        row(&format!("chunk_{chunk}_chain16"), n, || {
            chain.run_with(black_box(&views), black_box(&mut out_bytes), &budget, Isa::detect(), chunk).unwrap();
        });
    }
    #[cfg(target_arch = "x86_64")]
    row("rust_fused_chain16_avx2", n, || unsafe {
        avx2::fused_chain(black_box(floats(&a)), black_box(floats(&b)), black_box(out_bytes.as_chunks_mut::<4>().0));
    });
    row("rust_fused_chain16_baseline", n, || {
        fused_chain_baseline(black_box(floats(&a)), black_box(floats(&b)), black_box(out_bytes.as_chunks_mut::<4>().0));
    });
    // Check the handwritten chain and the program agree, so the comparison is of one computation.
    let mut check = vec![0u8; n * 4];
    chain.run_into(&views, &mut check, &budget).unwrap();
    fused_chain_baseline(floats(&a), floats(&b), out_bytes.as_chunks_mut::<4>().0);
    assert_eq!(check, out_bytes);
}

/// `relu(v*0.5 + x)` five times over `x+y`: sixteen kernels, hand-equal to `fused_chain_body`.
fn chain_program(shape: Shape, domain: &Arc<Domain>) -> Program {
    let x = Expr::slot(0, shape, domain.clone()).unwrap();
    let y = Expr::slot(1, shape, domain.clone()).unwrap();
    let half = Expr::constant(0.5, domain.clone()).unwrap();
    let mut v = x.add(&y).unwrap();
    for operand in [&x, &y, &x, &y, &x] {
        v = v.mul(&half).unwrap().add(operand).unwrap().relu().unwrap();
    }
    v.compile().unwrap()
}

fn matrix() {
    println!("\n# Workload matrix: each executor against an independently computed result");
    let domain = domain();
    let budget = Budget::new(1 << 30);
    for n in [0usize, 1, 16, 1024, 65536, 1 << 20] {
        let (a, b) = fixture(n);
        let shape = Shape::Matrix(1, n);
        let program = workload(shape, shape, &domain);
        let views = [View::contiguous(&a, shape).unwrap(), View::contiguous(&b, shape).unwrap()];
        let mut out = vec![0u8; n * 4];
        row("contiguous_chunked_preallocated", n, || {
            program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
        });
        for (i, value) in floats(&out).iter().enumerate() {
            let expected = (((i % 101) as i32 - 50) + ((i % 13) as i32 - 6) + 2).max(0);
            assert_eq!(f32::from_le_bytes(*value), expected as f32);
        }
        let mut reference = vec![0u8; n * 4];
        row("contiguous_reference_preallocated", n, || {
            program.reference_into(black_box(&views), black_box(&mut reference));
        });
        assert_eq!(out, reference);
        #[cfg(target_arch = "x86_64")]
        row("contiguous_rust_fused_avx2", n, || unsafe {
            avx2::fused_bytes(
                black_box(floats(&a)),
                black_box(floats(&b)),
                black_box(reference.as_chunks_mut::<4>().0),
            );
        });
        assert_eq!(out, reference);

        let before = (ALLOCATIONS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed));
        let runs = 100;
        for _ in 0..runs {
            program.run_into(&views, &mut out, &budget).unwrap();
        }
        let after = (ALLOCATIONS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed));
        println!(
            "contiguous_chunked_preallocated_heap n={n} allocations_per_run={:.1} bytes_per_run={:.0}",
            (after.0 - before.0) as f64 / f64::from(runs),
            (after.1 - before.1) as f64 / f64::from(runs)
        );
        let (ta, tb) = (Tensor::import(&a, shape, &budget).unwrap(), Tensor::import(&b, shape, &budget).unwrap());
        let before = (ALLOCATIONS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed));
        for _ in 0..runs {
            black_box(program.run(&[&ta, &tb], &budget).unwrap());
        }
        let after = (ALLOCATIONS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed));
        println!(
            "contiguous_chunked_fresh_result_heap n={n} allocations_per_run={:.1} bytes_per_run={:.0}",
            (after.0 - before.0) as f64 / f64::from(runs),
            (after.1 - before.1) as f64 / f64::from(runs)
        );
        row("contiguous_chunked_fresh_result", n, || {
            black_box(program.run(black_box(&[&ta, &tb]), &budget).unwrap());
        });
        let result = program.run(&[&ta, &tb], &budget).unwrap();
        row("readback_new_vec", n, || {
            black_box(black_box(&result).readback().unwrap());
        });
    }

    println!("\n# Strided and broadcast inputs (preallocated)");
    for n in [1024usize, 65536] {
        // Every second element of a 2n allocation, against a contiguous input.
        let (a, b) = fixture(n);
        let mut padded = vec![0u8; n * 8];
        for (i, e) in floats(&a).iter().enumerate() {
            padded[i * 8..i * 8 + 4].copy_from_slice(e);
        }
        let shape = Shape::Matrix(1, n);
        let strided = Tensor::from_storage(Arc::new(Bytes(padded)), shape, 0, [n * 8, 8]).unwrap();
        let b_t = Tensor::import(&b, shape, &budget).unwrap();
        let program = workload(shape, shape, &domain);
        let views = [strided.borrow(), b_t.borrow()];
        let mut out = vec![0u8; n * 4];
        row("strided_chunked", n, || {
            program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
        });
        let mut reference = vec![0u8; n * 4];
        row("strided_reference", n, || {
            program.reference_into(black_box(&views), black_box(&mut reference));
        });
        assert_eq!(out, reference);

        // A transposed square, walked across its columns (the cache's worst case).
        let side = (n as f64).sqrt() as usize;
        let square = Shape::Matrix(side, side);
        let (s, t) = fixture(side * side);
        let transposed = Tensor::import(&s, square, &budget).unwrap().view(square, 0, [4, side * 4]).unwrap();
        let t_t = Tensor::import(&t, square, &budget).unwrap();
        let program = workload(square, square, &domain);
        let views = [transposed.borrow(), t_t.borrow()];
        let mut out = vec![0u8; side * side * 4];
        row("transposed_chunked", side * side, || {
            program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
        });
        let mut reference = vec![0u8; side * side * 4];
        row("transposed_reference", side * side, || {
            program.reference_into(black_box(&views), black_box(&mut reference));
        });
        assert_eq!(out, reference);

        // [rows,cols] + [rows,1]: a column broadcast splatted per row, including short rows.
        for cols in [2usize, 256] {
            let rows = n / cols;
            let (s, t) = fixture(rows * cols);
            let (full, column) = (Shape::Matrix(rows, cols), Shape::Matrix(rows, 1));
            let program = workload(full, column, &domain);
            let views = [View::contiguous(&s, full).unwrap(), View::contiguous(&t[..rows * 4], column).unwrap()];
            let mut out = vec![0u8; rows * cols * 4];
            row(&format!("broadcast_column_cols{cols}_chunked"), rows * cols, || {
                program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
            });
            let mut reference = vec![0u8; rows * cols * 4];
            row(&format!("broadcast_column_cols{cols}_reference"), rows * cols, || {
                program.reference_into(black_box(&views), black_box(&mut reference));
            });
            assert_eq!(out, reference);
        }
    }

    println!("\n# Compilation: cold and warm, no machine code generated");
    let n = 65536;
    let shape = Shape::Matrix(1, n);
    row("expression_construction", 0, || {
        let x = Expr::slot(0, shape, domain.clone()).unwrap();
        let y = Expr::slot(1, shape, domain.clone()).unwrap();
        let two = Expr::constant(2.0, domain.clone()).unwrap();
        black_box(x.add(&y).unwrap().add(&two).unwrap().relu().unwrap());
    });
    let x = Expr::slot(0, shape, domain.clone()).unwrap();
    let y = Expr::slot(1, shape, domain.clone()).unwrap();
    let two = Expr::constant(2.0, domain.clone()).unwrap();
    let graph = x.add(&y).unwrap().add(&two).unwrap().relu().unwrap();
    row("validation_and_planning_compile", 0, || {
        black_box(graph.compile().unwrap());
    });
    let start = Instant::now();
    let cold = graph.compile().unwrap();
    println!("first_compile_after_warmup_us={:.3}", start.elapsed().as_secs_f64() * 1e6);
    drop(cold);

    println!("\n# Independent programs: 64 distinct compiled programs, run in turn on one input");
    let (a, b) = fixture(1024);
    let small = Shape::Matrix(1, 1024);
    let views = [View::contiguous(&a, small).unwrap(), View::contiguous(&b, small).unwrap()];
    let start = Instant::now();
    let programs: Vec<Program> = (0..64)
        .map(|i| {
            let x = Expr::slot(0, small, domain.clone()).unwrap();
            let y = Expr::slot(1, small, domain.clone()).unwrap();
            let c = Expr::constant(i as f32, domain.clone()).unwrap();
            x.mul(&c).unwrap().add(&y).unwrap().relu().unwrap().compile().unwrap()
        })
        .collect();
    println!("compile_64_programs_total_us={:.3}", start.elapsed().as_secs_f64() * 1e6);
    let mut out = vec![0u8; 1024 * 4];
    row("run_64_programs_each_once", 64 * 1024, || {
        for program in &programs {
            program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
        }
    });

    println!("\n# Matrix multiplication, strict f32, packing included");
    for (m, k, n) in [
        (16usize, 16, 16),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (400, 400, 400),
        (1, 256, 256),
        (1, 1024, 1024),
        (4, 1024, 1024),
        (256, 256, 1),
        (31, 127, 17),
        (128, 64, 512),
        (512, 64, 32),
    ] {
        println!("shape m={m} k={k} n={n}");
        let left = Shape::Matrix(m, k);
        let right = Shape::Matrix(k, n);
        let a: Vec<u8> = (0..m * k).flat_map(|i| ((i % 17) as f32 * 0.25 - 2.0).to_le_bytes()).collect();
        let b: Vec<u8> = (0..k * n).flat_map(|i| ((i % 23) as f32 * 0.125 - 1.0).to_le_bytes()).collect();
        let program = Expr::slot(0, left, domain.clone())
            .unwrap()
            .matmul(&Expr::slot(1, right, domain.clone()).unwrap())
            .unwrap()
            .compile()
            .unwrap();
        let (ta, tb) = (Tensor::import(&a, left, &budget).unwrap(), Tensor::import(&b, right, &budget).unwrap());
        let views = [ta.borrow(), tb.borrow()];
        let scalar_operations = m * k * n;
        let mut out = vec![0u8; m * n * 4];
        row("matmul_chunked_baseline_preallocated", scalar_operations, || {
            program.run_with(black_box(&views), black_box(&mut out), &budget, Isa::Baseline, CHUNK).unwrap();
        });
        row("matmul_chunked_detected_preallocated", scalar_operations, || {
            program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
        });
        row("matmul_chunked_fresh_result", scalar_operations, || {
            black_box(program.run(black_box(&[&ta, &tb]), &budget).unwrap());
        });
        let reference = program.run_reference(&views, &budget).unwrap().readback().unwrap();
        assert_eq!(out, reference, "matmul executors agree on bits");
        row("matmul_reference", scalar_operations, || {
            black_box(program.run_reference(black_box(&views), &budget).unwrap());
        });
    }
    assert_eq!(budget.used(), 0);
    println!("budget_peak_bytes={}", budget.peak());
}

pub fn native() {
    println!("# isa={:?} chunk={CHUNK} samples={SAMPLES} sample_ms={} ", Isa::detect(), SAMPLE_TIME.as_millis());
    reductions();
    attribution();
    matrix();
}

/// Heap acquisitions per call of `body`, across all of Rust's allocation paths.
fn heap(label: &str, body: &mut impl FnMut()) {
    let runs = 64;
    let before = (ALLOCATIONS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed));
    for _ in 0..runs {
        body();
    }
    let after = (ALLOCATIONS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed));
    println!(
        "{label:<46} allocations_per_run={:.1} bytes_per_run={:.0}",
        (after.0 - before.0) as f64 / f64::from(runs),
        (after.1 - before.1) as f64 / f64::from(runs)
    );
}

/// Whether the `L3I_BENCH_ONLY` filter admits this group of rows.
fn wanted(group: &str) -> bool {
    std::env::var("L3I_BENCH_ONLY").map_or(true, |filter| filter.split(',').any(|name| group.contains(name)))
}

fn row_operand(rows: usize, cols: usize) -> Vec<u8> {
    (0..rows * cols).flat_map(|i| ((i * 37 % 127) as f32 * 0.125 - 8.0).to_le_bytes()).collect()
}

/// Row operations over inference-shaped inputs, whole program invocations into preallocated output.
fn shaped_rows() {
    println!("\n# Row stages by shape: preallocated output, whole program, one thread");
    let domain = domain();
    let budget = Budget::new(1 << 30);
    let shapes = [
        (1usize, 128usize),
        (1, 4096),
        (1, 65536),
        (64, 64),
        (128, 128),
        (64, 128),
        (1000, 7),
        (333, 13),
        (7, 1000),
        (4096, 1),
    ];
    for (rows, cols) in shapes {
        let shape = Shape::Matrix(rows, cols);
        let tensor = Tensor::import(&row_operand(rows, cols), shape, &budget).unwrap();
        // The same shape read across the columns of a contiguous cols-by-rows owner.
        let transposed = Tensor::import(&row_operand(cols, rows), Shape::Matrix(cols, rows), &budget)
            .unwrap()
            .view(shape, 0, [4, rows * 4])
            .ok();
        let x = Expr::slot(0, shape, domain.clone()).unwrap();
        let operations: [(&str, Expr); 4] = [
            ("softmax", x.softmax().unwrap()),
            ("layer_norm", x.normalize(1e-5, true).unwrap()),
            ("rms_norm", x.normalize(1e-5, false).unwrap()),
            ("sum_rows", x.sum_rows().unwrap()),
        ];
        for (name, expression) in operations {
            let program = expression.compile().unwrap();
            let mut out = vec![0u8; program.output_shape().elements().unwrap() * 4];
            let label = format!("{name}_{rows}x{cols}");
            let views = [tensor.borrow()];
            let mut body = || program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
            row(&label, rows * cols, &mut body);
            heap(&label, &mut body);
            if let Some(transposed) = &transposed
                && rows > 1
                && cols > 1
            {
                let views = [transposed.borrow()];
                row(&format!("{label}_strided"), rows * cols, || {
                    program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
                });
            }
        }
    }
    assert_eq!(budget.used(), 0);
}

/// Matrix products by shape, in both numerical modes, with allocation counts.
fn shaped_matmul() {
    println!("\n# Matmul by shape: preallocated output, whole program including packing, one thread");
    let domain = domain();
    let budget = Budget::new(1 << 30);
    for (m, k, n) in [
        (1usize, 32usize, 32usize),
        (1, 64, 64),
        (1, 128, 128),
        (1, 256, 256),
        (1, 4096, 1),
        (1, 1024, 1024),
        (4, 1024, 1024),
        (8, 512, 512),
        (64, 128, 1),
        (256, 256, 1),
        (4096, 16, 1),
        (16, 16, 16),
        (5, 7, 3),
        (31, 127, 17),
        (64, 64, 64),
        (64, 128, 128),
        (128, 128, 128),
        (256, 256, 256),
        (128, 64, 512),
        (512, 64, 32),
        (400, 400, 400),
    ] {
        let (left, right) = (Shape::Matrix(m, k), Shape::Matrix(k, n));
        let a: Vec<u8> = (0..m * k).flat_map(|i| ((i % 17) as f32 * 0.25 - 2.0).to_le_bytes()).collect();
        let b: Vec<u8> = (0..k * n).flat_map(|i| ((i % 23) as f32 * 0.125 - 1.0).to_le_bytes()).collect();
        let (ta, tb) = (Tensor::import(&a, left, &budget).unwrap(), Tensor::import(&b, right, &budget).unwrap());
        let views = [ta.borrow(), tb.borrow()];
        let expression = Expr::slot(0, left, domain.clone())
            .unwrap()
            .matmul(&Expr::slot(1, right, domain.clone()).unwrap())
            .unwrap();
        let mut out = vec![0u8; m * n * 4];
        for (mode, numeric) in [("strict", Numeric::Strict), ("fast", Numeric::Fast)] {
            let program = expression.compile_with(numeric).unwrap();
            let label = format!("matmul_{mode}_{m}x{k}x{n}");
            let mut body = || program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
            row(&label, m * k * n, &mut body);
            heap(&label, &mut body);
        }
        // Weights packed ahead of time, where a kernel reads them: the packing's cost is its own row.
        if m > 1 {
            let prepared_at = Instant::now();
            let prepared = if n == 1 { ta.prepare_left(&budget).unwrap() } else { tb.prepare_right(&budget).unwrap() };
            let prepare_us = prepared_at.elapsed().as_secs_f64() * 1e6;
            println!("matmul_prepare_{m}x{k}x{n} once_us={prepare_us:.3} bytes={}", prepared.prepared_bytes());
            let views = if n == 1 { [prepared.borrow(), tb.borrow()] } else { [ta.borrow(), prepared.borrow()] };
            for (mode, numeric) in [("strict", Numeric::Strict), ("fast", Numeric::Fast)] {
                let program = expression.compile_with(numeric).unwrap();
                let label = format!("matmul_{mode}_prepared_{m}x{k}x{n}");
                let mut body = || program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
                row(&label, m * k * n, &mut body);
                heap(&label, &mut body);
            }
        }
        let strict = expression.compile().unwrap();
        row(&format!("matmul_baseline_{m}x{k}x{n}"), m * k * n, || {
            strict.run_with(black_box(&views), black_box(&mut out), &budget, Isa::Baseline, CHUNK).unwrap();
        });
    }
    assert_eq!(budget.used(), 0);
}

/// The whole synthetic pass: planning, binding, execution, and what each kernel family costs alone.
fn forward_pass() {
    println!("\n# Synthetic forward pass as one graph, one thread");
    let model = Model { tokens: 64, width: 128, blocks: 2 };
    let slots = model.slots();
    let inputs = model.inputs();
    let domain = Domain::new(1 << 12, 1 << 12);
    let budget = Budget::new(1 << 30);
    let tensors: Vec<Tensor> =
        inputs.iter().zip(&slots).map(|(bytes, shape)| Tensor::import(bytes, *shape, &budget).unwrap()).collect();
    let expression = model.graph(&domain).unwrap();
    row("forward_expression_construction", 0, || {
        black_box(model.graph(&domain).unwrap());
    });
    for (mode, numeric) in [("strict", Numeric::Strict), ("fast", Numeric::Fast)] {
        row(&format!("forward_compile_{mode}"), 0, || {
            black_box(expression.compile_with(numeric).unwrap());
        });
        let program = expression.compile_with(numeric).unwrap();
        let elements = program.output_shape().elements().unwrap();
        let mut out = vec![0u8; elements * 4];
        row(&format!("forward_bind_views_{mode}"), 0, || {
            let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
            program.signature().iter().zip(&views).for_each(|(shape, view)| assert_eq!(*shape, view.shape()));
            black_box(views);
        });
        let views: Vec<View<'_>> = tensors.iter().map(Tensor::borrow).collect();
        let label = format!("forward_run_into_{mode}");
        let mut body = || program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
        row(&label, elements, &mut body);
        heap(&label, &mut body);
        assert!(floats(&out).iter().all(|e| f32::from_le_bytes(*e).is_finite()));
        let references: Vec<&Tensor> = tensors.iter().collect();
        row(&format!("forward_fresh_result_{mode}"), elements, || {
            black_box(program.run(black_box(&references), &budget).unwrap());
        });
        println!("forward_budget_peak_bytes_{mode}={}", budget.peak());
        // Every weight packed once, for the whole life of the model.
        let prepared: Vec<Tensor> = tensors
            .iter()
            .enumerate()
            .map(|(slot, tensor)| if slot == 0 { tensor.clone() } else { tensor.prepare_right(&budget).unwrap() })
            .collect();
        let views: Vec<View<'_>> = prepared.iter().map(Tensor::borrow).collect();
        let label = format!("forward_run_into_prepared_{mode}");
        let mut body = || program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
        row(&label, elements, &mut body);
        heap(&label, &mut body);
        drop(views);
        drop(prepared);
    }
    assert_eq!(budget.used(), tensors.iter().map(|t| t.shape().elements().unwrap() * 4).sum::<usize>());
}

pub fn shapes() {
    println!(
        "# isa={:?} fast_isa={:?} samples={SAMPLES} sample_ms={}",
        Isa::detect(),
        Isa::detect_fast(),
        SAMPLE_TIME.as_millis()
    );
    if wanted("rows") {
        shaped_rows();
    }
    if wanted("matmul") {
        shaped_matmul();
    }
    if wanted("forward") {
        forward_pass();
    }
}

/// Softmax with the platform's `exp` once per element, keeping every exponential in f64 scratch.
fn softmax_platform_once(values: &[f32], out: &mut [f32], exponentials: &mut [f64]) {
    let max = f64::from(values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let mut total = 0.0;
    for (value, target) in values.iter().zip(exponentials.iter_mut()) {
        *target = (f64::from(*value) - max).exp();
        total += *target;
    }
    for (slot, exponential) in out.iter_mut().zip(exponentials.iter()) {
        *slot = (*exponential / total) as f32;
    }
}

/// The deterministic exponential twice per element: no scratch, twice the arithmetic.
#[inline(always)]
fn softmax_two_pass_body(values: &[f32], out: &mut [f32]) {
    let max = f64::from(values.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let mut totals = [0.0f64; 4];
    let (blocks, rest) = values.as_chunks::<4>();
    for block in blocks {
        for lane in 0..4 {
            totals[lane] += exp_nonpositive(f64::from(block[lane]) - max);
        }
    }
    for (lane, value) in rest.iter().enumerate() {
        totals[lane] += exp_nonpositive(f64::from(*value) - max);
    }
    let total = totals[0] + totals[1] + totals[2] + totals[3];
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = (exp_nonpositive(f64::from(*value) - max) / total) as f32;
    }
}

/// `e^x` for `x <= 0` to about 2e-7 relative in f32: degree 5 and f32 exponents. An experiment under
/// its own error model, and not the accurate contract.
#[inline(always)]
fn exp_f32_approximate(x: f32) -> f32 {
    let rounded = x * std::f32::consts::LOG2_E + 12_582_912.0;
    let k = rounded - 12_582_912.0;
    let r = x - k * 0.693_359_4 - k * -2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let scale = f32::from_bits(rounded.to_bits().wrapping_add(127) << 23);
    if x < -87.0 { 0.0 } else { p * scale }
}
#[inline(always)]
fn softmax_approximate_body(values: &[f32], out: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = exp_f32_approximate(*value - max);
    }
    let mut totals = [0.0f32; 8];
    let (blocks, rest) = out.as_chunks::<8>();
    for block in blocks {
        for lane in 0..8 {
            totals[lane] += block[lane];
        }
    }
    for (lane, value) in rest.iter().enumerate() {
        totals[lane] += *value;
    }
    let total: f32 = totals.iter().sum();
    let scale = 1.0 / total;
    for slot in out.iter_mut() {
        *slot *= scale;
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn softmax_two_pass_avx2(values: &[f32], out: &mut [f32]) {
    softmax_two_pass_body(values, out);
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn softmax_approximate_fma(values: &[f32], out: &mut [f32]) {
    softmax_approximate_body(values, out);
}
fn softmax_two_pass(values: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if Isa::Avx2.available() {
        // SAFETY: AVX2 was just detected.
        return unsafe { softmax_two_pass_avx2(values, out) };
    }
    softmax_two_pass_body(values, out);
}
fn softmax_approximate(values: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if Isa::Fma.available() {
        // SAFETY: AVX2 and FMA were just detected.
        return unsafe { softmax_approximate_fma(values, out) };
    }
    softmax_approximate_body(values, out);
}

/// Every softmax strategy the review asked about, timed and held against the same f64 oracle.
pub fn softmax_strategies() {
    println!("\n# Softmax strategies, one row, preallocated");
    let budget = Budget::new(1 << 26);
    for n in [16usize, 128, 1024, 4096, 65536] {
        let values: Vec<f32> = (0..n).map(|i| (i * 37 % 127) as f32 * 0.125 - 8.0).collect();
        let mut out = vec![0.0f32; n];
        let mut exponentials = vec![0.0f64; n];
        row("softmax_a_platform_exp_twice", n, || {
            softmax_platform_exp(black_box(&values), black_box(&mut out));
        });
        row("softmax_b_platform_exp_once_scratch", n, || {
            softmax_platform_once(black_box(&values), black_box(&mut out), black_box(&mut exponentials));
        });
        row("softmax_d_deterministic_exp_twice_no_scratch", n, || {
            softmax_two_pass(black_box(&values), black_box(&mut out));
        });
        let shape = Shape::Matrix(1, n);
        let tensor = Tensor::import(&row_operand(1, n), shape, &budget).unwrap();
        let program = Expr::slot(0, shape, domain()).unwrap().softmax().unwrap().compile().unwrap();
        let mut bytes = vec![0u8; n * 4];
        row("softmax_c_deterministic_exp_once_program", n, || {
            program.run_into(black_box(&[tensor.borrow()]), black_box(&mut bytes), &budget).unwrap();
        });
        row("softmax_e_approximate_f32", n, || {
            softmax_approximate(black_box(&values), black_box(&mut out));
        });
    }
    println!("\n# Approximate f32 softmax against the platform-exp f64 oracle");
    let cases: [(&str, Vec<f32>); 4] = [
        ("moderate", (0..1024).map(|i| (i * 37 % 127) as f32 * 0.125 - 8.0).collect()),
        ("wide_90", (0..1024).map(|i| (i * 37 % 1021) as f32 * 0.09 - 90.0).collect()),
        ("extreme_negative", (0..1024).map(|i| if i == 0 { 0.0 } else { -(i as f32) }).collect()),
        ("large_offset", (0..1024).map(|i| 1.0e7 + (i * 37 % 127) as f32).collect()),
    ];
    for (name, values) in &cases {
        let mut oracle = vec![0.0f32; values.len()];
        let mut approximate = oracle.clone();
        softmax_platform_exp(values, &mut oracle);
        softmax_approximate(values, &mut approximate);
        let (mut absolute, mut relative) = (0.0f64, 0.0f64);
        let mut total = 0.0f64;
        for (a, o) in approximate.iter().zip(&oracle) {
            let difference = (f64::from(*a) - f64::from(*o)).abs();
            absolute = absolute.max(difference);
            if *o > 0.0 {
                relative = relative.max(difference / f64::from(*o));
            } else if *a > 0.0 {
                relative = f64::INFINITY;
            }
            total += f64::from(*a);
        }
        println!(
            "softmax_e_error case={name} max_absolute={absolute:.3e} max_relative={relative:.3e} total_minus_one={:.3e}",
            total - 1.0
        );
    }
    assert_eq!(budget.used(), 0);
}

pub fn reductions() {
    use l3i::compute::reduction::{normalize, softmax, softmax_scratch, sum};
    println!("\n# Row kernels: preallocated, accurate normalization, ordered f32 sum");
    for n in [1, 16, 1024, 65_536, 1_048_576] {
        let values: Vec<f32> = (0..n).map(|i| (i % 127) as f32 * 0.125 - 8.0).collect();
        let mut out = vec![0.0; n];
        let budget = Budget::new(1 << 26);
        let domain = Domain::new(1024, 1024);
        let input: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = Tensor::import(&input, Shape::Matrix(1, n), &budget).unwrap();
        let program = Expr::slot(0, Shape::Matrix(1, n), domain).unwrap().sum_rows().unwrap().compile().unwrap();
        let mut result = [0u8; 4];
        row("ordered_sum_program", n, || {
            program.run_into(black_box(&[tensor.borrow()]), black_box(&mut result), &budget).unwrap();
        });
        assert_eq!(f32::from_le_bytes(result).to_bits(), sum(&values).to_bits());
        row("ordered_sum_kernel", n, || {
            black_box(sum(black_box(&values)));
        });
        let softmax_plan =
            Expr::slot(0, Shape::Matrix(1, n), Domain::new(1024, 1024)).unwrap().softmax().unwrap().compile().unwrap();
        let mut softmax_bytes = vec![0u8; n * 4];
        row("accurate_softmax_program", n, || {
            softmax_plan.run_into(black_box(&[tensor.borrow()]), black_box(&mut softmax_bytes), &budget).unwrap();
        });
        let mut exponentials = vec![0.0; softmax_scratch(n)];
        row("accurate_softmax_kernel", n, || {
            softmax(black_box(&values), black_box(&mut out), black_box(&mut exponentials));
        });
        let total: f64 = out.iter().map(|v| f64::from(*v)).sum();
        assert!((total - 1.0).abs() < 1e-6);
        for (center, label) in [(false, "accurate_rms_norm_program"), (true, "accurate_layer_norm_program")] {
            let plan = Expr::slot(0, Shape::Matrix(1, n), Domain::new(1024, 1024))
                .unwrap()
                .normalize(1e-5, center)
                .unwrap()
                .compile()
                .unwrap();
            row(label, n, || {
                plan.run_into(black_box(&[tensor.borrow()]), black_box(&mut softmax_bytes), &budget).unwrap();
            });
        }
        row("accurate_rms_norm_kernel", n, || normalize(black_box(&values), black_box(&mut out), 1e-5, false).unwrap());
        row("accurate_layer_norm_kernel", n, || {
            normalize(black_box(&values), black_box(&mut out), 1e-5, true).unwrap();
        });
    }
}

pub fn quantized() {
    use l3i::compute::quantized::{Groups, IntegerIsa, Matrix, dot_with, matvec, matvec_i4, matvec_with};
    for (rows, columns) in [(32, 32), (64, 64), (256, 256), (1, 1024), (64, 1024), (1024, 1024), (4096, 1024)] {
        let weights: Vec<i8> = (0..rows * columns).map(|i| i8::try_from(i % 15).unwrap() - 7).collect();
        let input: Vec<i8> = (0..columns).map(|i| i8::try_from(i % 13).unwrap() - 6).collect();
        let scales = vec![1.0; rows];
        let mut output = vec![0.0; rows];
        println!(
            "int8 rows={rows} columns={columns} weight_bytes={} f32_weight_bytes={}",
            weights.len(),
            weights.len() * 4
        );
        row("int8_exact_matvec", weights.len(), || {
            matvec(black_box(&weights), black_box(&input), &scales, 1.0, black_box(&mut output)).unwrap();
        });
        heap("int8_exact_matvec_heap", &mut || {
            matvec(black_box(&weights), black_box(&input), &scales, 1.0, black_box(&mut output)).unwrap();
        });
        let exact = output.clone();
        row("int8_exact_matvec_baseline", weights.len(), || {
            matvec_with(
                black_box(&weights),
                black_box(&input),
                &scales,
                1.0,
                black_box(&mut output),
                IntegerIsa::Baseline,
            )
            .unwrap();
        });
        assert_eq!(output, exact, "every instantiation gives the same integers");
        row("int8_exact_dot", input.len(), || {
            black_box(dot_with(black_box(&input), black_box(&input), IntegerIsa::detect()));
        });
        row("int8_exact_dot_baseline", input.len(), || {
            black_box(dot_with(black_box(&input), black_box(&input), IntegerIsa::Baseline));
        });
        // The same weights where they fit four bits, in half the memory, with one scale per 32 rows.
        let narrow: Vec<u8> = weights
            .chunks_exact(columns)
            .flat_map(|row| row.chunks(2).map(|pair| (pair[0].to_ne_bytes()[0] & 15) | (pair[1].to_ne_bytes()[0] << 4)))
            .collect();
        let group_scales = vec![1.0; rows.div_ceil(32)];
        row("int4_exact_matvec", weights.len(), || {
            let groups = Groups { rows: 32, scales: &group_scales };
            matvec_i4(black_box(&narrow), black_box(&input), groups, 1.0, black_box(&mut output)).unwrap();
        });
        assert_eq!(output, exact, "values that fit four bits mean the same in four bits");
        let budget = Budget::with_elements(64 << 20, 1 << 22);
        // The same two prepared once.
        row("int8_prepare", weights.len(), || {
            black_box(Matrix::int8(black_box(&weights), columns, &scales, &budget).unwrap());
        });
        row("int4_prepare", weights.len(), || {
            let groups = Groups { rows: 32, scales: &group_scales };
            black_box(Matrix::int4(black_box(&narrow), columns, groups, &budget).unwrap());
        });
        let prepared = Matrix::int8(&weights, columns, &scales, &budget).unwrap();
        row("int8_prepared_matvec", weights.len(), || {
            prepared.matvec(black_box(&input), 1.0, black_box(&mut output)).unwrap();
        });
        assert_eq!(output, exact, "a prepared matrix gives the same integers");
        let prepared = Matrix::int4(&narrow, columns, Groups { rows: 32, scales: &group_scales }, &budget).unwrap();
        row("int4_prepared_matvec", weights.len(), || {
            prepared.matvec(black_box(&input), 1.0, black_box(&mut output)).unwrap();
        });
        assert_eq!(output, exact, "and so does one of four bits");
        drop(prepared);
        let domain = Domain::with_limits(1024, 1024, Limits { elements: 1 << 22, ..Limits::default() });
        let bytes = |v: &[i8]| v.iter().flat_map(|v| f32::from(*v).to_le_bytes()).collect::<Vec<_>>();
        let a = Tensor::import(&bytes(&weights), Shape::Matrix(rows, columns), &budget).unwrap();
        let b = Tensor::import(&bytes(&input), Shape::Matrix(columns, 1), &budget).unwrap();
        let program = Expr::slot(0, a.shape(), domain.clone())
            .unwrap()
            .matmul(&Expr::slot(1, b.shape(), domain).unwrap())
            .unwrap()
            .compile()
            .unwrap();
        let mut result = vec![0u8; rows * 4];
        row("f32_strict_matvec_program", weights.len(), || {
            program.run_into(black_box(&[a.borrow(), b.borrow()]), black_box(&mut result), &budget).unwrap();
        });
        let prepared = a.prepare_left(&budget).unwrap();
        row("f32_strict_matvec_prepared", weights.len(), || {
            program.run_into(black_box(&[prepared.borrow(), b.borrow()]), black_box(&mut result), &budget).unwrap();
        });
        assert_eq!(
            output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            result.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v).to_bits()).collect::<Vec<_>>()
        );
    }
}

/// Runs the harness `filter` names, always explicitly: `cargo bench --features compute-testing --
/// --bench main compute_shapes`. Comparisons need `scripts/compute_compare.sh`.
pub fn main(filter: &str) {
    #[cfg(any(feature = "jit", l3i_compare))]
    let argument = std::env::args().skip(1).filter(|arg| !arg.starts_with('-')).nth(1);
    let jsl = |source: &str| {
        let runtime = host::runtime().unwrap();
        runtime.exec(source).unwrap();
        runtime.collect_garbage();
        runtime.exec("assert(compute.used()==0)").unwrap();
    };
    match filter {
        "compute_native" => {
            native();
            jsl(include_str!("native.jsl"));
        }
        "compute_shapes" => {
            shapes();
            jsl(include_str!("shapes.jsl"));
        }
        "compute_rows" => {
            reductions();
            jsl(include_str!("rows.jsl"));
        }
        "compute_softmax" => softmax_strategies(),
        #[cfg(target_os = "linux")]
        "compute_overhead" => overhead(),
        "compute_int8" => quantized(),
        #[cfg(target_os = "linux")]
        "compute_elementwise" => elementwise::main(),
        #[cfg(feature = "jit")]
        "compute_luau_assembly" => luau_assembly(&argument.expect("a path to write the assembly to")),
        #[cfg(any(l3i_compare, l3i_matrix))]
        "compute_matrix" => matrix::main(),
        #[cfg(l3i_compare)]
        "compute_cubecl" => cubecl::main(argument.as_deref()),
        _ => {
            eprintln!("no compute harness named {filter} in this build; see benches/compute-results.md");
            std::process::exit(2);
        }
    }
}

/// Writes the generated Luau kernels' native code and IR, the evidence behind comparing them.
#[cfg(feature = "jit")]
fn luau_assembly(path: &str) {
    use l3i::source::LoadScope;
    use l3i::stack::Scope;
    let runtime = host::runtime().unwrap();
    let chunk = runtime
        .stack()
        .load_source(
            "=luau-kernels",
            include_str!("../../tests/compute/luau-kernels.jsl"),
            &l3i::source::CompileOptions { type_info_level: 1, ..Default::default() },
        )
        .unwrap();
    let generator = runtime.native_code().expect("native backend available");
    let text = runtime
        .stack()
        .with_frame(|frame| {
            let function = frame.push(&chunk)?;
            let options = l3i::native_code::AssemblyOptions { include_ir: true, ..Default::default() };
            generator.assembly(frame, function.index(), options)
        })
        .unwrap();
    std::fs::write(path, text).unwrap();
}

/// What one call costs beyond its arithmetic, for operations small enough that the arithmetic is
/// nearly nothing: cycles, instructions and allocations per call, from Rust and from JSL.
#[cfg(target_os = "linux")]
fn overhead() {
    use crate::counter::{Counter, PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS, PERF_TYPE_HARDWARE};
    use l3i::compute::{AdamW, Map, Pair, Reduce, random};
    type Oracle<'a> = Box<dyn Fn(f64, f64, f64) -> f64 + 'a>;
    const CALLS: usize = 2000;
    let open = |config| Counter::open(PERF_TYPE_HARDWARE, config).expect("hardware counters");
    let (cycles, instructions) = (open(PERF_COUNT_HW_CPU_CYCLES), open(PERF_COUNT_HW_INSTRUCTIONS));
    let median = |counter: &Counter, calls: f64, body: &mut dyn FnMut()| {
        let mut samples: Vec<u64> = (0..21).map(|_| counter.measure(&mut *body)).collect();
        samples.sort_unstable();
        samples[10] as f64 / calls
    };
    let domain = domain();
    let budget = Budget::new(1 << 24);
    let shape = Shape::Matrix(1, 4);
    let x = Expr::slot(0, shape, domain.clone()).unwrap();
    let y = Expr::slot(1, shape, domain.clone()).unwrap();
    let m = Expr::slot(0, Shape::Matrix(2, 2), domain.clone()).unwrap();
    let n = Expr::slot(1, Shape::Matrix(2, 2), domain.clone()).unwrap();
    let values = bytes_of_floats(&[1.0, 2.0, 3.0, 4.0]);
    let row = View::contiguous(&values, shape).unwrap();
    let square = View::contiguous(&values, Shape::Matrix(2, 2)).unwrap();
    let mut cases: Vec<(String, Program, Vec<View<'_>>, usize)> = vec![
        ("add_1x4".into(), x.add(&y).unwrap().compile().unwrap(), vec![row, row], 16),
        ("chain_1x4".into(), x.add(&y).unwrap().relu().unwrap().compile().unwrap(), vec![row, row], 16),
        ("sum_rows_1x4".into(), x.sum_rows().unwrap().compile().unwrap(), vec![row], 4),
        ("softmax_1x4".into(), x.softmax().unwrap().compile().unwrap(), vec![row], 16),
        ("matmul_2x2x2".into(), m.matmul(&n).unwrap().compile().unwrap(), vec![square, square], 16),
    ];
    // The shapes a small learned scorer runs on: eight candidates of twelve features against one
    // weight column, one candidate against eight, a few heads at once, and a layer twelve wide with
    // its bias and its ReLU. Strict is the reproducible mode such a scorer's checkpoints replay in.
    let wide = bytes_of_floats(&(0..144).map(|i| i as f32 * 0.25 - 3.0).collect::<Vec<_>>());
    let slot = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let view =
        |rows: usize, cols: usize| View::contiguous(&wide[..rows * cols * 4], Shape::Matrix(rows, cols)).unwrap();
    cases.push((
        "add_1x12".into(),
        slot(0, 1, 12).add(&slot(1, 1, 12)).unwrap().compile().unwrap(),
        vec![view(1, 12), view(1, 12)],
        48,
    ));
    for (numeric, suffix) in [(Numeric::Strict, ""), (Numeric::Fast, "_fast")] {
        for (m, k, n) in [(8, 12, 1), (1, 12, 8), (8, 12, 4)] {
            let product = slot(0, m, k).matmul(&slot(1, k, n)).unwrap().compile_with(numeric).unwrap();
            cases.push((format!("matmul_{m}x{k}x{n}{suffix}"), product, vec![view(m, k), view(k, n)], m * n * 4));
        }
        let biased = slot(0, 8, 12).matmul(&slot(1, 12, 12)).unwrap().add(&slot(2, 1, 12)).unwrap();
        cases.push((
            format!("dense_8x12x12{suffix}"),
            biased.relu().unwrap().compile_with(numeric).unwrap(),
            vec![view(8, 12), view(12, 12), view(1, 12)],
            384,
        ));
        // The same layer with an activation that is a loop of its own, after the one that adds the bias.
        cases.push((
            format!("dense_sigmoid_8x12x12{suffix}"),
            biased.map(Map::Sigmoid).unwrap().compile_with(numeric).unwrap(),
            vec![view(8, 12), view(12, 12), view(1, 12)],
            384,
        ));
    }
    // Each operation that is a loop by itself, over twelve elements: `p` positive, `q` negative and `c` of
    // both signs. Its result is checked against the same operation in f64 before it is timed: to the
    // bit where the contract is the IEEE result, and to one unit in the last place where it is a bound.
    let window = |first: usize| View::contiguous(&wide[first * 4..(first + 12) * 4], Shape::Matrix(1, 12)).unwrap();
    let (a, b, c) = (slot(0, 1, 12), slot(1, 1, 12), slot(2, 1, 12));
    // Where each kind of window starts in `wide`: twelve positive elements, twelve negative, and twelve of both signs.
    let (positive, negative, mixed) = (16usize, 0usize, 6usize);
    let lesser = |x: f64, y: f64| if x.is_nan() || y.is_nan() { f64::NAN } else { x.min(y) };
    let greater = |x: f64, y: f64| if x.is_nan() || y.is_nan() { f64::NAN } else { x.max(y) };
    let root = (2.0 / std::f64::consts::PI).sqrt();
    // An operation, the window each of its slots reads, whether its contract is the IEEE result, and the
    // operation in f64 over its slots' elements.
    let alone: Vec<(&str, Expr, Vec<usize>, bool, Oracle<'_>)> = vec![
        ("sub", a.pair(Pair::Sub, &b).unwrap(), vec![positive, negative], true, Box::new(|x, y, _| x - y)),
        ("div", a.pair(Pair::Div, &b).unwrap(), vec![positive, negative], true, Box::new(|x, y, _| x / y)),
        ("min", a.pair(Pair::Min, &b).unwrap(), vec![positive, negative], true, Box::new(move |x, y, _| lesser(x, y))),
        ("max", a.pair(Pair::Max, &b).unwrap(), vec![positive, negative], true, Box::new(move |x, y, _| greater(x, y))),
        ("abs", a.map(Map::Abs).unwrap(), vec![negative], true, Box::new(|x, _, _| x.abs())),
        ("sqrt", a.map(Map::Sqrt).unwrap(), vec![positive], true, Box::new(|x, _, _| x.sqrt())),
        (
            "rsqrt",
            a.map(Map::Rsqrt).unwrap(),
            vec![positive],
            true,
            Box::new(|x, _, _| f64::from(1.0 / (x.sqrt() as f32))),
        ),
        (
            "clamp",
            a.clamp(-0.5, 0.75).unwrap(),
            vec![mixed],
            true,
            Box::new(move |x, _, _| lesser(greater(x, -0.5), 0.75)),
        ),
        (
            "where",
            a.keep(&b, &c).unwrap(),
            vec![positive, mixed, negative],
            true,
            Box::new(|x, y, z| if y > 0.0 { x } else { z }),
        ),
        ("exp", a.map(Map::Exp).unwrap(), vec![mixed], false, Box::new(|x, _, _| x.exp())),
        ("log", a.map(Map::Log).unwrap(), vec![positive], false, Box::new(|x, _, _| x.ln())),
        ("sigmoid", a.map(Map::Sigmoid).unwrap(), vec![mixed], false, Box::new(|x, _, _| 1.0 / (1.0 + (-x).exp()))),
        ("tanh", a.map(Map::Tanh).unwrap(), vec![mixed], false, Box::new(|x, _, _| x.tanh())),
        ("silu", a.map(Map::Silu).unwrap(), vec![mixed], false, Box::new(|x, _, _| x / (1.0 + (-x).exp()))),
        (
            "gelu",
            a.map(Map::Gelu).unwrap(),
            vec![mixed],
            false,
            Box::new(move |x, _, _| 0.5 * x * (1.0 + (root * (x + 0.044_715 * x * x * x)).tanh())),
        ),
    ];
    for (name, expression, firsts, exact, oracle) in alone {
        let program = expression.compile().unwrap();
        let inputs: Vec<View<'_>> = firsts.iter().map(|first| window(*first)).collect();
        let mut out = vec![0u8; 48];
        program.run_into(&inputs, &mut out, &budget).unwrap();
        for (index, got) in out.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).enumerate() {
            let at = |slot: usize| firsts.get(slot).map_or(0.0, |first| f64::from((first + index) as f32 * 0.25 - 3.0));
            let want = oracle(at(0), at(1), at(2));
            let nearest = want as f32;
            let unit = f64::from(f32::from_bits(nearest.abs().to_bits() + 1)) - f64::from(nearest.abs());
            let near = if exact { got.to_bits() == nearest.to_bits() } else { (f64::from(got) - want).abs() <= unit };
            assert!(near, "{name} at {index}: {got} for {want}");
        }
        cases.push((format!("{name}_1x12"), program, inputs, 48));
    }
    // Each row reduction over the twelve elements of both signs, and what a scorer does with one: the
    // layer above reduced to where each candidate's greatest output is. Each result is checked against
    // f64 before it is timed, the log of a sum of exponentials to one unit in the last place.
    let element = |index: usize| f64::from(index as f32 * 0.25 - 3.0);
    let ramp: Vec<f64> = (mixed..mixed + 12).map(element).collect();
    let mut scored = Vec::with_capacity(8);
    for candidate in 0..8 {
        let output = |unit: usize| {
            (0..12).map(|k| element(candidate * 12 + k) * element(k * 12 + unit)).sum::<f64>() + element(unit)
        };
        let outputs: Vec<f64> = (0..12).map(output).collect();
        let greatest = outputs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        scored.push(outputs.iter().position(|value| *value == greatest).unwrap() as f64);
    }
    let product = slot(0, 8, 12).matmul(&slot(1, 12, 12)).unwrap();
    let layer = product.add(&slot(2, 1, 12)).unwrap();
    let best = layer.reduce(Reduce::ArgMax).unwrap();
    let whole = vec![view(8, 12), view(12, 12), view(1, 12)];
    // Programs of several outputs: the layer with the column of each row's greatest, and with its
    // product too, which the layer's loop reads. Each output is checked against f64 as one is.
    let term = |at: usize| (0..12).map(|k| element(at / 12 * 12 + k) * element(k * 12 + at % 12)).sum::<f64>();
    let products: Vec<f64> = (0..96).map(term).collect();
    let sums: Vec<f64> = (0..96).map(|at| products[at] + element(at % 12)).collect();
    let several = vec![
        ("dense_and_argmax_8x12x12", vec![&layer, &best], vec![sums.clone(), scored.clone()]),
        ("product_dense_argmax_8x12", vec![&product, &layer, &best], vec![products, sums, scored.clone()]),
    ];
    let mut outputs = Vec::new();
    for (name, expressions, wants) in several {
        let program = Expr::compile_each(&expressions, Numeric::Strict).unwrap();
        let mut outs: Vec<Vec<u8>> = wants.iter().map(|want| vec![0u8; want.len() * 4]).collect();
        let mut each: Vec<&mut [u8]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        program.run_into_each(&whole, &mut each, &budget, None).unwrap();
        for (out, want) in outs.iter().zip(&wants) {
            for (got, want) in out.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).zip(want) {
                assert!(f64::from(got) == *want, "{name}: {got} for {want}");
            }
        }
        outputs.push((name, program, whole.clone(), outs));
    }
    // A step of gradient descent on that layer's weights and bias for eight examples of twelve
    // classes: the cross-entropy loss, and the weights and the bias each moved against its gradient,
    // three outputs of one program. Checked against the same step by plain loops in f64, to one part
    // in a hundred thousand: the loss and its gradients are not rounded as f64 rounds them.
    let small = |count: usize, by: usize, over: f32| -> Vec<f32> {
        (0..count).map(|i| ((i * by % 23) as f32 - 11.0) / over).collect()
    };
    let (examples, weights, offsets) = (small(96, 37, 16.0), small(144, 29, 32.0), small(12, 31, 32.0));
    let mut classes = vec![0.0f32; 96];
    for example in 0..8 {
        classes[example * 12 + example * 5 % 12] = 1.0;
    }
    let held = [&examples, &classes, &weights, &offsets].map(|values| bytes_of_floats(values));
    let given: Vec<View<'_>> = held
        .iter()
        .zip([(8, 12), (8, 12), (12, 12), (1, 12)])
        .map(|(bytes, (rows, cols))| View::contiguous(bytes, Shape::Matrix(rows, cols)).unwrap())
        .collect();
    let step = {
        let (x, t, w, b) = (slot(0, 8, 12), slot(1, 8, 12), slot(2, 12, 12), slot(3, 1, 12));
        let logits = x.matmul(&w).unwrap().add(&b).unwrap();
        let right = t.mul(&logits).unwrap().sum_rows().unwrap();
        let each = logits.reduce(Reduce::LogSumExp).unwrap().pair(Pair::Sub, &right).unwrap();
        let loss = each.transpose().unwrap().reduce(Reduce::Mean).unwrap();
        let slopes = loss.gradients(&[&w, &b], None).unwrap();
        let moved = |from: &Expr, slope: &Expr| from.pair(Pair::Sub, &slope.scale(0.1).unwrap()).unwrap();
        Expr::compile_each(&[&loss, &moved(&w, &slopes[0]), &moved(&b, &slopes[1])], Numeric::Strict).unwrap()
    };
    let exact = |values: &[f32]| values.iter().map(|v| f64::from(*v)).collect::<Vec<f64>>();
    let (x, t, mut stepped, mut shifted) = (exact(&examples), exact(&classes), exact(&weights), exact(&offsets));
    let (w, b, mut loss) = (stepped.clone(), shifted.clone(), 0.0);
    let (mut weights_slope, mut offsets_slope) = (vec![0.0f64; 144], vec![0.0f64; 12]);
    for example in 0..8 {
        let logit = |unit: usize| (0..12).map(|k| x[example * 12 + k] * w[k * 12 + unit]).sum::<f64>() + b[unit];
        let logits: Vec<f64> = (0..12).map(logit).collect();
        let greatest = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = logits.iter().map(|s| (s - greatest).exp()).sum();
        let right: f64 = (0..12).map(|unit| t[example * 12 + unit] * logits[unit]).sum();
        loss += (greatest + total.ln() - right) / 8.0;
        for unit in 0..12 {
            let slope = ((logits[unit] - greatest).exp() / total - t[example * 12 + unit]) / 8.0;
            shifted[unit] -= 0.1 * slope;
            offsets_slope[unit] += slope;
            for k in 0..12 {
                stepped[k * 12 + unit] -= 0.1 * slope * x[example * 12 + k];
                weights_slope[k * 12 + unit] += slope * x[example * 12 + k];
            }
        }
    }
    let checked = |name: &str, program: &Program, views: &[View<'_>], wants: &[Vec<f64>]| -> Vec<Vec<u8>> {
        let mut outs: Vec<Vec<u8>> = wants.iter().map(|want| vec![0u8; want.len() * 4]).collect();
        let mut each: Vec<&mut [u8]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        program.run_into_each(views, &mut each, &budget, None).unwrap();
        for (out, want) in outs.iter().zip(wants) {
            for (got, want) in out.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).zip(want) {
                assert!((f64::from(got) - want).abs() <= 1.0e-5 * (1.0 + want.abs()), "{name}: {got} for {want}");
            }
        }
        outs
    };
    let outs = checked("descent step", &step, &given, &[vec![loss], stepped, shifted]);
    outputs.push(("descent_step_8x12x12", step, given.clone(), outs));
    // The same loss with the weights and the bias each moved by AdamW as it is usually set, at its
    // third step from means that are not nothing: the loss, and the next weight and two means for
    // each, seven outputs of one program. Checked against the same step in f64, as the one above.
    let set = AdamW::default();
    let squares = |count: usize, by: usize| small(count, by, 8.0).iter().map(|v| v * v).collect::<Vec<f32>>();
    let means = [small(144, 41, 64.0), squares(144, 43), small(12, 47, 64.0), squares(12, 53)];
    let pace = 0.01f32;
    let kept = means.each_ref().map(|values| bytes_of_floats(values));
    let counted = bytes_of_floats(&[3.0]);
    let mut fed = given;
    fed.extend(
        kept.iter()
            .zip([(12, 12), (12, 12), (1, 12), (1, 12)])
            .map(|(bytes, (rows, cols))| View::contiguous(bytes, Shape::Matrix(rows, cols)).unwrap()),
    );
    fed.push(View::contiguous(&counted, Shape::Matrix(1, 1)).unwrap());
    let adam = {
        let (x, t, w, b) = (slot(0, 8, 12), slot(1, 8, 12), slot(2, 12, 12), slot(3, 1, 12));
        let loss = x.matmul(&w).unwrap().add(&b).unwrap().cross_entropy(&t).unwrap();
        let slopes = loss.gradients(&[&w, &b], None).unwrap();
        let (number, rate) = (slot(8, 1, 1), Expr::constant(pace, domain.clone()).unwrap());
        let of_weights = w.adamw(&slopes[0], &slot(4, 12, 12), &slot(5, 12, 12), &number, &rate, &set).unwrap();
        let of_offsets = b.adamw(&slopes[1], &slot(6, 1, 12), &slot(7, 1, 12), &number, &rate, &set).unwrap();
        let all: Vec<&Expr> = std::iter::once(&loss).chain(&of_weights).chain(&of_offsets).collect();
        Expr::compile_each(&all, Numeric::Strict).unwrap()
    };
    let adam_of = |weight: &[f64], slope: &[f64], first: &[f32], second: &[f32]| -> [Vec<f64>; 3] {
        let (keeps, holds) = (f64::from(set.beta1), f64::from(set.beta2));
        let mut made = [Vec::new(), Vec::new(), Vec::new()];
        for at in 0..weight.len() {
            let mean = keeps * f64::from(first[at]) + f64::from(1.0 - set.beta1) * slope[at];
            let square = holds * f64::from(second[at]) + f64::from(1.0 - set.beta2) * slope[at] * slope[at];
            let root = (square / (1.0 - holds.powi(3))).sqrt() + f64::from(set.epsilon);
            let moved = mean / (1.0 - keeps.powi(3)) / root + f64::from(set.decay) * weight[at];
            made[0].push(weight[at] - f64::from(pace) * moved);
            made[1].push(mean);
            made[2].push(square);
        }
        made
    };
    let wants: Vec<Vec<f64>> = std::iter::once(vec![loss])
        .chain(adam_of(&w, &weights_slope, &means[0], &means[1]))
        .chain(adam_of(&b, &offsets_slope, &means[2], &means[3]))
        .collect();
    let outs = checked("adamw step", &adam, &fed, &wants);
    outputs.push(("adamw_step_8x12x12", adam, fed, outs));
    let mut reductions: Vec<(String, Expr, Vec<View<'_>>, Vec<f64>)> = vec![
        ("max_rows_1x12".into(), a.reduce(Reduce::Max).unwrap(), vec![window(mixed)], vec![ramp[11]]),
        ("min_rows_1x12".into(), a.reduce(Reduce::Min).unwrap(), vec![window(mixed)], vec![ramp[0]]),
        (
            "mean_rows_1x12".into(),
            a.reduce(Reduce::Mean).unwrap(),
            vec![window(mixed)],
            vec![ramp.iter().sum::<f64>() / 12.0],
        ),
        ("argmax_rows_1x12".into(), a.reduce(Reduce::ArgMax).unwrap(), vec![window(mixed)], vec![11.0]),
        ("argmin_rows_1x12".into(), a.reduce(Reduce::ArgMin).unwrap(), vec![window(mixed)], vec![0.0]),
        (
            "top3_rows_1x12".into(),
            a.reduce(Reduce::Top(3)).unwrap(),
            vec![window(mixed)],
            vec![ramp[11], ramp[10], ramp[9]],
        ),
        (
            "log_sum_exp_1x12".into(),
            a.reduce(Reduce::LogSumExp).unwrap(),
            vec![window(mixed)],
            vec![ramp.iter().map(|x| x.exp()).sum::<f64>().ln()],
        ),
        ("argmax_rows_8x12".into(), slot(0, 8, 12).reduce(Reduce::ArgMax).unwrap(), vec![view(8, 12)], vec![11.0; 8]),
        ("dense_argmax_8x12x12".into(), layer.reduce(Reduce::ArgMax).unwrap(), whole, scored),
    ];
    // Rows moved by number: eight rows of a table of twelve, eight rows scattered to twelve, rows
    // joined and sliced, and a lookup before the layer above. Each is checked against plain loops in
    // f64, as the reductions are.
    let picks = [3.0f32, 0.0, 7.0, 7.0, 1.0, 11.0, 5.0, 2.0];
    let numbers = bytes_of_floats(&picks);
    let column = View::contiguous(&numbers, Shape::Matrix(8, 1)).unwrap();
    let cell = |row: usize, col: usize| element(row * 12 + col);
    let gathered: Vec<f64> = picks.iter().flat_map(|pick| (0..12).map(move |col| cell(*pick as usize, col))).collect();
    let mut scattered = vec![0.0f64; 144];
    for (n, pick) in picks.iter().enumerate() {
        for col in 0..12 {
            scattered[*pick as usize * 12 + col] += cell(n, col);
        }
    }
    let looked: Vec<f64> = (0..96)
        .map(|at| {
            let (n, unit) = (at / 12, at % 12);
            let sum = (0..12).map(|k| gathered[n * 12 + k] * cell(k, unit)).sum::<f64>() + element(unit);
            sum.max(0.0)
        })
        .collect();
    let lookup = slot(0, 12, 12).gather(&slot(1, 8, 1)).unwrap();
    reductions.extend([
        // Rows about their means: a column that a stage made, read for every column of a loop.
        (
            "centered_rows_8x8".into(),
            slot(0, 8, 8).pair(Pair::Sub, &slot(0, 8, 8).reduce(Reduce::Mean).unwrap()).unwrap(),
            vec![view(8, 8)],
            (0..64).map(|at| element(at) - (0..8).map(|col| element(at / 8 * 8 + col)).sum::<f64>() / 8.0).collect(),
        ),
        ("gather_8x12".into(), lookup.clone(), vec![view(12, 12), column], gathered),
        (
            "scatter_add_8x12".into(),
            slot(0, 8, 12).scatter_add(&slot(1, 8, 1), 12).unwrap(),
            vec![view(8, 12), column],
            scattered,
        ),
        (
            "concat_rows_8x12_4x12".into(),
            slot(0, 8, 12).concat_rows(&slot(1, 4, 12)).unwrap(),
            vec![view(8, 12), view(4, 12)],
            (0..96).chain(0..48).map(element).collect(),
        ),
        (
            "slice_rows_4_of_8x12".into(),
            slot(0, 8, 12).slice_rows(2, 4).unwrap(),
            vec![view(8, 12)],
            (24..72).map(element).collect(),
        ),
        (
            "gather_dense_8x12x12".into(),
            lookup.matmul(&slot(2, 12, 12)).unwrap().add(&slot(3, 1, 12)).unwrap().relu().unwrap(),
            vec![view(12, 12), column, view(12, 12), view(1, 12)],
            looked,
        ),
    ]);
    // Many products in one stage and the distances between two sets of rows: eight 4x4 matrices by eight
    // more, eight points to four centers and the nearest of them, and eight new rows to an archive of two
    // thousand for the least distance of each. Every sum here is exact in f32, so plain loops in f64 are
    // what each must give.
    let other: Vec<f32> = (0..16_000).map(|i| (i * 7 % 23) as f32 * 0.25 - 2.0).collect();
    let others = bytes_of_floats(&other);
    let second =
        |rows: usize, cols: usize| View::contiguous(&others[..rows * cols * 4], Shape::Matrix(rows, cols)).unwrap();
    let far = |index: usize| f64::from(other[index]);
    let distance = |row: usize, to: usize, cols: usize| {
        (0..cols).map(|col| (element(row * cols + col) - far(to * cols + col)).powi(2)).sum::<f64>()
    };
    let products: Vec<f64> = (0..128)
        .map(|at| {
            let (item, row, col) = (at / 16, at / 4 % 4, at % 4);
            (0..4).map(|k| element(item * 16 + row * 4 + k) * far(item * 16 + k * 4 + col)).sum()
        })
        .collect();
    let nearest: Vec<f64> = (0..8)
        .map(|row| {
            let to: Vec<f64> = (0..4).map(|center| distance(row, center, 12)).collect();
            let least = to.iter().copied().fold(f64::INFINITY, f64::min);
            to.iter().position(|d| *d == least).unwrap() as f64
        })
        .collect();
    let centers = slot(0, 8, 12).squared_distances(&slot(1, 4, 12)).unwrap();
    reductions.extend([
        (
            "matmul_each_8_of_4x4x4".into(),
            slot(0, 32, 4).matmul_each(&slot(1, 32, 4), 8).unwrap(),
            vec![view(32, 4), second(32, 4)],
            products,
        ),
        (
            "squared_distances_8x12_4x12".into(),
            centers.clone(),
            vec![view(8, 12), second(4, 12)],
            (0..32).map(|at| distance(at / 4, at % 4, 12)).collect(),
        ),
        (
            "nearest_of_4x12_to_8x12".into(),
            centers.reduce(Reduce::ArgMin).unwrap(),
            vec![view(8, 12), second(4, 12)],
            nearest,
        ),
        (
            "novelty_8x8_of_2000x8".into(),
            slot(0, 8, 8).squared_distances(&slot(1, 2000, 8)).unwrap().reduce(Reduce::Min).unwrap(),
            vec![view(8, 8), second(2000, 8)],
            (0..8).map(|row| (0..2000).map(|to| distance(row, to, 8)).fold(f64::INFINITY, f64::min)).collect(),
        ),
    ]);
    for (name, expression, inputs, want) in reductions {
        let program = expression.compile().unwrap();
        let mut out = vec![0u8; want.len() * 4];
        program.run_into(&inputs, &mut out, &budget).unwrap();
        for (got, want) in out.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).zip(&want) {
            let nearest = *want as f32;
            let unit = f64::from(f32::from_bits(nearest.abs().to_bits() + 1)) - f64::from(nearest.abs());
            assert!((f64::from(got) - want).abs() <= unit, "{name}: {got} for {want}");
        }
        cases.push((name, program, inputs, want.len() * 4));
    }
    println!("# per call, from Rust, program:run_into");
    for (name, program, inputs, size) in &cases {
        let mut out = vec![0u8; *size];
        let mut body = || {
            for _ in 0..CALLS {
                program.run_into(inputs, &mut out, &budget).unwrap();
                black_box(&mut out);
            }
        };
        let (c, i) = (median(&cycles, CALLS as f64, &mut body), median(&instructions, CALLS as f64, &mut body));
        let before = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed);
        body();
        let allocations = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed) - before;
        println!(
            "{name:<22} cycles={c:<8.0} instructions={i:<8.0} allocations={:.1}",
            allocations as f64 / CALLS as f64
        );
        #[cfg(target_arch = "x86_64")]
        if let Some(floor) = floor::of(name) {
            // Every input above is the start of one of these two.
            let held = if *size <= 16 && !name.contains("x12") { &values } else { &wide };
            let held: Vec<f32> = held.as_chunks::<4>().0.iter().map(|element| f32::from_le_bytes(*element)).collect();
            let mut made = vec![0.0f32; size / 4];
            let mut body = || {
                for _ in 0..CALLS {
                    let [x, y, z] = [held.as_ptr(); 3].map(black_box);
                    // SAFETY: `floor::of` checked the host, and these are as long as the inputs and the
                    // output of the program it is named for.
                    let found = unsafe { black_box(floor)(made.as_mut_ptr(), x, y, z) };
                    black_box(found);
                    black_box(&mut made);
                }
            };
            let (c, i) = (median(&cycles, CALLS as f64, &mut body), median(&instructions, CALLS as f64, &mut body));
            assert_eq!(bytes_of_floats(&made), out, "{name}: the floor computes something else");
            println!("{:<22} cycles={c:<8.0} instructions={i:<8.0}", format!("{name}_floor"));
        }
    }
    for (name, program, inputs, outs) in &mut outputs {
        let mut each: Vec<&mut [u8]> = outs.iter_mut().map(Vec::as_mut_slice).collect();
        let mut body = || {
            for _ in 0..CALLS {
                program.run_into_each(inputs, &mut each, &budget, None).unwrap();
                black_box(&mut each);
            }
        };
        let (c, i) = (median(&cycles, CALLS as f64, &mut body), median(&instructions, CALLS as f64, &mut body));
        let before = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed);
        body();
        let allocations = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed) - before;
        println!(
            "{name:<22} cycles={c:<8.0} instructions={i:<8.0} allocations={:.1}",
            allocations as f64 / CALLS as f64
        );
    }
    // Random fills: a mask for the layer's eight examples, and enough elements to say what one costs.
    // A uniform element is its word's top bits exactly, and a normal one has the share of the normal
    // curve below it that its word has of the words, by Abramowitz and Stegun's 7.1.26 for the error
    // function, which is good to 1.5e-7.
    let below = |z: f64| {
        let x = z.abs() / std::f64::consts::SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * x);
        let series =
            t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
        let tail = 0.5 * series * (-x * x).exp();
        if z < 0.0 { tail } else { 1.0 - tail }
    };
    for (name, count, normal) in
        [("uniform_96", 96, false), ("normal_96", 96, true), ("uniform_4096", 4096, false), ("normal_4096", 4096, true)]
    {
        let mut out = vec![0u8; count * 4];
        let fill = |out: &mut [u8]| {
            if normal { random::normal(out, 7, 3, 0.0, 1.0) } else { random::uniform(out, 7, 3, 0.0, 1.0) }.unwrap()
        };
        assert_eq!(fill(&mut out), 3 + count as u64 / 4);
        for (at, got) in out.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).enumerate() {
            let block = 3 + at as u32 / 4;
            let word = random::philox([block, 0, u32::from(normal), 0], [7, 0])[at % 4];
            if normal {
                let quota = (f64::from(word) + 0.5) / 4_294_967_296.0;
                assert!((below(f64::from(got)) - quota).abs() <= 1.0e-6, "{name}: {got} for a share of {quota}");
            } else {
                assert_eq!(f64::from(got), f64::from(word >> 8) / 16_777_216.0, "{name}");
            }
        }
        let mut body = || {
            for _ in 0..CALLS {
                black_box(fill(black_box(&mut out)));
            }
        };
        let (c, i) = (median(&cycles, CALLS as f64, &mut body), median(&instructions, CALLS as f64, &mut body));
        let before = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed);
        body();
        let allocations = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed) - before;
        println!(
            "{name:<22} cycles={c:<8.0} instructions={i:<8.0} allocations={:.1}",
            allocations as f64 / CALLS as f64
        );
    }
    // A row of 1,024 samples: its spectrum, each bin within its bound of the transform worked the slow
    // way in f64, and the magnitudes of its 513 bins.
    {
        use l3i::compute::spectral::{bins, magnitudes, rfft};
        #[allow(clippy::cast_possible_truncation)]
        let samples: Vec<f32> = (0..1024u32).map(|t| (f64::from(t) * 0.37).sin() as f32 * 0.5).collect();
        let mut spectrum = vec![0.0f32; 2 * bins(1024)];
        let mut levels = vec![0.0f32; bins(1024)];
        rfft(&samples, 1024, &mut spectrum).unwrap();
        magnitudes(&spectrum, &mut levels).unwrap();
        let scale: f64 = samples.iter().map(|x| f64::from(x.abs())).sum();
        for k in [0usize, 1, 60, 61, 511, 512] {
            let (re, im) = samples.iter().enumerate().fold((0.0f64, 0.0f64), |(re, im), (t, x)| {
                let angle = -std::f64::consts::TAU * f64::from(u32::try_from(k * t % 1024).unwrap()) / 1024.0;
                (re + f64::from(*x) * angle.cos(), im + f64::from(*x) * angle.sin())
            });
            let bound = scale * 12.0 * f64::EPSILON * 4.0 + re.hypot(im) * f64::from(f32::EPSILON);
            assert!((f64::from(spectrum[2 * k]) - re).abs() <= bound, "bin {k}");
            assert!((f64::from(spectrum[2 * k + 1]) - im).abs() <= bound, "bin {k}");
            assert!((f64::from(levels[k]) - re.hypot(im)).abs() <= 2.0 * bound, "bin {k}");
        }
        let mut scratch = spectrum.clone();
        let mut transform = || {
            for _ in 0..CALLS / 20 {
                rfft(black_box(&samples), 1024, black_box(&mut scratch)).unwrap();
            }
        };
        let mut magnitude = || {
            for _ in 0..CALLS {
                magnitudes(black_box(&spectrum), black_box(&mut levels)).unwrap();
            }
        };
        let rows: [(&str, &mut dyn FnMut(), f64); 2] =
            [("rfft_1024", &mut transform, CALLS as f64 / 20.0), ("magnitudes_513", &mut magnitude, CALLS as f64)];
        for (name, body, calls) in rows {
            let (c, i) = (median(&cycles, calls, body), median(&instructions, calls, body));
            let before = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed);
            body();
            let allocations = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed) - before;
            println!("{name:<22} cycles={c:<8.0} instructions={i:<8.0} allocations={:.1}", allocations as f64 / calls);
        }
    }
    // A layer of 8x12 in whole numbers, int8 and int4 with a scale for every four rows, each output
    // against its row's sum worked here in i64 and scaled and rounded the same way once.
    {
        use l3i::compute::quantized::{Groups, Matrix, matvec, matvec_i4};
        let weights: Vec<i8> = (0..96i32).map(|i| i8::try_from((i * 37 % 255) - 127).unwrap()).collect();
        let nibbles: Vec<i8> = (0..96i32).map(|i| i8::try_from((i * 5 % 16) - 8).unwrap()).collect();
        let packed: Vec<u8> =
            nibbles.as_chunks::<2>().0.iter().map(|[low, high]| (*low as u8 & 15) | ((*high as u8) << 4)).collect();
        let input: Vec<i8> = (0..12i32).map(|i| i8::try_from((i * 53 % 255) - 127).unwrap()).collect();
        let scales: Vec<f64> = (0..8u32).map(|r| 0.001 + f64::from(r) / 997.0).collect();
        let grouped = [0.003, 0.007];
        let sum = |row: &[i8]| row.iter().zip(&input).map(|(w, x)| i64::from(*w) * i64::from(*x)).sum::<i64>();
        let (mut bytes_written, mut nibbles_written) = ([0f32; 8], [0f32; 8]);
        matvec(&weights, &input, &scales, 0.01, &mut bytes_written).unwrap();
        matvec_i4(&packed, &input, Groups { rows: 4, scales: &grouped }, 0.01, &mut nibbles_written).unwrap();
        for row in 0..8 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let (by_bytes, by_nibbles) = (
                (sum(&weights[row * 12..][..12]) as f64 * (scales[row] * 0.01)) as f32,
                (sum(&nibbles[row * 12..][..12]) as f64 * (grouped[row / 4] * 0.01)) as f32,
            );
            assert_eq!((bytes_written[row], nibbles_written[row]), (by_bytes, by_nibbles), "row {row}");
        }
        // The same two prepared, which give the same bits.
        let budget = Budget::new(1 << 20);
        let prepared8 = Matrix::int8(&weights, 12, &scales, &budget).unwrap();
        let prepared4 = Matrix::int4(&packed, 12, Groups { rows: 4, scales: &grouped }, &budget).unwrap();
        let (mut prepared8_written, mut prepared4_written) = ([0f32; 8], [0f32; 8]);
        prepared8.matvec(&input, 0.01, &mut prepared8_written).unwrap();
        prepared4.matvec(&input, 0.01, &mut prepared4_written).unwrap();
        assert_eq!((prepared8_written, prepared4_written), (bytes_written, nibbles_written));
        let mut by_prepared8 = || {
            for _ in 0..CALLS {
                prepared8.matvec(black_box(&input), 0.01, black_box(&mut prepared8_written)).unwrap();
            }
        };
        let mut by_prepared4 = || {
            for _ in 0..CALLS {
                prepared4.matvec(black_box(&input), 0.01, black_box(&mut prepared4_written)).unwrap();
            }
        };
        let mut int8 = || {
            for _ in 0..CALLS {
                matvec(black_box(&weights), black_box(&input), &scales, 0.01, black_box(&mut bytes_written)).unwrap();
            }
        };
        let mut int4 = || {
            for _ in 0..CALLS {
                let groups = Groups { rows: 4, scales: &grouped };
                matvec_i4(black_box(&packed), black_box(&input), groups, 0.01, black_box(&mut nibbles_written))
                    .unwrap();
            }
        };
        let mut making8 = || {
            for _ in 0..CALLS {
                black_box(Matrix::int8(black_box(&weights), 12, &scales, &budget).unwrap());
            }
        };
        let mut making4 = || {
            for _ in 0..CALLS {
                let groups = Groups { rows: 4, scales: &grouped };
                black_box(Matrix::int4(black_box(&packed), 12, groups, &budget).unwrap());
            }
        };
        let rows: [(&str, &mut dyn FnMut()); 6] = [
            ("prepare_int8_8x12", &mut making8),
            ("prepare_int4_8x12", &mut making4),
            ("matvec_int8_8x12", &mut int8),
            ("matvec_int4_8x12", &mut int4),
            ("prepared_int8_8x12", &mut by_prepared8),
            ("prepared_int4_8x12", &mut by_prepared4),
        ];
        for (name, body) in rows {
            let (c, i) = (median(&cycles, CALLS as f64, body), median(&instructions, CALLS as f64, body));
            let before = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed);
            body();
            let allocations = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed) - before;
            println!(
                "{name:<22} cycles={c:<8.0} instructions={i:<8.0} allocations={:.1}",
                allocations as f64 / CALLS as f64
            );
        }
    }
    // A layer's checkpoint, its 12x12 weights and its bias of twelve: written, and read back to the
    // entries it was written from, which is every byte and the hash that is of them.
    {
        use l3i::compute::checkpoint::{self, Entry};
        let kept_weights = bytes_of_floats(&(0..144u8).map(|i| f32::from(i) * 0.25 - 18.0).collect::<Vec<_>>());
        let kept_bias = bytes_of_floats(&(0..12u8).map(|i| 0.5 - f32::from(i)).collect::<Vec<_>>());
        let entries = [
            Entry { name: "weights", rows: 12, cols: 12, bytes: &kept_weights },
            Entry { name: "bias", rows: 1, cols: 12, bytes: &kept_bias },
        ];
        let saved = checkpoint::save(&entries).unwrap();
        let read = checkpoint::load(&saved).unwrap();
        assert_eq!(read.entries(), [entries[1], entries[0]]);
        assert_eq!(read.hash()[..], saved[saved.len() - checkpoint::HASH_BYTES..]);
        let mut save = || {
            for _ in 0..CALLS {
                black_box(checkpoint::save(black_box(&entries)).unwrap());
            }
        };
        let mut load = || {
            for _ in 0..CALLS {
                black_box(checkpoint::load(black_box(&saved)).unwrap());
            }
        };
        let rows: [(&str, &mut dyn FnMut()); 2] =
            [("checkpoint_save_layer", &mut save), ("checkpoint_load_layer", &mut load)];
        for (name, body) in rows {
            let (c, i) = (median(&cycles, CALLS as f64, body), median(&instructions, CALLS as f64, body));
            let before = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed);
            body();
            let allocations = crate::counting_alloc::ALLOCATIONS.load(Ordering::Relaxed) - before;
            println!(
                "{name:<22} cycles={c:<8.0} instructions={i:<8.0} allocations={:.1}",
                allocations as f64 / CALLS as f64
            );
        }
    }
    let runtime = host::runtime().unwrap();
    runtime
        .exec(
            "local s = shared.state
             local function bytes(t) local b = buffer.create(#t * 4) for i, v in t do buffer.writef32(b, (i - 1) * 4, v) end return b end
             s.a, s.o = bytes({1, 2, 3, 4}), buffer.create(16)
             s.o1 = buffer.create(4)
             local x, y = compute.slot(0, 1, 4), compute.slot(1, 1, 4)
             local m, n = compute.slot(0, 2, 2), compute.slot(1, 2, 2)
             s.add, s.sum = x:add(y):compile(), x:sumRows():compile()
             s.chain, s.softmax = x:add(y):relu():compile(), x:softmax():compile()
             s.matmul = m:matmul(n):compile()
             s.t, s.t2 = compute.f32(s.a, 1, 4), compute.f32(s.a, 2, 2)
             local function ramp(count) local t = {} for i = 1, count do t[i] = i * 0.25 - 3.25 end return bytes(t) end
             local function slot(id, rows, cols) return compute.slot(id, rows, cols) end
             local g = { a12 = ramp(12), a48 = ramp(48), a96 = ramp(96), a144 = ramp(144),
               o3 = buffer.create(12), o8 = buffer.create(32), o12 = buffer.create(48), o32 = buffer.create(128), o96 = buffer.create(384) }
             g.add12 = slot(0, 1, 12):add(slot(1, 1, 12)):compile()
             local function both(e) return e:compile(), e:compileFast() end
             g.column, g.columnFast = both(slot(0, 8, 12):matmul(slot(1, 12, 1)))
             g.row, g.rowFast = both(slot(0, 1, 12):matmul(slot(1, 12, 8)))
             g.heads, g.headsFast = both(slot(0, 8, 12):matmul(slot(1, 12, 4)))
             g.dense, g.denseFast = both(slot(0, 8, 12):matmul(slot(1, 12, 12)):add(slot(2, 1, 12)):relu())
             g.sub12 = slot(0, 1, 12):sub(slot(1, 1, 12)):compile()
             -- The same layer as generated Luau, a loop for each step, checked against the kernels.
             g.denseLowered, g.denseInputs = g.dense:native(), { g.a96, g.a144, g.a12 }
             do
              local by_luau, by_kernels = buffer.create(384), buffer.create(384)
              g.denseLowered(g.denseInputs, by_luau)
              g.dense:runInto(by_kernels, g.a96, g.a144, g.a12)
              for i = 0, 95 do assert(buffer.readu32(by_luau, i * 4) == buffer.readu32(by_kernels, i * 4), i) end
             end
             g.where12 = slot(0, 1, 12):where(slot(1, 1, 12), slot(2, 1, 12)):compile()
             g.sigmoid12 = slot(0, 1, 12):sigmoid():compile()
             g.denseSigmoid = slot(0, 8, 12):matmul(slot(1, 12, 12)):add(slot(2, 1, 12)):sigmoid():compile()
             g.softmax96 = slot(0, 8, 12):softmax():compile()
             -- Exponentials as generated Luau: the same bits as the kernels, and those within an ulp of
             -- the value worked in f64, or of 0 where it is under half the least subnormal.
             g.denseSigmoidLowered, g.softmaxLowered = g.denseSigmoid:native(), g.softmax96:native()
             do
              local by_luau, by_kernels, layer = buffer.create(384), buffer.create(384), buffer.create(384)
              g.denseSigmoidLowered(g.denseInputs, by_luau)
              g.denseSigmoid:runInto(by_kernels, g.a96, g.a144, g.a12)
              slot(0, 8, 12):matmul(slot(1, 12, 12)):add(slot(2, 1, 12)):compile():runInto(layer, g.a96, g.a144, g.a12)
              for i = 0, 95 do
               assert(buffer.readu32(by_luau, i * 4) == buffer.readu32(by_kernels, i * 4), `sigmoid lowered {i}: {buffer.readf32(by_luau, i * 4)} {buffer.readf32(by_kernels, i * 4)}`)
               local exact = 1 / (1 + math.exp(-buffer.readf32(layer, i * 4)))
               assert(math.abs(buffer.readf32(by_kernels, i * 4) - exact) <= math.max(2 ^ -23 * exact, 2 ^ -150), `sigmoid bound {i}: {buffer.readf32(by_kernels, i * 4)} {exact}`)
              end
              g.softmaxLowered({ g.a96 }, by_luau)
              g.softmax96:runInto(by_kernels, g.a96)
              for r = 0, 7 do
               local total, greatest = 0, -math.huge
               for c = 0, 11 do greatest = math.max(greatest, buffer.readf32(g.a96, (r * 12 + c) * 4)) end
               for c = 0, 11 do total += math.exp(buffer.readf32(g.a96, (r * 12 + c) * 4) - greatest) end
               for c = 0, 11 do
                local i = r * 12 + c
                assert(buffer.readu32(by_luau, i * 4) == buffer.readu32(by_kernels, i * 4), `softmax lowered {i}`)
                local exact = math.exp(buffer.readf32(g.a96, i * 4) - greatest) / total
                assert(math.abs(buffer.readf32(by_kernels, i * 4) - exact) <= math.max(2 ^ -23 * exact, 2 ^ -150), `softmax bound {i}: {buffer.readf32(by_kernels, i * 4)} {exact}`)
               end
              end
             end
             g.argmax12 = slot(0, 1, 12):argmaxRows():compile()
             g.logSumExp12 = slot(0, 1, 12):logSumExpRows():compile()
             g.top12 = slot(0, 1, 12):topRows(3):compile()
             g.denseArgmax = slot(0, 8, 12):matmul(slot(1, 12, 12)):add(slot(2, 1, 12)):argmaxRows():compile()
             g.picks, g.o144 = bytes({3, 0, 7, 7, 1, 11, 5, 2}), buffer.create(576)
             g.gather12 = slot(0, 12, 12):gather(slot(1, 8, 1)):compile()
             g.scatter12 = slot(0, 8, 12):scatterAdd(slot(1, 8, 1), 12):compile()
             g.gatherDense = slot(0, 12, 12):gather(slot(1, 8, 1)):matmul(slot(2, 12, 12)):add(slot(3, 1, 12)):relu():compile()
             g.a128, g.b128, g.o128 = ramp(128), ramp(128), buffer.create(512)
             g.each8 = slot(0, 32, 4):matmulEach(slot(1, 32, 4), 8):compile()
             g.one4 = slot(0, 4, 4):matmul(slot(1, 4, 4)):compile()
             g.a16, g.o16 = ramp(16), buffer.create(64)
             g.nearest = slot(0, 8, 12):squaredDistances(slot(1, 4, 12)):argminRows():compile()
             local product = slot(0, 8, 12):matmul(slot(1, 12, 12))
             local layer = product:add(slot(2, 1, 12))
             g.denseBoth = compute.compile(layer, layer:argmaxRows())
             g.denseThree = compute.compile(product, layer, layer:argmaxRows())
             g.layer, g.p96 = layer:compile(), buffer.create(384)
             local function small(count, by, over) local t = {} for i = 0, count - 1 do t[i + 1] = ((i * by % 23) - 11) / over end return bytes(t) end
             local classes = {} for i = 1, 96 do classes[i] = 0 end
             for example = 0, 7 do classes[example * 12 + example * 5 % 12 + 1] = 1 end
             g.small96, g.classes, g.small144, g.small12 = small(96, 37, 16), bytes(classes), small(144, 29, 32), small(12, 31, 32)
             g.o4, g.n144, g.n12 = buffer.create(4), buffer.create(576), buffer.create(48)
             local gx, gt, gw, gb = slot(0, 8, 12), slot(1, 8, 12), slot(2, 12, 12), slot(3, 1, 12)
             local scores = gx:matmul(gw):add(gb)
             local loss = scores:logSumExpRows():sub(gt:mul(scores):sumRows()):transpose():meanRows()
             local sw, sb = loss:gradient(gw, gb)
             g.descent = compute.compile(loss, gw:sub(sw:scale(0.1)), gb:sub(sb:scale(0.1)))
             g.z144, g.z12, g.three = buffer.create(576), buffer.create(48), bytes({3})
             g.m144, g.s144, g.m12, g.s12 = buffer.create(576), buffer.create(576), buffer.create(48), buffer.create(48)
             local number, pace = slot(8, 1, 1), compute.constant(0.01)
             local entropy = gx:matmul(gw):add(gb):crossEntropy(gt)
             local ew, eb = entropy:gradient(gw, gb)
             local aw, amw, asw = gw:adamw(ew, slot(4, 12, 12), slot(5, 12, 12), number, pace)
             local ab, amb, asb = gb:adamw(eb, slot(6, 1, 12), slot(7, 1, 12), number, pace)
             g.adam = compute.compile(entropy, aw, amw, asw, ab, amb, asb)
             g.held = { weights = compute.f32(g.small144, 12, 12), bias = compute.f32(g.small12, 1, 12) }
             g.saved = compute.save(g.held)
             g.q8, g.q4, g.qx, g.qs, g.qg, g.q8out = buffer.create(96), buffer.create(48), buffer.create(12), buffer.create(64), buffer.create(16), buffer.create(32)
             for i = 0, 95 do buffer.writei8(g.q8, i, (i * 37) % 255 - 127) end
             for i = 0, 47 do buffer.writeu8(g.q4, i, (i * 29) % 256) end
             for i = 0, 11 do buffer.writei8(g.qx, i, (i * 53) % 255 - 127) end
             for r = 0, 7 do buffer.writef64(g.qs, r * 8, 0.001 + r / 997) end
             buffer.writef64(g.qg, 0, 0.003) buffer.writef64(g.qg, 8, 0.007)
             g.p8, g.p4 = compute.prepareInt8(g.q8, 12, g.qs), compute.prepareInt4(g.q4, 12, g.qg, 4)
             g.samples, g.bins, g.levels = buffer.create(4096), buffer.create(513 * 8), buffer.create(513 * 4)
             for t = 0, 1023 do buffer.writef32(g.samples, t * 4, math.sin(t * 0.37) * 0.5) end
             s.g = g",
        )
        .unwrap();
    println!("# per call, from JSL, including the interpreter's loop");
    let loop_of = |call: &str| {
        format!(
            "local s = shared.state local a, o, o1, t, t2 = s.a, s.o, s.o1, s.t, s.t2 local add, sum, chain, softmax, matmul = s.add, s.sum, s.chain, s.softmax, s.matmul local noop = testing.noop local g = s.g local a12, a48, a96, a144, o8, o12, o32, o96 = g.a12, g.a48, g.a96, g.a144, g.o8, g.o12, g.o32, g.o96 local add12, column, row, heads, dense, columnFast, rowFast, headsFast, denseFast = g.add12, g.column, g.row, g.heads, g.dense, g.columnFast, g.rowFast, g.headsFast, g.denseFast local sub12, where12, sigmoid12, denseSigmoid = g.sub12, g.where12, g.sigmoid12, g.denseSigmoid local argmax12, logSumExp12, top12, denseArgmax, o3 = g.argmax12, g.logSumExp12, g.top12, g.denseArgmax, g.o3 local picks, o144, gather12, scatter12, gatherDense = g.picks, g.o144, g.gather12, g.scatter12, g.gatherDense local a128, b128, o128, each8, one4, a16, o16, nearest = g.a128, g.b128, g.o128, g.each8, g.one4, g.a16, g.o16, g.nearest local denseBoth, denseThree, layer, p96 = g.denseBoth, g.denseThree, g.layer, g.p96 local descent, o4, n144, n12, small96, classes, small144, small12 = g.descent, g.o4, g.n144, g.n12, g.small96, g.classes, g.small144, g.small12 local adam, z144, z12, three, m144, s144, m12, s12 = g.adam, g.z144, g.z12, g.three, g.m144, g.s144, g.m12, g.s12 for _ = 1, {CALLS} do {call} end"
        )
    };
    for (name, call) in [
        ("empty_loop", ""),
        ("native_noop", "noop()"),
        ("method 0 args", "sum:probe0()"),
        ("method 1 buffer", "sum:probe1(o)"),
        ("method 1+call", "sum:probeCall(o)"),
        ("method 4 opts", "sum:probeOptional(o, a)"),
        ("method 4+rest", "sum:probeRest(o, a)"),
        ("add runInto", "add:runInto(o, a, a)"),
        ("chain runInto", "chain:runInto(o, a, a)"),
        ("sum runInto", "sum:runInto(o1, a)"),
        ("softmax runInto", "softmax:runInto(o, a)"),
        ("matmul runInto", "matmul:runInto(o, a, a)"),
        ("add run+tensor", "add:run(t, t)"),
        ("add 1x12 runInto", "add12:runInto(o12, a12, a12)"),
        ("8x12x1 runInto", "column:runInto(o8, a96, a12)"),
        ("1x12x8 runInto", "row:runInto(o8, a12, a96)"),
        ("8x12x4 runInto", "heads:runInto(o32, a96, a48)"),
        ("dense 8x12x12", "dense:runInto(o96, a96, a144, a12)"),
        ("dense 8x12x12 lowered", "g.denseLowered(g.denseInputs, o96)"),
        ("8x12x1 fast", "columnFast:runInto(o8, a96, a12)"),
        ("1x12x8 fast", "rowFast:runInto(o8, a12, a96)"),
        ("8x12x4 fast", "headsFast:runInto(o32, a96, a48)"),
        ("dense 8x12x12 fast", "denseFast:runInto(o96, a96, a144, a12)"),
        ("sub 1x12 runInto", "sub12:runInto(o12, a12, a12)"),
        ("where 1x12 runInto", "where12:runInto(o12, a12, a12, a12)"),
        ("sigmoid 1x12 runInto", "sigmoid12:runInto(o12, a12)"),
        ("dense sigmoid 8x12x12", "denseSigmoid:runInto(o96, a96, a144, a12)"),
        ("dense sigmoid lowered", "g.denseSigmoidLowered(g.denseInputs, o96)"),
        ("softmax 8x12 runInto", "g.softmax96:runInto(o96, a96)"),
        ("softmax 8x12 lowered", "g.softmaxLowered({ g.a96 }, o96)"),
        ("argmax 1x12 runInto", "argmax12:runInto(o1, a12)"),
        ("logSumExp 1x12 runInto", "logSumExp12:runInto(o1, a12)"),
        ("top3 1x12 runInto", "top12:runInto(o3, a12)"),
        ("dense argmax 8x12x12", "denseArgmax:runInto(o8, a96, a144, a12)"),
        ("gather 8x12 runInto", "gather12:runInto(o96, a144, picks)"),
        ("scatterAdd 8x12 runInto", "scatter12:runInto(o144, a96, picks)"),
        ("gather dense 8x12x12", "gatherDense:runInto(o96, a144, picks, a144, a12)"),
        ("matmul 4x4x4 runInto", "one4:runInto(o16, a16, a16)"),
        ("matmulEach 8 of 4x4x4", "each8:runInto(o128, a128, b128)"),
        ("nearest of 4x12 to 8x12", "nearest:runInto(o8, a96, a48)"),
        ("biased 8x12x12", "layer:runInto(o96, a96, a144, a12)"),
        ("dense and argmax 8x12x12", "denseBoth:runInto(o96, o8, a96, a144, a12)"),
        ("product dense argmax", "denseThree:runInto(p96, o96, o8, a96, a144, a12)"),
        ("descent step 8x12x12", "descent:runInto(o4, n144, n12, small96, classes, small144, small12)"),
        ("uniform 96", "compute.uniform(o96, 7, 3)"),
        ("rfft 1024", "compute.rfft(g.bins, g.samples)"),
        ("magnitudes 513", "compute.magnitudes(g.levels, g.bins)"),
        ("matvecInt8 8x12", "compute.matvecInt8(g.q8out, g.q8, g.qx, g.qs, 0.01)"),
        ("matvecInt4 8x12", "compute.matvecInt4(g.q8out, g.q4, g.qx, g.qg, 4, 0.01)"),
        ("prepared int8 8x12", "g.p8:matvecInto(g.q8out, g.qx, 0.01)"),
        ("prepared int4 8x12", "g.p4:matvecInto(g.q8out, g.qx, 0.01)"),
        ("save layer", "compute.save(g.held)"),
        ("load layer", "compute.load(g.saved)"),
        ("normal 96", "compute.normal(o96, 7, 3)"),
        (
            "adamw step 8x12x12",
            "adam:runInto(o4, n144, m144, s144, n12, m12, s12, small96, classes, small144, small12, z144, z144, z12, z12, three)",
        ),
    ] {
        let source = loop_of(call);
        let mut body = || runtime.exec(&source).unwrap();
        let (c, i) = (median(&cycles, CALLS as f64, &mut body), median(&instructions, CALLS as f64, &mut body));
        println!("{name:<22} cycles={c:<8.0} instructions={i:<8.0}");
    }
}

#[cfg(target_os = "linux")]
fn bytes_of_floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
