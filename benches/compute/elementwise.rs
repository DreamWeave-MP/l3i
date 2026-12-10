//! Elementwise programs against handwritten AVX2 loops over the same data: what one loop holding the
//! whole graph in registers costs, which is the ceiling for any executor on this machine.
//! Cycles on one thread, from the CPU's counter. The fused loops compute the same bits as `Numeric::Fast`.
#![allow(clippy::cast_precision_loss)]
use crate::counter::{Counter, PERF_COUNT_HW_CPU_CYCLES, PERF_TYPE_HARDWARE};
use l3i::compute::{Budget, Domain, Expr, Limits, Numeric, Shape, Tensor};
use std::hint::black_box;

const COEFFICIENTS: [f32; 8] = [0.3, -0.7, 0.11, 0.5, -0.25, 0.9, 0.13, 0.37];

/// Reports the lowest cycles a run of `body` took, over enough repetitions to count.
fn report(label: &str, elements: usize, mut body: impl FnMut()) {
    let repetitions = ((1 << 21) / elements).max(2);
    let Some(counter) = Counter::open(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES) else {
        println!("{label} cycles=unavailable");
        return;
    };
    let mut counts: Vec<u64> = (0..21)
        .map(|_| {
            counter.measure(&mut || {
                for _ in 0..repetitions {
                    body();
                }
            })
        })
        .collect();
    counts.sort_unstable();
    let cycles = |count: u64| count as f64 / repetitions as f64;
    let (least, median) = (cycles(counts[0]), cycles(counts[10]));
    println!("{label} cycles={least:.0} median={median:.0} per_element={:.3}", least / elements as f64);
}

pub fn main() {
    let domain = Domain::with_limits(256, 256, Limits { elements: 1 << 24, work: 1 << 34 });
    let budget = Budget::new(1 << 28);
    for elements in [16usize, 64, 256, 1000, 4096, 16_384, 65_536, 1 << 20] {
        println!("elements={elements}");
        let shape = Shape::Matrix(1, elements);
        let operand =
            |seed: f32| -> Vec<f32> { (0..elements).map(|i| (i % 251) as f32 * 0.008 * seed - 1.0).collect() };
        let (x, y) = (operand(1.0), operand(0.7));
        let tensor = |values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
            Tensor::import(&bytes, shape, &budget).unwrap()
        };
        let (tx, ty) = (tensor(&x), tensor(&y));
        let (ex, ey) = (Expr::slot(0, shape, domain.clone()).unwrap(), Expr::slot(1, shape, domain.clone()).unwrap());
        let constant = |value: f32| Expr::constant(value, domain.clone()).unwrap();
        let mut horner = ex.mul(&constant(0.37)).unwrap().add(&ey).unwrap();
        for coefficient in COEFFICIENTS {
            horner = horner.mul(&ex).unwrap().add(&constant(coefficient)).unwrap();
        }
        let mut chain = ex.add(&ey).unwrap();
        for step in 0..5 {
            let other = if step % 2 == 0 { &ex } else { &ey };
            chain = chain.mul(&constant(0.3)).unwrap().add(other).unwrap().relu().unwrap();
        }
        let shared = ex.mul(&constant(0.3)).unwrap().add(&ey).unwrap().relu().unwrap();
        let residual =
            shared.mul(&shared).unwrap().add(&shared.mul(&ey).unwrap()).unwrap().add(&ex).unwrap().relu().unwrap();
        let mut out = vec![0u8; elements * 4];
        for (name, graph) in [("horner", &horner), ("chain16", &chain), ("residual", &residual)] {
            for numeric in [Numeric::Strict, Numeric::Fast] {
                let program = graph.compile_with(numeric).unwrap();
                let views = [tx.borrow(), ty.borrow()];
                report(&format!("{name}_{numeric:?}"), elements, || {
                    program.run_into(black_box(&views), black_box(&mut out), &budget).unwrap();
                });
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                let mut floats = vec![0.0f32; elements];
                let body = match name {
                    "horner" => ceiling::horner,
                    "chain16" => ceiling::chain,
                    _ => ceiling::residual,
                };
                // SAFETY: the host has the features, as just checked.
                report(&format!("{name}_ceiling"), elements, || unsafe {
                    body(black_box(&x), black_box(&y), black_box(&mut floats));
                });
            }
        }
    }
}

/// The compiler's best loop for the whole graph, which it unrolls and keeps in registers.
#[cfg(target_arch = "x86_64")]
mod ceiling {
    use super::COEFFICIENTS;
    fn relu(value: f32) -> f32 {
        if value > 0.0 { value } else { 0.0 }
    }
    #[target_feature(enable = "avx2,fma")]
    pub fn horner(x: &[f32], y: &[f32], out: &mut [f32]) {
        for ((x, y), out) in x.iter().zip(y).zip(out) {
            let mut v = x.mul_add(0.37, *y);
            for coefficient in COEFFICIENTS {
                v = v.mul_add(*x, coefficient);
            }
            *out = v;
        }
    }
    #[target_feature(enable = "avx2,fma")]
    pub fn chain(x: &[f32], y: &[f32], out: &mut [f32]) {
        for ((x, y), out) in x.iter().zip(y).zip(out) {
            let mut v = x + y;
            for step in 0..5 {
                v = relu(v.mul_add(0.3, if step % 2 == 0 { *x } else { *y }));
            }
            *out = v;
        }
    }
    #[target_feature(enable = "avx2,fma")]
    pub fn residual(x: &[f32], y: &[f32], out: &mut [f32]) {
        for ((x, y), out) in x.iter().zip(y).zip(out) {
            let v = relu(x.mul_add(0.3, *y));
            *out = relu(v.mul_add(v, v * y) + x);
        }
    }
}
