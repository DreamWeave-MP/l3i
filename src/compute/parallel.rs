//! Sharing a run among a host's workers changes how fast it is and nothing else.
#![allow(clippy::many_single_char_names, clippy::cast_precision_loss)]
use super::adversarial::{bytes_of, laid_out};
use crate::compute::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One scoped thread per task, as simple a host as there can be.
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
/// Runs tasks backward on one thread, to show order can't matter.
#[derive(Debug)]
pub(crate) struct Backward(pub(crate) usize);
impl Executor for Backward {
    fn workers(&self) -> usize {
        self.0
    }
    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        for index in (0..tasks).rev() {
            task(index);
        }
    }
}
#[derive(Debug)]
struct Careless(usize);
impl Executor for Careless {
    fn workers(&self) -> usize {
        self.0
    }
    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        for index in 1..tasks {
            task(index);
        }
    }
}
/// Runs each task twice, which a host shouldn't, and asks for tasks that don't exist.
#[derive(Debug)]
struct Overeager;
impl Executor for Overeager {
    fn workers(&self) -> usize {
        8
    }
    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        for index in 0..tasks + 3 {
            task(index);
            task(index);
        }
    }
}
#[derive(Debug)]
struct Counting(AtomicUsize, usize);
impl Executor for Counting {
    fn workers(&self) -> usize {
        self.1
    }
    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        self.0.fetch_add(tasks, Ordering::Relaxed);
        for index in 0..tasks {
            task(index);
        }
    }
}

fn limits() -> Limits {
    Limits { elements: 1 << 24, work: 1 << 36 }
}
fn values(count: usize, seed: f32) -> Vec<f32> {
    (0..count).map(|i| ((i * 7 + 3) % 113) as f32 * 0.037 * seed - 1.9).collect()
}

/// Products big enough to share, either side of every split, in both modes and with weights packed
/// either way: bit-identical to one thread, in any task order.
#[test]
fn a_product_shared_among_workers_matches_one_thread_to_the_bit() {
    let domain = Domain::with_limits(64, 64, limits());
    let budget = Budget::with_elements(1 << 30, 1 << 24);
    for (m, k, n) in [
        // Wide enough to be shared by columns. In the first, four workers would leave one column over.
        (50, 300, 145),
        (100, 300, 400),
        (50, 260, 519),
        (2, 700, 1001),
        (7, 513, 600),
        (200, 200, 200),
        (40, 257, 150),
        (200, 128, 128),
        (97, 300, 80),
        (48, 400, 256),
        (49, 400, 256),
        (513, 70, 64),
        (300, 2000, 8),
        (5000, 512, 1),
    ] {
        let (a, b) = (values(m * k, 1.0), values(k * n, 0.7));
        let (shape_a, shape_b) = (Shape::Matrix(m, k), Shape::Matrix(k, n));
        let ta = Tensor::import(&bytes_of(&a), shape_a, &budget).unwrap();
        let tb = Tensor::import(&bytes_of(&b), shape_b, &budget).unwrap();
        let graph = Expr::slot(0, shape_a, domain.clone())
            .unwrap()
            .matmul(&Expr::slot(1, shape_b, domain.clone()).unwrap())
            .unwrap();
        let weights = [
            (ta.clone(), tb.clone()),
            (ta.clone(), tb.prepare_right(&budget).unwrap()),
            (ta.prepare_left(&budget).unwrap(), tb.clone()),
        ];
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = graph.compile_with(numeric).unwrap();
            for (left, right) in &weights {
                let views = [left.borrow(), right.borrow()];
                let mut want = vec![0u8; m * n * 4];
                program.run_into(&views, &mut want, &budget).unwrap();
                for executor in [&Threads(4) as &dyn Executor, &Backward(3), &Backward(64)] {
                    let mut out = vec![0xa5u8; m * n * 4];
                    program.run_into_parallel(&views, &mut out, &budget, executor).unwrap();
                    assert!(out == want, "{m}x{k}x{n} {numeric:?} {executor:?}");
                }
            }
        }
    }
}

#[test]
fn elementwise_work_shared_among_workers_matches_one_thread_to_the_bit() {
    let domain = Domain::with_limits(64, 64, limits());
    let budget = Budget::with_elements(1 << 30, 1 << 24);
    for (rows, cols) in [(1usize, 400_000usize), (800, 800), (513, 1023)] {
        let shape = Shape::Matrix(rows, cols);
        let count = rows * cols;
        let (x, y) = (values(count, 1.0), values(count, 0.3));
        let plain = laid_out(&x, rows, cols, 1, false);
        let walked = laid_out(&y, rows, cols, 2, true);
        let (p, q) = (Expr::slot(0, shape, domain.clone()).unwrap(), Expr::slot(1, shape, domain.clone()).unwrap());
        let half = Expr::constant(0.5, domain.clone()).unwrap();
        let graph = p.mul(&half).unwrap().add(&q).unwrap().relu().unwrap().mul(&p).unwrap().add(&q).unwrap();
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = graph.compile_with(numeric).unwrap();
            let views = [plain.borrow(), walked.borrow()];
            let mut want = vec![0u8; count * 4];
            program.run_into(&views, &mut want, &budget).unwrap();
            for executor in [&Threads(4) as &dyn Executor, &Backward(7)] {
                let mut out = vec![0xa5u8; count * 4];
                program.run_into_parallel(&views, &mut out, &budget, executor).unwrap();
                assert!(out == want, "{rows}x{cols} {numeric:?} {executor:?}");
            }
        }
    }
}

/// Small work never reaches the workers, so a host's scheduling costs it nothing.
#[test]
fn work_too_small_to_share_stays_on_the_calling_thread() {
    let domain = Domain::new(64, 64);
    let budget = Budget::new(1 << 24);
    let executor = Counting(AtomicUsize::new(0), 8);
    let shape = Shape::Matrix(64, 64);
    let tensor = Tensor::import(&bytes_of(&values(64 * 64, 1.0)), shape, &budget).unwrap();
    let slot = Expr::slot(0, shape, domain).unwrap();
    for program in [slot.matmul(&slot).unwrap().compile().unwrap(), slot.add(&slot).unwrap().compile().unwrap()] {
        let mut out = vec![0u8; 64 * 64 * 4];
        program.run_into_parallel(&[tensor.borrow()], &mut out, &budget, &executor).unwrap();
    }
    assert_eq!(executor.0.load(Ordering::Relaxed), 0);
    // One worker is no sharing either, however large the product.
    let large = Budget::with_elements(1 << 28, 1 << 24);
    let domain = Domain::with_limits(64, 64, limits());
    let shape = Shape::Matrix(256, 256);
    let tensor = Tensor::import(&bytes_of(&values(256 * 256, 1.0)), shape, &large).unwrap();
    let slot = Expr::slot(0, shape, domain).unwrap();
    let program = slot.matmul(&slot).unwrap().compile().unwrap();
    let mut out = vec![0u8; 256 * 256 * 4];
    let one = Counting(AtomicUsize::new(0), 1);
    program.run_into_parallel(&[tensor.borrow()], &mut out, &large, &one).unwrap();
    assert_eq!(one.0.load(Ordering::Relaxed), 0);
    let two = Counting(AtomicUsize::new(0), 2);
    program.run_into_parallel(&[tensor.borrow()], &mut out, &large, &two).unwrap();
    assert_eq!(two.0.load(Ordering::Relaxed), 4, "large enough, and it does share: two pack and two multiply");
}

/// A product just short of the sharing threshold stays on the calling thread, and one just past it is
/// shared among every worker that gets a quarter million multiply-adds, not one per half million.
#[test]
fn a_shared_product_gives_every_worker_a_quarter_million_multiply_adds() {
    /// The most tasks any one call asked for: the workers sharing the product. Where the kernels pack
    /// `b` first, as without the explicit ones, that is a call of its own.
    #[derive(Debug)]
    struct Widest(AtomicUsize);
    impl Executor for Widest {
        fn workers(&self) -> usize {
            8
        }
        fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
            self.0.fetch_max(tasks, Ordering::Relaxed);
            for index in 0..tasks {
                task(index);
            }
        }
    }
    let budget = Budget::with_elements(1 << 28, 1 << 24);
    let workers = |side: usize| {
        let shape = Shape::Matrix(side, side);
        let tensor = Tensor::import(&bytes_of(&values(side * side, 1.0)), shape, &budget).unwrap();
        let slot = Expr::slot(0, shape, Domain::with_limits(64, 64, limits())).unwrap();
        let program = slot.matmul(&slot).unwrap().compile().unwrap();
        let mut out = vec![0u8; side * side * 4];
        let executor = Widest(AtomicUsize::new(0));
        program.run_into_parallel(&[tensor.borrow()], &mut out, &budget, &executor).unwrap();
        executor.0.load(Ordering::Relaxed)
    };
    // 100 cubed is just short of 1 << 20; 104 cubed is past it, and four workers' worth.
    assert_eq!(workers(100), 0);
    assert_eq!(workers(104), 4);
    assert_eq!(workers(128), 8);
}

/// A program that is one formula and nothing else still shares its work, once it is large enough.
#[test]
fn a_large_lone_formula_is_shared() {
    let budget = Budget::with_elements(1 << 28, 1 << 24);
    let shape = Shape::Matrix(512, 512);
    let tensor = Tensor::import(&bytes_of(&values(512 * 512, 1.0)), shape, &budget).unwrap();
    let slot = Expr::slot(0, shape, Domain::with_limits(64, 64, limits())).unwrap();
    let program = slot.add(&slot).unwrap().compile().unwrap();
    let mut out = vec![0u8; 512 * 512 * 4];
    let two = Counting(AtomicUsize::new(0), 2);
    program.run_into_parallel(&[tensor.borrow()], &mut out, &budget, &two).unwrap();
    assert_eq!(two.0.load(Ordering::Relaxed), 2);
}

/// A formula offered workers it doesn't use is charged the scratch it is charged without them.
#[test]
fn a_formula_is_charged_the_same_with_or_without_workers() {
    let shape = Shape::Matrix(64, 64);
    let setup = Budget::new(1 << 24);
    let tensor = Tensor::import(&bytes_of(&values(64 * 64, 1.0)), shape, &setup).unwrap();
    let slot = Expr::slot(0, shape, Domain::new(64, 64)).unwrap();
    // Read twice, so it has to be kept between loops.
    let sum = slot.add(&slot).unwrap();
    let program = sum.mul(&sum).unwrap().compile().unwrap();
    let mut out = vec![0u8; 64 * 64 * 4];
    let (alone, offered) = (Budget::new(1 << 24), Budget::new(1 << 24));
    program.run_into(&[tensor.borrow()], &mut out, &alone).unwrap();
    let executor = Counting(AtomicUsize::new(0), 1);
    program.run_into_parallel(&[tensor.borrow()], &mut out, &offered, &executor).unwrap();
    assert!(alone.peak() > 0);
    assert_eq!(offered.peak(), alone.peak());
}

/// A product two or more workers share, its operands, and the size of its output.
fn shareable((m, k, n): (usize, usize, usize)) -> (Program, [Tensor; 2], Arc<Budget>, usize) {
    let domain = Domain::with_limits(64, 64, limits());
    let budget = Budget::with_elements(1 << 28, 1 << 24);
    let operand =
        |rows, cols| Tensor::import(&bytes_of(&values(rows * cols, 1.0)), Shape::Matrix(rows, cols), &budget).unwrap();
    let slot = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let program = slot(0, m, k).matmul(&slot(1, k, n)).unwrap().compile().unwrap();
    (program, [operand(m, k), operand(k, n)], budget.clone(), m * n * 4)
}
/// Workers pack `b` together first, unless each of them has so many rows that it packs for itself.
const TOGETHER: (usize, usize, usize) = (256, 256, 256);
const APART: (usize, usize, usize) = (2100, 64, 200);
/// Wide, so that each worker takes columns.
const COLUMNS: (usize, usize, usize) = (40, 300, 400);

/// Every worker's scratch is under its charge and in hand before anything is written, so failing on
/// the last worker's still leaves the output alone.
#[test]
fn a_refused_worker_leaves_the_output_untouched() {
    refuse_each_request(TOGETHER, &Backward(8));
    refuse_each_request(APART, &Backward(2));
    refuse_each_request(COLUMNS, &Backward(4));
}
fn refuse_each_request(shape: (usize, usize, usize), executor: &Backward) {
    let (program, tensors, _, size) = shareable(shape);
    let view = tensors.each_ref().map(Tensor::borrow);
    let mut want = vec![0u8; size];
    let room = Budget::new(1 << 26);
    program.run_into_parallel(&view, &mut want, &room, executor).unwrap();
    let peak = room.peak();
    assert!(peak > 0);
    for limit in (0..peak).step_by(peak / 64) {
        let budget = Budget::new(limit);
        let mut out = vec![0x5au8; want.len()];
        assert!(program.run_into_parallel(&view, &mut out, &budget, executor).is_err(), "{limit} of {peak}");
        assert!(out.iter().all(|byte| *byte == 0x5a), "{limit} of {peak}: wrote before failing");
        assert_eq!(budget.used(), 0);
    }
    for fail_at in 0..8 {
        let budget = Budget::new(1 << 26);
        let mut out = vec![0x5au8; want.len()];
        let mut seen = 0;
        let result = with_allocation_hook(
            |_| {
                seen += 1;
                seen - 1 != fail_at
            },
            || program.run_into_parallel(&view, &mut out, &budget, executor),
        );
        assert_eq!(budget.used(), 0);
        if result.is_err() {
            assert!(out.iter().all(|byte| *byte == 0x5a), "request {fail_at}: wrote before failing");
        } else {
            assert_eq!(out, want);
        }
    }
    let budget = Budget::new(peak);
    let mut out = vec![0u8; want.len()];
    program.run_into_parallel(&view, &mut out, &budget, executor).unwrap();
    assert!(out == want, "the peak is enough");
}

/// The one error that doesn't leave the output alone, which is why the promise names it: the host broke
/// its contract, and the other tasks have written their shares. It's still an error, and nothing else
/// is left behind, so the same call on a host that behaves gives the right answer in the same output.
#[test]
fn a_host_that_skips_a_task_gets_an_error_and_one_that_repeats_gets_the_answer() {
    let (program, tensors, budget, size) = shareable(APART);
    let view = tensors.each_ref().map(Tensor::borrow);
    let before = budget.used();
    let mut want = vec![0u8; size];
    program.run_into(&view, &mut want, &budget).unwrap();
    let mut out = vec![0x5au8; size];
    let message = program.run_into_parallel(&view, &mut out, &budget, &Careless(2)).unwrap_err();
    assert!(message.to_string().contains("skipped a task"), "{message}");
    assert_eq!(budget.used(), before, "a skipped task keeps no charge");
    assert!(out.iter().any(|byte| *byte != 0x5a), "the tasks that ran wrote their shares, as documented");
    assert!(out.contains(&0x5a), "the skipped task's share was not written");
    program.run_into_parallel(&view, &mut out, &budget, &Backward(2)).unwrap();
    assert!(out == want, "nothing lingers from the broken attempt");
    program.run_into_parallel(&view, &mut out, &budget, &Overeager).unwrap();
    assert!(out == want, "tasks run twice and tasks past the last change nothing");

    // A product that needs no scratch, its weights packed ahead of time, notices as well.
    let prepared = tensors[1].prepare_right(&budget).unwrap();
    let message = program
        .run_into_parallel(&[tensors[0].borrow(), prepared.borrow()], &mut out, &budget, &Careless(2))
        .unwrap_err();
    assert!(message.to_string().contains("skipped a task"), "{message}");

    // Where the workers pack `b` together first, a task skipped there writes no output.
    let (program, tensors, budget, size) = shareable(TOGETHER);
    let view = tensors.each_ref().map(Tensor::borrow);
    let before = budget.used();
    let mut want = vec![0u8; size];
    program.run_into(&view, &mut want, &budget).unwrap();
    let mut out = vec![0x5au8; size];
    let message = program.run_into_parallel(&view, &mut out, &budget, &Careless(8)).unwrap_err();
    assert!(message.to_string().contains("skipped a task"), "{message}");
    assert_eq!(budget.used(), before, "a skipped task keeps no charge");
    assert!(out.iter().all(|byte| *byte == 0x5a), "a packing that wasn't finished was used");
    program.run_into_parallel(&view, &mut out, &budget, &Backward(8)).unwrap();
    assert!(out == want, "nothing lingers from the packing that was not finished");
}

/// The packing every worker reads is divided into shares that cover it exactly, at any number of them.
#[test]
fn shares_of_a_packing_make_up_the_whole_packing() {
    use crate::compute::kernels::{packing_shares, prepare_right, prepare_right_share, prepared_right_elements};
    for (k, n) in [(1, 2), (5, 17), (255, 96), (256, 97), (257, 200), (300, 300), (513, 33), (700, 64)] {
        let bytes = bytes_of(&values(k * n, 0.7));
        let b = bytes.as_chunks::<4>().0;
        let mut want = vec![[0x5a; 4]; prepared_right_elements(k, n)];
        prepare_right(b, k, n, &mut want);
        for workers in [1, 2, 3, 7, 8, 64, 1000] {
            let shares = packing_shares(k, n, workers);
            assert!(shares.len() <= workers && shares.iter().all(|(_, elements)| *elements > 0));
            // The same fill, because neither packing writes the lanes past the last column.
            let mut got = vec![[0x5a; 4]; want.len()];
            let mut rest = &mut got[..];
            for (block, elements) in shares {
                let (piece, after) = rest.split_at_mut(elements);
                prepare_right_share(b, k, n, block, piece);
                rest = after;
            }
            assert!(rest.is_empty(), "{k}x{n} among {workers}");
            assert!(got == want, "{k}x{n} among {workers}");
        }
    }
}

/// A program with no stage large enough to share runs as it does with no workers lent, by the route it
/// keeps where it keeps one, and asks the executor for nothing. From the first size that is shared, it
/// is: the same bits either way.
#[test]
fn a_lent_executor_is_asked_nothing_by_a_program_too_small_to_share() {
    let domain = Domain::with_limits(64, 64, limits());
    let slot = |id, rows, cols| Expr::slot(id, Shape::Matrix(rows, cols), domain.clone()).unwrap();
    let sum = |rows, cols| slot(0, rows, cols).add(&slot(1, rows, cols)).unwrap();
    let product = |m, k, n| slot(0, m, k).matmul(&slot(1, k, n)).unwrap();
    let layer = product(8, 12, 12).add(&slot(2, 1, 12)).unwrap().relu().unwrap();
    // Each program, its inputs' shapes and whether any of it is shared.
    let cases = [
        ("a layer", layer, vec![(8, 12), (12, 12), (1, 12)], false),
        ("a sum", sum(1, 4), vec![(1, 4), (1, 4)], false),
        ("a column", product(8, 12, 1), vec![(8, 12), (12, 1)], false),
        ("a softmax", slot(0, 4, 4).softmax().unwrap(), vec![(4, 4)], false),
        ("the most elements not shared", sum(1, (1 << 18) - 1), vec![(1, (1 << 18) - 1); 2], false),
        ("the fewest elements shared", sum(512, 512), vec![(512, 512); 2], true),
        ("the most multiply-adds not shared", product(63, 128, 128), vec![(63, 128), (128, 128)], false),
        ("the fewest multiply-adds shared", product(64, 128, 128), vec![(64, 128), (128, 128)], true),
    ];
    let storage = Budget::with_elements(1 << 30, 1 << 24);
    for (name, graph, shapes, shared) in cases {
        let inputs: Vec<Tensor> = shapes
            .iter()
            .zip([1.0, 0.7, 0.3])
            .map(|((rows, cols), seed)| {
                Tensor::import(&bytes_of(&values(rows * cols, seed)), Shape::Matrix(*rows, *cols), &storage).unwrap()
            })
            .collect();
        let views: Vec<View<'_>> = inputs.iter().map(Tensor::borrow).collect();
        for numeric in [Numeric::Strict, Numeric::Fast] {
            let program = graph.compile_with(numeric).unwrap();
            let label = format!("{name} {numeric:?}");
            let size = program.output_shape().elements().unwrap() * 4;
            let alone = Budget::with_elements(1 << 30, 1 << 24);
            let mut want = vec![0u8; size];
            program.run_into(&views, &mut want, &alone).unwrap();
            let (lent, executor) = (Budget::with_elements(1 << 30, 1 << 24), Counting(AtomicUsize::new(0), 8));
            let mut out = vec![0xa5u8; size];
            program.run_into_parallel(&views, &mut out, &lent, &executor).unwrap();
            assert!(out == want, "{label}");
            let tasks = executor.0.swap(0, Ordering::Relaxed);
            assert_eq!(tasks > 0, shared, "{label}: {tasks} tasks");
            if !shared {
                // One thread's way to the allocation: the general path makes a layer's temporaries.
                assert_eq!((lent.allocations(), lent.peak()), (alone.allocations(), alone.peak()), "{label}");
            }
            let refs: Vec<&Tensor> = inputs.iter().collect();
            let (before, by_one) = (lent.allocations(), alone.allocations());
            let made = program.run_parallel(&refs, &lent, &executor).unwrap();
            assert_eq!(made.readback().unwrap(), want, "{label} into a new tensor");
            assert_eq!(executor.0.load(Ordering::Relaxed) > 0, shared, "{label} into a new tensor");
            if !shared {
                drop(program.run(&refs, &alone).unwrap());
                assert_eq!(lent.allocations() - before, alone.allocations() - by_one, "{label} into a new tensor");
            }
        }
    }
}
