//! The matrix tournament: one thread by default, packing included, every side validated against an
//! independent f64 bound. `L3I_BENCH_SHAPES=256x256x256,6x128x16` chooses shapes, `L3I_BENCH_ONLY`
//! keeps rows whose label holds one of its comma-separated pieces (or is one, for a piece starting
//! with `=`, so `=graph_Fast` leaves out `graph_Fast_prepared`), and `L3I_BENCH_BLAS` loads CBLAS
//! libraries by name, for example `openblas=/usr/lib64/libopenblaso.so.0,blis=/path/libblis.so.4`.
//! They load in the same process with their symbols kept apart, so every side runs under the same
//! conditions. Libraries differ in what they promise: the labels say which rows are which contract.
//! Every side's operands and output start a page, L3i's as host storage it reads in place: where an
//! allocator happens to put an output decides whether half of its 32-byte stores cross a cache line,
//! and where it puts the operands decides which loads wait on stores 4096 bytes apart, which between
//! them doubled the time of a shallow product for whichever side drew the worse addresses.
//! `L3I_BENCH_SKEW=16` starts them that many bytes (a multiple of four) past the page instead, and
//! `L3I_BENCH_SKEW=0,1024,2048` the left operand, the right one and the output each by its own, the
//! same for every side. `L3I_BENCH_RAW=alias=0x0107,stores=0x08a2` adds a line of this CPU's raw
//! events per run under the names given, here loads blocked by a store 4096 bytes away and cycles
//! stalled on a full store buffer on Skylake: what the cycles of a row can't say about themselves.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_wrap, clippy::too_many_lines)]
use crate::counter::{
    CACHE_READ_MISS, Counter, PERF_COUNT_HW_CACHE_L1D, PERF_COUNT_HW_CACHE_LL, PERF_COUNT_HW_CPU_CYCLES,
    PERF_COUNT_HW_INSTRUCTIONS, PERF_TYPE_HARDWARE, PERF_TYPE_HW_CACHE, PERF_TYPE_RAW,
};
use crate::counting_alloc::ALLOCATIONS;
use l3i::compute::{Budget, Domain, Executor, Expr, Limits, Numeric, Shape, Storage, Tensor};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::{fmt::Write, hint::black_box, time::Instant};

/// A host's persistent workers, the same on every side's terms: threads stay alive between calls.
/// With `joins`, the calling thread is one of the workers and runs the first task itself, so a call
/// waits for one worker fewer to wake; the pool then holds one thread fewer.
#[derive(Debug)]
struct Pool(rayon::ThreadPool, bool);
impl Executor for Pool {
    fn workers(&self) -> usize {
        self.0.current_num_threads() + usize::from(self.1)
    }
    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        if self.1 {
            self.0.in_place_scope(|scope| {
                for index in 1..tasks {
                    scope.spawn(move |_| task(index));
                }
                if tasks > 0 {
                    task(0);
                }
            });
        } else {
            self.0.scope(|scope| {
                for index in 0..tasks {
                    scope.spawn(move |_| task(index));
                }
            });
        }
    }
}

/// Workers that stay awake between calls, as OpenMP's and `OpenBLAS`'s may, with the caller as one of
/// them. A worker idle for about a millisecond starts napping.
#[derive(Debug)]
struct Awake {
    shared: std::sync::Arc<Call>,
    threads: Vec<std::thread::JoinHandle<()>>,
}
#[derive(Debug, Default)]
struct Call {
    /// Which call this is, counting from one. `u64::MAX` tells the workers to leave.
    number: AtomicU64,
    /// The task and how many times to run it, valid while `left` isn't zero.
    task: std::sync::Mutex<Option<(TaskPointer, usize)>>,
    next: AtomicUsize,
    /// Workers yet to finish this call.
    left: AtomicUsize,
}
#[derive(Clone, Copy, Debug)]
struct TaskPointer(*const (dyn Fn(usize) + Sync));
// SAFETY: the function behind it is `Sync`, and `Awake::run` outlives every use.
unsafe impl Send for TaskPointer {}
impl Call {
    fn work(&self, task: &(dyn Fn(usize) + Sync), tasks: usize) {
        loop {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            if index >= tasks {
                break;
            }
            task(index);
        }
    }
    fn wait(mut done: impl FnMut() -> bool) {
        let mut spins = 0u32;
        while !done() {
            spins += 1;
            if spins < 100_000 && !spins.is_multiple_of(1024) {
                std::hint::spin_loop();
            } else if spins < 100_000 {
                // A worker put on the same core would otherwise wait out this one's turn, milliseconds.
                std::thread::yield_now();
            } else {
                // Between one library's rows and the next's, so as not to slow the others down.
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
    }
}
impl Awake {
    fn new(workers: usize) -> Self {
        let shared = std::sync::Arc::new(Call::default());
        let threads = (1..workers)
            .map(|_| {
                let call = shared.clone();
                std::thread::spawn(move || {
                    let mut seen = 0;
                    loop {
                        Call::wait(|| call.number.load(Ordering::Acquire) != seen);
                        seen = call.number.load(Ordering::Acquire);
                        if seen == u64::MAX {
                            return;
                        }
                        let (task, tasks) = call.task.lock().unwrap().expect("set before the call began");
                        // SAFETY: `run` keeps the function alive until `left` is zero.
                        call.work(unsafe { &*task.0 }, tasks);
                        call.left.fetch_sub(1, Ordering::Release);
                    }
                })
            })
            .collect();
        Self { shared, threads }
    }
}
impl Drop for Awake {
    fn drop(&mut self) {
        self.shared.number.store(u64::MAX, Ordering::Release);
        for thread in self.threads.drain(..) {
            thread.join().unwrap();
        }
    }
}
impl Executor for Awake {
    fn workers(&self) -> usize {
        self.threads.len() + 1
    }
    fn run(&self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        let call = &self.shared;
        // A cast may not lengthen a trait object's lifetime, so a transmute is what changes it.
        // SAFETY: only the lifetime changes, and this function returns after the last use.
        #[allow(clippy::transmute_ptr_to_ptr)]
        let pointer = TaskPointer(unsafe {
            std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(task)
        });
        *call.task.lock().unwrap() = Some((pointer, tasks));
        call.next.store(0, Ordering::Relaxed);
        call.left.store(self.threads.len(), Ordering::Relaxed);
        call.number.fetch_add(1, Ordering::Release);
        call.work(task, tasks);
        Call::wait(|| call.left.load(Ordering::Acquire) == 0);
    }
}

fn wanted(label: &str) -> bool {
    std::env::var("L3I_BENCH_ONLY").map_or(true, |only| {
        only.split(',')
            .any(|piece| piece.strip_prefix('=').map_or_else(|| label.contains(piece), |exact| label == exact))
    })
}

/// Which of a product's buffers one is, for its skew.
#[derive(Clone, Copy)]
enum Buffer {
    Left,
    Right,
    Output,
}
/// Elements that start a page, plus their buffer's `L3I_BENCH_SKEW` bytes, wherever the allocator put
/// their storage.
#[derive(Debug)]
struct Paged<T> {
    storage: Vec<T>,
    start: usize,
    len: usize,
}
impl<T: Copy + Default> Paged<T> {
    const PAGE: usize = 4096;
    fn new(len: usize, buffer: Buffer) -> Self {
        let skew = std::env::var("L3I_BENCH_SKEW").map_or(0, |skews| {
            let skews: Vec<usize> = skews.split(',').map(|skew| skew.parse().expect("bytes")).collect();
            assert!(matches!(skews.len(), 1 | 3), "one skew, or one for each buffer");
            skews[buffer as usize % skews.len()]
        });
        assert!(skew < Self::PAGE && skew.is_multiple_of(4), "a skew is a multiple of four below a page");
        let size = size_of::<T>();
        let storage = vec![T::default(); len + 2 * Self::PAGE / size];
        let start = storage.as_ptr().align_offset(Self::PAGE);
        assert!(start <= Self::PAGE / size, "a page starts within a page of anywhere");
        Self { storage, start: start + skew / size, len }
    }
    fn of(values: &[T], buffer: Buffer) -> Self {
        let mut paged = Self::new(values.len(), buffer);
        paged.copy_from_slice(values);
        paged
    }
}
impl<T> std::ops::Deref for Paged<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.storage[self.start..self.start + self.len]
    }
}
impl<T> std::ops::DerefMut for Paged<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.storage[self.start..self.start + self.len]
    }
}

/// A host's own bytes, which L3i reads where they are.
#[derive(Debug)]
struct Host(Paged<u8>);
impl Storage for Host {
    fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// Reports `run` under `label`, unless `L3I_BENCH_ONLY` leaves it out: then it says it didn't run.
fn timing(label: &str, mut run: impl FnMut()) -> bool {
    if !wanted(label) {
        return false;
    }
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    run();
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;
    let mut repetitions = 1;
    let once = loop {
        let start = Instant::now();
        for _ in 0..repetitions {
            run();
        }
        let elapsed = start.elapsed().as_secs_f64();
        if elapsed >= 0.003 {
            break elapsed / f64::from(repetitions);
        }
        repetitions *= 2;
    };
    // Past the caches a run is long and these only have to find a median.
    let (samples, counted_runs) = if once > 0.02 { (9usize, 5usize) } else { (31, 15) };
    let mut elapsed: Vec<f64> = (0..samples)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..repetitions {
                run();
            }
            start.elapsed().as_secs_f64() * 1e6 / f64::from(repetitions)
        })
        .collect();
    elapsed.sort_by(f64::total_cmp);
    // Cycles are what a change to a kernel moves: frequency and machine load don't touch them.
    let mut counted = |kind: u32, config: u64| {
        Counter::open(kind, config).map_or(0.0, |counter| {
            let mut counts: Vec<u64> = (0..counted_runs)
                .map(|_| {
                    counter.measure(&mut || {
                        for _ in 0..repetitions {
                            run();
                        }
                    })
                })
                .collect();
            counts.sort_unstable();
            counts[counted_runs / 2] as f64 / f64::from(repetitions)
        })
    };
    let cycles = counted(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES);
    let instructions = counted(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS);
    let l1_misses = counted(PERF_TYPE_HW_CACHE, PERF_COUNT_HW_CACHE_L1D | CACHE_READ_MISS);
    let last_misses = counted(PERF_TYPE_HW_CACHE, PERF_COUNT_HW_CACHE_LL | CACHE_READ_MISS);
    println!(
        "{label} median_us={:.3} min_us={:.3} p90_us={:.3} cycles={cycles:.0} instructions={instructions:.0} l1_read_misses={l1_misses:.0} ll_read_misses={last_misses:.0} allocations={allocations}",
        elapsed[samples / 2],
        elapsed[0],
        elapsed[samples * 9 / 10],
    );
    if let Ok(raw) = std::env::var("L3I_BENCH_RAW") {
        // Each event is counted over its own runs, so the cycles are counted again last: a row whose
        // two cycle counts differ changed speed while its events were read.
        let mut line = format!("raw {label} cycles={cycles:.0}");
        for event in raw.split(',') {
            let (name, config) = event.split_once('=').expect("name=0xconfig");
            let config = u64::from_str_radix(config.trim_start_matches("0x"), 16).expect("a hexadecimal config");
            write!(line, " {name}={:.1}", counted(PERF_TYPE_RAW, config)).unwrap();
        }
        println!("{line} cycles={:.0}", counted(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES));
    }
    true
}

/// `4 k eps sum(|a b|)` and the exact-enough answer, from f64 arithmetic that shares nothing with any
/// side. A wrong kernel can't get a flattering number.
struct Validation {
    expected: Vec<f64>,
    magnitude: Vec<f64>,
    k: usize,
}
impl Validation {
    fn new(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Self {
        let mut expected = vec![0.0f64; m * n];
        let mut magnitude = vec![0.0f64; m * n];
        for i in 0..m {
            let (sums, sizes) = (&mut expected[i * n..(i + 1) * n], &mut magnitude[i * n..(i + 1) * n]);
            for p in 0..k {
                let scale = f64::from(a[i * k + p]);
                for ((sum, size), factor) in sums.iter_mut().zip(sizes.iter_mut()).zip(&b[p * n..(p + 1) * n]) {
                    let term = scale * f64::from(*factor);
                    *sum += term;
                    *size += term.abs();
                }
            }
        }
        Self { expected, magnitude, k }
    }
    fn check(&self, result: &[f32]) {
        for ((actual, want), scale) in result.iter().zip(&self.expected).zip(&self.magnitude) {
            let bound = 4.0 * self.k as f64 * f64::from(f32::EPSILON) * scale + 1e-10;
            assert!((f64::from(*actual) - want).abs() <= bound, "independent f64 error bound");
        }
    }
}

pub fn main() {
    let libraries = blas::load();
    // With `L3I_BENCH_THREADS`, cycles only count the calling thread: read these rows' elapsed times.
    let threads: usize = std::env::var("L3I_BENCH_THREADS").map_or(1, |n| n.parse().expect("a thread count"));
    // `L3I_BENCH_EXECUTOR=awake` lends workers that spin between calls in place of rayon's, which sleep.
    // `joins` lends rayon's with the calling thread as one of them.
    let executor = std::env::var("L3I_BENCH_EXECUTOR").unwrap_or_default();
    let pool: Option<Box<dyn Executor>> = (threads > 1).then(|| -> Box<dyn Executor> {
        let joins = executor == "joins";
        match executor.as_str() {
            "awake" => Box::new(Awake::new(threads)),
            _ => Box::new(Pool(
                rayon::ThreadPoolBuilder::new().num_threads(threads - usize::from(joins)).build().unwrap(),
                joins,
            )),
        }
    });
    println!(
        "prepared contiguous inputs; preallocated outputs; packing included; one thread; no cached packed weights"
    );
    println!("strict: ordered f32; fast: ordered FMA where available; matrixmultiply: library-selected arithmetic");
    let shapes = std::env::var("L3I_BENCH_SHAPES").map_or_else(
        |_| {
            vec![
                (1usize, 128, 128),
                (1, 256, 256),
                (1, 1024, 1024),
                (1, 4096, 1),
                (4, 1024, 1024),
                (8, 512, 512),
                (16, 16, 16),
                (31, 127, 17),
                (64, 64, 64),
                (64, 128, 1),
                (64, 128, 128),
                (128, 128, 128),
                (128, 64, 512),
                (256, 256, 1),
                (256, 256, 256),
                (4096, 16, 1),
            ]
        },
        |shapes| {
            shapes
                .split(',')
                .map(|shape| {
                    let mut parts = shape.split('x').map(|part| part.parse::<usize>().expect("MxKxN"));
                    (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap())
                })
                .collect()
        },
    );
    let pool = pool.as_deref();
    for (m, k, n) in shapes {
        println!("shape m={m} k={k} n={n}");
        let a = Paged::of(&(0..m * k).map(|i| (i % 29) as f32 * 0.013 - 0.17).collect::<Vec<f32>>(), Buffer::Left);
        let b = Paged::of(&(0..k * n).map(|i| (i % 31) as f32 * 0.017 - 0.21).collect::<Vec<f32>>(), Buffer::Right);
        let validation = Validation::new(&a, &b, m, k, n);
        // Limits a trusted host would raise; these shapes are this bench's own.
        let limits = Limits { elements: 1 << 28, work: 1 << 40 };
        let budget = Budget::with_elements(8 << 30, limits.elements);
        let domain = Domain::with_limits(1024, 1024, limits);
        let host = |values: &[f32], rows: usize, cols: usize, buffer| {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            let owner: Arc<dyn Storage> = Arc::new(Host(Paged::of(&bytes, buffer)));
            Tensor::from_storage(owner, Shape::Matrix(rows, cols), 0, [cols * 4, 4]).unwrap()
        };
        let (ta, tb) = (host(&a, m, k, Buffer::Left), host(&b, k, n, Buffer::Right));
        let graph = Expr::slot(0, ta.shape(), domain.clone())
            .unwrap()
            .matmul(&Expr::slot(1, tb.shape(), domain).unwrap())
            .unwrap();
        let mut output = Paged::<u8>::new(m * n * 4, Buffer::Output);
        let read = |bytes: &[u8]| bytes.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)).collect::<Vec<_>>();
        for mode in [Numeric::Strict, Numeric::Fast] {
            let plan = graph.compile_with(mode).unwrap();
            if timing(&format!("graph_{mode:?}"), || {
                plan.run_into(black_box(&[ta.borrow(), tb.borrow()]), black_box(&mut output[..]), &budget).unwrap();
            }) {
                validation.check(&read(&output));
            }
            if let Some(pool) = pool
                && timing(&format!("graph_{mode:?}_threads{threads}"), || {
                    plan.run_into_parallel(
                        black_box(&[ta.borrow(), tb.borrow()]),
                        black_box(&mut output[..]),
                        &budget,
                        pool,
                    )
                    .unwrap();
                })
            {
                validation.check(&read(&output));
            }
            // Weights packed once beforehand, the packing charged and not counted per call. Only
            // shapes with a kernel that reads a packing have this row.
            if m > 1 {
                let (left, right) = if n == 1 {
                    (ta.prepare_left(&budget).unwrap(), tb.clone())
                } else {
                    (ta.clone(), tb.prepare_right(&budget).unwrap())
                };
                // What preparing costs once, against what each prepared call saves.
                timing(&format!("graph_{mode:?}_prepare_once"), || {
                    let prepared =
                        if n == 1 { ta.prepare_left(&budget).unwrap() } else { tb.prepare_right(&budget).unwrap() };
                    black_box(prepared);
                });
                if timing(&format!("graph_{mode:?}_prepared"), || {
                    plan.run_into(black_box(&[left.borrow(), right.borrow()]), black_box(&mut output[..]), &budget)
                        .unwrap();
                }) {
                    validation.check(&read(&output));
                }
                if let Some(pool) = pool
                    && timing(&format!("graph_{mode:?}_prepared_threads{threads}"), || {
                        plan.run_into_parallel(
                            black_box(&[left.borrow(), right.borrow()]),
                            black_box(&mut output[..]),
                            &budget,
                            pool,
                        )
                        .unwrap();
                    })
                {
                    validation.check(&read(&output));
                }
            }
        }
        let mut output = Paged::<f32>::new(m * n, Buffer::Output);
        let ran = timing("matrixmultiply", || {
            // SAFETY: nonoverlapping live arrays have exactly the row-major extents and strides supplied.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    n,
                    1.0,
                    black_box(a.as_ptr()),
                    k as isize,
                    1,
                    black_box(b.as_ptr()),
                    n as isize,
                    1,
                    0.0,
                    black_box(output.as_mut_ptr()),
                    n as isize,
                    1,
                );
            }
        });
        if ran {
            validation.check(&output);
        }
        for library in &libraries {
            if timing(&format!("{}_sgemm", library.name), || library.multiply(m, k, n, &a, &b, &mut output)) {
                validation.check(&output);
            }
            // A vector product has its own tuned BLAS routine, which is the fair comparison.
            let vector = if n == 1 {
                timing(&format!("{}_sgemv", library.name), || library.matrix_vector(m, k, &a, &b, &mut output))
            } else if m == 1 {
                timing(&format!("{}_sgemv_transposed", library.name), || {
                    library.vector_matrix(k, n, &a, &b, &mut output);
                })
            } else {
                false
            };
            if vector {
                validation.check(&output);
            }
        }
        println!("graph_budget_peak_bytes={}", budget.peak());
    }
}

mod blas {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    /// Resolve everything now, and keep this library's symbols out of the global scope.
    const RTLD_NOW_LOCAL: c_int = 2;
    type Sgemv = unsafe extern "C" fn(
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        f32,
        *mut f32,
        c_int,
    );
    type Sgemm = unsafe extern "C" fn(
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        f32,
        *mut f32,
        c_int,
    );
    pub struct Library {
        pub name: String,
        sgemv: Sgemv,
        sgemm: Sgemm,
    }
    fn symbol(library: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: a live handle from `dlopen` and a NUL-terminated name.
        unsafe { dlsym(library, name.as_ptr()) }
    }
    pub fn load() -> Vec<Library> {
        let Ok(list) = std::env::var("L3I_BENCH_BLAS") else {
            return Vec::new();
        };
        let threads: c_int = std::env::var("L3I_BENCH_THREADS").map_or(1, |n| n.parse().expect("a thread count"));
        // BLIS reads this for each call's thread count, and rayon isn't involved on that side.
        list.split(',')
            .map(|entry| {
                let (name, path) = entry.split_once('=').expect("name=path");
                let path = CString::new(path).unwrap();
                // SAFETY: a NUL-terminated path; the library stays loaded for the process's life.
                let library = unsafe { dlopen(path.as_ptr(), RTLD_NOW_LOCAL) };
                assert!(!library.is_null(), "could not load {path:?}");
                let (vector, product) = (symbol(library, c"cblas_sgemv"), symbol(library, c"cblas_sgemm"));
                assert!(!vector.is_null() && !product.is_null(), "{path:?} has no CBLAS");
                // Each library's own way to choose a thread count, where it has one.
                let openblas = symbol(library, c"openblas_set_num_threads");
                if !openblas.is_null() {
                    // SAFETY: this symbol is OpenBLAS's `void (int)`, called before any work.
                    unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int)>(openblas)(threads) };
                    let config = symbol(library, c"openblas_get_config");
                    // SAFETY: `char *(void)` returning a process-lifetime string.
                    let config = unsafe {
                        CStr::from_ptr(std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> *const c_char>(
                            config,
                        )())
                    }
                    .to_string_lossy();
                    assert!(!config.contains("USE64BITINT"), "this benchmark requires the LP64 CBLAS ABI");
                    if config.contains("USE_OPENMP") {
                        assert_eq!(
                            std::env::var("OMP_NUM_THREADS").ok(),
                            Some(threads.to_string()),
                            "set OMP_NUM_THREADS to L3I_BENCH_THREADS for an OpenMP OpenBLAS"
                        );
                    }
                    println!("{name}: OpenBLAS {config}; threads={threads}");
                }
                let blis = symbol(library, c"bli_thread_set_num_threads");
                if !blis.is_null() {
                    // SAFETY: this symbol is BLIS's `void (dim_t)`, with `dim_t` an i64 on LP64.
                    unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(i64)>(blis)(threads.into()) };
                    println!("{name}: BLIS; threads={threads}");
                }
                Library {
                    name: name.to_owned(),
                    // SAFETY: both symbols are CBLAS functions of exactly these signatures.
                    sgemv: unsafe { std::mem::transmute::<*mut c_void, Sgemv>(vector) },
                    // SAFETY: as above.
                    sgemm: unsafe { std::mem::transmute::<*mut c_void, Sgemm>(product) },
                }
            })
            .collect()
    }
    impl Library {
        /// `out = a x`, with `a` `m` by `k`.
        pub fn matrix_vector(&self, m: usize, k: usize, a: &[f32], x: &[f32], out: &mut [f32]) {
            assert_eq!((a.len(), x.len(), out.len()), (m * k, k, m));
            let (m, k) = (c_int::try_from(m).unwrap(), c_int::try_from(k).unwrap());
            // SAFETY: LP64 checked at load; 101 is row-major, 111 is no transpose. The disjoint slices
            // have exactly these extents.
            unsafe { (self.sgemv)(101, 111, m, k, 1.0, a.as_ptr(), k, x.as_ptr(), 1, 0.0, out.as_mut_ptr(), 1) };
        }
        /// `out = x b`, with `b` `k` by `n`, as the transposed product.
        pub fn vector_matrix(&self, k: usize, n: usize, x: &[f32], b: &[f32], out: &mut [f32]) {
            assert_eq!((b.len(), x.len(), out.len()), (k * n, k, n));
            let (k, n) = (c_int::try_from(k).unwrap(), c_int::try_from(n).unwrap());
            // SAFETY: as for `matrix_vector`, with 112 the transpose.
            unsafe { (self.sgemv)(101, 112, k, n, 1.0, b.as_ptr(), n, x.as_ptr(), 1, 0.0, out.as_mut_ptr(), 1) };
        }
        #[allow(clippy::many_single_char_names)]
        pub fn multiply(&self, m: usize, k: usize, n: usize, a: &[f32], b: &[f32], out: &mut [f32]) {
            assert_eq!(a.len(), m * k);
            assert_eq!(b.len(), k * n);
            assert_eq!(out.len(), m * n);
            let (m, k, n) = (c_int::try_from(m).unwrap(), c_int::try_from(k).unwrap(), c_int::try_from(n).unwrap());
            // SAFETY: LP64 checked at load; 101 is row-major, 111 is no transpose. The disjoint slices
            // cover all row-major dimensions; leading dimensions match their rows.
            unsafe {
                (self.sgemm)(101, 111, 111, m, n, k, 1.0, a.as_ptr(), k, b.as_ptr(), n, 0.0, out.as_mut_ptr(), n);
            }
        }
    }
}
