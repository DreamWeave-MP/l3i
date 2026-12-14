# CPU compute results

The engine is `src/compute` behind the `compute` feature; `compute-testing` adds its oracle and comparators to tests and benches. This page holds the current figures, `compute-results/history.md` the decision record, and `compute-results/` the raw reports: `compute-*.txt` the benchmark runs, `compare-*.txt` CubeCL's, `mutations.txt` the injected-bug record, `kernel-instructions.txt` and `luau-relu-sum-ir-and-x64.txt` the compiled-code evidence, `contract.md` the engine's contract, `matrix-compare.md`, `row-kernels.md` and `int8.md` their kernels. `saturation/` holds the December 2026 saturation campaign, and replaces these figures where they disagree. Paths in older entries name `research/`, this work's previous home; the CubeCL bridge experiments' last revision is `9e70c0f`.

- Harnesses, named explicitly: `cargo bench --features compute-testing --bench main -- compute_shapes` (also `compute_native`, `compute_rows`, `compute_softmax`, `compute_int8`).
- Against competitors: `scripts/compute_compare.sh compute_matrix` (matrixmultiply, and any CBLAS library named in `L3I_BENCH_BLAS`) and `scripts/compute_compare.sh compute_cubecl ours` (CubeCL; `scripts/compute_cubecl_container.sh` counts inside a disposable container).
- Injected bugs: `jess scripts/compute_mutate.jsl`.

## Where it stands (2026-11-05, at `e9e6799`)

These replace every earlier "where it stands" figure. The raw reports are in `compute-results/tournament-e9e6799/`. Single thread on an i7-10870H (AVX2, FMA, no AVX-512), pinned, with packing included unless a row says prepared. All sides ran in one process, at user-space cycles from the CPU's counter, median of five fresh processes unless noted. OpenBLAS is 0.3.29 and BLIS 2.0, each as Fedora 44 builds it, loaded at run time. Each row is validated against an independent f64 bound. Reproduce with:

```sh
L3I_BENCH_BLAS=openblas=/usr/lib64/libopenblaso.so.0,blis=/path/libblis.so.4 \
  L3I_BENCH_SHAPES=256x256x256,1024x1024x1024 scripts/compute_compare.sh compute_matrix
```

### GEMM: Fast against the libraries that fuse

Fast and BLAS both fuse multiply-add, and this table compares nothing else. `prepared` packs `b` once beforehand, a contract the libraries here don't offer through CBLAS, so it isn't a like-for-like win over them.

| Shape | Fast | Prepared | OpenBLAS | BLIS | matrixmultiply |
|---|---:|---:|---:|---:|---:|
| 8x8x8 | 1,285 | 630 | 506 | 3,964 | 339 |
| 16x16x16 | 1,190 | 818 | 1,013 | 4,231 | 1,068 |
| 32x32x32 | 4,143 | 3,267 | 5,033 | 6,437 | 4,466 |
| 64x64x64 | 24,507 | 21,105 | 26,233 | 23,446 | 28,332 |
| 128x128x128 | 173,882 | 161,155 | 173,051 | 167,978 | 197,918 |
| 256x256x256 | 1.37M | 1.27M | 1.25M | 1.32M | 1.44M |
| 512x512x512 | 10.44M | 10.41M | 9.75M | 10.16M | 11.30M |
| 1000x1000x1000 | 83.1M | 82.1M | 71.0M | 76.1M | 91.0M |
| 1024x1024x1024 | 87.3M | 89.8M | 76.9M | 79.6M | 95.2M |
| 2048x2048x2048 (one process) | 730M | 778M | 595M | 633M | 759M |
| 6x128x16 | 1,262 | 1,222 | 2,996 | 4,634 | 3,178 |
| 12x128x16 | 3,472 | 2,156 | 3,494 | 5,479 | 5,644 |
| 128x64x512 | 379,303 | 358,793 | 337,151 | 365,743 | 383,899 |
| 512x64x128 | 353,692 | 350,911 | 338,443 | 352,860 | 385,782 |
| 1000x16x16 | 33,656 | 32,889 | 41,657 | 26,204 | 45,861 |
| 16x16x1000 | 36,797 | 29,280 | 33,789 | 28,862 | 33,745 |
| 31x127x17 | 13,110 | 10,363 | 11,996 | 13,890 | 14,508 |
| 97x300x80 | 189,127 | 176,597 | 198,410 | 207,497 | 248,579 |

Geometric mean of Fast's cycles over each competitor's, by family (below 1.0 is ours ahead):

| Family | against OpenBLAS | against BLIS | against matrixmultiply |
|---|---:|---:|---:|
| 16 to 64 square | 0.97 | 0.57 | 0.96 |
| 128 to 512 square | 1.06 | 1.04 | 0.92 |
| 1000 and 1024 square | 1.15 | 1.09 | 0.91 |
| Rectangular and irregular, 8 shapes | 0.91 | 0.84 | 0.77 |

So OpenBLAS still leads square products past the second-level cache, by 15% on average and 23% in the single 2048 run, and it is the row to beat. Below that it's a contest within a few percent. Past the caches, one binary's cycles swing by more than the smaller gaps here: 256x256x256 read 1.28M to 2.14M across these five processes, so treat a difference under about 5% at those sizes as a tie. A vector product's fair competitor is `sgemv`: rows and cycles are in `after.txt`, where Fast at 1x4096x1 takes 1,236 against 2,235 for OpenBLAS and 1,626 for BLIS, while at 256x256x1 it takes 17,601 against 15,862 and 14,608.

Strict is its own contract with no competitor here: ordered, separately rounded and the same bits everywhere. The same two ports do its multiplies and adds, so 256x256x256 needs at least 2.10M cycles and takes 2.31M.

**Regressions from this round's kernel work.** `1000x16x16` Fast went from 30,453 to 33,656 cycles and `4096x16x1` from 63,341 to 69,017, about 10% each, and strict by similar amounts. An out-of-line kernel costs more per call when `k` is short, and the second of those doesn't reach that kernel, so its cause isn't established. 8x8x8 had also regressed through scratch it never used, which is fixed after these tables were taken: 1,054 now, from 1,115 before this round and still three times matrixmultiply's 339.

### Against CubeCL 0.11.3

Three rounds in alternating processes, one thread, our Fast against CubeCL's best lanes and FMA, cycles in thousands. Its rows at n=16,384 suggest a launch of about 200,000 cycles per call on top of its loop. It also generated these kernels at first use, which is what ours never does.

| Workload | n | Ours | CubeCL | |
|---|---:|---:|---:|---|
| workload | 1,048,576 | 1,303 | 1,247 | tie |
| chain16 | 1,048,576 | 2,303 | 2,044 | CubeCL by 13% |
| horner | 1,048,576 | 2,435 | 1,391 | CubeCL by 1.75x |
| residual | 1,048,576 | 2,033 | 1,302 | CubeCL by 1.56x |
| chain16 | 65,536 | 135 | 291 | ours by 2.2x |
| horner | 65,536 | 136 | 248 | ours by 1.8x |
| residual | 65,536 | 109 | 246 | ours by 2.3x |

**Correction.** Commit `7f53a08` says alignment was most of what looked like a fusion gap. Measured beside CubeCL it wasn't: alignment cut our in-cache cycles by 35 to 45%, but CubeCL's numbers from earlier in this file were noisy too, and it still leads large polynomials and DAGs. What remains is fusion, as a JIT compiles a whole expression into one loop, and memory: at this size one binary's cycles still vary by about 30%. Compiled three-step tiles for the common forms were tried and removed: 10 to 15% fewer instructions, at most 5% fewer cycles, for 150 KB of code.

### Threads

Elapsed microseconds, median, with a persistent rayon pool as the host's workers against OpenBLAS's own threads, because cycles on one thread can't show this. Both are at the same thread count on eight physical cores, with a browser and a desktop running. The Fedora BLIS loaded here is its serial build, so it isn't in this table.

| Shape | Threads | Fast | Prepared | OpenBLAS |
|---|---:|---:|---:|---:|
| 128x128x128 | 4 | 35 | 15 | 15 |
| 256x256x256 | 4 | 122 | 99 | 95 |
| 512x512x512 | 4 | 850 | 766 | 680 |
| 1024x1024x1024 | 4 | 6,028 | 5,540 | 5,620 |
| 128x128x128 | 8 | 47 | 30 | 17 |
| 256x256x256 | 8 | 183 | 101 | 92 |
| 512x512x512 | 8 | 950 | 806 | 396 |
| 1024x1024x1024 | 8 | 6,322 | 5,919 | 4,994 |

At four threads prepared weights are level with OpenBLAS up to 256x256x256 and past 1024, and 13% behind at 512. Without them each worker packing its own copy costs 2.3x at 128x128x128, and less as sizes grow. At eight, OpenBLAS is ahead by up to 2x. Part of that is wake-up latency in a pool that sleeps, which is the host's choice, and part is sharing no packed work between workers, which is ours. Row stages aren't shared at all.

### AArch64 and another x86

Native CI runners at `866413e`, elapsed microseconds, one thread, with OpenBLAS 0.3.26 and BLIS as Ubuntu 24.04 builds them: `tournament-ubuntu-24.04-arm.txt` (Neoverse-N2) and `tournament-ubuntu-24.04.txt` (EPYC 7763). There are no counters there and these are shared machines, so this shows the shape and not a lead. No kernel here is specific to AArch64 yet.

| Shape on Neoverse-N2 | Fast | Strict | OpenBLAS | BLIS | matrixmultiply |
|---|---:|---:|---:|---:|---:|
| 64x64x64 | 11.5 | 33.8 | 19.3 | 16.3 | 11.4 |
| 128x128x128 | 84.9 | 269 | 99.8 | 95.5 | 84.2 |
| 256x256x256 | 682 | 2,159 | 725 | 712 | 660 |
| 512x512x512 | 5,490 | 17,444 | 5,759 | 5,341 | 5,332 |
| 1024x1024x1024 | 44,375 | 140,414 | 42,010 | 42,876 | 42,650 |

Fast is level with all of them from LLVM's code alone. Strict being more than 3x Fast there is more than the port count explains, and it is AArch64's most obvious target. Int8 dots use `sdot`: 0.025 us per 1,024 elements against 0.070 for the baseline.

### Quantized

`l3i::compute::quantized` has no graph operation. From Luau the kernels are `compute.dotInt8`, `dotInt4`, `matvecInt8` and `matvecInt4`, over buffers.

Exact against an independent i128 oracle, at the extremes and past where a partial sum could overflow. There is no competing library in this table, so this compares our own contracts: `compute_int8`, elapsed, 1024x1024 on the i7.

| Kernel | us | Weight memory |
|---|---:|---:|
| int8 matvec, AVX2 | 47.8 | 1 MiB |
| int8 matvec, baseline | 206 | 1 MiB |
| int4 matvec with group scales | 68.0 | 512 KiB |
| f32 strict matvec | about 280 | 4 MiB |
| f32 strict matvec, prepared | about 83 | 4 MiB, plus the packing |

None of this says how well a real model survives quantizing, which isn't tested.

At a game's sizes, a layer of 8x12 (`compute-results/integer-small-calls.txt`, the lowest of five pinned
rounds for each branch, at loads of 3.3 to 6.8 with another session working, so a few cycles either way are
noise; the cycles and instructions are the bench's own counters):

| Product of 8x12 by 12 | From Rust: cycles | instructions | From JSL, less the loop | Before (S13): Rust | JSL |
|---|---:|---:|---:|---:|---:|
| f32, `matmul` 8x12x1 | 96 | 328 | 341 | 96 | 341 |
| int8, `matvecInt8` | 131 | 364 | 299 | 428 | 642 |
| int4, `matvecInt4`, a scale for four rows | 157 | 554 | 359 | 343 | 568 |

The kernels were written for rows a thousand wide. Executed instructions, counted one by one under gdb,
showed where a short row's cycles went: of int8's 1,595, 1,201 were the kernel setting up a sum for each row,
running it twelve elements and adding it across, about 30 classified each scale's bits to ask whether it was
finite, and the rest copied and checked. Rows of fewer than sixteen weights (int4: at most sixteen) now go
eight at a time: the activations are widened once, padded with zeros, each row's sixteen bytes are read from
where it starts (the bytes past it meet zeros), the last row reads the sixteen that end where it does
against activations moved to meet them, the eight sums stay in registers and are added across together, and
the eight are scaled in f64 four at a time. The bits are the same: each total is exact, then multiplied by
its scale times the activation scale and rounded once, as before. A scale is checked with two comparisons the
compiler vectorizes.

From JSL int8 now costs less than the f32 product and int4 a little more. From Rust f32 stays ahead, and the
counters say why. int8's 364 instructions are 128 in `matvec_with`, which checks the shapes, all eight
scales and the instruction set on every call, 185 in the kernel and 13 in one copy; the f32 product's 328
include no such checks, because its `Program` made them once when it was compiled. And int8's instructions
run at 2.8 a cycle against f32's 3.4: each group of rows is one chain of dependent steps (widen, multiply-add,
three levels of adding across, convert to f64, two products, convert to f32), where f32's products are
independent fused multiply-adds. A matrix prepared once, next, removes most of both.

#### Prepared integer matrices

`prepareInt8` and `prepareInt4` check a matrix once and keep its weights with eight rows interleaved, two or
four columns at a time (`compute-results/integer-prepared-calls.txt`, the lowest of five pinned rounds on a
quiet machine). An 8x12 layer:

| Product | From Rust: cycles | instructions | From JSL, less the loop | Unprepared: Rust | JSL |
|---|---:|---:|---:|---:|---:|
| int8, prepared | 48 | 175 | 209 | 132 | 294 |
| int4, prepared | 47 | 176 | 208 | 157 | 363 |
| f32 `matmul` | | | | 96 | 332 |

Larger products from Rust, in microseconds, the least of three runs:

| Shape | int8 | int8 prepared | int4 | int4 prepared | f32 prepared |
|---|---:|---:|---:|---:|---:|
| 32x32 | 0.119 | 0.027 | 0.203 | 0.023 | 0.108 |
| 64x64 | 0.303 | 0.073 | 0.442 | 0.061 | 0.252 |
| 256x256 | 3.00 | 1.26 | 2.51 | 0.78 | 3.66 |
| 1x1024 | 0.087 | 0.194 | 0.080 | 0.125 | 0.94 |
| 64x1024 | 2.51 | 1.23 | 1.40 | 0.75 | 3.76 |
| 1024x1024 | 43.5 | 23.2 | 22.9 | 17.1 | 66.7 |
| 4096x1024 | 174 | 92.0 | 87.5 | 68.2 | 410 |

The gain is the layout's, not the checks'. Over plain rows a kernel sets up a vector for each row and adds
it across its lanes; over interleaved ones each lane is already one row's sum, and a step is a broadcast, a
multiply-add and an addition. Four-bit weights are small enough to multiply as bytes, with 128 added to each
activation and taken back out of each total by a sum worked while preparing.

One or two long rows are the exception: most lanes are empty, and the plain kernel is faster.

Preparing costs 851 cycles for int8 at 8x12 and 1,111 for int4, one allocation each: ten products' savings.
At 64x64 int8 pays after 19 products, at 256x256 after 35 and at 1024x1024 after 46; int4 at 1024x1024 after
about 260.

Tried on the way: the first version went through slices and took 99 cycles and 326 instructions at 8x12, of
which about 35 were the arithmetic. Checking sizes once and going by pointer took it to 65, and keeping rows
over 1,024 columns out of the same function to 48. In a prototype of the loops alone, weights kept as i16 beat bytes widened as
they are read by up to a third while they fit the near caches, and lost past about 256x256, so int8 uses each
where it wins.

Planted bugs (`compute-results/mutations-integer-prepared.txt`): of 43 new ones, 42 were caught by an
assertion and one survived, for a test that offered two faults at once. With that test split, none survives.

### What preparing costs

`graph_Fast_prepare_once` against what a prepared call saves, worked out from those rows rather than measured as a sequence. At 64x64x64 and 128x128x128 packing costs under one call's savings, so it pays by the second call. At 512x512x512 and up the saving is smaller than the noise, and repeated products should expect little. A left-prepared `k=256` matvec costs 191,543 cycles and saves 51,042 per strict call, so it pays from the fourth, but saves nothing under Fast with a long inner dimension, whose reordered dot is already as fast.

### Memory and code

The engine allocates through 64-byte aligned, budget-charged blocks, and no row of the tables allocates more than once per call: `allocations=` in the raw reports. Peak budget per shape is `graph_budget_peak_bytes`. `compute` symbols in the bench binary take 1.44 MB of text, from 1.39 MB at the start of this round.

### What moved these

- **LLVM rebuilt six addresses per iteration.** Inlined, the 6x16 kernel's six runs of `a` are visibly a fixed distance apart, so loop strength reduction kept one base: 30 instructions per iteration, against 4 a cycle of rename, or 7.5 cycles where the fused multiply-adds need 6. Out of line it's 23 instructions. The earlier note here that rename width wasn't the limit was wrong for this loop.
- **malloc's large blocks start 16 bytes into a page**, so vector accesses straddled lines and buffers shared page offsets. Aligning everything the engine owns cut chains' in-cache cycles by 35 to 45%. Caller's buffers can't be aligned for them, so a `runInto` over Luau buffers doesn't get all of this.
- Tried and dropped, none clearly better than noise: block sizes other than 128 and 256, including 256 and 128 the other way round, and a prefetch of factors in the kernel loop. Packing all of `a` wasn't retried. L1 misses (13.8M against BLIS's 6.2M at 1024 square) are about one per kernel iteration, one line of packed `b`, and 1000 square shows the same ratio, so a 4 KiB stride aliasing isn't what explains them.

### Remaining gaps, by what they could buy (ranked again on 2026-12-10, at `8860b52`)

The tables above this heading are `e9e6799`'s. Small products and small calls have moved since: their
figures are in `compute-results/saturation/DOSSIER.md` (§7b for products against LIBXSMM, §7c for
calls). The first users of this engine run small shapes many times a frame, so those come first.

1. **A small call from JSL.** `add:runInto` on 1x4 is 377 cycles. The interpreter's loop and a method call taking four buffers are 181 of them and the run itself is 74 from Rust, so about 120 are the binding's work on its arguments. The binder's share is every extension's and is not this module's to change.
2. **Small shapes that keep no route yet.** Products four to seven rows tall and narrower than eight columns run the general kernels: 8x12x4 is 250 cycles where 8x12x1 is 99.
3. **AArch64 strict.** More than 3x Fast on Neoverse-N2 at `e9e6799`, and not measured since: no ARM machine is available, and QEMU proves results, not speed. The planned tilings and the assembly kernels are x86-64 only, so AArch64 runs the portable kernels. Read LLVM's code, then an explicit kernel if it is the cause.
4. **Square products past the caches**, 15 to 23% behind OpenBLAS, and matmul is 84 to 90% of a transformer-style pass. Holding a slice of `b` in the first-level cache with `a` packed, as BLIS does, and counting TLB misses on unpacked `a` and `out`.
5. **Eight threads**, up to 2x behind OpenBLAS. Parked on 2026-12-09 in favour of small shapes. Sharing packed `b` among workers, and row stages.
6. **Long expressions over a million elements**, 1.5 to 1.75x behind CubeCL. Worth least: elementwise is about 3% of that pass, and a mandatory JIT stays out of scope.

The gap this list had as "short `k` and tiny products" is closed on x86-64: single-thread small products are ahead of LIBXSMM on 1,010 of 1,040 surveyed shapes (§7b).

Not measured: tail latency beyond `p90_us` in the raw reports, memory bandwidth, cold start other than CubeCL's launch, JSL end to end for large products, Rook or JessQL workloads.

### What a small call costs

`cargo bench --features compute-testing --bench main -- compute_overhead`, at `8860b52`: cycles per
call, the lowest of three pinned rounds on a machine that was not idle, so good to a few percent
(`compute-results/saturation/tiny-calls.txt`). The rows from JSL include the loop, which costs 74.
"Was" is `e9e6799`, whose loop cost 45.

| Call | Cycles | |
|---|---:|---|
| a native function, from JSL | 114 | |
| a method, no arguments, from JSL | 160 | |
| a method taking four buffers and more, from JSL | 181 | |
| `add`, 1x4, from Rust | 74 | was 385 |
| `sumRows`, 1x4, from Rust | 85 | was 114 |
| `softmax`, 1x4, from Rust | 304 | was 452, with an allocation |
| a product 2x2x2, from Rust | 39 | was 333 |
| a product 8x12x1, from Rust | 99 | |
| a layer 8x12x12 with its bias and ReLU, from Rust | 605 | 1,721 on 2026-12-09, with three allocations |
| `add:runInto`, 1x4 | 377 | was 757 |
| `sum:runInto`, 1x4 | 374 | was 386 |
| `matmul:runInto`, 2x2x2 | 327 | was 675 |
| a layer 8x12x12 by `runInto` | 997 | 2,186 on 2026-12-09 |

What a small program is does not change between runs, so how it runs is now worked out when it is
compiled and kept with it: DOSSIER §6i. A run from Rust then checks its views and calls. From JSL the
method call is half of what is left, and `add:runInto` cannot reach 200 cycles while a method that
does nothing costs 181: §7c has the tally of one call's instructions.

### What the elementwise operations cost

Twelve elements a call from Rust, on the branch that adds them: cycles, the lowest of three pinned rounds, and
instructions (`compute-results/elementwise-calls.txt`). Each row's result is checked against the same
operation in f64 before it is timed. An `add` of the same shape is 82 cycles and 337 instructions, and the
call itself is about 66 of those cycles.

| Operation | Cycles | Instructions |
|---|---:|---:|
| `sub` | 82 | 337 |
| `div` | 81 | 330 |
| `min`, `max` | 95, 94 | 371, 367 |
| `abs`, `sqrt` | 67, 67 | 274, 265 |
| `rsqrt` | 87 | 272 |
| `clamp` | 96 | 354 |
| `where` | 97 | 395 |
| `exp`, `log` | 268, 270 | 576, 620 |
| `sigmoid`, `tanh`, `silu` | 306, 320, 303 | 604, 620, 600 |
| `gelu` | 377 | 614 |

So an exact operation costs what an `add` does, and an approximation 17 to 26 cycles an element: each is a
fixed sequence in f64, long enough to be the same bits everywhere, and no kernel was written to shorten it.
From JSL, with the loop's 83: `sub:runInto` 381, `where:runInto` 415, `sigmoid:runInto` 608.

A layer 8x12x12 with its bias and a sigmoid is two loops after the product, the second reading a register
the first wrote. Keeping that stage's route, as a stage of one loop already was:

| | Before | After |
|---|---:|---:|
| from Rust | 2,823 (5,986), three allocations | 1,629 (3,666), none |
| from Rust, Fast | 2,777 (5,833), three allocations | 1,557 (3,313), none |
| by `runInto` | 3,196 (6,905) | 2,001 (4,573) |

The same layer with a ReLU, one loop, went from 607 cycles and 1,985 instructions to 631 and 2,005: a stage
now walks a list of its loops, and that is the list of one.

Planted bugs for these operations (`compute-results/mutations-elementwise.txt`): of 149, 146 were caught by
an assertion as written. One showed a case no test ran, an operation that is a loop of its own after a sum
of two products, and is caught by the test added for it. One changed nothing a caller can see, which NaN
`min` gives, and was left out of the list.

### What the row reductions cost

One row of twelve columns a call from Rust, on the branch that adds them: cycles, the lowest of five pinned
rounds, and instructions (`compute-results/row-reduction-calls.txt`). Each row's result is checked against
the same reduction in f64 before it is timed. `sumRows` of four columns is 90 cycles and 345 instructions in
the same run, and none of these allocates.

| Reduction | Cycles | Instructions |
|---|---:|---:|
| `maxRows`, `minRows` | 124, 125 | 484, 483 |
| `meanRows` | 124 | 394 |
| `argmaxRows`, `argminRows` | 149, 149 | 538, 545 |
| `topRows(3)` | 292 | 1,308 |
| `logSumExpRows` | 365 | 823 |
| `argmaxRows` of 8x12 | 563 | 1,973 |
| a layer 8x12x12 with its bias, then `argmaxRows` | 1,193 | 3,806 |

From JSL, with the loop's 86: `argmaxRows:runInto` 453, `logSumExpRows:runInto` 674, `topRows(3):runInto`
611, and the layer with its argmax 1,587.

A row of twelve is under the 32 columns at which the compiler makes vector loops of these, so each runs a
column at a time: about 5 cycles a column for the greatest, 7 for where it is, and 25 for an exponential and
its share of the logarithm. `argmaxRows` of eight rows is eight of those and not one pass over all eight, as
`sumRows` is. Two shapes of explicit lanes were tried for the greatest and where it is, a block gathered on
the stack and eight lanes across the row; both were slower at twelve columns (589 and 529 instructions where
the plain loop took 477) and are not in the branch. Taking a row's exponentials a vector at a time is: it took `logSumExpRows`
from 1,209 instructions to 823.

Planted bugs for the reductions (`compute-results/mutations-rows.txt`): of 79, 77 were caught by an
assertion as written. Two changed nothing a caller can see and were left out of the list: each let
`logSumExpRows` go on to its arithmetic with an infinite greatest element, and the arithmetic gives that
infinity back.

### What moving whole rows costs

Rows of twelve columns from Rust, on the branch that adds these: cycles, the lowest of five pinned rounds,
and instructions (`compute-results/whole-row-calls.txt`). Each result is checked against plain loops in f64
before it is timed. An `add` of four elements is 76 cycles in the same run, and none of these allocates.

| Program | Cycles | Instructions |
|---|---:|---:|
| `gather` of 8 rows from a table of 12 | 253 | 894 |
| `scatterAdd` of 8 rows to 12 | 422 | 1,519 |
| `concatRows` of 8 rows and 4 | 102 | 392 |
| `sliceRows` of 4 rows from 8 | 72 | 274 |
| a layer 8x12x12 with its bias and ReLU | 620 | 2,030 |
| the same layer over 8 gathered rows | 867 | 2,740 |

From JSL, with the loop's 97: `gather:runInto` 591, `scatterAdd:runInto` 767, and the layer over gathered
rows 1,435.

A slice and a join are copies and cost what a call does. `gather` is about 23 cycles a row: a number
checked and turned into a row, and a copy of twelve elements whose length the compiler does not know.
`scatterAdd` is about 44 a row: every number is checked before anything is added, then each row is added a
column at a time, twelve being under the 32 columns at which the compiler makes a vector loop of it. Adding
through two slices and not an element at a time took it from 2,010 instructions to 1,519; a block of eight
columns added at once measured slower (521 cycles for 422) and is not in the branch.

Planted bugs for these operations (`compute-results/mutations-rowwise.txt`), run again once a number
that names no row failed the run: of 81, 80 were caught by an assertion as written. The one that survived
changed the refusal's message, which the Rust tests read from the same constant; they now check the
documented words, and the bug is caught. In the first run, one bug took away the gather kernel's return
for a table of no columns, which no program reaches, and a test now asks the kernel itself. Three changed
nothing a caller can see and were left out of the list: a factor of 0 that the work tally takes for 1,
and two that differ only for a stage with no rows to give, which is not run or reads nothing.

### What many products and distances cost

From Rust, on the branch that adds `matmulEach` and `squaredDistances`: cycles, the lowest of five pinned
rounds, and instructions (`compute-results/batched-calls.txt`). Each result is checked against plain loops
in f64 before it is timed.

| Program | Cycles | Instructions | Allocations |
|---|---:|---:|---:|
| `matmulEach` of 8 products 4x4x4 | 327 | 1,322 | 0 |
| `squaredDistances` of 8 rows of 12 from 4 | 580 | 2,010 | 0 |
| the same, then `argminRows` | 947 | 3,235 | 0 |
| `squaredDistances` of 8 rows of 8 from 2,000, then `minRows` | 102,347 | 338,182 | 3 |

From JSL, with the loop's 108: `matmulEach` of the eight products 677, where one 4x4x4 product by `runInto`
is 378, and the nearest of four rows to each of eight 1,347.

Eight products in one stage are about 41 cycles each, and one call from JSL where eight calls were 3,024.
A distance of twelve columns is about 18 cycles among 32, and one of eight columns 6.4 among 16,000. The
kernel turns each group of eight rows of the second operand on the stack once, a column at a time, and
measures every row of the first from the turned group, eight distances to a vector: that is what the
compiler makes vectors of. Measuring eight rows where they lie, a column gathered at a time, was about 957
cycles for the 32 distances, a figure taken while another build ran. Rows wider than 64 columns are
measured where they lie.

The largest of these is not a small program: its 16,000 distances are 64,000 bytes, past what a program
keeps on the stack, so it takes the general path and its three allocations.

Planted bugs for these operations (`compute-results/mutations-pairs.txt`): of 44, 42 were caught by an
assertion as written. One let distances that an elementwise stage reads go without a stage of their own,
which no test asked for, and the test of pairs between other stages now takes the distances' roots. One
let a batch of products of no rows be cut into pieces of no bytes, which no program reaches, and a test
now asks what cuts them itself.

### What several outputs cost

From Rust, on the branch that gives a program several outputs: cycles, the lowest of five pinned rounds,
and instructions (`compute-results/several-output-calls.txt`). The layer is eight rows of twelve through
twelve units with a bias; each output is checked against plain loops in f64 before it is timed.

| Program | Cycles | Instructions | Allocations |
|---|---:|---:|---:|
| the layer's `argmaxRows`, one output | 1,216 | 3,833 | 0 |
| the layer and its `argmaxRows`, two outputs | 1,255 | 3,959 | 0 |
| the product, the layer and its `argmaxRows`, three outputs | 1,289 | 4,061 | 0 |

An output that a later stage reads is about 35 cycles: it lies on the stack as it did when it was only a
temporary, and its 384 bytes are copied to the caller's buffer once its stage is done.

From JSL, with the loop's 114: the layer alone 1,053, its argmax alone 1,654, both from one call 2,006 and
all three 2,116. Two calls for the layer and its argmax are 2,707, so one call saves about a quarter. The
second output costs about 350 cycles from JSL where it costs 39 from Rust. The call for several outputs
takes its buffers as a list, sets apart the outputs among them, and compares every output with every
other output and with every input; what each of those costs was not tallied.

Programs of one output run the same stages by the same routes. Against the branch below, from Rust:
`add` of four 76 and 76 cycles (315 and 312 instructions), `sumRows` of four 89 and 92 (342 and 357), a
2x2x2 product 38 and 39 (161 and 162), the layer with its ReLU 625 and 630 (2,026 and 2,045), the layer's
argmax 1,214 and 1,216 (3,808 and 3,833). A small program of stages now reads which output each stage
writes, which is the 10 to 25 instructions. From JSL, less the loop: `add:runInto` 291 and 314 cycles on
1,010 and 1,011 instructions, the layer 936 and 943 on 2,772 and 2,798. The two sessions' loads differed,
and with the instructions level the cycles between them are noise as far as this record can say.

Planted bugs for several outputs (`compute-results/mutations-outputs.txt`): of 43, 42 were caught by an
assertion as written. One let a call with a buffer left out go on to the buffers after it; the test's
calls with a gap were refused for their number of buffers, and it now makes one whose number is right.

### What a gradient costs

From Rust, on the branch that gives an expression's gradients: cycles, the lowest of five pinned rounds,
and instructions (`compute-results/gradient-calls.txt`). The step is one of gradient descent on the layer
above: eight examples of twelve features through twelve units with a bias, the cross-entropy against a
class for each, and the loss, the weights and the bias each moved against its gradient, three outputs of
one program. It is checked against the same step by plain loops in f64, to one part in a hundred thousand.

| Program | Cycles | Instructions | Allocations |
|---|---:|---:|---:|
| the layer with its ReLU, for scale | 636 | 2,049 | 0 |
| the step: loss, next weights, next bias | 7,359 | 18,874 | 0 |
| an 8x8 matrix about its rows' means | 422 | 1,395 | 0 |

From JSL, less the loop's 136: the layer 957 and the step 8,151.

The step is 17 stages: the product, the bias, the log of sums, the scores of the right classes summed, the
loss; then a softmax of the scores, one loop for what is passed back to them, the examples turned and a
product for the weights, a turn, a sum and a turn for the bias, and a loop for each update. What each stage
costs was not tallied. The softmax and the log of sums each raise e to the same 96 scores, and nothing
shares that.

As the rules were first written the step was 19,462 cycles on 40,061 instructions with 38 allocations. The
rule for a turned matrix made its adjoint whole before turning it, which left a constant spread over a row
and turned into a column, and a loop that repeated that column over a matrix; a small program did not keep
its stages for such a loop. An adjoint that repeats to a turned matrix, turned as it came, repeats to the
matrix, so the rule now turns it as it came, and one element not at all.

A small program now keeps its stages when a loop repeats a column, laid out in its arena an element at a
time as a row already was a row at a time. An 8x8 matrix about its rows' means was 1,359 cycles on 3,199
instructions with three allocations, and is the 422 above with none. A loop that repeats a row or an
element reads which it is, five instructions: the layer was 2,044 and is 2,049, and 636 cycles both ways.

The JSL rows compile their chunk inside what is measured, and the chunk names more programs than it did,
so the loop is 136 cycles on 262 instructions where it was 114 on 238. Less the loop, `add:runInto` is 307
cycles on 1,013 instructions, where the branch below was 314 on 1,011.

Planted bugs for the gradients (`compute-results/mutations-gradient.txt`): of 104, 97 were caught by an
assertion and six survived. Four gave a rule that needs its adjoint whole one as it came, which every test
had only tried with an adjoint a column wide, where it is right; cases with one a row high catch them. One
was no bug, since `normalize`'s rule is right for an adjoint of any shape, and the rule no longer makes it
whole. One refused `topRows` where nothing asked about was in it, which only a gradient of `topRows` itself
reaches, and that is now asked. Run again with the rules beside them, 12 of 13 were caught and none
survived, the thirteenth being the control.

### What a step of training costs

From Rust, on the branch that gives losses and optimizers' steps: cycles, the lowest of five pinned rounds
with nothing else running, and instructions (`compute-results/training-calls.txt`). Both steps are of the
layer above, eight examples of twelve features through twelve units with a bias, under the cross-entropy.
The step of AdamW gives seven outputs from nine inputs: the loss, and for the weights and for the bias the
next value and both next means. It is checked against the same step by plain loops in f64, to one part in
a hundred thousand.

| Program | Cycles | Instructions | Allocations |
|---|---:|---:|---:|
| the step of gradient descent, for scale | 7,381 | 18,831 | 0 |
| the step of AdamW | 13,805 | 37,156 | 0 |

From JSL, less the loop's 154: the step of descent 8,108 and the step of AdamW 16,343. A program of seven
outputs is called with its buffers in a list, which the call allocates.

AdamW's step is 26 stages: seven for the loss, six for what is passed back to the product and through it to
the weights, three for the bias's gradient, and five each for the weights and for the bias, which are a
loop for each mean, two stages of one element for what each mean is short of, and a loop for the update.
What each stage costs was not tallied.

As first written the step was 16,002 cycles on 39,351 instructions. What a mean is short of is a hyperbolic
tangent of the step's number, one element, and the loop that divided by it worked that tangent again for
every weight: 312 tangents a step, for four values. A smaller value that a loop repeats is now given a stage
of its own when working it takes an exponential or a logarithm, and is worked in the loop as before when it
does not, so a row doubled or a bias added costs no stage. The four values are still two worked twice: the
weights' step and the bias's each build what a mean is short of, and nothing joins equal expressions built
apart.

The other rows did not move beyond what one build differs from the next: the layer was 621 cycles on 2,035
instructions and is 637 on 2,044, the descent 7,348 on 18,822 and 7,381 on 18,831.

Planted bugs for the losses, the steps and their binding, and for the planner's rule above
(`compute-results/mutations-training.txt`): of 91, 90 were caught by an assertion and none survived, the
other being the control. 81 are of the losses, the steps and their binding, and nine of the rule.

### What a random fill costs

Fills of 96 elements, a mask for a batch of 8x12, and of 4,096, weights for a layer of 64x64, with one seed
and counter (`compute-results/random-calls.txt`, the lowest of five pinned rounds; other sessions kept the
load near 4.5, and five rounds an hour before had the same lowest to within three parts in a thousand).
A fill allocates nothing.

| Fill | From Rust: cycles | instructions | for each element | From JSL, less the loop |
|---|---:|---:|---:|---:|
| `uniform`, 96 | 2,140 | 5,113 | 22.3 cycles | 2,292 |
| `normal`, 96 | 7,221 | 10,851 | 75.2 cycles | 7,386 |
| `uniform`, 4,096 | 90,290 | 214,113 | 22.0 cycles | |
| `normal`, 4,096 | 313,591 | 462,333 | 76.6 cycles | |

The loop alone is 154 cycles, so the call from JSL is about 150 cycles over the fill in each row.

A block of Philox is ten rounds of two 32-bit products each and gives four elements, at 88 cycles a block
or so here. It is scalar code as the compiler made it: the rounds of one block follow each other, and nothing was
written to work several blocks at once, which is where a vector kernel would gain. `normal` is 53 cycles
an element over `uniform`: the quantile's two polynomials and their division for every element, and a
logarithm and a square root in f64 for the elements in the tails, about one in seven.

Against a step of training these are small and not nothing: a mask of 96 is 2,140 cycles beside AdamW's
step of about 14,000 for the layer it would mask. Weights are filled once.

Planted bugs for the fills (`compute-results/mutations-random.txt`): of 76, 75 were caught by an assertion
and none survived, the other being the control.

### What a checkpoint costs

A layer's checkpoint, weights of 12x12 and a bias of twelve under the names `weights` and `bias`: 699
bytes, 667 of them hashed (`compute-results/checkpoint-calls.txt`, the lowest of five pinned rounds; other
sessions compiled during three of them, and the build before had the same lowest to within four parts in a
thousand).

| Call | From Rust: cycles | instructions | allocations | From JSL, less the loop |
|---|---:|---:|---:|---:|
| `save` | 11,909 | 37,707 | 2 | 14,266 |
| `load` | 11,775 | 37,645 | 1 | 15,715 |

Nearly all of either is the hash. 667 bytes are eleven blocks of SHA-256, so a block is about 1,070 cycles
on 3,400 instructions, about 18 cycles a byte: this machine (an i7-10870H) has no SHA instructions, and `sha2`
works the hash in plain code here. On a processor that has them the same crate uses them; that was not
measured. What is left when the hash is taken out was not tallied.

From JSL `save` is 2,400 cycles over the call from Rust and `load` 3,900: a table walked or built, each
tensor's bytes read back or copied in and charged, a new buffer, and the hash as 64 digits. As first
written `save` from JSL was 26,431 with the loop, because it read its own checkpoint back for the hash and
so worked it twice; it takes the last 32 bytes of what it wrote and is 14,421.

A checkpoint is written when a model is, not in a step, so none of this is on a path that is hot.

Planted bugs for checkpoints (`compute-results/mutations-checkpoint.txt`): of 57, 55 were caught by an
assertion, one crashed and none survived, the other being the control. The crash reads a name without
checking that it is UTF-8; the standard library's debug check of that aborts the test binary first.

### What generated Luau costs

The dense layer of 8x12 by 12x12 with a bias and `relu`, as `native_source` writes it for a program with a
product, a loop for each step, against the same program run by the kernels from JSL
(`compute-results/lowering-calls.txt`, the lowest of five pinned rounds on a quiet machine):

| Dense 8x12x12, from JSL, with the loop | cycles | instructions |
|---|---:|---:|
| the kernels, `dense:runInto` | 1,116 | 3,107 |
| the generated Luau, as native code (`jit`) | 45,234 | 99,529 |
| the generated Luau, interpreted | 245,376 | 925,585 |

The generated source is for a machine or a check that has no kernels, not for speed: as native code it
takes about forty times as long as the kernels. Every element of every step is written to a buffer and
read back, each read works out its place in f64, and each product and each sum is rounded through a
vector. What would bring it closer (one loop for a step and the elementwise steps after it, places
counted by adding, not multiplying) is not written. Its bits are the strict reference's either way.

Exponentials and logarithms lower too, by this module's own polynomials written into the source in f64
(`compute-results/lowering-exp-calls.txt`, the lowest of five pinned rounds; another session's tests ran
on the machine through them, so these are noisy, though the lowest agree with quieter rounds of the rows
measured before). Before it times, the bench checks each lowered result bit for bit against the kernels,
and the kernels within an ulp of the value worked in f64:

| From JSL, with the loop | the kernels: cycles | lowered, `jit`: cycles | lowered, interpreted: cycles |
|---|---:|---:|---:|
| dense 8x12x12 with a bias and `sigmoid` | 2,119 | 59,438 | 286,354 |
| `softmax` of 8x12 | 2,236 | 38,252 | 125,226 |

As native code the lowered sigmoid layer takes about 28 times the kernels' time and the softmax about
17 times: each exponential is a call to a Luau function of some forty f64 operations, and each row of a
softmax is read three times. From Rust the kernels' rows did not move (`dense_sigmoid_8x12x12` 1,657
cycles). The source is for a machine or a check without the kernels; its bits are the reference's.

Planted bugs for exponentials and logarithms in generated Luau (`compute-results/mutations-lowering-exp.txt`):
of 22, 20 were caught by an assertion as written. The two survivors changed the order of a sum in f64,
which no row tested made show at f32; a row whose lanes hold 1e20, -1e20 and 1 now tells it, and both are
caught. Planted bugs for the refusal of a row number that names no row in the generated Luau and in a
program of several outputs (`compute-results/mutations-row-refusal.txt`): of 10, all 10 were caught.

Planted bugs for the staged lowering and the program as data (`compute-results/mutations-lowering.txt`):
of 41, 36 were caught by an assertion, two did not compile and two survived. One survivor was a test
missing (an output too long) and one no bug (an output that is an input never reaches the staged source);
the two that did not compile were rewritten, and with a test that tells the one loop from the staged
source, none survives.
### What a spectrum costs

A row of 1,024 samples and the magnitudes of its 513 bins (`compute-results/spectral-fast-calls.txt`, the
lowest of five pinned rounds for each branch, at loads of 2.8 to 3.3):

| Call | From Rust: cycles | instructions | allocations | From JSL, less the loop | Before: Rust | JSL |
|---|---:|---:|---:|---:|---:|---:|
| `rfft`, 1,024 samples | 8,650 | 24,511 | 1 | 8,811 | 107,345 | 107,593 |
| `magnitudes`, 513 bins | 1,583 | 3,497 | 0 | 1,760 | 1,587 | 1,773 |

The first transform was a plain radix-2 FFT in f64, one butterfly at a time, and this page said its cycles
were the butterflies'. They were not: timed apart, more than half went to working the twiddles on every
call, each a polynomial of 21 terms. What changed, every bit staying the same:

- **The twiddles of rows up to 4,096 samples are a table**, 32 KiB, worked at compile time by the function
  that works a longer row's when it runs. That alone took the call to about 50,000 cycles.
- **Half the butterflies are left out.** The samples are real, so bin `half - j` of every transform on the way
  is the conjugate of bin `j`. The sines and cosines reach their symmetries exactly, so in floating point
  that is exact too: working both gives the same bits twice. A half-length complex transform, the usual way
  to use real samples, rounds differently and would have changed them.
- **No sample is put in bit-reversed order.** Each stage reads one set of values and writes another with its
  transforms side by side, so one twiddle serves a run of lanes.
- **Four lanes at a time**, in AVX2 by hand and as the compiler makes them elsewhere, with no fused operation
  in either.

`half_the_butterflies_give_the_textbook_s_bits` holds the old transform as its reference and compares every
bit, the signs of zeros among them, for every length to 2^14, 18 rows of each, on each build; a hash taken
from the old code holds three rows of 16,384. Both hold on ARM under QEMU, where no time was measured. The
call still allocates its scratch once.

Planted bugs for the faster transform (`compute-results/mutations-spectral-fast.txt`): all 54 were caught by
an assertion. The record of the first one's follows.

Planted bugs for spectra (`compute-results/mutations-spectral.txt`): of 32, 28 were caught by an
assertion and three survived, the other being the control. Each survivor was a test missing (an output a
bin short, the scratch's allocation refused, samples out of line); with those tests none survives.

### What applications spend

JessQL's own bench suite under `jess run --profile`, at JessQL 0.1.6: the hottest lines are row-table
JSL in `engine.jsl`, closures reading `row[key]`, `table.sort` under a comparator reading a field, and
`table.clone` per result row, with 4.6 GB of allocation growth across the suite. Native calls such as
`data.argsort` barely register. The limit there is JessQL's row layout and the interpreter, not this
binder or these kernels, so neither binder work nor more numeric kernels would speed those queries.
Rook's worker journal bench needs a temporary managed target and was not run.

## History

The decision to build this engine, the experiments behind it and what was not done at the time are in
[`compute-results/history.md`](compute-results/history.md). Later work superseded several of its entries, so it is
kept apart from the figures above.
