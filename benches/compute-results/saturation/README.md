# CPU saturation campaign (RFC, issue 10)

December 2026, branch `perf/compute-saturation`. The start is `4f50940`: the RFC branch at `cd1ba8e` with `main` merged, because a yanked dependency stopped it building. The end is `c2e3d85`. After `002da3d` come three speedups for elementwise work, `5776a37`, `d18b109` and `049457d`, two for small products, `340a7ff` and `980fa8e` (which `4c66858` simplified), and one for products shared among workers, `c2e3d85`. **The next two sections of results were taken at `002da3d`. Older tables say which commit they came from.** Nothing was pushed, merged or released.

**The answer in short.**

- **One thread:** ahead of OpenBLAS at 15 of 17 shapes, level at 1000 and 1024 (1% behind in a quiet run).
- **8 threads, at `c2e3d85`, workers kept awake:** ahead of the best rival on 7 of 9 shapes, level at 512, 3% behind at 1024.
- **8 threads, at `c2e3d85`, workers that sleep between calls:** ahead on 4 of 9 shapes (20% at 128), level at 100x1000x400. Behind on 4: 11% at 200x1000x1000, 7% at 256, 4% at 1024, 3% at 512. If the calling thread is one of the workers, 256 and 200x1000x1000 are level too.
- **Other libraries:** ahead of matrixmultiply at all 17 one-thread shapes, and of BLIS at all 17 (by 2% at 1000 and 1024).
- **CubeCL:** we win products by 24 to 28%. At `049457d`, across four memory layouts, we are ahead on the fast polynomial, the strict chain and the workload. The other four depend on the layout: residual Fast is from 5% ahead to 3% behind, residual Strict from 1% ahead to 3% behind, the fast chain from 11% ahead to 1% behind, and the strict polynomial from 14% ahead to 2% behind.
- **Small products:** at `4c66858`, LIBXSMM beats us by 10% at 32, 5% at 64, 4% at 2, 3% at 8 and 2% at 16. We beat it by 14% at 4 and 3% at 48. It builds machine code while running, which L3i may not do.
- **Not saturated:** elementwise work, tiny calls, small products, 1000 square and up.
- **ARM:** the tests pass under QEMU. Its speed was not measured. AVX-512 was not run at all.

## Machine and method

- i7-10870H: 8 cores, 16 threads, AVX2 and FMA, no AVX-512. Caches: 32 KiB, 256 KiB, 16 MiB. Laptop, shared with a desktop and another agent.
- A core does two fused multiply-adds of 8 numbers each cycle, 16 in all. So the least a Fast product can take is `m * k * n / 16` cycles. Strict needs twice that, because it multiplies and adds separately.
- Versions being compared ran alternately, on a core whose two threads were both idle. The lowest median per row is kept. Every one-thread table has rows for libraries whose code didn't change. When those move by more than about 4%, distrust the rows beside them.
- Competitors: OpenBLAS 0.3.34, BLIS 2.0, matrixmultiply. Same process, same inputs, packing included, results checked against an independent bound.
- **Cross-session numbers don't compare.** Earlier figures in `compute-results.md` used OpenBLAS 0.3.29.

Reproduce: `scripts/compute_compare.sh compute_matrix` (with `L3I_BENCH_SHAPES`, `L3I_BENCH_ONLY`, `L3I_BENCH_BLAS`, `L3I_BENCH_THREADS`, `L3I_BENCH_EXECUTOR=awake`), `compute_elementwise`, `compute_int8`. Raw numbers: `gemm-one-thread.txt`, `gemm-irregular.txt`, `gemm-threads.txt`, `gemm-prefetch.txt`, `elementwise.txt`, `mutations.txt`, `aarch64-qemu.txt`. **The one-thread files hold two rounds, though their headers say three.** The per-step tables below were read from the terminal while working. Only the final tables were saved.

How the threaded tables were taken: first wait until the other programs on the machine use under 60% of one core, then run one short round. If they used more while it ran, throw it out. Keep up to four clean rounds and report the lowest median. Three faults showed up and were fixed or worked around before the numbers below:

- **Other builds.** An earlier threaded table ran while another project's build was running, and was thrown out.
- **The bench's own awake workers.** Two could share a core, and one then waited 3 ms for its turn. Fixed in `f866b58`.
- **The first row and shared processes.** Two spinning libraries in one process fight over cores. So awake rows run one library per process, after a shape that is dropped.

## Final results, one thread, `002da3d`

Fast, cycles, lowest median of 3 rounds (`gemm-one-thread-002da3d.txt`). **Another agent was building during this run.** It slowed 1000 and 1024, so those two rows come from a quieter run later, 3 rounds. The other rows match quiet runs.

| Shape | Ours | OpenBLAS | BLIS | matrixmultiply |
|---|---:|---:|---:|---:|
| 2x2x2 | 204 | 418 | 3,864 | 287 |
| 8x8x8 | 254 | 608 | 3,952 | 335 |
| 16x16x16 | 532 | 1,132 | 4,265 | 1,033 |
| 32x32x32 | 2,605 | 5,135 | 6,414 | 4,462 |
| 48x48x48 | 7,929 | 11,249 | 11,984 | 12,952 |
| 64x64x64 | 18,088 | 26,064 | 23,308 | 28,434 |
| 128x128x128 | 154,978 | 172,440 | 165,394 | 193,357 |
| 256x256x256 | 1.153M | 1.244M | 1.296M | 1.430M |
| 512x512x512 | 9.26M | 9.56M | 9.84M | 11.11M |
| 1000x1000x1000 | 70.1M | 69.3M | 71.7M | 80.5M |
| 1024x1024x1024 | 75.8M | 75.4M | 77.5M | 89.6M |
| 12x128x128 | 14,251 | 23,799 | 20,968 | 33,551 |
| 31x127x17 | 8,297 | 12,088 | 13,904 | 14,322 |
| 1000x4x8 | 7,134 | 12,965 | 10,736 | 10,939 |
| 16x16x1000 | 21,115 | 34,483 | 28,666 | 34,997 |
| 100x8x100 | 8,118 | 12,185 | 12,911 | 14,204 |
| 1000x16x16 | 21,550 | 41,834 | 25,786 | 46,516 |

## 8 threads, `002da3d`

Microseconds, lowest median of 3 rounds, one library per process (`gemm-threads-002da3d.txt`). Load average 2 at the start. Two earlier runs were thrown out: another agent's builds made every library about 1.5 times as slow.

| Shape | Awake workers | Sleeping workers | Best OpenBLAS | BLIS |
|---|---:|---:|---:|---:|
| 128x128x128 | 11.9 | 19.6 | 13.7 | 13.0 |
| 200x200x200 | 26.8 | 29.4 | 38.1 | 34.4 |
| 256x256x256 | 54.7 | 62.2 | 58.8 | 67.7 |
| 512x512x512 | 380.4 | 382.6 | 391.7 | 403.9 |
| 1024x1024x1024 | 2,986 | 3,042 | 2,784 | 2,952 |
| 100x1000x400 | 140.1 | 155.4 | 164.2 | 181.5 |
| 100x1000x1000 | 300.5 | 314.4 | 359.0 | 434.2 |
| 50x512x512 | 51.0 | 57.5 | 64.5 | 108.4 |
| 200x1000x1000 | 571.4 | 614.0 | 600.7 | 816.6 |

## Earlier results, `35ccc6b`

One thread, Fast, cycles, lowest median of 3 rounds (`gemm-one-thread-final.txt`).

| Shape | Ours | OpenBLAS | BLIS | matrixmultiply |
|---|---:|---:|---:|---:|
| 2x2x2 | 367 | 420 | 3,848 | 286 |
| 8x8x8 | 530 | 603 | 3,932 | 337 |
| 16x16x16 | 911 | 1,139 | 4,206 | 1,028 |
| 32x32x32 | 3,122 | 5,064 | 6,428 | 4,416 |
| 48x48x48 | 8,509 | 11,121 | 11,940 | 12,721 |
| 64x64x64 | 18,978 | 26,078 | 23,178 | 27,807 |
| 128x128x128 | 156,245 | 171,135 | 158,858 | 191,913 |
| 256x256x256 | 1.178M | 1.246M | 1.297M | 1.427M |
| 512x512x512 | 9.28M | 9.60M | 9.89M | 11.03M |
| 1000x1000x1000 | 70.0M | 70.1M | 73.3M | 80.4M |
| 1024x1024x1024 | 76.9M | 76.1M | 78.9M | 91.7M |
| 12x128x128 | 14,551 | 23,590 | 20,619 | 31,828 |
| 31x127x17 | 8,714 | 12,062 | 13,813 | 14,241 |
| 1000x4x8 | 12,799 | 12,882 | 10,652 | 10,892 |
| 16x16x1000 | 21,838 | 33,536 | 28,008 | 33,564 |
| 100x8x100 | 10,169 | 12,060 | 12,746 | 13,812 |
| 1000x16x16 | 26,582 | 41,146 | 25,383 | 46,048 |

8 threads, microseconds, lowest median of the clean rounds (`gemm-threads-final.txt`). **Some rows have only one or two clean rounds, 35 jobs stopped short of four, so treat gaps of 2% or less as ties.**

| Shape | Awake workers | Sleeping workers | Best OpenBLAS | BLIS |
|---|---:|---:|---:|---:|
| 128x128x128 | 12.2 | 19.2 | 14.6 | 13.0 |
| 200x200x200 | 26.1 | 27.5 | 37.4 | 34.5 |
| 256x256x256 | 54.0 | 61.1 | 56.5 | 66.6 |
| 512x512x512 | 346.2 | 363.1 | 345.5 | 375.1 |
| 1024x1024x1024 | 2,719 | 2,839 | 2,681 | 2,788 |
| 100x1000x400 | 135.6 | 152.1 | 150.6 | 166.6 |
| 100x1000x1000 | 268.4 | 284.0 | 340.4 | 405.7 |
| 50x512x512 | 48.3 | 54.4 | 60.4 | 108.3 |
| 200x1000x1000 | 517.8 | 631.3 | 521.4 | 772.4 |

The sleeping column doesn't match the earlier sleeping table. That one ran all libraries in one process and this one runs each alone. Compare columns here only with each other.

## Start against end, one thread, Fast, thousands of cycles (end is `6272863`)

| Shape | Start | End | Change | OpenBLAS | BLIS | matrixmultiply |
|---|---:|---:|---:|---:|---:|---:|
| 2x2x2 | 0.37 | 0.37 | +2% | 0.42 | 3.85 | 0.29 |
| 8x8x8 | 0.92 | 0.54 | -42% | 0.60 | 3.92 | 0.33 |
| 16x16x16 | 1.22 | 0.91 | -25% | 1.13 | 4.2 | 1.02 |
| 32x32x32 | 4.03 | 3.24 | -20% | 5.06 | 6.4 | 4.42 |
| 64x64x64 | 24.4 | 20.2 | -17% | 26.1 | 23.0 | 27.8 |
| 128x128x128 | 169 | 158 | -6% | 172 | 159 to 165 | 193 |
| 256x256x256 | 1,289 | 1,184 | -8% | 1,254 | 1,298 | 1,430 to 1,484 |
| 512x512x512 | 10,223 | 9,386 | -8% | 9,550 | 9,860 | 11,200 |
| 1000x1000x1000 | 81,958 | 73,124 | -11% | 69,883 | 72,794 | 81,000 |
| 1024x1024x1024 | 84,891 | 78,043 | -8% | 75,990 | 78,080 | 91,600 |
| 12x128x128 | 25.7 | 14.4 | -44% | 23.7 | 18.4 | 32.3 |
| 31x127x17 | 12.9 | 8.8 | -32% | 12.1 | 13.8 | 14.2 |
| 1000x4x8 | 25.2 | 12.8 | -49% | 13.7 | 10.8 | 11.0 |
| 16x16x1000 | 39.0 | 29.4 | -25% | 33.3 | 26.9 | 33.4 |
| 100x8x100 | 18.1 | 12.6 | -30% | 12.1 | 12.8 | 14.0 |
| 1000x16x16 | 34.8 | 29.4 | -16% | 41.4 | 25.6 | 45.1 |

Strict improved too: 48% fewer cycles at 1000x4x8, 23% at 31x127x17, 2 to 3% at large sizes. No one-thread row got slower by more than 2%. The 1x64x64 and 64x64x1 rows moved by 1 to 2%, which is noise.

## Start against end, several threads, microseconds, lowest median of the clean rounds (end is `f866b58`)

Workers that sleep between calls (rayon), which is how most hosts will run this. 8 threads on 8 cores.

| Shape | Start | End | Change | Best OpenBLAS | BLIS | Against OpenBLAS |
|---|---:|---:|---:|---:|---:|---|
| 128x128x128 | 40.4 | 19.4 | -52% | 12.2 | 12.7 | 59% behind |
| 200x200x200 | 73.2 | 29.1 | -60% | 33.1 | 34.4 | 12% ahead |
| 256x256x256 | 117.7 | 60.5 | -49% | 52.6 | 63.1 | 15% behind |
| 512x512x512 | 459.6 | 369.6 | -20% | 340.9 | 368.0 | 8% behind |
| 1024x1024x1024 | 3,270 | 2,843 | -13% | 2,785 | 2,686 | 2% behind |
| 100x1000x400 | 249.3 | 148.0 | -41% | 146.4 | 160.2 | level |
| 100x1000x1000 | 583.5 | 292.3 | -50% | 323.7 | 397.9 | 10% ahead |
| 50x512x512 | 148.4 | 52.9 | -64% | 56.6 | 104.8 | 7% ahead |
| 200x1000x1000 | 860.1 | 584.3 | -32% | 506.6 | 759.8 | 15% behind |

Workers that stay awake, 8 threads. OpenBLAS's threads also stay awake between calls. The starting code has no such row, because it lacked this executor.

| Shape | End | Best OpenBLAS | BLIS | Against OpenBLAS |
|---|---:|---:|---:|---|
| 128x128x128 | 12.1 | 14.1 | 12.9 | 14% ahead |
| 200x200x200 | 26.3 | 37.1 | 36.4 | 29% ahead |
| 256x256x256 | 53.3 | 56.9 | 75.4 | 6% ahead |
| 512x512x512 | 349.8 | 345.6 | 381.9 | 1% behind |
| 1024x1024x1024 | 2,707 | 2,600 | 2,755 | 4% behind |
| 100x1000x400 | 134.3 | 150.9 | 166.5 | 11% ahead |
| 100x1000x1000 | 291.1 | 326.4 | 394.0 | 11% ahead |
| 50x512x512 | 47.7 | 59.6 | 107.7 | 20% ahead |
| 200x1000x1000 | 503.3 | 512.9 | 751.2 | 2% ahead |

With 4 awake threads: ahead of the best OpenBLAS by 2% at 512, 4% at 256, 5 to 12% on the rest, 27% at 128. Level at 200x1000x1000, 2% behind at 1024. **BLIS is ahead of both at 1024 in some rows; its best is 2,663 with sleeping workers.** The 60% limit on other programs still allows some noise, so treat gaps of 2% or less as ties.

Where the threaded time went, found by changing one thing at a time:

- **Waking workers.** At 128 the awake executor alone takes 19 to 12 microseconds, with no library change.
- **One thread clearing the shared packing.** Every other worker waited for it. Each now clears its own part.
- **Wide products, few rows.** Each worker packed all of a large `b` and used it few times. Splitting by columns cuts that.

## Elementwise, lowest cycles, against a handwritten loop over the same graph

Start here is `6d89111`, the commit before this part of the work. The ceiling is a plain compiled loop holding the whole graph in registers.

| Program | Numbers | Start | End | Change | Handwritten |
|---|---:|---:|---:|---:|---:|
| Polynomial, Fast | 16 | 1,005 | 560 | -44% | 30 |
| Polynomial, Fast | 4,096 | 7,643 | 4,462 | -42% | 3,600 |
| Polynomial, Fast | 1,048,576 | 2.06M | 1.34M | -35% | 1.16M to 1.21M |
| Chain, Fast | 4,096 | 8,144 | 6,709 | -18% | 5,200 |
| Chain, Fast | 1,048,576 | 2.15M | 1.94M | -10% | 1.44M |
| Residual, Fast | 4,096 | 6,829 | 5,855 | -14% | 2,600 |
| Residual, Fast | 1,048,576 | 1.75M | 1.45M | -17% | 1.05M |

Strict is 10 to 48% faster up to 256 numbers, and flat (-1 to +3%) from 65,536 up.

## Quantized, median microseconds, one thread

| Product | Start | End | Change |
|---|---:|---:|---:|
| int8, 64 x 1024 | 2.55 | 1.84 | -28% |
| int8, 1024 x 1024 | 44.4 | 32.2 | -28% |
| int4, 64 x 1024 | 4.08 | 1.54 | -62% |
| int4, 1024 x 1024 | 66.3 | 25.8 | -61% |

One row is unchanged. Results are exact before and after.

## Small products against LIBXSMM, one thread, lowest cycles of 3 runs

LIBXSMM 2.1.0, called through `libxsmm-shim.c`. Raw numbers: `libxsmm.txt`. Its time includes looking up its own code, but making that code happens before timing starts. Only Fast mode was compared.

| Shape | Ours | LIBXSMM | Ours against it | Least possible |
|---|---:|---:|---:|---:|
| 2x2x2 | 204 | 196 | +4% | 1 |
| 4x4x4 | 186 | 218 | -15% | 4 |
| 8x8x8 | 255 | 247 | +3% | 32 |
| 16x16x16 | 520 | 531 | -2% | 256 |
| 32x32x32 | 2,608 | 2,318 | +13% | 2,048 |
| 48x48x48 | 7,822 | 8,019 | -2% | 6,912 |
| 64x64x64 | 18,069 | 17,109 | +6% | 16,384 |

Taken at `002da3d`, both in one session. Again at `4c66858`, lowest of 5 runs each, alternating (`libxsmm-4c66858.txt`):

| Shape | Ours | LIBXSMM | Ours against it |
|---|---:|---:|---:|
| 2x2x2 | 203 | 195 | +4% |
| 4x4x4 | 188 | 219 | -14% |
| 8x8x8 | 257 | 249 | +3% |
| 16x16x16 | 543 | 533 | +2% |
| 32x32x32 | 2,554 | 2,317 | +10% |
| 48x48x48 | 7,811 | 8,019 | -3% |
| 64x64x64 | 17,980 | 17,067 | +5% |

**What the gap was.** Counters showed the chip limited by how many instructions it can issue. At 32, before `1c43665`, 10,450 operations at 4 per cycle took 2,612 of 2,930 cycles, and another 130 cycles of slots went unfilled. Each call of a 6-row kernel ran about 174 instructions besides its arithmetic, each block in it 67, and each step 22.2 where 20 are needed. Shapes that vary only `m`, `k` or `n` gave those numbers. At 8 square, 610 of 1,039 instructions were setup, counted by tracing one call.

## Against CubeCL's CPU backend, one thread, cycles

CubeCL 0.11.3, best of its three widths, each side in its own process. Raw numbers: `cubecl.txt`. **Only cycles are compared. The columns named `median` and `min` count instructions, and no elapsed time was recorded.** The cycles include everything CubeCL does to hand out work, so this isn't a comparison of loops alone. Taken at `2ac3376`, lowest of 2 runs.

| Work | Ours | CubeCL | Ours against it |
|---|---:|---:|---:|
| Polynomial, Fast, a million numbers | 1.49M | 1.76M | -16% |
| Chain, Fast, a million | 2.11M | 2.34M | -10% |
| Residual, Fast, a million | 1.70M | 1.83M | -7% |
| Polynomial, Strict, a million | 2.67M | 2.55M | **+5%** |
| Chain, Strict, a million | 2.54M | 2.97M | -15% |
| Residual, Strict, a million | 1.99M | 1.78M | **+12%** |
| Product 240 square, Fast | 0.99M | 1.78M | -44% |
| Product 384 square, Fast | 4.06M | 6.57M | -38% |
| Product 240 square, Strict | 1.85M | 2.83M | -35% |

**Later runs at `002da3d` are worse for us.** The first (`cubecl-002da3d.txt`) was disturbed by builds. Then 57 alternating rounds with the old benchmark had CubeCL ahead by 7 to 37% on 5 of 6 tests. That benchmark had two flaws against us: our buffers started 16 bytes past a cache line, and our side moved itself to core 0, busy or not. With both fixed, the lowest of 19 alternating rounds (`cubecl-aligned.txt`), million numbers, one thread, cycles:

| Work | Ours | CubeCL | Ours against it |
|---|---:|---:|---:|
| Polynomial, Fast | 1.39M | 1.31M | **+6%** |
| Chain, Fast | 2.01M | 1.96M | **+3%** |
| Residual, Fast | 1.59M | 1.29M | **+23%** |
| Polynomial, Strict | 2.26M | 2.06M | **+9%** |
| Chain, Strict | 2.31M | 2.52M | -8% |
| Residual, Strict | 1.83M | 1.38M | **+32%** |

CubeCL's row is the best of three widths, so it gets three tries a round to our one. Programs sharing the machine moved medians by up to 50%, so only the lowest is compared. Products, in the disturbed run: ours 24 to 28% ahead. The cause is not proven. The likely one is that CubeCL runs a whole formula in one loop, where ours goes through memory between pieces of at most three steps.

**Where the residual's time goes**, counted over 4,096 numbers in Fast mode. We issue 15,135 operations and the handwritten loop 5,444. At 4 a cycle ours need 3,784 of the 5,831 cycles taken. Another 936 issue slots (234 cycles) went unfilled. First-level cache misses are 176 against 96, and false address conflicts 815 against 999. Reading the machine code, the three loops need about 20 operations for each 8 numbers (about 10,500 in all), so they are compiled about as tightly as they can be. The other 4,600 or so are probably setup and calls. At a million numbers those loops would take about 0.67M of the 1.39M cycles, so much of the rest is probably waiting for memory. Prefetching did not help.

At 16 numbers CubeCL takes 210,000 cycles or more per run, against 1,300 to 1,800 for ours with this harness's overhead.

## Where a tiny call's time goes

One 16-number polynomial takes about 540 clock ticks with probes, of which the probes cost a good part. Setting up inputs took 58, charging the budget 44, choosing the loop and binding its operands 60, the arithmetic 40. So the arithmetic is under a tenth. Two fixes (`ebb2982`, `2ac3376`) took 5 to 13% off.

## How close to the limit

| Product | Cycles over the least possible | Share of peak |
|---|---:|---:|
| 64x64x64 | 20,156 / 16,384 | 81% |
| 256x256x256 | 1,183,515 / 1,048,576 | 89% |
| 512x512x512 | 9,385,522 / 8,388,608 | 89% |
| 1000x1000x1000 | 73.1M / 62.5M | 85% |
| 1024x1024x1024 | 78.0M / 67.1M | 86% |

- Kernels alone, all data in the first-level cache, ran at 103% of the limit in a standalone probe. The inner loop is 20 instructions per step of `k`, no spills.
- Writing the output costs 14% more when it isn't cached; reading `a` and `b` about 2%. Packing `b` costs about 3%.
- 1024 is slower than 1000 for every library, as power-of-two sizes fight over the same cache slots.
- Elementwise: at 4,096 numbers the polynomial takes 1.2 times the handwritten loop, the chain 1.3 and the residual 2.3.

## Experiments kept

| Commit | What it does | Evidence |
|---|---|---|
| `05c97b3` | Passes 256 deep, 96 wide | 256 to 1024 square: -4 to -6% |
| `06e04e8` | Explicit kernels for every block size | 256: 1.287M to 1.177M; 31x127x17: -11%. 13 KB of code |
| `4faa029` | Read a small `b` in place | 8x8x8: -35%; 12x128x128: -44%. Limits from a 60-shape grid |
| `052392b` | Even out the last row groups | 8x8x8: -8%; 20x20x20: +2% |
| `be4a18c` | Share rows evenly among workers | 100x1000x400, packed ahead: -15% |
| `6d89111` | Pack a small `b` once for all workers | 8 threads, 200 and 256 square: -13% |
| `f38fd05` | Small scratch on the stack | Runs of 16 to 256 numbers: -8 to -19% |
| `efc8d5a` | One loop for polynomials | Fast: -34 to -40%. 71 KB of code |
| `30895fb` | Three steps in a Fast loop | -8 to -23%. **2.2 MB of code, 12 s more build** |
| `6272863` | int8 and int4 rows share a pass | -28% and -62% |
| `8c973b0` | Workers clear the shared packing themselves, and share it up to 8 MiB | 8 threads: 256 square -20 to -30%, 512 -4 to -12% |
| `ebb2982` | Raise the recorded peak only when it rises | Runs of 16 to 64 numbers: -3 to -5% |
| `2ac3376` | Bind a small run's inputs in place | The same runs: another -2 to -9% |
| `35ccc6b` | One kernel call for a strip of column blocks | Fast: 16x16x1000 and 100x8x100 -22 to -24%, 64 -7%, 1024 -4%. Strict 100x1000x400 and 1000x4x8 **+2%**. 21 KB of code |
| `664c728` | Lane mask from a table | Small products: -1 to -5%; 1000x16x16 Fast **+2%**, 100x8x100 Strict **+1%** |
| `af33419` | A program that is one product skips the general setup; products of one unpacked pass get their own function | 2, 4 and 8 square: -42 to -48%. 16: -27%, 32: -9%. Prepared weights at 8 and 16 square: **+3 to +4%** |
| `1c43665` | One kernel call for every full row group | 1000x4x8 -42%, 1000x16x16 -17%, 16 and 32 -6%, 48 -4%, 64 -3%, 64x8x7 and 100x3x3 -22 to -30%. 2x2x2 Fast **+3%**. 6 KB of code |
| `c927f83` | Products read in place skip the general entry; small rows and columns use their own kernels | 4, 8: -13 to -16%. 16: -9%. 16x16x1 -83%, 1x16x16 -31%, 1x50x10 -33 to -44%. 1x64x64 Fast **+5%**, some prepared weights **+2 to +3%** |
| `002da3d` | Groups of five rows for one column block | 10x10x10 -10%, 10x4x4 -6%, 16 square -2 to -6%. 8 square Fast +3%, which it does not touch, in one run |
| `dd27ad0` | Split wide products by columns | 8 threads: 50x512x512 -47%, 100x1000x1000 -30%, 100x1000x400 -20% |

`08cd6f4`, `7f837e0` and `f866b58` change only the benchmarks.

## Experiments rejected

| Idea | Result |
|---|---|
| BLIS loop order with packed `a` (RFC's G1) | 116 to 119% of the limit, against 109 to 115% for the existing order with unpacked `a` |
| Packing `a` in the existing order | Slower |
| Prefetching the next output rows, or `a` | Tried three times. An early run gave -2 to -4%, but 12 clean rounds gave +3% to -2% (slower in 8). `gemm-prefetch.txt` |
| Prefetching the next rows while packing `b`; depth 384 past half a million elements | Up to 3% slower when quiet |
| Packing by rows of `b` instead of by column block | Level, 4% slower at 100x1000x400 |
| Depth 320 or 384; width 144, 160 and up | Slower up to 512. Depth 384 gave -3 to -4% at 1000 and 1024 in one run, not repeated when quiet |
| Pack and multiply in one step, so sleeping workers wake once | A version that waits on other tasks, which the executor contract forbids, gained 6 to 9% at 256 and 0 to 3% elsewhere, none at 128. One that doesn't wait would gain less, so it was not built |
| The strip kernel for single blocks too | 1000x4x8: +21%, so lone blocks keep their own version |
| Depth 384, widths 128 and 160, tried again with the strip kernel | Level or 1 to 2% slower at 1000 and 1024, up to 5% at 512 |
| Building the mask only for partial blocks | 100x8x100: +2 to +4%. The table was better |
| Splitting work into 2 or 4 pieces per worker | Mostly slower; only 128 packed ahead improved |
| Columns on square products (256, 400) | Up to +70%, so only products twice as wide as tall split |
| Always reading `b` in place | Up to 2 times slower past 256 square |
| Sharing every packing among workers | **Overturned:** 100x1000x400 was +5% because one thread cleared the memory. Kept in `8c973b0` |
| One pass for a single int4 row | +28%, so leftover rows keep the old kernel |
| One function call for each row group of a small product | Up to 32% slower (1000x4x8): each call repeated its setup |
| Fewer address steps in the block kernels' loops | Within 2% either way; 256 square +1.8% |
| One call for all row groups, the compiler seeing how the rows of `a` are spaced | 128 to 256: +9 to +12%, as it rebuilt six addresses every step. An empty `asm!` hides the spacing and fixed it (`1c43665`) |
| Groups of five rows at any width | 16x16x1000 Fast +8%, 22x32x32 +4%, so only single column blocks get them |
| The in-place check inside the general entry | 2x2x2 +8%, prepared weights +1 to +6%, so it moved to the lone product's path |
| Elementwise chunks of 512 or 768 numbers instead of 1,024 | Residual at 4,096 numbers: -6 to -11%. Nearly everything else +1 to +8%, 8 rounds |
| Chunks of 512 only where a formula holds two or more values in scratch, at `c37f933` | Residual, 4 memory layouts: 1,000 numbers -9 to -12%, 4,096 -1 to -4%. But 16,384 -1 to +5%, 65,536 -7 to +6%, a million -8 to +3%. From 16,384 up, only Fast at a million was faster in every layout (0 to 7%); Fast at 16,384 was slower in every one (1 to 5%). Too small to pass CubeCL. 6 rounds, `short-chunks.txt` |
| Starting buffers of 16 KiB and up on a page, so the engine's own inputs and outputs share a place, at `9512e35` | Where the engine makes the output, polynomials at 16,384 -8 to -10% in three of four layouts, but +44 to +97% from 65,536 up in the default one (likely the allocator, not checked). Where the caller gives a plain `Vec`, 16 bytes into a page, polynomials at 16,384 +11 to +16%: it makes that output a bad place. 4 rounds, `page-aligned.txt` |
| Polynomial loops that go backward, 32 numbers at a time, when the output is in a bad place, at `64d2c78` | False conflicts mostly fell by more than half, though less at 64 bytes. At a million, strict bad places -2 to -6% but one +4%; fast ones +1 to +15%. Places that keep the old loop got slower too: 0 to 8%. The binary grew 0.4 MB. 3 processes, `backward.txt` |
| Groups of five rows in one call for every leftover, at `d9c2ba1` | 32 and 64 square -1% or less, so this isn't LIBXSMM's lead. 20 and 25 rows -4 to -5%, but 26 and 256 Fast +2 to +3%. Kept only for leftovers of 1 and 3 rows |
| The fused loop for 4, 5 and 6 rows written by hand, to save the compiler's address steps (82 operations for four products, not 89), at `340a7ff` | Level or slower: 32 square +1.5%, 16 square +6%, 64 level. Six rows are limited by multiply-adds, not by operations. `fused-fours.patch.txt` |
| The last eight rows' single call in a function of its own, or behind a check every size makes | Own function: 8x8x32 +4 to +5% instead of -10 to -15%. Checked by every size: 4 square Strict +9%. 4 rounds |
| A step that squares its running value, for the residual graph | Not built: it would fit that one benchmark. The general fix is one loop for a whole graph |
| One call for two leftover row groups alike | 20x32x32 and 32 square -2 to -4%. 4, 8 and 16 square Fast +2 to +4% (+5% at 16 without the limit to wide outputs), though that code isn't reached there. 64 and up level |
| The same with groups of five rows at any width | Level with the row above, 16x16x1000 Fast +2% |
| Elementwise registers 80 numbers further apart, so they don't start 4,096 bytes from each other | Residual +2 to +6% past 4,096 numbers, chains up to +13%. False conflicts went up: 815 to 1,766 per run of residual Fast |
| Prefetching the next elementwise chunk while working on this one: inputs only, or inputs and output, into the first or second cache | +12 to +50% from 65,536 numbers up, -4 to +3% at 16,384. 5 rounds |
| Elementwise chunks of 1,536 or 2,048 numbers | Never clearly faster. Residual +6 to +32% from 4,096 numbers up, chains up to +22%. 6 rounds |
| OpenBLAS's split accumulation | Not tried: it changes the result bits, which Fast promises not to |
| Vector kernels for every tiny product | 2x2x2: +13%. The textbook loop keeps products of 16 steps or fewer |
| Sharing products from a quarter million multiply-adds, or from 128 thousand, at `3aacd36` | Awake workers gain up to 69%, but 8 sleeping workers lose 36 to 59% on shapes newly split in two or three, and up to 115% at 64 cubed from 128 thousand. `c2e3d85` keeps the start at a million (`sharing.txt`) |
| Depth 384 and 512, tried again with every core busy, at `c2e3d85` | Eight one-thread 128x1024x1024 at once: 384 level, 512 +9%. 8 threads: 384 -1 to +6%, 512 +2 to +12% (`all-cores.txt`) |
| Sharing every large product by columns, so each worker's slice of `b` stays in its own second-level cache, at `c2e3d85` | 8 threads, 5 rounds: 768 to 1536 square +2 to +5%, 1024 +2%. Only 1024x1024x512 gained, -1 to -6%. 256 square more than doubled (`column-shares.txt`) |
| Each worker packs its own `b`, so sleeping workers wake once a call, at `c2e3d85` | 8 threads: 256 square +4 to +11%, 512 +3 to +4%, 200x1000x1000 0 to +3%. Packing once is worth more than the second wake (`own-packing.txt`) |

## Not done

- CubeCL's elapsed times, and any threaded CubeCL comparison. LIBXSMM in Strict mode, with threads, or past 64.
- Hardware counters beyond cycles, instructions and cache misses: no tool for split loads or page misses was used.
- AVX-512: no hardware.
- AArch64 speed: QEMU can't show it. It takes the same new elementwise loops, so it needs a real machine before release.
- An awake-thread row for the starting code: it lacked that executor, so its gain there can't be stated.

## Validation

- Every commit: `cargo fmt`, pedantic Clippy, `cargo test --workspace --all-features`.
- Each change got tests at its edges, and planted bugs that the tests had to catch.
- A planted bug in stack scratch was dropped: it only changed what the buffer starts as, which nothing can observe.
- The test gate ran on the final code, `002da3d`. ARM, Rust 1.95 and packaging ran on the same library code, one added test earlier.
- ARM: cross-built with clang, run under `qemu-aarch64-static`. 97 compute tests pass and, at `35ccc6b`, 11 quantized tests (`aarch64-qemu.txt`). Correctness only.
- Rust 1.95 (the lowest supported): `cargo check --all-features` passes, with `DREAM_NET_NATIVE_LTO=off` because a dependency failed to link otherwise.
- Packaging: `cargo package` builds the archive (1,159 files, 4 MiB packed), and the packaged copy compiles. It warns that one dependency version is yanked.
- Planted bugs, full run at `002da3d` (its raw file was replaced by the later run's): 211 bugs, 205 caught by a failing test, 6 by crashing the test run, none missed. One control change, which must pass, passed (`mutations.txt`). Earlier partial runs missed two: one was a guard that no longer did anything (removed), one a missing test for long single columns (added).

## After the full planted-bug run: `5776a37`

A program that is one formula, run on one thread, now skips the setup meant for programs with many stages. Programs of 16 and 64 numbers take 6 to 11% fewer cycles, and larger ones are level or slightly faster (`lone-formula.txt`). Small products moved by -5 to +3%, about the spread unrelated builds show, so a small slowdown can't be ruled out. The test gate passes. Its three planted bugs are caught; the first round missed one (helper threads never used), which got a test, and another showed a check that did nothing, which was removed.

Then every planted bug was run again at `128e515`'s library code: 214 bugs, 208 caught by a failing test, 5 by crashing the test run, 1 missed (a formula's scratch isn't charged; the shortcut had taken the tests that covered it). `128e515` adds a test, and a rerun of that bug is caught. At `5776a37` 98 ARM tests pass under QEMU and Rust 1.95 checks; the gate and packaging pass at `128e515`, which adds only a test. **The comparison tables above are from `002da3d`, one speedup earlier.**

## A prototype not yet in L3i: values handed on in registers

Hypothesis: prebuilt functions, each doing one or a few operations on 32 numbers and jumping to the next with the values still in registers, remove the trips through memory without generating code. Standalone prototypes, Fast mode, FMA, one thread, results identical to the bit (`threaded-prototype/`; build with `rustc -O --edition 2024`). Time against the tiles as L3i cuts them, 2 runs of each, where 1.00 is level:

| Numbers | Residual, handed on | Residual, one loop | Chain, one operation a function | Chain, two | Chain, one loop |
|---|---:|---:|---:|---:|---:|
| 1,024 | 0.92 to 0.93 | 0.76 to 0.79 | 1.22 to 1.25 | 1.18 to 1.21 | 1.34 to 1.40 |
| 4,096 | 0.98 to 1.01 | 0.78 to 0.81 | 1.18 to 1.19 | 1.11 | 1.29 to 1.30 |
| 16,384 | 0.92 to 0.99 | 0.74 to 0.81 | 1.14 to 1.15 | 1.10 to 1.11 | 1.24 |
| 65,536 | 0.86 | 0.80 to 0.81 | 0.96 to 0.97 | 0.94 to 0.95 | 0.97 |
| 1,048,576 | 0.83 to 0.84 | 0.78 to 0.79 | 0.85 | 0.83 to 0.85 | 0.83 to 0.84 |

So it saves 15 to 17% at a million numbers on both graphs, but costs a chain 10 to 25% when the data fits in the caches, where even a single loop loses to tiles. The likely reason is that each number then waits for a long line of operations, with too few numbers in flight to hide it. If built, it should run only on large outputs. Open questions: values read again later than eight registers can hold, the number of functions to compile, and that stable Rust does not promise the jumps (LLVM made them here).

**Built into L3i, then reverted** (`threaded-prototype/links.rs.txt`, called from `kernels::elementwise`). One operation a function, values read again kept in a 32-number block, both modes. With the size limit lowered to 32, all 106 compute tests passed. Against the same code with the new path turned off, lowest of 5 rounds:

| Graph | 4,096 | 16,384 | 65,536 | 1,048,576 |
|---|---:|---:|---:|---:|
| Polynomial, Strict | +4% | level | -8% | -8% |
| Polynomial, Fast | +15% | +7% | -1% | -2% |
| Chain, Strict | +41% | +32% | +16% | +8% |
| Chain, Fast | +31% | +22% | +9% | +3% |
| Residual, Strict | +31% | +44% | +17% | +12% |
| Residual, Fast | +31% | +36% | +15% | +11% |

The handwritten loop, which is the same in both, moved by -1 to +8%, so differences under about 8% prove little. The prototypes did not carry over: they had larger functions made for the graph, and kept a value in registers rather than in memory. The polynomial's gain probably comes from joining the step before the Horner loop to it, which needs no links.

## After that: `d18b109`, polynomials

A polynomial's loop now begins with the product and sum before it, which was a loop of its own, through memory. Cycles against `f75b2f1`, 6 rounds: 16 numbers -25% Fast and -22% Strict, 256 numbers -23% and -12%, 4,096 numbers -8 to -12% Fast, Strict level. At 65,536 and a million, Fast gained 11 to 16% in four memory layouts forced with `MALLOC_MMAP_THRESHOLD_`, but 0 to 3% in the default one. Results are the same to the bit. The benchmark program grows by 0.36 MB of 129 MB. The residual graph looked 13% slower at first, but it doesn't use the new loop, and its ratio moved between 9% faster and 9% slower with the layout. **So small differences in the earlier large elementwise tables may come from where buffers landed.** Checks: the gate passes (985 tests before the last change to one test), and nine planted bugs are caught, after three got test cases. A tenth targeted a check that could never matter, which was removed.

At `d18b109` all the checks ran again on the final library code. Every planted bug was caught: 223 bugs, 217 by a failing test, 6 by crashing the test run. The control change passed (`mutations.txt`, which replaces the earlier raw runs). Packaging and Rust 1.95 pass. Under QEMU 100 ARM compute tests pass, including the new polynomial test; they show correctness, not speed.

Against CubeCL, millions of cycles at 1,048,576 numbers, one thread, best of its three widths, lowest of 17 alternating rounds, four memory layouts (`cubecl-d18b109.txt`; run without the container):

| Work | Ours | CubeCL | Ours against it |
|---|---:|---:|---:|
| Polynomial, Fast | 1.10 to 1.19 | 1.27 to 1.29 | -7 to -14% |
| Polynomial, Strict | 1.77 to 2.07 | 2.04 to 2.26 | -1 to -13% |
| Chain, Fast | 1.84 to 1.91 | 1.86 to 2.10 | +1 to -9% |
| Chain, Strict | 2.24 to 2.28 | 2.50 to 2.70 | -9 to -16% |
| Residual, Fast | 1.38 to 1.50 | 1.26 to 1.28 | **+8 to +19%** |
| Residual, Strict | 1.69 to 1.76 | 1.29 to 1.35 | **+30 to +32%** |
| Workload | 0.96 to 0.98 | 1.13 to 1.17 | -15 to -17% |

## After that: `049457d`, sums of two products

`a*b + c*d`, with one more step and a rectifier if they follow, now takes one loop. It took two to four, with values going through memory. Results are the same to the bit. Against `6a854ea`, 6 rounds, four memory layouts (`products.txt`): the residual graph takes 10 to 22% fewer cycles at 16 and 64 numbers. From 256 up, Strict takes 22 to 39% fewer and Fast 11 to 36% fewer.

The cost: chains are 2 to 5% slower at 4,096 numbers, from 1% faster to 8% slower at 16,384, and 5% slower at 16 and 2% at 64 in Strict mode. Their loops didn't change. The benchmark program grows by about 0.7 MB of 129 MB. Matrix products moved by 2% or less (4 shapes up to 64 square, and 256).

Four ways to set up the loop were tried. Choosing it inside the shared setup cost other formulas 40 cycles a loop. Handling it apart fixed that.

Against CubeCL, as above (`cubecl-049457d.txt`):

| Work | Ours | CubeCL | Ours against it |
|---|---:|---:|---:|
| Polynomial, Fast | 1.12 to 1.19 | 1.28 to 1.32 | -8 to -13% |
| Polynomial, Strict | 1.76 to 2.07 | 2.02 to 2.24 | +2 to -14% |
| Chain, Fast | 1.81 to 1.91 | 1.89 to 2.13 | +1 to -11% |
| Chain, Strict | 2.25 to 2.30 | 2.49 to 2.71 | -10 to -15% |
| Residual, Fast | 1.20 to 1.33 | 1.27 to 1.30 | +3 to -5% |
| Residual, Strict | 1.29 to 1.39 | 1.30 to 1.36 | +3 to -1% |
| Workload | 0.97 to 0.98 | 1.16 to 1.19 | -16 to -19% |

Checks at `049457d`: the test gate, packaging and Rust 1.95 pass. Under QEMU 101 ARM compute tests pass. Every planted bug was caught: 235 bugs, 229 by a failing test and 6 by crashing the test run (`mutations.txt`). Twelve are new.

## Where buffers land: false address conflicts

Moving only where the output starts in its 4,096-byte page (`page-offsets.txt`): at 16,384 numbers, an output 64 to 192 bytes past the input's place makes the strict polynomial 8 to 11% slower, the fast one 7 to 12% (15% at 256 bytes). False conflicts go from about 10 a run to 1,400 to 6,100. The strict polynomial is back to normal from 256 bytes, and so are its conflicts. Residual graphs lose 4 to 12%. Chains barely move. At a million numbers the strict polynomial loses 8 to 15% in the same places, and conflicts go from about 8,000 to as many as 394,000. The other graphs there move too, also where conflicts don't, so something else matters at that size. Two processes, not four layouts. In our half of the CubeCL race the output starts 128 and 192 bytes past the first input's place in the two layouts where the strict polynomial is slow, and level with it in the two fast ones (`page-aligned.txt`). CubeCL was not tried at chosen addresses.

## Odd leftover rows: groups of five

When 1 or 3 rows are left over, whole groups of five now replace the last full groups, in one call. It needs at least two whole column blocks of 16. Against `d9c2ba1`, 4 rounds (`fives.txt`): 25x8x32 -17 to -21%, 15x32x32 -7 to -11%, 21 and 27 rows by 32 -2 to -4%, 31 and 49 -1 to -2%. From 64 square up, within 1%, except 99x100x96 Fast +2%. Shapes that don't use it moved by 1% or less.

## Two leftover groups of four: one call

Where the last eight rows are two groups of four, they now take one call, given at least two whole column blocks of 16. Against `340a7ff`, 4 rounds (`twin-fours.txt`): 8x8x32 -8 to -11%, 20x8x32 -5 to -7%, 8x32x32 -3 to -5%, 32 square -1%. 64 square level. `4c66858` chooses that call where the rows are split, to keep it out of the way of tiny products; these are its numbers. The cost: 2 square Fast +3 to +6%, 4 and 8 square up to +4%. Those never reach the new call, and at 2 square none of the changed code runs, so the likely cause is where the compiler put things.

Checks at `4c66858`: the test gate, packaging and Rust 1.95 pass. Under QEMU 101 ARM compute tests pass. Every planted bug was caught: 241 bugs, 235 by a failing test and 6 by crashing the test run (`mutations.txt`). Six are new.

**Where 32 square's time goes.** Going from 24 rows to 32 costs us 777 cycles and LIBXSMM 530. The least possible is 512. The processor guesses branches wrong less than once a call on either side.

## Sharing products among more workers: `c2e3d85`

A product was shared only from half a million multiply-adds, with one worker for each half million. So 128 square, 2 million, had 4 workers even when 8 were offered. Now a product is shared from a million, with one worker for each quarter million (`sharing.txt`, quiet machine):

- Fewer workers did not help. With rayon's pool shrunk to 4, 128 square went from 19.4 to 15 microseconds, but L3i already gave it only 4 tasks. The pool's 4 idle threads cost the time.
- Sharing from a quarter million (`pf18`): 128 square went from 19.6 to 11.6 with sleeping workers, from 12.3 to 9.2 with awake ones. But with 8 sleeping workers, shapes newly split in two or three, 82 to 90 cubed, were 36 to 59% slower. Waking a sleeping worker costs about 5 microseconds.
- So sharing still starts at a million, and only the share per worker shrank. Below a million nothing changed: in 6 rounds those shapes moved by 3% or less. Above it, every host got faster: 102 to 144 cubed -16 to -49%, 1100x32x32 -29 to -44%, 256x256x16 -28 to -45%, 1024x1024x1 -22 to -47%, 64x128x128 -23 to -46%. Shapes that get the same number of workers as before moved by up to 12% either way, which is noise.
- The bench gained a third executor, `L3I_BENCH_EXECUTOR=joins` (`5b92680`): rayon's sleeping workers with the calling thread as one of them. The executor contract allows it. The old one is unchanged, so older rows still compare.

8 threads against OpenBLAS and BLIS, microseconds, lowest median of 4 clean rounds (`gemm-threads-c2e3d85.txt`):

| Shape | Sleeping | Caller joins | Awake | OpenBLAS (best) | BLIS |
|---|---:|---:|---:|---:|---:|
| 128x128x128 | 11.1 | 9.3 | 8.9 | 15.1 | 13.9 |
| 200x200x200 | 28.9 | 27.0 | 25.9 | 37.4 | 29.3 |
| 256x256x256 | 61.0 | 57.0 | 52.8 | 57.0 | 65.4 |
| 512x512x512 | 355.9 | 355.6 | 343.5 | 345.1 | 373.8 |
| 1024x1024x1024 | 2,715 | 2,782 | 2,681 | 2,603 | 2,651 |
| 100x1000x400 | 147.2 | 147.8 | 133.4 | 146.6 | 162.9 |
| 100x1000x1000 | 283.3 | 273.6 | 263.6 | 322.4 | 395.0 |
| 50x512x512 | 51.8 | 51.8 | 47.1 | 58.7 | 106.9 |
| 200x1000x1000 | 571.4 | 513.8 | 491.6 | 513.8 | 747.5 |

Checks at `c2e3d85`: the test gate passes. Every planted bug was caught: 243 bugs, 236 by a failing test and 6 by crashing the test run (`mutations.txt`). Two are new. Under QEMU the new test failed: without the explicit kernels `b` is packed first, in a call of its own, so it counted twice the tasks. `4a08904` counts the widest call instead, and then 102 ARM compute tests pass; both new planted bugs are still caught.

## Kernels compiled for one depth

LIBXSMM compiles each product for its exact depth. L3i compiles ahead of time, so it can only keep copies for chosen depths. The fused strip of whole blocks now has copies for passes exactly 32 and 64 deep, where the count of products is known while compiling. Against `c2e3d85`, one thread, Fast, lowest of 5 (`depth-copies.txt`):

| Shape | Before | After | Change | LIBXSMM |
|---|---:|---:|---:|---:|
| 32x32x32 | 2,616 | 2,543 | -2.8% | 2,319 |
| 16x32x32 | 1,400 | 1,359 | -2.9% | 1,284 |
| 20x32x32 | 1,707 | 1,653 | -3.2% | 1,540 |
| 64x32x64 | 9,492 | 9,191 | -3.2% | 8,705 |
| 64x64x64 | 17,897 | 17,654 | -1.4% | 17,234 |
| 128x64x128 | 73,908 | 71,755 | -2.9% | 72,859 |
| 100x64x100 | 47,968 | 46,875 | -2.3% | 48,411 |
| 1000x32x32 | 74,446 | 72,996 | -1.9% | 68,194 |

Shapes that don't reach the copies moved by 1.5% or less, except 16 square Fast at -5.7%, which is where the code landed. Strict is unchanged: it has no copies. A copy for 16 deep cost 16 square 14% and 32x16x32 4%, so there is none. The two copies are 12 functions, 22.6 KB of code.

Checks at this commit: the test gate passes; 2 new planted bugs are caught (245 in the list).
`763383d` adds copies for 128 and 256 deep. Every pass of a large product is 256 deep, so they reach large shapes too. Two runs of 4 rounds against `a220760` (`depth-copies.txt`), Fast: 64x128x128 -4%, 128 square -3%, 512 -1.5%, 1000 -0.8 to -1.3%, 1024 -1%. On one thread that puts 1024 1% ahead of OpenBLAS (74.6M cycles against 75.4M) and 1000 level with it (69.7M against 69.3M in the second run, 69.0M against 69.2M in the first). Strict is unchanged. **8 square Fast +3 to +4%**, which reaches none of the copies: where the code landed. Everything else within 1.4%. All four copies are 24 functions, 42.4 KB of code. One full test run had one failure and 3 tests fewer than the others, not seen again in two more runs; which test it was is not known.

## Small products against LIBXSMM: `1e11cb1` to `5b47a5c`

The goal was 2x2x2 and LIBXSMM. One thread, cycles, lowest of 5 or 6 runs unless said, raw rows in `small-products.txt`. Every change keeps each element's sum starting at +0 and adding its products in increasing `k`, so the bits don't move; the tests compare them bit for bit against the textbook loop in both modes.

- **Loops compiled for the smallest sizes** (`1e11cb1`). Every size of 2 to 4 rows, 1 to 4 deep and 2 to 4 columns, both modes, and 8 square Fast, gets a loop compiled for it. The rest pay a range check. 2x2x2 went from 197 to 100 cycles (LIBXSMM 196), 4x4x4 from 192 to 106 (LIBXSMM 218), 8 square Fast from 266 to 215 (LIBXSMM 252). 8 square Strict keeps the old code: unrolled, it was 22% slower. A copy for 16 square wasn't unrolled by the compiler and was 65% slower. Shapes outside the sizes moved 4% or less. 73 functions, 19.5 KB.
- **Three rows across 24 columns** (`8ba84d2`, `5b47a5c`). Where a product read in place ends 1 to 8 columns past a strip of 16, the last 17 to 24 columns are now one block of three rows by three vectors, masked where narrower. Before, those columns were a block of 16 and a block of 8, and the block of 8 had six sums, too few to keep the multiply-adds coming. Four rows by three vectors would be better, but the compiler spills one of its sums. Fast: 24 square -16%, 96x96x24 -11%, 25x24x24 -21%, 31x127x17 -10% (now level with LIBXSMM), 6x6x20 -18%. Four and five rows keep the old blocks, which were 11 to 19% faster there.
- **Kernels compiled for short depths** (`75de13b`, `53bc069`). Strips of four groups or more, 4, 8 or 16 deep, and three-vector blocks of 24 rows or more, 4 or 8 deep, get copies with the depth known. Fast: 64x4x64 -20%, 1000x4x16 -17%, 200x8x32 -15%, 1000x4x24 -15%, 1000x8x24 -10%. The copies of the three-vector kernel first lost 11 to 13%: their broadcasts are the same for every block of a strip, so the compiler made them all before the first and kept them on the stack. A pointer the compiler can't move (`pinned`) keeps them inside the block. It costs the two-vector strips 4 to 6%, which do reuse them, so only the three-vector kernel uses it. Narrow copies (one vector) were 14 to 28% slower at 4 and 8 deep and aren't kept.
- **A group's rows of `a` from offsets counted once** (`62ddc46`). 1 to 5% fewer cycles at short depths, fewer instructions everywhere.
- **One row in registers** (`707941d`). A one-row product up to 16,384 elements of `b`, a whole number of vectors wide, keeps 64, 32, 16 or 8 sums in registers across all of `b` and stores them once. Fast: 1x64x64 -41%, 1x32x32 -33%, 1x500x32 -32%, 1x100x8 -25%, 1x128x128 -18%. A single column left over would be one chain of dependent sums, and was 4 to 30% slower, so other widths still stream. Past 16,384 elements the panels lost to streaming: 12% at 1x256x256, 39% at 1x1000x1024.

Rejected, with their rows in `small-products.txt`: twelve-row groups for 8 columns (up to 18% slower: every multiply-add then needs its own broadcast); unmasked reads of `b` where a whole vector still fits (level); visiting the row groups inside each column block (10 to 21% slower everywhere, the kernel loses its per-group setup); columns in chunks that fit the first-level cache when `a` is small (level at 16x16x1000). Code for the compute engine grew 69.6 KB, from 4.50 MB to 4.57 MB.

Where it stands at `53bc069`, Fast against LIBXSMM, lowest of 3 or 4 (`st2`, `st3`):

| Shape | L3i | LIBXSMM | |
|---|---:|---:|---:|
| 2x2x2 | 101 | 197 | -49% |
| 4x4x4 | 107 | 221 | -52% |
| 8x8x8 | 216 | 253 | -15% |
| 12x12x12 | 413 | 417 | -1% |
| 16x16x16 | 537 to 585 | 534 to 548 | +1 to +7% |
| 24x24x24 | 1,211 | 1,098 | +10% |
| 32x32x32 | 2,574 | 2,323 | +11% |
| 48x48x48 | 7,863 | 8,051 | -2% |
| 64x64x64 | 17,895 | 17,146 | +4% |
| 128x128x128 | 153,050 | 155,390 | -2% |
| 64x64x1 | 1,311 | 5,764 | -77% |
| 1x64x64 (`707941d`) | 471 | 669 | -30% |
| 1x1000x1000 | 251,329 | 427,394 | -41% |
| 64x4x64 | 1,680 | 1,567 | +7% |
| 100x16x32 | 4,113 | 3,525 | +17% |
| 16x16x1000 | 22,743 | 19,733 | +15% |
| 200x8x40 | 6,430 | 5,200 | +24% |
| 1000x4x24 | 11,687 | 8,425 | +39% |
| 1000x4x8 | 7,111 | 4,701 | +51% |

The losses left are LIBXSMM's own kernels for each shape: its registers are chosen by hand, and it never pays for a strip's setup. At depth 4 to 16 our blocks spend about as many instructions finding addresses and keeping counts on the stack as multiplying.

Checks: the test gate passes at every commit; packaging and the 1.95 toolchain at `5b47a5c`, the latter with `DREAM_NET_NATIVE_LTO=off`, because Rust 1.95's LLVM 22 can't link this machine's Clang 23 bitcode. Under QEMU 102 ARM compute tests pass (`aarch64-qemu.txt`): the fixed sizes and one-row panels run there, the x86 kernels don't. The last full planted-bug run is at `6381463`: 246 bugs, 240 caught by a failing test and 5 by crashing the test run (`mutations.txt`). All 23 new planted bugs are caught by their own runs (269 in the list). One full test run reported 983 passing and one failing, which three more runs did not repeat; the failing test's output wasn't kept.

## Hand-written kernels against LIBXSMM: `79e6897` to `03d7521`

Three more commits, from the same race (one thread, Fast, cycles, lowest of 3 to 5 runs, binaries built from the commit each time). The raw rows of these runs were in the scratch directory, which a reboot wiped before they were saved, so the figures below are the lowest values as recorded in the session; the earlier `small-products.txt` holds the raw rows up to `5b47a5c`.

- **Four rows across 24 columns, in `asm!`** (`79e6897`). Twelve sums, three vectors of factors and one broadcast fill all sixteen registers; the compiler spilled a sum, as in the earlier Rust attempt. 24x24x24 1,201 to 1,068 (LIBXSMM 1,120), 16x16x24 752 to 560 (647), 8x64x24 1,382 to 947 (1,041), 64x64x24 7,497 to 6,642 (6,735), 1000x4x24 11,554 to 9,423 (8,800). Nine rows, which keep the threes, were 11% slower with the four-row kernel and stay on the threes.
- **Hold every factor in registers, for narrow shallow products** (`44bde42`). Up to three vectors wide and up to 12 rows of `b` deep, the factors live in registers for all of `a`; each output row is its broadcasts, multiply-adds and stores. Compiled with the depth and width known, from Rust intrinsics, not asm. 1000x4x8 6,776 to 3,629 (LIBXSMM 4,683), 1000x8x8 10,049 to 6,378 (7,936), 1000x6x16 10,792 to 7,322 (9,162), 200x3x16 1,915 to 978 (1,228), 64x4x16 673 to 449 (618), 16x4x8 316 to 189 (259). Strict gains 20 to 45% on most of the same shapes; 1000x8x24 was level and 1000x12x8 3%. In Fast, 1000x8x24 was level and 1000x12x8 12% faster (11,043 cycles against 12,487; LIBXSMM 11,313).
- **Four-row groups across every whole block of a wide product** (`03d7521`). The `79e6897` kernel ran one block of 24 columns; this runs the groups across all of them, from 8 to 48 rows, one block at a time so its factors stay near. 8x4x200 977 to 895 (LIBXSMM 692), 16x4x96 960 to 716 (667), 32x8x96 2,168 to 1,966 (1,936), 44x16x48 2,806 to 2,555 (2,702), 48x48x48 7,787 to 7,271 (8,072), 12x12x48 786 to 676 (717), 16x16x1000 21,109 to 19,510 (23,270 in the same run), 8x16x2000 22,704 to 20,110 (22,944). 40x8x64 went from 1,903 to 1,954 (+2.7%, within noise, LIBXSMM 1,588); 64x4x64 was level.

Rejected, with their raw rows kept:
- **One block of 24 columns instead of two** for the four-row path: 200x8x32, 100x16x32 and 200x8x40 level, but 32x32x32 +7.5%, 40x8x32 +14%, 48x4x32 +21%, 24x8x32 +16%.
- **A scalar tail for one-row panels whose width isn't a multiple of 8**: 1x64x100 1,579 to 2,039 cycles (LIBXSMM 1,174), +29%. Streaming that column stays faster. The other one-row shapes weren't measured: LIBXSMM aborts when several one-row shapes run in one process, so each runs alone.
- **Hand-written assembly for six rows by 16 columns** (not committed): the compiler's kernel with its registers and loop counts chosen by hand, lowest of 4 runs against the same commit. Level or worse: 200x8x32 -0.3%, 100x16x32 -2.4%, 16x16x1000 -3.1%, 32³ -0.6%, 64³ -0.2%, 64x4x64 +5.4%, 1000x4x16 +4.1%, 128³ +3.2%, 256³ +3.9%. The spills the compiler makes in that kernel weren't what held these shapes back.

Where the race stands at `03d7521` (one thread, Fast, cycles, lowest of 3 to 5 runs; the last column is L3i against LIBXSMM, minus is ahead):

| Shape | L3i | LIBXSMM | |
|---|---:|---:|---:|
| 16x16x16 | 571 | 530 | +7.7% |
| 32x32x32 | 2,506 | 2,353 | +6.5% |
| 64x64x64 | 17,683 | 17,313 | +2.1% |
| 16x16x1000 | 19,539 | 19,572 | -0.2% |
| 8x16x2000 | 22,052 | 19,376 | +13.8% |
| 1000x4x8 | 3,630 | 4,716 | -23.0% |
| 1000x4x16 | 5,903 | 6,590 | -10.4% |
| 1000x4x24 | 8,696 | 8,747 | -0.6% |
| 200x8x32 | 4,416 | 3,847 | +14.8% |
| 200x8x40 | 5,703 | 5,378 | +6.0% |
| 64x4x64 | 1,709 | 1,562 | +9.4% |
| 100x16x32 | 4,073 | 3,624 | +12.4% |
| 40x40x40 | 4,688 | 5,555 | -15.6% |
| 1x64x100 | 1,579 | 1,162 | +35.9% |

Losses are now: 8 to 15% at 200x8x32, 100x16x32 and 8x16x2000; 6 to 9% at 16³, 32³, 64x4x64 and 200x8x40; 36% at one row of 100. The wins are everything else in this table, and the earlier ones (2x2x2 at half LIBXSMM's time, 12³, 48³, 128³, and the one-row products up to 16,384 elements of `b`).

Checks: the test gate passes at `79e6897`, `44bde42` and `03d7521` (987 tests each, clippy pedantic all-targets, fmt), and each commit's new planted bugs are caught by their own runs. ARM under QEMU passes 102 at `03d7521`. Packaging and the 1.95 toolchain (with `DREAM_NET_NATIVE_LTO=off`) pass at `03d7521`. The full planted-bug run on `03d7521` is in `mutations.txt`: 286 bugs, 278 caught by a failing assertion, 6 by crashing the test binary, 1 control, and 1 survivor. The survivor, a three-row copy at depth 8, wasn't reachable from the tests once the four-row path was added; three shapes for a second pass of eight rows (`ccff7f4`) catch it, as the rerun in `mutations.txt` shows. One full test run during the machine's load failed `process::the_execution_time_limit_reaches_what_an_unbounded_run_started` (`tests/process.rs`, a pid file read before the child wrote it); it passed on rerun and is outside the compute code.

A process note: an earlier planted-bug run was killed by a reboot after it had written a mutation into `src/compute/program.rs` in the branch worktree (removing Strict's `Numeric::Fast` guard). The ARM run then failed on that edit and looked like a regression. It was restored from git, and the ARM pass above is on the clean tree. `arm.sh` runs in the branch worktree, not the one it's started from, so a bisect needs that in mind.

## Eight threads against OpenBLAS and BLIS: `d7c7628`

Eight physical cores (`taskset -c 0-7`; the machine has 8 cores with two threads each, and CPUs 0 to 7 are one per core). Quiet rounds only (`collect4.sh`: a round counts when other programs used under 60% of a core while it ran), 4 rounds per row, the lowest median of them. Microseconds, lower is better. Raw rounds: `eight-threads/` (`best-medians.txt` has every row).

| Shape | ours, rayon | ours, awake | OpenBLAS | OpenBLAS (pthreads) | BLIS |
|---|---:|---:|---:|---:|---:|
| 128³ | 11.4 | 9.3 | 14.9 | 14.1 | 13.9 |
| 200³ | 30.4 | 24.9 | 37.4 | 38.6 | 30.3 |
| 256³ | 62.8 | 53.9 | 58.8 | 60.4 | 67.5 |
| 512³ | 383.8 | 361.3 | 375.7 | 370.0 | 384.6 |
| 1024³ | 2,924.9 | 2,938.7 | 2,842.5 | 2,838.1 | 2,894.0 |
| 50×512×512 | 53.6 | 47.1 | 61.2 | 62.4 | 110.6 |
| 100×1000×400 | 143.9 | 133.3 | 149.2 | 158.0 | 171.5 |
| 100×1000×1000 | 279.0 | 270.6 | 343.2 | 364.0 | 395.3 |
| 200×1000×1000 | 608.5 | 531.9 | 559.8 | 551.3 | 772.7 |

"awake" lends spinning workers in place of rayon's sleeping ones (`L3I_BENCH_EXECUTOR=awake`); it's a harness setting and spins between calls, so it's reported apart from the default. With rayon, eight workers lose 7% at 256³, 4% at 512³, 3% at 1024³ and 9% at 200×1000×1000. With awake workers, we lead at every size except 1024³, where we're 3% behind.

Four workers, rayon, same method (`eight-threads/four/`, 16 rows, four rounds each, `collect-t4.sh`): 256³ 92.8 against OpenBLAS 91.6 and OpenBLAS (pthreads) 92.2; 512³ 654.1 against 667.1 and 682.3; 1024³ 5,110.9 against 5,128.4 and 5,055.1; 200×1000×1000 986.7 against 978.9 and 1,002.5. So at four workers we are level with OpenBLAS, and the losses appear at eight.

**Utilization at 1024³, eight threads.** `perf stat` (cycles and task-clock, over the whole bench run, including warm-up): ours 24.8 G cycles in 6.63 s of task time, OpenBLAS 29.2 G cycles in 7.68 s. Both average 3.7 to 3.8 GHz over the busy cores. Using the lowest per-call medians, one product is 2.147 GFLOP: ours 734 GFLOP/s, OpenBLAS 755 GFLOP/s. AVX2 FMA peak at 3.8 GHz over eight cores is 8 × 3.8 × 32 = 973 GFLOP/s, so we run at 75% and OpenBLAS at 78%. The eight-thread gap is 3% of the time and both libraries leave about a fifth of the peak unused, so the 1024 case isn't saturated, and that gap isn't a kernel problem alone.

Rayon's sleeping workers cost a wake-up per call: at 256³ that's about 9 µs of a 63 µs call, which is the gap the awake rows close. Awake workers spin between calls, using cores the host may have given to something else, so choosing them is the host's decision and not something the library should do by default.

Not tried this round: workers sharing one packed pass of `b` at a time (BLIS style), the one sharing scheme left untested. Tried earlier and rejected, see the sections above: column shares for large squares, each worker packing its own `b`, sharing from a quarter million multiply-adds.

## Blocks of 32 columns in asm: `43dcda2`

Three rows by four vectors in hand-written asm, with the rows of `a` read where they lie, for products read in place whose width is whole blocks of 32 columns (or those and eight more). The candidate as proposed had to drop 200x8x32 by 9% and dropped it 14.3%, so it was accepted; the committed kernel takes any depth and any number of rows. Against LIBXSMM in the same session, lowest of five, one thread, Fast: 200x8x32 3,630 against 3,681, 64x4x64 1,507 against 1,561, 100x16x32 3,511 against 3,515, 32x32x32 2,291 against 2,296, 200x8x40 4,899 against 5,173. The tables, the sweep that set the dispatch rule, the measured distance from the CPU's limit and the variants that lost are in `DOSSIER.md`, section 6b; raw rows in `broad-tile.txt` and `broad-tile-sweep.txt`.

## One block of 16 columns in asm: `48504bc`

The same idea at 16 columns: six rows by two vectors, every group of a block in one call, from seven rows up, where the held kernel doesn't already run. 16x16x16 went from 590 cycles to 457, against LIBXSMM's 534; 200x8x16 from 2,449 to 1,973 against 2,307; 100x7x16 from 1,491 to 1,032 against 1,165. Across the 75 shapes of a 16-column sweep that it takes, 74 are faster and none slower, 13.5% on average. `DOSSIER.md`, section 6c; raw rows in `tall-block.txt`.

After both, LIBXSMM is still ahead at 8x16x2000 by 6 to 10% (a noisy shape), at tall products of two blocks or more by about 3%, and at 24x24x24 by 2%.

## Routes kept, a fair bench, any width and the shallow rule: `37899cf` to `39509e6`

`DOSSIER.md` sections 6d to 6h and 7b. In short: a program that is one product keeps its route and its
asm kernels' calls from compile time, because a small product spent six instructions in seven choosing
them; the bench gives every side page-aligned operands and output, because 16 bytes of the
allocator's luck doubled a shallow product's cycles; a plan tiles any width from eight columns with
blocks of 32, 24, 16 and 8; and blocks of 32 columns have a kernel for each depth up to three, one
call across every group's blocks, and kernels that ask for their sums a group ahead where the sums
are more than the first-level cache holds. Which of these a product gets is measured over 3,067 and
520 shapes (`planner-sweep.txt`, `broad-selection.txt`). The survey at `39509e6`
(`survey-39509e6.txt`): ahead of LIBXSMM on 1,010 of 1,040 shapes, level on 26, behind on 4.

## What's left, most promising first

Written at `48504bc`; where `DOSSIER.md` section 7b disagrees, it is newer. Its item 1 is mostly closed
(four shapes behind), and tiny calls, item 2, are next.


1. **Small products**: after the two asm kernels, LIBXSMM is still ahead at 8x16x2000 (6 to 10%), tall products of several blocks (3%) and 24³ (2%); see `DOSSIER.md` section 7a. Next candidates: the 16-column kernel for the 16-column blocks of wider passes, and the order of blocks and groups in wide and tall passes. Short depths and tall shapes are 7 to 51% behind LIBXSMM, 24 and 32 square 10%, 64 square 4%. A kernel with chosen registers (`asm!`) is the likely next step: four rows by three vectors needs all 16 registers, which the compiler won't give it.
2. **Tiny elementwise calls**: 455 to 810 cycles at 16 numbers, where a handwritten loop takes 23 to 31. Setup, budget charging and choosing the loop take most of it.
3. **8 threads**: with sleeping workers, behind on 4 of 9 shapes by 3 to 11%, the large ones. Awake, 3% behind at 1024. There one thread is 2% ahead of OpenBLAS (18,448 against 18,765 microseconds, `c2e3d85`, lowest of 3), but 8 threads run 6.8 times as fast for us and 7.2 for OpenBLAS: the loss is in sharing, not in the kernel. Sharing by columns instead, so each worker's slice of `b` stays in its own cache, was 2% slower at 1024. With every core busy the kernel itself falls behind a little: eight one-thread 128x1024x1024 products at once averaged 3,221 and 3,377 microseconds in two quiet runs, OpenBLAS 3,168 (`all-cores.txt`); alone the two were 2,668 and 2,572. So part of the gap is the kernel under shared-cache load, part the separate packing call. Not tried: workers sharing one packed pass of `b` at a time, as BLIS does, instead of all of it.
4. **Elementwise against CubeCL**: about level on residual tests. Our strict polynomial takes 17% longer in two of four memory layouts, cause not found.
5. **1000 square and up**: level with OpenBLAS on one thread, but only 85 to 89% of the limit.
6. **Code size**: trim the 1,800 three-step loops to the combinations real graphs use.
7. **1x64x64**: was 5% slower since `c927f83`; one-row panels made it 41% faster (`707941d`).
