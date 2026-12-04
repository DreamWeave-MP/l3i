# CPU compute saturation dossier (RFC #10)

Branch `perf/compute-saturation`, HEAD `e5e9261`. Not pushed or merged. The narrative and every
measurement table are in `README.md` in this directory; this file is the summary a reader can
reproduce from.

Status: **goal not met.** Several single-thread shapes are still behind LIBXSMM, and saturation is
not claimed. Section 6 lists what is open.

## 1. Baseline and final, one thread (Fast, cycles, lowest of three runs)

Baseline is `763383d`, the commit before this campaign's kernel work. Final is `w0`, built from
`d7c7628`; the code is the same at `e5e9261`, which adds only documentation. Raw rows:
`baseline-vs-final-1thread.txt`.

| Shape (m×k×n) | Baseline | Final | Change |
|---|---:|---:|---:|
| 2×2×2 | 197 | 102 | -48% |
| 4×4×4 | 189 | 105 | -44% |
| 8×8×8 | 265 | 215 | -19% |
| 16×16×16 | 529 | 572 | **+8% (regression, open)** |
| 24×24×24 | 1,443 | 1,116 | -23% |
| 32×32×32 | 2,501 | 2,502 | 0% |
| 64×64×64 | 17,749 | 17,820 | 0% |
| 128×128×128 | 150,329 | 150,611 | 0% |
| 64×64×1 | 1,290 | 1,287 | 0% |
| 1×64×64 | 834 | 472 | -43% |
| 1×1000×1000 | 258,739 | 255,761 | -1% |
| 16×16×1000 | 22,474 | 19,632 | -13% |
| 8×16×2000 | 23,642 | 20,952 | -11% |
| 200×8×32 | 5,010 | 4,315 | -14% |
| 100×16×32 | 4,219 | 4,022 | -5% |
| 1000×4×8 | 7,031 | 3,615 | -49% |
| 1000×4×24 | 20,302 | 8,812 | -57% |
| 64×4×64 | 2,244 | 1,845 | -18% |
| 200×3×16 | 2,085 | 967 | -54% |
| 8×64×24 | 1,350 | 956 | -29% |
| 48×48×48 | 7,719 | 7,244 | -6% |
| 1×64×100 | 1,556 | 1,588 | +2% (no gain) |
| 40×40×40 | 5,306 | 4,781 | -10% |

Two open regressions. 16³ (+8%): bisected with the saved binaries (`regression-16cube-bisect.txt`,
lowest of five): `f305992` 535, `53bc069` 565, `62ddc46` 564, `707941d` 568, `5b47a5c` 565,
`e5e9261` 571. The step is between `f305992` and `53bc069`, i.e. `8ba84d2` (three rows by 24) or
`75de13b` (depth copies). Marking `threes_by_wide` `#[inline(never)]` did not recover it (569 against
572, `regression-16cube-inline-never.txt`), and it cost 24³ 3% and 8×64×24 5%, so it was reverted. The
16³ cost is probably code placement or the dispatch in `whole_pass`; not yet isolated. 1×64×100 gained
nothing.

Follow-up, lowest of six rounds (`regression-16cube-isolated.txt`): `f305992` 536, `8ba84d2` 551
(+3%), `75de13b` 552 (no change), `e5e9261` 571. So `8ba84d2` costs 3% and the later commits add
about 3% more; no single change explains the 6.5%. The cost is spread over the three-row dispatch and
the depth copies in `whole_pass`, which 16³ passes through without using either. Not fixed.

## 2. Against LIBXSMM, one thread, Fast (final code)

Cycles, lowest of 3 to 5 runs. Positive means we are behind. Numbers from the latest race for each
shape (README section "Hand-written kernels against LIBXSMM").

| Shape | L3i | LIBXSMM | Ours vs LIBXSMM |
|---|---:|---:|---:|
| 2×2×2 | 102 | 197 | ahead 48% |
| 4×4×4 | 105 | 221 | ahead 52% |
| 8×8×8 | 215 | 252 | ahead 15% |
| 12×12×12 | 413 | 417 | level |
| 16×16×16 | 571 | 530 | **behind 8%** |
| 24×24×24 | 1,116 | 1,098 | behind 2% (up to 10% in earlier runs) |
| 32×32×32 | 2,506 | 2,353 | **behind 6%** |
| 48×48×48 | 7,271 | 8,072 | ahead 10% |
| 64×64×64 | 17,683 | 17,313 | **behind 2%** |
| 128×128×128 | 150,600 | 155,000–205,500 | ahead or level (LIBXSMM varies by run) |
| 16×16×1000 | 19,539 | 19,572 | level |
| 8×16×2000 | 22,052 | 19,376 | **behind 14%** |
| 200×8×32 | 4,416 | 3,847 | **behind 15%** |
| 200×8×40 | 5,703 | 5,378 | **behind 6%** |
| 100×16×32 | 4,073 | 3,624 | **behind 12%** |
| 64×4×64 | 1,709 | 1,562 | **behind 9%** |
| 40×40×40 | 4,688 | 5,555 | ahead 16% |
| 1000×4×8 | 3,630 | 4,716 | ahead 23% |
| 1000×4×16 | 5,903 | 6,590 | ahead 10% |
| 1000×4×24 | 8,696 | 8,747 | level |
| 1×64×100 | 1,579 | 1,162 | **behind 36%** |
| 1×64×64 | 472 | 669 | ahead 30% |
| 1×1000×1000 | 251,329 | 427,394 | ahead 41% |

Not yet at parity: 8×16×2000, 200×8×32, 200×8×40, 100×16×32, 64×4×64, 16³, 32³, 1×64×100 (see §6).

## 3. Against OpenBLAS and BLIS, eight threads (final code, `w0`)

Eight physical cores (`taskset -c 0-7`, one per core). Quiet rounds only, four rounds per row,
lowest median. Microseconds. Raw rounds: `eight-threads/`.

| Shape | ours, rayon | ours, awake | OpenBLAS | OpenBLAS pthreads | BLIS |
|---|---:|---:|---:|---:|---:|
| 128³ | 11.4 | 9.3 | 14.9 | 14.1 | 13.9 |
| 200³ | 30.4 | 24.9 | 37.4 | 38.6 | 30.3 |
| 256³ | **62.8** | 53.9 | 58.8 | 60.4 | 67.5 |
| 512³ | **383.8** | 361.3 | 375.7 | 370.0 | 384.6 |
| 1024³ | **2,924.9** | 2,938.7 | 2,842.5 | 2,838.1 | 2,894.0 |
| 50×512×512 | 53.6 | 47.1 | 61.2 | 62.4 | 110.6 |
| 100×1000×400 | 143.9 | 133.3 | 149.2 | 158.0 | 171.5 |
| 100×1000×1000 | 279.0 | 270.6 | 343.2 | 364.0 | 395.3 |
| 200×1000×1000 | **608.5** | 531.9 | 559.8 | 551.3 | 772.7 |

Four workers, rayon (`eight-threads/four/`): level with OpenBLAS at 256³, 512³, 1024³ and
200×1000×1000 (within 1% to 2%, ahead at 512³). The eight-worker losses are the sharing cost, not
the kernel.

Utilization at 1024³, eight threads (`perf stat`, rows in `eight-threads/perf-*`): 3.7 to 3.8 GHz
average on the busy cores. Ours 734 GFLOP/s, OpenBLAS 755 GFLOP/s, against an AVX2 FMA peak of about
973 GFLOP/s at that clock: **75% and 78% of peak**. Neither library is saturated here.

## 4. Accepted experiments

Each accepted change passed fmt, clippy pedantic (all targets), the workspace test suite (987
tests), and planted-bug checks in `scripts/compute_mutate.jsl`, with each bug caught by its own
test run.

| Commit | Change | Main effect |
|---|---|---|
| 1e11cb1 | loops compiled for the smallest sizes (2–4 × 1–4 × 2–4, and 8³ Fast) | 2×2×2 -48%, 4³ -44% |
| 8ba84d2, 5b47a5c | three rows across 24 columns for the last columns of a pass | 24³ -16%, 25×24×24 -21% |
| 75de13b, 53bc069 | kernels compiled for depth 4/8/16 (strips), `pinned` broadcasts | 1000×4×24 -15%, 200×8×32 -15% |
| 62ddc46 | group scales addressed by offsets | 1–5% at short depths |
| 707941d | one-row products kept in registers across all of `b` (≤16,384 elements) | 1×64×64 -41% |
| 79e6897 | four rows × 24 columns in hand-written asm | 16×16×24 -26%, 8×64×24 -31% |
| 44bde42 | narrow shallow products: factors held in registers | 1000×4×8 -46%, 200×3×16 -49% (Fast) |
| 03d7521 | four-row groups across every whole block, 8–48 rows | 8×4×200 -8%, 12×12×48 -14% |
| c2e3d85 (earlier) | sharing products among workers by rule | eight-thread gains, see README |

Code size: compute functions grew by about 70 KB over this campaign (4.50 MB to 4.57 MB) from the
fixed-size loops, depth copies, and asm kernels. Dispatch cost: one extra match per call; measured
as part of the cycle counts above.

## 5. Rejected experiments

Recorded with measurements in `README.md` and `small-products.txt`.

- Three-row by four-vector tile at depth 8 and 32 columns, constant `b` displacements, rows of `a` read
  in place, Fast only, intrinsics (scratch, on 6858492, proposed by a delegated design review): 200x8x32
  +3.6%, 198x8x32 -0.7%, against HEAD; 200x8x40 control +3.5%; against LIBXSMM in the same session
  200x8x32 is 21.5% behind. The review's falsifying threshold was a drop of at least 9%, so this is
  rejected. Its own harness measured an in-place variant at 0.501 cycles per FMA, which this build does
  not reproduce. The hand-written asm version the review described was not tested here.
- Strips of one vector, each a one-vector held kernel, for widths of 16 to 48 with at most 12 depth
  (scratch, on 6858492): 200x8x32 +22%, 200x8x40 +22%, 200x8x24 +32%, 200x8x16 +9%, against HEAD
  (lowest of five quiet rounds, Fast, cycles). One broadcast per FMA and one dependent chain per row cost
  more than the block kernel's per-group overhead. Controls 64x4x64 +8% and 100x16x32 +3% fall outside
  the path and read as code-placement noise.
- Four-row groups of two vectors (16 columns), fused, as intrinsics with eight named sums (scratch
  `r6`, on 77d1c0c): 200x8x32 +1.7%, 100x16x32 -0.5%, 40x16x32 -0.6%, 32x32x32 +1.7%, 200x8x40 +0.5%,
  64x4x64 +0.5% (lowest of five quiet rounds, Fast, cycles). Bit-exact on the new boundary shapes. The
  product's per-group overhead is not removed by a four-row group of this width. An earlier version of
  it ran twice the work (it returned the full column count, so the generic path recomputed every column)
  and looked 2x slower; that version is not a measurement of the idea.
- All-fours for 32 rows; 12-row narrow groups (+18%).
- Narrow (one-vector) depth copies (14–28% slower at 4 and 8 deep).
- Unpinned three-vector copies (+13%); pinning on the 6×2 kernel (+6%).
- Panel tails with a runtime tail; unmasked leading rows (level).
- Groups visited inside each column block (10–21% slower everywhere).
- Column chunks for small `a` (level at 16×16×1000).
- JCC alignment flag; `-x86-branches-within-32B-boundaries` (more MITE uops).
- One 24-column block instead of two for the four-row path: 200×8×32 level, 32³ +8%, 40×8×32 +14%,
  48×4×32 +21%.
- A scalar tail for one-row panels when the width is not a multiple of 8: 1×64×100 +29%.
- Row-pointer store walk in the block kernel (one pointer, one add per row, instead of a stride
  multiple per row), aimed at the per-group overhead of §7: instructions went up, not down.
  200×8×32 +58%, 200×8×40 +36%, 64×4×64 +23%, 8×16×2000 -6%, 100×16×32 and the 16³, 24³, 32³ and
  1000-row shapes level (`rejected-row-pointer-stores.txt`). Reverted.
- Sharing one packed `b` among eight workers up to 8 MB, instead of 2 MB (1024³ packs `b` per worker
  today, since its 4 MB pack is over the old limit): 1024³ +1%, 512³ -3%, 256³ +3%, 200×1000×1000 -2%,
  on a loaded machine, lowest of four rounds (`eight-threads/share-packed-b-threshold.txt`). Within
  noise, so per-worker packing isn't what holds 1024 at 75% of peak. Reverted.
- `threes_by_wide` not inlined (to recover 16³): 16³ -0.5%, 24³ +3%, 8×64×24 +5%.
- Hand-written six-row by 16 kernel (not committed): 200×8×32 -0.3%, 1000×4×16 +4%, 64×4×64 +5%.
- Eight-thread: column shares for large squares, each worker packing its own `b`, sharing from a
  quarter million multiply-adds, sleeping workers at 2-3 way splits.

## 6. Validation status

- Gate (`cargo fmt --all --check`, clippy pedantic `--all-targets`, `cargo test --workspace
  --all-features`): passed at each accepted commit, 987 tests.
- Planted bugs, full run at `03d7521` (286 bugs; `mutations.txt`): 278 caught by assertion, 6 by
  crash, 1 control, 1 survivor. The survivor was unreachable under the tests; three shapes added in
  `ccff7f4` catch it (rerun recorded in `mutations.txt`).
- ARM under QEMU (`aarch64-qemu.txt`): 102 compute tests pass at `03d7521`, on a clean tree.
- MSRV: `L3I_UNVERIFIED_TOOLCHAIN=1 cargo +1.95 check --all-features` passes at `03d7521`, with
  `DREAM_NET_NATIVE_LTO=off` (Rust 1.95's LLVM 22 cannot link this machine's Clang 23 bitcode).
- Packaging dry run passes at `03d7521`.
- Flaky: one full test run during machine load failed
  `process::the_execution_time_limit_reaches_what_an_unbounded_run_started` (outside the compute code);
  it passed on rerun.
- Process incident: a planted-bug run killed by a reboot left a mutation in `src/compute/program.rs`
  in the branch worktree. The ARM run failed on it. It was restored from git and the ARM run was
  repeated on the clean tree.

## 7. Remaining bottlenecks and next targets

Per-call counters (bench rows, one thread, `w0`; `cycles`, `instructions`):

| Shape | ours cycles | ours instr | ours IPC | LIBXSMM cycles | LIBXSMM instr | LIBXSMM IPC |
|---|---:|---:|---:|---:|---:|---:|
| 200×8×32 | 4,455 | 15,594 | 3.50 | 3,703 | 14,205 | 3.84 |
| 8×16×2000 | 21,878 | 76,566 | 3.50 | 19,067 | 63,788 | 3.35 |
| 100×16×32 | 4,250 | 14,822 | 3.49 | 3,600 | 13,024 | 3.62 |
| 64×4×64 | 1,694 | 6,392 | 3.77 | 1,571 | 5,576 | 3.55 |

The gap is instruction count (10 to 20% more), not IPC. Profile of 200×8×32
(`profile-200x8x32-annotated.txt`): `fused_block8::<6, 2, false, true>` takes 88% of the samples. Its
vector work (about 11,000 of 15,600 instructions) is the same as LIBXSMM's. The extra is per-group
scalar code: five loop-invariant store offsets are reloaded from the stack for every group of six rows,
and the group loop recomputes its pointers. Reducing that overhead to LIBXSMM's level is the next
concrete experiment; estimated gain 5 to 10% on these shapes. The row-pointer variant was tried and
rejected (§5). A hand-written depth-8 kernel with unrolled depth was analysed and not built: it needs
about fourteen general-purpose registers (six scale-row pointers, the factor pointer and its walking
copy, output pointer, row and factor strides, the advance, the group-stride pair, and the counters),
against the fifteen the target has. Whatever spills is what the compiler already spills. The fix that
fits is to pack each group's six rows of scales into one contiguous 6×8 block, so every scale is an
immediate offset from one pointer. That copies `a`, which the constraints forbid (zero-copy contracts),
so this route is closed and not built.

## 6a. Ragged widths of one-row products (commit 5cffefa)

A one-row product whose width isn't a whole number of vectors used to end in a short tail of one
dependent chain. Now up to nine vectors of sums run in one AVX2 panel, the last one masked
(`ragged_avx`), with a plain-Rust fallback off x86-64 or without the features. Each lane still adds
its products in increasing `k`, from +0. Lowest of five quiet rounds, Fast, cycles, one thread:

| shape | before (`w0`) | after (`r3`) | change | LIBXSMM (same session, one process per shape) |
|---|---|---|---|---|
| 1x64x100 | 1578 | 983 | -38% | 1169 (Strict run) |
| 1x64x73 | 1186 | 1011 | -15% | |
| 1x300x50 | 4716 | 3535 | -25% | 4149 (Strict run) |
| 1x200x81 | 4335 | 4002 | -8% | |
| 1x64x150 | 2742 | 1927 | -30% | 1887 (Strict run) |
| 1x40x9 | 387 | 295 | -24% | |
| 1x64x64, 1x128x128, 1x100x8 | | | within ±2% | |

Strict: 1x64x100 1724 to 1289, 1x300x50 5024 to 3349, 1x64x150 2810 to 2118.

Closed on the way: a plain-Rust ragged panel was 3 to 7 times slower (sums spilled from registers in
a loop over a runtime vector count), so the explicit AVX2 form is what works. Checked by the boundary
test (`RAGGED_ROW` in `adversarial.rs`). Not measured under QEMU: the AVX2 path is x86-64 only, and
the generic fallback has no ARM run here.

## 7a. Status of the goal

Not met. Saturation is not declared.

Open against the stated bar (beat LIBXSMM on every shape, beat OpenBLAS and BLIS on eight threads):
- Single-thread, LIBXSMM ahead: 1×64×100 (36%), 8×16×2000 (14%), 200×8×32 (15%), 100×16×32 (12%),
  64×4×64 (9%), 16³ (8%, including the unisolated regression in §1), 200×8×40 (6%), 32³ (6%).
- Eight threads, rayon: behind OpenBLAS at 256³ (7%), 512³ (4%), 1024³ (3%), 200×1000×1000 (9%).
  Awake workers close most of that, but they are a host decision.

Closed routes (with evidence): a hand-written six-row kernel, the row-pointer store walk, one block
instead of two for the four-row path, the scalar one-row tail, inlining the three-row kernel, and
sharing packed `b` up to 8 MB. Closed by constraint: packing `a` for the depth-8 kernel.

What the evidence says about the remaining single-thread gap: it is instruction count (10 to 20% more
than LIBXSMM at similar IPC), concentrated in per-group scalar code of the depth-8 block kernel. The
only fix found that removes that code needs packed `a`, which is forbidden, so the remaining gap may be
a limit of ahead-of-time code with these register counts on this CPU. That is a hypothesis, not a
measured ceiling: no code path has been shown to be unable to reach LIBXSMM's count.

1. **Single-thread small and tall shapes** (§2): 8×16×2000 (-14%), 200×8×32 (-15%), 100×16×32 (-12%),
   64×4×64 (-9%), 16³ (-8%), 32³ (-6%), 1×64×100 (-36%). LIBXSMM generates code for each exact shape.
   Next: hand-written kernels for depth-8 strips, a one-row kernel for widths that are not a multiple
   of 8, and an investigation of the 16³ regression.
2. **Eight-thread sharing** (§3): 1024³ runs at 75% of peak against OpenBLAS's 78%. Untried: workers
   sharing one packed pass of `b` at a time, as BLIS does.
3. **Elementwise and CubeCL**: residual gaps of up to 17% on two memory layouts; cause not found.
4. **Code size**: the three-step loops (about 1,800) could be trimmed to the combinations real graphs use.

## 8. Reproduce

```sh
# bench binary from HEAD (builds the competitors' shims too)
scripts/compute_compare.sh --no-run              # then copy the printed executable

# one-thread race, cycles, Fast only (L3I_BENCH_ONLY matches labels exactly with '=')
L3I_BENCH_ONLY==graph_Fast L3I_BENCH_SHAPES=16x16x16 ./compute_matrix --bench

# LIBXSMM for comparison (one shape per process: LIBXSMM aborts on some one-row shapes otherwise)
L3I_BENCH_ONLY==graph_Fast,libxsmm L3I_BENCH_BLAS=libxsmm=<path>/libshim.so \
  L3I_BENCH_SHAPES=16x16x16 ./compute_matrix --bench

# eight threads, quiet rounds only
L3I_BENCH_EXECUTOR=rayon L3I_BENCH_THREADS=8 taskset -c 0-7 ./compute_matrix --bench
```

Measurement hygiene: never compile while timing; repeat and take the lowest value; drop the first
shape in each process; check the machine's load (rounds with other programs above 60% of a core
are discarded).
