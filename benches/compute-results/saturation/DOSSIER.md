# CPU compute saturation dossier (RFC #10)

Branch `perf/compute-saturation`, pushed as `feat/jsl-compute-rd` (PR 1); sections 1 to 7a describe the
code at `48504bc`, sections 6d to 6h and 7b the code at `39509e6`, and sections 6i and 7c the code at
`8860b52`. The narrative and every measurement table are in `README.md` in this directory; this file
is the summary a reader can reproduce from.

Status at `8860b52`: **a small program's call costs a third to a half of what it did, from Rust and
from JSL (§7c). Three targets set for it were missed, and one of them cannot be met from here: a
`runInto` of four buffers costs 181 cycles before any of it is compute's.**

Status at `39509e6`: **single-thread small products are ahead of LIBXSMM on 1,010 of 1,040 surveyed
shapes, level on 26 and behind on 4 (§7b). Eight threads are parked by decision, not closed.** Shallow
wide figures in sections 1 to 7a were measured before the bench gave both sides the same buffer
layout (§6e), and are not to be trusted to better than the difference that makes.

Status at `48504bc`: **goal not met; a limit is declared in §7a.** Two hand-written kernels (§6b, §6c) put six of
the seven small products this dossier listed ahead of LIBXSMM or level with it. 8×16×2000, tall
products of several blocks and the eight-thread gaps are still open, and saturation is not claimed.
Sections 1 to 3 and 7 are from before §6b; where they disagree, §6b, §6c and §7a are newer.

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
| 5cffefa, 77d1c0c | one-row products of ragged width in AVX2 panels (§6a) | 1×64×100 -38% |
| 43dcda2 | three rows × 32 columns in hand-written asm, any depth, `a` read in place (§6b) | 200×8×32 -15%, 64×4×64 -18%, 100×16×32 -13%, 32³ -9% |
| 48504bc | six rows and fewer down a block of 16 columns in hand-written asm, from seven rows (§6c) | 16³ -23%, 200×8×16 -19%, 100×7×16 -31% |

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
  not reproduce. The hand-written asm version the review described was tested afterwards and accepted:
  §6b.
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
- Hand-written six-row by 16 kernel (not committed): 200×8×32 -0.3%, 1000×4×16 +4%, 64×4×64 +5%. A
  different one was accepted later, for one block of 16 columns: §6c.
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
- At `43dcda2` and `48504bc` (§6b, §6c): the gate passed at each, 995 tests at `48504bc`. Planted bugs
  for the two kernels, each run on its own commit's source: 21 of 21 caught by assertion for the blocks
  of 32 columns, 17 of 17 for the block of 16. One more, a single row taken by the blocks of 32, cannot
  be reached (one row read in place is a vector product) and is left out of the list with its reason.
  The full list was not rerun (`mutations-asm-kernels.txt`). ARM under QEMU at `48504bc`: 102 compute tests pass on clean sources;
  both kernels are x86-64 only, so this shows nothing else moved. MSRV check as above, with
  `DREAM_NET_NATIVE_LTO=off`: passes at `48504bc`. Packaging dry run with verification: passes at
  `48504bc`. The planted-bug list had gone stale at `5cffefa` (the stream bug's anchor no longer
  matched); `92c7fcd` repairs it, and all 324 bugs apply.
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

Superseded by §6b: groups of three rows need no packing, because one register addresses all three
rows' scales, and the per-group scalar code is gone from the shapes §6b covers (200×8×32 runs 12,877
instructions against LIBXSMM's 14,205).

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

## 6b. Blocks of 32 columns in groups of three rows, hand-written asm (commit 43dcda2)

The candidate §5 left open: three rows by four vectors, twelve sums, three broadcasts and one vector of
factors in the sixteen registers, with the rows of `a` read where they lie. Each scale is addressed
from one register (`[a + 4p]`, `[a + s + 4p]`, `[a + 2s + 4p]`), each vector of factors from one more
(`[b]`, `[b + bs]`, `[b + 2bs]`, `[b + 3bs]`, with one `lea` every four products), so nothing is packed
and nothing is spilled. Fast only, the first pass only, products read in place only. Raw rows:
`broad-tile.txt`, `broad-tile-sweep.txt`.

**The falsifying test.** The candidate exactly as proposed (`a1`: depth 8, one block, groups of three),
against the code before (`r3`, ee68a8b), same session, lowest of five, cycles. The bar was a drop of 9%
at 200×8×32 with neither control slower.

| shape | before | candidate | change | LIBXSMM |
|---|---:|---:|---:|---:|
| 200×8×32 | 4,323 | 3,704 | **-14.3%** | 3,683 |
| 198×8×32 (control) | 4,152 | 3,534 | -14.9% | 3,648 |
| 200×8×40 (control) | 5,365 | 5,383 | +0.3% | 5,192 |

Accepted. Two more sessions gave -14.3% and -15.4% at 200×8×32. The intrinsic version of the same tile (§5)
was 3.6% slower than the code before: the compiler does not keep twelve sums, three broadcasts and a
factor vector in sixteen registers, and the asm does.

**What was built from it.** `a1` lost where three does not divide the rows (4×8×32 +9.4%, 5×8×32
+5.7%), so the committed kernel (`fused_broad`) also has groups of two rows for what three leaves
(four rows are two and two, never three and one), takes any depth (4, 8 and 16 written out; others
eight products to a turn, then four, then one), any number of blocks, and columns before the blocks.
One call walks down a block's groups, or across a group's blocks, on steps the caller keeps in
registers.

**Confirmation**, the kernel as committed (`a9`, same source as the commit) against the code before
and LIBXSMM, same session, lowest of five, one process per shape:

| shape | before | after | change | LIBXSMM | after against LIBXSMM |
|---|---:|---:|---:|---:|---:|
| 200×8×32 | 4,284 | 3,630 | -15.3% | 3,681 | 1.4% ahead |
| 198×8×32 | 4,131 | 3,604 | -12.8% | 3,651 | 1.3% ahead |
| 200×8×40 | 5,331 | 4,899 | -8.1% | 5,173 | 5.3% ahead |
| 64×4×64 | 1,832 | 1,507 | -17.7% | 1,561 | 3.5% ahead |
| 100×16×32 | 4,036 | 3,511 | -13.0% | 3,515 | level |
| 32×32×32 | 2,520 | 2,291 | -9.1% | 2,296 | level |
| 4×8×32 | 288 | 247 | -14.2% | 261 | 5.4% ahead |
| 7×8×32 | 459 | 311 | -32.2% | 319 | 2.5% ahead |
| 1000×8×32 | 21,772 | 18,305 | -15.9% | 18,537 | 1.3% ahead |
| 200×8×64 | 8,167 | 7,131 | -12.7% | 7,087 | 0.6% behind |
| 500×16×96 | 55,949 | 51,956 | -7.1% | 51,747 | 0.4% behind |
| 64×64×64 | 17,833 | 17,136 | -3.9% | 17,001 | 0.8% behind |
| 64×32×64 | 9,252 | 8,819 | -4.7% | 8,583 | 2.7% behind |
| 1000×4×64 | 37,672 | 33,684 | -10.6% | 32,834 | 2.6% behind (noisy) |
| 1000×8×64 | 42,472 | 38,872 | -8.5% | 37,680 | 3.2% behind |
| 8×16×2000 | 21,674 | 20,291 | -6.4% | 18,520 | 9.6% behind (noisy) |
| 16×16×16 | 593 | 595 | +0.3% | 536 | 11% behind (path not taken) |

Noisy means the five rounds of one binary spread more than 10%: 1000×4×64 (ours 25%), 8×16×2000
(LIBXSMM 17%), and the code before at 1000×8×64 (51%); a second session put 8×16×2000 at 19,804 against
18,606 (6.4% behind).

**Where it runs** (`broad_takes`). A sweep of 720 shapes (2 to 100 rows, 1 to 64 deep, widths 32, 40,
48, 64, 72 and 96; three rounds) with the blocks taken at every width from 32 up showed where they pay:

| width | shapes | faster by 2% or more | slower by 2% or more | mean |
|---|---:|---:|---:|---:|
| 32 | 120 | 120 | 0 | -20.4% |
| 64 | 120 | 116 | 0 | -14.4% |
| 96 | 120 | 82 | 17 | -8.3% |
| 40 | 120 | 97 | 18 | -9.7% |
| 72 | 120 | 46 | 58 | -1.2% |
| 48 | 120 | 26 | 72 | +4.2% |

The losses are where the blocks leave 16 columns, or leave 8 to a path that isn't cheap, or replace the
four-row kernel across blocks of 24 (8 to 48 rows in fours), which costs as little. So the rule takes
the blocks where they are all of a pass's columns unless fours take them all, and where they leave
eight columns for rows three divides well and a cheap eight. Under that rule, on a second sweep (280
shapes, widths 32 to 160, three rounds): 192 shapes taken, 181 faster by 2% or more, 2 slower (3×64×40
+4.5%, 3×2×40 +2.9%), mean -14.6%; the 88 left alone run the code before and measure +0.4% on average.
Left on the table by the rule: 54 of the first sweep's shapes where the blocks won by 4% or more
outside it, the largest at 100 rows a few deep and 48 wide (-18 to -37%).

**How close to the limit.** This CPU has two ports that multiply and add, so a vector multiply-add
costs at least half a cycle. A harness that reads the PMU around the kernel alone (`perf_event_open`,
one core, 198×8×32) measured 52.4 cycles for a block of 96 multiply-adds: 0.546 cycles each, 91.5% of
that bound. In the bench, 200×8×32 is 3,630 cycles for 6,400 multiply-adds, 0.57 each with about 110 cycles
of graph overhead in them, against LIBXSMM's 0.58. The same harness showed that indexed addressing
costs nothing here, that steps added from memory (`add reg, [mem]`) cost about three cycles a block,
and that each instruction of driver code around a call costs a quarter to a third of a cycle; the
kernel's shape follows from those three numbers.

Closed on the way (scratch builds, lowest of three unless said):
- One kernel walking groups and blocks from steps in memory: 7×8×32 330 and 16×8×32 498, against 304
  and 461 for the committed form, whose steps sit in registers (another session).
- A second call for the groups of two: 7×8×32 328, against 304 to 311 for one call that runs both.
- Across the blocks instead of down them for deep passes of many rows: 1000×8×64 40,131 against
  38,989, 64×64×64 17,361 against 17,121.
- Down each block wherever a pass has eight blocks or more (`a10`, five rounds): 16×16×1000 -4.7%,
  5×8×1024 -4.8%, 7×64×320 -7.1%, but 12×16×512 +15.7%, 3×4×512 +15.0%, 6×32×256 +4.1%, against the
  committed order. No rule separates them yet.
- `prefetchw` of the next block's sums (PMU harness, kernel alone): 1000×4×64 -6.9%, 1000×8×64 -1.6%,
  but 200×8×32 +5.9%, 1000×8×32 +6.6%, 64×4×64 +6.2%.

## 6c. One block of 16 columns walked down in groups of six rows, hand-written asm (commit 48504bc)

What §6b showed for 32 columns, tried at 16: six rows by two vectors, twelve sums, two vectors of
factors and two broadcasts in turn, in asm, with the rows of `a` read in place from two registers (the
first row and the fourth). One call runs every row: groups of six, then of five, four and three as
the row count needs, never fewer than four rows in a group except at seven rows (four and three).
Fast only, the first pass only, products read in place, passes of exactly 16 columns, from seven
rows; the held kernel keeps what it took (8 rows or more, at most 6 deep). Raw rows: `tall-block.txt`.

A sweep of 180 shapes at 16 columns (2 to 200 rows, 1 to 200 deep, three rounds) set the row bound:
under seven rows the kernel is level with the compiled ones on average and 2 to 5% slower at three
rows, so it leaves those alone. The 75 shapes it takes: 74 faster by 2% or more, none slower, mean
-13.5%, from -2% (200 deep) to -31%.

The kernel as committed (`r5`) against the code before (`r3`, ee68a8b) and LIBXSMM, same session,
lowest of five, one process per shape:

| shape | before | after | change | LIBXSMM | after against LIBXSMM |
|---|---:|---:|---:|---:|---:|
| 16×16×16 | 590 | 457 | -22.5% | 534 | 14% ahead |
| 13×16×16 | 573 | 419 | -26.9% | 473 | 11% ahead |
| 7×16×16 | 346 | 297 | -14.2% | 359 | 17% ahead |
| 100×7×16 | 1,491 | 1,032 | -30.8% | 1,165 | 11% ahead |
| 200×8×16 | 2,449 | 1,973 | -19.4% | 2,307 | 14% ahead |
| 64×64×16 | 4,856 | 4,458 | -8.2% | 5,936 | 25% ahead |
| 1000×4×16 (held) | 5,938 | 5,989 | +0.9% | 6,527 | 8% ahead |
| 6×8×16 (not taken) | 262 | 241 | -8.0% (242 at 43dcda2 too: code placement) | 271 | 11% ahead |
| 24×24×24 (not taken) | 1,109 | 1,112 | +0.3% | 1,087 | 2.3% behind |
| 48×48×48 (not taken) | 7,240 | 7,237 | 0.0% | 7,998 | 10% ahead |
| 8×8×8 (not taken) | 216 | 215 | -0.5% | 247 | 13% ahead |

The shapes of §6b, in that session, `r5`: 200×8×32 3,634 against LIBXSMM's 3,695, 64×4×64 1,501
against 1,565, 100×16×32 3,510 against 3,514, 32×32×32 2,289 against 2,298, 200×8×40 4,905 against
5,166, and 8×16×2000 20,423 against 19,119.

This also retires the 16×16×16 regression §1 left open (529 at the baseline, 572 after; now 457).

The hand-written six-row kernel §5 rejected gained nothing at 200×8×32 and 64×4×64; its design is not
recorded beyond that. This one follows what §6b measured to matter: two row pointers with indexed
addresses, steps in registers, and every group of a block in one call.

## 7a. Status of the goal

Not met. Saturation is not declared for the campaign. What is declared is the limit below: where the
single-thread small-product work stands after §6b and §6c, with the evidence for each part.

**Closed since the last status** (single thread, Fast, LIBXSMM in the same session, lowest of five):

| shape | LIBXSMM ahead before | now |
|---|---:|---:|
| 200×8×32 | 17 to 21% | ours 1.4% ahead |
| 64×4×64 | 17% | ours 3.5% ahead |
| 100×16×32 | 15% | level (3,511 against 3,515) |
| 32×32×32 | 10% | level (2,291 against 2,296) |
| 200×8×40 | 3% | ours 5.3% ahead |
| 16×16×16 | 10% | ours 14% ahead (457 against 534) |

At the 32-column shapes both libraries now run within about 15% of the two-port bound (§6b), so what
is left there is small for either. At 16×16×16 ours takes 457 cycles for 512 multiply-adds, 0.89
each with the graph's overhead in them: the bound is far off at this size, where a call's fixed cost
is a large share. What holds it there was not measured.

**Still open** against the stated bar (beat LIBXSMM on every shape, beat OpenBLAS and BLIS on eight
threads):
- 8×16×2000: LIBXSMM 6 to 10% ahead in three sessions, from 15% (noisy: ours was 6 to 9% faster than
  the code before in two sessions and level with it in the third). The two execute the same
  number of instructions (63,670 against 63,788), so the rest is not instruction count. The likely
  cause, not measured, is how `b`, 128 KB, moves through the cache: the order of blocks and groups,
  which `a10` changed without a consistent gain.
- Tall products of two blocks or more: 1000×8×64 3.2%, 64×32×64 2.7%, 1000×4×64 2.6% behind. Ours walks
  16 groups down one block, then the next. An earlier build with both loops inside the asm was 1 to 2%
  better at 1000×4×64 and 64×32×64 and 2 to 6% worse at 200×8×64 and 1000×8×32.
- Within noise, behind: 64×64×64 0.8%, 200×8×64 0.6%, 500×16×96 0.4%. 24×24×24 is 2.3% behind (1,112
  against 1,087); neither kernel reaches 24 columns.
- Widths that are not whole blocks of 32 (or 32 and 8) keep the code before, and were not raced
  against LIBXSMM again here.
- Eight threads, rayon, behind OpenBLAS: 256³ 7%, 512³ 4%, 1024³ 3%, 200×1000×1000 9%. Not touched and
  not remeasured in this round: these products pack `b`, and the new blocks only run on products read
  in place. Awake workers close most of that, but they are a host decision.

Closed routes (with evidence): a hand-written six-row kernel, the row-pointer store walk, one block
instead of two for the four-row path, the scalar one-row tail, inlining the three-row kernel, sharing
packed `b` up to 8 MB, and the five of §6b. The first hand-written six-row kernel stays rejected; §6c
is a different one. Withdrawn: §7's claim that the depth-8 kernel needs packed `a`. It needed fewer
rows per group, three, whose scales one register addresses.

What the evidence does not show: that 8×16×2000 or the tall shapes are at a limit. Their gaps are
measured, their causes are hypotheses, and no bound has been measured for them, so they are open
work, not saturation.

1. **More widths for the two asm kernels**: 16-column blocks of wider passes (48, 80 and the like, which
   the 32-column rule leaves alone because of the 16 it would leave), and 24 columns.
2. **Order of blocks and groups** for wide passes of few rows and for tall passes of several blocks.
3. **Eight-thread sharing** (§3): 1024³ runs at 75% of peak against OpenBLAS's 78%. Untried: workers
   sharing one packed pass of `b` at a time, as BLIS does.
4. **The widths the rule leaves alone** (54 measured wins of 4% or more), each needing a cheaper path
   for the columns the blocks leave.
5. **Elementwise and CubeCL**: residual gaps of up to 17% on two memory layouts; cause not found.
6. **Code size**: the three-step loops (about 1,800) could be trimmed to the combinations real graphs use.

## 6d. A lone product keeps its route and its kernels' calls (commits 37899cf, 17d5928, 71de434)

Small products are bound by instruction count, not by arithmetic: this CPU renames four instructions
a cycle, and of the 700 instructions a 2×2×32 product ran, 600 chose its route. A program that is one
product of its inputs now works that route out when it is compiled (`Lone` in `program.rs`), and a
fused one whose asm kernels compute all of it keeps their calls and steps too (`Planned`, `Call` in
`kernels.rs`), so a run checks the operands' shapes and calls. After and LIBXSMM are one session, lowest of five;
before is §6c's and §7a's, except 2×2×32, measured with them:

| shape | before | after | LIBXSMM |
|---|---:|---:|---:|
| 2×2×32 | 198 | 92 | 199 |
| 16×16×16 | 457 | 346 | 527 |
| 24×24×24 | 1,112 | 1,045 | 1,086 |
| 32×32×32 | 2,291 | 2,144 | 2,296 |

The counting was done by single-stepping one call under gdb and tallying instructions by function;
`perf` is not installed on this machine.

## 6e. The bench gives every side the same buffer layout (commit 734c8b7)

Each side's output lay wherever the allocator put it, and ours read its own copies of the operands. A
32-byte store that crosses a cache line costs about twice one that does not, so a product two deep
read 3,394 cycles against 6,261 in one process and 6,160 against 3,193 in another, by which side drew
an output 16 bytes off a line. Every side's operands and output now start a page (ours as host
storage read in place), `L3I_BENCH_SKEW` moves all of them by the same bytes, and `L3I_BENCH_RAW`
counts this CPU's raw events for a row (store-buffer stalls, line fills and the like).

Two hypotheses for the two-valued timings were tried first and dropped on the counters: 4 KiB address
aliasing (the alias count fell with a skew and the cycles stayed), and address-space randomization
or the choice of core (still two-valued with both fixed).

## 6f. Any width from eight columns in a plan (commit d2a3bd9)

A plan covered blocks of 32 columns and one of 16. It now covers any width from eight with blocks of
32, 24, 16 and 8 columns, the last moved back over the one before where the width is no whole number
of vectors: those sums are computed twice, to the same bits. Two new kernels walk down a block of 24
columns in groups of up to four rows and one of 8 in groups of up to eight; the kernel for 16 gained
groups of two. Rows go in as few groups as the kernel's largest allows, sizes one apart at most, and
blocks that are not side-by-side blocks of 32 take 48 rows at a time across the blocks.

Which products a plan is sooner for is measured: 3,067 shapes with planning off and on in a build
made for the sweep (`planner-sweep.txt`). On the first grid of 2,210 the plan was sooner by 2% or more
on 1,928, level on 117 and later on 165. The 165 are of three kinds, and `sooner_unplanned` leaves
exactly those to the general path:

- many rows up to three deep in 8, 16 or 24 columns (from 17, 13 and 9 rows; four deep from 21 rows
  in 24 columns), where the kernel that holds every factor in registers is 2 to 25% sooner;
- widths of 9 to 15 columns past a depth that depends on the rows (6 up to six rows, 48 for seven and
  eight, 16 from nine): the plan's two blocks of one vector are two passes with a sum a row each,
  where the general path makes one pass with two;
- widths of 17 to 23 columns at three rows from 16 deep and at nine rows from 32 deep.

A sum waits four cycles for the one before it, so a pass over fewer than eight sums leaves the
multipliers idle, and a plan makes one pass for each block. That is why the deep, few-row, ragged
shapes are its worst: the passes are bound by the wait, and each block adds a whole one. With the
better of the two paths chosen per shape, the first grid was ahead of LIBXSMM on 2,197 shapes and
behind on 8: six two-row products 64 deep in ragged widths (9 to 24%), and 100×2×48 and 100×3×48 (3
to 4%). Ten rows in 9 to 15 columns are the one row count the rule misjudges: planned up to 16 deep,
where the general path is 2% sooner at 12 deep and 8% at 16.

## 6g. The broad kernel and its order for shallow products (commit 39509e6)

Three changes to the blocks of 32 columns, and a measured rule for choosing among them
(`broad-selection.txt`, 520 shapes in four combinations):

- **A kernel for each depth from one to three.** They ran the kernel for any depth, whose loop over
  the products costs a shallow one 5 to 15%.
- **Every group's blocks in one call.** Going across took a call a group; the kernel now moves on to
  the next group itself (`steps[12]` to `steps[15]`).
- **Sums asked for a group ahead.** Sums that have left the first-level cache each wait on their line
  coming back, and a shallow product stores faster than the lines come: the store buffer fills and
  the multipliers stop. At 100×2×128 (51 KiB of sums) that was 4,391 cycles to LIBXSMM's 3,426, with
  the store-buffer-full stall count high and the alias and fill-buffer counts low. Kernels for depths
  one to four that `prefetchw` the next group's six lines take 3,277 down the blocks and 2,951 across
  them. Where the sums stay in the cache the asking costs 4 to 10%, so it is chosen only where they
  are more than 32 KiB and the product is at most four deep (`asks_ahead`).

`goes_across` is the order: across where the sums are asked for ahead, and for products four deep or
more over four blocks or more; otherwise across while there are at most two groups of three rows to a
block (one to a block for products up to three deep over more than four blocks), and down past that.
Chosen by the rule, the 520 shapes are ahead of LIBXSMM on 435, level on 84 and 3% behind on one
(200×5×192, level in the four forced runs), sooner than the rule before on 139 and 2 to 3% later on 7.
Thirteen shapes are more than 3% off their best forced combination, most of them one deep with sums
of 24 to 32 KiB, where asking ahead already pays at one deep and does not yet at two.

Every choice gives the same bits, so no result shows it: a test pins the kernel and the number of
calls a plan makes for 35 shapes.

## 6h. Tried and dropped in this round

- **Across by one call a group for products up to eight deep**: 24 to 37% later at 48×2×64 and
  100×2×64. The loop inside the kernel (§6g) replaced it.
- **A prefetch of the output in the driver**, between calls: 12 to 32% later on tall shapes. Inside
  the kernel a group ahead it pays, but only past the cache (§6g).
- **A far kernel for any depth**: past four deep it lost 2 to 5% everywhere it was measured, so the
  rule never chose it and it was removed.
- **`#[inline]` on the asm drivers**: LLVM does not inline them.
- **Not built: a kernel whose last vector lies at any offset**, so that one pass covers a ragged
  width. It is what the six deep two-row shapes of §7b need: 2×64×20 is two passes of 256 cycles'
  wait where three vectors in one pass would be one. It needs a register the 16- and 24-column
  kernels do not have free.

## 6i. Small programs keep how they run (commits 43509e8 to 8860b52)

A small call is bound by its instruction count, as a small product is (§6d), and most of a small
program's instructions chose how to run it. What a program is does not change between runs, so each
of these is now worked out when the program is compiled and kept in it (`Route` in `program.rs`):

- **One elementwise loop over inputs of its own shape** keeps its compiled loop and which operand is
  which input (`Direct`, `DirectLoop`): a run checks the views and calls it. No scratch, no charge.
- **One product** keeps its route wherever nothing is packed for it, strict as well as fused, and
  products of one column of up to eight rows have a kernel of their own (`column_eights`).
- **Several small stages**, or one row stage, keep how each stage runs and where each temporary lies
  in one arena on the stack, laid out when the program is compiled (`Small`). A run charges the
  budget once, with what the general path's peak would be, and allocates nothing. It is kept only
  when the temporaries fit 8,192 bytes, and taken only for inputs lying whole and in order with
  nothing packed. Anything else runs as before.
- **A lent executor** is not asked by a program with no stage large enough to share, so such a
  program takes the routes above under a host that lends workers.
- **`runInto`'s binding** builds its views from sizes kept with the program, on the stack when no
  more than three inputs are given.

What each costs is in §7c. Tried here and not kept: nothing. Not done: a kernel for products narrower
than eight columns of four to seven rows. A small stage of several loops ran the general path at
`8860b52`; the branch that adds the elementwise operations keeps it (`compute-results.md`, "What the
elementwise operations cost").

## 7b. Status at `39509e6`

Single thread, Fast, LIBXSMM 2.1.0 in the same session, lowest of three, both sides page-aligned:
`survey-39509e6.txt`, 1,040 shapes (rows 2 to 100, depths 2 to 64, widths 8 to 128).

| | shapes |
|---|---:|
| ahead by 2% or more | 1,010 |
| within 2% | 26 |
| behind by 2% or more | 4 |

The geometric mean of ours over LIBXSMM's cycles is 0.74. Against the two-port bound of 16
multiply-adds a cycle, by the product's multiply-adds:

| multiply-adds | shapes | ours | LIBXSMM |
|---|---:|---:|---:|
| under 512 | 140 | 13% | 7% |
| 512 to 4,095 | 428 | 41% | 29% |
| 4,096 to 32,767 | 352 | 75% | 62% |
| 32,768 and more | 120 | 92% | 84% |

Under 4,096 multiply-adds a call's fixed cost is most of it for both, which is what the tiny-call
work after this is for.

The four behind, with this CPU's counters for one call:

| shape | ours | LIBXSMM | behind | what the counters show |
|---|---:|---:|---:|---|
| 2×64×20 | 577 | 464 | 24% | no stalls on either side: two passes bound by the four-cycle wait (§6h) |
| 2×64×29 | 578 | 530 | 9% | the same |
| 100×2×72 | 1,890 | 1,785 | 6% | 3 mispredicted branches a call to LIBXSMM's none; store-buffer stalls 61 to its 126 |
| 100×2×48 | 1,250 | 1,208 | 3% | 2 mispredicted branches a call to none; no stalls |

The two shallow ones are a block of 32 columns and narrower blocks in stretches of 48 rows, three
calls or more whose loops each end on a mispredicted branch; that those branches are the whole
difference is an inference from about 20 cycles each, not a measurement.

Validation at this head: the commit gate (format, pedantic clippy, the workspace's tests); the compute
tests for AArch64 under QEMU (104 pass; they prove the portable paths, not speed: no ARM machine was
available); the minimum-Rust check (1.95, with `DREAM_NET_NATIVE_LTO=off` on this machine, whose
clang and rustc disagree on LLVM's version); a packaging dry run; and the planted bugs of the plan's
kernels, tiler, rule and selection (`mutations-39509e6.txt`): of 181, 172 were caught by an assertion
and 8 by a test binary that died on the bug without naming a test. The one that survived steps
the output wrongly after a group of two rows in the kernel down 24 columns, which is the last group of
every plan that has one, so nothing a plan computes changes; it was left out of the list.

Not in this status: eight threads against OpenBLAS and BLIS (§3, §7a), parked on 2026-12-09 in
favour of small shapes; 8×16×2000 and products that pack `b`, untouched since §7a.

## 7c. Small calls at `8860b52`

The overhead bench, cycles per call (instructions in brackets), one thread pinned. Before is `dbc682b`,
one round; after is the lowest of three rounds with no compiler running, though other work held the
load average near 5, so the cycles are good to a few percent and the instructions exactly
(`tiny-calls.txt`). The shapes are a small learned scorer's: eight candidates of twelve features
against one weight column, one candidate against eight, four heads, and a layer twelve wide with its
bias and its ReLU.

| from Rust, `run_into` | before | after |
|---|---:|---:|
| `add`, 1×4 | 300 (1,072) | 74 (305) |
| `add` then `relu`, 1×4 | 306 (1,093) | 77 (314) |
| `add`, 1×12 | 306 (1,091) | 79 (324) |
| `sumRows`, 1×4 | 114 (443) | 85 (327) |
| `softmax`, 1×4 | 415 (878), one allocation | 304 (638), none |
| product 2×2×2 | 76 (322) | 39 (163) |
| product 8×12×1 | 207 (790) | 99 (329) |
| product 1×12×8 | 147 (525) | 93 (337) |
| product 8×12×4 | 244 (936) | 250 (957) |
| layer 8×12×12 | 1,721 (4,139), three allocations | 605 (1,981), none |
| layer 8×12×12, Fast | 1,679 (4,009), three allocations | 513 (1,626), none |

| from JSL, `runInto`, with the loop's 74 | before | after |
|---|---:|---:|
| a method taking four buffers and more, doing nothing | 176 (544) | 181 (545) |
| `add`, 1×4 | 715 (2,086) | 377 (1,146) |
| `sumRows`, 1×4 | 430 (1,314) | 374 (1,098) |
| `softmax`, 1×4 | 755 (1,751) | 601 (1,415) |
| product 2×2×2 | 441 (1,337) | 327 (1,004) |
| product 8×12×1 | 584 (1,804) | 404 (1,169) |
| product 1×12×8 | 508 (1,539) | 397 (1,177) |
| product 8×12×4 | 625 (1,950) | 574 (1,797) |
| layer 8×12×12 | 2,186 (5,300) | 997 (2,875) |
| layer 8×12×12, Fast | 2,193 (5,171) | 885 (2,522) |
| `add:run` into a new tensor, 1×4 | 2,023 (4,579) | 1,758 (4,015) |

Three targets were set for this round and none was met:

- **`add` 1×4 from Rust in 60 cycles: 74.** What is left is `run_into`'s checks of each view and the
  call through the kept loop.
- **A product 8×12×1 from Rust in 80 cycles: 99.**
- **`add:runInto` in 200 cycles: 377, and 200 is out of reach from here.** A method that takes the
  same buffers and does nothing is 181 of them, with the loop, and the call from Rust is 74 more.
  One `add:runInto`, stepped under gdb, runs 811 instructions inside the call: L3i's trampoline 228,
  its receiver check 72, the retry on a refused budget 31, the binding's work on its arguments 173,
  `Program::run_into` 177, copying 30, the loop itself 94 and the thunk 6. The first two are the
  binder's, for every method of every extension, and are not compute's to change.

The 8×12×4 product did not move: it runs the general tiler's kernels, and nothing here is for it. A
kernel for products four to seven rows tall and narrower than eight columns is the next thing for
these shapes.

Planted bugs for all of the above (`mutations-8860b52.txt`), in three runs as the code landed. Of 69
for the column kernel and the kept routes, 66 were caught by an assertion; two did not compile as
written and were rewritten; and one survived, which moved a bound that never decides where the
kernel's last rows start, so it changed nothing and was left out of the list. Of 59 for a small
program's stages, the two rewritten among them, all were caught. Of 13 for the lent executor and
`runInto`'s binding, all were caught. No test binary died on a bug without naming a test.

**The branch did not compile for AArch64 from `ad78a2d` to `8860b52`**: the column kernel's two
definitions lacked the x86-64 condition its macro has. Nothing run on x86-64 shows that, the tests
under QEMU were last run at `39509e6`, and `fe2c823` was pushed in between. The commit after
`8860b52` puts the condition back.

Validation at the head with that fix: the commit gate; the compute tests for AArch64 under QEMU
(108 pass; they prove the portable paths and say nothing of speed, no ARM machine being
available); the minimum-Rust check (1.95, with `DREAM_NET_NATIVE_LTO=off` on this machine); and a
packaging dry run.

## 8. Reproduce

```sh
# bench binary from HEAD (builds the competitors' shims too)
scripts/compute_compare.sh --no-run              # then copy the printed executable

# one-thread race, cycles, Fast only (L3I_BENCH_ONLY matches labels exactly with '=')
L3I_BENCH_ONLY==graph_Fast L3I_BENCH_SHAPES=16x16x16 ./compute_matrix --bench

# LIBXSMM for comparison (one shape per process: LIBXSMM aborts on some one-row shapes otherwise)
L3I_BENCH_ONLY==graph_Fast,libxsmm L3I_BENCH_BLAS=libxsmm=<path>/libshim.so \
  L3I_BENCH_SHAPES=16x16x16 ./compute_matrix --bench

# the same layout for every side is the default; move all buffers by the same bytes, or count raw events
L3I_BENCH_SKEW=16 L3I_BENCH_RAW=sbstall=0x08a2,brmisp=0x00c5 L3I_BENCH_ONLY==graph_Fast \
  L3I_BENCH_SHAPES=100x2x128 ./compute_matrix --bench

# eight threads, quiet rounds only
L3I_BENCH_EXECUTOR=rayon L3I_BENCH_THREADS=8 taskset -c 0-7 ./compute_matrix --bench
```

Measurement hygiene: never compile while timing; repeat and take the lowest value; drop the first
shape in each process; check the machine's load (rounds with other programs above 60% of a core
are discarded).
