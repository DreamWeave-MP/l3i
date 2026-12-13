# The stack a wasm build needs: limits and measurements

An emscripten build runs on two stacks. Calls and unaddressed locals live on the engine's own:
V8 gives it 984 KB by default, and a page cannot raise it. Locals whose address is taken live on
the shadow stack in linear memory, `-sSTACK_SIZE` bytes fixed at link time (64 KiB by default),
which overflows silently into other data unless the build has `-sSTACK_OVERFLOW_CHECK`.

`tests/stack_limits.rs` drives each shape of nesting to the deepest input that compiles and one
past it, through every stage that reads source: compiling, lowering, the lowering for tools,
running, type checking and `@dream/luau`. Each shape is a test of its own, and fails when it
compiles less deep than it has, or when any stage reports an error at that depth. They are ignored by
default, being measurements:

```sh
cargo test --target wasm32-unknown-emscripten --test integration --features analysis,syntax \
  -- --ignored --nocapture --test-threads=1 stack_limits::
```

## Before any change

Commit `b97357e`, emsdk 4.0.9, node 22.23.1, `-sSTACK_OVERFLOW_CHECK=2`, `-sSTACK_SIZE=8MB`. Shadow
is the most KiB of shadow stack any stage used, and the stage that used it. Engine is the smallest
`node --stack-size` (KB) under which the whole test passes, found by bisection to within 16.

| Shape | Depth | Release shadow | in | Release engine | Debug shadow | in | Debug engine |
|---|---:|---:|---|---:|---:|---|---:|
| binary chain | 998 | 396 | type check | 243 | 1099 | run | 2747 |
| calls | 998 | 459 | type check | 592 | 1099 | run | 5326 |
| coalescing | 998 | 26 | type check | 183 | 59 | luau.parse | 501 |
| comprehension clauses | 86 | 513 | compile | 274 | 1185 | compile | 3308 |
| comprehensions | 128 | 431 | luau.parse | 243 | 537 | luau.parse | 2049 |
| concatenation | 998 | 396 | type check | 243 | 1099 | run | 2747 |
| do blocks | 1000 | 318 | luau.parse | 349 | 845 | luau.parse | 4689 |
| first | 128 | 431 | luau.parse | 243 | 537 | luau.parse | 2049 |
| function types | 498 | 405 | type check | 274 | 634 | type check | 1518 |
| functions | 499 | 350 | luau.parse | 425 | 818 | luau.parse | 4659 |
| generic types | 998 | 662 | type check | 379 | 995 | type check | 4583 |
| if expressions | 998 | 280 | luau.parse | 364 | 1099 | run | 3612 |
| ifs | 999 | 396 | luau.parse | 790 | 892 | luau.parse | 4826 |
| indexes | 998 | 194 | type check | 319 | 1099 | run | 3991 |
| local else | 997 | 404 | compile | 562 | 891 | lowering | 4552 |
| matches | 499 | 363 | type check | 410 | 864 | type check | 4431 |
| method calls | 998 | 490 | type check | 592 | 2191 | run | 5462 |
| negations | 998 | 194 | type check | 243 | 1099 | run | 4127 |
| nots | 998 | 194 | type check | 243 | 1099 | run | 4127 |
| parentheses | 998 | 342 | luau.parse | 425 | 1099 | run | 4127 |
| powers | 998 | 396 | type check | 243 | 1099 | run | 2747 |
| record patterns | 128 | 66 | luau.parse | 92 | 160 | luau.parse | 926 |
| repeats | 999 | 302 | luau.parse | 471 | 830 | luau.parse | 4552 |
| safe navigation | 997 | 395 | compile | 790 | 885 | compile | 2656 |
| slices | 128 | 411 | luau.parse | 243 | 485 | run | 2004 |
| table types | 499 | 342 | luau.parse | 198 | 808 | luau.parse | 3505 |
| tables | 255 | 286 | compile | 364 | 776 | compile | 4309 |
| union types | 999 | 15 | luau.parse | 62 | 23 | luau.parse | 183 |
| whiles | 999 | 333 | luau.parse | 471 | 877 | luau.parse | 4871 |

The number is the stage's whole search, refusals included: 86 comprehension clauses compile in
59 KiB, and the 513 are Luau's, reading deeper ones before it refuses them.

Shapes that fail, of 29, as the shadow stack shrinks:

| `STACK_SIZE` | Release, node's default | Debug, `--stack-size=7800` | Debug, node's default |
|---|---:|---:|---:|
| 8 MiB | 0 | 0 | 26 |
| 4 MiB | 0 | 0 | 26 |
| 2 MiB | 0 | 1 | 26 |
| 1 MiB | 0 | 11 | 26 |
| 512 KiB | 2 | 25 | 26 |

What fails first:

- **Release**, at 512 KiB: type checking nested generic types, and refusing too many comprehension
  clauses. Both are Luau's own recursion. Nothing fails at 1 MiB or on node's default stack.
- **Debug**, on the shadow stack: chained method calls in Luau's compiler, at 2 MiB.
- **Debug**, on the engine's stack: nearly everything. Unoptimized frames take five to eleven times
  the room of optimized ones for most shapes.

The surface lowering is not the first to fail in either build, but it is the largest part of what
nested comprehensions and slices take: their lowered text alone compiles in 164 KiB of the 431.

## After

The same measurements with `-sSTACK_SIZE=1MB`, what `content/docs/building.md` tells hosts to link
with. Every shape passes on node's default stack in both profiles, and CI runs them all that way.

| Shape | Depth | Release shadow | in | Release engine | Debug shadow | in | Debug engine |
|---|---:|---:|---|---:|---:|---|---:|
| binary chain | 998 | 396 | type check | 243 | 396 | type check | 243 |
| calls | 998 | 459 | type check | 592 | 475 | type check | 349 |
| coalescing | 998 | 26 | type check | 183 | 27 | type check | 198 |
| comprehension clauses | 108 | 512 | compile | 284 | 513 | compile | 567 |
| comprehensions | 128 | 207 | luau.parse | 243 | 210 | luau.parse | 319 |
| concatenation | 998 | 396 | type check | 243 | 396 | type check | 243 |
| do blocks | 1000 | 318 | luau.parse | 349 | 324 | luau.parse | 456 |
| first | 128 | 206 | luau.parse | 243 | 209 | luau.parse | 334 |
| function types | 498 | 405 | type check | 258 | 405 | type check | 349 |
| functions | 499 | 350 | luau.parse | 425 | 352 | luau.parse | 592 |
| generic types | 998 | 662 | type check | 379 | 662 | type check | 410 |
| if expressions | 998 | 280 | luau.parse | 364 | 282 | luau.parse | 547 |
| ifs | 999 | 396 | luau.parse | 790 | 402 | luau.parse | 517 |
| indexes | 998 | 194 | type check | 319 | 194 | type check | 349 |
| local else | 997 | 404 | compile | 562 | 405 | compile | 622 |
| matches | 499 | 363 | type check | 410 | 364 | type check | 425 |
| method calls | 998 | 490 | type check | 592 | 521 | type check | 486 |
| negations | 998 | 194 | type check | 243 | 194 | type check | 228 |
| nots | 998 | 194 | type check | 243 | 194 | type check | 228 |
| parentheses | 998 | 342 | luau.parse | 425 | 344 | luau.parse | 653 |
| powers | 998 | 396 | type check | 243 | 396 | type check | 243 |
| record patterns | 128 | 66 | luau.parse | 92 | 73 | luau.parse | 137 |
| repeats | 999 | 302 | luau.parse | 471 | 309 | luau.parse | 517 |
| safe navigation | 997 | 395 | compile | 790 | 400 | compile | 456 |
| slices | 128 | 207 | luau.parse | 243 | 210 | luau.parse | 319 |
| table types | 499 | 342 | luau.parse | 198 | 348 | luau.parse | 289 |
| tables | 255 | 286 | compile | 364 | 291 | compile | 592 |
| union types | 999 | 15 | luau.parse | 62 | 17 | luau.parse | 77 |
| whiles | 999 | 333 | luau.parse | 471 | 340 | luau.parse | 517 |

The comprehension clauses are now over `range(1, 1)`, which ends when run, and go deeper than the
`range(1, 2)` of the first table.

Shapes that fail, of 29, on node's default stack:

| `STACK_SIZE` | Release, before | Release, after | Debug, before | Debug, after |
|---|---:|---:|---:|---:|
| 1 MiB | 0 | 0 | 26 | 0 |
| 512 KiB | 2 | 2 | 26 | 3 |

What changed it:

- **Debug wasm builds optimize the C++** (`build.rs`). That took the worst engine stack from 5462 KB
  to 653, and the worst shadow stack from 2191 KiB to 662. Assertions stay on.
- **The surface emitter writes a rope** instead of recursing: two levels in place, and a hole for
  what is deeper. Nested comprehensions took 431 KiB of
  release shadow stack and take 207; slices took 411 and take 207. What is left is the frontend's
  own descent, at most 128 levels, and Luau compiling the result.

What did not change, and why:

- **Luau's recursion limits are stock on wasm.** Nothing fails at 1 MiB, and lower limits would
  refuse source there that compiles everywhere else.
- **1 MiB, not 512 KiB.** At 512 KiB, type checking nested generic types and refusing too many
  comprehension clauses still overflow, in Luau's own recursion.
- **The margin is the host's.** The deepest release shapes take 790 KB of V8's 984: nested `if`s and
  safe navigation, as before. Host frames below a call into l3i come out of the rest. CI runs every
  shape again with `--stack-size=864`, so 120 KB of it stay the host's.

These are V8's numbers. Other engines size their stacks and frames differently and were not
measured.

## The size of the lowered text

Compiling writes the body of a slice generator twice, once for tables and once for buffers, so one
inside another's body doubles what is inside it. At most three such bodies are around any text: what
is further out is written once, with a loop that tests. No text is written more than 2³ times, and
the output grows linearly. In bytes, for `[for a in xs[1:1] => [for b in (E)[1:1] => b]]` nested in
itself, whose levels alternate between a body and a source:

| Times | Source | `afcb7e5` | Now |
|---:|---:|---:|---:|
| 2 | 93 | 15,733 | 15,733 |
| 4 | 183 | 79,425 | 22,598 |
| 8 | 363 | 1,365,585 | 36,147 |
| 12 | 543 | 21,944,145 | 49,639 |
| 54 | 2,433 | | 194,444 |

Comments are text like any other. One inside an expression is written with that expression, and one
in a construct's own punctuation by that construct, so the bound holds for them and only the two
loops of a slice write one again. A comment in a key, a sink's destination or its offset used to be
written by every construct around it too. With 1 KB of comment under `#(keyed[for y in xs => @, y])`
nested in itself, in bytes lowered and copies of the comment:

| Times | Source | Before | Copies | Now | Copies |
|---:|---:|---:|---:|---:|---:|
| 4 | 1,150 | 7,363 | 5 | 3,251 | 1 |
| 16 | 1,486 | 26,000 | 17 | 9,552 | 1 |
| 100 | 3,838 | 157,308 | 101 | 54,508 | 1 |
| 100, over `xs[1:2]` | 4,338 | 282,935 | 112 | 176,023 | 8 |

`tests/nesting.rs` holds every one of 36 places an expression can stand, inside every other, to the
bound, counts a comment in each of them, and runs nested programs against the same programs written
a function per level. Those raise the same errors, on the same lines.

## Lowering time

Retired instructions for one `Surface::lower` alone, in thousands, x86-64, clang, `-O2`. These repeat
to within 0.1%, or 1% for the tooling column of nested comprehensions.

| Source | Compile, main | Now | Change | Tooling, main | Now | Change |
|---|---:|---:|---:|---:|---:|---:|
| ordinary, no constructs | 3,366 | 3,366 | 0.0% | 3,366 | 3,366 | 0.0% |
| one comprehension in it | 4,669 | 4,669 | 0.0% | 9,782 | 9,767 | -0.2% |
| comprehensions nested 2 | 375 | 376 | +0.1% | 840 | 837 | -0.3% |
| nested 32 | 1,384 | 1,250 | -9.6% | 3,750 | 3,533 | -5.8% |
| nested 128 | 7,567 | 4,808 | -36.5% | 17,726 | 12,866 | -27.4% |
| 400 side by side | 15,146 | 14,967 | -1.2% | 15,196 | 15,014 | -1.2% |
| 400 slices side by side | 14,825 | 14,595 | -1.6% | 15,232 | 15,008 | -1.5% |
| 200 of three levels | 24,609 | 24,147 | -1.9% | 24,876 | 24,397 | -1.9% |
| 400 in one projection | 11,012 | 10,820 | -1.7% | 35,154 | 34,852 | -0.9% |
| slices chained 32 | 9,851 | 9,777 | -0.8% | 10,111 | 10,147 | +0.4% |
| slices chained 128 | 12,384 | 11,127 | -10.1% | 12,643 | 11,497 | -9.1% |
| slice generators nested 3 | 14,581 | 14,417 | -1.1% | 5,933 | 5,845 | -1.5% |
| patterns of 100 fields | 12,804 | 12,895 | +0.7% | 12,804 | 12,895 | +0.7% |
| a slice, 60 filters, 30 generators | 16,767 | 16,609 | -0.9% | 16,996 | 16,805 | -1.1% |
| a slice, 4,000 and 4,000 | 75,200 | 74,283 | -1.2% | 75,508 | 74,567 | -1.2% |
| a comment in every gap | 6,299 | 6,282 | -0.3% | 6,622 | 6,601 | -0.3% |

A pattern pays for one test each time text is appended. Whether a slice dispatches is asked once for
its pipeline: asked at each generator, 4,000 and 4,000 clauses took 158,403.

`examples/lowering_probe.rs` measures two builds against each other in time, in pairs, natively or on
wasm, and compares what they write. Its times are of whole snapshots, which also parse the source
and print the result, so they move less than these counts do. On wasm, against main, 128 levels
lower in 10% less time and no other row moves: the two that seemed to, over 20 pairs, measured 0.1%
and 0.0% over 60.

Around a 60 KB body, at `afcb7e5`, in ms: the mean of 20 paired, interleaved runs, each the median of
15 samples of 20 lowerings, with 95% margins. Node runs unpinned, as a page does.

| Depth | Native before | Native after | Change | wasm before | wasm after | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.144 | 1.123 | -1.7% ± 1.6 | 1.695 | 1.665 | -1.7% ± 1.3 |
| 32 | 2.014 | 1.218 | -39.5% ± 0.6 | 2.592 | 1.846 | -28.8% ± 0.8 |
| 128 | 4.920 | 1.625 | -67.0% ± 0.4 | 5.527 | 2.346 | -57.5% ± 0.5 |

Most of that is the frontend no longer rescanning a nested comprehension once per level around it.

The module is now 30 KB larger than before, of 1.7 MB, and a fresh process that lowers one line takes
62.5 ms, from 63.3: the medians of 60, with 4 ms between the quartiles of each. At `afcb7e5`, two
costs came with it, both V8 compiling 14 KB more wasm. The module's first lowering takes
11.9 ms, from 11.3. And with all of node pinned to one core, where V8's compiler shares it with the
code being timed, the first 600 lowerings at depth 1 measure 1.5% slower.

## The speed of the lowered code

The loop two representations share tests a local that holds the table, or nil. Only slices nested
four deep or more have one. The most it can cost is where the outermost loop rejects every element,
100,000 of them, and so does nothing but test:

| Source | Specialized loops | Shared, testing the kind's name | Shared, now |
|---|---:|---:|---:|
| table | 1.25 ms | 1.69 ms | 1.32 ms |
| buffer | 2.80 ms | 3.58 ms | 3.30 ms |

Those isolate the loop in one build. Between whole builds, over 20 pairs natively and 16 on wasm,
that buffer case is 9% slower than main on both, and the table case 4% and 6%, with a spread about
as wide. Programs of 1 to 6 levels that do work inside, over tables and buffers, long outside or
long inside, and through `any`, `all` and `first`, stay within 4% of main either way, which is
within the spread of their pairs.
