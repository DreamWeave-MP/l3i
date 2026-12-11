# Cross-module inlining of exports: design and measurements

`l3i::exports` (`src/exports.rs`, `csrc/export_inlining.cpp`) is the production path; its tests
are `tests/exports.rs`. `tests/export_inlining.rs` is the earlier spike, a text rewrite kept as the
performance target and for its native-boundary and duplicate-copy measurements.

## What it gains

Nanoseconds per iteration on the spike's corpus (`tests/export_inlining.rs`, `MAIN` over
`READER`): x86-64 Linux, release build, sandboxed globals, best of seven runs of two million
iterations. "Production" is `Sandbox::load_template_with_exports_in` with the module's summary,
through the guard. `exports::the_corpus_runs_the_same_every_way` checks that the four give the same
results; `cargo test --release --all-features --test integration exports::time_the_corpus --
--ignored --nocapture` reproduces the times.

| Case | Mode | Through the module | Spike | Production | Same file |
|---|---|---:|---:|---:|---:|
| Cursor reader (`u16` and `skip`) | native | 32.13 | 3.37 | 3.40 | 3.37 |
| `vertexAt` | native | 20.82 | 8.00 | 7.79 | 7.79 |
| Module constants | native | 9.62 | 2.77 | 2.81 | 2.74 |
| An export that calls an export | native | 15.75 | 2.20 | 2.20 | 2.18 |
| Cursor reader | interpreted | 53.85 | 24.61 | 25.13 | 24.62 |
| `vertexAt` | interpreted | 46.05 | 33.72 | 33.66 | 33.59 |
| Module constants | interpreted | 24.30 | 11.59 | 11.51 | 11.67 |
| An export that calls an export | interpreted | 21.60 | 4.95 | 4.97 | 4.96 |

The production path reaches the spike's gains and code in one file, within noise: 2.3x to 9.5x
native, 1.4x to 4.4x interpreted. Nothing runs per call; the guard runs at the `require`.

### What it costs

The same corpus, `exports::cost_of_copies` (release, microseconds and bytes):

| | Without summaries | With |
|---|---:|---:|
| Make the module's summary | | 126 µs, once per revision and options |
| Compile the importer | 40 µs | 112 µs |
| Importer bytecode | 897 bytes | 1,899 bytes |
| Template, loaded (VM allocation) | 3,010 bytes | 6,378 bytes |
| Instantiate the template | 6.4 µs | 7.8 µs |
| Instantiate and run the chunk, interpreted | 7.2 µs | 11.9 µs |
| Instantiate and run the chunk, native (before pinning) | 7.1 µs | 11.4 µs |

The chunk's run includes the guard, which reads each global path a copy uses in both
environments per importer instance and pins the tables they read through that are not sealed yet,
and everything else once per module table (a weak-keyed memo
from the table to the summary it matched). Making the copies' closures is the rest. The bytecode
grows by each copy (Luau keeps a function even when every call of it is inlined) and by the
inlined bodies. Native code size was measured for the spike only (below); the runtime does not
report it. The interpreted row is the median of three runs alternated with pinning every table
on each instance, which took 12.4 to 14.1 µs; the native row predates pinning.

### Native intent

Under `Annotated`, an importer that is not native calling the `--!native` reader
(`exports::time_the_policy`):

| Case | Through the table | Copies, caller left interpreted | Copies, interpreted module | Caller promoted (shipped) | Importer `--!native` |
|---|---:|---:|---:|---:|---:|
| Cursor reader | 62.89 | 26.45 | 25.96 | 3.44 | 3.61 |
| `vertexAt` | 32.43 | 36.20 | 33.06 | 8.33 | 8.43 |
| Module constants | 25.47 | 12.14 | 11.46 | 11.61 | 3.88 |
| An export that calls an export | 27.16 | 5.20 | 5.08 | 2.50 | 2.27 |

An inlined body runs as its caller does, so a native export inlined into an interpreted caller
loses its native code: `vertexAt` got slower than calling the original through the table. A
local `@native` copy does not help, since the copy is inlined. So a function that calls a copy of
a native export is made `@native` itself: the export's intent is kept and inlining is never held
back by the importer's mode. Constants carry no intent, so reading one promotes nothing; the
whole of that gain is the folding. A call at the importer's top level is not promoted (the main
chunk runs once). Debug information and frames differ for a promoted function, as for any native
one.

The spike's boundary measurement (`time_native_boundaries`, `x * 3 + 1` called two million
times from an interpreted loop) agrees: through the module 27.05 ns, an out-of-line `@native`
copy 22.85, inlined into the interpreted caller 6.52, inlined into a native caller 2.37.

### Copies of the same function

One copy per module and member per importer. Luau does not merge equal functions, and a copy
after the first costs 215 bytes and is never run (spike, `duplicate_copies`). For 400 functions
calling `vertexAt` the spike measured 39,392 to 102,060 bytes of bytecode and 217,851 to 115,729
bytes of native code; calling `skip`, 39,388 to 31,842 and 230,631 to 51,574.

## 1. Mechanism

**Summary.** `ExportSummary::new(source, options)` parses the module, finds its `export
function`s and `export const`s (`l3i_export_candidates`), compiles it at debug level 2 and loads
the bytecode into a scratch VM that runs nothing (`l3i_export_protos`), to take each function's
fingerprint and upvalue names. Eligibility is then settled as a fixpoint (section 2). The summary
holds the copies' source text, their fingerprints, upvalue positions, the global paths they read,
and the literal constants; its hash covers all of that and the compile options. `revision()` is a
separate hash of the source bytes, for provenance. `to_bytes`/`from_bytes` let a host keep it.

**Splice.** `compile_with_exports(importer, options, &[(specifier, &summary)])` parses the
importer and, after the dialect lowering, rewrites its AST before Luau compiles it:

```luau
local M = require("reader")
-- becomes
local M = __l3i_exports(require("reader"), "<token>")
local function skip(cursor, n) return cursor + n end
local function u16(b, cursor) return buffer.readu16(b, cursor), skip(cursor, 2) end
```

The copies are new locals in the AST, so the importer's own names cannot shadow or reach them;
a value a copy binds is one more local the guard returns (`local M, __l3i_bound_state = ...`).
Calls `M.f(...)` of a copied export call the copy; reads of `M.CONST` become the literal. Copies
take the original's source positions, so an error in one points at the `require`. The copies
follow the `require` in dependency order. Luau's `-O2` inlines them where its own cost model
says to.

**Guard.** `__l3i_exports`, installed by `ExportsExtension`, checks the module against the
token compiled into the importer and returns it with the values the copies bind (section 3a).

### Alternatives

| Alternative | Why not |
|---|---|
| `library_members` in `CompileOptions` | Folds constants only, and the module must be a known global library. |
| Luau's JIT inliner | Rebuilds interpreted functions only, so it does nothing for `--!native`. |
| Holding members in locals by hand | Saves the lookups, which is most of what a constant costs; calls cost more. |
| Merging bytecode of modules | Needs changes to Luau, which is never edited. |
| A text rewrite (the spike) | No source map, no hygiene, no checks; same speed. |

## 2. Eligibility

An importer site is `local M = require("<specifier>")` at the top level, with `M` never
assigned and the specifier one the host gave a summary for. Then:

- An `export function` is copied when its body has no function expressions, no `getfenv` or
  `setfenv`, at most 160 syntax nodes, and every name it reads is one of: its parameters and
  locals; a module local holding a literal that is never assigned (substituted); a module local
  never assigned (bound: read from the original's upvalue by the guard, so it is the module
  instance's own value, a table of state included); another copied function or a helper that is
  copyable itself (called directly); or a global path the module never assigns. Reading a module
  local that is assigned anywhere makes it ineligible: Luau cannot share a variable between two
  chunks' functions (it has no `lua_upvaluejoin`).
- A helper (a non-exported function) is copied only as a dependency, and binds nothing.
- An `export const` with a literal is substituted.
- Functions that call each other in a cycle are not copied, nor a function whose name, or a
  callee's, is declared twice at the module's top level (summaries name functions), nor one whose
  name or source spells `__l3i_` (the prefix of generated names, which its own names could capture), nor
  one reading a global path longer than 255 bytes.
- In the importer, a site whose copies read a global the importer assigns is left alone, and
  copies stop at a budget of 160 top-level locals.
- `M.f` as a value, `M:f()`, and `M` passed anywhere keep the module's own functions and table.
- A summary is made for the environment its module compiles for: sealed, with the libraries the
  sandbox holds, which decide what the lowering takes as stable. `ExportSummary::new` makes one for
  Luau's standard libraries, `Sandbox::export_summary_in` for a sandbox's own, and an importer copies
  only from summaries made for its environment.
- An importer compiled with coverage on gets no copies, so coverage accrues to the module.
  Its disassembly (`disassemble_with_exports`) shows the same. A specifier listed twice among the
  imports is an error: which summary it names would be ambiguous.

`what_cannot_be_copied_is_left_as_a_call` covers each refusal.

## 3. What stays observable

| Observable | Production behaviour |
|---|---|
| Results and effects | The same, in the same order: argument evaluation, writes through bound tables, metamethods and host userdata calls, yields. `the_corpus_runs_the_same_every_way`, `a_copy_binds_the_state_of_the_instance_it_required`. |
| Errors | What the original raises, with the same payload (`errors_and_their_payloads_are_kept`). Positions, tracebacks and stack depth are the importer's. |
| Function identity | `M.f` as a value is the module's function (`a_function_used_as_a_value_is_the_modules`). |
| Environment introspection | Functions that call `getfenv`/`setfenv` are not copied. |
| Loading order | Each `require` stays where it was; nothing is loaded to make a summary or by the guard; a failing `require` fails as it did (`a_require_that_fails_fails_as_it_did`). |
| Debug information | Copies and promoted functions are the importer's; frames differ. A debugger cannot set an upvalue of a module function a guard matched: the copies keep what was matched (`a_matched_function_keeps_its_upvalues_from_a_debugger`). |
| Coverage | Off with copies. |

## 3a. Provenance and binding

The guard runs once per `require` that returns, with the table that `require` returned, and
raises "compile the importer again" unless:

1. the table is frozen (an export table is frozen by its module's own code before it returns);
2. each constant the importer read is in it, equal by representation;
3. each copied function is in it, and its prototype hashes to the summary's fingerprint: its
   code, constants, upvalue count and shape. The words the interpreter patches as it runs (cache
   slots, call feedback slots, coverage counters, userdata access opcodes) are left out, so a
   module that already ran still matches (`a_module_that_has_run_still_matches`). Each helper a
   copy calls is reached through the original's upvalue and checked the same way;
4. every global path a copy reads reads the same value in the importer's environment and the
   module's, where each environment is sealed and every table the path reads through after it,
   and every metatable whose `__index` it follows, is frozen. It is checked per importer
   instance, since two instances can be given different environments
   (`a_global_the_environments_read_differently_raises`). Frozen is not yet permanent: the host
   can thaw a table it froze. So once the paths agree, the guard records each table and
   metatable they read through as sealed, and `Table::set_read_only(false)` and
   `set_read_only_field` refuse it from then on (`a_table_a_copy_reads_through_stays_frozen`).
   A path through a read-only view stops at the view's backing table, which the host keeps
   writable; such a copy raises at the `require`.

A match of 1 to 3 is remembered per table in a weak-keyed registry memo, and the table is pinned as
its paths are, so the host cannot thaw it and change what was matched; the functions matched are
recorded too, and `DebugScope::set_upvalue` refuses them. Further importer
instances against the same module instance check only 4 and bind. The guard then returns the
module and each bound value, read from the original functions' upvalues: the copies of that
importer instance use that module instance's state for as long as they live. A reload makes a new
module instance; importer instances made before keep the old one, new ones bind the new one, and
all share the same compiled bytecode (`a_copy_binds_the_state_of_the_instance_it_required`).

This is the host-certified model. The fingerprint proves the code is the summary's, not where it
came from: the host certifies provenance by handing the right summary to the compile, and by
using `is_current` (below). What the guard cannot prove, a function whose code matches but whose
module was built otherwise, the fingerprint and freeze still make safe to copy: a copy runs the
same code over the same bound values.

## 4. Caching and invalidation

`cache_key(importer, options, imports)` hashes the summary format, the crate and Luau versions,
the compile options, the importer's source and each specifier with its summary's hash. Not the
module's revision: a private edit that leaves the summary the same keeps the importer's bytecode
(`a_cache_key_follows_summaries_not_revisions`). Library member answers fold into the bytecode
too, so they count by `LibraryMembers::identity`; options carrying answers without one get no
key (`None`). `SpecializedChunk::uses` records the summaries a
compile used; `is_current(resolve)` asks the host for the summary hash each specifier resolves to
now and says whether the bytecode still applies. A host that skips that check gets the guard's
error at the `require`, never stale copies (`stale_copies_raise_at_the_require`). This is shaped
for a compile-once, instantiate-many loader with a bytecode cache, such as Jess's, without
depending on one.

## 5. Multiversioning (B3): not shipped

A consumer compiled twice, generic and specialized, with the version picked once at the
`require`, would let a mismatch run the generic code instead of raising. It was not built. What
the measurements above say it would cost: the importer's bytecode and its template's memory carry
the generic versions as well (roughly the 897 bytes and 3,010 bytes of the generic importer again,
on top of the specialized one), every function of the importer is selected through a local at
load, and promoted functions are compiled natively twice. What it would buy: the one case the
guard raises for that a host cannot see before running, an importer instance given an
environment whose globals differ from its module's. Every other mismatch (a new revision with a
different summary) `is_current` reports before the importer runs, and the host compiles again,
with or without the summary. So B1 and B2 ship, and a host that gives instances different
globals compiles those importers without summaries.

## 6. Not copied, by design

- Module locals assigned anywhere (counters, lazily set state): no variable sharing across chunks.
- Functions that make closures: a copy would make them in the importer, with different identity.
- Functions over the size budget, and cycles.
- Method calls (`M:f()`), and `export local`.
- Anything under coverage.

## 7. The corpus

0 of 4,209 Jess modules are eligible as written: none has a value export. 776 return
`table.freeze(...)` and are the natural first to migrate; 734 return a table constructor and 1,250 a
local. Migrating is turning `local function f` into `export function f` and deleting the `return`.
It changes meaning where a module returns anything but that table, or changes it after loading.

## 8. Compile time with many sites

`exports::cost_of_many_sites`: an importer with 2,000 statements calling through a growing number
of `require` sites, compiled with the summary (release, ms a compile). The uses of every site are
found in one walk of the importer, and none once the 160-local budget is spent:

| Sites | One walk per site | One walk for all |
|---:|---:|---:|
| 10 | 7.07 | 6.75 |
| 100 | 17.58 | 9.81 |
| 150 | 23.14 | 10.33 |
| 170 (over the budget) | 25.23 | 10.04 |
