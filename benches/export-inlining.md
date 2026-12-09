# Cross-module inlining of exports: design note and spike

Stage A only. `tests/export_inlining.rs` is a private spike; there is no API.

## What it gains

Nanoseconds per iteration, x86-64 Linux, release build, sandboxed globals, best of seven runs.
The brief's own benchmarks were not available, so these are rebuilt from their descriptions.

| Case | Mode | Cross-module | Inlined | Same file | Gain |
|---|---|---:|---:|---:|---:|
| Cursor reader (`u16` and `skip`) | native | 36.17 | 3.65 | 3.64 | 9.9x |
| `vertexAt` | native | 23.15 | 8.99 | 9.02 | 2.6x |
| Module constants | native | 10.29 | 3.10 | 4.23 | 3.3x |
| An export that calls an export | native | 17.35 | 2.37 | 2.17 | 7.3x |
| Cursor reader | interpreted | 58.24 | 27.29 | 28.19 | 2.1x |
| `vertexAt` | interpreted | 47.83 | 32.39 | 36.12 | 1.5x |
| Module constants | interpreted | 25.95 | 12.21 | 12.21 | 2.1x |
| An export that calls an export | interpreted | 23.50 | 5.36 | 5.36 | 4.4x |

Inlined code is as fast as code in one file, and every result is the same with it and without it.

Times on a busy machine vary. Retired instructions per iteration do not:

| Case | Mode | Cross-module | Members held in locals | Inlined | Same file |
|---|---|---:|---:|---:|---:|
| Cursor reader | native | 395 | 350 | 39 | 39 |
| `vertexAt` | native | 272 | 252 | 53 | 53 |
| Module constants | native | 97 | 53 | 27 | 27 |
| An export that calls an export | native | 187 | 167 | 21 | 21 |
| Cursor reader | interpreted | 746 | 654 | 262 | 262 |
| `vertexAt` | interpreted | 708 | 662 | 490 | 490 |
| Module constants | interpreted | 364 | 226 | 168 | 168 |
| An export that calls an export | interpreted | 311 | 265 | 81 | 81 |

What it costs, for an importer with 400 functions that each call the export once:

| Export | Bytecode | Native code | Instructions to compile |
|---|---|---|---|
| `vertexAt` | 39,392 to 102,060 bytes | 217,851 to 115,729 bytes | 12.3M to 20.0M |
| `skip` | 39,388 to 31,842 bytes | 230,631 to 51,574 bytes | 12.0M to 12.7M |

A copy stays in the module even when every call of it is inlined, as a function that is compiled.
These figures leave out making the summary and rewriting the importer.

### Crossing a native prototype boundary

The exporter computes `x * 3 + 1`. An interpreted loop calls it two million times and
accumulates every result. All four chunks use O2 and type information level 1, with annotated
native selection. Each reported value is the median of nine release-build samples on x86-64
Linux. The regression checks the loop disassembly for a surviving call and checks executed
native blocks independently, with counters switched off in the timed run.

| Loop and callee | ns/iteration | Sealed environments |
|---|---:|---:|
| Interpreted caller, original native export through its module | 27.05 | 26.61 |
| Interpreted caller, out-of-line local copy carrying `@native` | 22.85 | 22.72 |
| Body fully inlined into the interpreted caller | 6.52 | 6.56 |
| Body fully inlined into the individually annotated native caller | 2.37 | 2.23 |

The last column is the same run after every environment is sealed at its first load
(`src/seal.rs`): sealing costs no read or call, and the ranking does not move.

For this arithmetic loop, removing the call saves 76% against the original even when the
caller stays interpreted. Keeping a native copy out of line saves 16%. Prefer direct-call
substitution for small hot exports when the existing chunk settings permit it. Consider
promoting an individual hot caller only under explicit host policy and after measuring it.
The result does not price compilation or establish a benefit for cold callers or costly bodies.
Reproduce with `cargo test --release --features jit,syntax,intern --test integration
time_native_boundaries -- --ignored --nocapture`.

### Copies of the same function

Bytecode of one chunk with eight calls of `vertexAt`, all inlined, by how many copies they share:

| Copies | 0 (calls the module) | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Bytes | 248 | 1,567 | 1,782 | 2,212 | 3,072 |

The body has no type annotations and the calls have constant arguments. Each copy after the first
costs 215 bytes and is never run; under `--!native` it is compiled as well, which was not measured. Luau does not merge equal functions, so
stage B should keep one copy per exporter instance and member, in a file. Two names that resolve to
one loaded instance then share it. Two instances of the same source do not, even with one summary:
each copy binds its own instance's cells (section 3a). Only a copy proven stateless (no captured
module cell, no reference to an original function) may be shared per summary and member. Between files there is nothing to share: each importer needs its own function for
Luau to inline. The inlined bodies are 1,075 of the 1,319 bytes that the first copy adds, so
sharing copies does not change how large a file with many calls gets.

## 1. Mechanism

The importer is compiled with a **summary** of each module it requires: its constants, and the
source of its eligible functions. The frontend writes the literal in place of `M.CONST`, adds a
private `local function` copy after the `require`, and calls the copy. Luau's `-O2` inlines it.

| Alternative | Why not |
|---|---|
| `library_members` in `CompileOptions` | Folds constants only, and the module must be a known global library. Good for a first constants-only step. |
| Luau's JIT inliner | Rebuilds interpreted functions only, so it does nothing for `--!native`. Interpreted, it takes the cursor reader from 746 instructions to 516 and `vertexAt` from 708 to 591. |
| Holding members in locals by hand | Saves the lookups, which is most of what a constant costs. Where there are calls, they cost more. |
| Merging bytecode of modules | Needs changes to Luau, which is never edited. |

The `require` stays, so a module still loads once and its load-time effects still happen.

## 2. Eligibility

- The importer has `local M = require("...")` at its top level, and never assigns `M`.
- The member is declared with `export const` and a literal, or `export function`. An exporting
  module's table is frozen, so what is copied cannot change. `export local` is not eligible: it can
  change while its module loads.
- Resolve free variables by binding. Parameters and invocation locals belong to each call.
  A captured module variable still belongs to the loaded exporting instance. Stage B needs a
  private loader-supplied reference to that instance's storage or accessors for its live cells.
  Two importers of one instance share writes. Two instances of the same source keep separate
  cells. Copying a value at load time is valid only for a proven constant. Leave the original
  call in place if a capture cannot be represented. The text spike implements literal and
  earlier-export dependencies only.
- Preserve the order, count and arguments of ordinary operations, including writes, callbacks,
  yields, errors and metamethod dispatch on caller objects and host userdata. Dynamic calls
  continue to dispatch dynamically. A copy needs no purity proof or closed call graph.
  A reference used as a value, including a self-reference or an alias returned to the caller,
  resolves to the original function. Only direct calls may be redirected.
- Resolve library and loader references against the exporter's sealed environment. Lexical
  shadowing in the importer must never capture a free name in a copy. Sealing a binding only
  fixes its identity. Read mutable object fields at the original point of use. A library used
  for builtin folding must have the compiler's expected meaning in both environments.
- Every environment is sealed at its first load (`src/seal.rs`), so what two environments agree on
  is fixed from then on and is checked once. The summary lists the free globals a copy reads, and
  the Luau libraries its lowering takes as stable (the bitmask a runtime compiles with). Sealing
  makes each binding stable; it does not make two environments' bindings equal. One summary, or one
  importer template, can meet many environments: two instances of an exporter can bind `scale` to 2
  and to 3. So the check belongs to each concrete pairing of an importer instance with an exporter
  instance, made once when that importer instance is created, never once per template or summary.
  It compares each listed global as each environment reads it: through its validated, table-valued
  `__index` chain, without running code, not only the environment table's own entries, since a
  binding is usually inherited. Numbers and vectors compare by representation (`0` and `-0` are
  different divisors), anything else by identity. Identity of a global fixes only the global: a
  copy that reads `cfg.a.b` depends on the tables on that path too, which the host may change, so
  the summary lists whole paths, as Luau's imports do, and each is compared to its end. It requires
  the libraries as instantiating a template does. Instantiating a template already makes this
  check for every import Luau resolved when the template loaded (`Template::imports_agree`, over
  the paths and values `l3i_push_resolved_imports` reads from the loaded prototypes), and stage B
  extends it to a copy's free paths. A mismatch drops the summary for that pairing: the importer
  instance runs the original calls. No global can be rebound afterwards, and no library member
  replaced, so the result holds for the pairing's lifetime and nothing is checked while the
  importer runs. A path through a host table the host may still change is the exception: copying
  is refused for it unless the table is frozen, as a template refuses to clone over one that
  changed since it loaded.
- The check never loads a module early. The exporter instance a pairing names exists only once
  the importer's own `require` of it has succeeded, at its original position (section 3, loading
  order). Until then the importer instance runs with nothing bound: a copied call before that
  point cannot exist, because a copy is only reached through `M`, which the `require` assigns.
  The binding and the check happen at that `require`'s return, once per pairing, with the
  instance the loader returned; if they fail, that importer instance keeps the original calls.
- Carry the exporter's effective optimization and native intent in the summary. An out-of-line
  copy can carry `@native` on its own prototype even in an interpreted importer. Inlining its
  body places those operations in the caller's execution mode. Caller promotion is an explicit
  choice for a specific function, subject to its existing intent and the cost measurements.
- Luau 0.748's `Compiler/src/Compiler.cpp` processes header directives in order, then any native
  function attribute requests optimization level 2 and type information level 1 for the **whole
  chunk**. Native selection still distinguishes individual prototypes from a native module.
  No independent optimization-level override exists for a copied function. If the required
  settings cannot be expressed without changing an unrelated function's compilation policy,
  keep the original call or use a separately compiled closure under the exporter's settings.
  Adding a module-wide native directive is never implicit.
- Use a size and register budget to select profitable sites. The spike limits bodies to 80
  AST nodes. Upstream O2 uses its own cost and register-pressure heuristics and can leave
  a call in place. A private prototype may remain in bytecode even after all calls inline.
- Only `M.f(...)` and reads of `M.CONST` are rewritten. A function used as a value is the module's.
- `M` may be passed anywhere: the table is frozen, so no code changes it once the importer has it.
  That it is the summarized module's table at all is section 3a's question, not this one.

The spike substitutes resolved free-variable references by source range and leaves ordinary
function reads on the module. A production rewrite also needs hygienic generated names, type
dependencies, native attributes and complete assignment detection (including function
declarations). It must respect statement boundaries when inserting literals and retain source
anchors. The private spike exercises a subset of these operations on its benchmark corpus.

## 3. What stays observable

| Observable | Plan |
|---|---|
| Error behavior | Preserve whether evaluation succeeds, raises or yields, and its effects up to that point. Preserve explicit error payloads, including the identity of existing objects. In this opt-in mode, compiler-generated source and line text can change, including in strings returned by `pcall`. Applications that depend on exact error locations, stack depth or tracebacks must leave copying off. |
| Function identity and stack inspection | Ordinary references, including a function stored in a table, captured or returned, keep the original identity. Frame identity, stack depth, traceback locations and the result of inspecting an executing frame are optimization-dependent. A callback may inspect the stack without making the export ineligible. |
| Environment introspection | A copied body runs with the importer's environment. A body that reads an environment by level (`getfenv()`, `getfenv(n)`, which see the running function's) would see the importer's, so it is not eligible; the frontend refuses any call through the free name `getfenv`, whose binding the seal fixes. `getfenv(f)` on a function value is unaffected, since a value reference is the original function. |
| Coverage and breakpoints | Disable copying when coverage, debugging or breakpoints are requested for either side. Coverage must accrue to the original chunk. A host that enables these facilities after compilation must use unmodified importer bytecode. |
| Loading order | Keep each `require` at its original position, including requires whose uses were all rewritten. Do not execute a module to build a summary, insert a dependency load, or run a copied body before the original require succeeds. Preserve loader effects, errors, one-time initialization and cycle behavior. |
| 200 locals | A copy is one local. Stop adding copies at a budget, and leave the rest as calls. |
| Recursion | Keep recursive calls directed to the original binding when further expansion exceeds the budget. Keep module initialization and cycles under the original loader. |
| Two names for one module | A summary belongs to a digest, not to a name. Names that resolve to one loaded instance share one copy; separate instances of one source get one each, since a copy binds its instance's cells. Compiled bodies may be shared by summary; bound copies by instance (section 3a). |
| A host that replaces a module | The copy would be stale. Section 3a says when a summary may be given, and what replacing a module must do. |

## 3a. Provenance

A copy is correct only if the table that `require` hands the importer at run time is the table that
the summarized source makes. A frozen table does not prove that. Freezing says the table does not
change after it was frozen. It does not say which source made it, which loader returned it, whether
it was replaced or reloaded since, or whether someone changed it before it was frozen. Stage B gives
an importer a summary only when the host can show all four of these:

1. **Loader identity.** The `require` the importer calls is the host's loader, the same function
   that resolved the module when the summary was made. The importer never shadows `require` at
   any depth (an eligibility rule, beside not assigning `M`); it cannot assign it, because its
   environment is sealed. The name is the host's function, compared by identity when the importer
   is loaded, and the seal keeps it so for as long as the importer runs. Any other `require` can
   return any table.
2. **Resolved revision.** The host resolves the path as that loader would from the importer
   (relative paths, aliases, search order) to a module identity, and the module's **revision**: a
   digest of the exact source bytes it compiles. The summary is built from those bytes and nothing
   else. When the importer is loaded, resolving again must give the same identity, and a revision
   whose summary is the same: the same revision, or one whose summary the host computes again and
   finds equal (a host may keep a revision's summary hash beside the revision). Equal names, equal
   paths or equal modification times are not enough.
3. **Export table and summary correspond.** The loader records, when it loads a module, the
   revision it compiled. When the importer is loaded, the module is either already loaded with a
   recorded revision whose summary is the summary's, or the loader is pinned to such a revision for
   as long as the importer's bytecode lives, and loading anything else fails the importer's
   `require` rather than returning it. The module's table is its export table, frozen by the
   module's own compiled code before the chunk returns, so no other code sees it unfrozen. Each
   copied constant is a literal and each copied function is the summarized source, so the frozen
   table holds exactly what the summary says.
4. **Cache validity.** Bytecode compiled with a summary is valid only while 1 to 3 hold. A host
   that reloads or replaces a module, as hot reload does, gives it a new revision and a new loaded
   instance. Where that revision's summary is the old one's, the importer's *bytecode* stays valid;
   its existing *closures* do not move to the new instance. Otherwise the host must reload every
   importer compiled against the old summary, or keep the old module instance for them. An importer
   running with copies of the old summary while `require` returns a module without it is the stale
   case above.

Three identities answer three questions, and none stands in for another:

| Identity | What it decides |
|---|---|
| Summary hash | Whether compiled importer bytecode can be reused (section 4) |
| Source revision | Provenance: which bytes the summary was built from (2 and 3 above) |
| Loaded module instance | The live captured cells and the original functions a copy's free variables and value references bind to |

Two instances of the same source have the same revision and summary but separate cells:

```luau
local counter = 0

export function increment()
    counter += 1
    return counter
end
```

An importer instance whose copy of `increment` writes instance A's `counter` cannot switch to
instance B because B's summary is equal. Each importer instance pins the exporter instance its
copies bind, through the private loader-supplied reference section 2 describes, for as long as it
lives. A reload may reuse the compiled importer bytecode, but binding the new exporter instance
takes a new importer instance (its chunk run again against the new bindings) or equivalent
rebinding machinery; the old importer instance keeps the old exporter instance alive until it
goes. Equal summaries license sharing code, never sharing state.

An equal summary must supply all inputs that determine the meaning and eligibility of every
copy. Hash the normalized, resolved representation of literal values and function bodies,
including ordered dependencies on other exports, the layout and access semantics of captured module cells, builtin bindings, effective compilation modes,
native eligibility, and resolved type dependencies. A type reference includes the meaning of
the referenced type and its transitive dependencies, including anything used to lower or specialize
operations. Distinguish types by their resolved identity where identity matters. Include any
module-level fact that the eligibility proof relies on, and any lowering input or option that
can change copied code or its effects. Compiler, flag-policy and summary-format versions bound
that interpretation. A proof that depends on state outside the summary must be checked again
at compile or load time, as appropriate.

Omit original source positions from the summary when they do not affect lowering, eligibility,
or supported observables. A private edit may leave the summary unchanged only when it changes
none of these inputs. Keep the loader checks even on a summary hash hit because distinct revisions
can have equal summaries and still have different initialization effects or export identities.

Where any of these fails or cannot be checked, the summary is dropped and the importer is compiled
without it. That is always correct, only slower. The spike assumes all four and checks none.

## 4. Invalidation

Two questions, kept apart: which bytecode a compile makes, and whether that bytecode may run
against the modules there are now.

**What the bytecode is.** An importer's bytecode depends on its own source, the compile options, and
the summaries it was given, in the order it requires them: which of them it used is known only
afterwards. Its cache key is a hash of: its source; the compile options; the Luau and L3i versions
and the flag policy; the summary format's version; the libraries the importer compiles for (a sealed
environment's bitmask, section 2); and, for each summary, the module identity and the summary's own
hash. Not the module's revision: a copy depends on the summary alone (section 3a), so two revisions with one summary make the same bytecode.
Editing or moving a private function preserves the key when the resolved summary and all its dependencies stay equal. A change in one module reaches another only through a changed
summary.

**Whether it may run.** The key says nothing about the modules there are now, so a hit is not a
licence to run. Each time bytecode is taken from the cache, as each time it is compiled, section 3a
is checked again for every summary in its key: the loader is the host's, each module resolves to
the same identity, and its revision, the one loaded or the one the loader is pinned to, has a
summary with the key's hash. A host keeps each revision's summary hash, so that this costs a lookup
where the revision was seen before and one summary otherwise. A failed check is a miss: the importer
is compiled again with the summaries there are now, or without the one that cannot be shown.

## 5. The corpus

0 of 4,209 Jess modules are eligible as written: none has a value export. 776 return
`table.freeze(...)` and are the natural first to migrate; 734 return a table constructor and 1,250 a
local. Migrating is turning `local function f` into `export function f` and deleting the `return`.
It changes meaning where a module returns anything but that table, or changes it after loading.

## What stage B would need

The summary type and how a host produces it from source, the rewriting in the frontend with a source
map, the option (off by default), the four provenance checks of section 3a in the host's loader, and
tests for every row above, including a replaced `require`, a module reloaded at another revision
with another summary and with the same one (a private edit: a hit that runs), a function moved in
its file (the same key), and a stale cache entry.
A buffer layout could travel in the same summary: a name, a size, and each field's kind and offset.
What it would take is an `export layout` form and a namespace for `M.Layout`.
