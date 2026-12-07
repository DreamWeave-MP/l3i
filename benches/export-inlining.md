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

### Copies of the same function

Bytecode of one chunk with eight calls of `vertexAt`, all inlined, by how many copies they share:

| Copies | 0 (calls the module) | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Bytes | 248 | 1,567 | 1,782 | 2,212 | 3,072 |

The body has no type annotations and the calls have constant arguments. Each copy after the first
costs 215 bytes and is never run; under `--!native` it is compiled as well, which was not measured. Luau does not merge equal functions, so
stage B should keep one copy per digest of a summary and member, in a file. Two names for one module
then share it. Between files there is nothing to share: each importer needs its own function for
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
- A copy may read parameters, locals created for that invocation, literal exported constants,
  Luau's own libraries, and earlier eligible exports. Resolve every reference by binding. Reject
  module-private state, mutable exports, writes to shared bindings, nested closures and varargs.
  Copies may operate on caller-supplied state under the same effect rules as the original.
- Prove the call graph closed before copying. Follow calls through local and member aliases and
  through eligible exports. Calls must resolve to a proved export or a built-in operation with
  known effects for those argument types. Reject dynamic calls and operations that could invoke
  user code through a callback or metamethod unless the reachable code is proved eligible.
  Reject stack and function introspection throughout this graph, including `debug.info` and
  `debug.traceback` accessed through aliases, table lookups or another export. An unresolved
  binding or call makes the member ineligible. Propagate that result to its callers.  An
  eligible export used as a value inside a copy must still refer to the module's original
  function. In the first implementation, reject bodies that capture, return or otherwise
  expose a reference to another export as a value; aliases used only at proved call sites
  may be resolved to those calls.
- It is small enough. The spike's limit is 80 syntax nodes, which says nothing about whether Luau
  inlines it: Luau's own limit is a cost of 25, or up to three times that for what constant arguments save. A
  copy over that is a plain call, which costs size and gains little. Stage B should estimate that
  cost, with what the copies it calls cost, as Luau does not add up nested inlining. It should copy
  functions only at `-O2`, and only a few: Luau stops inlining past 128 registers, and a copy that
  needs more than 32 is not inlined.
- Compare effective compiler settings after applying the header directives in order and all
  compiler-recognized native attributes. Copy only when the importer can preserve the member's
  native eligibility and relevant compilation semantics, including effective optimization,
  type information and native function attributes. A source spelling of `--!native` alone
  does not establish a match.
- Neither file assigns or shadows a library name that a copy uses, at any depth.
- Both modules have Luau's own libraries, unchanged, in one environment. `setfenv`, `_G.math = ...`
  and `math.abs = ...` each change what a call means in one module and not in the other. A frozen
  library rules out the last only: `sandbox_globals` leaves `setfenv`, and code in a `Sandbox` may
  assign to its own `_G`. A file that names `setfenv`, `getfenv` or `_G` is therefore not eligible.
- **The contract for the host.** Reading the files cannot establish the bullet above, as code in a
  third file can change an environment. A host may give an importer a module's summary only when, for
  every library name that the summary lists as used: in both chunks' environments the name is Luau's
  own library or function, as the host saved it before any script ran, a library was already frozen
  then (frozen by now is not enough: it may have been changed first), and neither environment can
  later give the name another value (it is frozen itself, or has no writable table in front of the
  frozen one). The same custom library in both is not enough: the
  compiler computes `math.abs(-3)` from the name, whatever the environment holds. Equal names are
  not enough either, nor is agreeing when the importer is loaded: `environments_must_agree` and
  `agreeing_when_loaded_is_not_enough_for_an_open_environment` show a copy and its module
  returning different results in each case. Each part is checked when the importer is loaded, and
  the summary is dropped when one fails: the importer is then compiled without it. A `Sandbox`
  gives each script a writable environment of its own, so it does not meet the contract today.
  Where an environment differs, a copy's bytecode must not be shared either: what the environments
  agree on is part of the cache key (section 4).
- Only `M.f(...)` and reads of `M.CONST` are rewritten. A function used as a value is the module's.
- `M` may be passed anywhere: the table is frozen, so no code changes it once the importer has it.
  That it is the summarized module's table at all is section 3a's question, not this one.

**Found by the spike:** copying must work on names the parser resolved, not on text. The spike
replaces names in a copy's text, which is wrong when a string or comment holds that name. It also
joins a copy's lines, so a `--` comment in it hides the rest, and it misses `function M()` as an
assignment of `M`. A literal cannot be written in parentheses where a statement begins: after
`a(1)`, `("x"):upper()` calls what `a(1)` returns. Such a read stays `M.S`. Types
need the same care: a copy that mentions a type its module declares does not type check in the
importer, so types in copies are inlined: native code uses the types of locals.

## 3. What stays observable

| Observable | Plan |
|---|---|
| Error behavior | Preserve whether evaluation succeeds, raises or yields, and its effects up to that point. Preserve explicit error payloads, including the identity of existing objects. In this opt-in mode, compiler-generated source and line text can change, including in strings returned by `pcall`. Applications that depend on exact error locations, stack depth or tracebacks must leave copying off. |
| Function identity and stack inspection | A value read such as `M.f` must always return the original export. A copy must never expose itself through introspection or calls reachable from its body. For example, an export returning `debug.info(1, "f")` cannot be copied because its result must compare equal to `M.f`. External profilers and error handlers can observe changed frames in this opt-in mode. |
| Coverage and breakpoints | Disable copying when coverage, debugging or breakpoints are requested for either side. Coverage must accrue to the original chunk. A host that enables these facilities after compilation must use unmodified importer bytecode. |
| Loading order | Keep each `require` at its original position, including requires whose uses were all rewritten. Do not execute a module to build a summary, insert a dependency load, or run a copied body before the original require succeeds. Preserve loader effects, errors, one-time initialization and cycle behavior. |
| 200 locals | A copy is one local. Stop adding copies at a budget, and leave the rest as calls. |
| Recursion | A function that reaches itself is not eligible. Copies go one way, from required to requirer, so modules that require each other copy nothing. |
| Two names for one module | A summary belongs to a digest, not to a name. They share one copy. |
| A host that replaces a module | The copy would be stale. Section 3a says when a summary may be given, and what replacing a module must do. |

## 3a. Provenance

A copy is correct only if the table that `require` hands the importer at run time is the table that
the summarized source makes. A frozen table does not prove that. Freezing says the table does not
change after it was frozen. It does not say which source made it, which loader returned it, whether
it was replaced or reloaded since, or whether someone changed it before it was frozen. Stage B gives
an importer a summary only when the host can show all four of these:

1. **Loader identity.** The `require` the importer calls is the host's loader, the same function
   that resolved the module when the summary was made. The importer never assigns or shadows
   `require` at any depth (an eligibility rule, beside not assigning `M`). Its environment cannot
   give `require` another value later: the name is the host's function, compared by identity when
   the importer is loaded, in an environment that is frozen or has no writable table in front of
   it. Any other `require` can return any table.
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
   that reloads or replaces a module, as hot reload does, gives it a new revision. Where that
   revision's summary is the old one's, importers stay valid. Otherwise the host must reload every
   importer compiled against the old summary, or keep the old module instance for them. An importer
   running with copies of the old summary while `require` returns a module without it is the stale
   case above.

An equal summary must supply all inputs that determine the meaning and eligibility of every
copy. Hash the normalized, resolved representation of literal values and function bodies,
including ordered dependencies on other exports, builtin bindings, effective compilation modes,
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
and the flag policy; the summary format's version; what the environments agree on (section 2); and,
for each summary, the module identity and the summary's own hash. Not the module's revision: a copy
depends on the summary alone (section 3a), so two revisions with one summary make the same bytecode.
Editing a private function, or moving one in its file, leaves the summary and so the key as they
were, and recompiles nothing else. A change in one module reaches another only through a changed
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
