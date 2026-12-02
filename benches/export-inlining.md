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

## 1. Mechanism

The importer is compiled with a **summary** of each module it requires: its constants, and the
source of its eligible functions. The frontend writes the literal in place of `M.CONST`, adds a
private `local function` copy after the `require`, and calls the copy. Luau's `-O2` inlines it.

| Alternative | Why not |
|---|---|
| `library_members` in `CompileOptions` | Folds constants only, and the module must be a known global library. Good for a first constants-only step. |
| Luau's JIT inliner | Rebuilds interpreted functions only, so it does nothing for `--!native`. |
| Merging bytecode of modules | Needs changes to Luau, which is never edited. |

The `require` stays, so a module still loads once and its load-time effects still happen.

## 2. Eligibility

- The importer has `local M = require("...")` at its top level, and never assigns `M`.
- The member is declared with `export const` and a literal, or `export function`. An exporting
  module's table is frozen, so what is copied cannot change. `export local` is not eligible: it can
  change while its module loads.
- A function's free names are its parameters, its locals, Luau's own libraries, and other eligible
  exports declared before it. It has no varargs and no function inside it. The spike's limit is 80
  syntax nodes.
- Neither file assigns or shadows a library name that a copy uses.
- Only `M.f(...)` and reads of `M.CONST` are rewritten. A function used as a value is the module's.
- `M` may be passed anywhere: the table is frozen.

**Found by the spike:** copying must work on names the parser resolved, not on text. The spike
replaces names in a copy's text, which is wrong when a string or comment holds that name. Types
need the same care: a copy that mentions a type its module declares does not type check in the
importer, so types in copies are dropped or inlined.

## 3. What stays observable

| Observable | Plan |
|---|---|
| Error lines and tracebacks | A copy's bytes map to the importer's `require` line today. Luau keeps one chunk name per function, so an inlined error can name only the importer. Either accept that for code that can raise, or allow only functions that cannot. **This needs a decision.** |
| `debug.info` | Copies are never values, so no function can be asked about. Levels differ, as Luau's own inlining already makes them differ. |
| Coverage and breakpoints | Off whenever either is asked for. |
| 200 locals | A copy is one local. Stop adding copies at a budget, and leave the rest as calls. |
| Recursion | A function that reaches itself is not eligible. Copies go one way, from required to requirer, so modules that require each other copy nothing. |
| Two names for one module | A summary belongs to a digest, not to a name. Two names give two identical copies. |
| A host that replaces a module | The copy would be stale. Summaries may be given only for modules the host promises are the source it summarized. |

## 4. Invalidation

An importer's bytecode depends on its own source, the compile options, and the summaries it used.
Its cache key is a hash of all three, with each summary's hash, not its module's. Editing a private
function then recompiles nothing else. A change in one module reaches another only through a changed
summary.

## 5. The corpus

0 of 4,209 Jess modules are eligible as written: none has a value export. 776 return
`table.freeze(...)` and are the natural first to migrate; 734 return a table constructor and 1,250 a
local. Migrating is turning `local function f` into `export function f` and deleting the `return`.
It changes meaning where a module returns anything but that table, or changes it after loading.

## What stage B would need

The summary type and how a host produces it from source, the rewriting in the frontend with a source
map, the option (off by default), tests for every row above, and a decision on error positions.
A buffer layout could travel in the same summary: a name, a size, and each field's kind and offset.
What it would take is an `export layout` form and a namespace for `M.Layout`.
