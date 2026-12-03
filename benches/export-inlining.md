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
- A function's free names are its parameters, its locals, Luau's own libraries, and other eligible
  exports declared before it. It has no varargs and no function inside it.
- It never calls a value that it was passed, nor hands one to a library function that may call it
  (`table.sort(t, f)`, `string.gsub(s, p, f)`): that call could ask about the copy (section 3).
- It is small enough. The spike's limit is 80 syntax nodes, which says nothing about whether Luau
  inlines it: Luau's own limit is a cost of 25, or up to three times that for what constant arguments save. A
  copy over that is a plain call, which costs size and gains little. Stage B should estimate that
  cost, with what the copies it calls cost, as Luau does not add up nested inlining. It should copy
  functions only at `-O2`, and only a few: Luau stops inlining past 128 registers, and a copy that
  needs more than 32 is not inlined.
- A native module's functions are not copied into an importer that is not native: a loop would lose
  its native code. Stage B should measure this mix.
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
- `M` may be passed anywhere: the table is frozen.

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
| Error lines and tracebacks | A copy's bytes map to the importer's `require` line today. Luau keeps one chunk name per function, so an inlined error can name only the importer. This is accepted, so functions that can raise stay eligible. |
| `debug.info` | A function that a copy calls can ask about the copy: `debug.info(2, "f")` is then not `M.f`, and `"s"` names the importer. Functions that call what they were passed, or have a library call it, are therefore not eligible, nor are those that can reach such a call through a metamethod of an argument, unless stage B accepts the difference. An `xpcall` handler around a copy that raises sees it too, which is accepted with error lines. Levels differ, as Luau's own inlining already makes them differ. |
| Coverage and breakpoints | Off whenever either is asked for. A breakpoint is set on a loaded function, which is after it compiled, so the host has to say so beforehand. |
| 200 locals | A copy is one local. Stop adding copies at a budget, and leave the rest as calls. |
| Recursion | A function that reaches itself is not eligible. Copies go one way, from required to requirer, so modules that require each other copy nothing. |
| Two names for one module | A summary belongs to a digest, not to a name. They share one copy. |
| A host that replaces a module | The copy would be stale. Summaries may be given only for modules the host promises are the source it summarized. |

## 4. Invalidation

An importer's bytecode depends on its own source, the compile options, and the summaries it was
given, in the order it requires them: which of them it used is known only afterwards. Its cache key
is a hash of all three, with each summary's hash, not its module's. Editing a private
function then recompiles nothing else. A change in one module reaches another only through a changed
summary.

## 5. The corpus

0 of 4,209 Jess modules are eligible as written: none has a value export. 776 return
`table.freeze(...)` and are the natural first to migrate; 734 return a table constructor and 1,250 a
local. Migrating is turning `local function f` into `export function f` and deleting the `return`.
It changes meaning where a module returns anything but that table, or changes it after loading.

## What stage B would need

The summary type and how a host produces it from source, the rewriting in the frontend with a source
map, the option (off by default), and tests for every row above.
A buffer layout could travel in the same summary: a name, a size, and each field's kind and offset.
What it would take is an `export layout` form and a namespace for `M.Layout`.
