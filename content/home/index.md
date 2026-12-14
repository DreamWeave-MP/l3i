+++
title = "l3i"
description = "The Luau runtime for DreamWeave: a Rust binder that owns its Luau 0.750 build, plans every VM before it exists, and lowers hot script calls to native code."

[taxonomies]
tags = ["Rust", "Luau", "Bindings", "Game development", "Native code"]

[extra]
sections = ["overview", "install", "compatibility", "releases", "credits"]
# The hero spells the name with the 3 in the accent, as the handle it comes from is spelled.
title_html = 'l<span class="l3i-three">3</span>i'
+++

A game engine that scripts in Luau needs three things from its binder. Scripts must reach engine
objects at the cost of a table lookup, not a registry walk. The engine must be able to run
thousands of script instances in sandboxes it can measure, limit and profile. And the surface a
script sees has to be declared once, typed, and impossible to drift from what the runtime does.

l3i is that binder. It started life as
[a C++ Luau binder for OpenMW](https://gitlab.com/magicaldave1/openmw/-/tree/f69579c8d54fb2ae4d7a79a4d7033205effaec0e/components/luau),
and this is the same design done again in Rust, with the parts a multi-crate engine needs on
top: a planner that composes a VM from extensions before the VM exists, a packed scalar
vocabulary for values that should never allocate, the network bridge in every runtime, Luau's
native code generator with lowering hooks written in Rust, a library of modules a script can
do real work with, and a dialect of Luau that compiles to the code you would have written by hand.

{{ pipeline(data_path="data/pipeline/plan.json") }}

{% features() %}
- **Its own Luau.** Luau 0.750 is a git submodule compiled by `build.rs` with clang, lld and
  cross-language thin LTO, so the Rust thunks and the Luau API inline into each other. No `mlua`,
  no separate binding crate, nothing fetched at build time.
- **Arguments read from the value layout.** The typed binder reads stack slots straight from
  Luau's 16-byte `TValue`, and each runtime proves the mirror against the API once at creation. A
  bound `(f64, f64) -> f64` call retires 315 instructions against 179 for a bare `lua_CFunction`.
- **Tags, atoms and slots are plan data.** A `RuntimePlan` assigns userdata tags, Luau's 32
  compiler type slots, atoms and direct-access slots per VM, so the same Rust type can be tag 8
  in one runtime and untagged in another, and one handler serves both.
- **Typed by construction.** Every module member carries a Luau signature or is marked untyped.
  The plan renders the `.d.luau`, and the `analysis` feature type checks strict scripts against
  it in the crate's tests, so the declared API and the runtime cannot disagree.
- **Values that never allocate.** Rotations, animation keys, colours and clip rectangles travel
  as 64 bits each in a tagged light userdata, each kind its own type, with a kind nibble checked
  on every read. A packed `rotate` runs in about 21 ns lowered to native code.
- **The network is not optional.** Every plan carries the `dream.udp` bridge; the policy's
  capabilities decide what a script may do with it. Nothing calls into Luau from inside the
  transport.
- **Array math that gives the same bits everywhere.** With `compute`, a script writes an
  expression over matrices and compiles it once into a program that runs on native kernels.
  Gradients, losses and AdamW are expressions too, so a script can train a small model as well as
  run one. Every result is [specified to the bit](@/docs/compute-numerics.md).
- **Cryptography with keys as handles.** With `crypto`, scripts encrypt, sign, hash
  passwords and agree on keys, and a key's bytes leave only through one plainly named call. Key agreement pairs
  a post-quantum algorithm with a classical one, and `tls` prefers the same kind of pairing.
- **Environments nobody can tamper with.** The first chunk loaded into an environment seals it. No
  script can assign a global, patch a library or swap an environment out from under another one, and
  reads and calls cost what they did before.
- **Sandboxes the engine can account for.** Per-script instances cloned from compiled templates, a
  watchdog on time and heap, memory categories, call scopes with self-time accounting, and a
  sampling profiler.
- **A dialect with no runtime.** Comprehensions, slices, record patterns, `match`, `?.`, `??` and
  named buffer layouts are source syntax. They lower to the Luau you would have typed, and there
  is no library to load.
- **Modules that inline into each other.** Luau can't inline a call into another module. Give l3i the
  module's summary and it copies the small exported functions into the importer, where Luau can. A
  native loop over a cursor reader went from 32 to 3.4 ns a call.
- **Lowering hooks in Rust.** With `jit`, hosts write Luau's userdata and vector lowering hooks
  against an `IrBuilder` C ABI. A hook can create userdata, so a 4x4 matrix product takes 323
  instructions instead of 1,324, and native code reads a field declared as a `TypedField` in 5.
{% end %}

## What a host writes

```rust
use l3i::Runtime;
use l3i::userdata::{Owned, Userdata, tagged};

struct Vec3 { x: f32, y: f32, z: f32 }

unsafe impl Userdata for Vec3 {
    const NAME: &'static str = "dreamweave.Vec3";
}

fn main() -> l3i::Result<()> {
    let runtime = Runtime::new()?;
    // The host picks the tag, per runtime, at registration.
    tagged::register::<Vec3>(&runtime, 10, |ty| {
        ty.property("x", |v: &Vec3| v.x)?;
        ty.method("length", |v: &Vec3| (v.x * v.x + v.y * v.y + v.z * v.z).sqrt())
    })?;
    let make = runtime.bind_function("dreamweave.vec3", |x: f32, y: f32, z: f32| Owned(Vec3 { x, y, z }))?;
    runtime.set_global("vec3", &make)?;
    runtime.exec("local v = vec3(3, 4, 0) assert(v.x == 3 and v:length() == 5)")?;
    Ok(())
}
```

That is the hand-assembled runtime. An engine composes one from extensions instead:

```rust
use l3i::Runtime;
use l3i::extension::{RuntimePlan, RuntimePolicy};
use l3i::quat::QuatExtension;
use l3i::raster::RasterExtension;

let plan = RuntimePlan::builder()
    .policy(RuntimePolicy::new().compat_global("@dream/quat", "quat"))
    .extension(QuatExtension)
    .extension(RasterExtension)
    .finalize()?;
// One immutable plan, any number of runtimes, each with its own tags and atoms.
let runtime = Runtime::from_plan(&plan)?;
std::fs::write("dream.d.luau", plan.type_definitions())?;
```

## What a script sees

```luau
--!strict
--!native
local quat = require("@dream/quat")
local raster = require("@dream/raster")

-- A rotation is one value: 18 bits per component, smallest three, exact identity.
local spin = quat.axisAngle(vector.create(0, 0, 1), math.pi / 2)
local key = quat.key(spin, 5)          -- an AnimationKey: the rotation plus four flag bits
assert(quat.keyFlags(key) == 5)

-- Annotate the receiver and its methods lower to native code: no C call, no allocation.
local Q: dream_quat_Math = quat.math()
local forward = Q:rotate(spin, vector.create(1, 0, 0))

local C: dream_raster_Math = raster.math()
local tint = C:lerp(raster.rgb8(255, 240, 255), raster.rgba8(198, 160, 246, 255), 0.5)
```

Every name above is declared in the plan's definitions, so a strict script that misspells one, or
passes a key where a rotation is expected, fails in the checker before it runs. At runtime the same
mistake is a type error naming the kind: `expected a packed Quaternion, got kind 2`.

Scripts can be written in the l3i dialect. The compiler, the type checker and the debugger all report
positions in the source as written:

```luau
layout Body = { x: f32, y: f32, vx: f32, vy: f32 }

local function step(motion: buffer, count: number, dt: number)
  for slot = 0, count - 1 do
    local {x, y, vx, vy} = motion[Body @ slot * Body.size]
    motion[Body @ slot * Body.size] = { x = x + vx * dt, y = y + vy * dt }
  end
end

local function radius(shape: Shape): number
  match shape.kind
  when 'circle' then
    return shape.r
  when 'square', 'rect' then
    return shape.side / 2
  end
end

local alive = [for e in entities if e.health > 0 => e.id]
local byId = keyed[for e in entities => e.id, e]
local depth = options?.inner?.depth ?? 0
```

[The dialect](@/docs/dialect.md) has every form, what it lowers to and what it costs.

## What comes with it

`@dream/udp` and `@dream/bits64` are in every runtime. The rest are there when the plan asks for them.

| Module | What a script does with it |
|---|---|
| [`@dream/quat`](@/docs/builtin-extensions.md#dream-quat), [`@dream/raster`](@/docs/builtin-extensions.md#dream-raster) | Rotations and colours as single values, with the math lowered to native code |
| [`@dream/data`](@/docs/builtin-extensions.md#dream-data) | Sums, filters, sorts and scatters over columns in a buffer, with no callback for each element |
| [`@dream/compute`](@/docs/builtin-extensions.md#dream-compute) | Matrix expressions, gradients, optimizers, int8 and int4 weights, spectra, checkpoints |
| [`@dream/crypto`](@/docs/builtin-extensions.md#dream-crypto) | Encryption, signatures, key agreement, passwords |
| [`@dream/bytes`](@/docs/builtin-extensions.md#dream-bytes) | Other people's file formats: searching, odd widths, codecs, digests, text encodings, regular expressions |
| [`@dream/fs`](@/docs/builtin-extensions.md#dream-fs), [`@dream/process`](@/docs/builtin-extensions.md#dream-process) | Files, folders and locks; child processes and the standard streams |
| [`@dream/tcp`](@/docs/builtin-extensions.md#dream-tcp), [`@dream/dns`](@/docs/builtin-extensions.md#dream-dns), [`@dream/tls`](@/docs/builtin-extensions.md#dream-tls) | Sockets that never block a frame, names, and TLS with post-quantum key exchange |
| [`@dream/intern`](@/docs/builtin-extensions.md#dream-intern), [`@dream/intl`](@/docs/builtin-extensions.md#dream-intl) | Strings as dense numbers; locales, plurals and number formatting |
| [`@dream/audio`](@/docs/builtin-extensions.md#dream-audio), [`@dream/soft-render`](@/docs/builtin-extensions.md#dream-soft-render) | MP3, Vorbis and Opus decoding; a CPU renderer |
| [`@dream/luau`](@/docs/builtin-extensions.md#dream-luau) | Luau's own parser, for scripts that read scripts |

Reaching a disk, a process or a socket takes a capability, and the host grants it or doesn't.

## What it costs

Retired instructions per call, read from an x86-64 CPU's counters on Luau 0.750, with the
loop subtracted. The rest of a call is Luau's own machinery.

| Per call | Instructions | Cycles |
|---|---:|---:|
| hand-written `lua_CFunction (f64, f64)` | 179 | 51 |
| bound `(f64, f64) -> f64` | 315 | 74 |
| typed direct namecall, the VM's leanest method path | 303 | 75 |
| planned method `() -> f64` | 368 | 88 |
| planned direct field | 68 | 9 |
| typed field, read by native code | 5 | under 1 |

Every scenario reports fewer than 0.005 cache misses, TLB misses and branch misses per call: the
whole path stays in L1 and predicts. [Compatibility and performance](@/docs/performance.md) has the
Criterion tables, the memory per runtime, and the toolchain measurements behind the build rule.

## Documentation

- **[Start here](@/docs/start-here.md)**: the toolchain, the first runtime, a bound function and a
  userdata type.
- **[Guide](@/docs/_index.md)**: the stack model, userdata, sandboxes, runtime options, direct
  access, extensions and plans, packed primitives, the built-in extensions, the dialect, and
  native code.
- **[Built-in extensions](@/docs/builtin-extensions.md)**: every module a script can require, with
  its whole surface.
- **[Rust API](@/docs/api/_index.md)**: every public module.
- **[Safety model](@/docs/safety.md)**: what unwinds, what aborts, what panics, and the deliberate
  divergences from the C++ binder.
