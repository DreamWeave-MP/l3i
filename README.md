# l3i

**The Luau runtime for DreamWeave.** A Rust binder for [Luau](https://luau.org) 0.750 that
owns its own Luau build, plans every VM before it exists, and lowers hot script calls to native
code.

l3i began as [a C++ Luau binder](https://gitlab.com/magicaldave1/openmw/-/tree/f69579c8d54fb2ae4d7a79a4d7033205effaec0e/components/luau)
its author wrote for OpenMW. This is the same design done again in Rust, then given what a
multi-crate engine needs on top. "The C++ binder" in the documentation and the source comments
means that one.

Documentation: **<https://DreamWeave-MP.github.io/l3i/>**. This file is the short version.

- [What it is](#what-it-is)
- [Quick start](#quick-start)
- [What you get](#what-you-get)
- [Features](#features)
- [The rules](#the-rules)
- [Building](#building)
- [Quality](#quality)
- [License](#license)

## What it is

| | |
|---|---|
| **No `mlua`, no binding crate** | Luau is a git submodule compiled by `build.rs`. The whole C API is declared by hand in `l3i::ffi`, and a safe, scoped layer sits over it. |
| **Arguments read from the value layout** | The typed binder reads stack slots straight from Luau's 16-byte `TValue`. A bound `(f64, f64) -> f64` call retires 315 instructions against 179 for a bare `lua_CFunction`. |
| **Tags, atoms and slots are plan data** | A `RuntimePlan` assigns userdata tags, Luau's 32 compiler type slots, atoms and direct-access slots per VM, so one Rust type can be tag 8 in one runtime and untagged in another. |
| **Typed by construction** | Every module member carries a Luau signature. The plan renders the `.d.luau`, and the `analysis` feature type checks strict scripts against it in the crate's own tests. |
| **The game transport is not optional** | Every plan carries the `dream.udp` bridge; the policy's capabilities decide what a script may do with it. Raw TCP is a separate, optional extension. |
| **Lowering hooks in Rust** | With `jit`, hosts write Luau's userdata and vector lowering hooks against an `IrBuilder` C ABI. Quaternions, colours, byte reads and vertex writes compile to IR with no C call. |

Nothing here is a catalogue: tags, atoms, type names and debug-name roots are host data.

## Quick start

```toml
[dependencies]
l3i = { version = "4", features = ["jit"] }   # everything is optional; Features below lists it
```

l3i builds only with **clang, lld and cross-language thin LTO**, and Cargo does not inherit a
dependency's config, so copy the `[env]` and `rustflags` lines from this repository's
[`.cargo/config.toml`](.cargo/config.toml) into your own. `build.rs` refuses anything else and
names the missing piece; `L3I_UNVERIFIED_TOOLCHAIN=1` turns that into a warning.
[Start here](https://DreamWeave-MP.github.io/l3i/docs/start-here/) walks through it.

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
let runtime = Runtime::from_plan(&plan)?;            // any number of these per plan
std::fs::write("dream.d.luau", plan.type_definitions())?;
```

## What you get

Each row is a page of the guide.

| Area | In one line | Read |
|---|---|---|
| **Stack and values** | Borrowed views bound to a `Frame`, owned registry pins, and a typed binder that accepts scalars, views, `&T` receivers, `Option<T>` with the C++ binder's rules, `VarArgs`, `Overload`, and returns tuples, `Owned<T>`, `Result<T>` and more. | [Stack and values](https://DreamWeave-MP.github.io/l3i/docs/stack-and-values/) |
| **Userdata** | Tagged (inline payload, one tag read to check) or untagged (exact metatable identity, borrowed engine objects), decided per runtime; `MetatableBuilder` for methods, properties, metamethods and `__iter` factories; generated dispatchers that cost one Luau call frame. | [Userdata](https://DreamWeave-MP.github.io/l3i/docs/userdata/) |
| **Modules and sandboxes** | Frozen package tables, environments sealed by the first chunk loaded, one environment per script instance cloned from a compiled template, modules whose small exports inline into their importers, `require` over a host navigator. | [Modules and sandboxes](https://DreamWeave-MP.github.io/l3i/docs/modules-and-sandboxes/) |
| **Runtime options** | Watchdog on time and heap, memory categories, call scopes with self-time accounting, collector control, a sampling profiler, frozen fast flags. | [Runtime options](https://DreamWeave-MP.github.io/l3i/docs/runtime-options/) |
| **Direct access** | Atoms let `GETTABLEKS`/`NAMECALL` reach a native callback with no metatable walk; `DirectPlan` validates Luau's inline cache in O(1) and serves a type under any tag. | [Direct access](https://DreamWeave-MP.github.io/l3i/docs/direct-access/) |
| **Extensions and plans** | A crate declares its Luau surface once (`describe`), a plan composes crates and assigns every tag, slot and atom (`finalize`), a runtime is built from it (`from_plan`); the plan renders the `.d.luau` and can type check it. | [Extensions](https://DreamWeave-MP.github.io/l3i/docs/extensions/) |
| **Primitives** | `BytesView`, `BufferView`, `Exact<T>`, `Bits64`, `PackedScalar` with a kind registry and one checked carrier, strict `Options` tables, in-place table walks, `Sequence` and `Stream` views. | [Primitives](https://DreamWeave-MP.github.io/l3i/docs/primitives/) |
| **Built-in extensions** | `@dream/udp` and `@dream/bits64` (in every plan), `@dream/quat`, `@dream/raster`, `@dream/bytes`, `@dream/data`, `@dream/compute`, `@dream/crypto`, `@dream/intern`, `@dream/intl`, `@dream/luau`, `@dream/soft-render`, `@dream/fs`, `@dream/process`, `@dream/tcp`, `@dream/dns`, `@dream/tls`, `@dream/audio`. | [Built-in extensions](https://DreamWeave-MP.github.io/l3i/docs/builtin-extensions/) |
| **The dialect** | `[for e in entities if e.active => e.id]`, `sum[...]`, `into(out)[...]`, `t[a:b]`, `local {x, y} = p`, `match`, `a?.b ?? c`, `local x, why = f() else ... end` and buffer `layout`s: source syntax one frontend lowers to the Luau you would have typed, with tooling in original coordinates. | [The l3i dialect](https://DreamWeave-MP.github.io/l3i/docs/dialect/) |
| **Native code** | Luau's CodeGen with lowering hooks written in Rust; which call sites lower and why. | [Native code](https://DreamWeave-MP.github.io/l3i/docs/native-code/) |
| **The rest of the VM** | Coroutines, the debug API, memory and GC controls, libraries, `require`, Luau's analysis frontend. | [Coroutines, debugging and the rest](https://DreamWeave-MP.github.io/l3i/docs/vm/) |
| **Rust API** | Every public module. | [Rust API](https://DreamWeave-MP.github.io/l3i/docs/api/) |

### Built-in extensions

| Extension | Module | What it is |
|---|---|---|
| `dream.udp` | `@dream/udp` | The dream-net bridge, in every plan: schemas, capability-gated Luau clients and servers, opaque server keys with Luau token minting, `pollInto` with one payload copy and no allocation. |
| `dream.quat` | `@dream/quat` | Unit rotations packed into 64 bits (smallest-three, 18 bits per component) and animation keys; `quat.math()` lowers `rotate` to about 21 ns native. |
| `dream.raster` | `@dream/raster` | RGBA8 colours, clip rectangles and RGBA16 colours as packed values; `raster.math()` lowers colour arithmetic. |
| `dream.bits64` | `@dream/bits64` | In every plan: opaque 64-bit values (digests, client and protocol ids) to and from exact numbers, halves, hex and buffer bytes. |
| `dream.bytes` (`bytes`) | `@dream/bytes` | For parsing foreign file formats in script: searching, C strings, varints, big-endian and half-float reads lowered natively, plus codecs, digests and text codepages behind `bytes-codecs`, `bytes-digests`, `bytes-text`. |
| `dream.compute` (`compute`) | `@dream/compute` | Expressions over f32 matrices compiled once and run on native kernels, with the same bits on every CPU: gradients, losses and optimizers, int8 and int4 matrices, random fills, spectra and checkpoints. No runtime code generation. |
| `dream.crypto` (`crypto`) | `@dream/crypto` | Authenticated encryption, signatures and key agreement (both with post-quantum algorithms), key derivation and Argon2id passwords, with keys as handles: `seal` makes its own nonce, and a failed `open` or `verify` never says why ([dream.crypto](https://DreamWeave-MP.github.io/l3i/docs/builtin-extensions/#dream-crypto)). |
| `dream.data` (`data`) | `@dream/data` | The generic bulk-data plane: typed spans of buffers reduced, compared into selections, gathered, scattered, filled, combined, stably argsorted and partitioned natively with no per-element callbacks; reductions also lower to native loops under `jit`, and the dialect's recognized pipelines over buffer slices use it automatically ([dream.data](https://DreamWeave-MP.github.io/l3i/docs/builtin-extensions/#dream-data)). |
| `dream.intern` (`intern`) | `@dream/intern` | Textual identity as dense numbers: pools that intern strings or buffer spans exactly, ASCII case-insensitively, or by their normal form under byte rules (case, replaced bytes, collapsed runs, trimmed ends), folding inside the hash, with no Luau string made for a duplicate. |
| `dream.intl` (`intl`) | `@dream/intl` | BCP 47 locale identity, CLDR cardinal and ordinal plural categories that see visible fraction digits, and locale-aware decimal formatting (digits, separators, grouping, half-even fraction digits), from ICU4X and its compiled CLDR data; no catalog, no current locale. |
| `dream.luau` (`syntax`) | `@dream/luau` | Luau's own parser for scripts: the syntax tree with exact spans, comments, errors and the token stream, built as tables in native code, typed for strict walkers. |
| `dream.soft_render` (`soft-render`) | `@dream/soft-render` | dream-soft-render as a CPU rendering device, byte-identical from Luau and from Rust. |
| `dream.fs` (`fs`) | `@dream/fs` | The host filesystem over byte paths: reads, memory-mapped readers, writers, metadata, a columnar walk, links, identity and the operating system's file locks; what the OS refuses is an answer, not an error. Behind `filesystem.read` and `filesystem.write`. |
| `dream.process` (`process`) | `@dream/process` | Child processes with their exit code and output, behind `process.spawn`; the environment and the user's known folders behind `process.environment`; the platform; unbuffered writes to stdout and stderr. |
| `dream.tcp` (`tcp`) | `@dream/tcp` | Raw TCP byte streams over numeric addresses: `readInto` into caller buffers with end of stream kept apart from would-block, partial writes with no hidden queue, half-close, and a bounded, level-triggered poller that never calls Luau. Behind `network.tcp.connect`, `network.tcp.listen` and `network.tcp.public`. |
| `dream.dns` (`dns`) | `@dream/dns` | Host name resolution through the OS resolver on a bounded worker pool: one-shot requests that never block the script, IDNA names, both address families in the OS's order, deadlines and cancellation, watchable by the TCP poller. Behind `network.dns.resolve`. |
| `dream.tls` (`tls`) | `@dream/tls` | Verified TLS 1.3 and 1.2 client and server sessions over TCP streams with rustls, agreeing on keys with a post-quantum hybrid where the peer can: the platform trust store or explicit roots, name verification independent of the address, ALPN and SNI, bounded buffers, close_notify kept apart from truncation, nonblocking and watchable; no way to skip verification. |
| `dream.audio` (`audio`) | `@dream/audio` | MP3, Ogg Vorbis and Ogg Opus decoders that fill caller buffers with interleaved f32 frames: exact lengths, gapless trimming of encoder delay and padding, exact seeks (Opus after a 400 ms pre-roll), and damaged files reported, never fatal. |

## Features

| Feature | Adds | Extra dependencies |
|---|---|---|
| `jit` | Luau's CodeGen, lowering hooks in Rust, IR and assembly dumps | none |
| `analysis` | Luau's type checker, linter, autocomplete and parser; `RuntimePlan::check_definitions` | none |
| `bytes` | The `@dream/bytes` extension | `memchr` |
| `bytes-codecs` | DEFLATE, LZ4, zstd and LZMA/XZ | `miniz_oxide`, `lz4_flex`, `ruzstd`, `lzma-rs` |
| `bytes-digests` | CRC-32 to BLAKE3, one-shot and incremental | `crc32fast`, `xxhash-rust`, RustCrypto, `blake3` |
| `bytes-crypto` | Secure random bytes, HMAC with constant-time verification, RSA and ECDSA signing (RS256, ES256) | `aws-lc-rs`, `getrandom`, `zeroize` |
| `bytes-text` | Every WHATWG text encoding | `encoding_rs` |
| `bytes-regex` | Regular expressions over bytes, many ranges in one call | `regex` |
| `compute` | The `@dream/compute` extension | `sha2` |
| `crypto` | The `@dream/crypto` extension (turns on `bytes-crypto`) | `aws-lc-rs`, `zeroize`, `argon2` |
| `data` | The `@dream/data` extension | none |
| `intern` | The `@dream/intern` extension | none |
| `intl` | The `@dream/intl` extension | ICU4X (`icu_locale_core`, `icu_plurals`, `icu_decimal`, Unicode-3.0), `fixed_decimal`, `writeable` |
| `syntax` | The `@dream/luau` extension | none |
| `fs` | The `@dream/fs` extension | `memmap2`, `walkdir`, `same-file` |
| `fs-authenticated` | Ranged reads of `@dream/fs` verified against a trusted commitment | `sha2` |
| `fs-watch` | `fs.watch`: what changes in a folder or file | `notify` (CC0-1.0) |
| `process` | The `@dream/process` extension | none |
| `tcp` | The `@dream/tcp` extension | `mio`, `socket2` |
| `dns` | The `@dream/dns` extension | `idna` (ICU4X's normalizer, Unicode-3.0), `libc` on Unix |
| `tls` | The `@dream/tls` extension (turns on `tcp`) | `rustls` with `aws-lc-rs`, `rustls-platform-verifier`, `zeroize`, `idna` |
| `audio` | The `@dream/audio` extension | `nanomp3` (with `wide`), `lewton`; libopus from the `opus` submodule, built by cc with clang |
| `soft-render` | The `dream.soft_render` extension | `dream-soft-render` |

The default feature set is empty. The game transport is not a feature: `dream-net` is a
dependency, and it compiles Más Bandwidth's C netcode and reliable with clang.
Everything optional is Rust, except the C and assembly compiled with clang for BLAKE3's
kernels (`bytes-digests`), AWS-LC (`tls`, `bytes-crypto`, `crypto`) and libopus (`audio`).

## The rules

The short form of the [safety model](https://DreamWeave-MP.github.io/l3i/docs/safety/), which
also records the Luau facts the ecosystem builds on and the deliberate divergences from the C++
binder.

- Luau is built with C++ exceptions. A Lua error inside a bound function unwinds through Rust
  frames to Luau's `pcall`; nothing puts `catch_unwind` on that path. A panic inside a native
  call aborts. Host-level raising calls run under `lua_pcall`.
- `Stack` is exclusive and never pops; temporaries live in a `Frame`; one open child frame per
  scope; views cannot escape the frame that owns their slot.
- Receivers are `&T`, never `&mut T`, because one userdata can appear in several argument
  slots of one call. Mutation goes through interior mutability.
- Bound callables are `Fn`, not `FnMut`: a binding can re-enter itself through Lua.
- Every `unsafe` block states the invariant it relies on. GC destructors never call the Lua API.
- Tags are `1..254`; tag 0 is Luau's untagged default. Fast flags are one named policy,
  l3i's own, frozen before the first VM or compile; a flag the linked Luau lacks is an error,
  never a silent no-op.
- Luau has no integer type. Counts, sizes and small ids are numbers, exact or an error past
  2^53; opaque 64-bit values are `Bits64`; packed scalars ride in tagged light userdata on x86-64
  and AArch64 and interned userdata elsewhere, with bits that are never a pointer.

## Building

| | |
|---|---|
| Luau | git submodule `luau/`, release 0.750; `git clone --recurse-submodules` |
| C++ side | compiled by `build.rs` with `cc`: `LUAI_MAXCSTACK=8000`, three-component vectors, `LUA_UTAG_LIMIT=254`, `-fno-math-errno`, no `-march` |
| Toolchain | clang++, lld, cross-language thin LTO, clang and rustc on the same LLVM major; enforced by `build.rs` |
| Apple targets | clang and lld without `-Clinker-plugin-lto` (ld64.lld rejects it); macOS forfeits the cross-language inlining |
| MSVC targets | `clang-cl` compiles, rustc links with `lld-link` |
| Rust | 1.95 or newer, edition 2024 |
| Network at build time | none |

The value layout the binder reads is pinned by `static_assert`s in `csrc/extra.cpp` and proven
against the API once per runtime, so a Luau bump that moves a byte fails at once. Every Luau
API function in `lua.h`, `lualib.h`, `luacode.h`, `luacodegen.h`, `luajitinliner.h` and
`Require.h` is declared in `l3i::ffi`, except the varargs `lua_pushvfstring`.
[Building](https://DreamWeave-MP.github.io/l3i/docs/building/) has the whole procedure and
[the toolchain campaign](https://DreamWeave-MP.github.io/l3i/docs/performance/#the-toolchain-campaign)
the measurements behind the rule.

## Quality

`cargo test`, `cargo test --all-features`, `cargo clippy --all-targets --all-features -- -W
clippy::pedantic -D warnings` and `cargo fmt --check` are clean on every commit. The integration
tests link as one binary (`cargo test <file>::` runs one file), since each binary pays a full
link-time codegen under cross-language LTO.
[Compatibility and performance](https://DreamWeave-MP.github.io/l3i/docs/performance/) holds the
Criterion numbers for the hot paths; a release tag regenerates them and attaches the table to
the GitHub release.

Wall time is noise past a few nanoseconds, so the binder's own cost is tracked in retired
instructions per call from the CPU's counters (`cargo bench -- instructions`), the loop
subtracted, on Luau 0.750:

| Per call | Instructions | Cycles |
|---|---:|---:|
| hand-written `lua_CFunction (f64, f64)` | 179 | 51 |
| bound `(f64, f64) -> f64` | 315 | 74 |
| typed direct namecall, the VM's leanest method path | 303 | 75 |
| planned method `() -> f64` | 368 | 88 |
| planned direct field | 68 | 9 |

Every scenario reports fewer than 0.005 cache, TLB and branch misses per call. A bare VM's heap
is 64 KiB after a full collection; the binder's own state is a 600-byte shared block plus 32
bytes per plan slot. [Compatibility and performance](https://DreamWeave-MP.github.io/l3i/docs/performance/)
has every table.

## License

MIT OR Apache-2.0. Luau is Roblox's, under the MIT license; its notice ships in the package as
`luau/LICENSE.txt` and `luau/lua_LICENSE.txt`.

dream-net, linked by every build, is `(MIT OR Apache-2.0) AND BSD-3-Clause AND ISC`: the C it
vendors is netcode and reliable (BSD 3-Clause, Más Bandwidth LLC) and netcode's libsodium subset
(ISC). Its `NOTICE.md` carries every notice, and a binary that ships l3i reproduces them.

The `audio` feature compiles libopus, under the BSD 3-Clause license (copyright Xiph.Org and its
contributors); its notice ships as `opus/COPYING`, and a binary that enables the feature
reproduces it.
