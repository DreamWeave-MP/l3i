+++
title = "Extensions and primitives"
description = "Extension, ExtensionDescriptor and the declaration builders; RuntimePlan, RuntimePolicy and InstallContext; packed scalars and buffer layouts; sequences and streams; and the Rust side of every built-in extension but compute."
weight = 250

[extra]
kind = "api"
+++

Modules `l3i::extension`, `l3i::packed`, `l3i::sequence`, `l3i::quat`, `l3i::raster`,
`l3i::udp` and `l3i::bits64`, and the modules of the built-in extensions that have a feature:
`l3i::soft_render`, `l3i::bytes`, `l3i::data`, `l3i::intern`, `l3i::intl`, `l3i::luau`, `l3i::tcp`, `l3i::dns`,
`l3i::tls`, `l3i::crypto`, `l3i::fs`, `l3i::process` and `l3i::audio`. `l3i::compute` has
[a page of its own](@/docs/api/compute.md). [Extensions](@/docs/extensions.md), [Primitives](@/docs/primitives.md) and
[Built-in extensions](@/docs/builtin-extensions.md) are the guides.

## The planner

Module `l3i::extension`: describe once, resolve per runtime, instantiate after planning. An
`Extension` declares what it provides in `describe`, callables included, without touching a VM.
`RuntimePlanBuilder::finalize` orders extensions by their dependency graph (deterministically),
merges owners with augmenters into one type per key, assigns tags (pinned, then `Required`,
then `Preferred` while tags last), allocates the compiler's 32 userdata type slots the same way,
assigns atoms densely, lays out direct slots, resolves memory categories, checks services and
capabilities, and validates every name the definitions or the VM would choke on.
`Runtime::from_plan` then builds a VM, registers the merged types, wires the planned direct
members to one set of generic callbacks, opens the declared modules, runs every `install` in
order, freezes modules, registers them for `require`, derives compiler metadata for compat
globals, and publishes. A plan is immutable and instantiates any number of runtimes; each gets
its own tags, atoms and direct plan.

{{ api_signature(value="trait Extension: 'static") }}

| Method | Meaning |
|---|---|
| `fn id(&self) -> &'static str` | The stable public identity, such as `dream.archive`: dot-separated segments of letters, digits, `_` and `-`, not starting with a digit. Other extensions name it in `requires`; profiler and debug identities derive from it |
| `fn describe(&self, descriptor: &mut ExtensionDescriptor) -> Result<()>` | Declares everything the planner must know. Must not touch a VM or create Lua values; the callables run later, in every runtime the plan instantiates |
| `fn install(&self, context: &mut InstallContext<'_>) -> Result<()>` | Default: nothing. Runs once per runtime after the declared types and modules exist, for what needs the live VM or the resolved policy: services, capability-gated module functions, module values built from Lua objects, runtime-owned state |

```rust
use std::cell::Cell;
use l3i::extension::{Extension, ExtensionDescriptor, InstallContext, RuntimePlan, RuntimePolicy};
use l3i::source::CompileConstant;
use l3i::userdata::{Owned, Userdata};
use l3i::{Result, Runtime};

struct Counter { value: Cell<i64> }

unsafe impl Userdata for Counter {
    const NAME: &'static str = "dream.tests.Counter";
}

struct Core;

impl Extension for Core {
    fn id(&self) -> &'static str { "dream.core" }

    fn describe(&self, d: &mut ExtensionDescriptor) -> Result<()> {
        let mut counter = d.userdata::<Counter>("dream.tests.Counter");
        counter.doc("A counter.");
        counter.method("get", |c: &Counter| c.value.get()).signature("(self): number");
        counter.method("add", |c: &Counter, n: i64| c.value.set(c.value.get() + n)).untyped();
        counter
            .property("twice", |c: &Counter| c.value.get() * 2, |c: &Counter, v: i64| c.value.set(v / 2))
            .signature("number");
        counter.metamethod("__tostring", |c: &Counter| format!("Counter({})", c.value.get()));
        d.module("@dream/core")
            .doc("Counters.")
            .function("new", |n: i64| Owned(Counter { value: Cell::new(n) }))
            .signature("(n: number) -> dream_tests_Counter")
            .constant("ANSWER", CompileConstant::Number(42.0));
        d.memory_category("dream.core");
        Ok(())
    }

    fn install(&self, cx: &mut InstallContext<'_>) -> Result<()> {
        let _category = cx.memory_category("dream.core")?;
        Ok(())
    }
}

fn main() -> Result<()> {
    let plan = RuntimePlan::builder().policy(RuntimePolicy::new()).extension(Core).finalize()?;
    let runtime = Runtime::from_plan(&plan)?;
    runtime.exec("local core = require('@dream/core') local c = core.new(5) c:add(2) assert(c:get() == 7) assert(c.twice == 14)")?;
    Ok(())
}
```

### ExtensionDescriptor

{{ api_signature(value="struct ExtensionDescriptor") }}

Everything one extension declares in `describe`. `Debug`.

| Method | Meaning |
|---|---|
| `fn id(&self) -> &'static str` | |
| `fn requires(&mut self, id: &str) -> &mut Self` | Another extension that must be planned and installed before this one |
| `fn optional(&mut self, id: &str) -> &mut Self` | Another extension this one integrates with when present; it installs first if it is |
| `fn module(&mut self, path: &str) -> &mut ModuleDecl` | The native module at `path` (frozen by default), created on first mention |
| `fn userdata<T: Userdata>(&mut self, key: &str) -> UserdataBuilder<'_, T>` | Ownership of the userdata type `T` under the stable `key` (ASCII letters, digits, `.`, `_`, `-`) |
| `fn augment_userdata<T: Userdata>(&mut self, key: &str) -> UserdataBuilder<'_, T>` | Members for a type another extension owns, which this one must `require` |
| `fn sequence<S: SequenceSource>(&mut self, key: &str) -> UserdataBuilder<'_, Sequence<S>>` | A `Sequence` over `S`: a userdata type with `toTable`, `#`, `[i]` and `for`, fully bound |
| `fn stream<S: StreamSource>(&mut self, key: &str) -> UserdataBuilder<'_, Stream<S>>` | A `Stream` over `S` (`for` only) |
| `fn service<S: 'static>(&mut self) -> &mut Self` | A host service of type `S` this extension reads at install time |
| `fn capability(&mut self, name: &str) -> &mut Self` | A capability the policy must grant, such as `filesystem.read` |
| `fn optional_capability(&mut self, name: &str) -> &mut Self` | A capability checked at install time but not needed to install |
| `fn memory_category(&mut self, name: &str) -> &mut Self` | A symbolic memory category the planner maps to a Luau category number |
| `fn packed<T: PackedScalar>(&mut self) -> &mut Self` | A packed kind this extension's members use, so every runtime registers `T` as its owner |
| `fn type_alias(&mut self, name: &str, definition: impl Into<String>) -> &mut Self` | A named Luau type the signatures refer to, for values that are plain tables (a parse tree, an options record); rendered `export type <name> = <definition>` ahead of every module, so aliases may refer to one another in any order. The plan refuses a name that is not an identifier, is declared twice, or is a userdata class name |
| `fn widen_type_alias(&mut self, name: &str, member: impl Into<String>) -> &mut Self` | Widens a union another extension declares: rendered `<definition> \| <member>` when the declaring extension is in the plan, and ignored when it is not. How an integration adds its handle type to a parameter of an extension that cannot know it, such as `dream_tcp_Watchable` |
| `fn native_hooks(&mut self, hooks: impl NativeCodeHooks) -> &mut Self` | Feature `jit`: lowering hooks for this extension's types |
| `fn dependencies(&self)`, `optional_dependencies`, `modules`, `owned_userdata`, `augmentations`, `services`, `capabilities`, `optional_capabilities`, `memory_categories`, `packed_kinds`, `type_aliases`, `type_alias_widenings`, `native_hook_sets` | Read back what was declared |

### UserdataBuilder and MemberDecl

{{ api_signature(value="struct UserdataBuilder<'a, T: Userdata>") }}

The typed view of a `UserdataDecl` under construction: declares a member and binds its callable
in one call. Callables are `Clone` because a plan instantiates any number of runtimes and binds
each member once per VM; whatever a callable captures is shared by every one of those runtimes.
Mutable per-runtime state belongs in `InstallContext::insert_state`.

| Method | Meaning |
|---|---|
| `fn tag(&mut self, policy: TagPolicy) -> &mut Self` | Owner only; augmentations inherit |
| `fn compiler_type(&mut self, policy: CompilerTypePolicy) -> &mut Self` | Owner only. A type with native lowering declares `Required` |
| `fn doc(&mut self, doc: impl Into<String>) -> &mut Self` | |
| `fn decl(&mut self) -> &mut UserdataDecl` | The declaration being built |
| `fn method<F: Binding<M> + Clone + 'static, M: 'static>(&mut self, name: &str, callable: F) -> &mut MemberDecl` | `obj:name(...)` |
| `fn getter<G: Binding<MG> + Clone + 'static, MG: 'static>(&mut self, name: &str, getter: G) -> &mut MemberDecl` | `obj.name`, read-only |
| `fn property<G, MG, S, MS>(&mut self, name: &str, getter: G, setter: S) -> &mut MemberDecl` | A getter/setter pair; the returned declaration is the getter's, and a signature on it is the property's type |
| `fn field<H: DirectField<T>>(&mut self, name: &str) -> &mut MemberDecl` | A direct primitive field served by `H`, installed as the canonical property too. Makes the tag policy effectively `Required` |
| `fn metamethod<F: Binding<M> + Clone + 'static, M: 'static>(&mut self, name: &str, callable: F) -> &mut Self` | `__tostring`, `__eq`, `__len` and the rest: not a dispatch member |
| `fn item_type(&mut self, ty: &str) -> &mut Self` | On `UserdataBuilder<Sequence<S>>` and `UserdataBuilder<Stream<S>>` only: the Luau type of one element, so the definitions declare `#`, `[i]`, `for` and `toTable` with it instead of `any` |

{{ api_signature(value="struct MemberDecl { pub name: String, pub kind: MemberKind, pub signature: Option<String>, pub untyped: bool, pub doc: Option<String>, pub contributor: &'static str }") }}

One declared member. `fn signature(&mut self, signature: impl Into<String>) -> &mut Self` sets
the Luau signature or type for definition output (`(self, x: number): Color` for a method, a
type for a getter, setter or field); `fn untyped(&mut self) -> &mut Self` leaves it without a
type on purpose (the definitions say `...any`); `fn doc(&mut self, doc: impl Into<String>) ->
&mut Self`. A member with neither a signature nor `untyped` fails the plan: types are never
accidental. `Clone`, `Debug`.

{{ api_signature(value="enum MemberKind { Method, Getter, Setter, Field }") }}

`Method` is reachable by `__namecall` and, on a tagged type, the direct namecall path; `Getter`
and `Setter` through bound accessors; `Field` through a direct primitive getter, which needs a
tag. `Clone`, `Copy`, `Debug`, `Eq`, `Hash`.

{{ api_signature(value="enum TagPolicy { Required, Preferred, Never }") }}

How much a type wants a Luau tag: planning fails without one; take one when free and fall back
to the canonical untagged metatable otherwise; never tag. Default `Preferred`. `Clone`, `Copy`,
`Debug`, `Eq`.

{{ api_signature(value="enum CompilerTypePolicy { Required, Preferred, Never }") }}

{{ api_signature(value="const COMPILER_TYPE_CAPACITY: usize = 32") }}

Whether a type takes one of the compiler's userdata type slots. Luau's compiler and code
generator tell at most 32 userdata types apart per VM; a type whose methods lower natively needs
one (and a tag), and a plan that cannot give a `Required` type its slot does not finalize rather
than leave that path interpreted. Default `Preferred`.

{{ api_signature(value="struct UserdataDecl { pub key: String, pub type_id: TypeId, pub type_name: &'static str, pub tag: TagPolicy, pub compiler_type: CompilerTypePolicy, pub members: Vec<MemberDecl>, pub doc: Option<String>, pub view: Option<ViewDecl>, .. }") }}

A userdata type one extension owns or augments. `Clone`, `Debug`.

{{ api_signature(value="struct ViewDecl { pub kind: ViewKind, pub item: String }") }}

{{ api_signature(value="enum ViewKind { Sequence, Stream }") }}

What a sequence or stream view is, for the generated definitions.

{{ api_signature(value="struct ServiceRequirement { pub type_id: TypeId, pub type_name: &'static str }") }}

A host service an extension needs, matched by Rust type. `Clone`, `Debug`.

### ModuleDecl

{{ api_signature(value="struct ModuleDecl { pub path: String, pub frozen: bool, pub doc: Option<String>, .. }") }}

A native module the extension provides, `require`d by its path (an optional leading `@`, then
ASCII letters, digits, `/`, `.`, `_`, `-`). `Clone`, `Debug`.

| Method | Meaning |
|---|---|
| `fn frozen(&mut self) -> &mut Self`, `fn mutable(&mut self) -> &mut Self` | Read-only after install is the default; a mutable module needs a stated reason |
| `fn doc(&mut self, doc: impl Into<String>) -> &mut Self` | |
| `fn members(&self) -> &[ModuleMemberDecl]` | |
| `fn function<F: Binding<M> + Clone + 'static, M: 'static>(&mut self, name: &str, callable: F) -> ModuleMemberBuilder<'_>` | A function bound in every runtime |
| `fn constant(&mut self, name: &str, value: CompileConstant) -> ModuleMemberBuilder<'_>` | A constant the compiler may fold when the module is a known global library |
| `fn installed(&mut self, name: &str) -> ModuleMemberBuilder<'_>` | A member `install` provides per runtime through `InstallContext::module(..).function` or `.set`; instantiation fails if it does not |

{{ api_signature(value="struct ModuleMemberBuilder<'m>") }}

The member just declared. `fn signature(self, signature: impl Into<String>) -> Self`,
`fn doc(self, doc: impl Into<String>) -> Self`, `fn untyped(self) -> Self`, `fn module(self) ->
&'m mut ModuleDecl`, and `function`, `constant`, `installed` to continue the chain.

{{ api_signature(value="struct ModuleMemberDecl { pub name: String, pub kind: ModuleMemberKind, pub signature: Option<String>, pub untyped: bool, pub doc: Option<String>, .. }") }}

{{ api_signature(value="enum ModuleMemberKind { Function, Constant(CompileConstant), Value, Installed }") }}

`Value` is a member set in every runtime from its declaration that the compiler knows nothing
about: a packed scalar, which has no compile-time constant form. Under a safe environment an
imported `module.NAME` is still resolved once, at load.

The vocabulary for signatures follows the runtime: a packed value is its kind's name
(`Quaternion`, `Color`, a host kind's `NAME`), declared by the plan as a nominal type; a 64-bit
pattern is `Bits64`; a count, a size, an id or an `f64` is `number`; a class is its generated
name, the key with dots replaced (`dream_udp_Client`); a module type is
`Module__dream_archive_ba2`. A userdata class or type alias named like a packed kind fails the
plan.

### RuntimePolicy

{{ api_signature(value="struct RuntimePolicy { pub debug_roots: Vec<String>, pub standard_libraries: bool, pub sandbox: bool, pub limits: Limits, pub profiler: bool, pub pointer_encoding: bool, pub first_tag: RuntimeTag, pub capabilities: BTreeSet<String>, pub compat_globals: Vec<(String, String)>, pub collectgarbage: bool, pub native_code: Option<NativeCodePolicy> }") }}

Execution policy for runtimes made from a plan: the VM's configuration and what scripts may do.
`native_code` exists with the `jit` feature. `Clone`, `Debug`, `Default`.

| Field | Default | Meaning |
|---|---|---|
| `debug_roots` | empty | Extra roots beside the ones extension identities imply |
| `standard_libraries` | `true` | |
| `sandbox` | `false` | `luaL_sandbox` after installation |
| `limits` | none | Watchdog limits |
| `profiler` | `false` | |
| `pointer_encoding` | `true` | |
| `first_tag` | 1 | The first tag the planner hands out; lower tags stay free for the host |
| `capabilities` | empty | Granted to extensions, checked at finalisation and at install |
| `compat_globals` | empty | Module paths also exposed as globals, host policy during migrations: `("@dream/archive", "dreamArchive")`. Frozen modules exposed this way also become compiler-known libraries |
| `collectgarbage` | `false` | Gives scripts the `collectgarbage` global, see [the collector](@/docs/runtime-options.md#the-collector) |
| `native_code` | `None` | Native code generation for scripts |

Builder methods, each `self -> Self`: `new()`, `capability(name)`, `compat_global(module_path,
global)`, `collectgarbage(enabled)`, `sandbox(enabled)`, `standard_libraries(enabled)`, `limits(limits)`,
`profiler(enabled)`, `first_tag(tag)`, `debug_root(root)`, `native_code(policy)`; and
`fn grants(&self, capability: &str) -> bool`.

{{ api_signature(value="struct NativeCodePolicy { pub mode: NativeCodeMode, pub max_total_size: usize, pub record_counters: bool, pub nop_padding: bool, pub hooks: Vec<Rc<dyn NativeCodeHooks>> }") }}

Feature `jit`: native code settings a plan reuses for every runtime it creates. `hooks` are the
host's lowering hooks, asked after the defaults and before the extensions' own. `Clone`,
`Debug`, `Default`.

### RuntimePlanBuilder and RuntimePlan

{{ api_signature(value="struct RuntimePlanBuilder") }}

Collects extensions, services and policy. `Default`.

| Method | Meaning |
|---|---|
| `fn new() -> Self` | |
| `fn policy(self, policy: RuntimePolicy) -> Self` | |
| `fn service<S: 'static>(self, service: S) -> Self` | A host service extensions may look up by type at install time |
| `fn pin_tag(self, key: &str, tag: RuntimeTag) -> Self` | Pins the type with stable `key` to `tag` in every runtime from this plan |
| `fn max_udp_sockets(self, max: u32) -> Self` | How many `@dream/udp` servers and clients scripts may have open per runtime: 1 to 4096, default 64 |
| `fn network_clock(self, clock: udp::Clock) -> Self` | The transport clock the network bridge reads instead of a monotonic clock started at creation; scripts never see or set it |
| `fn extension(self, extension: impl Extension) -> Self`, `fn boxed_extension(self, extension: Box<dyn Extension>) -> Self` | |
| `fn finalize(self) -> Result<Rc<RuntimePlan>>` | Adds l3i's `dream.udp` bridge and `dream.bits64`, runs every `describe`, resolves and freezes |

Finalize errors (`Error::Logic`, or `Error::Permission` for a missing capability): an extension
registered twice or claiming the reserved `dream.udp` id; two ids folding to one debug prefix; a
missing or cyclic `requires`; a module provided twice, a member declared twice, a compat global
for a path nothing provides; a type owned twice, a Rust type under two keys, two types sharing a
`Userdata::NAME` or a generated class name; an augmentation of a type its extension does not
require; a member with neither a signature nor `untyped()`; a key, path, member or global spelled
in a way Luau or the definitions would refuse; no tag left for a `Required` type, a pinned tag on
a `Never` type, direct fields on a `Never` type; no compiler slot for a `Required` type; more
than 4096 atoms or slots; more than 255 memory categories; a missing service; two types on one
packed kind.

{{ api_signature(value="struct RuntimePlan") }}

An immutable, reusable description of one runtime composition. `Debug`.

| Method | Meaning |
|---|---|
| `fn builder() -> RuntimePlanBuilder` | |
| `fn policy(&self) -> &RuntimePolicy` | |
| `fn installation_order(&self) -> Vec<&'static str>` | Extension ids in installation order |
| `fn descriptors(&self) -> &[ExtensionDescriptor]` | |
| `fn userdata(&self) -> &[ResolvedUserdata]`, `fn userdata_by_key(&self, key: &str) -> Option<&ResolvedUserdata>`, `fn userdata_of_type<T: 'static>(&self) -> Option<&ResolvedUserdata>` | |
| `fn modules(&self) -> &[ResolvedModule]` | |
| `fn tag_of(&self, key: &str) -> Option<RuntimeTag>` | The tag runtimes from this plan give the type with `key` |
| `fn atom_of(&self, member: &str) -> Option<Atom>`, `fn atoms(&self) -> &AtomCatalogue` | |
| `fn memory_category(&self, name: &str) -> Option<MemoryCategory>`, `fn memory_categories(&self) -> &BTreeMap<String, MemoryCategory>` | Symbolic categories resolve to `1..=255` |
| `fn service<S: 'static>(&self) -> Option<Rc<S>>` | |
| `fn packed_kinds(&self) -> &[PackedKind]` | The kinds the plan's extensions declared (l3i's own are implicit) |
| `fn debug_roots(&self) -> &[Box<str>]` | |
| `fn type_definitions(&self) -> String` | The `.d.luau` for every module and userdata type after composition, in Luau's `declare extern type` grammar |
| `fn module_stub(&self, path: &str) -> Option<String>` | The analysis stub for the module at `path`: a strict module returning a value of the module's declared type |
| `fn analysis_sources<P: SourceProvider>(self: &Rc<Self>, inner: P) -> PlanSources<P>` | Feature `analysis`: a source provider serving this plan's modules as stubs and everything else from `inner` |
| `fn check_definitions(self: &Rc<Self>) -> Result<()>` | Feature `analysis`: proves the declared types with Luau's frontend. The definitions parse and type check, and a strict script requiring every module checks against the stubs; a signature that is not Luau, or names a type that does not exist, fails with the frontend's diagnostics attributed to the declaration. Every extension crate's tests should call this |

{{ api_signature(value="struct ResolvedUserdata { pub key: String, pub type_id: TypeId, pub type_name: &'static str, pub owner: &'static str, pub policy: TagPolicy, pub tag: Option<RuntimeTag>, pub compiler_type: CompilerTypePolicy, pub bytecode_type: Option<u8>, pub members: Vec<ResolvedMember>, pub doc: Option<String>, pub view: Option<ViewDecl>, .. }") }}

A type after ownership and augmentations merged: `tag` is what this plan assigned or `None` for
the canonical untagged metatable; `bytecode_type` is `TAGGED_USERDATA_BASE + slot` when the plan
gave it a compiler slot. `fn member(&self, name: &str) -> Option<&ResolvedMember>` and `fn
has_direct_slots(&self) -> bool`. `Clone`, `Debug`.

{{ api_signature(value="struct ResolvedMember { pub name: String, pub kind: MemberKind, pub atom: Atom, pub slot: Option<u16>, pub through_slot: bool, pub signature: Option<String>, pub untyped: bool, pub doc: Option<String>, pub contributor: &'static str }") }}

A member with its VM-local resolution. Every method, getter and setter of a tagged type has a
slot; a direct field has none unless `through_slot`: its name is also a method, getter or setter
elsewhere in the plan, and since Luau rewrites every `obj.name` whose key has an atom into the
direct-access opcode, such a field is served through a slot like a getter rather than failing the
plan. `fn access_kind(&self) -> AccessKind`. `Clone`, `Debug`.

{{ api_signature(value="struct ResolvedModule { pub path: String, pub frozen: bool, pub provider: &'static str, pub doc: Option<String>, pub global: Option<String>, pub members: Vec<ModuleMemberDecl> }") }}

A module after planning; `global` is the compatibility global the policy exposes it as.
`Clone`, `Debug`.

### InstallContext and ModuleInstaller

{{ api_signature(value="struct InstallContext<'r>") }}

The install-phase view of the runtime one extension receives.

| Method | Meaning |
|---|---|
| `fn runtime(&self) -> &'r Runtime`, `fn plan(&self) -> &'r RuntimePlan` | |
| `fn extension_id(&self) -> &'static str` | The extension being installed |
| `fn module(&mut self, path: &str) -> Result<&mut ModuleInstaller<'r>>` | The module at `path`, which this extension declared, with its declared functions and constants in place. A path the plan does not know, or another extension provides, is a logic error |
| `fn service<S: 'static>(&self) -> Result<Rc<S>>` | A host service this extension declared it needs |
| `fn has_capability(&self, capability: &str) -> Result<bool>` | Whether the policy grants `capability`, which must have been declared with `capability` or `optional_capability`: an undeclared name is a logic error, so a misspelling surfaces instead of reading as not granted |
| `fn require_capability(&self, capability: &str) -> Result<()>` | `Error::Permission` unless granted |
| `fn memory_category(&self, name: &str) -> Result<MemoryCategory>` | The category for a declared symbolic name |
| `fn insert_state<S: 'static>(&self, state: S) -> Rc<S>` | This extension's runtime state, one value per type per extension, dropped before the VM closes |
| `fn state<S: 'static>(&self) -> Option<Rc<S>>` | |
| `fn state_of<S: 'static>(&self, owner: &'static str) -> Result<Option<Rc<S>>>` | The state extension `owner` stored; `owner` must be this extension, a declared `requires`, or a declared `optional` that is in the plan |

{{ api_signature(value="struct ModuleInstaller<'c>") }}

One module table under construction: the declared functions and constants first, then what the
provider's `install` adds, then frozen by the planner.

| Method | Meaning |
|---|---|
| `fn path(&self) -> &str`, `fn table(&self) -> &Table` | |
| `fn function<F: Binding<M>, M>(&mut self, name: &str, callable: F) -> Result<&mut Self>` | Binds `callable` as the declared install-time member `name` |
| `fn gated<F: Binding<M>, M>(&mut self, name: &str, capability: &str, granted: bool, callable: F) -> Result<&mut Self>` | Binds `callable` as `name` when `granted`, otherwise a stub raising `Error::denied` for `capability`: the member exists, typed, either way |
| `fn set<T: Push + ?Sized>(&mut self, name: &str, value: &T) -> Result<&mut Self>` | Any other value for a declared install-time member (a nested table, a userdata instance); unknown to the compiler |

A name the plan did not declare with `installed`, a declared function or constant, or a member
set twice is a logic error.

## Packed values

Module `l3i::packed`: fixed-size byte layouts for buffers and semantic 64-bit scalars.

{{ api_signature(value="trait BufferPack: Sized { const SIZE: usize; fn read_from(bytes: &[u8]) -> Result<Self>; fn write_to(&self, bytes: &mut [u8]) -> Result<()>; }") }}

A value with a fixed little-endian byte layout inside a Luau buffer. Implemented for the Rust
integers, `f32`, `f64`, `Vector3` (12 bytes), `Packed<T>` (8 bytes), `Color` (4 bytes) and
`Color16` (8 bytes). `BufferView::read_packed` and `write_packed` cross the boundary with one
bounds check and one copy, so `read_from` never sees a slice of Luau's storage.

{{ api_signature(value="trait PackedScalar: Sized + 'static { const KIND: u8; const NAME: &'static str; fn pack(&self) -> (u64, u8); fn unpack(payload: u64, flags: u8) -> Result<Self>; }") }}

A semantic value of 64 bits: a 4-bit kind, 4 flag bits, a 56-bit payload. The kind is checked on
every read, so untyped script code handing the wrong value to a native operation fails with a
type error instead of decoding garbage. Kinds are a registry: `1..=4` are l3i's own and fixed for
good (a packed value is a file and wire format), `5..=15` are the
application's, declared per extension with `ExtensionDescriptor::packed` or per runtime with
`Runtime::register_packed`. A `Packed<T>` crossing a VM where `T` is not the kind's registered
owner is a logic error.

| Constant | Value |
|---|---|
| `PAYLOAD_BITS: u32` | 56 |
| `PAYLOAD_MASK: u64` | the low 56 bits |
| `KIND_BITS: u32`, `FLAG_BITS: u32` | 4 and 4 |
| `HOST_KIND_FIRST: u8` | 5 |
| `LAST_KIND: u8` | 15 |
| `BUILTIN_KINDS: [u8; 4]` | `[1, 2, 3, 4]`: `quat::Quaternion`, `quat::AnimationKey`, `raster::Color`, `raster::ClipRect` |

{{ api_signature(value="struct PackedKind { pub kind: u8, pub type_id: TypeId, pub name: &'static str }") }}

One registered kind. `fn of<T: PackedScalar>() -> PackedKind` and `fn is_builtin(&self) ->
bool`. `Clone`, `Copy`, `Debug`, `Eq`.

{{ api_signature(value="fn builtin_kinds() -> [PackedKind; 4]") }}

l3i's own kinds in kind order from 1.

{{ api_signature(value="const WIDE_NAMES: [&str; 2] = [\"Color16\", \"Bits64\"]") }}

The wide scalars: all 64 bits, no kind nibble, each its own type to scripts. `trait WideScalar`
is sealed: `raster::Color16` and `convert::Bits64` are the only ones. A wide parameter reads the
bits of any light userdata (on the boxed carrier, of any packed value), whatever its kind, and
refuses everything else. A forged value costs a wrong decode, never a dereference.

{{ api_signature(value="struct Packed<T>(pub T)") }}

A packed scalar of kind `T` as a Luau value. `FromView` (a packed value of kind `T::KIND`, after
the registry check), `Push`, `Param`, `Return`, `BufferPack`, `SequenceItem`. `Clone`, `Copy`,
`Debug`, `Eq`, `Hash`. `typeof` answers `T::NAME`.

| Method | Meaning |
|---|---|
| `fn bits(&self) -> Result<i64>` | The 64-bit pattern; an error if `T::pack` returned more bits than its fields hold |
| `fn from_bits(bits: i64) -> Result<Self>` | Decodes, checking the kind first: `expected a packed Quaternion, got kind 3` |

{{ api_signature(value="fn encode(kind: u8, flags: u8, payload: u64) -> Result<i64>") }}

{{ api_signature(value="fn decode(bits: i64) -> (u8, u8, u64)") }}

### The carrier

Module `l3i::packed::carrier`. How the 64 bits ride in a Luau value, chosen when l3i is built:
on x86-64 and AArch64 a light userdata whose pointer word is the bits (never followed) under a
light userdata tag per kind; elsewhere, wasm32 first, an untagged userdata interned by tag and
bits in a weak table, so equality and table keys behave the same. `L3I_CARRIER=boxed` forces the
interned carrier on a desktop build, without `jit`. Every runtime proves its carrier at
creation: each single bit, zero, all ones and non-canonical patterns through a push, a read,
equality, inequality under another tag and a table key.

| Item | Value |
|---|---|
| `const CARRIER: &str` | `"light userdata"` or `"boxed userdata"` |
| `type LightTag = u8` | A light userdata tag |
| `const NIBBLE_TAG_BASE: LightTag` | 128; kind `k` takes tag `128 + k` (`const fn nibble_tag(kind)`) |
| `const WIDE_TAG_FIRST`, `COLOR16_TAG`, `BITS64_TAG` | 144, 144, 145 |
| `const TAG_END: LightTag` | 160, Luau's `LUA_LUTAG_LIMIT` in this build |

Host light userdata keeps tags `0..128`: a push or `set_light_userdata_name` above that, or a
pointer whose top four bits are not zero, is refused.

The bit pattern for `kind`, `flags` and `payload`, refusing a kind outside `1..=15`, flags above
four bits or a payload above 56 bits rather than truncating; and the split back into `(kind,
flags, payload)`.

## Sequences and streams

Module `l3i::sequence`. A `Sequence` wraps a Rust collection and shows it to scripts as
`#items`, `items[i]` (1-based, nil past the end), `for item in items do` and `items:toTable()`;
only the item a script touches is pushed. A `Stream` is the cursor-backed variant for results
that cannot be indexed: `for item in stream do` opens a private cursor per loop, nothing else.
Both are ordinary userdata types declared through the planner (`ExtensionDescriptor::sequence`,
`stream`) or configured by hand.

{{ api_signature(value="trait SequenceSource: 'static { const NAME: &'static str; type Item: SequenceItem; fn len(&self) -> usize; fn is_empty(&self) -> bool; fn get(&self, index: usize) -> Option<Self::Item>; }") }}

A random-access native collection. `NAME` is the userdata `__type`, a debug name such as
`dream.archive.Entries`; `get` is 0-based.

{{ api_signature(value="trait StreamSource: 'static { const NAME: &'static str; type Item: SequenceItem; type Cursor: 'static; fn open(&self) -> Self::Cursor; fn next(cursor: &Self::Cursor) -> Option<Self::Item>; }") }}

A collection consumed through a per-loop cursor with interior mutability inside.

{{ api_signature(value="struct Sequence<S>(pub S)") }}

{{ api_signature(value="struct Stream<S>(pub S)") }}

The userdata payloads; both implement `Userdata` with `NAME = S::NAME`. Each has `fn push<'s>(scope:
&'s impl Scope, source: S) -> Result<ValueView<'s>>` (the type must be registered in this VM).

{{ api_signature(value="trait SequenceItem { fn push_item<S: Scope>(self, scope: &S) -> Result<()>; }") }}

An element pushed by value: every `Push` scalar, `Value`, `Table`, `Function`, `Packed<T>`,
`Option<T: SequenceItem>`, and `Owned<T>` for any registered `T`, which moves the row into a
fresh userdata without needing `Clone`.

{{ api_signature(value="struct IterStep<T: SequenceItem>(pub i64, pub T)") }}

One step of a view's iterator as a `Return`: the next control value and the element.

{{ api_signature(value="fn configure_sequence<S: SequenceSource>(ty: &mut MetatableBuilder<'_>) -> Result<()>") }}

{{ api_signature(value="fn configure_stream<S: StreamSource>(ty: &mut MetatableBuilder<'_>) -> Result<()>") }}

Configure a metatable whose `__type` is `S::NAME` by hand: `toTable`, `__len`, `__iter` and an
integer `__index` over the methods table (call after any extra methods); or `__iter` opening one
cursor per loop. Indexing reads the receiver and the key straight from Luau's value layout; an
exact integer key selects an element, a fractional or out-of-range number is nil, never a
rounded neighbour.

## dream.quat

Module `l3i::quat`: rotations as packed scalars. A unit quaternion is compressed
smallest-three into the 56-bit payload: two bits name the largest component, the other three are
18-bit lanes over `[-1/√2, 1/√2]`, and the omitted one is rebuilt from the unit norm. The
identity and axis-aligned rotations round-trip exactly; a random rotation comes back within
1.6e-5 rad. The packed form is storage and transport, never the live accumulator: keep long-lived
rotation state as `Quat` on the host.

{{ api_signature(value="struct QuatExtension") }}

Extension `dream.quat`, module `@dream/quat`: `IDENTITY` (a folded constant), `axisAngle(axis,
angle)`, `fromXYZW(x, y, z, w)`, `toXYZW(q)`, `mul(a, b)`, `inverse(q)`, `slerp(a, b, t)`,
`rotate(q, v)`, `angleTo(a, b)`, `key(q, flags)`, `keyRotation(k)`, `keyFlags(k)`. `axisAngle`
and `fromXYZW` refuse a zero or non-finite input, `slerp` a non-finite weight, and `key` takes the
low four bits of an exact integer. With `jit`, `math()` returns a `dream.quat.Math` receiver
(class `dream_quat_Math`) whose `rotate`, `mul`, `slerp`, `fromXYZW`, `key`, `keyRotation` and
`keyFlags` lower to IR when the script annotates it.

{{ api_signature(value="struct Quat { pub x: f64, pub y: f64, pub z: f64, pub w: f64 }") }}

A unit quaternion in f64: the reference representation and the host's accumulator. `Mul` is the
Hamilton product `a * b` (apply `b`, then `a`).

| Method | Meaning |
|---|---|
| `const IDENTITY: Quat` | |
| `fn from_axis_angle(axis: [f64; 3], angle: f64) -> Quat` | The rotation of `angle` radians about `axis` |
| `fn try_from_axis_angle(axis: [f64; 3], angle: f64) -> Option<Quat>` | `None` for a non-finite or zero axis or a non-finite angle |
| `fn normalize(self) -> Quat`, `fn try_normalize(self) -> Option<Quat>` | |
| `fn inverse(self) -> Quat` | The conjugate |
| `fn dot(self, o: Quat) -> f64` | |
| `fn slerp(self, o: Quat, t: f64) -> Quat` | Along the shorter arc, `t` clamped to `0..=1`, with polynomial trigonometry shared by the native lowering |
| `fn rotate(self, v: [f64; 3]) -> [f64; 3]` | |
| `fn angle_to(self, o: Quat) -> f64` | The rotation angle between two unit quaternions |

| Item | Meaning |
|---|---|
| `const ACOS_COEFFICIENTS: [f64; 8]`, `fn acos_poly(x: f64) -> f64` | `acos` for `0 <= x <= 1`, absolute error below 2e-8 |
| `const SIN_COEFFICIENTS: [f64; 6]`, `fn sin_poly(x: f64) -> f64` | `sin` for `0 <= x <= pi/2`, absolute error below 6e-8 |
| `const COMPONENT_BITS: u32 = 18`, `const COMPONENT_MAX: f64`, `const RANGE: f64` | The lane layout |

{{ api_signature(value="struct PackedRotation(pub u64)") }}

A rotation packed into 56 bits. `fn encode(q: Quat) -> PackedRotation` normalises first only
when `q` is not already unit; `fn decode(self) -> Quat`.

{{ api_signature(value="struct Quaternion(pub Quat)") }}

The packed scalar kind of a rotation (kind 1, flags always zero). `fn pack(q: Quat) ->
Packed<Quaternion>`.

{{ api_signature(value="struct AnimationKey { pub rotation: Quat, pub flags: u8 }") }}

Kind 2: a rotation plus four opaque flag bits (higher bits are dropped when packing). `fn
pack(rotation: Quat, flags: u8) -> Packed<AnimationKey>`.

Module `l3i::quat::lowering` (feature `jit`): `struct Math`, the payload-free tagged receiver;
`struct Lowering`, the `NativeCodeHooks` set the extension registers; `fn lowered_sites() ->
usize`, a diagnostic for tests; and the interpreter oracles `fn rotate(q: Packed<Quaternion>, v:
Vector3) -> Vector3`, `fn mul(a: Packed<Quaternion>, b: Packed<Quaternion>) ->
Packed<Quaternion>` and `fn slerp(a: Packed<Quaternion>, b: Packed<Quaternion>, t: f64) ->
Result<Packed<Quaternion>>`. Only single-result, fixed-arity call sites lower: bind a nested
call's result to a local first.

## dream.raster

Module `l3i::raster`: raster scalars as packed values.

{{ api_signature(value="struct RasterExtension") }}

{{ api_signature(value='const EXTENSION_ID: &str = "dream.raster"') }}

{{ api_signature(value='const MODULE: &str = "@dream/raster"') }}

The module: the folded constants `TRANSPARENT`, `BLACK`, `WHITE`, `CLIP_ALL`, `CLIP_MAX_COORD`,
`TRANSPARENT16`, `BLACK16`, `WHITE16`; the strict constructors `rgba8(r, g, b, a)` and `rgb8(r,
g, b)` (an integer outside `0..=255` is an error); `channels`, `packed`, `withAlpha`, `lerp`,
`mul`, `add`, `scale`, `premultiply`, `clip`, `clipBounds`; and `math()`, a `dream.raster.Math`
receiver whose methods (`rgba8`, `rgb8`, `red`, `green`, `blue`, `alpha`, `channels`,
`withAlpha`, `lerp`, `mul`, `add`, `scale`, `premultiply`, each also in a `16` form, plus
`widen` and `narrow`) clamp their inputs and lower to native code under `jit` when annotated
(`local C: dream_raster_Math = raster.math()`). Shader semantics: inputs clamp, results round to
nearest, NaN gives channel 0.

{{ api_signature(value="struct Color { pub r: u8, pub g: u8, pub b: u8, pub a: u8 }") }}

An RGBA8 color, kind 3. Its 32-bit form, red in bits 0..7 through alpha in bits 24..31, is
exactly the four bytes `[r, g, b, a]` a vertex color or a texel holds; every `u32` is a color.
Channel meaning (straight or premultiplied) belongs to the consumer. `BufferPack` as four bytes.

| Method | Meaning |
|---|---|
| `const TRANSPARENT`, `BLACK`, `WHITE` | |
| `const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color` | |
| `const fn packed(self) -> u32`, `const fn from_packed(bits: u32) -> Color` | The fixed 32-bit layout |
| `const fn to_array(self) -> [u8; 4]` | |
| `const fn pack(self) -> Packed<Color>` | The packed value |
| `fn channel(value: f64) -> u8` | Clamped to `0..=255`, rounded to nearest, NaN to 0 |
| `fn from_numbers(r: f64, g: f64, b: f64, a: f64) -> Color` | Each through `channel` |
| `fn with_alpha(self, a: f64) -> Color` | |
| `fn lerp(self, other: Color, t: f64) -> Color` | Per channel; `t` clamped to `0..=1` |
| `fn modulate(self, other: Color) -> Color` | `a * b / 255` per channel |
| `fn saturating_add(self, other: Color) -> Color` | |
| `fn scale(self, factor: f64) -> Color` | Color channels scaled, alpha unchanged |
| `fn premultiply(self) -> Color` | Straight alpha to premultiplied, `(c * a + 127) / 255` |

{{ api_signature(value="struct Color16 { pub r: u16, pub g: u16, pub b: u16, pub a: u16 }") }}

The wide form for formats that require 16 bits per channel: red in bits 0..15 through alpha in
bits 48..63, the little-endian `u64` being an RGBA16 pixel. It fills all 64 bits and so has no
kind nibble: a wide scalar, `typeof` `Color16`, whose parameters read the bits of any light
userdata or packed value (a `Color` passed by mistake reads as an RGBA16 pixel) and refuse a
number. The same methods as
`Color` over `u16`, plus `const WIDEN: f64 =
257.0`, `const fn bits(self) -> i64`, `fn widen(color: Color) -> Color16` (`x * 257`) and `fn
narrow(self) -> Color` (`round(x / 257)`). `FromView`, `Push`, `Param`, `Return`, `BufferPack`.

{{ api_signature(value="struct ClipRect { pub min_x: u32, pub min_y: u32, pub max_x: u32, pub max_y: u32 }") }}

An integer pixel rectangle, kind 4: four 14-bit fields, so a coordinate is at most
`MAX_COORD` (16383). A deliberate limit of the packed form, not of a renderer: a surface past 16K
on an axis needs a clip type of its own.

| Method | Meaning |
|---|---|
| `const FIELD_BITS: u32 = 14`, `const MAX_COORD: u32` | |
| `const ALL: ClipRect` | Every field at the maximum, which a clamping renderer treats as no clip |
| `fn new(min_x: u32, min_y: u32, max_x: u32, max_y: u32) -> Result<ClipRect>` | Fails when a value exceeds `MAX_COORD` or `min > max` on an axis |
| `const fn pack(self) -> Packed<ClipRect>` | |
| `const fn reaches_limit(self) -> bool` | Both max fields at `MAX_COORD` |

{{ api_signature(value="struct Math") }}

The color arithmetic receiver (`dream.raster.Math`). Module `l3i::raster::lowering` (feature
`jit`): `struct ColorMath`, the hook set, and `fn lowered_sites() -> usize`.

## dream.udp

Module `l3i::udp`: the dream-net bridge, extension `dream.udp`, module `@dream/udp`, types
`dream.udp.Server`, `dream.udp.Client` and `dream.udp.Schema`. Every `RuntimePlan` carries it
and the id is reserved. Peer, event and channel ids are numbers, exact or an error; the protocol
id, client ids and fingerprint halves are `Bits64`; sizes and counters plain numbers; payloads
Luau buffers (or strings on send), copied on the way in and out so no
Lua memory is retained by the transport; the transport clock is the plan's; the server private
key never reaches Luau; nothing calls into Luau from inside dream-net.

| Constant | Value |
|---|---|
| `EXTENSION_ID: &str` | `dream.udp` |
| `MODULE: &str` | `@dream/udp` |
| `TRANSPORT_CAPABILITY: &str` | `network.transport`: lets scripts create transport objects with `udp.client` and `udp.server` |
| `DEFAULT_MAX_SOCKETS: u32` | 64 open at once per runtime, until `RuntimePlanBuilder::max_udp_sockets` says otherwise |

{{ api_signature(value="type Clock = Rc<dyn Fn() -> f64>") }}

{{ api_signature(value="fn monotonic_clock() -> Clock") }}

A monotonic clock the transport reads on `update()`, seconds as `f64`; one counting from its
creation.

{{ api_signature(value="struct UdpExtension") }}

The extension, added by the planner. `fn new() -> Self` (a monotonic clock started now), `fn
with_clock(clock: Clock) -> Self`, `Default`. The module declares `schema(options)` (a strict
option table: `version`, `maxMessagesPerPacket?`, `channels`, `events`), the constants
`CONNECT_TOKEN_BYTES`, `MAX_EVENT_PAYLOAD`, `MAX_CHANNELS`, and the installed `client{ schema,
bind? }` and `server{ schema, address, bind?, protocolId, maxClients? }`, which raise
`Error::Permission` unless the policy grants `network.transport`.

{{ api_signature(value="struct UdpSchema(pub Schema)") }}

`dream.udp.Schema`, untagged: getters `version`, `fingerprint`, `eventCount`, `channelCount`;
methods `eventId(name)`, `channelId(name)`, `eventName(id)`, `channelName(id)`.

{{ api_signature(value="struct Server") }}

`dream.udp.Server`: a dream-net server as scripts see it. Created by the host in Rust or by
`server{}`; either way the private key stays in Rust. Scripts get `update()`, `pollInto(buffer)` returning `kind, peer, a, b,
c` with one payload copy and no allocation, `sendEvent(peer, eventId, bytes, offset?, length?)`,
`flush()`, and the per-peer statistics methods.

| Method | Meaning |
|---|---|
| `fn new(server: dream_net::Server, clock: Clock) -> Server` | Wraps a server the host created, with the clock its `update()` reads |
| `fn push<'s>(scope: &'s impl Scope, server: dream_net::Server, clock: Clock) -> Result<ValueView<'s>>` | Pushes a server handle; the extension must be installed |
| `fn with<R>(&self, body: impl FnOnce(&mut dream_net::Server) -> R) -> Option<R>` | `body`'s result over the wrapped server, for host code; `None` once a script closed it |

{{ api_signature(value="struct UdpClient") }}

`dream.udp.Client`, with `fn new(client: Client, clock: Clock) -> UdpClient`, `fn push<'s>(scope:
&'s impl Scope, client: Client, clock: Clock) -> Result<ValueView<'s>>` and `fn with<R>(&self,
body: impl FnOnce(&mut Client) -> R) -> Option<R>`. Connection statistics are direct fields on the client.

{{ api_signature(value="fn delivery_name(delivery: Delivery) -> &'static str") }}

`Delivery` names as scripts spell them.

## dream.bits64

Module `l3i::bits64`: extension `dream.bits64`, module `@dream/bits64`, which converts a
`convert::Bits64` to and from exact numbers, 32-bit halves, hex and buffer bytes. Every
`RuntimePlan` carries it and the id is reserved.

{{ api_signature(value="struct Bits64Extension") }}

| Constant | Value |
|---|---|
| `EXTENSION_ID: &str` | `dream.bits64` |
| `MODULE: &str` | `@dream/bits64` |

## dream.soft_render

Module `l3i::soft_render`, feature `soft-render`: dream-soft-render's CPU rasterizer as a small
software rendering device. Rectangles, textured rectangles and triangle meshes from Luau buffers
are drawn immediately in call order into a renderer-owned RGBA8 surface. Colors are `raster`
`Color` values the renderer reads as premultiplied; clip rectangles are `ClipRect` values; vertex
data is a buffer of 20-byte vertices and an index buffer of `u32`, borrowed for one draw call and
never kept. Malformed input is an error in the renderer's own words, never a quietly clipped draw.

| Constant | Value |
|---|---|
| `EXTENSION_ID: &str` | `dream.soft_render` |
| `MODULE: &str` | `@dream/soft-render` |
| `VERTEX_BYTES: usize` | The size of one vertex (20) |
| `INDEX_BYTES: usize` | The size of one index (4) |

{{ api_signature(value="struct SoftRenderExtension") }}

Requires `dream.raster` in the same plan. The module: `renderer()`, `vertices()`,
`premultiply(color)`, and the folded constants `MAX_SURFACE_PIXELS`, `MAX_TEXTURE_BYTES`,
`VERTEX_BYTES`.

{{ api_signature(value="struct Renderer") }}

`dream.soft_render.Renderer`: one surface and a texture store. Scripts get `beginFrame(width,
height)`, `createTexture(width, height, pixels)`, `readInto(buffer, offset?)` and the direct
fields `width` and `height`. `fn new() -> Renderer` (`Default`); `fn with<R>(&self, body: impl
FnOnce(&mut SoftwareRenderer) -> R) -> Result<R>` runs `body` on the underlying renderer for host
code and fails if a script call on this renderer is in progress.

{{ api_signature(value="struct Frame") }}

`dream.soft_render.Frame`, from `beginFrame`: `clear(color)`, `rect(min, max, color, clip)`,
`image(min, max, uvMin, uvMax, texture, tint, clip)`, `mesh(vertexBuffer, indexBuffer, texture?,
clip)`, `finish()`. A token for one frame, stale after `finish()` or the next `beginFrame`.

{{ api_signature(value="struct Texture") }}

`dream.soft_render.Texture`: `update(...)` and `free()`; storage is freed on `free()` or when
collected.

{{ api_signature(value="struct Vertices") }}

`dream.soft_render.Vertices`, from `vertices()`: `write(buffer, offset, pos, uv, color)` packs a
vertex with one bounds check and returns the next offset. With `jit` the call lowers to native
stores.

{{ api_signature(value="fn write_vertex(buffer: BufferView<'_>, offset: f64, pos: Vector3, uv: Vector3, color: Packed<Color>) -> Result<f64>") }}

The interpreter path of `Vertices:write`, and the oracle its lowering must match. The offset
truncates toward zero like the buffer library's; anything outside the buffer is `buffer access
out of bounds`.

Module `l3i::soft_render::lowering` (feature `jit`): `struct VertexWriter`, the hook set, and
`fn lowered_sites() -> usize`.

## dream.bytes

Module `l3i::bytes`, feature `bytes`; the module functions, the receiver and the codecs are
described from the script's side in [Built-in extensions](@/docs/builtin-extensions.md#dream-bytes).

{{ api_signature(value="pub struct BytesExtension") }}

The extension; `id()` is `"dream.bytes"`, the module path is `MODULE` (`"@dream/bytes"`).
`Clone`, `Copy`, `Debug`, `Default`.

{{ api_signature(value="pub struct Math") }}

The receiver behind `bytes.math()` (`Userdata::NAME` `"dream.bytes.Math"`), tagged and given a
compiler type slot, both `Required`.

{{ api_signature(value="pub fn to_hex(data: &[u8]) -> String") }}

Lower-case hex, the module's `toHex`.

{{ api_signature(value="pub fn to_base64(data: &[u8]) -> String") }}

Standard base64 with padding.

| Module | Feature | Items |
|---|---|---|
| `bytes::numeric` | `bytes` | `f16_to_f32(bits: u16) -> f32`, `f32_to_f16(value: f32) -> u16` (round to nearest even, overflow to infinity), the read and write implementations |
| `bytes::codecs` | `bytes-codecs` | `DEFAULT_MAX_SIZE` (1 GiB), `DEFAULT_MAX_DEFLATERS` (32) and `MAX_DEFLATERS_LIMIT` (1024), `Deflater` (`Userdata::NAME` `"dream.bytes.Deflater"`, untagged), the codec bindings |
| `bytes` | `bytes-codecs` | `BytesExtension::with_max_deflaters(max: u32) -> BytesConfig`: the live-deflater limit per runtime, clamped to 1 to `MAX_DEFLATERS_LIMIT`. `BytesConfig` is itself an extension, describing what `BytesExtension` does |
| `bytes::digests` | `bytes-digests` | `fnv1a32(&[u8]) -> u32`, `fnv1a64(&[u8]) -> u64`, `Hasher` (`Userdata::NAME` `"dream.bytes.Hasher"`, untagged) |
| `bytes::crypto` | `bytes-crypto` | `random(count: usize) -> Result<Vec<u8>>` (at most `MAX_RANDOM_BYTES`, 65,536), `sign(data, key, name)` and `verify(data, key, name, tag)` (HMAC), `sign_rsa(data, key, name)` (PKCS#1 v1.5) and `sign_ecdsa(data, key, name)` (fixed-width, for JSON Web Tokens), all over byte slices |
| `bytes::framing` | `bytes` | `frame(data, offset, finish, outer: Layout, inner: Option<Layout>) -> Frames`: the spans of length-prefixed chunks, and where and why the walk stopped. `Layout { header, length_at, length_size, big_endian }`; `Stop::Truncated` is a header that does not fit and `Stop::Overrun` a payload past the end |
| `bytes::text` | `bytes-text` | The text bindings |
| `bytes::lowering` | `jit` | `ByteMath`, the `NativeCodeHooks` set that lowers the receiver's integer methods; `lowered_sites()` |

{{ api_signature(value="pub struct NewBuffer(pub Vec<u8>)") }}

In `l3i::convert`: the return type for bytes a script receives as a new `buffer`. Pushing
allocates the buffer at the vector's length and copies once; returning a `Vec<u8>` pushes a
string instead. `Push` and a single `Return`.

## dream.data

Module `l3i::data`, feature `data`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-data). The types are usable from Rust
without a VM; the bound functions are the semantic oracle for the native lowering.

{{ api_signature(value="pub struct DataExtension") }}

The extension; `id()` is `EXTENSION_ID` (`"dream.data"`), the module path `MODULE`
(`"@dream/data"`), and `LOWERING_GLOBAL` (`"__l3i_data"`) the global alias the install publishes
for the dialect's recognized pipelines. `Clone`, `Copy`, `Debug`, `Default`.

{{ api_signature(value="#[non_exhaustive] pub enum Kind { U8, I8, U16, I16, U32, I32, F32, F64 }") }}

An element representation, named as the `buffer` library names its reads. `parse(what, name)`
accepts a script's spelling or raises an argument error naming every one; `name()`, `size()`.
`KINDS` is all eight in receiver order. Match with a wildcard arm: a kind can be added.

{{ api_signature(value="#[non_exhaustive] pub struct Layout { pub kind: Kind, pub stride: usize, pub offset: usize }") }}

A kind with the distance between consecutive elements and the field's position inside a record:
`"f32"` is contiguous, `"f32@16"` the first f32 of every 16-byte record, `"f32@16+12"` the field
twelve bytes in. `new(kind, stride, offset)`, `contiguous(kind)`, `parse(what, name)`. A stride
below the element size is an error; one above it skips the rest of the record.

{{ api_signature(value="pub enum Comparison { Eq, Ne, Lt, Le, Gt, Ge }") }}

A comparison as a script names it (`"eq"` ... `"ge"`); `parse(what, name)`. Exhaustive: the set
is closed.

{{ api_signature(value="pub struct Selection") }}

The userdata behind `data.select` and `data.selection` (`Userdata::NAME`
`"dream.data.Selection"`): a bitset over the positions of a span of one length, `#[repr(C)]` so
native code reads its length word and words pointer at fixed offsets. `new(len)`, `len()`,
`is_empty()`, `count()`, `get(index)`.

{{ api_signature(value="pub struct Typed<const K: u8>") }}

The typed receivers, `dream_data_Kind_u8` through `dream_data_Kind_f64` (`Userdata::NAME`
`"dream.data.Kind.u8"` and so on), tagged and given a compiler type slot, both `Preferred`:
`KIND`, `new(stride)`, `layout()`. The element kind is the type parameter; the stride is a
run-time property of the value.

{{ api_signature(value="#[non_exhaustive] pub enum ReductionOp { Sum, Min, Max, Count, Any, All }") }}

{{ api_signature(value="#[non_exhaustive] pub struct Reduction { pub op: ReductionOp, pub filter: Option<Comparison> }") }}

A reduction over every element or over those a comparison with the threshold accepts: the
receivers' members. `Reduction::new(op, filter)`, `Reduction::MEMBERS` (all thirty-nine),
`op.member_name(filter)` (`"sumGt"`), `op.name()`, `comparison.suffix()`.

| Module | Feature | Items |
|---|---|---|
| `data::lowering` | `data`, `jit` | `KindLowering`, the `NativeCodeHooks` set that lowers an annotated receiver's reductions and selects to IR loops; `lowered_sites()` |

## dream.intern

Module `l3i::intern`, feature `intern`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-intern).

{{ api_signature(value="pub struct InternExtension") }}

The extension; `id()` is `"dream.intern"`, the module path is `MODULE` (`"@dream/intern"`).
`Clone`, `Copy`, `Debug`, `Default`.

{{ api_signature(value="pub enum Policy { Exact, AsciiNoCase, Rules }") }}

When two byte sequences are one identity. `parse("exact" | "ascii-nocase" | "rules")`, `name()`.

{{ api_signature(value="pub struct Rules { pub nocase: bool, pub replace: Vec<(u8, u8)>, pub collapse: Option<u8>, pub trim_start: Option<u8>, pub trim_end: Option<u8> }") }}

How `Policy::Rules` normalizes a key before it is compared, in this order: replace bytes (at most
`Rules::MAX_REPLACEMENTS`, which is 2), lower `A` to `Z` among the rest, collapse runs of a byte to one, then
remove a byte from the start and one from the end. `Default` changes nothing.

{{ api_signature(value="pub struct Interner") }}

The pool without Luau, for hosts that intern from Rust. `new(policy)`, `with_rules(Rules) ->
Result<Interner>`, `rules()`, `intern(&[u8]) ->
Result<u32>` (the token, added on first sight; an error only past 2^32 - 1 identities or 4 GiB
of text), `find(&[u8]) -> Option<u32>`, `resolve(i64) -> Option<&[u8]>` (the first spelling),
`len()`, `is_empty()`, `policy()`, `memory()` (native bytes held).

{{ api_signature(value="pub struct Pool") }}

The userdata behind `intern.new` (`Userdata::NAME` `"dream.intern.Pool"`, tagged and given a
compiler type slot, both `Required`): an `Interner` shared with the functions `Pool:interner()`
binds, which keep it alive, laid out `#[repr(C)]` for native code.

| Module | Feature | Items |
|---|---|---|
| `intern::lowering` | `intern`, `jit` | `InternLowering`, the `NativeCodeHooks` set that lowers `Pool:intern` and `Pool:find`; `lowered_sites()`, `binder_calls()` |

## dream.intl

Module `l3i::intl`, feature `intl`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-intl). Every type works from Rust
without a VM. The enums `Grouping`, `FormatterError`, `Operand`, `NumberError` and `LocaleError`
and the structs `DecimalOptions` and `UnsupportedLocale` are `#[non_exhaustive]`: match them
with a wildcard arm and build them with their constructors. `PluralKind` and `Category` are
closed sets and stay exhaustive.

{{ api_signature(value="pub struct IntlExtension") }}

The extension; `id()` is `"dream.intl"`, the module path is `MODULE` (`"@dream/intl"`).
`Clone`, `Copy`, `Debug`, `Default`.

{{ api_signature(value="pub struct Locale") }}

A BCP 47 tag, validated and spelled canonically; also the userdata behind `intl.locale`
(`"dream.intl.Locale"`). `parse(&str) -> Result<Locale, LocaleError>`, `as_str()` (the
canonical tag), `base_name()`, `language()`, `script()`, `region()`, `variants()`. Equality and
hashing are the canonical tag's. `Display`, `FromStr`. `canonicalize(&str) -> Result<String,
LocaleError>` and `with_canonical(&str, f)`, which hands the spelling to `f` without allocating
for a tag of up to 64 bytes without extensions, need no `Locale`. `LocaleError` is `Empty` or
`Invalid { input, reason }`.

{{ api_signature(value="pub enum Operand<'a> { Integer(i64), Number(f64), Decimal(&'a str) }") }}

A number to select a category for or format. `decimal()` is the exact `fixed_decimal::Decimal`;
a `Decimal` string keeps its visible fraction digits, a `Number` reads as its shortest
round-trip decimal. Also a binding parameter (`number | integer | string`). `NumberError` is
`NotFinite(f64)`, `Malformed(String)` or `TooLong(String)`.

{{ api_signature(value="pub struct PluralRules") }}

One locale's rules; also the userdata behind `intl.pluralRules` (`"dream.intl.PluralRules"`).
`new(&Locale, PluralKind) -> Result<PluralRules, UnsupportedLocale>`, `category(Operand) ->
Result<Category, NumberError>`, `categories()`, `locale()`, `kind()`. `PluralKind` is
`Cardinal` or `Ordinal`; `Category` is `Zero`, `One`, `Two`, `Few`, `Many` or `Other`, with
`name()` the CLDR keyword.

{{ api_signature(value="pub struct DecimalFormatter") }}

One locale's decimal format under `DecimalOptions::new().grouping(..).fraction_digits(min,
max)` (`Grouping` is `Auto`, `Never` or `Min2`; the digit counts are `Option<u8>`, at most
`MAX_FRACTION_DIGITS`, 100). `new(&Locale, DecimalOptions) ->
Result<DecimalFormatter, FormatterError>`, `format_to(Operand, &mut String) -> Result<(),
NumberError>`, `format(Operand)`, `locale()`, `grouping()`, `min_fraction_digits()`,
`max_fraction_digits()` (resolved). `FormatterError` is `FractionDigitsOutOfRange`,
`FractionDigitsInverted` or `Unsupported(UnsupportedLocale)`. The Luau handle,
`"dream.intl.DecimalFormatter"`, wraps one with the buffer `format` writes into.

`IrBuilder::namecall_call(pcpos)` emits the namecall and call Luau would have emitted for the
pair at `pcpos`: a userdata namecall hook that lowers a fast path keeps the bound method as its
slow path with it, without a VM exit, since returning true skips both instructions.

## dream.luau

Module `l3i::syntax`, feature `syntax`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-luau).

{{ api_signature(value="pub struct SyntaxExtension") }}

The extension; `id()` is `"dream.luau"` (`EXTENSION_ID`), the module path is `MODULE`
(`"@dream/luau"`). `Clone`, `Copy`, `Debug`, `Default`.

| Item | What it is |
|---|---|
| `TYPES: &[(&str, &str)]` | Every `dream_luau_*` type the definitions declare, name and definition, in order: the node kinds, the unions over them, the result |
| `TOKEN_KINDS: [&str; 14]` | The token kind names, numbered from 1 in this order as `luau.tokenKinds` numbers them |


## dream.tcp

Module `l3i::tcp`, feature `tcp`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-tcp).

{{ api_signature(value="pub struct TcpExtension") }}

The extension; `id()` is `"dream.tcp"` (`EXTENSION_ID`), the module path is `MODULE`
(`"@dream/tcp"`). `new()` (also `Default`), `max_pollers(u32)` (pollers open per runtime, 1 to
4096, default 64: a poller needs no capability and holds OS descriptors the VM's memory limit
does not see). `Clone`, `Copy`, `Debug`.

| Item | What it is |
|---|---|
| `CONNECT_CAPABILITY` | `"network.tcp.connect"`: `tcp.connect` |
| `LISTEN_CAPABILITY` | `"network.tcp.listen"`: `tcp.listen` on loopback |
| `PUBLIC_CAPABILITY` | `"network.tcp.public"`: with listen, wildcard and non-loopback binds |
| `MAX_WAIT_MS: u32` | 60000, the longest `Poller:wait` any poller allows |
| `MAX_POLLER_LIMIT: u32` | 65536, the most `maxEvents` and `maxWatches` |
| `MAX_STREAM_LIMIT: u32` | 65536, the most `maxStreams` |

{{ api_signature(value="pub struct Listener") }}

The userdata behind `tcp.listen` (`"dream.tcp.Listener"`). `from_std(std::net::TcpListener,
max_streams: u32) -> io::Result<Listener>` wraps a listener the host bound and makes it
nonblocking; `push(scope, listener)` hands it to a script, which needs no capability to use
it. `local_address()`, `is_closed()`, `close()`.

{{ api_signature(value="pub struct Stream") }}

The userdata behind `tcp.connect` and `Listener:accept` (`"dream.tcp.Stream"`).
`from_std(std::net::TcpStream) -> io::Result<Stream>` wraps a connected stream the host made;
`push(scope, stream)`. `state() -> StreamState` (`Connecting`, `Connected`, `Failed`, `Closed`, and
`Consumed` once `tls.client` or `tls.server` took the socket; `name()` is the script's spelling;
`#[non_exhaustive]`, so match with a wildcard arm), `peer_address()`, `local_address()`, `close()`.

{{ api_signature(value="pub struct Poller") }}

The userdata behind `tcp.poller` (`"dream.tcp.Poller"`); `close()` releases every watch and
the OS poller. Listeners, streams and pollers are `!Send`: they belong to the runtime that made
them.

## dream.dns

Module `l3i::dns`, feature `dns`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-dns).

{{ api_signature(value="pub struct DnsExtension") }}

`new(Resolver)`, `max_requests(u32)` (open requests per runtime, default 64), `max_lookups(u32)`
(a runtime's lookups occupying the resolver, queued or running, default 8), `Default` over
`Resolver::system()`. `id()` is `"dream.dns"`; `RESOLVE_CAPABILITY` is
`"network.dns.resolve"`; `MAX_TIMEOUT_MS` 60000, `MAX_ADDRESSES` 64.

{{ api_signature(value="pub struct Resolver") }}

A bounded pool of lookup threads, cheap to clone and shareable between runtimes.
`new(ResolverConfig::new(workers, queue), Arc<dyn Lookup>)` (clamped to 1..=64 and 1..=4096),
`system()` (the process's default over `SystemLookup`), `config()`, `load()` (queued lookups,
threads started). Dropping the last handle ends the workers as they finish. `ResolverConfig`
has public `workers` and `queue` fields and is `#[non_exhaustive]`, so it is built with `new`,
never with a struct literal.

{{ api_signature(value="pub trait Lookup: Send + Sync + 'static") }}

`fn lookup(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, LookupError>`, run only on
the resolver's threads; `SystemLookup` is the OS's. `LookupError` is `NotFound`,
`TemporaryFailure` or `Other(String)`, with `kind()` the script's spelling; `#[non_exhaustive]`.

{{ api_signature(value="pub struct Request") }}

The userdata behind `dns.resolve` (`"dream.dns.Request"`): `status()`, `cancel()`, `close()`.

`l3i::hostname::normalize(&str) -> Result<Name, String>` (features `dns` or `tls`) is the
mapping both modules use; `Name { original, ascii, literal }`, `bare()` without the trailing dot.

## dream.tls

Module `l3i::tls`, feature `tls`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-tls).

{{ api_signature(value="pub struct TlsExtension") }}

`id()` is `"dream.tls"`; it requires `dream.tcp` and widens `dream_tcp_Watchable` with
`dream_tls_Stream`. `new()` (also `Default`), `max_configs(u32)` (client and server
configurations alive per runtime, 1 to 4096, default 32: a configuration needs no capability and
holds native memory the VM's memory limit does not see). `Clone`, `Copy`, `Debug`.

{{ api_signature(value="pub struct TlsStream") }}

The userdata behind `tls.client` and `tls.server` (`"dream.tls.Stream"`): `state() ->
TlsState` (`Handshaking`, `Open`, `Failed`, `Closed`, with `name()`; `#[non_exhaustive]`),
`close()`.
`ClientConfig` and `ServerConfig` are the configuration userdata (`"dream.tls.ClientConfig"`,
`"dream.tls.ServerConfig"`).

| Item | Value |
|---|---|
| `DEFAULT_BUFFER_LIMIT`, `MIN_BUFFER_LIMIT`, `MAX_BUFFER_LIMIT` | 64 KiB, 4 KiB, 16 MiB of pending ciphertext |
| `DEFAULT_HANDSHAKE_TIMEOUT_MS`, `MAX_HANDSHAKE_TIMEOUT_MS` | 10000, 300000 |
| `MAX_INPUT_BYTES`, `MAX_LIST_BYTES`, `MAX_KEY_BYTES` | 1 MiB for one certificate input, 4 MiB for all of one list, 64 KiB for a private key |
| `MAX_CHAIN`, `MAX_ROOTS` | 16 certificates, 1024 roots |

## dream.crypto

Module `l3i::crypto`, feature `crypto`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-crypto).

{{ api_signature(value="pub struct CryptoExtension") }}

`id()` is `"dream.crypto"`, and it needs no capability. `new()` (also `Default`), `max_keys(u32)` (key
handles alive per runtime, 1 to 1048576, default 4096) and `max_password_memory(usize)` (native
bytes one password call may use, default 256 MiB, or the runtime's memory limit where that is
smaller). Argon2 needs the memory to resist guessing: below 64 MiB the default parameters are refused,
and below 19 MiB every new hash is. `Clone`, `Debug`.

The userdata are opaque to a host. Each holds its key in native memory, wiped when the handle is
destroyed or collected.

| Type | `Userdata::NAME` | What it is |
|---|---|---|
| `Key` | `"dream.crypto.Key"` | Seals and opens messages |
| `SigningKey`, `VerifyingKey` | `"dream.crypto.SigningKey"`, `"dream.crypto.VerifyingKey"` | The two halves of a signature key |
| `AgreementKey`, `AgreementPublicKey` | `"dream.crypto.AgreementKey"`, `"dream.crypto.AgreementPublicKey"` | The two halves of a key agreement key |
| `SharedSecret` | `"dream.crypto.SharedSecret"` | What both sides hold after an agreement. It only derives keys |

`MAX_KEY_BYTES` (64 KiB) is the most an imported key may have.

## dream.fs

Module `l3i::fs`, feature `fs`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-fs).

{{ api_signature(value="pub struct FsExtension") }}

`id()` is `"dream.fs"`. Reads need `READ_CAPABILITY` (`"filesystem.read"`) and changes need
`WRITE_CAPABILITY` (`"filesystem.write"`). A grant covers the whole disk: a host that wants less gives
scripts functions of its own. `Writer` (`"dream.fs.Writer"`) and `Lock` (`"dream.fs.Lock"`) are the
userdata behind `fs.writer` and `fs.lock`.

### Authenticated files

Module `l3i::fs::authenticated`, feature `fs-authenticated`: random access to a file checked against
a commitment of 32 bytes. Only the chunks a read touches are hashed, and no byte that fails the check
is returned.

```rust
use std::fs::File;

use l3i::fs::authenticated::{AuthError, AuthenticatedReader, DEFAULT_CHUNK_SIZE, VerifiedManifest, build_manifest};

fn publish_and_read(path: &str) -> Result<Vec<u8>, AuthError> {
    // The publisher: the manifest can be stored anywhere, the commitment must arrive by a trusted path.
    let published = build_manifest(&File::open(path).map_err(AuthError::Io)?, DEFAULT_CHUNK_SIZE)?;

    // The reader, who trusts only the commitment.
    let manifest = VerifiedManifest::verify(&published.bytes, &published.commitment)?;
    let mut reader = AuthenticatedReader::open(File::open(path).map_err(AuthError::Io)?, manifest)?;
    reader.read_at(0, 16)
}
```

{{ api_signature(value="fn build_manifest<S: RangeSource + ?Sized>(source: &S, chunk_size: u32) -> Result<PublishedManifest, AuthError>") }}

Reads the whole source. `PublishedManifest { pub bytes: Vec<u8>, pub commitment: Commitment }`. The
chunk size is a power of two from `MIN_CHUNK_SIZE` (512) to `MAX_CHUNK_SIZE` (16 MiB);
`DEFAULT_CHUNK_SIZE` is 16 KiB.

{{ api_signature(value="struct Commitment") }}

The SHA-256 of a manifest. `const fn from_bytes(bytes: [u8; 32]) -> Commitment`, `fn from_hex(text: &[u8]) ->
Result<Commitment, AuthError>`, `const fn as_bytes(&self) -> &[u8; 32]`; `Display` writes the hex.

{{ api_signature(value="struct VerifiedManifest") }}

`fn verify(bytes: &[u8], trusted: &Commitment) -> Result<VerifiedManifest, AuthError>` is the only way to
make one, and it parses nothing before the hash matches. Share one between readers in an `Arc`.
`bytes()`, `commitment()`, `object_length()`, `chunk_size()`, `chunk_count()`, and `const fn check_range(&self,
offset: u64, length: u64) -> Result<(), AuthError>`.

{{ api_signature(value="struct AuthenticatedReader<S>") }}

| Method | Meaning |
|---|---|
| `fn open(source: S, manifest: impl Into<Arc<VerifiedManifest>>) -> Result<AuthenticatedReader<S>, AuthError>` | Checks the source's length |
| `fn hold_bytes(self, bytes: u64) -> Self` | Verified chunks to keep for partial reads: `DEFAULT_HELD_BYTES` (256 KiB) until this is called, at most `MAX_HELD_BYTES` (64 MiB) |
| `fn read_at(&mut self, offset: u64, length: usize) -> Result<Vec<u8>, AuthError>` | Exactly `length` verified bytes. Bound the length yourself for a request you don't trust |
| `fn read_into(&mut self, offset: u64, target: &mut [u8]) -> Result<(), AuthError>` | A failure zeroes all of `target` |
| `const fn manifest(&self) -> &Arc<VerifiedManifest>` | |

{{ api_signature(value="trait RangeSource { fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<usize>; fn len(&self) -> io::Result<u64>; fn is_empty(&self) -> io::Result<bool> { .. } }") }}

Where the bytes come from: implemented for `File`, `[u8]` and references, and by a host for its
archives. A short read is retried, and zero means the end.

{{ api_signature(value="enum AuthError") }}

| Variant | |
|---|---|
| `ManifestMismatch`, `ManifestTooLong { length }` | The manifest isn't the one committed to, or is too long to be |
| `MalformedManifest(&'static str)`, `UnsupportedVersion(u16)`, `UnsupportedAlgorithm(u8)` | It is, and this build can't read it |
| `InvalidChunkSize(u64)`, `ObjectTooLarge { length, chunk_size }`, `InvalidCommitment` | Bad arguments |
| `OutOfRange { offset, length, object_length }` | A read past the object. Nothing was read |
| `LengthMismatch { expected, actual }`, `ShortChunk { index, expected, actual }`, `ChunkMismatch { index }` | The source isn't what was committed to |
| `OutOfMemory { length }`, `Io(io::Error)` | |

`FORMAT_VERSION` is 1, `DIGEST_LEN` 32 and `MAX_CHUNKS` 16,777,216; `MAX_MANIFEST_LEN` is the longest
manifest `verify` hashes, and `MAX_SCRIPT_HELD_BYTES` (64 MiB) the most a script's reader may hold.

## dream.process

Module `l3i::process`, feature `process`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-process).

{{ api_signature(value="pub struct ProcessExtension") }}

`id()` is `"dream.process"`. Each of its three powers is a capability: `SPAWN_CAPABILITY`
(`"process.spawn"`), `ENVIRONMENT_CAPABILITY` (`"process.environment"`) and `STDIO_CAPABILITY`
(`"process.stdio"`).

| Method, also on `ProcessConfig` | Meaning |
|---|---|
| `fn with_max_children(self, max: u32) -> ProcessConfig` | Children alive at once per runtime: `DEFAULT_MAX_CHILDREN` (32), at most `MAX_CHILDREN_LIMIT` (1024) |
| `fn with_input_policy(self, policy: Rc<dyn input::Policy>) -> ProcessConfig` | The host's own say on stdin and `process.sleep` |

`MAX_TIMEOUT_MS` is a day: the longest `timeoutMs` a child may have.

{{ api_signature(value="trait input::Policy { fn check(&self, operation: Operation) -> Result<()>; fn check_sleep(&self) -> Result<()> { Ok(()) } }") }}

Asked before a script claims stdin (`Operation::Open`), blocks on it (`Operation::Wait`) or sleeps. A
host with a window refuses the ones that would freeze it. The error raises in the script.

{{ api_signature(value="struct input::Input") }}

The same stdin consumer for a host. One exists at a time in the process.

| Method | Meaning |
|---|---|
| `fn open() -> io::Result<Self>` | `WouldBlock` while another consumer holds stdin |
| `fn read(&mut self, limit: usize) -> io::Result<Option<Vec<u8>>>` | Never blocks: `WouldBlock` when nothing has arrived, `None` at the end |
| `fn read_line(&mut self, limit: usize) -> io::Result<Option<Vec<u8>>>` | Without its line ending |
| `fn wait(&self, timeout: Duration) -> bool` | Waits for a read already asked for |
| `fn close(&mut self)` | Lets another consumer open |

`input::MAX_INPUT_BYTES` (1 MiB) is the most one read or line may have.

## dream.audio

Module `l3i::audio`, feature `audio`; the Luau side is in
[Built-in extensions](@/docs/builtin-extensions.md#dream-audio).

{{ api_signature(value="pub struct AudioExtension") }}

`id()` is `"dream.audio"`, and it needs no capability. `DEFAULT_MAX_SIZE` (1 GiB of samples) is
`audio.decode`'s default cap.

{{ api_signature(value="struct Decoder") }}

The decoder by itself, which a host can use without a runtime.

| Method | Meaning |
|---|---|
| `fn new(bytes: Vec<u8>, format: Option<Format>) -> Result<Decoder, DecodeError>` | Detects the format when given `None` |
| `fn read(&mut self, out: &mut [f32]) -> Result<usize, DecodeError>` | Fills `out` with interleaved samples and returns whole frames; 0 at the end |
| `fn seek(&mut self, frame: u64) -> Result<(), DecodeError>`, `fn position(&self) -> u64` | In frames |
| `fn format(&self) -> Format`, `fn rate(&self) -> u32`, `fn channels(&self) -> usize` | |
| `fn frames(&self) -> Option<u64>` | The length, when the stream says |

{{ api_signature(value="enum Format { Mp3, Vorbis, Opus }") }}

`const fn name(self) -> &'static str`, `fn parse(name: &str) -> Option<Format>` and `fn detect(bytes: &[u8]) ->
Option<Format>`.

{{ api_signature(value="struct DecodeError") }}

`fn kind(&self) -> DecodeErrorKind`: `Unrecognized` (not a format this reads), `Malformed`, `Unsupported`,
or `Failed` (a decoder panicked on the stream). `Display` says what was wrong.
