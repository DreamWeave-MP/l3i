//! Per-VM state reachable from Luau callbacks (`Lua::State` in luastate.cpp), and the
//! callbacks themselves: the interrupt watchdog and allocation activity.

use std::any::TypeId;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, c_int, c_void};
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::{Rc, Weak};
use std::time::{Duration, Instant};

use crate::TAG_LIMIT;
use crate::direct::AtomCatalogue;
use crate::raw::ffi;
use crate::userdata::RuntimeTag;

/// A Luau memory category (0..256). Ids and their meanings are host data; OpenMW uses 0 for
/// shared, 1 global, 2 menu, 3 player, and so on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemoryCategory(pub u8);

/// Watchdog limits. Zero disables a limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// Wall-clock budget per outermost call into Luau.
    pub execution_time: Duration,
    /// Heap ceiling in bytes across all categories, enforced by the allocator (see
    /// `RuntimeBuilder::memory_limit` for what it covers).
    pub memory_bytes: usize,
}

/// A native resource that holds state the OS won't finish for it at exit, such as a write
/// buffer. [`crate::Runtime::shutdown`] closes every live one.
pub(crate) trait Resource {
    /// Flushes and closes; a resource closed already does nothing. Errors have nowhere to go.
    fn close_for_shutdown(&self);
}

/// One active call on the scope stack.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveCall {
    pub context: u64,
    pub category: MemoryCategory,
    pub nested_ms: f64,
    pub allocated_bytes: u64,
}

/// A watchdog deadline: when the outermost call started and when it must end.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Deadline {
    pub start: Instant,
    pub end: Instant,
}

/// Accumulated profiler statistics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CallStats {
    /// Total measured self time of script calls, in milliseconds.
    pub total_script_ms: f64,
    /// Self time per host context id.
    pub time_by_context_ms: HashMap<u64, f64>,
    /// Allocation activity (bytes grown) per host context id.
    pub allocation_by_context: HashMap<u64, u64>,
    /// Timed calls, and the overhead samples taken every 64th call.
    pub timed_calls: u64,
    pub overhead_samples: u64,
    pub overhead_total_ms: f64,
}

pub(crate) const SAFEPOINTS_PER_WATCHDOG_POLL: u32 = 64;
pub(crate) const SAFEPOINTS_PER_SAMPLE: u32 = 32;
const TIMED_CALLS_PER_OVERHEAD_SAMPLE: u64 = 64;
/// How many Lua frames one sample walks.
const SAMPLE_MAX_DEPTH: c_int = 32;

/// One sampled location: where the sampler found Lua code running, and how often.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SampledLocation {
    /// The function's name, empty when it has none.
    pub function: String,
    pub samples: u64,
}

/// Where a sampled context spends its time: innermost Lua frames by `source:line`, and every
/// Lua function on the sampled stacks by `source:linedefined` (counted once per sample however
/// deep it recurses).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Samples {
    pub lines: BTreeMap<String, SampledLocation>,
    pub functions: BTreeMap<String, SampledLocation>,
    /// Samples that found at least one Lua frame.
    pub count: u64,
}

/// The first cache line is the dispatch path's: the slot table and the plan it validates
/// against, then the profiler switch every bound call tests. The interrupt hook's fields share
/// the next line. `repr(C)` keeps that order and the alignment starts the block on a line.
#[repr(C, align(64))]
pub(crate) struct Shared {
    /// The dispatch path's table, one row per plan slot: the packed `(tag, kind, atom)` key
    /// Luau's cached slot must match and the member to run. One indexed load validates the
    /// cache and finds the member.
    slot_table: std::cell::OnceCell<Box<[SlotRow]>>,
    /// The runtime-resolved direct dispatch plan.
    direct_plan: crate::direct::plan::DirectPlanSlot,
    profiler: bool,
    // ---- the interrupt hook and the call scopes ----
    limits: Cell<Limits>,
    /// The allocator's count and the memory limit it enforces (`lua_newstate`'s userdata).
    memory: super::allocator::MemoryAccount,
    deadline: Cell<Option<Deadline>>,
    /// The end of the deadline that ran out, while it is still the armed one: from then on
    /// every safepoint raises, so a `pcall` that catches the timeout gets no grace.
    expired: Cell<Option<Instant>>,
    safepoints_until_poll: Cell<u32>,
    safepoints_until_sample: Cell<u32>,
    sampled_context: Cell<Option<u64>>,
    stats_frame: Cell<u64>,
    active_calls: RefCell<Vec<ActiveCall>>,
    stats: RefCell<CallStats>,
    samples: RefCell<Samples>,
    // ---- registration-time state ----
    /// The VM lifetime token: `Value`s hold a `Weak` to it and go inert when it ends.
    lifetime: RefCell<Option<Rc<()>>>,
    /// This VM's atom catalogue, read by `useratom`.
    atoms: RefCell<Option<Rc<AtomCatalogue>>>,
    /// This VM's tag plan: which Rust type each Luau tag carries, assigned by the host at
    /// registration.
    tags: TagPlan,
    /// Host hooks for the debugger and lifecycle callback slots.
    hooks: crate::debug::HookSlot,
    /// The embedder half of cross-heap GC marking.
    embedder_gc: crate::memory::EmbedderGcSlot,
    /// The host's require navigator.
    require_navigator: crate::require::NavigatorSlot,
    /// Every path registered with `register_require_module`, in registration order.
    require_modules: RefCell<Vec<String>>,
    /// Registered untagged userdata metatables by Rust type: the identity the receiver check
    /// compares against and a registry reference for attaching the metatable on push.
    untagged: RefCell<HashMap<TypeId, UntaggedIdentity, BuildHasherDefault<TypeIdHasher>>>,
    /// The extension planner's direct members by plan slot, collected during registration and
    /// published once into `slot_table`.
    direct_entries: RefCell<Vec<Option<crate::bind::MemberEntry>>>,
    /// The owner of each packed scalar kind this VM knows, by kind number (index 0 unused):
    /// the type alone on the hot path, the names beside it for messages.
    packed_owners: [Cell<Option<TypeId>>; 16],
    packed_names: [Cell<&'static str>; 16],
    /// The boxed carrier's interning table and each light tag's metatable, as registry
    /// references, and the metatables' identities, which recognise a boxed packed scalar.
    #[cfg(l3i_carrier = "boxed")]
    boxed_intern: Cell<std::ffi::c_int>,
    #[cfg(l3i_carrier = "boxed")]
    boxed_metatables: [Cell<(std::ffi::c_int, *const std::ffi::c_void)>; 32],
    /// The bytecode type the compiler gives each Rust type named in this runtime's userdata
    /// type list (`TAGGED_USERDATA_BASE + index`), for native lowering hooks.
    #[cfg(feature = "jit")]
    userdata_types: RefCell<HashMap<TypeId, u8, BuildHasherDefault<TypeIdHasher>>>,
    /// The typed direct fields registered here, which native code reads itself.
    #[cfg(feature = "jit")]
    native_fields: RefCell<Vec<(TypeId, Box<str>, crate::native_code::typed_fields::NativeRead)>>,
    /// The memory category initialization work (sandboxes, templates) is charged to.
    initialization_category: MemoryCategory,
    /// The registry reference of the protected-call thunk (`raw::protect`), made once at build.
    protected_thunk: Cell<c_int>,
    /// Live resources [`crate::Runtime::shutdown`] closes: writers whose buffers must reach the
    /// disk before a host exits without dropping the VM. Pruned of dead entries as it grows.
    resources: RefCell<Vec<Weak<dyn Resource>>>,
    /// The native code generator, when the runtime was built with one. It lives here, with the
    /// VM, so template loading needs only a thread of the VM; the block is a `Runtime` field and
    /// drops after `lua_close`, as Luau requires for shared code contexts.
    #[cfg(feature = "jit")]
    native_code: std::cell::OnceCell<crate::native_code::NativeCodeGen>,
}

/// One row of the dispatch path's slot table. Padded to 32 bytes so a row never straddles a
/// cache line: a hit reads one line, and a type's neighbouring members share it.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(crate) struct SlotRow {
    pub(crate) key: u64,
    pub(crate) entry: Option<crate::bind::MemberEntry>,
}

/// An untagged type's registered metatable, as cached at registration.
#[derive(Clone, Copy)]
pub(crate) struct UntaggedIdentity {
    /// `lua_topointer` of the metatable; `lua_getmetatablepointer` on a receiver compares equal
    /// only for userdata created with it.
    pub(crate) pointer: *const c_void,
    /// A registry reference to the metatable, for `lua_getref`.
    pub(crate) reference: c_int,
}

/// `TypeId` already is a hash: its `Hash` impl writes one `u64`, which this hasher passes
/// through so a lookup costs a mask and a compare.
#[derive(Default)]
pub(crate) struct TypeIdHasher(u64);

impl Hasher for TypeIdHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.0 = self.0.rotate_left(5) ^ u64::from_le_bytes(word);
        }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// The host's tag assignments for one VM. `by_tag` answers the hot-path question ("is the
/// userdata at this slot a `T`?") with an array read and a `TypeId` compare; `by_type` answers
/// the registration and push question ("which tag does `T` have here?").
pub(crate) struct TagPlan {
    by_tag: Vec<Cell<Option<TypeId>>>,
    by_type: RefCell<HashMap<TypeId, RuntimeTag>>,
}

impl TagPlan {
    fn new() -> TagPlan {
        TagPlan { by_tag: (0..TAG_LIMIT).map(|_| Cell::new(None)).collect(), by_type: RefCell::new(HashMap::new()) }
    }
}

impl Shared {
    pub(crate) fn new(limits: Limits, profiler: bool, initialization_category: MemoryCategory) -> Shared {
        Shared {
            limits: Cell::new(limits),
            memory: super::allocator::MemoryAccount::new(limits.memory_bytes),
            profiler,
            initialization_category,
            protected_thunk: Cell::new(ffi::LUA_NOREF),
            resources: RefCell::new(Vec::new()),
            #[cfg(feature = "jit")]
            native_code: std::cell::OnceCell::new(),
            active_calls: RefCell::new(Vec::new()),
            deadline: Cell::new(None),
            expired: Cell::new(None),
            safepoints_until_poll: Cell::new(0),
            stats: RefCell::new(CallStats::default()),
            sampled_context: Cell::new(None),
            safepoints_until_sample: Cell::new(0),
            samples: RefCell::new(Samples::default()),
            stats_frame: Cell::new(0),
            lifetime: RefCell::new(Some(Rc::new(()))),
            atoms: RefCell::new(None),
            tags: TagPlan::new(),
            hooks: crate::debug::HookSlot::new(),
            embedder_gc: RefCell::new(None),
            direct_plan: std::cell::OnceCell::new(),
            require_navigator: RefCell::new(None),
            require_modules: RefCell::new(Vec::new()),
            untagged: RefCell::new(HashMap::default()),
            direct_entries: RefCell::new(Vec::new()),
            packed_owners: std::array::from_fn(|_| Cell::new(None)),
            packed_names: std::array::from_fn(|_| Cell::new("")),
            #[cfg(l3i_carrier = "boxed")]
            boxed_intern: Cell::new(crate::raw::ffi::LUA_NOREF),
            #[cfg(l3i_carrier = "boxed")]
            boxed_metatables: std::array::from_fn(|_| Cell::new((crate::raw::ffi::LUA_NOREF, std::ptr::null()))),
            slot_table: std::cell::OnceCell::new(),
            #[cfg(feature = "jit")]
            userdata_types: RefCell::new(HashMap::default()),
            #[cfg(feature = "jit")]
            native_fields: RefCell::new(Vec::new()),
        }
    }

    /// The registered owner of packed `kind`, if any: the hot check, one load and a compare.
    #[inline(always)]
    pub(crate) fn packed_owner(&self, kind: u8) -> Option<TypeId> {
        self.packed_owners.get(usize::from(kind)).and_then(Cell::get)
    }

    /// The registered owner's name, for messages.
    #[cold]
    pub(crate) fn packed_owner_name(&self, kind: u8) -> Option<&'static str> {
        self.packed_owner(kind).map(|_| self.packed_names[usize::from(kind)].get())
    }

    /// The boxed carrier's interning table (a registry reference), or `LUA_NOREF`.
    #[cfg(l3i_carrier = "boxed")]
    pub(crate) fn boxed_intern(&self) -> std::ffi::c_int {
        self.boxed_intern.get()
    }

    #[cfg(l3i_carrier = "boxed")]
    pub(crate) fn set_boxed_intern(&self, reference: std::ffi::c_int) {
        self.boxed_intern.set(reference);
    }

    /// The registry reference of light tag `tag`'s boxed metatable, or `LUA_NOREF`.
    #[cfg(l3i_carrier = "boxed")]
    pub(crate) fn boxed_metatable_ref(&self, tag: u8) -> std::ffi::c_int {
        self.boxed_metatables
            .get(usize::from(tag.wrapping_sub(crate::packed::carrier::NIBBLE_TAG_BASE)))
            .map_or(crate::raw::ffi::LUA_NOREF, |cell| cell.get().0)
    }

    /// The identity of light tag `tag`'s boxed metatable, or null.
    #[cfg(l3i_carrier = "boxed")]
    #[inline]
    pub(crate) fn boxed_metatable(&self, tag: u8) -> *const std::ffi::c_void {
        self.boxed_metatables
            .get(usize::from(tag.wrapping_sub(crate::packed::carrier::NIBBLE_TAG_BASE)))
            .map_or(std::ptr::null(), |cell| cell.get().1)
    }

    #[cfg(l3i_carrier = "boxed")]
    pub(crate) fn set_boxed_metatable(&self, tag: u8, reference: std::ffi::c_int, identity: *const std::ffi::c_void) {
        self.boxed_metatables[usize::from(tag - crate::packed::carrier::NIBBLE_TAG_BASE)].set((reference, identity));
    }

    /// Registers `kind`'s owner; registering the same type again is a no-op, another type on
    /// the same number is refused. Returns whether this registration was the first, when the
    /// caller names the kind's light tag.
    pub(crate) fn register_packed_kind(&self, kind: crate::packed::PackedKind) -> crate::error::Result<bool> {
        kind.validate()?;
        let index = usize::from(kind.kind);
        match self.packed_owners[index].get() {
            Some(existing) if existing == kind.type_id => Ok(false),
            Some(_) => Err(crate::error::Error::logic(format!(
                "packed kind {} is already registered to {} in this runtime; {} cannot take it",
                kind.kind,
                self.packed_names[index].get(),
                kind.name
            ))),
            None => {
                self.packed_owners[index].set(Some(kind.type_id));
                self.packed_names[index].set(kind.name);
                Ok(true)
            }
        }
    }

    /// Records a live resource for [`Shared::close_resources`]. Dead entries go once the list has
    /// doubled since the last sweep, so registering stays amortized O(1).
    #[cfg(any(feature = "fs", feature = "process"))]
    pub(crate) fn register_resource(&self, resource: Weak<dyn Resource>) {
        let mut resources = self.resources.borrow_mut();
        if resources.len() == resources.capacity() {
            resources.retain(|resource| resource.strong_count() > 0);
        }
        resources.push(resource);
    }

    /// Closes every live registered resource, flushing what it buffers.
    pub(crate) fn close_resources(&self) {
        let resources = std::mem::take(&mut *self.resources.borrow_mut());
        for resource in resources.iter().filter_map(Weak::upgrade) {
            resource.close_for_shutdown();
        }
    }

    /// The protected-call thunk's registry reference, `LUA_NOREF` before build installs it.
    pub(crate) fn protected_thunk(&self) -> c_int {
        self.protected_thunk.get()
    }

    pub(crate) fn set_protected_thunk(&self, reference: c_int) {
        self.protected_thunk.set(reference);
    }

    /// The compiler's bytecode type for the Rust type `id`, if it was named to the compiler.
    pub(crate) fn initialization_category(&self) -> MemoryCategory {
        self.initialization_category
    }

    #[cfg(feature = "jit")]
    pub(crate) fn native_code(&self) -> Option<&crate::native_code::NativeCodeGen> {
        self.native_code.get()
    }

    /// Installs the generator; once, at build time.
    #[cfg(feature = "jit")]
    pub(crate) fn set_native_code(&self, generator: crate::native_code::NativeCodeGen) {
        assert!(self.native_code.set(generator).is_ok(), "the native code generator is installed once");
    }

    #[cfg(feature = "jit")]
    pub(crate) fn userdata_type_of(&self, id: TypeId) -> Option<u8> {
        self.userdata_types.borrow().get(&id).copied()
    }

    /// Records that `id` is the compiler's userdata type `bytecode_type` in this runtime.
    #[cfg(feature = "jit")]
    pub(crate) fn set_userdata_type(&self, id: TypeId, bytecode_type: u8) {
        self.userdata_types.borrow_mut().insert(id, bytecode_type);
    }

    /// How native code reads field `name` of `T`, or `None` for a field it calls the handler for.
    /// Replaces what an earlier registration said, as Luau replaces the handler.
    #[cfg(feature = "jit")]
    pub(crate) fn set_native_field<T: crate::userdata::Userdata>(
        &self,
        name: &str,
        read: Option<crate::native_code::typed_fields::NativeRead>,
    ) {
        let owner = TypeId::of::<T>();
        let mut fields = self.native_fields.borrow_mut();
        fields.retain(|(of, field, _)| *of != owner || &**field != name);
        fields.extend(read.map(|read| (owner, name.into(), read)));
    }

    /// The typed field `name` of the type the compiler calls `userdata_type`, and that type's tag.
    #[cfg(feature = "jit")]
    pub(crate) fn native_field(
        &self,
        userdata_type: u8,
        name: &str,
    ) -> Option<(RuntimeTag, crate::native_code::typed_fields::NativeRead)> {
        let fields = self.native_fields.borrow();
        let (owner, _, read) = fields
            .iter()
            .find(|(owner, field, _)| &**field == name && self.userdata_type_of(*owner) == Some(userdata_type))?;
        Some((self.tag_of_type(*owner)?, *read))
    }

    pub(crate) fn require_modules(&self) -> &RefCell<Vec<String>> {
        &self.require_modules
    }

    pub(crate) fn require_navigator(&self) -> &crate::require::NavigatorSlot {
        &self.require_navigator
    }

    pub(crate) fn direct_plan(&self) -> &crate::direct::plan::DirectPlanSlot {
        &self.direct_plan
    }

    pub(crate) fn embedder_gc(&self) -> &crate::memory::EmbedderGcSlot {
        &self.embedder_gc
    }

    pub(crate) fn hooks(&self) -> &crate::debug::HookSlot {
        &self.hooks
    }

    /// Records the member the planned direct `slot` runs.
    pub(crate) fn set_direct_entry(&self, slot: u16, entry: crate::bind::MemberEntry) {
        let mut entries = self.direct_entries.borrow_mut();
        let index = usize::from(slot);
        if entries.len() <= index {
            entries.resize(index + 1, None);
        }
        entries[index] = Some(entry);
    }

    /// Freezes the recorded entries, fused with the published plan's slot keys, into
    /// [`Self::slot_table`] (once per VM).
    pub(crate) fn publish_direct_entries(&self) {
        let entries = std::mem::take(&mut *self.direct_entries.borrow_mut());
        let rows: Vec<SlotRow> = entries
            .iter()
            .enumerate()
            .map(|(slot, entry)| SlotRow {
                key: self.direct_plan.get().map_or(crate::direct::plan::NO_KEY, |plan| plan.slot_key_of(slot)),
                entry: *entry,
            })
            .collect();
        let _ = self.slot_table.set(rows.into_boxed_slice());
    }

    /// The fused slot table, once published.
    #[inline(always)]
    pub(crate) fn slot_table(&self) -> Option<&[SlotRow]> {
        self.slot_table.get().map(|rows| &**rows)
    }

    /// The registered untagged metatable of the Rust type `id`, if any.
    #[inline]
    pub(crate) fn untagged_identity(&self, id: TypeId) -> Option<UntaggedIdentity> {
        self.untagged.borrow().get(&id).copied()
    }

    /// Records `id`'s registered untagged metatable; registration has rejected duplicates.
    pub(crate) fn set_untagged_identity(&self, id: TypeId, identity: UntaggedIdentity) {
        self.untagged.borrow_mut().insert(id, identity);
    }

    /// The tag this VM assigned to the Rust type `id`, if any.
    pub(crate) fn tag_of_type(&self, id: TypeId) -> Option<RuntimeTag> {
        self.tags.by_type.borrow().get(&id).copied()
    }

    /// The Rust type this VM assigned to `tag`, if any. Out-of-range tags have none.
    #[inline]
    pub(crate) fn type_of_tag(&self, tag: c_int) -> Option<TypeId> {
        usize::try_from(tag).ok().and_then(|tag| self.tags.by_tag.get(tag)).and_then(Cell::get)
    }

    /// Records `tag -> id`; the caller has checked the range and both directions for conflicts.
    pub(crate) fn assign_tag(&self, id: TypeId, tag: RuntimeTag) {
        self.tags.by_tag[usize::from(tag)].set(Some(id));
        self.tags.by_type.borrow_mut().insert(id, tag);
    }

    /// The installed catalogue; `None` while a (re)installation is in progress, so `useratom`
    /// never panics on a busy cell.
    pub(crate) fn atom_catalogue(&self) -> Option<Rc<AtomCatalogue>> {
        self.atoms.try_borrow().ok().and_then(|atoms| atoms.clone())
    }

    pub(crate) fn set_atom_catalogue(&self, catalogue: Rc<AtomCatalogue>) {
        *self.atoms.borrow_mut() = Some(catalogue);
    }

    pub(crate) fn clear_atom_catalogue(&self) {
        self.atoms.borrow_mut().take();
    }

    /// A weak handle that stays alive exactly as long as the VM does.
    pub(crate) fn lifetime(&self) -> Weak<()> {
        self.lifetime.borrow().as_ref().map_or_else(Weak::new, Rc::downgrade)
    }

    /// Ends the VM lifetime; every `Weak` handed out is dead from here on.
    pub(crate) fn end_lifetime(&self) {
        self.lifetime.borrow_mut().take();
    }

    pub(crate) fn sampled_context(&self) -> Option<u64> {
        self.sampled_context.get()
    }

    /// Selects the context to sample, clearing earlier samples (`setSampledScript`).
    pub(crate) fn set_sampled_context(&self, context: Option<u64>) {
        if context == self.sampled_context.get() {
            return;
        }
        self.sampled_context.set(context);
        *self.samples.borrow_mut() = Samples::default();
        self.safepoints_until_sample.set(0);
    }

    pub(crate) fn samples(&self) -> Samples {
        self.samples.borrow().clone()
    }

    pub(crate) fn stats_frame(&self) -> &Cell<u64> {
        &self.stats_frame
    }

    pub(crate) fn profiler_enabled(&self) -> bool {
        self.profiler
    }

    pub(crate) fn limits(&self) -> Limits {
        self.limits.get()
    }

    pub(crate) fn set_limits(&self, limits: Limits) {
        self.limits.set(limits);
        self.memory.set_limit(limits.memory_bytes);
    }

    pub(crate) fn memory(&self) -> &super::allocator::MemoryAccount {
        &self.memory
    }

    /// True when an execution time limit is set, so host calls need a scope to arm it. (The
    /// memory limit needs none: the allocator enforces it everywhere.)
    pub(crate) fn has_limits(&self) -> bool {
        !self.limits.get().execution_time.is_zero()
    }

    pub(crate) fn needs_interrupt(&self) -> bool {
        self.has_limits() || self.sampled_context.get().is_some()
    }

    pub(crate) fn stats(&self) -> CallStats {
        self.stats.borrow().clone()
    }

    pub(crate) fn active_calls(&self) -> &RefCell<Vec<ActiveCall>> {
        &self.active_calls
    }

    pub(crate) fn deadline(&self) -> &Cell<Option<Deadline>> {
        &self.deadline
    }

    pub(crate) fn reset_watchdog_poll(&self) {
        self.safepoints_until_poll.set(0);
    }

    /// True once the armed deadline has run out: the call it bounds is being stopped.
    pub(crate) fn time_limit_hit(&self) -> bool {
        match (self.expired.get(), self.deadline.get()) {
            (Some(expired), Some(deadline)) => expired == deadline.end,
            _ => false,
        }
    }

    /// Records the armed deadline as run out when it has passed.
    pub(crate) fn expire_if_due(&self) {
        if let Some(deadline) = self.deadline.get()
            && Instant::now() >= deadline.end
        {
            self.expired.set(Some(deadline.end));
        }
    }

    /// Forgets an expiry once no deadline is armed any more.
    pub(crate) fn clear_expired_if_disarmed(&self) {
        if self.deadline.get().is_none() {
            self.expired.set(None);
        }
    }

    /// Records a measured call; returns true when this call should sample its own overhead.
    pub(crate) fn add_call_time(&self, context: u64, self_ms: f64) -> bool {
        let mut stats = self.stats.borrow_mut();
        stats.total_script_ms += self_ms;
        *stats.time_by_context_ms.entry(context).or_insert(0.0) += self_ms;
        stats.timed_calls += 1;
        stats.timed_calls.is_multiple_of(TIMED_CALLS_PER_OVERHEAD_SAMPLE)
    }

    pub(crate) fn add_overhead_sample(&self, elapsed: Duration) {
        let mut stats = self.stats.borrow_mut();
        stats.overhead_samples += 1;
        stats.overhead_total_ms += elapsed.as_secs_f64() * 1000.0;
    }

    pub(crate) fn add_allocation_activity(&self, context: u64, bytes: u64) {
        *self.stats.borrow_mut().allocation_by_context.entry(context).or_insert(0) += bytes;
    }
}

/// Per-Lua-thread bookkeeping, stored in the thread's `lua_setthreaddata` slot (the host's own
/// thread data lives inside it, see [`crate::thread::Thread::set_data`]). Created by the
/// runtime's `userthread` callback for every thread of the VM and for the main thread at build.
pub(crate) struct ThreadRecord {
    /// Live `Stack` handles on this thread (root and native-call).
    alive_stacks: Cell<u32>,
    /// Host-to-Lua transitions in progress on this thread (`LuaCall` guards).
    lua_calls: Cell<u32>,
    /// The host's thread data.
    pub(crate) host_data: Cell<*mut c_void>,
}

impl ThreadRecord {
    fn new() -> ThreadRecord {
        ThreadRecord { alive_stacks: Cell::new(0), lua_calls: Cell::new(0), host_data: Cell::new(std::ptr::null_mut()) }
    }

    /// Registers a live `Stack` on this thread. A root stack is admitted only when every stack
    /// alive on the thread is suspended inside a Lua call (one call per stack): then no frame of
    /// theirs can be touched until the call returns, so a fresh root cannot alias them.
    /// Native-call stacks arise only from Luau calling into Rust, which implies the same.
    pub(crate) fn register_stack(&self, root: bool) {
        if root {
            assert!(
                self.alive_stacks.get() == self.lua_calls.get(),
                "a root stack for this Lua thread is already alive; open frames from it instead"
            );
        }
        self.alive_stacks.set(self.alive_stacks.get() + 1);
    }

    pub(crate) fn unregister_stack(&self) {
        self.alive_stacks.set(self.alive_stacks.get() - 1);
    }
}

/// The record of `state`'s thread, or `None` for a thread no `Runtime` manages.
///
/// # Safety
/// `state` is a live thread.
pub(crate) unsafe fn thread_record<'a>(state: *mut ffi::lua_State) -> Option<&'a ThreadRecord> {
    // SAFETY: the slot holds a record installed by `attach_thread_record` for the thread's life.
    unsafe { ffi::lua_getthreaddata(state).cast_const().cast::<ThreadRecord>().as_ref() }
}

/// Gives `state` a fresh record. Called from the `userthread` callback and for the main thread.
///
/// # Safety
/// `state` is a live thread with no record yet.
pub(crate) unsafe fn attach_thread_record(state: *mut ffi::lua_State) {
    let record = Box::into_raw(Box::new(ThreadRecord::new()));
    unsafe { ffi::lua_setthreaddata(state, record.cast()) };
}

/// Frees `state`'s record, if any. Called when Luau destroys a coroutine thread, and for the
/// main thread by `Runtime::drop` just before `lua_close` (the record must not outlive the
/// stacks that reference it, and `lua_close` must not run the callback on a freed record).
///
/// # Safety
/// `state` is the thread being destroyed; nothing uses its record afterwards.
pub(crate) unsafe fn detach_thread_record(state: *mut ffi::lua_State) {
    unsafe {
        let record = ffi::lua_getthreaddata(state).cast::<ThreadRecord>();
        if !record.is_null() {
            ffi::lua_setthreaddata(state, std::ptr::null_mut());
            drop(Box::from_raw(record));
        }
    }
}

/// Marks one host-to-Lua transition (`lua_call`/`lua_pcall`/`lua_resume`) on `state`'s thread
/// for as long as the guard lives. A no-op on threads no `Runtime` manages.
pub(crate) struct LuaCall(*const ThreadRecord);

impl LuaCall {
    /// # Safety
    /// `state` is a live thread.
    pub(crate) unsafe fn enter(state: *mut ffi::lua_State) -> LuaCall {
        // SAFETY: forwarded contract.
        let record = unsafe { thread_record(state) };
        if let Some(record) = record {
            record.lua_calls.set(record.lua_calls.get() + 1);
        }
        LuaCall(record.map_or(std::ptr::null(), |record| record as *const ThreadRecord))
    }
}

impl Drop for LuaCall {
    fn drop(&mut self) {
        // SAFETY: null or a record that outlives the guarded call on its own thread.
        if let Some(record) = unsafe { self.0.as_ref() } {
            record.lua_calls.set(record.lua_calls.get() - 1);
        }
    }
}

/// Runs one host-to-Lua transition on `state` (`body` is the `lua_pcall` or `lua_resume` and
/// whatever reads its outcome). The transition is marked on the thread's record, and when a
/// limit is set and no call scope is active an implicit `HostInterface` scope opens around it,
/// so the runtime's limits hold for every way into Luau, not only the calls a host scoped
/// itself. `body` runs inside the scope: a failure it classifies still sees the deadline that
/// stopped it.
///
/// # Safety
/// `state` is a live thread.
pub(crate) unsafe fn host_transition<R>(state: *mut ffi::lua_State, body: impl FnOnce() -> R) -> R {
    // SAFETY: forwarded contract; the block outlives the VM, so it outlives this call.
    let shared = unsafe { shared_of(state).as_ref() };
    if let Some(shared) = shared {
        // A refusal before this transition was caught or reported already.
        shared.memory.forget_refusal();
    }
    let _scope = shared.filter(|shared| shared.has_limits() && shared.active_calls.borrow().is_empty()).map(|shared| {
        // SAFETY: the main thread of a live VM.
        let main = unsafe { ffi::lua_mainthread(state) };
        super::call_scope::open_scope(
            shared,
            main,
            super::call_scope::CallContext::HOST,
            super::call_scope::CallKind::HostInterface,
        )
    });
    // SAFETY: forwarded contract.
    let _lua_call = unsafe { LuaCall::enter(state) };
    body()
}

/// `error`, from a call that ended with `status`, as the host should see it: a script the
/// watchdog is stopping failed because of the time limit, and an out-of-memory failure after the
/// allocator refused a growth is the memory limit, whatever the error object says, so the host
/// can tell a limit from a script error.
///
/// # Safety
/// `state` is a live thread; call it inside the [`host_transition`] that failed.
pub(crate) unsafe fn classify_failure(
    state: *mut ffi::lua_State,
    status: c_int,
    error: crate::error::Error,
) -> crate::error::Error {
    use crate::error::Error;
    // SAFETY: forwarded contract.
    let Some(shared) = (unsafe { shared_of(state).as_ref() }) else { return error };
    if status == ffi::LUA_ERRMEM && shared.memory.refused() {
        shared.memory.forget_refusal();
        return Error::MemoryLimit("Lua memory limit exceeded".to_owned());
    }
    match error {
        Error::Runtime(message) if shared.time_limit_hit() => Error::ExecutionTimeLimit(message),
        other => other,
    }
}

/// The `Shared` block of the VM that owns `state`, or null when the VM was not created by a
/// [`crate::Runtime`].
///
/// # Safety
/// `state` is a live thread.
pub(crate) unsafe fn shared_of(state: *mut ffi::lua_State) -> *const Shared {
    unsafe { (*ffi::lua_callbacks(state)).userdata.cast_const().cast::<Shared>() }
}

/// Raises the execution time limit error for the deadline that ran out.
///
/// # Safety
/// Called from the interrupt at a safepoint of `state`, where raising is permitted.
unsafe fn raise_time_limit(state: *mut ffi::lua_State, deadline: Deadline) -> ! {
    let elapsed = Instant::now().duration_since(deadline.start).as_millis();
    let message = format!("Lua execution time limit exceeded after {elapsed} ms");
    // SAFETY: raising from the interrupt is how Luau's watchdog contract works; no Rust value
    // that must drop is live here once `message` is pushed.
    unsafe {
        ffi::lua_pushlstring(state, message.as_ptr().cast(), message.len());
        drop(message);
        ffi::lua_error(state)
    }
}

/// The interrupt hook (`State::interruptHook`): runs at VM safepoints (`gc == -1`) and during
/// GC (any other value, ignored so collection never charges a script's budget). Every 64th
/// safepoint it polls the deadline and raises when it has passed (the memory limit needs no
/// poll: the allocator enforces it).
/// Once the deadline has run out it raises at every safepoint until the scope that armed it
/// ends, so a script can't catch the timeout and carry on.
pub(crate) unsafe extern "C-unwind" fn interrupt(state: *mut ffi::lua_State, gc: c_int) {
    if gc != -1 {
        return;
    }
    // SAFETY: userdata is the Shared block installed at build time and outlives the VM.
    let shared = unsafe { shared_of(state) };
    if shared.is_null() {
        return;
    }
    let shared = unsafe { &*shared };
    let innermost = shared.active_calls.borrow().last().map(|call| call.context);
    let Some(innermost) = innermost else { return };

    if shared.time_limit_hit()
        && let Some(deadline) = shared.deadline.get()
    {
        // SAFETY: a safepoint of `state`.
        unsafe { raise_time_limit(state, deadline) };
    }

    if let Some(sampled) = shared.sampled_context.get() {
        let remaining = shared.safepoints_until_sample.get();
        if remaining != 0 {
            shared.safepoints_until_sample.set(remaining - 1);
        } else {
            shared.safepoints_until_sample.set(SAFEPOINTS_PER_SAMPLE - 1);
            if innermost == sampled {
                // SAFETY: the interrupt runs at a safepoint of `state`; lua_getinfo only reads.
                unsafe { sample(state, &mut shared.samples.borrow_mut()) };
            }
        }
    }

    let remaining = shared.safepoints_until_poll.get();
    if remaining != 0 {
        shared.safepoints_until_poll.set(remaining - 1);
        return;
    }
    shared.safepoints_until_poll.set(SAFEPOINTS_PER_WATCHDOG_POLL - 1);

    if let Some(deadline) = shared.deadline.get()
        && Instant::now() >= deadline.end
    {
        shared.expired.set(Some(deadline.end));
        // SAFETY: a safepoint of `state`.
        unsafe { raise_time_limit(state, deadline) };
    }
}

/// Allocation activity (`State::onAllocate`): growth is charged to the innermost active call.
/// Luau does not report every fixed GC allocation here, so this is activity, not ownership.
pub(crate) unsafe extern "C" fn on_allocate(
    state: *mut ffi::lua_State,
    _block: *mut c_void,
    old_size: usize,
    new_size: usize,
    _category: u8,
    _tt: c_int,
    _tag: c_int,
) {
    if new_size <= old_size {
        return;
    }
    let shared = unsafe { shared_of(state) };
    if shared.is_null() {
        return;
    }
    let shared = unsafe { &*shared };
    if let Ok(mut calls) = shared.active_calls.try_borrow_mut()
        && let Some(innermost) = calls.last_mut()
    {
        innermost.allocated_bytes += (new_size - old_size) as u64;
    }
}

/// One Lua frame's `sln` debug info, or `None` for native frames.
struct LuaFrameInfo {
    source: String,
    name: String,
    current_line: c_int,
    line_defined: c_int,
}

/// Reads level `level` of `state`'s call stack; `Some(None)` is a native frame, `None` is the
/// end of the stack.
///
/// # Safety
/// `state` is live; called from the host or from a safepoint of `state`.
// Outer None: no frame at `level`; inner None: the frame exists but has no source info.
#[allow(clippy::option_option)]
unsafe fn lua_frame_info(state: *mut ffi::lua_State, level: c_int, what: &CStr) -> Option<Option<LuaFrameInfo>> {
    let mut ar = std::mem::MaybeUninit::<ffi::lua_Debug>::zeroed();
    // SAFETY: lua_getinfo fills the requested fields; pointers reference ar.ssbuf or interned
    // strings that outlive the read.
    unsafe {
        if ffi::lua_getinfo(state, level, what.as_ptr(), ar.as_mut_ptr()) == 0 {
            return None;
        }
        let ar = ar.assume_init_ref();
        if ar.what.is_null() || CStr::from_ptr(ar.what).to_bytes() != b"Lua" {
            return Some(None);
        }
        let source = if ar.source.is_null() { ar.short_src } else { ar.source };
        let mut source = CStr::from_ptr(source).to_string_lossy().into_owned();
        if source.starts_with('@') || source.starts_with('=') {
            source.remove(0);
        }
        let name =
            if ar.name.is_null() { String::new() } else { CStr::from_ptr(ar.name).to_string_lossy().into_owned() };
        Some(Some(LuaFrameInfo { source, name, current_line: ar.currentline, line_defined: ar.linedefined }))
    }
}

/// Takes one sample of `state` (`State::sample`): the innermost Lua frame counts for its line,
/// every Lua function on the stack counts once for its definition.
///
/// # Safety
/// `state` is live and at a safepoint.
unsafe fn sample(state: *mut ffi::lua_State, samples: &mut Samples) {
    let mut innermost = true;
    let mut counted: Vec<String> = Vec::new();
    for level in 0..SAMPLE_MAX_DEPTH {
        let Some(frame) = (unsafe { lua_frame_info(state, level, c"sln") }) else { break };
        let Some(frame) = frame else { continue };
        if innermost {
            let line = samples.lines.entry(format!("{}:{}", frame.source, frame.current_line)).or_default();
            if line.function.is_empty() {
                line.function.clone_from(&frame.name);
            }
            line.samples += 1;
            innermost = false;
        }
        let key = format!("{}:{}", frame.source, frame.line_defined);
        if counted.contains(&key) {
            continue;
        }
        let function = samples.functions.entry(key.clone()).or_default();
        if function.function.is_empty() {
            function.function = frame.name;
        }
        function.samples += 1;
        counted.push(key);
    }
    if !innermost {
        samples.count += 1;
    }
}

/// `source:line` of the innermost Lua frame on `state`, or empty.
pub(crate) fn caller_location(state: *mut ffi::lua_State) -> String {
    let mut level = 0;
    // SAFETY: the host or a bound function calls this on a live thread.
    while let Some(frame) = unsafe { lua_frame_info(state, level, c"sl") } {
        if let Some(frame) = frame {
            return format!("{}:{}", frame.source, frame.current_line);
        }
        level += 1;
    }
    String::new()
}
