//! Sealed environments: what L3i guarantees every script about its globals.
//!
//! A script never changes a global binding, a Luau library, or a function's environment. The host
//! fills an environment first; the first chunk loaded into it seals it, and from then on:
//!
//! - The environment table is frozen, and so is every table on its metatable chain. A chain has no
//!   `__newindex`, an `__index` on it is a table, never a function, and none of its tables is weak
//!   (`__mode`: the collector clears a weak table's entries, frozen or not). So reading a global
//!   runs no code, a missing one reads `nil`, and assigning one, new or not, raises.
//! - A name of one of Luau's libraries (`math`, `string`, ...) reads `nil` or a frozen table whose
//!   lookups run no code: Luau's own library, frozen here, or a read-only view of it
//!   ([`crate::readonly`]), whose backing is frozen here. The string and vector metatables are
//!   frozen too.
//! - There is no `setfenv`, and `getfenv` returns the environment without marking it unsafe: it cannot
//!   change, so Luau's fast paths stay on.
//!
//! An environment that cannot be sealed this way is refused: the load fails, and nothing is frozen
//! or replaced ([`seal`] checks everything before it changes anything). A binding is immutable;
//! what it refers to is not, unless it is one of Luau's libraries: a host's table stays as writable
//! as the host made it.
//!
//! The host is held to the seal too. A table it froze stays frozen: the registry keeps the set of
//! them ([`is_sealed_table`]), and the host's ways around a frozen table refuse one in it
//! ([`crate::readonly::set_read_only_field`], [`crate::Runtime::install_vector_buffer_writer`]). A
//! read-only package of the host's own, not on a lookup chain, stays the host's to change.
//!
//! The dialect's lowering relies on this: a global, or a member of a Luau library, reads the same
//! value at any point of a statement and reads it without effects, so it may read it after the
//! statement's arguments (see `csrc/surface_constructs.cpp`, `inert`). Bytecode compiled by
//! L3i assumes it runs in a sealed environment.

use std::ffi::{CStr, c_int};

use crate::error::Result;
use crate::raw::ffi;
use crate::stack::Frame;

/// Seals the globals of `frame`'s thread, as a chunk loaded there without an environment uses,
/// and returns the libraries they hold as tables.
///
/// # Errors
/// The environment cannot be sealed, or memory ran out.
pub(crate) fn seal_globals(frame: &Frame<'_>) -> Result<Libraries> {
    let mut held = Libraries::default();
    // SAFETY: the body pushes one value, seals it and pops it; `raising` protects it at host level
    // and inside a Lua call lets it raise to that call's `pcall`.
    unsafe {
        frame.raising(0, 0, |state| {
            ffi::lua_pushvalue(state, ffi::LUA_GLOBALSINDEX);
            held = seal(state, -1);
            ffi::lua_pop(state, 1);
            0
        })?;
    }
    Ok(held)
}

/// Seals the table on top of `frame`, pops it, and returns the libraries it holds as tables.
///
/// # Errors
/// The environment cannot be sealed, or memory ran out.
pub(crate) fn seal_top(frame: &Frame<'_>) -> Result<Libraries> {
    frame.require_value("seal an environment")?;
    let mut held = Libraries::default();
    // SAFETY: as `seal_globals`, with the operand on top: consumed by the body.
    unsafe {
        frame.raising(1, 0, |state| {
            if !ffi::lua_istable(state, -1) {
                ffi::luaL_errorL(state, c"an environment must be a table".as_ptr());
            }
            held = seal(state, -1);
            ffi::lua_pop(state, 1);
            0
        })?;
    }
    Ok(held)
}

/// The globals Luau's libraries are installed as ([`crate::libraries::Library`]).
const LIBRARIES: [&CStr; 11] =
    [c"coroutine", c"table", c"os", c"string", c"bit32", c"buffer", c"utf8", c"math", c"debug", c"vector", c"class"];

/// Which of Luau's libraries ([`LIBRARIES`]) a sealed environment holds as tables, one bit each
/// in that order. The compiler takes a member of one as stable (`csrc/surface_frontend.h`,
/// `Bindings`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Libraries(u16);

impl Libraries {
    /// Luau's standard libraries, every one but `class`: what a runtime holds by default, and
    /// what bytecode compiled for no runtime assumes.
    pub(crate) const STANDARD: Libraries = Libraries((1 << (LIBRARIES.len() - 1)) - 1);

    /// Whether these include every one of `other`.
    pub(crate) fn holds(self, other: Libraries) -> bool {
        self.0 & other.0 == other.0
    }

    /// One bit each, in [`LIBRARIES`] order, which `csrc/surface_frontend.h` (`libraryNames`)
    /// follows.
    pub(crate) fn bits(self) -> std::ffi::c_uint {
        std::ffi::c_uint::from(self.0)
    }

    /// The libraries `bits` names, as [`Libraries::bits`] wrote them; `None` where a bit names
    /// no library.
    pub(crate) fn from_bits(bits: std::ffi::c_uint) -> Option<Libraries> {
        u16::try_from(bits).ok().filter(|bits| bits >> LIBRARIES.len() == 0).map(Libraries)
    }
}

/// How deep a metatable chain may be: deeper is refused rather than walked.
const CHAIN_LIMIT: usize = 16;

/// Stack room the seal takes at most: two slots a library, the two builtin metatables, the
/// commit's keys, closure and set, and a chain walk's temporaries.
const STACK_NEEDED: c_int = 2 * LIBRARIES.len() as c_int + 2 + 4 + 2 * CHAIN_LIMIT as c_int + 8;

/// The registry's weak-keyed set of every table a seal froze: [`is_sealed_table`].
static SEALED_KEY: u8 = 0;

/// Seals the environment at `env` (an absolute index of a table) on `state`, as the module
/// documentation describes, and returns the libraries it holds as tables. Idempotent, and cheap
/// once sealed: raw reads and no allocation.
///
/// It runs in three passes, so that a refused environment is left as it was:
///
/// 1. **Check** reads the environment's chain, each library's and each view backing's, and
///    raises where one cannot be sealed. Nothing changes.
/// 2. **Prepare** allocates what the commit needs: the replacement `getfenv`, and an entry, marked
///    prepared, for every table it will freeze in the registry's sealed set. Out of memory here
///    freezes nothing; a table already entered stays entered, [`is_sealed_table`] refuses host
///    writes to it until the next load seals it, and [`is_committed`] still says it is not sealed.
/// 3. **Commit** freezes the tables, marks each committed, and replaces `getfenv` and `setfenv` in
///    place. It allocates nothing and cannot raise: every key it writes is present, and every
///    string it uses is held on the stack or fixed by Luau.
///
/// # Safety
/// `state` is live, inside a protected call or a Lua call: the first two passes raise
/// `luaL_errorL` when the environment cannot be sealed, and on out of memory.
pub(crate) unsafe fn seal(state: *mut ffi::lua_State, env: c_int) -> Libraries {
    unsafe {
        let top = ffi::lua_gettop(state);
        let env = ffi::lua_absindex(state, env);
        ffi::l3i_checkstack(state, STACK_NEEDED, c"sealing an environment".as_ptr());
        let held = check_and_hold(state, env, CHAIN_LIMIT);
        // Prepare. The keys the commit writes, held so that it creates no string.
        let getfenv_key = push_string(state, c"getfenv");
        let setfenv_key = push_string(state, c"setfenv");
        let mut replaced = false;
        walk_chain(state, env, |table, metatable| {
            if !metatable {
                replaced |= stale_environment_functions(state, table, getfenv_key, setfenv_key) != (false, false);
            }
        });
        if replaced {
            ffi::lua_pushcclosure(state, sealed_getfenv, c"getfenv".as_ptr(), 0);
        } else {
            ffi::lua_pushnil(state);
        }
        let getfenv = ffi::lua_gettop(state);
        crate::readonly::push_weak_registry_table(state, std::ptr::from_ref(&SEALED_KEY).cast_mut().cast(), c"k");
        let sealed = ffi::lua_gettop(state);
        held.each_table(state, env, |table| mark(state, sealed, table));
        // Commit: nothing below allocates or raises.
        held.each_table(state, env, |table| {
            ffi::lua_setreadonly(state, table, 1);
            commit_mark(state, sealed, table);
        });
        walk_chain(state, env, |table, metatable| {
            if !metatable {
                replace_environment_functions(state, table, getfenv, getfenv_key, setfenv_key);
            }
        });
        let libraries = held.libraries(state);
        ffi::lua_settop(state, top);
        libraries
    }
}

/// Checks that the environment at `env` can be sealed with `reserved` levels to spare on its
/// chain (a thread's globals proxy takes one), raising where it cannot, and changes nothing.
///
/// # Safety
/// As [`seal`].
pub(crate) unsafe fn check(state: *mut ffi::lua_State, env: c_int, reserved: usize) {
    unsafe {
        let top = ffi::lua_gettop(state);
        let env = ffi::lua_absindex(state, env);
        ffi::l3i_checkstack(state, STACK_NEEDED, c"sealing an environment".as_ptr());
        check_and_hold(state, env, CHAIN_LIMIT - reserved);
        ffi::lua_settop(state, top);
    }
}

/// Whether a seal froze, or is about to freeze, the table at `index`: such a table stays frozen,
/// for the host too. A table a seal prepared but did not commit (it ran out of memory) counts, so
/// a host write is refused until the next load seals it. Uses no stack and allocates nothing.
///
/// # Safety
/// `state` is live and `index` a valid index on it.
pub(crate) unsafe fn is_sealed_table(state: *mut ffi::lua_State, index: c_int) -> bool {
    unsafe { ffi::l3i_seal_state(state, index, std::ptr::from_ref(&SEALED_KEY).cast_mut().cast()) != 0 }
}

/// Whether a seal committed the table at `index`: it is frozen, and its chain with it.
///
/// # Safety
/// As [`is_sealed_table`].
pub(crate) unsafe fn is_committed(state: *mut ffi::lua_State, index: c_int) -> bool {
    unsafe { ffi::l3i_seal_state(state, index, std::ptr::from_ref(&SEALED_KEY).cast_mut().cast()) == 2 }
}

/// Records the frozen table at `index` as sealed, for good: [`is_sealed_table`] answers true, so
/// the host can no longer thaw it or set a field of it. Export inlining pins what a copy's global
/// paths read through once it has checked them ([`crate::exports`]).
///
/// # Safety
/// `state` is live inside a protected call with room for three values; `index` is valid.
pub(crate) unsafe fn pin(state: *mut ffi::lua_State, index: c_int) {
    unsafe {
        let index = ffi::lua_absindex(state, index);
        crate::readonly::push_weak_registry_table(state, std::ptr::from_ref(&SEALED_KEY).cast_mut().cast(), c"k");
        ffi::lua_pushvalue(state, index);
        ffi::lua_pushboolean(state, 1);
        ffi::lua_rawset(state, -3);
        ffi::lua_pop(state, 1);
    }
}

/// What the check reads and the commit freezes besides the environment's own chain, held on the
/// stack from `first`: each library's value, then each one's view backing, then the string and
/// the vector metatables, a table or `nil` each.
struct Held {
    first: c_int,
}

impl Held {
    const SLOTS: c_int = 2 * LIBRARIES.len() as c_int + 2;

    /// The libraries the environment holds as tables.
    unsafe fn libraries(&self, state: *mut ffi::lua_State) -> Libraries {
        let mut bits = 0;
        for (bit, slot) in (self.first..).take(LIBRARIES.len()).enumerate() {
            // SAFETY: the caller's: the slots are on the stack.
            if unsafe { ffi::lua_istable(state, slot) } {
                bits |= 1 << bit;
            }
        }
        Libraries(bits)
    }

    /// Calls `visit` with the absolute index of every table the seal freezes: each held table's
    /// chain (the builtin metatables alone), then the environment's.
    unsafe fn each_table(&self, state: *mut ffi::lua_State, env: c_int, mut visit: impl FnMut(c_int)) {
        unsafe {
            for slot in self.first..self.first + Self::SLOTS {
                if !ffi::lua_istable(state, slot) {
                    continue;
                }
                if slot >= self.first + Self::SLOTS - 2 {
                    visit(slot);
                } else {
                    walk_chain(state, slot, |table, _| visit(table));
                }
            }
            walk_chain(state, env, |table, _| visit(table));
        }
    }
}

/// The check pass: raises where the environment at `env` cannot be sealed, and pushes the
/// [`Held`] slots.
unsafe fn check_and_hold(state: *mut ffi::lua_State, env: c_int, limit: usize) -> Held {
    unsafe {
        check_chain(state, env, limit);
        let first = ffi::lua_gettop(state) + 1;
        for name in LIBRARIES {
            ffi::lua_pushvalue(state, env);
            lookup(state, name);
            match ffi::lua_type(state, -1) {
                ffi::LUA_TNIL => {}
                ffi::LUA_TTABLE => check_chain(state, ffi::lua_gettop(state), CHAIN_LIMIT),
                _ => ffi::luaL_errorL(
                    state,
                    c"cannot seal an environment whose '%s' is not a table: it names one of Luau's libraries".as_ptr(),
                    name.as_ptr(),
                ),
            }
        }
        for library in first..first + LIBRARIES.len() as c_int {
            if ffi::lua_istable(state, library) && crate::readonly::push_backing(state, library) {
                check_chain(state, ffi::lua_gettop(state), CHAIN_LIMIT);
            } else {
                ffi::lua_pushnil(state);
            }
        }
        for builtin in [Builtin::String, Builtin::Vector] {
            if builtin.push_metatable(state) {
                ffi::lua_remove(state, -2);
            } else {
                ffi::lua_settop(state, ffi::lua_gettop(state) - 1);
                ffi::lua_pushnil(state);
            }
        }
        Held { first }
    }
}

enum Builtin {
    String,
    Vector,
}

impl Builtin {
    /// Pushes a value of the type, then its metatable and returns true; or the value alone and
    /// returns false.
    unsafe fn push_metatable(&self, state: *mut ffi::lua_State) -> bool {
        unsafe {
            match self {
                Builtin::String => ffi::lua_pushstring(state, c"".as_ptr()),
                Builtin::Vector => ffi::lua_pushvector(state, 0.0, 0.0, 0.0),
            }
            ffi::lua_getmetatable(state, -1) != 0
        }
    }
}

/// Replaces the table on top with what `name` reads through it, raw along the `__index` chain
/// that [`check_chain`] admits, without running code.
unsafe fn lookup(state: *mut ffi::lua_State, name: &CStr) {
    unsafe {
        for _ in 0..CHAIN_LIMIT {
            ffi::lua_rawgetfield(state, -1, name.as_ptr());
            if !ffi::lua_isnil(state, -1) || ffi::lua_getmetatable(state, -2) == 0 {
                ffi::lua_remove(state, -2);
                return;
            }
            // Stack: table, nil, metatable.
            ffi::lua_rawgetfield(state, -1, c"__index".as_ptr());
            if !ffi::lua_istable(state, -1) {
                ffi::lua_pop(state, 3);
                ffi::lua_pushnil(state);
                return;
            }
            ffi::lua_replace(state, -4);
            ffi::lua_pop(state, 2);
        }
        ffi::lua_pop(state, 1);
        ffi::lua_pushnil(state);
    }
}

/// Raises unless every lookup through the table at `at` and its metatable chain reads a value
/// that stays put: no `__index` function, no `__newindex`, no weak table (`__mode`, whose
/// entries the collector clears whether the table is frozen or not) and no weak metatable (which
/// could lose `__index` itself), at most `limit` levels deep. Reads only.
unsafe fn check_chain(state: *mut ffi::lua_State, at: c_int, limit: usize) {
    unsafe {
        let top = ffi::lua_gettop(state);
        ffi::lua_pushvalue(state, at);
        for _ in 0..limit {
            if ffi::lua_getmetatable(state, -1) == 0 {
                ffi::lua_settop(state, top);
                return;
            }
            if ffi::lua_rawgetfield(state, -1, c"__newindex".as_ptr()) != ffi::LUA_TNIL {
                ffi::luaL_errorL(state, c"cannot seal an environment with __newindex on its metatable chain".as_ptr());
            }
            if ffi::lua_rawgetfield(state, -2, c"__mode".as_ptr()) != ffi::LUA_TNIL {
                ffi::luaL_errorL(
                    state,
                    c"cannot seal an environment whose metatable chain holds a weak table".as_ptr(),
                );
            }
            ffi::lua_pop(state, 2);
            // Stack: table, metatable. A weak metatable could lose `__index` itself.
            if ffi::lua_getmetatable(state, -1) != 0 {
                if ffi::lua_rawgetfield(state, -1, c"__mode".as_ptr()) != ffi::LUA_TNIL {
                    ffi::luaL_errorL(
                        state,
                        c"cannot seal an environment whose metatable chain holds a weak metatable".as_ptr(),
                    );
                }
                ffi::lua_pop(state, 2);
            }
            match ffi::lua_rawgetfield(state, -1, c"__index".as_ptr()) {
                ffi::LUA_TNIL => {
                    ffi::lua_settop(state, top);
                    return;
                }
                ffi::LUA_TTABLE => {
                    ffi::lua_remove(state, -2);
                    ffi::lua_remove(state, -2);
                }
                _ => ffi::luaL_errorL(
                    state,
                    c"cannot seal an environment whose metatable chain has an __index that is not a table".as_ptr(),
                ),
            }
        }
        ffi::luaL_errorL(state, c"cannot seal an environment whose metatable chain is deeper than 16".as_ptr());
    }
}

/// Calls `visit` with the absolute index of the table at `at` and of each table on its metatable
/// chain, and whether that one is a metatable. The chain is one [`check_chain`] admitted. Reads
/// only, beyond what `visit` does; `__index` is a name Luau fixes, so this allocates nothing.
unsafe fn walk_chain(state: *mut ffi::lua_State, at: c_int, mut visit: impl FnMut(c_int, bool)) {
    unsafe {
        let top = ffi::lua_gettop(state);
        ffi::lua_pushvalue(state, at);
        for _ in 0..CHAIN_LIMIT {
            visit(ffi::lua_gettop(state), false);
            if ffi::lua_getmetatable(state, -1) == 0 {
                break;
            }
            visit(ffi::lua_gettop(state), true);
            if ffi::lua_rawgetfield(state, -1, c"__index".as_ptr()) != ffi::LUA_TTABLE {
                break;
            }
            ffi::lua_remove(state, -2);
            ffi::lua_remove(state, -2);
        }
        ffi::lua_settop(state, top);
    }
}

/// Pushes `text` as a string and returns its absolute index.
unsafe fn push_string(state: *mut ffi::lua_State, text: &CStr) -> c_int {
    unsafe {
        ffi::lua_pushstring(state, text.as_ptr());
        ffi::lua_gettop(state)
    }
}

/// Enters the table at `table` in the sealed set at `sealed` as prepared (`false`), unless it is
/// there already.
unsafe fn mark(state: *mut ffi::lua_State, sealed: c_int, table: c_int) {
    unsafe {
        ffi::lua_pushvalue(state, table);
        if ffi::lua_rawget(state, sealed) == ffi::LUA_TNIL {
            ffi::lua_pushvalue(state, table);
            ffi::lua_pushboolean(state, 0);
            ffi::lua_rawset(state, sealed);
        }
        ffi::lua_pop(state, 1);
    }
}

/// Records the table at `table`, which [`mark`] entered, as committed (`true`). The key is in the
/// set, so the write allocates nothing.
unsafe fn commit_mark(state: *mut ffi::lua_State, sealed: c_int, table: c_int) {
    unsafe {
        ffi::lua_pushvalue(state, table);
        ffi::lua_pushboolean(state, 1);
        ffi::lua_rawset(state, sealed);
    }
}

/// Whether the table at `at` holds, itself, a `getfenv` other than L3i's and a `setfenv`.
unsafe fn stale_environment_functions(
    state: *mut ffi::lua_State,
    at: c_int,
    getfenv_key: c_int,
    setfenv_key: c_int,
) -> (bool, bool) {
    unsafe {
        ffi::lua_pushvalue(state, getfenv_key);
        let getfenv = ffi::lua_rawget(state, at) != ffi::LUA_TNIL
            && ffi::lua_tocfunction(state, -1)
                .is_none_or(|held| held as usize != sealed_getfenv as ffi::lua_CFunction as usize);
        ffi::lua_pushvalue(state, setfenv_key);
        let setfenv = ffi::lua_rawget(state, at) != ffi::LUA_TNIL;
        ffi::lua_pop(state, 2);
        (getfenv, setfenv)
    }
}

/// Puts L3i's `getfenv` (at `getfenv`) in place of any other the table at `at` holds itself, and
/// takes `setfenv` away, frozen or not: a host that froze its environment before the seal is
/// sealed the same. It only overwrites keys the table holds, so it allocates nothing.
unsafe fn replace_environment_functions(
    state: *mut ffi::lua_State,
    at: c_int,
    getfenv: c_int,
    getfenv_key: c_int,
    setfenv_key: c_int,
) {
    unsafe {
        let (stale_getfenv, stale_setfenv) = stale_environment_functions(state, at, getfenv_key, setfenv_key);
        if stale_getfenv || stale_setfenv {
            let frozen = ffi::lua_getreadonly(state, at) != 0;
            ffi::lua_setreadonly(state, at, 0);
            if stale_getfenv {
                ffi::lua_pushvalue(state, getfenv_key);
                ffi::lua_pushvalue(state, getfenv);
                ffi::lua_rawset(state, at);
            }
            if stale_setfenv {
                ffi::lua_pushvalue(state, setfenv_key);
                ffi::lua_pushnil(state);
                ffi::lua_rawset(state, at);
            }
            ffi::lua_setreadonly(state, at, c_int::from(frozen));
        }
    }
}

/// Luau's `getfenv` (`lbaselib.cpp`), less the line that marks the environment unsafe: a sealed
/// one cannot change.
unsafe extern "C-unwind" fn sealed_getfenv(state: *mut ffi::lua_State) -> c_int {
    unsafe {
        if ffi::lua_isfunction(state, 1) {
            ffi::lua_pushvalue(state, 1);
        } else {
            let level = ffi::luaL_optinteger(state, 1, 1);
            if level < 0 {
                ffi::luaL_errorL(state, c"invalid argument #1 to 'getfenv' (level must be non-negative)".as_ptr());
            }
            let mut record: ffi::lua_Debug = std::mem::zeroed();
            if ffi::lua_getinfo(state, level, c"f".as_ptr(), &raw mut record) == 0 {
                ffi::luaL_errorL(state, c"invalid argument #1 to 'getfenv' (invalid level)".as_ptr());
            }
            if ffi::lua_isnil(state, -1) {
                ffi::luaL_errorL(state, c"no function environment for tail call at level %d".as_ptr(), level);
            }
        }
        if ffi::lua_iscfunction(state, -1) != 0 {
            ffi::lua_pushvalue(state, ffi::LUA_GLOBALSINDEX);
        } else {
            ffi::lua_getfenv(state, -1);
        }
        1
    }
}
