//! Sealed environments: what L3i guarantees every script about its globals.
//!
//! A script never changes a global binding, a Luau library, or a function's environment. The host
//! fills an environment first; the first chunk loaded into it seals it, and from then on:
//!
//! - The environment table is frozen, and so is every table on its metatable chain. A chain has no
//!   `__newindex`, and an `__index` on it is a table, never a function. So reading a global runs no
//!   code, a missing one reads `nil`, and assigning one, new or not, raises.
//! - A name of one of Luau's libraries (`math`, `string`, ...) reads `nil` or a frozen table whose
//!   lookups run no code: Luau's own library, frozen here, or a read-only view of it
//!   ([`crate::readonly`]), whose backing is frozen here. The string and vector metatables are
//!   frozen too.
//! - There is no `setfenv`, and `getfenv` returns the environment without marking it unsafe: it cannot
//!   change, so Luau's fast paths stay on.
//!
//! An environment that cannot be sealed this way is refused: the load fails. A binding is
//! immutable; what it refers to is not, unless it is one of Luau's libraries: a host's table stays
//! as writable as the host made it.
//!
//! The dialect's lowering relies on this: a global, or a member of a Luau library, reads the same
//! value at any point of a statement and reads it without effects, so it may read it after the
//! statement's arguments (see `csrc/surface_constructs.cpp`, `stableCallee`). Bytecode compiled by
//! L3i assumes it runs in a sealed environment.

use std::ffi::{CStr, c_int};

use crate::error::Result;
use crate::raw::ffi;
use crate::stack::Frame;

/// Seals the globals of `frame`'s thread, as a chunk loaded there without an environment uses.
///
/// # Errors
/// The environment cannot be sealed, or memory ran out.
pub(crate) fn seal_globals(frame: &Frame<'_>) -> Result<()> {
    // SAFETY: the body pushes one value, seals it and pops it; `raising` protects it at host level
    // and inside a Lua call lets it raise to that call's `pcall`.
    unsafe {
        frame.raising(0, 0, |state| {
            ffi::lua_pushvalue(state, ffi::LUA_GLOBALSINDEX);
            seal(state, -1);
            ffi::lua_pop(state, 1);
            0
        })
    }
}

/// Seals the table on top of `frame` and pops it.
///
/// # Errors
/// The environment cannot be sealed, or memory ran out.
pub(crate) fn seal_top(frame: &Frame<'_>) -> Result<()> {
    frame.require_value("seal an environment")?;
    // SAFETY: as `seal_globals`, with the operand on top: consumed by the body.
    unsafe {
        frame.raising(1, 0, |state| {
            if !ffi::lua_istable(state, -1) {
                ffi::luaL_errorL(state, c"an environment must be a table".as_ptr());
            }
            seal(state, -1);
            ffi::lua_pop(state, 1);
            0
        })
    }
}

/// The globals Luau's libraries are installed as ([`crate::libraries::Library`]).
const LIBRARIES: [&CStr; 11] =
    [c"coroutine", c"table", c"os", c"string", c"bit32", c"buffer", c"utf8", c"math", c"debug", c"vector", c"class"];

/// How deep a metatable chain may be: deeper is refused rather than walked.
const CHAIN_LIMIT: usize = 16;

/// Seals the environment at `env` (an absolute index of a table) on `state`, as the module
/// documentation describes. Idempotent, and cheap once sealed: a few raw reads.
///
/// # Safety
/// `state` is live, inside a protected call or a Lua call: this raises
/// `luaL_errorL` when the environment cannot be sealed, and on out of memory.
pub(crate) unsafe fn seal(state: *mut ffi::lua_State, env: c_int) {
    unsafe {
        let top = ffi::lua_gettop(state);
        let env = ffi::lua_absindex(state, env);
        // A chain holds two values a level, the lookups a few more.
        ffi::luaL_checkstack(state, 2 * CHAIN_LIMIT as c_int + 8, c"sealing an environment".as_ptr());
        // Luau's libraries first: a view's backing must be frozen before the chain is.
        for name in LIBRARIES {
            ffi::lua_pushvalue(state, env);
            lookup(state, name);
            seal_library(state, ffi::lua_gettop(state), name);
            ffi::lua_settop(state, top);
        }
        seal_chain(state, env, true);
        for builtin in [Builtin::String, Builtin::Vector] {
            if builtin.push_metatable(state) {
                ffi::lua_setreadonly(state, -1, 1);
            }
            ffi::lua_settop(state, top);
        }
        ffi::lua_settop(state, top);
    }
}

enum Builtin {
    String,
    Vector,
}

impl Builtin {
    /// Pushes the type's metatable and returns true, or pushes nothing useful and returns false.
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
/// that [`seal_chain`] admits, without running code.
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

/// Freezes the library value at `at`, read under `name`, or raises where it is not a table whose
/// lookups run no code.
unsafe fn seal_library(state: *mut ffi::lua_State, at: c_int, name: &CStr) {
    unsafe {
        match ffi::lua_type(state, at) {
            ffi::LUA_TNIL => {}
            ffi::LUA_TTABLE => {
                if crate::readonly::push_backing(state, at) {
                    ffi::lua_setreadonly(state, -1, 1);
                    ffi::lua_pop(state, 1);
                }
                seal_chain(state, at, false);
            }
            _ => ffi::luaL_errorL(
                state,
                c"cannot seal an environment whose '%s' is not a table: it names one of Luau's libraries".as_ptr(),
                name.as_ptr(),
            ),
        }
    }
}

/// Freezes the table at `at` and its metatable chain, or raises where a lookup through it could
/// run code or a write could reach a table. Along an environment's chain, it replaces `getfenv` and
/// takes `setfenv` away first.
unsafe fn seal_chain(state: *mut ffi::lua_State, at: c_int, environment: bool) {
    unsafe {
        let top = ffi::lua_gettop(state);
        ffi::lua_pushvalue(state, at);
        for _ in 0..CHAIN_LIMIT {
            if environment {
                replace_environment_functions(state, -1);
            }
            ffi::lua_setreadonly(state, -1, 1);
            if ffi::lua_getmetatable(state, -1) == 0 {
                ffi::lua_settop(state, top);
                return;
            }
            ffi::lua_rawgetfield(state, -1, c"__newindex".as_ptr());
            if !ffi::lua_isnil(state, -1) {
                ffi::luaL_errorL(state, c"cannot seal an environment with __newindex on its metatable chain".as_ptr());
            }
            ffi::lua_pop(state, 1);
            ffi::lua_setreadonly(state, -1, 1);
            ffi::lua_rawgetfield(state, -1, c"__index".as_ptr());
            match ffi::lua_type(state, -1) {
                ffi::LUA_TNIL => {
                    ffi::lua_settop(state, top);
                    return;
                }
                ffi::LUA_TTABLE => {}
                _ => ffi::luaL_errorL(
                    state,
                    c"cannot seal an environment whose metatable chain has an __index that is not a table".as_ptr(),
                ),
            }
        }
        ffi::luaL_errorL(state, c"cannot seal an environment whose metatable chain is deeper than 16".as_ptr());
    }
}

/// Puts L3i's `getfenv` in place of any other the table at `at` holds itself, and takes `setfenv`
/// away, frozen or not: a host that froze its environment before the seal is sealed the same.
unsafe fn replace_environment_functions(state: *mut ffi::lua_State, at: c_int) {
    unsafe {
        let at = ffi::lua_absindex(state, at);
        let getfenv = ffi::lua_rawgetfield(state, at, c"getfenv".as_ptr()) != ffi::LUA_TNIL
            && ffi::lua_tocfunction(state, -1)
                .is_none_or(|held| held as usize != sealed_getfenv as ffi::lua_CFunction as usize);
        let setfenv = ffi::lua_rawgetfield(state, at, c"setfenv".as_ptr()) != ffi::LUA_TNIL;
        ffi::lua_pop(state, 2);
        if getfenv || setfenv {
            let frozen = ffi::lua_getreadonly(state, at) != 0;
            ffi::lua_setreadonly(state, at, 0);
            if getfenv {
                ffi::lua_pushcclosure(state, sealed_getfenv, c"getfenv".as_ptr(), 0);
                ffi::lua_rawsetfield(state, at, c"getfenv".as_ptr());
            }
            if setfenv {
                ffi::lua_pushnil(state);
                ffi::lua_rawsetfield(state, at, c"setfenv".as_ptr());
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
