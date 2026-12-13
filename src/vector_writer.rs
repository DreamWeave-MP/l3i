//! `vector:writef32x3(buffer, offset)`: the interpreter half of OpenMW's native vector buffer
//! writer (`components/lua/nativevectorbuffer.cpp`).
//!
//! When a runtime opens the `vector` library it puts the writer behind the vector metatable's
//! `__index`, so a script can write a vector into a buffer in a single call, as three
//! `buffer.writef32` calls would: same offset conversion, same message, host byte order. One
//! difference: it checks all twelve bytes before it writes any. Where the first one or two of
//! three calls would fit and write their components before the next raised, it raises having
//! written nothing. OpenMW's writer does the same, and native code checks the twelve bytes
//! together too, so a lowering must not trade one form for the other where a write may fail.
//! Every other name goes to Luau's own `__index`. There is no
//! `__namecall`: a host that replaces `__index` has its methods called as Luau calls them, and
//! passes `writef32x3` on to the `__index` it replaced. The code generation half, lowering the call
//! to three native f32 stores, is [`crate::native_code::vector_buffer::VectorBufferWriter`] (`jit`
//! feature), part of the default native code hooks; natively compiled functions never reach this
//! one unless a guard fails, and then it provides the exact semantics.

use std::ffi::{CStr, c_int};

use crate::error::{Error, Result};
use crate::raw::ffi;
use crate::runtime::Runtime;

const WRITER_NAME: &CStr = c"writef32x3";
const VECTOR_BYTES: usize = 3 * size_of::<f32>();

/// `writef32x3` itself. Raises through `luaL_*`, which unwind straight to Luau's `pcall`: no
/// Rust value that needs dropping is live at any raise.
unsafe extern "C-unwind" fn write_f32x3(state: *mut ffi::lua_State) -> c_int {
    unsafe {
        let components = ffi::luaL_checkvector(state, 1);
        let mut length = 0usize;
        let data = ffi::luaL_checkbuffer(state, 2, &mut length);
        let offset = ffi::luaL_checkinteger(state, 3);
        // Luau's buffer library treats the offset as unsigned so negatives fall out of range.
        if u64::from(offset as u32) + VECTOR_BYTES as u64 > length as u64 {
            ffi::luaL_errorL(state, c"buffer access out of bounds".as_ptr());
        }
        std::ptr::copy_nonoverlapping(
            components.cast::<u8>(),
            data.cast::<u8>().add(offset as u32 as usize),
            VECTOR_BYTES,
        );
        0
    }
}

/// The vector `__index`. Upvalues: the writer's name, the writer, Luau's own `__index`.
unsafe extern "C-unwind" fn vector_index(state: *mut ffi::lua_State) -> c_int {
    // SAFETY: upvalues 1 to 3 are the ones `install` pushed. Luau's function has no upvalues and
    // runs in this call's frame, on this call's arguments, so its errors name the script's line.
    unsafe {
        if ffi::lua_rawequal(state, 2, ffi::lua_upvalueindex(1)) != 0 {
            ffi::lua_pushvalue(state, ffi::lua_upvalueindex(2));
            return 1;
        }
        // A component, as Luau's function reads it: code reads those, when not by a constant name.
        let vector = ffi::lua_tovector(state, 1);
        if !vector.is_null() && ffi::lua_type(state, 2) == ffi::LUA_TSTRING {
            let mut length = 0usize;
            let name = ffi::lua_tolstring(state, 2, &raw mut length);
            let component = usize::from((name.cast::<u8>().read() | b' ').wrapping_sub(b'x'));
            if length == 1 && component < 3 {
                ffi::lua_pushnumber(state, f64::from(vector.cast::<f32>().add(component).read()));
                return 1;
            }
        }
        match ffi::lua_tocfunction(state, ffi::lua_upvalueindex(3)) {
            Some(original) => original(state),
            None => 0,
        }
    }
}

impl Runtime {
    /// Installs `vector:writef32x3(buffer, offset)` on Luau's vector metatable. A runtime does
    /// this itself when it opens the `vector` library, and installing it again does nothing: call
    /// it only on a runtime that opened the library some other way.
    ///
    /// # Errors
    /// The vector metatable is missing, its `__index` is not Luau's own, or the first chunk
    /// loaded sealed it without the writer.
    pub fn install_vector_buffer_writer(&self) -> Result<()> {
        let state = self.stack().state_ptr();
        let mut failure = None;
        // SAFETY: live main thread at host level; `install` raises only on out of memory, which
        // the protected call turns into `Err`.
        unsafe {
            crate::raw::protect::protected_call(state, 0, 0, |state| {
                failure = install(state).err();
                0
            })?;
        }
        failure.map_or(Ok(()), |reason| Err(Error::logic(reason)))
    }
}

/// Puts the writer behind the vector metatable's `__index`, where it may already be.
///
/// # Safety
/// `state` is a live thread inside a protected call with a free stack; the stack is left as it was.
pub(crate) unsafe fn install(state: *mut ffi::lua_State) -> std::result::Result<(), &'static str> {
    // SAFETY: the caller's; every slot read here is one pushed here, and the metatable is
    // unfrozen only for the one raw set and refrozen after it.
    unsafe {
        let top = ffi::lua_gettop(state);
        let outcome = (|| {
            ffi::lua_pushvector(state, 0.0, 0.0, 0.0);
            if ffi::lua_getmetatable(state, -1) == 0 {
                return Err("Luau vector metatable is not available");
            }
            let metatable = ffi::lua_gettop(state);
            ffi::lua_rawgetfield(state, metatable, c"__index".as_ptr());
            let original = ffi::lua_gettop(state);
            let Some(function) = ffi::lua_tocfunction(state, original) else {
                return Err("Luau vector __index metamethod is not available");
            };
            if std::ptr::fn_addr_eq(function, vector_index as ffi::lua_CFunction) {
                return Ok(());
            }
            // A sealed metatable reads the same for every script from the seal on.
            if crate::seal::is_sealed_table(state, metatable) {
                return Err("the vector metatable is sealed: install the writer before the first chunk loads");
            }
            // Only a function without upvalues can run in another's frame.
            if !ffi::lua_getupvalue(state, original, 1).is_null() {
                return Err("the vector __index metamethod is not Luau's own");
            }
            ffi::lua_pushstring(state, WRITER_NAME.as_ptr());
            ffi::lua_pushcclosure(state, write_f32x3, WRITER_NAME.as_ptr(), 0);
            ffi::lua_pushvalue(state, original);
            ffi::lua_pushcclosure(state, vector_index, c"__index".as_ptr(), 3);
            // Nothing from here on allocates: the key is a name Luau keeps, and is in the table.
            let read_only = ffi::lua_getreadonly(state, metatable) != 0;
            if read_only {
                ffi::lua_setreadonly(state, metatable, 0);
            }
            ffi::lua_rawsetfield(state, metatable, c"__index".as_ptr());
            if read_only {
                ffi::lua_setreadonly(state, metatable, 1);
            }
            Ok(())
        })();
        ffi::lua_settop(state, top);
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Running out of memory at any allocation leaves the metatable read-only, and a retry works.
    #[test]
    fn a_failed_installation_leaves_the_metatable_read_only() {
        let mut failed = 0;
        for (fill, upvalues) in (0..240).flat_map(|fill| [(fill, 0), (fill, 3)]) {
            let runtime = Runtime::builder().standard_libraries(false).build().unwrap();
            let state = runtime.stack().state_ptr();
            // SAFETY: a live state at host level with a free stack; each closure is kept by the
            // registry, so that the next one of its size needs a new page at some `fill`.
            unsafe {
                crate::raw::protect::protected_call(state, 0, 0, |state| {
                    ffi::luaL_openlibs(state);
                    ffi::lua_createtable(state, fill, 0);
                    for at in 1..=fill {
                        for _ in 0..upvalues {
                            ffi::lua_pushnil(state);
                        }
                        ffi::lua_pushcclosure(state, write_f32x3, std::ptr::null(), upvalues);
                        ffi::lua_rawseti(state, -2, at);
                    }
                    ffi::lua_rawsetfield(state, ffi::LUA_REGISTRYINDEX, c"kept".as_ptr());
                    0
                })
                .unwrap();
            }
            let limits = runtime.limits();
            let mut tight = limits;
            tight.memory_bytes = 1;
            runtime.set_limits(tight);
            let installed = runtime.install_vector_buffer_writer();
            runtime.set_limits(limits);
            failed += usize::from(installed.is_err());
            runtime
                .initialize("assert(table.isfrozen(getmetatable(vector.zero)), 'writable') assert(vector.one.x == 1)")
                .unwrap_or_else(|error| panic!("{fill} {upvalues} {installed:?}: {error}"));
            runtime.install_vector_buffer_writer().unwrap();
            runtime.exec("local b = buffer.create(12) vector.one:writef32x3(b, 0)").unwrap();
        }
        assert!(failed > 0);
    }

    /// The vector metatable is sealed with the first chunk: the writer goes in before it or not at
    /// all, and a runtime that already has it keeps it.
    #[test]
    fn the_writer_is_refused_once_the_metatable_is_sealed() {
        let runtime = Runtime::builder().standard_libraries(false).build().unwrap();
        let state = runtime.stack().state_ptr();
        // SAFETY: a live state at host level with a free stack.
        unsafe {
            crate::raw::protect::protected_call(state, 0, 0, |state| {
                ffi::luaL_openlibs(state);
                0
            })
            .unwrap();
        }
        runtime.exec("assert(not pcall(function() return vector.one.writef32x3 end))").unwrap();
        let error = runtime.install_vector_buffer_writer().unwrap_err().to_string();
        assert!(error.contains("sealed"), "{error}");
        runtime.exec("assert(not pcall(function() return vector.one.writef32x3 end))").unwrap();
        let installed = Runtime::new().unwrap();
        installed.exec("return 1").unwrap();
        installed.install_vector_buffer_writer().unwrap();
    }
}
