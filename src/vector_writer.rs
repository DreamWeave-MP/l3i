//! `vector:writef32x3(buffer, offset)`: the interpreter half of OpenMW's native vector buffer
//! writer (`components/lua/nativevectorbuffer.cpp`).
//!
//! When a runtime opens the `vector` library it puts the writer behind the vector metatable's
//! `__index`, so a script can write a vector into a buffer in a single call with exactly the
//! semantics of three `buffer.writef32` calls: same offset conversion, same bounds check, same
//! message, host byte order. Every other name goes to Luau's own `__index`. There is no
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
    /// The vector metatable is missing, or its `__index` is not Luau's own.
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
            // Only a function without upvalues can run in another's frame.
            if !ffi::lua_getupvalue(state, original, 1).is_null() {
                return Err("the vector __index metamethod is not Luau's own");
            }
            let read_only = ffi::lua_getreadonly(state, metatable) != 0;
            if read_only {
                ffi::lua_setreadonly(state, metatable, 0);
            }
            ffi::lua_pushstring(state, WRITER_NAME.as_ptr());
            ffi::lua_pushcclosure(state, write_f32x3, WRITER_NAME.as_ptr(), 0);
            ffi::lua_pushvalue(state, original);
            ffi::lua_pushcclosure(state, vector_index, c"__index".as_ptr(), 3);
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
