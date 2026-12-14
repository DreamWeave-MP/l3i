//! Direct primitive fields: `lua_registeruserdatadirectfieldget` (Luau 0.745).
//!
//! A registered getter runs from `GETTABLEKS` with no Lua frame, receiving only the userdata
//! payload and a result slot. It must not touch the Lua API and must not fail. Only the value
//! kinds Luau provides setters for can be produced, and a [`crate::convert::Bits64`] on a carrier
//! that needs no allocation for it (a boxed one would have to allocate inside the getter, so on
//! those targets the variant does not exist and a getter that wants it fails to build).

use std::cell::Cell;
use std::ffi::{CString, c_int, c_void};
use std::marker::PhantomData;

use crate::convert::Vector3;
use crate::error::{Error, Result};
use crate::raw::ffi;
use crate::runtime::Runtime;
use crate::userdata::Userdata;

/// A value a direct field getter can produce.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldValue {
    Nil,
    Boolean(bool),
    Number(f64),
    /// An opaque 64-bit value, as a [`crate::convert::Bits64`] to scripts.
    #[cfg(not(l3i_carrier = "boxed"))]
    Bits64(u64),
    Vector(Vector3),
}

/// A direct field getter for `T`: a unit type, so the getter is a plain function pointer with
/// no context.
pub trait DirectField<T: Userdata>: 'static {
    /// How native code can read the field, set only by a [`TypedField`].
    #[doc(hidden)]
    const READ: Option<FieldRead<T>> = None;

    fn get(value: &T) -> FieldValue;
}

/// A field whose values all have one type, so natively compiled code (`jit`) reads it without going
/// through Luau's handler table. A [`DirectField`] too, and registered like one:
///
/// ```
/// # use std::cell::Cell;
/// # use l3i::userdata::Userdata;
/// use l3i::direct::field::{FieldRead, TypedField};
///
/// struct Vec3 {
///     x: Cell<f32>,
///     y: f32,
/// }
/// # unsafe impl Userdata for Vec3 {
/// #     const NAME: &'static str = "dreamweave.Vec3";
/// # }
///
/// struct X;
/// impl TypedField<Vec3> for X {
///     const READ: FieldRead<Vec3> = FieldRead::Member(l3i::member!(Vec3, x));
/// }
///
/// struct Double;
/// impl TypedField<Vec3> for Double {
///     const READ: FieldRead<Vec3> = FieldRead::Number(|v| f64::from(v.y) * 2.0);
/// }
/// ```
pub trait TypedField<T: Userdata>: 'static {
    const READ: FieldRead<T>;
}

/// How a [`TypedField`] is read. Native code may read a field once for several accesses that have no
/// call between them, so a function here must have no side effects.
pub enum FieldRead<T> {
    /// A member of `T`, which native code loads with no call: [`member!`](crate::member) names it.
    Member(Member<T>),
    /// Computes a number.
    Number(fn(&T) -> f64),
    /// Computes a boolean.
    Boolean(fn(&T) -> bool),
    /// Computes a vector.
    Vector(fn(&T) -> Vector3),
}

impl<T> Clone for FieldRead<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for FieldRead<T> {}

impl<T: Userdata, F: TypedField<T>> DirectField<T> for F {
    const READ: Option<FieldRead<T>> = Some(<F as TypedField<T>>::READ);

    fn get(value: &T) -> FieldValue {
        match <F as TypedField<T>>::READ {
            FieldRead::Member(member) => member.read(value),
            FieldRead::Number(read) => FieldValue::Number(read(value)),
            FieldRead::Boolean(read) => FieldValue::Boolean(read(value)),
            FieldRead::Vector(read) => FieldValue::Vector(read(value)),
        }
    }
}

/// A member of `T` and its type, made by [`member!`](crate::member).
pub struct Member<T> {
    pub(crate) offset: usize,
    pub(crate) kind: MemberKind,
    of: PhantomData<fn(&T)>,
}

impl<T> Clone for Member<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Member<T> {}

impl<T> Member<T> {
    /// # Safety
    /// `T` has an `M` at `offset`. [`member!`](crate::member) checks that.
    #[doc(hidden)]
    pub const unsafe fn new<M: MemberType>(offset: usize, _: fn(&T) -> &M) -> Self {
        Member { offset, kind: M::KIND, of: PhantomData }
    }

    fn read(self, value: &T) -> FieldValue {
        // SAFETY: `new`'s contract: an initialized member of this kind is at `offset`.
        unsafe {
            let at = std::ptr::from_ref(value).byte_add(self.offset);
            FieldValue::Number(match self.kind {
                MemberKind::F64 => at.cast::<f64>().read(),
                MemberKind::F32 => f64::from(at.cast::<f32>().read()),
                MemberKind::I32 => f64::from(at.cast::<i32>().read()),
                MemberKind::U32 => f64::from(at.cast::<u32>().read()),
                MemberKind::I16 => f64::from(at.cast::<i16>().read()),
                MemberKind::U16 => f64::from(at.cast::<u16>().read()),
                MemberKind::I8 => f64::from(at.cast::<i8>().read()),
                MemberKind::U8 => f64::from(at.cast::<u8>().read()),
                MemberKind::Bool => return FieldValue::Boolean(at.cast::<bool>().read()),
                MemberKind::Vector => return FieldValue::Vector(at.cast::<Vector3>().read()),
            })
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum MemberKind {
    F64,
    F32,
    I32,
    U32,
    I16,
    U16,
    I8,
    U8,
    Bool,
    Vector,
}

mod sealed {
    pub trait Sealed {}
}

/// The types a [`Member`] can have: every number that converts to `f64` exactly, `bool`,
/// [`Vector3`], and a [`Cell`] of one of them.
pub trait MemberType: sealed::Sealed {
    #[doc(hidden)]
    const KIND: MemberKind;
}

macro_rules! member_types {
    ($($type:ty => $kind:ident),* $(,)?) => {
        $(
            impl sealed::Sealed for $type {}
            impl MemberType for $type {
                const KIND: MemberKind = MemberKind::$kind;
            }
        )*
    };
}

member_types! {
    f64 => F64, f32 => F32, i32 => I32, u32 => U32, i16 => I16, u16 => U16, i8 => I8, u8 => U8,
    bool => Bool, Vector3 => Vector,
}

impl<M: MemberType> sealed::Sealed for Cell<M> {}
impl<M: MemberType> MemberType for Cell<M> {
    const KIND: MemberKind = M::KIND;
}

/// The member `$field` of `$type`, for [`FieldRead::Member`](crate::direct::field::FieldRead).
///
/// A union's field cannot be one, since reading it is unsafe:
///
/// ```compile_fail,E0133
/// union Bits {
///     byte: u8,
///     flag: bool,
/// }
/// let flag = l3i::member!(Bits, flag);
/// ```
#[macro_export]
macro_rules! member {
    ($type:ty, $field:ident) => {{
        // Outside the `unsafe` block, so that nothing the caller wrote is in it.
        let offset = ::core::mem::offset_of!($type, $field);
        let project: fn(&$type) -> &_ = |value| &value.$field;
        // SAFETY: the offset and the type are both those of `$field`.
        unsafe { $crate::direct::field::Member::new(offset, project) }
    }};
}

/// The Luau callback for `(T, H)`.
unsafe extern "C" fn field_thunk<T: Userdata, H: DirectField<T>>(userdata: *mut c_void, result: *mut c_void) {
    let _guard = crate::raw::trampoline::AbortOnPanic::new();
    // SAFETY: Luau calls this only for userdata of the tag it was registered on, so the
    // payload is a T; `result` is the destination TValue Luau's setters write.
    unsafe {
        let value = &*userdata.cast::<T>();
        match H::get(value) {
            FieldValue::Nil => ffi::lua_userdatadirectfield_setnil(result),
            FieldValue::Boolean(b) => ffi::lua_userdatadirectfield_setboolean(result, c_int::from(b)),
            FieldValue::Number(n) => ffi::lua_userdatadirectfield_setnumber(result, n),
            #[cfg(l3i_carrier = "light")]
            FieldValue::Bits64(bits) => {
                ffi::l3i_directfield_setlightbits(result, bits, c_int::from(crate::packed::carrier::BITS64_TAG));
            }
            FieldValue::Vector(v) => ffi::lua_userdatadirectfield_setvector(result, v.x, v.y, v.z),
        }
    }
}

/// Registers `H` as the direct getter for `field` on `T`. `T` must be a registered tagged type
/// with a read-only metatable. Luau offers no query, replacement, or removal for direct
/// fields, so registering a field twice is a logic error here: the last handler answers, except in
/// native code compiled before it.
pub fn register<T: Userdata, H: DirectField<T>>(runtime: &Runtime, field: &str) -> Result<()> {
    if field.is_empty() || field.contains('\0') {
        return Err(Error::logic("Direct userdata field name must be a non-empty C string"));
    }
    let name = CString::new(field).expect("checked for NUL above");
    let stack = runtime.stack();
    let Some(tag) = crate::userdata::tagged::tag_of::<T>(&stack) else {
        return Err(Error::logic(format!("'{}' is not tagged in this runtime; direct fields need a tag", T::NAME)));
    };
    super::require_tag(tag)?;
    stack.with_frame(|frame| {
        let state = frame.state();
        // SAFETY: the metatable check is a balanced push/pop; registration copies the field
        // name into an interned, pinned Luau string.
        unsafe {
            ffi::lua_getuserdatametatable(state, c_int::from(tag));
            if !ffi::lua_istable(state, -1) {
                return Err(Error::logic("Luau userdata tag has no registered metatable"));
            }
            if ffi::lua_getreadonly(state, -1) == 0 {
                return Err(Error::logic("Luau userdata metatable must be read-only"));
            }
            ffi::lua_pop(state, 1);
            ffi::lua_registeruserdatadirectfieldget(state, c_int::from(tag), name.as_ptr(), field_thunk::<T, H>);
        }
        #[cfg(feature = "jit")]
        runtime.shared().set_native_field::<T>(field, crate::native_code::typed_fields::NativeRead::of::<T, H>());
        Ok(())
    })
}
