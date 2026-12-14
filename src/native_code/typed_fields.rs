//! Native reads of [`TypedField`](crate::direct::field::TypedField)s: a member is loaded from the
//! userdata, and a computed field is one C call that leaves the Luau stack alone.

use std::ffi::{c_int, c_void};

use super::hooks::{AccessSite, NativeCodeHooks, NativeContext};
use super::ir::{IrBuilder, IrCmd, IrOp, bytecode_type};
use crate::direct::field::{DirectField, FieldRead, MemberKind};
use crate::raw::ffi::{LUA_TBOOLEAN, LUA_TNUMBER, LUA_TUSERDATA, LUA_TVECTOR, lua_State};
use crate::userdata::Userdata;

type NumberRead = unsafe extern "C" fn(*mut lua_State, *mut c_void, *mut c_void) -> f64;
type BooleanRead = unsafe extern "C" fn(*mut lua_State, *mut c_void, *mut c_void) -> c_int;
type VectorRead = unsafe extern "C" fn(*mut lua_State, *mut c_void, *mut c_void, *mut f32);

/// A [`FieldRead`] without its type: what the generated code does.
#[derive(Clone, Copy)]
pub(crate) enum NativeRead {
    Member { offset: c_int, kind: MemberKind },
    Number(NumberRead),
    Boolean(BooleanRead),
    Vector(VectorRead),
}

impl NativeRead {
    pub(crate) fn of<T: Userdata, H: DirectField<T>>() -> Option<NativeRead> {
        Some(match H::READ? {
            FieldRead::Member(member) => {
                NativeRead::Member { offset: c_int::try_from(member.offset).ok()?, kind: member.kind }
            }
            FieldRead::Number(_) => NativeRead::Number(read_number::<T, H>),
            FieldRead::Boolean(_) => NativeRead::Boolean(read_boolean::<T, H>),
            FieldRead::Vector(_) => NativeRead::Vector(read_vector::<T, H>),
        })
    }

    fn bytecode_type(self) -> u8 {
        match self {
            NativeRead::Boolean(_) | NativeRead::Member { kind: MemberKind::Bool, .. } => bytecode_type::BOOLEAN,
            NativeRead::Vector(_) | NativeRead::Member { kind: MemberKind::Vector, .. } => bytecode_type::VECTOR,
            NativeRead::Number(_) | NativeRead::Member { .. } => bytecode_type::NUMBER,
        }
    }
}

// A panic in one of these aborts, as in every `extern "C"` function: no guard is needed for that.

unsafe extern "C" fn read_number<T: Userdata, H: DirectField<T>>(
    _: *mut lua_State,
    _: *mut c_void,
    userdata: *mut c_void,
) -> f64 {
    let Some(FieldRead::Number(read)) = H::READ else { unreachable!("registered as a number") };
    // SAFETY: the generated code checked the tag, so the payload is a T.
    read(unsafe { &*userdata.cast::<T>() })
}

unsafe extern "C" fn read_boolean<T: Userdata, H: DirectField<T>>(
    _: *mut lua_State,
    _: *mut c_void,
    userdata: *mut c_void,
) -> c_int {
    let Some(FieldRead::Boolean(read)) = H::READ else { unreachable!("registered as a boolean") };
    // SAFETY: as `read_number`.
    c_int::from(read(unsafe { &*userdata.cast::<T>() }))
}

unsafe extern "C" fn read_vector<T: Userdata, H: DirectField<T>>(
    _: *mut lua_State,
    _: *mut c_void,
    userdata: *mut c_void,
    out: *mut f32,
) {
    let Some(FieldRead::Vector(read)) = H::READ else { unreachable!("registered as a vector") };
    // SAFETY: as `read_number`; `out` is the result register's three components.
    unsafe {
        let vector = read(&*userdata.cast::<T>());
        out.cast::<[f32; 3]>().write_unaligned([vector.x, vector.y, vector.z]);
    }
}

/// The lowering, asked after every other hook.
pub(crate) struct TypedFields;

impl NativeCodeHooks for TypedFields {
    fn userdata_access_type(&self, context: &NativeContext<'_>, userdata_type: u8, member: &str) -> u8 {
        context.native_field(userdata_type, member).map_or(bytecode_type::ANY, |(_, read)| read.bytecode_type())
    }

    fn userdata_access(
        &self,
        context: &NativeContext<'_>,
        build: &mut IrBuilder<'_>,
        userdata_type: u8,
        member: &str,
        site: AccessSite,
    ) -> bool {
        let Some((tag, read)) = context.native_field(userdata_type, member) else { return false };
        let exit = build.vm_exit(site.pcpos);
        let source = build.vm_reg(site.source_reg);
        build.load_and_check_tag(source, LUA_TUSERDATA as u8, exit);
        let object = build.inst(IrCmd::LOAD_POINTER, &[source]);
        let tag = build.const_int(c_int::from(tag));
        build.inst(IrCmd::CHECK_USERDATA_TAG, &[object, tag, exit]);

        let result = build.vm_reg(site.result_reg);
        let kind = match read {
            NativeRead::Member { offset, kind } => load_member(build, result, object, offset, kind),
            NativeRead::Number(callee) => {
                let value = call(build, IrCmd::CALL_ATOMIC_NOGC_NUM, callee as *const () as i64, object, None);
                build.inst(IrCmd::STORE_DOUBLE, &[result, value]);
                LUA_TNUMBER
            }
            NativeRead::Boolean(callee) => {
                let value = call(build, IrCmd::CALL_ATOMIC_NOGC_INT, callee as *const () as i64, object, None);
                build.inst(IrCmd::STORE_INT, &[result, value]);
                LUA_TBOOLEAN
            }
            NativeRead::Vector(callee) => {
                call(build, IrCmd::CALL_ATOMIC_NOGC_VEC, callee as *const () as i64, object, Some(result));
                LUA_TVECTOR
            }
        };
        let kind = build.const_tag(kind as u8);
        build.inst(IrCmd::STORE_TAG, &[result, kind]);
        true
    }
}

fn call(build: &mut IrBuilder<'_>, cmd: IrCmd, callee: i64, object: IrOp, result: Option<IrOp>) -> IrOp {
    let callee = build.const_int64(callee);
    let context = build.const_int64(0);
    let result = result.unwrap_or_else(|| build.undef());
    build.inst(cmd, &[callee, object, result, context])
}

/// Stores the member's value, without its tag, and answers that tag.
fn load_member(build: &mut IrBuilder<'_>, result: IrOp, object: IrOp, offset: c_int, kind: MemberKind) -> c_int {
    let at = build.const_int(offset);
    let storage = build.const_tag(LUA_TUSERDATA as u8);
    let (load, convert) = match kind {
        MemberKind::F64 => (IrCmd::BUFFER_READF64, None),
        MemberKind::F32 => (IrCmd::BUFFER_READF32, Some(IrCmd::FLOAT_TO_NUM)),
        MemberKind::I32 => (IrCmd::BUFFER_READI32, Some(IrCmd::INT_TO_NUM)),
        MemberKind::U32 => (IrCmd::BUFFER_READI32, Some(IrCmd::UINT_TO_NUM)),
        MemberKind::I16 => (IrCmd::BUFFER_READI16, Some(IrCmd::INT_TO_NUM)),
        MemberKind::U16 => (IrCmd::BUFFER_READU16, Some(IrCmd::INT_TO_NUM)),
        MemberKind::I8 => (IrCmd::BUFFER_READI8, Some(IrCmd::INT_TO_NUM)),
        MemberKind::U8 => (IrCmd::BUFFER_READU8, Some(IrCmd::INT_TO_NUM)),
        MemberKind::Bool => {
            let value = build.inst(IrCmd::BUFFER_READU8, &[object, at, storage]);
            build.inst(IrCmd::STORE_INT, &[result, value]);
            return LUA_TBOOLEAN;
        }
        MemberKind::Vector => {
            let components = build.const_int(3);
            let value = build.inst(IrCmd::BUFFER_READVECTOR, &[object, at, storage, components]);
            let value = build.inst(IrCmd::TAG_VECTOR, &[value]);
            build.inst(IrCmd::STORE_TVALUE, &[result, value]);
            return LUA_TVECTOR;
        }
    };
    let mut value = build.inst(load, &[object, at, storage]);
    if let Some(convert) = convert {
        value = build.inst(convert, &[value]);
    }
    build.inst(IrCmd::STORE_DOUBLE, &[result, value]);
    LUA_TNUMBER
}
