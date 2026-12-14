//! Lowering hooks that create userdata: `IrBuilder::new_userdata` on full-precision vectors.

use std::mem::offset_of;

use l3i::Runtime;
use l3i::ffi::LUA_TUSERDATA;
use l3i::native_code::hooks::{MetamethodSite, NativeCodeHooks, NativeContext};
use l3i::native_code::ir::{FieldStore, HostMetamethod, IrBuilder, IrCmd, bytecode_type};
use l3i::native_code::{AssemblyOptions, NativeCodeGen, NativeCodeMode, NativeCodeOptions};
use l3i::source::{CompileOptions, LoadScope};
use l3i::userdata::{Owned, Userdata, tagged};
use l3i::value::Function;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Vec3d {
    x: f64,
    y: f64,
    z: f64,
}

unsafe impl Userdata for Vec3d {
    const NAME: &'static str = "dreamweave.tests.Vec3d";
}

const FIELDS: [usize; 3] = [offset_of!(Vec3d, x), offset_of!(Vec3d, y), offset_of!(Vec3d, z)];
const TYPE: u8 = bytecode_type::TAGGED_USERDATA_BASE;

struct Lowering;

impl NativeCodeHooks for Lowering {
    fn userdata_metamethod_type(&self, _: &NativeContext<'_>, lhs: u8, rhs: u8, method: HostMetamethod) -> u8 {
        if lhs == TYPE && rhs == TYPE && method == HostMetamethod::Add { TYPE } else { bytecode_type::ANY }
    }

    fn userdata_metamethod(
        &self,
        context: &NativeContext<'_>,
        build: &mut IrBuilder<'_>,
        site: MetamethodSite,
    ) -> bool {
        if site.lhs_type != TYPE || site.rhs_type != TYPE || site.method != HostMetamethod::Add {
            return false;
        }
        let Some(tag) = context.tag_of::<Vec3d>() else { return false };
        let kind = build.const_tag(LUA_TUSERDATA as u8);
        let exit = build.vm_exit(site.pcpos);
        let [a, b] = [site.lhs, site.rhs].map(|operand| {
            build.load_and_check_tag(operand, LUA_TUSERDATA as u8, exit);
            let object = build.inst(IrCmd::LOAD_POINTER, &[operand]);
            let tag = build.const_int(i32::from(tag));
            build.inst(IrCmd::CHECK_USERDATA_TAG, &[object, tag, exit]);
            object
        });
        let sums = FIELDS.map(|offset| {
            let at = build.const_int(offset as i32);
            let left = build.inst(IrCmd::BUFFER_READF64, &[a, at, kind]);
            let right = build.inst(IrCmd::BUFFER_READF64, &[b, at, kind]);
            (offset, FieldStore::F64(build.inst(IrCmd::ADD_NUM, &[left, right])))
        });
        build.new_userdata::<Vec3d>(context, site.pcpos, site.result_reg, &sums)
    }
}

/// The binder's `__add` answers with `wrong` added to x, so a result says which path made it.
fn runtime(native: bool, wrong: f64) -> Option<Runtime> {
    let mut builder = Runtime::builder();
    if native {
        let options =
            NativeCodeOptions::default().mode(NativeCodeMode::Eager).hooks(Lowering).userdata_types(["Vec3d"]);
        builder = builder.native_code(options);
    }
    let runtime = builder.build().unwrap();
    if native && !runtime.native_code().is_some_and(NativeCodeGen::is_available) {
        return None;
    }
    tagged::register::<Vec3d>(&runtime, 77, |ty| {
        ty.property("x", |v: &Vec3d| v.x)?;
        ty.property("y", |v: &Vec3d| v.y)?;
        ty.property("z", |v: &Vec3d| v.z)?;
        ty.metamethod("__add", move |a: &Vec3d, b: &Vec3d| {
            Owned(Vec3d { x: a.x + b.x + wrong, y: a.y + b.y, z: a.z + b.z })
        })
    })
    .unwrap();
    {
        let stack = runtime.stack();
        let frame = stack.frame();
        tagged::push(&frame, Vec3d { x: 0.1, y: 1e300, z: -0.0 }).unwrap();
        frame.set_global("a").unwrap();
        tagged::push(&frame, Vec3d { x: 0.2, y: 1.0, z: -0.0 }).unwrap();
        frame.set_global("b").unwrap();
    }
    Some(runtime)
}

/// Without inlining: the main chunk runs once, so Luau leaves it and what it inlined interpreted.
fn load(runtime: &Runtime, source: &str) -> Function {
    let options = CompileOptions {
        optimization_level: 1,
        userdata_types: vec![c"Vec3d".to_owned()],
        type_info_level: 1,
        ..CompileOptions::default()
    };
    runtime.stack().load_source("=vectors", source, &options).unwrap()
}

#[test]
fn a_hook_creates_what_the_binder_would() {
    let Some(native) = runtime(true, 1000.0) else { return };
    let source = "local a: Vec3d, b: Vec3d = a, b\n\
        local function add(a: Vec3d, b: Vec3d) return a + b end\n\
        local sum = add(a, b)\n\
        return sum.x, sum.y, 1 / sum.z, typeof(sum), getmetatable(sum) == getmetatable(a), rawequal(sum, a)";
    let expected = (0.1 + 0.2, 1e300 + 1.0, f64::NEG_INFINITY, Vec3d::NAME.to_owned(), true, false);
    for (runtime, what) in [(&native, "lowered"), (&runtime(false, 0.0).unwrap(), "the binder")] {
        let result: (f64, f64, f64, String, bool, bool) = load(runtime, source).invoke(&runtime.stack(), ()).unwrap();
        assert_eq!(result, expected, "{what}");
    }
}

/// The result can replace an operand, and a loop of them is collected as it runs.
#[test]
fn a_loop_of_created_userdata_is_collected() {
    let Some(runtime) = runtime(true, 1000.0) else { return };
    let source = "local a: Vec3d, b: Vec3d = a, b\n\
        local function run(total: Vec3d, step: Vec3d, n: number)\n\
            for _ = 1, n do total = total + step end\n\
            return total\n\
        end\n\
        local before = gcinfo()\n\
        local total = run(b, b, 1000000)\n\
        return total.x, total.y, gcinfo() - before";
    let (x, y, grown): (f64, f64, f64) = load(&runtime, source).invoke(&runtime.stack(), ()).unwrap();
    assert!((x - 200_000.2).abs() < 1.0, "{x}: the binder made some of them");
    assert_eq!(y, 1_000_001.0);
    // A million of them is over 40 MB.
    assert!(grown < 4096.0, "{grown} KB left");
}

/// A value that is not a `Vec3d` leaves to the interpreter, which finds the metamethod or fails.
#[test]
fn another_operand_takes_the_ordinary_path() {
    let Some(runtime) = runtime(true, 1000.0) else { return };
    let source = "local a: Vec3d = a\n\
        local function add(a: Vec3d, b: Vec3d) return a + b end\n\
        local lowered = add(a, a).x\n\
        local other = setmetatable({}, { __add = function() return 'table' end })\n\
        return lowered, add(other :: any, a), select(2, pcall(add, 1 :: any, 2 :: any)), tostring(select(2, pcall(add, {} :: any, a)))";
    let (lowered, table, number, error): (f64, String, f64, String) =
        load(&runtime, source).invoke(&runtime.stack(), ()).unwrap();
    assert_eq!((lowered, table.as_str(), number), (0.2, "table", 3.0));
    assert_ne!(error, "");
}

/// Luau passes the fields of an object nothing else reads to the next operation.
#[test]
fn a_chain_allocates_only_its_result() {
    let Some(runtime) = runtime(true, 1000.0) else { return };
    let source = "local a: Vec3d, b: Vec3d = a, b\n\
        local function chain(a: Vec3d, b: Vec3d) return a + b + a + b end\n\
        return chain(a, b).x, chain";
    let source = load(&runtime, source);
    let stack = runtime.stack();
    let (x, chain): (f64, Function) = source.invoke(&stack, ()).unwrap();
    assert_eq!(x, 0.1 + 0.2 + 0.1 + 0.2);
    let options = AssemblyOptions { include_ir: true, include_assembly: false, ..AssemblyOptions::default() };
    let ir = stack
        .with_frame(|frame| {
            let view = chain.push_to(frame)?;
            runtime.native_code().unwrap().assembly(frame, view.index(), options)
        })
        .unwrap();
    assert_eq!(ir.matches("NEW_USERDATA").count(), 1, "{ir}");
}
