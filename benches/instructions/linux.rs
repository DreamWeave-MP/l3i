//! Instruction, cycle, cache-miss, TLB-miss, and branch-miss counts per bound call, from the CPU's own counters
//! (`perf_event_open` on this process, user space only, no `perf` binary needed).
//!
//! Wall time hides in noise past a few nanoseconds; retired instructions do not. Each scenario
//! runs a Luau loop of `CALLS` iterations, the loop itself is measured with an empty body and
//! subtracted, and the minimum over `ROUNDS` repeats is reported per call. Run with
//! `cargo bench --bench instructions`; Linux only, and it needs
//! `/proc/sys/kernel/perf_event_paranoid` at 2 or lower. With `--features jit` a second table
//! measures packed rotations and colors in `--!native` code against plain Luau values;
//! `L3I_ASSEMBLY=<scenario>` prints that native scenario's IR and machine code instead.

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::missing_panics_doc)]

use std::cell::Cell;
use std::ffi::c_int;

use l3i::Result;
use l3i::Runtime;
use l3i::bind::Call;
use l3i::convert::{Bits64, Vector3};
use l3i::direct::field::{DirectField, FieldRead, FieldValue, TypedField};
use l3i::direct::{self, Atom, DirectAccess, DirectMetamethods};
use l3i::extension::{Extension, ExtensionDescriptor, RuntimePlan, RuntimePolicy, TagPolicy};
use l3i::ffi;
use l3i::packed::Packed;
use l3i::raster::{ClipRect, Color};
use l3i::source::{CompileOptions, LoadScope};
use l3i::stack::Scope;
use l3i::userdata::{Owned, Userdata};
use l3i::value::Function;

use crate::counter::{
    CACHE_READ_MISS, Counter, PERF_COUNT_HW_BRANCH_MISSES, PERF_COUNT_HW_CACHE_DTLB, PERF_COUNT_HW_CACHE_ITLB,
    PERF_COUNT_HW_CACHE_L1D, PERF_COUNT_HW_CACHE_L1I, PERF_COUNT_HW_CACHE_LL, PERF_COUNT_HW_CPU_CYCLES,
    PERF_COUNT_HW_INSTRUCTIONS, PERF_TYPE_HARDWARE, PERF_TYPE_HW_CACHE,
};

const CALLS: u64 = 100_000;
const ROUNDS: usize = 7;

// ---- scenarios ----------------------------------------------------------------------------------

struct Planned {
    value: Cell<f64>,
}

unsafe impl Userdata for Planned {
    const NAME: &'static str = "dream.bench.Planned";
}

struct PlannedValue;

impl DirectField<Planned> for PlannedValue {
    fn get(planned: &Planned) -> FieldValue {
        FieldValue::Number(planned.value.get())
    }
}

struct PlannedMember;

impl TypedField<Planned> for PlannedMember {
    const READ: FieldRead<Planned> = FieldRead::Member(l3i::member!(Planned, value));
}

struct PlannedNumber;

impl TypedField<Planned> for PlannedNumber {
    const READ: FieldRead<Planned> = FieldRead::Number(|planned| planned.value.get());
}

struct Nums(Vec<i64>);

impl l3i::sequence::SequenceSource for Nums {
    const NAME: &'static str = "dream.bench.Nums";
    type Item = i64;
    fn len(&self) -> usize {
        self.0.len()
    }
    fn get(&self, index: usize) -> Option<Self::Item> {
        self.0.get(index).copied()
    }
}

/// A position too precise for Luau's vector: what a hook creates as userdata.
#[cfg(feature = "jit")]
#[repr(C)]
#[derive(Clone, Copy)]
struct Vec3d([f64; 3]);

#[cfg(feature = "jit")]
unsafe impl Userdata for Vec3d {
    const NAME: &'static str = "dream.bench.Vec3d";
}

/// Four columns of four floats.
#[cfg(feature = "jit")]
#[repr(C)]
#[derive(Clone, Copy)]
struct Mat4([[f32; 4]; 4]);

#[cfg(feature = "jit")]
unsafe impl Userdata for Mat4 {
    const NAME: &'static str = "dream.bench.Mat4";
}

#[cfg(feature = "jit")]
impl Mat4 {
    fn times(&self, right: &Mat4) -> Mat4 {
        Mat4(right.0.map(|column| {
            std::array::from_fn(|row| {
                let part = |k: usize| self.0[k][row] * column[k];
                part(0) + part(1) + part(2) + part(3)
            })
        }))
    }
}

/// Lowers `a + b` on `Vec3d` and `a * b` on `Mat4`. `a - b` and `a % b`, the same product, are left
/// to the binder, to compare with.
#[cfg(feature = "jit")]
struct CreatingHooks;

#[cfg(feature = "jit")]
mod creating_hooks {
    use l3i::ffi::LUA_TUSERDATA;
    use l3i::native_code::hooks::{MetamethodSite, NativeCodeHooks, NativeContext};
    use l3i::native_code::ir::{FieldStore, HostMetamethod, IrBuilder, IrCmd, IrOp, bytecode_type};

    use super::{CreatingHooks, Mat4, Vec3d};

    fn objects(build: &mut IrBuilder<'_>, site: &MetamethodSite, tag: i32) -> [IrOp; 2] {
        let exit = build.vm_exit(site.pcpos);
        [site.lhs, site.rhs].map(|operand| {
            build.load_and_check_tag(operand, LUA_TUSERDATA as u8, exit);
            let object = build.inst(IrCmd::LOAD_POINTER, &[operand]);
            let tag = build.const_int(tag);
            build.inst(IrCmd::CHECK_USERDATA_TAG, &[object, tag, exit]);
            object
        })
    }

    fn product(context: &NativeContext<'_>, build: &mut IrBuilder<'_>, site: &MetamethodSite) -> bool {
        let Some(tag) = context.tag_of::<Mat4>() else { return false };
        let kind = build.const_tag(LUA_TUSERDATA as u8);
        let [a, b] = objects(build, site, i32::from(tag));
        let left = [0, 16, 32, 48].map(|offset| {
            let at = build.const_int(offset);
            build.inst(IrCmd::BUFFER_READF32X4, &[a, at, kind])
        });
        let columns = [(0, 0), (16, 16), (32, 32), (48, 48)].map(|(offset, field)| {
            let parts = [(0, left[0]), (4, left[1]), (8, left[2]), (12, left[3])].map(|(lane, column)| {
                let at = build.const_int(offset + lane);
                let factor = build.inst(IrCmd::BUFFER_READF32, &[b, at, kind]);
                let spread = build.inst(IrCmd::FLOAT_TO_VEC, &[factor]);
                build.inst(IrCmd::MUL_VEC, &[column, spread])
            });
            let sum = parts.into_iter().reduce(|sum, part| build.inst(IrCmd::ADD_VEC, &[sum, part])).unwrap();
            (field, FieldStore::F32x4(sum))
        });
        build.new_userdata::<Mat4>(context, site.pcpos, site.result_reg, &columns)
    }

    impl NativeCodeHooks for CreatingHooks {
        fn userdata_metamethod_type(
            &self,
            context: &NativeContext<'_>,
            lhs: u8,
            rhs: u8,
            method: HostMetamethod,
        ) -> u8 {
            let own = match method {
                HostMetamethod::Add => context.userdata_type_of::<Vec3d>(),
                HostMetamethod::Mul => context.userdata_type_of::<Mat4>(),
                _ => None,
            };
            own.filter(|own| lhs == *own && rhs == *own).unwrap_or(bytecode_type::ANY)
        }

        fn userdata_metamethod(
            &self,
            context: &NativeContext<'_>,
            build: &mut IrBuilder<'_>,
            site: MetamethodSite,
        ) -> bool {
            let own = self.userdata_metamethod_type(context, site.lhs_type, site.rhs_type, site.method);
            if own == bytecode_type::ANY {
                return false;
            }
            if site.method == HostMetamethod::Mul {
                return product(context, build, &site);
            }
            let Some(tag) = context.tag_of::<Vec3d>() else { return false };
            let kind = build.const_tag(LUA_TUSERDATA as u8);
            let [a, b] = objects(build, &site, i32::from(tag));
            let sums = [(0, 0), (8, 8), (16, 16)].map(|(offset, field)| {
                let at = build.const_int(offset);
                let left = build.inst(IrCmd::BUFFER_READF64, &[a, at, kind]);
                let right = build.inst(IrCmd::BUFFER_READF64, &[b, at, kind]);
                (field, FieldStore::F64(build.inst(IrCmd::ADD_NUM, &[left, right])))
            });
            build.new_userdata::<Vec3d>(context, site.pcpos, site.result_reg, &sums)
        }
    }
}

struct PlannedExtension;

impl Extension for PlannedExtension {
    fn id(&self) -> &'static str {
        "dream.bench"
    }

    fn describe(&self, d: &mut ExtensionDescriptor) -> Result<()> {
        let mut planned = d.userdata::<Planned>("dream.bench.Planned");
        planned.tag(TagPolicy::Required);
        planned.method("get", |p: &Planned| p.value.get()).untyped();
        planned.method("addTwo", |p: &Planned, a: f64, b: f64| p.value.get() + a + b).untyped();
        planned.getter("value", |p: &Planned| p.value.get()).untyped();
        planned.field::<PlannedValue>("field").untyped();
        planned.field::<PlannedMember>("member").untyped();
        planned.field::<PlannedNumber>("number").untyped();
        #[cfg(feature = "jit")]
        {
            let mut vec3d = d.userdata::<Vec3d>("dream.bench.Vec3d");
            vec3d.tag(TagPolicy::Required);
            vec3d.metamethod("__add", |a: &Vec3d, b: &Vec3d| Owned(Vec3d(std::array::from_fn(|i| a.0[i] + b.0[i]))));
            vec3d.metamethod("__sub", |a: &Vec3d, b: &Vec3d| Owned(Vec3d(std::array::from_fn(|i| a.0[i] - b.0[i]))));
            let mut mat4 = d.userdata::<Mat4>("dream.bench.Mat4");
            mat4.tag(TagPolicy::Required);
            mat4.metamethod("__mul", |a: &Mat4, b: &Mat4| Owned(a.times(b)));
            mat4.metamethod("__mod", |a: &Mat4, b: &Mat4| Owned(a.times(b)));
            d.native_hooks(CreatingHooks);
            let mat4 = |x: f64| Owned(Mat4([[x as f32, 0.5, 0.25, 0.0]; 4]));
            d.module("@dream/bench").function("mat4", mat4).untyped();
            d.module("@dream/bench").function("vec3d", |x: f64, y: f64, z: f64| Owned(Vec3d([x, y, z]))).untyped();
        }
        d.sequence::<Nums>("dream.bench.Nums").tag(TagPolicy::Preferred).item_type("number");
        d.module("@dream/bench")
            .function("new", |v: f64| Owned(Planned { value: Cell::new(v) }))
            .untyped()
            .function("nums", |call: &Call, n: f64| {
                l3i::sequence::Sequence::push(call, Nums((0..n as i64).collect())).map(l3i::value::Value::store)?
            })
            .untyped()
            .untyped()
            .function("zero", || 7.0f64)
            .untyped()
            .function("two", |a: f64, b: f64| a + b)
            .untyped()
            .function("vec", |v: Vector3| f64::from(v.x))
            .untyped()
            .function("packed", |c: Packed<Color>| f64::from(c.0.r))
            .untyped()
            .function("bits", |b: Bits64| (b.0 & 0xFFFF) as f64)
            .untyped()
            .function("four", |a: Vector3, b: Vector3, c: Packed<Color>, d: Packed<ClipRect>| {
                f64::from(a.x + b.y) + f64::from(c.0.r) + f64::from(d.0.max_x)
            })
            .untyped();
        Ok(())
    }
}

/// The VM floor for a userdata method call: a typed direct handler that pushes a number and
/// nothing else, no binder involved.
struct Direct {
    value: Cell<f64>,
}

unsafe impl Userdata for Direct {
    const NAME: &'static str = "dream.bench.Direct";
}

impl DirectAccess for Direct {
    fn direct_index(call: &Call<'_>, data: &Direct, _: Atom, _: &mut u16) -> Result<direct::Dispatch> {
        call.push(&data.value.get())?;
        Ok(direct::Dispatch::Handled)
    }

    fn direct_namecall(call: &Call<'_>, data: &Direct, _: Atom, _: &mut u16) -> Result<Option<c_int>> {
        call.push(&data.value.get())?;
        Ok(Some(1))
    }
}

const DIRECT: DirectMetamethods = DirectMetamethods { index: true, newindex: false, namecall: true };

unsafe extern "C-unwind" fn raw_add(state: *mut ffi::lua_State) -> c_int {
    // SAFETY: a plain C function called by Luau with two numbers.
    unsafe {
        ffi::lua_pushnumber(state, ffi::lua_tonumber(state, 1) + ffi::lua_tonumber(state, 2));
        1
    }
}

fn runtime() -> Runtime {
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/bench", "bench"))
        .extension(PlannedExtension)
        .finalize()
        .unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    l3i::userdata::tagged::register::<Direct>(&runtime, 200, |ty| {
        ty.property("value", |d: &Direct| d.value.get())?;
        ty.method("get", |d: &Direct| d.value.get())?;
        ty.direct_dispatch::<Direct>(DIRECT)
    })
    .unwrap();
    direct::register::<Direct>(&runtime, DIRECT).unwrap();
    runtime
        .stack()
        .with_frame(|frame| {
            l3i::userdata::tagged::push(frame, Direct { value: Cell::new(7.0) })?;
            frame.set_global("direct")
        })
        .unwrap();
    runtime
        .stack()
        .with_frame(|frame| {
            // SAFETY: a plain C function with a static debug name.
            unsafe { frame.push_c_function(raw_add, c"dream.bench.rawAdd".as_ptr()).unwrap() };
            frame.set_global("raw_add")
        })
        .unwrap();
    // Through the packed carrier, whichever it is.
    runtime.set_global("color", &Color::WHITE.pack()).unwrap();
    runtime.set_global("clip", &ClipRect::ALL.pack()).unwrap();
    runtime.initialize("planned = bench.new(7) hoisted = vector.create(1, 2, 3) seq = bench.nums(16)").unwrap();
    runtime
}

fn looped(runtime: &Runtime, body: &str) -> Function {
    runtime
        .load_function(&format!(
            "return function() local bench, planned, hoisted, color, clip, raw_add, direct, seq = bench, planned, hoisted, color, clip, raw_add, direct, seq \
             local s = 0 for i = 1, {CALLS} do {body} end return s end"
        ))
        .unwrap()
}

/// Every counter the table reports, in column order. Instructions and cycles are required; a
/// cache or branch counter the CPU does not expose leaves its column blank.
const COLUMNS: &[(&str, u32, u64)] = &[
    ("instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS),
    ("cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES),
    ("L1D miss", PERF_TYPE_HW_CACHE, PERF_COUNT_HW_CACHE_L1D | CACHE_READ_MISS),
    ("L1I miss", PERF_TYPE_HW_CACHE, PERF_COUNT_HW_CACHE_L1I | CACHE_READ_MISS),
    ("LLC miss", PERF_TYPE_HW_CACHE, PERF_COUNT_HW_CACHE_LL | CACHE_READ_MISS),
    ("dTLB miss", PERF_TYPE_HW_CACHE, PERF_COUNT_HW_CACHE_DTLB | CACHE_READ_MISS),
    ("iTLB miss", PERF_TYPE_HW_CACHE, PERF_COUNT_HW_CACHE_ITLB | CACHE_READ_MISS),
    ("branch miss", PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES),
];

pub fn main() {
    let counters: Vec<Option<Counter>> =
        COLUMNS.iter().map(|(_, kind, config)| Counter::open(*kind, *config)).collect();
    if counters[0].is_none() || counters[1].is_none() {
        eprintln!("perf counters unavailable (perf_event_paranoid > 2, or not Linux); nothing measured");
        return;
    }
    let runtime = runtime();
    let scenarios: &[(&str, &str)] = &[
        ("loop only", "s = i"),
        ("raw lua_CFunction (f64, f64)", "s = raw_add(i, 1)"),
        ("bound () -> f64", "s = bench.zero()"),
        ("bound (f64, f64) -> f64", "s = bench.two(i, 1)"),
        ("bound (Vector3) -> f64", "s = bench.vec(hoisted)"),
        ("bound (Bits64) -> f64", "s = bench.bits(color)"),
        ("bound (Packed<Color>) -> f64", "s = bench.packed(color)"),
        ("bound (V, V, Packed, Packed) -> f64", "s = bench.four(hoisted, hoisted, color, clip)"),
        ("typed direct namecall (VM floor)", "s = direct:get()"),
        ("planned method () -> f64", "s = planned:get()"),
        ("planned method (f64, f64) -> f64", "s = planned:addTwo(i, 1)"),
        ("planned getter", "s = planned.value"),
        ("planned direct field", "s = planned.field"),
        ("planned sequence [i]", "s = seq[7]"),
        ("planned sequence #", "s = #seq"),
    ];
    // `L3I_SCENARIO=<name>` runs one scenario for `L3I_ROUNDS` rounds (a profiling workload).
    let only = std::env::var("L3I_SCENARIO").ok();
    let rounds: usize = std::env::var("L3I_ROUNDS").ok().and_then(|r| r.parse().ok()).unwrap_or(ROUNDS);
    let functions: Vec<(&str, Function)> = scenarios
        .iter()
        .filter(|(name, _)| only.as_deref().is_none_or(|only| only == *name || *name == "loop only"))
        .map(|(name, body)| (*name, looped(&runtime, body)))
        .collect();
    report(&runtime, &counters, rounds, "loop only", &functions);
    inlined(&counters, rounds, only.as_deref());
    #[cfg(feature = "jit")]
    native(&counters, rounds, only.as_deref());
}

/// Interpreted calls with Luau's inliner on (`Runtime::set_jit_inliner`). Optimization level 1
/// leaves the calls for it: the compiler inlines these itself at level 2.
fn inlined(counters: &[Option<Counter>], rounds: usize, only: Option<&str>) {
    let runtime = Runtime::new().unwrap();
    runtime.sandbox_luau().unwrap();
    runtime.set_jit_inliner(true);
    let scenarios: &[(&str, &str)] = &[
        ("inliner: loop only", "s = i"),
        ("inliner: call (a, b)", "s = add(i, 1)"),
        ("inliner: call with a constant argument", "s = step(i, 1, 2)"),
    ];
    let options = CompileOptions { optimization_level: 1, ..CompileOptions::default() };
    let functions: Vec<(&str, Function)> = scenarios
        .iter()
        .filter(|(name, _)| only.is_none_or(|only| only == *name || *name == "inliner: loop only"))
        .map(|(name, body)| {
            let source = format!(
                "local function add(a, b) return a + b end\n\
                 local function step(a, b, mode) local r = a + b if mode == 1 then r = r * 2 elseif mode == 2 then r = r - 1 end return r end\n\
                 return function() local s = 0 for i = 1, {CALLS} do {body} end return s end"
            );
            let stack = runtime.stack();
            let chunk = stack.load_source("=inlined", &source, &options).unwrap();
            (*name, chunk.invoke::<Function, _>(&stack, ()).unwrap())
        })
        .collect();
    println!();
    report(&runtime, counters, rounds, "inliner: loop only", &functions);
}

/// Prints one table: every function's counters per call, less the first row's (the loop alone),
/// the minimum over `rounds` runs each.
fn report(
    runtime: &Runtime,
    counters: &[Option<Counter>],
    rounds: usize,
    baseline_name: &str,
    functions: &[(&str, Function)],
) {
    let mut baseline = vec![0u64; COLUMNS.len()];
    print!("{:<44}", "scenario");
    for (label, _, _) in COLUMNS {
        print!(" {label:>12}");
    }
    println!();
    for (name, function) in functions {
        let stack = runtime.stack();
        // The minimum over the rounds for every counter: the steady state, without the round
        // that took an interrupt or a page fault.
        let mut best = vec![u64::MAX; COLUMNS.len()];
        for _ in 0..rounds {
            let mut run = || {
                function.invoke::<f64, _>(&stack, ()).unwrap();
            };
            for (column, counter) in counters.iter().enumerate() {
                if let Some(counter) = counter {
                    best[column] = best[column].min(counter.measure(&mut run));
                }
            }
        }
        let is_baseline = *name == baseline_name;
        print!("{name:<44}");
        for (column, counter) in counters.iter().enumerate() {
            if counter.is_none() {
                print!(" {:>12}", "-");
                continue;
            }
            let total = if is_baseline { best[column] } else { best[column].saturating_sub(baseline[column]) };
            let per_call = total as f64 / CALLS as f64;
            if column < 2 {
                print!(" {per_call:>12.1}");
            } else {
                print!(" {per_call:>12.3}");
            }
        }
        if is_baseline {
            baseline = best;
            println!("   (per iteration, subtracted below)");
        } else {
            println!();
        }
    }
}

#[cfg(all(feature = "jit", feature = "soft-render"))]
const VERTICES: &str = "local V: dream_soft_render_Vertices = soft.vertices()\n";
#[cfg(all(feature = "jit", not(feature = "soft-render")))]
const VERTICES: &str = "";

#[cfg(feature = "jit")]
const NATIVE: &[(&str, &str)] = &[
    ("native loop only", "s = x"),
    ("quat: four numbers (plain Luau)", "s, t, u, v = x, 0.2, 0.3, 0.9"),
    ("quat: table { x, y, z, w } (plain Luau)", "s = { x, 0.2, 0.3, 0.9 }"),
    ("quat: binder quat.fromXYZW", "s = quat.fromXYZW(x, 0.2, 0.3, 0.9)"),
    ("quat: lowered Q:fromXYZW", "s = Q:fromXYZW(x, 0.2, 0.3, 0.9)"),
    (
        "rotate: four numbers, vector math (plain Luau)",
        "local axis = vector.create(x, 0.2, 0.3) local twice = 2 * vector.cross(axis, p) s = p + 0.9 * twice + vector.cross(axis, twice)",
    ),
    ("rotate: lowered Q:fromXYZW + Q:rotate", "local q = Q:fromXYZW(x, 0.2, 0.3, 0.9) s = Q:rotate(q, p)"),
    ("rotate: lowered Q:rotate of a packed rotation", "s = Q:rotate(r, p)"),
    // The two shapes the packed carrier budgets tell apart: a result that lands in its local,
    // and one that is reassigned to a value the next call reads (a store-forwarding stall on
    // the light userdata carrier).
    ("mul: lowered Q:mul into a local", "s = Q:mul(r, r)"),
    ("mul: lowered Q:mul reassigned, acc = Q:mul(acc, r)", "acc = Q:mul(acc, r)"),
    ("color: four numbers (plain Luau)", "s, t, u, v = i % 256, 40, 40, 255"),
    ("color: binder raster.rgba8", "s = raster.rgba8(i % 256, 40, 40, 255)"),
    ("color: lowered C:rgba8", "s = C:rgba8(i % 256, 40, 40, 255)"),
    ("color: lowered C:rgba8 into a fresh local, C:red", "local c = C:rgba8(i % 256, 40, 40, 255) s = C:red(c)"),
    // What no hook lowers: Luau's own native path to a userdata's direct handlers.
    ("userdata: method () -> f64", "s = planned:get()"),
    ("userdata: method (f64, f64) -> f64", "s = planned:addTwo(x, 1)"),
    ("userdata: getter", "s = planned.value"),
    ("userdata: direct field", "s = planned.field"),
    ("userdata: typed field, computed", "s = planned.number"),
    ("userdata: typed field, member", "s = planned.member"),
    ("table: method with a metatable __index", "s = object:get()"),
    // A result too big for 64 bits: made by the binder, and by a hook.
    ("buffer: vector:writef32x3", "p:writef32x3(bytes, i % 4)"),
    (
        "buffer: three buffer.writef32",
        "local at = i % 4 buffer.writef32(bytes, at, p.x) buffer.writef32(bytes, at + 4, p.y) buffer.writef32(bytes, at + 8, p.z)",
    ),
    #[cfg(feature = "soft-render")]
    ("buffer: lowered Vertices:write", "s = V:write(bytes, i % 4, p, p, tint)"),
    ("vec3d: binder a - b", "s = near - far"),
    ("vec3d: lowered a + b", "s = near + far"),
    ("vec3d: binder a - b - a - b", "s = near - far - near - far"),
    ("vec3d: lowered a + b + a + b", "s = near + far + near + far"),
    ("mat4: binder product", "s = turn % move"),
    ("mat4: lowered product", "s = turn * move"),
    ("mat4: binder product of three", "s = turn % move % turn"),
    ("mat4: lowered product of three", "s = turn * move * turn"),
];

/// Packed rotations and colors in natively compiled code: the lowered receivers against the
/// binder and against plain Luau values (numbers, tables, vectors). Every body computes a varying
/// component first, so nothing is hoisted, and the loop row does that alone.
#[cfg(feature = "jit")]
fn native(counters: &[Option<Counter>], rounds: usize, only: Option<&str>) {
    use l3i::extension::NativeCodePolicy;
    use l3i::native_code::NativeCodeMode;
    use l3i::quat::QuatExtension;
    use l3i::raster::RasterExtension;
    use l3i::runtime::{CallContext, MemoryCategory};
    use l3i::sandbox::{InstanceSpec, SandboxOptions};

    let policy = RuntimePolicy::new()
        .compat_global("@dream/quat", "quat")
        .compat_global("@dream/raster", "raster")
        .compat_global("@dream/bench", "bench")
        .native_code(NativeCodePolicy { mode: NativeCodeMode::Eager, ..NativeCodePolicy::default() });
    #[cfg(feature = "soft-render")]
    let policy = policy.compat_global("@dream/soft-render", "soft");
    let plan = RuntimePlan::builder()
        .policy(policy)
        .extension(QuatExtension)
        .extension(RasterExtension)
        .extension(PlannedExtension);
    #[cfg(feature = "soft-render")]
    let plan = plan.extension(l3i::soft_render::SoftRenderExtension);
    let plan = plan.finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    if !runtime.native_code().is_some_and(l3i::native_code::NativeCodeGen::is_available) {
        eprintln!("no Luau code generator on this platform; the native table is skipped");
        return;
    }
    let sandbox = runtime
        .sandbox(|_| {}, SandboxOptions { compile_options: runtime.compile_options(), ..SandboxOptions::default() })
        .unwrap();
    let loader = runtime.load_function("return function(name) error('module ' .. name .. ' not found') end").unwrap();
    let instance = sandbox
        .new_instance(&runtime, &InstanceSpec { name: "n", packages: &[], hidden_data: None, loader: &loader })
        .unwrap();
    let functions: Vec<(&str, Function)> = NATIVE
        .iter()
        .filter(|(name, _)| only.is_none_or(|only| only == *name || *name == "native loop only"))
        .map(|(name, body)| {
            let template = sandbox
                .load_template(
                    &runtime,
                    "native.lua",
                    &format!(
                        "--!native\nlocal Q: dream_quat_Math = quat.math()\nlocal C: dream_raster_Math = raster.math()\n\
                         local r = quat.axisAngle(vector.create(0, 0, 1), 0.3)\nlocal p = vector.create(1, 2, 3)\nlocal sink\n\
                         local planned: dream_bench_Planned = bench.new(7)\n{VERTICES}local bytes = buffer.create(64)\nlocal tint = raster.rgb8(1, 2, 3)\nlocal turn: dream_bench_Mat4, move: dream_bench_Mat4 = bench.mat4(0.1), bench.mat4(0.2)\nlocal near: dream_bench_Vec3d, far: dream_bench_Vec3d = bench.vec3d(1, 2, 3), bench.vec3d(4, 5, 6)\nlocal Object = table.freeze({{ __index = table.freeze({{ get = function(self) return self.value end }}) }})\n\
                         local object = setmetatable({{ value = 7 }}, Object)\n\
                         return function() local s, t, u, v = 0, 0, 0, 0 local acc = r for i = 1, {CALLS} do local x = 0.1 + (i % 64) * 0.01 {body} end sink = {{ s, t, u, v, acc }} return 0 end"
                    ),
                )
                .unwrap();
            let results =
                sandbox.run(&runtime, &template, &instance, CallContext { id: 1, category: MemoryCategory(0) }).unwrap();
            (*name, Function::from_value(results.into_iter().next().unwrap()).unwrap())
        })
        .collect();
    // `L3I_ASSEMBLY=<name>` prints that scenario's IR and machine code instead.
    if let Ok(wanted) = std::env::var("L3I_ASSEMBLY") {
        use l3i::native_code::AssemblyOptions;
        let generator = runtime.native_code().unwrap();
        for (name, function) in functions.iter().filter(|(name, _)| *name == wanted) {
            let text = runtime
                .stack()
                .with_frame(|frame| {
                    let view = function.push_to(frame)?;
                    generator.assembly(
                        frame,
                        view.index(),
                        AssemblyOptions { include_ir: true, ..AssemblyOptions::default() },
                    )
                })
                .unwrap();
            println!("{name}\n{text}");
        }
        return;
    }
    println!();
    report(&runtime, counters, rounds, "native loop only", &functions);
}
