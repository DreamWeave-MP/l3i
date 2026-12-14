//! `TypedField`: the same answers interpreted and natively compiled, and native code that reads the
//! field itself.

use std::cell::Cell;

use l3i::Runtime;
use l3i::convert::Vector3;
use l3i::direct::field::{FieldRead, TypedField};
use l3i::extension::{Extension, ExtensionDescriptor, NativeCodePolicy, RuntimePlan, RuntimePolicy, TagPolicy};
use l3i::native_code::{AssemblyOptions, NativeCodeGen, NativeCodeMode};
use l3i::source::LoadScope;
use l3i::userdata::{Owned, Userdata};
use l3i::value::Function;

/// Declared so that every member's offset differs and some are unaligned for the next size up.
#[repr(C)]
struct Everything {
    flag: bool,
    tiny: i8,
    byte: u8,
    short: i16,
    word: u16,
    int: i32,
    uint: u32,
    single: f32,
    double: Cell<f64>,
    place: Cell<Vector3>,
}

unsafe impl Userdata for Everything {
    const NAME: &'static str = "dreamweave.tests.Everything";
}

macro_rules! members {
    ($($name:ident => $field:ident),*) => {
        $(
            struct $name;
            impl TypedField<Everything> for $name {
                const READ: FieldRead<Everything> = FieldRead::Member(l3i::member!(Everything, $field));
            }
        )*
    };
}

members! {
    Flag => flag, Tiny => tiny, Byte => byte, Short => short, Word => word, Int => int, Uint => uint,
    Single => single, Double => double, Place => place
}

struct Twice;
impl TypedField<Everything> for Twice {
    const READ: FieldRead<Everything> = FieldRead::Number(|e| e.double.get() * 2.0);
}

struct Negative;
impl TypedField<Everything> for Negative {
    const READ: FieldRead<Everything> = FieldRead::Boolean(|e| e.double.get() < 0.0);
}

struct Mirrored;
impl TypedField<Everything> for Mirrored {
    const READ: FieldRead<Everything> = FieldRead::Vector(|e| {
        let place = e.place.get();
        Vector3::new(-place.x, -place.y, -place.z)
    });
}

struct Fields;

impl Extension for Fields {
    fn id(&self) -> &'static str {
        "test.fields"
    }

    fn describe(&self, d: &mut ExtensionDescriptor) -> l3i::Result<()> {
        let mut ty = d.userdata::<Everything>("test.Everything");
        ty.tag(TagPolicy::Required).compiler_type(l3i::extension::CompilerTypePolicy::Required);
        ty.field::<Flag>("flag").signature("boolean");
        ty.field::<Tiny>("tiny").signature("number");
        ty.field::<Byte>("byte").signature("number");
        ty.field::<Short>("short").signature("number");
        ty.field::<Word>("word").signature("number");
        ty.field::<Int>("int").signature("number");
        ty.field::<Uint>("uint").signature("number");
        ty.field::<Single>("single").signature("number");
        ty.field::<Double>("double").signature("number");
        ty.field::<Place>("place").signature("vector");
        ty.field::<Twice>("twice").signature("number");
        ty.field::<Negative>("negative").signature("boolean");
        ty.field::<Mirrored>("mirrored").signature("vector");
        ty.method("set", |e: &Everything, to: f64| e.double.set(to)).signature("(self, to: number)");
        d.module("@test/fields")
            .function("new", |high: bool| {
                Owned(if high {
                    Everything {
                        flag: true,
                        tiny: i8::MAX,
                        byte: u8::MAX,
                        short: i16::MAX,
                        word: u16::MAX,
                        int: i32::MAX,
                        uint: u32::MAX,
                        single: 0.1,
                        double: Cell::new(1e300),
                        place: Cell::new(Vector3::new(1.5, -2.5, 3.5)),
                    }
                } else {
                    Everything {
                        flag: false,
                        tiny: i8::MIN,
                        byte: 0,
                        short: i16::MIN,
                        word: 0,
                        int: i32::MIN,
                        uint: 0,
                        single: f32::MIN_POSITIVE,
                        double: Cell::new(-0.5),
                        place: Cell::new(Vector3::new(0.0, 0.0, -0.0)),
                    }
                })
            })
            .signature("(high: boolean) -> test_Everything");
        Ok(())
    }
}

fn runtime(mode: NativeCodeMode) -> Option<Runtime> {
    let policy = RuntimePolicy::new()
        .compat_global("@test/fields", "fields")
        .native_code(NativeCodePolicy { mode, ..NativeCodePolicy::default() });
    let plan = RuntimePlan::builder().policy(policy).extension(Fields).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let native = runtime.native_code().is_some_and(NativeCodeGen::is_available);
    (native || mode == NativeCodeMode::Off).then_some(runtime)
}

/// Without inlining: the main chunk runs once, so Luau leaves it and what it inlined interpreted.
fn load(runtime: &Runtime, source: &str) -> Function {
    let mut options = runtime.compile_options();
    options.optimization_level = 1;
    options.type_info_level = 1;
    runtime.stack().load_source("=fields", source, &options).unwrap()
}

fn ir(runtime: &Runtime, function: &Function) -> String {
    let options = AssemblyOptions { include_ir: true, include_assembly: false, ..AssemblyOptions::default() };
    runtime
        .stack()
        .with_frame(|frame| {
            let view = function.push_to(frame)?;
            runtime.native_code().unwrap().assembly(frame, view.index(), options)
        })
        .unwrap()
}

const READ_ALL: &str = "local function read(e: test_Everything)\n\
        return e.flag, e.tiny, e.byte, e.short, e.word, e.int, e.uint, e.single, e.double, e.place,\n\
            e.twice, e.negative, e.mirrored\n\
    end\n";

#[test]
fn every_type_reads_the_same_interpreted_and_native() {
    let source = format!(
        "{READ_ALL}local out = {{}}\n\
         for _, high in {{ true, false }} do\n\
             for _, value in {{ read(fields.new(high)) }} do table.insert(out, `{{typeof(value)}} {{value}}`) end\n\
         end\n\
         return table.concat(out, '\\n'), read"
    );
    let expected = "boolean true\nnumber 127\nnumber 255\nnumber 32767\nnumber 65535\nnumber 2147483647\n\
        number 4294967295\nnumber 0.10000000149011612\nnumber 1e+300\nvector 1.5, -2.5, 3.5\nnumber 2e+300\n\
        boolean false\nvector -1.5, 2.5, -3.5\nboolean false\nnumber -128\nnumber 0\nnumber -32768\nnumber 0\n\
        number -2147483648\nnumber 0\nnumber 1.1754943508222875e-38\nnumber -0.5\nvector 0, 0, -0\nnumber -1\n\
        boolean true\nvector -0, -0, 0";
    for mode in [NativeCodeMode::Off, NativeCodeMode::Eager] {
        let Some(runtime) = runtime(mode) else { continue };
        let main = load(&runtime, &source);
        let (found, read): (String, Function) = main.invoke(&runtime.stack(), ()).unwrap();
        assert_eq!(found, expected, "{mode:?}");
        if mode == NativeCodeMode::Eager {
            let ir = ir(&runtime, &read);
            assert_eq!(ir.matches("CALL_ATOMIC_NOGC").count(), 3, "{ir}");
            assert_eq!(ir.matches("= BUFFER_READ").count(), 10, "{ir}");
            assert!(!ir.contains("FALLBACK_GETTABLEKS") && !ir.contains("GET_TABLE"), "{ir}");
        }
    }
}

/// Luau keeps a loaded member for the next read, and has to load it again after a call.
#[test]
fn a_member_is_read_again_after_a_call() {
    let Some(runtime) = runtime(NativeCodeMode::Eager) else { return };
    let source = "local function around(e: test_Everything)\n\
            local before, twice = e.double, e.twice\n\
            e:set(7)\n\
            return before, twice, e.double, e.twice\n\
        end\n\
        return around(fields.new(false))";
    let found: (f64, f64, f64, f64) = load(&runtime, source).invoke(&runtime.stack(), ()).unwrap();
    assert_eq!(found, (-0.5, -1.0, 7.0, 14.0));
}

/// A receiver that is not what it was annotated as takes the ordinary path, and its error.
#[test]
fn another_receiver_takes_the_ordinary_path() {
    let Some(runtime) = runtime(NativeCodeMode::Eager) else { return };
    let source = "local function read(which, e: test_Everything)\n\
            local value: test_Everything = which and e or { twice = 'a table' } :: any\n\
            return value.twice\n\
        end\n\
        local ok, message = pcall(function(nothing: test_Everything) return nothing.twice end, nil :: any)\n\
        return read(true, fields.new(false)), read(false, fields.new(false)), ok, message";
    let (number, table, ok, message): (f64, String, bool, String) =
        load(&runtime, source).invoke(&runtime.stack(), ()).unwrap();
    assert_eq!((number, table.as_str(), ok), (-1.0, "a table", false));
    assert!(message.contains("attempt to index nil with 'twice'"), "{message}");
}

struct Plain;
impl l3i::direct::field::DirectField<Everything> for Plain {
    fn get(_: &Everything) -> l3i::direct::field::FieldValue {
        l3i::direct::field::FieldValue::Number(7.0)
    }
}

/// Luau calls the handler registered last, so native code reads the field as that one does.
#[test]
fn a_field_registered_again_reads_as_the_last_one_everywhere() {
    use l3i::direct::field::register;
    for mode in [NativeCodeMode::Off, NativeCodeMode::Eager] {
        let Some(runtime) = runtime(mode) else { continue };
        register::<Everything, Twice>(&runtime, "double").unwrap();
        // The name makes different bytecode: native code is used again for the same bytecode.
        let read = |id: u32| -> f64 {
            let source = format!(
                "local function read{id}(e: test_Everything) return e.double end return read{id}(fields.new(true))"
            );
            load(&runtime, &source).invoke(&runtime.stack(), ()).unwrap()
        };
        assert_eq!(read(1).to_bits(), 2e300_f64.to_bits(), "{mode:?}");
        register::<Everything, Plain>(&runtime, "double").unwrap();
        assert_eq!(read(2).to_bits(), 7.0_f64.to_bits(), "{mode:?}");
    }
}
