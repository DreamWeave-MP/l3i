//! Selective library opening, Luau's own sandbox, registered C libraries, table utilities,
//! comparison and concatenation through metamethods, the string builder, environments for
//! loaded chunks, compile-time library members, and the inliner toggle.

use std::ffi::c_int;
use std::rc::Rc;

use l3i::Runtime;
use l3i::ffi;
use l3i::libraries::{Library, StringBuilder};
use l3i::source::{CompileConstant, CompileOptions, LibraryMembers};
use l3i::thread::Resume;
use l3i::value::{Function, Table, Value};

#[test]
fn libraries_open_one_at_a_time() {
    let runtime = Runtime::builder().standard_libraries(false).build().unwrap();
    runtime.open_library(Library::Base).unwrap();
    runtime.open_library(Library::Math).unwrap();
    runtime.exec("assert(math.sqrt(16) == 4) assert(string == nil) assert(type(pcall) == 'function')").unwrap();
    // The first chunk sealed the globals: a library opened after it has nowhere to go.
    assert!(runtime.open_library(Library::String).is_err());
    let later = Runtime::builder().standard_libraries(false).build().unwrap();
    later.open_library(Library::Base).unwrap();
    later.open_library(Library::String).unwrap();
    later.exec("assert(string.rep('a', 3) == 'aaa')").unwrap();
    assert_eq!(Library::STANDARD.len(), 11);
    assert_eq!(Library::Vector.global_name(), "vector");
}

#[test]
fn luau_sandbox_freezes_globals_and_threads_get_sealed_proxies() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("shared = 1").unwrap();
    runtime.sandbox_luau().unwrap();
    let error = runtime.exec("shared = 2").unwrap_err().to_string();
    assert!(error.contains("readonly") || error.contains("read-only"), "{error}");
    assert!(runtime.exec("math.sqrt = nil").is_err());
    let thread = runtime.new_thread().unwrap();
    thread.sandbox(&runtime.stack()).unwrap();
    let load = |thread: &l3i::thread::Thread, source: &str| -> Function {
        thread
            .with_stack(&runtime.stack(), |stack| {
                stack.with_frame(|frame| {
                    let chunk = runtime.load(frame, "=t", source, &CompileOptions::default())?;
                    Function::from_value(Value::store(chunk)?)
                })
            })
            .unwrap()
    };
    let reader = load(&thread, "return shared");
    let Resume::Finished(values) = thread.start(&runtime.stack(), &reader, ()).unwrap() else { panic!() };
    assert_eq!(values[0].with_value(&runtime.stack(), |_, v| v.read::<i32>()).unwrap(), 1);
    let thread = runtime.new_thread().unwrap();
    thread.sandbox(&runtime.stack()).unwrap();
    let writer = load(&thread, "shared = 5");
    let error = thread.start(&runtime.stack(), &writer, ()).unwrap_err().to_string();
    assert!(error.contains("readonly"), "{error}");
    runtime.exec("assert(shared == 1)").unwrap();
}

unsafe extern "C-unwind" fn twice(state: *mut ffi::lua_State) -> c_int {
    unsafe {
        ffi::lua_pushnumber(state, ffi::lua_tonumber(state, 1) * 2.0);
        1
    }
}

unsafe extern "C-unwind" fn thrice(state: *mut ffi::lua_State) -> c_int {
    unsafe {
        ffi::lua_pushnumber(state, ffi::lua_tonumber(state, 1) * 3.0);
        1
    }
}

#[test]
fn c_libraries_register_and_dotted_tables_are_found_or_created() {
    let runtime = Runtime::new().unwrap();
    let table = runtime.register_library("mathx", &[("twice", twice), ("thrice", thrice)]).unwrap();
    assert!(table.get::<Value>(&runtime.stack(), "twice").unwrap().is_function());
    // Registering again reuses the table; a non-table name is a conflict.
    runtime.register_library("mathx", &[]).unwrap();
    runtime.initialize("conflict = 1").unwrap();
    let error = runtime.register_library("conflict", &[("twice", twice)]).unwrap_err().to_string();
    assert!(error.contains("name conflict"), "{error}");
    assert!(runtime.register_library("", &[]).is_err());
    let nested = runtime.find_table("a.b.c").unwrap();
    nested.set(&runtime.stack(), "leaf", &7i32).unwrap();
    runtime.exec("assert(mathx.twice(4) == 8 and mathx.thrice(2) == 6)").unwrap();
    runtime.exec("assert(a.b.c.leaf == 7)").unwrap();
    // The globals are sealed now: no new library, no new dotted table.
    assert!(runtime.register_library("late", &[("twice", twice)]).is_err());
    assert!(runtime.find_table("late.x").is_err());
    let again = runtime.find_table("a.b").unwrap();
    assert!(again.get::<Value>(&runtime.stack(), "c").unwrap().is_table());
    let error = runtime.find_table("conflict.x").unwrap_err().to_string();
    assert!(error.contains("not a table"), "{error}");
}

#[test]
fn tables_clone_and_clear_and_values_compare_and_concatenate_through_metamethods() {
    let runtime = Runtime::new().unwrap();
    runtime
        .initialize("source = setmetatable({ 1, 2, x = 3 }, { __eq = function() return true end, __lt = function(a, b) return a.x < b.x end, __concat = function(a, b) return 'cat' end })\n\
               other = setmetatable({ x = 9 }, getmetatable(source))")
        .unwrap();
    let source = Table::from_value(runtime.global("source").unwrap()).unwrap();
    let other = Table::from_value(runtime.global("other").unwrap()).unwrap();
    let stack = runtime.stack();
    stack
        .with_frame(|frame| {
            let view = source.push_to(frame)?;
            let copy = view.clone_table(frame)?;
            assert_eq!(copy.raw_len(), 2);
            assert_eq!(copy.get_as::<i32>(frame, "x")?, 3);
            assert!(!copy.is_read_only());
            copy.clear(frame)?;
            assert_eq!(copy.raw_len(), 0);
            assert_eq!(view.raw_len(), 2, "the original is untouched");
            let other_view = other.push_to(frame)?;
            assert!(frame.equal(view.value(), other_view.value())?, "__eq");
            assert!(frame.less_than(view.value(), other_view.value())?, "__lt");
            assert!(!frame.less_than(other_view.value(), view.value())?);
            frame.push_value(view.value())?;
            frame.push_value(other_view.value())?;
            assert_eq!(frame.concat(2)?.read::<String>()?, "cat");
            frame.push_string("a").unwrap();
            frame.push_number(1.0).unwrap();
            frame.push_string("b").unwrap();
            assert_eq!(frame.concat(3)?.read::<String>()?, "a1b");
            assert!(frame.concat(99).is_err());
            Ok(())
        })
        .unwrap();
    drop(stack);
    let frozen = runtime.eval::<Table>("return table.freeze({})").unwrap();
    let error = runtime.stack().with_frame(|frame| frozen.push_to(frame)?.clear(frame)).unwrap_err().to_string();
    assert!(error.contains("readonly") || error.contains("read-only"), "{error}");
}

#[test]
fn the_string_builder_assembles_text_and_values() {
    let runtime = Runtime::new().unwrap();
    let stack = runtime.stack();
    let text = stack
        .with_frame(|frame| {
            let number = frame.push_number(42.0).unwrap();
            let mut builder = StringBuilder::new(frame);
            builder.push_str("answer=").push_value(number)?.push_bytes(b";").push_str(&"x".repeat(2000));
            let result = builder.finish();
            result.read::<String>()
        })
        .unwrap();
    assert!(text.starts_with("answer=42;"));
    assert_eq!(text.len(), "answer=42;".len() + 2000, "spilled past the inline buffer");
}

#[test]
fn chunks_load_into_a_given_environment() {
    let runtime = Runtime::new().unwrap();
    let env = Table::new(&runtime.stack(), 0, 2).unwrap();
    env.set(&runtime.stack(), "seed", &10i32).unwrap();
    let run = |source: &str| -> l3i::Result<i32> {
        runtime.stack().with_frame(|frame| {
            let chunk = runtime.load_with_env(frame, "=env", source, &CompileOptions::default(), &env)?;
            chunk.as_function()?.invoke::<i32, ()>(frame, ())
        })
    };
    assert_eq!(run("return seed + 1").unwrap(), 11);
    // The environment is sealed by the load, like the globals.
    let error = run("answer = seed + 1 return answer").unwrap_err().to_string();
    assert!(error.contains("attempt to modify a readonly table"), "{error}");
    assert!(env.get::<Value>(&runtime.stack(), "answer").unwrap().is_nil());
    assert!(env.set(&runtime.stack(), "late", &1i32).is_err(), "the host cannot write it either");
    assert!(runtime.global("answer").unwrap().is_nil());
}

struct Limits;

impl LibraryMembers for Limits {
    fn member_type(&self, library: &str, member: &str) -> Option<u8> {
        (library == "limits" && member == "max").then_some(2) // LBC_TYPE_NUMBER
    }
    fn member_constant(&self, library: &str, member: &str) -> Option<CompileConstant> {
        match (library, member) {
            ("limits", "max") => Some(CompileConstant::Number(42.0)),
            ("limits", "name") => Some(CompileConstant::String("l3i".to_owned())),
            _ => None,
        }
    }
}

#[test]
fn compile_time_library_members_fold_into_constants() {
    let runtime = Runtime::new().unwrap();
    let options = CompileOptions {
        known_libraries: vec![c"limits".to_owned()],
        library_members: Some(Rc::new(Limits)),
        ..CompileOptions::default()
    };
    // `limits` is not defined at run time: only a folded constant can make this return 42.
    let (max, name): (f64, String) = runtime
        .stack()
        .with_frame(|frame| {
            let chunk = runtime.load(frame, "=folded", "return limits.max, limits.name", &options)?;
            chunk.as_function()?.invoke::<(f64, String), ()>(frame, ())
        })
        .unwrap();
    assert_eq!((max, name.as_str()), (42.0, "l3i"));
    // Without the callbacks the same chunk indexes a nil global.
    let error = runtime
        .stack()
        .with_frame(|frame| {
            let chunk = runtime.load(frame, "=plain", "return limits.max", &CompileOptions::default())?;
            chunk.as_function()?.invoke::<f64, ()>(frame, ())
        })
        .unwrap_err()
        .to_string();
    assert!(error.contains("attempt to index nil"), "{error}");
}

#[test]
fn the_inliner_toggle_is_accepted() {
    let runtime = Runtime::new().unwrap();
    runtime.set_jit_inliner(true);
    runtime
        .exec(
            "local function f(x) return x + 1 end local s = 0 for i = 1, 1000 do s = s + f(i) end assert(s == 501500)",
        )
        .unwrap();
    runtime.set_jit_inliner(false);
    runtime.exec("assert(1 + 1 == 2)").unwrap();
}

#[test]
fn gsub_with_a_literal_pattern_substitutes_as_the_pattern_matcher_does() {
    // LuauOptimizeStringGsub searches for a pattern without special characters directly. These
    // hold on either path: the same answers came from the matcher before the flag was enabled.
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
            local function check(expected, count, ...)
                local result, n = string.gsub(...)
                assert(result == expected and n == count, `{result} ({n}), expected {expected} ({count})`)
            end
            check("hell0 w0rld", 2, "hello world", "o", "0")
            check("bbaa", 2, "aaaa", "a", "b", 2)
            check("aaaa", 0, "aaaa", "a", "b", 0)
            check("ba", 1, "aaa", "aa", "b")
            check("abcXab", 1, "abcabdab", "abd", "X")
            check("abc", 0, "abc", "zz", "y")
            check("abc", 0, "abc", "abcd", "y")
            check("", 1, "abc", "abc", "")
            check("a-b-", 2, "a\0b\0", "\0", "-")
            check("[abc] [abc]", 2, "abc abc", "abc", "[%0]")
            check("100% 100%", 2, "x x", "x", "100%%")
            check("1 y x", 1, "x y x", "x", { x = "1" }, 1)
            check("x y x", 2, "x y x", "x", function() return false end)
            check("<x> y <x>", 2, "x y x", "x", function(match) return `<{match}>` end)
            check("7 7", 2, "x x", "x", 7)
            local ok, problem = pcall(string.gsub, "abc", "b", "%2")
            assert(not ok and string.find(problem, "invalid capture index", 1, true), problem)
            ok, problem = pcall(string.gsub, "abc", "b", "%x")
            assert(not ok and string.find(problem, "invalid use of '%' in replacement string", 1, true), problem)
            "#,
        )
        .unwrap();
}

#[test]
fn table_find_finds_what_a_walk_of_the_array_does() {
    // Since 0.748 Luau always scans the array part directly when the value has no `__eq`.
    // These hold on either path: the same answers came from Luau 0.742's walk, which has no
    // such scan. A walk stops at the first nil, wherever the elements live.
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
            local function check(expected, ...)
                local found = table.find(...)
                assert(found == expected, `{found}, expected {expected}`)
            end
            local list = {1, 2, 3, 4, 5, 6, 7, 8}
            check(6, list, 6)
            check(nil, list, 9)
            check(6, list, 6, 3)
            check(nil, list, 6, 7)
            check(nil, list, 1, 100)
            check(nil, {}, 1)
            check(nil, {1, nil, 3}, 3)
            local grown = table.create(2)
            grown[1], grown[2], grown[3], grown[4] = "a", "b", "c", "d"
            check(4, grown, "d")
            local keyed = {}
            keyed[1], keyed[2], keyed[3] = "a", "b", "c"
            check(3, keyed, "c")
            check(2, {"a", "b", "b"}, "b")
            check(nil, {0 / 0}, 0 / 0)
            check(1, {0}, -0)
            check(nil, {1}, "1")
            local entry = {}
            check(2, {{}, entry, {}}, entry)
            local meta = {__eq = function(left, right) return left.id == right.id end}
            local function item(id) return setmetatable({id = id}, meta) end
            check(2, {item(1), item(2), item(2)}, item(2))
            check(nil, {item(1)}, item(2))
            local ok, problem = pcall(table.find, list, 1, 0)
            assert(not ok and string.find(problem, "index out of range", 1, true), problem)
            ok, problem = pcall(table.find, 5, 1)
            assert(not ok and string.find(problem, "table expected", 1, true), problem)
            ok, problem = pcall(table.find, list)
            assert(not ok and string.find(problem, "argument #2", 1, true), problem)
            "#,
        )
        .unwrap();
}

#[test]
fn table_create_and_clear_as_fastcalls_do_what_the_library_does() {
    // LuauCompileTableBuiltinsCreateClear makes both fastcalls, which run only in a safe
    // environment, hence the sandbox; the loop runs each call site more than once. These hold
    // on either path: the same answers came from Luau 0.742's library functions.
    let listing =
        l3i::source::disassemble("local t = table.create(2, 0) table.clear(t) return t", &CompileOptions::default())
            .unwrap();
    assert_eq!(listing.matches("FASTCALL").count(), 2, "{listing}");
    let runtime = Runtime::new().unwrap();
    runtime.sandbox_luau().unwrap();
    runtime
        .exec(
            r#"
            for _ = 1, 3 do
                local filled = table.create(3, "x")
                assert(#filled == 3 and filled[1] == "x" and filled[3] == "x" and filled[4] == nil)
                local empty = table.create(4)
                assert(#empty == 0 and next(empty) == nil)
                assert(next(table.create(0)) == nil)
                local truncated = table.create(2.5, 1)
                assert(#truncated == 2, `{#truncated}`)
                local first, second = table.create(2, 1)
                assert(#first == 2 and second == nil)
                local ok, problem = pcall(table.create, -1)
                assert(not ok and string.find(problem, "out of range", 1, true), problem)
                ok, problem = pcall(table.create, "two")
                assert(not ok, problem)

                local cleared = {1, 2, 3, name = "x"}
                table.clear(cleared)
                assert(next(cleared) == nil and #cleared == 0)
                cleared[1] = "again"
                assert(cleared[1] == "again")
                ok, problem = pcall(table.clear, table.freeze({1}))
                assert(not ok and string.find(problem, "readonly", 1, true), problem)
                ok, problem = pcall(table.clear, 5)
                assert(not ok and string.find(problem, "table expected", 1, true), problem)
            end
            "#,
        )
        .unwrap();
}
