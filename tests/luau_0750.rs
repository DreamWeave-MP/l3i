//! What moving to Luau 0.750 changed: the fixes it still gates, each of them something a script or
//! a host can meet.

use l3i::Runtime;
use l3i::source::{CompileOptions, LoadScope};

/// What `source` returns, at every optimization level that changes how it is compiled.
fn results(source: &str) -> Vec<String> {
    let runtime = Runtime::new().unwrap();
    let stack = runtime.stack();
    (0..=2)
        .map(|optimization_level| {
            let options = CompileOptions { optimization_level, ..CompileOptions::default() };
            stack.load_source("=script", source, &options).unwrap().invoke(&stack, ()).unwrap()
        })
        .collect()
}

/// `LuauCompileConstantRecordFix`: a value that was a constant in one copy of inlined or unrolled
/// code, and a table in the next, stayed the constant.
#[test]
fn a_table_replaces_the_constant_of_the_copy_before() {
    let inlined = r"
        local function same(o) return o end
        local function pick(on) return same(if on then { flag = true } else nil) end
        local first, second = pick(false), pick(true)
        return `{first} {type(second)}`
    ";
    assert_eq!(results(inlined), ["nil table"; 3]);
    let unrolled = r"
        local result
        for i = 1, 2 do result = if i == 1 then 123 else {} end
        return type(result)
    ";
    assert_eq!(results(unrolled), ["table"; 3]);
}
