//! The sealed-environment invariant (`src/seal.rs`): the host fills the globals, the first chunk
//! loaded seals them, and from then on nothing replaces a global binding, a library member or an
//! environment. Lexical scope, the objects globals hold, and module state stay as they were.

use l3i::Runtime;
use l3i::sandbox::SandboxOptions;

fn readonly(runtime: &Runtime, source: &str) {
    let error = runtime.exec(source).unwrap_err().to_string();
    assert!(error.contains("attempt to modify a readonly table"), "{source}: {error}");
}

#[test]
fn the_first_chunk_seals_what_the_host_set_up() {
    let runtime = Runtime::new().unwrap();
    runtime.set_global("limit", &3i32).unwrap();
    runtime.initialize("config = { depth = 1 }").unwrap();
    assert!(!runtime.is_sealed(), "neither set_global nor initialize seals");
    runtime.exec("assert(limit == 3 and config.depth == 1)").unwrap();
    assert!(runtime.is_sealed());
    // The host cannot bind anything more, through either door.
    assert!(runtime.set_global("late", &1i32).is_err());
    assert!(runtime.initialize("late = 1").is_err());
    assert!(runtime.sandbox(|_| {}, SandboxOptions::default()).is_err());
    assert!(runtime.global("late").unwrap().is_nil());
}

#[test]
fn scripts_cannot_bind_or_rebind_a_global() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("counter = 0").unwrap();
    readonly(&runtime, "fresh = 1");
    readonly(&runtime, "counter = 1");
    readonly(&runtime, "counter += 1");
    readonly(&runtime, "function helper() end");
    readonly(&runtime, "print = nil");
    readonly(&runtime, "rawset(_G, 'fresh', 1)");
    readonly(&runtime, "_G.fresh = 1");
    readonly(&runtime, "setmetatable(_G, {})");
    runtime.exec("assert(counter == 0 and fresh == nil and type(print) == 'function')").unwrap();
}

#[test]
fn libraries_and_the_string_metatable_are_frozen() {
    let runtime = Runtime::new().unwrap();
    readonly(&runtime, "math.sqrt = nil");
    readonly(&runtime, "string.rep = function() end");
    readonly(&runtime, "table.insert = nil");
    readonly(&runtime, "coroutine.wrap = nil");
    readonly(&runtime, "getmetatable('').__index = {}");
    readonly(&runtime, "getmetatable('').__index.upper = nil");
    runtime.exec("assert(('x'):upper() == 'X' and math.sqrt(4) == 2)").unwrap();
}

#[test]
fn there_is_no_setfenv_and_getfenv_only_reads() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("marker = 7").unwrap();
    runtime.exec("assert(setfenv == nil and getfenv().marker == 7 and getfenv(1) == _G)").unwrap();
    readonly(&runtime, "getfenv().marker = 8");
    readonly(&runtime, "getfenv(0).fresh = 1");
    // A chunk that mentions `getfenv` still sees the sealed environment as safe: the builtin
    // import of `math.sqrt` resolves, and the value is the library's.
    let value: f64 = runtime.eval("local env = getfenv() return math.sqrt(16) + env.marker").unwrap();
    assert!((value - 11.0).abs() < f64::EPSILON);
}

#[test]
fn locals_objects_and_coroutines_are_untouched() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("config = { depth = 1 } state = {}").unwrap();
    let value: f64 = runtime
        .eval(
            "local print, math = 1, { pi = 3 }  -- locals shadow globals
             math.pi += print
             config.depth += 1                  -- objects a global holds stay mutable
             state.seen = (state.seen or 0) + 1
             local total = 0
             local step = coroutine.wrap(function() for i = 1, 3 do total += i coroutine.yield() end end)
             step() step() step()
             local mod = {} function mod.add(a, b) return a + b end
             return math.pi + config.depth + state.seen + total + mod.add(1, 2)",
        )
        .unwrap();
    assert!((value - (4.0 + 2.0 + 1.0 + 6.0 + 3.0)).abs() < f64::EPSILON);
    let seen: f64 = runtime.eval("state.seen += 1 return state.seen").unwrap();
    assert!((seen - 2.0).abs() < f64::EPSILON, "module state survives across chunks");
}
