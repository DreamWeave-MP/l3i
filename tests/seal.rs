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

/// A load the seal refuses fails before anything changes: no library, environment or function
/// is frozen or replaced, the runtime is not sealed, and the host can mend what it set up.
#[test]
fn a_refused_environment_is_left_as_it_was() {
    for (setup, refusal) in [
        ("math = 5", "names one of Luau's libraries"),
        ("setmetatable(_G, { __index = function() end })", "__index that is not a table"),
        ("setmetatable(_G, { __index = setmetatable({}, { __newindex = {} }) })", "__newindex"),
        ("setmetatable(_G, { __mode = 'k' })", "weak table"),
        ("setmetatable(string, { __mode = 'v' })", "weak table"),
    ] {
        let runtime = Runtime::new().unwrap();
        runtime.initialize(setup).unwrap();
        let error = runtime.exec("return 1").unwrap_err().to_string();
        assert!(error.contains(refusal), "{setup}: {error}");
        assert!(!runtime.is_sealed(), "{setup}");
        // Every library, the globals and setfenv are as the host left them.
        runtime
            .initialize(
                "table.marker = 1 coroutine.marker = 1 string.marker = 1 marker = 1 \
                 assert(setfenv ~= nil) getmetatable('').marker = 1",
            )
            .unwrap();
        runtime
            .initialize("math = _G.math ~= 5 and math or {} setmetatable(_G, nil) setmetatable(string, nil)")
            .unwrap();
        runtime.exec("assert(marker == 1 and table.marker == 1 and setfenv == nil)").unwrap();
        assert!(runtime.is_sealed(), "{setup}");
    }
}

/// An environment whose chain is deeper than the seal walks is refused the same way.
#[test]
fn a_chain_too_deep_is_refused_whole() {
    let runtime = Runtime::new().unwrap();
    runtime
        .initialize(
            "local t = {} for _ = 1, 20 do t = setmetatable({}, { __index = t }) end setmetatable(_G, { __index = t })",
        )
        .unwrap();
    let error = runtime.exec("return 1").unwrap_err().to_string();
    assert!(error.contains("deeper than 16"), "{error}");
    assert!(!runtime.is_sealed());
    runtime.initialize("marker = 1 table.marker = 1 setmetatable(_G, nil)").unwrap();
    runtime.exec("assert(marker == 1)").unwrap();
}

/// The host's read-only door stays open for its own packages and shut for what the seal froze.
#[test]
fn the_host_cannot_set_a_field_of_a_sealed_table() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("package_table = { version = 1 }").unwrap();
    let table = l3i::value::Table::from_value(runtime.global("package_table").unwrap()).unwrap();
    let package = l3i::readonly::make_read_only_view(&runtime, &table).unwrap();
    runtime.set_global("pkg", &package).unwrap();
    runtime.exec("assert(pkg.version == 1)").unwrap();
    l3i::readonly::set_read_only_field(&runtime, &package, "version", &2i32).unwrap();
    runtime.exec("assert(pkg.version == 2)").unwrap();
    for name in ["math", "string", "_G"] {
        let sealed = l3i::value::Table::from_value(runtime.global(name).unwrap()).unwrap();
        let error = l3i::readonly::set_read_only_field(&runtime, &sealed, "sqrt", &1i32).unwrap_err().to_string();
        assert!(error.contains("sealed table"), "{name}: {error}");
    }
    runtime.exec("assert(type(math.sqrt) == 'function' and string.sqrt == nil and sqrt == nil)").unwrap();
}

/// A sandbox's base environment holds views of the libraries: the views and their backings are
/// sealed with it.
#[test]
fn the_host_cannot_set_a_field_of_a_sealed_library_view() {
    use l3i::runtime::{CallContext, MemoryCategory};
    use l3i::sandbox::InstanceSpec;

    let runtime = Runtime::new().unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let loader = runtime.load_function("return function(name) error('module ' .. name .. ' not found') end").unwrap();
    let instance = sandbox
        .new_instance(&runtime, &InstanceSpec { name: "n", packages: &[], hidden_data: None, loader: &loader })
        .unwrap();
    let template = sandbox.load_template(&runtime, "t", "return math").unwrap();
    let results =
        sandbox.run(&runtime, &template, &instance, CallContext { id: 1, category: MemoryCategory(0) }).unwrap();
    let view = l3i::value::Table::from_value(results.into_iter().next().unwrap()).unwrap();
    let error = l3i::readonly::set_read_only_field(&runtime, &view, "pi", &3i32).unwrap_err().to_string();
    assert!(error.contains("sealed table"), "{error}");
}

/// Luau's own sandbox freezes the globals without sealing them: the host may still set up, and
/// the first chunk seals.
#[test]
fn frozen_globals_are_not_sealed_until_a_chunk_loads() {
    let runtime = Runtime::new().unwrap();
    runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    runtime.sandbox_globals().unwrap();
    assert!(!runtime.is_sealed());
    runtime.exec("return 1").unwrap();
    assert!(runtime.is_sealed());
}

#[test]
fn a_template_reads_its_imports_where_it_runs() {
    let runtime = Runtime::new().unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    runtime.sandbox_globals().unwrap();
    let template = sandbox.load_template(&runtime, "t", "return math == getfenv().math, math.pi").unwrap();
    let f = sandbox.instantiate(&runtime, &template, None).unwrap();
    let (same, _): (bool, f64) = f.invoke(&runtime.stack(), ()).unwrap();
    assert!(same, "a template run in the real globals reads the base environment's math");
}

/// An environment of the host's own that binds a name the base environment binds differently
/// reads its own binding, whether its chain reaches the base or not.
#[test]
fn a_template_reads_the_bindings_of_a_host_environment() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("scale = 2").unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    runtime.sandbox_globals().unwrap();
    let template = sandbox.load_template(&runtime, "t", "return scale, math.floor(2.5)").unwrap();
    // It holds the libraries the template compiled for, as every environment of a template must.
    let env = runtime
        .load_function(
            "return function() local env = { scale = 3 } for _, name in { 'coroutine', 'table', 'os', 'string', \
             'bit32', 'buffer', 'utf8', 'math', 'debug', 'vector' } do env[name] = _G[name] end return env end",
        )
        .unwrap();
    let env = l3i::value::Table::from_value(env.invoke::<l3i::value::Value, _>(&runtime.stack(), ()).unwrap()).unwrap();
    let f = sandbox.instantiate(&runtime, &template, Some(&env)).unwrap();
    let (scale, floor): (f64, f64) = f.invoke(&runtime.stack(), ()).unwrap();
    assert_eq!((scale, floor), (3.0, 2.0));
    let f = sandbox.instantiate(&runtime, &template, None).unwrap();
    let (scale, _): (f64, f64) = f.invoke(&runtime.stack(), ()).unwrap();
    assert_eq!(scale, 2.0);
}

fn instance_of(runtime: &Runtime, sandbox: &l3i::sandbox::Sandbox) -> l3i::sandbox::Instance {
    let loader = runtime.load_function("return function(name) error('module ' .. name .. ' not found') end").unwrap();
    sandbox
        .new_instance(
            runtime,
            &l3i::sandbox::InstanceSpec { name: "n", packages: &[], hidden_data: None, loader: &loader },
        )
        .unwrap()
}

fn run_once(
    runtime: &Runtime,
    sandbox: &l3i::sandbox::Sandbox,
    template: &l3i::sandbox::Template,
    instance: &l3i::sandbox::Instance,
) -> f64 {
    let context = l3i::runtime::CallContext { id: 1, category: l3i::runtime::MemoryCategory(0) };
    let value = sandbox.run(runtime, template, instance, context).unwrap().into_iter().next().unwrap();
    value.with_value(&runtime.stack(), |_, view| view.read::<f64>()).unwrap()
}

/// Luau resolves a three-part import through its tables when the template loads and keeps the
/// value: an instance made after the host changed a table on the path reads the change, as the
/// chunk loaded then would. The import sits in a nested function, in a prototype of its own.
#[test]
fn a_template_reads_a_nested_import_as_it_is_when_instantiated() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("cfg = { physics = { gravity = 1 } }").unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let template = sandbox
        .load_template(&runtime, "t", "local function gravity() return cfg.physics.gravity end return gravity()")
        .unwrap();
    let instance = instance_of(&runtime, &sandbox);
    assert_eq!(run_once(&runtime, &sandbox, &template, &instance), 1.0);
    let cfg = l3i::value::Table::from_value(runtime.global("cfg").unwrap()).unwrap();
    let physics: l3i::value::Table = cfg.get(&runtime.stack(), "physics").unwrap();
    l3i::readonly::set_read_only_field(&runtime, &physics, "gravity", &2i32).unwrap();
    assert_eq!(run_once(&runtime, &sandbox, &template, &instance), 2.0);
}

/// `0` and `-0` are equal numbers but not the same divisor: an import compares by representation.
#[test]
fn a_template_tells_zero_from_negative_zero() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("scale = 0.0").unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    runtime.set_global("scale", &-0.0f64).unwrap();
    runtime.sandbox_globals().unwrap();
    let template = sandbox.load_template(&runtime, "t", "return 1 / scale").unwrap();
    let f = sandbox.instantiate(&runtime, &template, None).unwrap();
    let value: f64 = f.invoke(&runtime.stack(), ()).unwrap();
    assert_eq!(value, f64::NEG_INFINITY);
}

/// A template carries its own imports: instantiated through another sandbox, it reads that one's
/// bindings.
#[test]
fn a_template_reads_the_bindings_of_the_sandbox_that_runs_it() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("scale = 2").unwrap();
    let first = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    runtime.initialize("scale = 3").unwrap();
    let second = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let template = first.load_template(&runtime, "t", "return scale").unwrap();
    let instance = instance_of(&runtime, &second);
    assert_eq!(run_once(&runtime, &second, &template, &instance), 3.0);
    let instance = instance_of(&runtime, &first);
    assert_eq!(run_once(&runtime, &first, &template, &instance), 2.0);
}

/// A template loaded anew is initialization, as its first load was: what the load allocates is
/// the initialization category's, not the instantiating code's.
#[test]
fn a_template_loaded_anew_is_initialization() {
    use l3i::runtime::MemoryCategory;
    let initialization = MemoryCategory(5);
    let runtime = Runtime::builder().initialization_category(initialization).build().unwrap();
    runtime.initialize("scale = 2").unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    runtime.set_global("scale", &3i32).unwrap();
    let source = "local function a() return scale end local function b() return a() + 1 end return b()";
    let template = sandbox.load_template(&runtime, "t", source).unwrap();
    let before = runtime.total_bytes_in(initialization);
    // The real globals bind `scale` differently from the base environment: loaded anew.
    let f = sandbox.instantiate(&runtime, &template, None).unwrap();
    assert!(runtime.total_bytes_in(initialization) > before, "the reload's prototypes are initialization's");
    let value: f64 = f.invoke(&runtime.stack(), ()).unwrap();
    assert_eq!(value, 4.0);
}

/// The host can freeze and thaw its own tables, but not thaw one the seal froze, nor turn a sealed
/// table into a frozen package.
#[test]
fn the_host_cannot_thaw_a_sealed_table() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("own = {}").unwrap();
    runtime.exec("return 1").unwrap();
    let set = |name: &str, read_only: bool| -> l3i::Result<()> {
        let table = l3i::value::Table::from_value(runtime.global(name).unwrap()).unwrap();
        runtime.stack().with_frame(|frame| table.push_to(frame)?.set_read_only(read_only))
    };
    set("own", true).unwrap();
    set("own", false).unwrap();
    for name in ["math", "_G"] {
        let error = set(name, false).unwrap_err().to_string();
        assert!(error.contains("sealed table"), "{name}: {error}");
    }
    runtime.exec("assert(not pcall(function() math.sqrt = nil end))").unwrap();
    let math = l3i::value::Table::from_value(runtime.global("math").unwrap()).unwrap();
    let to_string = runtime.load_function("return function() return 'p' end").unwrap();
    let error = l3i::readonly::make_frozen_package(&runtime, &math, &to_string).unwrap_err().to_string();
    assert!(error.contains("already frozen"), "{error}");
}

/// A weak metatable could lose `__index` at a collection: the seal refuses it.
#[test]
fn a_weak_metatable_on_the_chain_is_refused() {
    let runtime = Runtime::new().unwrap();
    runtime.initialize("setmetatable(_G, setmetatable({ __index = { x = 1 } }, { __mode = 'k' }))").unwrap();
    let error = runtime.exec("return x").unwrap_err().to_string();
    assert!(error.contains("weak metatable"), "{error}");
    assert!(!runtime.is_sealed());
}

/// A sandboxed thread reads the globals through a proxy, one level more: a thread is refused,
/// and left as it was, where the proxy would take the chain past what a seal accepts.
#[test]
fn a_thread_reserves_a_level_for_its_proxy() {
    let runtime_with = |depth: usize| {
        let runtime = Runtime::new().unwrap();
        let source = format!(
            "globals = _G local t = {{ x = 1 }} for _ = 2, {depth} do t = setmetatable({{}}, {{ __index = t }}) end \
             setmetatable(_G, {{ __index = t }})"
        );
        runtime.initialize(&source).unwrap();
        runtime
    };
    let run = |runtime: &Runtime, thread: &l3i::thread::Thread, source: &str| -> bool {
        let chunk = thread
            .with_stack(&runtime.stack(), |stack| {
                stack.with_frame(|frame| {
                    let chunk = runtime.load(frame, "=t", source, &l3i::source::CompileOptions::default())?;
                    l3i::value::Function::from_value(l3i::value::Value::store(chunk)?)
                })
            })
            .unwrap();
        let l3i::thread::Resume::Finished(values) = thread.start(&runtime.stack(), &chunk, ()).unwrap() else {
            panic!("the chunk yielded")
        };
        values[0].with_value(&runtime.stack(), |_, view| view.read::<bool>()).unwrap()
    };
    let deepest = (1..32).take_while(|&depth| runtime_with(depth).exec("assert(x == 1)").is_ok()).last().unwrap();
    let runtime = runtime_with(deepest);
    runtime.exec("assert(x == 1)").unwrap();
    let thread = runtime.new_thread().unwrap();
    let error = thread.sandbox(&runtime.stack()).unwrap_err().to_string();
    assert!(error.contains("deeper than 16"), "{error}");
    assert!(
        run(&runtime, &thread, "return rawequal(getfenv(1), globals) and x == 1"),
        "the thread kept the main globals"
    );
    let runtime = runtime_with(deepest - 1);
    runtime.exec("assert(x == 1)").unwrap();
    let thread = runtime.new_thread().unwrap();
    thread.sandbox(&runtime.stack()).unwrap();
    assert!(run(&runtime, &thread, "return not rawequal(getfenv(1), globals) and x == 1"));
}

/// An instance behaves as the chunk loaded fresh into its environment when it is instantiated.
/// An import that resolved to nil when the template loaded is looked up at run time by a clone;
/// where the path resolves now, a fresh load would keep what it reads now, so the template is
/// loaded anew instead of cloned. Mutable host configuration shows the difference.
#[test]
fn an_import_that_was_nil_reads_as_a_fresh_load_would() {
    use l3i::runtime::{CallContext, MemoryCategory};
    let runtime = Runtime::new().unwrap();
    runtime.initialize("cfg = {}").unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let source = "return function() return cfg.physics and cfg.physics.gravity end";
    let early = sandbox.load_template(&runtime, "early", source).unwrap();
    let unresolved =
        sandbox.load_template(&runtime, "unresolved", "return function() return missing and missing.x end").unwrap();
    runtime.exec("cfg.physics = { gravity = 1 }").unwrap();
    let fresh = sandbox.load_template(&runtime, "fresh", source).unwrap();
    let instance = instance_of(&runtime, &sandbox);
    let reader = |template: &l3i::sandbox::Template| -> l3i::value::Function {
        let context = CallContext { id: 1, category: MemoryCategory(0) };
        let value = sandbox.run(&runtime, template, &instance, context).unwrap().into_iter().next().unwrap();
        l3i::value::Function::from_value(value).unwrap()
    };
    let (from_early, from_fresh, from_unresolved) = (reader(&early), reader(&fresh), reader(&unresolved));
    runtime.exec("cfg.physics.gravity = 2").unwrap();
    let call = |f: &l3i::value::Function| -> Option<f64> { f.invoke(&runtime.stack(), ()).unwrap() };
    assert_eq!(call(&from_fresh), Some(1.0), "Luau keeps what an import read when the chunk loaded");
    assert_eq!(call(&from_early), call(&from_fresh));
    // Still nil where it runs: a clone, looking the path up at run time as a fresh load would.
    assert_eq!(call(&from_unresolved), None);
}

/// Instantiating allocates the clone: out of memory is an error, at host level as anywhere.
/// Luau takes small objects from pages it already holds, so a limit only bites where an
/// instantiation needs a new page: stepping the limit up from what is in use may never refuse
/// one (it never did on wasm32). Clones kept alive use up those pages until the next one must
/// come from the allocator, which a limit of one byte refuses.
#[test]
fn instantiating_out_of_memory_is_an_error() {
    let runtime = Runtime::new().unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let template = sandbox.load_template(&runtime, "t", "return 1").unwrap();
    // The base environment's libraries reach the environment, as they reach an instance.
    let env = l3i::value::Table::from_value(
        runtime
            .load_function("return function(base) return setmetatable({}, {__index = base}) end")
            .unwrap()
            .invoke(&runtime.stack(), (sandbox.base_env(),))
            .unwrap(),
    )
    .unwrap();
    sandbox.instantiate(&runtime, &template, Some(&env)).unwrap();
    let set_limit = |bytes: usize| {
        let mut limits = runtime.limits();
        limits.memory_bytes = bytes;
        runtime.set_limits(limits);
    };
    // Each limit from what is in use up: an instance, or a memory error.
    for headroom in (0..4096).step_by(8) {
        set_limit(runtime.total_bytes() + headroom);
        if let Err(error) = sandbox.instantiate(&runtime, &template, Some(&env)) {
            assert!(error.to_string().contains("memory"), "{error}");
        }
        set_limit(0);
    }
    set_limit(1);
    let mut kept = Vec::new();
    let error = loop {
        match sandbox.instantiate(&runtime, &template, Some(&env)) {
            Ok(chunk) => kept.push(chunk),
            Err(error) => break error,
        }
        assert!(kept.len() < 1_000_000, "a million clones fitted pages Luau already held");
    };
    set_limit(0);
    assert!(error.to_string().contains("memory"), "{error}");
    drop(kept);
    assert_eq!(
        sandbox.instantiate(&runtime, &template, Some(&env)).unwrap().invoke::<i32, _>(&runtime.stack(), ()).unwrap(),
        1
    );
}

/// Sealing a fresh environment grows the stack, which a full collection has shrunk: where the
/// limit refuses that growth, the error is the memory limit's, not a stack overflow (Luau's
/// `lua_checkstack` answers 0 for both).
#[test]
fn sealing_out_of_memory_is_not_a_stack_overflow() {
    let runtime = Runtime::new().unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let template = sandbox.load_template(&runtime, "t", "return 1").unwrap();
    let fresh = runtime.load_function("return function(base) return setmetatable({}, {__index = base}) end").unwrap();
    let env = l3i::value::Table::from_value(fresh.invoke(&runtime.stack(), (sandbox.base_env(),)).unwrap()).unwrap();
    runtime.collect_garbage();
    let mut limits = runtime.limits();
    limits.memory_bytes = 1;
    runtime.set_limits(limits);
    let result = sandbox.instantiate(&runtime, &template, Some(&env)).map(drop);
    limits.memory_bytes = 0;
    runtime.set_limits(limits);
    let error = result.unwrap_err().to_string();
    assert!(error.contains("memory") && !error.contains("stack overflow"), "{error}");
}
