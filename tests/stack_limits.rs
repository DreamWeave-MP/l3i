//! Every depth limit of the pipeline, driven to its edge: for each shape of nesting, the deepest
//! input that compiles is found by search, and the next is refused with a diagnostic, never a
//! crash. On emscripten each case also reports how much of the shadow stack it used, so the stack
//! a browser build needs can be read off one run (`benches/wasm-stack.md`).

use l3i::source::{CompileOptions, LoweringMode, compile, lowering_snapshot};

/// The deepest a search tries: past every limit the pipeline has.
const CEILING: usize = 4096;

/// A shape of nesting: its source at depth `n`.
type Shape = fn(usize) -> String;

fn r(text: &str, n: usize) -> String {
    text.repeat(n)
}

/// Luau's own limits: its parser counts nesting and refuses past `LuauRecursionLimit`.
const LUAU: &[(&str, Shape)] = &[
    ("parentheses", |n| format!("return {}1{}", r("(", n), r(")", n))),
    ("binary chain", |n| format!("return 1{}", r(" + 1", n))),
    ("concatenation", |n| format!("return 'a'{}", r(" .. 'a'", n))),
    ("powers", |n| format!("return 2{}", r(" ^ 2", n))),
    ("negations", |n| format!("return {}1", r("- ", n))),
    ("nots", |n| format!("return {}true", r("not ", n))),
    ("if expressions", |n| format!("local c = true return {}2", r("if c then 1 else ", n))),
    ("tables", |n| format!("return {}{}", r("{", n), r("}", n))),
    ("functions", |n| format!("return {}1{}", r("function() return ", n), r(" end", n))),
    ("do blocks", |n| format!("{}{}", r("do ", n), r("end ", n))),
    ("ifs", |n| format!("{}{}", r("if true then ", n), r("end ", n))),
    ("whiles", |n| format!("{}{}", r("while false do ", n), r("end ", n))),
    ("repeats", |n| format!("{}{}", r("repeat ", n), r("until true ", n))),
    ("calls", |n| format!("local function f() return f end return f{}", r("()", n))),
    ("indexes", |n| format!("local a = {{}} return a{}", r(".b", n))),
    ("method calls", |n| format!("local a = {{}} return a{}", r(":b()", n))),
    ("table types", |n| format!("local x: {}number{} = nil", r("{", n), r("}", n))),
    ("union types", |n| format!("local x: number{} = 1", r(" | number", n))),
    ("generic types", |n| format!("type T<U> = U local x: {}number{} = 1", r("T<", n), r(">", n))),
    ("function types", |n| format!("local x: {}() = nil", r("() -> ", n))),
    ("comprehension clauses", |n| {
        format!(
            "local xs = [{} => 1]",
            (0..n).map(|k| format!(" for a{k} in range(1, 2)")).collect::<Vec<_>>().concat()
        )
    }),
];

/// The dialect's own limits, which its frontend counts (128 where it caps them).
const DIALECT: &[(&str, Shape)] = &[
    ("comprehensions", |n| format!("local xs = {{1}} return {}xs{}", r("[for x in ", n), r(" => x]", n))),
    ("record patterns", |n| format!("local {}x{} = nil", r("{n: ", n), r("}", n))),
    ("slices", |n| format!("local t = {{1, 2}} return t{}", r("[1:2]", n))),
    ("safe navigation", |n| format!("local a = nil return a{}", r("?.b", n))),
    ("coalescing", |n| format!("local a = nil return a{}", r(" ?? a", n))),
    ("matches", |n| format!("local v = 1 {}{}", r("match v when 1 then ", n), r("end ", n))),
    ("local else", |n| format!("local function f(){}{} end", r(" local a = 1 else", n), r(" return end", n))),
    ("first", |n| format!("local xs = {{1}} return {}xs{}", r("first[for x in ", n), r(" => x]", n))),
];

/// How far the shadow stack reached while `run` ran: the bytes below its caller's frame that
/// `run` wrote. Emscripten only; elsewhere 0.
#[cfg(target_os = "emscripten")]
fn shadow_stack_used(run: impl FnOnce()) -> usize {
    unsafe extern "C" {
        fn emscripten_stack_get_current() -> usize;
        fn emscripten_stack_get_end() -> usize;
    }
    const PAINT: u32 = 0x5EED_CAFE;
    // SAFETY: nothing lives below the stack pointer; the margin keeps clear of this frame's own
    // calls while it paints.
    unsafe {
        let top = emscripten_stack_get_current() - 4096;
        // Past the cookie `STACK_OVERFLOW_CHECK` keeps at the stack's end.
        let end = emscripten_stack_get_end() + 64;
        let mut at = end;
        while at < top {
            std::ptr::write_volatile(at as *mut u32, PAINT);
            at += 4;
        }
        run();
        let mut low = end;
        while low < top && std::ptr::read_volatile(low as *const u32) == PAINT {
            low += 4;
        }
        top - low + 4096
    }
}

#[cfg(not(target_os = "emscripten"))]
fn shadow_stack_used(run: impl FnOnce()) -> usize {
    run();
    0
}

/// The deepest `n` that `accepts`, by search: every depth up to it is accepted and the next is
/// refused. `accepts` returns whether it was; a refusal must be an error, never a crash.
fn deepest(accepts: &mut dyn FnMut(usize) -> bool) -> usize {
    let (mut good, mut bad) = (0, CEILING + 1);
    if accepts(CEILING) {
        return CEILING;
    }
    while bad - good > 1 {
        let mid = good + (bad - good) / 2;
        if accepts(mid) { good = mid } else { bad = mid }
    }
    good
}

fn report(name: &str, what: &str, depth: usize, used: usize) {
    println!("STACK {name} | {what} | depth {depth} | shadow {used}");
}

/// Drives one shape through every stage that reads it: compiling at the deepest depth that
/// compiles and refusing the next with an error; the lowering alone, and its output compiled as
/// plain Luau, which split a dialect shape's stack between the two; the tooling lowerings, which
/// recover instead of refusing, at that depth and well past it; running the deepest program;
/// and, where built, the type checker and `@dream/luau` at that depth and one past it.
fn drive(name: &str, shape: Shape) {
    let options = CompileOptions::default();
    let mut depth = 0;
    let used = shadow_stack_used(|| depth = deepest(&mut |n| compile(&shape(n), &options).is_ok()));
    assert!(depth > 0, "{name}: nothing compiles");
    report(name, "compile", depth, used);
    if depth < CEILING {
        let error = compile(&shape(depth + 1), &options).unwrap_err().to_string();
        assert!(!error.is_empty(), "{name}");
    }
    let source = shape(depth);
    let mut snapshot = String::new();
    let used = shadow_stack_used(|| snapshot = lowering_snapshot(&source, LoweringMode::Compile).unwrap());
    report(name, "lowering", depth, used);
    let lowered = snapshot.split("\n--prelude").next().unwrap().to_owned();
    let used = shadow_stack_used(|| drop(compile(&lowered, &options)));
    report(name, "lowered text compiled", depth, used);
    for (mode, label) in [(LoweringMode::Analysis, "analysis lowering"), (LoweringMode::Tooling, "tooling lowering")] {
        for n in [depth, depth + 1, 2 * depth + 64] {
            let used = shadow_stack_used(|| drop(lowering_snapshot(&shape(n), mode)));
            report(name, label, n, used);
        }
    }
    let runtime = l3i::Runtime::new().unwrap();
    let used = shadow_stack_used(|| drop(runtime.exec(&source)));
    report(name, "run", depth, used);
    type_check(name, shape, depth);
    parse_as_data(name, shape, depth);
}

#[cfg(feature = "analysis")]
fn type_check(name: &str, shape: Shape, depth: usize) {
    use l3i::analysis::{Analysis, AnalysisOptions, SourceCode, SourceProvider};
    struct One(String);
    impl SourceProvider for One {
        fn read_source(&self, _: &str) -> Option<SourceCode> {
            Some(SourceCode { text: self.0.clone(), is_script: true })
        }
    }
    for n in [depth, depth + 1] {
        let analysis = Analysis::new(One(shape(n)), AnalysisOptions::default()).unwrap();
        let used = shadow_stack_used(|| drop(analysis.check("script", true)));
        report(name, "type check", n, used);
    }
}

#[cfg(not(feature = "analysis"))]
fn type_check(_: &str, _: Shape, _: usize) {}

#[cfg(feature = "syntax")]
fn parse_as_data(name: &str, shape: Shape, depth: usize) {
    use l3i::extension::{RuntimePlan, RuntimePolicy};
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(l3i::syntax::SyntaxExtension)
        .finalize()
        .unwrap();
    let runtime = l3i::Runtime::from_plan(&plan).unwrap();
    let parse: l3i::value::Function = runtime.eval("return function(s) return luau.parse(s) end").unwrap();
    for n in [depth, depth + 1] {
        let source = shape(n);
        let used = shadow_stack_used(|| {
            let _ = parse.invoke::<l3i::value::Value, _>(&runtime.stack(), (source.as_str(),));
        });
        report(name, "luau.parse", n, used);
    }
}

#[cfg(not(feature = "syntax"))]
fn parse_as_data(_: &str, _: Shape, _: usize) {}

/// One test per shape, so each can run alone under a given stack.
macro_rules! shapes {
    ($($test:ident: $group:ident[$index:literal],)*) => {$(
        #[test]
        #[ignore = "a measurement: run alone, with --nocapture"]
        fn $test() {
            let (name, shape) = $group[$index];
            drive(name, shape);
        }
    )*};
}

shapes! {
    parentheses: LUAU[0],
    binary_chain: LUAU[1],
    concatenation: LUAU[2],
    powers: LUAU[3],
    negations: LUAU[4],
    nots: LUAU[5],
    if_expressions: LUAU[6],
    tables: LUAU[7],
    functions: LUAU[8],
    do_blocks: LUAU[9],
    ifs: LUAU[10],
    whiles: LUAU[11],
    repeats: LUAU[12],
    calls: LUAU[13],
    indexes: LUAU[14],
    method_calls: LUAU[15],
    table_types: LUAU[16],
    union_types: LUAU[17],
    generic_types: LUAU[18],
    function_types: LUAU[19],
    comprehension_clauses: LUAU[20],
    comprehensions: DIALECT[0],
    record_patterns: DIALECT[1],
    slices: DIALECT[2],
    safe_navigation: DIALECT[3],
    coalescing: DIALECT[4],
    matches: DIALECT[5],
    local_else: DIALECT[6],
    first: DIALECT[7],
}
