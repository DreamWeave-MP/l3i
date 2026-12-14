//! Every depth limit of the pipeline, driven to its edge: for each shape of nesting, the deepest
//! input that compiles is found by search and is no shallower than it has been, every stage takes
//! it, and the next is refused with a diagnostic, never a crash. On emscripten each case also
//! reports how much of the shadow stack it used, so the stack a browser build needs can be read
//! off one run (`benches/wasm-stack.md`).

use l3i::source::{CompileOptions, LoweringMode, compile, lowering_snapshot};

/// The deepest a search tries: past every limit the pipeline has.
const CEILING: usize = 4096;

/// A shape of nesting: its source at depth `n`, a program that runs without raising.
type Shape = fn(usize) -> String;

fn r(text: &str, n: usize) -> String {
    text.repeat(n)
}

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

/// What the lowering gives for `source`, which is valid: no error among it.
fn lowered(name: &str, source: &str, mode: LoweringMode) -> String {
    let snapshot = lowering_snapshot(source, mode).unwrap();
    let error = snapshot.lines().find(|line| line.starts_with("--error "));
    assert!(error.is_none(), "{name}, {mode:?}: {}", error.unwrap());
    snapshot
}

/// Drives one shape through every stage that reads it: compiling at the deepest depth that
/// compiles, at least `least`, and refusing the next with an error; the lowering alone, and its
/// output compiled as plain Luau, which split a dialect shape's stack between the two; the
/// tooling lowerings, which recover instead of refusing, at that depth and well past it; running
/// the deepest program; and, where built, the type checker and `@dream/luau` at that depth and
/// one past it. Each takes the deepest without an error; past it, none may crash.
fn drive(name: &str, least: usize, shape: Shape) {
    let options = CompileOptions::default();
    let mut depth = 0;
    let used = shadow_stack_used(|| depth = deepest(&mut |n| compile(&shape(n), &options).is_ok()));
    report(name, "compile", depth, used);
    assert!(depth >= least, "{name}: {depth} levels compile, where {least} did");
    assert!(depth < CEILING, "{name}: no limit found");
    compile(&shape(least), &options).unwrap();
    let error = compile(&shape(depth + 1), &options).unwrap_err().to_string();
    assert!(!error.is_empty(), "{name}");
    let source = shape(depth);
    let mut snapshot = String::new();
    let used = shadow_stack_used(|| snapshot = lowered(name, &source, LoweringMode::Compile));
    report(name, "lowering", depth, used);
    let text = snapshot.split("\n--prelude").next().unwrap();
    let used = shadow_stack_used(|| drop(compile(text, &options).unwrap()));
    report(name, "lowered text compiled", depth, used);
    for (mode, label) in [
        (LoweringMode::Analysis, "analysis lowering"),
        (LoweringMode::AnalysisBuffers, "analysis lowering with buffers"),
        (LoweringMode::Tooling, "tooling lowering"),
    ] {
        let used = shadow_stack_used(|| drop(lowered(name, &source, mode)));
        report(name, label, depth, used);
        for n in [depth + 1, 2 * depth + 64] {
            let used = shadow_stack_used(|| drop(lowering_snapshot(&shape(n), mode).unwrap()));
            report(name, label, n, used);
        }
    }
    let runtime = l3i::Runtime::new().unwrap();
    let used = shadow_stack_used(|| runtime.exec(&source).unwrap_or_else(|error| panic!("{name}, run: {error}")));
    report(name, "run", depth, used);
    type_check(name, shape, depth);
    parse_as_data(name, shape, depth);
}

#[cfg(feature = "analysis")]
fn type_check(name: &str, shape: Shape, depth: usize) {
    use l3i::analysis::{Analysis, AnalysisOptions, DiagnosticKind, SourceCode, SourceProvider};
    struct One(String);
    impl SourceProvider for One {
        fn read_source(&self, _: &str) -> Option<SourceCode> {
            Some(SourceCode { text: self.0.clone(), is_script: true })
        }
    }
    for n in [depth, depth + 1] {
        let analysis = Analysis::new(One(shape(n)), AnalysisOptions::default()).unwrap();
        let mut syntax = Vec::new();
        let used = shadow_stack_used(|| {
            syntax = analysis.check("script", true).diagnostics;
            syntax.retain(|diagnostic| diagnostic.kind == DiagnosticKind::ParseError);
        });
        assert!(syntax.is_empty() || n > depth, "{name}, type checked at {n}: {syntax:?}");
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
    let parse: l3i::value::Function =
        runtime.eval("return function(s) local e = luau.parse(s).errors[1] return e and e.message or '' end").unwrap();
    for n in [depth, depth + 1] {
        let source = shape(n);
        let mut error = String::new();
        let used = shadow_stack_used(|| error = parse.invoke(&runtime.stack(), (source.as_str(),)).unwrap());
        assert!(error.is_empty() || n > depth, "{name}, parsed at {n}: {error}");
        report(name, "luau.parse", n, used);
    }
}

#[cfg(not(feature = "syntax"))]
fn parse_as_data(_: &str, _: Shape, _: usize) {}

/// One test per shape, so each can run alone under a given stack: the depth it has always
/// compiled at, and its source.
macro_rules! shapes {
    ($($test:ident: $least:literal, $shape:expr;)*) => {$(
        #[test]
        #[ignore = "a measurement: run alone, with --nocapture"]
        fn $test() {
            drive(&stringify!($test).replace('_', " "), $least, $shape);
        }
    )*};
}

// Luau's own limits: its parser counts nesting and refuses past `LuauRecursionLimit`.
shapes! {
    parentheses: 998, |n| format!("return {}1{}", r("(", n), r(")", n));
    binary_chain: 998, |n| format!("return 1{}", r(" + 1", n));
    concatenation: 998, |n| format!("return 'a'{}", r(" .. 'a'", n));
    powers: 998, |n| format!("return 2{}", r(" ^ 2", n));
    negations: 998, |n| format!("return {}1", r("- ", n));
    nots: 998, |n| format!("return {}true", r("not ", n));
    if_expressions: 998, |n| format!("local c = true return {}2", r("if c then 1 else ", n));
    tables: 255, |n| format!("return {}{}", r("{", n), r("}", n));
    functions: 499, |n| format!("return {}1{}", r("function() return ", n), r(" end", n));
    do_blocks: 1000, |n| format!("{}{}", r("do ", n), r("end ", n));
    ifs: 999, |n| format!("{}{}", r("if true then ", n), r("end ", n));
    whiles: 999, |n| format!("{}{}", r("while false do ", n), r("end ", n));
    repeats: 999, |n| format!("{}{}", r("repeat ", n), r("until true ", n));
    calls: 998, |n| format!("local function f() return f end return f{}", r("()", n));
    indexes: 998, |n| format!("local a = {{}} a.b = a return a{}", r(".b", n));
    method_calls: 998, |n| format!("local a = {{}} function a:b() return self end return a{}", r(":b()", n));
    table_types: 499, |n| format!("local x: {}number{} = nil", r("{", n), r("}", n));
    union_types: 999, |n| format!("local x: number{} = 1", r(" | number", n));
    generic_types: 998, |n| format!("type T<U> = U local x: {}number{} = 1", r("T<", n), r(">", n));
    function_types: 498, |n| format!("local x: {}() = nil", r("() -> ", n));
    comprehension_clauses: 108, |n| {
        format!("local xs = [{} => 1]", (0..n).map(|k| format!(" for a{k} in range(1, 1)")).collect::<Vec<_>>().concat())
    };
}

// The dialect's own limits, which its frontend counts (128 where it caps them).
shapes! {
    comprehensions: 128, |n| format!("local xs = {{1}} return {}xs{}", r("[for x in ", n), r(" => x]", n));
    record_patterns: 128, |n| format!("local t = {{}} t.n = t local {}x{} = t", r("{n: ", n), r("}", n));
    slices: 128, |n| format!("local t = {{1, 2}} return t{}", r("[1:2]", n));
    safe_navigation: 997, |n| format!("local a = nil return a{}", r("?.b", n));
    coalescing: 998, |n| format!("local a = nil return a{}", r(" ?? a", n));
    matches: 499, |n| format!("local v = 1 {}{}", r("match v when 1 then ", n), r("end ", n));
    local_else: 997, |n| format!("local function f(){}{} end", r(" local a = 1 else", n), r(" return end", n));
    first: 128, |n| format!("local xs = {{1}} return {}xs{}", r("first[for x in ", n), r(" => xs]", n));
}
