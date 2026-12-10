//! What moving to Luau 0.748 changed: calls inside functions compile to `CALLFB`, which counts
//! the functions a call reaches and lets the inliner work, and 0.748's fixes.

use l3i::Runtime;
use l3i::source::{CompileOptions, LoadScope, compile, disassemble};

const CALLS: &str = "local function add(a, b) return a + b end\nlocal function total(n)\n    local sum = 0\n    for i = 1, n do sum = add(sum, i) end\n    return sum\nend\nreturn total(...)";

fn calls_options() -> CompileOptions {
    CompileOptions { optimization_level: 1, ..CompileOptions::default() }
}

#[test]
fn a_call_inside_a_function_counts_its_target_and_still_loads() {
    let listing = disassemble(CALLS, &calls_options()).unwrap();
    assert!(listing.contains("CALLFB"), "{listing}");
    let chunk = compile(CALLS, &calls_options()).unwrap();
    let runtime = Runtime::new().unwrap();
    let stack = runtime.stack();
    let function = stack.load_bytecode("=calls", &chunk).unwrap();
    assert_eq!(function.invoke::<f64, _>(&stack, (100.0,)).unwrap(), 5050.0);
    // Short of the main function's id, so the cut falls in the functions or before them.
    for end in 2..chunk.len() {
        assert!(stack.load_bytecode("=cut", &chunk[..end]).is_err(), "cut at {end}");
    }
}

#[test]
fn bytecode_from_luau_0_747_loads_and_runs() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bytecode/luau-0.747-calls.luauc");
    let old = std::fs::read(path).unwrap();
    assert_ne!(old, compile(CALLS, &calls_options()).unwrap());
    let runtime = Runtime::new().unwrap();
    let stack = runtime.stack();
    let function = stack.load_bytecode("=old", &old).unwrap();
    assert_eq!(function.invoke::<f64, _>(&stack, (100.0,)).unwrap(), 5050.0);
}

/// The inliner works only in a safe environment, hence the sandbox.
#[test]
fn the_inliner_takes_a_hot_call_into_its_caller() {
    const NAMED: &str = r"
        local function inner() local name = debug.info(1, 'n') return name end
        local function outer() local name = inner() return name end
        local before = outer()
        for _ = 1, 500 do outer() end
        return before .. ' ' .. outer()
    ";
    let names = |inliner: bool| -> String {
        let runtime = Runtime::new().unwrap();
        runtime.sandbox_luau().unwrap();
        runtime.set_jit_inliner(inliner);
        let stack = runtime.stack();
        stack.load_source("=named", NAMED, &calls_options()).unwrap().invoke(&stack, ()).unwrap()
    };
    assert_eq!(names(false), "inner inner");
    assert_eq!(names(true), "inner outer");
}

/// `a < b` as a value is a `LOADB` that jumps over the next one, which the inliner has to follow.
/// `less` names the function it runs in, so the result also says whether it was inlined.
#[test]
fn an_inlined_comparison_keeps_both_answers() {
    const COMPARE: &str = r"
        local function less(a, b)
            local name = debug.info(1, 'n')
            local r = a < b
            return if r then name else 'not ' .. name
        end
        local function ask(a, b) local r = less(a, b) return r end
        for i = 1, 2000 do ask(i, i + 1) end
        return ask(1, 2) .. ', ' .. ask(2, 1)
    ";
    let listing = disassemble(COMPARE, &calls_options()).unwrap();
    let less = listing.split("Function 1").next().unwrap();
    assert!(less.contains("LOADB") && less.contains(" +1\n"), "{listing}");
    let answers = |inliner: bool| -> String {
        let runtime = Runtime::new().unwrap();
        runtime.sandbox_luau().unwrap();
        runtime.set_jit_inliner(inliner);
        let stack = runtime.stack();
        stack.load_source("=less", COMPARE, &calls_options()).unwrap().invoke(&stack, ()).unwrap()
    };
    assert_eq!(answers(false), "less, not less");
    assert_eq!(answers(true), "ask, not ask");
}

/// `LuauCompileCapturedCallTarget`: the call went straight into `f`'s own register, which `f`
/// clears while it runs, so the frame lost the function it was running.
#[test]
fn an_inlined_function_does_not_clobber_a_captured_variable() {
    let source = "local function test(g)\n    local f\n    f = function() f = nil g() return 7 end\n    f = (function() return f() end)()\n    return f\nend\nreturn test(...)";
    let listing = disassemble(source, &CompileOptions::default()).unwrap();
    let function = listing.split("(test):").nth(1).unwrap().split("Function ").next().unwrap();
    assert!(function.contains("MOVE R2 R1") && function.contains("CALLFB R2 "), "{listing}");
    let runtime = Runtime::new().unwrap();
    let stack = runtime.stack();
    let chunk = stack.load_source("=test", source, &CompileOptions::default()).unwrap();
    let callback = stack.load_source("=callback", "return", &CompileOptions::default()).unwrap();
    assert_eq!(chunk.invoke::<f64, _>(&stack, (&callback,)).unwrap(), 7.0);
}

#[cfg(feature = "analysis")]
mod checker {
    use l3i::analysis::{Analysis, AnalysisOptions, Definitions, Mode, ModuleConfig, SourceCode, SourceProvider};

    struct One(&'static str);

    impl SourceProvider for One {
        fn read_source(&self, _: &str) -> Option<SourceCode> {
            Some(SourceCode { text: self.0.to_owned(), is_script: true })
        }
        fn resolve_module(&self, _: &str, _: &str) -> Option<String> {
            None
        }
        fn module_config(&self, _: &str) -> ModuleConfig {
            ModuleConfig { mode: Mode::Strict, ..ModuleConfig::default() }
        }
        fn human_name(&self, name: &str) -> Option<String> {
            Some(name.to_owned())
        }
    }

    /// `LuauBanGlobalsInTypeFunctions`: without it inference gives up on this module.
    #[test]
    fn a_global_in_a_type_function_is_not_a_global_of_the_module() {
        let source = "--!strict\ntype function foobar()\n    X = 42\nend\n\nprint(X)\n";
        let analysis = Analysis::new(One(source), AnalysisOptions::default()).unwrap();
        let report = analysis.check("script", false);
        let text: Vec<&str> = report.diagnostics.iter().map(|d| d.text.as_str()).collect();
        assert!(text.iter().all(|t| !t.contains("failed to complete")), "{text:?}");
        assert!(
            report.diagnostics.iter().any(|d| d.span.begin_line == 5 && d.text.contains("Unknown global 'X'")),
            "{text:?}"
        );
    }

    /// `LuauDeclarationFixCrashOnBadUnicode`: the parser compared names it did not have.
    #[test]
    fn bad_unicode_in_a_declaration_is_an_error() {
        for (source, expected) in [
            ("declare \u{104}\n", "Expected identifier when parsing global variable name"),
            ("declare extern \u{104}\n", "Expected `type` keyword after `extern`, but got Unicode character U+104"),
            ("declare extern type Foo \u{104}\n X: number\nend\n", "but got Unicode character U+104"),
        ] {
            let options = AnalysisOptions {
                definitions: vec![Definitions { name: "bad.d.luau".to_owned(), source: source.to_owned() }],
                ..AnalysisOptions::default()
            };
            let error = match Analysis::new(One(""), options) {
                Ok(_) => panic!("accepted {source:?}"),
                Err(error) => error.to_string(),
            };
            assert!(error.contains(expected), "{source:?}: {error}");
        }
    }
}

/// `IrBuilder::namecall_call` emits the call after a lowered namecall, which is now two words.
#[cfg(all(feature = "jit", feature = "intern"))]
#[test]
fn a_lowered_method_calls_the_binder_through_the_counting_call() {
    use l3i::extension::{NativeCodePolicy, RuntimePlan, RuntimePolicy};
    use l3i::intern::InternExtension;
    use l3i::intern::lowering::{binder_calls, lowered_sites};
    use l3i::native_code::{NativeCodeGen, NativeCodeMode};

    let policy = RuntimePolicy::new().compat_global("@dream/intern", "intern").native_code(NativeCodePolicy {
        mode: NativeCodeMode::Eager,
        record_counters: true,
        ..NativeCodePolicy::default()
    });
    let plan = RuntimePlan::builder().policy(policy).extension(InternExtension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    if !runtime.native_code().is_some_and(NativeCodeGen::is_available) {
        return;
    }
    let source = "--!native\nlocal function both(ids: dream_intern_Pool, s: string): number\n    local a = ids:intern(s)\n    local b = ids:intern(s)\n    return a * 100 + b\nend\nlocal ids = intern.new()\nreturn both(ids, 'x') * 10000 + both(ids, 'y')";
    let options = runtime.compile_options();
    assert!(disassemble(source, &options).unwrap().contains("CALLFB"));
    let (sites, calls) = (lowered_sites(), binder_calls());
    let stack = runtime.stack();
    let chunk = stack.load_source("=lowered", source, &options).unwrap();
    assert!(lowered_sites() - sites >= 2, "the namecalls lowered");
    assert_eq!(chunk.invoke::<f64, _>(&stack, ()).unwrap(), 1_010_202.0);
    assert!(binder_calls() - calls >= 2, "each new string went through the call");
}
