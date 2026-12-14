//! What moving to Luau 0.748 changed: calls inside functions compile to `CALLFB`, which counts
//! the functions a call reaches and lets the inliner work, and 0.748's fixes.

use std::cell::Cell;
use std::rc::Rc;

use l3i::Runtime;
use l3i::debug::{DebugAction, DebugInfo, DebugScope, HookSet, RuntimeHooks};
use l3i::source::{CompileOptions, LoadScope, compile, disassemble};
use l3i::stack::Stack;
use l3i::thread::Resume;
use l3i::value::Function;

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

/// What `LuauBytecodeFold` gets wrong, and why it is off: an inlined `0.5 * x` became `x * 0.5`,
/// which a metamethod can tell apart.
#[test]
fn an_inlined_operator_keeps_its_operands_in_order() {
    const ORDER: &str = r"
        local ops = {}
        function ops.multiply(a, b) return a * b end
        function ops.add(a, b) return a + b end
        local function name(a, b) return type(a) .. ' ' .. type(b) end
        local object = setmetatable({}, { __mul = name, __add = name })
        local function half(x) local r = ops.multiply(0.5, x) return r end
        local function more(x) local r = ops.add(0.5, x) return r end
        for i = 1, 1000 do half(i) more(i) end
        return half(object) .. ', ' .. more(object)
    ";
    for inliner in [false, true] {
        let runtime = Runtime::new().unwrap();
        runtime.sandbox_luau().unwrap();
        runtime.set_jit_inliner(inliner);
        let stack = runtime.stack();
        let chunk = stack.load_source("=order", ORDER, &calls_options()).unwrap();
        let order: String = chunk.invoke(&stack, ()).unwrap();
        assert_eq!(order, "number table, number table", "inliner {inliner}");
    }
}

struct Stops(Rc<Cell<i32>>);

impl RuntimeHooks for Stops {
    fn debug_break(&self, _: &Stack<'_>, info: &DebugInfo) -> DebugAction {
        if self.0.replace(info.current_line) == 0 { DebugAction::Break } else { DebugAction::Continue }
    }
}

/// `LuauSkipDebugLocked`: a breakpoint set through the enclosing function went into the code the
/// inliner had replaced, and never stopped anything.
#[test]
fn a_breakpoint_lands_in_the_code_the_inliner_built() {
    const SOURCE: &str = "local function inner(a)\n    local r = a + 1\n    return r\nend\nlocal function outer(a)\n    local r = inner(a)\n    local s = r * 2\n    return s\nend\nreturn function(n)\n    local s = 0\n    for i = 1, n do s = outer(i) end\n    return s\nend";
    for inliner in [false, true] {
        let runtime = Runtime::new().unwrap();
        runtime.sandbox_luau().unwrap();
        runtime.set_jit_inliner(inliner);
        let stopped = Rc::new(Cell::new(0));
        runtime.set_hooks(Stops(stopped.clone()), HookSet::DEBUGGER);
        let thread = runtime.new_thread().unwrap();
        let stack = runtime.stack();
        let chunk = stack.load_source("=bp", SOURCE, &calls_options()).unwrap();
        let body: Function = chunk.invoke(&stack, ()).unwrap();
        assert_eq!(body.invoke::<f64, _>(&stack, (500.0,)).unwrap(), 1002.0);
        let line = stack
            .with_frame(|frame| {
                let view = chunk.push_to(frame)?;
                frame.set_breakpoint(view, 7, true)
            })
            .unwrap();
        assert_eq!(line, 7);
        let resumed = thread.start(&stack, &body, (1.0,)).unwrap();
        assert!(matches!(resumed, Resume::Break), "inliner {inliner}");
        assert_eq!(stopped.get(), 7);
    }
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

    /// What strict mode reports for the script `main`, each with its 0-based line. A module's name
    /// is the last part of the path that requires it.
    fn errors(modules: &'static [(&'static str, &'static str)]) -> Vec<(u32, String)> {
        let analysis = Analysis::new(Modules(modules), AnalysisOptions::default()).unwrap();
        let report = analysis.check("main", false);
        report.diagnostics.iter().map(|d| (d.span.begin_line, d.text.clone())).collect()
    }

    struct Modules(&'static [(&'static str, &'static str)]);

    impl SourceProvider for Modules {
        fn read_source(&self, name: &str) -> Option<SourceCode> {
            let (_, text) = self.0.iter().find(|(module, _)| *module == name)?;
            Some(SourceCode { text: (*text).to_owned(), is_script: name == "main" })
        }
        fn resolve_module(&self, _: &str, required: &str) -> Option<String> {
            Some(required.trim_start_matches("./").to_owned())
        }
        fn module_config(&self, _: &str) -> ModuleConfig {
            ModuleConfig { mode: Mode::Strict, ..ModuleConfig::default() }
        }
        fn human_name(&self, name: &str) -> Option<String> {
            Some(name.to_owned())
        }
    }

    /// `LuauExperimentalIfLocalAnalysis`: the parser accepted `if local`, and the checker did not
    /// know the name it binds.
    #[test]
    fn if_local_binds_the_value_without_its_nil() {
        let found = errors(&[(
            "main",
            "local function find(): number? return 1 end\nif local x = find() then\n    local n: number = x\n    local s: string = x\n    print(n, s)\nend\n",
        )]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].0 == 3 && found[0].1.contains("number") && found[0].1.contains("string"), "{found:?}");
    }

    /// `LuauExportAnnotationBinding`: an export had its initializer's type, not the one written.
    #[test]
    fn an_export_has_the_type_it_is_annotated_with() {
        let found = errors(&[
            ("values", "export local value: string | number = 1"),
            ("main", "local values = require('./values')\nlocal n: number = values.value\nprint(n)\n"),
        ]);
        assert!(found.iter().any(|(line, text)| *line == 1 && text.contains("string")), "{found:?}");
    }

    /// `LuauExportAnnotationBinding` again: the module's table is frozen, and only a write to an
    /// export with a statement of its own was an error.
    #[test]
    fn every_export_is_read_only_where_it_is_required() {
        let found = errors(&[
            (
                "values",
                "local function pair(): (number, number) return 1, 2 end\nexport local a, b = pair()\nexport local c = 3",
            ),
            ("main", "local values = require('./values')\nvalues.a = 5\nvalues.b = 5\nvalues.c = 5\n"),
        ]);
        let lines: Vec<u32> = found.iter().map(|(line, _)| *line).collect();
        assert_eq!(lines, [1, 2, 3], "{found:?}");
        assert!(found.iter().all(|(_, text)| text.contains("read-only")), "{found:?}");
    }

    /// `LuauExportTypecheckTypepacks`: an export initialized by a call had no type.
    #[test]
    fn an_export_of_a_calls_result_has_its_type() {
        let found = errors(&[
            ("values", "local function make(): (number, string) return 1, 'unused' end\nexport const value = make()"),
            ("main", "local values = require('./values')\nlocal s: string = values.value\nprint(s)\n"),
        ]);
        assert!(found.iter().any(|(line, text)| *line == 1 && text.contains("number")), "{found:?}");
    }

    /// `LuauCheckFunctionStatementTypes`: the function could have any type at all.
    #[test]
    fn a_function_statement_has_to_match_the_field_it_fills() {
        let found = errors(&[(
            "main",
            "local Library: { isnan: (number) -> number } = {} :: any\nfunction Library.isnan(s: string): boolean return s == 'NaN' end\nprint(Library)\n",
        )]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].0 == 1 && found[0].1.contains("(number) -> number"), "{found:?}");
    }

    /// `LuauTypeCheckGeneralizedIterationSoundness` finds the first, which used to pass, and
    /// `LuauTypeCheckUseNotIterable` words both.
    #[test]
    fn a_loop_over_what_may_not_be_iterable_is_an_error() {
        let found = errors(&[(
            "main",
            "local function each(t: { number } | number)\n    for k, v in t do print(k, v) end\nend\nfor a in 5 do print(a) end\neach(1)\n",
        )]);
        let lines: Vec<u32> = found.iter().map(|(line, _)| *line).collect();
        assert_eq!(lines, [1, 3], "{found:?}");
        assert!(found.iter().all(|(_, text)| text.contains("is not iterable")), "{found:?}");
    }

    /// `LuauDisallowRedefiningBuiltinTypes`: the new definition used to win without a word.
    #[test]
    fn a_builtin_type_cannot_be_redefined() {
        let found = errors(&[("main", "type number = string\nlocal x: number = 1\nprint(x)\n")]);
        assert!(
            found.iter().any(|(line, text)| *line == 0 && text.contains("Redefinition of type 'number'")),
            "{found:?}"
        );
    }

    /// `LuauDoesCallErrorUnwrapsGroups`: the parentheses hid `assert` from the checker.
    #[test]
    fn a_parenthesized_assert_narrows_its_argument() {
        for assert in ["assert", "(assert)"] {
            let source = format!(
                "local function found(x: number?): number\n    {assert}(x)\n    return x\nend\nprint(found(1))\n"
            );
            let modules: &'static _ = vec![("main", &*source.leak())].leak();
            assert_eq!(errors(modules), [], "{assert}");
        }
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

/// `LuauCodegenMetatableCache`: a native method call takes `__index` from a frozen metatable's
/// cache. Every way a method can be found there, and not found, answers as the interpreter does.
#[cfg(feature = "jit")]
#[test]
fn native_code_finds_methods_through_a_frozen_metatable() {
    use l3i::native_code::{NativeCodeGen, NativeCodeMode, NativeCodeOptions};

    const METHODS: &str = r"
        local function name(self) return self.label end
        local Base = table.freeze({ __index = table.freeze({ name = name, base = function() return 'base' end }) })
        local Derived = table.freeze({ __index = table.freeze(setmetatable({ own = function() return 'own' end }, Base)) })
        local Computed = table.freeze({ __index = function(_, key) return function() return 'computed ' .. key end end })
        local Plain = table.freeze({ __len = function() return 7 end })
        local Open = { __index = { name = name } }
        local function callName(object) return object:name() end
        local function callBase(object) return object:base() end
        local function callOwn(object) return object:own() end
        local function try(call, object)
            local ok, value = pcall(call, object)
            return if ok then value else 'error'
        end
        return function()
            local out = {}
            for _ = 1, 3 do
                for _, meta in { Base, Derived, Computed, Plain, Open } do
                    local object = setmetatable({ label = 'field' }, meta)
                    local bare = setmetatable({}, meta)
                    table.insert(out, try(callName, object))
                    table.insert(out, tostring(try(callName, bare)))
                    table.insert(out, try(callBase, bare))
                    table.insert(out, try(callOwn, bare))
                end
            end
            -- The same sites, once the open metatable has changed under them.
            Open.__index = { name = function() return 'changed' end }
            table.insert(out, try(callName, setmetatable({}, Open)))
            return table.concat(out, ', ')
        end
    ";
    let run = |native: bool| -> Option<String> {
        let mut builder = Runtime::builder();
        if native {
            let options = NativeCodeOptions { record_counters: true, ..NativeCodeOptions::default() };
            builder = builder.native_code(options.mode(NativeCodeMode::Eager));
        }
        let runtime = builder.build().unwrap();
        if native && !runtime.native_code().is_some_and(NativeCodeGen::is_available) {
            return None;
        }
        let stack = runtime.stack();
        let body: Function =
            stack.load_source("=methods", METHODS, &calls_options()).unwrap().invoke(&stack, ()).unwrap();
        let out = body.invoke(&stack, ()).unwrap();
        if let Some(generator) = runtime.native_code() {
            assert!(generator.execution_stats(&stack).regular_blocks_executed > 0, "nothing ran natively");
        }
        Some(out)
    };
    let interpreted = run(false).unwrap();
    assert!(interpreted.starts_with("field, nil, base, error, field, nil, base, own, "), "{interpreted}");
    assert!(interpreted.contains("computed base") && interpreted.ends_with("changed"), "{interpreted}");
    if let Some(native) = run(true) {
        assert_eq!(native, interpreted);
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

/// The same call carries the argument and result counts its site has. Running it cannot show a
/// wrong one, since the helper it calls reads both from the bytecode; they tell the optimizer
/// which registers the call reads and writes.
#[cfg(all(feature = "jit", feature = "intern"))]
#[test]
fn a_lowered_method_gives_the_optimizer_its_argument_and_result_counts() {
    use l3i::extension::{NativeCodePolicy, RuntimePlan, RuntimePolicy};
    use l3i::intern::InternExtension;
    use l3i::native_code::{AssemblyOptions, NativeCodeMode};

    let policy = RuntimePolicy::new()
        .compat_global("@dream/intern", "intern")
        .native_code(NativeCodePolicy { mode: NativeCodeMode::Eager, ..NativeCodePolicy::default() });
    let plan = RuntimePlan::builder().policy(policy).extension(InternExtension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let generator = runtime.native_code().expect("built with native code");
    if !generator.is_available() {
        return;
    }
    let stack = runtime.stack();
    for (call, counts) in [
        ("local a = ids:intern(s) return a", "2i, 1i"),
        ("ids:intern(s) return 0", "2i, 0i"),
        ("local a = ids:intern(s, 1, 2) return a", "4i, 1i"),
    ] {
        let source = format!("return function(ids: dream_intern_Pool, s: string): number {call} end");
        let body: Function =
            stack.load_source("=counts", &source, &runtime.compile_options()).unwrap().invoke(&stack, ()).unwrap();
        let ir = stack
            .with_frame(|frame| {
                let view = body.push_to(frame)?;
                let options = AssemblyOptions { include_ir: true, ..AssemblyOptions::default() };
                generator.assembly(frame, view.index(), options)
            })
            .unwrap();
        let calls: Vec<&str> = ir.lines().filter(|line| line.contains("INVOKE_NAMECALL")).collect();
        assert!(!calls.is_empty(), "{call}: no call in {ir}");
        assert!(calls.iter().all(|line| line.contains(counts)), "{call}: {calls:?}");
    }
}
