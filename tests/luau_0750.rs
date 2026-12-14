//! What moving to Luau 0.750 changed: the fixes it still gates, each of them something a script or
//! a host can meet.

use l3i::Runtime;
use l3i::source::{CompileOptions, LoadScope, disassemble};

fn optimized() -> CompileOptions {
    CompileOptions { optimization_level: 2, ..CompileOptions::default() }
}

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

/// `LuauCompileTableFoldConditionLocals`: a field was still read as the constant the table was made
/// with, after a write through a name the condition bound.
#[test]
fn a_write_through_a_condition_local_is_seen() {
    let source = r"
        local a = { n = 1 }
        if local t = a then t.n = 2 end
        local b = { n = 1 }
        while local t = b do
            t.n = 2
            break
        end
        local c = { n = 1 }
        local t = if local t = c then t else nil
        t.n = 2
        return `{a.n} {b.n} {c.n}`
    ";
    assert_eq!(results(source), ["2 2 2"; 3]);
}

/// `LuauCoroWrapFinalizeClear`: a wrapped coroutine cannot run its finalizers, and says so; it left
/// them behind for `coroutine.close`, which took them for a suspended coroutine's.
#[test]
fn a_wrapped_coroutine_that_fails_drops_its_finalizers() {
    let source = r"
        local co
        local ran = false
        local resume = coroutine.wrap(function()
            co = coroutine.running()
            coroutine.yield()
            error('broken')
        end)
        resume()
        coroutine.finally(co, function() ran = true end)
        local resumed, problem = pcall(resume)
        local closed, message = coroutine.close(co)
        return `{resumed} {problem}; {closed} {string.find(message, 'broken', 1, true) ~= nil}; {ran}`
    ";
    assert_eq!(results(source), ["false cannot run finalizers from a wrapped coroutine; false true; false"; 3]);
}

/// `LuauNoInline`: the attribute did not parse.
#[test]
fn a_noinline_function_is_called() {
    let call = |attribute: &str| {
        let source = format!("{attribute}\nlocal function add(a, b) return a + b end\nreturn tostring(add(1, 2))");
        assert_eq!(results(&source), ["3"; 3]);
        disassemble(&source, &optimized()).unwrap()
    };
    assert!(!call("").contains("MOVE"), "inlined, so nothing is left to call");
    assert!(call("@noinline").contains("MOVE"), "called");
}

/// The inliner works only in a safe environment, hence the sandbox.
#[test]
fn the_inliner_leaves_a_noinline_function_in_its_own_frame() {
    let names = |attribute: &str| -> String {
        let runtime = Runtime::new().unwrap();
        runtime.sandbox_luau().unwrap();
        runtime.set_jit_inliner(true);
        let stack = runtime.stack();
        let source = format!(
            "{attribute} local function inner() local name = debug.info(1, 'n') return name end
            local function outer() local name = inner() return name end
            for _ = 1, 500 do outer() end
            return outer()"
        );
        let options = CompileOptions { optimization_level: 1, ..CompileOptions::default() };
        stack.load_source("=named", &source, &options).unwrap().invoke(&stack, ()).unwrap()
    };
    assert_eq!(names(""), "outer", "inlined");
    assert_eq!(names("@noinline"), "inner");
}

#[cfg(feature = "syntax")]
fn parser() -> Runtime {
    use l3i::extension::{RuntimePlan, RuntimePolicy};

    let policy = RuntimePolicy::new().compat_global("@dream/luau", "luau");
    let plan = RuntimePlan::builder().policy(policy).extension(l3i::syntax::SyntaxExtension).finalize().unwrap();
    Runtime::from_plan(&plan).unwrap()
}

#[cfg(feature = "syntax")]
#[test]
fn the_parser_names_the_noinline_attribute() {
    let source = r#"return luau.parse("@noinline local function f() end").root.body[1].func.attributes[1].type"#;
    assert_eq!(parser().eval::<String>(source).unwrap(), "noinline");
}

/// Luau 0.750 gives the parentheses of `(number)` to the return type's list, not to a group in it.
#[cfg(feature = "syntax")]
#[test]
fn a_parenthesized_return_type_is_not_a_group() {
    let source = r#"
        local tree = luau.parse("local function f(): (number) end")
        return tree.root.body[1].func.returnAnnotation.typeList.types[1].kind
    "#;
    assert_eq!(parser().eval::<String>(source).unwrap(), "TypeReference");
}

/// `LuauTypeGroupInTypeArgumentsLocation`: the group's span stopped at what is inside it.
#[cfg(feature = "syntax")]
#[test]
fn a_group_in_type_arguments_includes_its_parentheses() {
    let source = r#"
        local tree = luau.parse("type T = G<(A | B)?>")
        local group = tree.root.body[1].type.parameters[1].types[1]
        return `{group.kind} {group.column} {group.endColumn}`
    "#;
    assert_eq!(parser().eval::<String>(source).unwrap(), "TypeGroup 12 18");
}

/// `LuauCodegenMaterializingInvalidation`: storing one value can settle where another is kept, and
/// the generator went on with the place from before. Luau checks that only in debug builds.
#[cfg(feature = "jit")]
#[test]
fn native_code_tracks_a_value_whose_register_is_overwritten() {
    use l3i::native_code::{NativeCodeGen, NativeCodeMode, NativeCodeOptions};
    let runtime =
        Runtime::builder().native_code(NativeCodeOptions::default().mode(NativeCodeMode::Eager)).build().unwrap();
    if !runtime.native_code().is_some_and(NativeCodeGen::is_available) {
        return;
    }
    let stack = runtime.stack();
    let source = r"
        local function negations()
            a = not not not a, not (a + {})
            a = not not not not not not not not not not a, not not not not not not not not not not a
            a = #b
        end
        return tostring(pcall(negations))
    ";
    let failed: String = stack.load_source("=negations", source, &optimized()).unwrap().invoke(&stack, ()).unwrap();
    assert_eq!(failed, "false");
}

/// `LuauCodegenIterativeKill`: discarding a long chain of values nothing reads took a native stack
/// frame for each, and a long enough one overflowed the stack.
#[cfg(feature = "jit")]
#[test]
fn native_code_discards_a_long_chain_of_values_on_a_small_stack() {
    use l3i::native_code::{NativeCodeMode, NativeCodeOptions};

    let source = format!(
        "local function total(a: number) local b = a * 2 {} b = 0 return b end return total(1)",
        "b = b * a + 1 ".repeat(4000)
    );
    let compile = move || {
        let options = NativeCodeOptions::default().mode(NativeCodeMode::Eager);
        let runtime = Runtime::builder().native_code(options).build().unwrap();
        let stack = runtime.stack();
        stack.load_source("=chain", &source, &optimized()).unwrap().invoke::<f64, _>(&stack, ()).unwrap()
    };
    let small = std::thread::Builder::new().stack_size(512 * 1024).spawn(compile).unwrap();
    assert_eq!(small.join().unwrap(), 0.0);
}

#[cfg(feature = "analysis")]
mod checker {
    use l3i::analysis::{Analysis, AnalysisOptions, Mode, ModuleConfig, SourceCode, SourceProvider};

    struct Script(&'static str);

    impl SourceProvider for Script {
        fn read_source(&self, _: &str) -> Option<SourceCode> {
            Some(SourceCode { text: self.0.to_owned(), is_script: true })
        }
        fn module_config(&self, _: &str) -> ModuleConfig {
            ModuleConfig { mode: Mode::Strict, ..ModuleConfig::default() }
        }
    }

    /// What strict mode reports, each with its 0-based line.
    fn errors(source: &'static str) -> Vec<(u32, String)> {
        let analysis = Analysis::new(Script(source), AnalysisOptions::default()).unwrap();
        let report = analysis.check("script", false);
        report.diagnostics.iter().map(|d| (d.span.begin_line, d.text.clone())).collect()
    }

    /// `LuauFillInUninitializedGlobals`: a global used in its own first assignment failed one of
    /// Luau's assertions.
    #[test]
    fn a_global_can_appear_in_its_own_first_assignment() {
        let found = errors("x = setmetatable(x, f())\n");
        assert!(found.iter().any(|(_, text)| text.contains("Unknown global 'x'")), "{found:?}");
    }

    /// `LuauIterableMetatableSelfReference`: the checker overflowed its stack.
    #[test]
    fn a_loop_over_a_table_that_is_its_own_metatable_target_is_checked() {
        let found = errors("x = setmetatable(x, {})\nfor _ in x do end\n");
        assert!(found.iter().any(|(_, text)| text.contains("Unknown global 'x'")), "{found:?}");
    }

    /// `LuauSupportNegationOfIntersectionType`: a type function that negates an intersection failed
    /// one of Luau's assertions.
    #[test]
    fn a_type_function_can_negate_an_intersection() {
        let source = r"type function but(all, part)
    local rest = types.intersectionof(all, types.negationof(part))
    return types.intersectionof(types.number, types.negationof(rest))
end
local x: but<string, 'a'> = 5
local y: but<string, 'a'> = 'b'
print(x, y)
";
        let found = errors(source);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].0, 5, "{found:?}");
    }

    /// `LuauReworkSubtypingSubstitutions2`: what a generic had been matched with in one member of a
    /// union, which then did not fit, was kept for the next.
    #[test]
    fn a_generic_function_is_matched_afresh_with_each_member_of_a_union() {
        let source = r"type Numbers = (number) -> (number, 'ok')
type Strings = (string) -> (string, 'bad')
local function make<T>(value: T): (T) -> (T, 'ok')
    return function(given: T): (T, 'ok') return given, 'ok' end
end
local fits: (number) -> (Strings | Numbers) = make
local wrong: (boolean) -> (Strings | Numbers) = make
print(fits, wrong)
";
        let lines: Vec<u32> = errors(source).iter().map(|(line, _)| *line).collect();
        assert_eq!(lines, [6], "{:?}", errors(source));
    }

    /// `LuauErrorSuppressionIncludedInGenerics`: `any` given to a generic function that is given
    /// another was an error.
    #[test]
    fn any_passes_through_two_generic_functions() {
        let source = "local function same<T>(value: T): T return value end\nlocal function apply<T, U>(f: (T) -> U, value: T): U return f(value) end\nlocal anything: any = 1\nlocal applied: any = apply(same, anything)\nprint(applied)\n";
        assert_eq!(errors(source), []);
    }

    /// `LuauSaturateMissingPackWithSharedEmptyPack`: the checker expanded the type until it gave up.
    #[test]
    fn a_recursive_type_can_leave_out_its_type_pack() {
        let found = errors(
            "type Chain<A, E...> = { m: () -> Chain<A>, n: () -> Chain<A> }\nlocal x: Chain<number> = (nil :: any)\nlocal y: string = x.m().n()\nprint(y)\n",
        );
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].0 == 2 && found[0].1.contains("Chain<number>"), "{found:?}");
    }

    /// `LuauInfiniteTypeFinderSaturatesArguments`: the checker expanded such a type until it gave up.
    #[test]
    fn a_type_that_grows_as_it_recurs_is_named_as_such() {
        let found = errors("export type Grows<A..., A...> = { [Grows<any, A...>]: any }\n");
        assert!(found.iter().any(|(_, text)| text.contains("Recursive type being used")), "{found:?}");
        assert!(found.iter().all(|(_, text)| !text.contains("too complex")), "{found:?}");
    }

    /// `LuauAlwaysFillInSelectCall`: the checker never finished with a `select` past the last
    /// argument.
    #[test]
    fn select_past_the_last_argument_has_no_values() {
        assert_eq!(errors("print(select(1))\n"), []);
    }

    /// `LuauFixNormalizeFunctionIntersections`: two functions that differ in their results were
    /// joined by their arguments, so they passed for a function that returns nothing.
    #[test]
    fn an_intersection_of_functions_keeps_their_results() {
        let found = errors(
            "local function outer<A..., B...>(x: (() -> A...) & (() -> B...))\n    local y: (() -> B...) & (() -> A...) = x\n    local z: () -> () = x\n    print(y, z)\nend\nprint(outer)\n",
        );
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].0 == 2 && found[0].1.contains("() -> ()"), "{found:?}");
    }

    /// `LuauAssignIndexHandlesUnions`: an element of one of several array types could be set to
    /// anything.
    #[test]
    fn an_element_of_a_union_of_arrays_has_to_fit_each() {
        let found = errors(
            "local list: { string } | { number } = { 'a' }\nlist[1] = 2\nlocal same: { string } | { string } = { 'a' }\nsame[1] = 'b'\nprint(list, same)\n",
        );
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].0 == 1 && found[0].1.contains("incompatible types"), "{found:?}");
    }

    /// `LuauRefactorAutocompleteAncestry`: nothing was offered in the name of a function being
    /// declared.
    #[test]
    fn the_name_of_a_function_being_declared_completes() {
        let analysis =
            Analysis::new(Script("local lib = {}\nfunction lib.something() end\n"), AnalysisOptions::default())
                .unwrap();
        let _ = analysis.check("script", true);
        let found = analysis.autocomplete("script", 1, 22).unwrap();
        assert!(found.entries.iter().any(|entry| entry.name == "something"), "{found:?}");
    }

    /// `LuauUseExplicitTypeArgsInGenerics`: the callback was offered as `(T) -> T`.
    #[test]
    fn a_callback_completes_with_the_explicit_type_arguments() {
        let source = "local lib = {}\nfunction lib:each<T>(f: (value: T) -> T) f(nil :: any) end\nlib:each<<string>>(function() end)\n";
        let analysis = Analysis::new(Script(source), AnalysisOptions::default()).unwrap();
        let _ = analysis.check("script", true);
        let found = analysis.autocomplete("script", 2, 28).unwrap();
        assert!(found.entries.iter().any(|entry| entry.type_text == "(string) -> string"), "{found:?}");
    }
}
