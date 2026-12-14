//! Luau's value exports (`LuauExportValueSyntax`, `LuauOptimizeExportTable`,
//! `LuauExportValueTypecheck`): what a module exports, the errors, and l3i's own syntax with them.

use l3i::Runtime;
use l3i::source::{CompileOptions, LoadScope, LoweringMode, disassemble, lowering_snapshot};

/// `test` run with the global `chunk`, a function that runs `module`.
fn with_module(module: &str, test: &str) -> Result<String, String> {
    let runtime = Runtime::new().unwrap();
    let chunk = {
        let stack = runtime.stack();
        stack.load_source("=m", module, &CompileOptions::default()).map_err(|e| e.to_string())?
    };
    let test = runtime.load_function(&format!("return function(chunk) {test} end")).map_err(|e| e.to_string())?;
    test.invoke::<String, _>(&runtime.stack(), (&chunk,)).map_err(|e| e.to_string())
}

const LIST: &str = "local keys = {} for k, v in chunk() do table.insert(keys, `{k}={type(v)}`) end table.sort(keys) return table.concat(keys, ' ')";

#[test]
fn a_module_returns_its_exports_as_a_frozen_table() {
    let module =
        "export local a = 1\nexport const b = 2\nexport function f(n) return if n == 0 then a + b else f(n - 1) end\n";
    assert_eq!(with_module(module, LIST).unwrap(), "a=number b=number f=function");
    let test = "local m = chunk() return `{table.isfrozen(m)} {m.f(3)}`";
    assert_eq!(with_module(module, test).unwrap(), "true 3");
}

#[test]
fn an_exported_variable_changes_only_while_its_module_loads() {
    assert_eq!(with_module("export local a = 1\na = 5", "return tostring(chunk().a)").unwrap(), "5");
    let later = with_module("export local a = 1\nexport function bump() a += 1 end", "chunk().bump() return ''");
    assert!(later.unwrap_err().contains("m:2: attempt to modify a readonly table"));
    let outside = with_module("export local a = 1", "chunk().a = 2 return ''");
    assert!(outside.unwrap_err().contains("attempt to modify a readonly table"));
}

#[test]
fn a_compound_assignment_reads_the_export_before_evaluating_the_rhs() {
    for op in ["or", "??"] {
        let module = format!(
            "export local n = 1
            local function mutate()
                n = 10
                return 2
            end
            n += (mutate() {op} 0) + 0"
        );
        assert_eq!(with_module(&module, "return tostring(chunk().n)").unwrap(), "3", "{module}");
    }
}

#[test]
fn misplaced_exports_are_errors_on_their_own_line() {
    for (source, expected) in [
        ("export local a = 1\nreturn a", "m:2: Exporting values is not compatible with top-level return"),
        ("\ndo export local a = 1 end", "m:2: 'export' may only be applied to top-level statements"),
        ("export local a = 1\nexport local a = 2", "m:2: Duplicate exported identifier 'a'"),
        ("export local {a} = {}\nexport local a = 2", "m:2: Duplicate exported identifier 'a'"),
    ] {
        let error = with_module(source, "return ''").unwrap_err();
        assert!(error.contains(expected), "{source}: {error}");
    }
    let error = Runtime::new().unwrap().exec("export local {a} = {}\n\nexport function f()\n  error('here')\nend\nf()");
    assert!(error.unwrap_err().to_string().contains("exec:4: here"));
}

/// `LuauOptimizeExportTable`: constants go into the table the module is built from.
#[test]
fn constant_exports_are_built_into_the_export_table() {
    let listing =
        disassemble("export const b = 2\nexport function f() return b end", &CompileOptions::default()).unwrap();
    assert!(listing.contains("DUPTABLE") && listing.contains("{['b'] = 2"), "{listing}");
}

#[test]
fn comprehensions_work_in_exports() {
    let module = "export local xs = [for x in {1, 2, 3} if x > 1 => x * 2]\nexport function double(v) return [for x in v => x * 2] end";
    let test = "local m = chunk() return table.concat(m.xs, ',') .. ' ' .. table.concat(m.double({5}), ',')";
    assert_eq!(with_module(module, test).unwrap(), "4,6 10");
}

#[test]
fn an_exported_record_pattern_exports_the_names_it_binds() {
    let module = "local r = {p = 1, q = {z = 2}, s = 3}\nexport local {p, q: {z}, s: renamed} = r\nexport function f({x, y}) return x + y end";
    assert_eq!(with_module(module, LIST).unwrap(), "f=function p=number renamed=number z=number");
    assert_eq!(with_module(module, "return tostring(chunk().f({x = 1, y = 2}))").unwrap(), "3");
}

#[test]
fn an_export_on_its_own_line_keeps_line_numbers() {
    let module = "type L<T> = {T}\ntype N = L<number>\nexport -- why\nlocal {a} = {a = 1}\nerror('here')";
    assert!(with_module(module, "chunk() return ''").unwrap_err().contains("m:5: here"));
    let module = "type L<T> = {T}\ntype N = L<number>\nexport\nlocal {a} = {a = 1}";
    assert_eq!(with_module(module, LIST).unwrap(), "a=number");
}

/// Programs in which `export` is an ordinary name right before a pattern, and what they return.
const ORDINARY: &[(&str, &str)] = &[
    ("local t = {export = {a = 7}}\nlocal y = t.export\nlocal {a} = y\nreturn a", "7"),
    ("local export = {a = 7}\nlocal y = export\nlocal {a} = y\nreturn a", "7"),
    ("local t = {export = {a = 7}}\nlocal y = t.export local {a} = y\nreturn a", "7"),
    ("local export\nlocal {a} = {a = 7}\nreturn a", "7"),
    ("local export = 7\nlocal y = if false then 0 else export\nlocal {a} = {a = 5}\nreturn y + a", "12"),
    ("local export = 7\nlocal y = if true then export else export\nlocal {a} = {a = 5}\nreturn y + a", "12"),
    (
        "local export = 7\nlocal y = if false then 0 elseif true then if false then 1 else export else 2\nlocal {a} = {a = 5}\nreturn y + a",
        "12",
    ),
    (
        "local export = 7\nlocal y = if false then 0 elseif false then 1 else if false then 2 else\n-- why\nexport\nlocal {a} = {a = 5}\nreturn y + a",
        "12",
    ),
    ("local export = 2\nlocal c = 3 >\n    export\nlocal {a} = {a = 7}\nreturn if c then a else 0", "7"),
    ("local export = 2\nlocal c = 3 > export local {a} = {a = 7}\nreturn if c then a else 0", "7"),
    ("local export = 2\nlocal c = 1 <\n    export\nlocal {a} = {a = 7}\nreturn if c then a else 0", "7"),
    ("local export = 2\nlocal c = not export\nlocal {a} = {a = 7}\nreturn if c then 0 else a", "7"),
    ("local export = 2\nlocal c = 1 ..\nexport\nlocal {a} = {a = 7}\nreturn c .. a", "127"),
    ("local export = true\nlocal c = false or\nexport\nlocal {a} = {a = 7}\nreturn if c then a else 0", "7"),
    ("type export = number\nlocal n: export\nlocal {a} = {a = 7}\nreturn a", "7"),
    ("type export = number\ntype N = number |\nexport\nlocal {a} = {a = 7}\nreturn a", "7"),
    ("type export = number\ntype F = (number) -> export\nlocal {a} = {a = 7}\nreturn a", "7"),
    ("local export = 1\nlocal y = 2 :: typeof(export)\nexport = y\nlocal {a} = {a = 7}\nreturn a", "7"),
    (
        "local r = {}\nlocal n = 0\nrepeat n += 1 until n > 1\nlocal export = r\nr.x = export\nlocal {a} = {a = 7}\nreturn a",
        "7",
    ),
];

/// Text that may come right before a real export of a pattern, on its line or the next.
const BEFORE: &[&str] = &[
    "",
    "local n = 1",
    "local s = 'x'",
    "local s = `x`",
    "local t = {}",
    "local t = {} local u = t[1]",
    "type N = number",
    "type N = number?",
    "type N = 'x'",
    "type B<T> = {v: T} type N = B<number>",
    "type B<T> = {v: T} type N = B<B<number>>",
    "type B<T> = {v: T} local b: B<number>",
    "type N = typeof(1)",
    "type F = () -> ()",
    "type F = (number) -> {number}",
    "local x = 1 :: number",
    "local y = if true then 1 else 2",
    "local c = 1 > 2",
    "do end",
    "local function f() end",
    "local export = 1",
    "print;",
];

#[test]
fn a_name_spelled_export_before_a_pattern_stays_a_name() {
    for (source, expected) in ORDINARY {
        assert_eq!(with_module(source, "return tostring(chunk())").as_deref(), Ok(*expected), "{source}");
        let lowered = lowering_snapshot(source, LoweringMode::Compile).unwrap();
        assert!(!lowered.contains("export local a ="), "{lowered}");
    }
}

#[test]
fn a_real_export_of_a_pattern_is_found_whatever_comes_before_it() {
    for before in BEFORE {
        // `print;` is not a statement; everything else is, with or without a line break.
        let before = if *before == "print;" { "print();" } else { before };
        for gap in [" ", "\n", " --[[c]] ", "\n\n-- c\n"] {
            let source = format!("{before}{gap}export local {{x, y: {{z}}}} = {{x = 1, y = {{z = 2}}}}");
            assert_eq!(with_module(&source, LIST).as_deref(), Ok("x=number z=number"), "{source}");
            let lowered = lowering_snapshot(&source, LoweringMode::Compile).unwrap();
            assert_eq!(lowered.matches("export local ").count(), 2, "{lowered}");
            assert!(!lowered.contains("export local __l3i"), "{lowered}");
        }
    }
}

#[test]
fn an_exported_pattern_that_binds_no_name_is_an_error() {
    for (line, source) in [
        (1, "export local {} = {}"),
        (2, "local function f()\n    export local {} = {}\nend\nf()"),
        (1, "export local {nested: {}} = {nested = {}}"),
        (3, "type B<T> = {v: T}\ntype N = B<number>\nexport local {a: {b: {}}} = {}"),
    ] {
        let error = with_module(source, "return ''").unwrap_err();
        let expected = format!("m:{line}: an exported record pattern must bind at least one name");
        assert!(error.contains(&expected), "{source}: {error}");
    }
    let nested = with_module("\ndo\n  export local {a} = {a = 1}\nend", "return ''").unwrap_err();
    assert!(nested.contains("m:3: 'export' may only be applied to top-level statements"), "{nested}");
    assert_eq!(with_module("local {} = {}\nreturn 1", "return tostring(chunk())").as_deref(), Ok("1"));
}

#[cfg(feature = "syntax")]
#[test]
fn the_tree_tells_an_export_from_a_name() {
    use l3i::extension::{RuntimePlan, RuntimePolicy};
    use l3i::syntax::SyntaxExtension;
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(SyntaxExtension)
        .finalize()
        .unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let parse = runtime
        .load_function(
            r"
            return function(source)
                local r = luau.parse(source)
                local out = {}
                for _, e in r.errors do table.insert(out, e.message) end
                for _, s in r.root.body do
                    if s.kind == 'StatLocalPattern' then table.insert(out, tostring(s.isExported)) end
                end
                return table.concat(out, ' | ')
            end
            ",
        )
        .unwrap();
    let exported = |source: &str| -> String { parse.invoke(&runtime.stack(), (source,)).unwrap() };
    for (source, _) in ORDINARY {
        assert_eq!(exported(source), "false", "{source}");
    }
    for before in BEFORE.iter().filter(|b| **b != "print;") {
        assert_eq!(exported(&format!("{before} export local {{x}} = {{x = 1}}")), "true", "{before}");
    }
    assert!(exported("export local {} = {}").starts_with("an exported record pattern must bind at least one name"));
}

#[cfg(feature = "syntax")]
#[test]
fn the_tree_marks_exported_declarations() {
    use l3i::extension::{RuntimePlan, RuntimePolicy};
    use l3i::syntax::SyntaxExtension;
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(SyntaxExtension)
        .finalize()
        .unwrap();
    Runtime::from_plan(&plan)
        .unwrap()
        .exec(
            r#"
            local source = "export local a = 1\nexport local {b} = r\nlocal {c} = r\nexport function f() end"
            local result = luau.parse(source, { dialect = 'l3i' })
            assert(#result.errors == 0, result.errors[1] and result.errors[1].message)
            local seen = {}
            for _, s in result.root.body do
                table.insert(seen, `{s.kind} {s.isExported} {s.line}:{s.column}-{s.endLine}:{s.endColumn}`)
            end
            local got = table.concat(seen, " | ")
            assert(got == "StatLocal true 1:1-1:18 | StatLocalPattern true 2:1-2:20 | StatLocalPattern false 3:1-3:13 | StatLocalFunction true 4:1-4:23", got)
            "#,
        )
        .unwrap();
}

mod requires {
    use l3i::Runtime;
    use l3i::bind::Call;
    use l3i::require::{Load, Navigate, RequireNavigator};
    use l3i::source::{CompileOptions, compile};
    use l3i::stack::Scope;

    /// Every path is the one module.
    struct One;

    impl RequireNavigator for One {
        fn reset(&self, _: &str) -> Navigate {
            Navigate::Success
        }
        fn to_parent(&self) -> Navigate {
            Navigate::Success
        }
        fn to_child(&self, _: &str) -> Navigate {
            Navigate::Success
        }
        fn is_module_present(&self) -> bool {
            true
        }
        fn chunkname(&self) -> Option<String> {
            Some("@lib".to_owned())
        }
        fn loadname(&self) -> Option<String> {
            Some("lib".to_owned())
        }
        fn cache_key(&self) -> Option<String> {
            Some("lib".to_owned())
        }
        fn load(&self, call: &Call<'_>, _: &str, _: &str, _: &str) -> l3i::Result<Load> {
            let source =
                "export const limit = 3\nexport local {x} = {x = 4}\nexport function add(n) return n + limit + x end";
            let bytecode = compile(source, &CompileOptions::default())?;
            let state = call.state();
            let top = call.stack().top();
            // SAFETY: the chunk is loaded and run on the requiring thread; its results stay on the
            // call for Luau to collect. A load error leaves its message on top and is re-raised.
            unsafe {
                if l3i::ffi::luau_load(state, c"@lib".as_ptr(), bytecode.as_ptr().cast(), bytecode.len(), 0)
                    != l3i::ffi::LUA_OK
                {
                    return Err(l3i::Error::LuaErrorOnStack);
                }
                l3i::ffi::lua_call(state, 0, l3i::ffi::LUA_MULTRET);
                Ok(Load::Results(l3i::ffi::lua_gettop(state) - top))
            }
        }
    }

    #[test]
    fn a_required_module_gives_its_exports() {
        let runtime = Runtime::new().unwrap();
        runtime.install_require(One).unwrap();
        runtime
            .exec("local m = require('./lib') assert(m.limit == 3 and m.x == 4 and m.add(1) == 8 and require('./lib') == m)")
            .unwrap();
    }
}

/// `LuauExportValueTypecheck`: a module's exports are the type `require` gives.
#[cfg(feature = "analysis")]
#[test]
fn exports_have_types_in_the_modules_that_require_them() {
    use l3i::analysis::{Analysis, AnalysisOptions, Mode, ModuleConfig, SourceCode, SourceProvider};

    struct Two(&'static str);

    impl SourceProvider for Two {
        fn read_source(&self, name: &str) -> Option<SourceCode> {
            const LIB: &str = "--!strict\nlocal r = {p = 'text'}\nexport local n = 1\nexport local {p} = r\nexport function f(x: number): string return tostring(x) end\n";
            let main = name == "main";
            Some(SourceCode { text: if main { self.0 } else { LIB }.to_owned(), is_script: main })
        }
        fn resolve_module(&self, _: &str, _: &str) -> Option<String> {
            Some("lib".to_owned())
        }
        fn module_config(&self, _: &str) -> ModuleConfig {
            ModuleConfig { mode: Mode::Strict, ..ModuleConfig::default() }
        }
        fn human_name(&self, name: &str) -> Option<String> {
            Some(name.to_owned())
        }
    }

    // `export` as a name in the module that requires it is typed as a name.
    for (line, expected) in [
        (
            "local export = 2\nlocal c: boolean = 3 >\n    export\nlocal {a} = {a = 7}\nlocal n: number = a\nprint(c, n, m.n)",
            None,
        ),
        ("local export = 7\nlocal y: number = if m.n > 0 then 0 else export\nlocal {a} = {a = 5}\nprint(y + a)", None),
        ("export local {} = m", Some("an exported record pattern must bind at least one name")),
        ("local a: number, b: string, c: string = m.n, m.f(2), m.p; print(a, b, c)", None),
        ("local a: string = m.n; print(a)", Some("Expected this to be 'string', but got 'number'")),
        ("local a: number = m.p; print(a)", Some("Expected this to be 'number', but got 'string'")),
        ("m.f('x')", Some("Expected this to be 'number', but got 'string'")),
        ("print(m.missing)", Some("Key 'missing' not found")),
    ] {
        let source: &'static str = format!("--!strict\nlocal m = require('./lib')\n{line}\n").leak();
        let analysis = Analysis::new(Two(source), AnalysisOptions::default()).unwrap();
        let report = analysis.check("main", true);
        let text: Vec<&str> = report.diagnostics.iter().map(|d| d.text.as_str()).collect();
        match expected {
            None => assert!(text.is_empty(), "{line}: {text:?}"),
            Some(expected) => assert!(text.len() == 1 && text[0].contains(expected), "{line}: {text:?}"),
        }
    }
}

/// Luau's linter calls an export its own module never reads unused. Everything else it says
/// about unused names stands, next to an export or under the same name.
#[cfg(feature = "analysis")]
#[test]
fn an_export_is_never_reported_as_unused() {
    use l3i::analysis::{Analysis, AnalysisOptions, DiagnosticKind, ModuleConfig, SourceCode, SourceProvider};

    const SOURCE: &str = r"export local value = 1
export const other = 2
export local one, two = 1, 2
export function go() return 1 end
export local {x, y: {z}} = { x = 1, y = { z = 2 } }
export const module = require('./module')
local unused = 3
local function idle() end
local import = require('./module')
local {left} = { left = 1 }
do local value = 4 end
";

    struct Files;

    impl SourceProvider for Files {
        fn read_source(&self, name: &str) -> Option<SourceCode> {
            let text = if name == "main" { SOURCE } else { "export const ready = true" };
            Some(SourceCode { text: text.to_owned(), is_script: false })
        }
        fn resolve_module(&self, _: &str, required: &str) -> Option<String> {
            Some(required.trim_start_matches("./").to_owned())
        }
        fn module_config(&self, _: &str) -> ModuleConfig {
            ModuleConfig::default()
        }
        fn human_name(&self, name: &str) -> Option<String> {
            Some(name.to_owned())
        }
    }

    let analysis = Analysis::new(Files, AnalysisOptions::default()).unwrap();
    let report = analysis.check("main", true);
    let mut unused: Vec<(u32, &str)> = report
        .diagnostics
        .iter()
        .filter(|d| d.kind == DiagnosticKind::LintWarning && d.name.ends_with("Unused"))
        .map(|d| (d.span.begin_line + 1, d.name.as_str()))
        .collect();
    unused.sort_unstable();
    assert_eq!(
        unused,
        [(7, "LocalUnused"), (8, "FunctionUnused"), (9, "ImportUnused"), (10, "LocalUnused"), (11, "LocalUnused")],
        "{:?}",
        report.diagnostics
    );
}
