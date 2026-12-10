//! `local names = values else block end`.

use crate::dialect::{compiles_in_linear_time, instructions, instructions_with, rejected, run};

#[test]
fn the_handler_runs_when_the_first_binding_is_falsy() {
    run(r#"
        local function pick(...) return ... end
        local function name(v, why)
            local got, reason = pick(v, why) else
                return "none: " .. tostring(reason) .. " " .. tostring(got)
            end
            return got
        end
        assert(name("a", "x") == "a" and name(nil, "gone") == "none: gone nil")
        assert(name(false, "off") == "none: off false" and name(0) == 0)
        -- Only the first binding is tested, and each value is evaluated once.
        local calls = 0
        local function once(v) calls += 1 return v end
        local a, b = once(1), once(nil) else error("no") end
        assert(a == 1 and b == nil and calls == 2)
        -- Every way out of a loop.
        local seen = {}
        for i = 1, 6 do
            local v = if i % 2 == 0 then i else nil else continue end
            local w = v < 6 else break end
            table.insert(seen, v)
        end
        assert(table.concat(seen, ",") == "2,4")
        -- The first else the value does not take is the handler's.
        local function chosen(c, x, y) local v = if c then x else y else return "fell" end return v end
        assert(chosen(true, 1, 2) == 1 and chosen(false, 1, 2) == 2 and chosen(true, nil, 2) == "fell")
        local function nested(c, d) local v = if c then 1 else if d then 2 else nil else return "fell" end return v end
        assert(nested(false, true) == 2 and nested(false, false) == "fell")
        -- Handlers nest, and so do function literals in the value.
        local function deep(x)
            local f = if x then function() local y = x.y else return "no y" end return y end else nil else
                local z = nil else return "inner" end
                return z
            end
            return f()
        end
        assert(deep({ y = 3 }) == 3 and deep({}) == "no y" and deep(nil) == "inner")
        -- An `if` keeps its own else; a handler inside one needs a block of its own, or its else.
        local function inside(c, v)
            if c then
                do local x = v else return "handled" end return x end
            else
                local x = v else return "handled else" end
                return x
            end
        end
        assert(inside(true, nil) == "handled" and inside(false, nil) == "handled else" and inside(true, 4) == 4)
        local function plain(c) if c then local x = 1 else return "else" end return "then" end
        assert(plain(false) == "else" and plain(true) == "then")
        -- A handler that falls off its end raises.
        local function quiet() end
        local ok, e = pcall(function() local v = nil else quiet() end return v end)
        assert(not ok and string.find(e, "JSL local-else handler must leave the scope", 1, true), e)
        local error = function() return "shadowed" end
        ok, e = pcall(function() local v = nil else error() end return v end)
        assert(not ok and string.find(e, "JSL local-else handler must leave the scope", 1, true), e)
        repeat local v = nil else break end until true
        while true do local v = nil else break end end
        local t: {number}? = { 1 } else return end
        assert(t[1] == 1)
    "#);
}

#[test]
fn what_is_around_it_does_not_hide_it() {
    const HANDLED: &str = "local v = nil else return 'handled' end return 'fell'";
    for before in [
        "if false then return end",
        "type A<T> = {T} type B = A<number>\nif false then return end",
        "type A<T, U> = {T} type B<T> = A<string, A<T, nil>>\nif false then return end",
        "type A<T> = {T} local z = {} :: A<number>\nif z == nil then return 1 else z = {} end",
        "type A<T> = {T} local M = {} function M.f(x): A<number>\nif x then return {} else return {1} end end",
        "type A<T> = {T} type B = nil | A<number>\nif false then return end",
        "local a, b, c = 1, 2, 3 local z = a < b, c > if a then 1 else 2",
        "local z = --[[ c ]] if false then 1 else 2",
        "local z = if false then 1 else -- c\nif true then 2 else 3",
        "@[native]\nlocal function f() end",
        "@[deprecated {reason='x'}]\nlocal function f() end",
    ] {
        run(&format!("local got = (function()\n{before}\n{HANDLED}\nend)() assert(got == 'handled', got)"));
        l3i::source::compile(&format!("{before}\n{HANDLED}"), &l3i::source::CompileOptions::default())
            .unwrap_or_else(|e| panic!("{before}: {e}"));
    }
    run("local t = {x = 4} local{x} = t assert(x == 4)");
    run("local v = --[[ c ]] if false then 1 else nil else return end error('fell')");
    run(
        "type function T(x) local v = x else error('a') end return v end\ntype function U(x) local v = x else print(x) end return v end",
    );
}

/// An `if` after a `>` that ends a type begins a statement.
#[test]
fn a_type_before_an_if_does_not_hide_what_follows() {
    run(r"
        type B<T> = {T}
        type A<T = number> = B<T>
        if true then end
        local a = 1 else return end
        type C<T = B<number>, U = A<T>> = B<A<U>>
        if true then end
        local function f<T>(v: T) return v end
        local g = f<<number>>
        if true then end
        local h = f<<B<number>>>
        if true then end
        local b = nil else assert(a == 1 and g(2) == 2 and h(nil) == nil) return end
        error('not reached')");
}

#[test]
fn many_of_them_compile_in_linear_time() {
    let source = |n: usize| "do local v = f() else return end end\ng() do g() end\n".repeat(n);
    l3i::source::compile(&source(100), &l3i::source::CompileOptions::default()).unwrap();
    compiles_in_linear_time("local else", &source(2_000), &source(16_000));
}

#[test]
fn an_error_handler_is_inlined_like_the_if() {
    let terms = " + t.y".repeat(8);
    let call = "for _ = 1, 100 do g(x) end";
    for handler in ["error('no')", "quiet()"] {
        let with = format!(
            "local function quiet() end local function g(t) local v = t.x else {handler} end return v{terms} end {call}"
        );
        let plain = format!(
            "local function quiet() end local function g(t) local v = t.x if not v then {handler} end return v{terms} end {call}"
        );
        for level in 0..=2 {
            let options = l3i::source::CompileOptions { optimization_level: level, ..Default::default() };
            let setup = "x = { x = 1, y = 2 }";
            assert_eq!(
                instructions_with(setup, &with, &options),
                instructions_with(setup, &plain, &options),
                "{handler} at O{level}"
            );
        }
    }
}

/// No call is trusted to leave, not even of the global `error`: setup code, or the host, may bind
/// one that returns, and then the handler still raises.
#[test]
fn a_handler_leaves_even_when_error_returns() {
    let check = "local ok, e = pcall(function() local v = nil else error('missing') end return v end)\n\
                 assert(not ok and string.find(e, 'JSL local-else handler must leave the scope', 1, true), e)";
    for level in 0..=2 {
        let options = l3i::source::CompileOptions { optimization_level: level, ..Default::default() };
        // Replaced by the setup chunk itself, which compiles before any seal.
        let runtime = l3i::Runtime::new().unwrap();
        runtime.initialize(&format!("error = function() end\n{check}")).unwrap();
        // Bound by the host before the seal, and then sealed.
        let runtime = l3i::Runtime::new().unwrap();
        runtime.initialize("error = function() end").unwrap();
        runtime
            .stack()
            .with_frame(|frame| {
                let chunk = runtime.load(frame, "=t", check, &options)?;
                let chunk = l3i::value::Function::from_value(l3i::value::Value::store(chunk)?)?;
                chunk.invoke::<(), _>(frame, ())
            })
            .unwrap_or_else(|e| panic!("O{level}: {e}"));
        assert!(runtime.is_sealed());
    }
}

#[cfg(feature = "analysis")]
#[test]
fn modules_that_require_each_other_check_clean() {
    use l3i::analysis::{Analysis, AnalysisOptions, Mode, ModuleConfig, SourceCode, SourceProvider};
    struct Chain(usize);
    impl SourceProvider for Chain {
        fn read_source(&self, name: &str) -> Option<SourceCode> {
            let at: usize = name.strip_prefix('m')?.parse().ok()?;
            let next =
                if at < self.0 { format!("local nx = require('m{}')\n", at + 1) } else { "local nx = 1\n".into() };
            let text = format!(
                "local function get(): number? return 1 end\nlocal v = get() else error('no') end\n{next}return {{ nx = nx, v = v }}"
            );
            Some(SourceCode { text, is_script: false })
        }
        fn resolve_module(&self, _: &str, specifier: &str) -> Option<String> {
            Some(specifier.to_owned())
        }
        fn module_config(&self, _: &str) -> ModuleConfig {
            ModuleConfig { mode: Mode::Strict, ..ModuleConfig::default() }
        }
        fn human_name(&self, name: &str) -> Option<String> {
            Some(name.to_owned())
        }
    }
    for solver in crate::dialect::SOLVERS {
        for length in [1, 2, 5, 20] {
            let options = AnalysisOptions { solver, ..AnalysisOptions::default() };
            let report = Analysis::new(Chain(length), options).unwrap().check("m0", false);
            assert!(report.diagnostics.is_empty(), "{solver:?} {length}: {:?}", report.diagnostics);
        }
    }
}

#[test]
fn it_works_beside_the_rest_of_the_dialect() {
    run(r"
        local xs = { { id = 1 }, { id = 2 } }
        local ids = [for {id} in xs => id] else return end
        local {id} = first[for x in xs => x]
        local n = sum[for x in xs if x.id > 0 => x.id] else return end
        assert(#ids == 2 and id == 1 and n == 3)
        local got = [for x in xs => (function() local v = x.id else return 0 end return v end)()]
        assert(got[2] == 2)
        local tail = xs[2:2] else return end
        assert(tail[1].id == 2)
    ");
}

#[test]
fn what_is_not_one_is_rejected() {
    for (source, expected) in [
        ("local {x} = f() else return end", "a record pattern declaration cannot have an 'else'"),
        ("const x = f() else return end", "Expected"),
        ("export local x = f() else return end", "declarations cannot have an 'else'"),
        ("local x = f(); else return end", "expected 'else' right after the values of a local declaration"),
        ("local a, a = nil, 2 else return end", "cannot repeat its first name"),
        ("local x else return end", "needs a value"),
        ("local x = 1 f() else return end", "expected 'else' right after the values of a local declaration"),
        ("local x = 1 else end", "must end with return, break, continue or a call"),
        ("local x = 1 else x = 2 end", "must end with return, break, continue or a call"),
        ("local x = 1 else if y then return end end", "must end with return, break, continue or a call"),
        ("local x = 1 else return", "expected 'end' to close"),
        ("x = 1 else return end", "Expected <eof>, got 'else'"),
        ("if a then return else return else return end", "got 'else'"),
        ("local function f() end else return end", "Expected <eof>, got 'else'"),
    ] {
        let error = rejected(source);
        assert!(error.contains(expected), "{source}: {error}");
    }
}

#[test]
fn it_costs_what_the_if_costs() {
    for body in [
        ("local v = x else return 0 end return v", "local v = x if not v then return 0 end return v"),
        ("local v, w = f() else error(w) end return v", "local v, w = f() if not v then error(w) end return v"),
    ] {
        let setup = "x = 1 function f() return 2, 3 end";
        assert_eq!(instructions(setup, body.0), instructions(setup, body.1), "{}", body.0);
    }
}

#[test]
fn errors_and_lines_are_the_sources() {
    run(
        "local ok, e = pcall(function()\n  local v =\n    nil\n  else\n    error('here')\n  end\nend)\nassert(string.find(e, ':5: here'), e)\n\
         ok, e = pcall(function()\n  local f = print else return end\n  local x = f.y.z\nend)\nassert(string.find(e, ':11:'), e)",
    );
    assert!(rejected("local v = f() else\n  return 1 +\nend").contains(":3:"));
}

#[cfg(feature = "analysis")]
#[test]
fn the_checker_narrows_the_binding() {
    use crate::dialect::{SOLVERS, diagnostics};
    const SETUP: &str = "--!strict\nlocal function get(): (number?, string?) return nil, nil end\n";
    for solver in SOLVERS {
        for good in [
            "local function f(): number local v, why = get() else return 0 end return v end\nprint(f())",
            "local function f(): number local v, why = get() else error(why or '') end return v end\nprint(f())",
            "for _ = 1, 2 do local v = get() else continue end local n: number = v print(n) end",
        ] {
            let found = diagnostics(&format!("{SETUP}{good}"), solver);
            assert!(found.is_empty(), "{solver:?} {good}: {found:?}");
        }
        let found =
            diagnostics(&format!("{SETUP}local v = get() else\n  return v.missing\nend\nlocal s: string = v"), solver);
        assert!(found.iter().any(|d| d.starts_with("6: ")), "{solver:?}: {found:?}");
        assert!(found.iter().all(|d| !d.contains("__l3i")), "{found:?}");
        let found = diagnostics(&format!("{SETUP}local v = get() else print(v) v = 1 end"), solver);
        assert!(
            found.iter().any(|d| d.starts_with("3: ") && d.contains("must end with return")),
            "{solver:?}: {found:?}"
        );
    }
}

#[cfg(feature = "syntax")]
#[test]
fn the_syntax_tree_has_the_handler() {
    use l3i::extension::{RuntimePlan, RuntimePolicy};
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(l3i::syntax::SyntaxExtension)
        .finalize()
        .unwrap();
    let runtime = l3i::Runtime::from_plan(&plan).unwrap();
    runtime
        .exec(
            r#"
        local source = "local a, b = f() else\n  return b\nend\nlocal c = 1"
        local tree = luau.parse(source)
        assert(#tree.errors == 0 and #tree.root.body == 2)
        local l = tree.root.body[1]
        assert(l.kind == "StatLocal" and #l.vars == 2 and l.handler.kind == "StatBlock")
        assert(l.handler.body[1].kind == "StatReturn" and l.handler.line == 1 and l.handler.column == 18, l.handler.column)
        assert(l.endLine == 3 and l.elseLocation.column == 18)
        assert(tree.root.body[2].handler == nil)
        local ended = luau.parse("local v = f() else return 1 end;").root.body[1]
        assert(ended.hasSemicolon and not ended.handler.hasSemicolon and not l.hasSemicolon)
        assert(#luau.parse(source, { dialect = "luau" }).errors > 0)
        for n = 1, #source do
            local half = luau.parse(string.sub(source, 1, n))
            if n >= 18 and n < 34 then assert(#half.errors > 0, n) end
        end
    "#,
        )
        .unwrap();
}
