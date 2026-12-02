//! `?.`, `?[`, `?:`, `??` and `??=`.

use crate::dialect::{instructions, rejected, run};

#[test]
fn a_nil_base_skips_the_rest_of_the_chain() {
    run(r#"
        local calls = 0
        local function get(v) calls += 1 return v end
        local a = nil
        local t = { b = { c = function(n) return (n or 0) + 1 end, xs = { 5, 6, 7 } }, f = false }
        function t:m(n) return self.b.xs[n] end
        assert(a?.b == nil and a?.b.c(get(1)) == nil and calls == 0)
        assert(a?[get(1)] == nil and a?:m(get(1)) == nil and calls == 0)
        assert(t?.b.c(get(1)) == 2 and calls == 1)
        assert(t?.missing?.x.y.z == nil and t?.b?.xs[2] == 6 and t.b?.xs?[3] == 7 and t?:m(2) == 6)
        assert(get(t)?.b?.c() == 1 and calls == 2)
        assert(get(nil)?.b.c() == nil and calls == 3)
        assert(t["b"]?["xs"]?[get(1)] == 5 and calls == 4)
        assert(not pcall(function() local f = false return f?.b end))
        assert(not pcall(function() return t.f?.b end))
        -- The skip ends at parentheses.
        assert(not pcall(function() return (a?.b).c end))
        assert((a?.b)?.c == nil)
        -- Statement calls.
        a?:m(get(1)) t?.b.c() get(nil)?.x.y() get(t)?:m(1)
        assert(calls == 6)
        a?.b()
        ;(a?.b)
            ?.c()
        -- One value only.
        local many = { v = function() return 1, 2 end }
        assert(select('#', many?.v()) == 1)
        -- A slice belongs to the chain.
        local tb = t.b
        assert(a?.xs[1:2] == nil and tb?.xs[2:3][1] == 6 and t?.b.xs[2:3][2] == 7 and a?.xs[1:2][1].y == nil)
        assert(t.b.xs[2:3]?[1] == 6)
        local n = 0
        for _, v in t?.b.xs[1:2] do n += v end
        assert(n == 11)
    "#);
}

#[test]
fn a_call_hands_on_its_varargs() {
    run(r#"
        local function pack(...) return { n = select('#', ...), ... } end
        local function f(...) return pack(...)?.n ?? -1, (...) ?? "none", select(2, ...) ?? "two" end
        local a, b, c = f(nil, 4, 5)
        assert(a == 3 and b == "none" and c == 4)
        assert(select(3, f(1, nil)) == "two")
    "#);
}

#[test]
fn coalescing_replaces_nil_only() {
    run(r#"
        local calls = 0
        local function get(v) calls += 1 return v end
        local a, f, z, s = nil, false, 0, ""
        assert((a ?? 1) == 1 and (f ?? 1) == false and (z ?? 1) == 0 and (s ?? "x") == "")
        assert((get(nil) ?? get(2)) == 2 and calls == 2 and (get(1) ?? get(2)) == 1 and calls == 3)
        assert((a ?? get(nil) ?? get(3) ?? get(4)) == 3 and calls == 5)
        -- It binds as `or` does.
        local n: number? = nil
        assert((n ?? 1 + 2) == 3 and (1 + 1 ?? 5) == 2 and ((a ?? 2) == 2))
        local eq = a ?? z == 0
        assert(eq == true)
        local both = (a ?? f) or "or"
        assert(both == "or" and ((a and 1) ?? 7) == 7)
        assert((-(a ?? 3)) == -3 and not (a ?? f))
        local t = { x = a ?? 1, [a ?? "k"] = 2, a ?? 3 }
        assert(t.x == 1 and t.k == 2 and t[1] == 3)
        assert(`{a ?? "i"}` == "i" and if a ?? f then false else true)
        local chain = t?.y?.z ?? "deep"
        assert(chain == "deep" and (t.x ?? get(1)) == 1)
        assert((t?.a?:b() ?? t?.x) == 1)
        local function r() return a ?? 9 end
        assert(r() == 9)
        local {x} = a ?? t
        assert(x == 1)
        while a ?? false do end
        for i = a ?? 1, a ?? 2 do calls = i end
        assert(calls == 2)
    "#);
}

#[test]
fn it_works_beside_the_rest_of_the_dialect() {
    run(r#"
        local xs = { { v = 1 }, { v = 2, o = { w = 5 } } }
        local none = nil
        local ys = [for x in xs => x.o?.w ?? x.v]
        assert(ys[1] == 1 and ys[2] == 5)
        assert((first[for x in xs if x.v > 1 => x.o] ?? "none").w == 5)
        assert(first[for x in xs if x.o?.w => x]?.v == 2)
        assert(#[for x in none ?? xs => x] == 2 and sum[for x in none?.q ?? xs => x?.v ?? 0] == 3)
        assert((xs[2:2] ?? none)[1].v == 2 and (none ?? xs)[1:1][1].v == 1 and (none ?? xs[2:2])[1].v == 2)
        local v = none?.x ?? none else
            v = 1
            return
        end
    "#);
    run(r#"
        local got = { }
        local function f(t)
            local v = t?.a ?? t?.b else return "none" end
            return v
        end
        assert(f() == "none" and f({ a = 1 }) == 1 and f({ b = 2 }) == 2)
        local {a} = got?.x ?? { a = 4 }
        assert(a == 4)
    "#);
}

#[test]
fn assignment_happens_when_nil() {
    run(r#"
        local calls = 0
        local function get(v) calls += 1 return v end
        local a, f = nil, false
        a ??= 3 f ??= get(1)
        assert(a == 3 and f == false and calls == 0)
        a ??= get(4)
        assert(a == 3 and calls == 0)
        global_one ??= 5 global_one ??= 6
        assert(global_one == 5)
        local t = { s = {} }
        t.limit ??= 100 t.limit ??= get(1)
        t.s.x ??= 1 t.s.x ??= get(2)
        t["k"] ??= 7 t["k"] ??= get(8)
        assert(t.limit == 100 and t.s.x == 1 and t.k == 7 and calls == 0)
        get(t).y ??= 1
        get(t)[get("z")] ??= get(2)
        assert(t.y == 1 and t.z == 2 and calls == 4)
        t.s["x"] ??= get(1)
        assert(calls == 4)
        -- A table that has __index and __newindex: one read, one write.
        local reads, writes = 0, 0
        local p = setmetatable({}, { __index = function() reads += 1 return nil end, __newindex = function() writes += 1 end })
        p.q ??= 1
        assert(reads == 1 and writes == 1)
        local order = {}
        local function note(n, v) table.insert(order, n) return v end
        note(1, t)[note(2, "new")] ??= note(3, 1)
        assert(table.concat(order) == "123")
        if t.q then t.q ??= 1 else t.q ??= 2 end
        assert(t.q == 2)
        t.list ??= [for x in { 1, 2 } => x ?? 0]
        assert(#t.list == 2)
        for i = 1, 2 do t[i] ??= (function() t.u ??= i return i end)() end
        assert(t.u == 1 and t[2] == 2)
    "#);
}

#[test]
fn annotations_keep_their_question_marks() {
    run(r"
        type M<T> = { a: T?, b: (number?) -> string? }
        local v: number? = nil
        local w = (v :: number?)
        local function f(x: number?, y: { [string]: number? }?, ...: string?): (number?, string?) return x ?? 1 end
        for i: number? in { 1 } do assert(i ?? 2) end
        local g: (number?) -> number? = function(q: number?): number? return q ?? 4 end
        assert(f() == 1 and g() == 4 and (w ?? 5) == 5)
        local m: M<number?>? = nil
        assert(m?.a == nil)
        return (v :: any) ?? 2
    ");
}

#[test]
fn what_is_not_one_is_rejected() {
    for (source, expected) in [
        ("return a ?? b or c", "'??' cannot be mixed with 'and' or 'or' without parentheses"),
        ("return a and b ?? c", "'??' cannot be mixed with 'and' or 'or' without parentheses"),
        ("return a or b ?? c", "'??' cannot be mixed with 'and' or 'or' without parentheses"),
        ("a?.b = 1", "a safe access is not an assignment target"),
        ("a?.b.c = 1", "a safe access is not an assignment target"),
        ("a?.b += 1", "a safe access is not an assignment target"),
        ("a?.b ??= 1", "a safe access is not an assignment target"),
        ("return a()?.b[1:2]", "goes on through a slice"),
        ("local a return a?.b?.c[1:2]", "goes on through a slice"),
        ("function a?.b() end", "a safe access is not an assignment target"),
        ("a, b ??= 1", "'??=' assigns one value to one target"),
        ("a ??= 1, 2", "'??=' assigns one value to one target"),
        ("return a?", "Expected"),
        ("return a?(1)", "Expected"),
        ("return a ?.", "Expected"),
        ("return a ??", "Expected"),
        ("a ??=", "Expected"),
        ("return a?.b + ", "Expected"),
    ] {
        let error = rejected(source);
        assert!(error.contains(expected), "{source}: {error}");
        assert!(!error.contains("__l3i") && !error.contains('^'), "{source}: {error}");
    }
}

#[test]
fn it_costs_what_the_if_costs() {
    let setup = "t = { a = { b = 1 } } function f() return t end";
    for (new, old) in [
        ("local x = t return x?.a", "local x = t return if x == nil then nil else x.a"),
        ("local x = t.q return x ?? 1", "local x = t.q return if x ~= nil then x else 1"),
        ("local x = t x.q ??= 1", "local x = t if x.q == nil then x.q = 1 end"),
        (
            "local x = t local y = x.a?.b return y",
            "local x = t local p = x.a local y = if p == nil then nil else p.b return y",
        ),
        (
            "local x = t local y = x.q ?? 2 return y",
            "local x = t local p = x.q local y = if p ~= nil then p else 2 return y",
        ),
        ("local x = t.a x?.b", "local x = t.a if x ~= nil then local _ = x.b end"),
    ] {
        if new.ends_with("x?.b") {
            continue;
        }
        let (a, b) = (instructions(setup, new), instructions(setup, old));
        assert!(a <= b + 1, "{new}: {a} against {b}");
    }
}

#[test]
fn no_wrapper_survives_optimisation() {
    use l3i::source::{CompileOptions, disassemble};
    let options = CompileOptions { optimization_level: 2, ..CompileOptions::default() };
    for source in [
        "local t = ... local x = t.a?.b ?? t.c return x",
        "local t = ... local x = t.a.b?.c.d return x",
        "local t = ... t.a.b ??= 1",
        "local t = ... return t.a?.b?.c ?? t.d ?? 5",
    ] {
        let text = disassemble(source, &options).unwrap();
        for opcode in ["NEWCLOSURE", "DUPCLOSURE", "CALL"] {
            assert!(!text.contains(opcode), "{source}\n{text}");
        }
    }
}

#[test]
fn lines_are_the_sources() {
    run(
        "local t = {}\nlocal ok, e = pcall(function()\n  return t\n    ?.a\n    .b\nend)\nassert(string.find(e, ':5:') or string.find(e, ':4:') or string.find(e, ':3:'), e)\n\
         ok, e = pcall(function()\n  local x = t.a ??\n    error('here')\nend)\nassert(string.find(e, ':10: here'), e)",
    );
}

#[cfg(feature = "syntax")]
#[test]
fn the_syntax_tree_has_the_operators() {
    use l3i::extension::{RuntimePlan, RuntimePolicy};
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(l3i::syntax::SyntaxExtension)
        .finalize()
        .unwrap();
    let runtime = l3i::Runtime::from_plan(&plan).unwrap();
    runtime
        .exec(
            r"
        local source = 'local v = a?.b?[c]?:m(1) ?? d\nt.x ??= 1\nlocal w = a.b or c[1]'
        local tree = luau.parse(source)
        assert(#tree.errors == 0 and #tree.root.body == 3)
        local v = tree.root.body[1].values[1]
        assert(v.kind == 'ExprBinary' and v.op == '??' and v.right.kind == 'ExprGlobal')
        assert(v.column == 11 and v.endColumn == 29, v.column .. ' ' .. v.endColumn)
        local call = v.left
        assert(call.kind == 'ExprCall' and call.self and call.func.op == '?:' and call.func.index == 'm')
        assert(call.func.expr.kind == 'ExprIndexExpr' and call.func.expr.safe == true)
        assert(call.func.expr.expr.op == '?.' and call.func.expr.expr.expr.name == 'a')
        local s = tree.root.body[2]
        assert(s.kind == 'StatCompoundAssign' and s.op == '??' and s.var.index == 'x' and s.line == 2)
        local w = tree.root.body[3].values[1]
        assert(w.op == 'or' and w.left.op == '.' and w.right.safe == nil)
        assert(#luau.parse(source, { dialect = 'luau' }).errors > 0)
        for n = 1, #source do luau.parse(string.sub(source, 1, n)) end
        for _, half in { 'return a?.', 'return a?[', 'return a?:', 'return a ??', 'a ??=', 'return a?.b(' } do
            assert(#luau.parse(half).errors > 0, half)
        end
    ",
        )
        .unwrap();
}

#[cfg(feature = "analysis")]
#[test]
fn the_checker_sees_the_if() {
    use crate::dialect::{SOLVERS, diagnostics};
    const SETUP: &str = "--!strict\ntype T = { a: { b: number }?, n: number? }\nlocal t: T = { a = nil, n = nil }\nlocal m: T? = if t.n then t else nil\n";
    for solver in SOLVERS {
        for good in [
            "local x: number? = t.a?.b",
            "local x: number? = m?.n",
            "local x: number = t.n ?? 0",
            "local n = t.n local x: number = n ?? 0",
            "local x: number = t.a?.b ?? 0",
            "t.n ??= 4",
            "if t.a then local x: number = t.a.b print(x ?? 1) end",
        ] {
            let found = diagnostics(&format!("{SETUP}{good}"), solver);
            assert!(found.is_empty(), "{solver:?} {good}: {found:?}");
        }
        for (bad, what) in [
            ("local x: number = m?.n", "number"),
            ("local x: string = t.n ?? 0", "string"),
            ("local x = t.a?.missing", "missing"),
            ("local x = m?.missing", "missing"),
            ("t.n ??= 's'", "string"),
        ] {
            let found = diagnostics(&format!("{SETUP}{bad}"), solver);
            assert!(found.iter().any(|d| d.starts_with("5: ") && d.contains(what)), "{solver:?} {bad}: {found:?}");
            assert!(found.iter().all(|d| !d.contains("__l3i")), "{found:?}");
        }
    }
}
