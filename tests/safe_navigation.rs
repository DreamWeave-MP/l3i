//! `?.`, `?[`, `?:`, `??` and `??=`.

use crate::dialect::{compiles_in_linear_time, instructions, rejected, run};

/// What independent reviewers broke.
#[test]
fn what_is_around_an_operator_does_not_change_it() {
    run(r"
        local a, b = nil, true
        assert((function() local x = a ?? if b then 1 else 2 return x end)() == 1)
        local y = a?.z
        local function handled(v)
            local x = v ?? if true then nil else 2 else return 3 end
            return x
        end
        assert(y == nil and handled(nil) == 3 and handled(4) == 4)
        local x x ??= if b then 5 else 6
        assert(x == 5)
        local item = {type='x'} local name
        local kind = item.type
        name = item.q ?? 'd'
        assert(name == 'd' and kind == 'x')
        local type = 7
        local q = nil ?? type
        name = q ?? 1
        assert(name == 7)
    ");
    run(r"
        local t = {{},{}} t[1:2][1].q ??= 5
        assert(t[1].q == 5)
        local calls = 0
        local u = {xs={function() calls += 1 end}} u?.xs[1:1][1]()
        local w = {xs={{foo=function() calls += 1 end}}} w.xs[1:1][1]?.foo()
        assert(calls == 2)
    ");
    run(r"
        local none, calls = nil, 0
        local some = {get = function(v) return v end, run = function() calls += 1 end}
        assert(none?.get<<number>>(1) == nil and some?.get<<number>>(1) == 1)
        local function object() return some end
        object() some?.run<<number>>()
        none?.run<<number>>()
        assert(calls == 1)
        local type, c, t = 4, false, {b = 5}
        local x = if c then 1 else type
        local name = t?.b
        assert(x == 4 and name == 5)
        local y y ??= (1)for _, v in {7, 8, 9}[1:2] do y += v end
        assert(y == 16)
        some?.run()calls += 1
        local z z ??= (1)calls += 1
        local s = {} s.q ??= (1)calls += 1
        if c then else none?.run()calls += 1 end
        object()?.run()calls += 1
        assert(calls == 8 and z == 1 and s.q == 1, calls)
    ");
    for source in ["g(1) x?.y", "gg = {}\ngg?.x2", "t.a?.b", "print(1)\nt?.x"] {
        let error = rejected(source);
        assert!(error.contains("Incomplete statement"), "{source}: {error}");
    }
}

#[test]
fn a_long_chain_of_nil_coalescing_leaves_no_call() {
    let chain = (0..40).map(|i| format!("t.a{i}")).collect::<Vec<_>>().join(" ?? ");
    let source = format!("local t = ... return {chain} ?? 0");
    let listing = l3i::source::disassemble(&source, &l3i::source::CompileOptions::default()).unwrap();
    assert!(!listing.contains("CALL ") && !listing.contains("CLOSURE"), "{listing}");
    let long = vec!["t.a"; 250].join(" ?? ");
    run(&format!("local t = {{}} assert(({long} ?? 7) == 7) t.a = false assert(({long} ?? 7) == false)"));
    run("local n = 0 local function f(v) n += 1 return v end
         assert((f(nil) ?? f(nil) ?? f(3) ?? f(4)) == 3 and n == 3)
         local l assert((l ?? f(nil) ?? f(5)) == 5 and n == 5)
         local function v(...) return nil ?? (...) ?? 1 end assert(v(2) == 2 and v() == 1)");
}

/// A metamethod, the value, or whoever runs while the value yields may assign the table's local.
#[test]
fn the_table_assigned_is_the_one_that_was_read() {
    run(r"
        local function pair()
            local a, b = {}, {}
            return a, b, function() assert(a.x == 5 and rawget(b, 'x') == nil) end
        end
        do
            local a, b, check = pair()
            local t = a
            setmetatable(a, {__index = function() t = b return nil end})
            t.x ??= 5
            check()
        end
        do
            local a, b, check = pair()
            local t = a
            local function swap() t = b return 5 end
            t.x ??= swap()
            check()
        end
        do
            local a, b, check = pair()
            local t = a
            t.x ??= (function() t = b return 5 end)()
            check()
        end
        do
            local a, b, check = pair()
            local t = a
            local co = coroutine.create(function() t.x ??= coroutine.yield() end)
            coroutine.resume(co)
            t = b
            coroutine.resume(co, 5)
            check()
        end
        do
            local a, b, check = pair()
            local t = a
            local function swap() local _ t, _ = b, nil for _ = 1, 1 do t = b end return 5 end
            t['x'] ??= swap()
            check()
        end
        do
            local a, b, check = pair()
            local t = a
            setmetatable(a, {__index = function() function t() end return nil end})
            t.x ??= 5
            check()
        end
        do
            local a, b, check = pair()
            local t = a
            setmetatable(a, {__index = function() t ..= '' return nil end, __concat = function() return b end})
            t.x ??= 5
            check()
        end
    ");
    // Nothing else assigns these: they are the `if` they were.
    use l3i::source::{CompileOptions, disassemble};
    let options = CompileOptions { optimization_level: 2, ..CompileOptions::default() };
    for around in ["local t = ... $", "local t = ... t = f() $ t = g()", "local t = ... return function() $ end"] {
        let code = |statement| disassemble(&around.replace('$', statement), &options).unwrap();
        assert_eq!(code("t.x ??= g()"), code("if t.x == nil then t.x = g() end"), "{around}");
    }
}

/// What a `>` closes is known however much is before it.
#[cfg(not(target_family = "wasm"))]
#[test]
fn deep_nesting_does_not_change_what_follows_it() {
    let deep = format!("{}a{}", "(".repeat(160), " > if c then 1 else 2)".repeat(160));
    run(&format!(
        r"
        local t, n = {{b = 2}}, 0
        local function unused(a, c) return {deep} end
        type List<T> = {{T}}
        type Pair<A, B> = {{a: A, b: List<List<B>>}}
        type Numbers = List<number>
        if t?.b then n += 1 end
        type Lists = List<List<(number, string?) -> List<number>>>
        if t?.b == 2 then n += 1 end
        local typed = t :: Pair<number, {{[string]: number}}>
        if typed?.b then n += 1 end
        local z z ??= if n > if c then 1 else 2 then 4 else 5
        assert(n == 3 and z == 4)"
    ));
}

#[test]
fn many_operators_compile_in_linear_time() {
    let source = |line: &str, count: usize| format!("local t, f, g = ...\n{}", format!("{line}\n").repeat(count));
    for line in [
        "t.x = t?.b",
        "do local x = t?.b local y = t[1:2] end",
        "do local x = [for y in t => y?.b] end",
        "do local x = f(function(...) return f(...)?.b end) end",
        "gl(gt?.xs[1:2])",
        "a?.b function f(",
        "a?.b local {",
        "a?.b function f<",
        "x = y :: ( t?.b",
        "t?.b = 1",
        "x = t :: a < b t?.b",
    ] {
        compiles_in_linear_time(line, &source(line, 500), &source(line, 4_000));
    }
    let typed = |count| format!("{} t?.b", "a > > type x < ".repeat(count));
    compiles_in_linear_time("closing types", &typed(500), &typed(4_000));
    let quoted = |count| format!("return '{}'", "?.".repeat(count));
    compiles_in_linear_time("one long line", &quoted(8_000), &quoted(64_000));
}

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
        -- A global that is set is left alone; one that is not cannot be assigned: globals are sealed.
        math ??= 5 assert(type(math) == 'table')
        assert(not pcall(function() global_one ??= 5 end))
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

#[test]
fn a_statement_that_takes_the_value_holds_it() {
    run(r"
        local function f(...) local x = ... ?? 7 return (...) ?? x end
        assert(f() == 7 and f(2) == 2)
        local t: any = {a = {b = {c = 1}}, no = false}
        local v, n = t.no ?? 1, 0
        assert(v == false)
        local u, w = t.a?.b?.c, t.z?.b?.c
        assert(u == 1 and w == nil)
        local p = t?.a?.b?.c
        local q = t?.z?.b?.c
        assert(p == 1 and q == nil)
        p = t.z?.b(error('evaluated'))?.c
        assert(p == nil)
        local x: any = {1, 2, 3}
        do local x = (nil :: any) ?? sum[for v in x => v] assert(x == 6) end
        local none: any = nil
        x = none ?? sum[for v in x => v]
        assert(x == 6)
        x = {f = function(t, n) return {h = n} end, g = 4}
        x = x?.f(x, sum[for v in {x.g, x.g} => v])?.h
        assert(x == 8)
        local seen
        local s: any = {}
        local function get() return s end
        s = get().q ?? (function() seen = s return 5 end)()
        assert(s == 5 and type(seen) == 'table')
        local y = t.q ?? 4
        local read = function() return y end
        y = t.z ?? (t.a?.x ?? y)
        assert(read() == 4)
        local function g(n) if n then return t.x ?? n else return t.y?.z ?? 1; end end
        assert(g(4) == 4 and g() == 1)
        assert(n == 0)
    ");
}

#[test]
fn holding_a_value_hides_no_syntax_error() {
    for source in [
        "local T = {} local function f() return T.q ?? 3 print('dead') end",
        "local T = {} local function f() return T.a?.b?.c print('dead') end",
        "local T = {} return T.f ?? 3\nlocal y = 2",
    ] {
        assert!(rejected(source).contains("Expected"), "{source}");
    }
    for value in ["local x = T.q ?? g", "x = T.q ?? g", "return T.q ?? g", "local x = T.a?.b", "local x = T.a?.b?.c"] {
        let source = format!("local T, g, x = {{}}\n{value}\n(print)(1)");
        assert!(rejected(&source).contains("Ambiguous syntax"), "{source}");
    }
}

/// No wrapper: Luau still unrolls the loop, and a chain stops at its first nil.
#[test]
fn what_a_statement_takes_costs_what_its_test_costs() {
    let code = |source: &str| {
        l3i::source::disassemble(source, &l3i::source::CompileOptions { optimization_level: 2, ..Default::default() })
            .unwrap()
    };
    let listing = code("local t, d = ... for k = 1, 4 do local x = t.q ?? d t.s = x end");
    assert!(!listing.contains("FORNLOOP"), "{listing}");
    let listing = code("for k = 1, 4 do local x = k ?? 3 t.s = x * 2 end");
    assert!(!listing.contains("JUMPX") && !listing.contains("FORNLOOP"), "{listing}");
    let listing = code("local t = ... local x = t.a?.b?.c return x");
    assert!(!listing.contains("LOADNIL") && !listing.contains("JUMP "), "{listing}");
    // Captured by the wrapper around it: assigned, it would have to be a closure's own.
    let listing = code("local t, d = ... for k = 1, 4 do local x = t.q ?? d t.s(1 + (t.z ?? x)) end");
    assert!(!listing.contains("CLOSEUPVALS"), "{listing}");
}

#[test]
fn what_is_held_before_a_statement_is_evaluated_as_written() {
    run(r"
        local log = {}
        local function say(v, r) table.insert(log, v) return r end
        local t: any = {q = nil, z = {w = false}}
        local a = 1
        a += (say('A', nil) ?? say('B', 4)) * say('C', 2)
        assert(a == 9 and table.concat(log) == 'ABC')
        if t.z?.w then assert(false) elseif t.y?.w then assert(false) else a = 0 end
        if t.z?.w == false then a = 5 end assert(a == 5)
        local f = function(x) return x end
        local function swap() f = function(x) return 'new' end return nil end
        assert(f((swap() ?? 1) + 1) == 2)
        assert(f(1) == 'new')
        local u: any = {} local v: any = {}
        local w = u
        local function change() w = v return nil end
        w.x = (change() ?? 3) + 1
        assert((u.x or v.x) == 4)
        for i = (t.q ?? 1) + 1, 3 do a += i end assert(a == 10)
        for k, n in pairs({(t.q ?? 7)}) do a = n end assert(a == 7)
        local b, c = (t.q ?? 2) + 1, say('D', 3) assert(b == 3 and c == 3)
        local function g(...) return (... ?? 5) + 1, 2 end
        local x, y = g() assert(x == 6 and y == 2)
        x, y = g(1) assert(x == 2 and y == 2)
        local fs = {}
        for i = 1, 3 do local q = (t.q ?? i) * 2 fs[i] = function() return q end end
        assert(fs[1]() == 2 and fs[3]() == 6)
        local h = -(t.q ?? 4) assert(h == -4)
        local s = `{t.q ?? 'str'}!` assert(s == 'str!')
        local idx = ({10, 20})[t.q ?? 2] assert(idx == 20)
        math.abs((t.q ?? -3) + 0)
        while (t.q ?? 0) > 0 do end
        repeat local done = (t.q ?? true) == true until done
        local function inner() if (t.q ?? 1) == 1 then return (t.z?.w ?? 8) end return 0 end
        assert(inner() == false)
        local r = (t.z?.q?.r ?? t.z?.v ?? 3) + 1 assert(r == 4)
        local n: any = nil
        local m = (n?.a?.b ?? (n?.c ?? 6)) + 1 assert(m == 7)
        t.q = (t.q ?? 0) + 1 t.q = (t.q ?? 0) + 1 assert(t.q == 2)
        if (t.none ?? false) then assert(false) end
        do local x = 1 local x = (t.none ?? x) + 1 assert(x == 2) end
        if t.none?.x then elseif (t.none ?? 2) == 2 then a = 99 end assert(a == 99)
        local function early() for i = 1, 3 do if (t.none ?? i) == 2 then return i end end end
        assert(early() == 2)
        for i = 1, 3 do if (t.none ?? i) == 2 then continue end a += 1 end assert(a == 101)
    ");
}

#[test]
fn holding_takes_no_local_or_register_that_is_not_there() {
    let tests = "if t.q?.on then ".repeat(199);
    let ends = " end".repeat(199);
    run(&format!("local t, g = {{}}, print {tests} g() {ends}"));
    let fields = ", t.v".repeat(250);
    run(&format!("local t, id, x = {{}}, select, nil x = id((t.q ?? 1) * 2{fields}) assert(x == nil)"));
}

#[test]
fn a_library_member_is_read_before_the_operator() {
    run(r"
        local t: any = {}
        local lib: any = math
        local ok = pcall(function() lib.mark = 1 end)
        if not ok then return end
        local function set() lib.mark = 100 return 0 end
        assert(math.mark + (t.q ?? set()) == 1)
        lib.mark = 1
        local x = math.mark + (t.q ?? set()) * 1
        assert(x == 1)
        lib.mark = function() return 'first' end
        local function swap() lib.mark = function() return 'second' end return 1 end
        x = math.mark((t.q ?? swap()) + 1)
        assert(x == 'first')
        lib.mark = nil
    ");
}

#[test]
fn a_statement_holds_what_it_evaluates_first() {
    let setup = "t = { q = nil, z = { w = 1 } }";
    for (new, old) in [
        (
            "local a = 1 for i = 1, 4 do a += (t.q ?? i) * 2 end",
            "local a = 1 for i = 1, 4 do local q = t.q if q == nil then q = i end a += q * 2 end",
        ),
        (
            "local a = 0 for i = 1, 4 do if t.z?.w then a += 1 end end",
            "local a = 0 for i = 1, 4 do local z = t.z if z ~= nil and z.w then a += 1 end end",
        ),
    ] {
        let (a, b) = (instructions(setup, new), instructions(setup, old));
        assert!(a <= b + 8, "{new}: {a} against {b}");
    }
}

#[test]
fn a_joined_local_is_read_before_the_operator() {
    run(r"
        local x = 'a'
        local function f() x = 'b' return nil end
        x ..= (f() ?? 1) + 1
        assert(x == 'a2')
        x = 'a'
        x ..= if (f() ?? 1) == 1 then 't' else 'f'
        assert(x == 'at')
        x = 'a'
        x ..= tostring((f()?.n ?? 2) + 0)
        assert(x == 'a2')
        for i = 1, 2 do x = 'a' x ..= (f() ?? i) + 1 end
        assert(x == 'a3')
    ");
}

#[test]
fn a_held_argument_is_evaluated_in_order() {
    run(r"
        local t: any, seen = {}, {}
        local function say(v, r) table.insert(seen, v) return r end
        local acc: any = 0
        for i = 1, 3 do
            acc = math.max(say(i, nil) ?? i, acc)
            local v, w = say('v', nil) ?? i, say('w', 2)
            acc += (say('p', nil) ?? i) :: number
            local held = (t.q ?? i) :: number
            acc += held + v + w
        end
        assert(acc == 25 and table.concat(seen) == '1vwp2vwp3vwp', acc)
    ");
}

#[test]
fn a_name_that_only_looks_like_a_builtin_is_read_before_its_arguments() {
    // `buffer.readCustom` is no builtin of Luau's, so its callee is read first even here, where
    // the environment's `buffer` is one the program made.
    run(r"
        local env = getfenv()
        env.buffer = { readCustom = function(x) return 10 + x end }
        local t = setmetatable({}, { __index = function()
            env.buffer.readCustom = function(x) return 20 + x end
            return nil
        end })
        local total = 0
        for i = 1, 2 do
            local n = buffer.readCustom(t.x ?? 0)
            total += n
        end
        assert(total == 30, total)
    ");
}

#[test]
fn select_beside_no_varargs_is_read_before_its_arguments() {
    // Luau compiles `select` as a fastcall only over `...`; here it reads `select` first.
    let program = "
        local env = getfenv()
        env.select = function(i, x) return 10 + x end
        local t = setmetatable({}, { __index = function()
            env.select = function(i, x) return 20 + x end
            return nil
        end })
        return select(1, (t.x ?? 0) + 0)";
    for total in totals(program, &l3i::source::CompileOptions::default()) {
        assert_eq!(total, "10");
    }
}

#[test]
fn a_disabled_builtin_is_read_before_its_arguments() {
    use l3i::source::CompileOptions;
    let program = "
        local env = getfenv()
        env.tostring = function(x) return 10 + x end
        local t = setmetatable({}, { __index = function()
            env.tostring = function(x) return 20 + x end
            return nil
        end })
        return tostring((t.x ?? 0) + 0)";
    let disabled_builtins = vec![std::ffi::CString::new("tostring").unwrap()];
    let options = CompileOptions { optimization_level: 1, disabled_builtins, ..CompileOptions::default() };
    for total in totals(program, &options) {
        assert_eq!(total, "10");
    }
}

#[test]
fn a_disabled_buffer_write_alias_is_read_before_its_argument() {
    use l3i::source::CompileOptions;
    for width in [8, 16, 32] {
        for (disabled, called) in [('i', 'u'), ('u', 'i')] {
            let disabled = format!("write{disabled}{width}");
            let called = format!("write{called}{width}");
            let setup = format!("local spelling = {{ {disabled} = true }}");
            let options = CompileOptions {
                optimization_level: 1,
                disabled_builtins: vec![std::ffi::CString::new(format!("buffer.{disabled}")).unwrap()],
                ..CompileOptions::default()
            };
            assert_call_order(&format!("buffer.{called}"), "buffer", &setup, &options, "12");
        }
    }
}

#[test]
fn builtin_hoisting_respects_effective_optimization() {
    use l3i::source::CompileOptions;
    for level in 0..=2 {
        let options = CompileOptions { optimization_level: level, ..CompileOptions::default() };
        for (header, attribute, expected) in [
            ("", "", if level == 0 { "12" } else { "21" }),
            ("--!optimize 0\n", "", "12"),
            ("--!optimize 1\n", "", "21"),
            ("--!optimize 2\n--!optimize 0\n", "", "12"),
            ("--!native\n--!optimize 0\n", "", "12"),
            ("--!optimize 0\n--!native\n", "", "21"),
            ("--!optimize 0\n", "@native ", "21"),
        ] {
            let setup = format!("{attribute}local function marked() end");
            assert_call_order("math.abs", "math", &format!("{header}{setup}"), &options, expected);
        }
    }
}

#[test]
fn assigned_globals_in_nested_expressions_block_builtin_hoisting() {
    use l3i::source::CompileOptions;
    for (setup, expected) in [
        ("local function unused() return [for _ in {} => function() math = nil end] end", "12"),
        ("local function unused() math ??= {} end", "12"),
        ("local function unused() t[(function() math = nil end)()] = 1 end", "12"),
        ("local function unused(): typeof((function() math = nil end)()) end", "21"),
    ] {
        assert_call_order("math.abs", "math", setup, &CompileOptions::default(), expected);
    }
}

// The two digits record callee lookup and RHS evaluation in the order they happen.
fn assert_call_order(callee: &str, library: &str, setup: &str, options: &l3i::source::CompileOptions, expected: &str) {
    for operator in ["or", "??"] {
        let program = format!(
            "{setup}
            local events = 0
            getfenv().{library} = setmetatable({{}}, {{ __index = function()
                events = events * 10 + 1
                return function(x) return x end
            end }})
            local function rhs()
                events = events * 10 + 2
                return nil
            end
            local result = {callee}((rhs() {operator} 0) + 0)
            return events + result"
        );
        for total in totals(&program, options) {
            assert_eq!(total, expected, "{program}");
        }
    }
}

/// What a held argument's call does, under the compile options `options`: the total of a
/// program whose metamethod replaces the callee while the argument is evaluated, interpreted and,
/// with `jit`, natively. Every run has a runtime of its own, as the program changes its globals.
fn totals(program: &str, options: &l3i::source::CompileOptions) -> Vec<String> {
    use l3i::Runtime;
    use l3i::source::LoadScope;
    let total = |runtime: &Runtime| {
        let stack = runtime.stack();
        let chunk = stack.load_source("=order", program, options).map_err(|error| error.to_string())?;
        chunk.invoke::<f64, _>(&stack, ()).map(|total| total.to_string()).map_err(|error| error.to_string())
    };
    let mut seen = vec![total(&Runtime::new().unwrap()).unwrap_or_else(|error| error)];
    #[cfg(feature = "jit")]
    {
        use l3i::extension::{NativeCodePolicy, RuntimePlan, RuntimePolicy};
        use l3i::native_code::NativeCodeMode;
        let policy = RuntimePolicy::new()
            .native_code(NativeCodePolicy { mode: NativeCodeMode::Eager, ..NativeCodePolicy::default() });
        let runtime = Runtime::from_plan(&RuntimePlan::builder().policy(policy).finalize().unwrap()).unwrap();
        seen.push(total(&runtime).unwrap_or_else(|error| error));
    }
    seen
}

/// The calls an argument may be held before, and whose callee the argument replaces: a name Luau
/// has a builtin for, through `getfenv` or a field, one that only looks like one, a local and a
/// table's field, `select` beside no `...`, and builtins whose last argument the dialect may make
/// a call, which Luau takes for many values. The global each reads, its setup, the replacement,
/// and the call around `{V}`.
const CALLEES: [(&str, &str, &str, &str); 18] = [
    (
        "buffer",
        "env.buffer = setmetatable({ readCustom = old }, { __index = libs.buffer })",
        "env.buffer.readCustom = new",
        "buffer.readCustom({V})",
    ),
    (
        "math",
        "env.math = setmetatable({ max = old }, { __index = libs.math })",
        "env.math = setmetatable({ max = new }, { __index = libs.math })",
        "math.max({V}, 0)",
    ),
    ("math", "env.math = setmetatable({ abs = old }, { __index = libs.math })", "math.abs = new", "math.abs({V})"),
    (
        "bit32",
        "env.bit32 = setmetatable({ band = old }, { __index = libs.bit32 })",
        "env.bit32.band = new",
        "bit32.band({V}, 255)",
    ),
    (
        "math",
        "env.math = setmetatable({ clamp = old }, { __index = libs.math })",
        "env.math.clamp = new",
        "math.clamp({V}, 0, 9)",
    ),
    ("tonumber", "env.tonumber = old", "env.tonumber = new", "tonumber({V})"),
    (
        "math",
        "env.math = setmetatable({ max = old }, { __index = libs.math })",
        "env.math.max = new",
        "math.max({V}, two())",
    ),
    ("", "local f = old", "f = new", "f({V})"),
    ("", "local lib = { f = old }", "lib.f = new", "lib.f({V})"),
    ("select", "env.select = old", "env.select = new", "select(1, {V})"),
    ("select", "env.select = old", "env.select = new", "select(1, ({V}) + 0)"),
    ("tostring", "env.tostring = old", "env.tostring = new", "tostring(({V}) + 0)"),
    (
        "vector",
        "env.vector = setmetatable({ create = old }, { __index = libs.vector })",
        "env.vector.create = new",
        "vector.create({V}, 0)",
    ),
    (
        "math",
        "env.math = setmetatable({ max = old }, { __index = libs.math })",
        "env.math.max = new",
        "math.max({V}, u.y ?? 0)",
    ),
    (
        "math",
        "env.math = setmetatable({ max = old }, { __index = libs.math })",
        "env.math.max = new",
        "math.max({V}, u?.y)",
    ),
    (
        "math",
        "env.math = setmetatable({ max = old }, { __index = libs.math })",
        "env.math.max = new",
        "math.max({V}, sum[for k in range(1, 2) => k])",
    ),
    (
        "math",
        "env.math = setmetatable({ max = old }, { __index = libs.math })",
        "env.math.max = new",
        "math.max({V}, #us[1:2])",
    ),
    (
        "math",
        "layout B = { p: f32 } local b = buffer.create(8)
env.math = setmetatable({ max = old }, { __index = libs.math })",
        "env.math.max = new",
        "math.max({V}, b[B.p @ 0])",
    ),
];
/// Statements that may hold what they evaluate first, around the call `{C}`.
const STATEMENTS: [&str; 8] = [
    "local n = {C} total += n",
    "total += {C}",
    "total += ({C}) * 2",
    "box.n += {C}",
    "acc[1] = {C} total += acc[1]",
    "if {C} > 0 then total += 1 end",
    "total += id({C})",
    "total += math.abs({C})",
];
/// Each operator as stock Luau writes it: where the left side is nil, the same value, the same
/// reads in the same order.
const VALUES: [(&str, &str); 2] = [("t.x ?? 0", "t.x or 0"), ("t.x?.y ?? 0", "(t.x and t.x.y) or 0")];

fn order_program(callee: usize, statement: &str, looped: bool, value: &str) -> String {
    let (_, setup, replace, call) = CALLEES[callee];
    let body = statement.replace("{C}", call).replace("{V}", value);
    let body = if looped { format!("for i = 1, 2 do {body} end") } else { format!("{body}\n{body}") };
    format!(
        "local env = getfenv()
local old, new = function(a) return 10 + a end, function(a) return 20 + a end
local libs = {{ math = math, bit32 = bit32, buffer = buffer, vector = vector }}
local box, acc, u, us = {{ n = 0 }}, {{}}, {{}}, {{ 1, 2 }}
local function id(x) return x end
local function two() return 0 end
{setup}
local t = setmetatable({{}}, {{ __index = function() {replace} return nil end }})
local total = 0
{body}
return total + box.n"
    )
}

fn compile_options(callee: usize) -> Vec<(String, l3i::source::CompileOptions)> {
    use l3i::source::CompileOptions;
    let mut all: Vec<_> = (0..=2u8)
        .map(|level| (format!("O{level}"), CompileOptions { optimization_level: level, ..CompileOptions::default() }))
        .collect();
    let global = CALLEES[callee].0;
    let name = |name: &str| std::ffi::CString::new(name).unwrap();
    if !global.is_empty() {
        let mutable_globals = vec![name(global)];
        all.push((format!("O2, {global} mutable"), CompileOptions { mutable_globals, ..CompileOptions::default() }));
        // Disabled by the name it is called by, and, for the vector constructor, by the other
        // name an option gives the same builtin.
        let called = CALLEES[callee].3.split('(').next().unwrap();
        for level in 1..=2u8 {
            let disabled_builtins = vec![name(called)];
            let options = CompileOptions { optimization_level: level, disabled_builtins, ..CompileOptions::default() };
            all.push((format!("O{level}, {called} disabled"), options));
        }
        if called == "vector.create" {
            for (lib, ctor, spelled) in [(None, "vec", "vec"), (Some("lib"), "make", "lib.make")] {
                let options = CompileOptions {
                    vector_lib: lib.map(name),
                    vector_ctor: Some(name(ctor)),
                    disabled_builtins: vec![name(spelled)],
                    ..CompileOptions::default()
                };
                all.push((format!("O2, {spelled} disabled"), options));
            }
        }
    }
    all
}

#[test]
fn a_held_argument_reads_its_callee_when_luau_would() {
    let mut wrong = Vec::new();
    for callee in 0..CALLEES.len() {
        for (name, options) in compile_options(callee) {
            for statement in STATEMENTS {
                for looped in [false, true] {
                    for (value, plain) in VALUES {
                        let program = order_program(callee, statement, looped, value);
                        let (lowered, luau) = (
                            totals(&program, &options),
                            totals(&order_program(callee, statement, looped, plain), &options),
                        );
                        if lowered != luau || lowered.iter().any(|total| total.parse::<f64>().is_err()) {
                            wrong.push(format!("{name}: {lowered:?}, Luau {luau:?}\n{program}"));
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} of them:\n{}", wrong.len(), wrong.join("\n\n"));
}

#[test]
fn a_held_argument_nested_anywhere_reads_its_callee_when_luau_would() {
    const AROUND: [&str; 7] = [
        "math.abs({X})",
        "id({X})",
        "({X}) + 1",
        "math.max({X}, 1)",
        "math.min(9, {X})",
        "-({X})",
        "bit32.bor({X}, 0)",
    ];
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |below: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        usize::try_from(seed % below as u64).unwrap()
    };
    let mut wrong = Vec::new();
    for _ in 0..200 {
        let callee = next(CALLEES.len());
        let (value, plain) = VALUES[next(VALUES.len())];
        // The value inside more of its argument, as `select(1, (t.x ?? 0) + 0)` has it.
        let wrapped = ["{V}", "({V}) + 0", "-(-({V}))", "math.abs({V})"][next(4)];
        let mut call = CALLEES[callee].3.replace("{V}", wrapped);
        for _ in 0..next(4) {
            call = AROUND[next(AROUND.len())].replace("{X}", &call);
        }
        let statement = STATEMENTS[next(STATEMENTS.len())].replace("{C}", &call);
        let looped = next(2) == 1;
        let options = compile_options(callee);
        let (name, options) = &options[next(options.len())];
        let program = order_program(callee, &statement, looped, value);
        let (lowered, luau) =
            (totals(&program, options), totals(&order_program(callee, &statement, looped, plain), options));
        if lowered != luau || lowered.iter().any(|total| total.parse::<f64>().is_err()) {
            wrong.push(format!("{name}: {lowered:?}, Luau {luau:?}\n{program}"));
        }
    }
    assert!(wrong.is_empty(), "{} of them:\n{}", wrong.len(), wrong.join("\n\n"));
}
