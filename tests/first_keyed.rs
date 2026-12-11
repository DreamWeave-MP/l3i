//! The `first` and `keyed` reducers.

use crate::dialect::{instructions, rejected, run};

#[test]
fn first_is_the_first_accepted_projection_and_stops_there() {
    run(r#"
        local calls = 0
        local function f(x) calls += 1 return x * 10 end
        assert(first[for x in {1, 2, 3} => f(x)] == 10 and calls == 1)
        calls = 0
        assert(first[for x in {1, 2, 3, 4} if x > 2 => f(x)] == 30 and calls == 1)
        calls = 0
        assert(first[for x in {1, 2} for y in {5, 6} if x + y == 7 => f(y)] == 60 and calls == 1)
        assert(first[for i in range(3, 9) => i] == 3)
        assert(first[for i, v in enumerate({"a", "b"}) if v == "b" => i] == 2)
        assert(first[for x in {7, 8, 9}[2:3] => x] == 8)
        local b = buffer.fromstring("abc")
        assert(first[for x in b[2:3] => x] == 98 and first[for x in b[3:3, "u8"] => x] == 99)
        assert(first[for x in {1} => false] == false)
        local function each(...) return first[for x in {...} if x > 1 => x] end
        assert(each(1, 2, 3) == 2)
        local ok, e = pcall(function() return first[for x in {} => x] end)
        assert(not ok and string.find(e, "JSL first reducer received no elements", 1, true), e)
        ok, e = pcall(function() return first[for x in {1, 2} if x > 5 => x] end)
        assert(not ok and string.find(e, "JSL first reducer received no elements", 1, true), e)
        ok, e = pcall(function() return first[for x in {{}} => x.missing] end)
        assert(not ok and string.find(e, "projection produced nil", 1, true), e)
        assert(not pcall(function() return first[for x in 5 => x] end))
    "#);
}

#[test]
fn keyed_builds_a_table_from_keys_and_values() {
    run(r#"
        local rs = { { id = "a", n = 1 }, { id = "b", n = 2 }, { id = "a", n = 3 } }
        local t = keyed[for r in rs => r.id, r]
        assert(t.a == rs[3] and t.b == rs[2])
        t = keyed[for {id, n} in rs if n < 3 => id, n]
        assert(t.a == 1 and t.b == 2)
        t = keyed[for i in range(1, 3) => -i, true]
        assert(t[-1] and t[-3] and #t == 0)
        t = keyed[for x in {1} for y in {2} => x + y, {x, y}]
        assert(t[3][2] == 2 and next(keyed[for x in {} => x, x]) == nil)
        t = keyed[for x in {"p", "q"} => x, keyed[for y in {1} => y, x]]
        assert(t.q[1] == "q")
        assert(keyed[for x in {1} => x, false][1] == false)
        local order = {}
        local function log(v) table.insert(order, v) return v end
        local _ = keyed[for x in {1, 2} => log(x), log(x * 10)]
        assert(table.concat(order, " ") == "1 10 2 20")
        local ok, e = pcall(function() return keyed[for x in {1} => nil, x] end)
        assert(not ok and string.find(e, "JSL keyed reducer produced a nil key", 1, true), e)
        ok, e = pcall(function() return keyed[for x in {1} => x, rs.missing] end)
        assert(not ok and string.find(e, "projection produced nil", 1, true), e)
        ok, e = pcall(function() return keyed[for x in {1} => nil, nil] end)
        assert(not ok and string.find(e, "JSL keyed reducer produced a nil key", 1, true), e)
        local function none() return nil end
        ok, e = pcall(function() return keyed[for x in {1} => 0 / 0, none()] end)
        assert(not ok and string.find(e, "projection produced nil", 1, true), e)
        ok, e = pcall(function() return keyed[for x in {1} => x / 0 - x / 0, none()] end)
        assert(not ok and string.find(e, "projection produced nil", 1, true), e)
        ok, e = pcall(function() return keyed[for x in {1} => 0 / 0, x] end)
        assert(not ok and string.find(e, "NaN", 1, true), e)
        local function each(...) return keyed[for x in {...} => x, select('#', ...)] end
        assert(each(5, 6)[6] == 2)
    "#);
}

#[test]
fn the_names_stay_ordinary_identifiers() {
    run(r#"
        local first, keyed = { 4 }, function(t) return t end
        assert(first[1] == 4 and keyed { 2 }[1] == 2 and keyed "s" == "s")
        local t = { first = { 5 }, keyed = { 6 } }
        assert(t.first[1] == 5 and t.keyed[1] == 6)
        assert(first[for x in {9} => x] == 9)
        function t.first() return 7 end
        assert(t.first() == 7)
    "#);
}

#[test]
fn unfinished_and_wrong_shapes_are_rejected() {
    for (source, expected) in [
        ("return keyed[for x in xs => x]", "expected ',' and a value after the keyed reducer's key"),
        ("return keyed[for x in xs => x,]", "expected value expression after the keyed reducer's key"),
        ("return keyed[for x in xs =>]", "expected key expression after '=>'"),
        ("return keyed[for x in xs => , x]", "expected key expression after '=>'"),
        ("return keyed[for x in xs => x, y, z]", "expected ']'"),
        ("return first[for x in xs => x, y]", "expected ']'"),
        ("return first[for x in xs]", "expected '=>'"),
        ("return t.first[for x in xs => x]", "invalid postfix comprehension"),
    ] {
        let error = rejected(source);
        assert!(error.contains(expected), "{source}: {error}");
    }
}

#[test]
fn each_costs_what_its_loop_costs() {
    const NIL: &str = "L3i comprehension projection produced nil; filter nil explicitly";
    for items in [1, 32, 4096] {
        let setup = format!("values = table.create({items}) for i = 1, {items} do values[i] = i end");
        let first = instructions(&setup, &format!("return first[for x in values if x >= {items} => x * 2]"));
        let first_loop = instructions(
            &setup,
            &format!(
                "local src = values for i = 1, #src do local x = src[i] if x >= {items} then local value = x * 2 \
             if value == nil then error('{NIL}') end return value end end error('none')"
            ),
        );
        assert!(first.abs_diff(first_loop) <= 2, "first {items}: {first} against {first_loop}");
        let keyed = instructions(&setup, "return keyed[for x in values => x * 2, x]");
        let keyed_loop = instructions(
            &setup,
            &format!(
                "local src = values local out = {{}} for i = 1, #src do local x = src[i] local key = x * 2 local value = x \
             if key == nil then error('key') end out[key] = value if value == nil then error('{NIL}') end end return out"
            ),
        );
        assert!(keyed.abs_diff(keyed_loop) <= 1, "keyed {items}: {keyed} against {keyed_loop}");
    }
}

#[cfg(feature = "analysis")]
#[test]
fn both_are_typed_under_both_solvers() {
    use crate::dialect::{SOLVERS, diagnostics};
    const SETUP: &str = "--!strict\ntype R = { id: string, n: number }\nlocal rs: { R } = {}\n";
    for solver in SOLVERS {
        for good in [
            "local n: number = first[for r in rs => r.n]",
            "local n = first[for r in rs if r.n > 1 => r.id]\nlocal s: string = n",
            "local t = keyed[for r in rs => r.id, r.n]\nlocal n: number? = t.a\nfor k, v in t do local s: string, m: number = k, v end",
            "local function f(): { [string]: R } return keyed[for r in rs => r.id, r] end",
        ] {
            let found = diagnostics(&format!("{SETUP}{good}"), solver);
            assert!(found.is_empty(), "{solver:?} {good}: {found:?}");
        }
        for (bad, line) in [
            ("local n: string = first[for r in rs => r.n]", "4: "),
            ("local n: number = first[for r in rs => r.missing]", "4: "),
            ("local t = keyed[for r in rs => r.missing, r]", "4: "),
            ("local t: { [number]: R } = keyed[for r in rs => r.id, r]", "4: "),
        ] {
            let found = diagnostics(&format!("{SETUP}{bad}"), solver);
            assert!(found.iter().any(|d| d.starts_with(line)), "{solver:?} {bad}: {found:?}");
            assert!(found.iter().all(|d| !d.contains("__l3i")), "{found:?}");
        }
    }
}

#[cfg(feature = "syntax")]
#[test]
fn the_syntax_tree_has_both() {
    use l3i::extension::RuntimePlan;
    let plan = RuntimePlan::builder()
        .policy(l3i::extension::RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(l3i::syntax::SyntaxExtension)
        .finalize()
        .unwrap();
    let runtime = l3i::Runtime::from_plan(&plan).unwrap();
    runtime
        .exec(
            r#"
        local tree = luau.parse("return first[for x in xs => x], keyed[for x in xs => x.id, x]").root.body[1].list
        assert(tree[1].kind == "ExprReduction" and tree[1].op == "first" and tree[1].expr.key == nil)
        local k = tree[2]
        assert(k.kind == "ExprReduction" and k.op == "keyed" and k.expr.complete)
        assert(k.expr.key.kind == "ExprIndexName" and k.expr.projection.kind == "ExprLocal")
        local stock = luau.parse("return keyed[for x in xs => x, x]", { dialect = "luau" })
        assert(#stock.errors > 0)
        local source = "return keyed[for x in xs if p => x.id, x]"
        for n = 1, #source do
            local half = luau.parse(string.sub(source, 1, n))
            if n >= 14 and n < #source then assert(#half.errors > 0, string.sub(source, 1, n)) end
        end
    "#,
        )
        .unwrap();
}
