//! `match subject when patterns [if guard] then block ... [else block] end`.

use crate::dialect::{compiles_in_linear_time, instructions, rejected, run};

/// What independent reviewers broke.
#[test]
fn what_is_around_a_match_does_not_change_it() {
    // Stock calls stay calls, whatever else the file has.
    run(r"
        local q = nil ?? 1
        local log = {}
        local function match(v) table.insert(log, v) return match end
        local when = match
        match(1)
        when(2)
        if q == 1 then match(3) end
        match(4)(5)
        when 'c'
        if q == 1 then match 'd' end
        match 'a' -- c
        when 'e'
        if q == 1 then match 'f' 'g' end
        match 'h' 'i'
        when {}
        if q == 1 then match 'j' end
        assert(#log == 15)
    ");
    run(r"
        local ok
        match (function() match 1 when 1 then return 2 end end)() when 2 then ok = 1 end
        match --[[c]] ok when 1 then ok = 2 end
        type O<T> = T?
        match ok :: number? when 2 then ok = 3 end
        match ok :: O<number> when 3 then ok = 4 end
        local typed: string?
        match ok when 4 then ok = 5 end
        assert(ok == 5)
    ");
    run(r"
        local p = setmetatable({}, {__eq = function() return false end})
        local x: any = setmetatable({}, getmetatable(p))
        getmetatable(p).__eq = function() x = 1 return false end
        local seen
        match x when p then seen = 'p' when 1 then seen = 'reread' else seen = 'once' end
        assert(seen == 'once')
        local function y() end
        local function set() function y() end return false end
        local old = y
        match y when 1 if set() then seen = 1 when nil if set() then seen = 2 else seen = 3 end
        assert(seen == 3 and y == old)
    ");
    run(r"
        local log = ''
        local function f(x)
            match x
            when 1 then
                return
            when 'b' then
                return
            when 'c' if log == '' then
                log ..= 'c'
                return
            else
                log ..= 'else'
            end
        end
        f(1) f('b') f('c') f(2)
        assert(log == 'celse', log)
        local when, c = 1, true
        local function g(x)
            match x when 1 then return when + if c then 1 else 2 else return 0 end
        end
        assert(g(1) == 2 and g(2) == 0)
    ");
    run(r"
        type function T(t)
            match t.tag
            when 'string' then return t
            when 'number' then return t
            end
        end
        local x: T<string> = 'a'
        match x when 'a' then x = 'b' end
        assert(x == 'b')
    ");
}

#[test]
fn a_subject_of_another_function_is_read_once() {
    let code = |body: &str| {
        let source = format!("local state = ... local function f() {body} return 0 end state = 1 return f");
        l3i::source::disassemble(&source, &l3i::source::CompileOptions { optimization_level: 2, ..Default::default() })
            .unwrap()
    };
    let matched = code("match state when 'a', 'b' then return 1 when 'c' then return 2 else end");
    assert_eq!(matched.matches("GETUPVAL").count(), 1, "{matched}");
    assert_eq!(
        matched,
        code("do local s = state if s == 'a' or s == 'b' then return 1 elseif s == 'c' then return 2 else end end")
    );
    assert_eq!(code("match state when 'a' then return 1 else end"), code("if state == 'a' then return 1 else end"));
}

#[test]
fn a_subject_may_hold_functions() {
    run(r"
        local function f() match function() end when nil then return 0 else return 1 end end
        assert(f() == 1)
        match @native function() end when nil then error('no') else end
        match @[native] function(x: number): number return x end when nil then error('no') else end
        local a, log = nil, ''
        match a or function() return 1 end when nil then error('no') else log ..= 'or' end
        match a ?? function() match 1 when 1 then return 2 end end when a then error('no') else log ..= ' ??' end
        match if a then function() end else 3 when 3 then log ..= ' if' end
        match -1 + (function() return 3 end)() when 2 then log ..= ' call' end
        match (function() local when = 2 return when end)() when 2 then log ..= ' when' end
        match function()
            match function() return 1 end
            when nil then return 1
            when a if a then return 2
            else
                local v = a else return 5 end
                return v
            end
        end :: any
        when nil, 3 then error('no')
        when a if true then error('no')
        else log ..= ' nested' end
        match (function(g) return g end)(@[native] function() return 1 end) when nil then error('no') else log ..= ' argument' end
        match function() if a then return if a then 1 else 2 elseif 1 then for _ = 1, 2 do end end repeat local x = 1 until x end == a
        when true then error('no') when false then log ..= ' blocks' end
        for i = 1, 2 do match not function() end when false then if i == 1 then continue end log ..= ' loop' break end end
        assert(log == 'or ?? if call when nested argument blocks loop', log)
    ");
    // None of these is one.
    run(r"
        local calls, when, when2, when3, function_ = 0, 1
        local function match(f) calls += 1 return f end
        match'a' function when2() end
        match 'a' @native function when3() end
        match(function() end)
        match{function() end}
        local g = match function_ = 1
        match.x = nil
        local h = {match = 1, function() end}
        assert(calls == 4)
    "
    .replace("match.x = nil", "")
    .as_str());
    for source in [
        "match function() end",
        "match function() end if x then end",
        "match 1 + function() end x = 1",
        "match function() when 1 then end",
    ] {
        rejected(source);
    }
    assert_eq!(rejected("match function() end when 1"), rejected("match x when 1"));
    let source = |n: usize| "match function() match -1 + 2 when 1 then else end end when 1 then else end\n".repeat(n);
    crate::dialect::compiles_in_linear_time("function subjects", &source(500), &source(4_000));
    let source = |n: usize| "match -1 + function() ".repeat(n);
    crate::dialect::compiles_in_linear_time("unfinished subjects", &source(500), &source(4_000));
}

#[cfg(feature = "analysis")]
#[test]
fn the_checker_takes_shadowed_names_and_safe_subjects() {
    use crate::dialect::{SOLVERS, diagnostics};
    for solver in SOLVERS {
        for source in [
            "local s: { kind: string }? = nil :: any match s?.kind when 'a' then else end",
            "local function error() end local x: 'a' | 'b' = 'a' :: any match x when 'a' then when 'b' then end",
            "for error = 1, 2 do end local x: 'a' | 'b' = 'a' :: any match x when 'a' then when 'b' then end",
            "local function type(x: string) end local x: boolean = true :: any match x when true then when false then end",
            "local function f(): 'a' | 'b' return 'a' end match f() when 'a' then when 'b' then end",
            "local t: { 'a' | 'b' } = {} match t[1] when 'a' then when 'b' then end",
            "local x: any = 1 match x :: 'a' | 'b' when 'a' then when 'b' then end",
            "local function g() local ok, error = pcall(function() return 1 end) return ok, error end
             local function f(k: 'a' | 'b'): number match k when 'a' then return 1 when 'b' then return 2 end end
             return f, g",
        ] {
            let found = diagnostics(&format!("--!strict\n{source}"), solver);
            assert!(found.is_empty(), "{solver:?} {source}: {found:?}");
        }
        let found = diagnostics(
            "--!strict\nlocal s: { kind: string } = {} :: any match s.knd when 'a' then when 'b' then when 'c' then else end",
            solver,
        );
        assert_eq!(found.len(), 1, "{found:?}");
    }
}

/// Booleans are exhaustive under both solvers whatever locals hide `type` and `typeof`, and
/// what is really left is still reported.
#[cfg(feature = "analysis")]
#[test]
fn booleans_need_no_builtin_names() {
    use crate::dialect::{SOLVERS, diagnostics};
    const ARMS: &str = "when true then\nreturn 1\nwhen false then\nreturn 0";
    for solver in SOLVERS {
        for good in [
            format!(
                "local function test(value: boolean): number\nlocal type = 1\nlocal typeof = 2\nmatch value\n{ARMS}\nend\nend\nreturn test(true)"
            ),
            format!(
                "local type, typeof = 1, 2\nlocal function test(value: boolean): number\nmatch value\n{ARMS}\nend\nend\nreturn test(true)"
            ),
            format!(
                "local function test(type: number, typeof: number, value: boolean): number\nmatch value\n{ARMS}\nend\nend\nreturn test(1, 2, true)"
            ),
            "for type = 1, 1 do for _, typeof in {1} do\nlocal value: boolean = true :: any\nmatch value when true then when false then end\nend end"
                .to_owned(),
            format!(
                "local function test(value: boolean): number\ndo local type = 1 end\nlocal typeof = 2\nmatch value\n{ARMS}\nend\nend\nreturn test(true)"
            ),
            format!(
                "local type, typeof = 1, 2\nlocal function test(value: boolean?): number\nmatch value\n{ARMS}\nwhen nil then\nreturn 2\nend\nend\nreturn test(true)"
            ),
            format!(
                "local type, typeof = 1, 2\nlocal function test(value: boolean, c: boolean): number\nmatch value\nwhen true if c then\nreturn 2\n{ARMS}\nend\nend\nreturn test(true, false)"
            ),
            format!(
                "local type, typeof = 1, 2\nlocal function test(value: boolean | 'a'): number\nmatch value\n{ARMS}\nwhen 'a' then\nreturn 2\nend\nend\nreturn test(true)"
            ),
        ] {
            let found = diagnostics(&format!("--!strict\n{good}"), solver);
            assert!(found.is_empty(), "{solver:?} {good}: {found:?}");
        }
        for (subject, what) in [("boolean | 'a'", "\"a\""), ("boolean?", "nil")] {
            let bad = format!(
                "--!strict\nlocal type, typeof = 1, 2\nlocal function test(value: {subject}): number\nmatch value\n{ARMS}\nend\nend\nreturn test(true)"
            );
            let found = diagnostics(&bad, solver);
            assert!(found.iter().any(|d| d.starts_with("4: ") && d.contains(what)), "{solver:?} {bad}: {found:?}");
            assert!(found.iter().all(|d| !d.contains("__l3i")), "{found:?}");
        }
    }
    run(&format!(
        "local type, typeof = 1, 2\nlocal function test(value: boolean): number\nmatch value\n{ARMS}\nend\nend\nassert(test(true) == 1 and test(false) == 0)"
    ));
}

#[test]
fn many_of_them_compile_in_linear_time() {
    for (first, line, last) in [
        ("", "match x when 1 then f() when 2 then g() else end\n", ""),
        ("", "do local y = x?.b match x when K.a, K.b then else end end\n", ""),
        ("match x when 1 then ", "when(f) --c\n", "end"),
        ("local q = a ?? b ", "match(x).f(1) when(x).f(2) --c\n", ""),
        ("", "match(function() ", "when 1 then"),
        ("", "match `{ function() ", "when 1 then"),
        ("", "match x ", ""),
        ("local w = 'when' ", "match if a then ", ""),
        ("local w = 'when' ", "match -1 ? ", ""),
        ("match x ", "when -1 ? ", ""),
        ("local w, x = 'when', a", " > match", ""),
    ] {
        let source = |count: usize| format!("{first}{}{last}", line.repeat(count));
        compiles_in_linear_time(line, &source(500), &source(4_000));
    }
}

#[test]
fn the_first_arm_that_fits_runs() {
    run(r#"
        local function area(shape)
            match shape.kind
            when 'circle' then
                return shape.r
            when 'square', 'rect' then
                return shape.side
            when 'line' if shape.length > 0 then
                return shape.length
            else
                return "unknown"
            end
        end
        assert(area({ kind = "circle", r = 1 }) == 1 and area({ kind = "square", side = 2 }) == 2)
        assert(area({ kind = "rect", side = 3 }) == 3 and area({ kind = "line", length = 4 }) == 4)
        assert(area({ kind = "line", length = 0 }) == "unknown" and area({}) == "unknown")
        local Kind = { A = "a", B = { C = 5 } }
        local function f(x)
            match x
            when nil then return "nil"
            when true, false then return "bool"
            when 1, -2, 0x10 then return "number"
            when Kind.A then return "A"
            when Kind.B.C then return "C"
            when [[long]], "s" then return "string"
            end
        end
        assert(f(nil) == "nil" and f(false) == "bool" and f(-2) == "number" and f(16) == "number")
        assert(f("a") == "A" and f(5) == "C" and f("long") == "string" and f("s") == "string")
        local ok, e = pcall(f, "other")
        assert(not ok and string.find(e, "JSL match had no matching case", 1, true), e)
        -- No fall-through, and an empty arm does nothing.
        local log = {}
        for _, v in { 1, 2, 3 } do
            match v when 1 then when 2 then table.insert(log, "two") else table.insert(log, "else") end
        end
        assert(table.concat(log, ",") == "two,else")
        -- break, continue and return act on what is outside.
        local seen = {}
        for i = 1, 10 do
            match i
            when 2 then continue
            when 5 then break
            else table.insert(seen, i)
            end
        end
        assert(table.concat(seen, ",") == "1,3,4")
    "#);
}

#[test]
fn the_subject_is_evaluated_once_and_guards_in_order() {
    run(r#"
        local calls, log = 0, {}
        local function get(v) calls += 1 return v end
        local function note(n, v) table.insert(log, n) return v end
        match get(3) when 1 then error("1") when 2, 3 then log[1] = "hit" end
        assert(calls == 1 and log[1] == "hit")
        log = {}
        match get("b")
        when "a" if note("a", true) then error("a")
        when "b" if note("b", false) then error("b")
        when "b", "c" if note("bc", nil) or note("or", true) then note("body")
        when "b" then error("late")
        end
        assert(table.concat(log, ",") == "b,bc,or,body")
        -- A guard that assigns the subject does not change it.
        local x = 1
        local r
        match x
        when 1 if (function() x = 2 return false end)() then r = "guard"
        when 2 then r = "two"
        when 1 then r = "one"
        end
        assert(r == "one" and x == 2)
        local t = { k = 1 }
        match t.k when 1 if (function() t.k = 9 return false end)() then r = 0 when 9 then r = 9 when 1 then r = 1 end
        assert(r == 1)
        -- A guard is its whole expression.
        match 1 when 1 if false or true then r = "or" end
        match 1 when 1 if if x == 2 then true else false then r ..= "if" end
        assert(r == "orif")
        match (get(1)) when 1 if get(nil) == nil and true then r = "and" end
        assert(r == "and")
        -- One value of a call, and of the varargs.
        local function many(...) match ... when 7 then return "seven" else return "no" end end
        assert(many(7, 8) == "seven" and many() == "no")
        match if x == 2 then "a" else "b" when "a" then r = "chosen" end
        assert(r == "chosen")
        match `{x}!` when "2!" then r = "interp" end
        assert(r == "interp")
        match not x when false then r = "not" end
        match #{ 1, 2 } when 2 then r ..= "len" end
        match -x when -2 then r ..= "neg" end
        assert(r == "notlenneg")
    "#);
}

#[test]
fn it_nests_and_works_beside_the_rest_of_the_dialect() {
    run(r#"
        local function f(a, b)
            match a
            when 1 then
                match b when 1 then return "11" when 2 then return "12" else return "1?" end
            when 2 then
                if b then return "2b" else return "2" end
            else
                match b when 1 then return "?1" else end
                return "??"
            end
        end
        assert(f(1, 2) == "12" and f(1, 5) == "1?" and f(2) == "2" and f(2, 1) == "2b" and f(3, 1) == "?1" and f(3) == "??")
        local xs = { { k = "a", n = 1 }, { k = "b", n = 2 } }
        local total = 0
        for _, x in xs do local {k, n} = x match k when "a" then total += n when "b" then total += n * 10 end end
        assert(total == 21)
        local got = [for x in xs => (function() match x.k when "a" then return "A" else return x?.z ?? "B" end end)()]
        assert(got[1] == "A" and got[2] == "B")
        match first[for x in xs if x.n > 1 => x.k] when "b" then total = 0 end
        assert(total == 0)
        match xs[1:1][1].k when "a" then total = sum[for {n} in xs => n] end
        assert(total == 3)
        match xs?[1]?.k ?? "none" when "a" then local {n} = xs[1] total = n end
        assert(total == 1)
        local function g(v)
            match v
            when 1 then
                do local x = v else return "never" end return x end
            when 2 then
                local y = nil
            else
                local z = nil else return "match else" end
            end
            return "after"
        end
        assert(g(1) == 1 and g(2) == "after" and g(3) == "match else")
        match xs[1].k when "a" if [for x in xs => x][1].n == 1 then total = 5 end
        assert(total == 5)
    "#);
}

#[test]
fn the_words_stay_names() {
    run(r#"
        local log = {}
        local function match(v) table.insert(log, v) return function(w) table.insert(log, w) end end
        local function when(v) table.insert(log, v) return v end
        match(1) match 'a' match { 1 } match "x" "y"
        when 'b' when(2)
        local t = { match = 1, when = 2 }
        t.match = t.when
        match = match when = when
        local m = string.match("ab", "a")
        assert(m == "a" and #log == 7)
        for when = 1, 2 do local match = when assert(match == when) end
        match 'a' when 'b' if #log > 0 then table.insert(log, "if") end
        assert(log[#log] == "if")
    "#);
    // The same words where the file has constructs too.
    run(r#"
        local log = {}
        local function match(v) table.insert(log, v) return function(w) table.insert(log, w) end end
        local function when(v) table.insert(log, v) return v end
        local opt = nil
        local d = opt?.x ?? 1
        match(1) match 'a' match { 1 } match "x" "y"
        when 'b' when(2)
        match 'a' when 'b' if #log > 0 then table.insert(log, "if") end
        assert(log[#log] == "if" and d == 1 and #log == 10)
        local v = log.match
        match v when nil then table.insert(log, "match") when 2 then when(2) when 'x' else end
        assert(log[#log] == "match")
        local s = ("a"):match("a")
        match s when "a" then s = string.match("bc", "c") end
        assert(s == "c")
        local match, when = 1, 2
        match = when
        match match when 2 then when = match end
    "#);
}

#[test]
fn what_is_not_one_is_rejected() {
    for (source, expected) in [
        (
            "match x when {a} then end",
            "match patterns are literals, names and dotted paths; a record or list pattern is not one",
        ),
        ("match x when f() then end", "a call is not one"),
        ("match x when 1 + 2 then end", "an operator is not one"),
        ("match x when 'a' .. 'b' then end", "a range pattern is not one"),
        ("match x when t[1] then end", "an index is not one"),
        ("match x when a?.b then end", "a safe access is not one"),
        ("match x when (1) then end", "a group is not one"),
        ("match x when `a{b}` then end", "an interpolated string is not one"),
        ("match x when 1 then", "expected 'end' to close 'match'"),
        ("match x when 1 end", "expected 'then' after the patterns of 'when'"),
        ("match x when 1, then end", "Expected"),
        ("match x when then end", "xpected"),
        ("match x when 1 if then end", "Expected"),
        ("match x end", "xpected"),
        ("match x when 1 then else else end", "xpected"),
        ("match x when 1 then else when 2 then end", "xpected"),
        ("local y = match x when 1 then end", "xpected"),
        ("match x when 1 then break end", "break"),
    ] {
        let error = rejected(source);
        assert!(error.contains(expected), "{source}: {error}");
        assert!(!error.contains("__l3i") && !error.contains("while"), "{source}: {error}");
    }
}

#[test]
fn it_costs_what_the_chain_costs() {
    let setup = "t = { k = 'c' } function g() return true end";
    for (new, old) in [
        (
            "local x = t.k match x when 'a' then return 1 when 'b', 'c' then return 2 else return 3 end",
            "local x = t.k if x == 'a' then return 1 elseif x == 'b' or x == 'c' then return 2 else return 3 end",
        ),
        (
            "match t.k when 'a' then return 1 when 'c' if g() then return 2 end",
            "local x = t.k if x == 'a' then return 1 elseif x == 'c' and g() then return 2 else error('no') end",
        ),
        (
            "local n = 0 for i = 1, 9 do match i when 3 then n += 1 else n += 2 end end return n",
            "local n = 0 for i = 1, 9 do if i == 3 then n += 1 else n += 2 end end return n",
        ),
    ] {
        let (a, b) = (instructions(setup, new), instructions(setup, old));
        assert!(a <= b + 1, "{new}: {a} against {b}");
    }
}

#[test]
fn lines_are_the_sources() {
    run(
        "local ok, e = pcall(function()\n  match 5\n  when 1 then\n  when 2\n    then\n  end\nend)\nassert(string.find(e, ':2: JSL'), e)\n\
         ok, e = pcall(function()\n  match 5\n  when 5\n    if error('here') then\n  end\nend)\nassert(string.find(e, ':12: here'), e)",
    );
}

#[cfg(feature = "syntax")]
#[test]
fn the_syntax_tree_has_the_arms() {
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
        local source = 'match x.y\nwhen 1, K.A then\n  f()\nwhen 2 if g then\n  match z when nil then end\nelse\n  local q = 1\nend\nlocal r = 2'
        local tree = luau.parse(source)
        assert(#tree.errors == 0 and #tree.root.body == 2, #tree.errors)
        local m = tree.root.body[1]
        assert(m.kind == 'StatMatch' and m.subject.index == 'y' and #m.arms == 2)
        assert(m.line == 1 and m.column == 1 and m.endLine == 8 and m.endColumn == 3, m.endColumn)
        local one, two = m.arms[1], m.arms[2]
        assert(one.kind == 'MatchArm' and #one.patterns == 2 and one.patterns[2].index == 'A' and one.guard == nil)
        assert(#one.body.body == 1 and one.body.body[1].kind == 'StatExpr' and one.line == 2)
        assert(two.guard.name == 'g' and #two.body.body == 1 and two.body.body[1].kind == 'StatMatch')
        assert(two.body.body[1].arms[1].patterns[1].kind == 'ExprConstantNil')
        assert(#m.elsebody.body == 1 and m.elsebody.body[1].vars[1].loopDepth == 0)
        assert(m.elseLocation.line == 6)
        assert(#luau.parse(source, { dialect = 'luau' }).errors > 0)
        assert(#luau.parse('match x when 1 then break end').errors > 0)
        local found = false
        for n = 1, #source do
            local half = luau.parse(string.sub(source, 1, n))
            if n > 17 and n < #'match x.y\nwhen 1, K.A then\n  f()\nwhen 2 if g then\n  match z when nil then end\nelse\n  local q = 1\nend' then
                found = found or half.root.body[1].kind == 'StatMatch'
                assert(#half.errors > 0, n)
            end
        end
        assert(found and luau.parse('match 1 when 1 then').root.body[1].kind == 'StatMatch')
    ",
        )
        .unwrap();
}

#[cfg(feature = "analysis")]
#[test]
fn the_checker_narrows_and_wants_every_case() {
    use crate::dialect::{SOLVERS, diagnostics};
    const SETUP: &str = "--!strict\ntype S = { kind: 'circle', r: number } | { kind: 'rect', w: number, h: number }\nlocal function pick(): S return { kind = 'circle', r = 1 } end\n";
    for solver in SOLVERS {
        for good in [
            "local function area(s: S): number\nmatch s.kind when 'circle' then return s.r when 'rect' then return s.w * s.h end\nend print(area(pick()))",
            "local function f(k: 'a' | 'b'): number match k when 'a' then return 1 when 'b' then return 2 end end print(f('a'))",
            "local function f(k: boolean): number match k when true then return 1 when false then return 2 end end print(f(true))",
            "local function f(k: string): number match k when 'a' then return 1 else return 2 end end print(f('a'))",
            "local function f(k: string?): string match k when nil then return 'n' else return k end end print(f('a'))",
        ] {
            let found = diagnostics(&format!("{SETUP}{good}"), solver);
            assert!(found.is_empty(), "{solver:?} {good}: {found:?}");
        }
        for (bad, line, what) in [
            ("local function f(k: 'a' | 'b')\nmatch k\nwhen 'a' then end end print(f)", "5: ", "\"b\""),
            ("local function f(s: S)\nmatch s.kind\nwhen 'circle' then end end print(f)", "5: ", "rect"),
            ("local function f(s: S)\nmatch s.kind\nwhen 'circle' then print(s.w)\nelse end end print(f)", "6: ", "w"),
        ] {
            let found = diagnostics(&format!("{SETUP}{bad}"), solver);
            assert!(found.iter().any(|d| d.starts_with(line) && d.contains(what)), "{solver:?} {bad}: {found:?}");
            assert!(found.iter().all(|d| !d.contains("__l3i")), "{found:?}");
        }
    }
}

#[test]
fn a_function_in_a_comprehension_may_hold_one() {
    run(r"
        local xs = {1, 2}
        local v = [for a in xs if (function() match a when 1 then return true else return false end end)() for b in xs => a * b]
        assert(#v == 2 and v[2] == 2)
        local k = keyed[for a in xs => (function() match a when 1 if a < 2 then return 'one' when 2, 3 then return 'two' end end)(), a]
        assert(k.one == 1 and k.two == 2)
    ");
}
