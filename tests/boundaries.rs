//! Statements stay apart: what a construct lowers to never joins the statement before it or the
//! one after it. Each program is run, as is what the type checker reads in its place.

use std::cell::RefCell;
use std::rc::Rc;

use l3i::Runtime;
use l3i::source::{LoweringMode, lowering_snapshot};
use l3i::value::Value;

/// What `source` passes to `note`, and to `traced`, which gives back its second argument.
fn notes(source: &str) -> Result<String, String> {
    let runtime = Runtime::new().unwrap();
    let log = Rc::new(RefCell::new(Vec::new()));
    let noted = log.clone();
    let note = runtime.bind_function("dreamweave.note", move |text: String| noted.borrow_mut().push(text)).unwrap();
    runtime.set_global("note", &note).unwrap();
    let noted = log.clone();
    let trace = move |name: String, value: Value| {
        noted.borrow_mut().push(name);
        value
    };
    let traced = runtime.bind_function("dreamweave.traced", trace).unwrap();
    runtime.set_global("traced", &traced).unwrap();
    runtime.exec(source).map_err(|error| error.to_string())?;
    Ok(log.borrow().join(" "))
}

fn check(source: &str, expected: &str) {
    assert_eq!(notes(source).as_deref(), Ok(expected), "{source}");
    for mode in [LoweringMode::Compile, LoweringMode::Analysis, LoweringMode::AnalysisBuffers] {
        let snapshot = lowering_snapshot(source, mode).unwrap();
        let text = snapshot.split("\n--prelude").next().unwrap();
        assert_eq!(notes(text).as_deref(), Ok(expected), "{source}\n{mode:?}:\n{text}");
    }
    // Tools parse theirs and do not run it.
    let tooling = lowering_snapshot(source, LoweringMode::Tooling).unwrap();
    assert!(!tooling.contains("\n--error "), "{source}\n{tooling}");
}

#[test]
fn a_chunk_may_begin_with_any_construct() {
    for (source, expected) in [
        ("into({})[for x in {1} => x] note('ran')", "ran"),
        ("into(traced('d', {}))[for x in traced('s', {1, 2}) => traced('p' .. x, x)]", "d s p1 p2"),
        ("into(buffer.create(8), 'u8')[for x in {1} => x] note('ran')", "ran"),
        (
            "into(traced('d', buffer.create(8)), 'u8', traced('o', 1))[for x in traced('s', {1, 2}) => traced('p' .. x, x)]",
            "d o s p1 p2",
        ),
        // The destination and the offset are constructs themselves.
        (
            "into(traced('d', {{}, {}})[traced('f', 2):2][1])[for x in traced('s', {1}) => traced('p', x)] note('ran')",
            "d f s p ran",
        ),
        (
            "into(into(traced('a', {}))[for x in traced('b', {1}) => x])[for x in traced('c', {3}) => traced('d', x)]",
            "a b c d",
        ),
        (
            "into(traced('d', buffer.create(8)), 'u8', #[for x in traced('o', {1, 2}) => x])[for x in traced('s', {1}) => x] \
             note('ran')",
            "d o s ran",
        ),
        // A comment, or a directive, before it.
        ("--!strict\n-- why\n into({})[for x in {1} => x] note('ran')", "ran"),
        ("{1}[1:1] note('ran')", "ran"),
        ("sum[for x in traced('s', {1}) => x] note('ran')", "s ran"),
        // Not a construct at all: the source's own parenthesis, in a chunk that has one later.
        ("(function() note('first') end)() local y = [for x in {1} => x] note('ran' .. #y)", "first ran1"),
        ("(note)('first') into({})[for x in {1} => x] note('ran')", "first ran"),
        ("(note)('first') local y = {1, 2}[1:1] note('ran' .. #y)", "first ran1"),
        ("--[[why]] (note)('first') local y = {1, 2}[1:1] note('ran' .. #y)", "first ran1"),
        ("--!strict\n({note})[1:1][1]('ran')", "ran"),
        // One that needs no declaration before it.
        ("(note)('first') local {x} = {x = 'x'} note(x)", "first x"),
    ] {
        check(source, expected);
    }
}

#[test]
fn a_default_ends_where_luau_ends_it() {
    // A parenthesis cannot call the last operand, so it begins a statement: it may not call what
    // the operator lowers to either.
    for operand in ["1", "0x1F", "'q'", "`q{1}`", "nil", "true", "{}", "function() end", "-1", "1 + 1", "a :: any"] {
        for between in ["", " ", "\n", " -- why\n", " --[[ why ]] "] {
            // `truef`, `nilf` would be names: the parenthesis itself follows `between`.
            for before in
                ["local x = a ?? ", "local x = f() ?? ", "local x = a?.b ?? a ?? ", "a ??= a ?? ", "a = a ?? f() ?? "]
            {
                let source = format!(
                    "local a = nil local function f() return nil end {before}{operand}{between}(function() note('ran') end)()"
                );
                check(&source, "ran");
            }
        }
    }
    check("local a = nil local {x} = a ?? {x = 'x'} (function() note('ran') end)() note(x)", "ran x");
    check("local a = nil repeat until a ?? true (function() note('ran') end)()", "ran");
    check("local a = nil local x = a ?? if a then 1 else a ?? 2 (function() note('ran') end)()", "ran");
    // Here it does call it, as it would with `or`.
    check("local a, f = nil, function() return note end local x = a ?? f ('f') ('called')", "called");
    check("local a = nil local x = (a ?? note) ('called')", "called");
    // And where a line break leaves that in doubt, Luau says so for both.
    for operator in ["or", "??"] {
        let error = notes(&format!("local a, f = nil, note local x = a {operator} f\n(note)('ran')")).unwrap_err();
        assert!(error.contains("Ambiguous syntax"), "{operator}: {error}");
    }
}

#[test]
fn a_construct_may_begin_the_statement_after_any_other() {
    // None calls what the statement before it ends with, and a pattern's names are bound by then.
    let setup = "local n, a, f = 'outer', nil, function() return note end \
                 local o = {{n = 'inner', m = {n = 'inner'}, run = function(x) note('ran ' .. x) end}} ";
    let before = [
        ("f()", "outer"),
        ("f() ''", " outer"),
        ("local x = 1", "outer"),
        ("local x = f", "outer"),
        ("local x = f :: any", "outer"),
        ("local x = function() end", "outer"),
        ("local x: number? = 1", "outer"),
        ("a = f", "outer"),
        ("do end", "outer"),
        ("repeat until f", "outer"),
        ("local x = a ?? 1", "outer"),
        ("local x = a ?? function() end", "outer"),
        ("local x = a ?? f :: any?", "outer"),
        ("local x = a ?? f :: Array<any>", "outer"),
        ("local x = a ?? o[1:1]", "outer"),
        ("a ??= 1", "outer"),
        ("o[1]?.run('safe')", "ran safe outer"),
        ("local x = o[1:1]", "outer"),
        ("local x = #[for y in o => y]", "outer"),
        ("local {n} = o[1]", "inner"),
        ("local {m: {n}} = o[1]", "inner"),
        ("local {n, m: {n: k}} = o[1]", "inner"),
        ("local {} = o[1]", "outer"),
        ("local {} = a ?? o[1]", "outer"),
        ("local {} = a ?? {}", "outer"),
        ("local {n} = o[1] :: any", "inner"),
        ("local {n} = a ?? o[1]", "inner"),
        ("local {n} = o[1:1][1]", "inner"),
        ("local {n} = first[for y in o => y]", "inner"),
        ("local x = n else error('none') end", "outer"),
        ("match n when 'outer' then end", "outer"),
    ];
    let after = [
        "into({})[for y in o => y.run(n) or 1]",
        "o[1:1][1].k = first[for y in o => y.run(n) or 1]",
        "first[for y in o => y].run(n)",
        "o[1:1][1].run(n)",
        "o[1:1][1:1][1].run(n)",
        "first[for y in {o} => y][1:1][1:1][1].run(n)",
        "into({})[for y in o => y][1:1][1].run(n)",
        "o[1:1][1:1][1]?.run(n)",
        "o[1:1][1]?.run(n)",
        "o?[1].run(n)",
        "(o[1] ?? a).run(n)",
        "({o[1]})[1:1][1].run(n)",
    ];
    for (first, expected) in before {
        for second in after {
            for between in [" ", "\n", ";", " ; ", "; ", " -- why\n", " --[[ why ]] "] {
                // A parenthesis after what can be called calls it, in Luau.
                if second.starts_with('(') && !between.contains(';') {
                    continue;
                }
                let expected = match expected.rsplit_once(' ') {
                    Some((said, n)) => format!("{said} ran {n}"),
                    None => format!("ran {expected}"),
                };
                check(&format!("type Array<T> = {{T}} {setup}{first}{between}{second}"), &expected);
            }
        }
    }
    // The first statement of a body has none before it, and Luau has no empty one.
    for header in [
        "local function g({n})",
        "local function g({n}): ()",
        "local function g<T>({n}: any): (T?) -> number",
        "if n then",
    ] {
        for second in after.iter().filter(|second| !second.starts_with('(')) {
            let (call, name) = if header.starts_with("if") { ("", "outer") } else { (" g(o[1])", "inner") };
            check(&format!("{setup}{header} {second} end{call}"), &format!("ran {name}"));
        }
    }
}

#[test]
fn a_slice_that_a_loop_walks_needs_no_space_around_it() {
    for source in ["xs", "(xs)", "{1, 2, 3}", "'x' and xs"] {
        for (before, after) in [(" ", " "), ("", " "), (" ", ""), ("", ""), ("\n", "\n"), (" --[[why]]", "--[[why]] ")]
        {
            if before.is_empty() && !source.starts_with(['(', '{', '\'']) {
                continue; // `inxs` is a name.
            }
            check(
                &format!("local xs = {{1, 2, 3}} for _, x in{before}{source}[1:2]{after}do note(`{{x}}`) end"),
                "1 2",
            );
        }
    }
}
