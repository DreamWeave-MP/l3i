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
        // One that needs no declaration before it.
        ("(note)('first') local {x} = {x = 'x'} note(x)", "first x"),
    ] {
        check(source, expected);
    }
}
