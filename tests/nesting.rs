//! Constructs inside constructs, every way they go: the lowered text grows linearly with the
//! source, and a nested program does what the same program does with each level in a function of
//! its own, where nothing nests.

use std::fmt::Write as _;

use l3i::Runtime;
use l3i::source::{LoweringMode, lowering_snapshot};

/// Every place an expression can stand inside a construct: `@` is where.
const PLACES: &[(&str, &str)] = &[
    ("slice projection", "[for a in xs[1:1] => @]"),
    ("slice source", "[for a in (@)[1:1] => a]"),
    ("slice first bound", "[for a in xs[(#(@)):2] => a]"),
    ("slice last bound", "[for a in xs[1:(#(@))] => a]"),
    ("slice filter", "[for a in xs[1:1] if @ => a]"),
    ("typed projection", "[for a in bs[1:1, \"u8\"] => @]"),
    ("typed source", "[for a in (@)[1:1, \"u8\"] => a]"),
    ("plain projection", "[for a in xs => @]"),
    ("plain source", "[for a in @ => a]"),
    ("enumerate source", "[for i, a in enumerate(@) => a]"),
    ("zip source", "[for a, b in zipShortest(xs, @) => b]"),
    ("range bound", "[for a in range(1, #(@)) => a]"),
    ("second generator", "[for a in xs[1:1] for b in @ => b]"),
    ("projection of two", "[for a in xs[1:1] for b in xs[1:1] => @]"),
    ("counted", "#[for a in xs[1:1] => @]"),
    ("summed", "sum[for a in xs[1:1] => #(@)]"),
    ("least", "min[for a in xs[1:1] => #(@)]"),
    ("any", "any[for a in xs[1:1] => @]"),
    ("all", "all[for a in xs[1:1] => @]"),
    ("first", "first[for a in xs[1:1] => @]"),
    ("key", "keyed[for a in xs[1:1] => #(@), a]"),
    ("keyed value", "keyed[for a in xs[1:1] => a, @]"),
    ("sink destination", "into(@)[for a in xs[1:1] => a]"),
    ("sink projection", "into({})[for a in xs[1:1] => @]"),
    ("buffer sink offset", "(into(bs, \"u8\", #(@))[for a in xs[1:1] => a])"),
    ("slice", "(@)[1:1]"),
    ("slice bound", "xs[1:(#(@))]"),
    ("coalesced", "(f() ?? @)"),
    ("coalesced first", "((@) ?? xs)"),
    ("safe navigation", "(@)?.x"),
    ("safe argument", "f()?.x(@)"),
    ("function", "(function() return @ end)()"),
    ("pattern function", "(function({n}) return @ end)(t)"),
    ("match subject", "(function() match @ when 1 then return xs else return bs end end)()"),
    ("match arm", "(function() match f() when 1 then return @ else return xs end end)()"),
    ("local else", "(function() local v = @ else return xs end return v end)()"),
];

/// The size of everything the lowering gives for `depth` of `outer` and `inner` in turn.
fn size(outer: &str, inner: &str, depth: usize, mode: LoweringMode) -> usize {
    let nested = (0..depth).fold("xs".to_owned(), |nested, _| outer.replace('@', &inner.replace('@', &nested)));
    let source = format!("local xs, bs, t, f = ...\nreturn {nested}");
    let snapshot = lowering_snapshot(&source, mode).unwrap();
    assert!(!snapshot.contains("\n--error "), "{source}\n{}", snapshot.lines().last().unwrap());
    snapshot.len()
}

#[test]
fn no_two_nestings_multiply_the_lowered_text() {
    let mut failures = Vec::new();
    for (outer_name, outer) in PLACES {
        for (inner_name, inner) in PLACES {
            let mut modes = vec![LoweringMode::Compile];
            if outer_name == inner_name || *inner_name == "function" {
                modes.extend([LoweringMode::Analysis, LoweringMode::AnalysisBuffers, LoweringMode::Tooling]);
            }
            for mode in modes {
                // At most three bodies written twice are around any text: it is written eight
                // times at most, where one that doubles at every level is 1,024 times by the
                // tenth. The fourth is looked at first, so that failing takes little memory.
                let level = size(outer, inner, 1, mode) - size(outer, inner, 0, mode);
                for depth in [4, 10] {
                    let got = size(outer, inner, depth, mode);
                    if got > 8 * depth * level {
                        failures.push(format!(
                            "{outer_name} around {inner_name}, {mode:?}: {got} bytes at {depth} levels, {level} at one"
                        ));
                        break;
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} nestings multiply:\n{}", failures.len(), failures.join("\n"));
}

/// One level of a nested program, giving a table: `S` is what it walks, `V` the variable it
/// binds, `@` the level inside. `note` records what is evaluated and gives it back. The flag
/// says whether `V` is bound where `@` stands.
const LEVELS: &[(&str, bool)] = &[
    ("[for V in S[1:2] => @]", true),
    ("[for V in (@)[1:2] => V]", false),
    ("[for V in S[#(@):3] => {V}]", false),
    ("[for V in S[1:3] if note(V) ~= 2 and #(@) > 0 => {V}]", true),
    ("{any[for V in S[1:3] => note(V) == 2 and #(@) > 0]}", true),
    ("{all[for V in S[1:3] => note(V) < 2 and #(@) > 0]}", true),
    ("first[for V in S[2:3] if note(V) > 2 => @]", true),
    ("{sum[for V in S[1:2] => note(V) + #(@)]}", true),
    ("{max[for V in S[1:3] => V + #(@)]}", true),
    ("{#[for V in S[1:3] => @]}", true),
    ("keyed[for V in S[1:2] => note(V), @]", true),
    ("into(@)[for V in S[1:2] => {V}]", false),
    ("into({})[for V in S[1:2] => @]", true),
    ("{select(2, into(buffer.create(99), \"u8\", #(@))[for V in S[1:2] => V])}", false),
    ("[for V in S[1:1] for W in S[1:2] => @]", true),
    ("[for V in bytes[1:2, \"u8\"] => @]", true),
    ("(@)[1:1]", false),
];

const HELPERS: &str = r#"
local trace = {}
local numbers, bytes = {1, 2, 3}, buffer.fromstring("\1\2\3")
local function note(value) trace[#trace + 1] = tostring(value) return value end
local function show(value)
    if type(value) ~= "table" then return tostring(value) end
    local keys, parts = {}, {}
    for key in value do keys[#keys + 1] = key end
    table.sort(keys)
    for k, key in keys do parts[k] = key .. "=" .. show(value[key]) end
    return "{" .. table.concat(parts, ",") .. "}"
end
"#;

/// The program of `levels`, outermost first, each an index into `LEVELS` and whether it walks a
/// buffer: once nested, and once with every level a function given the variables bound around it.
fn programs(levels: &[(usize, bool)]) -> (String, String) {
    let mut bound = Vec::new();
    let mut texts = Vec::new();
    for (k, &(level, buffer)) in levels.iter().enumerate() {
        let (shape, binds) = LEVELS[level];
        let text = shape.replace('S', if buffer { "bytes" } else { "numbers" });
        texts.push((text.replace('V', &format!("v{k}")).replace('W', &format!("w{k}")), bound.join(", ")));
        if binds {
            bound.push(format!("v{k}"));
        }
    }
    let all = bound.join(", ");
    let leaf = format!("{{note({})}}", if bound.is_empty() { "7" } else { bound.last().unwrap() });
    let nested = texts.iter().rev().fold(leaf.clone(), |inside, (text, _)| text.replace('@', &inside));
    let mut apart = format!("local function f{}({all}) return {leaf} end\n", levels.len());
    let mut arguments = all;
    for (k, (text, around)) in texts.iter().enumerate().rev() {
        let call = format!("f{}({arguments})", k + 1);
        writeln!(apart, "local function f{k}({around}) return {} end", text.replace('@', &call)).unwrap();
        arguments.clone_from(around);
    }
    (format!("{HELPERS}local result = {nested}\n"), format!("{HELPERS}{apart}local result = f0()\n"))
}

#[test]
fn nested_programs_do_what_they_do_level_by_level() {
    let runtime = Runtime::new().unwrap();
    let run = |program: &str| {
        let source = format!("return function()\n{program}return show(result) .. ' ' .. table.concat(trace, ' ') end");
        runtime.load_function(&source).and_then(|function| function.invoke::<String, _>(&runtime.stack(), ()))
    };
    let mut raised = std::collections::BTreeMap::<String, usize>::new();
    let mut check = |levels: &[(usize, bool)]| {
        let (nested, apart) = programs(levels);
        // One that raises, as a slice with a first bound past the end may, raises both ways.
        match (run(&nested), run(&apart)) {
            (Ok(left), Ok(right)) => assert_eq!(left, right, "{nested}"),
            (Err(left), Err(right)) => {
                // The same complaint, though not at the same line.
                let complaint = |error: l3i::Error| error.to_string().rsplit(": ").next().unwrap().to_owned();
                let (left, right) = (complaint(left), complaint(right));
                assert_eq!(left, right, "{nested}");
                assert!(!left.contains("expected") && !left.contains("Expected"), "{left}\n{nested}");
                *raised.entry(left).or_insert(0) += 1;
                return false;
            }
            (left, right) => panic!("{left:?} nested, {right:?} level by level\n{nested}"),
        }
        true
    };
    // Every level around every other, walking a table and a buffer, deep enough that the outer
    // ones share a loop.
    let mut ran = 0;
    for outer in 0..LEVELS.len() {
        for inner in 0..LEVELS.len() {
            for (left, right) in [(false, true), (true, false)] {
                let levels =
                    [(outer, left), (inner, right), (outer, right), (inner, left), (outer, left), (inner, right)];
                ran += usize::from(check(&levels));
            }
        }
    }
    // And arbitrary mixtures, the same ones every run.
    let mut state = 91_u32;
    let mut next = |bound: usize| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as usize % bound
    };
    for _ in 0..300 {
        let levels: Vec<_> = (0..2 + next(6)).map(|_| (next(LEVELS.len()), next(2) == 1)).collect();
        ran += usize::from(check(&levels));
    }
    assert!(ran > 400, "only {ran} programs ran to their end; others raised {raised:#?}");
}

/// Nests `outer` around `inner` by turns, `depth` pairs of them, around `leaf`.
fn pairs(outer: &str, inner: &str, depth: usize, leaf: &str) -> String {
    let pair = outer.replace('@', inner);
    format!("return {}", (0..depth).fold(leaf.to_owned(), |inside, _| pair.replace('@', &inside)))
}

#[test]
fn no_nesting_repeats_a_comment() {
    const MARKER: &str = "--[[MARKER]]";
    // Wherever a comment stands, in an expression or in a construct's own punctuation, it is
    // written as often as the text around it: eight times at most, once where nothing is doubled.
    let commented = |place: &str| {
        place.replace("[for", "[for--[[own]]").replace(" => ", " --[[own]] => ").replace(", @", ", --[[own]] @")
    };
    for (outer_name, outer) in PLACES {
        for (inner_name, inner) in PLACES {
            for (mode, most) in [
                (LoweringMode::Compile, 8),
                (LoweringMode::Analysis, 1),
                (LoweringMode::AnalysisBuffers, 1),
                (LoweringMode::Tooling, 1),
            ] {
                let source = pairs(&commented(outer), &commented(inner), 4, &format!("({MARKER} xs)"));
                let snapshot = lowering_snapshot(&source, mode).unwrap();
                let text = snapshot.split("\n--prelude").next().unwrap();
                let copies = text.matches(MARKER).count();
                assert!(
                    (1..=most).contains(&copies),
                    "{outer_name} around {inner_name}, {mode:?}: {copies} copies\n{source}\n{text}"
                );
                let (own, written) = (source.matches("--[[own]]").count(), text.matches("--[[own]]").count());
                assert!(
                    written <= most * own,
                    "{outer_name} around {inner_name}, {mode:?}: {written} of {own}\n{text}"
                );
            }
        }
    }
}

#[test]
fn a_comment_in_a_key_or_a_sink_is_written_once() {
    for (source, markers) in [
        ("return keyed[for x in {1} => #(keyed[for y in {1} => #(--[[M]] {1}), y]), x]", 1),
        ("return keyed[for x in {1} => #(keyed[for y in {1} => --[[M]] y, --[[M]] y]), --[[M]] x --[[M]]]", 4),
        ("return into(into({--[[M]]})[for x in {1} => x])[for x in {1} => x]", 1),
        ("return (into(b, \"u8\", #(--[[M]] {1}))[for x in {1} => x])", 1),
        ("return (into(--[[M]] b, --[[M]] \"u8\" --[[M]], --[[M]] 1 --[[M]])--[[M]][for x in {1} --[[M]] => x])", 7),
    ] {
        for mode in
            [LoweringMode::Compile, LoweringMode::Analysis, LoweringMode::AnalysisBuffers, LoweringMode::Tooling]
        {
            let snapshot = lowering_snapshot(source, mode).unwrap();
            let text = snapshot.split("\n--prelude").next().unwrap();
            assert_eq!(text.matches("--[[M]]").count(), markers, "{source}, {mode:?}\n{text}");
        }
    }
}

#[test]
fn a_pipeline_is_not_read_again_at_every_generator() {
    // A slice that filters and then more generators follow is asked once whether it has a loop for
    // tables and one for buffers. Asking at each generator read every filter again: at this size
    // that took four to eight times what the same clauses take after a range, where nothing is asked.
    let clauses = |first: &str| {
        format!("return #[for a in {first}{}{} => a]", " if a".repeat(24_000), " for b in a".repeat(24_000))
    };
    let sources = [clauses("xs[1:2]"), clauses("range(1, 2)")];
    let mut least = [f64::INFINITY; 2];
    for _ in 0..3 {
        for (source, least) in sources.iter().zip(&mut least) {
            let start = std::time::Instant::now();
            lowering_snapshot(source, LoweringMode::Compile).unwrap();
            *least = least.min(start.elapsed().as_secs_f64());
        }
    }
    assert!(least[0] < 3.0 * least[1], "{least:?} seconds, after a slice and after a range");
}

#[test]
fn a_shared_loop_raises_where_one_of_its_own_would() {
    // Six levels of four lines each, so that the outer three share a loop, with one fault in one
    // of them; and that level alone, covering the same lines, which has a loop for each representation.
    const SOUND: &str = "[for v in S[1:2]\nif v\n=> select(1, {},\n@)]";
    const FAULTS: &[(&str, &str)] = &[
        ("[for v in nothing[1:2]\nif v\n=> select(1, {},\n@)]", "JSL slice source must be a table or buffer"),
        ("[for v in nothing.x[1:2]\nif v\n=> select(1, {},\n@)]", "attempt to index nil with 'x'"),
        ("[for v in S[1:nothing]\nif v\n=> select(1, {},\n@)]", "JSL slice last bound must be a finite integer"),
        ("[for v in S[nothing:2]\nif v\n=> select(1, {},\n@)]", "JSL slice first bound must be a finite integer"),
        ("[for v in S[1:2]\nif nothing.x\n=> select(1, {},\n@)]", "attempt to index nil with 'x'"),
        ("[for v in S[1:2]\nif v < {}\n=> select(1, {},\n@)]", "attempt to compare number < table"),
        ("[for {n} in S[1:2]\nif n\n=> select(1, {},\n@)]", "attempt to index number with 'n'"),
        ("[for v in S[1:2]\nif v\n=> select(1, nothing.x,\n@)]", "attempt to index nil with 'x'"),
        ("[for v in S[1:2]\nif v\n=> select(1, nil,\n@)]", "L3i comprehension projection produced nil"),
        ("first[for v in S[1:2]\nif not v\n=> select(1, {},\n@)]", "JSL first reducer received no elements"),
        ("sum[for v in S[1:2]\nif v\n=> select(1, {},\n@)]", "attempt to perform arithmetic (add) on number and table"),
        ("into(nothing)[for v in S[1:2]\nif v\n=> select(1, {},\n@)]", "JSL sink destination must be a table"),
    ];
    let runtime = Runtime::new().unwrap();
    let raised = |text: &str| {
        let source = format!(
            "return function() local nothing, numbers, bytes = nil, {{1, 2}}, buffer.fromstring(\"\\1\\2\")\n{text}\nreturn \"\" end"
        );
        let function = runtime.load_function(&source).unwrap();
        function.invoke::<String, _>(&runtime.stack(), ()).expect_err(text).to_string()
    };
    for (fault, message) in FAULTS {
        for at in 0..6 {
            for walked in ["numbers", "bytes"] {
                let nest = |levels: &[&str]| {
                    levels.iter().rev().fold("1".to_owned(), |inside, level| level.replace('@', &inside))
                };
                let mut levels = [SOUND; 6];
                levels[at] = fault;
                let nested = raised(&format!("local _ = {}", nest(&levels)).replace('S', walked));
                let alone = raised(
                    &format!(
                        "{}local _ = {}",
                        "\n".repeat(3 * at),
                        fault.replace('@', &format!("{}1", "\n".repeat(3 * (5 - at))))
                    )
                    .replace('S', walked),
                );
                assert!(nested.contains(message), "{fault}: {nested}");
                assert_eq!(nested, alone, "{fault} at level {at} over {walked}");
            }
        }
    }
}

#[test]
fn line_breaks_do_not_change_what_a_body_compiles_to() {
    use l3i::source::{CompileOptions, compile};
    // A slice's body is written twice, and what its second copy calls is given its own line back:
    // not at the cost of a fast call, an inlined function or a type that native code goes by.
    // Every function begins on the first line, which is the only one the bytecode then holds.
    let source = "local xs, floor = table.create(10, 1), math.floor \
        local function typed(x: number): vector for i = 1, 2 do x += i end return vector.create(x, x, x) end \
        local function small(x) return x + 1 end \
        local held = function(x) for i = 1, 2 do x += i end return x end \
        return function(given) return sum[for x in xs[1:10]
            if x > 0 =>
            (typed(x) * 2 + typed(x)).x +
            small(x) + small(small(x)) +
            floor(x) + math.floor(x) +
            held(x) + given(x) +
            (typed(x) * 3).y]
        end";
    for optimization_level in 0..3 {
        let options =
            CompileOptions { optimization_level, debug_level: 0, type_info_level: 1, ..CompileOptions::default() };
        let code = |source: &str| compile(source, &options).unwrap();
        assert!(code(source) == code(&source.replace('\n', " ")), "-O{optimization_level}");
    }
}

#[test]
fn a_call_in_a_loop_for_buffers_raises_at_its_own_line() {
    // The second copy of a body, where Luau would give a call the line of an earlier copy's last
    // read of what it calls. `error` raises at its caller's line, and Luau inlines nothing variadic.
    let raised = |declared: &str| {
        let source = format!(
            "local M = {{check = function(...) error('no', 2) end}} {declared}
            return function() return sum[for x in buffer.fromstring('\\1')[1:1] =>
                check(x) +
                x +
                (if x > 1 then check(x) else 1)]
            end"
        );
        let runtime = Runtime::new().unwrap();
        let function = runtime.load_function(&source).unwrap();
        function.invoke::<f64, _>(&runtime.stack(), ()).unwrap_err().to_string()
    };
    for declared in [
        "local check = M.check",
        "local check = function(x) return M.check(x) end check = M.check",
        "local {check} = M",
        "local N = M local check = N.check",
        "local N = M or math local check = N.check",
        "local function check(...) error('no', 2) end",
    ] {
        let error = raised(declared);
        assert!(error.contains(":3: no"), "{declared}: {error}");
    }
}
