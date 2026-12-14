//! Compares the surface lowering of two builds of l3i: what it writes, how long it takes, and how
//! fast what it writes runs. Copy this file into the other checkout, build it there with a target
//! directory of its own, and hand both programs to one of them:
//!
//! ```sh
//! CC=clang CXX=clang++ cargo build --release --example lowering_probe
//! systemd-run --user --scope -p MemoryMax=4G target/release/examples/lowering_probe diff BASE HEAD 20000
//! systemd-run --user --scope -p MemoryMax=4G target/release/examples/lowering_probe time BASE HEAD 20
//! systemd-run --user --scope -p MemoryMax=4G target/release/examples/lowering_probe run BASE HEAD 20
//! systemd-run --user --scope -p MemoryMax=4G target/release/examples/lowering_probe native BASE HEAD 20
//! ```
//!
//! `native` runs what `run` does as native code, and takes builds with `--features jit`.
//!
//! `BASE` and `HEAD` are commands, so a wasm build is `"node probe.js"`; the comparing one is always
//! native. Cap the memory: before the bound of `benches/wasm-stack.md`, nested slices doubled what
//! was written at every level. `time` and `run` alternate which of the two goes first, and report
//! the median change over the pairs, the quartiles around it, and the least and greatest of any
//! pair. Each run counts its least sample: anything else on the machine only adds. A last argument
//! keeps the cases whose name holds it, for more pairs of one in question. Two builds are compared
//! only over the same cases with the same source: anything else is an error.
//!
//! What `time` calls a snapshot is all of `lowering_snapshot`: parsing the source, lowering it, and
//! printing the result with its segments and sites. It is several times the lowering alone, whose
//! instructions `benches/wasm-stack.md` counts. Compiled is all of `compile`, Luau's compiler
//! included.

use std::fmt::Write as _;
use std::hint::black_box;
use std::process::{Command, ExitCode};
use std::time::Instant;

use l3i::Runtime;
use l3i::source::{CompileOptions, LoadScope, LoweringMode, compile, lowering_snapshot};
use l3i::value::Function;

const MODES: [(LoweringMode, &str); 4] = [
    (LoweringMode::Compile, "compile"),
    (LoweringMode::Analysis, "analysis"),
    (LoweringMode::AnalysisBuffers, "analysis_buffers"),
    (LoweringMode::Tooling, "tooling"),
];

fn nested(open: &str, close: &str, depth: usize) -> String {
    format!("return {}xs{}", open.repeat(depth), close.repeat(depth))
}

/// The shapes chosen by hand, each at depths that stay small where every level doubles.
fn chosen() -> Vec<(String, String)> {
    let mut cases = Vec::new();
    let mut add = |name: String, source: String| cases.push((name, source));
    for depth in [1, 2, 3, 4, 5, 6] {
        add(format!("slice projections {depth}"), nested("[for a in xs[1:2] => ", "]", depth));
        add(format!("slice sources {depth}"), nested("[for a in (", ")[1:2] => a]", depth));
        add(format!("alternating {depth}"), nested("[for a in xs[1:1] => [for b in (", ")[1:1] => b]]", depth));
        add(
            format!("alternating filters {depth}"),
            nested("[for a in xs[1:1] if [for b in (", ")[1:1] => b] => a]", depth),
        );
        add(format!("sink destinations {depth}"), nested("into(", ")[for a in xs => a]", depth));
    }
    for depth in [1, 32, 127, 128, 129, 200] {
        add(format!("same start {depth}"), format!("return xs{}", "[1:2]".repeat(depth)));
        add(format!("comprehensions {depth}"), nested("[for a in ", " => a]", depth));
        add(format!("comprehension bodies {depth}"), nested("[for a in xs => ", "]", depth));
        add(format!("patterns {depth}"), format!("local {}x{} = t", "{n: ".repeat(depth), "}".repeat(depth)));
        add(format!("functions {depth}"), nested("(function({n}) return ", " end)(t)", depth));
    }
    for (name, source) in [
        ("adjacent", "return [for a in xs[1:1][2:2] => a[1:1]][1:1], #xs[1:1], {xs[1:1], [for a in xs => a]}"),
        ("touching", "local{a}=t local{b}=[for{c}in{a}if{c}=>{c}]return[for x in xs=>x],sum[for x in xs=>x]"),
        ("words", "return[for a in xs if not{b}=>a]and[for a in xs=>a]or{c}"),
        ("empty ranges", "local a = [for x in => ] local b = xs[:] local c = into()[for in xs if => x]"),
        ("empty bounds", "for x in xs[1:] do end for x in xs[:1] do end return [for x in xs[:] => x]"),
        ("over", "return [for a in xs => [for b in ys[1:2] => [for {c, d: {e}} in zs if e => xs[1:2][c:d]]]]"),
        ("comments", "return --[[a]] [for --b\n x in --[[c]] xs[1:2] --d\n if x --e\n => x --f\n ]"),
        ("sink parts", "into(ts[1:1][1], \"u8\", #[for a in xs[1:1] => a])[for b in into({})[for c in xs => c] => b]"),
        ("loops", "for _, v in [for a in xs[1:2] => a][1:2] do for w in v[1:2] do f(w[1:1]) end end"),
        ("statements", "xs[1:2] f() [for a in xs => a] (g)() into(t)[for a in xs => a]"),
        ("leading sink", "into(t)[for a in xs => a]"),
        ("leading buffer sink", "into(buf, \"u8\", #[for a in xs[1:2] => a])[for a in xs => a]"),
        ("leading slice", "xs[1:2][1:1]:f()"),
        ("leading parenthesis", "(f)() return xs[1:2]"),
        ("default, parenthesis", "local a = b ?? 1 (f)() local c = b ?? {} -- why\n(g)()"),
        ("key comments", "return keyed[for a in xs => --[[a]] #(keyed[for b in xs[1:2] => --[[b]] b, b]), --[[c]] a]"),
        ("sink comments", "f(into(--[[a]] t[1:2], --[[b]] \"u8\", --[[c]] #(--[[d]] t))[for a in xs => a])"),
    ] {
        add(name.to_owned(), source.to_owned());
    }
    cases.extend(workloads().into_iter().map(|(name, source)| (name.to_owned(), source)));
    cases
}

/// xorshift: the same programs from the same number, in any build.
struct Random(u32);

impl Random {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 % bound
    }

    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.below(u32::try_from(from.len()).unwrap()) as usize]
    }

    /// An expression with `a` and `b` standing where the shape says, and nothing doubling deep.
    fn expression(&mut self, depth: u32) -> String {
        if depth == 0 {
            return self.pick(&["t", "x", "1", "f(x)", "x.y", "(x)", "#t", "\"s\"", "buf", "y", "", "{x}"]).to_owned();
        }
        let (left, right) = (depth - 1 - self.below(2).min(depth - 1), depth - 1 - self.below(3).min(depth - 1));
        let (a, b) = (self.expression(left), self.expression(right));
        let shape = self.pick(&[
            "[for x in A => B]",
            "#[for x in A if B => x]",
            "sum[for x in A => B]",
            "first[for x in A => B]",
            "any[for x in A[1:2] => B]",
            "keyed[for x in A => x, B]",
            "A[1:B]",
            "A[B:2]",
            "[for {k, v} in A => B]",
            "[for {k: {v}} in A[1:2] if B => v]",
            "[for x in A for y in B => x]",
            "[for x in range(1, A) => B]",
            "[for i, x in enumerate(A) => B]",
            "[for x, y in zipShortest(A, B) => x]",
            "[for x in A[1:2] => B]",
            "[for x in A[1:B, \"u8\"] => x]",
            "into(A)[for x in B => x]",
            "(into(buf, \"u8\", A)[for x in B => x])",
            "f(A, B)",
            "{A, k = B}",
            "(A + B)",
            "[for x in A => B -- c\n]",
            "keyed[for x in A => --[[c]] B, --[[d]] x]",
            "(into(--[[c]] A, \"u8\", B --[[d]])[for x in t => x])",
            "(A ?? 1)",
            "(A ?? B)",
            "A?.y",
            "function({n}) local {a, b: {c}} = A return B end",
            "function() match A when 1 then return B else return end end",
        ]);
        shape.replace('A', "\0").replace('B', &b).replace('\0', &a)
    }

    /// A few statements, a third of them cut short at either end: half-written source.
    fn program(&mut self) -> String {
        let mut source = String::new();
        for _ in 0..=self.below(3) {
            let depth = 1 + self.below(5);
            let value = self.expression(depth);
            let shape = self.pick(&[
                "local r = A",
                "local {a, b: {c}} = A",
                "local{a}=A",
                "for x in A[1:2] do print(x) end",
                "local function g({a, b}) return A end",
                "into(t)[for x in A => x]",
                "return A",
                "return[for x in A=>x]",
                "x = A local {d} = y",
                "x = A ?? 1 (f)(A)",
                "(f)(A)",
                "x ??= A",
                "local v = A else return end",
                "print(A)",
            ]);
            source.push_str(&shape.replace('A', &value));
            source.push_str(self.pick(&["\n", " ", "", ";"]));
        }
        let size = u32::try_from(source.len()).unwrap();
        match self.below(6) {
            0 => source.truncate(self.below(size) as usize),
            1 => drop(source.drain(..self.below(size) as usize)),
            _ => {}
        }
        source
    }
}

fn cases(random: u32) -> impl Iterator<Item = (String, String)> {
    chosen().into_iter().chain((1..=random).map(|seed| {
        // The first numbers out of nearby seeds are alike.
        let mut state = Random(seed.wrapping_mul(0x9E37_79B9) | 1);
        for _ in 0..4 {
            state.below(1);
        }
        (format!("random {seed}"), state.program())
    }))
}

fn digest(text: &str) -> u64 {
    text.bytes().fold(0xCBF2_9CE4_8422_2325, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3))
}

/// What is timed: source to lower, by what dominates it.
fn workloads() -> Vec<(&'static str, String)> {
    let lines = |count: usize, line: &dyn Fn(usize) -> String| (0..count).map(line).collect::<Vec<_>>().join("\n");
    let ordinary = |count: usize| {
        lines(count, &|k| {
            format!(
                "local function f{k}(a, b)\n  local c = a.x + b[{k}] * 2\n  return if c > {k} then g(a, c) else b\nend"
            )
        })
    };
    vec![
        ("ordinary source", ordinary(300)),
        ("one comprehension", format!("{}\nreturn [for x in xs => x]", ordinary(300))),
        ("one slice", format!("{}\nreturn xs[1:2]", ordinary(300))),
        ("nested 2", format!("{}\n{}", ordinary(20), nested("[for a in ", " => a]", 2))),
        ("nested 32", format!("{}\n{}", ordinary(20), nested("[for a in ", " => a]", 32))),
        ("nested 128", format!("{}\n{}", ordinary(20), nested("[for a in ", " => a]", 128))),
        ("siblings", lines(400, &|k| format!("local v{} = [for x in xs if x > {k} => x * {k}]", k % 100))),
        ("sibling slices", lines(400, &|k| format!("f(xs[{k}:{}])", k + 9))),
        (
            "many holes",
            lines(200, &|k| format!("f([for x in [for y in ys => y + {k}] if any[for z in x => z] => xs[1:x]])")),
        ),
        (
            "holes in one range",
            format!("return [for x in xs => {{{}}}]", lines(400, &|k| format!("[for y in x => y + {k}],"))),
        ),
        ("slice chain 32", lines(8, &|_| format!("f(xs{})", "[1:2]".repeat(32)))),
        ("slice chain 128", lines(2, &|_| format!("f(xs{})", "[1:2]".repeat(128)))),
        (
            "wide patterns",
            lines(40, &|_| {
                format!("do local {{{}}} = t end", (0..100).map(|k| format!("a{k}")).collect::<Vec<_>>().join(", "))
            }),
        ),
        (
            "slice nesting 3",
            lines(50, &|_| format!("f({})", &nested("[for a in xs[1:2] => ", "]", 3)["return ".len()..])),
        ),
        // Clauses that nest no deeper than Luau parses.
        (
            "slice, filters, generators",
            lines(20, &|_| format!("f(#[for a in xs[1:2]{}{} => a])", " if a".repeat(60), " for b in a".repeat(30))),
        ),
        (
            "commented",
            lines(100, &|k| {
                format!("local v{k} = [for --[[a]] x in xs --[[b]] if x --[[c]] => --[[d]] #[for --[[e]] y in x => y]]")
            }),
        ),
    ]
}

/// What is run: each a chunk returning a function of no arguments that returns a number. The
/// levels walk 4 elements but one, which walks `large`.
fn programs() -> Vec<(String, String)> {
    let mut programs = Vec::new();
    for (kind, source) in [("table", "numbers"), ("buffer", "bytes")] {
        let level = |last: usize, inside: &str, k: usize| format!("sum[for v{k} in {source}[1:{last}] => {inside}]");
        for depth in [1, 3, 4, 5, 6] {
            for large in [1, depth] {
                let body = (1..=depth).map(|k| format!("v{k}")).collect::<Vec<_>>().join(" + ");
                let size = if depth == 1 { 100_000 } else { 100_000 >> (2 * (depth - 1)) };
                let text =
                    (1..=depth).rev().fold(body, |inside, k| level(if k == large { size } else { 4 }, &inside, k));
                let place = if depth == 1 {
                    ""
                } else if large == 1 {
                    ", long outside"
                } else {
                    ", long inside"
                };
                programs.push((format!("{kind} {depth} deep{place}"), text));
                if depth == 1 {
                    break;
                }
            }
        }
        let long = format!("{source}[1:50000]");
        let quick = |reducer: &str, last: &str| {
            format!(
                "#[for a in {long} if {reducer}[for b in {source}[1:4] => {reducer}[for c in {source}[1:4] => \
                 {reducer}[for d in {source}[1:4] => a + b + c + d {last}]]] => a]"
            )
        };
        programs.push((format!("{kind} 4 deep, any"), quick("any", "> 0")));
        programs.push((format!("{kind} 4 deep, all"), quick("all", "< 0")));
        programs.push((
            format!("{kind} 4 deep, first"),
            format!(
                "sum[for a in {long} => first[for b in {source}[1:4] => first[for c in {source}[1:4] => \
                 first[for d in {source}[1:4] => a + b + c + d]]]]"
            ),
        ));
        programs.push((
            format!("{kind} 4 deep, outermost all rejected"),
            format!(
                "#[for a in {source}[1:100000] if a > 1 => sum[for b in {source}[1:4] => sum[for c in {source}[1:4] => \
                 sum[for d in {source}[1:4] => a + b + c + d]]]]"
            ),
        ));
        programs.push((
            format!("{kind} large, small projection of 3"),
            format!("#[for a in {long} => sum[for b in {source}[1:1] => sum[for c in {source}[1:1] => sum[for d in {source}[1:1] => d]]]]"),
        ));
    }
    let setup = "local numbers, bytes = table.create(100000, 1), buffer.create(100000)\nbuffer.fill(bytes, 0, 1)\n";
    programs.into_iter().map(|(name, text)| (name, format!("{setup}return function() return {text} end"))).collect()
}

/// The least of some samples, each of enough calls to take about two milliseconds.
fn least(mut call: impl FnMut()) -> f64 {
    let start = Instant::now();
    let mut warm = 0_u32;
    while warm < 3 || start.elapsed().as_millis() < 60 {
        call();
        warm += 1;
    }
    let calls = (f64::from(warm) * 2.0 / (start.elapsed().as_secs_f64() * 1000.0)).ceil().max(1.0);
    (0..15)
        .map(|_| {
            let start = Instant::now();
            let mut left = calls;
            while left > 0.0 {
                call();
                left -= 1.0;
            }
            start.elapsed().as_secs_f64() * 1000.0 / calls
        })
        .fold(f64::INFINITY, f64::min)
}

/// What lies `quarters` of the way up the values.
fn quartile(values: impl Iterator<Item = f64>, quarters: usize) -> f64 {
    let mut values: Vec<f64> = values.collect();
    values.sort_by(f64::total_cmp);
    values[(values.len() - 1) * quarters / 4]
}

fn one(action: &str, rest: &[String]) {
    match action {
        "digests" => {
            for (name, source) in cases(rest[0].parse().unwrap()) {
                let mut line = name;
                for (mode, _) in MODES {
                    // A refusal is told apart from every text, and by what it says.
                    let (what, text) = match lowering_snapshot(&source, mode) {
                        Ok(text) => (format!("{} bytes", text.len()), text),
                        Err(error) => ("refused".to_owned(), error.to_string()),
                    };
                    write!(line, "\t{what}:{:016x}", digest(&text)).unwrap();
                }
                println!("{line}");
            }
        }
        "show" => {
            let random = rest[0].strip_prefix("random ").map_or(0, |seed| seed.parse().unwrap());
            let (_, source) = cases(random).find(|(name, _)| *name == rest[0]).expect("no such case");
            let mode = MODES.iter().find(|(_, name)| *name == rest[1]).expect("no such mode").0;
            println!("{source}\n--lowers to\n{}", lowering_snapshot(&source, mode).unwrap());
        }
        "times" => {
            let options = CompileOptions::default();
            for (name, source) in workloads().into_iter().filter(|(name, _)| name.contains(&rest[0])) {
                for (mode, label) in [MODES[0], MODES[3]] {
                    let time = least(|| drop(black_box(lowering_snapshot(&source, mode).unwrap())));
                    println!("{name}, {label} snapshot\t{:016x}\t{time}", digest(&source));
                }
                // Luau takes seconds to compile the deepest functions in functions.
                if name.starts_with("slice chain") || name == "nested 128" {
                    continue;
                }
                let time = least(|| drop(black_box(compile(&source, &options).unwrap())));
                println!("{name}, compiled\t{:016x}\t{time}", digest(&source));
            }
        }
        "runs" | "natives" => {
            let (runtime, directive) = if action == "runs" { (Runtime::new().unwrap(), "") } else { native() };
            runtime.sandbox_luau().unwrap(); // As scripts run: native code takes the fast calls then.
            for (name, source) in programs().into_iter().filter(|(name, _)| name.contains(&rest[0])) {
                // Not `load_function`, whose chunk is never native.
                let chunk = runtime
                    .stack()
                    .load_source("=probe", &format!("{directive}{source}"), &runtime.compile_options())
                    .unwrap();
                let function = chunk.invoke::<Function, _>(&runtime.stack(), ()).unwrap();
                let stack = runtime.stack();
                let call = || function.invoke::<f64, _>(&stack, ()).unwrap();
                let (result, time) = (call(), least(|| _ = black_box(call())));
                println!("{name} = {result}\t{:016x}\t{time}", digest(&source));
            }
        }
        _ => panic!("diff, time, run or native, and two commands"),
    }
}

/// A runtime that compiles what asks for it to native code, and how a chunk asks.
#[cfg(feature = "jit")]
fn native() -> (Runtime, &'static str) {
    let options = l3i::native_code::NativeCodeOptions::default();
    let runtime = Runtime::builder().native_code(options).build().unwrap();
    assert!(runtime.native_code().unwrap().is_available(), "no native code here");
    (runtime, "--!native\n")
}

#[cfg(not(feature = "jit"))]
fn native() -> (Runtime, &'static str) {
    panic!("native code takes a build with --features jit")
}

fn output(command: &str, arguments: &[&str]) -> Vec<(String, String)> {
    let mut words = command.split_whitespace();
    let got = Command::new(words.next().expect("a command")).args(words).args(arguments).output().unwrap();
    assert!(got.status.success(), "{command}: {}\n{}", got.status, String::from_utf8_lossy(&got.stderr));
    let text = String::from_utf8(got.stdout).unwrap();
    text.lines().map(|line| line.split_once('\t').unwrap()).map(|(a, b)| (a.to_owned(), b.to_owned())).collect()
}

fn diff(base: &str, head: &str, random: &str) -> bool {
    let (left, right) = (output(base, &["digests", random]), output(head, &["digests", random]));
    assert_eq!(left.len(), right.len(), "the two builds lowered different cases");
    assert!(!left.is_empty(), "nothing was compared");
    let (mut differing, mut refused) = (0, 0);
    for ((name, before), (same, after)) in left.iter().zip(&right) {
        assert_eq!(name, same, "the two builds lowered different cases");
        let (before, after): (Vec<_>, Vec<_>) = (before.split('\t').collect(), after.split('\t').collect());
        assert!(before.len() == MODES.len() && after.len() == MODES.len(), "{name}: not every mode was lowered");
        for (((_, mode), before), after) in MODES.iter().zip(before).zip(after) {
            refused += usize::from(before.starts_with("refused"));
            if before != after {
                differing += 1;
                let what = |text: &str| text.split(':').next().unwrap().to_owned();
                println!("{name}\t{mode}\t{}, then {}", what(before), what(after));
            }
        }
    }
    println!("{} sources in {} modes: {differing} differ; {refused} refused before", left.len(), MODES.len());
    differing == 0
}

fn paired(action: &str, base: &str, head: &str, pairs: usize, only: &str) {
    let mut names = Vec::new();
    let mut measured: Vec<Vec<(f64, f64)>> = Vec::new();
    for pair in 0..pairs {
        let (first, second) = if pair % 2 == 0 { (base, head) } else { (head, base) };
        let (first, second) = (output(first, &[action, only]), output(second, &[action, only]));
        let (before, after) = if pair % 2 == 0 { (first, second) } else { (second, first) };
        if pair == 0 {
            names.extend(before.iter().map(|(name, _)| name.clone()));
            measured.resize(names.len(), Vec::new());
            assert!(!names.is_empty(), "nothing was measured");
        }
        assert!(before.len() == names.len() && after.len() == names.len(), "pair {pair}: a case is missing");
        for (k, ((name, before), (same, after))) in before.into_iter().zip(after).enumerate() {
            // A program's name holds what it returned: the two must agree on that too.
            assert!(name == names[k] && same == names[k], "pair {pair}: {name} against {same}, after {}", names[k]);
            let ((source, before), (other, after)) =
                (before.split_once('\t').unwrap(), after.split_once('\t').unwrap());
            assert_eq!(source, other, "{name}: the two builds measured different sources");
            measured[k].push((before.parse().unwrap(), after.parse().unwrap()));
        }
    }
    println!("| Case | Before, ms | After, ms | Change | Quartiles | Extremes |\n|---|---:|---:|---:|---:|---:|");
    for (name, runs) in names.iter().zip(&measured) {
        let change = |quarters| quartile(runs.iter().map(|(before, after)| (after / before - 1.0) * 100.0), quarters);
        println!(
            "| {name} | {:.4} | {:.4} | {:+.1}% | {:+.1} to {:+.1} | {:+.1} to {:+.1} |",
            quartile(runs.iter().map(|run| run.0), 2),
            quartile(runs.iter().map(|run| run.1), 2),
            change(2),
            change(1),
            change(3),
            change(0),
            change(4),
        );
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match words[..] {
        ["diff", base, head, random] => {
            return if diff(base, head, random) { ExitCode::SUCCESS } else { ExitCode::FAILURE };
        }
        ["time", base, head, pairs, ref only @ ..] => {
            paired("times", base, head, pairs.parse().unwrap(), &only.join(" "));
        }
        ["run", base, head, pairs, ref only @ ..] => {
            paired("runs", base, head, pairs.parse().unwrap(), &only.join(" "));
        }
        ["native", base, head, pairs, ref only @ ..] => {
            paired("natives", base, head, pairs.parse().unwrap(), &only.join(" "));
        }
        [action, ..] => one(action, &arguments[1..]),
        [] => panic!("diff, time, run or native, and two commands"),
    }
    ExitCode::SUCCESS
}
