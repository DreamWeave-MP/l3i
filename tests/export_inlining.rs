//! A private spike of cross-module inlining (see `benches/export-inlining.md`): an importer is
//! compiled with its modules' constants and small functions copied into it. Nothing here is API.

use l3i::Runtime;
use l3i::extension::{NativeCodePolicy, RuntimePlan, RuntimePolicy};
use l3i::native_code::NativeCodeMode;
use l3i::source::CompileOptions;
use l3i::source::LoadScope;
use l3i::value::Function;

/// `summarize(source)` lists what of a module may be copied; `rewrite(source, summaries)` copies it.
const SPIKE: &str = r#"
local BUILTINS = { buffer = true, vector = true, math = true, bit32 = true, string = true, table = true, type = true, typeof = true, select = true, debug = true }
local LIMIT = 80 -- Nodes in a function's body.

local function offsets(source)
    local starts = { 1 }
    for at in string.gmatch(source, "()\n") do table.insert(starts, at + 1) end
    return function(line, column) return starts[line] + column - 1 end
end
local function walk(node, visit, seen)
    seen = seen or {}
    if type(node) ~= "table" or seen[node] then return end
    seen[node] = true
    if node.kind and visit(node) == false then return end
    for key, child in node do
        if type(child) == "table" and key ~= "local" then walk(child, visit, seen) end
    end
end
local LITERAL = { ExprConstantNumber = true, ExprConstantString = true, ExprConstantBool = true }

local function summarize(source)
    local tree, at = luau.parse(source), offsets(source)
    local text = function(n) return string.sub(source, at(n.line, n.column), at(n.endLine, n.endColumn)) end
    local out, known, order = { constants = {}, functions = {}, order = {} }, {}, {}
    if #tree.errors > 0 then return out end
    for _, stat in tree.root.body do
        if stat.kind == "StatLocal" and stat.isExported and stat.isConst and #stat.vars == 1 and #stat.values == 1 then
            local value = stat.values[1]
            local negative = value.kind == "ExprUnary" and value.op == "-" and value.expr.kind == "ExprConstantNumber"
            if LITERAL[value.kind] or negative then
                out.constants[stat.vars[1].name] = "(" .. text(value) .. ")"
                known[stat.vars[1]] = true
            end
        elseif stat.kind == "StatLocalFunction" and stat.isExported and not stat.func.vararg then
            local inside, nodes, fits = {}, 0, true
            -- Declarations first: a local is known wherever it is used.
            walk(stat.func, function(n) if n.kind == "Local" then inside[n] = true end end)
            local needs, refs, callees = {}, {}, {}
            walk(stat.func.body, function(n)
                nodes += 1
                if n.kind == "ExprCall" then callees[n.func] = true end
                if n.kind == "ExprLocal" and not inside[n["local"]] then
                    local name = n["local"].name
                    if known[n["local"]] then
                        table.insert(refs, { at(n.line, n.column), at(n.endLine, n.endColumn), name, callees[n] })
                        if callees[n] then needs[name] = true end
                    else fits = false end
                elseif n.kind == "ExprGlobal" and not BUILTINS[n.name] then fits = false
                elseif n.kind == "ExprFunction" or n.kind == "ExprVarargs" then fits = false end
            end)
            if fits and nodes <= LIMIT then
                known[stat.name] = true
                local start = string.find(source, "(", at(stat.func.line, stat.func.column), true)
                table.sort(refs, function(a, b) return a[1] > b[1] end)
                out.functions[stat.name.name] = { text = string.sub(source, start, at(stat.func.endLine, stat.func.endColumn)), start = start, refs = refs, needs = needs }
                table.insert(out.order, stat.name.name)
            end
        end
    end
    return out
end

local function rewrite(source, summaries)
    local tree, at = luau.parse(source), offsets(source)
    local modules, edits = {}, {}
    for _, stat in tree.root.body do
        local call = stat.kind == "StatLocal" and #stat.vars == 1 and #stat.values == 1 and stat.values[1]
        if call and call.kind == "ExprCall" and call.func.kind == "ExprGlobal" and call.func.name == "require" and #call.args == 1 then
            local summary = summaries[call.args[1].value]
            if summary then modules[stat.vars[1]] = { summary = summary, used = {}, stat = stat, name = stat.vars[1].name } end
        end
    end
    local function module(n) return n.kind == "ExprIndexName" and n.op == "." and n.expr.kind == "ExprLocal" and modules[n.expr["local"]] end
    local targets = {}
    walk(tree.root, function(n)
        if n.kind == "StatAssign" or n.kind == "StatCompoundAssign" then
            for _, target in n.vars or { n.var } do
                targets[target] = true
                if target.kind == "ExprLocal" then modules[target["local"]] = nil end
            end
        end
    end)
    local function replace(n, text)
        table.insert(edits, { from = at(n.line, n.column), to = at(n.endLine, n.endColumn), text = text })
    end
    walk(tree.root, function(n)
        local m = n.kind == "ExprCall" and module(n.func)
        if m and m.summary.functions[n.func.index] then
            m.used[n.func.index] = true
            replace(n.func, `__x_{m.name}_{n.func.index}`)
            return
        end
        m = module(n)
        if m and not targets[n] and m.summary.constants[n.index] then replace(n, m.summary.constants[n.index]) end
    end)
    for _, m in modules do
        -- A copy that a copy calls comes first: exports are in order, so needs are known backwards.
        local wanted = table.clone(m.used)
        for i = #m.summary.order, 1, -1 do
            local f = m.summary.order[i]
            if wanted[f] then for need in m.summary.functions[f].needs do wanted[need] = true end end
        end
        local text = ""
        for _, f in m.summary.order do
            if not wanted[f] then continue end
            local fn = m.summary.functions[f]
            local body = fn.text
            for _, ref in fn.refs do
                local name = ref[3]
                local replacement = m.summary.constants[name] or (if ref[4] then `__x_{m.name}_{name}` else `{m.name}.{name}`)
                body = string.sub(body, 1, ref[1] - fn.start) .. replacement .. string.sub(body, ref[2] - fn.start + 2)
            end
            text ..= ` local function __x_{m.name}_{f}{body}`
        end
        local after = at(m.stat.endLine, m.stat.endColumn)
        if text ~= "" then table.insert(edits, { from = after + 1, to = after, text = text }) end
    end
    table.sort(edits, function(a, b) return a.from > b.from end)
    for _, edit in edits do
        source = string.sub(source, 1, edit.from - 1) .. edit.text .. string.sub(source, edit.to + 1)
    end
    return source
end
return function(main, reader) return rewrite(main, {reader = summarize(reader)}) end
"#;

pub(crate) const READER: &str = "--!native
--!optimize 2
export const STRIDE = 12
export const LIMIT = 4096
export const SCALE = 0.5
export function u16(b: buffer, cursor: number): (number, number) return buffer.readu16(b, cursor), cursor + 2 end
export function skip(cursor: number, n: number): number return cursor + n end
export function vertexAt(b: buffer, i: number): vector
  local o = i * STRIDE
  return vector.create(buffer.readf32(b, o), buffer.readf32(b, o + 4), buffer.readf32(b, o + 8))
end
export function doubled(n: number): number return skip(n, n) end
";

pub(crate) const MAIN: &str = r#"--!native
--!optimize 2
local R = require("reader")
local bench = {}
function bench.cursor(b: buffer, n: number): number
  local cursor, total = 0, 0
  for _ = 1, n do
    local v
    v, cursor = R.u16(b, cursor)
    cursor = R.skip(cursor, 2)
    total += v
    if cursor > 4000 then cursor = 0 end
  end
  return total
end
function bench.vertex(b: buffer, n: number): number
  local total = vector.zero
  for i = 1, n do total += R.vertexAt(b, i % 300) end
  return total.x
end
function bench.constants(b: buffer, n: number): number
  local total = 0
  for i = 1, n do total += (i * R.STRIDE % R.LIMIT) * R.SCALE end
  return total
end
function bench.doubled(b: buffer, n: number): number
  local total = 0
  for i = 1, n do total += R.doubled(i) end
  return total
end
return bench
"#;

pub(crate) fn same_file() -> String {
    let local = READER
        .replace("--!native\n--!optimize 2\n", "")
        .replace("export function", "local function")
        .replace("export const", "local");
    MAIN.replace("local R = require(\"reader\")\n", &local).replace("R.", "")
}

fn rewritten_source(main: &str, reader: &str) -> String {
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(l3i::syntax::SyntaxExtension)
        .finalize()
        .unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let rewrite = runtime.eval::<Function>(SPIKE).unwrap();
    rewrite.invoke(&runtime.stack(), (main, reader)).unwrap()
}

pub(crate) fn rewritten() -> String {
    rewritten_source(MAIN, READER)
}

/// Runs `bench[name]` of `main` `runs` times; the best time in nanoseconds per iteration, and the result.
fn measure(main: &str, name: &str, native: bool, n: u32) -> (f64, f64) {
    let mode = if native { NativeCodeMode::Eager } else { NativeCodeMode::Off };
    // Counters would slow a measurement.
    let counted = native && n <= 1000;
    let native_code = NativeCodePolicy { mode, record_counters: counted, ..NativeCodePolicy::default() };
    let policy = RuntimePolicy::new().native_code(native_code);
    let runtime = Runtime::from_plan(&RuntimePlan::builder().policy(policy).finalize().unwrap()).unwrap();
    // Fast paths need a safe environment, and imports resolve at load: sandbox, then load.
    runtime.sandbox_globals().unwrap();
    let stack = runtime.stack();
    let reader = stack.load_source("=reader", READER, &CompileOptions::default()).unwrap();
    let loader = stack
        .load_source(
            "=loader",
            "local read = ... local m return function() m = m or read() return m end",
            &CompileOptions::default(),
        )
        .unwrap()
        .invoke::<Function, _>(&stack, (&reader,))
        .unwrap();
    let main = main.replacen("--!optimize 2\n", "--!optimize 2\nlocal require = ...\n", 1);
    let chunk = stack.load_source("=main", &main, &CompileOptions::default()).unwrap();
    let timer = stack.load_source("=timer",
        "local chunk, loader, name, n = ... local data = buffer.create(8192) for i = 0, 8188, 4 do buffer.writef32(data, i, i % 97) end
         local run, best, result = chunk(loader)[name], math.huge, 0 run(data, 100)
         for _ = 1, 7 do local t = os.clock() result = run(data, n) best = math.min(best, os.clock() - t) end return best, result",
        &CompileOptions::default()).unwrap();
    let (best, result) = timer.invoke::<(f64, f64), _>(&stack, (&chunk, &loader, name, n)).unwrap();
    if counted {
        let generator = runtime.native_code().unwrap();
        assert!(generator.is_available(), "this platform has no Luau code generator");
        assert!(generator.execution_stats(&stack).regular_blocks_executed > 0, "{name} did not run natively");
    }
    (best * 1e9 / f64::from(n), result)
}

#[test]
fn a_copy_can_expose_its_own_identity() {
    let runtime = Runtime::new().unwrap();
    let source = "export function identity() return debug.info(1, 'f') end";
    let module = {
        let stack = runtime.stack();
        stack.load_source("=module", source, &CompileOptions::default()).unwrap()
    };
    let stack = runtime.stack();
    let original = module.invoke::<l3i::value::Table, _>(&stack, ()).unwrap();
    let inspect = stack.load_source("=inspect",
        "local M = ... local function copy() return debug.info(1, 'f') end return M.identity() == M.identity and copy() ~= M.identity", &CompileOptions::default()).unwrap();
    assert!(inspect.invoke::<bool, _>(&stack, (&original,)).unwrap());
}

#[test]
fn copying_preserves_callback_and_metamethod_effects() {
    let reader = "export function bump(t, callback) t.value += 1 return callback(t) + t.extra end\nexport function identity() return bump end";
    let main = "local R = require('reader') local original = R.bump return function(t, cb) return R.bump(t, cb), if original == R.identity() then original else nil end";
    let copy = rewritten_source(main, reader);
    assert!(copy.contains("__x_R_bump(t, cb)") && copy.contains("original = R.bump"));
    let runtime = Runtime::new().unwrap();
    let exports = runtime.eval::<l3i::value::Table>(reader).unwrap();
    let stack = runtime.stack();
    let options = CompileOptions::default();
    let get = stack
        .load_source("=loader", "local m = ... return function() return m end", &options)
        .unwrap()
        .invoke::<Function, _>(&stack, (&exports,))
        .unwrap();
    for source in [main, &copy] {
        let run = stack
            .load_source("=main", &format!("local require = ... {source}"), &options)
            .unwrap()
            .invoke::<Function, _>(&stack, (&get,))
            .unwrap();
        let observe = stack.load_source("=observe", "local run, m = ... local calls = 0 local t = setmetatable({ value = 0 }, {__index = function() calls += 1 return 7 end}) local n, f = run(t, function(obj) calls += 1 return obj.value end) return n, f == m.bump, t.value + calls", &options).unwrap();
        assert_eq!(observe.invoke::<(i32, bool, i32), _>(&stack, (&run, &exports)).unwrap(), (8, true, 3));
    }
}

#[test]
fn results_are_the_same_with_and_without() {
    let on = rewritten();
    assert!(on.contains("__x_R_u16(b, cursor)") && on.contains("(12)"), "{on}");
    // Every member was copied: nothing is read from the module.
    assert!(!on.contains(" R.") && !on.contains("(R."), "{on}");
    for name in ["cursor", "vertex", "constants", "doubled"] {
        for native in [false, true] {
            let results: Vec<f64> =
                [MAIN, &on, &same_file()].iter().map(|main| measure(main, name, native, 1000).1).collect();
            assert!(results[0] == results[1] && results[1] == results[2], "{name}: {results:?}");
        }
    }
}

#[test]
#[ignore = "a measurement"]
fn ratios() {
    let on = rewritten();
    println!("{on}");
    for native in [false, true] {
        for name in ["cursor", "vertex", "constants", "doubled"] {
            let times: Vec<f64> =
                [MAIN, &on, &same_file()].iter().map(|main| measure(main, name, native, 2_000_000).0).collect();
            println!(
                "RATIO {} {name}: cross {:.2} inlined {:.2} same file {:.2} ns",
                if native { "native" } else { "interp" },
                times[0],
                times[1],
                times[2]
            );
        }
    }
}

#[test]
fn a_copy_uses_the_loaded_instances_capture() {
    let runtime = Runtime::new().unwrap();
    let stack = runtime.stack();
    let options = CompileOptions::default();
    // Model the private loader result separately from the public export table.
    let factory = stack.load_source("=module", "local cell = {n = 0} local function add(k) cell.n += k return cell.n end return table.freeze({add = add}), cell", &options).unwrap();
    let importer = stack
        .load_source("=copy", "local cell = ... return function(k) cell.n += k return cell.n end", &options)
        .unwrap();
    for _ in 0..2 {
        let (exports, cell) = factory.invoke::<(l3i::value::Table, l3i::value::Table), _>(&stack, ()).unwrap();
        let original = exports.get::<Function>(&stack, "add").unwrap();
        let first = importer.invoke::<Function, _>(&stack, (&cell,)).unwrap();
        let second = importer.invoke::<Function, _>(&stack, (&cell,)).unwrap();
        for (f, expected) in [(&first, 1), (&original, 2), (&second, 3)] {
            assert_eq!(f.invoke::<i32, _>(&stack, (1,)).unwrap(), expected);
        }
    }
}

// The loop is the same in all four cases. Passing the annotated copy through
// an opaque identity function keeps the call boundary in the second case.
fn native_boundary(n: i32, counters: bool) {
    const BODY: &str = "(x: number): number return x * 3 + 1 end";
    for (case, setup, attribute, has_call, executes_native) in [
        ("original", "", "", true, true),
        ("local copy", "local target = keep(copy)", "", true, true),
        ("interpreted inline", "local target = copy", "", false, false),
        ("native inline", "local target = copy", "@native ", false, true),
    ] {
        let policy = RuntimePolicy::new().native_code(NativeCodePolicy {
            mode: NativeCodeMode::Annotated,
            record_counters: counters,
            ..NativeCodePolicy::default()
        });
        let runtime = Runtime::from_plan(&RuntimePlan::builder().policy(policy).finalize().unwrap()).unwrap();
        runtime.sandbox_globals().unwrap();
        let stack = runtime.stack();
        let options = CompileOptions { optimization_level: 2, type_info_level: 1, ..Default::default() };
        let reader = stack.load_source("=reader", &format!("--!native\nexport function step{BODY}"), &options).unwrap();
        let module = reader.invoke::<l3i::value::Table, _>(&stack, ()).unwrap();
        let keep = stack.load_source("=identity", "return ...", &options).unwrap();
        let callee = if setup.is_empty() { "M.step" } else { "target" };
        let copy = if setup.is_empty() { String::new() } else { format!("@native local function copy{BODY}") };
        let source = format!(
            "local M, keep = ... {copy} {setup}
             {attribute}local function run(n: number): number local sum = 0 for i = 1,n do sum += {callee}(i) end return sum end return run"
        );
        let listing = l3i::source::disassemble(&source, &options).unwrap();
        let body =
            listing.split_once("(run)").unwrap_or_else(|| panic!("{listing}")).1.split("Function ").next().unwrap();
        assert_eq!(body.contains("CALLFB ") || body.contains("CALL "), has_call, "{case}: {listing}");
        let main = stack.load_source("=caller", &source, &options).unwrap();
        let run = main.invoke::<Function, _>(&stack, (&module, &keep)).unwrap();
        let generator = runtime.native_code().unwrap();
        assert!(generator.is_available());
        let before = generator.execution_stats(&stack);
        let mut times = Vec::new();
        for _ in 0..9 {
            let start = std::time::Instant::now();
            let result = run.invoke::<f64, _>(&stack, (n,)).unwrap();
            times.push(start.elapsed().as_secs_f64() * 1e9 / f64::from(n));
            let n = f64::from(n);
            assert_eq!(result, 1.5 * n * (n + 1.0) + n);
        }
        if counters {
            assert_eq!(
                generator.execution_stats(&stack).regular_blocks_executed > before.regular_blocks_executed,
                executes_native,
                "{case}"
            );
        } else {
            times.sort_by(f64::total_cmp);
            println!("{case}: median {:.2} ns/iteration", times[4]);
        }
    }
}

#[test]
fn annotated_prototypes_and_inlined_loops() {
    native_boundary(1000, true);
}

#[test]
#[ignore = "a measurement"]
fn time_native_boundaries() {
    native_boundary(2_000_000, false);
}

#[test]
#[ignore = "a measurement"]
fn duplicate_copies() {
    let body = "(b, i) local o = i * 12 return vector.create(buffer.readf32(b, o), buffer.readf32(b, o + 4), buffer.readf32(b, o + 8)) end";
    let size = |text: &str| {
        l3i::source::compile(text, &CompileOptions { optimization_level: 2, ..Default::default() }).unwrap().len()
    };
    for copies in [0usize, 1, 2, 4, 8] {
        let text: Vec<String> = (0..copies).map(|k| format!("local function c{k}{body} ")).collect();
        let text = text.concat();
        let calls: Vec<String> = (0..8)
            .map(|k| {
                format!("t[{k}] = {}(b, {k}) ", if copies == 0 { "m".to_owned() } else { format!("c{}", k % copies) })
            })
            .collect();
        let calls = calls.concat();
        println!("COPIES {copies}: {} bytes with 8 calls", size(&format!("local t, b, m = ... {text}{calls}")));
        println!("COPIES {copies}: {} bytes without calls", size(&format!("local t, b, m = ... {text}")));
    }
}
