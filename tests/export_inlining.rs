//! A private spike of cross-module inlining (see `benches/export-inlining.md`): an importer is
//! compiled with its modules' constants and small functions copied into it. Nothing here is API.

use l3i::Runtime;
use l3i::extension::{NativeCodePolicy, RuntimePlan, RuntimePolicy};
use l3i::native_code::NativeCodeMode;
use l3i::source::CompileOptions;

/// `summarize(source)` lists what of a module may be copied; `rewrite(source, summaries)` copies it.
const SPIKE: &str = r#"
local BUILTINS = { buffer = true, vector = true, math = true, bit32 = true, string = true, table = true, type = true, typeof = true, select = true }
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

function summarize(source)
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
            local needs = {}
            walk(stat.func.body, function(n)
                nodes += 1
                if n.kind == "ExprLocal" and not inside[n["local"]] then
                    if known[n["local"]] then needs[n["local"].name] = true else fits = false end
                elseif n.kind == "ExprGlobal" and not BUILTINS[n.name] then fits = false
                elseif n.kind == "ExprFunction" or n.kind == "ExprVarargs" then fits = false end
            end)
            if fits and nodes <= LIMIT then
                known[stat.name] = true
                out.functions[stat.name.name] = { text = "(" .. string.match(text(stat.func), "%((.*)$"), needs = needs }
                table.insert(out.order, stat.name.name)
            end
        end
    end
    return out
end

function rewrite(source, summaries)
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
            local body = string.gsub(m.summary.functions[f].text, "%s*\n%s*", " ")
            for need in m.summary.functions[f].needs do
                local with = m.summary.constants[need] or `__x_{m.name}_{need}`
                body = string.gsub(body, `%f[%w_]{need}%f[^%w_]`, (string.gsub(with, "%%", "%%%%")))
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
"#;

const READER: &str = "--!native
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

const MAIN: &str = r#"--!native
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

fn same_file() -> String {
    let local = READER
        .replace("--!native\n--!optimize 2\n", "")
        .replace("export function", "local function")
        .replace("export const", "local");
    MAIN.replace("local R = require(\"reader\")\n", &local).replace("R.", "")
}

fn spike_runtime() -> Runtime {
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(l3i::syntax::SyntaxExtension)
        .finalize()
        .unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    runtime.exec(SPIKE).unwrap();
    runtime
}

fn rewritten() -> String {
    let runtime = spike_runtime();
    runtime.set_global("reader", &READER).unwrap();
    runtime.set_global("main", &MAIN).unwrap();
    runtime.eval::<String>("return rewrite(main, { reader = summarize(reader) })").unwrap()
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
    runtime.exec("local box = {} function put(k, v) box[k] = v end function get(k) return box[k] end function require(_) box.made = box.made or box.reader() return box.made end").unwrap();
    runtime.sandbox_globals().unwrap();
    let (reader, chunk) = {
        use l3i::source::LoadScope;
        let stack = runtime.stack();
        (
            stack.load_source("=reader", READER, &CompileOptions::default()).unwrap(),
            stack.load_source("=main", main, &CompileOptions::default()).unwrap(),
        )
    };
    let put = runtime.eval::<l3i::value::Function>("return put").unwrap();
    put.invoke::<(), _>(&runtime.stack(), ("reader", &reader)).unwrap();
    put.invoke::<(), _>(&runtime.stack(), ("main", &chunk)).unwrap();
    let run = format!(
        "local data = buffer.create(8192) for i = 0, 8188, 4 do buffer.writef32(data, i, i % 97) end \
         local run, best = get('main')().{name}, math.huge run(data, 100) \
         for _ = 1, 7 do local t = os.clock() local result = run(data, {n}) put('result', result) best = math.min(best, os.clock() - t) end return best"
    );
    let best = runtime.eval::<f64>(&run).unwrap();
    if counted {
        let generator = runtime.native_code().unwrap();
        assert!(generator.is_available(), "this platform has no Luau code generator");
        assert!(generator.execution_stats(&runtime.stack()).regular_blocks_executed > 0, "{name} did not run natively");
    }
    (best * 1e9 / f64::from(n), runtime.eval::<f64>("return get('result')").unwrap())
}

#[test]
fn a_copy_can_expose_its_own_identity() {
    use l3i::source::LoadScope;

    let runtime = Runtime::new().unwrap();
    let source = "export function identity() return debug.info(1, 'f') end";
    let module = {
        let stack = runtime.stack();
        stack.load_source("=module", source, &CompileOptions::default()).unwrap()
    };
    runtime.set_global("load_module", &module).unwrap();
    assert!(runtime.eval::<bool>("local M = load_module() return M.identity() == M.identity").unwrap());
    assert!(
        runtime
            .eval::<bool>(
                "local M = load_module() local function copy() return debug.info(1, 'f') end
             return copy() ~= M.identity"
            )
            .unwrap()
    );
}

#[test]
fn the_spike_excludes_direct_and_transitive_debug_access() {
    let runtime = spike_runtime();
    assert!(
        runtime
            .eval::<bool>("return summarize('export function double(x) return x * 2 end').functions.double ~= nil")
            .unwrap()
    );
    for body in [
        "return debug.info(1, 'f')",
        "local info = debug.info return info(1, 'f')",
        "local d = debug return d.traceback()",
    ] {
        let source = format!(
            "export function inspect() {body} end
             export function outer() return inspect() end"
        );
        runtime.set_global("source", &source.as_str()).unwrap();
        assert!(
            runtime.eval::<bool>("local summary = summarize(source) return next(summary.functions) == nil").unwrap(),
            "{source}"
        );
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

/// What both environments must agree on before the host gives the importer a module's summary: each
/// name that is copied is Luau's own in both, as the host saved it, and frozen if it is a library.
/// Equal to each other is not enough: the compiler computes `math.abs(-3)` from the name alone.
/// So is frozen by now: a library that was open when the host saved it may have been changed since.
const AGREE: &str = r"
function save(names)
    local own = {}
    for _, name in names do
        local x = getfenv()[name]
        if type(x) ~= 'table' or table.isfrozen(x) then own[name] = x end
    end
    return own
end
function agree(names, own, a, b)
    for _, name in names do
        local x = own[name]
        if x == nil or not rawequal(a[name], x) or not rawequal(b[name], x) then return false end
    end
    return true
end";

#[test]
fn environments_must_agree() {
    use l3i::source::LoadScope;
    let source = "export function f(x: number): number return math.abs(x) end";
    let inlined = "local R = require('r') local function copy(x) return math.abs(x) end return copy(...)";
    let called = "local R = require('r') return R.f(...)";
    // The compiler computes this from the name alone, whatever the environment holds.
    let folded = "local R = require('r') local function copy(x) return math.abs(x) end local y = copy(-3) return y";
    // How the two environments differ, whether they agree, and what each importer returns.
    for (change, agrees, same) in [
        ("", true, true),
        ("module.math = table.freeze({ abs = function(x) return 'other' end })", false, false),
        ("importer.math = table.freeze({ abs = function(x) return 'other' end })", false, false),
        // The same library in both, but not Luau's own: the folded copy does not call it.
        ("local m = { abs = function(x) return 'other' end } module.math, importer.math = m, m", false, false),
        (
            "local m = table.freeze({ abs = function(x) return 'other' end }) module.math, importer.math = m, m",
            false,
            false,
        ),
        // Luau's own table, but changed before it was frozen.
        ("math.abs = function(x) return 'other' end table.freeze(math)", false, false),
        // Other names do not matter.
        ("module.string = nil importer.print = nil module.own = 1", true, true),
    ] {
        let runtime = Runtime::new().unwrap();
        runtime.exec(AGREE).unwrap();
        runtime.exec("local box = {} function put(k, v) box[k] = v end function get(k) return box[k] end").unwrap();
        if !change.starts_with("math.abs") {
            runtime.exec("table.freeze(math)").unwrap();
        }
        {
            let put = runtime.eval::<l3i::value::Function>("return put").unwrap();
            let stack = runtime.stack();
            for (name, text) in [("reader", source), ("inlined", inlined), ("folded", folded), ("called", called)] {
                let chunk = stack.load_source("=chunk", text, &CompileOptions::default()).unwrap();
                put.invoke::<(), _>(&stack, (name, &chunk)).unwrap();
            }
        }
        let (agreed, matches) = runtime
            .eval::<(bool, bool)>(&format!(
                "local module, importer = table.clone(getfenv()), table.clone(getfenv()) local own = save({{ 'math' }}) {change}
                setfenv(get('reader'), module)
                local made = get('reader')()
                importer.require = function() return made end
                local function run(name) return setfenv(get(name), importer)(-3) end
                return agree({{ 'math' }}, own, module, importer), run('inlined') == run('called') and run('folded') == run('called')"
            ))
            .unwrap();
        assert_eq!((agreed, matches), (agrees, same), "{change}");
        assert!(matches || !agreed, "a difference that the check missed: {change}");
    }
}

#[test]
fn agreeing_when_loaded_is_not_enough_for_an_open_environment() {
    // Both libraries are the same frozen table when the importer loads. Its script then replaces its
    // own name: the copy follows it, and the module does not. So the environment itself has to be
    // frozen, or the importer must not assign the name (a file that names `_G` or `getfenv` might).
    let run = |env: &str| {
        Runtime::new()
            .unwrap()
            .eval::<(f64, String)>(&format!(
                "table.freeze(math)
            local env = {env}
            local function real(x) return math.abs(x) end
            local copy = setfenv(function(x) return math.abs(x) end, env)
            pcall(function() env.math = {{ abs = function() return 'other' end }} end)
            return real(-3), tostring(copy(-3))"
            ))
            .unwrap()
    };
    assert_eq!(run("table.clone(getfenv())"), (3.0, "other".to_owned()));
    assert_eq!(run("table.freeze(table.clone(getfenv()))"), (3.0, "3".to_owned()));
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
