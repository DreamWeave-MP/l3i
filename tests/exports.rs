//! Export inlining through the public API (`l3i::exports`, `Sandbox::load_template_with_exports_in`):
//! what is copied, that importers behave as they do without it, the guard, caching and reloads.

use l3i::Runtime;
#[cfg(feature = "jit")]
use l3i::debug::DebugScope;
use l3i::exports::{
    ExportSummary, ExportsExtension, SpecializedChunk, cache_key, compile_with_exports, disassemble_with_exports,
};
use l3i::extension::NativeCodePolicy;
use l3i::extension::{RuntimePlan, RuntimePolicy};
#[cfg(feature = "jit")]
use l3i::native_code::NativeCodeMode;
use l3i::sandbox::{InstanceSpec, Sandbox, SandboxOptions, Template};
use l3i::source::{CompileConstant, CompileOptions, LibraryMembers};
use l3i::value::{Function, Table};

/// Without `jit`, every runtime interprets.
#[cfg(not(feature = "jit"))]
#[derive(Clone, Copy)]
enum NativeCodeMode {
    Off,
}

/// A runtime with the guard, its sandbox, and the compile options its templates use.
fn sandboxed(native: NativeCodeMode) -> (Runtime, Sandbox) {
    #[cfg(feature = "jit")]
    let policy = RuntimePolicy::new().native_code(NativeCodePolicy { mode: native, ..NativeCodePolicy::default() });
    #[cfg(not(feature = "jit"))]
    let policy = {
        let NativeCodeMode::Off = native;
        RuntimePolicy::new()
    };
    let plan = RuntimePlan::builder().policy(policy).extension(ExportsExtension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    (runtime, sandbox)
}

/// Runs `template` in a new instance whose `require` returns `modules[name]`, made by running
/// each module's template in an instance of its own when first required. Returns what the
/// chunk returns.
struct Modules<'a> {
    runtime: &'a Runtime,
    sandbox: &'a Sandbox,
}

impl Modules<'_> {
    /// A module instance: the template run in a fresh instance.
    fn instance(&self, template: &Template) -> Table {
        let env = self.instance_env(&[]);
        let chunk = self.sandbox.instantiate(self.runtime, template, Some(&env)).unwrap();
        chunk.invoke(&self.runtime.stack(), ()).unwrap()
    }

    /// An instance environment whose `require` returns the given tables by name.
    fn instance_env(&self, modules: &[(&str, &Table)]) -> Table {
        let factory = self
            .runtime
            .load_function("return function(map) return function(name) return function() return map[name] end end end")
            .unwrap();
        let loader = {
            let stack = self.runtime.stack();
            let map = Table::new(&stack, 0, modules.len()).unwrap();
            for (name, table) in modules {
                map.set(&stack, name, *table).unwrap();
            }
            factory.invoke::<Function, _>(&stack, (&map,)).unwrap()
        };
        let instance = self
            .sandbox
            .new_instance(self.runtime, &InstanceSpec { name: "t", packages: &[], hidden_data: None, loader: &loader })
            .unwrap();
        instance.env
    }

    fn run<R: l3i::call::CallResults>(&self, template: &Template, modules: &[(&str, &Table)]) -> R {
        let env = self.instance_env(modules);
        let chunk = self.sandbox.instantiate(self.runtime, template, Some(&env)).unwrap();
        chunk.invoke(&self.runtime.stack(), ()).unwrap()
    }
}

const READER: &str = "export const STRIDE = 12
export const NAME = 'reader'
export function skip(cursor: number, n: number): number return cursor + n end
export function u16(b: buffer, cursor: number): (number, number) return buffer.readu16(b, cursor), skip(cursor, 2) end
export function vertexAt(b: buffer, i: number): vector
  local o = i * STRIDE
  return vector.create(buffer.readf32(b, o), buffer.readf32(b, o + 4), buffer.readf32(b, o + 8))
end
";

const IMPORTER: &str = "local R = require('reader')
local b = buffer.create(64)
for i = 0, 15 do buffer.writef32(b, i * 4, i) end
local v, at = R.u16(b, 4)
local p = R.vertexAt(b, 1)
return `{R.NAME} {R.STRIDE} {v} {at} {R.skip(1, 2)} {p.x} {p.y} {p.z}`
";

#[test]
fn an_importer_calls_copies_and_reads_the_same() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let options = CompileOptions::default();
    let summary = ExportSummary::new(READER, &options).unwrap();
    assert_eq!(summary.functions().collect::<Vec<_>>(), ["skip", "u16", "vertexAt"]);
    assert_eq!(summary.constants().collect::<Vec<_>>(), ["STRIDE", "NAME"]);
    let listing = disassemble_with_exports(IMPORTER, &options, &[("reader", &summary)]).unwrap();
    assert!(listing.contains("__l3i_exports"), "{listing}");
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let reader = modules.instance(&sandbox.load_template(&runtime, "reader", READER).unwrap());
    let plain = sandbox.load_template(&runtime, "importer", IMPORTER).unwrap();
    let copied =
        sandbox.load_template_with_exports_in(&runtime.stack(), "importer", IMPORTER, &[("reader", &summary)]).unwrap();
    assert_eq!(copied.export_uses().len(), 1);
    let expected: String = modules.run(&plain, &[("reader", &reader)]);
    assert_eq!(expected, "reader 12 0 6 3 3 4 5");
    assert_eq!(modules.run::<String>(&copied, &[("reader", &reader)]), expected);
}

impl Modules<'_> {
    fn template(&self, name: &str, source: &str) -> Template {
        self.sandbox.load_template(self.runtime, name, source).unwrap()
    }

    fn specialized(&self, name: &str, source: &str, imports: &[(&str, &ExportSummary)]) -> Template {
        self.sandbox.load_template_with_exports_in(&self.runtime.stack(), name, source, imports).unwrap()
    }

    fn try_run<R: l3i::call::CallResults>(&self, template: &Template, modules: &[(&str, &Table)]) -> Result<R, String> {
        let env = self.instance_env(modules);
        let chunk = self.sandbox.instantiate(self.runtime, template, Some(&env)).map_err(|e| e.to_string())?;
        chunk.invoke(&self.runtime.stack(), ()).map_err(|e| e.to_string())
    }
}

fn summary(source: &str) -> ExportSummary {
    ExportSummary::new(source, &CompileOptions::default()).unwrap()
}

#[test]
fn copied_calls_are_inlined_where_luau_inlines() {
    let importer = "local R = require('reader')
        local function run(b: buffer, n: number): number
          local cursor, total = 0, 0
          for _ = 1, n do local v v, cursor = R.u16(b, cursor) total += v end
          return total
        end
        return run";
    let summary = summary(READER);
    let listing = disassemble_with_exports(importer, &CompileOptions::default(), &[("reader", &summary)]).unwrap();
    let run = listing.split_once("(run)").unwrap().1.split("Function ").next().unwrap();
    // The copy is inlined: the builtin is read in the loop, and no closure is called.
    assert!(run.contains("FASTCALL2 69") && !run.contains("GETUPVAL") && !run.contains("GETTABLEKS"), "{listing}");
    let plain = l3i::source::disassemble(importer, &CompileOptions::default()).unwrap();
    assert!(plain.split_once("(run)").unwrap().1.contains("GETTABLEKS"), "{plain}");
}

const COUNTER: &str = "local state = { n = 0 }
export function bump(k: number): number state.n += k return state.n end
export function peek(): number return state.n end
";

/// Each importer instance binds the module instance its `require` returned, and keeps it.
#[test]
fn a_copy_binds_the_state_of_the_instance_it_required() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let counter = summary(COUNTER);
    assert_eq!(counter.functions().collect::<Vec<_>>(), ["bump", "peek"]);
    let module = modules.template("counter", COUNTER);
    let importer = "local C = require('counter') return function(k) return C.bump(k) end";
    let copied = modules.specialized("importer", importer, &[("counter", &counter)]);
    assert_eq!(copied.export_uses().len(), 1);
    let (first, second) = (modules.instance(&module), modules.instance(&module));
    let bump_first: Function = modules.run(&copied, &[("counter", &first)]);
    let bump_second: Function = modules.run(&copied, &[("counter", &second)]);
    let stack = runtime.stack();
    let peek = |module: &Table| module.get::<Function>(&stack, "peek").unwrap().invoke::<f64, _>(&stack, ()).unwrap();
    assert_eq!(bump_first.invoke::<f64, _>(&stack, (1,)).unwrap(), 1.0);
    assert_eq!(bump_first.invoke::<f64, _>(&stack, (1,)).unwrap(), 2.0);
    assert_eq!(bump_second.invoke::<f64, _>(&stack, (5,)).unwrap(), 5.0);
    // The original functions see what the copies wrote, instance by instance.
    assert_eq!((peek(&first), peek(&second)), (2.0, 5.0));
    let original = first.get::<Function>(&stack, "bump").unwrap();
    assert_eq!(original.invoke::<f64, _>(&stack, (10,)).unwrap(), 12.0);
    assert_eq!(bump_first.invoke::<f64, _>(&stack, (1,)).unwrap(), 13.0);

    // A reload is a new instance of the module: a new importer instance binds it, one made before
    // keeps the old one, and both run the template's bytecode.
    drop(stack);
    let reloaded = modules.instance(&module);
    let bump_reloaded: Function = modules.run(&copied, &[("counter", &reloaded)]);
    let stack = runtime.stack();
    assert_eq!(bump_reloaded.invoke::<f64, _>(&stack, (1,)).unwrap(), 1.0);
    assert_eq!(bump_first.invoke::<f64, _>(&stack, (1,)).unwrap(), 14.0);
}

#[test]
fn what_cannot_be_copied_is_left_as_a_call() {
    let module = "local count = 0
export function inc() count += 1 return count end
export function maker() return function() return 1 end end
export function env() return getfenv(1) end
local function ping(n) if n > 0 then return pong(n - 1) end return n end
function pong(n) return ping(n) end
export function bounce(n) return ping(n) end
export function fine(n) return n + 1 end
";
    let listed = summary(module);
    // `bounce` calls the module's own `ping`, bound from its upvalue: `ping` reads a global the
    // module assigns, so it is not copied itself.
    assert_eq!(listed.functions().collect::<Vec<_>>(), ["bounce", "fine"]);
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    // `inc` writes a module variable: it stays a call, and the original's count is the one kept.
    let counting = "local count = 0
export function inc() count += 1 return count end
export function fine(n) return n + 1 end
";
    let instance = modules.instance(&modules.template("m", counting));
    let importer = "local M = require('m') M.inc() return `{M.inc()} {M.fine(1)}`";
    let copied = modules.specialized("importer", importer, &[("m", &summary(counting))]);
    assert_eq!(modules.run::<String>(&copied, &[("m", &instance)]), "2 2");
}

#[test]
fn an_importer_that_assigns_its_module_is_compiled_as_it_was() {
    let summary = summary(READER);
    for importer in [
        "local R = require('reader') R = R return R.skip(1, 2)",
        "local R = require('reader') local function f() R = nil end return R.skip(1, 2)",
        "local __l3i_exports = 1 local R = require('reader') return R.skip(1, 2)",
    ] {
        let chunk = compile_with_exports(importer, &CompileOptions::default(), &[("reader", &summary)]).unwrap();
        assert!(chunk.uses.is_empty(), "{importer}");
        assert_eq!(chunk.bytecode, l3i::source::compile(importer, &CompileOptions::default()).unwrap());
    }
}

/// Bytecode compiled against one revision of a module, run against another whose summary
/// differs, raises at its `require` instead of running stale copies.
#[test]
fn stale_copies_raise_at_the_require() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let old = "export const K = 2\nexport function scale(x) return x * 2 end";
    let new = "export const K = 2\nexport function scale(x) return x * 3 end";
    let importer = "local M = require('m') return M.scale(5)";
    let compiled = modules.specialized("importer", importer, &[("m", &summary(old))]);
    let current = modules.instance(&modules.template("m", new));
    let error = modules.try_run::<f64>(&compiled, &[("m", &current)]).unwrap_err();
    assert!(error.contains("m: the module's function 'scale' is not the summary's"), "{error}");
    // A constant that changed, too.
    let constant = modules.specialized("importer", "local M = require('m') return M.K", &[("m", &summary(old))]);
    let changed =
        modules.instance(&modules.template("m", "export const K = 3\nexport function scale(x) return x * 2 end"));
    let error = modules.try_run::<f64>(&constant, &[("m", &changed)]).unwrap_err();
    assert!(error.contains("the module's constant 'K' is not the summary's"), "{error}");
    // A module that is not an export table at all.
    let table = modules.instance(&modules.template("m", "return { scale = function(x) return x * 2 end }"));
    let error = modules.try_run::<f64>(&compiled, &[("m", &table)]).unwrap_err();
    assert!(error.contains("not the frozen export table"), "{error}");
    // The same revision runs.
    let fine = modules.instance(&modules.template("m", old));
    assert_eq!(modules.run::<f64>(&compiled, &[("m", &fine)]), 10.0);
    // A module table found to match one summary is checked again against another.
    let newer = modules.specialized("importer", importer, &[("m", &summary(new))]);
    assert!(modules.try_run::<f64>(&newer, &[("m", &fine)]).unwrap_err().contains("is not the summary's"));
    assert_eq!(modules.run::<f64>(&compiled, &[("m", &fine)]), 10.0);
}

#[test]
fn a_cache_key_follows_summaries_not_revisions() {
    let options = CompileOptions::default();
    let v1 = "export function f(x) return x + 1 end\nlocal function private() return function() end end";
    // A private edit, and the function moved down a line: the summary is the same.
    let v2 = "\nexport function f(x) return x + 1 end\nlocal function private() return function() return 2 end end";
    let v3 = "export function f(x) return x + 2 end";
    let (s1, s2, s3) = (summary(v1), summary(v2), summary(v3));
    assert_ne!(s1.revision(), s2.revision());
    assert_eq!(s1.hash(), s2.hash());
    assert_ne!(s1.hash(), s3.hash());
    let importer = "local M = require('m') return M.f(1)";
    let key =
        |options: &CompileOptions, summary: &ExportSummary| cache_key(importer, options, &[("m", summary)]).unwrap();
    assert_eq!(key(&options, &s1), key(&options, &s2));
    assert_ne!(key(&options, &s1), key(&options, &s3));
    assert_ne!(key(&options, &s1), cache_key(importer, &options, &[("n", &s1)]).unwrap());
    let other = CompileOptions { optimization_level: 1, ..CompileOptions::default() };
    assert_ne!(key(&options, &s1), key(&other, &s1));

    // Library member answers fold into the bytecode: a key needs their identity, and has none
    // without it.
    struct Members(f64, Option<u128>);
    impl LibraryMembers for Members {
        fn member_constant(&self, library: &str, member: &str) -> Option<CompileConstant> {
            (library == "config" && member == "SCALE").then_some(CompileConstant::Number(self.0))
        }
        fn identity(&self) -> Option<u128> {
            self.1
        }
    }
    let with = |members: Members| CompileOptions {
        known_libraries: vec![std::ffi::CString::new("config").unwrap()],
        library_members: Some(std::rc::Rc::new(members)),
        ..CompileOptions::default()
    };
    assert_eq!(cache_key(importer, &with(Members(2.0, None)), &[("m", &s1)]), None);
    assert_ne!(key(&with(Members(2.0, Some(1))), &s1), key(&with(Members(3.0, Some(2))), &s1));
    assert_eq!(key(&with(Members(2.0, Some(1))), &s1), key(&with(Members(2.0, Some(1))), &s1));

    let chunk: SpecializedChunk = compile_with_exports(importer, &options, &[("m", &s1)]).unwrap();
    assert!(chunk.is_current(|specifier| (specifier == "m").then(|| s2.hash())));
    assert!(!chunk.is_current(|specifier| (specifier == "m").then(|| s3.hash())));
    assert!(!chunk.is_current(|_| None));

    // A summary read back from bytes copies the same.
    let restored = ExportSummary::from_bytes(&s1.to_bytes()).unwrap();
    assert_eq!(restored.hash(), s1.hash());
    assert_eq!(compile_with_exports(importer, &options, &[("m", &restored)]).unwrap().bytecode, chunk.bytecode);
    assert!(ExportSummary::from_bytes(b"something else").is_none());
}

/// A copy reads globals in the importer's environment: the guard refuses a pairing where one
/// it reads is not the module's.
#[test]
fn a_global_the_environments_read_differently_raises() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let module = "export function round(x) return math.floor(x + 0.5) end";
    let instance = modules.instance(&modules.template("m", module));
    let importer =
        modules.specialized("importer", "local M = require('m') return M.round(1.6)", &[("m", &summary(module))]);
    assert_eq!(modules.run::<f64>(&importer, &[("m", &instance)]), 2.0);
    let env = modules.instance_env(&[("m", &instance)]);
    let make = runtime.load_function("return function() return { floor = function() return 0 end } end").unwrap();
    {
        let stack = runtime.stack();
        let fake: Table = make.invoke(&stack, ()).unwrap();
        env.set(&stack, "math", &fake).unwrap();
    }
    let chunk = sandbox.instantiate(&runtime, &importer, Some(&env)).unwrap();
    let error = chunk.invoke::<f64, _>(&runtime.stack(), ()).unwrap_err().to_string();
    assert!(error.contains("'math.floor' does not read the same"), "{error}");
}

#[test]
fn a_function_used_as_a_value_is_the_modules() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let instance = modules.instance(&modules.template("reader", READER));
    let importer = modules.specialized(
        "importer",
        "local R = require('reader') local f = R.skip return f == rawget(R, 'skip'), R.skip(1, 1), pcall(function() return R.vertexAt(buffer.create(1), 5) end)",
        &[("reader", &summary(READER))],
    );
    let (same, two, ok): (bool, f64, bool) = modules.run(&importer, &[("reader", &instance)]);
    assert!(same && !ok);
    assert_eq!(two, 2.0);
}

/// A copy raises what the original raises, with the same payload.
#[test]
fn errors_and_their_payloads_are_kept() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let module = "export function fail(payload) error(payload) end";
    let instance = modules.instance(&modules.template("m", module));
    let source = "local M = require('m') local t = {} local ok, e = pcall(function() M.fail(t) end) return ok, e == t";
    for template in
        [modules.template("importer", source), modules.specialized("importer", source, &[("m", &summary(module))])]
    {
        assert_eq!(modules.run::<(bool, bool)>(&template, &[("m", &instance)]), (false, true));
    }
}

/// The `require` stays where it was: a module that fails to load fails the importer there,
/// with the same error, and nothing after it runs.
#[test]
fn a_require_that_fails_fails_as_it_did() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let source = "local M = require('missing') return M.skip(1, 2)";
    let plain = modules.try_run::<f64>(&modules.template("importer", source), &[]).unwrap_err();
    let copied = modules
        .try_run::<f64>(&modules.specialized("importer", source, &[("missing", &summary(READER))]), &[])
        .unwrap_err();
    assert!(copied.contains("not the frozen export table"), "{copied}");
    assert!(plain.contains("attempt to index nil"), "{plain}");
}

#[cfg(feature = "jit")]
#[test]
fn copies_run_natively_with_the_same_results() {
    let (runtime, sandbox) = {
        let policy = RuntimePolicy::new().native_code(NativeCodePolicy {
            mode: NativeCodeMode::Eager,
            record_counters: true,
            ..NativeCodePolicy::default()
        });
        let plan = RuntimePlan::builder().policy(policy).extension(ExportsExtension).finalize().unwrap();
        let runtime = Runtime::from_plan(&plan).unwrap();
        let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
        (runtime, sandbox)
    };
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let reader = modules.instance(&modules.template("reader", READER));
    let plain = modules.template("importer", IMPORTER);
    let copied = modules.specialized("importer", IMPORTER, &[("reader", &summary(READER))]);
    let generator = runtime.native_code().unwrap();
    assert!(generator.is_available());
    let before = generator.execution_stats(&runtime.stack()).regular_blocks_executed;
    let expected: String = modules.run(&plain, &[("reader", &reader)]);
    assert_eq!(modules.run::<String>(&copied, &[("reader", &reader)]), expected);
    assert!(generator.execution_stats(&runtime.stack()).regular_blocks_executed > before);
}

/// The interpreter patches instructions as it runs them (cache slots, feedback slots): a module
/// that ran before an importer bound it still matches its summary.
#[test]
fn a_module_that_has_run_still_matches() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let busy = "export function work(t, s: string) t.count = (t.count or 0) + 3 return s:upper(), t.count, math.max(t.count, 1) end";
    let instance = modules.instance(&modules.template("m", busy));
    let warm = modules
        .template("warm", "local M = require('m') local t = {} for i = 1, 100 do M.work(t, 'x') end return t.count");
    assert_eq!(modules.run::<f64>(&warm, &[("m", &instance)]), 300.0);
    let importer = "local M = require('m') local t = { count = 0 } local s, n = M.work(t, 'a') return `{s} {n}`";
    let copied = modules.specialized("importer", importer, &[("m", &summary(busy))]);
    assert_eq!(copied.export_uses().len(), 1);
    assert_eq!(modules.run::<String>(&copied, &[("m", &instance)]), "A 3");
}

/// Nanoseconds per iteration of each benchmark of the spike's corpus (`tests/export_inlining.rs`),
/// best of seven, for: the module called through its table, the spike's text rewrite, this
/// production path, and the module's code pasted into the importer; and the results, which must agree.
#[cfg(all(feature = "jit", feature = "syntax"))]
fn corpus(native: bool, n: u32) -> Vec<(&'static str, [f64; 4], [f64; 4])> {
    use crate::export_inlining::{MAIN, READER, rewritten, same_file};
    let policy = RuntimePolicy::new().native_code(NativeCodePolicy {
        mode: if native { NativeCodeMode::Eager } else { NativeCodeMode::Off },
        ..NativeCodePolicy::default()
    });
    let plan = RuntimePlan::builder().policy(policy).extension(ExportsExtension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let reader = modules.instance(&modules.template("reader", READER));
    let summary = ExportSummary::new(READER, &CompileOptions::default()).unwrap();
    let benches: Vec<Table> = vec![
        modules.run(&modules.template("main", MAIN), &[("reader", &reader)]),
        modules.run(&modules.template("main", &rewritten()), &[("reader", &reader)]),
        modules.run(&modules.specialized("main", MAIN, &[("reader", &summary)]), &[("reader", &reader)]),
        modules.run(&modules.template("main", &same_file()), &[]),
    ];
    let timer = runtime
        .load_function(
            "return function(run, n)
               local data = buffer.create(8192) for i = 0, 8188, 4 do buffer.writef32(data, i, i % 97) end
               run(data, 100)
               local best, result = math.huge, 0
               for _ = 1, 7 do local t = os.clock() result = run(data, n) best = math.min(best, os.clock() - t) end
               return best, result
             end",
        )
        .unwrap();
    let stack = runtime.stack();
    ["cursor", "vertex", "constants", "doubled"]
        .into_iter()
        .map(|name| {
            let (mut times, mut results) = ([0.0; 4], [0.0; 4]);
            for (i, bench) in benches.iter().enumerate() {
                let run = bench.get::<Function>(&stack, name).unwrap();
                let (best, result): (f64, f64) = timer.invoke(&stack, (&run, n)).unwrap();
                times[i] = best * 1e9 / f64::from(n);
                results[i] = result;
            }
            (name, times, results)
        })
        .collect()
}

#[cfg(all(feature = "jit", feature = "syntax"))]
#[test]
fn the_corpus_runs_the_same_every_way() {
    for native in [false, true] {
        for (name, _, results) in corpus(native, 1000) {
            assert!(results.iter().all(|r| *r == results[0]), "{name}: {results:?}");
        }
    }
}

#[cfg(all(feature = "jit", feature = "syntax"))]
#[test]
#[ignore = "a measurement"]
fn time_the_corpus() {
    for native in [false, true] {
        for (name, times, _) in corpus(native, 2_000_000) {
            println!(
                "TIME {} {name}: through the module {:.2}, spike {:.2}, production {:.2}, same file {:.2} ns",
                if native { "native" } else { "interp" },
                times[0],
                times[1],
                times[2],
                times[3]
            );
        }
    }
}

#[cfg(all(feature = "jit", feature = "syntax"))]
#[test]
#[ignore = "a measurement"]
fn cost_of_copies() {
    use crate::export_inlining::{MAIN, READER};
    use std::time::Instant;
    let options = CompileOptions::default();
    let per = |f: &mut dyn FnMut(), n: u32| {
        let start = Instant::now();
        for _ in 0..n {
            f();
        }
        start.elapsed().as_secs_f64() * 1e6 / f64::from(n)
    };
    let summarize = per(&mut || drop(ExportSummary::new(READER, &options).unwrap()), 200);
    let summary = ExportSummary::new(READER, &options).unwrap();
    let plain_compile = per(&mut || drop(l3i::source::compile(MAIN, &options).unwrap()), 200);
    let copied_compile = per(&mut || drop(compile_with_exports(MAIN, &options, &[("reader", &summary)]).unwrap()), 200);
    let plain_bytes = l3i::source::compile(MAIN, &options).unwrap().len();
    let copied_bytes = compile_with_exports(MAIN, &options, &[("reader", &summary)]).unwrap().bytecode.len();
    println!("COST summary {summarize:.1} us; compile {plain_compile:.1} us plain, {copied_compile:.1} us with copies");
    println!("COST bytecode {plain_bytes} bytes plain, {copied_bytes} with copies");
    for native in [false, true] {
        let (runtime, sandbox) = sandboxed(if native { NativeCodeMode::Eager } else { NativeCodeMode::Off });
        let modules = Modules { runtime: &runtime, sandbox: &sandbox };
        let reader = modules.instance(&modules.template("reader", READER));
        let before = runtime.total_bytes();
        let plain = modules.template("main", MAIN);
        let plain_memory = runtime.total_bytes() - before;
        let before = runtime.total_bytes();
        let copied = modules.specialized("main", MAIN, &[("reader", &summary)]);
        let copied_memory = runtime.total_bytes() - before;
        let env = modules.instance_env(&[("reader", &reader)]);
        let instance = |template: &Template| {
            let chunk = sandbox.instantiate(&runtime, template, Some(&env)).unwrap();
            drop(chunk.invoke::<Table, _>(&runtime.stack(), ()).unwrap());
        };
        let instantiate = |template: &Template| drop(sandbox.instantiate(&runtime, template, Some(&env)).unwrap());
        let plain_inst = per(&mut || instantiate(&plain), 5000);
        let copied_inst = per(&mut || instantiate(&copied), 5000);
        println!("COST instantiate alone {plain_inst:.2} us plain, {copied_inst:.2} us with copies");
        let plain_init = per(&mut || instance(&plain), 5000);
        let copied_init = per(&mut || instance(&copied), 5000);
        println!(
            "COST {}: template {plain_memory} bytes plain, {copied_memory} with copies; an instance runs its chunk in {plain_init:.2} us plain, {copied_init:.2} us with copies",
            if native { "native" } else { "interp" }
        );
    }
}

/// The optimization policy: under `Annotated`, an importer that is not `--!native` calling a
/// `--!native` module through its table, with copies of it (which make their caller native),
/// with copies of an interpreted build of it, and with the importer itself `--!native`.
#[cfg(all(feature = "jit", feature = "syntax"))]
#[test]
#[ignore = "a measurement"]
fn time_the_policy() {
    use crate::export_inlining::{MAIN, READER};
    let interpreted_main = MAIN.strip_prefix("--!native\n").unwrap();
    let interpreted_reader = READER.strip_prefix("--!native\n").unwrap();
    let policy = RuntimePolicy::new()
        .native_code(NativeCodePolicy { mode: NativeCodeMode::Annotated, ..NativeCodePolicy::default() });
    let plan = RuntimePlan::builder().policy(policy).extension(ExportsExtension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let reader = modules.instance(&modules.template("reader", READER));
    let native = ExportSummary::new(READER, &CompileOptions::default()).unwrap();
    let plain = ExportSummary::new(interpreted_reader, &CompileOptions::default()).unwrap();
    let ways: Vec<(&str, Table)> = vec![
        ("call through the table", modules.run(&modules.template("main", interpreted_main), &[("reader", &reader)])),
        (
            "native copies, caller promoted",
            modules.run(&modules.specialized("main", interpreted_main, &[("reader", &native)]), &[("reader", &reader)]),
        ),
        (
            "interpreted copies",
            modules.run(&modules.specialized("main", interpreted_main, &[("reader", &plain)]), &[("reader", &reader)]),
        ),
        (
            "importer --!native",
            modules.run(&modules.specialized("main", MAIN, &[("reader", &native)]), &[("reader", &reader)]),
        ),
    ];
    let timer = runtime
        .load_function(
            "return function(run, n)
               local data = buffer.create(8192) for i = 0, 8188, 4 do buffer.writef32(data, i, i % 97) end
               run(data, 100)
               local best = math.huge
               for _ = 1, 7 do local t = os.clock() run(data, n) best = math.min(best, os.clock() - t) end
               return best
             end",
        )
        .unwrap();
    let stack = runtime.stack();
    for name in ["cursor", "vertex", "constants", "doubled"] {
        let line: Vec<String> = ways
            .iter()
            .map(|(way, bench)| {
                let run = bench.get::<Function>(&stack, name).unwrap();
                let best: f64 = timer.invoke(&stack, (&run, 2_000_000)).unwrap();
                format!("{way} {:.2}", best * 1e9 / 2e6)
            })
            .collect();
        println!("POLICY {name}: {} ns", line.join(", "));
    }
}

#[test]
fn coverage_turns_copying_off() {
    let options = CompileOptions { coverage_level: 1, ..CompileOptions::default() };
    let summary = summary(READER);
    let chunk = compile_with_exports(IMPORTER, &options, &[("reader", &summary)]).unwrap();
    assert_eq!(chunk.uses, Vec::new());
    assert_eq!(chunk.bytecode, l3i::source::compile(IMPORTER, &options).unwrap());
    // The listing shows what compiles.
    assert_eq!(
        disassemble_with_exports(IMPORTER, &options, &[("reader", &summary)]).unwrap(),
        l3i::source::disassemble(IMPORTER, &options).unwrap()
    );
}

/// A function whose own names, its own name included, spell a placeholder is not copied: the placeholder would bind its
/// parameter instead of the module's variable.
#[test]
fn a_function_spelling_a_placeholder_is_left_as_a_call() {
    let module = "local offset = tonumber('3')
export function add(__l3i_bound_offset) return offset + __l3i_bound_offset end
export function __l3i_bound_named(x) return x end
export function plain(x) return offset + x end
";
    assert_eq!(summary(module).functions().collect::<Vec<_>>(), ["plain"]);
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let instance = modules.instance(&modules.template("m", module));
    let importer = modules.specialized(
        "importer",
        "local M = require('m') return M.add(10) + M.plain(100) + M.__l3i_bound_named(1000)",
        &[("m", &summary(module))],
    );
    assert_eq!(modules.run::<f64>(&importer, &[("m", &instance)]), 1116.0);
}

/// Summaries name functions: a function that calls a name the module declares twice is not
/// copied, nor is a function whose own name is declared twice.
#[test]
fn a_name_declared_twice_is_not_copied_through() {
    let module = "local function helper(x) return x + 1 end
local function helper(x) return x + 2 end
export function calculate(x) return helper(x) end
local function twice() return 1 end
export function twice() return 2 end
export function fine(x) return x end
";
    assert_eq!(summary(module).functions().collect::<Vec<_>>(), ["fine"]);
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let instance = modules.instance(&modules.template("m", module));
    let importer = modules.specialized(
        "importer",
        "local M = require('m') return M.calculate(10) + M.twice() + M.fine(0)",
        &[("m", &summary(module))],
    );
    assert_eq!(modules.run::<f64>(&importer, &[("m", &instance)]), 14.0);
}

/// The guard compares a string constant of any length.
#[test]
fn a_long_string_constant_is_compared_whole() {
    let module = format!("export const DESCRIPTION = '{}'\nexport function id(x) return x end", "d".repeat(5000));
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let instance = modules.instance(&modules.template("m", &module));
    let listed = summary(&module);
    assert_eq!(listed.constants().collect::<Vec<_>>(), ["DESCRIPTION"]);
    let importer = modules.specialized("importer", "local M = require('m') return #M.DESCRIPTION", &[("m", &listed)]);
    assert_eq!(importer.export_uses().len(), 1);
    assert_eq!(modules.run::<f64>(&importer, &[("m", &instance)]), 5000.0);
}

/// A copy reads a host table through a global path: once the guard has checked it, the table
/// stays frozen for the host too, so the copy cannot go stale.
#[test]
fn a_table_a_copy_reads_through_stays_frozen() {
    let (runtime, sandbox) = {
        let policy = RuntimePolicy::new();
        let plan = RuntimePlan::builder().policy(policy).extension(ExportsExtension).finalize().unwrap();
        let runtime = Runtime::from_plan(&plan).unwrap();
        let config = Table::new(&runtime.stack(), 0, 1).unwrap();
        {
            let stack = runtime.stack();
            config.set(&stack, "scale", &3).unwrap();
            // Frozen by the host, which could thaw it again (a view's backing alone would not be
            // frozen, and the guard would refuse the path).
            stack.with_frame(|frame| config.push_to(frame)?.set_read_only(true)).unwrap();
        }
        runtime.set_global("config", &config).unwrap();
        let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
        (runtime, sandbox)
    };
    let config = Table::from_value(runtime.global("config").unwrap()).unwrap();
    let thaw = |config: &Table| runtime.stack().with_frame(|frame| config.push_to(frame)?.set_read_only(false));
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let module = "export function scaled(x) return x * config.scale end";
    let instance = modules.instance(&modules.template("m", module));
    let importer =
        modules.specialized("importer", "local M = require('m') return M.scaled(2)", &[("m", &summary(module))]);
    assert_eq!(importer.export_uses().len(), 1);
    assert_eq!(modules.run::<f64>(&importer, &[("m", &instance)]), 6.0);
    assert!(thaw(&config).is_err(), "the host thawed a table a copy reads through");
}

/// Compiling an importer with many sites, and with more locals than copies fit in.
#[test]
#[ignore = "a measurement"]
fn cost_of_many_sites() {
    use std::fmt::Write as _;
    let options = CompileOptions::default();
    let module = "export function f(x) return x + 1 end";
    let listed = summary(module);
    for (sites, filler) in [(10, 2000), (100, 2000), (150, 2000), (170, 2000)] {
        let mut source = String::new();
        for i in 0..sites {
            let _ = writeln!(source, "local M{i} = require('m')");
        }
        for i in 0..filler {
            let _ = writeln!(source, "do local t = {{}} t.x = {i} + M{}.f({i}) end", i % sites);
        }
        let start = std::time::Instant::now();
        let runs = 20;
        let mut used = 0;
        for _ in 0..runs {
            used = compile_with_exports(&source, &options, &[("m", &listed)]).unwrap().uses.len();
        }
        println!(
            "SITES {sites} sites, {filler} statements: {:.2} ms a compile, {used} used",
            start.elapsed().as_secs_f64() * 1e3 / f64::from(runs)
        );
    }
}

/// The summary writes an empty string as `-`; the guard reads it so.
#[test]
fn an_empty_string_constant_matches() {
    let module = "export const PREFIX = ''\nexport function id(x) return x end";
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let instance = modules.instance(&modules.template("m", module));
    let listed = summary(module);
    assert_eq!(listed.constants().collect::<Vec<_>>(), ["PREFIX"]);
    let importer = modules.specialized("importer", "local M = require('m') return M.PREFIX == ''", &[("m", &listed)]);
    assert_eq!(importer.export_uses().len(), 1);
    assert!(modules.run::<bool>(&importer, &[("m", &instance)]));
}

/// A specifier may hold any byte, a line break included, and is still reported as used; one
/// listed twice is refused, since which summary it names would be ambiguous.
#[test]
fn specifiers_are_whole_and_unique() {
    let module = "export function id(x) return x end";
    let listed = summary(module);
    let importer = "local M = require('first\\nsecond') return M.id(10)";
    let chunk = compile_with_exports(importer, &CompileOptions::default(), &[("first\nsecond", &listed)]).unwrap();
    assert_eq!(chunk.uses.len(), 1);
    assert_eq!(chunk.uses[0].specifier, "first\nsecond");
    let twice = [("first\nsecond", &listed), ("first\nsecond", &listed)];
    assert!(compile_with_exports(importer, &CompileOptions::default(), &twice).is_err());
    assert!(disassemble_with_exports(importer, &CompileOptions::default(), &twice).is_err());
}

/// The guard remembers a module table it matched and checks it no more: the table is pinned, so
/// the host cannot thaw it and swap a function under the copies made from it.
#[test]
fn a_matched_module_stays_as_matched() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let module = "export function id(x) return x end";
    let instance = modules.instance(&modules.template("m", module));
    let thaw = || runtime.stack().with_frame(|frame| instance.push_to(frame)?.set_read_only(false));
    let importer = modules.specialized("importer", "local M = require('m') return M.id(5)", &[("m", &summary(module))]);
    assert_eq!(importer.export_uses().len(), 1);
    assert_eq!(modules.run::<f64>(&importer, &[("m", &instance)]), 5.0);
    assert!(thaw().is_err(), "the host thawed a module table the guard remembers");
}

/// A debugger cannot set an upvalue of a function an importer's copies were checked against: the
/// copies keep the value they were checked with, and so does the original.
#[test]
fn a_matched_function_keeps_its_upvalues_from_a_debugger() {
    let (runtime, sandbox) = sandboxed(NativeCodeMode::Off);
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let module = "local factor = {3} export function scaled(x) return x * factor[1] end";
    let template = modules.template("m", module);
    let set_factor = |instance: &Table| {
        runtime.stack().with_frame(|frame| {
            let function = instance.push_to(frame)?.get(frame, "scaled")?;
            frame.push_number(0.0)?;
            Ok(frame.set_upvalue(function, 1))
        })
    };
    let unchecked = modules.instance(&template);
    assert!(set_factor(&unchecked).unwrap().is_some(), "an unchecked function refused");
    let instance = modules.instance(&template);
    let importer =
        modules.specialized("importer", "local M = require('m') return M.scaled(5)", &[("m", &summary(module))]);
    assert_eq!(importer.export_uses().len(), 1);
    assert_eq!(modules.run::<f64>(&importer, &[("m", &instance)]), 15.0);
    assert_eq!(set_factor(&instance).unwrap(), None, "a debugger set an upvalue a copy was checked against");
    assert_eq!(modules.run::<f64>(&importer, &[("m", &instance)]), 15.0);
}

/// A module compiles differently for a sandbox without all of Luau's standard libraries: a
/// summary made for the standard ones is not copied from there, one the sandbox makes is, and
/// the environment survives a round trip through bytes.
#[test]
fn a_summary_is_made_for_the_sandbox_it_is_copied_into() {
    let plan = RuntimePlan::builder().extension(ExportsExtension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    runtime.initialize("utf8 = nil").unwrap();
    let sandbox = runtime.sandbox(|_| {}, SandboxOptions::default()).unwrap();
    let modules = Modules { runtime: &runtime, sandbox: &sandbox };
    let module = "export function scaled(x) return math.floor(x * 3) end";
    let instance = modules.instance(&modules.template("m", module));
    let importer = "local M = require('m') return M.scaled(2.5)";
    let standard = summary(module);
    let plain = modules.specialized("importer", importer, &[("m", &standard)]);
    assert!(plain.export_uses().is_empty(), "a summary for another environment was copied from");
    assert_eq!(modules.run::<f64>(&plain, &[("m", &instance)]), 7.0);
    let own = sandbox.export_summary_in(&runtime.stack(), module).unwrap();
    assert_ne!(own.hash(), standard.hash());
    let own = ExportSummary::from_bytes(&own.to_bytes()).unwrap();
    let copied = modules.specialized("importer", importer, &[("m", &own)]);
    assert_eq!(copied.export_uses().len(), 1);
    assert_eq!(modules.run::<f64>(&copied, &[("m", &instance)]), 7.0);
}
