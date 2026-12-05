//! What the dialect's test files share: programs run interpreted and natively, executed
//! instruction counts, and what the type checker says under both solvers.

use std::cell::Cell;
use std::rc::Rc;

use l3i::Runtime;
use l3i::debug::{DebugAction, DebugInfo, DebugScope, HookSet, RuntimeHooks};
use l3i::stack::Stack;

/// Runs `program` interpreted and, with `jit`, natively. It asserts for itself.
#[track_caller]
pub fn run(program: &str) {
    if let Err(error) = Runtime::new().unwrap().exec(program) {
        panic!("interpreted: {error}\n{program}");
    }
    #[cfg(feature = "jit")]
    {
        use l3i::extension::{NativeCodePolicy, RuntimePlan, RuntimePolicy};
        use l3i::native_code::NativeCodeMode;
        let policy = RuntimePolicy::new()
            .native_code(NativeCodePolicy { mode: NativeCodeMode::Eager, ..NativeCodePolicy::default() });
        let runtime = Runtime::from_plan(&RuntimePlan::builder().policy(policy).finalize().unwrap()).unwrap();
        // `exec` never generates native code; loading does.
        use l3i::source::{CompileOptions, LoadScope};
        let stack = runtime.stack();
        let chunk = stack.load_source("=exec", program, &CompileOptions::default()).unwrap();
        if let Err(error) = chunk.invoke::<(), _>(&stack, ()) {
            panic!("native: {error}\n{program}");
        }
    }
}

/// The error compiling `source` raises.
#[track_caller]
pub fn rejected(source: &str) -> String {
    match Runtime::new().unwrap().load_function(source) {
        Ok(_) => panic!("accepted: {source}"),
        Err(error) => error.to_string(),
    }
}

struct InstructionCounter(Rc<Cell<u64>>);

impl RuntimeHooks for InstructionCounter {
    fn debug_step(&self, _: &Stack<'_>, _: &DebugInfo) -> DebugAction {
        self.0.set(self.0.get() + 1);
        DebugAction::Continue
    }
}

/// Executed VM instructions of the function body `body`, after `setup` ran as a chunk.
pub fn instructions(setup: &str, body: &str) -> u64 {
    let runtime = Runtime::new().unwrap();
    runtime.exec(setup).unwrap();
    let function = runtime.load_function(&format!("return function() {body} end")).unwrap();
    let steps = Rc::new(Cell::new(0));
    runtime.set_hooks(InstructionCounter(steps.clone()), HookSet::DEBUGGER);
    let thread = runtime.new_thread().unwrap();
    let stack: Stack<'_> = runtime.stack();
    thread
        .with_stack(&stack, |scope| {
            scope.single_step(true);
            Ok(())
        })
        .unwrap();
    assert!(matches!(thread.start(&stack, &function, ()).unwrap(), l3i::thread::Resume::Finished(_)));
    drop(stack);
    runtime.clear_hooks();
    steps.get()
}

/// `line: message` for every type checker diagnostic of `source`, under one solver.
#[cfg(feature = "analysis")]
pub fn diagnostics(source: &str, solver: l3i::analysis::Solver) -> Vec<String> {
    use l3i::analysis::{Analysis, AnalysisOptions, Mode, ModuleConfig, SourceCode, SourceProvider};
    struct One(String);
    impl SourceProvider for One {
        fn read_source(&self, _: &str) -> Option<SourceCode> {
            Some(SourceCode { text: self.0.clone(), is_script: true })
        }
        fn resolve_module(&self, _: &str, _: &str) -> Option<String> {
            None
        }
        fn module_config(&self, _: &str) -> ModuleConfig {
            ModuleConfig { mode: Mode::Strict, ..ModuleConfig::default() }
        }
        fn human_name(&self, name: &str) -> Option<String> {
            Some(name.to_owned())
        }
    }
    let options = AnalysisOptions { solver, ..AnalysisOptions::default() };
    let report = Analysis::new(One(source.to_owned()), options).unwrap().check("script", false);
    report.diagnostics.iter().map(|d| format!("{}: {}", d.span.begin_line + 1, d.text)).collect()
}

#[cfg(feature = "analysis")]
pub const SOLVERS: [l3i::analysis::Solver; 2] = [l3i::analysis::Solver::New, l3i::analysis::Solver::Old];
