//! Coroutines driven from the host, and yields from bound functions.

use l3i::Runtime;
use l3i::bind::{Break, Yield};
use l3i::source::CompileOptions;
use l3i::thread::{CoroutineStatus, Resume, ThreadStatus};
use l3i::value::Value;

fn number(runtime: &Runtime, value: &Value) -> f64 {
    value.with_value(&runtime.stack(), |_, view| view.read::<f64>()).unwrap()
}

#[test]
fn a_thread_yields_receives_and_finishes() {
    let runtime = Runtime::new().unwrap();
    let generator = runtime
        .load_function(
            "return function(a) local b = coroutine.yield(a + 1) local c = coroutine.yield(b * 2) return a + b + c end",
        )
        .unwrap();
    let thread = runtime.new_thread().unwrap();
    assert_eq!(thread.status(), ThreadStatus::Ok);
    assert!(thread.is_reset() || thread.status() == ThreadStatus::Ok);
    let stack = runtime.stack();
    let Resume::Yielded(values) = thread.start(&stack, &generator, (1,)).unwrap() else { panic!("expected a yield") };
    drop(stack);
    assert_eq!(number(&runtime, &values[0]), 2.0);
    assert_eq!(thread.status(), ThreadStatus::Yielded);
    assert_eq!(thread.coroutine_status(&runtime.stack()).unwrap(), CoroutineStatus::Suspended);
    let stack = runtime.stack();
    let Resume::Yielded(values) = thread.resume(&stack, (10,)).unwrap() else { panic!("expected a yield") };
    drop(stack);
    assert_eq!(number(&runtime, &values[0]), 20.0);
    let stack = runtime.stack();
    let Resume::Finished(values) = thread.resume(&stack, (100,)).unwrap() else { panic!("expected a return") };
    drop(stack);
    assert_eq!(number(&runtime, &values[0]), 111.0);
    assert_eq!(thread.coroutine_status(&runtime.stack()).unwrap(), CoroutineStatus::Finished);
    // A normally finished thread is idle again; a suspended one is not, until reset.
    assert!(matches!(thread.start(&runtime.stack(), &generator, (5,)).unwrap(), Resume::Yielded(_)));
    assert!(thread.start(&runtime.stack(), &generator, (1,)).is_err(), "a suspended thread cannot be restarted");
    thread.reset().unwrap();
    assert!(thread.is_reset());
    assert!(matches!(thread.start(&runtime.stack(), &generator, (5,)).unwrap(), Resume::Yielded(_)));
}

#[test]
fn errors_inside_a_coroutine_are_reported_and_leave_the_thread_dead() {
    let runtime = Runtime::new().unwrap();
    let failing = runtime.load_function("return function() coroutine.yield() error('boom') end").unwrap();
    let thread = runtime.new_thread().unwrap();
    assert!(matches!(thread.start(&runtime.stack(), &failing, ()).unwrap(), Resume::Yielded(_)));
    let error = thread.resume(&runtime.stack(), ()).unwrap_err().to_string();
    assert!(error.ends_with("boom"), "{error}");
    assert!(matches!(thread.status(), ThreadStatus::Error(_)));
    assert_eq!(thread.coroutine_status(&runtime.stack()).unwrap(), CoroutineStatus::FinishedWithError);
    // Raising into a yield from the host.
    let catching =
        runtime.load_function("return function() local ok, e = pcall(coroutine.yield) return ok, e end").unwrap();
    let thread = runtime.new_thread().unwrap();
    assert!(matches!(thread.start(&runtime.stack(), &catching, ()).unwrap(), Resume::Yielded(_)));
    let Resume::Finished(values) = thread.resume_with_error(&runtime.stack(), "injected").unwrap() else { panic!() };
    assert!(!values[0].with_value(&runtime.stack(), |_, v| v.read::<bool>()).unwrap());
    assert_eq!(values[1].with_value(&runtime.stack(), |_, v| v.read::<String>()).unwrap(), "injected");
}

#[test]
fn bound_functions_can_yield_and_break() {
    let runtime = Runtime::new().unwrap();
    let pause = runtime.bind_function("dreamweave.pause", |value: i32| Yield((value * 2, "paused"))).unwrap();
    runtime.set_global("pause", &pause).unwrap();
    let stop = runtime.bind_function("dreamweave.stop", || Break).unwrap();
    runtime.set_global("stop", &stop).unwrap();
    let body = runtime.load_function("return function() local got = pause(21) stop() return got .. '!' end").unwrap();
    let thread = runtime.new_thread().unwrap();
    let Resume::Yielded(values) = thread.start(&runtime.stack(), &body, ()).unwrap() else {
        panic!("expected the yield")
    };
    assert_eq!(number(&runtime, &values[0]), 42.0);
    assert_eq!(values[1].with_value(&runtime.stack(), |_, v| v.read::<String>()).unwrap(), "paused");
    assert!(matches!(thread.resume(&runtime.stack(), ("resumed",)).unwrap(), Resume::Break));
    assert_eq!(thread.status(), ThreadStatus::Break);
    let Resume::Finished(values) = thread.resume(&runtime.stack(), ()).unwrap() else { panic!("expected the return") };
    assert_eq!(values[0].with_value(&runtime.stack(), |_, v| v.read::<String>()).unwrap(), "resumed!");
    // Yielding outside a coroutine is Luau's error, not a crash.
    let error = runtime.exec("pause(1)").unwrap_err().to_string();
    assert!(error.contains("attempt to yield"), "{error}");
}

#[test]
fn thread_data_and_sandboxed_globals() {
    let runtime = Runtime::new().unwrap();
    let thread = runtime.new_thread().unwrap();
    assert!(thread.data().is_null());
    let mut marker = 7u32;
    unsafe { thread.set_data((&mut marker as *mut u32).cast()).unwrap() };
    assert_eq!(thread.data(), (&mut marker as *mut u32).cast());
    runtime.initialize("shared_value = 1").unwrap();
    thread.sandbox(&runtime.stack()).unwrap();
    // A chunk loaded on the sandboxed thread captures that thread's globals.
    let reader = thread
        .with_stack(&runtime.stack(), |stack| {
            stack.with_frame(|frame| {
                let chunk = runtime.load(frame, "=sandboxed", "return shared_value", &CompileOptions::default())?;
                l3i::value::Function::from_value(Value::store(chunk)?)
            })
        })
        .unwrap();
    let Resume::Finished(values) = thread.start(&runtime.stack(), &reader, ()).unwrap() else { panic!() };
    assert_eq!(number(&runtime, &values[0]), 1.0);
    // The sandboxed thread's globals are sealed like any: it reads the host's, and writes none.
    let thread = runtime.new_thread().unwrap();
    thread.sandbox(&runtime.stack()).unwrap();
    let writer = thread
        .with_stack(&runtime.stack(), |stack| {
            stack.with_frame(|frame| {
                let chunk = runtime.load(frame, "=sandboxed", "new_value = 3", &CompileOptions::default())?;
                l3i::value::Function::from_value(Value::store(chunk)?)
            })
        })
        .unwrap();
    let error = thread.start(&runtime.stack(), &writer, ()).unwrap_err().to_string();
    assert!(error.contains("attempt to modify a readonly table"), "{error}");
    assert!(runtime.global("new_value").unwrap().is_nil());
}

#[test]
#[should_panic(expected = "a root stack for this Lua thread is already alive")]
fn a_coroutine_thread_leases_its_stack_like_the_main_thread() {
    let runtime = Runtime::new().unwrap();
    let thread = runtime.new_thread().unwrap();
    let stack = runtime.stack();
    thread
        .with_stack(&stack, |outer| {
            outer.push_number(1.0).unwrap();
            // A second root on the same coroutine thread would let its frames alias the first's.
            thread.with_stack(&stack, |_inner| Ok(()))
        })
        .unwrap();
}

#[test]
fn thread_stacks_are_leased_per_thread_not_per_vm() {
    let runtime = Runtime::new().unwrap();
    let thread = runtime.new_thread().unwrap();
    let other = runtime.new_thread().unwrap();
    // A root on the main thread and a root on each coroutine coexist: different Lua threads,
    // different stacks.
    let stack = runtime.stack();
    let frame = stack.frame();
    frame.push_number(1.0).unwrap();
    thread
        .with_stack(&stack, |a| {
            a.push_number(2.0).unwrap();
            other.with_stack(&stack, |b| {
                b.push_number(3.0).unwrap();
                assert_eq!((a.top(), b.top(), frame.len()), (1, 1, 1));
                Ok(())
            })
        })
        .unwrap();
    drop(frame);
    drop(stack);
    // Every thread gets its own record, including Lua-created coroutines, and records go away
    // with their threads without disturbing the host's thread data on others.
    runtime.exec("for i = 1, 50 do local co = coroutine.create(function() end) coroutine.resume(co) end").unwrap();
    runtime.collect_garbage();
    runtime.collect_garbage();
    assert!(thread.data().is_null());
}

#[test]
fn chunks_load_on_the_thread_of_any_scope() {
    use l3i::bind::Call;
    use l3i::source::LoadScope;
    let runtime = Runtime::new().unwrap();
    runtime.initialize("shared_value = 1").unwrap();
    // From inside a bound function, on the calling thread: the module runs where it was loaded.
    let loader = runtime
        .bind_function("dreamweave.test.load", |call: &Call, source: &str| -> l3i::Result<f64> {
            let chunk = call.load_source("@loaded.luau", source, &CompileOptions::default())?;
            chunk.invoke::<f64, _>(call, ())
        })
        .unwrap();
    runtime.set_global("load_and_run", &loader).unwrap();
    let doubled: f64 = runtime.eval("return load_and_run('return shared_value * 2')").unwrap();
    assert_eq!(doubled, 2.0);
    // On a sandboxed thread, the chunk captures that thread's sealed globals proxy, as `Runtime::load`
    // would, and runs from cached bytecode without recompiling.
    let thread = runtime.new_thread().unwrap();
    thread.sandbox(&runtime.stack()).unwrap();
    let bytecode = l3i::source::compile("return shared_value", &CompileOptions::default()).unwrap();
    let writer = thread.with_stack(&runtime.stack(), |stack| stack.load_bytecode("=sandboxed", &bytecode)).unwrap();
    let Resume::Finished(values) = thread.start(&runtime.stack(), &writer, ()).unwrap() else { panic!() };
    assert_eq!(number(&runtime, &values[0]), 1.0);
    assert_eq!(
        runtime.global("shared_value").unwrap().with_value(&runtime.stack(), |_, v| v.read::<f64>()).unwrap(),
        1.0
    );
    // A compile error names the chunk, as a failed `luau_load` reports it.
    let error = runtime.stack().load_source("bad.lua", "local = 1", &CompileOptions::default()).unwrap_err();
    assert_eq!(error.to_string(), "[string \"bad.lua\"]:1: Expected identifier when parsing variable name, got '='");
    assert!(runtime.stack().load_bytecode("a\0b", &bytecode).unwrap_err().to_string().contains("NUL"));
    assert_eq!(runtime.stack().top(), 0);
}

#[test]
fn a_thread_cannot_be_reset_while_it_runs_or_resumes_another() {
    let runtime = Runtime::new().unwrap();
    let thread = std::rc::Rc::new(runtime.new_thread().unwrap());
    let reset = runtime
        .bind_function("dreamweave.resetOwnThread", {
            let thread = thread.clone();
            move || -> String {
                match thread.reset() {
                    Ok(()) => "reset".to_owned(),
                    Err(error) => error.to_string(),
                }
            }
        })
        .unwrap();
    runtime.set_global("resetOwnThread", &reset).unwrap();
    for source in [
        "return function() return resetOwnThread() end",
        "return function() return coroutine.wrap(function() return resetOwnThread() end)() end",
    ] {
        let body = runtime.load_function(source).unwrap();
        let Resume::Finished(values) = thread.start(&runtime.stack(), &body, ()).unwrap() else {
            panic!("expected a return")
        };
        let answer = values[0].with_value(&runtime.stack(), |_, view| view.read::<String>()).unwrap();
        assert!(answer.contains("running or resuming another"), "{source}: {answer}");
        thread.reset().unwrap();
    }
}
