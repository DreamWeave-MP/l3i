//! Where compiled comprehensions keep the check that a projection is not `nil`.

use l3i::Runtime;
use l3i::source::{LoweringMode, lowering_snapshot};

const MESSAGE: &str = "L3i comprehension projection produced nil; filter nil explicitly";

fn guards(source: &str) -> usize {
    lowering_snapshot(source, LoweringMode::Compile).unwrap().matches(MESSAGE).count()
}

#[test]
fn a_projection_that_cannot_be_nil_has_no_guard() {
    for projection in [
        "1",
        "-1",
        "'s'",
        "`{x}`",
        "true",
        "{ x }",
        "function() return x end",
        "not x",
        "#x",
        "x == 1",
        "x.a + 1 < x.b",
        "(x == 1)",
        "(x == 1) :: boolean",
        "x or 1",
        "x and x.y or 'none'",
        "x == 1 and x ~= 2 and not x.y",
        "if x then 1 else 'two'",
        "if x then 1 elseif x.y then {} else not x",
        "2 * (3 + 4)",
        "any[for y in x => y]",
        "min[for y in {1} => 1]",
        "#[for y in {1} => 1]",
    ] {
        let nested = usize::from(projection.contains("=> y"));
        assert_eq!(guards(&format!("return [for x in xs => {projection}]")), nested, "{projection}");
    }
    for source in [
        "return [for i in range(1, n) => i * 2 + 1]",
        "return sum[for i, v in enumerate(xs) => -i]",
        "return [for v in b[1:n, 'f32'] => (v - 1) / 2]",
    ] {
        assert_eq!(guards(source), 0, "{source}");
    }
}

#[test]
fn any_other_projection_keeps_its_guard() {
    for source in [
        "return [for x in xs => nil]",
        "return [for x in xs => x]",
        "return [for x in xs => x * 2]",
        "return [for x in xs => 'a' .. x]",
        "return [for x in xs => f(x)]",
        "return [for x in xs => ('a'):rep(x)]",
        "return [for x in xs => x :: number]",
        "return [for x in xs => 1 or x]",
        "return [for x in xs => x and 1]",
        "return [for x in xs => 1 and x]",
        "return [for x in xs => x == 1 and x.y and x == 2]",
        "return [for x in xs => if x then 1 else x]",
        "return [for x in xs => if x then 1 elseif y then x else 2]",
        "return [for x in xs => sum[for y in {} => 1]]",
        "return [for i, v in enumerate(xs) => v]",
        "return [for i in range(1, 3) => i + y]",
        // Bound again, or assigned: no longer known to be a number.
        "return [for i in range(1, 3) for i in xs => i]",
        "return [for i in range(1, 3) if (function() i = nil return true end)() => i]",
        "return [for i in range(1, 3) => if f(function() i = nil end) then i else 1]",
        "return into(t)[for x in xs => x]",
    ] {
        assert_eq!(guards(source), 1, "{source}");
    }
}

#[test]
fn a_nil_projection_raises_in_every_form() {
    let source = r#"
        local message = ...
        local calls = 0
        local function p(x) calls += 1 if x == 2 then return nil end return x end
        local xs: {number} = { 1, 2, 3 }
        local forms = {
            function() return [for x in xs => p(x)] end,
            function() return [for x in xs if x > 0 => p(x)] end,
            function() return [for x in xs for y in {x} => p(y)] end,
            function() return [for i in range(1, 3) => p(i)] end,
            function() return [for i, x in enumerate(xs) => p(x)] end,
            function() return [for x in xs[1:3] => p(x)] end,
            function() return #[for x in xs => p(x)] end,
            function() return sum[for x in xs => p(x)] end,
            function() return min[for x in xs => p(x)] end,
        }
        for at, form in forms do
            calls = 0
            local ok, e = pcall(form)
            assert(not ok and string.find(e, message, 1, true), `{at}: {e}`)
            assert(string.find(e, `:{6 + at}:`, 1, true), `{at}: {e}`)
            assert(calls == 2, at)
        end
        -- A sink's destination is the caller's: nothing is written before the error.
        local t = { 7, 8, 9 }
        assert(not pcall(function() return into(t)[for x in xs => p(x)] end))
        assert(t[1] == 1 and t[2] == 8 and t[3] == 9)
        -- A nil made by a metamethod still raises.
        local odd = setmetatable({}, { __mul = function() return nil end, __concat = function() return nil end })
        assert(not pcall(function() return [for x in {odd} => x * 2] end))
        assert(not pcall(function() return [for x in {odd} => x .. "a"] end))
        assert(not pcall(function() return [for i in range(1, 2) => odd * i] end))
        assert(not pcall(function()
            local function clear(f) f() return true end
            return [for i in range(1, 3) => if clear(function() i = nil end) then i else 1]
        end))
    "#;
    let program = source.replacen("local message = ...", &format!("local message = {MESSAGE:?}"), 1);
    Runtime::new().unwrap().exec(&program).unwrap();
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
        let chunk = stack.load_source("=exec", &program, &CompileOptions::default()).unwrap();
        chunk.invoke::<(), _>(&stack, ()).unwrap();
    }
}

#[test]
fn many_number_bindings_compile_in_linear_time() {
    // Each projection operand looks its name up among the bindings, and each binding counts how
    // often its name is bound. Every clause nests, which takes a thread's stack in a debug build.
    let source = |n: usize| {
        let clauses = (0..n).map(|k| format!(" for a{k} in range(1, 2)")).collect::<Vec<_>>().concat();
        let sum = (0..n).map(|k| format!("a{k}")).collect::<Vec<_>>().join(" + ");
        format!("local xs = [{clauses} => {sum}]")
    };
    let time = move |n: usize| {
        let source = source(n);
        (0..3)
            .map(|_| {
                let start = std::time::Instant::now();
                let _ = l3i::source::compile(&source, &l3i::source::CompileOptions::default());
                start.elapsed()
            })
            .min()
            .unwrap()
    };
    // WebAssembly has no threads, and the stack it has would not hold this many clauses.
    if cfg!(target_family = "wasm") {
        return;
    }
    let thread = std::thread::Builder::new().stack_size(256 << 20);
    let measured = thread.spawn(move || crate::grows_linearly(time, 2000)).unwrap().join().unwrap();
    measured.unwrap_or_else(|measured| panic!("number bindings: {measured}"));
}
