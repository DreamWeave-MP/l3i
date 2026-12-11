//! Execution, not compilation, of eager projections, filtered projections and fused lengths.
//! Inputs are dense non-nil arrays; the even predicate accepts half the input. Unchecked
//! loops are best-obvious baselines for this data, not the full comprehension nil contract.
//! Callback cases use the same pure pred/transform and filter *before* transforming.
//! Two-pass filter-then-map changes callback ordering: equivalent for these pure callbacks,
//! not arbitrary side effects. No transform-then-filter comparison is made.

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput, criterion_group};
use l3i::Runtime;
use l3i::value::Table;

const ITEMS: u64 = 4096;
const NIL_GUARD: &str =
    "if value == nil then error(\"L3i comprehension projection produced nil; filter nil explicitly\") end";

// The shared perf shim currently declares the x86-64 Linux syscall number.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::counter;

fn retired_instructions(label: &str, runtime: &Runtime, invoke: &mut dyn FnMut()) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use counter::{Counter, PERF_COUNT_HW_INSTRUCTIONS, PERF_TYPE_HARDWARE};
        let Some(counter) = Counter::open(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS) else {
            eprintln!("instructions {label}: hardware counter unavailable (permissions or PMU)");
            return;
        };
        let mut rounds = [0u64; 7];
        for round in &mut rounds {
            runtime.collect_garbage();
            *round = counter.measure(&mut || {
                for _ in 0..128 {
                    invoke();
                }
            });
        }
        rounds.sort_unstable();
        eprintln!(
            "instructions {label}: per-call min/median/max {}/{}/{} (128 calls/round, host boundary and incremental GC included)",
            rounds[0] / 128,
            rounds[3] / 128,
            rounds[6] / 128
        );
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (runtime, invoke);
        eprintln!("instructions {label}: hardware counter unsupported on this platform");
    }
}

#[derive(Clone, Copy)]
enum Output {
    Dense,
    Filtered,
    Count,
    Sum,
    Slice,
    SliceSum,
    /// The least transformed even value: 4.
    Min,
    /// Whether any value exceeds half the input: true, decided halfway.
    Any,
}

fn runtime() -> Runtime {
    let runtime = Runtime::new().unwrap();
    runtime
        .initialize(&format!(
            r"values = table.create({ITEMS})
            for i = 1, {ITEMS} do values[i] = i end
            -- Held one level below the globals: `luaL_sandbox` makes every table that is itself a
            -- global read-only, and the sink cases write into this one on every call.
            sink = {{ out = table.create({ITEMS}) }}
            function pred(x) return x % 2 == 0 end
            function transform(x) return x * 2 end
            function filter(src, predicate)
                local out = table.create(#src) local j = 0
                for i = 1, #src do
                    local x = src[i]
                    if predicate(x) then j += 1 out[j] = x end
                end
                return out
            end
            function map(src, project)
                local out = table.create(#src)
                for i = 1, #src do
                    local value = project(src[i]) {NIL_GUARD} out[i] = value
                end
                return out
            end
            function map_filtered(src, predicate, project)
                local out = table.create(#src) local j = 0
                for i = 1, #src do
                    local x = src[i]
                    if predicate(x) then
                        local value = project(x) {NIL_GUARD} j += 1 out[j] = value
                    end
                end
                return out
            end"
        ))
        .unwrap();
    // Hosts run scripts in a safe environment, where Luau's builtin fast calls fire (`typeof`,
    // `math.*`, `buffer.*`); a bare runtime has none, and would charge every builtin a full
    // call. Sandboxed after the setup chunk, since it also makes the globals read-only.
    runtime.sandbox_globals().unwrap();
    runtime
}

fn bench_case(group: &mut BenchmarkGroup<'_, WallTime>, label: &str, body: &str, output: Output) {
    // Each candidate owns a VM; other candidates cannot leave garbage or roots in its heap.
    let runtime = runtime();
    let function = runtime.load_function(&format!("return function() {body} end")).unwrap();
    let expected_len = match output {
        Output::Dense => ITEMS,
        Output::Filtered
        | Output::Count
        | Output::Sum
        | Output::Slice
        | Output::SliceSum
        | Output::Min
        | Output::Any => ITEMS / 2,
    };
    let validation = match output {
        Output::Count => format!("assert(result == {expected_len})"),
        Output::Min => "assert(result == 4)".to_owned(),
        Output::Any => "assert(result == true)".to_owned(),
        Output::Sum => {
            let n = ITEMS / 2;
            let expected_sum = 2 * n * (n + 1); // sum of (2k)*2 for k=1..n
            format!("assert(result == {expected_sum})")
        }
        Output::SliceSum => {
            let first = ITEMS / 4 + 1;
            let last = ITEMS * 3 / 4;
            let expected_sum = (first + last) * expected_len / 2;
            format!("assert(result == {expected_sum})")
        }
        Output::Slice => {
            let offset = ITEMS / 4;
            format!(
                "assert(#result == {expected_len}) for i = 1, {expected_len} do assert(result[i] == i + {offset}) end"
            )
        }
        Output::Dense | Output::Filtered => {
            let scale = if matches!(output, Output::Dense) { 2 } else { 4 };
            format!(
                "assert(#result == {expected_len}) \
                 for i = 1, {expected_len} do assert(result[i] == i * {scale}) end"
            )
        }
    };
    // Validate every output element outside timing, using exactly the benchmark body.
    runtime.exec(&format!("local f = (function() {body} end) local result = f() {validation}")).unwrap();

    // Runtime loading/exec helpers acquire their own root stack. Open ours only afterwards.
    let stack = runtime.stack();
    let top = stack.top();
    let mut invoke_and_drop = || match output {
        Output::Count | Output::Sum | Output::SliceSum | Output::Min => {
            std::hint::black_box(function.invoke::<f64, _>(&stack, ()).unwrap());
        }
        Output::Any => {
            std::hint::black_box(function.invoke::<bool, _>(&stack, ()).unwrap());
        }
        Output::Dense | Output::Filtered | Output::Slice => {
            drop(std::hint::black_box(function.invoke::<Table, _>(&stack, ()).unwrap()));
        }
    };
    invoke_and_drop(); // Prime the result registry slot before checking retention.
    runtime.collect_garbage();
    let before = runtime.total_bytes();
    for _ in 0..128 {
        invoke_and_drop();
        assert_eq!(stack.top(), top, "{label}: call frame leaked stack slots");
    }
    runtime.collect_garbage();
    let after = runtime.total_bytes();
    eprintln!("harness {label}: stack {top}->{}, post-GC bytes {before}->{after}", stack.top());
    retired_instructions(label, &runtime, &mut invoke_and_drop);

    group.bench_function(label, |b| {
        // Full GC is outside each timing batch, including warmup. Normal incremental GC
        // stays enabled INSIDE: allocation-heavy cases pay their steady-state cost.
        // Criterion iter drops each returned Table in the timer, releasing its registry
        // pin. Lua frees the table later via GC. iter_with_large_drop would retain all
        // those pins, changing heap pressure and liveness, so deliberately do not use it.
        runtime.collect_garbage();
        match output {
            Output::Count | Output::Sum | Output::SliceSum | Output::Min => {
                b.iter(|| function.invoke::<f64, _>(&stack, ()).unwrap());
            }
            Output::Any => b.iter(|| function.invoke::<bool, _>(&stack, ()).unwrap()),
            Output::Dense | Output::Filtered | Output::Slice => {
                b.iter(|| function.invoke::<Table, _>(&stack, ()).unwrap());
            }
        }
        assert_eq!(stack.top(), top);
    });
}

fn eager_list_comprehensions(c: &mut Criterion) {
    dense_comparisons(c);
    filtered_comparisons(c);
    count_comparisons(c);
    sum_comparisons(c);
    callback_comparisons(c);
    indexed_generator_comparisons(c);
    slice_comparisons(c);
}

fn slice_comparisons(c: &mut Criterion) {
    let first = ITEMS / 4 + 1;
    let last = ITEMS * 3 / 4;
    let count = ITEMS / 2;
    let mut slices = c.benchmark_group("comprehension_slices");
    slices.throughput(Throughput::Elements(count));
    bench_case(&mut slices, "l3i standalone table.move", &format!("return values[{first}:{last}]"), Output::Slice);
    bench_case(
        &mut slices,
        "handwritten table.move",
        &format!(
            "local src = values local out = table.create({count}) table.move(src, {first}, {last}, 1, out) return out"
        ),
        Output::Slice,
    );
    bench_case(
        &mut slices,
        "handwritten scalar copy",
        &format!(
            "local src = values local out = table.create({count}) local j = 0 \
             for i = {first}, {last} do j += 1 out[j] = src[i] end return out"
        ),
        Output::Slice,
    );
    bench_case(
        &mut slices,
        "l3i fused slice sum",
        &format!("return sum[for x in values[{first}:{last}] => x]"),
        Output::SliceSum,
    );
    bench_case(
        &mut slices,
        "handwritten fused checked sum",
        &format!(
            "local src = values local first, last = {first}, {last} \
             if typeof(src) ~= 'table' then error('JSL slice source must be a table') end \
             if typeof(first) ~= 'number' or first % 1 ~= 0 then error('JSL slice first bound must be a finite integer') end \
             if typeof(last) ~= 'number' or last % 1 ~= 0 then error('JSL slice last bound must be a finite integer') end \
             local len = #src if first < 1 then first = 1 end if last > len then last = len end \
             local total = 0 for i = first, last do \
             local value = src[i] {NIL_GUARD} total += value end return total"
        ),
        Output::SliceSum,
    );
    bench_case(
        &mut slices,
        "materialized slice then checked sum",
        &format!(
            "local part = values[{first}:{last}] local total = 0 \
             for i = 1, #part do local value = part[i] {NIL_GUARD} total += value end return total"
        ),
        Output::SliceSum,
    );
    slices.finish();
}

fn indexed_generator_comparisons(c: &mut Criterion) {
    let mut indexed = c.benchmark_group("comprehension_indexed_generators");
    indexed.throughput(Throughput::Elements(ITEMS));
    bench_case(&mut indexed, "l3i enumerate", "return [for i, value in enumerate(values) => i + value]", Output::Dense);
    bench_case(
        &mut indexed,
        "handwritten enumerate",
        "local src = values local n = #src local out = table.create(n) \
         for i = 1, n do local value = src[i] out[i] = i + value end return out",
        Output::Dense,
    );
    bench_case(
        &mut indexed,
        "l3i zipShortest",
        "return [for a, b in zipShortest(values, values) => a + b]",
        Output::Dense,
    );
    bench_case(
        &mut indexed,
        "handwritten zip",
        "local left, right = values, values local n = math.min(#left, #right) local out = table.create(n) \
         for i = 1, n do out[i] = left[i] + right[i] end return out",
        Output::Dense,
    );
    indexed.finish();
}

fn dense_comparisons(c: &mut Criterion) {
    let mut dense = c.benchmark_group("comprehension_dense");
    dense.throughput(Throughput::Elements(ITEMS));
    bench_case(&mut dense, "l3i projection nil-checked", "return [for x in values => x * 2]", Output::Dense);
    bench_case(
        &mut dense,
        "handwritten preallocated unchecked",
        "local src = values local n = #src local out = table.create(n) \
         for i = 1, n do local x = src[i] out[i] = x * 2 end return out",
        Output::Dense,
    );
    bench_case(
        &mut dense,
        "handwritten preallocated nil-checked",
        &format!(
            "local src = values local n = #src local out = table.create(n) \
                  for i = 1, n do local x = src[i] local value = x * 2 {NIL_GUARD} out[i] = value end return out"
        ),
        Output::Dense,
    );
    dense.finish();
}

fn filtered_comparisons(c: &mut Criterion) {
    let mut filtered = c.benchmark_group("comprehension_filtered");
    filtered.throughput(Throughput::Elements(ITEMS));
    bench_case(
        &mut filtered,
        "l3i fused nil-checked",
        "return [for x in values if x % 2 == 0 => x * 2]",
        Output::Filtered,
    );
    for (label, guard) in [("handwritten fused unchecked", ""), ("handwritten fused nil-checked", NIL_GUARD)] {
        bench_case(
            &mut filtered,
            label,
            &format!(
                "local src = values local n = #src local out = table.create(n) local j = 0 \
                      for i = 1, n do local x = src[i] if x % 2 == 0 then \
                      local value = x * 2 {guard} j += 1 out[j] = value end end return out"
            ),
            Output::Filtered,
        );
    }
    bench_case(
        &mut filtered,
        "table.insert growing unchecked",
        "local src = values local out = {} \
         for i = 1, #src do local x = src[i] if x % 2 == 0 then table.insert(out, x * 2) end end return out",
        Output::Filtered,
    );
    filtered.finish();
}

fn count_comparisons(c: &mut Criterion) {
    let mut count = c.benchmark_group("comprehension_count");
    count.throughput(Throughput::Elements(ITEMS));
    bench_case(
        &mut count,
        "l3i fused length nil-checked",
        "return #[for x in values if x % 2 == 0 => x * 2]",
        Output::Count,
    );
    // The local binding deliberately prevents syntactic #comprehension fusion.
    bench_case(
        &mut count,
        "l3i materialized then length",
        "local out = [for x in values if x % 2 == 0 => x * 2] return #out",
        Output::Count,
    );
    bench_case(
        &mut count,
        "handwritten fused count nil-checked",
        &format!(
            "local src = values local n = 0 \
                  for i = 1, #src do local x = src[i] if x % 2 == 0 then \
                  local value = x * 2 {NIL_GUARD} n += 1 end end return n"
        ),
        Output::Count,
    );
    count.finish();
}

fn sum_comparisons(c: &mut Criterion) {
    let mut sum = c.benchmark_group("comprehension_sum");
    sum.throughput(Throughput::Elements(ITEMS));
    bench_case(
        &mut sum,
        "l3i fused sum nil-checked",
        "return sum[for x in values if x % 2 == 0 => x * 2]",
        Output::Sum,
    );
    bench_case(
        &mut sum,
        "handwritten fused sum nil-checked",
        &format!(
            "local src = values local total = 0 \
                  for i = 1, #src do local x = src[i] if x % 2 == 0 then \
                  local value = x * 2 {NIL_GUARD} total += value end end return total"
        ),
        Output::Sum,
    );
    bench_case(
        &mut sum,
        "materialized comprehension then sum",
        "local projected = [for x in values if x % 2 == 0 => x * 2] local total = 0 \
         for i = 1, #projected do total += projected[i] end return total",
        Output::Sum,
    );
    sum.finish();
}

fn callback_comparisons(c: &mut Criterion) {
    let mut callbacks = c.benchmark_group("comprehension_filtered_callbacks");
    callbacks.throughput(Throughput::Elements(ITEMS));
    bench_case(
        &mut callbacks,
        "l3i fused nil-checked",
        "local pred, transform = pred, transform return [for x in values if pred(x) => transform(x)]",
        Output::Filtered,
    );
    bench_case(
        &mut callbacks,
        "handwritten fused nil-checked",
        &format!(
            "local pred, transform = pred, transform local src = values \
                  local out = table.create(#src) local j = 0 \
                  for i = 1, #src do local x = src[i] if pred(x) then \
                  local value = transform(x) {NIL_GUARD} j += 1 out[j] = value end end return out"
        ),
        Output::Filtered,
    );
    bench_case(
        &mut callbacks,
        "map_filtered fused helper nil-checked",
        "return map_filtered(values, pred, transform)",
        Output::Filtered,
    );
    bench_case(
        &mut callbacks,
        "filter then map two-pass nil-checked",
        "return map(filter(values, pred), transform)",
        Output::Filtered,
    );
    callbacks.finish();
}

fn sink_comparisons(c: &mut Criterion) {
    let mut sinks = c.benchmark_group("comprehension_sinks");
    sinks.throughput(Throughput::Elements(ITEMS));
    // The destination is a persistent table reused across calls, as a steady-state caller holds it.
    bench_case(
        &mut sinks,
        "l3i sink nil-checked",
        "return into(sink.out)[for x in values if x % 2 == 0 => x * 2]",
        Output::Filtered,
    );
    bench_case(
        &mut sinks,
        "handwritten reuse loop nil-checked",
        &format!(
            "local src, out = values, sink.out local len = #out local j = 0 \
             for i = 1, #src do local x = src[i] if x % 2 == 0 then \
             local value = x * 2 {NIL_GUARD} j += 1 out[j] = value end end \
             for i = j + 1, len do out[i] = nil end return out"
        ),
        Output::Filtered,
    );
    bench_case(
        &mut sinks,
        "materialize then copy into destination",
        "local tmp = [for x in values if x % 2 == 0 => x * 2] local out = sink.out local len = #out \
         table.move(tmp, 1, #tmp, 1, out) for i = #tmp + 1, len do out[i] = nil end return out",
        Output::Filtered,
    );
    sinks.finish();
}

fn reducer_comparisons(c: &mut Criterion) {
    let mut reducers = c.benchmark_group("comprehension_reducers");
    reducers.throughput(Throughput::Elements(ITEMS));
    bench_case(&mut reducers, "l3i min nil-checked", "return min[for x in values if x % 2 == 0 => x * 2]", Output::Min);
    bench_case(
        &mut reducers,
        "handwritten min nil-checked",
        &format!(
            "local src = values local least = nil for i = 1, #src do local x = src[i] if x % 2 == 0 then \
             local value = x * 2 {NIL_GUARD} if least == nil or value < least then least = value end end end \
             if least == nil then error('empty') end return least"
        ),
        Output::Min,
    );
    bench_case(
        &mut reducers,
        "materialize then math.min",
        "local all = [for x in values if x % 2 == 0 => x * 2] return math.min(table.unpack(all))",
        Output::Min,
    );
    let half = ITEMS / 2;
    bench_case(
        &mut reducers,
        "l3i any nil-checked",
        &format!("return any[for x in values => x > {half}]"),
        Output::Any,
    );
    bench_case(
        &mut reducers,
        "handwritten any nil-checked",
        &format!(
            "local src = values for i = 1, #src do local value = src[i] > {half} {NIL_GUARD} \
             if value then return true end end return false"
        ),
        Output::Any,
    );
    bench_case(
        &mut reducers,
        "l3i first nil-checked",
        &format!("return first[for x in values if x > {half} => x - {half} + 3]"),
        Output::Min,
    );
    bench_case(
        &mut reducers,
        "handwritten first nil-checked",
        &format!(
            "local src = values for i = 1, #src do local x = src[i] if x > {half} then \
             local value = x - {half} + 3 {NIL_GUARD} return value end end error('empty')"
        ),
        Output::Min,
    );
    bench_case(&mut reducers, "l3i keyed nil-checked", "return keyed[for x in values => x + 0, x * 2]", Output::Dense);
    bench_case(
        &mut reducers,
        "handwritten keyed nil-checked",
        &format!(
            "local src = values local out = {{}} for i = 1, #src do local x = src[i] local key = x + 0 local value = x * 2 \
             if key == nil then error('key') end out[key] = value {NIL_GUARD} end return out"
        ),
        Output::Dense,
    );
    reducers.finish();
}

criterion_group!(benches, eager_list_comprehensions, sink_comparisons, reducer_comparisons);
