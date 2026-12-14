//! L3i's first surface-syntax experiment: eager optimizer-visible list comprehensions.

use l3i::Runtime;
use std::cell::Cell;
use std::rc::Rc;

use l3i::debug::{DebugAction, DebugInfo, DebugScope, HookSet, RuntimeHooks};
use l3i::stack::Stack;

#[test]
fn numeric_range_generators_lower_to_numeric_loops_with_exact_semantics() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local range = function() error("captured range") end
        local events = {}
        local function bound(label, value) table.insert(events, label) return value end
        local forward = [for i in range(bound("first", 2), bound("last", 6), bound("step", 2)) => i]
        assert(#forward == 3 and forward[1] == 2 and forward[2] == 4 and forward[3] == 6)
        assert(table.concat(events, ",") == "first,last,step")
        local reverse = [for i in range(5, 1, -2) => i]
        assert(#reverse == 3 and reverse[1] == 5 and reverse[3] == 1)
        assert(#[for i in range(1, 5) if i % 2 == 1 => i * 2] == 3)
        assert(sum[for i in range(1, 5) if i % 2 == 1 => i * 2] == 18)
        local nested = [for outer in {2, 3} for inner in range(1, outer) => outer * 10 + inner]
        assert(#nested == 5 and nested[1] == 21 and nested[5] == 33)
        local ok, message = pcall(function() return [for i in range(1, 2, 0) => i] end)
        assert(not ok and string.find(tostring(message), "range step must not be zero", 1, true))
    "#,
        )
        .unwrap();
}

#[test]
fn colons_inside_reducer_comprehensions_are_not_slices() {
    // A Name before `[for` once let the standalone slice scanner claim the whole comprehension
    // when a method call put a colon inside its brackets.
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local Box = {}
        Box.__index = Box
        function Box:get() return self.v end
        local xs = { setmetatable({ v = 2 }, Box), setmetatable({ v = 5 }, Box) }
        assert(sum[for x in xs => x:get()] == 7)
        assert(max[for x in xs => x:get()] == 5)
        assert(any[for x in xs => x:get() == 5])
        local words = [for s in { "a", "b" } => s:upper()]
        assert(words[1] == "A" and words[2] == "B")
    "#,
        )
        .unwrap();
}

#[test]
fn enumerate_generators_lower_to_indexed_loops() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local calls = 0
        local function values()
            calls += 1
            return { 4, 5, 6 }
        end
        local pairs = [for i, value in enumerate(values()) => i * 10 + value]
        assert(calls == 1 and #pairs == 3)
        assert(pairs[1] == 14 and pairs[2] == 25 and pairs[3] == 36)
        local filtered = [for i, value in enumerate({2, 4, 6}) if i > 1 => value]
        assert(#filtered == 2 and filtered[1] == 4 and filtered[2] == 6)
        assert(#[for i, value in enumerate({2, 4, 6}) => i] == 3)
        assert(sum[for i, value in enumerate({2, 4, 6}) => i + value] == 18)
        local nested = [for outer in {{7, 8}} for i, value in enumerate(outer) => value + i]
        assert(#nested == 2 and nested[1] == 8 and nested[2] == 10)
    ",
        )
        .unwrap();
}

#[test]
fn zip_generators_lower_to_indexed_loops_with_explicit_length_rules() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local calls = 0
        local function left() calls += 1 return {10, 20, 30} end
        local shortest = [for a, b in zipShortest(left(), {1, 2}) => a + b]
        assert(calls == 1 and #shortest == 2 and shortest[1] == 11 and shortest[2] == 22)
        local strict = [for a, b, c in zipStrict({1, 2}, {10, 20}, {100, 200}) => a + b + c]
        assert(#strict == 2 and strict[1] == 111 and strict[2] == 222)
        local ok, message = pcall(function()
            return [for a, b in zipStrict({1}, {2, 3}) => a + b]
        end)
        assert(not ok and string.find(tostring(message), "zipStrict inputs must have equal lengths", 1, true))
        -- A shorter later argument is as unequal as a shorter first one.
        for _, mismatched in { {{1, 2}, {1}}, {{1, 2}, {1, 2}, {1}}, {{1, 2}, {1}, {1, 2}} } do
            ok, message = pcall(function()
                return [for a, b, c in zipStrict(mismatched[1], mismatched[2], mismatched[3] or mismatched[2]) => a]
            end)
            assert(not ok and string.find(tostring(message), "zipStrict inputs must have equal lengths", 1, true))
        end
        assert(sum[for a, b in zipShortest({1, 2, 3}, {10, 20}) => a + b] == 33)
    "#,
        )
        .unwrap();
}

#[test]
fn inclusive_slices_fuse_into_comprehension_consumers() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local calls = 0
        local function source() calls += 1 return {10, 20, 30, 40, 50} end
        local values = [for x in source()[2:4] => x * 2]
        assert(calls == 1, 'source')
        assert(#values == 3, 'length')
        assert(values[1] == 40 and values[3] == 80, 'values')
        assert(sum[for x in {1, 2, 3, 4, 5}[2:4] if x > 2 => x] == 7, 'sum')
        assert(#[for x in {1, 2, 3, 4, 5}[99:100] => x] == 0, 'high')
        assert(#[for x in {1, 2, 3}[3:1] => x] == 0, 'reverse')
    ",
        )
        .unwrap();
}

/// A comprehension or slice lowers to a function call, which forwards the varargs its body
/// uses. A `...` that a function literal inside it owns, or that is a type pack, is not the
/// enclosing function's, and a function without varargs keeps compiling.
#[test]
fn comprehensions_and_slices_use_the_enclosing_varargs() {
    Runtime::new()
        .unwrap()
        .exec(
            r"
        local function count(...) return [for x in {1, 2} => x + select('#', ...)] end
        local counted = count('a', 'b', 'c')
        assert(counted[1] == 4 and counted[2] == 5)
        local function front(...) local all = {...} return all[1:select('#', ...)] end
        local kept = front(7, 8)
        assert(#kept == 2 and kept[2] == 8)
        local function total(...) return sum[for x in {...} => x] end
        assert(total(1, 2, 3) == 6)
        local function fill(...) local _, written = into(select(1, ...), 'u8')[for x in {5, 6} => x] return written end
        assert(fill(buffer.create(2)) == 2)
        local function owned(values) return [for x in values => function(...) return select('#', ...) + x end] end
        assert(owned({1})[1](1, 2) == 3)
        local function typed(values) return [for x in values => (x :: any) :: (...number) -> ()] end
        assert(#typed({print}) == 1)
    ",
        )
        .unwrap();
}

#[test]
fn standalone_slices_materialize_dense_tables_with_single_evaluation() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local calls = 0
        local function source() calls += 1 return {10, 20, 30, 40} end
        local captured = 0
        local table = {create = function() captured += 1 return {} end, move = function() captured += 1 end}
        local typeof = function() captured += 1 return "table" end
        local part = source()[2:3]
        assert(calls == 1 and captured == 0 and #part == 2 and part[1] == 20 and part[2] == 30)
        local high = ({1, 2, 3})[99:100]
        assert(#high == 0)
        local key = {method = function() return 1 end}
        assert(({9})[key:method()] == 9)
        -- The source is the whole prefix chain before the bracket.
        local nested = {a = {1, 2, 3}, get = function(self) return self.a end}
        local chained = nested.a[1:2]
        assert(#chained == 2 and chained[1] == 1 and chained[2] == 2)
        local viaMethod = nested:get()[2:3]
        assert(#viaMethod == 2 and viaMethod[1] == 2 and viaMethod[2] == 3)
        local viaCall = (function() return nested end)().a[3:3]
        assert(#viaCall == 1 and viaCall[1] == 3)
        local deep = {{{1, 2, 3}}}
        local indexed = deep[1][1][1:2]
        assert(#indexed == 2 and indexed[2] == 2)
        local viaField = nested["a"][2:2]
        assert(#viaField == 1 and viaField[1] == 2)
        -- A slice of a slice lowers the outer one around the inner.
        local twice = ({1, 2, 3, 4})[1:3][2:3]
        assert(#twice == 2 and twice[1] == 2 and twice[2] == 3)
        local thrice = ({1, 2, 3, 4, 5})[1:5][2:5][1:2]
        assert(#thrice == 2 and thrice[1] == 2 and thrice[2] == 3)
        local chainedTwice = nested.a[1:3][3:3]
        assert(#chainedTwice == 1 and chainedTwice[1] == 3)
        local mixed = nested.a[1:3][1:2][2:2]
        assert(#mixed == 1 and mixed[1] == 2)
        -- A slice that starts a statement right after an expression is its own statement.
        local grid = {{1}, {2}, {3}}
        local before = print
        grid[2:3][1][1] = 5
        assert(grid[2][1] == 5 and before == print)
    "#,
        )
        .unwrap();
}

#[test]
fn standalone_buffer_slices_copy_inclusive_one_based_byte_ranges() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local input = buffer.create(5)
        for i = 0, 4 do buffer.writeu8(input, i, 10 + i) end
        local builtinBuffer = buffer
        local calls, captured = 0, 0
        local function source() calls += 1 return input end
        local buffer = {
            create = function() captured += 1 end,
            copy = function() captured += 1 end,
            len = function() captured += 1 end,
        }
        local part = source()[2:4]
        assert(calls == 1 and captured == 0)
        assert(typeof(part) == "buffer" and builtinBuffer.len(part) == 3)
        assert(builtinBuffer.readu8(part, 0) == 11 and builtinBuffer.readu8(part, 2) == 13)
        local empty = input[99:100]
        assert(builtinBuffer.len(empty) == 0)
        assert(sum[for byte in input[1:2] => byte] == 21)
        -- `lo:hi()` reads as a stock method call on `lo` (the dialect page, "Slices"), but with a kind
        -- after it the content is no stock expression, so it is the typed slice it looks like.
        local lo = 2
        local function hi() return 4 end
        local typed = input[lo:hi(), 'u8']
        assert(builtinBuffer.len(typed) == 3 and builtinBuffer.readu8(typed, 0) == 11)
        local ok = pcall(function() return input[lo:hi()] end)
        assert(not ok, 'a method call on a number fails at runtime')
    "#,
        )
        .unwrap();
}

#[test]
fn slice_sources_and_bounds_have_identical_checked_semantics_for_every_consumer() {
    for expression in [
        "values[first:last]",
        "[for x in values[first:last] => x]",
        "sum[for x in values[first:last] => x]",
        "#[for x in values[first:last] => x]",
    ] {
        let runtime = Runtime::new().unwrap();
        runtime
            .exec(&format!(
                r#"
            local values = {{10, 20, 30}}
            local first, last
            local function failure(firstValue, lastValue, expected)
                first, last = firstValue, lastValue
                local ok, message = pcall(function() return {expression} end)
                assert(not ok and string.find(tostring(message), expected, 1, true), tostring(message))
            end
            failure(1.5, 2, "slice first bound must be a finite integer")
            failure(0 / 0, 2, "slice first bound must be a finite integer")
            failure(math.huge, 2, "slice first bound must be a finite integer")
            failure("1", 2, "slice first bound must be a finite integer")
            failure(1, 2.5, "slice last bound must be a finite integer")
            failure(1, -math.huge, "slice last bound must be a finite integer")
        "#,
            ))
            .unwrap();
    }

    for expression in ["source[1:1]", "sum[for x in source[1:1] => x]"] {
        let runtime = Runtime::new().unwrap();
        runtime
            .exec(&format!(
                r#"
            local source = "not a table"
            local ok, message = pcall(function() return {expression} end)
            assert(not ok and string.find(tostring(message), "slice source must be a table", 1, true))
        "#,
            ))
            .unwrap();
    }
}

#[test]
fn slices_evaluate_source_then_bounds_then_length_once() {
    for expression in ["source()[(first()):(last())]", "sum[for x in source()[(first()):(last())] => x]"] {
        let runtime = Runtime::new().unwrap();
        runtime
            .exec(&format!(
                r#"
            local events = {{}}
            local function mark(name) events[#events + 1] = name end
            local function source()
                mark("source")
                return setmetatable({{10, 20, 30}}, {{__len = function() mark("length") return 3 end}})
            end
            local function first() mark("first") return 1 end
            local function last() mark("last") return 2 end
            local result = {expression}
            assert(table.concat(events, ",") == "source,first,last,length", table.concat(events, ","))
        "#,
            ))
            .unwrap();
    }
}

#[test]
fn dependent_slice_generators_recompute_bounds_at_the_nested_loop_position() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local events = {}
        local rows = {{values = {1, 2, 3}, first = 2}, {values = {10, 20}, first = 1}}
        local function source(row) events[#events + 1] = "source" .. row.first return row.values end
        local function first(row) events[#events + 1] = "first" .. row.first return row.first end
        local function last(row) events[#events + 1] = "last" .. row.first return #row.values end
        local total = sum[for row in rows for x in source(row)[first(row):last(row)] => x]
        assert(total == 35)
        assert(table.concat(events, ",") == "source2,first2,last2,source1,first1,last1")
    "#,
        )
        .unwrap();
}

#[test]
fn language_operations_cannot_be_captured_by_user_bindings() {
    for consume in ["", "#", "sum"] {
        let runtime = Runtime::new().unwrap();
        runtime
            .exec(&format!(
                r#"
            local calls = 0
            local error = function(_) calls += 1 end
            local table = {{create = function(_) calls += 1 return {{99}} end}}
            local ok, message = pcall(function()
                return {consume}[for x in {{1}} => nil]
            end)
            assert(not ok and string.find(tostring(message), "comprehension projection produced nil", 1, true))
            assert(calls == 0, "generated operations used user bindings")
        "#
            ))
            .unwrap();
    }
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local calls = 0
        local table = {create = function(_) calls += 1 return {99} end}
        local materialized = [for x in {} => x]
        local fused = #[for x in {} => x]
        assert(#materialized == 0 and fused == 0 and calls == 0)
        local ok, message = pcall(function()
            return [for error in {function(_) calls += 1 end} => nil]
        end)
        assert(not ok and string.find(tostring(message), "comprehension projection produced nil", 1, true))
        assert(calls == 0)
        local copied = [for x in {1, 2} => table.create(x)[1]]
        assert(copied[1] == 99 and copied[2] == 99 and calls == 2, "copied calls must retain lexical lookup")
    "#,
        )
        .unwrap();
}

struct InstructionCounter(Rc<Cell<u64>>);

impl RuntimeHooks for InstructionCounter {
    fn debug_step(&self, _stack: &Stack<'_>, _info: &DebugInfo) -> DebugAction {
        self.0.set(self.0.get() + 1);
        DebugAction::Continue
    }
}

fn executed_instructions(body: &str, items: u32) -> u64 {
    let runtime = Runtime::new().unwrap();
    runtime.initialize(&format!("values = table.create({items}) for i = 1, {items} do values[i] = i end")).unwrap();
    let function = runtime.load_function(&format!("return function() {body} end")).unwrap();
    let steps = Rc::new(Cell::new(0));
    runtime.set_hooks(InstructionCounter(steps.clone()), HookSet::DEBUGGER);
    let thread = runtime.new_thread().unwrap();
    let stack = runtime.stack();
    // Debug callbacks lease the running thread's stack; run on a coroutine, not the
    // already-leased host root stack, exactly as a host-driven debugger does.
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

#[test]
fn executed_instruction_counts_have_no_per_element_wrapper_overhead() {
    let guard = "if value == nil then error('L3i comprehension projection produced nil; filter nil explicitly') end";
    for items in [0, 1, 32, 4096] {
        let dense = executed_instructions("return [for x in values => x * 2]", items);
        let dense_loop = executed_instructions(
            &format!(
                "local src = values local n = #src local out = table.create(n) \
             for i = 1, n do local x = src[i] local value = x * 2 {guard} out[i] = value end return out"
            ),
            items,
        );
        let unchecked = executed_instructions(
            "local src = values local n = #src local out = table.create(n) \
             for i = 1, n do out[i] = src[i] * 2 end return out",
            items,
        );
        let filtered = executed_instructions("return [for x in values if x % 2 == 0 => x * 2]", items);
        let filtered_loop = executed_instructions(
            &format!(
                "local src = values local n = #src local out = table.create(n) local j = 0 \
             for i = 1, n do local x = src[i] if x % 2 == 0 then \
             local value = x * 2 {guard} j += 1 out[j] = value end end return out"
            ),
            items,
        );
        let count = executed_instructions("return #[for x in values if x % 2 == 0 => x * 2]", items);
        let count_loop = executed_instructions(
            &format!(
                "local src = values local n = 0 for i = 1, #src do local x = src[i] \
             if x % 2 == 0 then local value = x * 2 {guard} n += 1 end end return n"
            ),
            items,
        );
        let sum = executed_instructions("return sum[for x in values if x % 2 == 0 => x * 2]", items);
        let sum_loop = executed_instructions(
            &format!(
                "local src = values local total = 0 for i = 1, #src do local x = src[i] \
             if x % 2 == 0 then local value = x * 2 {guard} total += value end end return total"
            ),
            items,
        );
        let materialized =
            executed_instructions("local out = [for x in values if x % 2 == 0 => x * 2] return #out", items);
        println!(
            "{items} items: dense={dense}, checked loop={dense_loop}, unchecked={unchecked}; \
                  filtered={filtered}, checked loop={filtered_loop}; count={count}, checked loop={count_loop}; \
                  sum={sum}, checked loop={sum_loop}; materialized={materialized}"
        );
        // IIFE result-register placement adds a setup MOVE, not an instruction per element.
        assert_eq!(dense, dense_loop + 1);
        assert_eq!(dense_loop, unchecked + u64::from(items), "nil guard costs one instruction per accepted projection");
        assert_eq!(filtered, filtered_loop + 1);
        assert_eq!(count, count_loop + 1);
        assert_eq!(sum, sum_loop + 1);
    }
}

#[test]
fn numeric_range_sum_matches_handwritten_vm_instructions_exactly() {
    for items in [0, 1, 32, 4096] {
        let surface = executed_instructions(&format!("return sum[for i in range(1, {items}) => i * 2]"), items);
        let handwritten = executed_instructions(
            &format!("local total = 0 for i = 1, {items} do local value = i * 2 total += value end return total"),
            items,
        );
        assert_eq!(surface, handwritten, "{items} items: range={surface}, loop={handwritten}");
    }
}

#[test]
fn dense_comprehension_executes() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
            local values = { 1, 2, 3, 4 }
            local squares = [for x in values => x * x]
            assert(#squares == 4)
            assert(squares[1] == 1 and squares[2] == 4 and squares[3] == 9 and squares[4] == 16)
            ",
        )
        .unwrap();
}

#[test]
fn filtered_comprehension_fuses_filter_and_projection() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
            local values = {
                { id = 10, active = true },
                { id = 20, active = false },
                { id = 30, active = true },
            }
            local ids = [for x in values if x.active => x.id]
            assert(#ids == 2)
            assert(ids[1] == 10 and ids[2] == 30)
            ",
        )
        .unwrap();
}

#[test]
fn source_expression_is_evaluated_once() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
            local calls = 0
            local function source()
                calls += 1
                return { 2, 4, 6 }
            end
            local doubled = [for x in source() => x * 2]
            assert(calls == 1)
            assert(doubled[1] == 4 and doubled[3] == 12)
            ",
        )
        .unwrap();
}

#[test]
fn strings_comments_and_normal_indexing_are_not_surface_syntax() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
            local values = { 9 }
            assert(values[1] == 9)
            local text = '[for x in values => x]'
            assert(text == '[for x in values => x]')
            -- [for x in values => x]
            local long = [=[[for x in values => x]]=]
            assert(long == '[for x in values => x]')
            ",
        )
        .unwrap();
}

#[test]
fn multiple_generators_and_filters_execute() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
            local rows = { { 1, 2 }, { 3, 4 } }
            local pairs = [for row in rows for x in row if x % 2 == 0 => x * 10]
            assert(#pairs == 2)
            assert(pairs[1] == 20 and pairs[2] == 40)
            ",
        )
        .unwrap();
}

#[test]
fn nested_comprehensions_do_not_conflict_with_long_strings() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
            local rows = {
                { values = { 1, 2 } },
                { values = { 3, 4 } },
            }
            local doubled = [for row in rows => [for x in row.values => x * 2]]
            assert(doubled[1][1] == 2 and doubled[1][2] == 4)
            assert(doubled[2][1] == 6 and doubled[2][2] == 8)
            ",
        )
        .unwrap();
}

#[test]
fn nil_projection_is_rejected_instead_of_creating_a_sparse_result() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
            local ok, err = pcall(function()
                return [for x in { 1, 2, 3 } => if x == 2 then nil else x]
            end)
            assert(not ok)
            assert(string.find(tostring(err), "comprehension projection produced nil", 1, true) ~= nil)
            "#,
        )
        .unwrap();
}

#[test]
fn nil_is_removed_only_by_an_explicit_filter_and_filters_use_luau_truthiness() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
            local rows = {
                { value = 10, keep = "yes" },
                { keep = false },
                { value = 30, keep = 0 },
            }
            local values = [for row in rows if row.keep if row.value ~= nil => row.value]
            assert(#values == 2)
            assert(values[1] == 10 and values[2] == 30)
            "#,
        )
        .unwrap();
}

#[test]
fn length_of_comprehension_is_fused_without_dropping_projection_effects() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
            local calls = 0
            local function project(x)
                calls += 1
                return x * 10
            end
            local n = #[for x in { 1, 2, 3, 4 } if x % 2 == 0 => project(x)]
            assert(n == 2)
            assert(calls == 2)
            ",
        )
        .unwrap();
}

#[test]
fn fused_length_still_rejects_nil_projection() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
            local ok, err = pcall(function()
                return #[for x in { 1, 2 } => if x == 2 then nil else x]
            end)
            assert(not ok)
            assert(string.find(tostring(err), "comprehension projection produced nil", 1, true) ~= nil)
            "#,
        )
        .unwrap();
}

#[test]
fn sum_reducer_fuses_without_materializing_and_preserves_effects() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
            local calls = 0
            local function project(x)
                calls += 1
                return x * 10
            end
            local total = sum[for x in { 1, 2, 3, 4 } if x % 2 == 0 => project(x)]
            assert(total == 60)
            assert(calls == 2)
            assert(sum[for x in {} => x] == 0)
            local nested = sum[for x in { 1, 2 } for y in { x, x + 1 } => y]
            assert(nested == 8)
            ",
        )
        .unwrap();
}

#[test]
fn sum_reducer_retains_non_nil_projection_contract() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
            local ok, err = pcall(function()
                return sum[for x in { 1, 2 } => if x == 2 then nil else x]
            end)
            assert(not ok)
            assert(string.find(tostring(err), "comprehension projection produced nil", 1, true) ~= nil)
            "#,
        )
        .unwrap();
}

#[test]
fn dependent_sources_filters_and_projection_preserve_exact_event_order() {
    for consumer in ["local result = ", "local result = #"] {
        let runtime = Runtime::new().unwrap();
        runtime.exec(&format!(r#"
            local events = {{}}
            local function event(s) events[#events + 1] = s end
            local function source() event("source") return {{1, 2, 3}} end
            local function outer(x) event("outer" .. x) return x ~= 2 end
            local function children(x) event("children" .. x) return {{x * 10, x * 10 + 1}} end
            local function first(y) event("first" .. y) return y % 2 == 0 end
            local function second(y) event("second" .. y) return "truthy" end
            local function project(x, y) event("project" .. x .. ":" .. y) return y end
            {consumer}[for x in source() if outer(x) for y in children(x) if first(y) if second(y) => project(x, y)]
            assert(table.concat(events, ",") ==
                "source,outer1,children1,first10,second10,project1:10,first11,outer2,outer3,children3,first30,second30,project3:30,first31")
            if type(result) == "table" then
                assert(#result == 2 and result[1] == 10 and result[2] == 30)
            else assert(result == 2) end
        "#)).unwrap();
    }
}

#[test]
fn nil_and_projection_errors_stop_at_the_same_element_with_or_without_fusion() {
    for consumer in ["", "#"] {
        for failure in ["return nil", "error('projection exploded')"] {
            let runtime = Runtime::new().unwrap();
            runtime
                .exec(&format!(
                    r#"
                local calls = 0
                local function project(x)
                    calls += 1
                    if x == 2 then {failure} end
                    return x
                end
                local ok, err = pcall(function()
                    return {consumer}[for x in {{1, 2, 3}} => project(x)]
                end)
                assert(not ok and calls == 2)
                local expected = if {is_nil} then
                    "L3i comprehension projection produced nil; filter nil explicitly"
                    else "projection exploded"
                assert(string.find(tostring(err), expected, 1, true))
            "#,
                    is_nil = failure == "return nil"
                ))
                .unwrap();
        }
    }
}

#[test]
fn empty_inputs_false_projections_and_all_luau_filter_truth_values() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local calls = 0
        local function project(x) calls += 1 return false end
        local empty = [for x in {} => project(x)]
        assert(#empty == 0 and calls == 0)
        assert(#[for x in {} => project(x)] == 0 and calls == 0)
        local rows = {{keep = false}, {}, {keep = 0}, {keep = ""}, {keep = {}}, {keep = true}}
        local result = [for row in rows if row.keep => project(row)]
        assert(#result == 4 and calls == 4)
        for i = 1, 4 do assert(result[i] == false) end
        local xs = table.create(3, 1)
        xs[2] = nil -- Explicit boundary remains 3; this is not a promise about arbitrary sparse #.
        local filtered = [for x in xs if x ~= nil => x]
        assert(#filtered == 2 and filtered[1] == 1 and filtered[2] == 1)
    "#,
        )
        .unwrap();
}

#[test]
fn generated_locals_do_not_capture_adversarial_user_names() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local __l3i_src, __l3i_out, __l3i_value, __l3i_count = {1, 2}, 20, 30, 40
        local __l3i_comp_7_g0_src, __l3i_comp_7_out = 50, 60
        local result = [for __l3i_value in __l3i_src => __l3i_value + __l3i_out + __l3i_count]
        assert(result[1] == 61 and result[2] == 62 and __l3i_value == 30)
        assert(__l3i_comp_7_g0_src == 50 and __l3i_comp_7_out == 60)
        local nested = [for x in [for y in {1, 2} => y] if #[for z in {x} => z] => [for w in {x} => w]]
        assert(#nested == 2 and nested[1][1] == 1 and nested[2][1] == 2)
    ",
        )
        .unwrap();
    // Force a collision at the actual source offset (and with its first salted alternative).
    let prefix = "local result = ";
    let stem = format!("__l3i_comp_{}", prefix.len());
    runtime
        .exec(&format!(
            "{prefix}[for x in {{1, 2}} => x] \
         local {stem}_out, {stem}_1_out = 91, 92 \
         assert(result[1] == 1 and result[2] == 2 and {stem}_out == 91 and {stem}_1_out == 92)"
        ))
        .unwrap();
}

#[test]
fn trailing_clause_comments_cannot_swallow_generated_code() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local result = [for x in {1, 2} -- source comment
            if x > 0 -- filter comment
            => x * 2 -- projection comment
        ]
        assert(#result == 2 and result[1] == 2 and result[2] == 4)
        assert(#[for x in {1, 2} -- count source
            if x > 0 -- count filter
            => x -- count projection
        ] == 2)
        local nested = [for x in {1, 2} -- outer source
            for y in {x} -- inner source
            if y -- inner filter
            => y -- nested projection
        ]
        assert(#nested == 2 and nested[1] == 1 and nested[2] == 2)
    ",
        )
        .unwrap();
}

#[test]
fn length_fusion_never_consumes_a_hash_inside_a_preceding_comment() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local result = -- #
            [for x in {1, 2} => x * 2]
        assert(#result == 2 and result[1] == 2 and result[2] == 4)
        local count = # -- an intervening comment prevents lexical fusion, not execution
            [for x in {1, 2} => x]
        assert(count == 2)
    ",
        )
        .unwrap();
}

#[test]
fn min_and_max_reducers_follow_luau_ordering_and_reject_empty_pipelines() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local values = {5, 3, 9, 3, 7}
        assert(min[for x in values => x] == 3 and max[for x in values => x] == 9)
        assert(min[for x in values if x > 4 => x * 10] == 50)
        assert(max[for x in values if x > 4 => x * 10] == 90)
        assert(min[for i in range(1, 5) => -i] == -5 and max[for i in range(1, 5) => -i] == -1)
        assert(min[for x in values[2:4] => x] == 3 and max[for x in values[2:4] => x] == 9)
        assert(min[for w in {'pear', 'apple', 'fig'} => w] == 'apple')
        assert(max[for w in {'pear', 'apple', 'fig'} => w] == 'pear')
        assert(min[for x in {4} => x] == 4 and max[for x in {4} => x] == 4)
        assert(min[for x in {false} => x] == false and max[for x in {true} => x] == true)
        assert(not pcall(function() return min[for x in values => false] end), 'booleans do not order')
        -- A NaN that arrives first is sticky; later NaNs never replace, exactly like a `<` loop.
        local nan = 0 / 0
        assert(min[for x in {nan, 1, 2} => x] ~= min[for x in {nan, 1, 2} => x])
        assert(min[for x in {1, nan, 0} => x] == 0 and max[for x in {1, nan, 5} => x] == 5)
        -- Empty pipelines are errors, not nil: the language has no silent nil result.
        local ok, message = pcall(function() return min[for x in {} => x] end)
        assert(not ok and string.find(message, 'JSL min reducer received no elements', 1, true), message)
        ok, message = pcall(function() return max[for x in values if x > 100 => x] end)
        assert(not ok and string.find(message, 'JSL max reducer received no elements', 1, true), message)
        -- The projection contract is unchanged: nil is rejected, not skipped.
        ok, message = pcall(function() return min[for x in {{}} => x.missing] end)
        assert(not ok and string.find(message, 'produced nil', 1, true), message)
        -- Mixed types fail where a handwritten comparison would.
        ok = pcall(function() return max[for x in {1, 'two'} => x] end)
        assert(not ok)
    ",
        )
        .unwrap();
}

#[test]
fn any_and_all_reducers_short_circuit_at_the_first_deciding_projection() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local events = {}
        local function seen(x) table.insert(events, x) return x end
        assert(any[for x in {1, 2, 3, 4} => seen(x) > 1] == true)
        assert(#events == 2, 'any stops at the first truthy projection')
        events = {}
        assert(all[for x in {2, 4, 5, 6} => seen(x) % 2 == 0] == false)
        assert(#events == 3, 'all stops at the first falsy projection')
        events = {}
        assert(any[for x in {1, 2} => seen(x) > 5] == false and #events == 2)
        events = {}
        assert(all[for x in {2, 4} => seen(x) % 2 == 0] == true and #events == 2)
        -- Empty pipelines: any is false, all is true.
        assert(any[for x in {} => x] == false and all[for x in {} => x] == true)
        -- Luau truthiness: only nil and false are falsy; nil projections are still rejected.
        assert(all[for x in {0, '', {}} => x] == true)
        assert(any[for x in {false, false} => x] == false)
        local ok, message = pcall(function() return any[for x in {{}} => x.missing] end)
        assert(not ok and string.find(message, 'produced nil', 1, true), message)
        -- Short-circuit exits every nesting level and leaves no partial state behind.
        events = {}
        assert(any[for x in {1, 2} for y in {10, 20} => seen(x * y) == 20] == true and #events == 2)
        assert(all[for a, b in zipStrict({1, 2}, {1, 3}) => a == b] == false)
        assert(any[for i in range(1, 3) if i > 1 => i == 3] == true)
        assert(all[for x in {1, 2, 3}[2:3] => x > 1] == true)
        -- Filters run before the projection decides; a rejected element never decides.
        events = {}
        assert(all[for x in {1, 2, 3} if seen(x) > 1 => x > 1] == true and #events == 3)
    ",
        )
        .unwrap();
}

#[test]
fn reducers_are_syntax_not_bindings() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local min, max, any, all = 'shadowed', 'shadowed', 'shadowed', 'shadowed'
        assert(min[for x in {3, 1, 2} => x] == 1 and max[for x in {3, 1, 2} => x] == 3)
        assert(any[for x in {false, 1} => x] == true and all[for x in {false, 1} => x] == false)
        local t = {min = function() return 'member' end}
        assert(t.min(1) == 'member')
        assert(min == 'shadowed')
    ",
        )
        .unwrap();
}

#[test]
fn sinks_fill_a_caller_owned_table_in_place_with_replace_semantics() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local out = {9, 9, 9, 9, 9}
        local xs = {1, 2, 3, 4}
        local result = into(out)[for x in xs if x % 2 == 0 => x * 10]
        assert(result == out, 'the sink expression evaluates to its destination')
        assert(#out == 2 and out[1] == 20 and out[2] == 40, 'trailing entries are cleared')
        assert(out[3] == nil and out[5] == nil)
        -- Growing past the previous length and writing nothing both stay dense.
        into(out)[for i in range(1, 6) => i]
        assert(#out == 6 and out[6] == 6)
        into(out)[for x in xs if x > 100 => x]
        assert(#out == 0 and next(out) == nil)
        -- Every generator kind and nesting feeds the same destination.
        into(out)[for a, b in zipStrict({1, 2}, {3, 4}) => a * b]
        assert(#out == 2 and out[1] == 3 and out[2] == 8)
        into(out)[for i, v in enumerate({5, 6}) => i + v]
        assert(out[1] == 6 and out[2] == 8)
        into(out)[for x in {10, 20, 30, 40}[2:3] => x]
        assert(#out == 2 and out[1] == 20 and out[2] == 30)
        into(out)[for row in {{1, 2}, {3}} for x in row if x ~= 2 => x]
        assert(#out == 2 and out[1] == 1 and out[2] == 3)
        -- The destination is evaluated exactly once, before any source.
        local events = {}
        local function dest() table.insert(events, 'dest') return out end
        local function src() table.insert(events, 'src') return {1} end
        into(dest())[for x in src() => x]
        assert(#events == 2 and events[1] == 'dest' and events[2] == 'src')
        -- Non-nil projection contract and short-circuit-free evaluation are unchanged.
        local ok, message = pcall(function() return into(out)[for x in {{}} => x.missing] end)
        assert(not ok and string.find(message, 'produced nil', 1, true), message)
        -- Misuse is an error, not silent corruption.
        ok, message = pcall(function() return into(xs)[for x in xs => x] end)
        assert(not ok and string.find(message, 'JSL sink destination must not be a pipeline source', 1, true), message)
        ok, message = pcall(function() return into(out)[for row in {xs} for x in out => x] end)
        assert(not ok and string.find(message, 'must not be a pipeline source', 1, true), message)
        ok, message = pcall(function() return into(5)[for x in xs => x] end)
        assert(not ok and string.find(message, 'JSL sink destination must be a table', 1, true), message)
        ok, message = pcall(function() return into(nil)[for x in xs => x] end)
        assert(not ok and string.find(message, 'must be a table', 1, true), message)
        -- Reading the destination inside the projection is the caller's business, not aliasing.
        out = {100, 200}
        into(out)[for i in range(1, 2) => out[i] + i]
        assert(out[1] == 101 and out[2] == 202)
        -- `into` is syntax: bindings named into are untouched and members are not sinks.
        local into = 'shadowed'
        local t = {}
        t.into = function(x) return x end
        local shadow = {1}
        assert(into(shadow)[for x in {7} => x] == shadow and shadow[1] == 7 and into == 'shadowed')
    ",
        )
        .unwrap();
}

#[test]
fn a_sink_or_a_slice_may_be_the_first_statement_of_a_function_body() {
    // The lowered call is separated from the statement before it with a ';', and Luau has no
    // empty statement: a body's first statement must get none, whatever the header ends with.
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
        local out = {}
        local function plain(xs)
            into(out)[for x in xs => x + 1]
        end
        plain({1, 2})
        assert(#out == 2 and out[1] == 2 and out[2] == 3)

        local function annotated(xs: {number}): {number}
            into(out)[for x in xs => x * 2]
            return out
        end
        assert(annotated({4})[1] == 8 and #out == 1)

        local function optional(xs: {number}): number?
            into(out)[for x in xs => x]
            return out[1]
        end
        assert(optional({7}) == 7)

        local function packed<T>(xs: {T}): (number, {T}?)
            into(out)[for x in xs => x]
            return #out, out
        end
        assert(packed({"a", "b", "c"}) == 3)

        local function generic(xs: {number}): typeof(setmetatable({}, {}))
            into(out)[for x in xs => -x]
            return setmetatable({}, {})
        end
        generic({5})
        assert(out[1] == -5)

        local holder = {}
        function holder.fill(xs: {number}): ()
            into(out)[for x in xs => x]
        end
        function holder:method(xs): (...number)
            into(out)[for x in xs => x * 3]
            return table.unpack(out)
        end
        holder.fill({1, 2, 3})
        assert(#out == 3)
        assert(select('#', holder:method({1, 2})) == 2 and out[2] == 6)

        local samples = buffer.create(8)
        local write = function(xs): number
            into(samples, "f32")[for x in xs => x]
            return buffer.readf32(samples, 4)
        end
        assert(write({1.5, 2.5}) == 2.5)

        -- A body's later sinks still end the statement before them.
        local calls = 0
        local function count() calls += 1 return out end
        local function later(xs): number
            local before = count
            into(out)[for x in xs => x]
            count()
            into(out)[for x in xs => x + 10]
            return calls
        end
        assert(later({1}) == 1 and out[1] == 11)

        -- A statement that is a slice, first in a body, with and without a return type.
        local function mark(grid)
            grid[2:3][1][1] = 5
        end
        local function markTyped(grid: {{number}}): ()
            grid[1:1][1][1] = 6
        end
        local grid = {{1}, {2}, {3}}
        mark(grid)
        markTyped(grid)
        assert(grid[1][1] == 6 and grid[2][1] == 5)

        -- A nested function's body, and one that follows another function's `end`.
        local function outer(xs): () -> number
            local function inner(): number
                into(out)[for x in xs => x * 100]
                return out[1]
            end
            return inner
        end
        assert(outer({2})() == 200)
    "#,
        )
        .unwrap();
}

#[test]
fn a_lowering_keeps_its_locals_registers_until_their_last_read() {
    // Luau's register reuse frees a local's register before a statement of its block that
    // begins past the local's last read. A lowering's synthetic statement maps to the source it
    // was written for, which can lie past a read that runs after it: `grid[2:3]`'s bound `3`
    // past the slice body's reads of the bound `2`. Freed there, the register went to the next
    // local; a debug build failed Luau's `expr->upvalue` assertion and a release build crashed,
    // so these check answers and are worth running with `--release` too.
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local function mark(grid)
            grid[2:3][1][1] = 5
        end
        local grid = {{0}, {0}, {0}}
        mark(grid)
        assert(grid[1][1] == 0 and grid[2][1] == 5 and grid[3][1] == 0)

        -- A bound on a line of its own, and a reducer over a slice.
        local function window(xs, first, last)
            local part = xs[first:
                last]
            return #part, part[1], part[#part], sum[for x in xs[first:last] => x]
        end
        local n, a, b, total = window({10, 20, 30, 40, 50}, 2, 4)
        assert(n == 3 and a == 20 and b == 40 and total == 90, `{n} {a} {b} {total}`)

        -- Clauses on lines of their own, a filter reading a local from outside.
        local function above(xs, ys, floor)
            local limit = floor * 2
            local picked = [for x in xs
                for y in ys
                if x + y > limit
                => x * 10 + y]
            return #picked, sum[for p in picked => p], limit
        end
        local count, picked, limit = above({1, 2, 3}, {1, 2}, 1)
        assert(count == 5 and picked == 118 and limit == 2, `{count} {picked} {limit}`)
    ",
        )
        .unwrap();
}

#[test]
fn a_lowered_function_still_reuses_registers() {
    // A chain of 300 short-lived locals after a comprehension exceeds the 200-local limit unless
    // registers are reused: keeping a lowering's reads ordered does not turn reuse off.
    use std::fmt::Write as _;
    let mut source = String::from("local function chain(xs)\n    local doubled = [for x in xs => x * 2]\n");
    source.push_str("    local v1 = doubled[1]\n");
    for index in 2..=300 {
        writeln!(source, "    local v{index} = v{} + 1", index - 1).unwrap();
    }
    source.push_str("    return v300\nend\nreturn chain({3})\n");
    let runtime = Runtime::new().unwrap();
    let last: f64 = runtime.eval(&source).unwrap();
    assert!((last - 305.0).abs() < f64::EPSILON, "{last}");
}

#[test]
fn buffer_sinks_write_typed_elements_into_caller_buffers() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local out = buffer.create(6 * 4)
        local xs = {1, 2, 3, 4, 5, 6}
        local result, count = into(out, 'f32')[for x in xs if x % 2 == 0 => x * 0.5]
        assert(result == out and count == 3, 'the destination and the count written')
        assert(buffer.readf32(out, 0) == 1 and buffer.readf32(out, 4) == 2 and buffer.readf32(out, 8) == 3)
        assert(buffer.readf32(out, 12) == 0, 'bytes past the written count are untouched')
        -- Offsets, integer kinds with the buffer library's conversions, every generator kind.
        local _, n = into(out, 'u8', 20)[for i in range(1, 4) => i * 100]
        assert(n == 4 and buffer.readu8(out, 20) == 100 and buffer.readu8(out, 23) == 144, 'u8 wraps like buffer.writeu8')
        local bytes = buffer.create(8)
        for i = 0, 7 do buffer.writeu8(bytes, i, i * 3) end
        local _, m = into(out, 'i32', 0)[for b in bytes[2:5] => -b]
        assert(m == 4 and buffer.readi32(out, 0) == -3 and buffer.readi32(out, 12) == -12)
        into(out, 'u16')[for a, b in zipStrict({1, 2}, {3, 4}) => a + b]
        assert(buffer.readu16(out, 0) == 4 and buffer.readu16(out, 2) == 6)
        -- A strided kind writes one field of each record: velocities into 16-byte bodies.
        local bodies = buffer.create(3 * 16)
        local _, written = into(bodies, 'f32@16', 8)[for i, v in enumerate({0.5, 1.5, 2.5}) => v * i]
        assert(written == 3 and buffer.readf32(bodies, 8) == 0.5 and buffer.readf32(bodies, 24) == 3 and buffer.readf32(bodies, 40) == 7.5)
        assert(buffer.readf32(bodies, 0) == 0 and buffer.readf32(bodies, 12) == 0, 'neighbouring fields untouched')
        -- A field offset places each write inside its record, where a typed slice reads it.
        local fields = buffer.create(2 * 16)
        local _, placed = into(fields, 'f32@16+12')[for v in {1, 2} => v]
        assert(placed == 2 and buffer.readf32(fields, 12) == 1 and buffer.readf32(fields, 28) == 2, 'written at the field')
        assert(buffer.readf32(fields, 0) == 0 and buffer.readf32(fields, 16) == 0, 'the field offset is not dropped')
        assert(sum[for v in fields[1:2, 'f32@16+12'] => v] == 3, 'the slice reads what the sink wrote')
        local tight, overflow = pcall(function() return into(buffer.create(31), 'f32@16+12')[for v in {1, 2} => v] end)
        assert(not tight and string.find(overflow, 'destination is full', 1, true), overflow)
        -- Capacity is explicit: a full destination is an error, not a silent truncation.
        local ok, message = pcall(function() return into(out, 'f32')[for i in range(1, 7) => i] end)
        assert(not ok and string.find(message, 'JSL sink buffer destination is full', 1, true), message)
        ok, message = pcall(function() return into(bodies, 'f32@16', 8)[for i in range(1, 4) => i] end)
        assert(not ok and string.find(message, 'destination is full', 1, true), message)
        -- Misuse: not a buffer, a bad offset, a non-number projection (the buffer library's error).
        ok, message = pcall(function() return into({}, 'f32')[for x in xs => x] end)
        assert(not ok and string.find(message, 'JSL sink buffer destination must be a buffer', 1, true), message)
        ok, message = pcall(function() return into(out, 'f32', -4)[for x in xs => x] end)
        assert(not ok and string.find(message, 'JSL sink buffer offset must be a non-negative integer', 1, true), message)
        ok, message = pcall(function() return into(out, 'f32', 1.5)[for x in xs => x] end)
        assert(not ok and string.find(message, 'non-negative integer', 1, true), message)
        ok, message = pcall(function() return into(out, 'f32')[for x in xs => 'text'] end)
        assert(not ok and string.find(message, 'number expected', 1, true), message)
        -- Evaluation order: destination, then offset, then sources; each once.
        local events = {}
        local function dest() table.insert(events, 'dest') return out end
        local function off() table.insert(events, 'off') return 0 end
        local function src() table.insert(events, 'src') return {9} end
        into(dest(), 'f32', off())[for x in src() => x]
        assert(table.concat(events, ',') == 'dest,off,src')
        -- A buffer sink may not read the buffer it writes through a slice generator.
        ok, message = pcall(function() return into(bytes, 'u8')[for b in bytes[1:4] => b] end)
        assert(not ok and string.find(message, 'must not be a pipeline source', 1, true), message)
        -- Empty pipelines write nothing and report zero.
        local _, zero = into(out, 'f32')[for x in xs if x > 100 => x]
        assert(zero == 0)
    ",
        )
        .unwrap();
}

#[test]
fn typed_slices_read_buffers_as_a_layout_and_copy_contiguously() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r"
        local kinds = {'u8', 'i8', 'u16', 'i16', 'u32', 'i32', 'f32', 'f64'}
        local sizes = {u8 = 1, i8 = 1, u16 = 2, i16 = 2, u32 = 4, i32 = 4, f32 = 4, f64 = 8}
        for _, name in kinds do
            local size = sizes[name]
            local buf = buffer.create(10 * size)
            local write, read = buffer['write' .. name], buffer['read' .. name]
            for i = 0, 9 do write(buf, i * size, (name == 'f32' or name == 'f64') and i / 4 or i) end
            -- Elements 3..5 (1-based), read as the kind.
            local got = {}
            if name == 'u8' then got = [for v in buf[3:5, 'u8'] => v]
            elseif name == 'i8' then got = [for v in buf[3:5, 'i8'] => v]
            elseif name == 'u16' then got = [for v in buf[3:5, 'u16'] => v]
            elseif name == 'i16' then got = [for v in buf[3:5, 'i16'] => v]
            elseif name == 'u32' then got = [for v in buf[3:5, 'u32'] => v]
            elseif name == 'i32' then got = [for v in buf[3:5, 'i32'] => v]
            elseif name == 'f32' then got = [for v in buf[3:5, 'f32'] => v]
            else got = [for v in buf[3:5, 'f64'] => v] end
            assert(#got == 3 and got[1] == read(buf, 2 * size) and got[3] == read(buf, 4 * size), name)
        end
        -- Bounds are element indices, clamped to the element count, not byte lengths.
        local samples = buffer.create(16)
        for i = 0, 3 do buffer.writef32(samples, i * 4, i + 0.5) end
        assert(#[for v in samples[1:100, 'f32'] => v] == 4 and #[for v in samples[5:9, 'f32'] => v] == 0)
        assert(sum[for v in samples[2:3, 'f32'] => v] == 4 and min[for v in samples[1:4, 'f32'] if v > 1 => v] == 1.5)
        assert(any[for v in samples[1:4, 'f32'] => v > 3] and not all[for v in samples[1:4, 'f32'] => v > 3])
        -- Strided: one field of 16-byte records.
        local bodies = buffer.create(3 * 16)
        for i = 0, 2 do buffer.writef32(bodies, i * 16 + 12, i * 10) buffer.writef32(bodies, i * 16, -1) end
        local vy = [for v in bodies[1:3, 'f32@16+12'] => v]
        assert(#vy == 3 and vy[1] == 0 and vy[3] == 20, 'strided read of the field at +12')
        assert(sum[for v in bodies[1:3, 'f32@16+12'] => v] == 30 and sum[for v in bodies[1:3, 'f32@16'] => v] == -3)
        assert(#[for v in bodies[1:3, 'f32@16+12'] if v > 5 => v] == 2)
        -- Standalone typed slices copy elements into a new contiguous buffer.
        local part = samples[2:3, 'f32']
        assert(type(part) == 'buffer' and buffer.len(part) == 8 and buffer.readf32(part, 0) == 1.5 and buffer.readf32(part, 4) == 2.5)
        local column = bodies[1:3, 'f32@16+12']
        assert(buffer.len(column) == 12 and buffer.readf32(column, 4) == 10 and buffer.readf32(column, 8) == 20, 'strided copy')
        assert(buffer.len(samples[9:9, 'f32']) == 0)
        -- A typed slice source must be a buffer; bounds keep their checks.
        local ok, message = pcall(function() return [for v in ({1, 2})[1:2, 'f32'] => v] end)
        assert(not ok and string.find(message, 'JSL typed slice source must be a buffer', 1, true), message)
        ok, message = pcall(function() return ({1})[1:1, 'u8'] end)
        assert(not ok and string.find(message, 'must be a buffer', 1, true), message)
        ok, message = pcall(function() return [for v in samples[1.5:2, 'f32'] => v] end)
        assert(not ok and string.find(message, 'first bound must be a finite integer', 1, true), message)
        -- Nested typed slices and typed slices in dependent positions read the same way.
        local rows = {{data = samples}, {data = samples}}
        assert(#[for row in rows for v in row.data[1:2, 'f32'] => v] == 4)
    ",
        )
        .unwrap();
}

/// Delimiters inside a clause are not comprehension nesting: the frontend leaves their depth to
/// Luau's parser, which allows far more than 128, while 128 nested comprehensions stay the limit.
#[test]
fn clause_delimiters_do_not_count_toward_the_comprehension_nesting_limit() {
    let runtime = Runtime::new().unwrap();
    let parens = format!(
        "local xs = {{1, 2, 3}} local r = [for x in {}xs{} => x * 2] assert(#r == 3 and r[3] == 6)",
        "(".repeat(150),
        ")".repeat(150)
    );
    runtime.exec(&parens).unwrap();
    let nested = format!("return {}xs{}", "[for x in ".repeat(140), " => x]".repeat(140));
    let error = runtime.exec(&nested).unwrap_err().to_string();
    assert!(error.contains("surface nesting limit exceeded (128)"), "{error}");
}

/// A bound spelled as an integer literal is a finite integer by construction, so its check is
/// not emitted; every other spelling keeps it, and a fractional literal still fails at run time.
#[test]
fn integer_literal_bounds_need_no_run_time_check() {
    use l3i::source::{LoweringMode, lowering_snapshot};
    let checks = |source: &str| {
        let lowered = lowering_snapshot(source, LoweringMode::Compile).unwrap();
        (lowered.contains("slice first bound must be"), lowered.contains("slice last bound must be"))
    };
    assert_eq!(checks("local t = {1, 2, 3} return t[2:3]"), (false, false));
    assert_eq!(checks("local t = {1, 2, 3} return t[0x1:0b11]"), (false, false));
    assert_eq!(checks("local t = {1, 2, 3} return t[1_0:2_0]"), (false, false));
    assert_eq!(checks("local t = {1, 2, 3} local a, b = 1, 2 return t[a:2]"), (true, false));
    assert_eq!(checks("local t = {1, 2, 3} local a, b = 1, 2 return t[1:b]"), (false, true));
    assert_eq!(checks("local t = {1, 2, 3} return t[1.5:2]"), (true, false));
    assert_eq!(checks("local t = {1, 2, 3} return t[-1:1e1]"), (true, true));
    assert_eq!(checks("local t = {1, 2, 3} return t[(1):(2)]"), (true, true));
    assert_eq!(checks("return sum[for x in values[2:3] => x]"), (false, false));
    let runtime = Runtime::new().unwrap();
    let error = runtime.exec("local t = {1, 2, 3} return t[1.5:2]").unwrap_err().to_string();
    assert!(error.contains("slice first bound must be a finite integer"), "{error}");
    runtime.exec("local t = {1, 2, 3} local s = t[0x1:0b10] assert(#s == 2 and s[2] == 2)").unwrap();
}

#[test]
fn nested_slice_generators_read_tables_and_buffers_at_every_level() {
    let runtime = Runtime::new().unwrap();
    runtime
        .exec(
            r#"
            local bytes = buffer.fromstring("\1\2\3\4")
            local numbers = {10, 20, 30, 40}
            local function pairsOf(outer, inner)
                return [for a in outer[2:3] => [for b in inner[1:2] => a * 100 + b]]
            end
            for _, case in {
                {numbers, numbers, 2010, 2020, 3010, 3020},
                {numbers, bytes, 2001, 2002, 3001, 3002},
                {bytes, numbers, 210, 220, 310, 320},
                {bytes, bytes, 201, 202, 301, 302},
            } do
                local got = pairsOf(case[1], case[2])
                assert(#got == 2 and #got[1] == 2 and #got[2] == 2)
                assert(got[1][1] == case[3] and got[1][2] == case[4])
                assert(got[2][1] == case[5] and got[2][2] == case[6])
            end
            -- Filtered, reduced and three deep, the middle level choosing its source.
            local rows = {numbers, bytes, {7, 8, 9}}
            local sums = [for row in rows[1:3] if row ~= bytes => sum[for x in row[1:2] => x]]
            assert(#sums == 2 and sums[1] == 30 and sums[2] == 15)
            local total = sum[for i in bytes[1:2] => sum[for row in rows[i:i + 1] => sum[for x in row[1:2] => x * i]]]
            assert(total == (30 + 3) + (3 + 15) * 2)
            assert(any[for row in rows[1:3] => any[for x in row[3:3] => x == 3]])
            -- Five deep: the outer levels share one loop between the representations.
            local function deep(s, t)
                return [for a in s[1:2] => [for b in t[2:3] => [for c in s[1:1] => [for d in t[1:2] => [for e in s[2:2] => {a, b, c, d, e}]]]]]
            end
            for _, case in { {numbers, bytes}, {bytes, numbers} } do
                local s, t = case[1], case[2]
                local function at(v, i) return if type(v) == "buffer" then buffer.readu8(v, i - 1) else v[i] end
                local got = deep(s, t)
                assert(#got == 2 and #got[2] == 2 and #got[2][2] == 1 and #got[2][2][1] == 2 and #got[2][2][1][2] == 1)
                local leaf = got[2][1][1][2][1]
                assert(leaf[1] == at(s, 2) and leaf[2] == at(t, 2) and leaf[3] == at(s, 1) and leaf[4] == at(t, 2) and leaf[5] == at(s, 2))
            end
            "#,
        )
        .unwrap();
}

#[test]
fn nested_slice_generators_lower_to_linear_text() {
    use l3i::source::{LoweringMode, lowering_snapshot};
    // The innermost levels have a loop per representation; the ones around them share one.
    let size = |depth: usize| {
        let source = format!("local ys = {{}} return {}x{}", "[for x in ys[1:2] => ".repeat(depth), "]".repeat(depth));
        lowering_snapshot(&source, LoweringMode::Compile).unwrap().len()
    };
    let (some, more) = (size(20) - size(10), size(40) - size(30));
    assert!(more < some * 2, "ten levels add {some} bytes after 10 and {more} after 30");
}

#[test]
fn nesting_deeper_than_luau_takes_is_refused_without_taking_the_stack() {
    // Luau's parser recurses to its own depth limit before it refuses, and a debug build of it
    // needs more than a test thread's stack on macOS, as `compiles_in_linear_time` says. The
    // lowering itself takes no stack for depth: forty thousand clauses used to take a frame each,
    // which is more than these 16 MiB.
    if cfg!(target_family = "wasm") {
        return refused_without_taking_the_stack();
    }
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new().stack_size(16 << 20);
        thread.spawn_scoped(scope, refused_without_taking_the_stack).unwrap().join().unwrap();
    });
}

fn refused_without_taking_the_stack() {
    use l3i::source::{CompileOptions, LoweringMode, compile, lowering_snapshot};
    // Forty thousand clauses nest forty thousand loops, which Luau refuses as too deep.
    let clauses = (0..40_000).map(|k| format!(" for a{k} in range(1, 2)")).collect::<Vec<_>>().concat();
    let deep = format!("local xs = [{clauses} => a0]");
    // A chain of slices nests each in the next one's source, so it is as deep as it is long.
    let chain = |links: usize| format!("local t = {{1, 2}} local x = t{}", "[1:2]".repeat(links));
    for (source, message) in
        [(deep, "Exceeded allowed recursion depth"), (chain(1_000), "surface nesting limit exceeded (128)")]
    {
        let error = compile(&source, &CompileOptions::default()).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
        for mode in [LoweringMode::Analysis, LoweringMode::AnalysisBuffers, LoweringMode::Tooling] {
            let _ = lowering_snapshot(&source, mode);
        }
    }
    // A comprehension beside a chain that is too deep keeps its loops where the lowering recovers.
    let beside = format!("local t = {{{{1}}}}\nlocal a = [for x in t if x for y in x => y]\n{}", chain(129));
    for mode in [LoweringMode::Analysis, LoweringMode::AnalysisBuffers, LoweringMode::Tooling] {
        let lowered = lowering_snapshot(&beside, mode).unwrap();
        let line = lowered.lines().find(|line| line.starts_with("local a")).unwrap();
        assert!(line.contains("local x = ") && line.contains("local y = "), "{mode:?}: {line}");
    }
    Runtime::new().unwrap().exec(&(chain(128) + " assert(#x == 2)")).unwrap();
}
