//! `@dream/data` through Luau: typed spans reduced, compared into selections, moved by index,
//! filled, combined, ordered and partitioned, with the semantics the dream.data section of the
//! Built-in extensions page states.

use l3i::Runtime;
use l3i::data::DataExtension;
use l3i::extension::{RuntimePlan, RuntimePolicy};
#[cfg(feature = "jit")]
use l3i::source::LoadScope;
#[cfg(feature = "jit")]
use std::fmt::Write as _;

fn runtime() -> Runtime {
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/data", "data"))
        .extension(DataExtension)
        .finalize()
        .unwrap();
    Runtime::from_plan(&plan).unwrap()
}

fn exec(source: &str) {
    runtime().exec(source).unwrap();
}

#[test]
fn reductions_match_the_handwritten_luau_loop_for_every_kind() {
    exec(
        r"
        local kinds = {'u8', 'i8', 'u16', 'i16', 'u32', 'i32', 'f32', 'f64'}
        local sizes = {u8 = 1, i8 = 1, u16 = 2, i16 = 2, u32 = 4, i32 = 4, f32 = 4, f64 = 8}
        local n = 257
        for _, kind in kinds do
            local size = sizes[kind]
            local buf = buffer.create(n * size + 3)
            local write, read = buffer['write' .. kind], buffer['read' .. kind]
            for i = 0, n - 1 do
                local v = (i * 37) % 251 - (string.sub(kind, 1, 1) == 'u' and 0 or 125)
                if kind == 'f32' or kind == 'f64' then v = v / 7 end
                write(buf, 3 + i * size, v)
            end
            local total, least, greatest, lo, hi = 0, nil, nil, nil, nil
            for i = 0, n - 1 do
                local v = read(buf, 3 + i * size)
                total += v
                if least == nil or v < least then least, lo = v, i end
                if greatest == nil or v > greatest then greatest, hi = v, i end
            end
            assert(data.sum(buf, kind, 3, n) == total, kind .. ' sum')
            assert(data.min(buf, kind, 3, n) == least and data.max(buf, kind, 3, n) == greatest, kind .. ' extrema')
            assert(data.argmin(buf, kind, 3, n) == lo and data.argmax(buf, kind, 3, n) == hi, kind .. ' arg extrema')
            assert(data.sum(buf, kind, 3, 0) == 0 and data.min(buf, kind, 3, 0) == nil and data.argmax(buf, kind, 3, 0) == nil, kind .. ' empty')
        end
    ",
    );
}

#[test]
fn nan_ordering_and_bounds_follow_the_documented_rules() {
    exec(
        r"
        local buf = buffer.create(5 * 4)
        local nan = 0 / 0
        for i, v in {nan, 1, 0, 2, nan} do buffer.writef32(buf, (i - 1) * 4, v) end
        local least = data.min(buf, 'f32', 0, 5)
        assert(least ~= least, 'a leading NaN stays, as the < loop keeps it')
        assert(data.min(buf, 'f32', 4, 4) == 0 and data.max(buf, 'f32', 4, 4) == 2, 'later NaNs never replace')
        assert(data.argmin(buf, 'f32', 4, 4) == 1, 'positions are zero-based within the span')
        -- Every comparison with NaN is false except ne.
        assert(data.countWhere(buf, 'f32', 0, 5, 'lt', 10) == 3 and data.countWhere(buf, 'f32', 0, 5, 'ne', 10) == 5)
        assert(data.countWhere(buf, 'f32', 0, 5, 'ge', 1) == 2 and data.countWhere(buf, 'f32', 0, 5, 'eq', 0) == 1)
        local ok, message = pcall(data.sum, buf, 'f32', 4, 5)
        assert(not ok and string.find(message, 'exceeds the buffer length 20', 1, true), message)
        ok, message = pcall(data.sum, buf, 'f32', -4, 1)
        assert(not ok and string.find(message, 'negative offset', 1, true), message)
        ok, message = pcall(data.sum, buf, 'f32', 0, -1)
        assert(not ok and string.find(message, 'negative count', 1, true), message)
        ok, message = pcall(data.sum, buf, 'f16', 0, 1)
        assert(not ok and string.find(message, 'unknown element kind', 1, true), message)
        ok, message = pcall(data.countWhere, buf, 'f32', 0, 5, 'between', 1)
        assert(not ok and string.find(message, 'unknown comparison', 1, true), message)
        assert(data.sum(buf, 'f32', 20, 0) == 0, 'an empty span at the very end is in bounds')
    ",
    );
}

#[test]
fn selections_compose_without_materializing_and_reuse_their_storage() {
    exec(
        r"
        local n = 130
        local buf = buffer.create(n * 4)
        for i = 0, n - 1 do buffer.writei32(buf, i * 4, i) end
        local big = data.select(buf, 'i32', 0, n, 'ge', 100)
        local even = data.select(buf, 'i32', 0, n, 'eq', 0)
        assert(big:len() == n and big:count() == 30 and not big:get(99) and big:get(100) and not big:get(1000))
        -- Reused output: the same selection object comes back, resized and overwritten.
        local scratch = data.selection(3)
        local reused = data.select(buf, 'i32', 0, n, 'lt', 10, scratch)
        assert(reused == scratch and scratch:len() == n and scratch:count() == 10)
        local both = big:intersect(reused)
        assert(both:count() == 0 and not both:any())
        local either = big:union(reused, scratch)
        assert(either == scratch and either:count() == 40 and either:any() and not either:all())
        local complement = either:complement()
        assert(complement:count() == 90 and not complement:get(5) and complement:get(50))
        assert(complement:xor(either):all(), 'a selection and its complement cover everything')
        assert(big:difference(reused):count() == 0 and either:difference(big):count() == 10, 'difference: either is big with the first ten')
        assert(either:complement(either) == either and either:count() == 90, 'in-place complement')
        -- Indices: zero-based positions, into a caller buffer or a fresh exact one.
        local indices, count = big:indices()
        assert(count == 30 and buffer.len(indices) == 120 and buffer.readu32(indices, 0) == 100 and buffer.readu32(indices, 116) == 129)
        local out = buffer.create(4 + 30 * 4)
        local same, count2 = big:indices(out, 4)
        assert(same == out and count2 == 30 and buffer.readu32(out, 4) == 100)
        local ok, message = pcall(big.indices, big, buffer.create(8))
        assert(not ok and string.find(message, 'exceed the buffer length', 1, true), message)
        ok, message = pcall(big.intersect, big, data.selection(5))
        assert(not ok and string.find(message, 'different lengths', 1, true), message)
        either:clear()
        assert(either:count() == 0 and data.selection(0):all(), 'all over nothing is true')
    ",
    );
}

#[test]
fn gather_and_scatter_check_every_index_first_and_define_aliasing_sequentially() {
    exec(
        r"
        local src = buffer.create(6 * 2)
        for i = 0, 5 do buffer.writeu16(src, i * 2, (i + 1) * 100) end
        local order = buffer.create(4 * 4)
        for i, v in {5, 0, 5, 2} do buffer.writeu32(order, (i - 1) * 4, v) end
        local dst = buffer.create(2 + 4 * 2)
        assert(data.gather(src, 'u16', 0, 6, order, dst, 2) == 4)
        assert(buffer.readu16(dst, 2) == 600 and buffer.readu16(dst, 4) == 100 and buffer.readu16(dst, 6) == 600 and buffer.readu16(dst, 8) == 300)
        assert(data.gather(src, 'u16', 0, 6, order, dst, 2, 2) == 2, 'an explicit index count')
        -- Out of range: nothing is written.
        buffer.writeu32(order, 12, 6)
        buffer.fill(dst, 0, 0)
        local ok, message = pcall(data.gather, src, 'u16', 0, 6, order, dst, 2)
        assert(not ok and string.find(message, 'index 6 at position 3 is outside the source span of 6', 1, true), message)
        assert(buffer.readu16(dst, 2) == 0, 'the failed gather wrote nothing')
        -- Scatter.
        buffer.writeu32(order, 12, 1)
        local target = buffer.create(6 * 2)
        local four = buffer.create(4 * 2)
        for i = 0, 3 do buffer.writeu16(four, i * 2, i + 1) end
        assert(data.scatter(four, 'u16', 0, 4, order, target, 0, 6) == 4)
        assert(buffer.readu16(target, 10) == 3 and buffer.readu16(target, 0) == 2 and buffer.readu16(target, 2) == 4, 'later writes win on repeated indices')
        ok, message = pcall(data.scatter, four, 'u16', 0, 4, order, target, 0, 3)
        assert(not ok and string.find(message, 'outside the destination span of 3', 1, true), message)
        -- Aliasing: a gather from a buffer into itself reads then writes each element in order.
        local shift = buffer.create(4 * 4)
        for i = 0, 3 do buffer.writeu32(shift, i * 4, i + 1) end
        local rotate = buffer.create(4 * 4)
        for i, v in {1, 2, 3, 0} do buffer.writeu32(rotate, (i - 1) * 4, v) end
        data.gather(shift, 'u32', 0, 4, rotate, shift, 0)
        assert(buffer.readu32(shift, 0) == 2 and buffer.readu32(shift, 4) == 3 and buffer.readu32(shift, 8) == 4 and buffer.readu32(shift, 12) == 2)
    ",
    );
}

#[test]
fn fill_add_scale_and_clamp_convert_like_buffer_writes_and_allow_in_place() {
    exec(
        r"
        local buf = buffer.create(4 * 4)
        data.fill(buf, 'f32', 0, 4, 1.5)
        assert(buffer.readf32(buf, 12) == 1.5)
        data.fill(buf, 'u8', 0, 4, 300)
        assert(buffer.readu8(buf, 0) == 44 and buffer.readu8(buf, 3) == 44, 'wraps to the width like buffer.writeu8')
        data.fill(buf, 'i8', 0, 2, -1.9)
        assert(buffer.readi8(buf, 0) == -1, 'truncates toward zero')
        data.fill(buf, 'u8', 0, 1, 0 / 0)
        assert(buffer.readu8(buf, 0) == 0, 'NaN writes zero')
        local a, b = buffer.create(3 * 8), buffer.create(3 * 8)
        for i = 0, 2 do buffer.writef64(a, i * 8, i + 0.25) buffer.writef64(b, i * 8, 10 * i) end
        data.add(a, 'f64', 0, b, 0, a, 0, 3)
        assert(buffer.readf64(a, 0) == 0.25 and buffer.readf64(a, 8) == 11.25 and buffer.readf64(a, 16) == 22.25, 'in-place add')
        data.scale(a, 'f64', 8, 2, 2, b, 0)
        assert(buffer.readf64(b, 0) == 22.5 and buffer.readf64(b, 8) == 44.5 and buffer.readf64(b, 16) == 20, 'scale into another span')
        data.clamp(a, 'f64', 0, 3, 1, 20, a, 0)
        assert(buffer.readf64(a, 0) == 1 and buffer.readf64(a, 8) == 11.25 and buffer.readf64(a, 16) == 20)
        local ok, message = pcall(data.clamp, a, 'f64', 0, 3, 5, 1, a, 0)
        assert(not ok and string.find(message, 'is not at most high', 1, true), message)
        local half = buffer.create(4)
        data.fill(half, 'f32', 0, 1, 0.1)
        assert(buffer.readf32(half, 0) == buffer.readf32(half, 0) and buffer.readf32(half, 0) ~= 0.1, 'f32 rounds on write')
        ok, message = pcall(data.add, a, 'f64', 0, b, 8, a, 0, 3)
        assert(not ok and string.find(message, 'exceeds the buffer length', 1, true), message)
    ",
    );
}

#[test]
fn argsort_is_stable_with_nan_last_and_partition_keeps_order() {
    exec(
        r"
        local keys = buffer.create(8 * 4)
        local nan = 0 / 0
        for i, v in {3, 1, nan, 2, 1, 3, nan, 0} do buffer.writef32(keys, (i - 1) * 4, v) end
        local order = buffer.create(8 * 4)
        assert(data.argsort(keys, 'f32', 0, 8, order) == 8)
        local got = {}
        for i = 0, 7 do got[i + 1] = buffer.readu32(order, i * 4) end
        assert(table.concat(got, ',') == '7,1,4,3,0,5,2,6', table.concat(got, ','))
        -- Into an offset, over a sub-span.
        local shifted = buffer.create(4 + 3 * 4)
        assert(data.argsort(keys, 'f32', 0, 3, shifted, 4) == 3)
        assert(buffer.readu32(shifted, 4) == 1 and buffer.readu32(shifted, 8) == 0 and buffer.readu32(shifted, 12) == 2)
        local ok, message = pcall(data.argsort, keys, 'f32', 0, 8, buffer.create(8))
        assert(not ok and string.find(message, 'exceed the buffer length', 1, true), message)
        -- Partition: accepted positions first, each half in original order.
        local parts = buffer.create(8 * 4)
        assert(data.partition(keys, 'f32', 0, 8, 'ge', 2, parts) == 3)
        got = {}
        for i = 0, 7 do got[i + 1] = buffer.readu32(parts, i * 4) end
        assert(table.concat(got, ',') == '0,3,5,1,2,4,6,7', table.concat(got, ','))
        -- With caller scratch: the same permutation, no allocation; overlap is refused.
        local scratch = buffer.create(8 * 4)
        local withScratch = buffer.create(8 * 4)
        assert(data.argsort(keys, 'f32', 0, 8, withScratch, 0, scratch) == 8)
        for i = 0, 7 do assert(buffer.readu32(withScratch, i * 4) == buffer.readu32(order, i * 4), 'scratch sort agrees at ' .. i) end
        ok, message = pcall(data.argsort, keys, 'f32', 0, 8, withScratch, 0, withScratch)
        assert(not ok and string.find(message, 'must not overlap', 1, true), message)
        ok, message = pcall(data.argsort, keys, 'f32', 0, 8, keys, 0, scratch)
        assert(not ok and string.find(message, 'must not overlap', 1, true), message)
        ok, message = pcall(data.argsort, keys, 'f32', 0, 8, withScratch, 0, buffer.create(8))
        assert(not ok and string.find(message, 'exceed the buffer length', 1, true), message)
        -- Large tied-key input stays stable.
        local n = 5000
        local ties = buffer.create(n * 4)
        for i = 0, n - 1 do buffer.writei32(ties, i * 4, i % 7) end
        local perm = buffer.create(n * 4)
        data.argsort(ties, 'i32', 0, n, perm, 0, buffer.create(n * 4))
        local previousKey, previousIndex = -1, -1
        for i = 0, n - 1 do
            local index = buffer.readu32(perm, i * 4)
            local key = buffer.readi32(ties, index * 4)
            assert(key > previousKey or (key == previousKey and index > previousIndex), 'stable ascending')
            previousKey, previousIndex = key, index
        end
    ",
    );
}

#[test]
fn the_module_is_also_published_for_lowered_pipelines() {
    exec(
        r"
        assert(__l3i_data == data and type(__l3i_data.sum) == 'function')
        assert(__l3i_data == require('@dream/data'))
    ",
    );
}

/// The same JSL source run with and without the extension installed; both runtimes must agree
/// on every value and every error, since the recognized path is the scalar loop's equal. Both bind
/// the global `threshold` to 50.
fn agree(source: &str) {
    let plain = Runtime::new().unwrap();
    let with_data = runtime();
    // A global the host binds, for sources that read one.
    for runtime in [&plain, &with_data] {
        runtime.initialize("threshold = 50").unwrap();
    }
    let script = format!("return function() local report = {{}} {source} return table.concat(report, '|') end");
    let run = |runtime: &Runtime| -> l3i::error::Result<String> {
        let function = runtime.load_function(&script)?;
        function.invoke::<String, _>(&runtime.stack(), ())
    };
    // Errors are reported by the script: one that reaches here would hide everything it reports.
    let expected = run(&plain).unwrap_or_else(|e| panic!("plain: {e}\n{source}"));
    let actual = run(&with_data).unwrap_or_else(|e| panic!("data: {e}\n{source}"));
    assert_eq!(expected, actual, "{source}");
}

#[test]
fn recognized_buffer_pipelines_agree_with_the_scalar_loop_and_call_the_data_plane_once() {
    agree(
        r"
        local buf = buffer.create(256)
        for i = 0, 255 do buffer.writeu8(buf, i, (i * 37) % 256) end
        local function note(v) table.insert(report, tostring(v)) end
        note(sum[for x in buf[1:256] => x])
        note(sum[for x in buf[10:20] => x])
        note(sum[for x in buf[300:400] => x])
        note(sum[for x in buf[20:10] => x])
        note(sum[for x in buf[-5:3] => x])
        note(#[for x in buf[1:256] => x])
        note(#[for x in buf[1:256] if x > 127 => x])
        note(#[for x in buf[1:256] if x >= 127 => x])
        note(#[for x in buf[1:256] if x == 0 => x])
        note(#[for x in buf[1:256] if x ~= 0 => x])
        note(#[for x in buf[1:256] if x < 1e1 => x])
        note(#[for x in buf[1:256] if x <= 0x10 => x])
        note(#[for x in buf[1:256] if x > -1 => x])
        note(#[for x in buf[5:5] if x > 0 => x])
        local limit = 100
        note(#[for x in buf[1:256] if x > limit => x])
        note(#[for x in buf[1:256] if x <= limit => x])
        local function withUpvalue() return #[for x in buf[1:256] if x >= limit => x] end
        note(withUpvalue())
        local function withParameter(bound) return #[for x in buf[20:200] if x ~= bound => x] end
        note(withParameter(37) .. ':' .. withParameter(nil))
        -- `threshold` is a global the host binds (see `agree`).
        note(#[for x in buf[1:256] if x < threshold => x])
        local text = 'ten'
        local ok, message = pcall(function() return #[for x in buf[1:256] if x > text => x] end)
        note(tostring(ok) .. ':' .. tostring(message))
        local nothing = nil
        ok, message = pcall(function() return #[for x in buf[1:256] if x == nothing => x] end)
        note(tostring(ok) .. ':' .. tostring(message))
        -- Filtered reductions and any/all over the span, literal and local thresholds.
        note(sum[for x in buf[1:256] if x >= 128 => x])
        note(sum[for x in buf[1:256] if x > limit => x])
        note(min[for x in buf[1:256] if x > limit => x] .. ':' .. max[for x in buf[1:256] if x ~= 0 => x])
        note(min[for x in buf[3:9] if x < 1000 => x] .. ':' .. max[for x in buf[200:256] if x > 0 => tostring(x)] )
        -- Empty after normalization: both runtimes must raise the same empty-reducer error, and
        -- everything below must still run, so the error is caught.
        ok, message = pcall(function() return max[for x in buf[300:400] if x > 0 => tostring(x)] end)
        note(tostring(ok) .. ':' .. tostring(message))
        ok, message = pcall(function() return min[for x in buf[1:256] if x > 10000 => x] end)
        note(tostring(ok) .. ':' .. tostring(message))
        ok, message = pcall(function() return max[for x in buf[300:400] if x > 0 => x] end)
        note(tostring(ok) .. ':' .. tostring(message))
        note(tostring(any[for x in buf[1:256] => x > 200]) .. tostring(any[for x in buf[1:256] => x > 300]) .. tostring(any[for x in buf[300:400] => x > 0]))
        note(tostring(all[for x in buf[1:256] => x <= limit]) .. tostring(all[for x in buf[1:256] => x < 256]) .. tostring(all[for x in buf[300:400] => x > 0]))
        note(tostring(all[for x in buf[1:256] => x ~= nothing]))
        -- Spans that start past the buffer are empty: any is false and all is true, whether the
        -- slice is dynamic, typed, or strided, and whatever the threshold's spelling.
        note(tostring(any[for x in buf[257:400] => x > 5]) .. tostring(any[for x in buf[258:400] => x > 5]) .. tostring(all[for x in buf[300:400] => x > 5]))
        note(tostring(any[for x in buf[300:400, 'u8'] => x > 5]) .. tostring(all[for x in buf[300:400, 'u8'] => x > limit]) .. tostring(any[for x in buf[300:400, 'f32@16'] => x > 5]))
        note(tostring(any[for x in buf[300:400] => x > limit]) .. tostring(all[for x in buf[300:400] if x > 0 => x > limit]))
        ok, message = pcall(function() return any[for x in buf[1:256] => x > text] end)
        note(tostring(ok) .. ':' .. tostring(message))
        -- Typed slices: contiguous f32 samples and a strided f32 field of 16-byte records.
        local samples = buffer.create(64 * 4)
        for i = 0, 63 do buffer.writef32(samples, i * 4, ((i * 37) % 251) / 7 - 15) end
        local bodies = buffer.create(40 * 16)
        for i = 0, 39 do buffer.writef32(bodies, i * 16 + 12, ((i * 11) % 23) - 5) end
        note(sum[for v in samples[1:64, 'f32'] => v])
        note(sum[for v in samples[10:200, 'f32'] if v > limit => v])
        note(#[for v in samples[1:64, 'f32'] if v >= 0 => v] .. ':' .. #[for v in samples[1:64, 'f32'] => v])
        note(min[for v in samples[1:64, 'f32'] => v] .. ':' .. max[for v in samples[5:40, 'f32'] if v < 10 => v])
        note(tostring(any[for v in samples[1:64, 'f32'] => v > 20]) .. tostring(all[for v in samples[1:64, 'f32'] => v > -20]))
        note(sum[for v in bodies[1:40, 'f32@16'] => v] .. ':' .. #[for v in bodies[1:40, 'f32@16'] if v > 0 => v])
        note(min[for v in bodies[1:40, 'f32@16'] if v ~= -5 => v] .. ':' .. tostring(any[for v in bodies[1:40, 'f32@16'] => v == 17]))
        ok, message = pcall(function() return min[for v in samples[1:64, 'f32'] if v > 1000 => v] end)
        note(tostring(ok) .. ':' .. tostring(message))
        note(min[for x in buf[1:256] => x])
        note(max[for x in buf[3:9] => x])
        note(min[for x in buf[200:300] => x])
    ",
    );
    for source in [
        "return min[for x in buffer.create(4)[5:9] => x]",
        "return max[for x in buffer.create(0)[1:1] => x]",
        "return sum[for x in buffer.create(4)[1.5:2] => x]",
        "return sum[for x in buffer.create(4)['a':2] => x]",
        "return #[for x in 5[1:2] => x]",
    ] {
        agree(&format!(
            "local ok, message = pcall(function() {source} end) table.insert(report, tostring(ok)) table.insert(report, tostring(message))"
        ));
    }
    // Each chunk takes one byte receiver from the alias global; every recognized call runs on
    // that receiver. A host that wraps the alias sees that single access; one that removes it
    // gets the scalar loop with the same results.
    let pipelines = "return sum[for x in buf[a:b] => x], #[for x in buf[a:b] if x > 3 => x], min[for x in buf[a:b] => x], #[for x in buf[a:b] => x]";
    for (alias, expected) in [("wrapped", 1), ("removed", 0)] {
        let runtime = runtime();
        runtime
            .initialize(&format!(
                r"
                calls = {{ count = 0 }}
                local real = __l3i_data
                __l3i_data = if '{alias}' == 'wrapped' then setmetatable({{}}, {{__index = function(_, name)
                    return function(...) calls.count += 1 return real[name](...) end
                end}}) else nil
                buf = buffer.create(1000)
                for i = 0, 999 do buffer.writeu8(buf, i, i % 7) end
                "
            ))
            .unwrap();
        runtime
            .exec(&format!("local a, b = 1, 1000 local total, hot, least, n = (function() {pipelines} end)() assert(total == 2997 and hot == 428 and least == 0 and n == 1000, tostring(total) .. ' ' .. tostring(hot)) assert(calls.count == {expected}, '{alias}: ' .. calls.count)"))
            .unwrap();
    }
}

#[test]
fn a_scaled_buffer_sink_agrees_with_the_scalar_loop_and_calls_the_data_plane_once() {
    agree(
        r"
        local function note(v) table.insert(report, tostring(v)) end
        local odd = { 0, -0.0, 1, 0.1, -3.75, 1e-40, 3e38, 1e308, math.huge, -math.huge, 0 / 0, 16777217 }
        local function filled(kind, count, stride)
            local b = buffer.create(count * stride + 8)
            for i = 0, count - 1 do (buffer :: any)['write' .. kind](b, i * stride, odd[i % #odd + 1]) end
            return b
        end
        local half, text, nothing = 0.5, 'ten', nil
        local singles, doubles, strided = filled('f32', 300, 4), filled('f64', 300, 8), filled('f32', 300, 16)
        local function bytes(b) note((string.gsub(buffer.tostring(b), '.', function(c) return string.format('%02x', string.byte(c)) end))) end
        local function attempt(f) local ok, e = pcall(f) note(`{ok}:{e}`) end
        buffer.writeu32(singles, 40, 0x7fc12345) -- A NaN of its own.
        for _, k in { 2, -1, 0.1, 0, 1e300, math.huge, 0 / 0, -(0 / 0) } do
            local f, d, s = buffer.create(1300), buffer.create(2500), buffer.create(5000)
            into(f, 'f32')[for v in singles[1:300, 'f32'] => v * k] bytes(f)
            into(d, 'f64', 16)[for v in doubles[1:300, 'f64'] => v * k] bytes(d)
            into(s, 'f32@16', 4)[for v in strided[2:299, 'f32@16'] => v * k] bytes(s)
        end
        local out = buffer.create(1200)
        buffer.writeu32(singles, 44, 0xffa12345) -- Signalling ones.
        buffer.writeu32(singles, 48, 0x7f812345)
        buffer.writeu32(strided, 48, 0x7f812345)
        do
            local f, s = buffer.create(1300), buffer.create(5000)
            into(f, 'f32')[for v in singles[1:300, 'f32'] => v] bytes(f)
            into(s, 'f32@16', 4)[for v in strided[2:299, 'f32@16'] => v] bytes(s)

        end
        buffer.writeu32(doubles, 40, 0xdeadbeef) buffer.writeu32(doubles, 44, 0x7ff01234)
        for _, n in { 0, 1, 3, 4, 5, 6, 300 } do
            local to = buffer.create(2405)
            into(to, 'f64', 5)[for v in doubles[1:n, 'f64'] => v] bytes(to)
            into(to, 'f64')[for v in doubles[4:n, 'f64'] => v] bytes(to)
            into(to, 'u8', 3)[for v in doubles[2:n, 'u8'] => v] bytes(to)
            into(to, 'i16')[for v in doubles[2:n, 'i16'] => v] bytes(to)
            into(to, 'u32')[for v in doubles[2:n, 'u32'] => v] bytes(to)
            into(to, 'i32@8')[for v in doubles[2:n, 'i32@8'] => v] bytes(to)
            local short = buffer.create(100)
            attempt(function() into(short, 'f64')[for v in doubles[1:n, 'f64'] => v] end) bytes(short)
            attempt(function() into(short, 'f64', -1)[for v in doubles[1:n, 'f64'] => v] end) bytes(short)
        end
        local _, n = into(out, 'f32')[for v in singles[1:300, 'f32'] => v * -0x2] note(n) bytes(out)
        _, n = into(out, 'f32')[for v in singles[10:5, 'f32'] => v * 2] note(n)
        _, n = into(out, 'f32')[for v in singles[900:999, 'f32'] => v * 2] note(n)
        -- The last record need only hold its field.
        local tight = buffer.create(299 * 16 + 4)
        _, n = into(tight, 'f32@16')[for v in strided[1:300, 'f32@16'] => v * half] note(n) bytes(tight)
        -- Too small: what fits is written, then it raises.
        local small = buffer.create(1000)
        attempt(function() into(small, 'f32')[for v in singles[1:300, 'f32'] => v * half] end) bytes(small)
        attempt(function() into(small, 'f32', 1e300)[for v in singles[1:300, 'f32'] => v * half] end)
        attempt(function() into(singles, 'f32')[for v in singles[1:300, 'f32'] => v * half] end)
        attempt(function() into(small, 'f32')[for v in singles[1:300, 'f32'] => v * text] end)
        attempt(function() into(small, 'f32')[for v in singles[1:300, 'f32'] => v * nothing] end)
        attempt(function() into(small, 'f32')[for v in singles[1:10, 'f32'] => v * '2'] end) bytes(small)
        local scaled = setmetatable({}, { __mul = function(a, b) return 7 end })
        attempt(function() into(small, 'f32')[for v in singles[1:10, 'f32'] => v * scaled] end) bytes(small)
    ",
    );
    let runtime = runtime();
    // The host counts the data plane's calls and binds the global factor the bodies read.
    runtime
        .initialize(
            r"
            calls = { count = 0 }
            global = 2
            local real = __l3i_data
            __l3i_data = setmetatable({}, {__index = function(_, name)
                return function(...) calls.count += 1 return real[name](...) end
            end})
            from, to = buffer.create(4000), buffer.create(4000)
        ",
        )
        .unwrap();
    for (body, calls) in [
        ("into(to, 'f32')[for v in from[1:1000, 'f32'] => v * 2]", 1),
        ("local k = 3 into(to, 'f32@16', 4)[for v in from[1:200, 'f32@16'] => v * k]", 1),
        ("into(to, 'f32')[for v in from[1:1000, 'f32'] => v * global]", 0),
        ("into(to, 'f32')[for v in from[1:1000, 'f32'] => 2 * v]", 1),
        ("local k = 3 into(to, 'f32')[for v in from[1:1000, 'f32'] => k * v]", 1),
        ("local k = 0 / 0 into(to, 'f32')[for v in from[1:1000, 'f32'] => v * k]", 0),
        ("local k = 3 into(to, 'f32')[for k in from[1:1000, 'f32'] => k * k]", 0),
        ("into(to, 'f32')[for v in from[1:1000, 'f32'] => v]", 1),
        ("into(to, 'f32')[for v in from[1:10, 'f32'] => v * 2]", 1),
        ("into(to, 'f32')[for v in from[1:9, 'f32'] => v * 2]", 0),
        ("into(to, 'f32@16')[for v in from[1:12, 'f32@16'] => v * 2]", 0),
        ("into(to, 'f64')[for v in from[1:500, 'f64'] => v]", 0),
        ("into(to, 'f32')[for v in from[1:500, 'f64'] => v]", 0),
        ("into(to, 'f32')[for v in from[1:1000, 'f32'] => global * v] local global = 1", 0),
        ("do local global = 1 end into(to, 'f32')[for v in from[1:1000, 'f32'] => v * global]", 0),
        ("into(to, 'f32')[for v in from[1:1000, 'f32'] => v * 2 + 1]", 0),
        ("into(to, 'f32')[for v in from[1:500, 'f64'] => v * 2]", 0),
        ("into(to, 'i32')[for v in from[1:1000, 'i32'] => v * 2]", 0),
        ("into(to, 'f32')[for v in from[1:1000, 'f32'] if v > 0 => v * 2]", 0),
    ] {
        runtime
            .exec(&format!("calls.count = 0 (function() {body} end)() assert(calls.count == {calls}, calls.count)"))
            .unwrap();
    }
}

#[test]
fn named_factors_and_thresholds_compile_in_linear_time() {
    let time = |count: usize, pipeline: &str| {
        let source = format!("local a, out, k = ...\n{}", format!("{pipeline}\n").repeat(count));
        let start = std::time::Instant::now();
        l3i::source::compile(&source, &l3i::source::CompileOptions::default()).unwrap();
        start.elapsed()
    };
    for pipeline in ["into(out, 'f32')[for v in a[1:9, 'f32'] => v * k]", "out = any[for v in a[1:9, 'f32'] => v > k]"]
    {
        time(10, pipeline);
        // Other tests compete for the machine: the best of a few tries.
        let (mut short, mut long) = (time(25, pipeline), time(200, pipeline));
        for _ in 0..8 {
            if long < short * 30 {
                break;
            }
            (short, long) = (short.min(time(25, pipeline)), long.min(time(200, pipeline)));
        }
        assert!(long < short * 30, "{pipeline}: {short:?} {long:?}");
    }
}

#[test]
fn kind_receiver_methods_match_the_module_functions() {
    exec(
        r"
        local n = 300
        local buf = buffer.create(n * 4 + 8)
        for i = 0, n - 1 do buffer.writef32(buf, 8 + i * 4, ((i * 37) % 251) / 7 - 10) end
        local F32 = data.kind('f32')
        assert(F32:sum(buf, 8, n) == data.sum(buf, 'f32', 8, n))
        assert(F32:min(buf, 8, n) == data.min(buf, 'f32', 8, n) and F32:max(buf, 8, n) == data.max(buf, 'f32', 8, n))
        assert(F32:min(buf, 8, 0) == nil and F32:sum(buf, 8, 0) == 0)
        assert(F32:countGt(buf, 8, n, 0) == data.countWhere(buf, 'f32', 8, n, 'gt', 0))
        assert(F32:countNe(buf, 8, n, 0 / 0) == n and F32:countEq(buf, 8, n, 0 / 0) == 0)
        local ok, message = pcall(F32.sum, F32, buf, 8, n + 1)
        assert(not ok and string.find(message, 'Kind:sum: span of 301 f32', 1, true), message)
        ok, message = pcall(data.kind, 'f16')
        assert(not ok and string.find(message, 'unknown element kind', 1, true), message)
    ",
    );
}

/// A native-code runtime with the data plane, counters on and globals sandboxed (native code
/// exits on a global access otherwise), or None where the platform has no code generator.
#[cfg(feature = "jit")]
fn native_runtime() -> Option<(Runtime, usize)> {
    use l3i::extension::NativeCodePolicy;
    use l3i::native_code::NativeCodeMode;
    let policy = RuntimePolicy::new().compat_global("@dream/data", "data").native_code(NativeCodePolicy {
        mode: NativeCodeMode::Eager,
        record_counters: true,
        ..NativeCodePolicy::default()
    });
    let plan = RuntimePlan::builder().policy(policy).extension(DataExtension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    if !runtime.native_code().expect("built with native code").is_available() {
        eprintln!("no Luau code generator on this platform; skipping");
        return None;
    }
    runtime.sandbox_globals().unwrap();
    let before = l3i::data::lowering::lowered_sites();
    Some((runtime, before))
}

/// `body` once per kind with `{name}`, `{size}` and `{ctor}` filled in, as a `--!native`
/// chunk; the receivers are annotated with their typed class so the calls lower.
#[cfg(feature = "jit")]
fn per_kind_chunk(body: &str) -> String {
    let mut chunk = String::from("--!native\nlocal nan = 0 / 0\n");
    for (name, size) in [("u8", 1), ("i8", 1), ("u16", 2), ("i16", 2), ("u32", 4), ("i32", 4), ("f32", 4), ("f64", 8)] {
        chunk.push_str("do\n");
        chunk.push_str(
            &body
                .replace("{name}", name)
                .replace("{size}", &size.to_string())
                .replace("{ctor}", &format!("data.{name}")),
        );
        chunk.push_str("\nend\n");
    }
    chunk
}

/// Runs a native chunk and returns how many native blocks it executed.
#[cfg(feature = "jit")]
fn run_native(runtime: &Runtime, chunk: &str) -> u64 {
    let generator = runtime.native_code().unwrap();
    let stack = runtime.stack();
    let function = stack.load_source("=native", chunk, &runtime.compile_options()).unwrap();
    let before = generator.execution_stats(&stack).regular_blocks_executed;
    function.invoke::<(), _>(&stack, ()).unwrap();
    generator.execution_stats(&stack).regular_blocks_executed - before
}

#[cfg(feature = "jit")]
#[test]
fn kind_receiver_reductions_lower_to_native_loops_with_the_bound_semantics() {
    let Some((runtime, before)) = native_runtime() else { return };
    let body = r"
        local name, size = '{name}', {size}
        local n = {n}
        local buf = buffer.create(n * size + 5)
        local write = buffer['write' .. name]
        for i = 0, n - 1 do
            local v = (i * 37) % 251 - (string.sub(name, 1, 1) == 'u' and 0 or 125)
            if name == 'f32' or name == 'f64' then v = v / 7 end
            write(buf, 5 + i * size, v)
        end
        local K: dream_data_Kind_{name} = {ctor}()
        local S: dream_data_Kind_{name} = {ctor}(size * 2)
        -- The lowered calls against the module functions (the bound path), per kind.
        assert(K:sum(buf, 5, n) == data.sum(buf, name, 5, n), name .. ' sum')
        assert(K:sum(buf, 5 + 10 * size, 0) == 0, name .. ' empty sum')
        assert(S:sum(buf, 5, n // 2) == data.sum(buf, name .. '@' .. (size * 2), 5, n // 2), name .. ' strided sum')
        assert(S:countGt(buf, 5, n // 2, 3) == data.countWhere(buf, name .. '@' .. (size * 2), 5, n // 2, 'gt', 3), name .. ' strided count')
        assert(S:min(buf, 5, n // 2) == data.min(buf, name .. '@' .. (size * 2), 5, n // 2), name .. ' strided min')
        if name == 'f32' or name == 'f64' then
            write(buf, 5 + (n * 2 // 5) * size, nan)
            local total = K:sum(buf, 5, n)
            assert(total ~= total and data.sum(buf, name, 5, n) ~= total, name .. ' NaN sum')
        end
        local least, greatest = K:min(buf, 5, n), K:max(buf, 5, n)
        assert(least == data.min(buf, name, 5, n) and greatest == data.max(buf, name, 5, n), name .. ' extrema')
        assert(K:min(buf, 5, 0) == nil and K:max(buf, 5, 0) == nil, name .. ' empty extrema')
        if name == 'f32' or name == 'f64' then
            -- A leading NaN stays in min/max on both paths; a later one never replaces.
            assert(K:min(buf, 5 + (n * 2 // 5) * size, 10) ~= K:min(buf, 5 + (n * 2 // 5) * size, 10), name .. ' leading NaN')
            assert(K:min(buf, 5, n // 2) == data.min(buf, name, 5, n // 2), name .. ' later NaN')
        end
        -- Misuse leaves native code for the binder, whose errors are the contract.
        local ok, message = pcall(function() return K:sum(buf, 5, n + 1) end)
        assert(not ok and string.find(message, 'Kind:sum: span of', 1, true), name .. ': ' .. tostring(message))
        ok, message = pcall(function() return K:sum(buf, 2.5, 1) end)
        assert(not ok, name .. ' fractional offset')
        ok, message = pcall(function() return K:sum('text', 0, 1) end)
        assert(not ok, name .. ' not a buffer')
        ok, message = pcall(function() return K:sum(buf, -1, 1) end)
        assert(not ok and string.find(message, 'negative offset', 1, true), name .. ': ' .. tostring(message))
        ";
    // Short spans run the IR loops; long ones leave for the bound loops. Both answer the same.
    let blocks: u64 =
        ["100", "1000"].iter().map(|n| run_native(&runtime, &per_kind_chunk(&body.replace("{n}", n)))).sum();
    assert!(l3i::data::lowering::lowered_sites() > before, "the annotated receivers' calls were lowered");
    // Eight kinds, each thousands of loop iterations in native blocks (an interpreted run
    // records a few dozen); the slow paths exit to the binder.
    assert!(blocks > 5_000, "native blocks executed: {blocks}");
}

#[test]
fn strided_layouts_read_one_field_of_packed_records() {
    exec(
        r"
        -- A simulation record: x, y, vx, vy as f32, 16 bytes each; 300 bodies after a 4-byte header.
        local n = 300
        local motion = buffer.create(4 + n * 16)
        local sumVy, maxVy = 0, nil
        for i = 0, n - 1 do
            local base = 4 + i * 16
            buffer.writef32(motion, base, i) buffer.writef32(motion, base + 4, -i)
            buffer.writef32(motion, base + 8, i * 0.5) local vy = ((i * 37) % 101) / 3 buffer.writef32(motion, base + 12, vy)
            sumVy += buffer.readf32(motion, base + 12)
            if maxVy == nil or buffer.readf32(motion, base + 12) > maxVy then maxVy = buffer.readf32(motion, base + 12) end
        end
        assert(data.sum(motion, 'f32@16', 4 + 12, n) == sumVy, 'vy column sum')
        assert(data.max(motion, 'f32@16', 4 + 12, n) == maxVy and data.argmax(motion, 'f32@16', 4 + 12, n) == 30, 'the first body with (i * 37) % 101 == 100')
        assert(data.sum(motion, 'f32@16', 4, n) == (n - 1) * n / 2, 'x column')
        assert(data.countWhere(motion, 'f32@16', 4 + 4, n, 'lt', -100) == n - 101, 'y column compare')
        local VY = data.kind('f32@16')
        assert(VY:sum(motion, 16, n) == sumVy and VY:max(motion, 16, n) == maxVy)
        -- The last record may end exactly at the buffer: (count - 1) * stride + size.
        assert(data.sum(motion, 'f32@16', 4 + 12, n) == sumVy)
        local ok, message = pcall(data.sum, motion, 'f32@16', 4 + 12, n + 1)
        assert(not ok and string.find(message, 'span of 301 f32@16 at offset 16 exceeds', 1, true), message)
        ok, message = pcall(data.sum, motion, 'f32@2', 0, 1)
        assert(not ok and string.find(message, 'stride', 1, true), message)
        ok, message = pcall(data.sum, motion, 'f32@x', 0, 1)
        assert(not ok and string.find(message, 'stride', 1, true), message)
        -- A field offset inside the layout addresses the field from the span offset.
        assert(data.sum(motion, 'f32@16+12', 4, n) == sumVy and data.max(motion, 'f32@16+12', 4, n) == maxVy, 'offset layout')
        ok, message = pcall(data.sum, motion, 'f32@16+14', 4, n)
        assert(not ok and string.find(message, 'does not leave room', 1, true), message)
        ok, message = pcall(data.sum, motion, 'f32@16+x', 4, n)
        assert(not ok and string.find(message, 'field offset', 1, true), message)
        -- Strided outputs too: scale the vx column in place, fill the vy column.
        data.scale(motion, 'f32@16', 4 + 8, n, 2, motion, 4 + 8)
        assert(buffer.readf32(motion, 4 + 8) == 0 and buffer.readf32(motion, 4 + 16 + 8) == 1, 'scaled vx')
        data.fill(motion, 'f32@16', 4 + 12, n, 0)
        assert(data.sum(motion, 'f32@16', 4 + 12, n) == 0 and buffer.readf32(motion, 4 + 16) == 1, 'neighbours untouched')
        -- A strided key column sorts and gathers like a contiguous one.
        local perm = buffer.create(n * 4)
        data.argsort(motion, 'f32@16', 4 + 4, n, perm)
        assert(buffer.readu32(perm, 0) == n - 1 and buffer.readu32(perm, (n - 1) * 4) == 0, 'y ascending is reverse index order')
        local xs = buffer.create(n * 4)
        data.gather(motion, 'f32@16', 4, n, perm, xs, 0)
        assert(buffer.readf32(xs, 0) == n - 1 and buffer.readf32(xs, 4) == n - 2, 'gathered x by sorted y')
    ",
    );
}

/// Every receiver member spelled as a real namecall, against the module function with the
/// same operation and comparison, for every kind, with a NaN threshold and an empty span too.
/// One chunk per operation keeps each function under Luau's per-function block limit.
#[cfg(feature = "jit")]
#[test]
fn every_receiver_member_lowers_and_agrees_with_the_module_functions() {
    let Some((runtime, _)) = native_runtime() else { return };
    let mut total_blocks = 0;
    // Either side of each length where a lowered call leaves for the bound method.
    let ops = ["sum", "min", "max", "count", "any", "all"];
    for (n, op) in [127, 1024].into_iter().flat_map(|n| ops.map(|op| (n, op))) {
        // Both sides of every hand-over length, 128, 512 and 1,024, are covered by these two.
        // The module spells the filtered count countWhere, apart from bytes.count.
        let module = if op == "count" { "countWhere" } else { op };
        let mut checks = String::new();
        for comparison in ["Eq", "Ne", "Lt", "Le", "Gt", "Ge"] {
            let lower = comparison.to_lowercase();
            writeln!(
                checks,
                "do local got = K:{op}{comparison}(buf, 5, n, 3) local want = data.{module}(buf, name, 5, n, '{lower}', 3) \
                 assert(got == want or (got ~= got and want ~= want), name .. ' {op}{comparison}: ' .. tostring(got) .. ' vs ' .. tostring(want)) \
                 got = K:{op}{comparison}(buf, 5, n, nan) want = data.{module}(buf, name, 5, n, '{lower}', nan) \
                 assert(got == want or (got ~= got and want ~= want), name .. ' {op}{comparison} NaN threshold') \
                 got = K:{op}{comparison}(buf, 5, 0, 3) want = data.{module}(buf, name, 5, 0, '{lower}', 3) \
                 assert(got == want, name .. ' {op}{comparison} empty: ' .. tostring(got) .. ' vs ' .. tostring(want)) end"
            )
            .unwrap();
        }
        let chunk = per_kind_chunk(&format!(
            "local name, size = '{{name}}', {{size}}\n\
             local n = {n}\n\
             local buf = buffer.create(n * size + 5)\n\
             local write = buffer['write' .. name]\n\
             for i = 0, n - 1 do\n\
                 local v = (i * 37) % 11 - (string.sub(name, 1, 1) == 'u' and 0 or 5)\n\
                 if name == 'f32' or name == 'f64' then v = v / 3 end\n\
                 write(buf, 5 + i * size, v)\n\
             end\n\
             if name == 'f64' then write(buf, 5 + (n // 2) * size, nan) end\n\
             local K: dream_data_Kind_{{name}} = {{ctor}}()\n\
             {checks}\
             local S: dream_data_Kind_{{name}} = {{ctor}}(size * 2)\n\
             assert(S:{op}Gt(buf, 5, n // 2, 1) == data.{module}(buf, name .. '@' .. (size * 2), 5, n // 2, 'gt', 1), name .. ' strided {op}')\n"
        ));
        total_blocks += run_native(&runtime, &chunk);
    }
    assert!(total_blocks > 20_000, "native blocks executed: {total_blocks}");
}

#[test]
fn receiver_selections_match_select_for_every_kind() {
    exec(
        r"
        local kinds = {'u8', 'i8', 'u16', 'i16', 'u32', 'i32', 'f32', 'f64'}
        local sizes = {u8 = 1, i8 = 1, u16 = 2, i16 = 2, u32 = 4, i32 = 4, f32 = 4, f64 = 8}
        for _, name in kinds do
            local size, n = sizes[name], 200
            local buf = buffer.create(n * size + 3)
            for i = 0, n - 1 do buffer['write' .. name](buf, 3 + i * size, (i * 37) % 13 - (string.sub(name, 1, 1) == 'u' and 0 or 6)) end
            local K = data.kind(name)
            local mine, theirs = data.selection(1), data.selection(1)
            for _, op in {'Eq', 'Ne', 'Lt', 'Le', 'Gt', 'Ge'} do
                assert(K['select' .. op](K, buf, 3, n, 2, mine) == mine, name .. ' returns the selection')
                data.select(buf, name, 3, n, string.lower(op), 2, theirs)
                assert(mine:len() == n and mine:xor(theirs):count() == 0, name .. ' select' .. op)
            end
            assert(K:selectGt(buf, 3, 0, 2, mine):len() == 0, name .. ' empty')
        end
    ",
    );
}

#[cfg(feature = "jit")]
#[test]
fn receiver_selections_lower_to_native_loops() {
    let Some((runtime, before)) = native_runtime() else { return };
    let body = r"
        local name, size = '{name}', {size}
        local n = {n}
        local buf = buffer.create(n * size + 3)
        for i = 0, n - 1 do buffer['write' .. name](buf, 3 + i * size, (i * 37) % 13 - (string.sub(name, 1, 1) == 'u' and 0 or 6)) end
        local K: dream_data_Kind_{name} = {ctor}()
        local S: dream_data_Kind_{name} = {ctor}(size * 2)
        local mine, theirs = data.selection(n), data.selection(1)
        local a = K:selectGt(buf, 3, n, 2, mine)
        data.select(buf, name, 3, n, 'gt', 2, theirs)
        assert(a == mine and mine:xor(theirs):count() == 0 and mine:count() == theirs:count(), name .. ' selectGt native')
        local b = K:selectEq(buf, 3, n, 0, mine)
        data.select(buf, name, 3, n, 'eq', 0, theirs)
        assert(mine:xor(theirs):count() == 0, name .. ' selectEq native')
        -- A strided receiver and a selection of the wrong length (resized by the binder).
        local half = data.selection(3)
        S:selectNe(buf, 3, n // 2, 1, half)
        data.select(buf, name .. '@' .. (size * 2), 3, n // 2, 'ne', 1, theirs)
        assert(half:len() == n // 2 and half:xor(theirs):count() == 0, name .. ' strided select')
        ";
    let blocks: u64 =
        ["100", "1500"].iter().map(|n| run_native(&runtime, &per_kind_chunk(&body.replace("{n}", n)))).sum();
    assert!(l3i::data::lowering::lowered_sites() > before, "the select calls were lowered");
    assert!(blocks > 5_000, "native blocks executed: {blocks}");
}

/// Spans whose size overflows 64 bits raise on every path: a stride or field offset so large
/// that `count * stride` or `offset + field` wraps never reads as a small span that fits, and
/// never panics inside a native call.
#[test]
fn spans_that_overflow_their_arithmetic_raise() {
    exec(
        r"
        local buf = buffer.create(16)
        for _, case in {
            { function() return data.u8(2 ^ 62):sum(buf, 0, 4) end, 'exceeds the buffer length' },
            { function() return data.kind('u8@4611686018427387904'):sum(buf, 0, 4) end, 'exceeds the buffer length' },
            { function() return data.sum(buf, 'u8@4611686018427387904', 0, 4) end, 'exceeds the buffer length' },
            { function() return data.kind('u8@4+18446744073709551615') end, 'field offset' },
            { function() return data.sum(buf, 'u8@8+7', 18446744073709551615 - 7, 1) end, '' },
        } do
            local ok, message = pcall(case[1])
            assert(not ok and string.find(message, case[2], 1, true), tostring(message))
        end
    ",
    );
}

/// The same through native code: the lowered fit check refuses a span whose size would wrap
/// instead of running zero iterations and returning 0.
#[cfg(feature = "jit")]
#[test]
fn native_spans_that_overflow_take_the_raising_path() {
    let Some((runtime, before)) = native_runtime() else { return };
    // `@native` functions compile without a loop; the receivers and buffers are locals
    // inside them (a typed parameter or an upvalue does not reach the code generator), and
    // each call keeps one result (`return K:sum(..)` keeps them all and stays bound). The old
    // fit check let 4 * 2^62 wrap to 0 and returned 0 from an empty loop.
    let chunk = per_kind_chunk(
        r"
        @native local function wideSum()
            local buf = buffer.create(64)
            local K: dream_data_Kind_{name} = {ctor}(2 ^ 62)
            local got = K:sum(buf, 0, 4)
            return got
        end
        @native local function wideCount()
            local buf = buffer.create(64)
            local K: dream_data_Kind_{name} = {ctor}(2 ^ 62)
            local got = K:countGt(buf, 0, 4, 0)
            return got
        end
        @native local function longSum()
            local buf = buffer.create(64)
            local K: dream_data_Kind_{name} = {ctor}()
            local got = K:sum(buf, 0, 2 ^ 40)
            return got
        end
        @native local function plainSum()
            local buf = buffer.create(64)
            local K: dream_data_Kind_{name} = {ctor}()
            local got = K:sum(buf, 0, 64 // {size})
            return got
        end
        for _, call in { wideSum, wideCount, longSum } do
            local ok, message = pcall(call)
            assert(not ok and string.find(message, 'exceeds the buffer length', 1, true), '{name}: ' .. tostring(message))
        end
        assert(plainSum() == 0, '{name}: an ordinary span still sums')
        ",
    );
    run_native(&runtime, &chunk);
    assert!(l3i::data::lowering::lowered_sites() > before, "the receiver calls were lowered");
}

/// Every index is checked before anything is written, so nothing written may change an index that
/// was checked: an output over the index vector must not turn into an unchecked read or write.
#[test]
fn an_output_over_the_indices_cannot_reach_outside_the_span() {
    exec(
        r"
        -- gather: position 0 writes a huge value over the index position 1 will use.
        local source = buffer.create(16)
        buffer.writeu32(source, 0, 0x7fffffff)
        buffer.writeu32(source, 4, 11)
        local order = buffer.create(12)
        buffer.writeu32(order, 0, 0) buffer.writeu32(order, 4, 1) buffer.writeu32(order, 8, 1)
        assert(data.gather(source, 'u32', 0, 2, order, order, 4, 2) == 2)
        assert(buffer.readu32(order, 4) == 0x7fffffff and buffer.readu32(order, 8) == 11, 'the indices as they were checked')
        -- scatter: the same, except that the unchecked index would have aimed a write.
        local values = buffer.create(8)
        buffer.writeu32(values, 0, 0x7fffffff)
        buffer.writeu32(values, 4, 22)
        local target = buffer.create(16)
        buffer.writeu32(target, 0, 1) buffer.writeu32(target, 4, 2)
        assert(data.scatter(values, 'u32', 0, 2, target, target, 0, 4) == 2)
        assert(buffer.readu32(target, 4) == 0x7fffffff and buffer.readu32(target, 8) == 22, 'the indices as they were checked')
    ",
    );
}

/// `partition` reads its keys twice. An output over them must not change the answer between the
/// reads, which would run its slots past the end of the output.
#[test]
fn a_partition_over_its_keys_answers_as_if_they_were_separate() {
    exec(
        r"
        for _, n in {1, 2, 5, 9, 64, 65, 130} do
            for _, kind in {'u32', 'f32'} do
                local keys = buffer.create(n * 8 + 8)
                for i = 0, n - 1 do buffer.writeu32(keys, i * 4, (i * 2654435761) % 4294967296) end
                local want = buffer.create(n * 4)
                local accepted = data.partition(keys, kind, 0, n, 'gt', 2147483648, want)
                for _, at in {0, 4, 8, 2} do
                    local overlapping = buffer.create(buffer.len(keys))
                    buffer.copy(overlapping, 0, keys)
                    assert(data.partition(overlapping, kind, 0, n, 'gt', 2147483648, overlapping, at) == accepted, `{kind} {n} at {at}`)
                    for i = 0, n - 1 do
                        assert(buffer.readu32(overlapping, at + i * 4) == buffer.readu32(want, i * 4), `{kind} {n} at {at}: slot {i}`)
                    end
                end
            end
        end
    ",
    );
}

/// A strided span's copy holds only its elements, and answers as the span would.
#[test]
fn a_partition_over_strided_keys_answers_as_if_they_were_separate() {
    exec(
        r"
        for _, n in {1, 2, 5, 9, 64} do
            for _, layout in {{'u32@16', 16}, {'f32@8', 8}, {'u32@4096', 4096}} do
                local kind, stride = layout[1], layout[2]
                local keys = buffer.create(n * stride + n * 4 + 8)
                for i = 0, n - 1 do buffer.writeu32(keys, i * stride, (i * 2654435761) % 4294967296) end
                local want = buffer.create(n * 4)
                local accepted = data.partition(keys, kind, 0, n, 'gt', 2147483648, want)
                for _, at in {0, 2, 4, stride} do
                    local overlapping = buffer.create(buffer.len(keys))
                    buffer.copy(overlapping, 0, keys)
                    assert(data.partition(overlapping, kind, 0, n, 'gt', 2147483648, overlapping, at) == accepted, `{kind} {n} at {at}`)
                    for i = 0, n - 1 do
                        assert(buffer.readu32(overlapping, at + i * 4) == buffer.readu32(want, i * 4), `{kind} {n} at {at}`)
                    end
                end
            end
        end
    ",
    );
}

/// The contiguous f32 corpus: bit patterns chosen for what a vectorized or narrowed loop gets
/// wrong (both zeros and infinities, quiet and signaling NaNs with payloads, subnormals, values
/// around rounding boundaries), mixed with deterministic random words.
const F32_CORPUS: &str = r"
    local patterns = {
        0x00000000, 0x80000000, 0x7f800000, 0xff800000,
        0x7fc00000, 0xffc00000, 0x7fc12345, 0xffc54321, 0x7f800001, 0xff812345,
        0x00000001, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000,
        0x7f7fffff, 0xff7fffff, 0x7f000000,
        0x3f800000, 0x3f800001, 0x3f7fffff, 0xbf800000,
        0x33800000, 0x33000000, 0x4b800000, 0x4b800001,
    }
    local state = 0x2545f491
    local function word()
        state = (state * 1664525 + 1013904223) % 4294967296
        return state
    end
    local function corpus(buf, offset, count)
        for i = 0, count - 1 do
            local pick = word() % (#patterns * 2)
            buffer.writeu32(buf, offset + i * 4, if pick < #patterns then patterns[pick + 1] else word())
        end
    end
    local function copy(buf)
        local twin = buffer.create(buffer.len(buf))
        buffer.copy(twin, 0, buf)
        return twin
    end
    local function same(actual, expected, what)
        for i = 0, buffer.len(actual) - 1 do
            if buffer.readu8(actual, i) ~= buffer.readu8(expected, i) then
                error(string.format('%s: byte %d is %02x, the loop wrote %02x', what, i, buffer.readu8(actual, i), buffer.readu8(expected, i)), 2)
            end
        end
    end
    local function bits(value)
        return if value == nil then 'nil' else string.pack('<d', value)
    end
    local function isNaN(word)
        return bit32.band(word, 0x7f800000) == 0x7f800000 and bit32.band(word, 0x007fffff) ~= 0
    end
    -- Which payload survives an operation on two different NaNs is unspecified and has never been
    -- stable here: the optimizer picks the operand order, so the same loop answers differently in
    -- debug and release. A finite operand leaves one NaN at most, which determines every result,
    -- so byte-exact comparisons use one; `f32_operations_on_two_nans_keep_one_of_them` covers
    -- the rest.
    local function finite(buf, offset, count)
        for i = 0, count - 1 do
            local word = buffer.readu32(buf, offset + i * 4)
            if bit32.band(word, 0x7f800000) == 0x7f800000 then
                buffer.writeu32(buf, offset + i * 4, bit32.band(word, 0xbfffffff))
            end
        end
    end
    -- Lengths around the vector widths and the block sizes a specialization could use.
    local lengths = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257}
";

/// The handwritten sequential loops over the `buffer` library that define the expected results.
const F32_ORACLE: &str = r"
    local function loopAdd(left, leftAt, right, rightAt, out, outAt, n)
        for i = 0, n - 1 do
            buffer.writef32(out, outAt + i * 4, buffer.readf32(left, leftAt + i * 4) + buffer.readf32(right, rightAt + i * 4))
        end
    end
    local function loopScale(source, at, n, factor, out, outAt)
        for i = 0, n - 1 do
            buffer.writef32(out, outAt + i * 4, buffer.readf32(source, at + i * 4) * factor)
        end
    end
    local function loopClamp(source, at, n, low, high, out, outAt)
        for i = 0, n - 1 do
            local value = buffer.readf32(source, at + i * 4)
            buffer.writef32(out, outAt + i * 4, if value < low then low elseif value > high then high else value)
        end
    end
";

fn f32_script(body: &str) {
    exec(&format!("{F32_CORPUS}\n{F32_ORACLE}\n{body}"));
}

/// Every placement of the output against the inputs: disjoint, identical, shifted either way by
/// whole elements or by bytes that split an element, within one buffer. The loop writes as it
/// reads, so a later read sees an earlier write; a load-many-then-store loop would not.
#[test]
fn f32_add_matches_the_sequential_loop_at_every_overlap() {
    f32_script(
        r"
        local shifts = {-68, -64, -9, -8, -7, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 8, 9, 64, 68}
        for _, n in lengths do
            local size = 256 + (n * 2 + 40) * 4
            local base = buffer.create(size)
            corpus(base, 0, size // 4)
            local middle = 128
            -- Past anything the output can reach, the other operand when only one overlaps.
            local far = size - (n + 1) * 4
            finite(base, far, n)
            for _, shift in shifts do
                for _, placement in {'left', 'right', 'both'} do
                    local leftAt = if placement == 'right' then far else middle
                    local rightAt = if placement == 'left' then far else middle
                    local actual, expected = copy(base), copy(base)
                    data.add(actual, 'f32', leftAt, actual, rightAt, actual, middle + shift, n)
                    loopAdd(expected, leftAt, expected, rightAt, expected, middle + shift, n)
                    same(actual, expected, `add n={n} shift={shift} {placement}`)
                end
            end
            -- Separate buffers, misaligned differently.
            for _, at in {0, 1, 2, 3} do
                local inputs = copy(base)
                finite(inputs, size - n * 4 - 1, n)
                local actual, expected = buffer.create(size), buffer.create(size)
                data.add(inputs, 'f32', at, inputs, size - n * 4 - 1, actual, (at + 1) % 4, n)
                loopAdd(inputs, at, inputs, size - n * 4 - 1, expected, (at + 1) % 4, n)
                same(actual, expected, `add n={n} separate at={at}`)
            end
        end
    ",
    );
}

/// The one freedom the exact tests leave out: with two different NaNs, some build keeps either,
/// always quieted and never anything else. One NaN and a number always keep that NaN.
#[test]
fn f32_operations_on_two_nans_keep_one_of_them() {
    f32_script(
        r"
        local nans = {0x7fc00000, 0xffc00000, 0x7fc12345, 0xffc54321, 0x7f800001, 0xff812345, 0x7fffffff, 0xffffffff}
        local function quieted(word) return bit32.bor(word, 0x00400000) end
        for _, n in lengths do
            local left, right, out = buffer.create(n * 4), buffer.create(n * 4), buffer.create(n * 4)
            local leftWords, rightWords = {}, {}
            for i = 0, n - 1 do
                leftWords[i], rightWords[i] = nans[word() % #nans + 1], nans[word() % #nans + 1]
                buffer.writeu32(left, i * 4, leftWords[i])
                buffer.writeu32(right, i * 4, rightWords[i])
            end
            data.add(left, 'f32', 0, right, 0, out, 0, n)
            for i = 0, n - 1 do
                local got = buffer.readu32(out, i * 4)
                assert(got == quieted(leftWords[i]) or got == quieted(rightWords[i]), string.format('add n=%d at %d: %08x', n, i, got))
            end
            -- A number on either side: that NaN, quieted, whatever the instruction order.
            local ones = buffer.create(n * 4)
            data.fill(ones, 'f32', 0, n, 1)
            data.add(left, 'f32', 0, ones, 0, out, 0, n)
            for i = 0, n - 1 do assert(buffer.readu32(out, i * 4) == quieted(leftWords[i]), `NaN + 1 at {i}`) end
            data.add(ones, 'f32', 0, right, 0, out, 0, n)
            for i = 0, n - 1 do assert(buffer.readu32(out, i * 4) == quieted(rightWords[i]), `1 + NaN at {i}`) end
            -- A NaN factor: every result is a NaN, quieted, from the element or the factor.
            data.scale(ones, 'f32', 0, n, 0 / 0, out, 0)
            for i = 0, n - 1 do assert(isNaN(buffer.readu32(out, i * 4)), `1 * NaN at {i}`) end
            data.scale(left, 'f32', 0, n, 0 / 0, out, 0)
            for i = 0, n - 1 do
                local got = buffer.readu32(out, i * 4)
                assert(isNaN(got) and bit32.band(got, 0x00400000) ~= 0, `NaN * NaN at {i}`)
            end
        end
    ",
    );
}

#[test]
fn f32_scale_matches_the_sequential_loop_for_inexact_factors_and_every_overlap() {
    f32_script(
        r"
        local factors = {
            1 / 3, 0.5, 1, -1, 0, -0.0, 0.1, 3.0000000000001, 1 + 2 ^ -40, 1 + 2 ^ -24, 1 + 2 ^ -23,
            1e300, -1e300, 1e-300, 1e-320, 1e39, 1e-46, math.huge, -math.huge,
        }
        for _, n in lengths do
            local size = 256 + (n + 40) * 4
            local base = buffer.create(size)
            corpus(base, 0, size // 4)
            for _, factor in factors do
                for _, shift in {-8, -4, -2, -1, 0, 1, 2, 4, 8, 64} do
                    local actual, expected = copy(base), copy(base)
                    data.scale(actual, 'f32', 128, n, factor, actual, 128 + shift)
                    loopScale(expected, 128, n, factor, expected, 128 + shift)
                    same(actual, expected, `scale n={n} factor={factor} shift={shift}`)
                end
                local actual, expected = buffer.create(size), buffer.create(size)
                data.scale(base, 'f32', 1, n, factor, actual, 2)
                loopScale(base, 1, n, factor, expected, 2)
                same(actual, expected, `scale n={n} factor={factor} separate`)
            end
        end
    ",
    );
}

#[test]
fn f32_clamp_matches_the_sequential_loop_for_bounds_between_f32_values() {
    f32_script(
        r"
        local bounds = {
            {-5, 5}, {0, 0}, {-0.0, 0}, {0, -0.0}, {0.1, 0.2}, {-math.huge, math.huge}, {1, 1},
            -- Strictly between adjacent f32 values: compared as doubles, rounded on write.
            {1 + 2 ^ -30, 1 + 2 ^ -29}, {1 - 2 ^ -30, 1 + 2 ^ -30}, {1 + 2 ^ -24, 1 + 2 ^ -24},
            -- Beyond f32 range: rounds to infinity or zero only when written.
            {1e39, 1e40}, {-1e40, -1e39}, {-1e-50, 1e-50}, {1e-50, 1e-49},
            -- A large finite high bound is not an absent one: infinity and values above it clamp.
            {-1, 3.4028234663852886e38}, {-1, 1e35}, {-1, 1e39}, {0, math.huge}, {-math.huge, 0},
        }
        for _, n in lengths do
            local size = 256 + (n + 40) * 4
            local base = buffer.create(size)
            corpus(base, 0, size // 4)
            for _, pair in bounds do
                local low, high = pair[1], pair[2]
                for _, shift in {-8, -4, -2, -1, 0, 1, 2, 4, 8, 64} do
                    local actual, expected = copy(base), copy(base)
                    data.clamp(actual, 'f32', 128, n, low, high, actual, 128 + shift)
                    loopClamp(expected, 128, n, low, high, expected, 128 + shift)
                    same(actual, expected, `clamp n={n} [{low}, {high}] shift={shift}`)
                end
                local actual, expected = buffer.create(size), buffer.create(size)
                data.clamp(base, 'f32', 3, n, low, high, actual, 1)
                loopClamp(base, 3, n, low, high, expected, 1)
                same(actual, expected, `clamp n={n} [{low}, {high}] separate`)
            end
        end
        for _, pair in {{5, 1}, {0 / 0, 1}, {1, 0 / 0}, {0 / 0, 0 / 0}} do
            local buf = buffer.create(8)
            local ok, message = pcall(data.clamp, buf, 'f32', 0, 2, pair[1], pair[2], buf, 0)
            assert(not ok and string.find(message, 'is not at most high', 1, true), message)
            ok, message = pcall(data.clamp, buf, 'f32', 0, 3, pair[1], pair[2], buf, 0)
            assert(not ok and string.find(message, 'is not at most high', 1, true), 'bounds are checked before spans: ' .. message)
        end
    ",
    );
}

#[test]
fn f32_fill_writes_exactly_the_span_with_the_rounded_value() {
    f32_script(
        r"
        local values = {1.5, 0.1, -0.0, 0 / 0, math.huge, -math.huge, 1e39, -1e39, 1e-46, -1e-46, 1 + 2 ^ -24, 1 + 3 * 2 ^ -25}
        for _, n in lengths do
            for _, at in {0, 1, 2, 3, 4} do
                for _, value in values do
                    local size = at + n * 4 + 8
                    local actual, expected = buffer.create(size), buffer.create(size)
                    buffer.fill(actual, 0, 0xa5) buffer.fill(expected, 0, 0xa5)
                    data.fill(actual, 'f32', at, n, value)
                    for i = 0, n - 1 do buffer.writef32(expected, at + i * 4, value) end
                    same(actual, expected, `fill n={n} at={at} value={value}`)
                end
            end
        end
    ",
    );
}

#[test]
fn f32_reductions_match_the_sequential_loop_on_adversarial_values() {
    f32_script(
        r"
        local thresholds = {0, -0.0, 1, 0.1, 1 + 2 ^ -30, -1, 1e39, -1e39, 1e-46, math.huge, -math.huge, 0 / 0}
        local tests = {
            eq = function(a, b) return a == b end, ne = function(a, b) return a ~= b end,
            lt = function(a, b) return a < b end, le = function(a, b) return a <= b end,
            gt = function(a, b) return a > b end, ge = function(a, b) return a >= b end,
        }
        local function agreeOn(buf, at, n)
            local read = function(i) return buffer.readf32(buf, at + i * 4) end
            -- Unfiltered: NaNs stay when leading and never replace; the first of a tie (either
            -- zero) wins; the sum runs in element order in doubles.
            local total, least, greatest, lo, hi = 0, nil, nil, nil, nil
            for i = 0, n - 1 do
                local v = read(i)
                total += v
                if least == nil or v < least then least, lo = v, i end
                if greatest == nil or v > greatest then greatest, hi = v, i end
            end
            local got = data.sum(buf, 'f32', at, n)
            assert(bits(got) == bits(total) or (got ~= got and total ~= total), `sum n={n}`)
            assert(bits(data.min(buf, 'f32', at, n)) == bits(least), `min n={n}`)
            assert(bits(data.max(buf, 'f32', at, n)) == bits(greatest), `max n={n}`)
            assert(data.argmin(buf, 'f32', at, n) == lo, `argmin n={n}`)
            assert(data.argmax(buf, 'f32', at, n) == hi, `argmax n={n}`)
            for name, test in tests do
                for _, threshold in thresholds do
                    local where = `{name} {threshold} n={n}`
                    local count, sum, low, high, anyOf, allOf = 0, 0, nil, nil, false, true
                    local selected = data.select(buf, 'f32', at, n, name, threshold)
                    assert(selected:len() == n, 'select length ' .. where)
                    for i = 0, n - 1 do
                        local v = read(i)
                        local hit = test(v, threshold)
                        assert(selected:get(i) == hit, `select bit {i} {where}`)
                        if hit then
                            count += 1
                            sum += v
                            if low == nil or v < low then low = v end
                            if high == nil or v > high then high = v end
                            anyOf = true
                        else
                            allOf = false
                        end
                    end
                    assert(selected:count() == count, 'select count ' .. where)
                    assert(data.countWhere(buf, 'f32', at, n, name, threshold) == count, 'countWhere ' .. where)
                    assert(data.any(buf, 'f32', at, n, name, threshold) == anyOf, 'any ' .. where)
                    assert(data.all(buf, 'f32', at, n, name, threshold) == allOf, 'all ' .. where)
                    got = data.sum(buf, 'f32', at, n, name, threshold)
                    assert(bits(got) == bits(sum) or (got ~= got and sum ~= sum), 'filtered sum ' .. where)
                    assert(bits(data.min(buf, 'f32', at, n, name, threshold)) == bits(low), 'filtered min ' .. where)
                    assert(bits(data.max(buf, 'f32', at, n, name, threshold)) == bits(high), 'filtered max ' .. where)
                end
            end
        end
        for _, n in lengths do
            for _, at in {0, 1, 2, 3} do
                local buf = buffer.create(at + n * 4)
                corpus(buf, at, n)
                agreeOn(buf, at, n)
            end
        end
        -- The deciding element at each position of a span, so a block-wise scan cannot skip it.
        for _, n in {63, 64, 65, 129} do
            for position = 0, n - 1 do
                local buf = buffer.create(n * 4)
                for i = 0, n - 1 do buffer.writef32(buf, i * 4, 1) end
                buffer.writef32(buf, position * 4, -2)
                assert(data.argmin(buf, 'f32', 0, n) == position, 'argmin finds ' .. position)
                assert(data.any(buf, 'f32', 0, n, 'lt', 0), 'any finds ' .. position)
                assert(not data.all(buf, 'f32', 0, n, 'gt', 0), 'all finds ' .. position)
                assert(data.countWhere(buf, 'f32', 0, n, 'lt', 0) == 1, 'count finds ' .. position)
                -- Ties: the first of two equal lows, and -0 against +0 keeps whichever came first.
                buffer.writef32(buf, (n - 1) * 4, -2)
                assert(data.argmin(buf, 'f32', 0, n) == position, 'the first of a tie at ' .. position)
                for i = 0, n - 1 do buffer.writef32(buf, i * 4, 0) end
                buffer.writef32(buf, position * 4, -0.0)
                assert(data.argmin(buf, 'f32', 0, n) == 0, '-0 is not less than +0')
                assert((1 / data.min(buf, 'f32', 0, n) > 0) == (position ~= 0), 'the first zero wins at ' .. position)
                -- A NaN that leads pins the result; one that follows never replaces.
                buffer.writef32(buf, position * 4, 0 / 0)
                local least = data.min(buf, 'f32', 0, n)
                if position == 0 then
                    assert(least ~= least and data.argmax(buf, 'f32', 0, n) == 0, 'a leading NaN stays')
                else
                    assert(least == 0 and data.argmin(buf, 'f32', 0, n) == 0, 'a later NaN never replaces')
                end
            end
        end
    ",
    );
}

/// The specialization runs after the spans are checked, so it cannot change what fails or how.
#[test]
fn f32_spans_that_do_not_fit_raise_the_same_errors_before_writing() {
    f32_script(
        r"
        local buf = buffer.create(16)
        buffer.fill(buf, 0, 0x5a)
        local before = buffer.tostring(buf)
        for _, case in {
            { function() data.add(buf, 'f32', 0, buf, 0, buf, 4, 4) end, 'data.add: span of 4 f32 at offset 4 exceeds the buffer length 16' },
            { function() data.add(buf, 'f32', 4, buf, 0, buf, 0, 4) end, 'data.add: span of 4 f32 at offset 4 exceeds the buffer length 16' },
            { function() data.add(buf, 'f32', 0, buf, 4, buf, 0, 4) end, 'data.add: span of 4 f32 at offset 4 exceeds the buffer length 16' },
            { function() data.add(buf, 'f32', -1, buf, 0, buf, 0, 1) end, 'data.add: negative offset -1' },
            { function() data.add(buf, 'f32', 0, buf, 0, buf, 0, -1) end, 'data.add: negative count -1' },
            { function() data.scale(buf, 'f32', 0, 5, 2, buf, 0) end, 'data.scale: span of 5 f32 at offset 0' },
            { function() data.scale(buf, 'f32', 0, 4, 2, buf, 1) end, 'data.scale: span of 4 f32 at offset 1' },
            { function() data.clamp(buf, 'f32', 0, 5, 0, 1, buf, 0) end, 'data.clamp: span of 5 f32 at offset 0' },
            { function() data.fill(buf, 'f32', 13, 1, 1) end, 'data.fill: span of 1 f32 at offset 13' },
            { function() data.fill(buf, 'f32', 0, 2 ^ 53, 1) end, 'exceeds the buffer length' },
            { function() data.fill(buf, 'f32', 17, 0, 1) end, 'data.fill: span of 0 f32 at offset 17' },
            { function() data.sum(buf, 'f32', 0, 5) end, 'data.sum: span of 5 f32' },
            { function() data.min(buf, 'f32', 0, 5) end, 'data.min: span of 5 f32' },
            { function() data.argmax(buf, 'f32', 0, 5) end, 'data.argmax: span of 5 f32' },
            { function() data.countWhere(buf, 'f32', 0, 5, 'gt', 0) end, 'data.countWhere: span of 5 f32' },
            { function() data.any(buf, 'f32', 0, 5, 'gt', 0) end, 'data.any: span of 5 f32' },
            { function() data.select(buf, 'f32', 0, 5, 'gt', 0) end, 'data.select: span of 5 f32' },
        } do
            local ok, message = pcall(case[1])
            assert(not ok and string.find(tostring(message), case[2], 1, true), tostring(message))
        end
        assert(buffer.tostring(buf) == before, 'nothing was written')
        -- An empty span at the very end is in bounds and touches nothing, on every operation.
        data.add(buf, 'f32', 16, buf, 16, buf, 16, 0)
        data.scale(buf, 'f32', 16, 0, 2, buf, 16)
        data.clamp(buf, 'f32', 16, 0, 0, 1, buf, 16)
        data.fill(buf, 'f32', 16, 0, 1)
        assert(buffer.tostring(buf) == before and data.sum(buf, 'f32', 16, 0) == 0 and data.min(buf, 'f32', 16, 0) == nil)
        assert(data.countWhere(buf, 'f32', 16, 0, 'eq', 0) == 0 and not data.any(buf, 'f32', 16, 0, 'eq', 0) and data.all(buf, 'f32', 16, 0, 'eq', 0))
        -- f32@4 is the contiguous layout spelled with a stride, f32@4+0 with a field offset too.
        local a, b, c = buffer.create(16), buffer.create(16), buffer.create(16)
        corpus(a, 0, 4)
        data.scale(a, 'f32@4', 0, 4, 2, b, 0)
        data.scale(a, 'f32@4+0', 0, 4, 2, c, 0)
        same(b, c, 'spelled strides')
        data.scale(a, 'f32', 0, 4, 2, c, 0)
        same(b, c, 'spelled contiguous')
    ",
    );
}

/// Layouts next to the contiguous one keep the generic path's meaning: strides that leave gaps
/// write only their field, and other kinds convert as they did, however the output overlaps.
#[test]
fn neighbours_of_contiguous_f32_keep_their_results() {
    f32_script(
        r"
        local base = buffer.create(384)
        corpus(base, 0, 96)
        for _, layout in {{'f32@8', 8, 0}, {'f32@8+4', 8, 4}, {'f32@5', 5, 0}, {'f32@12+3', 12, 3}} do
            local name, stride, field = layout[1], layout[2], layout[3]
            local count = (384 - 16 - field - 4) // stride
            local actual, expected = copy(base), copy(base)
            data.scale(actual, name, 0, count, 1 / 3, actual, 8)
            for i = 0, count - 1 do
                buffer.writef32(expected, 8 + field + i * stride, buffer.readf32(expected, field + i * stride) * (1 / 3))
            end
            same(actual, expected, 'strided scale ' .. name)
        end
        local words = buffer.create(384)
        for i = 0, 95 do buffer.writef64(words, (i // 2) * 8, ((word() % 2000001) - 1000000) / 8) end
        for _, kind in {{'f64', 8}, {'i32', 4}, {'u32', 4}, {'i16', 2}, {'u16', 2}, {'i8', 1}, {'u8', 1}} do
            local name, size = kind[1], kind[2]
            local read, write = buffer['read' .. name], buffer['write' .. name]
            local actual, expected = copy(words), copy(words)
            data.add(actual, name, 0, actual, 8, actual, size, 16)
            for i = 0, 15 do write(expected, size + i * size, read(expected, i * size) + read(expected, 8 + i * size)) end
            same(actual, expected, 'overlapping add ' .. name)
        end
    ",
    );
}

/// Every other contiguous kind against handwritten `buffer` loops, overlaps included. Values stay
/// well inside each kind's conversion range, where the `buffer` library defines its writes; the
/// unit tests in `src/data` reach the saturating edges against the generic loop.
#[test]
fn other_contiguous_kinds_match_the_sequential_loop() {
    f32_script(
        r"
        local kinds = {{'u8', 1}, {'i8', 1}, {'u16', 2}, {'i16', 2}, {'u32', 4}, {'i32', 4}, {'f64', 8}}
        local thresholds = {0, 1, 1.5, -1, -1.5, 100, 1e300, -1e300, math.huge, -math.huge, 0 / 0}
        local tests = {
            eq = function(a, b) return a == b end, ne = function(a, b) return a ~= b end,
            lt = function(a, b) return a < b end, le = function(a, b) return a <= b end,
            gt = function(a, b) return a > b end, ge = function(a, b) return a >= b end,
        }
        for _, entry in kinds do
            local name, width = entry[1], entry[2]
            local read, write = buffer['read' .. name], buffer['write' .. name]
            for _, n in {0, 1, 3, 8, 9, 33, 63, 64, 65, 129} do
                local size = 64 + (n + 16) * width
                local base = buffer.create(size)
                for i = 0, size // width - 1 do
                    local value = word() % 201 - 100
                    if string.sub(name, 1, 1) == 'u' then value = math.abs(value) end
                    write(base, i * width, if name == 'f64' then value / 8 else value)
                end
                local at = 32
                for _, shift in {-2 * width, -width, 0, width, 2 * width, 16 * width} do
                    local where = `{name} n={n} shift={shift}`
                    local actual, expected = copy(base), copy(base)
                    data.add(actual, name, at, actual, at + width, actual, at + shift, n)
                    for i = 0, n - 1 do
                        write(expected, at + shift + i * width, read(expected, at + i * width) + read(expected, at + width + i * width))
                    end
                    same(actual, expected, 'add ' .. where)
                    actual, expected = copy(base), copy(base)
                    data.scale(actual, name, at, n, 0.5, actual, at + shift)
                    for i = 0, n - 1 do write(expected, at + shift + i * width, read(expected, at + i * width) * 0.5) end
                    same(actual, expected, 'scale ' .. where)
                    actual, expected = copy(base), copy(base)
                    data.clamp(actual, name, at, n, 2.5, 50.5, actual, at + shift)
                    for i = 0, n - 1 do
                        write(expected, at + shift + i * width, math.clamp(read(expected, at + i * width), 2.5, 50.5))
                    end
                    same(actual, expected, 'clamp ' .. where)
                end
                local actual, expected = copy(base), copy(base)
                data.fill(actual, name, at, n, 77.5)
                for i = 0, n - 1 do write(expected, at + i * width, 77.5) end
                same(actual, expected, `fill {name} n={n}`)
                local total, low, high, lowAt, highAt = 0, nil, nil, nil, nil
                for i = 0, n - 1 do
                    local value = read(base, at + i * width)
                    total += value
                    if low == nil or value < low then low, lowAt = value, i end
                    if high == nil or value > high then high, highAt = value, i end
                end
                assert(data.sum(base, name, at, n) == total, `sum {name} n={n}`)
                assert(data.min(base, name, at, n) == low and data.max(base, name, at, n) == high, `extremes {name} n={n}`)
                assert(data.argmin(base, name, at, n) == lowAt and data.argmax(base, name, at, n) == highAt, `arg extremes {name} n={n}`)
                for comparison, test in tests do
                    for _, threshold in thresholds do
                        local count = 0
                        local selected = data.select(base, name, at, n, comparison, threshold)
                        for i = 0, n - 1 do
                            local hit = test(read(base, at + i * width), threshold)
                            assert(selected:get(i) == hit, `select {name} {comparison} {threshold} at {i}`)
                            if hit then count += 1 end
                        end
                        local where = `{name} {comparison} {threshold} n={n}`
                        assert(data.countWhere(base, name, at, n, comparison, threshold) == count, 'count ' .. where)
                        assert(data.any(base, name, at, n, comparison, threshold) == (count > 0), 'any ' .. where)
                        assert(data.all(base, name, at, n, comparison, threshold) == (count == n), 'all ' .. where)
                    end
                end
            end
        end
    ",
    );
}

/// The lowered receivers are separate code, untouched by the specialization; both must still
/// return the same bits as the bound functions on the f32 corpus, under native code.
#[cfg(feature = "jit")]
#[test]
fn lowered_f32_receivers_agree_with_the_module_functions_on_adversarial_values() {
    let Some((runtime, before)) = native_runtime() else { return };
    let chunk = format!(
        "--!native\n{F32_CORPUS}\n{}",
        r"
        local K: dream_data_Kind_f32 = data.f32()
        for _, n in lengths do
            local buf = buffer.create(n * 4 + 3)
            corpus(buf, 3, n)
            local got, want = K:sum(buf, 3, n), data.sum(buf, 'f32', 3, n)
            assert(bits(got) == bits(want) or (got ~= got and want ~= want), `sum n={n}`)
            got, want = K:min(buf, 3, n), data.min(buf, 'f32', 3, n)
            assert(bits(got) == bits(want), `min n={n}`)
            got, want = K:max(buf, 3, n), data.max(buf, 'f32', 3, n)
            assert(bits(got) == bits(want), `max n={n}`)
            local count = K:countGt(buf, 3, n, 1)
            assert(count == data.countWhere(buf, 'f32', 3, n, 'gt', 1), `countGt n={n}`)
            count = K:countNe(buf, 3, n, 0 / 0)
            assert(count == data.countWhere(buf, 'f32', 3, n, 'ne', 0 / 0), `countNe n={n}`)
            local hit = K:anyLt(buf, 3, n, 0)
            assert(hit == data.any(buf, 'f32', 3, n, 'lt', 0), `anyLt n={n}`)
            hit = K:allGe(buf, 3, n, 0)
            assert(hit == data.all(buf, 'f32', 3, n, 'ge', 0), `allGe n={n}`)
            local mine, theirs = data.selection(1), data.selection(1)
            local selected = K:selectGt(buf, 3, n, 1, mine)
            data.select(buf, 'f32', 3, n, 'gt', 1, theirs)
            assert(selected == mine and mine:xor(theirs):count() == 0, `selectGt n={n}`)
        end
        ",
    );
    run_native(&runtime, &chunk);
    assert!(l3i::data::lowering::lowered_sites() > before, "the receiver calls were lowered");
}

/// A selection's bitset is Rust's memory, outside the VM's limit: a length nobody can allocate is
/// a Lua error, not an aborted host (it once was, through Vec's infallible allocation). On a
/// 32-bit target the length also saturates instead of being reported as negative.
#[test]
fn a_selection_too_large_to_allocate_raises() {
    exec(
        r"
        local ok, message = pcall(data.selection, 2 ^ 62)
        assert(not ok and string.find(message, 'no memory for a selection', 1, true), tostring(message))
        ok, message = pcall(data.selection, -1)
        assert(not ok and string.find(message, 'negative length', 1, true), tostring(message))
        assert(data.selection(64):len() == 64)
    ",
    );
}
