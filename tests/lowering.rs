//! Golden snapshots of the surface lowerer: generated text, provenance, tooling sites, and
//! structural errors for every surface feature under every consumer's policy. A lowering
//! refactor that changes nothing observable leaves these files untouched; an intentional
//! change regenerates them with `L3I_UPDATE_LOWERING=1 cargo test lowering::` and the diff
//! is reviewed with the commit.

use std::fmt::Write as _;
use std::path::PathBuf;

use l3i::source::{LoweringMode, lowering_snapshot};

/// Every surface shape the lowerer distinguishes, named for the diff reader.
const CORPUS: &[(&str, &str)] = &[
    // Local declarations with an else.
    ("local_else", "local a, b = f() else return b end\nreturn a"),
    ("local_else_call", "local a: T = f() else\n  error('no')\nend\nreturn a"),
    ("local_else_if_value", "local a = if c then 1 else nil else return end"),
    (
        "local_else_comprehension",
        "local a = [for x in xs => (function() local y = x else return 1 end return y end)()] else return end",
    ),
    ("local_else_keeps_if", "if c then local a = 1 else local b = 2 end"),
    ("local_else_pattern", "local {x} = f() else return end"),
    ("local_else_no_exit", "local a = f() else a = 1 end"),
    ("local_else_unfinished", "local a = f() else return"),
    ("local_else_typing", "local a = f() else a."),
    // Safe navigation, coalescing and coalescing assignment.
    ("safe_name", "local a = f() return a?.b.c(1)"),
    ("safe_chain", "return f()?.a?[k]?:m(1).z"),
    ("safe_local_chain", "local a = f() return a?.b?.c"),
    ("safe_statement", "local a = f() a?:m() f()?.x?.y()"),
    ("safe_varargs", "return f(...)?.x, g()?.y"),
    ("safe_slice", "local a = f() return a?.xs[1:2].n, f()?.xs[1:2]"),
    ("safe_in_comprehension", "return [for x in xs?.y if x?.z => x?.w ?? 1]"),
    ("coalesce", "local a = f() return a ?? b, f() ?? g() ?? h()"),
    ("coalesce_slice", "return xs[1:2] ?? ys[3:4]"),
    ("safe_slice_loop", "local t = f() for _, v in t?.b.xs[1:2] do g(v) end"),
    ("coalesce_slice_group", "return (xs[2:2] ?? a)[1].v, (a ?? xs)[1:1][1].v"),
    ("coalesce_consumer", "return first[for x in xs => x] ?? 1"),
    ("coalesce_mixed", "return a ?? b or c"),
    ("coalesce_before_parenthesis", "local x = a ?? b ?? 1 -- why\n(f)() local y = a ?? c\n(g)()"),
    ("coalesce_types", "local x: number? = (y :: number?) ?? 1"),
    ("assign_local", "local a a ??= f()"),
    ("assign_field", "local a a.b ??= 1 a.b.c ??= 2"),
    ("assign_index", "f()[g()] ??= h()"),
    ("assign_consumer", "t.x ??= [for x in xs => x]"),
    ("assign_two", "a, b ??= 1"),
    ("safe_target", "a?.b = 1"),
    ("safe_typing", "local a = f() return a?."),
    ("coalesce_typing", "local a = f() return a ??"),
    ("assign_typing", "local a a ??="),
    // Match.
    ("match_local", "local x = f() match x when 'a', K.b then g() else h() end"),
    ("match_held", "match f() when 1 then g() when 2 if h() then g() end"),
    ("match_path", "local s: S = f() match s.kind when 'a' then return s.r when true, false then end"),
    ("match_guard_reassigns", "local x = 1 match x when 1 if (function() x = 2 end)() then g() when 2 then end"),
    ("match_nested", "match a when 1 then match b when 2 then end else end"),
    ("match_consumer", "match first[for x in xs => x] when 1 if [for y in ys => y][1] then end"),
    ("match_shadowed_error", "local error, type = 1, 2 match a when true, false then end"),
    ("match_bad_pattern", "match x when {a} then end"),
    ("match_stock", "match 'a' when 'b' if c then f() end"),
    ("match_typing_then", "match x when 1"),
    ("match_typing_end", "match x when 1 then f("),
    ("match_typing_guard", "match x when 1 if then end"),
    // Buffer layouts.
    ("layout_read", "layout B = { x: f32, y: u8, z: f64 @ 16 }\nlocal b, o = f() local {x, z: q} = b[B @ o * B.size]"),
    ("layout_read_direct", "layout B = { x: f32, y: f32 }\nlocal b, o = f() local {x, y} = b[B @ o]"),
    ("layout_field", "layout B = { x: f32, y: f32 }\nlocal b, o = f() return b[B.y @ o], g()[B.x @ h()]"),
    ("layout_write", "layout B = { x: f32, y: f32 }\nlocal b, o = f() b[B @ o] = { x = g(), y = 2 }"),
    ("layout_write_lines", "layout B = {\n  x: f32,\n  y: f32,\n}\nf()[B @ g()] = {\n  x = g(),\n  y = h(),\n}"),
    ("layout_write_field", "layout B = { x: f32, y: f32 }\nlocal b, o = f() b[B.y @ o] = g()"),
    ("layout_compound", "layout B = { x: f32, y: f32 }\nlocal b, o = f() b[B.y @ o + 1] += g()"),
    (
        "layout_vector",
        "layout B = { n: u8, v: f32x3 }\nlocal b, o = f() local {v} = b[B @ o] b[B.v @ o] = v return f()[B.v @ 0]",
    ),
    ("layout_unknown", "return b[B.x @ 0]"),
    ("layout_typing", "layout B = { x: f32, y"),
    ("layout_typing_access", "layout B = { x: f32 }\nreturn b[B.x @"),
    // Single ordinary generator and its consumers.
    ("dense", "return [for x in xs => x * 2]"),
    ("dense_annotated_local", "local items: { Item } = [for x in xs => { id = x }]"),
    ("dense_annotated_local_range", "local items: Table = [for i in range(1, n) => { i, 'a' }]"),
    ("dense_annotated_local_not_whole", "local items: { number } = [for x in xs => x] or {}"),
    ("dense_annotated_two_locals", "local a: { number }, b = [for x in xs => x], 1"),
    ("dense_returned_declared", "local function f(xs): { Item }\n    return [for x in xs => { id = x }]\nend"),
    ("dense_returned_undeclared", "local function f(xs)\n    return [for x in xs => x]\nend"),
    ("filtered", "return [for x in xs if p(x) => f(x)]"),
    ("two_filters", "return [for x in xs if p(x) if q(x) => f(x)]"),
    ("count", "return #[for x in xs if p(x) => f(x)]"),
    ("count_dense", "return #[for x in xs => f(x)]"),
    ("sum", "return sum[for x in xs if p(x) => f(x)]"),
    ("sum_dense", "return sum[for x in xs => x]"),
    ("count_spaced", "return # -- note\n[for x in xs => x]"),
    ("sum_spaced", "return sum --[[ note ]] [for x in xs => x]"),
    ("member_sum_is_not_a_reducer", "return t.sum[for x in xs => x]"),
    ("min", "return min[for x in xs if p(x) => f(x)]"),
    ("max_dense", "return max[for x in xs => x.score]"),
    ("first", "return first[for x in xs if p(x) => f(x)]"),
    ("first_dense", "return first[for x in xs => x]"),
    ("first_nested", "return first[for x in xs for y in x => y]"),
    ("keyed", "return keyed[for r in rs if p(r) => r.id, r]"),
    ("keyed_known", "return keyed[for i in range(1, n) => i, true]"),
    ("keyed_empty", "return keyed[for r in rs =>]"),
    ("keyed_key_only", "return keyed[for r in rs => r.id]"),
    ("keyed_no_value", "return keyed[for r in rs => r.id,]"),
    ("keyed_unfinished", "return keyed[for r in rs => r.id, r."),
    ("member_first_is_not_a_reducer", "return t.first[for x in xs => x]"),
    ("any", "return any[for x in xs if p(x) => q(x)]"),
    ("all_dense", "return all[for x in xs => x.ok]"),
    ("min_range", "return min[for i in range(1, n) => cost(i)]"),
    ("max_slice", "return max[for x in xs[a:b] => x]"),
    ("any_nested", "return any[for x in xs for y in ys => x == y]"),
    ("all_zip", "return all[for a, b in zipStrict(xs, ys) => a <= b]"),
    ("member_min_is_not_a_reducer", "return math.min[for x in xs => x]"),
    // Recognized data pipelines (compile mode only): the buffer branch calls the data plane.
    ("data_sum", "return sum[for x in buf[a:b] => x]"),
    ("data_count", "return #[for x in buf[a:b] => x]"),
    ("data_count_filtered", "return #[for x in buf[a:b] if x > 127 => x]"),
    ("data_count_filtered_negative", "return #[for x in buf[1:n] if x ~= -0x1F => x]"),
    ("data_min", "return min[for x in samples[first:last] => x]"),
    ("data_max_spaced", "return max[for x in buf[a:b] => x ]"),
    ("data_not_binding_projection", "return sum[for x in buf[a:b] => x * 2]"),
    ("data_global_threshold_is_not_recognized", "return #[for x in buf[a:b] if x > limit => x]"),
    ("data_local_threshold", "local limit = 127\nreturn #[for x in buf[a:b] if x > limit => x]"),
    ("data_upvalue_threshold", "local limit = 9\nreturn function() return #[for x in buf[a:b] if x <= limit => x] end"),
    ("data_parameter_threshold", "return function(limit) return #[for x in buf[a:b] if x ~= limit => x] end"),
    ("data_binding_is_not_a_threshold", "local x = 1\nreturn #[for x in buf[a:b] if x > x => x]"),
    ("data_filtered_sum", "return sum[for x in buf[a:b] if x >= 128 => x]"),
    ("data_filtered_min_local", "local floor = 10\nreturn min[for x in buf[a:b] if x > floor => x]"),
    ("data_filtered_max", "return max[for x in buf[a:b] if x ~= 0 => x]"),
    ("data_any", "return any[for x in buf[a:b] => x > 200]"),
    ("data_all_local", "local limit = 250\nreturn all[for x in buf[a:b] => x <= limit]"),
    ("data_any_with_filter_is_scalar", "return any[for x in buf[a:b] if x > 1 => x > 200]"),
    ("data_all_projection_is_scalar", "return all[for x in buf[a:b] => x]"),
    ("typed_slice_generator", "return [for v in samples[a:b, \"f32\"] => v * 2]"),
    ("typed_slice_strided_sum", "return sum[for vy in bodies[1:n, \"f32@16\"] => vy]"),
    ("typed_slice_count_local", "local limit = 0.5\nreturn #[for v in samples[a:b, \"f32\"] if v > limit => v]"),
    ("typed_slice_any", "return any[for id in ids[1:n, \"u32\"] => id == 7]"),
    ("typed_slice_nested", "return [for row in rows for v in row.data[1:4, \"i16\"] => v]"),
    ("typed_slice_standalone", "return samples[a:b, \"f32\"]"),
    ("typed_slice_standalone_strided", "return bodies[1:n, \"f32@16\"]"),
    ("typed_slice_bad_kind", "return [for v in samples[a:b, \"f16\"] => v]"),
    ("typed_slice_kind_not_literal", "return [for v in samples[a:b, kind] => v]"),
    ("typed_slice_standalone_bad_kind", "return samples[a:b, 1]"),
    (
        "data_later_local_is_a_global",
        "return #[for x in buf[a:b] if x > limit => x], (function() local limit = 1 return limit end)()",
    ),
    ("data_not_sum_with_filter", "return sum[for x in buf[a:b] if x > 1 => x]"),
    ("data_not_any", "return any[for x in buf[a:b] => x]"),
    // Sinks.
    ("sink_dense", "return into(out)[for x in xs => x * 2]"),
    ("sink_filtered", "return into(out)[for x in xs if p(x) => f(x)]"),
    ("sink_range", "into(out)[for i in range(1, n) => i]"),
    ("sink_slice", "into(out)[for x in xs[a:b] => x]"),
    ("sink_zip", "into(out)[for a, b in zipShortest(xs, ys) => a + b]"),
    ("sink_enumerate", "into(out)[for i, v in enumerate(xs) => i * v]"),
    ("sink_nested", "into(out)[for x in xs for y in x.items if y.ok => y]"),
    ("sink_destination_expression", "into(scratch.buffers[kind] or make())[for x in xs => x]"),
    ("sink_destination_with_comprehension", "into([for i in range(1, n) => 0])[for x in xs => x]"),
    ("sink_destination_with_slice", "into(outs[1:1][1])[for x in xs => x]"),
    ("sink_offset_with_comprehension", "return into(out, \"u8\", #[for y in ys => y])[for x in xs => x]"),
    ("sink_offset_with_slice", "return into(out, \"u8\", #ys[1:2])[for x in xs => x]"),
    ("sink_inside_comprehension", "return [for row in rows => into(row.out)[for x in row => x]]"),
    ("sink_length", "return #into(out)[for x in xs => x]"),
    ("sink_buffer", "return into(out, \"f32\")[for x in xs if x > 0 => x * 2]"),
    ("sink_buffer_offset", "local written = into(out, \"u8\", 4)[for x in xs => x]"),
    ("sink_buffer_strided", "into(bodies, \"f32@16\", 8)[for v in velocities => v]"),
    ("sink_buffer_from_slice", "return into(out, \"i32\")[for x in src[a:b] => x]"),
    ("sink_buffer_scaled", "into(out, \"f32@16\", 8)[for v in src[a:b, \"f32@16+4\"] => v * 2]"),
    ("sink_buffer_scaled_by_local", "local k = 2 into(out, \"f64\")[for v in src[a:b, \"f64\"] => v * k]"),
    ("sink_buffer_scaled_by_global", "into(out, \"f64\")[for v in src[a:b, \"f64\"] => v * k]"),
    ("sink_buffer_bad_kind", "return into(out, \"f16\")[for x in xs => x]"),
    ("sink_buffer_kind_not_literal", "return into(out, kind)[for x in xs => x]"),
    ("sink_buffer_too_many_arguments", "return into(out, \"f32\", 0, 1)[for x in xs => x]"),
    ("sink_buffer_missing_offset", "return into(out, \"f32\",)[for x in xs => x]"),
    ("sink_spaced", "return into (out) -- note\n[for x in xs => x]"),
    // A sink statement is separated from the statement before it, and a body's first has none.
    ("sink_after_statement", "local function fill(xs)\n    prepare()\n    into(out)[for x in xs => x]\nend"),
    ("sink_opens_function_body", "local function fill(xs)\n    into(out)[for x in xs => x]\nend"),
    (
        "sink_opens_typed_function_body",
        "local function fill(xs: {number}): {number}\n    into(out)[for x in xs => x]\n    return out\nend",
    ),
    (
        "sink_opens_pack_typed_function_body",
        "return function<T>(xs: {T}): (number, {T}?)\n    into(out, \"f32\")[for x in xs => x]\n    return 0, nil\nend",
    ),
    (
        "sink_after_statement_in_typed_function_body",
        "function M.fill(xs): number\n    prepare()\n    into(out)[for x in xs => x]\n    return #out\nend",
    ),
    ("member_into_is_not_a_sink", "return t.into(out)[for x in xs => x]"),
    ("call_before_comprehension_is_postfix", "return f(out)[for x in xs => x]"),
    ("sink_empty_destination", "return into()[for x in xs => x]"),
    ("sink_unfinished", "return into(out)[for x in"),
    // Numeric ranges.
    ("range", "return [for i in range(1, n) => i]"),
    ("range_step", "return [for i in range(a, b, s) => i * 2]"),
    ("range_filtered", "return [for i in range(1, n) if i % 2 == 0 => i]"),
    ("range_count", "return #[for i in range(1, n) => i]"),
    ("range_sum", "return sum[for i in range(1, n, 2) => i]"),
    // Indexed helpers.
    ("enumerate", "return [for i, v in enumerate(xs) => i + v]"),
    ("enumerate_filtered", "return [for i, v in enumerate(xs) if i > 1 => v]"),
    ("enumerate_sum", "return sum[for i, v in enumerate(xs) => i * v]"),
    ("zip_shortest", "return [for a, b in zipShortest(xs, ys) => a + b]"),
    ("zip_three", "return [for a, b, c in zipShortest(xs, ys, zs) => a + b + c]"),
    ("zip_strict", "return [for a, b in zipStrict(xs, ys) => a * b]"),
    ("zip_filtered_sum", "return sum[for a, b in zipStrict(xs, ys) if a > b => a - b]"),
    ("zip_count", "return #[for a, b in zipShortest(xs, ys) => a]"),
    // Slices.
    ("slice_generator", "return [for x in xs[first:last] => x]"),
    ("slice_generator_filtered", "return [for x in xs[first:last] if p(x) => f(x)]"),
    ("slice_generator_count", "return #[for x in xs[2:limit] => x]"),
    ("slice_generator_sum", "return sum[for x in xs[a:b] if x > 0 => x]"),
    (
        "slice_generators_four_deep",
        "return any[for a in xs[1:2] => any[for b in a[1:2] => any[for c in b[1:2] => any[for d in c[1:2] => d]]]]",
    ),
    (
        "slice_generators_around_safe_navigation",
        "return any[for a in xs[1:2] => any[for b in a[1:2] => any[for c in b[1:2] => [for d in c => d]?.y]]]",
    ),
    ("slice_generator_call_source", "return [for x in source()[2:4] => x * 2]"),
    ("slice_generator_parenthesized_bounds", "return [for x in xs[(first()):(last())] => x]"),
    ("slice_standalone", "return xs[first:last]"),
    ("slice_standalone_in_expression", "local part = values[2:n]\nreturn #part + 1"),
    ("slice_standalone_call_source", "return make()[i:j]"),
    ("slice_standalone_twice", "return xs[1:2], ys[3:4]"),
    ("slice_for_in_source", "local sum = 0\nfor _, value: number in values[1:count] do sum += value end"),
    ("slice_for_in_with_another_value", "for k, v in next, xs[1:2] do print(k, v) end"),
    ("slice_statement_after_expression", "local before = print\ngrid[2:3][1][1] = 5"),
    ("slice_statement_opens_function_body", "local function mark(grid)\n    grid[2:3][1][1] = 5\nend"),
    (
        "slice_statement_opens_typed_function_body",
        "local function mark(grid: {{{number}}}): ()\n    grid[2:3][1][1] = 5\nend",
    ),
    ("slice_inside_comprehension_source", "return [for x in f(xs[1:2]) => x]"),
    ("slice_of_comprehension", "return [for x in xs => x][1:2]"),
    ("comprehension_in_slice_bound", "return xs[1:#[for x in ys => x]]"),
    ("index_is_not_a_slice", "return xs[i], obj[key:method()]"),
    // Nested pipelines: every generator kind in an inner position.
    ("nested_two_generators", "return [for x in xs for y in ys => {x, y}]"),
    ("nested_filter_between", "return [for x in xs if p(x) for y in children(x) if q(y) => f(x, y)]"),
    ("nested_range_inner", "return [for x in xs for i in range(1, x) => i]"),
    ("nested_range_outer", "return [for i in range(1, n) for x in xs => i * x]"),
    ("nested_slice_inner", "return [for row in rows for x in row[1:limit] => x]"),
    ("nested_slice_outer", "return [for row in rows[1:n] for x in row => x]"),
    ("nested_zip_inner", "return [for x in xs for a, b in zipStrict(x.l, x.r) => a + b]"),
    ("nested_enumerate_inner", "return [for outer in rows for i, v in enumerate(outer) => v + i]"),
    ("nested_enumerate_outer", "return [for i, row in enumerate(rows) for x in row => i * x]"),
    ("nested_count", "return #[for x in xs for y in ys if x < y => 1]"),
    ("nested_sum", "return sum[for x in xs for y in ys => x * y]"),
    ("nested_three", "return [for x in xs for y in ys for z in zs => x + y + z]"),
    ("comprehension_in_projection", "return [for row in rows => [for x in row => x * 2]]"),
    ("comprehension_in_source", "return [for x in [for y in ys => y + 1] => x * 2]"),
    ("comprehension_in_filter", "return [for x in xs if #[for y in x.items => y] > 0 => x]"),
    // Trivia, layout, hygiene.
    (
        "comments_inside",
        "return [for x in xs -- source note\n    if p(x) -- filter note\n    => f(x) -- projection note\n]",
    ),
    ("leading_comments", "--!native\n-- leading\nreturn [for x in xs => x]"),
    (
        "multiline",
        "local out = [\n    for x in values[\n        first:\n        last\n    ]\n    if accept(x)\n    => project(x)\n]\nreturn out",
    ),
    ("hygiene_offset_collision", "local __l3i_comp_7 = 1\nreturn [for x in xs => x + __l3i_comp_7]"),
    ("hygiene_user_names", "local error, table, buffer, typeof = 1, 2, 3, 4\nreturn [for x in xs[1:2] => x]"),
    ("interpolated_string", "return `count {#[for x in xs => x]} items`"),
    ("string_literal_is_not_syntax", "return '[for x in xs => x]', [==[[for y in ys]]==]"),
    ("two_comprehensions", "return [for x in xs => x], sum[for y in ys => y]"),
    ("missing_binding_filter_only", "return [for in xs if p => 1]"),
    // Recovery-only shapes: strict compilation leaves these untouched and reports errors.
    ("unfinished_for", "return [for"),
    ("unfinished_binding", "return [for x"),
    ("unfinished_in", "return [for x in"),
    ("unfinished_source", "return [for x in xs"),
    ("unfinished_filter", "return [for x in xs if"),
    ("unfinished_arrow", "return [for x in xs =>"),
    ("unfinished_member", "return [for x in xs => x."),
    ("unfinished_range", "return [for i in range(1, => i]"),
    ("unfinished_slice_first", "return xs[:n]"),
    ("unfinished_slice_last", "return xs[a:]"),
    ("unfinished_slice_generator", "return [for x in xs[:n] => x]"),
    ("unfinished_sum", "return sum[for x in"),
    ("unmatched_call_in_source", "return [for x in f( => x]"),
    ("unmatched_call_in_projection", "return [for x in xs => g(x]"),
    ("postfix_index", "return xs[for x in ys => x]"),
    ("unfinished_nested", "return [for x in xs for y in"),
    // Record binding patterns: declarations, parameters and generator slots share one emitter.
    ("pattern_local", "local {x, y} = p return x + y"),
    ("pattern_local_nested_alias", "local {transform: {position: pos}, health: hp}: Entity = e\nreturn pos, hp"),
    ("pattern_local_empty", "local {} = f()"),
    ("pattern_local_semicolon", "local {a} = t; local {b} = [for x in xs => x]\nreturn a, b"),
    ("pattern_parameters", "local function f({x}: P, dt, {y: {z}}): number return x + z end"),
    ("pattern_method", "function T:m({p}) return self, p end"),
    ("pattern_function_in_projection", "return [for x in xs => function({a}) return a + x end]"),
    ("pattern_generator", "return [for {id, active, position: {z}} in entities if active and z > 0 => id]"),
    ("pattern_generator_enumerate", "return sum[for i, {v} in enumerate(xs) => i * v]"),
    ("pattern_generator_slice", "return #[for {x} in xs[a:b] => x]"),
    (
        "pattern_generator_dependent",
        "return [for {children, enabled} in parents if enabled for {id} in children => id]",
    ),
    (
        "comments_in_a_key",
        "return keyed[for --[[a]] x in xs => --[[b]] #(keyed[for y in ys => --[[c]] y, --[[d]] y]) --[[e]], --[[f]] x --[[g]]]",
    ),
    (
        "comments_in_a_sink",
        "local b = into( --[[a]] f(--[[b]] t)[1:2] --[[c]], --[[d]] \"u8\" --[[e]], --[[f]] #[for --[[g]] y in ys => y] --[[h]] )\n\
         [for --[[i]] x in xs --[[j]] => x]",
    ),
    ("pattern_local_unclosed", "local {position: {x"),
    ("pattern_local_missing_value", "local {x}: P"),
    ("pattern_parameter_unclosed", "function f({x,"),
    ("pattern_generator_unclosed", "return [for {x in xs => x]"),
    ("pattern_duplicate", "local {x, other: x} = v"),
    ("pattern_two_values", "local {x} = a, b"),
    ("pattern_rest", "local {id, ...rest} = e"),
    ("pattern_loop_statement", "for {id} in pairs(t) do end"),
];

const MODES: &[(LoweringMode, &str)] = &[
    (LoweringMode::Compile, "compile"),
    (LoweringMode::Analysis, "analysis"),
    (LoweringMode::AnalysisBuffers, "analysis_buffers"),
    (LoweringMode::Tooling, "tooling"),
];

fn golden_path(mode: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/support/lowering").join(format!("{mode}.golden"))
}

fn render(mode: LoweringMode) -> String {
    let mut out = String::new();
    for (name, source) in CORPUS {
        let snapshot = lowering_snapshot(source, mode).unwrap_or_else(|error| panic!("{name}: {error}"));
        writeln!(out, "==== {name}").unwrap();
        writeln!(out, "{source}").unwrap();
        writeln!(out, "----").unwrap();
        out.push_str(&snapshot);
    }
    out
}

fn check(mode: LoweringMode, label: &str) {
    let actual = render(mode);
    let path = golden_path(label);
    if std::env::var_os("L3I_UPDATE_LOWERING").is_some() {
        std::fs::write(&path, &actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}; run with L3I_UPDATE_LOWERING=1 to create it", path.display()));
    // A checkout with core.autocrlf (GitHub's Windows runners) hands the golden back with CRLF
    // line ends; the lowering itself never writes a carriage return, so compare without them.
    let expected = expected.replace("\r\n", "\n");
    if expected != actual {
        let scratch = std::env::temp_dir().join(format!("l3i-lowering-{label}.actual"));
        std::fs::write(&scratch, &actual).unwrap();
        let mismatch =
            expected.lines().zip(actual.lines()).enumerate().find(|(_, (left, right))| left != right).map_or_else(
                || format!("line count {} vs {}", expected.lines().count(), actual.lines().count()),
                |(index, (left, right))| format!("line {}:\n expected: {left}\n actual:   {right}", index + 1),
            );
        panic!(
            "lowering snapshot {label} changed; actual written to {}\nfirst difference at {mismatch}",
            scratch.display()
        );
    }
}

#[test]
fn lowering_snapshots_are_unchanged() {
    for (mode, label) in MODES {
        check(*mode, label);
    }
}

#[test]
fn no_prelude_calls_what_follows_it() {
    const HELD: &[&str] =
        &["error", "typeof", "rawequal", "__l3i_data", "else nil", "buffer", "vector", "table.create", "table.move"];
    for (name, source) in CORPUS {
        for (mode, _) in MODES {
            let text = lowering_snapshot(source, *mode).unwrap();
            for held in HELD {
                assert!(!text.contains(&format!(" = {held} (")), "{name}, {mode:?}: calls {held}\n{text}");
            }
        }
    }
}

#[test]
fn every_corpus_case_has_a_unique_name() {
    let mut names: Vec<&str> = CORPUS.iter().map(|(name, _)| *name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), CORPUS.len());
}
