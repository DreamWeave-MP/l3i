//! `layout Name = { field: kind, ... }` and the accesses through it.

use crate::dialect::{compiles_in_linear_time, instructions, rejected, run};

#[test]
fn an_empty_pattern_evaluates_its_place_once() {
    run(r"
        layout B = { a: u8 }
        local b, log = buffer.create(4), ''
        local function base() log ..= 'b' return b end
        local function at() log ..= 'a' return 0 end
        local {} = base()[B @ at()]
        assert(log == 'ba')
        local {} = b[B @ 0]
        local { --[[none]] } = b[B @ at()]
        local {} = (base())[B @ 1 + 1] local y = 1
        assert(log == 'baab' and y == 1)
        local none
        local ok = pcall(function() local {} = none.x[B @ at()] end)
        assert(not ok and log == 'baab')
    ");
}

#[test]
fn a_vector_field_has_compound_assignment() {
    run(r"
        layout B = { pad: u8, p: f32x3, q: f32 }
        local b, log = buffer.create(64), ''
        local v = vector.create
        b[B.p @ 0] = v(1, 2, 3)
        b[B.q @ 0] = 9
        b[B.p @ 0] += v(1, 1, 1)
        assert(b[B.p @ 0] == v(2, 3, 4) and b[B.q @ 0] == 9)
        b[B.p @ 0] -= v(1, 1, 1) + vector.one
        b[B.p @ 0] *= 4
        b[B.p @ 0] /= 2
        b[B.p @ 0] //= v(1, 1, 3)
        assert(b[B.p @ 0] == v(0, 2, 1), tostring(b[B.p @ 0]))
        b[B.p @ 0] *= -1
        local function base() log ..= 'b' return b end
        local function at() log ..= 'a' return 17 end
        local function value() log ..= 'v' b[B.p @ 17] = v(100, 0, 0) return vector.one end
        b[B.p @ 17] = v(1, 2, 3)
        base()[B.p @ at()] += value()
        assert(log == 'bav' and b[B.p @ 17] == v(2, 3, 4), tostring(b[B.p @ 17]))
        local cursor = 17
        local function move() cursor = 0 return vector.one end
        b[B.p @ cursor] += move()
        assert(b[B.p @ 17] == v(3, 4, 5) and cursor == 0)
        if b then b[B.p @ 17] += vector.one else end
        local ok, e = pcall(function() b[B.p @ 60] += vector.one end)
        assert(not ok and string.find(e, 'out of bounds'), e)
        ok, e = pcall(function() b[B.p @ 0] += 'x' end)
        assert(not ok and string.find(e, 'arithmetic'), e)
        b[B.p @ 17] += vector.one;(base)()
        assert(b[B.p @ 17] == v(5, 6, 7))
    ");
    // Overlap that is asked for, and what follows it apart from the rest.
    run("layout B = { a: u32, b: u8 @ 0, c: u8 @ 1, d: u8 @ 4, e: u8 } assert(B.size == 6)");
    run("layout B = { a: u8 @ 8, b: u32 @ 0, c: u32, d: u8 @ 16, e: u8 } assert(B.size == 18)");
    let source = |n: usize| {
        let fields: Vec<String> = (0..n).map(|k| format!("a{k}: u8 @ {}, b{k}: u8", (n - k) * 2)).collect();
        format!("layout B = {{ {} }}", fields.join(", "))
    };
    compiles_in_linear_time("fields placed backwards", &source(2_000), &source(16_000));
}

/// A part of a test's source, by its number.
type Line = fn(usize) -> String;

/// What independent reviewers broke.
#[test]
fn what_is_around_a_layout_does_not_change_it() {
    run(r#"
        local b = buffer.create(64)
        local calls = 0
        local function called() calls += 1 return b end
        layout B = { -- one
            x: u8, --[[two]] y: u16 @ --[[three]] 2,
            v: f32x3 @ 4, -- four
        };
        local f = called
        layout C = { x: u8 }
        (f or nil)()
        assert(calls == 1)
        b[B.x @ 0] = 7
        (f or nil)()
        assert(calls == 2 and b[B.x @ 0] == 7)
        b[B.y @ --[[five]] 0] = 9;
        b[B.y @ 0] += 1
        (f or nil)()
        assert(calls == 3 and b[ --[[six]] B.y @ 0 ] == 10)
        b[B.v @ 0] = vector.create(1, 2, 3)
        local last = called
        called()[B.v @ 0]:writef32x3(b, 32)
        assert(calls == 4 and buffer.readf32(b, 40) == 3)
        assert("a"..B.size.."b" == "a16b" and B.size..B.size == "1616")
        -- The place is read before the value runs.
        local cursor = 0
        local function step() cursor = 5 return 3 end
        b[B.x @ cursor] = step()
        assert(buffer.readu8(b, 0) == 3 and buffer.readu8(b, 5) ~= 3)
        local other = b
        local function swap() other = buffer.create(16) return 4 end
        other[B.x @ 0] = swap()
        assert(buffer.readu8(b, 0) == 4 and other[B.x @ 0] == 0)
        cursor, other = 8, b
        b[B.x @ (cursor)] = step()
        assert(buffer.readu8(b, 8) == 3)
        local g, list = called, {{b}}
        local h = g
        list[1:1][1][1][B.x @ 0] += 1
        assert(buffer.readu8(b, 0) == 5 and h == g)
        list[1:1][1][1][C @ 0] = {x = 6}
        list[1:1][1][1][C.x @ called() and 0] = 6
        assert(buffer.readu8(b, 0) == 6)
        b[C @ 0] = {x = 5}
        list[1:1][1][1][C.x @ called() and 1] = 6
        b[B.v @ 8] = vector.create(1, 2, 3)
        list[1:1][1][1][C.x @ 0] += 1;
        called()[B.v @ called() and 8]:writef32x3(b, 32)
        list[1:1][1][1][C @ 0] = {x = buffer.readu8(b, 0)};
        list[1:1][1][1][C @ 2] = {x = 6}
        assert(buffer.readu8(b, 0) == 6 and buffer.readu8(b, 1) == 6 and buffer.readu8(b, 2) == 6 and buffer.readf32(b, 40) == 3)
        local place = 40
        local write = coroutine.wrap(function() b[C @ place] = {x = coroutine.yield()} end)
        write()
        place = 41
        write(3)
        assert(buffer.readu8(b, 40) == 3 and buffer.readu8(b, 41) == 0)
        place = 40
        local seen
        local choose = coroutine.wrap(function()
            match place when 40 if coroutine.yield() then seen = 1 when 41 then seen = 2 else seen = 3 end
        end)
        choose()
        place = 41
        choose(false)
        assert(seen == 3)
        local i = 1
        b[B.v @ i - 1] = vector.create(4, 5, 6)
        local {x, y, z} = b[B.v @ i * 0]
        assert(x == 4 and y == 5 and z == 6)
        local {x} = called()[B.v @ 0]
        assert(x == 4)
        local sum = vector.zero
        local function changed() sum = vector.one return b end
        local function add() sum += changed()[B.v @ i * 0] end
        add()
        -- As the same code without a layout: Luau may read the sum before or after it.
        local total = vector.zero
        local function also() total = vector.one return vector.create(4, 5, 6) end
        local function plain() total += also() end
        plain()
        assert(sum == total, tostring(sum))
        sum = vector.create(4, 5, 6)
        local size = 0
        match B.size when 16 then size = 1 end
        assert(size == 1)
        local none none ??= (1)layout F = { x: u8 }layout G = { y: u16 }assert(none == 1 and F.size + G.size == 3)
        layout E = { x: u8, v: f32x3 }i = 0
        b[E.x @ 0] = (9)i += 1
        b[E.x @ 0] += (1)i += 1
        b[E @ 0] = {x = b[E.x @ 0], v = sum}i += 1
        sum = b[E.v @ i - 3]i += 1
        assert(i == 4 and buffer.readu8(b, 0) == 10 and sum == vector.create(4, 5, 6))
    "#);
    for (source, message) in [
        ("layout B = { x: u8 } local b = buffer.create(4) return b?[B.x @ 0]", "does not read a layout"),
        ("layout B = { x: u8 } return B?.size", "never nil"),
        ("layout B = { x: u8 } local o = {} local {x} = o?.b[B @ 0]", "one operator, after a local, and one field"),
    ] {
        let error = rejected(source);
        assert!(error.contains(message), "{source}: {error}");
    }
}

/// A vector read at a computed place holds it as handwritten code would.
#[test]
fn a_statement_holds_a_vector_reads_place_itself() {
    for (body, hand) in [
        (
            "layout L = { p: f32x3 } local b, n = B, 0 for i = 1, 40 do local v = b[L.p @ i * 12] n += v.x end return n",
            "local b, n = B, 0 for i = 1, 40 do local o = i * 12 local v = vector.create(buffer.readf32(b, o), buffer.readf32(b, o + 4), buffer.readf32(b, o + 8)) n += v.x end return n",
        ),
        (
            "layout L = { p: f32x3 } local b, s = B, vector.zero for i = 1, 3 do s += b[L.p @ i * L.size] end return s.x",
            "local b, s = B, vector.zero for i = 1, 3 do local o = i * 12 s += vector.create(buffer.readf32(b, o), buffer.readf32(b, o + 4), buffer.readf32(b, o + 8)) end return s.x",
        ),
    ] {
        // The declaration is at the top of a module, so the body is one.
        let count = |source: &str| {
            let options = l3i::source::CompileOptions::default();
            let listing = l3i::source::disassemble(source, &options).unwrap();
            assert!(!listing.contains("NEWCLOSURE") && !listing.contains("DUPCLOSURE"), "{source}: {listing}");
            listing.lines().filter(|line| line.starts_with(|c: char| c.is_ascii_uppercase())).count()
        };
        assert!(count(body) <= count(hand) + 3, "{body}: {} {}", count(body), count(hand));
    }

    let many = "local v = b[L.p @ 0 * n] n += v.x\n".repeat(80);
    run(&format!(
        r"
        layout L = {{ p: f32x3 @ 4 }}
        local b = buffer.create(64)
        b[L.p @ 0] = vector.create(1, 2, 3)
        local function at(o) return b[L.p @ o + 0] end
        local x: vector, w = b[L.p @ 1 - 1], 1
        local s = vector.zero
        s += b[L.p @ 1 - 1]
        s = b[L.p @ (function() return 0 end)()]
        local u
        u ??= b[L.p @ 1 - 1]
        assert(at(0) == vector.create(1, 2, 3) and x == s and s == at(0) and u == s and w == 1)
        do local b = b[L.p @ 1 - 1] assert(b == s) end
        local n = 0
        {many}
        assert(n == 80)"
    ));
    run("layout L = { p: f32x3 } local b = buffer.create(12) export local v = b[L.p @ 1 - 1] assert(v.x == 0)");
}

#[test]
fn many_of_them_compile_in_linear_time() {
    let numbered = |count: usize, line: Line| (0..count).map(line).collect::<String>();
    let names: [(&str, Line); 5] = [
        ("layouts", |k| format!("layout B{k} = {{ x: u8 }} print(B{k}.size)\n")),
        ("fields", |k| format!("f{k}: u8,\n")),
        ("accesses", |_| "print(b[B.x @ 0])\n".to_owned()),
        ("safe accesses", |_| "print(b?.b[B.x @ 0])\n".to_owned()),
        ("reads", |_| "do local {x} = b[B @ 0] b[B.x @ 0] = x end\n".to_owned()),
    ];
    for (name, line) in names {
        let source = |count| {
            let lines = numbered(count, line);
            if name == "fields" {
                format!("layout B = {{ {lines} }}")
            } else {
                format!("layout B = {{ x: u8 }} local b, o = ... {lines}")
            }
        };
        compiles_in_linear_time(name, &source(500), &source(4_000));
    }
}

#[test]
fn fields_are_read_and_written_where_the_layout_puts_them() {
    run(r#"
        layout All = { a: u8, b: i8, c: u16, d: i16, e: u32, f: i32, g: f32, h: f64 }
        assert(All.size == 26)
        local b = buffer.create(64)
        b[All @ 3] = { a = 255, b = -1, c = 65535, d = -2, e = 4294967295, f = -3, g = 1.5, h = 2.25 }
        assert(buffer.readu8(b, 3) == 255 and buffer.readi8(b, 4) == -1 and buffer.readu16(b, 5) == 65535)
        assert(buffer.readi16(b, 7) == -2 and buffer.readu32(b, 9) == 4294967295 and buffer.readi32(b, 13) == -3)
        assert(buffer.readf32(b, 17) == 1.5 and buffer.readf64(b, 21) == 2.25)
        local {a, b: second, h} = b[All @ 3]
        assert(a == 255 and second == -1 and h == 2.25)
        local o = 3
        assert(b[All.e @ o] == 4294967295 and b[All.g @ 1 + 2] == 1.5 and b[All.c@o] == 65535)
        b[All.g @ o] = 4
        b[All.g @ o] += 1
        b[All.g @ o + 0] *= 2
        assert(b[All.g @ o] == 10)
        -- Explicit offsets, gaps and overlaps.
        layout Placed = { tag: u32 @ 8, after: u8, low: u16 @ 8, start: u8 @ 0 }
        assert(Placed.size == 13)
        buffer.writeu32(b, 8, 0x01020304)
        assert(b[Placed.low @ 0] == 0x0304 and b[Placed.after @ 0] == buffer.readu8(b, 12))
        layout Empty = {}
        assert(Empty.size == 0)
        local ok, e = pcall(function() return b[All.h @ 60] end)
        assert(not ok and string.find(e, "out of bounds"), e)
        ok = pcall(function() b[All @ 60] = { a = 1, h = 1 } end)
        assert(not ok)
    "#);
}

#[test]
fn vectors_are_three_floats() {
    run(r"
        layout P = { id: u8, at: f32x3, w: f32 }
        assert(P.size == 17)
        local b = buffer.create(40)
        b[P @ 2] = { at = vector.create(1, 2, 3), w = 4 }
        assert(buffer.readf32(b, 3) == 1 and buffer.readf32(b, 11) == 3 and buffer.readf32(b, 15) == 4)
        local {at, w} = b[P @ 2]
        assert(at == vector.create(1, 2, 3) and w == 4)
        b[P.at @ 2] = at * 2
        local o = 2
        assert(b[P.at @ o] == vector.create(2, 4, 6) and b[P.at @ o].y == 4 and b[P.at @ 1 + 1].z == 6)
        local function pick(...) return (...)[P.at @ select(2, ...)] end
        assert(pick(b, 2).x == 2)
    ");
}

#[test]
fn everything_is_evaluated_once_and_in_order() {
    run(r#"
        layout B = { x: f32, y: f32 }
        local b, log = buffer.create(32), {}
        local function note(n, v) table.insert(log, n) return v end
        note("b", b)[B @ note("o", 8)] = { y = note("y", 2), x = note("x", 1) }
        assert(table.concat(log) == "boyx" and buffer.readf32(b, 8) == 1 and buffer.readf32(b, 12) == 2)
        log = {}
        local {x, y} = note("b", b)[B @ note("o", 8)]
        assert(table.concat(log) == "bo" and x == 1 and y == 2)
        log = {}
        note("b", b)[B.y @ note("o", 8)] += note("v", 3)
        assert(table.concat(log) == "bov" and buffer.readf32(b, 12) == 5)
        log = {}
        note("b", b)[B.y @ note("o", 8)] = note("v", 3)
        assert(table.concat(log) == "bov" and note("b", b)[B.y @ note("o", 8)] == 3)
        -- No write happens until every value is known.
        local ok = pcall(function() b[B @ 0] = { x = 9, y = error("no") } end)
        assert(not ok and buffer.readf32(b, 0) == 0)
        -- A value that moves the cursor does not move the write.
        local cursor = 0
        local function step() cursor += 8 return 7 end
        b[B @ cursor] = { x = step(), y = 1 }
        assert(cursor == 8 and buffer.readf32(b, 0) == 7 and buffer.readf32(b, 4) == 1)
        -- Names that shadow the buffer or the offset.
        layout S = { b: f32, o: f32 }
        local o = 0
        do local {b, o} = b[S @ o] assert(b == 7 and o == 1) end
        do local {o, b} = b[S @ o] assert(b == 7 and o == 1) end
        -- A call's extra results are not arguments.
        local function two() return 5, 6 end
        b[B.x @ two()] = two()
        assert(buffer.readf32(b, 5) == 5)
        b[B.x @ 0] = 5
        local total = 0
        for i = 0, 1 do local {x} = b[B @ i * B.size] total += x end
        assert(total > 0)
    "#);
}

#[test]
fn it_works_beside_the_rest_of_the_dialect() {
    run(r#"
        layout B = { x: f32, y: f32 }
        local b = buffer.create(64)
        b[B @ 0] = { x = sum[for i in range(1, 3) => i], y = first[for i in range(4, 5) => i] }
        local xs = [for i in range(0, 1) => b[B.x @ i * 4]]
        assert(xs[1] == 6 and xs[2] == 4)
        local none = nil
        assert((none?.q ?? b[B.y @ 0]) == 4 and none?[1] == nil)
        local h = { b = b }
        assert(h?.b[B.x @ 0] == 6 and none?.b[B.x @ 0] == nil)
        match b[B.y @ 0] when 4 then b[B.y @ 0] = 5 end
        assert(b[B.y @ 0] == 5)
        match 8 when B.size then b[B.y @ 0] = 6 end
        assert(b[B.y @ 0] == 6 and b[B.x @ h?.o ?? 0] == 6)
        local v = b[B.x @ 0] else error("no") end
        assert(v == 6)
        local s = b[0:8]
        assert(s[B.y @ 0] == 0 or true)
        local layout = { B = 1 }
        layout.B = 2
        layout = layout
    "#);
}

#[test]
fn the_word_stays_a_name() {
    run(r"
        local layout, Body = 1, 2
        layout = Body
        local y = layout
        Body = { x = 1 }
        local t = { layout = layout, f = function(layout) return layout end }
        assert(t.layout == 2 and t.f(3) == 3 and y == 2)
        local function layout2() return layout end
        assert(layout2() == 2)
        for layout = 1, 1 do assert(layout == 1) end
    ");
}

#[test]
fn what_is_not_one_is_rejected() {
    for (source, expected) in [
        ("layout B = { x: f16 }", "unknown layout kind 'f16'"),
        ("layout B = { x: f32, x: u8 }", "already has a field 'x'"),
        ("layout B = { x: f32 } layout B = { y: f32 }", "layout 'B' is already declared"),
        ("do layout B = { x: f32 } end", "a layout is declared at the top level"),
        ("layout B = { x: f32 @ y }", "a field's offset is a whole number"),
        ("layout B = { x: f32 @ 1.5 }", "a field's offset is a whole number"),
        ("layout B = { x: f32 y: f32 }", "expected ',' or '}'"),
        ("layout B = { x: f32", "expected ',' or '}'"),
        ("layout B = { x: f32 } return B", "layout 'B' is not a value"),
        ("layout B = { x: f32 } return B.x", "layout 'B' has no 'x': only 'size' is a value"),
        ("layout B = { x: f32 } B = 1", "layout 'B' is not a value"),
        ("layout B = { x: f32 } B.size = 1", "is not a table to assign to"),
        ("layout B = { x: f32 } local B = 1", "'B' is the name of a layout"),
        ("layout B = { x: f32 } return function(B) end", "'B' is the name of a layout"),
        ("layout B = { x: f32 } for B = 1, 2 do end", "'B' is the name of a layout"),
        ("layout B = { x: f32 } for _, B in t do end", "'B' is the name of a layout"),
        ("layout B = { x: f32 } local function B() end", "'B' is the name of a layout"),
        ("layout B = { x: f32 } function B() end", "layout 'B' is not a value"),
        ("layout B = { x: f32 } return b[B.y @ 0]", "layout 'B' has no field 'y'"),
        ("layout B = { x: f32 } local {y} = b[B @ 0]", "layout 'B' has no field 'y'"),
        ("layout B = { x: f32 } b[B @ 0] = { y = 1 }", "layout 'B' has no field 'y'"),
        ("layout B = { x: f32 } b[B @ 0] = { x = 1, x = 2 }", "field 'x' is written twice"),
        ("layout B = { x: f32 } b[B @ 0] = { 1 }", "a whole layout is written from a table constructor"),
        ("layout B = { x: f32 } b[B @ 0] = t", "a whole layout is written from a table constructor"),
        ("layout B = { x: f32 } return b[B @ 0]", "a whole layout is read by"),
        ("layout B = { x: f32 } local v = b[B @ 0]", "a whole layout is read by"),
        ("layout B = { x: f32 } b[B @ 0] += 1", "a whole layout is read by"),
        ("layout B = { x: f32 } b[B.x @ 0], c = 1, 2", "a layout is written by an assignment of one value"),
        ("layout B = { x: f32 } b[B.x @ 0] ??= 1", "does not assign to a layout"),
        ("layout B = { a: u32, b: u32, c: u8 @ 0, d: u32 }", "field 'd' overlaps one before it"),
        ("layout B = { a: u8 @ 1, b: u32 @ 0, c: u8 @ 0, d: u8 }", "field 'd' overlaps one before it"),
        ("layout B = { a: u8 @ 2, b: u16 @ 0, c: u8 }", "field 'c' overlaps one before it"),
        ("layout B = { x: f32 } local {x: {y}} = b[B @ 0]", "nothing to destructure"),
        ("layout B = { x: f32 } local {x}: T = b[B @ 0]", "takes no annotation"),
        ("layout B = { x: f32 } return b[C.x @ 0]", "unknown layout 'C'"),
        ("layout B = { x: f32 } return b[B.x @ ]", "xpected"),
        ("layout B = { x: f32 } return b[B.x @ 0", "xpected"),
        ("layout B = { x: f32 } return f()?.b[B.x @ 0]", "goes on through a layout"),
    ] {
        let error = rejected(source);
        assert!(error.contains(expected), "{source}: {error}");
        assert!(!error.contains("__l3i"), "{source}: {error}");
    }
}

#[test]
fn the_libraries_are_luaus_whatever_the_source_calls_them() {
    run(r"
        layout B = { x: f32, v: f32x3 }
        local real = buffer.create(32)
        local buffer, vector = { create = error }, nil
        real[B.x @ 4] = 2
        local {x, v} = real[B @ 4]
        assert(x == 2 and v.x == 0 and buffer.create == error and vector == nil)
    ");
}

#[test]
fn it_compiles_to_the_handwritten_calls() {
    let setup = "b = buffer.create(256)";
    let layout = "layout B = { a: f32, b: f32, c: f32, d: f32, e: f32, f: f32 }\n";
    for (new, old) in [
        (
            "local m, o = b, 8 local {a, b, c, d, e, f} = m[B @ o] return a + b + c + d + e + f",
            "local m, o = b, 8 local a = buffer.readf32(m, o) local b = buffer.readf32(m, o + 4) local c = buffer.readf32(m, o + 8) local d = buffer.readf32(m, o + 12) local e = buffer.readf32(m, o + 16) local f = buffer.readf32(m, o + 20) return a + b + c + d + e + f",
        ),
        (
            "local m, s = b, 2 local {a, b} = m[B @ s * B.size] return a + b",
            "local m, s = b, 2 local o = s * 24 local a = buffer.readf32(m, o) local b = buffer.readf32(m, o + 4) return a + b",
        ),
        // A closure assigns the buffer's local, but a numeric offset runs no code: still direct.
        (
            "local m = b local function swap() m = b end swap() local s = 0 for i = 0, 3 do s += m[B.c @ i * 24 + -i % 2] end return s",
            "local m = b local function swap() m = b end swap() local s = 0 for i = 0, 3 do s += buffer.readf32(m, i * 24 + -i % 2 + 8) end return s",
        ),
        (
            "local m = b local function swap() m = b end swap() for i = 0, 3 do m[B.c @ i * 24] = i end",
            "local m = b local function swap() m = b end swap() for i = 0, 3 do buffer.writef32(m, i * 24 + 8, i) end",
        ),
        ("local m, o = b, 8 return m[B.c @ o]", "local m, o = b, 8 return buffer.readf32(m, o + 8)"),
        ("local m, o = b, 8 m[B.c @ o] = o", "local m, o = b, 8 buffer.writef32(m, o + 8, o)"),
        (
            "local m, o = b, 8 m[B.c @ o] += 2",
            "local m, o = b, 8 buffer.writef32(m, o + 8, buffer.readf32(m, o + 8) + 2)",
        ),
        (
            "local m, o, dt = b, 8, 2 for i = 1, 9 do local {a, b, c, d} = m[B @ o] m[B @ o] = { a = a + c * dt, b = b + d * dt } end",
            "local m, o, dt = b, 8, 2 for i = 1, 9 do local a = buffer.readf32(m, o) local b = buffer.readf32(m, o + 4) local c = buffer.readf32(m, o + 8) local d = buffer.readf32(m, o + 12) local x = a + c * dt local y = b + d * dt buffer.writef32(m, o, x) buffer.writef32(m, o + 4, y) end",
        ),
    ] {
        // A layout is declared at the top level, so the function under test is the module's.
        let count = |layout: &str, body: &str| {
            instructions(&format!("{setup}\n{layout}probe = function() {body} end"), "return probe()")
        };
        let (a, b) = (count(layout, new), count("", old));
        assert_eq!(a, b, "{new}");
        let options = l3i::source::CompileOptions::default();
        let code = |text: String| {
            let text = l3i::source::disassemble(&text, &options).unwrap();
            text.lines()
                .filter_map(|l| l.split_whitespace().find(|w| !w.ends_with(':')).map(str::to_owned))
                .filter(|w| w.len() > 1 && w.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()))
                .collect::<Vec<_>>()
        };
        assert!(code(old.to_owned()).iter().any(|word| word.starts_with("FASTCALL")), "{old}");
        // Instruction for instruction, where the handwritten code is spelled with the same locals.
        assert_eq!(
            code(format!("{layout}local function f() {new} end f()")),
            code(format!("local function f() {old} end f()")),
            "{new}"
        );
    }
}

#[cfg(feature = "syntax")]
#[test]
fn the_syntax_tree_has_layouts() {
    use l3i::extension::{RuntimePlan, RuntimePolicy};
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/luau", "luau"))
        .extension(l3i::syntax::SyntaxExtension)
        .finalize()
        .unwrap();
    let runtime = l3i::Runtime::from_plan(&plan).unwrap();
    runtime
        .exec(
            r"
        local source = 'layout B = {\n  x: f32,\n  v: f32x3 @ 8,\n}\nlocal {x} = b[B @ o]\nb[B.v @ o] = v\nb[B @ 0] = { x = 1 }\nlocal s = b[1]'
        local tree = luau.parse(source)
        assert(#tree.errors == 0 and #tree.root.body == 5, #tree.root.body)
        local l = tree.root.body[1]
        assert(l.kind == 'StatLayout' and l.name == 'B' and l.size == 20 and #l.fields == 2 and l.line == 1 and l.endLine == 4)
        local v = l.fields[2]
        assert(v.kind == 'LayoutField' and v.key == 'v' and v.elementKind == 'f32x3' and v.offset == 8 and v.line == 3)
        local read = tree.root.body[2]
        assert(read.kind == 'StatLocalPattern' and read.value.kind == 'ExprLayout' and read.value.layout == 'B' and read.value.field == nil)
        assert(read.value.source.name == 'b' and read.value.offset.name == 'o')
        assert(tree.root.body[3].vars[1].field == 'v' and tree.root.body[4].vars[1].kind == 'ExprLayout')
        assert(tree.root.body[5].values[1].kind == 'ExprIndexExpr')
        assert(#luau.parse(source, { dialect = 'luau' }).errors > 0)
        for n = 1, #source do
            local half = luau.parse(string.sub(source, 1, n))
            if n > 12 and n < 40 then assert(#half.errors > 0, n) end
        end
    ",
        )
        .unwrap();
}

#[cfg(feature = "analysis")]
#[test]
fn the_checker_types_fields_as_numbers_and_vectors() {
    use crate::dialect::{SOLVERS, diagnostics};
    const SETUP: &str = "--!strict\nlayout B = { x: f32, v: f32x3 }\nlocal b = buffer.create(64)\n";
    for solver in SOLVERS {
        for good in [
            "local {x, v} = b[B @ 0] local n: number = x local w: vector = v print(n, w)",
            "local n: number = b[B.x @ 4] local w: vector = b[B.v @ 4] print(n, w, B.size + 1)",
            "b[B @ 0] = { x = 1, v = vector.create(1, 2, 3) } b[B.x @ 0] += 1 b[B.v @ 0] = vector.zero",
        ] {
            let found = diagnostics(&format!("{SETUP}{good}"), solver);
            assert!(found.is_empty(), "{solver:?} {good}: {found:?}");
        }
        for bad in [
            "local s: string = b[B.x @ 0] print(s)",
            "b[B.x @ 0] = 's'",
            "b[B @ 0] = { x = 's' }",
            "b[B.v @ 0] = 5",
            "local {x} = b[B @ 's'] print(x)",
            "local {q} = b[B @ 0] print(q)",
        ] {
            let found = diagnostics(&format!("{SETUP}{bad}"), solver);
            assert!(found.iter().any(|d| d.starts_with("4: ")), "{solver:?} {bad}: {found:?}");
            assert!(found.iter().all(|d| !d.contains("__l3i")), "{found:?}");
        }
    }
}

#[test]
fn what_is_around_an_access_does_not_change_it() {
    run(r"
        layout B = { p: f32x3, x: u8 }
        local b = buffer.create(64)
        buffer.writef32(b, 13, 5) buffer.writeu8(b, 25, 7)
        local n = 2
        local ps = [for i in range(0, n - 1) => b[B.p @ i * 13]]
        assert(#ps == 2 and ps[2].x == 5)
        assert(first[for i in range(1, 2) => b[B.p @ i * 13]].x == 5)
        assert(#[for i in range(1, 2) => b[B.p @ i * 13]] == 2)
        local ks = keyed[for i in range(1, 2) => i, b[B.p @ i * 13]]
        assert(ks[1].x == 5)
        local function f() return(b)[B.x @ 13] end
        assert(f() == 7 and not(b)[B.x @ 13] == false)
        local function g() return(b)[B.p @ 13] end
        assert(g().x == 5)
        if n == 2 then(b)[B.x @ 0] = 3 else(b)[B.x @ 0] = 4 end
        do(b)[B.x @ 0] += 1 end
        assert(b[B.x @ 0] == 4)
        local t: any = {f = function() n += 1 end}
        if true then(t).y ??= 1 end
        if true then(t)?.f() end
        assert(t.y == 1 and n == 3)
    ");
}

#[test]
fn the_buffer_is_read_before_the_offset_runs() {
    for level in 0..=2 {
        let runtime = l3i::Runtime::new().unwrap();
        let stack = runtime.stack();
        let options = l3i::source::CompileOptions { optimization_level: level, ..Default::default() };
        let chunk = l3i::source::LoadScope::load_source(
            &stack,
            "=order",
            r"
            layout A = { x: u8 }
            local b1, b2 = buffer.create(8), buffer.create(8)
            buffer.writeu8(b1, 0, 1) buffer.writeu8(b2, 0, 2)
            local b = b1
            local function f() b = b2 return 0 end
            local function read() return b[A.x @ f()] end
            assert(read() == 1)
            b = b1
            b[A.x @ f()] = 7
            assert(buffer.readu8(b1, 0) == 7 and buffer.readu8(b2, 0) == 2)
            b = b1
            b[A.x @ f()] += 1
            assert(buffer.readu8(b1, 0) == 8)
        ",
            &options,
        )
        .unwrap();
        chunk.invoke::<(), _>(&stack, ()).unwrap();
    }
}

/// An operator runs code too: a metamethod in the offset that assigns the buffer's local must not
/// change which buffer is read or written. Every operator that can reach one is here, each in a
/// read, a write, a compound assignment and a destructuring read.
#[test]
fn the_buffer_is_read_before_an_offset_metamethod_runs() {
    let offsets = [
        "t + 0",
        "0 + t",
        "t - 0",
        "t * 1",
        "t / 1",
        "t // 1",
        "t % 8",
        "t ^ 1",
        "-t",
        "#t",
        "(if t < u then 0 else 0)",
        "(if t <= u then 0 else 0)",
        "(if t == u then 0 else 0)",
        "(if t .. 'x' then 0 else 0)",
        "(if `{t}` then 0 else 0)",
    ];
    for offset in offsets {
        let source = format!(
            r"
            layout A = {{ x: u8 }}
            local b1, b2 = buffer.create(8), buffer.create(8)
            buffer.writeu8(b1, 0, 1) buffer.writeu8(b2, 0, 2)
            local b = b1
            local function switch() b = b2 return 0 end
            local meta = {{}}
            for _, name in {{ '__add', '__sub', '__mul', '__div', '__idiv', '__mod', '__pow', '__unm',
                '__len', '__lt', '__le', '__eq', '__concat' }} do
                meta[name] = function() switch() return if name == '__lt' or name == '__le' or name == '__eq' then false else 0 end
            end
            meta.__tostring = function() switch() return '' end
            local t, u = setmetatable({{}}, meta), setmetatable({{}}, meta)
            local function read() return b[A.x @ {offset}] end
            assert(read() == 1, 'read')
            b = b1
            b[A.x @ {offset}] = 7
            assert(buffer.readu8(b1, 0) == 7 and buffer.readu8(b2, 0) == 2, 'write')
            b = b1
            b[A.x @ {offset}] += 1
            assert(buffer.readu8(b1, 0) == 8 and buffer.readu8(b2, 0) == 2, 'compound')
            b = b1
            local {{x}} = b[A @ {offset}]
            assert(x == 8, 'destructure')
        "
        );
        for level in 0..=2 {
            let runtime = l3i::Runtime::new().unwrap();
            let stack = runtime.stack();
            let options = l3i::source::CompileOptions { optimization_level: level, ..Default::default() };
            let chunk = l3i::source::LoadScope::load_source(&stack, "=order", &source, &options)
                .unwrap_or_else(|e| panic!("{offset} at O{level}: {e}"));
            chunk.invoke::<(), _>(&stack, ()).unwrap_or_else(|e| panic!("{offset} at O{level}: {e}"));
        }
    }
}

#[test]
fn a_joined_local_is_read_before_the_offset_runs() {
    run(r"
        layout A = { x: u8 }
        local b = buffer.create(8)
        buffer.writeu8(b, 0, 7)
        local s = 'a'
        local function f() s = 'b' b = b return 0 end
        s ..= b[A.x @ f()]
        assert(s == 'a7')
    ");
}
