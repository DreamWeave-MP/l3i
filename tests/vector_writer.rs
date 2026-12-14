//! `vector:writef32x3` (nativevectorbuffer.cpp, interpreter path).

use l3i::Runtime;

#[test]
fn writef32x3_matches_three_writef32_calls_and_keeps_other_methods_intact() {
    let runtime = Runtime::new().unwrap();
    let probe = runtime
        .load_function(
            "return function()\n\
               local a, b = buffer.create(16), buffer.create(16)\n\
               local v = vector.create(1.5, -2.25, 1e10)\n\
               v:writef32x3(a, 4)\n\
               buffer.writef32(b, 4, 1.5) buffer.writef32(b, 8, -2.25) buffer.writef32(b, 12, 1e10)\n\
               assert(buffer.tostring(a) == buffer.tostring(b), 'same bytes')\n\
               assert(buffer.readf32(a, 4) == 1.5 and buffer.readf32(a, 12) == 1e10)\n\
               local ok, err = pcall(function() v:writef32x3(a, 5) end)\n\
               assert(not ok and err:find('buffer access out of bounds'), err)\n\
               ok, err = pcall(function() v:writef32x3(a, -1) end)\n\
               assert(not ok and err:find('buffer access out of bounds'), err)\n\
               ok, err = pcall(function() v:writef32x3('nope', 0) end)\n\
               assert(not ok and err:find('buffer expected'), err)\n\
               ok, err = pcall(function() return v:nosuchmethod() end)\n\
               assert(not ok and err:find('attempt to index vector with'), err)\n\
               return v.x + v.y\n\
             end",
        )
        .unwrap();
    assert_eq!(probe.invoke::<f64, _>(&runtime.stack(), ()).unwrap(), -0.75);
    // It is already there: installing it again changes nothing.
    runtime.install_vector_buffer_writer().unwrap();
    assert_eq!(probe.invoke::<f64, _>(&runtime.stack(), ()).unwrap(), -0.75);
}

/// A host's own methods, added through `__index` after the library opened, are called as Luau does.
#[test]
fn host_methods_still_work_and_may_yield() {
    use l3i::stack::Scope;
    // The seal freezes the vector metatable, so the host adds its methods first: unfrozen from
    // Rust, filled at host initialization. Its `__index` is the methods table, then a function.
    for index in ["methods", "function(v, k) return methods[k] end"] {
        let runtime = Runtime::new().unwrap();
        let unfreeze = runtime
            .bind_function("dreamweave.tests.unfreeze", |call: &l3i::bind::Call| {
                // SAFETY: room for two values is checked; both are pushed inside this call, whose
                // results are none, so they are dropped when it returns.
                unsafe {
                    assert!(l3i::ffi::lua_checkstack(call.state(), 2) != 0);
                    l3i::ffi::lua_pushvector(call.state(), 0.0, 0.0, 0.0);
                    assert!(l3i::ffi::lua_getmetatable(call.state(), -1) != 0);
                    l3i::ffi::lua_setreadonly(call.state(), -1, 0);
                }
            })
            .unwrap();
        unfreeze.invoke::<(), _>(&runtime.stack(), ()).unwrap();
        runtime
            .initialize(&format!(
                r"local before = getmetatable(vector.zero).__index
                methods = {{ writef32x3 = before(vector.zero, 'writef32x3'), len = vector.magnitude, dot = vector.dot, n = 4,
                    two = function(v, a, ...) return a, select('#', ...) end, wait = function(v, a) return coroutine.yield(a), v.x end,
                    blame = function() error('blamed', 2) end, down = function(v, n) return if n == 0 then 0 else 1 + v:down(n - 1) end }}
                getmetatable(vector.zero).__index = {index}"
            ))
            .unwrap();
        runtime
            .exec(
                r"local v, b = vector.create(3, 4, 0), buffer.create(12)
                assert(v:len() == 5)
                local a, count = v:two(7, nil, nil) assert(a == 7 and count == 2)
                local co = coroutine.create(function() return v:wait('out') end)
                local _, out = coroutine.resume(co) assert(out == 'out')
                local ok, back, x = coroutine.resume(co, 'in') assert(ok and back == 'in' and x == 3, back)
                v:writef32x3(b, 0) assert(buffer.readf32(b, 4) == 4)
                assert(v:down(300) == 300)
                for _, call in {function() v:none() end, function() v:dot() end, function() v:blame() end} do
                    local ok, e = pcall(call) assert(not ok and string.find(e, ':%d+:'), e)
                end
                local ok, e
                ok, e = pcall(function() v:n() end) assert(not ok and string.find(e, 'attempt to call a number value'), e)
                assert(not pcall(function() getmetatable(v).__index = nil end), 'sealed')",
            )
            .unwrap();
    }
}

#[test]
fn every_other_name_is_luaus_own() {
    Runtime::new()
        .unwrap()
        .exec(
            r"local v = vector.create(1, -2.5, 3)
            local function at(k) return v[k] end
            assert(at('x') == 1 and at('Y') == -2.5 and at('z') == 3 and at('X') == 1 and at('Z') == 3)
            for _, k in {'w', 'W', '', 'xy', 'a', '\0', 1, true, {}, vector.one} do
                local ok, e = pcall(at, k)
                assert(not ok and (string.find(e, 'attempt to index vector with', 1, true) or string.find(e, 'invalid argument #2', 1, true)), e)
            end
            local index = getmetatable(v).__index
            assert(index(v, 'y') == -2.5 and not pcall(index, 'v', 'y') and not pcall(index))",
        )
        .unwrap();
}

#[test]
fn a_wrong_method_is_reported_on_its_line() {
    for (call, expected) in
        [("dot(v)", "attempt to index vector with 'dot'"), ("x()", "attempt to call a number value")]
    {
        let error = Runtime::new().unwrap().exec(&format!("local v = vector.one\n\nlocal x = v:{call}")).unwrap_err();
        assert!(error.to_string().contains(&format!(":3: {expected}")), "{error}");
    }
}

#[test]
fn opening_the_vector_library_alone_brings_the_writer() {
    use l3i::libraries::Library;
    let runtime = Runtime::builder().standard_libraries(false).build().unwrap();
    assert!(runtime.install_vector_buffer_writer().unwrap_err().to_string().contains("not available"));
    for library in [Library::Base, Library::Buffer, Library::Vector] {
        runtime.open_library(library).unwrap();
    }
    runtime
        .exec("local b = buffer.create(12) vector.create(1, 2, 3):writef32x3(b, 0) assert(buffer.readf32(b, 8) == 3)")
        .unwrap();
}

#[test]
fn a_sandboxed_runtime_has_it_too() {
    let runtime = Runtime::new().unwrap();
    runtime.sandbox_luau().unwrap();
    runtime
        .exec("local b = buffer.create(12) vector.create(1, 2, 3):writef32x3(b, 0) assert(buffer.readf32(b, 4) == 2)")
        .unwrap();
}

#[test]
fn a_write_that_does_not_fit_writes_nothing_where_three_calls_write_part() {
    Runtime::new()
        .unwrap()
        .exec(
            "local a, b = buffer.create(16), buffer.create(16)\n\
             local v = vector.create(1, 2, 3)\n\
             assert(not pcall(function() v:writef32x3(a, 8) end))\n\
             assert(buffer.tostring(a) == string.rep('\\0', 16), 'nothing written')\n\
             assert(not pcall(function()\n\
                 buffer.writef32(b, 8, 1) buffer.writef32(b, 12, 2) buffer.writef32(b, 16, 3)\n\
             end))\n\
             assert(buffer.readf32(b, 8) == 1 and buffer.readf32(b, 12) == 2, 'three calls write two')",
        )
        .unwrap();
}
