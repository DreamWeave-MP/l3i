//! `@dream/tcp` over real loopback sockets on ephemeral ports: the capability gates, IPv4 and
//! IPv6 addresses, connects settled by the socket error, echo with binary payloads across
//! several clients, end of stream against would-block, partial writes under backpressure,
//! half-close, level-triggered readiness and token reuse, bounded and fair waits, the watchdog,
//! and sockets released by close and by collection.

use std::io::{Read, Write};
use std::time::{Duration, Instant};

use l3i::Runtime;
use l3i::extension::{RuntimePlan, RuntimePolicy};
use l3i::runtime::{CallContext, CallKind, Limits, MemoryCategory};
use l3i::tcp::{CONNECT_CAPABILITY, LISTEN_CAPABILITY, Listener, PUBLIC_CAPABILITY, Stream, TcpExtension};

/// Script helpers: each waits on its own poller, so the handle must not be watched elsewhere.
const HELPERS: &str = r"
-- A table of the host's: globals are sealed, so scripts keep state across chunks in it.
S = {}
function settle(stream)
    local poller = tcp.poller()
    assert(poller:watch(stream, 1, 'write'))
    for _ = 1, 200 do
        local ok, message, kind = stream:finishConnect()
        if ok ~= false then poller:close() return ok, message, kind end
        poller:wait(25)
    end
    error('the connect never settled')
end

function acceptOne(listener)
    local poller = tcp.poller()
    assert(poller:watch(listener, 1, 'read'))
    for _ = 1, 200 do
        local stream, peer, kind = listener:accept()
        if stream then poller:close() return stream, peer end
        assert(kind == 'wouldBlock', peer)
        poller:wait(25)
    end
    error('nothing to accept')
end

function pair(address)
    local listener = assert(tcp.listen(address or '127.0.0.1:0'))
    local client = assert(tcp.connect(listener.localAddress))
    local server, peer = acceptOne(listener)
    assert(settle(client) == true)
    return client, server, listener, peer
end

function readExactly(stream, n)
    local out = buffer.create(n)
    local got = 0
    local poller = tcp.poller()
    assert(poller:watch(stream, 1, 'read'))
    for _ = 1, 400 do
        if got == n then break end
        local count, message, kind = stream:readInto(out, got, n - got)
        if count == 0 then error(`end of stream after {got} of {n} bytes`) end
        if count then got += count else assert(kind == 'wouldBlock', message) poller:wait(25) end
    end
    poller:close()
    assert(got == n, `read {got} of {n} bytes`)
    return buffer.tostring(out)
end

function readToEnd(stream)
    local parts = {}
    local scratch = buffer.create(4096)
    local poller = tcp.poller()
    assert(poller:watch(stream, 1, 'read'))
    for _ = 1, 400 do
        local count, message, kind = stream:readInto(scratch)
        if count == 0 then poller:close() return table.concat(parts) end
        if count then table.insert(parts, buffer.readstring(scratch, 0, count))
        else assert(kind == 'wouldBlock', message) poller:wait(25) end
    end
    error('no end of stream')
end

function writeAll(stream, data)
    local total = if type(data) == 'string' then #data else buffer.len(data)
    local at = 0
    local poller = tcp.poller()
    assert(poller:watch(stream, 1, 'write'))
    for _ = 1, 400 do
        if at == total then break end
        local count, message, kind = stream:write(data, at)
        if count then at += count else assert(kind == 'wouldBlock', message) poller:wait(25) end
    end
    poller:close()
    assert(at == total, `wrote {at} of {total} bytes`)
end
";

fn runtime(grants: &[&str]) -> Runtime {
    runtime_with(grants, None)
}

fn runtime_with(grants: &[&str], limits: Option<Limits>) -> Runtime {
    let mut policy = RuntimePolicy::new().compat_global("@dream/tcp", "tcp");
    for grant in grants {
        policy = policy.capability(grant);
    }
    if let Some(limits) = limits {
        policy = policy.limits(limits);
    }
    let plan = RuntimePlan::builder().policy(policy).extension(TcpExtension::default()).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    runtime.initialize(HELPERS).unwrap();
    runtime
}

fn both() -> Runtime {
    runtime(&[LISTEN_CAPABILITY, CONNECT_CAPABILITY])
}

fn error_of(runtime: &Runtime, source: &str) -> String {
    runtime.exec(source).unwrap_err().to_string()
}

#[test]
fn the_extension_registers_its_module_and_typed_definitions() {
    let plan = RuntimePlan::builder().extension(TcpExtension::default()).finalize().unwrap();
    assert!(plan.modules().iter().any(|module| module.path == "@dream/tcp"));
    let definitions = plan.type_definitions();
    for declared in [
        "declare extern type dream_tcp_Stream with",
        "declare extern type dream_tcp_Listener with",
        "declare extern type dream_tcp_Poller with",
        "type dream_tcp_ErrorKind =",
    ] {
        assert!(definitions.contains(declared), "{declared} missing:\n{definitions}");
    }
    let runtime = runtime(&[]);
    runtime
        .exec("assert(tcp.MAX_WAIT_MS == 60000) assert(tostring(tcp.poller()) == 'dream.tcp.Poller(0 watched)')")
        .unwrap();
}

#[test]
fn nothing_is_granted_unless_the_policy_says_so() {
    let none = runtime(&[]);
    let error = error_of(&none, "tcp.listen('127.0.0.1:0')");
    assert!(error.contains("needs the 'network.tcp.listen' capability"), "{error}");
    let error = error_of(&none, "tcp.connect('127.0.0.1:9')");
    assert!(error.contains("needs the 'network.tcp.connect' capability"), "{error}");
    none.exec("local poller = tcp.poller() assert(poller:wait(0) == 0) poller:close()").unwrap();

    // The UDP transport's capability grants nothing here.
    let udp = runtime(&[l3i::udp::TRANSPORT_CAPABILITY]);
    assert!(error_of(&udp, "tcp.listen('127.0.0.1:0')").contains("network.tcp.listen"));
    assert!(error_of(&udp, "tcp.connect('127.0.0.1:9')").contains("network.tcp.connect"));

    // Listening does not grant connecting, and loopback is all it grants.
    let listen = runtime(&[LISTEN_CAPABILITY]);
    listen.exec("local l = assert(tcp.listen('127.0.0.1:0')) l:close() local l6 = tcp.listen('[::1]:0') if l6 then l6:close() end").unwrap();
    assert!(error_of(&listen, "tcp.connect('127.0.0.1:9')").contains("network.tcp.connect"));
    for wildcard in ["0.0.0.0:0", "[::]:0", "192.0.2.1:0"] {
        let error = error_of(&listen, &format!("tcp.listen('{wildcard}')"));
        assert!(error.contains("not a loopback address") && error.contains("network.tcp.public"), "{error}");
    }
    // Public widens listening; it is not listening by itself.
    let public = runtime(&[PUBLIC_CAPABILITY]);
    assert!(error_of(&public, "tcp.listen('0.0.0.0:0')").contains("network.tcp.listen"));
    let wide = runtime(&[LISTEN_CAPABILITY, PUBLIC_CAPABILITY]);
    wide.exec("local l = assert(tcp.listen('0.0.0.0:0')) assert(l.localAddress:match('^0%.0%.0%.0:%d+$')) l:close()")
        .unwrap();

    // Connecting does not grant listening; a stream accepted from a listener the host made
    // needs no capability at all.
    let connect = runtime(&[CONNECT_CAPABILITY]);
    assert!(error_of(&connect, "tcp.listen('127.0.0.1:0')").contains("network.tcp.listen"));
    let host = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = host.local_addr().unwrap();
    let client = std::thread::spawn(move || {
        let mut stream = std::net::TcpStream::connect(address).unwrap();
        stream.write_all(b"from the host side").unwrap();
    });
    let none = runtime(&[]);
    {
        let stack = none.stack();
        stack
            .with_frame(|frame| {
                Listener::push(frame, Listener::from_std(host, 4).unwrap())?;
                frame.set_global("hostListener")
            })
            .unwrap();
    }
    client.join().unwrap();
    none.exec("local s = acceptOne(hostListener) assert(readExactly(s, 18) == 'from the host side') s:close()")
        .unwrap();
}

#[test]
fn ipv4_and_ipv6_loopback_report_their_addresses() {
    let runtime = both();
    runtime
        .exec(
            r"
            local client, server, listener, peer = pair('127.0.0.1:0')
            assert(listener.localAddress:match('^127%.0%.0%.1:%d+$') and not listener.localAddress:match(':0$'))
            assert(client.peerAddress == listener.localAddress)
            assert(server.peerAddress == client.localAddress and peer == client.localAddress)
            assert(server.localAddress == listener.localAddress)
            assert(client.state == 'connected' and server.state == 'connected' and not client.closed)
            assert(tostring(client) == `dream.tcp.Stream({listener.localAddress}, connected)`)
            assert(tostring(listener) == `dream.tcp.Listener({listener.localAddress})`)
            client:close() server:close() listener:close()
            ",
        )
        .unwrap();
    // IPv6 when the host has it.
    let has_ipv6 = std::net::TcpListener::bind("[::1]:0").is_ok();
    if has_ipv6 {
        runtime
            .exec(
                r"
                local client, server, listener = pair('[::1]:0')
                assert(listener.localAddress:match('^%[::1%]:%d+$'), listener.localAddress)
                assert(server.peerAddress == client.localAddress and client.peerAddress == listener.localAddress)
                writeAll(client, 'six') assert(readExactly(server, 3) == 'six')
                client:close() server:close() listener:close()
                ",
            )
            .unwrap();
    } else {
        eprintln!("no IPv6 loopback on this host; skipping the IPv6 half");
    }
    for bad in ["localhost:80", "127.0.0.1", "127.0.0.1:99999", "", "::1:80", "example.com:443"] {
        let error = error_of(&runtime, &format!("tcp.connect('{bad}')"));
        assert!(error.contains("is not a numeric address and port"), "{bad}: {error}");
        let error = error_of(&runtime, &format!("tcp.listen('{bad}')"));
        assert!(error.contains("is not a numeric address and port"), "{bad}: {error}");
    }
}

#[test]
fn a_connect_is_settled_by_the_socket_error() {
    // A port nothing listens on: bound, read, released.
    let closed_port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let runtime = both();
    runtime
        .exec(&format!(
            r"
            local stream, message, kind = tcp.connect('127.0.0.1:{closed_port}')
            if stream then
                local ok, why, failure = settle(stream)
                assert(ok == nil and failure == 'connectionRefused', tostring(why))
                assert(stream.state == 'failed')
                -- Every transfer after a failed connect reports the same failure.
                local n, again, sameKind = stream:readInto(buffer.create(4))
                assert(n == nil and sameKind == 'connectionRefused' and again == why, again)
                n, again, sameKind = stream:write('x')
                assert(n == nil and sameKind == 'connectionRefused')
                local done, _, k = stream:finishConnect() assert(done == nil and k == 'connectionRefused')
                stream:close() assert(stream.state == 'closed')
            else
                assert(kind == 'connectionRefused', message)
            end

            -- A pending connect: transfers report wouldBlock until it settles, never EOF.
            local listener = assert(tcp.listen('127.0.0.1:0'))
            local client = assert(tcp.connect(listener.localAddress))
            assert(client.state == 'connecting')
            local n, why, k = client:readInto(buffer.create(8))
            assert(n == nil and k == 'wouldBlock', why)
            assert(settle(client) == true and client.state == 'connected')
            assert(client:finishConnect() == true)
            local server = acceptOne(listener)
            writeAll(client, 'ok') assert(readExactly(server, 2) == 'ok')
            client:close() server:close() listener:close()
            "
        ))
        .unwrap();
}

#[test]
fn an_echo_server_serves_several_clients_binary_payloads() {
    let runtime = both();
    runtime
        .exec(
            r"
            local listener = assert(tcp.listen('127.0.0.1:0', { backlog = 16, noDelay = true }))
            local poller = tcp.poller()
            assert(poller:watch(listener, 0, 'read'))
            local clients, payloads, sent, received = {}, {}, {}, {}
            for i = 1, 4 do
                clients[i] = assert(tcp.connect(listener.localAddress, { noDelay = i % 2 == 0 }))
                payloads[i] = string.rep('\0' .. string.char(i) .. 'echo\255\r\n', 3000 * i)
                sent[i], received[i] = 0, {}
                assert(poller:watch(clients[i], i, 'readwrite'))
            end
            local servers, nextToken = {}, 100
            local scratch = buffer.create(8192)
            local function complete()
                for i = 1, 4 do
                    if #table.concat(received[i]) < #payloads[i] then return false end
                end
                return true
            end
            for _ = 1, 4000 do
                if complete() then break end
                poller:wait(50)
                while true do
                    local token, readable, writable = poller:next()
                    if token == nil then break end
                    if token == 0 then
                        while true do
                            local stream, peer, kind = listener:accept()
                            if not stream then assert(kind == 'wouldBlock', peer) break end
                            nextToken += 1
                            servers[nextToken] = { stream = stream, pending = '' }
                            assert(poller:watch(stream, nextToken, 'read'))
                        end
                    elseif token <= 4 then
                        local client = clients[token]
                        if writable and sent[token] < #payloads[token] then
                            local n, message, kind = client:write(payloads[token], sent[token])
                            if n then sent[token] += n else assert(kind == 'wouldBlock', message) end
                            if sent[token] == #payloads[token] then poller:modify(token, 'read') end
                        end
                        if readable then
                            while true do
                                local n, message, kind = client:readInto(scratch)
                                if n == nil then assert(kind == 'wouldBlock', message) break end
                                assert(n > 0, 'the server closed early')
                                table.insert(received[token], buffer.readstring(scratch, 0, n))
                            end
                        end
                    else
                        local s = servers[token]
                        if readable then
                            while true do
                                local n, message, kind = s.stream:readInto(scratch)
                                if n == nil then assert(kind == 'wouldBlock', message) break end
                                if n == 0 then break end
                                s.pending ..= buffer.readstring(scratch, 0, n)
                            end
                        end
                        if #s.pending > 0 then
                            local n, message, kind = s.stream:write(s.pending)
                            if n then s.pending = string.sub(s.pending, n + 1) else assert(kind == 'wouldBlock', message) end
                        end
                        poller:modify(token, if #s.pending > 0 then 'readwrite' else 'read')
                    end
                end
            end
            assert(complete(), 'the echo did not complete')
            for i = 1, 4 do assert(table.concat(received[i]) == payloads[i], `payload {i} differs`) end
            assert(listener.streams == 4 and poller.watching == 9)
            for _, s in servers do s.stream:close() end
            for _, c in clients do c:close() end
            assert(poller.watching == 1 and listener.streams == 0)
            poller:close() listener:close()
            ",
        )
        .unwrap();
}

#[test]
fn end_of_stream_is_never_would_block_and_windows_are_checked() {
    let runtime = both();
    runtime
        .exec(
            r"
            local client, server, listener = pair()
            local n, message, kind = server:readInto(buffer.create(16))
            assert(n == nil and kind == 'wouldBlock' and message:find('no bytes are ready'), message)
            assert(client:write('') == 0 and client:write(buffer.create(0)) == 0)
            assert(client:write('abcdef', 1, 1) == 1)
            assert(readExactly(server, 1) == 'b')
            -- A read lands at the offset and touches nothing else.
            local target = buffer.create(8) buffer.fill(target, 0, 0x2a)
            writeAll(client, 'xy')
            -- The two bytes may arrive apart: each read lands where the last one stopped.
            local got, poller = 0, tcp.poller()
            poller:watch(server, 1, 'read')
            for _ = 1, 40 do
                if got == 2 then break end
                local count = server:readInto(target, 3 + got, 2 - got)
                if count then got += count else poller:wait(1000) end
            end
            poller:close()
            assert(got == 2, `read {got} of 2 bytes`)
            assert(buffer.tostring(target) == '***xy***')
            client:shutdown('write')
            assert(readToEnd(server) == '')
            -- End of stream stays end of stream.
            assert(server:readInto(buffer.create(4)) == 0)
            assert(server:readInto(buffer.create(4)) == 0)
            for _, case in {
                { function() server:readInto(buffer.create(0)) end, 'no room to read into' },
                { function() server:readInto(buffer.create(8), 8) end, 'no room to read into' },
                { function() server:readInto(buffer.create(8), 9) end, 'offset 9 past the end of the buffer (size 8)' },
                { function() server:readInto(buffer.create(8), 2, 7) end, 'length 7 does not fit the buffer (space 6 after offset 2)' },
                { function() server:readInto(buffer.create(8), -1) end, 'offset -1 is negative' },
                { function() server:readInto(buffer.create(8), 0.5) end, '' },
                { function() server:readInto('text') end, '' },
                { function() client:write(buffer.create(4), 2, 5) end, 'length 5 does not fit the data' },
                { function() client:write('abc', 4) end, 'offset 4 past the end of the data' },
                { function() client:write(42) end, '' },
                { function() server:shutdown('sideways') end, [[expected 'read', 'write' or 'both']] },
            } do
                local ok, err = pcall(case[1])
                assert(not ok and string.find(err, case[2], 1, true), err)
            end
            client:close() server:close() listener:close()
            ",
        )
        .unwrap();
}

#[test]
fn writes_are_partial_under_backpressure_and_nothing_is_queued_behind_them() {
    let runtime = both();
    runtime
        .exec(
            r"
            local client, server, listener = pair()
            -- 65511 = 251 * 261: byte k of the stream is k % 251 whatever the write sizes.
            local pattern = buffer.create(65511)
            for i = 0, 65510 do buffer.writeu8(pattern, i, i % 251) end
            local sent, blocked = 0, false
            for _ = 1, 100000 do
                local at = sent % 65511
                local n, message, kind = client:write(pattern, at)
                if n == nil then
                    assert(kind == 'wouldBlock' and message:find('send buffer is full'), message)
                    blocked = true
                    break
                end
                sent += n
            end
            assert(blocked, 'the receiver never pushed back')
            assert(sent > 0 and sent < 64 * 1024 * 1024, `{sent} bytes accepted with nobody reading`)
            -- A blocked stream is not writable until the receiver drains. Loopback is not
            -- synchronous everywhere: macOS may still be moving bytes into the server's receive
            -- buffer, freeing send-buffer space after the last write refused. Readiness is a hint,
            -- so when it is reported, write until the socket refuses again and count what it took.
            local poller = tcp.poller()
            assert(poller:watch(client, 1, 'write'))
            if poller:wait(0) == 1 then
                for _ = 1, 100000 do
                    local n, message, kind = client:write(pattern, sent % 65511)
                    if n == nil then assert(kind == 'wouldBlock', message) break end
                    sent += n
                end
            end
            -- Drain everything and check every byte.
            local scratch = buffer.create(65536)
            local got = 0
            local reader = tcp.poller() assert(reader:watch(server, 2, 'read'))
            for _ = 1, 100000 do
                if got == sent then break end
                local n, message, kind = server:readInto(scratch)
                if n == nil then assert(kind == 'wouldBlock', message) reader:wait(25)
                else
                    assert(n > 0)
                    for j = 0, n - 1 do
                        if buffer.readu8(scratch, j) ~= (got + j) % 251 then error(`byte {got + j} is wrong`) end
                    end
                    got += n
                end
            end
            assert(got == sent, `received {got} of {sent}`)
            -- Nothing beyond what write reported was sent.
            assert(server:readInto(scratch) == nil)
            -- And the writer is writable again.
            assert(poller:wait(1000) == 1)
            local token, readable, writable = poller:next()
            assert(token == 1 and writable and not readable)
            poller:close() reader:close() client:close() server:close() listener:close()
            ",
        )
        .unwrap();
}

#[test]
fn a_half_close_ends_one_direction_only() {
    let runtime = both();
    runtime
        .exec(
            r"
            local client, server, listener = pair()
            writeAll(client, 'request')
            assert(client:shutdown('write') == true)
            -- The peer of a half-closed stream sees the end of stream, flagged as closed.
            -- Loopback is not synchronous everywhere: macOS may deliver the bytes and the end
            -- of the stream apart, so the stream can turn readable a wait before the flag
            -- comes. Readiness is level-triggered, so every wait until then reports it again.
            local poller = tcp.poller()
            assert(poller:watch(server, 5, 'read'))
            local closed = false
            local deadline = os.clock() + 5
            repeat
                assert(poller:wait(1000) == 1)
                local token, readable, writable, ended = poller:next()
                assert(token == 5 and readable and not writable)
                closed = ended
            until closed or os.clock() >= deadline
            assert(closed, 'the end of the stream was never flagged')
            poller:unwatch(5)
            assert(readToEnd(server) == 'request')
            -- ...but can still answer, and the half-closed side still reads.
            writeAll(server, 'response')
            server:shutdown('write')
            assert(readToEnd(client) == 'response')
            -- A write after shutdown('write') is the OS's refusal, not an exception.
            local n, message, kind = client:write('late')
            assert(n == nil and kind ~= 'wouldBlock', message)
            client:close() server:close() listener:close() poller:close()
            ",
        )
        .unwrap();
}

#[test]
fn readiness_is_level_triggered_and_tokens_never_go_stale() {
    let runtime = both();
    runtime
        .exec(
            r"
            local listener = assert(tcp.listen('127.0.0.1:0'))
            local poller = tcp.poller()
            assert(poller:watch(listener, 7, 'read'))
            local a = assert(tcp.connect(listener.localAddress))
            local b = assert(tcp.connect(listener.localAddress))
            assert(poller:wait(1000) >= 1)
            local token, readable = poller:next()
            assert(token == 7 and readable and poller:next() == nil)
            -- Not drained: still reported, with no new OS notification.
            assert(poller:wait(0) == 1 and poller:next() == 7)
            -- Drained to wouldBlock (both connections may need a moment to arrive).
            local accepted = {}
            for _ = 1, 100 do
                local s, peer, kind = listener:accept()
                if s then table.insert(accepted, s)
                elseif #accepted == 2 then assert(kind == 'wouldBlock') break
                else poller:wait(20) end
            end
            assert(#accepted == 2)
            assert(poller:wait(0) == 0, 'a drained listener is not ready')
            local server = accepted[1]
            assert(settle(a) == true and settle(b) == true)

            -- A partial read leaves the stream readable; a would-block read clears it.
            assert(poller:watch(server, 8, 'read'))
            writeAll(a, 'abc')
            assert(poller:wait(1000) == 1 and poller:next() == 8)
            assert(server:readInto(buffer.create(1)) == 1)
            assert(poller:wait(0) == 1 and poller:next() == 8)
            -- The rest may still be on its way; wait for it only when a read says it isn't there.
            local rest = 0
            for _ = 1, 40 do
                if rest == 2 then break end
                local count = server:readInto(buffer.create(8))
                if count then rest += count else assert(poller:wait(1000) == 1 and poller:next() == 8) end
            end
            assert(rest == 2, `read {rest} of the 2 bytes left`)
            assert(poller:wait(0) == 1, 'readable until a read says otherwise')
            assert(server:readInto(buffer.create(8)) == nil)
            assert(poller:wait(0) == 0)

            -- modify changes what is reported, without a system call.
            poller:modify(8, 'write')
            assert(poller:wait(1000) == 1)
            local t, r, w, c = poller:next()
            assert(t == 8 and not r and w and not c)
            poller:modify(8, 'read')
            assert(poller:wait(0) == 0)

            -- An event queued before unwatch is never handed out.
            poller:modify(8, 'readwrite')
            assert(poller:wait(0) == 1)
            poller:unwatch(8)
            assert(poller:next() == nil)
            -- Nor one queued for a token reused by another handle.
            assert(poller:watch(server, 8, 'write'))
            assert(poller:wait(0) == 1)
            poller:unwatch(8)
            assert(poller:watch(accepted[2], 8, 'read'))
            assert(poller:next() == nil, 'the old watch under token 8 must not leak into the new one')
            -- Nor one for a handle closed after the wait.
            assert(poller:watch(server, 9, 'write'))
            assert(poller:wait(0) == 1)
            assert(poller.watching == 3)
            server:close()
            assert(poller.watching == 2 and poller:next() == nil)

            for _, case in {
                { function() poller:watch(a, 7, 'read') end, 'token 7 is already watching a handle' },
                { function() poller:watch(accepted[2], 10, 'read') end, 'already watched' },
                { function() tcp.poller():watch(listener, 1, 'read') end, 'already watched' },
                { function() poller:watch(b, 10, 'write') poller:watch(b, 11, 'write') end, 'already watched' },
                { function() poller:watch(server, 12, 'read') end, 'the handle is closed' },
                { function() poller:modify(7, 'write') end, 'a listener is only ever readable' },
                { function() poller:modify(10, 'sometimes') end, [[interest must be 'read', 'write' or 'readwrite']] },
                { function() poller:modify(99, 'read') end, 'token 99 is not watching a handle' },
                { function() poller:unwatch(99) end, 'token 99 is not watching a handle' },
                { function() poller:watch({}, 13, 'read') end, 'dream.tcp.Listener or dream.tcp.Stream' },
                { function() poller:watch(a, -1, 'read') end, 'token must be a whole number' },
                { function() poller:watch(a, 2 ^ 60, 'read') end, 'token must be a whole number' },
                { function() poller:watch(a, 1.5, 'read') end, '' },
            } do
                local ok, err = pcall(case[1])
                assert(not ok and string.find(err, case[2], 1, true), err)
            end
            poller:close()
            poller:close()
            assert(poller.closed and poller.watching == 0 and listener.closed == false)
            -- A closed poller's handles may be watched again.
            local again = tcp.poller()
            assert(again:watch(listener, 1, 'read') and again:watch(b, 2, 'write'))
            again:close() a:close() b:close() accepted[2]:close() listener:close()
            ",
        )
        .unwrap();
}

#[test]
fn waits_are_bounded_and_events_are_shared_fairly() {
    let runtime = both();
    let started = Instant::now();
    runtime.exec("S.idle = tcp.poller() assert(S.idle:wait(0) == 0)").unwrap();
    assert!(started.elapsed() < Duration::from_millis(50), "wait(0) does not wait");
    let started = Instant::now();
    runtime.exec("assert(S.idle:wait(120) == 0)").unwrap();
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(110) && waited < Duration::from_millis(1000), "{waited:?}");
    for (source, expected) in [
        ("S.idle:wait(-1)", "timeout must be in [0, 1000]"),
        ("S.idle:wait(1001)", "timeout must be in [0, 1000]"),
        ("S.idle:wait(0 / 0)", "timeout must be in [0, 1000]"),
        ("tcp.poller({ maxWaitMs = 10 }):wait(11)", "timeout must be in [0, 10]"),
        ("tcp.poller({ maxWaitMs = 60001 })", "maxWaitMs must be in [0, 60000]"),
        ("tcp.poller({ maxEvents = 0 })", "maxEvents must be in [1, 65536]"),
        ("tcp.poller({ maxWatches = 70000 })", "maxWatches must be in [1, 65536]"),
        ("tcp.poller({ forever = true })", "unknown option 'forever'"),
        (
            "local p = tcp.poller({ maxWatches = 1 }) p:watch(tcp.listen('127.0.0.1:0'), 1, 'read') p:watch(tcp.listen('127.0.0.1:0'), 2, 'read')",
            "maxWatches (1)",
        ),
    ] {
        let error = error_of(&runtime, source);
        assert!(error.contains(expected), "{source}: {error}");
    }
    runtime.exec("assert(tcp.poller({ maxWaitMs = 60000 }):wait(0) == 0)").unwrap();

    // Eight always-writable streams, three events per wait: every token comes round.
    runtime
        .exec(
            r"
            local listener = assert(tcp.listen('127.0.0.1:0'))
            local poller = tcp.poller({ maxEvents = 3 })
            local streams = {}
            for i = 1, 8 do
                streams[i] = assert(tcp.connect(listener.localAddress))
                assert(settle(streams[i]) == true)
                assert(poller:watch(streams[i], i, 'write'))
            end
            local seen, count = {}, 0
            for _ = 1, 3 do
                assert(poller:wait(1000) == 3)
                while true do
                    local token = poller:next()
                    if not token then break end
                    if not seen[token] then seen[token] = true count += 1 end
                end
            end
            assert(count == 8, `{count} of 8 tokens reported in three waits of three`)
            poller:close() listener:close()
            for _, s in streams do s:close() end
            ",
        )
        .unwrap();
}

#[test]
fn a_wait_never_outlasts_the_execution_time_limit() {
    let limits = Limits { execution_time: Duration::from_millis(60), memory_bytes: 0 };
    let runtime = runtime_with(&[], Some(limits));
    let waiting =
        runtime.load_function("return function() local p = tcp.poller() while true do p:wait(1000) end end").unwrap();
    let started = Instant::now();
    let error = {
        let _scope = runtime.call_scope(CallContext { id: 1, category: MemoryCategory(0) }, CallKind::ScriptCall);
        waiting.invoke::<(), _>(&runtime.stack(), ()).unwrap_err().to_string()
    };
    assert!(error.contains("execution time limit exceeded"), "{error}");
    assert!(started.elapsed() < Duration::from_millis(900), "{:?}", started.elapsed());
}

#[test]
fn close_and_collection_release_sockets_and_registrations() {
    let runtime = both();
    runtime
        .exec(
            r"
            S.client, S.server, S.listener = pair()
            S.poller = tcp.poller()
            assert(S.poller:watch(S.server, 1, 'read'))
            assert(S.poller:watch(S.listener, 2, 'read'))
            S.server = nil
            ",
        )
        .unwrap();
    runtime.collect_garbage();
    runtime.collect_garbage();
    runtime
        .exec(
            r"
            -- The collected stream's socket is closed: the peer reads the end of stream, and
            -- its watch is gone.
            assert(readToEnd(S.client) == '')
            assert(S.poller.watching == 1, S.poller.watching)
            assert(S.listener.streams == 0)
            S.client:close() S.client:close()
            assert(S.client.closed and S.client.state == 'closed' and S.client.peerAddress ~= nil)
            for _, call in {
                function() S.client:readInto(buffer.create(1)) end,
                function() S.client:write('x') end,
                function() S.client:finishConnect() end,
                function() S.client:shutdown('both') end,
                function() S.listener:close() S.listener:accept() end,
                function() S.poller:close() S.poller:wait(0) end,
                function() S.poller:watch(S.listener, 3, 'read') end,
            } do
                local ok, err = pcall(call)
                assert(not ok and err:find('closed'), err)
            end
            S.listener:close() S.poller:close()
            assert(S.listener.closed and S.poller.closed)
            ",
        )
        .unwrap();
    // A collected poller leaves its handles free to be watched again.
    runtime
        .exec(
            r"
            S.listener = assert(tcp.listen('127.0.0.1:0'))
            local p = tcp.poller()
            assert(p:watch(S.listener, 1, 'read'))
            ",
        )
        .unwrap();
    runtime.collect_garbage();
    runtime.exec("local p = tcp.poller() assert(p:watch(S.listener, 1, 'read')) p:close() S.listener:close()").unwrap();

    // maxStreams: the limit refuses without accepting, and freeing a stream makes the waiting
    // connection reportable again.
    runtime
        .exec(
            r"
            local listener = assert(tcp.listen('127.0.0.1:0', { maxStreams = 1 }))
            local first = assert(tcp.connect(listener.localAddress))
            local second = assert(tcp.connect(listener.localAddress))
            local accepted = acceptOne(listener)
            assert(listener.streams == 1)
            local poller = tcp.poller()
            assert(poller:watch(listener, 1, 'read'))
            -- Registering reports the connection already waiting.
            assert(poller:wait(1000) == 1 and poller:next() == 1)
            local s, message, kind = listener:accept()
            assert(s == nil and kind == 'limitReached' and message:find('maxStreams'), message)
            assert(poller:wait(0) == 0, 'refusing at the limit clears readiness')
            accepted:close()
            assert(listener.streams == 0)
            assert(poller:wait(0) == 1 and poller:next() == 1)
            local later = assert(listener:accept())
            later:close() first:close() second:close() poller:close() listener:close()
            ",
        )
        .unwrap();
}

#[test]
fn bad_arguments_are_script_errors() {
    let runtime = both();
    for (source, expected) in [
        ("tcp.listen(5)", ""),
        ("tcp.listen('127.0.0.1:0', { bogus = 1 })", "unknown option 'bogus'"),
        ("tcp.listen('127.0.0.1:0', { backlog = 0 })", "backlog must be in [1, 65535]"),
        ("tcp.listen('127.0.0.1:0', { maxStreams = 0 })", "maxStreams must be in [1, 65536]"),
        ("tcp.listen('127.0.0.1:0', { reuseAddress = 'yes' })", "reuseAddress"),
        ("tcp.connect('127.0.0.1:1', { timeout = 5 })", "unknown option 'timeout'"),
        ("tcp.connect('127.0.0.1:1', 5)", ""),
        ("tcp.poller(5)", ""),
    ] {
        let error = error_of(&runtime, source);
        assert!(error.contains(expected), "{source}: {error}");
    }
}

/// The host side of a stream: a script can be handed one without the connect capability.
#[test]
fn a_host_stream_carries_bytes_both_ways() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let peer = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream.write_all(b"ping\0").unwrap();
        let mut reply = [0u8; 5];
        stream.read_exact(&mut reply).unwrap();
        reply
    });
    let stream = std::net::TcpStream::connect(address).unwrap();
    let runtime = runtime(&[]);
    {
        let stack = runtime.stack();
        stack
            .with_frame(|frame| {
                Stream::push(frame, Stream::from_std(stream).unwrap())?;
                frame.set_global("host")
            })
            .unwrap();
    }
    runtime
        .exec("assert(host.state == 'connected') assert(readExactly(host, 5) == 'ping\\0') writeAll(host, 'pong\\0') host:close()")
        .unwrap();
    assert_eq!(&peer.join().unwrap(), b"pong\0");
}

const HTTP_SERVER: &str = include_str!("../examples/tcp_http_server.luau");

/// Status line, headers (lower-cased names) and body of one HTTP/1.1 response.
fn parse_response(response: &[u8]) -> (String, Vec<(String, String)>, Vec<u8>) {
    let end = response.windows(4).position(|w| w == b"\r\n\r\n").expect("a complete head");
    let head = std::str::from_utf8(&response[..end]).unwrap();
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap().to_owned();
    let headers = lines
        .map(|line| {
            let (name, value) = line.split_once(": ").unwrap();
            (name.to_ascii_lowercase(), value.to_owned())
        })
        .collect();
    (status, headers, response[end + 4..].to_vec())
}

/// The Luau server answers std clients that send their request in pieces, read slowly, send
/// nonsense or ask for something missing; every response has an exact Content-Length.
#[test]
fn a_luau_http_server_answers_standard_clients() {
    let runtime = runtime(&[LISTEN_CAPABILITY]);
    runtime.initialize(&format!("HttpServer = (function()\n{HTTP_SERVER}\nend)()")).unwrap();
    runtime
        .exec(
            r"
            S.big = string.rep('0123456789abcdef', 4 * 65536)
            S.server = assert(HttpServer.new('127.0.0.1:0', function(method, path)
                if path == '/' then return 200, 'text/plain', 'hello from luau\n' end
                if path == '/big' then return 200, 'application/octet-stream', S.big end
                return 404, 'text/plain', 'not found\n'
            end))
            ",
        )
        .unwrap();
    let address: String = runtime.eval("return S.server.address").unwrap();
    let address: std::net::SocketAddr = address.parse().unwrap();
    let request = |pieces: Vec<&'static [u8]>, linger: Duration| {
        std::thread::spawn(move || {
            let mut stream = std::net::TcpStream::connect(address).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            for piece in pieces {
                stream.write_all(piece).unwrap();
                std::thread::sleep(Duration::from_millis(15));
            }
            std::thread::sleep(linger);
            let mut response = Vec::new();
            stream.read_to_end(&mut response).unwrap();
            response
        })
    };
    let simple: &'static [u8] = b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n";
    let clients = vec![
        // A head split across reads.
        request(vec![b"GET / HT", b"TP/1.1\r\nHost: local", b"host\r\nAccept: */*\r\n", b"\r\n"], Duration::ZERO),
        request(vec![b"GET /missing HTTP/1.0\r\n\r\n"], Duration::ZERO),
        request(vec![b"NONSENSE\r\n\r\n"], Duration::ZERO),
        // A reader that waits: the 4 MiB response fills the socket and resumes on writability.
        request(vec![b"GET /big HTTP/1.1\r\nHost: localhost\r\n\r\n"], Duration::from_millis(200)),
        request(vec![simple], Duration::ZERO),
        request(vec![simple], Duration::ZERO),
        request(vec![simple], Duration::ZERO),
    ];
    let step = runtime.load_function("return function() S.server:step(20) return S.server.served end").unwrap();
    let started = Instant::now();
    while step.invoke::<f64, ()>(&runtime.stack(), ()).unwrap() < 7.0 {
        assert!(started.elapsed() < Duration::from_secs(20), "the server stopped answering");
    }
    let responses: Vec<_> = clients.into_iter().map(|client| parse_response(&client.join().unwrap())).collect();
    for (status, headers, body) in &responses {
        let length = headers.iter().find(|(name, _)| name == "content-length").expect("a Content-Length");
        assert_eq!(length.1.parse::<usize>().unwrap(), body.len(), "{status}");
        assert!(headers.iter().any(|(name, value)| name == "connection" && value == "close"));
    }
    assert_eq!(responses[0].0, "HTTP/1.1 200 OK");
    assert_eq!(responses[0].2, b"hello from luau\n");
    assert_eq!(responses[1].0, "HTTP/1.1 404 Not Found");
    assert_eq!(responses[2].0, "HTTP/1.1 400 Bad Request");
    assert_eq!(responses[3].0, "HTTP/1.1 200 OK");
    assert_eq!(responses[3].2.len(), 4 * 1024 * 1024);
    assert!(responses[3].2.chunks(16).all(|chunk| chunk == b"0123456789abcdef"));
    for response in &responses[4..] {
        assert_eq!(response.2, b"hello from luau\n");
    }
    runtime.exec("assert(S.server.listener.streams == 0) S.server:close()").unwrap();
}

/// The descriptors this process holds open (Linux).
#[cfg(target_os = "linux")]
fn open_descriptors() -> usize {
    std::fs::read_dir("/proc/self/fd").unwrap().count()
}

/// Closing a poller releases its OS poller at once, not when the collector finds the
/// userdata: a script that keeps closed pollers holds no descriptors for them.
#[cfg(target_os = "linux")]
#[test]
fn a_closed_poller_holds_no_descriptor() {
    let runtime = runtime(&[]);
    let before = open_descriptors();
    runtime
        .exec(
            "S.KEPT = {} \
             for i = 1, 400 do local poller = tcp.poller() poller:close() S.KEPT[i] = poller end",
        )
        .unwrap();
    let after = open_descriptors();
    // Other tests open sockets meanwhile; 400 leaked pollers would hold 800 descriptors.
    assert!(after < before + 200, "{before} descriptors before, {after} after");
}

/// An accept the OS refuses for want of descriptors leaves the listener not ready until the
/// next connection, so a process out of descriptors waits instead of spinning. The scenario
/// runs in a child process of this test binary, whose descriptor limit it lowers and fills.
#[cfg(target_os = "linux")]
#[test]
fn a_listener_out_of_descriptors_is_not_reported_ready_again() {
    const NAME: &str = "tcp::a_listener_out_of_descriptors_is_not_reported_ready_again";
    if std::env::var_os("L3I_EMFILE_CHILD").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--test-threads=1", "--nocapture"])
            .env("L3I_EMFILE_CHILD", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"), "the child ran the scenario");
        return;
    }
    let runtime = runtime(&[LISTEN_CAPABILITY, CONNECT_CAPABILITY]);
    runtime
        .exec(
            "S.LISTENER = assert(tcp.listen('127.0.0.1:0')) \
             S.CLIENT = assert(tcp.connect(S.LISTENER.localAddress)) \
             S.POLLER = tcp.poller() \
             assert(S.POLLER:watch(S.LISTENER, 1, 'read')) \
             assert(S.POLLER:wait(1000) == 1, 'the connection is waiting')",
        )
        .unwrap();
    // Every descriptor below a lowered limit taken, so the accept has none left.
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: getrlimit and setrlimit read and write the one struct passed.
    unsafe { assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut limit), 0) };
    let lowered = libc::rlimit { rlim_cur: 256.min(limit.rlim_cur), rlim_max: limit.rlim_max };
    unsafe { assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &raw const lowered), 0) };
    let mut held = Vec::new();
    while let Ok(file) = std::fs::File::open("/dev/null") {
        held.push(file);
    }
    let result = runtime.exec(
        "local stream, message, kind = S.LISTENER:accept() \
         assert(stream == nil and kind ~= 'wouldBlock', 'the accept is refused: ' .. tostring(message)) \
         assert(S.POLLER:wait(100) == 0, 'the refused listener is not reported ready again at once')",
    );
    drop(held);
    // SAFETY: as above, restoring the limit read before.
    unsafe { assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &raw const limit), 0) };
    result.unwrap();
    runtime
        .exec(
            "local stream = S.LISTENER:accept() \
             assert(stream, 'with descriptors back, the waiting connection is taken') \
             stream:close() S.CLIENT:close() S.POLLER:close() S.LISTENER:close()",
        )
        .unwrap();
}

/// A runtime holds at most its host's maximum of open pollers, which need no capability;
/// closing one frees its place, and so does dropping it, since a collection runs at the
/// maximum before the call is refused.
#[test]
fn pollers_are_capped_per_runtime() {
    let policy = RuntimePolicy::new().compat_global("@dream/tcp", "tcp");
    let plan =
        RuntimePlan::builder().policy(policy).extension(TcpExtension::default().max_pollers(3)).finalize().unwrap();
    Runtime::from_plan(&plan)
        .unwrap()
        .exec(
            "local a = tcp.poller() local B, C = tcp.poller(), tcp.poller() \
             local ok, message = pcall(tcp.poller) \
             assert(not ok and string.find(message, '3 pollers are open', 1, true), message) \
             a:close() a:close() \
             local D = tcp.poller() \
             assert(not pcall(tcp.poller), 'closing twice frees one place') \
             B = nil \
             local e = tcp.poller() \
             assert(not pcall(tcp.poller)) \
             C:close() D:close() e:close() \
             for _ = 1, 50 do tcp.poller() end",
        )
        .unwrap();
}

/// Whether `TCP_NODELAY` is set on this process's socket with the given local and peer ports,
/// found among its own descriptors.
#[cfg(target_os = "linux")]
fn nodelay_of(local_port: u16, peer_port: u16) -> bool {
    fn port_of(
        fd: i32,
        name: unsafe extern "C" fn(i32, *mut libc::sockaddr, *mut libc::socklen_t) -> i32,
    ) -> Option<u16> {
        let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
        let mut len = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
        // SAFETY: `len` is the storage's size, so the call writes within it; a descriptor that
        // is not a socket fails and is skipped.
        if unsafe { name(fd, std::ptr::from_mut(&mut storage).cast(), &mut len) } != 0 {
            return None;
        }
        if storage.ss_family != libc::AF_INET as libc::sa_family_t {
            return None;
        }
        // SAFETY: the family says the storage holds a `sockaddr_in`, which is smaller.
        let address: libc::sockaddr_in = unsafe { std::ptr::from_ref(&storage).cast::<libc::sockaddr_in>().read() };
        Some(u16::from_be(address.sin_port))
    }
    for entry in std::fs::read_dir("/proc/self/fd").unwrap() {
        let Some(fd) = entry.unwrap().file_name().to_str().and_then(|name| name.parse::<i32>().ok()) else { continue };
        if port_of(fd, libc::getsockname) != Some(local_port) || port_of(fd, libc::getpeername) != Some(peer_port) {
            continue;
        }
        let mut value: libc::c_int = 0;
        let mut size = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        // SAFETY: `value` is a `c_int` and `size` says so; the option's value is an int.
        let result = unsafe {
            libc::getsockopt(fd, libc::IPPROTO_TCP, libc::TCP_NODELAY, std::ptr::from_mut(&mut value).cast(), &mut size)
        };
        assert_eq!(result, 0, "getsockopt on descriptor {fd}");
        return value != 0;
    }
    panic!("no connected socket from port {local_port} to port {peer_port}");
}

/// Nagle's algorithm is off on connected and accepted streams unless `noDelay = false` asks
/// for it: a header written before its body must not wait for the peer's delayed ACK.
#[cfg(target_os = "linux")]
#[test]
fn streams_disable_nagle_unless_asked_not_to() {
    let runtime = both();
    let ports = runtime
        .load_function(
            r"
            return function()
                local client, server, listener = pair()
                local quiet = assert(tcp.connect(listener.localAddress, { noDelay = false }))
                local quietServer = acceptOne(listener)
                assert(settle(quiet) == true)
                local quietListener = assert(tcp.listen('127.0.0.1:0', { noDelay = false }))
                local toQuiet = assert(tcp.connect(quietListener.localAddress))
                local fromQuiet = acceptOne(quietListener)
                assert(settle(toQuiet) == true)
                S.keep = { client, server, listener, quiet, quietServer, quietListener, toQuiet, fromQuiet }
                local function port(address) return tonumber(string.match(address, ':(%d+)$')) end
                return `{port(client.localAddress)} {port(listener.localAddress)} {port(quiet.localAddress)} {port(toQuiet.localAddress)} {port(quietListener.localAddress)}`
            end",
        )
        .unwrap()
        .invoke::<String, _>(&runtime.stack(), ())
        .unwrap();
    let ports: Vec<u16> = ports.split(' ').map(|port| port.parse().unwrap()).collect();
    let [client, listener, quiet, to_quiet, quiet_listener] = ports[..] else { panic!("{ports:?}") };
    assert!(nodelay_of(client, listener), "a connected stream");
    assert!(nodelay_of(listener, client), "a stream the listener accepted");
    assert!(!nodelay_of(quiet, listener), "connect with noDelay = false");
    assert!(nodelay_of(listener, quiet), "accepted from a connect with noDelay = false");
    assert!(nodelay_of(to_quiet, quiet_listener), "a connected stream to a listener with noDelay = false");
    assert!(!nodelay_of(quiet_listener, to_quiet), "accepted by a listener with noDelay = false");
    runtime.exec("for _, handle in S.keep do handle:close() end").unwrap();
}

/// A wait the deadline cuts short is the time limit even with nothing after it: a script that
/// returns has no next instruction for the watchdog to stop.
#[test]
fn a_wait_the_deadline_cuts_short_fails_the_call_it_ends() {
    let limits = Limits { execution_time: Duration::from_millis(60), memory_bytes: 0 };
    let runtime = runtime_with(&[], Some(limits));
    let started = Instant::now();
    let error = runtime.exec("tcp.poller():wait(1000)").unwrap_err();
    assert!(matches!(error, l3i::Error::ExecutionTimeLimit(_)), "{error:?}");
    assert!(started.elapsed() < Duration::from_millis(900), "{:?}", started.elapsed());
}
