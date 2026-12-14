//! The dream-net bridge over real localhost UDP: schema from Luau, a host-created server, a
//! script-created client, events both ways through buffers, stats, and the capability gate.

use std::time::Duration;

use l3i::extension::{RuntimePlan, RuntimePolicy};
use l3i::udp::{self, UdpSchema};
use l3i::userdata;
use l3i::{Error, Runtime};

const PROTOCOL: u64 = 0xD4EA_4E70_0000_0002;

const SCHEMA: &str = "schema = udp.schema{ version = 1, \
    channels = { { name = 'reliable', delivery = 'reliableOrdered' }, { name = 'state', delivery = 'unreliableUnordered', capacity = 256, overflow = 'dropOldest' } }, \
    events = { { name = 'Ping', channel = 'reliable', maxPayload = 64 }, { name = 'Pong', channel = 'reliable', maxPayload = 64 }, { name = 'Move', channel = 'state', maxPayload = 12, codecVersion = 2 } } }";

fn plan(transport: bool) -> std::rc::Rc<RuntimePlan> {
    let mut policy = RuntimePolicy::new().compat_global("@dream/udp", "udp").compat_global("@dream/bits64", "bits64");
    if transport {
        policy = policy.capability(udp::TRANSPORT_CAPABILITY);
    }
    RuntimePlan::builder().policy(policy).finalize().unwrap()
}

/// The schema the script built, read back for the Rust-side server.
fn schema_of(runtime: &Runtime) -> dream_net::Schema {
    let value = runtime.global("schema").unwrap();
    let stack = runtime.stack();
    stack
        .with_frame(|frame| {
            let view = value.push_to(frame)?;
            userdata::check_receiver::<UdpSchema>(view).map(|s| s.0.clone())
        })
        .unwrap()
}

#[test]
fn schema_builds_from_options_and_reports_ids() {
    let runtime = Runtime::from_plan(&plan(false)).unwrap();
    runtime.initialize(SCHEMA).unwrap();
    runtime
        .exec(
            "assert(schema.version == 1) assert(schema.eventCount == 3 and schema.channelCount == 2) \
             assert(schema:eventId('Move') ~= nil and schema:eventId('Nope') == nil) \
             assert(schema:eventName(schema:eventId('Ping')) == 'Ping') \
             assert(schema:channelName(schema:channelId('state')) == 'state') \
             assert(schema:maxPayload(schema:eventId('Move')) == 12) \
             local hi, lo = schema:fingerprintHalves() assert(hi ~= nil and lo ~= nil) \
             assert(#schema.fingerprint == 32) assert(tostring(schema):find('dream.udp.Schema')) \
             assert(udp.CONNECT_TOKEN_BYTES == 2048 and udp.MAX_CHANNELS == 64)",
        )
        .unwrap();
    let schema = schema_of(&runtime);
    assert_eq!(schema.events().len(), 3);
    // Strict options.
    let error =
        runtime.exec("udp.schema{ version = 1, channels = {}, events = {}, extra = 1 }").unwrap_err().to_string();
    assert!(error.contains("unknown option 'extra'"), "{error}");
    let error = runtime
        .exec("udp.schema{ version = 1, channels = { { name = 'a', delivery = 'sometimes' } }, events = {} }")
        .unwrap_err()
        .to_string();
    assert!(error.contains("channels[1].delivery"), "{error}");
    let error = runtime
        .exec("udp.schema{ version = 1, channels = {}, events = { { name = 'X', channel = 'missing', maxPayload = 4 } } }")
        .unwrap_err()
        .to_string();
    assert!(error.contains("unknown channel 'missing'"), "{error}");
}

#[test]
fn client_creation_is_gated_by_the_transport_capability() {
    let runtime = Runtime::from_plan(&plan(false)).unwrap();
    runtime.initialize(SCHEMA).unwrap();
    let error = runtime.exec("udp.client{ schema = schema }").unwrap_err().to_string();
    assert!(error.contains("network.transport"), "{error}");
    let error =
        runtime.exec("udp.server{ schema = schema, address = '127.0.0.1:0', protocolId = 1 }").unwrap_err().to_string();
    assert!(error.contains("network.transport"), "{error}");
}

#[test]
fn events_flow_both_ways_over_localhost() {
    let runtime = Runtime::from_plan(&plan(true)).unwrap();
    runtime.initialize(&format!("S = {{}} {SCHEMA}")).unwrap();
    runtime
        .exec(&format!(
            "S.server = udp.server{{ schema = schema, address = '127.0.0.1:0', protocolId = bits64.fromHex('{PROTOCOL:x}'), maxClients = 4 }} \
             S.token = S.server:connectToken(bits64.fromHex('8000000000000077'), 30, 5) assert(buffer.len(S.token) == udp.CONNECT_TOKEN_BYTES)"
        ))
        .unwrap();
    let error = runtime.exec("S.server:connectToken(bits64.fromNumber(77), 0)").unwrap_err().to_string();
    assert!(error.contains("expiresInSeconds must be in [1, 300]"), "{error}");

    runtime
        .exec(
            "S.client = udp.client{ schema = schema } assert(S.client.status == 'disconnected') assert(not S.client.connected) \
             assert(S.client.rtt == nil) S.client:connect(S.token) \
             S.buf = buffer.create(64) S.log = {} S.pings, S.pongs, S.moves = 0, 0, 0 \
             function S.step() \
                 S.server:update() S.client:update() \
                 while true do \
                     local kind, peer, a, b, c = S.server:pollInto(S.buf) \
                     if not kind then break end \
                     table.insert(S.log, 'server:' .. kind) \
                     if kind == 'connected' then assert(a == bits64.fromHex('8000000000000077'), 'a client id above 2^53, all 64 bits') S.serverPeer = peer end \
                     if kind == 'connected' then assert(bits64.parts(a) == 0x80000000, 'high half') S.serverPeer = peer end \
                     if kind == 'message' then \
                         if a == schema:eventId('Ping') then S.pings += 1 assert(c == 4 and buffer.readstring(S.buf, 0, 4) == 'ping') \
                             S.server:sendEvent(peer, schema:eventId('Pong'), 'pong!') \
                         elseif a == schema:eventId('Move') then S.moves += 1 assert(b == schema:channelId('state')) \
                             assert(buffer.readf32(S.buf, 0) == 1.5) end \
                     end \
                 end \
                 while true do \
                     local kind, _, a, b, c = S.client:pollInto(S.buf) \
                     if not kind then break end \
                     table.insert(S.log, 'client:' .. kind) \
                     if kind == 'connected' then \
                         local out = buffer.create(16) buffer.writestring(out, 0, 'ping') S.client:sendEvent(schema:eventId('Ping'), out, 0, 4) \
                         local move = buffer.create(12) buffer.writef32(move, 0, 1.5) S.client:sendEvent(schema:eventId('Move'), move) \
                     end \
                     if kind == 'message' and a == schema:eventId('Pong') then S.pongs += 1 assert(buffer.readstring(S.buf, 0, c) == 'pong!') end \
                 end \
                 S.server:flush() S.client:flush() \
             end",
        )
        .unwrap();

    let step = runtime.load_function("return S.step").unwrap();
    let done = runtime.load_function("return function() return S.pongs >= 1 and S.moves >= 1 end").unwrap();
    let mut finished = false;
    for _ in 0..3000 {
        step.invoke::<(), ()>(&runtime.stack(), ()).unwrap();
        if done.invoke::<bool, ()>(&runtime.stack(), ()).unwrap() {
            finished = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(finished, "handshake or events did not complete");
    runtime
        .exec(
            "assert(S.pings == 1 and S.pongs == 1 and S.moves == 1, 'counts') assert(S.client.connected and S.client.status == 'connected') \
             assert(S.server.numConnected == 1) assert(#S.server:peers() == 1 and S.server:peers()[1] == S.serverPeer) \
             assert(S.server:clientId(S.serverPeer) == bits64.fromHex('8000000000000077')) assert(S.server:clientAddress(S.serverPeer):find('127.0.0.1')) \
             assert(type(S.server:peerRtt(S.serverPeer)) == 'number') assert(type(S.client.rtt) == 'number') assert(S.client.packetLoss ~= nil) \
             assert(S.server:counters(S.serverPeer).eventsReceived >= 2) assert(S.client:counters().eventsSent >= 2) \
             assert(S.server:memoryUsage().total > 0 and S.client:memoryUsage().total >= 0) \
             assert(tostring(S.server):find('1 connected')) assert(tostring(S.client) == 'dream.udp.Client(connected)') \
             assert(S.log[1] == 'server:connected' or S.log[1] == 'client:connected')",
        )
        .unwrap();
    // Misuse is a script error, not a panic.
    let error = runtime.exec("S.client:sendEvent(999, 'x')").unwrap_err().to_string();
    assert!(error.contains("dream.udp"), "{error}");
    let error = runtime.exec("S.client:sendEvent(schema:eventId('Ping'), 'toolong', 0, 40)").unwrap_err().to_string();
    assert!(error.contains("exceeds the 7-byte buffer"), "{error}");
    let error = runtime.exec("S.server:sendEvent(12345, schema:eventId('Ping'), 'x')").unwrap_err().to_string();
    assert!(error.contains("dream.udp"), "{error}");
    // A too-small poll buffer reports the size it needed and consumes nothing: the same event
    // is still there for a big enough buffer afterwards.
    runtime
        .exec("S.server:sendEvent(S.serverPeer, schema:eventId('Pong'), string.rep('z', 40)) S.server:flush()")
        .unwrap();
    let mut got = false;
    for _ in 0..3000 {
        runtime
            .exec(
                "S.client:update() local tiny = buffer.create(8) local ok, err = pcall(S.client.pollInto, S.client, tiny) \
                 if not ok then assert(string.find(err, 'too small'), err) \
                     local kind, _, a, _, c = S.client:pollInto(S.buf) assert(kind == 'message' and a == schema:eventId('Pong') and c == 40, kind) \
                     assert(buffer.readstring(S.buf, 0, 40) == string.rep('z', 40)) S.small = true end",
            )
            .unwrap();
        let small: bool = runtime
            .load_function("return function() return S.small == true end")
            .unwrap()
            .invoke(&runtime.stack(), ())
            .unwrap();
        if small {
            got = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(got, "expected a too-small poll buffer error followed by the event");
    runtime.exec("S.client:disconnect() assert(S.client.status == 'disconnected')").unwrap();
    let _ = Error::LuaErrorOnStack;
}

#[test]
fn the_plan_supplies_the_transport_clock() {
    use std::cell::Cell;
    use std::rc::Rc;
    let now = Rc::new(Cell::new(10.0f64));
    let reads = Rc::new(Cell::new(0u32));
    let clock: udp::Clock = {
        let (now, reads) = (Rc::clone(&now), Rc::clone(&reads));
        Rc::new(move || {
            reads.set(reads.get() + 1);
            now.get()
        })
    };
    let policy = RuntimePolicy::new().compat_global("@dream/udp", "udp").capability(udp::TRANSPORT_CAPABILITY);
    let plan = RuntimePlan::builder().policy(policy).network_clock(clock).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    runtime.initialize(SCHEMA).unwrap();
    let client = runtime
        .eval::<l3i::value::Value>("local client = udp.client({ schema = schema }) client:update() return client")
        .unwrap();
    assert!(reads.get() > 0, "the client read the plan's clock");
    now.set(11.0);
    runtime
        .load_function("return function(client) client:update() end")
        .unwrap()
        .invoke::<(), _>(&runtime.stack(), (&client,))
        .unwrap();
}

#[test]
fn a_runtime_opens_only_so_many_transports_and_close_gives_the_place_back() {
    let policy = RuntimePolicy::new()
        .compat_global("@dream/udp", "udp")
        .compat_global("@dream/bits64", "bits64")
        .capability(udp::TRANSPORT_CAPABILITY);
    let plan = RuntimePlan::builder().policy(policy).max_udp_sockets(2).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    runtime.initialize(SCHEMA).unwrap();
    runtime
        .exec(
            r"
            local function refused(f)
                local ok, err = pcall(f)
                assert(not ok, 'was not refused')
                return tostring(err)
            end
            local server = udp.server{ schema = schema, address = '127.0.0.1:0', protocolId = bits64.fromNumber(1) }
            local client = udp.client{ schema = schema }
            assert(refused(function() udp.client{ schema = schema } end):find('2 servers and clients are open'))
            local token = server:connectToken(bits64.fromNumber(1))

            client:close()
            client:close()
            assert(client.closed and client.status == 'closed' and not client.connected and client.rtt == nil)
            local payload = buffer.create(64)
            local ping = schema:eventId('Ping')
            for name, call in {
                connect = function() client:connect(token) end,
                disconnect = function() client:disconnect() end,
                update = function() client:update() end,
                pollInto = function() client:pollInto(payload) end,
                sendEvent = function() client:sendEvent(ping, 'ping') end,
                flush = function() client:flush() end,
                port = function() return client.port end,
            } do
                assert(refused(call):find('dream.udp.Client: this transport is closed', 1, true), name)
            end

            -- The place is free at once, and the server was never touched.
            local second = udp.client{ schema = schema }
            assert(not server.closed and server.numConnected == 0)
            server:close()
            server:close()
            assert(server.closed and tostring(server) == 'dream.udp.Server(closed)')
            for name, call in {
                update = function() server:update() end,
                pollInto = function() server:pollInto(payload) end,
                broadcast = function() server:broadcast(ping, 'ping') end,
                connectToken = function() server:connectToken(bits64.fromNumber(1)) end,
                peers = function() server:peers() end,
                address = function() return server.address end,
            } do
                assert(refused(call):find('dream.udp.Server: this transport is closed', 1, true), name)
            end
            second:close()
            -- One that was only dropped waits for the collector, which the maximum runs.
            for _ = 1, 10 do udp.client{ schema = schema } end
            ",
        )
        .unwrap();
}

/// `bind` is where the server listens and `address` what its tokens name.
#[test]
fn a_server_binds_its_address_or_the_one_it_is_told() {
    let runtime = Runtime::from_plan(&plan(true)).unwrap();
    runtime.initialize(SCHEMA).unwrap();
    runtime
        .exec(
            r"
            local function server(address, bind)
                return udp.server{ schema = schema, address = address, bind = bind, protocolId = bits64.fromNumber(1) }
            end
            assert(server('127.0.0.1:0').address:match('^127%.0%.0%.1:%d+$'))
            assert(server('192.0.2.1:40000', '127.0.0.1:0').address == '192.0.2.1:40000')
            -- An address this machine does not have, another family, and no address at all.
            assert(not pcall(server, '192.0.2.1:40000'))
            assert(not pcall(server, '127.0.0.1:0', '[::1]:0'))
            local ok, err = pcall(server, '127.0.0.1:0', 'here')
            assert(not ok and tostring(err):find('udp.server.bind', 1, true), err)
            ",
        )
        .unwrap();
}
