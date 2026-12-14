//! `@dream/tls` over real loopback sockets with a test PKI made per run: verified TLS 1.3 and
//! 1.2 handshakes in both directions, ALPN and SNI, identity independent of the endpoint, every
//! way verification must fail closed, configuration errors, the TCP stream handed over whole,
//! clean close against truncation, buffered plaintext and backpressure under the poller,
//! handshake deadlines and broken peers, the platform store, an independent rustls peer, and
//! which key exchange groups are agreed and refused.

use std::io::{Read, Write};
use std::sync::{Arc, OnceLock};

use rustls::pki_types::pem::PemObject;

use l3i::Runtime;
use l3i::extension::{RuntimePlan, RuntimePolicy};
use l3i::tcp::{CONNECT_CAPABILITY, LISTEN_CAPABILITY, TcpExtension};
use l3i::tls::TlsExtension;
use rcgen::{
    BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair, KeyUsagePurpose,
    date_time_ymd,
};

/// One leaf: its certificate (or chain) and key, PEM.
#[derive(Clone)]
pub struct Leaf {
    pub chain: String,
    pub key: String,
}

pub struct Pki {
    pub ca: String,
    pub ca_der: Vec<u8>,
    /// test.local, localhost, 127.0.0.1 and ::1.
    pub leaf: Leaf,
    /// The same names, another key: a rotated certificate.
    pub rotated: Leaf,
    pub expired: Leaf,
    pub future: Leaf,
    /// Signed by a CA nobody trusts.
    pub stranger: Leaf,
    /// Signed by an intermediate: `chain` holds leaf and intermediate, `alone` only the leaf.
    pub chained: Leaf,
    pub alone: Leaf,
}

fn ca(name: &str) -> (CertificateParams, KeyPair, String, Vec<u8>) {
    let key = KeyPair::generate().unwrap();
    let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.distinguished_name.push(DnType::CommonName, name);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign, KeyUsagePurpose::DigitalSignature];
    let cert = params.self_signed(&key).unwrap();
    (params, key, cert.pem(), cert.der().to_vec())
}

fn leaf(issuer: &Issuer<'_, KeyPair>, valid: Option<(i32, i32)>) -> Leaf {
    let key = KeyPair::generate().unwrap();
    let names = vec!["test.local".to_owned(), "localhost".to_owned(), "127.0.0.1".to_owned(), "::1".to_owned()];
    let mut params = CertificateParams::new(names).unwrap();
    params.distinguished_name.push(DnType::CommonName, "test.local");
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    if let Some((from, to)) = valid {
        params.not_before = date_time_ymd(from, 1, 1);
        params.not_after = date_time_ymd(to, 1, 1);
    }
    Leaf { chain: params.signed_by(&key, issuer).unwrap().pem(), key: key.serialize_pem() }
}

/// rustls's provider as it comes, for the plain rustls peers.
pub fn plain_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::aws_lc_rs::default_provider())
}

type Group = &'static dyn rustls::crypto::SupportedKxGroup;

/// rustls's provider offering only `groups`, in that order.
fn plain_provider_with(groups: &[Group]) -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::CryptoProvider {
        kx_groups: groups.to_vec(),
        ..rustls::crypto::aws_lc_rs::default_provider()
    })
}

pub fn pki() -> &'static Pki {
    static PKI: OnceLock<Pki> = OnceLock::new();
    PKI.get_or_init(|| {
        let (params, key, ca_pem, ca_der) = ca("l3i test CA");
        let issuer = Issuer::new(params, key);
        let (other_params, other_key, _, _) = ca("l3i stranger CA");
        let stranger_issuer = Issuer::new(other_params, other_key);
        let inter_key = KeyPair::generate().unwrap();
        let mut inter_params = CertificateParams::new(Vec::<String>::new()).unwrap();
        inter_params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
        inter_params.distinguished_name.push(DnType::CommonName, "l3i test intermediate");
        inter_params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::DigitalSignature];
        let inter_pem = inter_params.signed_by(&inter_key, &issuer).unwrap().pem();
        let inter_issuer = Issuer::new(inter_params, inter_key);
        let alone = leaf(&inter_issuer, None);
        Pki {
            ca: ca_pem,
            ca_der,
            leaf: leaf(&issuer, None),
            rotated: leaf(&issuer, None),
            expired: leaf(&issuer, Some((2000, 2001))),
            future: leaf(&issuer, Some((2100, 2101))),
            stranger: leaf(&stranger_issuer, None),
            chained: Leaf { chain: format!("{}{inter_pem}", alone.chain), key: alone.key.clone() },
            alone,
        }
    })
}

/// Script helpers: a connected pair, both handshakes driven through one poller, and a transfer.
pub const HELPERS: &str = r"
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

function connectedPair(options)
    local listener = assert(tcp.listen('127.0.0.1:0', options))
    local raw = assert(tcp.connect(listener.localAddress))
    local accepted = acceptOne(listener)
    assert(settle(raw) == true)
    return raw, accepted, listener
end

function serverConfig(leaf, extra)
    local options = { certChain = leaf.chain, privateKey = leaf.key }
    for k, v in extra or {} do options[k] = v end
    return assert(tls.serverConfig(options))
end

function trusting(extra)
    local options = { roots = { PKI.ca }, platform = false }
    for k, v in extra or {} do options[k] = v end
    return assert(tls.clientConfig(options))
end

-- Both handshakes through one poller: (clientDone, clientMessage, clientKind, serverDone, serverMessage, serverKind).
function handshakeBoth(client, server)
    local poller = tcp.poller()
    assert(poller:watch(client, 1, 'readwrite'))
    assert(poller:watch(server, 2, 'readwrite'))
    local result = { client = {}, server = {} }
    local function step(side, stream, token)
        local r = result[side]
        if r.done or r.kind then return end
        local ok, message, kind = stream:handshake()
        if ok then
            r.done = true
            -- An open session with room is always writable: stop asking.
            poller:modify(token, 'read')
        elseif ok == nil then
            r.message, r.kind = message, kind
        end
    end
    for _ = 1, 800 do
        step('client', client, 1)
        step('server', server, 2)
        local c, s = result.client, result.server
        if (c.done or c.kind) and (s.done or s.kind) then break end
        poller:wait(25)
        while poller:next() do end
    end
    poller:close()
    local c, s = result.client, result.server
    return c.done == true, c.message, c.kind, s.done == true, s.message, s.kind
end

function secured(leaf, clientOptions, serverExtra, clientConfigExtra)
    local raw, accepted, listener = connectedPair()
    local options = { serverName = 'test.local', config = trusting(clientConfigExtra) }
    for k, v in clientOptions or {} do options[k] = v end
    local client = assert(tls.client(raw, options))
    local server = assert(tls.server(accepted, serverConfig(leaf or PKI.leaf, serverExtra)))
    return client, server, listener, raw, accepted
end

-- Sends payload from one stream to another through a poller; returns what arrived.
function transfer(from, to, payload)
    local poller = tcp.poller()
    assert(poller:watch(from, 1, 'write'))
    assert(poller:watch(to, 2, 'read'))
    local sent, parts, got, flushed = 0, {}, 0, false
    local scratch = buffer.create(65536)
    for _ = 1, 100000 do
        if sent < #payload then
            local n, m, k = from:write(payload, sent)
            if n then sent += n else assert(k == 'wouldBlock', m) end
        elseif not flushed then
            local f, m = from:flush()
            assert(f ~= nil, m)
            if f then flushed = true poller:modify(1, 'read') end
        end
        while true do
            local n, m, k = to:readInto(scratch)
            if n == nil then assert(k == 'wouldBlock', m) break end
            assert(n > 0, 'end of stream mid-transfer')
            table.insert(parts, buffer.readstring(scratch, 0, n))
            got += n
        end
        if got == #payload and flushed then break end
        poller:wait(25)
        while poller:next() do end
    end
    poller:close()
    return table.concat(parts)
end

function readToEnd(stream)
    local poller = tcp.poller()
    assert(poller:watch(stream, 1, 'read'))
    local parts, scratch = {}, buffer.create(4096)
    for _ = 1, 400 do
        local n, m, k = stream:readInto(scratch)
        if n == 0 then poller:close() return table.concat(parts) end
        if n then table.insert(parts, buffer.readstring(scratch, 0, n))
        elseif k ~= 'wouldBlock' then poller:close() return nil, m, k
        else poller:wait(25) while poller:next() do end end
    end
    error('no end of stream')
end

function flushAll(stream)
    for _ = 1, 400 do
        local f, m, k = stream:flush()
        if f then return true end
        if f == nil then return nil, m, k end
        local poller = tcp.poller() poller:watch(stream, 1, 'write') poller:wait(25) poller:close()
    end
    error('never flushed')
end
";

pub fn runtime() -> Runtime {
    let policy = RuntimePolicy::new()
        .compat_global("@dream/tcp", "tcp")
        .compat_global("@dream/tls", "tls")
        .capability(LISTEN_CAPABILITY)
        .capability(CONNECT_CAPABILITY);
    let plan = RuntimePlan::builder()
        .policy(policy)
        .extension(TcpExtension::default())
        .extension(TlsExtension::default())
        .finalize()
        .unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let pki = pki();
    let lua_leaf = |leaf: &Leaf| format!("{{ chain = [==[{}]==], key = [==[{}]==] }}", leaf.chain, leaf.key);
    runtime
        .initialize(&format!(
            "PKI = {{ ca = [==[{}]==], leaf = {}, rotated = {}, expired = {}, future = {}, stranger = {}, chained = {}, alone = {} }}",
            pki.ca,
            lua_leaf(&pki.leaf),
            lua_leaf(&pki.rotated),
            lua_leaf(&pki.expired),
            lua_leaf(&pki.future),
            lua_leaf(&pki.stranger),
            lua_leaf(&pki.chained),
            lua_leaf(&pki.alone)
        ))
        .unwrap();
    runtime.initialize(HELPERS).unwrap();
    runtime
}

#[test]
fn the_extension_requires_tcp_and_widens_its_watchable_handles() {
    let plan = RuntimePlan::builder()
        .extension(TcpExtension::default())
        .extension(TlsExtension::default())
        .finalize()
        .unwrap();
    let definitions = plan.type_definitions();
    assert!(definitions.contains("declare extern type dream_tls_Stream with"), "{definitions}");
    assert!(
        definitions
            .contains("export type dream_tcp_Watchable = dream_tcp_Listener | dream_tcp_Stream | dream_tls_Stream")
    );
    let error = RuntimePlan::builder().extension(TlsExtension::default()).finalize().err().unwrap().to_string();
    assert!(error.contains("dream.tcp"), "{error}");
}

#[test]
fn a_verified_tls13_session_carries_bytes_both_ways_and_closes_cleanly() {
    runtime()
        .exec(
            r"
            local client, server, listener = secured(PKI.leaf, { alpn = { 'h2', 'http/1.1' } }, { alpn = { 'http/1.1' } })
            assert(client.state == 'handshaking' and client.handshaking)
            local cDone, cMessage, cKind, sDone, sMessage, sKind = handshakeBoth(client, server)
            assert(cDone and sDone, tostring(cMessage) .. ' / ' .. tostring(sMessage))
            assert(client.state == 'open' and server.state == 'open')
            assert(client.protocolVersion == '1.3' and server.protocolVersion == '1.3')
            assert(client.alpn == 'http/1.1' and server.alpn == 'http/1.1')
            assert(type(client.cipherSuite) == 'string' and client.cipherSuite:find('TLS13'), client.cipherSuite)
            -- The identity checked is the name given; the server sees it as SNI.
            assert(client.serverName == 'test.local' and server.serverName == 'test.local')
            assert(client.peerAddress == listener.localAddress)
            assert(client:handshake() == true)
            local payload = string.rep('\0binary\255payload', 70000)
            assert(transfer(client, server, payload) == payload, 'client to server')
            local reply = string.rep('reply\0', 1000)
            assert(transfer(server, client, reply) == reply, 'server to client')
            -- close_notify is a clean end of stream, and the other direction stays open.
            local refused, why = pcall(client.shutdown, client, 'read')
            assert(not refused and why:find('only %pwrite%p'), why)
            assert(client:shutdown('write') ~= nil)
            assert(flushAll(client))
            assert(readToEnd(server) == '')
            assert(server:readInto(buffer.create(4)) == 0, 'end of stream stays 0')
            local late = 'after the half-close'
            assert(transfer(server, client, late) == late)
            local n, m, k = client:write('more')
            assert(n == nil and k == 'brokenPipe', m)
            assert(server:shutdown('write') ~= nil and flushAll(server))
            assert(readToEnd(client) == '')
            client:close() client:close() server:close() listener:close()
            assert(client.closed and client.state == 'closed')
            local ok, err = pcall(client.readInto, client, buffer.create(1)) assert(not ok and err:find('closed'), err)
            ",
        )
        .unwrap();
}

#[test]
fn tls12_ip_identities_and_rotated_configs_verify() {
    runtime()
        .exec(
            r"
            -- TLS 1.2 when the server allows only it.
            local client, server = secured(PKI.leaf, nil, { versions = { '1.2' } })
            assert(handshakeBoth(client, server))
            assert(client.protocolVersion == '1.2' and server.protocolVersion == '1.2')
            assert(transfer(client, server, 'twelve') == 'twelve')
            client:close() server:close()
            -- An IP identity matches an IP SAN, whatever address the socket used.
            for _, identity in { '127.0.0.1', '::1', '[::1]' } do
                local c, s = secured(PKI.leaf, { serverName = identity })
                local done, message = handshakeBoth(c, s)
                assert(done, identity .. ': ' .. tostring(message))
                c:close() s:close()
            end
            -- New configs serve new sessions with the new certificate; both verify.
            local first = serverConfig(PKI.leaf)
            local second = serverConfig(PKI.rotated)
            for _, config in { first, second } do
                local raw, accepted = connectedPair()
                local c = assert(tls.client(raw, { serverName = 'localhost', config = trusting() }))
                local s = assert(tls.server(accepted, config))
                assert(handshakeBoth(c, s))
                c:close() s:close()
            end
            ",
        )
        .unwrap();
}

#[test]
fn verification_fails_closed_for_every_bad_certificate() {
    runtime()
        .exec(
            r"
            local cases = {
                { leaf = PKI.leaf, name = 'wrong.test', kind = 'certificateNameMismatch' },
                { leaf = PKI.leaf, name = '10.0.0.1', kind = 'certificateNameMismatch' },
                { leaf = PKI.expired, name = 'test.local', kind = 'certificateExpired' },
                { leaf = PKI.future, name = 'test.local', kind = 'certificateNotYetValid' },
                { leaf = PKI.stranger, name = 'test.local', kind = 'certificateUntrusted' },
                { leaf = PKI.alone, name = 'test.local', kind = 'certificateUntrusted' },
            }
            for _, case in cases do
                local client, server, listener, raw = secured(case.leaf, { serverName = case.name })
                local cDone, cMessage, cKind, sDone, sMessage, sKind = handshakeBoth(client, server)
                assert(not cDone and cKind == case.kind, `{case.name}: {tostring(cKind)} {tostring(cMessage)}`)
                -- The server hears the client's alert; nobody continues in plaintext.
                assert(not sDone and (sKind == 'tlsAlert' or sKind == 'connectionAborted' or sKind == 'connectionReset'), tostring(sKind) .. ' ' .. tostring(sMessage))
                assert(client.state == 'failed')
                local n, again, sameKind = client:readInto(buffer.create(8))
                assert(n == nil and sameKind == case.kind and again == cMessage, 'the failure persists')
                n, again, sameKind = client:write('x')
                assert(n == nil and sameKind == case.kind)
                local ok, err = pcall(function() tcp.poller():watch(client, 1, 'read') end)
                assert(not ok and err:find('closed or failed'), err)
                client:close() server:close() listener:close()
            end
            -- A chain with its intermediate verifies.
            local client, server = secured(PKI.chained)
            assert(handshakeBoth(client, server))
            client:close() server:close()
            -- ALPN with no protocol in common: the server refuses.
            local c, s = secured(PKI.leaf, { alpn = { 'http/1.1' } }, { alpn = { 'h2' } })
            local cDone, _, cKind, sDone, _, sKind = handshakeBoth(c, s)
            assert(not cDone and not sDone and sKind == 'noApplicationProtocol' and cKind == 'tlsAlert', tostring(sKind) .. ' ' .. tostring(cKind))
            ",
        )
        .unwrap();
}

#[test]
fn configurations_refuse_bad_input() {
    runtime()
        .exec(
            r"
            local config, message, kind = tls.serverConfig({ certChain = PKI.leaf.chain, privateKey = PKI.rotated.key })
            assert(config == nil and kind == 'keyMismatch', message)
            config, message, kind = tls.serverConfig({ certChain = '-----BEGIN CERTIFICATE-----\nnot base64!\n-----END CERTIFICATE-----\n', privateKey = PKI.leaf.key })
            assert(config == nil and kind == 'invalidCertificate', message)
            config, message, kind = tls.serverConfig({ certChain = PKI.leaf.chain, privateKey = 'not a key at all' })
            assert(config == nil and kind == 'invalidKey', message)
            assert(not message:find('not a key at all', 1, true), 'key bytes never appear in messages')
            config, message, kind = tls.serverConfig({ certChain = buffer.fromstring('garbage der'), privateKey = PKI.leaf.key })
            assert(config == nil, 'a DER certificate that does not parse is refused')
            config, message, kind = tls.clientConfig({ roots = { 'definitely not a certificate' }, platform = false })
            assert(config == nil and kind == 'invalidCertificate', message)
            for _, case in {
                { function() tls.serverConfig({ certChain = {}, privateKey = PKI.leaf.key }) end, 'certChain is empty' },
                { function() tls.serverConfig({ certChain = PKI.leaf.chain }) end, [[missing required option 'privateKey']] },
                { function() tls.serverConfig({ certChain = PKI.leaf.chain, privateKey = PKI.leaf.key, ocsp = 1 }) end, [[unknown option 'ocsp']] },
                { function() tls.serverConfig({ certChain = PKI.leaf.chain, privateKey = PKI.leaf.key, versions = { '1.1' } }) end, [[only '1.2' and '1.3']] },
                { function() tls.clientConfig({ platform = false }) end, 'needs roots' },
                { function() tls.clientConfig({ alpn = { '' } }) end, '1 to 255 bytes' },
                { function() tls.clientConfig({ insecure = true }) end, [[unknown option 'insecure']] },
            } do
                local ok, err = pcall(case[1])
                assert(not ok and string.find(err, case[2], 1, true), err)
            end
            ",
        )
        .unwrap();
}

#[test]
fn der_roots_and_bad_client_arguments() {
    let runtime = runtime();
    let der = pki().ca_der.iter().fold(String::new(), |mut text, byte| {
        use std::fmt::Write as _;
        let _ = write!(text, "\\x{byte:02x}");
        text
    });
    runtime
        .exec(&format!(
            r"
            local config = assert(tls.clientConfig({{ roots = {{ buffer.fromstring('{der}') }}, platform = false }}))
            local raw, accepted = connectedPair()
            local c = assert(tls.client(raw, {{ serverName = 'test.local', config = config }}))
            local s = assert(tls.server(accepted, serverConfig(PKI.leaf)))
            assert(handshakeBoth(c, s))
            c:close() s:close()
            local raw2, accepted2 = connectedPair()
            for _, case in {{
                {{ function() tls.client(raw2, {{}}) end, [[missing required option 'serverName']] }},
                {{ function() tls.client(raw2, {{ serverName = 'bad name!' }}) end, 'serverName' }},
                {{ function() tls.client(raw2, {{ serverName = 'test.local', bufferLimit = 10 }}) end, 'bufferLimit must be in' }},
                {{ function() tls.client(raw2, {{ serverName = 'test.local', handshakeTimeoutMs = 0 }}) end, 'handshakeTimeoutMs must be in' }},
                {{ function() tls.client(raw2, {{ serverName = 'test.local', skipVerify = true }}) end, [[unknown option 'skipVerify']] }},
                {{ function() tls.client({{}}, {{ serverName = 'test.local' }}) end, 'dream.tcp.Stream' }},
                {{ function() tls.server(accepted2, {{}}) end, 'dream.tls.ServerConfig' }},
            }} do
                local ok, err = pcall(case[1])
                assert(not ok and string.find(err, case[2], 1, true), err)
            end
            -- A refused call leaves the TCP stream usable.
            assert(raw2.state == 'connected')
            raw2:close() accepted2:close()
            "
        ))
        .unwrap();
}

#[test]
fn the_tcp_stream_is_handed_over_whole() {
    let runtime = runtime();
    runtime
        .exec(
            r"
            local raw, accepted, listener = connectedPair({ maxStreams = 4 })
            -- Not while watched, not while connecting.
            local poller = tcp.poller()
            assert(poller:watch(raw, 1, 'read'))
            local ok, err = pcall(tls.client, raw, { serverName = 'test.local', config = trusting() })
            assert(not ok and err:find('unwatch it'), err)
            poller:unwatch(1)
            local pending = assert(tcp.connect(listener.localAddress))
            ok, err = pcall(tls.client, pending, { serverName = 'test.local', config = trusting() })
            assert(not ok and err:find('finishConnect'), err)
            pending:close()
            assert(listener.streams == 1)
            S.client = assert(tls.client(raw, { serverName = 'test.local', config = trusting() }))
            S.server = assert(tls.server(accepted, serverConfig(PKI.leaf)))
            assert(raw.state == 'consumed' and accepted.state == 'consumed' and not raw.closed)
            for _, call in {
                function() raw:readInto(buffer.create(1)) end,
                function() raw:write('x') end,
                function() raw:shutdown('both') end,
                function() raw:finishConnect() end,
                function() poller:watch(raw, 2, 'read') end,
                function() tls.client(raw, { serverName = 'test.local', config = trusting() }) end,
                function() tls.server(accepted, serverConfig(PKI.leaf)) end,
            } do
                local ok2, err2 = pcall(call)
                assert(not ok2 and (err2:find('handed over') or err2:find('already handed over')), err2)
            end
            -- Closing the old handles does nothing to the session's socket.
            raw:close() accepted:close()
            assert(listener.streams == 1, 'the session carries the accepted stream in the count')
            poller:close()
            S.listenerHeld = listener
            raw, accepted = nil, nil
            ",
        )
        .unwrap();
    runtime.collect_garbage();
    runtime
        .exec(
            r"
            assert(handshakeBoth(S.client, S.server))
            assert(transfer(S.client, S.server, 'still connected') == 'still connected')
            S.server:close() S.server:close()
            assert(S.listenerHeld.streams == 0, 'released exactly once')
            S.client:close()
            ",
        )
        .unwrap();
}

#[test]
fn an_end_without_close_notify_is_truncation_not_end_of_stream() {
    runtime()
        .exec(
            r"
            local client, server = secured()
            assert(handshakeBoth(client, server))
            assert(transfer(server, client, 'partial') == 'partial')
            local watcher = tcp.poller()
            assert(watcher:watch(client, 7, 'read'))
            server:close() -- the socket closes with no close_notify
            local data, message, kind
            for _ = 1, 100 do
                data, message, kind = client:readInto(buffer.create(64))
                if kind ~= 'wouldBlock' then break end
                watcher:wait(50)
            end
            assert(data == nil and kind == 'truncated', tostring(kind) .. ' ' .. tostring(message))
            assert(client.state == 'failed')
            local n, _, again = client:readInto(buffer.create(4))
            assert(n == nil and again == 'truncated')
            -- The failure shut the socket but kept it, and its watch, until close: the token
            -- the script holds is still valid, and the failure is reported, not hidden.
            assert(watcher:wait(0) == 1 and watcher:next() == 7)
            watcher:unwatch(7)
            client:close()
            assert(client.state == 'closed' and client.closed)
            assert(client.failureKind == 'truncated' and client.failure:find('close_notify'), client.failure)
            watcher:close()
            ",
        )
        .unwrap();
}

#[test]
fn buffered_plaintext_stays_readable_and_backpressure_is_bounded() {
    runtime()
        .exec(
            r"
            local client, server = secured(nil, { bufferLimit = 16384 })
            assert(handshakeBoth(client, server))
            -- Three records arrive; a tiny read leaves decrypted bytes inside the session.
            for _ = 1, 3 do assert(server:write(string.rep('r', 10000)) == 10000) end
            assert(flushAll(server))
            local poller = tcp.poller()
            assert(poller:watch(client, 1, 'read'))
            -- The records may wait out Nagle's algorithm on the server's side; poll until they come.
            local tiny = buffer.create(16)
            local n
            for _ = 1, 100 do
                n = client:readInto(tiny)
                if n then break end
                poller:wait(50)
            end
            assert(n == 16)
            -- The OS may have nothing new; the session's plaintext keeps the stream readable.
            assert(poller:wait(0) == 1 and poller:next() == 1)
            local total = 16
            while total < 30000 do
                local got, m, k = client:readInto(buffer.create(65536))
                if got then total += got else assert(k == 'wouldBlock', m) poller:wait(100) end
            end
            assert(total == 30000)
            local got, _, k = client:readInto(buffer.create(10))
            assert(got == nil and k == 'wouldBlock')
            assert(poller:wait(0) == 0, 'drained')
            -- Nothing is read on the other side: writes fill the socket, then the 16 KiB cap.
            local sent, chunk = 0, string.rep('w', 65536)
            local function fill()
                for _ = 1, 10000 do
                    local accepted, m, kind = client:write(chunk)
                    if accepted == nil then assert(kind == 'wouldBlock' and m:find('send buffer is full'), m) return end
                    sent += accepted
                    assert(sent < 64 * 1024 * 1024, sent)
                end
                error('the 16 KiB cap never refused a write')
            end
            poller:modify(1, 'write')
            -- The kernel can still move bytes on to the peer after a write is refused (macOS grows
            -- loopback buffers as they fill), and then the stream is writable again, rightly: a
            -- flush makes progress. Fill again until it has no room left.
            local full = false
            for _ = 1, 200 do
                fill()
                if client:flush() == false and client.wantsWrite and poller:wait(0) == 0 then
                    full = true
                    break
                end
            end
            assert(full, 'not writable while the socket is full and the session buffer at its cap')
            -- Draining the peer lets everything through, exactly once.
            local received, scratch = 0, buffer.create(65536)
            local watcher = tcp.poller() assert(watcher:watch(server, 1, 'read'))
            while received < sent do
                local count, m, kind = server:readInto(scratch)
                if count then received += count else assert(kind == 'wouldBlock', m) client:flush() watcher:wait(25) end
            end
            assert(received == sent)
            assert(flushAll(client))
            watcher:close() poller:close() client:close() server:close()
            ",
        )
        .unwrap();
}

#[test]
fn broken_peers_and_deadlines_end_handshakes() {
    runtime()
        .exec(
            r"
            -- A peer that never answers: the deadline is reported by the poller and ends it.
            local raw, accepted = connectedPair()
            local client = assert(tls.client(raw, { serverName = 'test.local', config = trusting(), handshakeTimeoutMs = 120 }))
            assert(client:handshake() == false)
            local poller = tcp.poller()
            assert(poller:watch(client, 1, 'read'))
            local started = os.clock()
            assert(poller:wait(1000) == 1)
            local ok, message, kind = client:handshake()
            assert(ok == nil and kind == 'timedOut', message)
            accepted:close() poller:close()
            -- A peer that hangs up mid-handshake.
            raw, accepted = connectedPair()
            client = assert(tls.client(raw, { serverName = 'test.local', config = trusting() }))
            assert(client:handshake() == false)
            accepted:close()
            local done, why, what
            for _ = 1, 100 do
                done, why, what = client:handshake()
                if done ~= false then break end
                local p = tcp.poller() p:watch(client, 1, 'read') p:wait(25) p:close()
            end
            assert(done == nil and (what == 'connectionAborted' or what == 'connectionReset'), tostring(what) .. ' ' .. tostring(why))
            -- A peer that speaks something else.
            raw, accepted = connectedPair()
            client = assert(tls.client(raw, { serverName = 'test.local', config = trusting() }))
            assert(client:handshake() == false)
            assert(accepted:write('HTTP/1.1 400 Bad Request\r\n\r\n') > 0)
            for _ = 1, 100 do
                done, why, what = client:handshake()
                if done ~= false then break end
                local p = tcp.poller() p:watch(client, 1, 'read') p:wait(25) p:close()
            end
            assert(done == nil and what == 'tlsProtocol', tostring(what) .. ' ' .. tostring(why))
            accepted:close()
            ",
        )
        .unwrap();
}

#[test]
fn the_platform_store_is_used_by_default_and_fails_closed() {
    runtime()
        .exec(
            r"
            -- The test CA is in no platform store: untrusted, or the store itself is unusable.
            local raw, accepted = connectedPair()
            local client, message, kind = tls.client(raw, { serverName = 'test.local' })
            if client == nil then
                assert(kind == 'trustStoreUnavailable', message)
            else
                local server = assert(tls.server(accepted, serverConfig(PKI.leaf)))
                local done, why, what = handshakeBoth(client, server)
                assert(not done and what == 'certificateUntrusted', tostring(what) .. ' ' .. tostring(why))
                server:close()
            end
            -- The platform store with the test CA added.
            local config, cmessage, ckind = tls.clientConfig({ roots = PKI.ca })
            if config == nil then
                assert(ckind == 'trustStoreUnavailable', cmessage)
            else
                local raw2, accepted2 = connectedPair()
                local c = assert(tls.client(raw2, { serverName = 'test.local', config = config }))
                local s = assert(tls.server(accepted2, serverConfig(PKI.leaf)))
                local done, why = handshakeBoth(c, s)
                assert(done, why)
            end
            ",
        )
        .unwrap();
}

/// A plain rustls server config for the test leaf whose provider offers only `groups`.
fn plain_server_config(groups: &[Group]) -> Arc<rustls::ServerConfig> {
    let pki = pki();
    let chain: Vec<_> =
        rustls::pki_types::CertificateDer::pem_slice_iter(pki.leaf.chain.as_bytes()).map(Result::unwrap).collect();
    let key = rustls::pki_types::PrivateKeyDer::from_pem_slice(pki.leaf.key.as_bytes()).unwrap();
    Arc::new(
        rustls::ServerConfig::builder_with_provider(plain_provider_with(groups))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(chain, key)
            .unwrap(),
    )
}

/// A plain rustls client speaking only `version` and offering only `groups`, in that order: the
/// key exchange the handshake agreed, or why it failed. It then waits for the server to close, so
/// its Finished is read.
fn plain_client_handshake(
    address: &str,
    version: &'static rustls::SupportedProtocolVersion,
    groups: &[Group],
) -> Result<rustls::NamedGroup, String> {
    let mut roots = rustls::RootCertStore::empty();
    roots.add(rustls::pki_types::CertificateDer::from_pem_slice(pki().ca.as_bytes()).unwrap()).unwrap();
    let config = rustls::ClientConfig::builder_with_provider(plain_provider_with(groups))
        .with_protocol_versions(&[version])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let name = rustls::pki_types::ServerName::try_from("test.local").unwrap();
    let mut connection = rustls::ClientConnection::new(Arc::new(config), name).unwrap();
    let mut socket = std::net::TcpStream::connect(address).unwrap();
    socket.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
    let result = loop {
        if !connection.is_handshaking() {
            break Ok(connection.negotiated_key_exchange_group().unwrap().name());
        }
        if let Err(error) = connection.complete_io(&mut socket) {
            break Err(format!("{error:?}"));
        }
    };
    let mut rest = [0u8; 4096];
    while matches!(socket.read(&mut rest), Ok(read) if read > 0) {}
    result
}

/// An independent peer: rustls's own blocking stream on a host thread serves the Luau client.
/// Every server here prefers plain X25519, which the Luau client never offers, so each agrees the
/// best group the client does offer.
#[test]
fn a_plain_rustls_server_and_the_luau_client_agree() {
    use rustls::NamedGroup;
    use rustls::crypto::aws_lc_rs::kx_group::{SECP256R1, SECP384R1, SECP384R1MLKEM1024, X25519, X25519MLKEM768};
    plain_server_agrees(&[X25519, X25519MLKEM768, SECP384R1], NamedGroup::X25519MLKEM768);
    plain_server_agrees(&[X25519, SECP384R1MLKEM1024, SECP384R1], NamedGroup::secp384r1MLKEM1024);
    plain_server_agrees(&[X25519, SECP256R1, SECP384R1], NamedGroup::secp384r1);
}

/// A plain rustls server offering `groups` exchanges a message with the Luau client over `agreed`.
fn plain_server_agrees(groups: &[Group], agreed: rustls::NamedGroup) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let config = plain_server_config(groups);
    let peer = std::thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        let connection = rustls::ServerConnection::new(config).unwrap();
        let mut stream = rustls::StreamOwned::new(connection, socket);
        let mut request = [0u8; 5];
        stream.read_exact(&mut request).unwrap();
        assert_eq!(stream.conn.negotiated_key_exchange_group().unwrap().name(), agreed);
        stream.write_all(b"pong:").unwrap();
        stream.write_all(&request).unwrap();
        stream.conn.send_close_notify();
        stream.flush().unwrap();
    });
    runtime()
        .exec(&format!(
            r"
            local raw = assert(tcp.connect('{address}'))
            assert(settle(raw) == true)
            local client = assert(tls.client(raw, {{ serverName = 'localhost', config = trusting() }}))
            local poller = tcp.poller()
            assert(poller:watch(client, 1, 'readwrite'))
            while true do
                local done, message = client:handshake()
                assert(done ~= nil, message)
                if done then break end
                poller:wait(100)
            end
            poller:modify(1, 'read')
            assert(client:write('ping!') == 5 and client:flush())
            poller:close()
            assert(readToEnd(client) == 'pong:ping!')
            client:close()
            "
        ))
        .unwrap();
    peer.join().unwrap();
}

/// Key exchange is a post-quantum hybrid or P-384, both ways: a Luau client refuses a server with
/// neither, and a Luau server moves a client that prefers X25519 to the best group they share, or
/// refuses one that shares none. TLS 1.2 has no hybrids, so there it is P-384.
#[test]
fn key_exchange_is_a_hybrid_or_p384() {
    use rustls::NamedGroup;
    use rustls::crypto::aws_lc_rs::kx_group::{SECP256R1, SECP384R1, SECP384R1MLKEM1024, X25519, X25519MLKEM768};
    use rustls::version::{TLS12, TLS13};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let config = plain_server_config(&[X25519, SECP256R1]);
    let peer = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut connection = rustls::ServerConnection::new(config).unwrap();
        loop {
            if let Err(error) = connection.complete_io(&mut socket) {
                break format!("{error:?}");
            }
        }
    });
    let runtime = runtime();
    runtime
        .exec(&format!(
            r"
            function S.finish(stream)
                local done, why, what
                for _ = 1, 400 do
                    done, why, what = stream:handshake()
                    if done ~= false then break end
                    local p = tcp.poller() p:watch(stream, 1, 'read') p:wait(25) p:close()
                end
                stream:close()
                return done, why, what
            end
            local raw = assert(tcp.connect('{address}'))
            assert(settle(raw) == true)
            local done, why, what = S.finish(assert(tls.client(raw, {{ serverName = 'localhost', config = trusting() }})))
            assert(done == nil and what == 'tlsAlert', tostring(what) .. ' ' .. tostring(why))
            S.LISTENER = assert(tcp.listen('127.0.0.1:0'))
            "
        ))
        .unwrap();
    let refused = peer.join().unwrap();
    assert!(refused.contains("NoKxGroupsInCommon"), "{refused}");
    let address: String = runtime.eval("return S.LISTENER.localAddress").unwrap();
    let serve = "local done, why, what = S.finish(assert(tls.server(acceptOne(S.LISTENER), serverConfig(PKI.leaf)))) \
                 return tostring(done) .. ' ' .. tostring(what) .. ' ' .. tostring(why)";
    let connect = |version, groups: Vec<Group>| {
        let address = address.clone();
        std::thread::spawn(move || plain_client_handshake(&address, version, &groups))
    };
    let agreements: [(_, Vec<Group>, _); 5] = [
        (&TLS13, vec![X25519MLKEM768, X25519, SECP256R1], NamedGroup::X25519MLKEM768),
        (&TLS13, vec![X25519, X25519MLKEM768], NamedGroup::X25519MLKEM768),
        (&TLS13, vec![X25519, SECP384R1MLKEM1024], NamedGroup::secp384r1MLKEM1024),
        (&TLS13, vec![X25519, SECP256R1, SECP384R1], NamedGroup::secp384r1),
        (&TLS12, vec![X25519, SECP256R1, SECP384R1], NamedGroup::secp384r1),
    ];
    for (version, groups, agreed) in agreements {
        let client = connect(version, groups);
        let served: String = runtime.eval(serve).unwrap();
        assert!(served.starts_with("true "), "{version:?} {agreed:?}: {served}");
        assert_eq!(client.join().unwrap(), Ok(agreed), "{version:?}");
    }
    for version in [&TLS13, &TLS12] {
        let client = connect(version, vec![X25519, SECP256R1]);
        let served: String = runtime.eval(serve).unwrap();
        assert!(served.starts_with("nil tlsIncompatible "), "{version:?}: {served}");
        let refused = client.join().unwrap().unwrap_err();
        assert!(refused.contains("AlertReceived(HandshakeFailure)"), "{version:?}: {refused}");
    }
}

/// `requireHybrid` refuses a peer that could only agree P-384, both ways and in TLS 1.2, and a
/// session says which group it agreed.
#[test]
fn a_configuration_can_require_a_hybrid() {
    use rustls::NamedGroup;
    use rustls::crypto::aws_lc_rs::kx_group::{SECP384R1, SECP384R1MLKEM1024, X25519MLKEM768};
    use rustls::version::{TLS12, TLS13};
    let runtime = runtime();
    runtime
        .exec(
            r"
            function S.agree(stream)
                local done, why, what
                for _ = 1, 400 do
                    done, why, what = stream:handshake()
                    if done ~= false then break end
                    local p = tcp.poller() p:watch(stream, 1, 'read') p:wait(25) p:close()
                end
                local group = stream.keyExchangeGroup
                stream:close()
                assert(stream.keyExchangeGroup == nil, 'kept after close')
                return `{done} {group or what}`
            end
            S.LISTENER = assert(tcp.listen('127.0.0.1:0'))
            for _, make in {
                function(versions) return tls.clientConfig({ platform = false, roots = PKI.ca, requireHybrid = true, versions = versions }) end,
                function(versions) return tls.serverConfig({ certChain = PKI.leaf.chain, privateKey = PKI.leaf.key, requireHybrid = true, versions = versions }) end,
            } do
                assert(make(nil) and make({ '1.3' }))
                local ok, err = pcall(make, { '1.2', '1.3' })
                assert(not ok and tostring(err):find('TLS 1.2 has no hybrid groups'), tostring(err))
            end
            ",
        )
        .unwrap();

    // The Luau server.
    let address: String = runtime.eval("return S.LISTENER.localAddress").unwrap();
    let serve = |require: bool| -> String {
        runtime
            .eval(&format!(
                "return S.agree(assert(tls.server(acceptOne(S.LISTENER), assert(tls.serverConfig({{ \
                 certChain = PKI.leaf.chain, privateKey = PKI.leaf.key, requireHybrid = {require} }})))))"
            ))
            .unwrap()
    };
    let connect = |version, groups: Vec<Group>| {
        let address = address.clone();
        std::thread::spawn(move || plain_client_handshake(&address, version, &groups))
    };
    let client = connect(&TLS13, vec![SECP384R1, SECP384R1MLKEM1024]);
    assert_eq!(serve(true), "true secp384r1MLKEM1024");
    assert_eq!(client.join().unwrap(), Ok(NamedGroup::secp384r1MLKEM1024));
    let client = connect(&TLS13, vec![SECP384R1]);
    assert_eq!(serve(false), "true secp384r1");
    assert_eq!(client.join().unwrap(), Ok(NamedGroup::secp384r1));
    for version in [&TLS13, &TLS12] {
        let client = connect(version, vec![SECP384R1]);
        assert_eq!(serve(true), "nil tlsIncompatible", "{version:?}");
        assert!(client.join().unwrap().is_err(), "{version:?}");
    }

    // The Luau client.
    for (groups, agreed) in
        [(vec![X25519MLKEM768, SECP384R1], "true X25519MLKEM768"), (vec![SECP384R1 as Group], "nil tlsAlert")]
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let config = plain_server_config(&groups);
        let peer = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut connection = rustls::ServerConnection::new(config).unwrap();
            while connection.complete_io(&mut socket).is_ok_and(|(read, _)| read > 0) {}
        });
        let connected: String = runtime
            .eval(&format!(
                "local raw = assert(tcp.connect('{address}')) assert(settle(raw) == true) \
                 local config = assert(tls.clientConfig({{ platform = false, roots = PKI.ca, requireHybrid = true }})) \
                 return S.agree(assert(tls.client(raw, {{ serverName = 'localhost', config = config }})))"
            ))
            .unwrap();
        assert_eq!(connected, agreed);
        peer.join().unwrap();
    }
}

/// A write to a peer that has gone fails as an outcome and raises no SIGPIPE, which would
/// kill a host that has not ignored it. The test harness ignores SIGPIPE, so this thread
/// blocks it instead: Linux keeps a blocked signal pending even while it is ignored, so
/// `sigpending` shows whether a send raised one.
#[cfg(target_os = "linux")]
#[test]
fn writes_to_a_vanished_peer_raise_no_sigpipe() {
    fn mask(how: libc::c_int) {
        let mut set = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
        // SAFETY: sigemptyset initializes the set before it is read, and the mask changes only
        // this thread's; a pending SIGPIPE is consumed before the mask is restored.
        unsafe {
            libc::sigemptyset(set.as_mut_ptr());
            libc::sigaddset(set.as_mut_ptr(), libc::SIGPIPE);
            assert_eq!(libc::pthread_sigmask(how, set.as_ptr(), std::ptr::null_mut()), 0);
        }
    }
    fn sigpipe_pending() -> bool {
        let mut set = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
        // SAFETY: sigpending fills the set before sigismember reads it.
        unsafe {
            assert_eq!(libc::sigpending(set.as_mut_ptr()), 0);
            libc::sigismember(set.as_ptr(), libc::SIGPIPE) == 1
        }
    }

    let pki = pki();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let chain: Vec<_> =
        rustls::pki_types::CertificateDer::pem_slice_iter(pki.leaf.chain.as_bytes()).map(Result::unwrap).collect();
    let key = rustls::pki_types::PrivateKeyDer::from_pem_slice(pki.leaf.key.as_bytes()).unwrap();
    let config = Arc::new(
        rustls::ServerConfig::builder_with_provider(plain_provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(chain, key)
            .unwrap(),
    );
    // The peer finishes the handshake, then closes its socket outright: the client's next
    // records draw a reset, and the sends after that fail with EPIPE.
    let peer = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut connection = rustls::ServerConnection::new(config).unwrap();
        while connection.is_handshaking() {
            connection.complete_io(&mut socket).unwrap();
        }
    });
    mask(libc::SIG_BLOCK);
    let result = runtime().exec(&format!(
        r"
        local raw = assert(tcp.connect('{address}'))
        assert(settle(raw) == true)
        local client = assert(tls.client(raw, {{ serverName = 'localhost', config = trusting() }}))
        local poller = tcp.poller()
        assert(poller:watch(client, 1, 'readwrite'))
        while true do
            local done, message = client:handshake()
            assert(done ~= nil, message)
            if done then break end
            poller:wait(100)
        end
        poller:close()
        local idle = tcp.poller()
        local deadline = os.clock() + 10
        local failed
        while not failed and os.clock() < deadline do
            local written, message = client:write(string.rep('x', 1000))
            if written ~= nil then written, message = client:flush() end
            failed = written == nil and message
            idle:wait(10)
        end
        assert(failed, 'writing to the closed peer never failed')
        client:close()
        "
    ));
    let raised = sigpipe_pending();
    if raised {
        // SAFETY: SIGPIPE is pending and blocked, so sigtimedwait takes it at once.
        unsafe {
            let mut set = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
            libc::sigemptyset(set.as_mut_ptr());
            libc::sigaddset(set.as_mut_ptr(), libc::SIGPIPE);
            libc::sigtimedwait(set.as_ptr(), std::ptr::null_mut(), &libc::timespec { tv_sec: 0, tv_nsec: 0 });
        }
    }
    mask(libc::SIG_UNBLOCK);
    peer.join().unwrap();
    result.unwrap();
    assert!(!raised, "a send to the closed peer raised SIGPIPE");
}

/// The process's peak resident memory in KiB (Linux).
fn peak_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?.trim().trim_end_matches(" kB").parse().ok()
}

/// A table repeating one large string costs the script almost nothing; every bound must hold
/// before the native side copies, so a rejected input never costs more than the budget.
#[test]
fn certificate_inputs_are_bounded_before_they_cost_native_memory() {
    let runtime = runtime();
    let before = peak_kib();
    let started = std::time::Instant::now();
    runtime
        .exec(
            r"
            local blob = string.rep('0', 1048576) -- 1 MiB, not PEM: one DER input per entry
            local cases = {
                { function() tls.clientConfig({ roots = table.create(100000, blob), platform = false }) end, '100000 entries, more than 1024' },
                { function() tls.clientConfig({ roots = table.create(1024, blob), platform = false }) end, 'more than 4194304 bytes of certificate input' },
                { function() tls.clientConfig({ roots = blob .. '0', platform = false }) end, 'more than 1048576' },
                { function() tls.serverConfig({ certChain = table.create(16, blob), privateKey = PKI.leaf.key }) end, 'more than 4194304 bytes' },
                { function() tls.serverConfig({ certChain = table.create(17, PKI.leaf.chain), privateKey = PKI.leaf.key }) end, '17 entries, more than 16' },
                -- Counts are checked while one PEM text is read, not after.
                { function() tls.clientConfig({ roots = string.rep(PKI.ca, 1100), platform = false }) end, 'more than 1024 certificates' },
                { function() tls.serverConfig({ certChain = string.rep(PKI.leaf.chain, 17), privateKey = PKI.leaf.key }) end, 'more than 16 certificates' },
                { function() tls.serverConfig({ certChain = PKI.leaf.chain, privateKey = string.rep('k', 65537) }) end, 'more than 65536' },
                { function() tls.clientConfig({ alpn = table.create(17, 'h2') }) end, 'more than 16 protocols' },
                { function() tls.clientConfig({ versions = table.create(5, '1.3') }) end, 'more than 4 entries' },
            }
            for _, case in cases do
                local ok, err = pcall(case[1])
                assert(not ok and string.find(err, case[2], 1, true), err)
            end
            -- At the bounds, inputs still work.
            assert(tls.clientConfig({ roots = string.rep(PKI.ca, 3), platform = false }))
            assert(tls.serverConfig({ certChain = PKI.chained.chain, privateKey = PKI.chained.key, versions = { '1.3', '1.2', '1.3', '1.2' } }))
            ",
        )
        .unwrap();
    assert!(started.elapsed() < std::time::Duration::from_secs(10), "{:?}", started.elapsed());
    if let (Some(before), Some(after)) = (before, peak_kib()) {
        // Copying first would have staged 1 GiB or more; other tests share the process.
        assert!(after.saturating_sub(before) < 512 * 1024, "peak grew by {} KiB", after - before);
    }
}

/// A failed session closes like any other: `closed` afterwards, every call but `close` raises
/// the closed-handle error, its watch goes with it, and why it failed stays readable.
#[test]
fn a_failed_session_closes_like_any_other() {
    runtime()
        .exec(
            r"
            for _, watched in { false, true } do
                local client, server, listener = secured(PKI.leaf, { serverName = 'wrong.test' })
                local poller = tcp.poller()
                if watched then assert(poller:watch(client, 3, 'read')) end
                assert(poller:watch(server, 5, 'read'))
                local done, message, kind
                for _ = 1, 400 do
                    done, message, kind = client:handshake()
                    if server.state == 'handshaking' then server:handshake() end
                    if done == nil then break end
                    poller:wait(25)
                    while poller:next() do end
                end
                poller:unwatch(5)
                assert(done == nil and kind == 'certificateNameMismatch', message)
                assert(client.state == 'failed' and not client.closed)
                assert(client.failureKind == 'certificateNameMismatch' and client.failure == message)
                assert(poller.watching == (if watched then 1 else 0))
                client:close()
                assert(client.state == 'closed' and client.closed)
                assert(client.failureKind == 'certificateNameMismatch' and client.failure == message)
                assert(poller.watching == 0, 'closing released the watch')
                for _, call in {
                    function() client:handshake() end,
                    function() client:readInto(buffer.create(4)) end,
                    function() client:write('x') end,
                    function() client:flush() end,
                    function() client:shutdown('write') end,
                    function() poller:watch(client, 4, 'read') end,
                } do
                    local ok, err = pcall(call)
                    assert(not ok and err:find('closed'), err)
                end
                client:close()
                assert(client.closed)
                -- A session that never failed reports no failure.
                assert(server.failure == nil or server.failureKind ~= nil)
                server:close() listener:close() poller:close()
            end
            local client, server = secured()
            assert(handshakeBoth(client, server))
            assert(client.alpn == nil and client.protocolVersion == '1.3' and client.cipherSuite ~= nil)
            client:close()
            assert(client.closed and client.failure == nil and client.failureKind == nil)
            -- The session state went with close: nothing negotiated is left to report.
            assert(client.protocolVersion == nil and client.cipherSuite == nil and not client.wantsRead and not client.wantsWrite)
            assert(client.serverName == 'test.local')
            server:close()
            ",
        )
        .unwrap();
}

/// A runtime keeps at most its host's maximum of configurations alive, which need no
/// capability. At the maximum a full collection runs first, so configurations a script dropped
/// never count; past it the answer is `limitReached`.
#[test]
fn configurations_are_capped_per_runtime() {
    let pki = pki();
    let policy = RuntimePolicy::new().compat_global("@dream/tls", "tls");
    let plan = RuntimePlan::builder()
        .policy(policy)
        .extension(TcpExtension::default())
        .extension(TlsExtension::default().max_configs(3))
        .finalize()
        .unwrap();
    Runtime::from_plan(&plan)
        .unwrap()
        .exec(&format!(
            r"
            local ca, chain, key = [==[{}]==], [==[{}]==], [==[{}]==]
            local function client() return tls.clientConfig({{ roots = {{ ca }}, platform = false }}) end
            for _ = 1, 50 do assert(client()) end
            local kept = {{ assert(client()), assert(client()), assert(client()) }}
            local config, message, kind = client()
            assert(config == nil and kind == 'limitReached' and string.find(message, '3 configurations', 1, true), message)
            local server, problem, why = tls.serverConfig({{ certChain = chain, privateKey = key }})
            assert(server == nil and why == 'limitReached', problem)
            kept[1] = nil
            assert(tls.serverConfig({{ certChain = chain, privateKey = key }}))
            ",
            pki.ca, pki.leaf.chain, pki.leaf.key
        ))
        .unwrap();
}

/// OpenSSL's own TLS and ML-KEM against L3i's, both ways, for each group L3i offers: every peer
/// here offers that group alone, so a handshake that finishes agreed it.
#[test]
#[ignore = "needs OpenSSL 3.5 or newer on the path; run it on purpose"]
fn openssl_agrees_every_group_both_ways() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let directory = std::env::temp_dir().join(format!("l3i-openssl-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let (chain, key, ca) = (directory.join("chain.pem"), directory.join("key.pem"), directory.join("ca.pem"));
    std::fs::write(&chain, &pki().leaf.chain).unwrap();
    std::fs::write(&key, &pki().leaf.key).unwrap();
    std::fs::write(&ca, &pki().ca).unwrap();
    let runtime = runtime();
    runtime.exec("S.LISTENER = assert(tcp.listen('127.0.0.1:0'))").unwrap();
    let luau: String = runtime.eval("return S.LISTENER.localAddress").unwrap();

    for group in ["X25519MLKEM768", "SecP384r1MLKEM1024", "secp384r1"] {
        let mut server = Command::new("openssl")
            .args(["s_server", "-accept", "127.0.0.1:0", "-naccept", "1", "-rev", "-groups", group])
            .arg("-cert")
            .arg(&chain)
            .arg("-key")
            .arg(&key)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(server.stdout.take().unwrap()).lines();
        let address = lines.find_map(|line| line.unwrap().strip_prefix("ACCEPT ").map(str::to_owned)).unwrap();
        runtime
            .exec(&format!(
                r"
                local raw = assert(tcp.connect('{address}'))
                assert(settle(raw) == true)
                local client = assert(tls.client(raw, {{ serverName = 'localhost', config = trusting() }}))
                local poller = tcp.poller()
                assert(poller:watch(client, 1, 'read'))
                local done, message
                repeat
                    done, message = client:handshake()
                    if done == false then poller:wait(100) end
                until done ~= false
                assert(done, '{group}: ' .. tostring(message))
                assert(client:write('olleh\n') == 6 and client:flush())
                local into, got = buffer.create(64), nil
                repeat
                    got = client:readInto(into)
                    if got == nil then poller:wait(100) end
                until got ~= nil
                assert(buffer.readstring(into, 0, 5) == 'hello', '{group}')
                poller:close()
                client:close()
                "
            ))
            .unwrap();
        let _ = server.kill();
        server.wait().unwrap();

        let client = Command::new("openssl")
            .args(["s_client", "-connect", &luau, "-servername", "test.local", "-verify_return_error", "-brief"])
            .args(["-groups", group, "-CAfile"])
            .arg(&ca)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        runtime
            .exec(&format!(
                r"
                local server = assert(tls.server(acceptOne(S.LISTENER), serverConfig(PKI.leaf)))
                local poller = tcp.poller()
                assert(poller:watch(server, 1, 'read'))
                local done, message
                repeat
                    done, message = server:handshake()
                    if done == false then poller:wait(100) end
                until done ~= false
                assert(done, '{group}: ' .. tostring(message))
                poller:close()
                server:close()
                "
            ))
            .unwrap();
        let said = client.wait_with_output().unwrap();
        let said = format!("{}{}", String::from_utf8_lossy(&said.stdout), String::from_utf8_lossy(&said.stderr));
        assert!(said.contains("Verification: OK") && said.contains(group), "{group}: {said}");
    }
    std::fs::remove_dir_all(&directory).unwrap();
}
