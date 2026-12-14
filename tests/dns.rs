//! `@dream/dns` through Luau: literals, the OS resolver on `localhost`, a deterministic mock
//! resolver for ordering, failures, the bounded queue, cancellation and timeouts racing a slow
//! lookup, one-shot results, the per-runtime request limit, collection, and the capability.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use l3i::Runtime;
use l3i::dns::{DnsExtension, Lookup, LookupError, RESOLVE_CAPABILITY, Resolver, ResolverConfig};
use l3i::extension::{RuntimePlan, RuntimePolicy};
use l3i::runtime::{CallContext, CallKind, Limits, MemoryCategory};

/// Answers from a table; names starting with `slow` wait until the gate opens.
#[derive(Default)]
pub struct Mock {
    pub table: HashMap<&'static str, Result<Vec<SocketAddr>, LookupError>>,
    pub gate: Arc<(Mutex<bool>, Condvar)>,
    pub calls: AtomicUsize,
    /// Lookups that have returned to their worker.
    pub returned: AtomicUsize,
}

impl Mock {
    pub fn open(&self) {
        *self.gate.0.lock().unwrap() = true;
        self.gate.1.notify_all();
    }
}

impl Lookup for Mock {
    fn lookup(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, LookupError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if host.starts_with("slow") {
            let (open, changed) = &*self.gate;
            let mut open = open.lock().unwrap();
            while !*open {
                open = changed.wait(open).unwrap();
            }
        }
        let result = match self.table.get(host) {
            Some(Ok(addresses)) => Ok(addresses.iter().map(|a| SocketAddr::new(a.ip(), port)).collect()),
            Some(Err(error)) => Err(error.clone()),
            None => Err(LookupError::NotFound),
        };
        self.returned.fetch_add(1, Ordering::SeqCst);
        result
    }
}

/// Waits until `count` lookups have returned, then a moment for their workers to record them.
fn until_returned(mock: &Mock, count: usize) {
    let started = Instant::now();
    while mock.returned.load(Ordering::SeqCst) < count {
        assert!(started.elapsed() < Duration::from_secs(5), "the lookup never returned");
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(Duration::from_millis(50));
}

/// The deadline holds at completion, not only when the script looks: a lookup that returns
/// after the deadline, unobserved, is a timeout; one that returns in time stays ready however
/// late the script looks.
#[test]
fn a_late_result_is_a_timeout_even_when_nobody_looked_in_time() {
    let (runtime, mock, _) = mocked(1, 4);
    runtime.exec("S.late = assert(dns.resolve('slow.test', 80, { timeoutMs = 40 }))").unwrap();
    std::thread::sleep(Duration::from_millis(100));
    mock.open();
    until_returned(&mock, 1);
    runtime
        .exec(
            r"
            assert(S.late.status == 'timedOut', S.late.status)
            local none, message, kind = S.late:take()
            assert(none == nil and kind == 'timedOut', message)
            ",
        )
        .unwrap();
    runtime.exec("S.onTime = assert(dns.resolve('multi.test', 80, { timeoutMs = 50 }))").unwrap();
    until_returned(&mock, 2);
    std::thread::sleep(Duration::from_millis(60));
    runtime
        .exec(
            r"
            assert(S.onTime.status == 'ready', S.onTime.status)
            assert(#assert(S.onTime:take()) == 3)
            ",
        )
        .unwrap();
}

/// The same through a poller: the late result is reported, as a timeout.
#[cfg(feature = "tcp")]
#[test]
fn a_late_result_reaches_a_poller_as_a_timeout() {
    let (runtime, mock) = with_poller();
    runtime
        .exec("S.poller = tcp.poller() S.late = assert(dns.resolve('slow.test', 80, { timeoutMs = 40 })) assert(S.poller:watch(S.late, 1, 'read'))")
        .unwrap();
    std::thread::sleep(Duration::from_millis(100));
    mock.open();
    until_returned(&mock, 1);
    runtime
        .exec(
            r"
            assert(S.poller:wait(0) == 1 and S.poller:next() == 1)
            local none, _, kind = S.late:take()
            assert(none == nil and kind == 'timedOut', kind)
            assert(S.poller:wait(0) == 0)
            ",
        )
        .unwrap();
}

fn addresses(list: &[&str]) -> Vec<SocketAddr> {
    list.iter().map(|a| a.parse().unwrap()).collect()
}

pub fn mock() -> Arc<Mock> {
    let mut table = HashMap::new();
    table.insert("multi.test", Ok(addresses(&["[2001:db8::1]:0", "192.0.2.1:0", "[2001:db8::1]:0", "192.0.2.2:0"])));
    table.insert("slow.test", Ok(addresses(&["192.0.2.9:0"])));
    table.insert("empty.test", Ok(Vec::new()));
    table.insert("again.test", Err(LookupError::TemporaryFailure));
    table.insert("weird.test", Err(LookupError::Other("the resolver is confused".to_owned())));
    table.insert("xn--bcher-kva.test", Ok(addresses(&["192.0.2.3:0"])));
    Arc::new(Mock { table, ..Mock::default() })
}

/// A table of the host's: globals are sealed, so scripts keep state across chunks in it.
const HOST_STATE: &str = "S = {}";

fn runtime_over(resolver: Resolver, grants: &[&str], max_requests: u32, limits: Option<Limits>) -> Runtime {
    let mut policy = RuntimePolicy::new().compat_global("@dream/dns", "dns");
    for grant in grants {
        policy = policy.capability(grant);
    }
    if let Some(limits) = limits {
        policy = policy.limits(limits);
    }
    let extension = DnsExtension::new(resolver).max_requests(max_requests).max_lookups(64);
    let plan = RuntimePlan::builder().policy(policy).extension(extension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    runtime.initialize(HOST_STATE).unwrap();
    runtime
}

fn mocked(workers: usize, queue: usize) -> (Runtime, Arc<Mock>, Resolver) {
    let mock = mock();
    let resolver = Resolver::new(ResolverConfig::new(workers, queue), Arc::clone(&mock) as Arc<dyn Lookup>);
    (runtime_over(resolver.clone(), &[RESOLVE_CAPABILITY], 64, None), mock, resolver)
}

fn error_of(runtime: &Runtime, source: &str) -> String {
    runtime.exec(source).unwrap_err().to_string()
}

#[test]
fn the_module_is_typed_and_resolving_needs_its_own_capability() {
    let plan = RuntimePlan::builder().extension(DnsExtension::default()).finalize().unwrap();
    let definitions = plan.type_definitions();
    assert!(definitions.contains("declare extern type dream_dns_Request with"), "{definitions}");
    assert!(definitions.contains("export type dream_dns_ErrorKind ="), "{definitions}");
    let (_, mock, resolver) = mocked(1, 4);
    for grants in [&[][..], &["network.tcp.connect", "network.tcp.listen", "network.transport"][..]] {
        let runtime = runtime_over(resolver.clone(), grants, 64, None);
        let error = error_of(&runtime, "dns.resolve('multi.test', 80)");
        assert!(error.contains("needs the 'network.dns.resolve' capability"), "{error}");
    }
    assert_eq!(mock.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn literals_complete_at_once_and_arguments_are_checked() {
    let (runtime, mock, _) = mocked(1, 4);
    runtime
        .exec(
            r"
            local r = assert(dns.resolve('127.0.0.1', 80))
            assert(r.status == 'ready')
            local list = assert(r:take())
            assert(#list == 1 and list[1] == '127.0.0.1:80')
            assert(r.status == 'consumed')
            local ok, err = pcall(r.take, r) assert(not ok and err:find('already taken'), err)
            assert(assert(dns.resolve('::1', 443)):take()[1] == '[::1]:443')
            assert(assert(dns.resolve('[::1]', 8443)):take()[1] == '[::1]:8443')
            for _, case in {
                { function() dns.resolve('example.test', 0) end, 'port must be in [1, 65535]' },
                { function() dns.resolve('example.test', 65536) end, 'port must be in [1, 65535]' },
                { function() dns.resolve('example.test', 1.5) end, '' },
                { function() dns.resolve('exa\0mple.test', 80) end, 'NUL' },
                { function() dns.resolve(string.rep('a', 64) .. '.test', 80) end, '1 to 63' },
                { function() dns.resolve('example.test:80', 80) end, 'IDNA' },
                { function() dns.resolve('example.test', 80, { timeoutMs = 0 }) end, 'timeoutMs must be in [1, 60000]' },
                { function() dns.resolve('example.test', 80, { maxAddresses = 65 }) end, 'maxAddresses must be in [1, 64]' },
                { function() dns.resolve('example.test', 80, { ttl = 5 }) end, [[unknown option 'ttl']] },
            } do
                local ok, err = pcall(case[1])
                assert(not ok and string.find(err, case[2], 1, true), err)
            end
            ",
        )
        .unwrap();
    assert_eq!(mock.calls.load(Ordering::SeqCst), 0, "literals and refused arguments never reach the resolver");
}

#[test]
fn the_system_resolver_answers_localhost() {
    let runtime = runtime_over(Resolver::system(), &[RESOLVE_CAPABILITY], 64, None);
    runtime
        .exec(
            r"
            local r = assert(dns.resolve('localhost', 8080, { timeoutMs = 10000 }))
            assert(r:wait(10000), r.status)
            local list, message, kind = r:take()
            assert(list, message)
            local loopback = false
            for _, address in list do
                assert(address:match(':8080$'), address)
                if address == '127.0.0.1:8080' or address == '[::1]:8080' then loopback = true end
            end
            assert(loopback, table.concat(list, ' '))
            local missing = assert(dns.resolve('no-such-host.invalid', 80, { timeoutMs = 10000 }))
            missing:wait(10000)
            local none, why, failure = missing:take()
            assert(none == nil and (failure == 'notFound' or failure == 'temporaryFailure' or failure == 'timedOut'), tostring(failure) .. ' ' .. tostring(why))
            ",
        )
        .unwrap();
}

#[test]
fn results_keep_the_resolvers_order_both_families_and_no_duplicates() {
    let (runtime, _, _) = mocked(2, 8);
    runtime
        .exec(
            r"
            local r = assert(dns.resolve('Multi.Test', 443))
            assert(r.host == 'Multi.Test' and r.asciiHost == 'multi.test' and r.port == 443)
            assert(r:wait(5000))
            local list = assert(r:take())
            assert(#list == 3 and list[1] == '[2001:db8::1]:443' and list[2] == '192.0.2.1:443' and list[3] == '192.0.2.2:443', table.concat(list, ' '))
            local cut = assert(dns.resolve('multi.test', 1, { maxAddresses = 1 }))
            cut:wait(5000)
            assert(#assert(cut:take()) == 1)
            local idn = assert(dns.resolve('Bücher.test', 80))
            assert(idn.asciiHost == 'xn--bcher-kva.test' and idn.host == 'Bücher.test')
            idn:wait(5000)
            assert(idn:take()[1] == '192.0.2.3:80')
            for name, expected in { ['empty.test'] = 'notFound', ['nowhere.test'] = 'notFound', ['again.test'] = 'temporaryFailure', ['weird.test'] = 'other' } do
                local failing = assert(dns.resolve(name, 80))
                assert(failing:wait(5000))
                assert(failing.status == 'failed')
                local none, message, kind = failing:take()
                assert(none == nil and kind == expected and message:find(name, 1, true), `{name}: {kind} {message}`)
                local ok, err = pcall(failing.take, failing) assert(not ok and err:find('already taken'))
            end
            ",
        )
        .unwrap();
}

#[test]
fn the_queue_is_bounded_and_cancellation_and_timeouts_race_a_slow_lookup_cleanly() {
    let (runtime, mock, resolver) = mocked(1, 1);
    runtime
        .exec(
            r"
            S.running = assert(dns.resolve('slow.test', 80, { timeoutMs = 60000 }))
            ",
        )
        .unwrap();
    // Wait until the worker holds the slow lookup, so the next one queues behind it.
    let started = Instant::now();
    while mock.calls.load(Ordering::SeqCst) == 0 {
        assert!(started.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
    runtime
        .exec(
            r"
            S.queued = assert(dns.resolve('multi.test', 80))
            local refused, message, kind = dns.resolve('multi.test', 81)
            assert(refused == nil and kind == 'limitReached' and message:find('queued lookups'), message)
            local n, why, k = S.queued:take()
            assert(n == nil and k == 'wouldBlock', why)
            -- Cancelled before it starts: withdrawn from the queue.
            S.queued:cancel()
            assert(S.queued.status == 'cancelled')
            local none, cancelledMessage, cancelled = S.queued:take()
            assert(none == nil and cancelled == 'cancelled', cancelledMessage)
            -- A deadline passes while the request still waits for a worker.
            S.timed = assert(dns.resolve('slow.test', 80, { timeoutMs = 60 }))
            ",
        )
        .unwrap();
    assert_eq!(resolver.load().0, 1, "only the timed request waits; the cancelled one left the queue");
    let started = Instant::now();
    runtime.exec("assert(S.timed:wait(5000) == true) assert(S.timed.status == 'timedOut')").unwrap();
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(40) && waited < Duration::from_secs(2), "{waited:?}");
    runtime
        .exec(
            r"
            local none, message, kind = S.timed:take()
            assert(none == nil and kind == 'timedOut', message)
            assert(message:find('timed out'), message)
            -- Cancelled while its OS call runs: the late result is thrown away.
            S.running:cancel()
            assert(S.running.status == 'cancelled')
            ",
        )
        .unwrap();
    mock.open();
    std::thread::sleep(Duration::from_millis(50));
    runtime
        .exec(
            r"
            assert(S.running.status == 'cancelled', S.running.status)
            local none, _, kind = S.running:take()
            assert(none == nil and kind == 'cancelled')
            ",
        )
        .unwrap();
    assert_eq!(resolver.load(), (0, 1), "one worker started, nothing left queued");
    // The timed-out request left the queue before any worker ran it.
    assert_eq!(mock.calls.load(Ordering::SeqCst), 1);

    // A deadline passes while the OS call runs: the request times out on time, and the result
    // that arrives later is thrown away.
    let (runtime, mock, _) = mocked(1, 1);
    let started = Instant::now();
    runtime
        .exec("S.slow = assert(dns.resolve('slow.test', 80, { timeoutMs = 60 })) assert(S.slow:wait(5000)) assert(S.slow.status == 'timedOut')")
        .unwrap();
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(mock.calls.load(Ordering::SeqCst), 1, "the lookup was running");
    mock.open();
    std::thread::sleep(Duration::from_millis(50));
    runtime
        .exec("assert(S.slow.status == 'timedOut') local n, _, k = S.slow:take() assert(n == nil and k == 'timedOut')")
        .unwrap();
}

#[test]
fn requests_are_limited_per_runtime_and_released_by_take_close_and_collection() {
    let mock = mock();
    mock.open();
    let resolver = Resolver::new(ResolverConfig::new(2, 8), Arc::clone(&mock) as Arc<dyn Lookup>);
    let runtime = runtime_over(resolver.clone(), &[RESOLVE_CAPABILITY], 2, None);
    runtime
        .exec(
            r"
            S.a = assert(dns.resolve('multi.test', 80))
            S.b = assert(dns.resolve('127.0.0.1', 80))
            local refused, message, kind = dns.resolve('multi.test', 82)
            assert(refused == nil and kind == 'limitReached' and message:find('2 requests are open'), message)
            assert(S.b:take())
            S.c = assert(dns.resolve('multi.test', 83))
            S.a:close() S.a:close()
            assert(S.a.closed and S.a.status == 'closed')
            local ok, err = pcall(S.a.take, S.a) assert(not ok and err:find('closed'), err)
            S.d = assert(dns.resolve('multi.test', 84))
            S.c, S.d = nil, nil
            ",
        )
        .unwrap();
    runtime.collect_garbage();
    runtime.exec("S.e = assert(dns.resolve('multi.test', 85)) S.f = assert(dns.resolve('multi.test', 86))").unwrap();
    // A request collected while queued leaves the queue.
    let (gated, gated_mock, gated_resolver) = mocked(1, 4);
    gated.exec("S.hold = assert(dns.resolve('slow.test', 1))").unwrap();
    let started = Instant::now();
    while gated_mock.calls.load(Ordering::SeqCst) == 0 {
        assert!(started.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
    gated.exec("local lost = assert(dns.resolve('multi.test', 2))").unwrap();
    assert_eq!(gated_resolver.load().0, 1);
    gated.collect_garbage();
    assert_eq!(gated_resolver.load().0, 0, "the collected request was withdrawn");
    gated_mock.open();
}

#[test]
fn a_wait_never_outlasts_the_execution_time_limit() {
    let (_, mock, resolver) = mocked(1, 4);
    let limits = Limits { execution_time: Duration::from_millis(60), memory_bytes: 0 };
    let runtime = runtime_over(resolver, &[RESOLVE_CAPABILITY], 64, Some(limits));
    let waiting = runtime
        .load_function(
            "return function() local r = assert(dns.resolve('slow.test', 1, { timeoutMs = 60000 })) while true do r:wait(1000) end end",
        )
        .unwrap();
    let started = Instant::now();
    let error = {
        let _scope = runtime.call_scope(CallContext { id: 1, category: MemoryCategory(0) }, CallKind::ScriptCall);
        waiting.invoke::<(), _>(&runtime.stack(), ()).unwrap_err().to_string()
    };
    assert!(error.contains("execution time limit exceeded"), "{error}");
    assert!(started.elapsed() < Duration::from_millis(900), "{:?}", started.elapsed());
    mock.open();
}

/// A runtime with both `@dream/dns` and `@dream/tcp`, over a gated mock resolver.
#[cfg(feature = "tcp")]
fn with_poller() -> (Runtime, Arc<Mock>) {
    let mock = mock();
    let resolver = Resolver::new(ResolverConfig::new(2, 8), Arc::clone(&mock) as Arc<dyn Lookup>);
    let policy = RuntimePolicy::new()
        .compat_global("@dream/dns", "dns")
        .compat_global("@dream/tcp", "tcp")
        .capability(RESOLVE_CAPABILITY)
        .capability(l3i::tcp::LISTEN_CAPABILITY)
        .capability(l3i::tcp::CONNECT_CAPABILITY);
    let plan = RuntimePlan::builder()
        .policy(policy)
        .extension(l3i::tcp::TcpExtension::default())
        .extension(DnsExtension::new(resolver).max_lookups(64))
        .finalize()
        .unwrap();
    assert!(
        plan.type_definitions()
            .contains("export type dream_tcp_Watchable = dream_tcp_Listener | dream_tcp_Stream | dream_dns_Request")
    );
    let runtime = Runtime::from_plan(&plan).unwrap();
    runtime.initialize(HOST_STATE).unwrap();
    (runtime, mock)
}

/// A completion on a worker ends a poller's wait at once, with no socket involved.
#[cfg(feature = "tcp")]
#[test]
fn a_completion_wakes_a_waiting_poller_promptly() {
    let (runtime, mock) = with_poller();
    runtime
        .exec("S.poller = tcp.poller({ maxWaitMs = 5000 }) S.request = assert(dns.resolve('slow.test', 443)) assert(S.poller:watch(S.request, 7, 'read'))")
        .unwrap();
    let opener = {
        let mock = Arc::clone(&mock);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            mock.open();
        })
    };
    let started = Instant::now();
    runtime
        .exec(
            r"
            assert(S.poller:wait(0) == 0, 'nothing is ready before the lookup returns')
            assert(S.poller:wait(4000) == 1)
            local token, readable, writable, closed = S.poller:next()
            assert(token == 7 and readable and not writable and not closed)
            assert(S.poller:next() == nil)
            -- Level-triggered: still ready until taken, then never again.
            assert(S.poller:wait(0) == 1 and S.poller:next() == 7)
            local list = assert(S.request:take())
            assert(list[1] == '192.0.2.9:443')
            assert(S.poller:wait(0) == 0)
            S.poller:unwatch(7)
            ",
        )
        .unwrap();
    let woke = started.elapsed();
    opener.join().unwrap();
    assert!(woke >= Duration::from_millis(60) && woke < Duration::from_millis(1500), "{woke:?}");
}

#[cfg(feature = "tcp")]
#[test]
fn completions_deadlines_sockets_and_tokens_share_one_poller() {
    let (runtime, mock) = with_poller();
    runtime
        .exec(
            r"
            local poller = tcp.poller()
            -- Completed before it is watched: reported by the first wait.
            local literal = assert(dns.resolve('127.0.0.1', 80))
            assert(poller:watch(literal, 1, 'read'))
            assert(poller:wait(0) == 1 and poller:next() == 1)
            -- Taken, it is never reported again, so the waits below really wait.
            assert(literal:take())
            assert(poller:wait(0) == 0)
            -- A deadline with no event at all: reported on time.
            local late = assert(dns.resolve('slow.test', 80, { timeoutMs = 80 }))
            assert(poller:watch(late, 2, 'read'))
            local started = os.clock()
            local seen = {}
            while not seen[2] do
                poller:wait(1000)
                while true do
                    local token = poller:next()
                    if not token then break end
                    seen[token] = true
                end
            end
            local none, message, kind = late:take()
            assert(none == nil and kind == 'timedOut', message)
            -- Requests and sockets in the same wait.
            local listener = assert(tcp.listen('127.0.0.1:0'))
            assert(poller:watch(listener, 3, 'read'))
            local client = assert(tcp.connect(listener.localAddress))
            local ready = assert(dns.resolve('multi.test', 80))
            assert(poller:watch(ready, 4, 'read'))
            -- Bounded by wall time, not by a count of waits: the listener stays readable until
            -- its connection is accepted, so it is unwatched once seen and the waits that
            -- follow block until the worker answers, however slow the machine.
            local got = {}
            local deadline = os.clock() + 5
            while not (got[3] and got[4]) and os.clock() < deadline do
                poller:wait(200)
                while true do
                    local token = poller:next()
                    if not token then break end
                    if token == 3 and not got[3] then poller:unwatch(3) end
                    got[token] = true
                end
            end
            assert(got[3] and got[4], 'a socket and a request in one poller')
            -- Errors: write interest, a second poller, a taken request.
            for _, case in {
                { function() poller:modify(4, 'write') end, 'only ever readable' },
                { function() tcp.poller():watch(ready, 1, 'read') end, 'already watched' },
                { function() poller:watch(late, 9, 'read') end, 'nothing to wait for' },
            } do
                local ok, err = pcall(case[1])
                assert(not ok and string.find(err, case[2], 1, true), err)
            end
            -- A queued event of an unwatched request never reaches the token's next owner.
            assert(poller:wait(0) >= 1)
            poller:unwatch(4)
            local pending = assert(dns.resolve('slow.test', 81))
            assert(poller:watch(pending, 4, 'read'))
            while true do
                local token = poller:next()
                if not token then break end
                assert(token ~= 4, 'the old watch under token 4 leaked into the new one')
            end
            -- Closing a watched request releases the watch.
            local watching = poller.watching
            pending:close()
            assert(poller.watching == watching - 1)
            client:close() listener:close() poller:close()
            ",
        )
        .unwrap();
    // Collecting a watched request releases its watch too.
    runtime
        .exec("S.collected = tcp.poller() local r = assert(dns.resolve('slow.test', 82)) assert(S.collected:watch(r, 1, 'read'))")
        .unwrap();
    runtime.collect_garbage();
    runtime.exec("assert(S.collected.watching == 0, S.collected.watching)").unwrap();
    mock.open();
}

/// One runtime cannot take a shared resolver's every worker: its lookups that still occupy the
/// pool (here two that timed out while their OS calls run on) count against its own limit,
/// another runtime on the same resolver keeps resolving, and the places come back only when the
/// workers are done.
#[test]
fn a_runtime_holds_only_its_share_of_a_shared_resolver() {
    let mock = mock();
    let resolver = Resolver::new(ResolverConfig::new(4, 8), Arc::clone(&mock) as Arc<dyn Lookup>);
    let plan = |extension: DnsExtension| {
        let policy = RuntimePolicy::new().compat_global("@dream/dns", "dns").capability(RESOLVE_CAPABILITY);
        Runtime::from_plan(&RuntimePlan::builder().policy(policy).extension(extension).finalize().unwrap()).unwrap()
    };
    let greedy = plan(DnsExtension::new(resolver.clone()).max_lookups(2));
    let other = plan(DnsExtension::new(resolver.clone()));
    greedy
        .exec(
            r"
            local first = assert(dns.resolve('slow.test', 80, { timeoutMs = 50 }))
            local second = assert(dns.resolve('slow.test', 81, { timeoutMs = 50 }))
            assert(first:wait(5000) and second:wait(5000))
            assert(first.status == 'timedOut' and second.status == 'timedOut')
            first:close() second:close()
            local refused, message, kind = dns.resolve('multi.test', 82)
            assert(refused == nil and kind == 'limitReached' and message:find('occupy the resolver'), message)
            -- Literals use no worker and never count.
            assert(assert(dns.resolve('127.0.0.1', 83)):take())
            ",
        )
        .unwrap();
    other
        .exec("local r = assert(dns.resolve('multi.test', 84)) assert(r:wait(5000)) assert(#assert(r:take()) == 3)")
        .unwrap();
    mock.open();
    until_returned(&mock, 3);
    greedy.exec("local r = assert(dns.resolve('multi.test', 85)) assert(r:wait(5000)) assert(r:take())").unwrap();
}

/// A wait the deadline cuts short is the time limit even with nothing after it.
#[test]
fn a_wait_the_deadline_cuts_short_fails_the_call_it_ends() {
    let (_, mock, resolver) = mocked(1, 4);
    let limits = Limits { execution_time: Duration::from_millis(60), memory_bytes: 0 };
    let runtime = runtime_over(resolver, &[RESOLVE_CAPABILITY], 64, Some(limits));
    let started = Instant::now();
    let error = runtime.exec("assert(dns.resolve('slow.test', 1, { timeoutMs = 60000 })):wait(1000)").unwrap_err();
    assert!(matches!(error, l3i::Error::ExecutionTimeLimit(_)), "{error:?}");
    assert!(started.elapsed() < Duration::from_millis(900), "{:?}", started.elapsed());
    mock.open();
}
