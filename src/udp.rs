//! The dream-net bridge: extension `dream.udp`, module `@dream/udp`, types `dream.udp.Server`,
//! `dream.udp.Client`, `dream.udp.Schema`.
//!
//! The game transport is runtime infrastructure here, not a feature (raw TCP is the optional
//! `tcp` feature's `dream.tcp`, which shares nothing with it). dream-net, over Más Bandwidth's C
//! netcode and reliable, knows peers, event ids, channels, and bytes; this module owns the
//! Luau-facing shape:
//!
//! - peer, event and channel ids are Luau numbers, exact or an error, never rounded; the
//!   protocol id and client ids are opaque 64-bit patterns (`Bits64`, `@dream/bits64`), compared
//!   with `==`; sizes and counters are plain numbers;
//! - payloads are Luau buffers (or strings on send); `pollInto` copies one received payload
//!   into a caller-owned buffer and `sendEvent` copies out of one before returning, so no Lua
//!   memory is ever retained by the transport;
//! - the transport clock is the plan's: `update()` reads a monotonic clock started with the
//!   bridge, or the clock the host gave `RuntimePlanBuilder::network_clock`, so a script cannot
//!   spoof time;
//! - the server private key never reaches Luau: hosts may push [`Server`] handles, or Luau may
//!   create one with `udp.server` when the runtime policy grants `network.transport`; the same
//!   capability gates client creation;
//! - Luau or its engine host explicitly drives each network phase; dream-net never calls back into
//!   the VM.
//!
//! `pollInto` is deliberately a tuple interface (`kind, peer, a, b, c`) so a frame of events
//! allocates nothing; an engine event layer above turns it into something pleasant.

use std::cell::{Cell, RefCell};
use std::ffi::c_int;
use std::rc::Rc;
use std::time::Instant;

use dream_net::{
    ChannelConfig, ChannelId, Client, ClientConfig, ClientEvent, ClientStatus, Delivery, EventTypeId, OverflowPolicy,
    PeerId, Schema, SchemaBuilder, SendError, ServerConfig, ServerEvent, TransportConfig,
};

use crate::bind::{Call, Return};
use crate::convert::{Bits64, BufferView, BytesView, Exact, NewBuffer, Push};
use crate::direct::field::{DirectField, FieldRead, FieldValue, TypedField};
use crate::error::{Error, Result};
use crate::extension::{Extension, ExtensionDescriptor, InstallContext, TagPolicy};
use crate::options::Options;
use crate::stack::{Scope, ValueView};
use crate::userdata::{Owned, Userdata};
use crate::value::Table;

/// The extension id.
pub const EXTENSION_ID: &str = "dream.udp";
/// The module path.
pub const MODULE: &str = "@dream/udp";
/// The capability that lets scripts create transport objects (`udp.client` and `udp.server`).
pub const TRANSPORT_CAPABILITY: &str = "network.transport";

/// How many servers and clients scripts may have open per runtime unless the host says otherwise.
pub const DEFAULT_MAX_SOCKETS: u32 = 64;
/// The longest a connect token may live, and how long one lives unless the script says. A server
/// remembers every token until it expires, in a table of fixed size, so long-lived ones fill it.
const MAX_TOKEN_SECONDS: i64 = 300;
const DEFAULT_TOKEN_SECONDS: i64 = 60;

/// A monotonic clock the transport reads on `update()`; seconds as f64.
pub type Clock = Rc<dyn Fn() -> f64>;

/// A clock counting seconds since it was created.
pub fn monotonic_clock() -> Clock {
    let start = Instant::now();
    Rc::new(move || start.elapsed().as_secs_f64())
}

// ---------------------------------------------------------------------------------------------
// Ids
// ---------------------------------------------------------------------------------------------

/// `PeerId` as the number scripts see: a 48-bit generation above a 16-bit slot. A number holds it
/// exactly while the generation stays below 2^37 (137 billion connections); past that the push is
/// an error ("cannot be represented exactly"), never a nearby number.
#[inline]
fn peer_to_int(peer: PeerId) -> u64 {
    peer.0
}

/// A peer id from a script: a whole number, never rounded.
#[inline]
fn peer_from_int(value: Exact<u64>) -> PeerId {
    PeerId(value.0)
}

fn event_from_int(value: Exact<i64>) -> Result<EventTypeId> {
    u32::try_from(value.0).map(EventTypeId).map_err(|_| Error::runtime(format!("event id {} is out of range", value.0)))
}

fn send_error(error: SendError) -> Error {
    Error::runtime(format!("dream.udp: {error}"))
}

fn config_error(error: impl std::fmt::Display) -> Error {
    Error::runtime(format!("dream.udp: {error}"))
}

// ---------------------------------------------------------------------------------------------
// Schema
// ---------------------------------------------------------------------------------------------

/// A frozen wire schema (`dream.udp.Schema`).
pub struct UdpSchema(pub Schema);

// SAFETY: plain Rust data (an `Arc`), no Lua references, no Lua API in `Drop`.
unsafe impl Userdata for UdpSchema {
    const NAME: &'static str = "dream.udp.Schema";
}

/// `udp.schema{ version = 1, channels = { {name, delivery, capacity?, overflow?} }, events = {
/// {name, channel, maxPayload, codecVersion?} } }`.
fn build_schema(call: &Call<'_>, options: ValueView<'_>) -> Result<Owned<UdpSchema>> {
    let schema = Options::read(call, options, "udp.schema", |o| {
        let version = o.required::<Exact<i64>>("version")?.0;
        let version = u32::try_from(version).map_err(|_| Error::runtime("udp.schema.version: must fit in 32 bits"))?;
        let mut builder = SchemaBuilder::new(version);
        if let Some(max) = o.optional::<Exact<i64>>("maxMessagesPerPacket")? {
            let max =
                u32::try_from(max.0).map_err(|_| Error::runtime("udp.schema.maxMessagesPerPacket: out of range"))?;
            builder = builder.max_messages_per_packet(max);
        }
        let channels = Table::from_value(o.required::<crate::value::Value>("channels")?)
            .map_err(|_| Error::runtime("udp.schema.channels: expected a table"))?;
        let events = Table::from_value(o.required::<crate::value::Value>("events")?)
            .map_err(|_| Error::runtime("udp.schema.events: expected a table"))?;
        let mut channel_ids: Vec<(String, ChannelId)> = Vec::new();
        o.frame().with_frame(|frame| {
            let channels = channels.push_to(frame)?;
            let count = channels.raw_len();
            for index in 1..=count {
                let entry = channels.raw_get_index(frame, index as i64)?;
                let context = format!("udp.schema.channels[{index}]");
                let config = Options::read(frame, entry, &context, |c| {
                    let name: String = c.required("name")?;
                    let delivery: String = c.required("delivery")?;
                    let mut config = match delivery.as_str() {
                        "reliableOrdered" => ChannelConfig::reliable_ordered(name.clone()),
                        "unreliableUnordered" => ChannelConfig::unreliable_unordered(name.clone()),
                        other => {
                            return Err(Error::runtime(format!(
                                "{context}.delivery: expected 'reliableOrdered' or 'unreliableUnordered', got '{other}'"
                            )));
                        }
                    };
                    if let Some(capacity) = c.optional::<Exact<i64>>("capacity")? {
                        let capacity = u16::try_from(capacity.0)
                            .map_err(|_| Error::runtime(format!("{context}.capacity: out of range")))?;
                        config = config.with_capacity(capacity);
                    }
                    if let Some(overflow) = c.optional::<String>("overflow")? {
                        config = config.with_overflow(match overflow.as_str() {
                            "fail" => OverflowPolicy::Fail,
                            "dropOldest" => OverflowPolicy::DropOldest,
                            "dropNewest" => OverflowPolicy::DropNewest,
                            other => {
                                return Err(Error::runtime(format!(
                                    "{context}.overflow: expected 'fail', 'dropOldest', or 'dropNewest', got '{other}'"
                                )));
                            }
                        });
                    }
                    if let Some(budget) = c.optional::<Exact<i64>>("packetBudget")? {
                        let budget = u32::try_from(budget.0)
                            .map_err(|_| Error::runtime(format!("{context}.packetBudget: out of range")))?;
                        config = config.with_packet_budget(budget);
                    }
                    if let Some(interval) = c.optional::<f64>("resendInterval")? {
                        config = config.with_resend_interval(interval);
                    }
                    Ok((name, config))
                })?;
                let id = builder.channel(config.1).map_err(config_error)?;
                channel_ids.push((config.0, id));
            }
            let events = events.push_to(frame)?;
            let count = events.raw_len();
            for index in 1..=count {
                let entry = events.raw_get_index(frame, index as i64)?;
                let context = format!("udp.schema.events[{index}]");
                Options::read(frame, entry, &context, |e| {
                    let name: String = e.required("name")?;
                    let channel: String = e.required("channel")?;
                    let max_payload = e.required::<Exact<i64>>("maxPayload")?.0;
                    let max_payload = u32::try_from(max_payload)
                        .map_err(|_| Error::runtime(format!("{context}.maxPayload: out of range")))?;
                    let codec = e.optional::<Exact<i64>>("codecVersion")?.map(|codec| codec.0);
                    let Some((_, id)) = channel_ids.iter().find(|(n, _)| *n == channel) else {
                        return Err(Error::runtime(format!("{context}.channel: unknown channel '{channel}'")));
                    };
                    match codec {
                        Some(codec) => {
                            let codec = u32::try_from(codec)
                                .map_err(|_| Error::runtime(format!("{context}.codecVersion: out of range")))?;
                            builder.event_with_codec(name, *id, max_payload, codec).map_err(config_error)
                        }
                        None => builder.event(name, *id, max_payload).map_err(config_error),
                    }
                })?;
            }
            Ok(())
        })?;
        builder.build().map_err(config_error)
    })?;
    Ok(Owned(UdpSchema(schema)))
}

// ---------------------------------------------------------------------------------------------
// Poll results
// ---------------------------------------------------------------------------------------------

/// What `pollInto` returns: `nil` when the queue is empty, else `kind, peer, a, b, c`.
///
/// Peer, event and channel ids are numbers, exact or an error; the client id is a `Bits64`, all 64
/// bits; `size` is a plain number, like every count.
///
/// | kind           | peer | a          | b         | c    |
/// |----------------|------|------------|-----------|------|
/// | `message`      | peer | eventId    | channel   | size |
/// | `connected`    | peer | clientId   |           |      |
/// | `disconnected` | peer | reason     |           |      |
/// | `rejected`     | peer | clientId   | reason    |      |
/// | `connectFailed`| 0    | reason     |           |      |
enum Polled {
    Empty,
    Message { peer: u64, event: i64, channel: i64, size: f64 },
    Connected { peer: u64, client_id: u64 },
    Disconnected { peer: u64, reason: &'static str },
    Rejected { peer: u64, client_id: u64, reason: &'static str },
    ConnectFailed { reason: &'static str },
}

impl Return for Polled {
    fn push_results(self, call: &Call<'_>) -> Result<c_int> {
        match self {
            Polled::Empty => Ok(0),
            Polled::Message { peer, event, channel, size } => {
                "message".push_into(call)?;
                peer.push_into(call)?;
                event.push_into(call)?;
                channel.push_into(call)?;
                size.push_into(call)?;
                Ok(5)
            }
            Polled::Connected { peer, client_id } => {
                "connected".push_into(call)?;
                peer.push_into(call)?;
                Bits64(client_id).push_into(call)?;
                Ok(3)
            }
            Polled::Disconnected { peer, reason } => {
                "disconnected".push_into(call)?;
                peer.push_into(call)?;
                reason.push_into(call)?;
                Ok(3)
            }
            Polled::Rejected { peer, client_id, reason } => {
                "rejected".push_into(call)?;
                peer.push_into(call)?;
                Bits64(client_id).push_into(call)?;
                reason.push_into(call)?;
                Ok(4)
            }
            Polled::ConnectFailed { reason } => {
                "connectFailed".push_into(call)?;
                0u64.push_into(call)?;
                reason.push_into(call)?;
                Ok(3)
            }
        }
    }
}

/// The bytes of a send: a buffer or string with an optional `offset, length` range.
fn payload_range<R>(
    bytes: BytesView<'_>,
    offset: Option<Exact<i64>>,
    length: Option<Exact<i64>>,
    body: impl FnOnce(&[u8]) -> R,
) -> Result<R> {
    let total = bytes.len();
    let offset =
        usize::try_from(offset.map_or(0, |o| o.0)).map_err(|_| Error::runtime("dream.udp: negative payload offset"))?;
    let length = match length {
        Some(length) => usize::try_from(length.0).map_err(|_| Error::runtime("dream.udp: negative payload length"))?,
        None => {
            total.checked_sub(offset).ok_or_else(|| Error::runtime("dream.udp: payload offset exceeds the buffer"))?
        }
    };
    if offset.checked_add(length).is_none_or(|end| end > total) {
        return Err(Error::runtime(format!(
            "dream.udp: payload range {offset}..{} exceeds the {total}-byte buffer",
            offset.saturating_add(length)
        )));
    }
    // SAFETY: `body` is this module's own code handing the range to dream-net, which holds no
    // Lua handle and no other view; nothing writes the buffer while the slice lives.
    let all = unsafe { bytes.bytes_unchecked() };
    Ok(body(&all[offset..offset + length]))
}

// ---------------------------------------------------------------------------------------------
// Sockets
// ---------------------------------------------------------------------------------------------

/// A runtime's count of the sockets its scripts opened. Each holds a descriptor and native memory
/// outside the VM's limit.
#[derive(Clone)]
struct Sockets {
    open: Rc<Cell<u32>>,
    max: u32,
}

impl Sockets {
    /// A place for one more socket. One a script dropped without `close` waits for the collector,
    /// so at the maximum a full collection runs first.
    fn place(&self, call: &Call<'_>, what: &str) -> Result<Place> {
        if self.open.get() >= self.max {
            call.collect_garbage();
        }
        if self.open.get() >= self.max {
            return Err(Error::runtime(format!(
                "{what}: {} servers and clients are open in this runtime, its maximum; close() one",
                self.max
            )));
        }
        self.open.set(self.open.get() + 1);
        Ok(Place(Rc::clone(&self.open)))
    }
}

/// One place in [`Sockets`], given back when its socket closes.
struct Place(Rc<Cell<u32>>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
    }
}

/// A server or client until it is closed, with its place when a script opened it.
struct Socket<T> {
    name: &'static str,
    open: RefCell<Option<(T, Option<Place>)>>,
}

impl<T> Socket<T> {
    fn new(name: &'static str, transport: T, place: Option<Place>) -> Socket<T> {
        Socket { name, open: RefCell::new(Some((transport, place))) }
    }

    /// `body`'s result over the transport, or an error once it is closed.
    fn with<R>(&self, body: impl FnOnce(&mut T) -> R) -> Result<R> {
        self.if_open(body).ok_or_else(|| Error::runtime(format!("{}: this transport is closed", self.name)))
    }

    /// `body`'s result over the transport, or `None` once it is closed.
    fn if_open<R>(&self, body: impl FnOnce(&mut T) -> R) -> Option<R> {
        self.open.borrow_mut().as_mut().map(|(transport, _)| body(transport))
    }

    fn is_closed(&self) -> bool {
        self.open.borrow().is_none()
    }

    /// Drops the transport, which tells its peers and closes its socket.
    fn close(&self) {
        self.open.take();
    }
}

// ---------------------------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------------------------

/// A dream-net server as scripts see it (`dream.udp.Server`). The private key stays in this
/// userdata; Luau can request per-client connect tokens but cannot read or replace the key.
pub struct Server {
    socket: Socket<dream_net::Server>,
    clock: Clock,
    token_issuer: Option<TokenIssuer>,
}

struct TokenIssuer {
    key: dream_net::Key,
    protocol_id: u64,
}

// SAFETY: `dream_net::Server` is plain Rust state with no Lua references; dropping it stops
// the transport without touching the Lua API.
unsafe impl Userdata for Server {
    const NAME: &'static str = "dream.udp.Server";
}

impl Server {
    /// Wraps a server the host created, with the clock its `update()` reads.
    pub fn new(server: dream_net::Server, clock: Clock) -> Server {
        Server { socket: Socket::new(Server::NAME, server, None), clock, token_issuer: None }
    }

    fn new_from_luau(server: dream_net::Server, clock: Clock, token_issuer: TokenIssuer, place: Place) -> Server {
        Server { socket: Socket::new(Server::NAME, server, Some(place)), clock, token_issuer: Some(token_issuer) }
    }

    /// Pushes a server handle onto `scope` (the `dream.udp` extension must be installed).
    pub fn push<'s>(scope: &'s impl Scope, server: dream_net::Server, clock: Clock) -> Result<ValueView<'s>> {
        crate::userdata::push_owned(scope, Server::new(server, clock))
    }

    /// `body`'s result over the wrapped server, for host code; `None` once a script closed it.
    pub fn with<R>(&self, body: impl FnOnce(&mut dream_net::Server) -> R) -> Option<R> {
        self.socket.if_open(body)
    }

    fn poll_into(&self, mut buffer: BufferView<'_>) -> Result<Polled> {
        // SAFETY: dream-net fills the slice and returns; it holds no Lua handle and no other
        // view of the buffer exists in this call, so the slice is the only access while it lives.
        let polled = self.socket.with(|server| server.poll_into(unsafe { buffer.bytes_mut_unchecked() }))?;
        match polled {
            Ok(None) => Ok(Polled::Empty),
            Ok(Some(ServerEvent::Message { peer, event, channel, payload })) => Ok(Polled::Message {
                peer: peer_to_int(peer),
                event: i64::from(event.0),
                channel: i64::from(channel.0),
                size: payload as f64,
            }),
            Ok(Some(ServerEvent::Connected { peer, client_id })) => {
                Ok(Polled::Connected { peer: peer_to_int(peer), client_id })
            }
            Ok(Some(ServerEvent::Disconnected { peer, reason })) => {
                Ok(Polled::Disconnected { peer: peer_to_int(peer), reason: reason.name() })
            }
            Ok(Some(ServerEvent::Rejected { peer, client_id, failure })) => {
                Ok(Polled::Rejected { peer: peer_to_int(peer), client_id, reason: failure.reason().name() })
            }
            Err(too_small) => Err(Error::runtime(format!(
                "dream.udp: pollInto buffer of {} bytes is too small for a {}-byte payload",
                buffer.len(),
                too_small.needed
            ))),
        }
    }

    fn stat(&self, peer: Exact<u64>, pick: impl Fn(&dream_net::ConnectionStats) -> f32) -> Result<Option<f64>> {
        self.socket.with(|server| server.stats(peer_from_int(peer)).map(|stats| f64::from(pick(&stats))))
    }
}

fn counters_table(scope: &impl Scope, counters: &dream_net::Counters) -> Result<Table> {
    let table = Table::new(scope, 0, 16)?;
    let fields: [(&str, u64); 15] = [
        ("packetsSent", counters.packets_sent),
        ("datagramsSent", counters.datagrams_sent),
        ("bytesSent", counters.bytes_sent),
        ("datagramsReceived", counters.datagrams_received),
        ("bytesReceived", counters.bytes_received),
        ("packetsReceived", counters.packets_received),
        ("eventsQueued", counters.events_queued),
        ("eventsSent", counters.events_sent),
        ("eventsResent", counters.events_resent),
        ("eventsReceived", counters.events_received),
        ("eventsDroppedOnSend", counters.events_dropped_on_send),
        ("eventsDroppedOnReceive", counters.events_dropped_on_receive),
        ("duplicateEvents", counters.duplicate_events),
        ("malformedPackets", counters.malformed_packets),
        ("packetsRefused", counters.packets_refused),
    ];
    for (name, value) in fields {
        // Counters are plain numbers: Luau integers compare only for equality, and a counter is
        // something scripts threshold.
        table.set(scope, name, &(value as f64))?;
    }
    Ok(table)
}

fn memory_table(scope: &impl Scope, usage: &dream_net::MemoryUsage) -> Result<Table> {
    let table = Table::new(scope, 0, 5)?;
    table.set(scope, "connection", &(usage.connection as f64))?;
    table.set(scope, "reliable", &(usage.reliable as f64))?;
    table.set(scope, "send", &(usage.send as f64))?;
    table.set(scope, "receive", &(usage.receive as f64))?;
    table.set(scope, "total", &(usage.total() as f64))?;
    Ok(table)
}

// ---------------------------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------------------------

/// A dream-net client as scripts see it (`dream.udp.Client`).
pub struct UdpClient {
    socket: Socket<Client>,
    clock: Clock,
}

// SAFETY: as `Server`.
unsafe impl Userdata for UdpClient {
    const NAME: &'static str = "dream.udp.Client";
}

impl UdpClient {
    pub fn new(client: Client, clock: Clock) -> UdpClient {
        UdpClient { socket: Socket::new(UdpClient::NAME, client, None), clock }
    }

    pub fn push<'s>(scope: &'s impl Scope, client: Client, clock: Clock) -> Result<ValueView<'s>> {
        crate::userdata::push_owned(scope, UdpClient::new(client, clock))
    }

    /// As [`Server::with`].
    pub fn with<R>(&self, body: impl FnOnce(&mut Client) -> R) -> Option<R> {
        self.socket.if_open(body)
    }

    fn poll_into(&self, mut buffer: BufferView<'_>) -> Result<Polled> {
        // SAFETY: as the server's `poll_into`.
        let polled = self.socket.with(|client| client.poll_into(unsafe { buffer.bytes_mut_unchecked() }))?;
        match polled {
            Ok(None) => Ok(Polled::Empty),
            Ok(Some(ClientEvent::Message { event, channel, payload })) => Ok(Polled::Message {
                peer: 0,
                event: i64::from(event.0),
                channel: i64::from(channel.0),
                size: payload as f64,
            }),
            Ok(Some(ClientEvent::Connected)) => Ok(Polled::Connected { peer: 0, client_id: 0 }),
            Ok(Some(ClientEvent::Disconnected { reason })) => {
                Ok(Polled::Disconnected { peer: 0, reason: reason.name() })
            }
            Ok(Some(ClientEvent::ConnectFailed { reason, .. })) => Ok(Polled::ConnectFailed { reason: reason.name() }),
            Err(too_small) => Err(Error::runtime(format!(
                "dream.udp: pollInto buffer of {} bytes is too small for a {}-byte payload",
                buffer.len(),
                too_small.needed
            ))),
        }
    }

    fn stat(&self, pick: impl Fn(&dream_net::ConnectionStats) -> f32) -> FieldValue {
        match self.socket.if_open(|client| client.stats()).flatten() {
            Some(stats) => FieldValue::Number(f64::from(pick(&stats))),
            None => FieldValue::Nil,
        }
    }

    fn status_name(&self) -> &'static str {
        match self.socket.if_open(|client| client.status()) {
            None => "closed",
            Some(ClientStatus::Disconnected) => "disconnected",
            Some(ClientStatus::Connecting) => "connecting",
            Some(ClientStatus::Handshaking) => "handshaking",
            Some(ClientStatus::Connected) => "connected",
        }
    }
}

macro_rules! client_stat_field {
    ($name:ident, $field:ident) => {
        struct $name;
        impl DirectField<UdpClient> for $name {
            fn get(client: &UdpClient) -> FieldValue {
                client.stat(|stats| stats.$field)
            }
        }
    };
}

client_stat_field!(RttField, rtt);
client_stat_field!(JitterField, jitter);
client_stat_field!(PacketLossField, packet_loss);
client_stat_field!(SentKbpsField, sent_kbps);
client_stat_field!(ReceivedKbpsField, received_kbps);
client_stat_field!(AckedKbpsField, acked_kbps);

struct ConnectedField;
impl TypedField<UdpClient> for ConnectedField {
    const READ: FieldRead<UdpClient> =
        FieldRead::Boolean(|client| client.socket.if_open(|client| client.status()) == Some(ClientStatus::Connected));
}

// ---------------------------------------------------------------------------------------------
// The extension
// ---------------------------------------------------------------------------------------------

/// The `dream.udp` extension: in every runtime plan, added by the planner (the id is reserved).
pub struct UdpExtension {
    clock: Clock,
    max_sockets: u32,
}

impl UdpExtension {
    /// With a monotonic clock started now.
    pub fn new() -> Self {
        UdpExtension::with_clock(monotonic_clock())
    }

    /// With the plan's clock (`RuntimePlanBuilder::network_clock`).
    pub(crate) fn with_clock(clock: Clock) -> Self {
        UdpExtension { clock, max_sockets: DEFAULT_MAX_SOCKETS }
    }

    /// With the plan's maximum (`RuntimePlanBuilder::max_udp_sockets`).
    pub(crate) fn max_sockets(mut self, max: u32) -> Self {
        self.max_sockets = max;
        self
    }
}

impl Default for UdpExtension {
    fn default() -> Self {
        Self::new()
    }
}

impl Extension for UdpExtension {
    fn id(&self) -> &'static str {
        EXTENSION_ID
    }

    fn describe(&self, d: &mut ExtensionDescriptor) -> Result<()> {
        describe_schema(d);
        describe_server(d);
        describe_client(d);
        d.module(MODULE)
            .doc("dream-net transport: schemas, clients, and capability-gated servers.")
            .function("schema", build_schema).signature("(options: { version: number, maxMessagesPerPacket: number?, channels: { { [string]: any } }, events: { { [string]: any } } }) -> dream_udp_Schema")
            .constant(
                "CONNECT_TOKEN_BYTES",
                crate::source::CompileConstant::Number(dream_net::CONNECT_TOKEN_BYTES as f64),
            )
            .constant(
                "MAX_EVENT_PAYLOAD",
                crate::source::CompileConstant::Number(f64::from(dream_net::schema::MAX_EVENT_PAYLOAD)),
            )
            .constant("MAX_CHANNELS", crate::source::CompileConstant::Number(dream_net::schema::MAX_CHANNELS as f64));
        d.module(MODULE)
            .installed("client")
            .signature("(options: { schema: dream_udp_Schema, bind: string? }) -> dream_udp_Client")
            .doc("A transport client; needs the network.transport capability at call time.");
        d.module(MODULE)
            .installed("server")
            .signature("(options: { schema: dream_udp_Schema, address: string, bind: string?, protocolId: Bits64, maxClients: number? }) -> dream_udp_Server")
            .doc("A transport server; needs network.transport. Its private key stays native; use connectToken() to mint client tokens.");
        d.optional_capability(TRANSPORT_CAPABILITY);
        d.memory_category("dream.udp");
        Ok(())
    }

    /// `udp.client{}` and `udp.server{}` depend on runtime capabilities, so their declared members bind here.
    fn install(&self, cx: &mut InstallContext<'_>) -> Result<()> {
        let transport_allowed = cx.has_capability(TRANSPORT_CAPABILITY)?;
        let sockets = Sockets { open: Rc::new(Cell::new(0)), max: self.max_sockets };
        let (clock, shared) = (Rc::clone(&self.clock), sockets.clone());
        cx.module(MODULE)?.function("client", move |call: &Call, options: ValueView| -> Result<Owned<UdpClient>> {
            if !transport_allowed {
                return Err(Error::denied("dream.udp.client", TRANSPORT_CAPABILITY));
            }
            let (bind, schema) = Options::read(call, options, "udp.client", |o| {
                let bind: Option<String> = o.optional("bind")?;
                let schema: crate::value::Value = o.required("schema")?;
                let schema = o.frame().with_frame(|frame| {
                    let view = schema.push_to(frame)?;
                    crate::userdata::check_receiver::<UdpSchema>(view)
                        .map(|s| s.0.clone())
                        .map_err(|_| Error::runtime("udp.client.schema: expected a dream.udp.Schema"))
                })?;
                Ok((bind.unwrap_or_else(|| "0.0.0.0:0".to_owned()), schema))
            })?;
            let bind_address = bind.parse().map_err(|e| Error::runtime(format!("udp.client.bind: {e}")))?;
            let config = ClientConfig { bind_address, transport: TransportConfig::default() };
            let place = shared.place(call, "dream.udp.client")?;
            let client = Client::new(config, schema, clock()).map_err(config_error)?;
            let socket = Socket::new(UdpClient::NAME, client, Some(place));
            Ok(Owned(UdpClient { socket, clock: Rc::clone(&clock) }))
        })?;
        let clock = Rc::clone(&self.clock);
        cx.module(MODULE)?.function("server", move |call: &Call, options: ValueView| -> Result<Owned<Server>> {
            if !transport_allowed {
                return Err(Error::denied("dream.udp.server", TRANSPORT_CAPABILITY));
            }
            let (address, bind, protocol_id, max_clients, schema) = Options::read(call, options, "udp.server", |o| {
                let address: String = o.required("address")?;
                let bind: Option<String> = o.optional("bind")?;
                let protocol_id = o.required::<Bits64>("protocolId")?.0;
                let max_clients = o.optional::<Exact<i64>>("maxClients")?.map_or(Ok(4_usize), |n| {
                    usize::try_from(n.0).map_err(|_| Error::runtime("udp.server.maxClients: out of range"))
                })?;
                if !(1..=256).contains(&max_clients) {
                    return Err(Error::runtime("udp.server.maxClients: expected an integer in [1, 256]"));
                }
                let schema: crate::value::Value = o.required("schema")?;
                let schema = o.frame().with_frame(|frame| {
                    let view = schema.push_to(frame)?;
                    crate::userdata::check_receiver::<UdpSchema>(view)
                        .map(|s| s.0.clone())
                        .map_err(|_| Error::runtime("udp.server.schema: expected a dream.udp.Schema"))
                })?;
                Ok((address, bind, protocol_id, max_clients, schema))
            })?;
            let address = address.parse().map_err(|e| Error::runtime(format!("udp.server.address: {e}")))?;
            let bind_address = bind
                .map(|bind| bind.parse().map_err(|e| Error::runtime(format!("udp.server.bind: {e}"))))
                .transpose()?;
            let place = sockets.place(call, "dream.udp.server")?;
            let key = dream_net::generate_key();
            let config = ServerConfig {
                public_address: address,
                bind_address,
                protocol_id,
                max_clients,
                transport: TransportConfig::default(),
            };
            // dream-net refuses tokens expiring within the server's maximum token lifetime of its
            // start, so a token minted before a restart on the same key cannot open a second
            // session. This key is generated here and dies with the server, so no earlier token
            // can decrypt under it: the floor would only refuse a script's first tokens (a
            // 30-second token minted in the start second, with the default maximum of 30).
            // The smallest maximum keeps the floor out of the way.
            let server =
                dream_net::Server::with_max_token_lifetime(config, &key, schema, clock(), 1).map_err(config_error)?;
            Ok(Owned(Server::new_from_luau(server, Rc::clone(&clock), TokenIssuer { key, protocol_id }, place)))
        })?;
        Ok(())
    }
}

fn describe_schema(d: &mut ExtensionDescriptor) {
    let mut schema = d.userdata::<UdpSchema>("dream.udp.Schema");
    schema.tag(TagPolicy::Never).doc("A frozen wire schema: channels, events, fingerprint.");
    schema.getter("version", |s: &UdpSchema| i64::from(s.0.schema_version())).signature("number");
    schema.getter("fingerprint", |s: &UdpSchema| s.0.fingerprint().to_string()).signature("string");
    schema.getter("eventCount", |s: &UdpSchema| s.0.events().len() as i64).signature("number");
    schema.getter("channelCount", |s: &UdpSchema| s.0.channels().len() as i64).signature("number");
    schema
        .method("eventId", |s: &UdpSchema, name: &str| s.0.event_id(name).map(|id| id.0))
        .signature("(self, name: string): number?");
    schema
        .method("channelId", |s: &UdpSchema, name: &str| s.0.channel_id(name).map(|id| id.0))
        .signature("(self, name: string): number?");
    schema
        .method("eventName", |s: &UdpSchema, id: Exact<i64>| -> Option<String> {
            u32::try_from(id.0).ok().and_then(|id| s.0.event(EventTypeId(id))).map(|e| e.name.clone())
        })
        .signature("(self, id: number): string?");
    schema
        .method("channelName", |s: &UdpSchema, id: Exact<i64>| -> Option<String> {
            u8::try_from(id.0).ok().and_then(|id| s.0.channel(ChannelId(id))).map(|c| c.name().to_owned())
        })
        .signature("(self, id: number): string?");
    schema
        .method("maxPayload", |s: &UdpSchema, id: Exact<i64>| -> Option<u32> {
            u32::try_from(id.0).ok().and_then(|id| s.0.event(EventTypeId(id))).map(|e| e.max_payload)
        })
        .signature("(self, eventId: number): number?");
    schema
        .method("fingerprintHalves", |s: &UdpSchema| {
            let (hi, lo) = s.0.fingerprint().halves();
            (Bits64(hi), Bits64(lo))
        })
        .signature("(self): (Bits64, Bits64)");
    schema.metamethod("__tostring", |s: &UdpSchema| {
        format!("dream.udp.Schema(v{}, {})", s.0.schema_version(), s.0.fingerprint())
    });
}

// One declaration per member reads best as one list, however long.
#[allow(clippy::too_many_lines)]
fn describe_server(d: &mut ExtensionDescriptor) {
    let mut server = d.userdata::<Server>("dream.udp.Server");
    server.tag(TagPolicy::Preferred).doc("The host's transport server; created in Rust, the private key stays there.");
    server
        .method("update", |server: &Server| {
            let now = (server.clock)();
            server.socket.with(|server| server.update(now))
        })
        .signature("(self)");
    server
        .method(
            "connectToken",
            |server: &Server, client_id: Bits64, expires_in: Option<Exact<i64>>, timeout: Option<Exact<i64>>| {
                let issuer = server.token_issuer.as_ref().ok_or_else(|| {
                    Error::runtime("dream.udp.Server.connectToken: this host-created server has no token issuer")
                })?;
                let expires_in = expires_in.map_or(DEFAULT_TOKEN_SECONDS, |n| n.0);
                let timeout = timeout.map_or(30, |n| n.0);
                if !(1..=MAX_TOKEN_SECONDS).contains(&expires_in) {
                    return Err(Error::runtime(format!(
                        "dream.udp.Server.connectToken expiresInSeconds must be in [1, {MAX_TOKEN_SECONDS}]"
                    )));
                }
                if !(1..=300).contains(&timeout) {
                    return Err(Error::runtime("dream.udp.Server.connectToken timeoutSeconds must be in [1, 300]"));
                }
                let address = server.socket.with(|server| server.address())?;
                let user_data = [0; dream_net::USER_DATA_BYTES];
                let token = dream_net::generate_connect_token(
                    &[address],
                    &[address],
                    expires_in as i32,
                    timeout as i32,
                    client_id.0,
                    issuer.protocol_id,
                    &issuer.key,
                    &user_data,
                )
                .map_err(config_error)?;
                Ok(NewBuffer(token.to_vec()))
            },
        )
        .signature("(self, clientId: Bits64, expiresInSeconds: number?, timeoutSeconds: number?): buffer")
        .doc("Mints an authenticated connect token, for a player to connect with within expiresInSeconds: 60 unless given, 300 at most. It holds the session's keys, so send it to that player alone, over an encrypted connection. The server's private key is never returned.");
    server
        .method("pollInto", |server: &Server, buffer: BufferView| server.poll_into(buffer))
        .signature("(self, buffer: buffer): (string?, number, ...any)");
    server
        .method(
            "sendEvent",
            |server: &Server,
             peer: Exact<u64>,
             event: Exact<i64>,
             payload: BytesView,
             offset: Option<Exact<i64>>,
             length: Option<Exact<i64>>| {
                let event = event_from_int(event)?;
                let send = |server: &mut dream_net::Server| {
                    payload_range(payload, offset, length, |bytes| server.send(peer_from_int(peer), event, bytes))
                };
                server.socket.with(send)??.map_err(send_error)
            },
        )
        .signature("(self, peer: number, eventId: number, payload: buffer | string, offset: number?, length: number?)");
    server
        .method(
            "broadcast",
            |server: &Server,
             event: Exact<i64>,
             payload: BytesView,
             offset: Option<Exact<i64>>,
             length: Option<Exact<i64>>| {
                let event = event_from_int(event)?;
                let send = |server: &mut dream_net::Server| {
                    payload_range(payload, offset, length, |bytes| server.broadcast(event, bytes))
                };
                server.socket.with(send)??.map_err(send_error)
            },
        )
        .signature("(self, eventId: number, payload: buffer | string, offset: number?, length: number?): number");
    server
        .method(
            "broadcastExcept",
            |server: &Server,
             peer: Exact<u64>,
             event: Exact<i64>,
             payload: BytesView,
             offset: Option<Exact<i64>>,
             length: Option<Exact<i64>>| {
                let event = event_from_int(event)?;
                let send = |server: &mut dream_net::Server| {
                    payload_range(payload, offset, length, |bytes| {
                        server.broadcast_except(Some(peer_from_int(peer)), event, bytes)
                    })
                };
                server.socket.with(send)??.map_err(send_error)
            },
        )
        .signature(
            "(self, peer: number, eventId: number, payload: buffer | string, offset: number?, length: number?): number",
        );
    server.method("flush", |server: &Server| server.socket.with(dream_net::Server::flush)).signature("(self)");
    server
        .method("disconnect", |server: &Server, peer: Exact<u64>| {
            server.socket.with(|server| server.disconnect(peer_from_int(peer)))
        })
        .signature("(self, peer: number)");
    server
        .method("disconnectAll", |server: &Server| server.socket.with(dream_net::Server::disconnect_all))
        .signature("(self)");
    server
        .method("close", |server: &Server| server.socket.close())
        .signature("(self)")
        .doc("Disconnects every client and closes the socket now instead of when the server is collected. Any other method then raises. Closing twice does nothing.");
    server.getter("closed", |server: &Server| server.socket.is_closed()).signature("boolean");
    server
        .method("peers", |server: &Server, call: &Call| {
            let peers: Vec<PeerId> = server.socket.with(|server| server.peers().collect())?;
            let table = Table::new(call, peers.len(), 0)?;
            call.with_frame(|frame| {
                let view = table.push_to(frame)?;
                for (index, peer) in peers.iter().enumerate() {
                    peer_to_int(*peer).push_into(frame)?;
                    view.raw_set_index(frame, (index + 1) as i64)?;
                }
                Ok(())
            })?;
            Ok::<Table, Error>(table)
        })
        .signature("(self): { number }");
    server
        .method("clientId", |server: &Server, peer: Exact<u64>| {
            server.socket.with(|server| server.client_id(peer_from_int(peer)).map(Bits64))
        })
        .signature("(self, peer: number): Bits64?");
    server
        .method("clientAddress", |server: &Server, peer: Exact<u64>| {
            server.socket.with(|server| server.client_address(peer_from_int(peer)).map(|a| a.to_string()))
        })
        .signature("(self, peer: number): string?");
    server
        .method("peerRtt", |server: &Server, peer: Exact<u64>| server.stat(peer, |s| s.rtt))
        .signature("(self, peer: number): number?");
    server
        .method("peerJitter", |server: &Server, peer: Exact<u64>| server.stat(peer, |s| s.jitter))
        .signature("(self, peer: number): number?");
    server
        .method("peerPacketLoss", |server: &Server, peer: Exact<u64>| server.stat(peer, |s| s.packet_loss))
        .signature("(self, peer: number): number?");
    server
        .method("peerSentKbps", |server: &Server, peer: Exact<u64>| server.stat(peer, |s| s.sent_kbps))
        .signature("(self, peer: number): number?");
    server
        .method("peerReceivedKbps", |server: &Server, peer: Exact<u64>| server.stat(peer, |s| s.received_kbps))
        .signature("(self, peer: number): number?");
    server
        .method("peerAckedKbps", |server: &Server, peer: Exact<u64>| server.stat(peer, |s| s.acked_kbps))
        .signature("(self, peer: number): number?");
    server
        .method("counters", |server: &Server, call: &Call, peer: Exact<u64>| -> Result<Option<Table>> {
            match server.socket.with(|server| server.counters(peer_from_int(peer)))? {
                Some(counters) => counters_table(call, &counters).map(Some),
                None => Ok(None),
            }
        })
        .signature("(self, peer: number): { [string]: number }?");
    server
        .method("memoryUsage", |server: &Server, call: &Call| {
            memory_table(call, &server.socket.with(|server| server.memory_usage())?)
        })
        .signature("(self): { [string]: number }");
    server
        .getter("numConnected", |server: &Server| server.socket.with(|server| server.num_connected() as i64))
        .signature("number");
    server
        .getter("maxClients", |server: &Server| server.socket.with(|server| server.max_clients() as i64))
        .signature("number");
    server
        .getter("address", |server: &Server| server.socket.with(|server| server.address().to_string()))
        .signature("string");
    server.metamethod("__tostring", |server: &Server| {
        server
            .socket
            .if_open(|server| format!("dream.udp.Server({}, {} connected)", server.address(), server.num_connected()))
            .unwrap_or_else(|| "dream.udp.Server(closed)".to_owned())
    });
}

fn describe_client(d: &mut ExtensionDescriptor) {
    let mut client = d.userdata::<UdpClient>("dream.udp.Client");
    client.tag(TagPolicy::Preferred).doc("A transport client; `udp.client{}` needs the network.transport capability.");
    client
        .method("connect", |client: &UdpClient, token: BytesView| {
            let mut bytes = [0u8; dream_net::CONNECT_TOKEN_BYTES];
            if token.len() != bytes.len() {
                return Err(Error::runtime(format!("dream.udp: a connect token is {} bytes", bytes.len())));
            }
            token.read(0, &mut bytes)?;
            let token = bytes;
            client.socket.with(|client| client.connect(&token))?.map_err(config_error)
        })
        .signature("(self, token: buffer | string)");
    client.method("disconnect", |client: &UdpClient| client.socket.with(Client::disconnect)).signature("(self)");
    client
        .method("close", |client: &UdpClient| client.socket.close())
        .signature("(self)")
        .doc("Disconnects and closes the socket now instead of when the client is collected. Any other method then raises. Closing twice does nothing.");
    client.getter("closed", |client: &UdpClient| client.socket.is_closed()).signature("boolean");
    client
        .method("update", |client: &UdpClient| {
            let now = (client.clock)();
            client.socket.with(|client| client.update(now))
        })
        .signature("(self)");
    client
        .method("pollInto", |client: &UdpClient, buffer: BufferView| client.poll_into(buffer))
        .signature("(self, buffer: buffer): (string?, number, ...any)");
    client
        .method(
            "sendEvent",
            |client: &UdpClient,
             event: Exact<i64>,
             payload: BytesView,
             offset: Option<Exact<i64>>,
             length: Option<Exact<i64>>| {
                let event = event_from_int(event)?;
                let send =
                    |client: &mut Client| payload_range(payload, offset, length, |bytes| client.send(event, bytes));
                client.socket.with(send)??.map_err(send_error)
            },
        )
        .signature("(self, eventId: number, payload: buffer | string, offset: number?, length: number?)");
    client.method("flush", |client: &UdpClient| client.socket.with(Client::flush)).signature("(self)");
    client
        .method("counters", |client: &UdpClient, call: &Call| -> Result<Option<Table>> {
            match client.socket.with(|client| client.counters())? {
                Some(counters) => counters_table(call, &counters).map(Some),
                None => Ok(None),
            }
        })
        .signature("(self): { [string]: number }?");
    client
        .method("memoryUsage", |client: &UdpClient, call: &Call| {
            memory_table(call, &client.socket.with(|client| client.memory_usage())?)
        })
        .signature("(self): { [string]: number }");
    client.getter("status", |client: &UdpClient| client.status_name()).signature("string");
    client
        .getter("port", |client: &UdpClient| client.socket.with(|client| i64::from(client.port())))
        .signature("number");
    client
        .getter("serverAddress", |client: &UdpClient| {
            client.socket.with(|client| client.server_address().map(|a| a.to_string()))
        })
        .signature("string?");
    client.field::<ConnectedField>("connected").signature("boolean");
    client.field::<RttField>("rtt").signature("number?");
    client.field::<JitterField>("jitter").signature("number?");
    client.field::<PacketLossField>("packetLoss").signature("number?");
    client.field::<SentKbpsField>("sentKbps").signature("number?");
    client.field::<ReceivedKbpsField>("receivedKbps").signature("number?");
    client.field::<AckedKbpsField>("ackedKbps").signature("number?");
    client.metamethod("__tostring", |client: &UdpClient| format!("dream.udp.Client({})", client.status_name()));
}

/// `Delivery` names as scripts spell them.
pub fn delivery_name(delivery: Delivery) -> &'static str {
    match delivery {
        Delivery::ReliableOrdered => "reliableOrdered",
        Delivery::UnreliableUnordered => "unreliableUnordered",
    }
}
