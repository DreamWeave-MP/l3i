//! Verified, encrypted streams over `@dream/tcp`: the `dream.tls` extension, module
//! `@dream/tls`.
//!
//! ```lua
//! local tls = require('@dream/tls')
//! -- raw: a dream.tcp.Stream whose finishConnect() returned true, not watched by any poller
//! local secure = assert(tls.client(raw, { serverName = 'example.com', alpn = { 'http/1.1' } }))
//! -- raw is now 'consumed'. Watch secure instead, and call handshake() on readiness:
//! local done, message, kind = secure:handshake()   -- true, false (call again), or nil
//! ```
//!
//! rustls with the aws-lc-rs provider: TLS 1.3 and 1.2 with rustls's default suites, post-quantum
//! hybrid key exchange wherever the peer has it and P-384 elsewhere, no older protocol, no 0-RTT,
//! no key log, no way to extract session secrets. A client verifies the
//! certificate chain, its validity period and the server name it was given, which is
//! independent of the address it connected to (and is sent as SNI when it is a DNS name). By
//! default it trusts the platform's store through rustls-platform-verifier and fails closed
//! when that store is unusable; a [`ClientConfig`] can add roots, or trust only given roots.
//! Nothing in the API skips or weakens verification.
//!
//! A session takes its TCP stream whole (see `dream.tcp.Stream`'s `consumed` state), so the
//! plaintext handle can neither read, write nor close the socket again. The session is a
//! `dream_tcp_Watchable`: one poller, one registration, the same tokens.
//!
//! # Bytes and bounds
//!
//! `write` returns how much plaintext the session took into its send buffer, capped at
//! `bufferLimit` bytes of pending ciphertext (64 KiB by default); `flush` pushes ciphertext to
//! the socket. `readInto` hands over decrypted bytes; rustls holds at most 16 KiB of them.
//! `0` is a clean end of stream (the peer's close_notify); an end without close_notify is the
//! error `truncated`, never `0`. Each call does a bounded amount of socket work.
//!
//! # Authority
//!
//! There is no capability here: a session needs a connected TCP stream, and making one is
//! `@dream/tcp`'s to allow. Certificates and keys are bytes the caller holds; this module never
//! opens a file.

mod config;
mod stream;

pub use config::{ClientConfig, MAX_CHAIN, MAX_INPUT_BYTES, MAX_KEY_BYTES, MAX_LIST_BYTES, MAX_ROOTS, ServerConfig};
pub(crate) use stream::watch_target;
pub use stream::{
    DEFAULT_BUFFER_LIMIT, DEFAULT_HANDSHAKE_TIMEOUT_MS, MAX_BUFFER_LIMIT, MAX_HANDSHAKE_TIMEOUT_MS, MIN_BUFFER_LIMIT,
    TlsState, TlsStream,
};

use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use rustls::crypto::aws_lc_rs::{default_provider, kx_group};
use rustls::crypto::{CryptoProvider, SupportedKxGroup};

use crate::bind::Call;
use crate::error::Result;
use crate::extension::{Extension, ExtensionDescriptor, InstallContext};
use crate::stack::ValueView;

/// The extension id.
pub const EXTENSION_ID: &str = "dream.tls";
/// The module path.
pub const MODULE: &str = "@dream/tls";

/// rustls's aws-lc-rs provider with its default suites and L3i's key exchange groups, made once.
///
/// The groups, most preferred first: X25519 with ML-KEM-768, the post-quantum hybrid browsers and
/// common servers offer; P-384 with ML-KEM-1024; and P-384 alone, the only classical group and the
/// only one TLS 1.2 can use. A hybrid is as strong as the stronger of its halves, so X25519 is
/// allowed inside one. On their own X25519 and P-256 are left out since the December 2026
/// advisories on classical cryptanalysis, and a peer with none of the three cannot connect.
pub(crate) fn provider() -> Arc<CryptoProvider> {
    static PROVIDER: OnceLock<Arc<CryptoProvider>> = OnceLock::new();
    Arc::clone(PROVIDER.get_or_init(|| with_groups([&HYBRIDS[..], &[kx_group::SECP384R1]].concat())))
}

/// The post-quantum groups, most preferred first.
const HYBRIDS: [&dyn SupportedKxGroup; 2] = [kx_group::X25519MLKEM768, kx_group::SECP384R1MLKEM1024];

fn with_groups(kx_groups: Vec<&'static dyn SupportedKxGroup>) -> Arc<CryptoProvider> {
    Arc::new(CryptoProvider { kx_groups, ..default_provider() })
}

/// [`provider`], or with `hybrid` one that offers and accepts [`HYBRIDS`] alone.
pub(crate) fn provider_for(hybrid: bool) -> Arc<CryptoProvider> {
    static HYBRID: OnceLock<Arc<CryptoProvider>> = OnceLock::new();
    if !hybrid {
        return provider();
    }
    Arc::clone(HYBRID.get_or_init(|| with_groups(HYBRIDS.to_vec())))
}

/// The kinds a TLS call reports beyond the socket's own.
const TLS_KINDS: &str = "\"truncated\" | \"certificateUntrusted\" | \"certificateNameMismatch\" \
    | \"certificateExpired\" | \"certificateNotYetValid\" | \"certificateRevoked\" | \"certificateInvalid\" \
    | \"tlsAlert\" | \"noApplicationProtocol\" | \"tlsIncompatible\" | \"tlsProtocol\" | \"invalidCertificate\" \
    | \"invalidKey\" | \"keyMismatch\" | \"trustStoreUnavailable\"";

/// The `dream.tls` extension. It requires `dream.tcp`.
#[derive(Clone, Copy, Debug)]
pub struct TlsExtension {
    max_configs: u32,
}

impl TlsExtension {
    /// With at most 32 configurations alive per runtime.
    pub fn new() -> TlsExtension {
        TlsExtension { max_configs: 32 }
    }

    /// At most `max` client and server configurations alive per runtime at once (1 to 4096,
    /// default 32); a collected one does not count. A configuration needs no capability and
    /// holds its roots, chain and key in native memory the VM's memory limit does not see, a
    /// few hundred KiB at the most.
    #[must_use]
    pub fn max_configs(mut self, max: u32) -> TlsExtension {
        self.max_configs = max.clamp(1, 4096);
        self
    }
}

impl Default for TlsExtension {
    fn default() -> Self {
        TlsExtension::new()
    }
}

impl Extension for TlsExtension {
    fn id(&self) -> &'static str {
        EXTENSION_ID
    }

    fn describe(&self, d: &mut ExtensionDescriptor) -> Result<()> {
        d.requires(crate::tcp::EXTENSION_ID).widen_type_alias("dream_tcp_Watchable", "dream_tls_Stream");
        d.type_alias("dream_tls_ErrorKind", format!("{} | {TLS_KINDS}", crate::outcome::NETWORK_ERROR_KIND_TYPE));
        d.type_alias("dream_tls_State", "\"handshaking\" | \"open\" | \"failed\" | \"closed\"");
        d.type_alias(
            "dream_tls_ClientConfigOptions",
            "{ roots: (string | buffer | { string | buffer })?, platform: boolean?, alpn: { string }?, versions: { string }?, requireHybrid: boolean? }",
        );
        d.type_alias(
            "dream_tls_ServerConfigOptions",
            "{ certChain: string | buffer | { string | buffer }, privateKey: string | buffer, alpn: { string }?, versions: { string }?, requireHybrid: boolean? }",
        );
        d.type_alias(
            "dream_tls_ClientOptions",
            "{ serverName: string, config: dream_tls_ClientConfig?, alpn: { string }?, bufferLimit: number?, handshakeTimeoutMs: number? }",
        );
        d.type_alias("dream_tls_ServerOptions", "{ bufferLimit: number?, handshakeTimeoutMs: number? }");
        config::describe(d);
        stream::describe(d);
        d.module(MODULE)
            .doc("Verified TLS 1.3 and 1.2 sessions over @dream/tcp streams, client and server, driven without blocking.")
            .installed("client")
            .signature("(stream: dream_tcp_Stream, options: dream_tls_ClientOptions) -> (dream_tls_Stream?, string?, dream_tls_ErrorKind?)")
            .doc("Takes a connected, unwatched TCP stream for a client session verifying serverName (a DNS name or an IP address, independent of the address connected to). Without config, the platform trust store, loaded once per runtime.")
            .function("server", stream::server)
            .signature("(stream: dream_tcp_Stream, config: dream_tls_ServerConfig, options: dream_tls_ServerOptions?) -> (dream_tls_Stream?, string?, dream_tls_ErrorKind?)")
            .doc("Takes an accepted, unwatched TCP stream for a server session under config.");
        Ok(())
    }

    fn install(&self, cx: &mut InstallContext<'_>) -> Result<()> {
        let context = Rc::new(config::Context::new(self.max_configs));
        let module = cx.module(MODULE)?;
        let shared = Rc::clone(&context);
        module.function("clientConfig", move |call: &Call<'_>, options: Option<ValueView<'_>>| {
            config::client_config(call, &shared, options)
        })?;
        let shared = Rc::clone(&context);
        module.function("serverConfig", move |call: &Call<'_>, options: ValueView<'_>| {
            config::server_config(call, &shared, options)
        })?;
        module.function("client", move |call: &Call<'_>, stream: ValueView<'_>, options: ValueView<'_>| {
            stream::client(call, &context, stream, options)
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rustls::pki_types::{PrivateKeyDer, ServerName};
    use rustls::{ClientConfig, ClientConnection, NamedGroup, RootCertStore, ServerConfig, ServerConnection};

    use super::*;

    /// Two L3i peers agree the post-quantum hybrid, with no retry: the client's first share is it.
    #[test]
    fn two_peers_agree_the_post_quantum_hybrid_at_once() {
        let made = rcgen::generate_simple_self_signed(vec!["test.local".to_owned()]).unwrap();
        let mut roots = RootCertStore::empty();
        roots.add(made.cert.der().clone()).unwrap();
        let client = ClientConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();
        let key = PrivateKeyDer::try_from(made.signing_key.serialize_der()).unwrap();
        let server = ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![made.cert.der().clone()], key)
            .unwrap();
        let name = ServerName::try_from("test.local").unwrap();
        let mut client = ClientConnection::new(Arc::new(client), name).unwrap();
        let mut server = ServerConnection::new(Arc::new(server)).unwrap();
        for _ in 0..4 {
            let mut wire = Vec::new();
            while client.wants_write() {
                client.write_tls(&mut wire).unwrap();
            }
            let mut rest = wire.as_slice();
            while !rest.is_empty() {
                server.read_tls(&mut rest).unwrap();
                server.process_new_packets().unwrap();
            }
            wire.clear();
            while server.wants_write() {
                server.write_tls(&mut wire).unwrap();
            }
            let mut rest = wire.as_slice();
            while !rest.is_empty() {
                client.read_tls(&mut rest).unwrap();
                client.process_new_packets().unwrap();
            }
        }
        assert!(!client.is_handshaking() && !server.is_handshaking());
        assert_eq!(client.negotiated_key_exchange_group().unwrap().name(), NamedGroup::X25519MLKEM768);
        assert_eq!(server.negotiated_key_exchange_group().unwrap().name(), NamedGroup::X25519MLKEM768);
        assert_eq!(client.handshake_kind(), Some(rustls::HandshakeKind::Full));
    }
}
