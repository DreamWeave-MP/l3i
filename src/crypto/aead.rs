//! Authenticated encryption: `dream.crypto.Key`, one key of AES-256-GCM or ChaCha20-Poly1305.

use std::cell::{Cell, Ref};

use zeroize::Zeroizing;

use super::provider::{Cipher, CipherKey, KEY_BYTES, NONCE_BYTES, same};
use super::{DESTROY, Held, Keys, MODULE, Place, SecretBuffer, bytes, optional_bytes};
use crate::bind::Call;
use crate::bytes::crypto::fill_random;
use crate::convert::{BytesView, NewBuffer};
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, ModuleInstaller, TagPolicy};
use crate::userdata::{Owned, Userdata};

/// How many messages one handle seals under nonces of its own. A random 96-bit nonce repeats with
/// probability under 2^-32 up to here (NIST SP 800-38D, 8.3), and a repeat would break the key.
const MAX_SEALED: u64 = 1 << 32;
/// The bytes of a password key's commitment.
pub(super) const COMMITMENT_BYTES: usize = 32;

/// `dream.crypto.Key`: a key that seals and opens messages.
pub struct Key {
    cipher: Cipher,
    sealed: Cell<u64>,
    held: Held<Secrets>,
}

struct Secrets {
    sealer: CipherKey,
    secret: Zeroizing<Vec<u8>>,
    /// What a password key puts before every message, and looks for before it opens one. Neither
    /// cipher ties a message to one key, so without it a message could be made to open under
    /// several, and opening it would tell its maker something about the password.
    commitment: Option<[u8; COMMITMENT_BYTES]>,
}

// SAFETY: plain Rust data and a count, no Lua references, no Lua API in `Drop`.
unsafe impl Userdata for Key {
    const NAME: &'static str = "dream.crypto.Key";
}

impl Key {
    /// The key `secret` is, which must be [`KEY_BYTES`] long.
    pub(super) fn new(what: &str, cipher: Cipher, secret: Zeroizing<Vec<u8>>, place: Place) -> Result<Key> {
        let sealer = CipherKey::new(cipher, &secret).ok_or_else(|| {
            Error::runtime(format!("{what}: {} takes a key of {KEY_BYTES} bytes, got {}", cipher.name(), secret.len()))
        })?;
        let secrets = Secrets { sealer, secret, commitment: None };
        Ok(Key { cipher, sealed: Cell::new(0), held: Held::new(secrets, place) })
    }

    /// The key a password gives: [`KEY_BYTES`] of `derived` for the cipher, then its commitment.
    pub(super) fn committed(what: &str, cipher: Cipher, derived: &[u8], place: Place) -> Result<Key> {
        let (secret, commitment) = derived.split_at(KEY_BYTES);
        let mut key = Key::new(what, cipher, Zeroizing::new(secret.to_vec()), place)?;
        let commitment = commitment.try_into().expect("the caller derived both");
        if let Some((secrets, _)) = key.held.0.get_mut() {
            secrets.commitment = Some(commitment);
        }
        Ok(key)
    }

    /// The secrets, for what only a key without a commitment does.
    fn plain(&self, what: &str) -> Result<Ref<'_, Secrets>> {
        let secrets = self.held.get(what)?;
        if secrets.commitment.is_some() {
            return Err(Error::runtime(format!(
                "{what}: a password key only seals and opens; derive it again instead"
            )));
        }
        Ok(secrets)
    }

    fn seal(&self, plaintext: &[u8], associated: &[u8]) -> Result<Vec<u8>> {
        const WHAT: &str = "dream.crypto.Key:seal";
        if self.sealed.get() >= MAX_SEALED {
            return Err(Error::runtime(format!("{WHAT}: this key has sealed 2^32 messages, its limit; use a new one")));
        }
        let secrets = self.held.get(WHAT)?;
        let mut nonce = [0; NONCE_BYTES];
        fill_random(&mut nonce, WHAT)?;
        self.sealed.set(self.sealed.get() + 1);
        let prefix = [secrets.commitment.as_ref().map_or(&[][..], |commitment| commitment), &nonce].concat();
        secrets.sealer.seal(nonce, associated, plaintext, &prefix).ok_or_else(|| too_long(WHAT))
    }

    fn open(&self, sealed: &[u8], associated: &[u8]) -> Result<Option<SecretBuffer>> {
        let secrets = self.held.get("dream.crypto.Key:open")?;
        Ok(secrets.open(sealed, associated).map(SecretBuffer))
    }
}

impl Secrets {
    fn open(&self, mut sealed: &[u8], associated: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
        if let Some(commitment) = &self.commitment {
            let (given, rest) = sealed.split_first_chunk::<COMMITMENT_BYTES>()?;
            if !same(given, commitment) {
                return None;
            }
            sealed = rest;
        }
        let (nonce, sealed) = sealed.split_first_chunk::<NONCE_BYTES>()?;
        self.sealer.open(*nonce, associated, sealed)
    }
}

fn too_long(what: &str) -> Error {
    Error::runtime(format!("{what}: the plaintext is longer than one message may be"))
}

fn nonce(what: &str, nonce: &[u8]) -> Result<[u8; NONCE_BYTES]> {
    nonce.try_into().map_err(|_| Error::runtime(format!("{what}: a nonce is {NONCE_BYTES} bytes, got {}", nonce.len())))
}

/// The cipher `name` is.
pub(super) fn cipher(what: &str, name: &str) -> Result<Cipher> {
    Cipher::named(name).ok_or_else(|| Error::runtime(format!("{what}: '{name}' is not one of {}", Cipher::NAMES)))
}

pub(super) fn describe(d: &mut ExtensionDescriptor) {
    d.type_alias("dream_crypto_Cipher", "\"aes-256-gcm\" | \"chacha20-poly1305\"");
    let mut key = d.userdata::<Key>(Key::NAME);
    key.tag(TagPolicy::Never)
        .doc("A key of one authenticated cipher. Its bytes leave only through exportSecret, and are wiped when the handle is collected.");
    key.getter("algorithm", |key: &Key| key.cipher.name()).signature("dream_crypto_Cipher");
    key.method("seal", |key: &Key, plaintext: BytesView<'_>, associated: Option<BytesView<'_>>| {
        // SAFETY: sealing reads both views and calls nothing.
        key.seal(unsafe { bytes(&plaintext) }, unsafe { optional_bytes(associated.as_ref()) }).map(NewBuffer)
    })
    .signature("(self, plaintext: buffer | string, associatedData: (buffer | string)?): buffer")
    .doc("Encrypts plaintext under a fresh random nonce: the 12-byte nonce, the ciphertext, then the 16-byte tag. A password key puts 32 bytes before them that tie the message to it. associatedData is authenticated but not included. A handle seals 2^32 messages at most.");
    key.method("open", |key: &Key, sealed: BytesView<'_>, associated: Option<BytesView<'_>>| {
        // SAFETY: opening reads both views and calls nothing.
        key.open(unsafe { bytes(&sealed) }, unsafe { optional_bytes(associated.as_ref()) })
    })
    .signature("(self, sealed: buffer | string, associatedData: (buffer | string)?): buffer?")
    .doc("What seal encrypted, or nil when sealed, associatedData or the key is not what it was. It never says which.");
    key.method(
        "sealWithNonce",
        |key: &Key, given: BytesView<'_>, plaintext: BytesView<'_>, associated: Option<BytesView<'_>>| {
            const WHAT: &str = "dream.crypto.Key:sealWithNonce";
            // SAFETY: sealing reads the views and calls nothing.
            let given = nonce(WHAT, unsafe { bytes(&given) })?;
            // SAFETY: as above.
            let (plaintext, associated) = unsafe { (bytes(&plaintext), optional_bytes(associated.as_ref())) };
            key.plain(WHAT)?.sealer.seal(given, associated, plaintext, &[]).map(NewBuffer).ok_or_else(|| too_long(WHAT))
        },
    )
    .signature("(self, nonce: buffer | string, plaintext: buffer | string, associatedData: (buffer | string)?): buffer")
    .doc("For a protocol that fixes the nonce: the ciphertext, then the tag, without the nonce. Two messages under one key and nonce reveal both and let anyone forge more. Use seal unless a protocol says otherwise.");
    key.method(
        "openWithNonce",
        |key: &Key, given: BytesView<'_>, sealed: BytesView<'_>, associated: Option<BytesView<'_>>| {
            // SAFETY: opening reads the views and calls nothing.
            const WHAT: &str = "dream.crypto.Key:openWithNonce";
            let given = nonce(WHAT, unsafe { bytes(&given) })?;
            // SAFETY: as above.
            let (sealed, associated) = unsafe { (bytes(&sealed), optional_bytes(associated.as_ref())) };
            Ok::<_, Error>(key.plain(WHAT)?.sealer.open(given, associated, sealed).map(SecretBuffer))
        },
    )
    .signature("(self, nonce: buffer | string, sealed: buffer | string, associatedData: (buffer | string)?): buffer?")
    .doc("What sealWithNonce encrypted under nonce, or nil.");
    key.method("destroy", |key: &Key| key.held.destroy()).signature("(self)").doc(DESTROY);
    key.method("exportSecret", |key: &Key| -> Result<SecretBuffer> {
        Ok(SecretBuffer(key.plain("dream.crypto.Key:exportSecret")?.secret.clone()))
    })
        .signature("(self): buffer")
        .doc("The key's 32 bytes, for the host to store. Anyone who reads them can open and forge everything the key protects. A password key has no export: derive it again.");
    d.module(MODULE)
        .installed("generateKey")
        .signature("(algorithm: dream_crypto_Cipher) -> dream_crypto_Key")
        .doc("A new random key.")
        .installed("importKey")
        .signature("(algorithm: dream_crypto_Cipher, secret: buffer | string) -> dream_crypto_Key")
        .doc("The key whose 32 bytes are secret. They must be random or derived (hkdf), never a password. Luau cannot wipe a string a script read them from.");
}

pub(super) fn install(module: &mut ModuleInstaller<'_>, keys: &Keys) -> Result<()> {
    let shared = keys.clone();
    module.function("generateKey", move |call: &Call<'_>, name: &str| -> Result<Owned<Key>> {
        const WHAT: &str = "dream.crypto.generateKey";
        let cipher = cipher(WHAT, name)?;
        let place = shared.place(call, WHAT)?;
        let mut secret = Zeroizing::new(vec![0; KEY_BYTES]);
        fill_random(&mut secret, WHAT)?;
        Key::new(WHAT, cipher, secret, place).map(Owned)
    })?;
    let shared = keys.clone();
    module.function("importKey", move |call: &Call<'_>, name: &str, secret: BytesView<'_>| -> Result<Owned<Key>> {
        const WHAT: &str = "dream.crypto.importKey";
        let cipher = cipher(WHAT, name)?;
        super::check_key_length(WHAT, secret.len())?;
        // SAFETY: copied at once, with no call into Lua while the slice lives.
        let secret = Zeroizing::new(unsafe { bytes(&secret) }.to_vec());
        let place = shared.place(call, WHAT)?;
        Key::new(WHAT, cipher, secret, place).map(Owned)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::provider::TAG_BYTES;
    use super::*;

    fn key(cipher: Cipher) -> Key {
        Key::new("test", cipher, Zeroizing::new(vec![7; KEY_BYTES]), place()).unwrap()
    }

    fn place() -> Place {
        Keys::new(1).place_after("test", || ()).unwrap()
    }

    #[test]
    fn a_password_key_opens_only_what_carries_its_commitment() {
        let committed = |byte: u8| {
            let derived = [[7; KEY_BYTES], [byte; COMMITMENT_BYTES]].concat();
            Key::committed("test", Cipher::Aes256Gcm, &derived, place()).unwrap()
        };
        let (key, other) = (committed(1), committed(2));
        let sealed = key.seal(b"save", b"").unwrap();
        assert_eq!(sealed.len(), COMMITMENT_BYTES + NONCE_BYTES + 4 + TAG_BYTES);
        assert_eq!(key.open(&sealed, b"").unwrap().unwrap().0.as_slice(), b"save");
        // The same cipher key throughout, so only the commitment can refuse these.
        assert!(other.open(&sealed, b"").unwrap().is_none());
        assert!(key.open(&sealed[COMMITMENT_BYTES..], b"").unwrap().is_none());
        for at in 0..sealed.len() {
            let mut altered = sealed.clone();
            altered[at] ^= 1;
            assert!(key.open(&altered, b"").unwrap().is_none(), "byte {at}");
            assert!(key.open(&sealed[..at], b"").unwrap().is_none(), "cut to {at}");
        }
        assert!(key.plain("test").is_err());
    }

    #[test]
    fn a_handle_stops_sealing_at_its_limit_and_still_opens() {
        let key = key(Cipher::Aes256Gcm);
        key.sealed.set((1 << 32) - 1);
        let last = key.seal(b"last", b"").unwrap();
        let error = key.seal(b"one more", b"").unwrap_err().to_string();
        assert!(error.contains("2^32"), "{error}");
        assert_eq!(key.open(&last, b"").unwrap().unwrap().0.as_slice(), b"last");
    }

    #[test]
    fn a_message_is_its_nonce_ciphertext_and_tag_and_no_two_are_alike() {
        for cipher in [Cipher::Aes256Gcm, Cipher::ChaCha20Poly1305] {
            let key = key(cipher);
            let (one, two) = (key.seal(b"same", b"").unwrap(), key.seal(b"same", b"").unwrap());
            assert_eq!(one.len(), NONCE_BYTES + 4 + TAG_BYTES);
            assert_ne!(one[..NONCE_BYTES], two[..NONCE_BYTES]);
            assert_ne!(one[NONCE_BYTES..], two[NONCE_BYTES..]);
        }
    }

    #[test]
    fn every_altered_byte_and_every_cut_is_refused() {
        for cipher in [Cipher::Aes256Gcm, Cipher::ChaCha20Poly1305] {
            let key = key(cipher);
            let sealed = key.seal(b"attack at dawn", b"header").unwrap();
            assert_eq!(key.open(&sealed, b"header").unwrap().unwrap().0.as_slice(), b"attack at dawn");
            for at in 0..sealed.len() {
                let mut altered = sealed.clone();
                altered[at] ^= 1;
                assert!(key.open(&altered, b"header").unwrap().is_none(), "byte {at}");
                assert!(key.open(&sealed[..at], b"header").unwrap().is_none(), "cut to {at}");
            }
            let mut longer = sealed.clone();
            longer.push(0);
            assert!(key.open(&longer, b"header").unwrap().is_none());
            assert!(key.open(&sealed, b"Header").unwrap().is_none());
            assert!(key.open(&sealed, b"").unwrap().is_none());
        }
    }
}
