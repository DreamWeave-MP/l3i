//! Authenticated encryption: `dream.crypto.Key`, one key of AES-256-GCM or ChaCha20-Poly1305.

use std::cell::Cell;

use zeroize::Zeroizing;

use super::provider::{self, Cipher, CipherKey, KEY_BYTES, NONCE_BYTES};
use super::{Keys, MODULE, Place, SecretBuffer, bytes, optional_bytes};
use crate::bind::Call;
use crate::convert::{BytesView, NewBuffer};
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, ModuleInstaller, TagPolicy};
use crate::userdata::{Owned, Userdata};

/// How many messages one handle seals under nonces of its own. A random 96-bit nonce repeats with
/// probability under 2^-32 up to here (NIST SP 800-38D, 8.3), and a repeat would break the key.
const MAX_SEALED: u64 = 1 << 32;

/// `dream.crypto.Key`: a key that seals and opens messages.
pub struct Key {
    cipher: Cipher,
    key: CipherKey,
    secret: Zeroizing<Vec<u8>>,
    sealed: Cell<u64>,
    #[allow(dead_code, reason = "held for its Drop, which gives the runtime's place back")]
    place: Place,
}

// SAFETY: plain Rust data and a count, no Lua references, no Lua API in `Drop`.
unsafe impl Userdata for Key {
    const NAME: &'static str = "dream.crypto.Key";
}

impl Key {
    /// The key `secret` is, which must be [`KEY_BYTES`] long.
    pub(super) fn new(what: &str, cipher: Cipher, secret: Zeroizing<Vec<u8>>, place: Place) -> Result<Key> {
        let key = CipherKey::new(cipher, &secret).ok_or_else(|| {
            Error::runtime(format!("{what}: {} takes a key of {KEY_BYTES} bytes, got {}", cipher.name(), secret.len()))
        })?;
        Ok(Key { cipher, key, secret, sealed: Cell::new(0), place })
    }

    fn seal(&self, plaintext: &[u8], associated: &[u8]) -> Result<Vec<u8>> {
        const WHAT: &str = "dream.crypto.Key:seal";
        if self.sealed.get() >= MAX_SEALED {
            return Err(Error::runtime(format!("{WHAT}: this key has sealed 2^32 messages, its limit; use a new one")));
        }
        let mut nonce = [0; NONCE_BYTES];
        if !provider::random(&mut nonce) {
            return Err(Error::runtime(format!("{WHAT}: the secure random source failed")));
        }
        self.sealed.set(self.sealed.get() + 1);
        self.key.seal(nonce, associated, plaintext, &nonce).ok_or_else(|| too_long(WHAT))
    }

    fn open(&self, sealed: &[u8], associated: &[u8]) -> Option<SecretBuffer> {
        let (nonce, sealed) = sealed.split_first_chunk::<NONCE_BYTES>()?;
        self.key.open(*nonce, associated, sealed).map(SecretBuffer)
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
    .doc("Encrypts plaintext under a fresh random nonce: the 12-byte nonce, the ciphertext, then the 16-byte tag. associatedData is authenticated but not included. A handle seals 2^32 messages at most.");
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
            key.key.seal(given, associated, plaintext, &[]).map(NewBuffer).ok_or_else(|| too_long(WHAT))
        },
    )
    .signature("(self, nonce: buffer | string, plaintext: buffer | string, associatedData: (buffer | string)?): buffer")
    .doc("For a protocol that fixes the nonce: the ciphertext, then the tag, without the nonce. Two messages under one key and nonce reveal both and let anyone forge more. Use seal unless a protocol says otherwise.");
    key.method(
        "openWithNonce",
        |key: &Key, given: BytesView<'_>, sealed: BytesView<'_>, associated: Option<BytesView<'_>>| {
            // SAFETY: opening reads the views and calls nothing.
            let given = nonce("dream.crypto.Key:openWithNonce", unsafe { bytes(&given) })?;
            // SAFETY: as above.
            let (sealed, associated) = unsafe { (bytes(&sealed), optional_bytes(associated.as_ref())) };
            Ok::<_, Error>(key.key.open(given, associated, sealed).map(SecretBuffer))
        },
    )
    .signature("(self, nonce: buffer | string, sealed: buffer | string, associatedData: (buffer | string)?): buffer?")
    .doc("What sealWithNonce encrypted under nonce, or nil.");
    key.method("exportSecret", |key: &Key| SecretBuffer(key.secret.clone()))
        .signature("(self): buffer")
        .doc("The key's 32 bytes, for the host to store. Anyone who reads them can open and forge everything the key protects.");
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
        if !provider::random(&mut secret) {
            return Err(Error::runtime(format!("{WHAT}: the secure random source failed")));
        }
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
    use std::rc::Rc;

    use super::super::provider::TAG_BYTES;
    use super::*;

    fn key(cipher: Cipher) -> Key {
        let keys = Keys { alive: Rc::new(Cell::new(1)), max: 1 };
        Key::new("test", cipher, Zeroizing::new(vec![7; KEY_BYTES]), Place(keys)).unwrap()
    }

    #[test]
    fn a_handle_stops_sealing_at_its_limit_and_still_opens() {
        let key = key(Cipher::Aes256Gcm);
        key.sealed.set((1 << 32) - 1);
        let last = key.seal(b"last", b"").unwrap();
        let error = key.seal(b"one more", b"").unwrap_err().to_string();
        assert!(error.contains("2^32"), "{error}");
        assert_eq!(key.open(&last, b"").unwrap().0.as_slice(), b"last");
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
            assert_eq!(key.open(&sealed, b"header").unwrap().0.as_slice(), b"attack at dawn");
            for at in 0..sealed.len() {
                let mut altered = sealed.clone();
                altered[at] ^= 1;
                assert!(key.open(&altered, b"header").is_none(), "byte {at}");
                assert!(key.open(&sealed[..at], b"header").is_none(), "cut to {at}");
            }
            let mut longer = sealed.clone();
            longer.push(0);
            assert!(key.open(&longer, b"header").is_none());
            assert!(key.open(&sealed, b"Header").is_none());
            assert!(key.open(&sealed, b"").is_none());
        }
    }
}
