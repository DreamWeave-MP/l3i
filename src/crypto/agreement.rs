//! Key agreement: `dream.crypto.AgreementKey`, its public half, and the secret two sides share.

use std::ffi::c_int;

use zeroize::Zeroizing;

use super::hybrid::{self, KeyPair, PRIVATE_BYTES, PUBLIC_BYTES};
use super::provider::{self, Cipher, HkdfHash, KEY_BYTES};
use super::{DESTROY, Held, Key, Keys, MODULE, Place, SecretBuffer, aead, bytes};
use crate::bind::{Call, Return};
use crate::convert::{BytesView, NewBuffer, Push};
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, ModuleInstaller, TagPolicy};
use crate::userdata::{Owned, Userdata, push_owned};

/// The one algorithm: the hybrid the module is named for.
const ALGORITHM: &str = "mlkem1024-p384";

/// `dream.crypto.AgreementKey`: a private key that turns messages into shared secrets.
pub struct AgreementKey(Held<KeyPair>);

// SAFETY: plain Rust data and a count, no Lua references, no Lua API in `Drop`.
unsafe impl Userdata for AgreementKey {
    const NAME: &'static str = "dream.crypto.AgreementKey";
}

/// `dream.crypto.AgreementPublicKey`: the half a peer makes messages with.
pub struct AgreementPublicKey(Held<hybrid::PublicKey>);

// SAFETY: as `AgreementKey`.
unsafe impl Userdata for AgreementPublicKey {
    const NAME: &'static str = "dream.crypto.AgreementPublicKey";
}

/// `dream.crypto.SharedSecret`: what both sides hold after an agreement. It only derives keys.
pub struct SharedSecret(Held<Agreed>);

struct Agreed {
    secret: Zeroizing<Vec<u8>>,
    /// SHA-384 of the public key and the message, which every derived key depends on. The secret
    /// alone does not depend on all of them: ML-KEM's parts are left out of the draft's combiner,
    /// and a private key that was imported need not have been made as the draft says.
    transcript: [u8; 48],
}

impl Agreed {
    fn derive(&self, cipher: Cipher, info: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
        let info = [cipher.name().as_bytes(), &[0], &self.transcript, info].concat();
        provider::hkdf(HkdfHash::named("sha384")?, &self.secret, &[], &info, KEY_BYTES)
    }
}

impl SharedSecret {
    fn new(secret: Zeroizing<Vec<u8>>, public: &hybrid::PublicKey, message: &[u8], place: Place) -> SharedSecret {
        let transcript = provider::sha384(&[public.bytes(), message]);
        SharedSecret(Held::new(Agreed { secret, transcript }, place))
    }
}

// SAFETY: as `AgreementKey`.
unsafe impl Userdata for SharedSecret {
    const NAME: &'static str = "dream.crypto.SharedSecret";
}

/// What `encapsulate` returns. A tuple would push its parts by reference, and copy the secret.
struct Encapsulated(NewBuffer, SharedSecret);

impl Return for Encapsulated {
    fn push_results(self, call: &Call<'_>) -> Result<c_int> {
        self.0.push_only(call)?;
        push_owned(call, self.1)?;
        Ok(2)
    }
}

fn check_algorithm(what: &str, name: &str) -> Result<()> {
    if name == ALGORITHM {
        return Ok(());
    }
    Err(Error::runtime(format!("{what}: '{name}' is not {ALGORITHM}")))
}

pub(super) fn describe(d: &mut ExtensionDescriptor) {
    let mut private = d.userdata::<AgreementKey>(AgreementKey::NAME);
    private
        .tag(TagPolicy::Never)
        .doc("A private key that opens messages made with its public half. Its bytes leave only through exportSecret, and are wiped when the handle is collected.");
    private.getter("algorithm", |_: &AgreementKey| ALGORITHM).signature("\"mlkem1024-p384\"");
    private
        .method("publicKey", |key: &AgreementKey, call: &Call<'_>| -> Result<Owned<AgreementPublicKey>> {
            const WHAT: &str = "dream.crypto.AgreementKey:publicKey";
            let place = key.0.place(call, WHAT)?;
            Ok(Owned(AgreementPublicKey(Held::new(key.0.get(WHAT)?.public().clone(), place))))
        })
        .signature("(self): dream_crypto_AgreementPublicKey")
        .doc("The public half, which the peer needs.");
    private
        .method(
            "decapsulate",
            |key: &AgreementKey, call: &Call<'_>, message: BytesView<'_>| -> Result<Option<Owned<SharedSecret>>> {
                const WHAT: &str = "dream.crypto.AgreementKey:decapsulate";
                let place = key.0.place(call, WHAT)?;
                let pair = key.0.get(WHAT)?;
                // SAFETY: decapsulating and hashing read the view and call nothing.
                let message = unsafe { bytes(&message) };
                let secret = pair.decapsulate(message);
                Ok(secret.map(|secret| Owned(SharedSecret::new(secret, pair.public(), message, place))))
            },
        )
        .signature("(self, message: buffer | string): dream_crypto_SharedSecret?")
        .doc("The secret message carries, or nil when it is malformed. An altered message usually gives a different secret instead, and then what the peer sealed does not open.");
    private
        .method("exportSecret", |key: &AgreementKey| -> Result<SecretBuffer> {
            const WHAT: &str = "dream.crypto.AgreementKey:exportSecret";
            key.0
                .get(WHAT)?
                .export()
                .map(SecretBuffer)
                .ok_or_else(|| Error::runtime(format!("{WHAT}: writing the key failed")))
        })
        .signature("(self): buffer")
        .doc("The private key's 3216 bytes, for the host to store and importAgreementKey to read.");

    private.method("destroy", |key: &AgreementKey| key.0.destroy()).signature("(self)").doc(DESTROY);

    let mut public = d.userdata::<AgreementPublicKey>(AgreementPublicKey::NAME);
    public.tag(TagPolicy::Never).doc("The public half of an agreement key. It does not say whose it is.");
    public.getter("algorithm", |_: &AgreementPublicKey| ALGORITHM).signature("\"mlkem1024-p384\"");
    public
        .method("export", |key: &AgreementPublicKey| -> Result<NewBuffer> {
            Ok(NewBuffer(key.0.get("dream.crypto.AgreementPublicKey:export")?.bytes().to_vec()))
        })
        .signature("(self): buffer")
        .doc("The public key's 1665 bytes, to send to the peer.");

    public.method("destroy", |key: &AgreementPublicKey| key.0.destroy()).signature("(self)").doc(DESTROY);

    let mut secret = d.userdata::<SharedSecret>(SharedSecret::NAME);
    secret.tag(TagPolicy::Never).doc("What both sides hold after an agreement. It only derives keys.");
    secret
        .method(
            "deriveKey",
            |secret: &SharedSecret, call: &Call<'_>, name: &str, info: BytesView<'_>| -> Result<Owned<Key>> {
                const WHAT: &str = "dream.crypto.SharedSecret:deriveKey";
                let cipher = aead::cipher(WHAT, name)?;
                let place = secret.0.place(call, WHAT)?;
                let agreed = secret.0.get(WHAT)?;
                // SAFETY: HKDF reads the view and calls nothing.
                let derived = agreed
                    .derive(cipher, unsafe { bytes(&info) })
                    .ok_or_else(|| Error::runtime(format!("{WHAT}: deriving the key failed")))?;
                Key::new(WHAT, cipher, derived, place).map(Owned)
            },
        )
        .signature("(self, algorithm: dream_crypto_Cipher, info: buffer | string): dream_crypto_Key")
        .doc("The key for the purpose info names, by HKDF with SHA-384. It also depends on algorithm, the public key and the message. Both sides give the same info. Use another for every purpose, and one for each direction.");

    secret.method("destroy", |secret: &SharedSecret| secret.0.destroy()).signature("(self)").doc(DESTROY);

    d.module(MODULE)
        .installed("generateAgreementKey")
        .signature("(algorithm: \"mlkem1024-p384\") -> dream_crypto_AgreementKey")
        .doc("A new random key pair, ML-KEM-1024 and P-384 together: what it agrees stays secret while either holds.")
        .installed("importAgreementKey")
        .signature("(algorithm: \"mlkem1024-p384\", secret: buffer | string) -> dream_crypto_AgreementKey")
        .doc("The private key exportSecret gave.")
        .installed("importAgreementPublicKey")
        .signature("(algorithm: \"mlkem1024-p384\", publicKey: buffer | string) -> dream_crypto_AgreementPublicKey")
        .doc("The peer's public key. Nothing here says whose it is: check a signature over it, or agree with whoever is in the middle.")
        .installed("encapsulate")
        .signature("(publicKey: dream_crypto_AgreementPublicKey) -> (buffer, dream_crypto_SharedSecret)")
        .doc("A message to send to the holder of publicKey, and the secret they get from it. Call it once for every conversation.");
}

pub(super) fn install(module: &mut ModuleInstaller<'_>, keys: &Keys) -> Result<()> {
    let shared = keys.clone();
    module.function("generateAgreementKey", move |call: &Call<'_>, name: &str| -> Result<Owned<AgreementKey>> {
        const WHAT: &str = "dream.crypto.generateAgreementKey";
        check_algorithm(WHAT, name)?;
        let place = shared.place(call, WHAT)?;
        let pair = KeyPair::generate().ok_or_else(|| Error::runtime(format!("{WHAT}: making the key failed")))?;
        Ok(Owned(AgreementKey(Held::new(pair, place))))
    })?;
    let shared = keys.clone();
    module.function(
        "importAgreementKey",
        move |call: &Call<'_>, name: &str, given: BytesView<'_>| -> Result<Owned<AgreementKey>> {
            const WHAT: &str = "dream.crypto.importAgreementKey";
            check_algorithm(WHAT, name)?;
            let place = shared.place(call, WHAT)?;
            // SAFETY: importing reads the view and calls nothing.
            let pair = KeyPair::import(unsafe { bytes(&given) }).ok_or_else(|| {
                Error::runtime(format!("{WHAT}: the key is not the {PRIVATE_BYTES} bytes exportSecret gave"))
            })?;
            Ok(Owned(AgreementKey(Held::new(pair, place))))
        },
    )?;
    let shared = keys.clone();
    module.function(
        "importAgreementPublicKey",
        move |call: &Call<'_>, name: &str, given: BytesView<'_>| -> Result<Owned<AgreementPublicKey>> {
            const WHAT: &str = "dream.crypto.importAgreementPublicKey";
            check_algorithm(WHAT, name)?;
            let place = shared.place(call, WHAT)?;
            // SAFETY: importing reads the view and calls nothing.
            let key = hybrid::PublicKey::import(unsafe { bytes(&given) }).ok_or_else(|| {
                Error::runtime(format!(
                    "{WHAT}: the key is not a usable {ALGORITHM} public key of {PUBLIC_BYTES} bytes"
                ))
            })?;
            Ok(Owned(AgreementPublicKey(Held::new(key, place))))
        },
    )?;
    let shared = keys.clone();
    module.function("encapsulate", move |call: &Call<'_>, key: &AgreementPublicKey| -> Result<Encapsulated> {
        const WHAT: &str = "dream.crypto.encapsulate";
        let place = shared.place(call, WHAT)?;
        let key = key.0.get(WHAT)?;
        let (message, secret) =
            key.encapsulate().ok_or_else(|| Error::runtime(format!("{WHAT}: making the secret failed")))?;
        let secret = SharedSecret::new(secret, &key, &message, place);
        Ok(Encapsulated(NewBuffer(message), secret))
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_derived_key_depends_on_everything_the_peers_agreed() {
        let agreed = |public: &[u8], message: &[u8]| Agreed {
            secret: Zeroizing::new(vec![7; 32]),
            transcript: provider::sha384(&[public, message]),
        };
        let base = agreed(b"public", b"message").derive(Cipher::Aes256Gcm, b"v1").unwrap();
        assert_eq!(agreed(b"public", b"message").derive(Cipher::Aes256Gcm, b"v1").unwrap(), base);
        for other in [
            agreed(b"Public", b"message").derive(Cipher::Aes256Gcm, b"v1"),
            agreed(b"public", b"Message").derive(Cipher::Aes256Gcm, b"v1"),
            agreed(b"public", b"message").derive(Cipher::ChaCha20Poly1305, b"v1"),
            agreed(b"public", b"message").derive(Cipher::Aes256Gcm, b"v2"),
        ] {
            assert_ne!(other.unwrap(), base);
        }
    }
}
