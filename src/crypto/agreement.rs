//! Key agreement: `dream.crypto.AgreementKey`, its public half, and the secret two sides share.

use std::ffi::c_int;

use zeroize::Zeroizing;

use super::hybrid::{self, KeyPair, PRIVATE_BYTES, PUBLIC_BYTES};
use super::provider::{self, HkdfHash, KEY_BYTES};
use super::{Key, Keys, MODULE, Place, SecretBuffer, aead, bytes};
use crate::bind::{Call, Return};
use crate::convert::{BytesView, NewBuffer, Push};
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, ModuleInstaller, TagPolicy};
use crate::userdata::{Owned, Userdata, push_owned};

/// The one algorithm: the hybrid the module is named for.
const ALGORITHM: &str = "mlkem1024-p384";

/// `dream.crypto.AgreementKey`: a private key that turns messages into shared secrets.
pub struct AgreementKey {
    pair: KeyPair,
    place: Place,
}

// SAFETY: plain Rust data and a count, no Lua references, no Lua API in `Drop`.
unsafe impl Userdata for AgreementKey {
    const NAME: &'static str = "dream.crypto.AgreementKey";
}

/// `dream.crypto.AgreementPublicKey`: the half a peer makes messages with.
pub struct AgreementPublicKey {
    key: hybrid::PublicKey,
    #[allow(dead_code, reason = "held for its Drop, which gives the runtime's place back")]
    place: Place,
}

// SAFETY: as `AgreementKey`.
unsafe impl Userdata for AgreementPublicKey {
    const NAME: &'static str = "dream.crypto.AgreementPublicKey";
}

/// `dream.crypto.SharedSecret`: what both sides hold after an agreement. It only derives keys.
pub struct SharedSecret {
    secret: Zeroizing<Vec<u8>>,
    place: Place,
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
            let place = key.place.keys().place(call, "dream.crypto.AgreementKey:publicKey")?;
            Ok(Owned(AgreementPublicKey { key: key.pair.public().clone(), place }))
        })
        .signature("(self): dream_crypto_AgreementPublicKey")
        .doc("The public half, which the peer needs.");
    private
        .method(
            "decapsulate",
            |key: &AgreementKey, call: &Call<'_>, message: BytesView<'_>| -> Result<Option<Owned<SharedSecret>>> {
                let place = key.place.keys().place(call, "dream.crypto.AgreementKey:decapsulate")?;
                // SAFETY: decapsulating reads the view and calls nothing.
                let secret = key.pair.decapsulate(unsafe { bytes(&message) });
                Ok(secret.map(|secret| Owned(SharedSecret { secret, place })))
            },
        )
        .signature("(self, message: buffer | string): dream_crypto_SharedSecret?")
        .doc("The secret message carries, or nil when it is malformed. An altered message usually gives a different secret instead, and then what the peer sealed does not open.");
    private
        .method("exportSecret", |key: &AgreementKey| -> Result<SecretBuffer> {
            key.pair
                .export()
                .map(SecretBuffer)
                .ok_or_else(|| Error::runtime("dream.crypto.AgreementKey:exportSecret: writing the key failed"))
        })
        .signature("(self): buffer")
        .doc("The private key's 3216 bytes, for the host to store and importAgreementKey to read.");

    let mut public = d.userdata::<AgreementPublicKey>(AgreementPublicKey::NAME);
    public.tag(TagPolicy::Never).doc("The public half of an agreement key. It does not say whose it is.");
    public.getter("algorithm", |_: &AgreementPublicKey| ALGORITHM).signature("\"mlkem1024-p384\"");
    public
        .method("export", |key: &AgreementPublicKey| NewBuffer(key.key.bytes().to_vec()))
        .signature("(self): buffer")
        .doc("The public key's 1665 bytes, to send to the peer.");

    let mut secret = d.userdata::<SharedSecret>(SharedSecret::NAME);
    secret.tag(TagPolicy::Never).doc("What both sides hold after an agreement. It only derives keys.");
    secret
        .method(
            "deriveKey",
            |secret: &SharedSecret, call: &Call<'_>, name: &str, info: BytesView<'_>| -> Result<Owned<Key>> {
                const WHAT: &str = "dream.crypto.SharedSecret:deriveKey";
                let cipher = aead::cipher(WHAT, name)?;
                let place = secret.place.keys().place(call, WHAT)?;
                // SAFETY: HKDF reads the view and calls nothing.
                let info = unsafe { bytes(&info) };
                let derived = HkdfHash::named("sha384")
                    .and_then(|hash| provider::hkdf(hash, &secret.secret, &[], info, KEY_BYTES))
                    .ok_or_else(|| Error::runtime(format!("{WHAT}: deriving the key failed")))?;
                Key::new(WHAT, cipher, derived, place).map(Owned)
            },
        )
        .signature("(self, algorithm: dream_crypto_Cipher, info: buffer | string): dream_crypto_Key")
        .doc("The key for the purpose info names, by HKDF with SHA-384 and no salt. Both sides give the same info. Use another for every purpose, and one for each direction.");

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
        Ok(Owned(AgreementKey { pair, place }))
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
            Ok(Owned(AgreementKey { pair, place }))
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
            Ok(Owned(AgreementPublicKey { key, place }))
        },
    )?;
    let shared = keys.clone();
    module.function("encapsulate", move |call: &Call<'_>, key: &AgreementPublicKey| -> Result<Encapsulated> {
        const WHAT: &str = "dream.crypto.encapsulate";
        let place = shared.place(call, WHAT)?;
        let (message, secret) =
            key.key.encapsulate().ok_or_else(|| Error::runtime(format!("{WHAT}: making the secret failed")))?;
        Ok(Encapsulated(NewBuffer(message), SharedSecret { secret, place }))
    })?;
    Ok(())
}
