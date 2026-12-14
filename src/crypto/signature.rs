//! Signatures: `dream.crypto.SigningKey` and `dream.crypto.VerifyingKey`.

use super::provider::{self, SigningPair};
use super::{DESTROY, Held, Keys, MODULE, SecretBuffer, bytes, check_key_length};
use crate::bind::Call;
use crate::bytes::crypto::key_der;
use crate::convert::{BytesView, NewBuffer};
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, ModuleInstaller, TagPolicy};
use crate::userdata::{Owned, Userdata};

/// `dream.crypto.SigningKey`: a private key that signs, and its public half.
pub struct SigningKey {
    name: &'static str,
    pair: Held<SigningPair>,
}

// SAFETY: plain Rust data and a count, no Lua references, no Lua API in `Drop`.
unsafe impl Userdata for SigningKey {
    const NAME: &'static str = "dream.crypto.SigningKey";
}

/// `dream.crypto.VerifyingKey`: a public key that checks signatures of one algorithm.
pub struct VerifyingKey {
    name: &'static str,
    key: Held<provider::VerifyingKey>,
}

// SAFETY: as `SigningKey`.
unsafe impl Userdata for VerifyingKey {
    const NAME: &'static str = "dream.crypto.VerifyingKey";
}

pub(super) fn describe(d: &mut ExtensionDescriptor) {
    d.type_alias("dream_crypto_SigningAlgorithm", "\"ml-dsa-87\" | \"ecdsa-p384\" | \"rsa-pss-sha384\"");
    d.type_alias(
        "dream_crypto_VerifyingAlgorithm",
        "dream_crypto_SigningAlgorithm | \"ml-dsa-65\" | \"ml-dsa-44\" | \"ecdsa-p384-der\" | \"ecdsa-p256\" | \"ecdsa-p256-der\" | \"ed25519\" | \"rsa-pss-sha256\" | \"rsa-pss-sha512\" | \"rsa-pkcs1-sha256\" | \"rsa-pkcs1-sha384\" | \"rsa-pkcs1-sha512\"",
    );
    let mut signing = d.userdata::<SigningKey>(SigningKey::NAME);
    signing
        .tag(TagPolicy::Never)
        .doc("A private key that signs. Its bytes leave only through exportSecret, and are wiped when the handle is collected.");
    signing.getter("algorithm", |key: &SigningKey| key.name).signature("dream_crypto_SigningAlgorithm");
    signing
        .method("sign", |key: &SigningKey, data: BytesView<'_>| -> Result<NewBuffer> {
            const WHAT: &str = "dream.crypto.SigningKey:sign";
            // SAFETY: signing reads the view and calls nothing.
            key.pair
                .get(WHAT)?
                .sign(unsafe { bytes(&data) })
                .map(NewBuffer)
                .ok_or_else(|| Error::runtime(format!("{WHAT}: signing failed")))
        })
        .signature("(self, data: buffer | string): buffer")
        .doc("The signature of data. All three algorithms are randomized: every call signs afresh, and every signature verifies.");
    signing
        .method("publicKey", |key: &SigningKey, call: &Call<'_>| -> Result<Owned<VerifyingKey>> {
            const WHAT: &str = "dream.crypto.SigningKey:publicKey";
            let place = key.pair.place(call, WHAT)?;
            let public = key
                .pair
                .get(WHAT)?
                .verifying()
                .ok_or_else(|| Error::runtime(format!("{WHAT}: reading the public key failed")))?;
            Ok(Owned(VerifyingKey { name: public.name(), key: Held::new(public, place) }))
        })
        .signature("(self): dream_crypto_VerifyingKey")
        .doc("The public half, which anyone may have.");
    signing
        .method("exportSecret", |key: &SigningKey| -> Result<SecretBuffer> {
            const WHAT: &str = "dream.crypto.SigningKey:exportSecret";
            key.pair.get(WHAT)?.export().map(SecretBuffer).ok_or_else(|| {
                Error::runtime(format!("{WHAT}: this key was imported without its seed and cannot be exported"))
            })
        })
        .signature("(self): buffer")
        .doc("The private key as PKCS#8 DER, for the host to store. Anyone who reads it can sign as its owner.");

    signing.method("destroy", |key: &SigningKey| key.pair.destroy()).signature("(self)").doc(DESTROY);

    let mut verifying = d.userdata::<VerifyingKey>(VerifyingKey::NAME);
    verifying.tag(TagPolicy::Never).doc("A public key that checks signatures of one algorithm.");
    verifying.getter("algorithm", |key: &VerifyingKey| key.name).signature("dream_crypto_VerifyingAlgorithm");
    verifying
        .method("verify", |key: &VerifyingKey, data: BytesView<'_>, signature: BytesView<'_>| -> Result<bool> {
            let key = key.key.get("dream.crypto.VerifyingKey:verify")?;
            // SAFETY: verifying reads both views and calls nothing.
            Ok(key.verify(unsafe { bytes(&data) }, unsafe { bytes(&signature) }))
        })
        .signature("(self, data: buffer | string, signature: buffer | string): boolean")
        .doc("Whether signature is this key's signature of data. It never says why not.");
    verifying
        .method("export", |key: &VerifyingKey| -> Result<NewBuffer> {
            const WHAT: &str = "dream.crypto.VerifyingKey:export";
            key.key
                .get(WHAT)?
                .export()
                .map(NewBuffer)
                .ok_or_else(|| Error::runtime(format!("{WHAT}: writing the key failed")))
        })
        .signature("(self): buffer")
        .doc("The public key as SubjectPublicKeyInfo DER, which importVerifyingKey and other tools read.");

    verifying.method("destroy", |key: &VerifyingKey| key.key.destroy()).signature("(self)").doc(DESTROY);

    d.module(MODULE)
        .installed("generateSigningKey")
        .signature("(algorithm: \"ml-dsa-87\" | \"ecdsa-p384\" | \"rsa-3072\" | \"rsa-4096\") -> dream_crypto_SigningKey")
        .doc("A new random key pair. An RSA one takes up to a few seconds to find, signs with PSS and SHA-384, and reports rsa-pss-sha384.")
        .installed("importSigningKey")
        .signature("(algorithm: dream_crypto_SigningAlgorithm, privateKey: buffer | string) -> dream_crypto_SigningKey")
        .doc("An unencrypted private key in PEM or DER: PKCS#8, or SEC1 for ecdsa-p384, or PKCS#1 for rsa-pss-sha384, whose keys have 3072 bits or more.")
        .installed("importVerifyingKey")
        .signature("(algorithm: dream_crypto_VerifyingAlgorithm, publicKey: buffer | string) -> dream_crypto_VerifyingKey")
        .doc("A public key: SubjectPublicKeyInfo in PEM or DER, or the algorithm's raw bytes. RSA keys have 2048 bits or more.");
}

pub(super) fn install(module: &mut ModuleInstaller<'_>, keys: &Keys) -> Result<()> {
    let shared = keys.clone();
    module.function("generateSigningKey", move |call: &Call<'_>, name: &str| -> Result<Owned<SigningKey>> {
        const WHAT: &str = "dream.crypto.generateSigningKey";
        let place = shared.place(call, WHAT)?;
        let pair = SigningPair::generate(name)
            .ok_or_else(|| Error::runtime(format!("{WHAT}: '{name}' is not one of {}", SigningPair::GENERATED)))?
            .ok_or_else(|| Error::runtime(format!("{WHAT}: making the key failed")))?;
        Ok(Owned(SigningKey { name: pair.name(), pair: Held::new(pair, place) }))
    })?;
    let shared = keys.clone();
    module.function(
        "importSigningKey",
        move |call: &Call<'_>, name: &str, given: BytesView<'_>| -> Result<Owned<SigningKey>> {
            const WHAT: &str = "dream.crypto.importSigningKey";
            let (form, labels) = SigningPair::import_form(name)
                .ok_or_else(|| Error::runtime(format!("{WHAT}: '{name}' is not one of {}", SigningPair::IMPORTED)))?;
            check_key_length(WHAT, given.len())?;
            // SAFETY: the copy reads the view and calls nothing.
            let der = key_der(unsafe { bytes(&given) }, WHAT, form, labels)?;
            let place = shared.place(call, WHAT)?;
            let pair = SigningPair::import(name, &der)
                .ok_or_else(|| Error::runtime(format!("{WHAT}: the key is not {form}")))?;
            Ok(Owned(SigningKey { name: pair.name(), pair: Held::new(pair, place) }))
        },
    )?;
    let shared = keys.clone();
    module.function(
        "importVerifyingKey",
        move |call: &Call<'_>, name: &str, given: BytesView<'_>| -> Result<Owned<VerifyingKey>> {
            const WHAT: &str = "dream.crypto.importVerifyingKey";
            if !provider::VerifyingKey::knows(name) {
                return Err(Error::runtime(format!(
                    "{WHAT}: '{name}' is not one of {}",
                    provider::VerifyingKey::NAMES
                )));
            }
            check_key_length(WHAT, given.len())?;
            // SAFETY: the copy reads the view and calls nothing.
            let der = key_der(unsafe { bytes(&given) }, WHAT, "a public key", &["PUBLIC KEY", "RSA PUBLIC KEY"])?;
            let place = shared.place(call, WHAT)?;
            let key = provider::VerifyingKey::import(name, &der)
                .ok_or_else(|| Error::runtime(format!("{WHAT}: the key is not a usable {name} public key")))?;
            Ok(Owned(VerifyingKey { name: key.name(), key: Held::new(key, place) }))
        },
    )?;
    Ok(())
}
