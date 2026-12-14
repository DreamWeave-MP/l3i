//! HKDF (RFC 5869): keys from a shared secret.

use super::provider::{self, HkdfHash, KEY_BYTES};
use super::{Key, Keys, MODULE, aead, option_bytes};
use crate::bind::Call;
use crate::convert::BytesView;
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, ModuleInstaller};
use crate::options::Options;
use crate::stack::ValueView;
use crate::userdata::Owned;

const WHAT: &str = "dream.crypto.hkdf";
/// The least a secret may be. A shorter one can be guessed whatever it is.
const LEAST_SECRET_BYTES: usize = 16;

pub(super) fn describe(d: &mut ExtensionDescriptor) {
    d.type_alias(
        "dream_crypto_HkdfOptions",
        "{ algorithm: dream_crypto_Cipher, info: buffer | string, salt: (buffer | string)?, hash: (\"sha256\" | \"sha384\" | \"sha512\")? }",
    );
    d.module(MODULE)
        .installed("hkdf")
        .signature("(secret: buffer | string, options: dream_crypto_HkdfOptions) -> dream_crypto_Key")
        .doc("The key HKDF derives from secret for one purpose, which info names: the same secret gives an unrelated key for every info. secret must be hard to guess already; a password is not. It is plain RFC 5869, so the algorithm is not part of it: name that in info too when one secret makes keys for both ciphers. hash is sha384 unless given.");
}

pub(super) fn install(module: &mut ModuleInstaller<'_>, keys: &Keys) -> Result<()> {
    let shared = keys.clone();
    module.function(
        "hkdf",
        move |call: &Call<'_>, secret: BytesView<'_>, options: ValueView<'_>| -> Result<Owned<Key>> {
            let (cipher, hash, info, salt) = Options::read(call, options, WHAT, |o| {
                let cipher = aead::cipher(WHAT, &o.required::<String>("algorithm")?)?;
                let hash = o.or("hash", "sha384".to_owned())?;
                let hash = HkdfHash::named(&hash)
                    .ok_or_else(|| Error::runtime(format!("{WHAT}: '{hash}' is not one of sha256, sha384, sha512")))?;
                let info = o.with_required("info", option_bytes)?;
                let salt = o.with_optional("salt", option_bytes)?;
                Ok((cipher, hash, info, salt))
            })?;
            if secret.len() < LEAST_SECRET_BYTES {
                return Err(Error::runtime(format!(
                    "{WHAT}: a secret is at least {LEAST_SECRET_BYTES} bytes, got {}",
                    secret.len()
                )));
            }
            let place = shared.place(call, WHAT)?;
            let salt = salt.as_ref().map_or(&[][..], |salt| salt.as_slice());
            // SAFETY: HKDF reads the view and calls nothing.
            let derived = provider::hkdf(hash, unsafe { super::bytes(&secret) }, salt, &info, KEY_BYTES)
                .ok_or_else(|| Error::runtime(format!("{WHAT}: deriving the key failed")))?;
            Key::new(WHAT, cipher, derived, place).map(Owned)
        },
    )?;
    Ok(())
}
