//! Secure randomness, keyed digests and signatures (feature `bytes-crypto`): bytes from the
//! operating system's CSPRNG, and through AWS-LC, the library `@dream/tls` already links, HMAC with
//! a verification that compares in constant time, PKCS#1 v1.5 RSA signing, and ECDSA signing.
//!
//! These are the primitives protocols need around a transport (a WebSocket mask, a nonce, a
//! webhook signature, a signed token), not a cryptography library: no ciphers, no key generation,
//! no key storage, no choice of random source.

use aws_lc_rs::hmac;
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{self, EcdsaKeyPair, RsaKeyPair};
use zeroize::Zeroizing;

use crate::convert::{BytesView, Exact, NewBuffer};
use crate::error::{Error, Result};
use crate::extension::ModuleDecl;

/// The most bytes one `bytes.random` call returns.
pub const MAX_RANDOM_BYTES: usize = 65_536;

/// The bytes of a view for the duration of a call that never touches Lua.
///
/// # Safety
///
/// The caller neither calls into Lua nor writes any buffer while the slice lives.
#[inline]
unsafe fn bytes<'a>(view: &'a BytesView<'a>) -> &'a [u8] {
    // SAFETY: forwarded contract.
    unsafe { view.bytes_unchecked() }
}

/// Fills `data` from the operating system's CSPRNG. AWS-LC's own generator also asks the processor
/// for entropy on every call, which costs microseconds on some Intel ones.
pub(crate) fn fill_random(data: &mut [u8], what: &str) -> Result<()> {
    getrandom::fill(data).map_err(|_| Error::runtime(format!("{what}: the operating system's random source failed")))
}

/// `count` bytes from the operating system's CSPRNG.
///
/// # Errors
///
/// A count past [`MAX_RANDOM_BYTES`], or an operating system that has no randomness to give.
pub fn random(count: usize) -> Result<Vec<u8>> {
    if count > MAX_RANDOM_BYTES {
        return Err(Error::runtime(format!(
            "bytes.random: {count} bytes is more than the {MAX_RANDOM_BYTES} one call returns"
        )));
    }
    let mut data = vec![0; count];
    fill_random(&mut data, "bytes.random")?;
    Ok(data)
}

fn algorithm(name: &str, what: &str) -> Result<hmac::Algorithm> {
    match name {
        "sha1" => Ok(hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY),
        "sha256" => Ok(hmac::HMAC_SHA256),
        "sha384" => Ok(hmac::HMAC_SHA384),
        "sha512" => Ok(hmac::HMAC_SHA512),
        other => Err(Error::runtime(format!("{what}: '{other}' is not one of sha1, sha256, sha384, sha512"))),
    }
}

/// The HMAC of `data` under `key` with `name`'s digest.
///
/// # Errors
///
/// An algorithm other than sha1, sha256, sha384 or sha512.
pub fn sign(data: &[u8], key: &[u8], name: &str) -> Result<Vec<u8>> {
    let key = hmac::Key::new(algorithm(name, "bytes.hmac")?, key);
    Ok(hmac::sign(&key, data).as_ref().to_vec())
}

/// Whether `tag` is the HMAC of `data` under `key`, compared in constant time.
///
/// # Errors
///
/// As [`sign`].
pub fn verify(data: &[u8], key: &[u8], name: &str, tag: &[u8]) -> Result<bool> {
    let key = hmac::Key::new(algorithm(name, "bytes.hmacVerify")?, key);
    Ok(hmac::verify(&key, data, tag).is_ok())
}

/// The DER bytes of `key`: as given, or the base64 body of a PEM block labelled one of `labels`.
/// `what` names the caller and `kind` the key it wants ("an unencrypted RSA private key") in
/// errors, which never quote the key.
pub(crate) fn key_der(key: &[u8], what: &str, kind: &str, labels: &[&str]) -> Result<Zeroizing<Vec<u8>>> {
    let trimmed = key.trim_ascii_start();
    if !trimmed.starts_with(b"-----BEGIN ") {
        return Ok(Zeroizing::new(key.to_vec()));
    }

    let text =
        std::str::from_utf8(trimmed).map_err(|_| Error::runtime(format!("{what}: the PEM text is not UTF-8")))?;
    // The label ends on its own line. Without that, a damaged BEGIN line would run on to the END
    // line, and the error below would quote the key.
    let (found, rest) = text["-----BEGIN ".len()..]
        .split_once("-----")
        .filter(|(label, _)| {
            label.len() <= 32
                && label.bytes().all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b' ')
        })
        .ok_or_else(|| Error::runtime(format!("{what}: the PEM text has no whole BEGIN line")))?;
    let Some(label) = labels.iter().copied().find(|label| *label == found) else {
        return Err(Error::runtime(format!(
            "{what}: a PEM '{found}' block is not {kind}; expected {}",
            labels.join(" or ")
        )));
    };

    let (body, _) = rest
        .split_once(&format!("-----END {label}-----"))
        .ok_or_else(|| Error::runtime(format!("{what}: the PEM text has no END {label} line")))?;
    let body = Zeroizing::new(body.bytes().filter(|byte| !byte.is_ascii_whitespace()).collect::<Vec<u8>>());
    let mut der = Zeroizing::new(Vec::new());
    super::decode_base64_into(&body, what, &mut der)
        .map_err(|_| Error::runtime(format!("{what}: the PEM body is not base64")))?;
    Ok(der)
}

/// The PKCS#1 v1.5 RSA signature of `data` under `key` with `name`'s digest: RS256, RS384 or
/// RS512 as JSON Web Tokens name them.
///
/// # Errors
///
/// A digest other than sha256, sha384 or sha512, or a key that isn't an RSA private key of at
/// least 2048 bits as PKCS#8 or PKCS#1, in DER or PEM.
pub fn sign_rsa(data: &[u8], key: &[u8], name: &str) -> Result<Vec<u8>> {
    let padding: &'static dyn signature::RsaEncoding = match name {
        "sha256" => &signature::RSA_PKCS1_SHA256,
        "sha384" => &signature::RSA_PKCS1_SHA384,
        "sha512" => &signature::RSA_PKCS1_SHA512,
        other => return Err(Error::runtime(format!("bytes.rsaSign: '{other}' is not one of sha256, sha384, sha512"))),
    };
    let der = key_der(key, "bytes.rsaSign", "an unencrypted RSA private key", &["PRIVATE KEY", "RSA PRIVATE KEY"])?;
    let pair = RsaKeyPair::from_pkcs8(&der).or_else(|_| RsaKeyPair::from_der(&der)).map_err(|rejected| {
        Error::runtime(format!(
            "bytes.rsaSign: the key is not an RSA private key of 2048 to 8192 bits as PKCS#8 or PKCS#1 ({rejected})"
        ))
    })?;
    let mut signed = vec![0; pair.public_modulus_len()];
    pair.sign(padding, &SystemRandom::new(), data, &mut signed)
        .map_err(|_| Error::runtime("bytes.rsaSign: signing failed"))?;
    Ok(signed)
}

/// The ECDSA signature of `data` under `key` with `name`'s digest, `r` and `s` each fixed-width
/// and big-endian, one after the other: ES256 (a P-256 key, `sha256`) or ES384 (a P-384 key,
/// `sha384`) as JSON Web Tokens name them. ECDSA is randomized: two signatures of the same data
/// differ, and both verify.
///
/// # Errors
///
/// A digest other than sha256 or sha384, or a key that isn't a private key on that digest's curve
/// as PKCS#8 or SEC1, in DER or PEM.
pub fn sign_ecdsa(data: &[u8], key: &[u8], name: &str) -> Result<Vec<u8>> {
    const WHAT: &str = "bytes.ecdsaSign";
    let (algorithm, curve): (&'static signature::EcdsaSigningAlgorithm, _) = match name {
        "sha256" => (&signature::ECDSA_P256_SHA256_FIXED_SIGNING, "P-256"),
        "sha384" => (&signature::ECDSA_P384_SHA384_FIXED_SIGNING, "P-384"),
        other => return Err(Error::runtime(format!("{WHAT}: '{other}' is not one of sha256, sha384"))),
    };
    let der = key_der(key, WHAT, "an unencrypted EC private key", &["PRIVATE KEY", "EC PRIVATE KEY"])?;
    // Reads PKCS#8, then SEC1, and checks the curve either way.
    let pair = EcdsaKeyPair::from_private_key_der(algorithm, &der).map_err(|rejected| {
        Error::runtime(format!("{WHAT}: the key is not a {curve} private key as PKCS#8 or SEC1 ({rejected})"))
    })?;
    pair.sign(&SystemRandom::new(), data)
        .map(|signed| signed.as_ref().to_vec())
        .map_err(|_| Error::runtime(format!("{WHAT}: signing failed")))
}

pub(crate) fn describe(module: &mut ModuleDecl) {
    module
        .function("random", |count: Exact<i64>| -> Result<NewBuffer> {
            let count = usize::try_from(count.0)
                .map_err(|_| Error::runtime(format!("bytes.random: {} is not a count of bytes", count.0)))?;
            random(count).map(NewBuffer)
        })
        .signature("(count: number) -> buffer")
        .doc("count bytes (at most 65536) from the operating system's CSPRNG, for keys, nonces and masks.")
        .function("hmac", |data: BytesView<'_>, key: BytesView<'_>, name: &str| -> Result<NewBuffer> {
            // SAFETY: HMAC reads both views and calls nothing.
            sign(unsafe { bytes(&data) }, unsafe { bytes(&key) }, name).map(NewBuffer)
        })
        .signature("(data: buffer | string, key: buffer | string, algorithm: string) -> buffer")
        .doc("The raw HMAC of data under key; algorithm is sha1, sha256, sha384 or sha512.")
        .function(
            "hmacVerify",
            |data: BytesView<'_>, key: BytesView<'_>, name: &str, tag: BytesView<'_>| -> Result<bool> {
                // SAFETY: as `hmac`.
                verify(unsafe { bytes(&data) }, unsafe { bytes(&key) }, name, unsafe { bytes(&tag) })
            },
        )
        .signature("(data: buffer | string, key: buffer | string, algorithm: string, tag: buffer | string) -> boolean")
        .doc("Whether tag is the raw HMAC of data under key, compared in constant time.")
        .function("rsaSign", |data: BytesView<'_>, key: BytesView<'_>, name: &str| -> Result<NewBuffer> {
            // SAFETY: signing reads both views and calls nothing.
            sign_rsa(unsafe { bytes(&data) }, unsafe { bytes(&key) }, name).map(NewBuffer)
        })
        .signature("(data: buffer | string, privateKey: buffer | string, algorithm: string) -> buffer")
        .doc("The raw PKCS#1 v1.5 RSA signature of data (RS256, RS384 or RS512 for algorithm sha256, sha384 or sha512) under an RSA private key of at least 2048 bits, PKCS#8 or PKCS#1, PEM or DER.")
        .function("ecdsaSign", |data: BytesView<'_>, key: BytesView<'_>, name: &str| -> Result<NewBuffer> {
            // SAFETY: signing reads both views and calls nothing.
            sign_ecdsa(unsafe { bytes(&data) }, unsafe { bytes(&key) }, name).map(NewBuffer)
        })
        .signature("(data: buffer | string, privateKey: buffer | string, algorithm: string) -> buffer")
        .doc("The raw ECDSA signature of data, r then s fixed-width (ES256 for algorithm sha256 under a P-256 key, ES384 for sha384 under a P-384 key), from a PKCS#8 or SEC1 key, PEM or DER. Randomized: every call signs afresh.");
}

#[cfg(test)]
mod tests {
    use super::key_der;

    #[test]
    fn pem_text_must_be_well_formed() {
        let read = |text: &str| key_der(text.as_bytes(), "test", "a key", &["PRIVATE KEY"]);
        assert_eq!(read("-----BEGIN PRIVATE KEY-----\nAAEC\n-----END PRIVATE KEY-----\n").unwrap()[..], [0, 1, 2]);
        for text in [
            "-----BEGIN PRIVATE KEY-----END PRIVATE KEY-----",
            "-----BEGIN PRIVATE KEY-----\nAAEC\n",
            "-----BEGIN PRIVATE KEY----\nAAEC\n-----END PRIVATE KEY-----\n",
            "-----BEGIN PUBLIC KEY-----\nAAEC\n-----END PUBLIC KEY-----\n",
        ] {
            let error = read(text).unwrap_err().to_string();
            assert!(!error.contains("AAEC"), "{error}");
        }
    }
}
