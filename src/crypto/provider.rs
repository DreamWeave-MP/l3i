//! AWS-LC behind this module's own types: with `hybrid.rs`, the only file here that names
//! `aws_lc_rs`.
//!
//! Every key below lives on AWS-LC's heap or in a `Zeroizing` buffer. AWS-LC wipes each
//! allocation before it frees it, so a dropped key leaves nothing readable behind.

use aws_lc_rs::aead::{self, Aad, LessSafeKey, Nonce, UnboundKey};
use aws_lc_rs::constant_time::verify_slices_are_equal;
use aws_lc_rs::digest;
use aws_lc_rs::encoding::{AsDer, Pkcs8V1Der, PublicKeyX509Der};
use aws_lc_rs::hkdf;
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::rsa::KeySize;
use aws_lc_rs::signature::{
    self, EcdsaKeyPair, KeyPair, ParsedPublicKey, PqdsaKeyPair, RsaKeyPair, RsaSubjectPublicKey, VerificationAlgorithm,
};
use zeroize::Zeroizing;

/// The bytes of a nonce of either cipher.
pub(super) const NONCE_BYTES: usize = aead::NONCE_LEN;
/// The bytes of a tag of either cipher.
pub(super) const TAG_BYTES: usize = 16;
/// The bytes of a key of either cipher.
pub(super) const KEY_BYTES: usize = 32;

/// The smallest RSA key that signs, and the smallest that verifies.
const RSA_SIGNING_BITS: usize = 3072;
const RSA_VERIFYING_BITS: usize = 2048;

/// Whether two secrets are equal, in a time that depends on their lengths alone.
pub(super) fn same(a: &[u8], b: &[u8]) -> bool {
    verify_slices_are_equal(a, b).is_ok()
}

/// An authenticated cipher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cipher {
    Aes256Gcm,
    ChaCha20Poly1305,
}

impl Cipher {
    pub(super) const NAMES: &'static str = "aes-256-gcm, chacha20-poly1305";

    pub(super) fn named(name: &str) -> Option<Cipher> {
        match name {
            "aes-256-gcm" => Some(Cipher::Aes256Gcm),
            "chacha20-poly1305" => Some(Cipher::ChaCha20Poly1305),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Cipher::Aes256Gcm => "aes-256-gcm",
            Cipher::ChaCha20Poly1305 => "chacha20-poly1305",
        }
    }
}

/// A cipher's key, ready to use.
pub(super) struct CipherKey(LessSafeKey);

impl CipherKey {
    /// `None` unless `bytes` is [`KEY_BYTES`] long.
    pub(super) fn new(cipher: Cipher, bytes: &[u8]) -> Option<CipherKey> {
        let algorithm = match cipher {
            Cipher::Aes256Gcm => &aead::AES_256_GCM,
            Cipher::ChaCha20Poly1305 => &aead::CHACHA20_POLY1305,
        };
        UnboundKey::new(algorithm, bytes).ok().map(|key| CipherKey(LessSafeKey::new(key)))
    }

    /// `prefix`, then the ciphertext of `plaintext`, then its tag. `None` when the plaintext is
    /// longer than the cipher allows under one nonce.
    pub(super) fn seal(
        &self,
        nonce: [u8; NONCE_BYTES],
        associated: &[u8],
        plaintext: &[u8],
        prefix: &[u8],
    ) -> Option<Vec<u8>> {
        // Reserved whole, so growing never leaves a copy of the plaintext behind.
        // Wiped if sealing fails, while it still holds the plaintext.
        let mut out = Zeroizing::new(Vec::with_capacity(prefix.len() + plaintext.len() + TAG_BYTES));
        out.extend_from_slice(prefix);
        out.extend_from_slice(plaintext);
        let nonce = Nonce::assume_unique_for_key(nonce);
        let tag = self.0.seal_in_place_separate_tag(nonce, Aad::from(associated), &mut out[prefix.len()..]).ok()?;
        out.extend_from_slice(tag.as_ref());
        Some(std::mem::take(&mut *out))
    }

    /// The plaintext of `sealed` (ciphertext, then tag), or `None` if it doesn't authenticate.
    pub(super) fn open(
        &self,
        nonce: [u8; NONCE_BYTES],
        associated: &[u8],
        sealed: &[u8],
    ) -> Option<Zeroizing<Vec<u8>>> {
        let mut out = Zeroizing::new(sealed.to_vec());
        let nonce = Nonce::assume_unique_for_key(nonce);
        let length = self.0.open_in_place(nonce, Aad::from(associated), &mut out).ok()?.len();
        out.truncate(length);
        Some(out)
    }
}

/// SHA-384 of `parts`, one after the other.
pub(super) fn sha384(parts: &[&[u8]]) -> [u8; 48] {
    let mut context = digest::Context::new(&digest::SHA384);
    for part in parts {
        context.update(part);
    }
    context.finish().as_ref().try_into().expect("SHA-384 gives 48 bytes")
}

/// The digest HKDF runs over.
#[derive(Clone, Copy)]
pub(super) struct HkdfHash(hkdf::Algorithm);

impl HkdfHash {
    pub(super) fn named(name: &str) -> Option<HkdfHash> {
        match name {
            "sha256" => Some(HkdfHash(hkdf::HKDF_SHA256)),
            "sha384" => Some(HkdfHash(hkdf::HKDF_SHA384)),
            "sha512" => Some(HkdfHash(hkdf::HKDF_SHA512)),
            _ => None,
        }
    }
}

/// An output length for HKDF.
struct Length(usize);

impl hkdf::KeyType for Length {
    fn len(&self) -> usize {
        self.0
    }
}

/// HKDF (RFC 5869), extract then expand. `None` past 255 blocks of output.
pub(super) fn hkdf(
    hash: HkdfHash,
    secret: &[u8],
    salt: &[u8],
    info: &[u8],
    length: usize,
) -> Option<Zeroizing<Vec<u8>>> {
    let mut out = Zeroizing::new(vec![0; length]);
    let key = hkdf::Salt::new(hash.0, salt).extract(secret);
    key.expand(&[info], Length(length)).ok()?.fill(&mut out).ok()?;
    Some(out)
}

/// A key pair that signs.
pub(super) enum SigningPair {
    MlDsa87(PqdsaKeyPair),
    EcdsaP384(EcdsaKeyPair),
    RsaPss(RsaKeyPair),
}

impl SigningPair {
    pub(super) const GENERATED: &'static str = "ml-dsa-87, ecdsa-p384, rsa-3072, rsa-4096";
    pub(super) const IMPORTED: &'static str = "ml-dsa-87, ecdsa-p384, rsa-pss-sha384";

    /// `None` for an algorithm not in [`SigningPair::GENERATED`], `Some(None)` when making the key
    /// failed.
    #[allow(clippy::option_option, reason = "an unknown name and a failure are different errors")]
    pub(super) fn generate(name: &str) -> Option<Option<SigningPair>> {
        Some(match name {
            "ml-dsa-87" => PqdsaKeyPair::generate(&signature::ML_DSA_87_SIGNING).ok().map(SigningPair::MlDsa87),
            "ecdsa-p384" => {
                EcdsaKeyPair::generate(&signature::ECDSA_P384_SHA384_FIXED_SIGNING).ok().map(SigningPair::EcdsaP384)
            }
            "rsa-3072" => RsaKeyPair::generate(KeySize::Rsa3072).ok().map(SigningPair::RsaPss),
            "rsa-4096" => RsaKeyPair::generate(KeySize::Rsa4096).ok().map(SigningPair::RsaPss),
            _ => return None,
        })
    }

    /// What [`SigningPair::import`] reads for `name`, for errors, and the PEM labels it has.
    pub(super) fn import_form(name: &str) -> Option<(&'static str, &'static [&'static str])> {
        match name {
            "ml-dsa-87" => Some(("an ML-DSA-87 private key as PKCS#8", &["PRIVATE KEY"])),
            "ecdsa-p384" => Some(("a P-384 private key as PKCS#8 or SEC1", &["PRIVATE KEY", "EC PRIVATE KEY"])),
            "rsa-pss-sha384" => Some((
                "an RSA private key of 3072 to 8192 bits as PKCS#8 or PKCS#1",
                &["PRIVATE KEY", "RSA PRIVATE KEY"],
            )),
            _ => None,
        }
    }

    /// The key pair `der` holds, or `None` if it isn't what [`SigningPair::import_form`] names.
    pub(super) fn import(name: &str, der: &[u8]) -> Option<SigningPair> {
        match name {
            "ml-dsa-87" => PqdsaKeyPair::from_pkcs8(&signature::ML_DSA_87_SIGNING, der).ok().map(SigningPair::MlDsa87),
            "ecdsa-p384" => EcdsaKeyPair::from_private_key_der(&signature::ECDSA_P384_SHA384_FIXED_SIGNING, der)
                .ok()
                .map(SigningPair::EcdsaP384),
            "rsa-pss-sha384" => {
                let pair = RsaKeyPair::from_pkcs8(der).or_else(|_| RsaKeyPair::from_der(der)).ok()?;
                (rsa_bits(pair.public_key()) >= RSA_SIGNING_BITS).then_some(SigningPair::RsaPss(pair))
            }
            _ => None,
        }
    }

    /// The name [`VerifyingKey::import`] and [`SigningPair::import`] know this key's algorithm by.
    pub(super) fn name(&self) -> &'static str {
        match self {
            SigningPair::MlDsa87(_) => "ml-dsa-87",
            SigningPair::EcdsaP384(_) => "ecdsa-p384",
            SigningPair::RsaPss(_) => "rsa-pss-sha384",
        }
    }

    pub(super) fn sign(&self, data: &[u8]) -> Option<Vec<u8>> {
        match self {
            SigningPair::MlDsa87(pair) => {
                let mut signed = vec![0; signature::ML_DSA_87_SIGNING.signature_len()];
                let length = pair.sign(data, &mut signed).ok()?;
                signed.truncate(length);
                Some(signed)
            }
            SigningPair::EcdsaP384(pair) => {
                pair.sign(&SystemRandom::new(), data).ok().map(|signed| signed.as_ref().to_vec())
            }
            SigningPair::RsaPss(pair) => {
                let mut signed = vec![0; pair.public_modulus_len()];
                pair.sign(&signature::RSA_PSS_SHA384, &SystemRandom::new(), data, &mut signed).ok()?;
                Some(signed)
            }
        }
    }

    /// The private key as PKCS#8 DER. `None` for an ML-DSA key that was imported without its seed.
    pub(super) fn export(&self) -> Option<Zeroizing<Vec<u8>>> {
        match self {
            SigningPair::MlDsa87(pair) => pair.to_pkcs8v1().ok().map(|der| Zeroizing::new(der.as_ref().to_vec())),
            SigningPair::EcdsaP384(pair) => pair.to_pkcs8v1().ok().map(|der| Zeroizing::new(der.as_ref().to_vec())),
            SigningPair::RsaPss(pair) => {
                let der: Pkcs8V1Der<'_> = pair.as_der().ok()?;
                Some(Zeroizing::new(der.as_ref().to_vec()))
            }
        }
    }

    /// The public half, as the key that checks this one's signatures.
    pub(super) fn verifying(&self) -> Option<VerifyingKey> {
        let der: PublicKeyX509Der<'_> = match self {
            SigningPair::MlDsa87(pair) => pair.public_key().as_der().ok()?,
            SigningPair::EcdsaP384(pair) => pair.public_key().as_der().ok()?,
            SigningPair::RsaPss(pair) => pair.public_key().as_der().ok()?,
        };
        VerifyingKey::import(self.name(), der.as_ref())
    }
}

/// The bits of `key`'s modulus.
fn rsa_bits(key: &RsaSubjectPublicKey) -> usize {
    let modulus = key.modulus();
    let bytes = modulus.big_endian_without_leading_zero();
    bytes.first().map_or(0, |first| bytes.len() * 8 - first.leading_zeros() as usize)
}

/// A public key that checks signatures of one algorithm.
pub(super) struct VerifyingKey {
    name: &'static str,
    key: ParsedPublicKey,
}

impl VerifyingKey {
    pub(super) const NAMES: &'static str = "ml-dsa-87, ml-dsa-65, ml-dsa-44, ecdsa-p384, ecdsa-p384-der, ecdsa-p256, \
        ecdsa-p256-der, ed25519, rsa-pss-sha256, rsa-pss-sha384, rsa-pss-sha512, rsa-pkcs1-sha256, rsa-pkcs1-sha384, \
        rsa-pkcs1-sha512";

    fn algorithm(name: &str) -> Option<(&'static str, &'static dyn VerificationAlgorithm)> {
        Some(match name {
            "ml-dsa-87" => ("ml-dsa-87", &signature::ML_DSA_87),
            "ml-dsa-65" => ("ml-dsa-65", &signature::ML_DSA_65),
            "ml-dsa-44" => ("ml-dsa-44", &signature::ML_DSA_44),
            "ecdsa-p384" => ("ecdsa-p384", &signature::ECDSA_P384_SHA384_FIXED),
            "ecdsa-p384-der" => ("ecdsa-p384-der", &signature::ECDSA_P384_SHA384_ASN1),
            "ecdsa-p256" => ("ecdsa-p256", &signature::ECDSA_P256_SHA256_FIXED),
            "ecdsa-p256-der" => ("ecdsa-p256-der", &signature::ECDSA_P256_SHA256_ASN1),
            "ed25519" => ("ed25519", &signature::ED25519),
            "rsa-pss-sha256" => ("rsa-pss-sha256", &signature::RSA_PSS_2048_8192_SHA256),
            "rsa-pss-sha384" => ("rsa-pss-sha384", &signature::RSA_PSS_2048_8192_SHA384),
            "rsa-pss-sha512" => ("rsa-pss-sha512", &signature::RSA_PSS_2048_8192_SHA512),
            "rsa-pkcs1-sha256" => ("rsa-pkcs1-sha256", &signature::RSA_PKCS1_2048_8192_SHA256),
            "rsa-pkcs1-sha384" => ("rsa-pkcs1-sha384", &signature::RSA_PKCS1_2048_8192_SHA384),
            "rsa-pkcs1-sha512" => ("rsa-pkcs1-sha512", &signature::RSA_PKCS1_2048_8192_SHA512),
            _ => return None,
        })
    }

    /// Whether `name` is an algorithm [`VerifyingKey::import`] knows.
    pub(super) fn knows(name: &str) -> bool {
        Self::algorithm(name).is_some()
    }

    /// The public key in `bytes`: `SubjectPublicKeyInfo` DER, or the algorithm's raw form (an
    /// elliptic curve point, an ML-DSA or Ed25519 public key, a PKCS#1 `RSAPublicKey`). `None` if
    /// it isn't one, or is an RSA key under 2048 bits, which would refuse every signature.
    pub(super) fn import(name: &str, bytes: &[u8]) -> Option<VerifyingKey> {
        let (name, algorithm) = Self::algorithm(name)?;
        let key = ParsedPublicKey::new(algorithm, bytes).ok()?;
        if name.starts_with("rsa-") && rsa_bits(&RsaSubjectPublicKey::from_der(bytes).ok()?) < RSA_VERIFYING_BITS {
            return None;
        }
        Some(VerifyingKey { name, key })
    }

    pub(super) fn name(&self) -> &'static str {
        self.name
    }

    pub(super) fn verify(&self, data: &[u8], signature: &[u8]) -> bool {
        self.key.verify_sig(data, signature).is_ok()
    }

    /// The key as `SubjectPublicKeyInfo` DER.
    pub(super) fn export(&self) -> Option<Vec<u8>> {
        let der: PublicKeyX509Der<'_> = self.key.as_der().ok()?;
        Some(der.as_ref().to_vec())
    }
}
