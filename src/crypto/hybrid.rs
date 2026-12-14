//! MLKEM1024-P384, the hybrid of ML-KEM-1024 and ECDH over P-384 in
//! draft-irtf-cfrg-concrete-hybrid-kems-04, over AWS-LC's two halves.
//!
//! Whoever holds the public key makes a message and a secret from it; the private key turns the
//! message into the same secret. The secret stays safe while either half does.
//!
//! The draft's private key is a 32-byte seed both halves grow from. aws-lc-rs cannot make an ML-KEM
//! key from a seed, so a private key here is its two halves. Section 5.2 of
//! draft-irtf-cfrg-hybrid-kems allows that form only for keys that never leave, because a key that
//! was put together can share a secret with another. These do leave, so `SharedSecret` adds what the
//! combiner omits to every key it derives. Public keys, messages and secrets are the draft's.

use aws_lc_rs::agreement::{self, ECDH_P384, PrivateKey, UnparsedPublicKey};
use aws_lc_rs::digest::{self, SHA3_256};
use aws_lc_rs::encoding::{AsBigEndian, EcPrivateKeyBin, EcPublicKeyUncompressedBin};
use aws_lc_rs::kem::{DecapsulationKey, EncapsulationKey, ML_KEM_1024};
use zeroize::Zeroizing;

use super::provider::same;

/// The bytes of ML-KEM-1024's public key and of its ciphertext, which are the same length.
const LATTICE_BYTES: usize = 1568;
/// The bytes of ML-KEM-1024's private key (FIPS 203's `dk`), which holds the public key from this
/// offset, then its digest.
const LATTICE_PRIVATE_BYTES: usize = 3168;
const LATTICE_PUBLIC_AT: usize = 1536;
/// The bytes of an uncompressed P-384 point, and of a scalar.
const POINT_BYTES: usize = 97;
const SCALAR_BYTES: usize = 48;

/// The bytes of a public key and of a message.
pub(super) const PUBLIC_BYTES: usize = LATTICE_BYTES + POINT_BYTES;
/// The bytes of an exported private key: ML-KEM's, then the P-384 scalar.
pub(super) const PRIVATE_BYTES: usize = LATTICE_PRIVATE_BYTES + SCALAR_BYTES;

const LABEL: &[u8] = b"MLKEM1024-P384";

/// The draft's combiner, `C2PRICombiner`. ML-KEM's ciphertext is left out because ML-KEM's own
/// secret already depends on it.
fn combine(lattice: &[u8], curve: &[u8], ephemeral: &[u8], point: &[u8]) -> Zeroizing<Vec<u8>> {
    let mut context = digest::Context::new(&SHA3_256);
    for part in [lattice, curve, ephemeral, point, LABEL] {
        context.update(part);
    }
    Zeroizing::new(context.finish().as_ref().to_vec())
}

fn point(key: &PrivateKey) -> Option<[u8; POINT_BYTES]> {
    let point: EcPublicKeyUncompressedBin<'_> = key.compute_public_key().ok()?.as_be_bytes().ok()?;
    point.as_ref().try_into().ok()
}

/// ECDH, or `None` for anything but a point on the curve in the uncompressed form the draft uses.
/// AWS-LC checks the curve, but also takes X9.62's hybrid form, which is as long.
fn agree(key: &PrivateKey, point: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    if point.first() != Some(&4) {
        return None;
    }
    agreement::agree(key, UnparsedPublicKey::new(&ECDH_P384, point), (), |secret| Ok(Zeroizing::new(secret.to_vec())))
        .ok()
}

/// The half anyone may have.
#[derive(Clone)]
pub(super) struct PublicKey([u8; PUBLIC_BYTES]);

impl PublicKey {
    /// `None` for anything but a public key that a secret can be agreed with.
    pub(super) fn import(bytes: &[u8]) -> Option<PublicKey> {
        let key = PublicKey(bytes.try_into().ok()?);
        // Both halves are checked as they are used: ML-KEM's coefficients, and the point's curve.
        key.encapsulate().map(|_| key)
    }

    pub(super) fn bytes(&self) -> &[u8] {
        &self.0
    }

    /// A new message, and the secret it carries.
    pub(super) fn encapsulate(&self) -> Option<(Vec<u8>, Zeroizing<Vec<u8>>)> {
        let (lattice, curve) = self.0.split_at(LATTICE_BYTES);
        let (sealed, first) = EncapsulationKey::new(&ML_KEM_1024, lattice).ok()?.encapsulate().ok()?;
        let ephemeral = PrivateKey::generate(&ECDH_P384).ok()?;
        let second = agree(&ephemeral, curve)?;
        let ephemeral = point(&ephemeral)?;
        let secret = combine(first.as_ref(), &second, &ephemeral, curve);
        let mut message = Vec::with_capacity(PUBLIC_BYTES);
        message.extend_from_slice(sealed.as_ref());
        message.extend_from_slice(&ephemeral);
        Some((message, secret))
    }
}

/// The half that opens messages.
pub(super) struct KeyPair {
    lattice: DecapsulationKey,
    curve: PrivateKey,
    public: PublicKey,
}

impl KeyPair {
    pub(super) fn generate() -> Option<KeyPair> {
        let lattice = DecapsulationKey::generate(&ML_KEM_1024).ok()?;
        let curve = PrivateKey::generate(&ECDH_P384).ok()?;
        let mut public = [0; PUBLIC_BYTES];
        public[..LATTICE_BYTES].copy_from_slice(lattice.encapsulation_key().ok()?.key_bytes().ok()?.as_ref());
        public[LATTICE_BYTES..].copy_from_slice(&point(&curve)?);
        Some(KeyPair { lattice, curve, public: PublicKey(public) })
    }

    /// `None` for anything but what [`KeyPair::export`] gives.
    pub(super) fn import(bytes: &[u8]) -> Option<KeyPair> {
        if bytes.len() != PRIVATE_BYTES {
            return None;
        }
        let (lattice, scalar) = bytes.split_at(LATTICE_PRIVATE_BYTES);
        let encapsulation = &lattice[LATTICE_PUBLIC_AT..LATTICE_PUBLIC_AT + LATTICE_BYTES];
        let curve = PrivateKey::from_private_key(&ECDH_P384, scalar).ok()?;
        let mut public = [0; PUBLIC_BYTES];
        public[..LATTICE_BYTES].copy_from_slice(encapsulation);
        public[LATTICE_BYTES..].copy_from_slice(&point(&curve)?);
        let pair =
            KeyPair { lattice: DecapsulationKey::new(&ML_KEM_1024, lattice).ok()?, curve, public: PublicKey(public) };
        // ML-KEM answers a wrong key with a wrong secret, so a damaged one only shows by trying it.
        // Decapsulating also checks the public key's digest (FIPS 203, 7.3).
        let (message, secret) = pair.public.encapsulate()?;
        same(&pair.decapsulate(&message)?, &secret).then_some(pair)
    }

    pub(super) fn export(&self) -> Option<Zeroizing<Vec<u8>>> {
        let scalar: EcPrivateKeyBin<'_> = self.curve.as_be_bytes().ok()?;
        let mut out = Zeroizing::new(Vec::with_capacity(PRIVATE_BYTES));
        out.extend_from_slice(self.lattice.key_bytes().ok()?.as_ref());
        out.extend_from_slice(scalar.as_ref());
        Some(out)
    }

    pub(super) fn public(&self) -> &PublicKey {
        &self.public
    }

    /// The secret `message` carries, or `None` when it is malformed. A message made for another key
    /// or altered in ML-KEM's part gives a secret nobody else has.
    pub(super) fn decapsulate(&self, message: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
        if message.len() != PUBLIC_BYTES {
            return None;
        }
        let (sealed, ephemeral) = message.split_at(LATTICE_BYTES);
        let second = agree(&self.curve, ephemeral)?;
        let first = self.lattice.decapsulate(sealed.into()).ok()?;
        Some(combine(first.as_ref(), &second, ephemeral, &self.public.0[LATTICE_BYTES..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTORS: &str = include_str!("../../tests/fixtures/crypto/mlkem1024-p384.txt");

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect()
    }

    #[test]
    fn the_drafts_vectors_open_to_the_drafts_secrets() {
        let mut lines = VECTORS.lines().filter(|line| !line.starts_with('#')).map(|line| line.split_once(' ').unwrap());
        let mut checked = 0;
        while let Some((name, private)) = lines.next() {
            assert_eq!(name, "private");
            let mut next = |wanted: &str| {
                let (name, value) = lines.next().unwrap();
                assert_eq!(name, wanted);
                hex(value)
            };
            let (public, message, secret) = (next("public"), next("message"), next("secret"));
            let private = hex(private);
            let pair = KeyPair::import(&private).unwrap();
            assert_eq!(pair.public().bytes(), public);
            assert_eq!(pair.decapsulate(&message).unwrap()[..], secret);
            assert_eq!(pair.export().unwrap()[..], private);
            checked += 1;
        }
        assert_eq!(checked, 3);
    }

    #[test]
    fn both_sides_get_one_secret_and_every_message_another() {
        let pair = KeyPair::generate().unwrap();
        let (one, first) = pair.public().encapsulate().unwrap();
        let (two, second) = pair.public().encapsulate().unwrap();
        assert_eq!(pair.decapsulate(&one).unwrap(), first);
        assert_eq!(pair.decapsulate(&two).unwrap(), second);
        assert!(one != two && first != second);
        assert_ne!(KeyPair::generate().unwrap().decapsulate(&one).unwrap(), first);
    }

    #[test]
    fn no_altered_message_gives_the_secret() {
        let pair = KeyPair::generate().unwrap();
        let (message, secret) = pair.public().encapsulate().unwrap();
        for at in (0..LATTICE_BYTES).step_by(97).chain(LATTICE_BYTES..PUBLIC_BYTES) {
            let mut altered = message.clone();
            altered[at] ^= 1;
            assert_ne!(pair.decapsulate(&altered), Some(secret.clone()), "byte {at}");
            // A changed point is off the curve, and is refused rather than multiplied.
            assert!(at < LATTICE_BYTES || pair.decapsulate(&altered).is_none(), "byte {at}");
        }
        // X9.62's hybrid form: the same point and length under another first byte.
        let mut hybrid = message.clone();
        hybrid[LATTICE_BYTES] = 6 + (message[PUBLIC_BYTES - 1] & 1);
        assert!(pair.decapsulate(&hybrid).is_none());
        assert!(pair.decapsulate(&message[..PUBLIC_BYTES - 1]).is_none());
        assert!(pair.decapsulate(&[&message[..], &[0]].concat()).is_none());
        assert!(pair.decapsulate(&[]).is_none());
    }

    #[test]
    fn damaged_keys_are_refused() {
        let pair = KeyPair::generate().unwrap();
        let private = pair.export().unwrap();
        // The secret vector, the public key inside, its digest, and the scalar.
        let digest_at = LATTICE_PUBLIC_AT + LATTICE_BYTES;
        for at in [0, 700, LATTICE_PUBLIC_AT, digest_at - 1, digest_at, digest_at + 31] {
            let mut damaged = private.to_vec();
            damaged[at] ^= 1;
            assert!(KeyPair::import(&damaged).is_none(), "byte {at}");
        }
        for scalar in [[0; SCALAR_BYTES], [0xff; SCALAR_BYTES]] {
            let damaged = [&private[..LATTICE_PRIVATE_BYTES], &scalar].concat();
            assert!(KeyPair::import(&damaged).is_none(), "{scalar:?}");
        }
        assert!(KeyPair::import(&private[1..]).is_none());

        let public = pair.public().bytes();
        assert!(PublicKey::import(public).is_some());
        let mut off_curve = public.to_vec();
        off_curve[PUBLIC_BYTES - 1] ^= 1;
        assert!(PublicKey::import(&off_curve).is_none());
        // A coefficient past ML-KEM's modulus, which FIPS 203, 7.2 says to refuse.
        let mut too_large = public.to_vec();
        too_large[..3].fill(0xff);
        assert!(PublicKey::import(&too_large).is_none());
        assert!(PublicKey::import(&public[1..]).is_none());
    }
}
