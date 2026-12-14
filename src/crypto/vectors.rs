//! Project Wycheproof's vectors over this module's operations. Every set counts what it accepted
//! and refused, so a set that stopped matching anything fails instead of passing empty.

use wycheproof::TestResult;

use super::provider::{Cipher, CipherKey, HkdfHash, NONCE_BYTES, SigningPair, VerifyingKey, hkdf};

/// What a set of vectors came to.
#[derive(Default)]
struct Tally {
    accepted: usize,
    refused: usize,
}

impl Tally {
    /// Counts one vector, which had to be accepted if valid and refused if not.
    fn check(&mut self, accepted: bool, expected: TestResult, name: &str, id: usize) {
        match expected {
            TestResult::Valid => assert!(accepted, "{name} {id}: a valid vector was refused"),
            TestResult::Invalid => assert!(!accepted, "{name} {id}: an invalid vector was accepted"),
            TestResult::Acceptable => {}
        }
        if accepted {
            self.accepted += 1;
        } else {
            self.refused += 1;
        }
    }

    fn finish(&self, name: &str) {
        assert!(self.accepted > 0 && self.refused > 0, "{name}: {} and {}", self.accepted, self.refused);
    }
}

#[test]
fn both_ciphers_seal_and_open_as_the_vectors_do() {
    use wycheproof::aead::{TestName, TestSet};

    for (name, cipher) in
        [(TestName::AesGcm, Cipher::Aes256Gcm), (TestName::ChaCha20Poly1305, Cipher::ChaCha20Poly1305)]
    {
        let label = cipher.name();
        let mut tally = Tally::default();
        for group in TestSet::load(name).unwrap().test_groups {
            if group.key_size != 256 || group.nonce_size != NONCE_BYTES * 8 || group.tag_size != 128 {
                continue;
            }
            for test in group.tests {
                let key = CipherKey::new(cipher, &test.key).unwrap();
                let nonce: [u8; NONCE_BYTES] = test.nonce[..].try_into().unwrap();
                let mut sealed = test.ct.to_vec();
                sealed.extend_from_slice(&test.tag);
                let opened = key.open(nonce, &test.aad, &sealed);
                let right = opened.as_ref().is_some_and(|plain| plain[..] == test.pt[..]);
                assert_eq!(opened.is_some(), right, "{label} {}: opened to something else", test.tc_id);
                if test.result == TestResult::Valid {
                    let made = key.seal(nonce, &test.aad, &test.pt, &[]).unwrap();
                    assert_eq!(made, sealed, "{label} {}", test.tc_id);
                }
                tally.check(right, test.result, label, test.tc_id);
            }
        }
        tally.finish(label);
    }
}

/// Checks `signature` under the key in each form it comes in, which must agree.
fn verifies(algorithm: &str, forms: &[&[u8]], data: &[u8], signature: &[u8]) -> bool {
    let answers: Vec<bool> = forms
        .iter()
        .map(|form| VerifyingKey::import(algorithm, form).is_some_and(|key| key.verify(data, signature)))
        .collect();
    assert!(answers.iter().all(|answer| *answer == answers[0]), "{algorithm}: the key's forms disagree: {answers:?}");
    answers[0]
}

#[test]
fn ecdsa_verifies_as_the_vectors_do() {
    use wycheproof::ecdsa::{TestName, TestSet};

    for (name, algorithm) in [
        (TestName::EcdsaSecp256r1Sha256, "ecdsa-p256-der"),
        (TestName::EcdsaSecp256r1Sha256P1363, "ecdsa-p256"),
        (TestName::EcdsaSecp384r1Sha384, "ecdsa-p384-der"),
        (TestName::EcdsaSecp384r1Sha384P1363, "ecdsa-p384"),
    ] {
        let mut tally = Tally::default();
        for group in TestSet::load(name).unwrap().test_groups {
            for test in group.tests {
                let accepted = verifies(algorithm, &[&group.der, &group.key.key], &test.msg, &test.sig);
                tally.check(accepted, test.result, algorithm, test.tc_id);
            }
        }
        tally.finish(algorithm);
    }
}

#[test]
fn ed25519_verifies_as_the_vectors_do() {
    use wycheproof::eddsa::{TestName, TestSet};

    let mut tally = Tally::default();
    for group in TestSet::load(TestName::Ed25519).unwrap().test_groups {
        for test in group.tests {
            let accepted = verifies("ed25519", &[&group.der, &group.key.pk], &test.msg, &test.sig);
            tally.check(accepted, test.result, "ed25519", test.tc_id);
        }
    }
    tally.finish("ed25519");
}

#[test]
fn ml_dsa_verifies_as_the_vectors_do() {
    use wycheproof::mldsa_verify::{TestName, TestSet};

    for (name, algorithm) in [
        (TestName::MlDsa44Verify, "ml-dsa-44"),
        (TestName::MlDsa65Verify, "ml-dsa-65"),
        (TestName::MlDsa87Verify, "ml-dsa-87"),
    ] {
        let mut tally = Tally::default();
        for group in TestSet::load(name).unwrap().test_groups {
            for test in group.tests {
                // This module signs and verifies with an empty context only.
                if test.ctx.as_ref().is_some_and(|context| !context.is_empty()) {
                    continue;
                }
                let key = VerifyingKey::import(algorithm, &group.pubkey);
                let accepted = key.is_some_and(|key| key.verify(&test.msg, &test.sig));
                tally.check(accepted, test.result, algorithm, test.tc_id);
            }
        }
        tally.finish(algorithm);
    }
}

#[test]
fn rsa_pss_verifies_as_the_vectors_do() {
    use wycheproof::rsa_pss_verify::{TestName, TestSet};

    for (name, algorithm) in [
        (TestName::RsaPss2048Sha256Mgf1SaltLen32, "rsa-pss-sha256"),
        (TestName::RsaPss3072Sha256Mgf1SaltLen32, "rsa-pss-sha256"),
        (TestName::RsaPss2048Sha384Mgf1SaltLen48, "rsa-pss-sha384"),
        (TestName::RsaPss4096Sha384Mgf1SaltLen48, "rsa-pss-sha384"),
        (TestName::RsaPss4096Sha512Mgf1SaltLen64, "rsa-pss-sha512"),
    ] {
        let mut tally = Tally::default();
        for group in TestSet::load(name).unwrap().test_groups {
            for test in group.tests {
                let accepted = verifies(algorithm, &[&group.der, &group.asn_key], &test.msg, &test.sig);
                tally.check(accepted, test.result, algorithm, test.tc_id);
            }
        }
        tally.finish(algorithm);
    }
}

#[test]
fn rsa_pkcs1_verifies_as_the_vectors_do() {
    use wycheproof::rsa_pkcs1_verify::{TestName, TestSet};

    for (name, algorithm) in [
        (TestName::Rsa2048Sha256, "rsa-pkcs1-sha256"),
        (TestName::Rsa2048Sha384, "rsa-pkcs1-sha384"),
        (TestName::Rsa2048Sha512, "rsa-pkcs1-sha512"),
        (TestName::Rsa3072Sha384, "rsa-pkcs1-sha384"),
        (TestName::Rsa4096Sha512, "rsa-pkcs1-sha512"),
    ] {
        let mut tally = Tally::default();
        for group in TestSet::load(name).unwrap().test_groups {
            for test in group.tests {
                let accepted = verifies(algorithm, &[&group.der, &group.asn_key], &test.msg, &test.sig);
                tally.check(accepted, test.result, algorithm, test.tc_id);
            }
        }
        tally.finish(algorithm);
    }
}

#[test]
fn hkdf_derives_as_the_vectors_do() {
    use wycheproof::hkdf::{TestName, TestSet};

    for (name, hash) in
        [(TestName::HkdfSha256, "sha256"), (TestName::HkdfSha384, "sha384"), (TestName::HkdfSha512, "sha512")]
    {
        let mut tally = Tally::default();
        for group in TestSet::load(name).unwrap().test_groups {
            for test in group.tests {
                let made = hkdf(HkdfHash::named(hash).unwrap(), &test.ikm, &test.salt, &test.info, test.size);
                let right = made.as_ref().is_some_and(|made| made[..] == test.okm[..]);
                assert_eq!(made.is_some(), right, "{hash} {}: derived something else", test.tc_id);
                tally.check(right, test.result, hash, test.tc_id);
            }
        }
        tally.finish(hash);
    }
}

/// The published ML-DSA-87 keys, as PKCS#8 with their seeds: each has the published public key,
/// signs what that key verifies, and exports to a key that is the same.
#[test]
fn ml_dsa_keys_import_and_export_as_the_vectors_do() {
    use wycheproof::mldsa_sign::{TestName, TestSet};

    let mut checked = 0;
    for group in TestSet::load(TestName::MlDsa87SignSeed).unwrap().test_groups {
        let (Some(pkcs8), Some(public)) = (&group.privkey_pkcs8, &group.pubkey) else { continue };
        if !group.tests.iter().any(|test| test.result == TestResult::Valid) {
            continue;
        }
        let pair = SigningPair::import("ml-dsa-87", pkcs8).unwrap();
        let exported = pair.export().unwrap();
        let again = SigningPair::import("ml-dsa-87", &exported).unwrap();
        let signed = again.sign(b"data").unwrap();
        assert!(VerifyingKey::import("ml-dsa-87", public).unwrap().verify(b"data", &signed));
        assert_eq!(pair.verifying().unwrap().export(), again.verifying().unwrap().export());
        checked += 1;
    }
    assert!(checked > 0);
}
