//! Passwords, through Argon2id (RFC 9106): a string to store and check a password by, and a key
//! from a password.
//!
//! Argon2 is slow and takes a lot of memory on purpose, and that memory is native, outside the VM's
//! limit. So the host sets a maximum for one call, the runtime's own memory limit lowers it, and
//! both are checked before anything is allocated. A stored hash carries its own parameters, which
//! may come from anywhere, so the same checks apply to those.

use argon2::{Algorithm, Argon2, Block, Params, Version};
use zeroize::Zeroizing;

use super::aead::COMMITMENT_BYTES;
use super::provider::{self, Cipher, HkdfHash, KEY_BYTES, same};
use super::{Key, Keys, MODULE, aead, bytes};
use crate::bind::Call;
use crate::bytes::crypto::fill_random;
use crate::bytes::{decode_base64, to_base64};
use crate::convert::{BytesView, Exact};
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, ModuleInstaller};
use crate::options::Options;
use crate::runtime::shared_for;
use crate::stack::{Scope, ValueView};
use crate::userdata::Owned;

/// The parameters a hash gets unless the script gives others: RFC 9106's second recommendation.
const DEFAULT: Cost = Cost { memory_kib: 64 * 1024, passes: 3, lanes: 4 };
/// The least a new hash may cost: what OWASP's password guidance asks for.
const LEAST: Cost = Cost { memory_kib: 19 * 1024, passes: 2, lanes: 1 };
/// A new hash's salt, and the least a script may give `passwordKey`.
const SALT_BYTES: usize = 16;
/// A new hash's length.
const HASH_BYTES: usize = 32;
/// How many times one call may fill the most memory it may use, which bounds how long it blocks.
const MAX_FILLS: u64 = 16;
/// The longest stored hash worth reading.
const MAX_STORED_BYTES: usize = 512;

/// What one Argon2id call costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cost {
    memory_kib: u32,
    passes: u32,
    lanes: u32,
}

/// The most memory one call may take, in KiB.
#[derive(Clone, Copy)]
struct Limit(u64);

impl Limit {
    /// What `call` may use now: a host can change the runtime's limit while it runs.
    fn of(call: &Call<'_>, maximum: usize) -> Limit {
        // SAFETY: the state of a call that is running.
        let runtime = unsafe { shared_for(call.state()) }.map_or(0, |shared| shared.limits().memory_bytes);
        Limit::new(maximum, runtime)
    }

    /// The host's `maximum` bytes, or the runtime's own limit when that is smaller and set.
    fn new(maximum: usize, runtime: usize) -> Limit {
        let bytes = if runtime == 0 { maximum } else { maximum.min(runtime) };
        Limit(bytes as u64 / 1024)
    }

    fn check(self, what: &str, cost: Cost) -> Result<()> {
        let memory = u64::from(cost.memory_kib);
        if memory > self.0 {
            return Err(Error::runtime(format!(
                "{what}: {memory} KiB of memory is more than the {} KiB this runtime allows",
                self.0
            )));
        }
        // Neither factor passes 2^32, so the product fits.
        if memory * u64::from(cost.passes) > self.0 * MAX_FILLS {
            return Err(Error::runtime(format!(
                "{what}: {} passes over {memory} KiB is more work than this runtime allows",
                cost.passes
            )));
        }
        Ok(())
    }
}

/// Argon2id of `password`, `length` bytes long, within `limit`.
fn derive(
    what: &str,
    limit: Limit,
    cost: Cost,
    password: &[u8],
    salt: &[u8],
    length: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    limit.check(what, cost)?;
    let refused = |error: argon2::Error| Error::runtime(format!("{what}: {error}"));
    let params = Params::new(cost.memory_kib, cost.passes, cost.lanes, Some(length)).map_err(refused)?;
    let count = params.block_count();
    // Wiped when it drops: from these blocks a password can be guessed cheaply.
    let mut blocks = Zeroizing::new(Vec::new());
    blocks
        .try_reserve_exact(count)
        .map_err(|_| Error::runtime(format!("{what}: {} KiB of memory is not available", cost.memory_kib)))?;
    blocks.resize(count, Block::new());
    let mut out = Zeroizing::new(vec![0; length]);
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
        .hash_password_into_with_memory(password, salt, &mut out, blocks.as_mut_slice())
        .map_err(refused)?;
    Ok(out)
}

/// What Argon2id gave for a password key, as a key for `cipher` and the commitment that ties its
/// messages to it. Both depend on the cipher, so one password makes unrelated keys for the two.
fn expand(cipher: Cipher, derived: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    let info = [b"dream.crypto.passwordKey v1 ", cipher.name().as_bytes()].concat();
    provider::hkdf(HkdfHash::named("sha384")?, derived, &[], &info, KEY_BYTES + COMMITMENT_BYTES)
}

/// A hash as the reference implementation writes it, `$argon2id$v=19$m=..,t=..,p=..$salt$hash`.
#[derive(Debug, PartialEq, Eq)]
struct Stored {
    cost: Cost,
    salt: Vec<u8>,
    hash: Vec<u8>,
}

impl Stored {
    fn write(&self) -> String {
        let Cost { memory_kib, passes, lanes } = self.cost;
        let (salt, hash) = (to_base64(&self.salt), to_base64(&self.hash));
        let (salt, hash) = (salt.trim_end_matches('='), hash.trim_end_matches('='));
        format!("$argon2id$v=19$m={memory_kib},t={passes},p={lanes}${salt}${hash}")
    }

    /// Whether guessing its password costs less than a new hash of `wanted` would. Lanes only say
    /// how the work is split.
    fn weaker_than(&self, wanted: Cost) -> bool {
        self.cost.memory_kib < wanted.memory_kib
            || self.cost.passes < wanted.passes
            || self.salt.len() < SALT_BYTES
            || self.hash.len() < HASH_BYTES
    }

    /// `None` for anything but an Argon2id version 19 hash with nothing added.
    fn read(text: &[u8]) -> Option<Stored> {
        if text.len() > MAX_STORED_BYTES {
            return None;
        }
        let mut parts = std::str::from_utf8(text).ok()?.strip_prefix("$argon2id$v=19$")?.split('$');
        let (costs, salt, hash) = (parts.next()?, parts.next()?, parts.next()?);
        if parts.next().is_some() {
            return None;
        }
        let mut costs = costs.split(',');
        let cost = Cost {
            memory_kib: number(costs.next()?.strip_prefix("m=")?)?,
            passes: number(costs.next()?.strip_prefix("t=")?)?,
            lanes: number(costs.next()?.strip_prefix("p=")?)?,
        };
        let (salt, hash) = (unpadded(salt)?, unpadded(hash)?);
        // A shorter hash could be matched by guessing. Argon2 itself needs 8 bytes of salt.
        (costs.next().is_none() && salt.len() >= 8 && hash.len() >= 16).then_some(Stored { cost, salt, hash })
    }
}

/// A decimal number and nothing else: `parse` alone would take a sign.
fn number(text: &str) -> Option<u32> {
    text.bytes().all(|byte| byte.is_ascii_digit()).then(|| text.parse().ok())?
}

/// The bytes of base64 written without its padding.
fn unpadded(text: &str) -> Option<Vec<u8>> {
    if text.contains('=') {
        return None;
    }
    let mut padded = text.as_bytes().to_vec();
    padded.resize(padded.len().next_multiple_of(4), b'=');
    decode_base64(&padded, "").ok()
}

/// Reads `memoryKiB`, `passes` and `lanes`, refusing less than [`LEAST`].
fn cost(o: &mut Options<'_, '_>) -> Result<Cost> {
    let mut read = |key: &str, default: u32, least: u32| -> Result<u32> {
        let Some(Exact(given)) = o.optional::<Exact<i64>>(key)? else { return Ok(default) };
        u32::try_from(given).ok().filter(|given| *given >= least).ok_or_else(|| {
            Error::runtime(format!("{}: {key} must be a whole number from {least}, got {given}", o.context()))
        })
    };
    Ok(Cost {
        memory_kib: read("memoryKiB", DEFAULT.memory_kib, LEAST.memory_kib)?,
        passes: read("passes", DEFAULT.passes, LEAST.passes)?,
        lanes: read("lanes", DEFAULT.lanes, LEAST.lanes)?,
    })
}

pub(super) fn describe(d: &mut ExtensionDescriptor) {
    d.type_alias("dream_crypto_PasswordOptions", "{ memoryKiB: number?, passes: number?, lanes: number? }");
    d.type_alias(
        "dream_crypto_PasswordKeyOptions",
        "{ algorithm: dream_crypto_Cipher, memoryKiB: number?, passes: number?, lanes: number? }",
    );
    d.module(MODULE)
        .installed("hashPassword")
        .signature("(password: buffer | string, options: dream_crypto_PasswordOptions?) -> string")
        .doc("A string to store in place of password: its Argon2id hash with a random salt and the cost, which verifyPassword reads. 64 MiB, 3 passes and 4 lanes unless given. Slow on purpose, and blocks the thread.")
        .installed("verifyPassword")
        .signature("(password: buffer | string, hash: string) -> boolean")
        .doc("Whether hash, from hashPassword or another Argon2id implementation, is password's. Raises when it is not such a hash, or costs more than the host allows.")
        .installed("needsRehash")
        .signature("(hash: string, options: dream_crypto_PasswordOptions?) -> boolean")
        .doc("Whether hash costs less to guess than one hashPassword would make now with options: less memory or fewer passes, or a shorter salt or hash. After verifyPassword says true, hash the password again and store that.")
        .installed("passwordKey")
        .signature("(password: buffer | string, salt: buffer | string, options: dream_crypto_PasswordKeyOptions) -> dream_crypto_Key")
        .doc("The key Argon2id derives from password, for a password-protected file. Store salt, at least 16 random bytes made for that file, and the options next to it: the same three give the same key. What it seals opens under no other password. It has no export and no given nonces.");
}

pub(super) fn install(module: &mut ModuleInstaller<'_>, keys: &Keys, maximum: usize) -> Result<()> {
    module.function(
        "hashPassword",
        move |call: &Call<'_>, password: BytesView<'_>, options: Option<ValueView<'_>>| -> Result<String> {
            const WHAT: &str = "dream.crypto.hashPassword";
            let cost = match options.filter(|options| !options.is_nil()) {
                Some(options) => Options::read(call, options, WHAT, cost)?,
                None => DEFAULT,
            };
            let mut salt = vec![0; SALT_BYTES];
            fill_random(&mut salt, WHAT)?;
            // SAFETY: Argon2 reads the view and calls nothing.
            let hash = derive(WHAT, Limit::of(call, maximum), cost, unsafe { bytes(&password) }, &salt, HASH_BYTES)?;
            Ok(Stored { cost, salt, hash: hash.to_vec() }.write())
        },
    )?;
    module.function(
        "verifyPassword",
        move |call: &Call<'_>, password: BytesView<'_>, hash: BytesView<'_>| -> Result<bool> {
            const WHAT: &str = "dream.crypto.verifyPassword";
            // SAFETY: reading the hash calls nothing, and copies what it keeps.
            let stored = Stored::read(unsafe { bytes(&hash) })
                .ok_or_else(|| Error::runtime(format!("{WHAT}: the stored hash is not an Argon2id version 19 hash")))?;
            // SAFETY: Argon2 reads the view and calls nothing.
            let password = unsafe { bytes(&password) };
            let made = derive(WHAT, Limit::of(call, maximum), stored.cost, password, &stored.salt, stored.hash.len())?;
            Ok(same(&made, &stored.hash))
        },
    )?;
    module.function(
        "needsRehash",
        |call: &Call<'_>, hash: BytesView<'_>, options: Option<ValueView<'_>>| -> Result<bool> {
            const WHAT: &str = "dream.crypto.needsRehash";
            let wanted = match options.filter(|options| !options.is_nil()) {
                Some(options) => Options::read(call, options, WHAT, cost)?,
                None => DEFAULT,
            };
            // SAFETY: reading the hash calls nothing, and copies what it keeps.
            let stored = Stored::read(unsafe { bytes(&hash) })
                .ok_or_else(|| Error::runtime(format!("{WHAT}: the stored hash is not an Argon2id version 19 hash")))?;
            Ok(stored.weaker_than(wanted))
        },
    )?;
    let shared = keys.clone();
    module.function(
        "passwordKey",
        move |call: &Call<'_>,
              password: BytesView<'_>,
              salt: BytesView<'_>,
              options: ValueView<'_>|
              -> Result<Owned<Key>> {
            const WHAT: &str = "dream.crypto.passwordKey";
            let (cipher, cost) = Options::read(call, options, WHAT, |o| {
                Ok((aead::cipher(WHAT, &o.required::<String>("algorithm")?)?, cost(o)?))
            })?;
            if salt.len() < SALT_BYTES {
                return Err(Error::runtime(format!(
                    "{WHAT}: a salt is at least {SALT_BYTES} random bytes, got {}",
                    salt.len()
                )));
            }
            let place = shared.place(call, WHAT)?;
            // SAFETY: Argon2 reads both views and calls nothing.
            let secret = derive(
                WHAT,
                Limit::of(call, maximum),
                cost,
                unsafe { bytes(&password) },
                unsafe { bytes(&salt) },
                KEY_BYTES,
            )?;
            let derived =
                expand(cipher, &secret).ok_or_else(|| Error::runtime(format!("{WHAT}: deriving the key failed")))?;
            Key::committed(WHAT, cipher, &derived, place).map(Owned)
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLENTY: Limit = Limit(256 * 1024);

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect()
    }

    /// RFC 9106, section 5.3: the one vector there is for Argon2id, which takes a secret and
    /// associated data that this module never gives.
    #[test]
    fn the_implementation_gives_the_rfc_vector() {
        let params = argon2::ParamsBuilder::new()
            .m_cost(32)
            .t_cost(3)
            .p_cost(4)
            .data(argon2::AssociatedData::new(&[4; 12]).unwrap())
            .output_len(32)
            .build()
            .unwrap();
        let mut blocks = vec![Block::new(); params.block_count()];
        let mut out = [0; 32];
        Argon2::new_with_secret(&[3; 8], Algorithm::Argon2id, Version::V0x13, params)
            .unwrap()
            .hash_password_into_with_memory(&[1; 32], &[2; 16], &mut out, &mut blocks[..])
            .unwrap();
        assert_eq!(out[..], hex("0d640df58d78766c08c037a34a8b53c9d01ef0452d75b65eb52520e96b01e659"));
    }

    /// `openssl kdf -keylen 32 -kdfopt pass:P -kdfopt salt:S -kdfopt iter:T -kdfopt memcost:M
    /// -kdfopt lanes:L ARGON2ID`, with OpenSSL 4.0.3. The first is also the reference
    /// implementation's own test.
    #[test]
    fn derived_bytes_are_openssls() {
        for (password, salt, memory_kib, passes, lanes, expected) in [
            ("password", "somesalt", 65536, 2, 1, "09316115d5cf24ed5a15a31a3ba326e5cf32edc24702987c02b6566f61913cf7"),
            (
                "hunter2",
                "0123456789abcdef",
                65536,
                3,
                4,
                "32c308c1b133bc9be1a13cc2764ad45ee0f8f64efa001c46aa8607cddd33a010",
            ),
            (
                "hunter2",
                "0123456789abcdef",
                19456,
                2,
                1,
                "9d4c62adf54ad88fef393e9fda5cb6c12823c19d68ab04cb0a6adca43ca389c0",
            ),
        ] {
            let cost = Cost { memory_kib, passes, lanes };
            let made = derive("test", PLENTY, cost, password.as_bytes(), salt.as_bytes(), 32).unwrap();
            assert_eq!(made[..], hex(expected), "{cost:?}");
        }
    }

    /// The second of those, put through `openssl kdf -keylen 64 -kdfopt digest:SHA384 -kdfopt hexkey:S
    /// -kdfopt 'info:dream.crypto.passwordKey v1 aes-256-gcm' HKDF`: what opens files already sealed.
    #[test]
    fn a_password_keys_bytes_are_openssls_and_the_ciphers_own() {
        let derived = hex("32c308c1b133bc9be1a13cc2764ad45ee0f8f64efa001c46aa8607cddd33a010");
        let expanded = expand(Cipher::Aes256Gcm, &derived).unwrap();
        assert_eq!(
            expanded[..],
            hex("d3d4daa30cd83700d97ea0b5bc25c8d3c19559339690e43f9fcd4c0177828873\
                 7142df56d07d238af996a283311cf67aae48309a6aa042a82832eda77a90ba0b")
        );
        let other = expand(Cipher::ChaCha20Poly1305, &derived).unwrap();
        assert!(expanded[..KEY_BYTES] != other[..KEY_BYTES] && expanded[KEY_BYTES..] != other[KEY_BYTES..]);
    }

    #[test]
    fn a_stored_hash_reads_back_as_written() {
        let stored = Stored { cost: DEFAULT, salt: vec![0xfb; 16], hash: vec![0xff; 32] };
        let text = stored.write();
        assert!(text.starts_with("$argon2id$v=19$m=65536,t=3,p=4$") && !text.ends_with('='));
        assert_eq!(Stored::read(text.as_bytes()), Some(stored));
    }

    #[test]
    fn anything_but_a_plain_argon2id_hash_is_refused() {
        let salt = "c29tZXNhbHQ";
        let hash = "CTFhFdXPJO1aFaMaO6Mm5c8y7cJHAph8ArZWb2GRPPc";
        let good = format!("$argon2id$v=19$m=65536,t=2,p=1${salt}${hash}");
        assert!(Stored::read(good.as_bytes()).is_some());
        for bad in [
            String::new(),
            hash.to_owned(),
            good.replace("argon2id", "argon2i"),
            good.replace("argon2id", "argon2d"),
            good.replace("v=19", "v=16"),
            good.replace("$v=19", ""),
            good.replace("m=65536", "m=+65536"),
            good.replace("m=65536", "m="),
            good.replace("m=65536", "m=4294967296"),
            good.replace("m=65536,t=2", "t=2,m=65536"),
            good.replace("p=1", "p=1,keyid=AAAA"),
            good.replace(salt, "c2FsdA"),
            good.replace(salt, "!!!!!!!!!!!"),
            good.replace(hash, "CTFhFdXPJO0"),
            format!("{good}="),
            format!("{good}$"),
            format!("{good} "),
            good.replace(hash, &"A".repeat(600)),
        ] {
            assert_eq!(Stored::read(bad.as_bytes()), None, "{bad}");
        }
    }

    #[test]
    fn the_smaller_of_the_hosts_and_the_runtimes_limits_holds() {
        assert_eq!(Limit::new(256 << 20, 0).0, 256 * 1024);
        assert_eq!(Limit::new(256 << 20, 64 << 20).0, 64 * 1024);
        assert_eq!(Limit::new(64 << 20, 256 << 20).0, 64 * 1024);
        let limit = Limit(64 * 1024);
        assert!(limit.check("test", Cost { memory_kib: 64 * 1024, passes: 16, lanes: 1 }).is_ok());
        for cost in [
            Cost { memory_kib: 64 * 1024 + 1, passes: 1, lanes: 1 },
            Cost { memory_kib: 64 * 1024, passes: 17, lanes: 1 },
            Cost { memory_kib: 8, passes: u32::MAX, lanes: 1 },
            Cost { memory_kib: u32::MAX, passes: u32::MAX, lanes: 1 },
        ] {
            assert!(limit.check("test", cost).is_err(), "{cost:?}");
        }
    }
}
