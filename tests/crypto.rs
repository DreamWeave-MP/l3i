//! `@dream/crypto` from Luau: every operation's use, every refusal, and OpenSSL's keys and
//! signatures (`tests/fixtures/crypto`). Wycheproof's vectors are in the module's own tests.

use l3i::Runtime;
use l3i::crypto::CryptoExtension;
use l3i::extension::{RuntimePlan, RuntimePolicy};

const DATA: &str = include_str!("fixtures/crypto/data.txt");

fn runtime_with(extension: CryptoExtension) -> Runtime {
    let policy = RuntimePolicy::new().compat_global("@dream/crypto", "crypto");
    let plan = RuntimePlan::builder().policy(policy).extension(extension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    runtime
        .initialize(
            r"
            -- The error `f(...)` raises, which it must.
            function refused(f, ...)
                local ok, err = pcall(f, ...)
                assert(not ok, 'was not refused')
                return tostring(err)
            end
            function flipped(bytes, at)
                local copy = buffer.create(buffer.len(bytes))
                buffer.copy(copy, 0, bytes)
                buffer.writeu8(copy, at, bit32.bxor(buffer.readu8(copy, at), 1))
                return copy
            end
            ",
        )
        .unwrap();
    runtime
}

fn runtime() -> Runtime {
    runtime_with(CryptoExtension::default())
}

fn lua_buffer(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let escaped = bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "\\x{byte:02x}");
        text
    });
    format!("buffer.fromstring('{escaped}')")
}

#[test]
fn a_sealed_message_opens_only_unaltered() {
    runtime()
        .exec(
            r"
            for _, algorithm in { 'aes-256-gcm', 'chacha20-poly1305' } do
                local key = crypto.generateKey(algorithm)
                assert(key.algorithm == algorithm)
                local sealed = key:seal('attack at dawn', 'header')
                assert(buffer.len(sealed) == 12 + 14 + 16)
                assert(buffer.tostring(key:open(sealed, 'header')) == 'attack at dawn')
                assert(buffer.tostring(sealed) ~= buffer.tostring(key:seal('attack at dawn', 'header')), 'a nonce repeated')
                for at = 0, buffer.len(sealed) - 1 do
                    assert(key:open(flipped(sealed, at), 'header') == nil, at)
                end
                assert(key:open(sealed) == nil and key:open(sealed, 'Header') == nil)
                assert(key:open('') == nil and key:open('short') == nil)
                assert(crypto.generateKey(algorithm):open(sealed, 'header') == nil, 'another key opened it')
                -- Nothing, and nothing with a header, are messages too.
                assert(buffer.len(key:open(key:seal(''))) == 0)
                -- The same bytes under the other cipher are another key.
                local other = if algorithm == 'aes-256-gcm' then 'chacha20-poly1305' else 'aes-256-gcm'
                assert(crypto.importKey(other, key:exportSecret()):open(sealed, 'header') == nil)
                assert(crypto.importKey(algorithm, key:exportSecret()):open(sealed, 'header') ~= nil)
            end
            ",
        )
        .unwrap();
}

#[test]
fn a_given_nonce_is_used_as_given_and_must_be_one() {
    runtime()
        .exec(
            r"
            local key = crypto.importKey('aes-256-gcm', string.rep('k', 32))
            local nonce = string.rep('n', 12)
            local sealed = key:sealWithNonce(nonce, 'text', 'aad')
            assert(buffer.len(sealed) == 4 + 16)
            assert(buffer.tostring(sealed) == buffer.tostring(key:sealWithNonce(nonce, 'text', 'aad')))
            assert(buffer.tostring(key:openWithNonce(nonce, sealed, 'aad')) == 'text')
            assert(buffer.tostring(key:open(nonce .. buffer.tostring(sealed), 'aad')) == 'text')
            assert(key:openWithNonce(string.rep('m', 12), sealed, 'aad') == nil)
            assert(refused(key.sealWithNonce, key, 'short', 'text'):find('a nonce is 12 bytes, got 5'))
            assert(refused(key.openWithNonce, key, string.rep('n', 13), sealed):find('a nonce is 12 bytes, got 13'))
            ",
        )
        .unwrap();
}

#[test]
fn unusable_keys_and_unknown_algorithms_raise_without_quoting_the_key() {
    runtime()
        .exec(
            r"
            assert(refused(crypto.generateKey, 'aes-128-cbc'):find([['aes%-128%-cbc' is not one of aes%-256%-gcm]]))
            local short = refused(crypto.importKey, 'aes-256-gcm', 'hunter2')
            assert(short:find('a key of 32 bytes, got 7') and not short:find('hunter2'), short)
            assert(refused(crypto.importKey, 'aes-256-gcm', string.rep('k', 70000)):find('more than 65536'))
            assert(refused(crypto.generateSigningKey, 'ed25519'):find('is not one of ml%-dsa%-87, ecdsa%-p384'))
            assert(refused(crypto.generateSigningKey, 'rsa-2048'):find('is not one of'))
            for _, algorithm in { 'ml-dsa-87', 'ecdsa-p384', 'rsa-pss-sha384' } do
                local bad = refused(crypto.importSigningKey, algorithm, 'hunter2')
                assert(bad:find('the key is not') and not bad:find('hunter2'), bad)
                bad = refused(crypto.importVerifyingKey, algorithm, 'hunter2')
                assert(bad:find('not a usable ' .. algorithm:gsub('%-', '%%-')) and not bad:find('hunter2'), bad)
            end
            assert(refused(crypto.importSigningKey, 'ed25519', 'x'):find('is not one of'))
            assert(refused(crypto.importVerifyingKey, 'rsa-pkcs1-sha1', 'x'):find('is not one of'))
            ",
        )
        .unwrap();
}

#[test]
fn a_key_shows_nothing_but_its_algorithm() {
    runtime()
        .exec(
            r"
            local secret = string.rep('S', 32)
            local key = crypto.importKey('aes-256-gcm', secret)
            assert(not tostring(key):find('SSS') and tostring(key):find('dream.crypto.Key'), tostring(key))
            assert(buffer.tostring(key:exportSecret()) == secret)
            assert(key.secret == nil and key.key == nil)
            assert(not pcall(function() key.algorithm = 'chacha20-poly1305' end))
            local signing = crypto.generateSigningKey('ecdsa-p384')
            assert(tostring(signing):find('dream.crypto.SigningKey'), tostring(signing))
            -- A key of one kind is not a key of another.
            refused(key.seal, signing, 'text')
            refused(signing.sign, key, 'text')
            refused(signing:publicKey().verify, signing, 'text', 'text')
            ",
        )
        .unwrap();
}

#[test]
fn every_generated_key_signs_what_its_public_half_verifies() {
    runtime()
        .exec(
            r"
            for name, algorithm in { ['ml-dsa-87'] = 'ml-dsa-87', ['ecdsa-p384'] = 'ecdsa-p384', ['rsa-3072'] = 'rsa-pss-sha384' } do
                local signing = crypto.generateSigningKey(name)
                local public = signing:publicKey()
                assert(signing.algorithm == algorithm and public.algorithm == algorithm)
                local signature = signing:sign('data')
                assert(public:verify('data', signature) == true, name)
                assert(public:verify('Data', signature) == false)
                assert(public:verify('data', '') == false)
                local last = buffer.len(signature) - 1
                for _, at in { 0, last // 2, last } do
                    assert(public:verify('data', flipped(signature, at)) == false, `{name} {at}`)
                end
                assert(public:verify('data', buffer.tostring(signature) .. 'x') == false)
                assert(public:verify('data', buffer.readstring(signature, 0, last)) == false)
                assert(crypto.generateSigningKey('ecdsa-p384'):publicKey():verify('data', signature) == false)
                -- Both halves survive storage.
                local stored = crypto.importSigningKey(algorithm, signing:exportSecret())
                assert(public:verify('again', stored:sign('again')), name)
                local shared = crypto.importVerifyingKey(algorithm, public:export())
                assert(shared:verify('data', signature), name)
                assert(buffer.tostring(shared:export()) == buffer.tostring(public:export()))
            end
            ",
        )
        .unwrap();
}

#[test]
fn openssl_signatures_verify_and_its_keys_sign() {
    macro_rules! fixture {
        ($name:literal) => {
            (
                include_str!(concat!("fixtures/crypto/", $name, ".pub.pem")),
                include_bytes!(concat!("fixtures/crypto/", $name, ".sig")).as_slice(),
            )
        };
    }
    let runtime = runtime();
    for (algorithm, (public, signature)) in [
        ("ml-dsa-87", fixture!("ml-dsa-87")),
        ("ml-dsa-65", fixture!("ml-dsa-65")),
        ("ed25519", fixture!("ed25519")),
        ("ecdsa-p384-der", fixture!("p384")),
        ("ecdsa-p256-der", fixture!("p256")),
        ("rsa-pss-sha384", fixture!("rsa3072")),
        ("rsa-pkcs1-sha256", fixture!("rsa2048")),
    ] {
        let signature = lua_buffer(signature);
        runtime
            .exec(&format!(
                r"
                local key = crypto.importVerifyingKey('{algorithm}', [==[{public}]==])
                local signature = {signature}
                assert(key:verify('{DATA}', signature) == true, '{algorithm}')
                assert(key:verify('{DATA}.', signature) == false)
                assert(key:verify('{DATA}', flipped(signature, 40)) == false)
                "
            ))
            .unwrap_or_else(|error| panic!("{algorithm}: {error}"));
    }
    for (algorithm, private, public) in [
        ("ml-dsa-87", include_str!("fixtures/crypto/ml-dsa-87.pem"), fixture!("ml-dsa-87").0),
        ("ecdsa-p384", include_str!("fixtures/crypto/p384.pem"), fixture!("p384").0),
        ("rsa-pss-sha384", include_str!("fixtures/crypto/rsa3072.pem"), fixture!("rsa3072").0),
    ] {
        runtime
            .exec(&format!(
                r"
                local signature = crypto.importSigningKey('{algorithm}', [==[{private}]==]):sign('text')
                assert(crypto.importVerifyingKey('{algorithm}', [==[{public}]==]):verify('text', signature))
                "
            ))
            .unwrap_or_else(|error| panic!("{algorithm}: {error}"));
    }
}

/// A key is one algorithm's: another's bytes, a weaker curve or a short RSA key are refused.
#[test]
fn a_key_of_another_algorithm_is_refused_at_import() {
    runtime()
        .exec(&format!(
            r"
            local p256, p384 = [==[{p256}]==], [==[{p384}]==]
            assert(refused(crypto.importVerifyingKey, 'ecdsa-p384', p256):find('not a usable'))
            assert(refused(crypto.importVerifyingKey, 'ecdsa-p256', p384):find('not a usable'))
            assert(refused(crypto.importVerifyingKey, 'ed25519', p256):find('not a usable'))
            assert(refused(crypto.importVerifyingKey, 'ml-dsa-87', [==[{dsa65}]==]):find('not a usable'))
            assert(refused(crypto.importVerifyingKey, 'rsa-pss-sha384', p384):find('not a usable'))
            assert(refused(crypto.importVerifyingKey, 'ecdsa-p384', [==[{private}]==]):find('is not a public key'))
            assert(refused(crypto.importSigningKey, 'ecdsa-p384', p384):find('is not a P%-384 private key'))
            assert(refused(crypto.importSigningKey, 'ecdsa-p384', [==[{private256}]==]):find('the key is not a P%-384'))
            local small = refused(crypto.importSigningKey, 'rsa-pss-sha384', [==[{rsa2048}]==])
            assert(small:find('3072 to 8192 bits'), small)
            assert(refused(crypto.importVerifyingKey, 'rsa-pss-sha384', [==[{rsa1024}]==]):find('not a usable'))
            assert(crypto.importVerifyingKey('rsa-pss-sha384', [==[{rsa2048_public}]==]))
            ",
            p256 = include_str!("fixtures/crypto/p256.pub.pem"),
            p384 = include_str!("fixtures/crypto/p384.pub.pem"),
            dsa65 = include_str!("fixtures/crypto/ml-dsa-65.pub.pem"),
            private = include_str!("fixtures/crypto/p384.pem"),
            private256 = include_str!("fixtures/crypto/p256.pem"),
            rsa2048 = include_str!("fixtures/crypto/rsa2048.pem"),
            rsa2048_public = include_str!("fixtures/crypto/rsa2048.pub.pem"),
            rsa1024 = include_str!("fixtures/crypto/rsa1024.pub.pem"),
        ))
        .unwrap();
}

#[test]
fn hkdf_gives_one_key_per_purpose() {
    runtime()
        .exec(
            r"
            local function derive(secret, options)
                return buffer.tostring(crypto.hkdf(secret, options):exportSecret())
            end
            local key = crypto.hkdf('shared secret 01', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt' })
            assert(key.algorithm == 'aes-256-gcm')
            local base = derive('shared secret 01', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt' })
            assert(buffer.tostring(key:exportSecret()) == base and #base == 32)
            for name, other in {
                secret = derive('Shared secret 01', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt' }),
                info = derive('shared secret 01', { algorithm = 'aes-256-gcm', info = 'save v2', salt = 'salt' }),
                salt = derive('shared secret 01', { algorithm = 'aes-256-gcm', info = 'save v1' }),
                hash = derive('shared secret 01', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt', hash = 'sha512' }),
            } do
                assert(other ~= base, name)
            end
            assert(base == derive('shared secret 01', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt', hash = 'sha384' }))
            assert(refused(crypto.hkdf, 'fifteen bytes..', { algorithm = 'aes-256-gcm', info = '' }):find('at least 16 bytes, got 15'))
            assert(refused(crypto.hkdf, '', { algorithm = 'aes-256-gcm', info = '' }):find('got 0'))
            assert(refused(crypto.hkdf, 's', { algorithm = 'aes-256-gcm' }):find([[missing required option 'info']]))
            assert(refused(crypto.hkdf, 's', { algorithm = 'rot13', info = '' }):find('is not one of'))
            assert(refused(crypto.hkdf, 's', { algorithm = 'aes-256-gcm', info = '', hash = 'md5' }):find('sha256, sha384, sha512'))
            assert(refused(crypto.hkdf, 's', { algorithm = 'aes-256-gcm', info = '', slat = '' }):find('slat'))
            ",
        )
        .unwrap();
}

/// RFC 5869 has no SHA-384 vector, so OpenSSL is the second opinion on the default:
/// `openssl kdf -keylen 32 -kdfopt digest:SHA384 -kdfopt 'key:shared secret 01' -kdfopt salt:salt
/// -kdfopt info:info HKDF`.
#[test]
fn hkdf_agrees_with_openssl() {
    let expected = "92abff3768ed0e10354535b4d7573dd97f0a4573a3303f349d5dff36a73522fa";
    runtime()
        .exec(&format!(
            r"
            local key = crypto.hkdf('shared secret 01', {{ algorithm = 'aes-256-gcm', salt = 'salt', info = 'info' }})
            local hex = string.gsub(buffer.tostring(key:exportSecret()), '.', function(byte)
                return string.format('%02x', string.byte(byte))
            end)
            assert(hex == '{expected}', hex)
            "
        ))
        .unwrap();
}

/// The cheapest parameters a new hash may have.
const CHEAP: &str = "{ memoryKiB = 19456, passes = 2, lanes = 1 }";

#[test]
fn a_stored_hash_verifies_its_own_password_only() {
    runtime()
        .exec(&format!(
            r"
            local stored = crypto.hashPassword('hunter2', {CHEAP})
            assert(string.match(stored, '^%$argon2id%$v=19%$m=19456,t=2,p=1%$[%w+/]+%$[%w+/]+$'), stored)
            assert(stored ~= crypto.hashPassword('hunter2', {CHEAP}), 'a salt repeated')
            assert(crypto.verifyPassword('hunter2', stored) == true)
            assert(crypto.verifyPassword(buffer.fromstring('hunter2'), stored) == true)
            for _, wrong in {{ 'hunter3', 'hunter', 'hunter22', 'Hunter2', '' }} do
                assert(crypto.verifyPassword(wrong, stored) == false, wrong)
            end
            assert(string.find(crypto.hashPassword('hunter2'), 'm=65536,t=3,p=4', 1, true), 'the defaults changed')
            "
        ))
        .unwrap();
}

#[test]
fn passwords_agree_with_the_reference_implementation() {
    runtime()
        .exec(
            r"
            -- phc-winner-argon2's own test of Argon2id.
            local stored = '$argon2id$v=19$m=65536,t=2,p=1$c29tZXNhbHQ$CTFhFdXPJO1aFaMaO6Mm5c8y7cJHAph8ArZWb2GRPPc'
            assert(crypto.verifyPassword('password', stored))
            assert(not crypto.verifyPassword('passwore', stored))
            ",
        )
        .unwrap();
}

#[test]
fn a_hash_that_is_cheaper_than_a_new_one_needs_rehashing() {
    runtime()
        .exec(&format!(
            r"
            local stored = crypto.hashPassword('hunter2', {CHEAP})
            assert(crypto.needsRehash(stored) == true, 'below the defaults')
            assert(crypto.needsRehash(stored, {CHEAP}) == false)
            assert(crypto.needsRehash(stored, {{ memoryKiB = 19457, passes = 2 }}) == true)
            assert(crypto.needsRehash(stored, {{ memoryKiB = 19456, passes = 3 }}) == true)
            -- The same cost over an 11-byte salt, which is shorter than a new one.
            local short = '$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$CTFhFdXPJO1aFaMaO6Mm5c8y7cJHAph8ArZWb2GRPPc'
            assert(crypto.needsRehash(short) == true)
            assert(refused(crypto.needsRehash, 'hunter2'):find('not an Argon2id'))
            "
        ))
        .unwrap();
}

#[test]
fn a_password_key_needs_the_same_salt_and_cost() {
    runtime()
        .exec(
            r"
            local function key(password, salt, passes)
                return crypto.passwordKey(password, salt,
                    { algorithm = 'chacha20-poly1305', memoryKiB = 19456, passes = passes, lanes = 1 })
            end
            local salt = string.rep('s', 16)
            local sealed = key('hunter2', salt, 2):seal('save')
            assert(buffer.tostring(key('hunter2', salt, 2):open(sealed)) == 'save')
            assert(key('hunter3', salt, 2):open(sealed) == nil)
            assert(key('hunter2', string.rep('t', 16), 2):open(sealed) == nil)
            assert(key('hunter2', salt, 3):open(sealed) == nil)
            -- The message carries its key's commitment, and the key does nothing without one.
            local made = key('hunter2', salt, 2)
            assert(made.algorithm == 'chacha20-poly1305' and buffer.len(sealed) == 32 + 12 + 4 + 16)
            assert(made:open(flipped(sealed, 0)) == nil and made:open(flipped(sealed, 63)) == nil)
            local nonce = string.rep('n', 12)
            assert(refused(made.sealWithNonce, made, nonce, 'save'):find('a password key only seals and opens'))
            assert(refused(made.openWithNonce, made, nonce, sealed):find('a password key only seals and opens'))
            assert(refused(made.exportSecret, made):find('a password key only seals and opens'))
            local short = refused(key, 'hunter2', string.rep('s', 15), 2)
            assert(string.find(short, 'a salt is at least 16 random bytes, got 15', 1, true), short)
            assert(string.find(refused(crypto.passwordKey, 'hunter2', salt, {}), 'algorithm', 1, true))
            assert(refused(crypto.passwordKey, 'hunter2', salt, { algorithm = 'rot13' }))
            ",
        )
        .unwrap();
}

#[test]
fn a_new_hash_may_not_be_cheap_and_errors_never_quote_a_password() {
    runtime()
        .exec(
            r"
            for _, options in {
                { memoryKiB = 19455 }, { passes = 1 }, { lanes = 0 }, { passes = -1 }, { memoryKiB = 2 ^ 40 },
                { memoryKiB = 19456.5 }, { memory = 65536 }, { passes = '3' },
            } do
                local err = refused(crypto.hashPassword, 'hunter2', options)
                assert(not string.find(err, 'hunter2', 1, true), err)
            end
            for _, stored in { '', 'hunter2', '$argon2i$v=19$m=65536,t=2,p=1$c29tZXNhbHQ$CTFhFdXPJO1aFaMaO6Mm5c8y7cJHAph8ArZWb2GRPPc' } do
                local err = refused(crypto.verifyPassword, 'hunter2', stored)
                assert(string.find(err, 'not an Argon2id version 19 hash', 1, true), err)
                assert(not string.find(err, 'hunter2', 1, true), err)
            end
            ",
        )
        .unwrap();
}

#[test]
fn a_hostile_stored_hash_is_refused_before_it_costs_anything() {
    let runtime = runtime();
    let started = std::time::Instant::now();
    runtime
        .exec(
            r"
            local rest = '$c29tZXNhbHQ$CTFhFdXPJO1aFaMaO6Mm5c8y7cJHAph8ArZWb2GRPPc'
            for _, cost in {
                'm=4294967295,t=1,p=1', 'm=262145,t=1,p=1', 'm=65536,t=4294967295,p=1', 'm=262144,t=17,p=1',
                'm=65536,t=1,p=4294967295', 'm=65536,t=1,p=0', 'm=65536,t=0,p=1', 'm=0,t=1,p=1',
            } do
                refused(crypto.verifyPassword, 'hunter2', '$argon2id$v=19$' .. cost .. rest)
            end
            ",
        )
        .unwrap();
    // Any one of these would take minutes or gigabytes; a busy machine gets plenty of room.
    assert!(started.elapsed() < std::time::Duration::from_secs(10), "{:?}", started.elapsed());
}

#[test]
fn the_host_and_the_runtime_bound_a_passwords_memory() {
    let hash = "crypto.hashPassword('hunter2')";
    let cheap = format!("crypto.hashPassword('hunter2', {CHEAP})");
    let refused = |runtime: &Runtime, allowed: u32| {
        runtime
            .exec(&format!(
                "local err = refused(function() return {hash} end) \
                 assert(string.find(err, 'than the {allowed} KiB this runtime allows', 1, true), err)"
            ))
            .unwrap();
        runtime.exec(&cheap).unwrap();
    };
    refused(&runtime_with(CryptoExtension::new().max_password_memory(32 << 20)), 32 * 1024);

    // The runtime's own limit counts as it stands at the call.
    let runtime = runtime();
    runtime.exec(hash).unwrap();
    let mut limits = runtime.limits();
    limits.memory_bytes = 48 << 20;
    runtime.set_limits(limits);
    refused(&runtime, 48 * 1024);
}

#[test]
fn two_peers_agree_seal_open_sign_and_verify() {
    runtime()
        .exec(
            r"
            -- The server's identity, whose public half the client already has.
            local identity = crypto.generateSigningKey('ml-dsa-87')
            local known = crypto.importVerifyingKey('ml-dsa-87', identity:publicKey():export())

            -- Server: a key for this conversation, signed.
            local mine = crypto.generateAgreementKey('mlkem1024-p384')
            local offer = mine:publicKey():export()
            local nonce = string.rep('n', 32) -- random, from the client
            local signature = identity:sign('chat v1 offer' .. nonce .. buffer.tostring(offer))

            -- Client: the offer is the server's, so agree with it.
            assert(known:verify('chat v1 offer' .. nonce .. buffer.tostring(offer), signature))
            assert(not known:verify('chat v1 offer' .. string.rep('m', 32) .. buffer.tostring(offer), signature))
            local message, secret = crypto.encapsulate(crypto.importAgreementPublicKey('mlkem1024-p384', offer))
            local toServer = secret:deriveKey('aes-256-gcm', 'chat v1 client to server')
            local toClient = secret:deriveKey('aes-256-gcm', 'chat v1 server to client')
            local first = toServer:seal('hello', 'message 1')

            -- Server: the same keys, from the message.
            local shared = assert(mine:decapsulate(message))
            local fromClient = shared:deriveKey('aes-256-gcm', 'chat v1 client to server')
            local opened = assert(fromClient:open(first, 'message 1'))
            assert(buffer.tostring(opened) == 'hello')
            local second = shared:deriveKey('aes-256-gcm', 'chat v1 server to client'):seal('welcome', 'message 1')
            assert(buffer.tostring(toClient:open(second, 'message 1')) == 'welcome')

            -- One direction's key does not open the other's messages.
            assert(toServer:open(second, 'message 1') == nil)
            assert(fromClient:open(first, 'message 2') == nil)
            ",
        )
        .unwrap();
}

#[test]
fn an_altered_agreement_never_gives_the_peers_key() {
    runtime()
        .exec(
            r"
            local mine = crypto.generateAgreementKey('mlkem1024-p384')
            local message, secret = crypto.encapsulate(mine:publicKey())
            local sealed = secret:deriveKey('aes-256-gcm', 'v1'):seal('text')
            assert(buffer.len(message) == 1665)
            -- In ML-KEM's part: another secret, which the sealed message shows.
            local other = assert(mine:decapsulate(flipped(message, 100)))
            assert(other:deriveKey('aes-256-gcm', 'v1'):open(sealed) == nil)
            -- In the point, or the length: malformed.
            assert(mine:decapsulate(flipped(message, 1600)) == nil)
            assert(mine:decapsulate(buffer.create(1665)) == nil)
            assert(mine:decapsulate('') == nil)
            -- Another key's holder gets nothing from it.
            local theirs = assert(crypto.generateAgreementKey('mlkem1024-p384'):decapsulate(message))
            assert(theirs:deriveKey('aes-256-gcm', 'v1'):open(sealed) == nil)
            assert(mine:decapsulate(message):deriveKey('aes-256-gcm', 'v2'):open(sealed) == nil)
            ",
        )
        .unwrap();
}

#[test]
fn an_agreement_key_survives_storage_and_shows_nothing() {
    runtime()
        .exec(
            r"
            local mine = crypto.generateAgreementKey('mlkem1024-p384')
            local public = mine:publicKey()
            local stored = mine:exportSecret()
            assert(buffer.len(stored) == 3216 and buffer.len(public:export()) == 1665)
            local again = crypto.importAgreementKey('mlkem1024-p384', stored)
            assert(buffer.tostring(again:publicKey():export()) == buffer.tostring(public:export()))
            local message, secret = crypto.encapsulate(public)
            local key = assert(again:decapsulate(message)):deriveKey('chacha20-poly1305', 'v1')
            assert(key:open(secret:deriveKey('chacha20-poly1305', 'v1'):seal('text')))

            for _, handle in { mine, public, secret } :: { any } do
                assert(string.find(tostring(handle), '^dream%.crypto%.%a+'), tostring(handle))
                assert(#tostring(handle) < 80 and handle.secret == nil)
            end
            assert(mine.algorithm == 'mlkem1024-p384' and public.algorithm == 'mlkem1024-p384')
            assert((secret :: any).exportSecret == nil, 'a shared secret only derives keys')

            assert(refused(crypto.generateAgreementKey, 'x25519'))
            assert(refused(crypto.importAgreementKey, 'mlkem1024-p384', flipped(stored, 2000)))
            assert(refused(crypto.importAgreementKey, 'mlkem1024-p384', public:export()))
            assert(refused(crypto.importAgreementPublicKey, 'mlkem1024-p384', stored))
            assert(refused(crypto.importAgreementPublicKey, 'mlkem1024-p384', flipped(public:export(), 1600)))
            assert(refused(crypto.encapsulate, mine))
            assert(refused(secret.deriveKey, secret, 'rot13', 'v1'))
            assert(refused(secret.deriveKey, secret, 'aes-256-gcm'))
            ",
        )
        .unwrap();
}

#[test]
fn a_destroyed_key_does_nothing_and_gives_its_place_back() {
    runtime_with(CryptoExtension::new().max_keys(6))
        .exec(
            r"
            local key = crypto.generateKey('aes-256-gcm')
            local sealed = key:seal('text')
            local signing = crypto.generateSigningKey('ecdsa-p384')
            local verifying = signing:publicKey()
            local signature = signing:sign('text')
            local mine = crypto.generateAgreementKey('mlkem1024-p384')
            local public = mine:publicKey()
            local message, secret = crypto.encapsulate(public)
            assert(refused(crypto.generateKey, 'aes-256-gcm'):find('its maximum'))
            for _, handle in { key, signing, verifying, mine, public, secret } :: { any } do
                handle:destroy()
                handle:destroy()
            end
            local nonce = string.rep('n', 12)
            for name, call in {
                seal = function() key:seal('text') end,
                open = function() key:open(sealed) end,
                sealWithNonce = function() key:sealWithNonce(nonce, 'text') end,
                openWithNonce = function() key:openWithNonce(nonce, sealed) end,
                exportKey = function() key:exportSecret() end,
                sign = function() signing:sign('text') end,
                signingPublic = function() signing:publicKey() end,
                exportSigning = function() signing:exportSecret() end,
                verify = function() verifying:verify('text', signature) end,
                exportVerifying = function() verifying:export() end,
                agreementPublic = function() mine:publicKey() end,
                decapsulate = function() mine:decapsulate(message) end,
                exportAgreement = function() mine:exportSecret() end,
                exportPublic = function() public:export() end,
                encapsulate = function() crypto.encapsulate(public) end,
                deriveKey = function() secret:deriveKey('aes-256-gcm', 'v1') end,
            } do
                assert(refused(call):find('this key was destroyed'), name)
            end
            -- What a key is stays known, and its place is free at once.
            assert(key.algorithm == 'aes-256-gcm' and signing.algorithm == 'ecdsa-p384')
            local kept = {}
            for i = 1, 6 do kept[i] = crypto.generateKey('aes-256-gcm') end
            ",
        )
        .unwrap();
}

/// Live handles are bounded, and a collected one gives its place back.
#[test]
fn a_runtime_holds_only_so_many_keys() {
    runtime_with(CryptoExtension::new().max_keys(4))
        .exec(
            r"
            local kept = {}
            for i = 1, 4 do kept[i] = crypto.generateKey('aes-256-gcm') end
            assert(refused(crypto.generateKey, 'aes-256-gcm'):find('4 keys are alive in this runtime, its maximum'))
            assert(refused(crypto.generateSigningKey, 'ecdsa-p384'):find('its maximum'))
            for _, key in kept do key:destroy() end
            -- Far more than the maximum, one at a time: the collector frees what was dropped.
            for _ = 1, 50 do crypto.generateKey('aes-256-gcm') end
            -- A public key counts as well.
            table.clear(kept)
            kept[1] = crypto.generateSigningKey('ecdsa-p384')
            for i = 2, 4 do kept[i] = kept[1]:publicKey() end
            assert(refused(kept[1].publicKey, kept[1]):find('its maximum'))
            ",
        )
        .unwrap();
}
