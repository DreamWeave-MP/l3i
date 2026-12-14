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
            local key = crypto.hkdf('shared secret', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt' })
            assert(key.algorithm == 'aes-256-gcm')
            local base = derive('shared secret', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt' })
            assert(buffer.tostring(key:exportSecret()) == base and #base == 32)
            for name, other in {
                secret = derive('Shared secret', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt' }),
                info = derive('shared secret', { algorithm = 'aes-256-gcm', info = 'save v2', salt = 'salt' }),
                salt = derive('shared secret', { algorithm = 'aes-256-gcm', info = 'save v1' }),
                hash = derive('shared secret', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt', hash = 'sha512' }),
            } do
                assert(other ~= base, name)
            end
            assert(base == derive('shared secret', { algorithm = 'aes-256-gcm', info = 'save v1', salt = 'salt', hash = 'sha384' }))
            assert(refused(crypto.hkdf, 's', { algorithm = 'aes-256-gcm' }):find([[missing required option 'info']]))
            assert(refused(crypto.hkdf, 's', { algorithm = 'rot13', info = '' }):find('is not one of'))
            assert(refused(crypto.hkdf, 's', { algorithm = 'aes-256-gcm', info = '', hash = 'md5' }):find('sha256, sha384, sha512'))
            assert(refused(crypto.hkdf, 's', { algorithm = 'aes-256-gcm', info = '', slat = '' }):find('slat'))
            ",
        )
        .unwrap();
}

/// RFC 5869 has no SHA-384 vector, so OpenSSL is the second opinion on the default:
/// `openssl kdf -keylen 32 -kdfopt digest:SHA384 -kdfopt key:secret -kdfopt salt:salt
/// -kdfopt info:info HKDF`.
#[test]
fn hkdf_agrees_with_openssl() {
    let expected = "29c042775183ec5dbc2c085eb49502b15d9e8abe4a4c1ef98e8e0fb95ad5f6a9";
    runtime()
        .exec(&format!(
            r"
            local key = crypto.hkdf('secret', {{ algorithm = 'aes-256-gcm', salt = 'salt', info = 'info' }})
            local hex = string.gsub(buffer.tostring(key:exportSecret()), '.', function(byte)
                return string.format('%02x', string.byte(byte))
            end)
            assert(hex == '{expected}', hex)
            "
        ))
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
            table.clear(kept)
            -- Far more than the maximum, one at a time.
            for _ = 1, 50 do crypto.generateKey('aes-256-gcm') end
            -- A public key counts as well.
            kept[1] = crypto.generateSigningKey('ecdsa-p384')
            for i = 2, 4 do kept[i] = kept[1]:publicKey() end
            assert(refused(kept[1].publicKey, kept[1]):find('its maximum'))
            ",
        )
        .unwrap();
}
