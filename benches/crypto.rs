//! `@dream/crypto` from Luau: sealing and opening a small message and a mebibyte with each cipher,
//! and generating keys, signing and verifying with each signing algorithm. Then one password, at
//! the cheapest parameters allowed, the defaults, and the most work the default limits allow; and
//! each step of a key agreement.

#![allow(clippy::semicolon_if_nothing_returned, clippy::missing_panics_doc)]

use std::time::Duration;

use criterion::{Criterion, Throughput, criterion_group};
use l3i::Runtime;
use l3i::crypto::CryptoExtension;
use l3i::extension::{RuntimePlan, RuntimePolicy};

fn runtime() -> Runtime {
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/crypto", "crypto"))
        .extension(CryptoExtension::default())
        .finalize()
        .unwrap();
    Runtime::from_plan(&plan).unwrap()
}

fn ciphers(c: &mut Criterion) {
    let runtime = runtime();
    for (size, label) in [(64, "64 B"), (1 << 20, "1 MiB")] {
        let mut group = c.benchmark_group(format!("crypto_cipher_{label}"));
        group.throughput(Throughput::Bytes(size));
        for algorithm in ["aes-256-gcm", "chacha20-poly1305"] {
            for (name, body) in [("seal", "key:seal(plain)"), ("open", "key:open(sealed)")] {
                let function = runtime
                    .load_function(&format!(
                        "local key = crypto.generateKey('{algorithm}') local plain = buffer.create({size}) \
                         local sealed = key:seal(plain) return function() return buffer.len({body}) end"
                    ))
                    .unwrap();
                let stack = runtime.stack();
                group.bench_function(format!("{algorithm} {name}"), |b| {
                    b.iter(|| function.invoke::<f64, _>(&stack, ()).unwrap())
                });
            }
        }
        group.finish();
    }
}

fn signatures(c: &mut Criterion) {
    let runtime = runtime();
    let mut group = c.benchmark_group("crypto_signature");
    group.sample_size(20);
    for algorithm in ["ml-dsa-87", "ecdsa-p384", "rsa-3072"] {
        for (name, body) in [
            ("generate", "crypto.generateSigningKey(algorithm)"),
            ("sign", "signing:sign('data')"),
            ("verify", "assert(public:verify('data', signature))"),
        ] {
            // Finding RSA primes takes a different while every time, up to seconds.
            if algorithm == "rsa-3072" && name == "generate" {
                continue;
            }
            let function = runtime
                .load_function(&format!(
                    "local algorithm = '{algorithm}' local signing = crypto.generateSigningKey(algorithm) \
                     local public, signature = signing:publicKey(), signing:sign('data') \
                     return function() {body} return 0 end"
                ))
                .unwrap();
            let stack = runtime.stack();
            group.bench_function(format!("{algorithm} {name}"), |b| {
                b.iter(|| function.invoke::<f64, _>(&stack, ()).unwrap())
            });
        }
    }
    group.finish();
}

fn agreement(c: &mut Criterion) {
    let runtime = runtime();
    let mut group = c.benchmark_group("crypto_agreement");
    for (name, body) in [
        ("generate", "crypto.generateAgreementKey('mlkem1024-p384')"),
        ("encapsulate", "crypto.encapsulate(public)"),
        ("decapsulate", "assert(mine:decapsulate(message))"),
        ("derive", "secret:deriveKey('aes-256-gcm', 'v1')"),
    ] {
        let function = runtime
            .load_function(&format!(
                "local mine = crypto.generateAgreementKey('mlkem1024-p384') local public = mine:publicKey() \
                 local message, secret = crypto.encapsulate(public) return function() {body} return 0 end"
            ))
            .unwrap();
        let stack = runtime.stack();
        group.bench_function(name, |b| b.iter(|| function.invoke::<f64, _>(&stack, ()).unwrap()));
    }
    group.finish();
}

fn configure() -> Criterion {
    Criterion::default().warm_up_time(Duration::from_secs(1)).measurement_time(Duration::from_secs(3))
}

fn passwords(c: &mut Criterion) {
    let runtime = runtime();
    let mut group = c.benchmark_group("crypto_password");
    group.sample_size(10);
    for (name, options) in [
        ("least", "{ memoryKiB = 19456, passes = 2, lanes = 1 }"),
        ("default", "{}"),
        ("most", "{ memoryKiB = 262144, passes = 16 }"),
    ] {
        let function = runtime
            .load_function(&format!("return function() return #crypto.hashPassword('hunter2', {options}) end"))
            .unwrap();
        let stack = runtime.stack();
        group.bench_function(name, |b| b.iter(|| function.invoke::<f64, _>(&stack, ()).unwrap()));
    }
    group.finish();
}

criterion_group! { name = benches; config = configure(); targets = ciphers, signatures, passwords, agreement }
