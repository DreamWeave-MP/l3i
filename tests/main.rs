//! The integration tests, linked as one binary: with cross-language LTO every test binary
//! pays a full link-time codegen, so one link instead of seventeen keeps `cargo test` fast.
//! Run one file's tests with `cargo test <file>::`.

// The shared CI runs `-W clippy::pedantic -D warnings`; tests compare floats exactly on purpose
// and read like the C++ contracts they port.
#![allow(
    clippy::float_cmp,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::borrow_as_ptr,
    clippy::ref_as_ptr,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::items_after_statements,
    clippy::needless_pass_by_value
)]

/// Runs `source` with each of `bindings` a local of it, and returns what it returns. A sealed
/// runtime takes no global after its first chunk, so a value a test makes later reaches a script
/// this way, as an embedder's would.
pub fn run_with<R: l3i::call::CallResults>(
    runtime: &l3i::Runtime,
    bindings: &[(&str, &l3i::value::Value)],
    source: &str,
) -> l3i::Result<R> {
    let names: Vec<&str> = bindings.iter().map(|(name, _)| *name).collect();
    let reads: Vec<String> = names.iter().map(|name| format!("bindings.{name}")).collect();
    let locals =
        if names.is_empty() { String::new() } else { format!("local {} = {}\n", names.join(", "), reads.join(", ")) };
    let function = runtime.load_function(&format!("return function(bindings)\n{locals}{source}\nend"))?;
    let stack = runtime.stack();
    let table = stack.with_frame(|frame| {
        let table = frame.push_table(0, bindings.len())?;
        for (name, value) in bindings {
            table.raw_set_value(frame, name, *value)?;
        }
        l3i::value::Value::store(table.value())
    })?;
    function.invoke(&stack, (&table,))
}

/// Whether work grows no worse than linearly from `small` to four times it, where `fastest(size)`
/// is the quickest of a few runs at that size. Wall time on a shared runner is noisy in one
/// direction only: a sample can be slowed, never sped up. So one slow sample proves nothing, and
/// the bound has to fail on every attempt to fail. Quadratic growth is sixteen times for four
/// times the input and fails all of them. `Err` holds what each attempt measured.
fn grows_linearly(mut fastest: impl FnMut(usize) -> std::time::Duration, small: usize) -> Result<(), String> {
    use std::time::Duration;
    const ATTEMPTS: usize = 5;
    // Below this a run is mostly its fixed costs, and a ratio of two of those says nothing.
    let floor = Duration::from_millis(5);
    let mut measured = Vec::with_capacity(ATTEMPTS);
    for _ in 0..ATTEMPTS {
        let (few, many) = (fastest(small).max(floor), fastest(small * 4).max(floor));
        if many < few * 10 {
            return Ok(());
        }
        measured.push((few, many));
    }
    Err(format!("{measured:?} for {small} and {} on every attempt", small * 4))
}

/// Runs the test `name` again, alone in a child process of this binary: for a test that needs a process
/// nothing else has touched, which is no reason to link another binary. True in the parent, once the
/// child has passed; false in the child.
#[cfg(all(feature = "process", target_os = "linux"))]
fn passed_in_a_child_process(name: &str) -> bool {
    if std::env::var_os("L3I_TEST_CHILD").is_some() {
        return false;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--test-threads=1", "--nocapture"])
        .env("L3I_TEST_CHILD", "1")
        .output()
        .unwrap();
    let (stdout, stderr) = (String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "{stdout}{stderr}");
    assert!(stdout.contains("1 passed"), "the child ran the scenario: {stdout}");
    // A child that skipped the test says so here.
    eprint!("{stderr}");
    true
}

#[test]
fn grows_linearly_fails_only_what_is_slow_on_every_attempt() {
    use std::time::Duration;
    let ms = |count: usize| Duration::from_millis(count as u64);
    // Four times the input for four times the time passes; for sixteen times, never.
    assert!(grows_linearly(ms, 100).is_ok());
    assert!(grows_linearly(|size| ms(size * size / 100), 100).is_err());
    // A sample slowed once is noise, and the attempt after it decides.
    let mut samples = 0;
    let slowed_once = |size| {
        samples += 1;
        if samples == 2 { ms(1_000_000) } else { ms(size) }
    };
    assert!(grows_linearly(slowed_once, 100).is_ok());
    assert_eq!(samples, 4);
}

#[cfg(feature = "analysis")]
mod analysis;
#[cfg(feature = "audio")]
mod audio;
mod bits64;
mod boundaries;
#[cfg(feature = "bytes")]
mod bytes;
mod call;
mod carrier_corpus;
mod carrier_cost;
#[cfg(feature = "jit")]
mod carrier_equivalence;
mod comprehension;
#[cfg(feature = "compute")]
mod compute;
#[cfg(feature = "crypto")]
mod crypto;
#[cfg(feature = "data")]
mod data;
mod debug;
mod dialect;
mod direct;
#[cfg(feature = "dns")]
mod dns;
mod excellence;
#[cfg(all(feature = "jit", feature = "syntax"))]
mod export_inlining;
mod exports;
mod extension;
mod first_keyed;
#[cfg(feature = "fs")]
mod fs;
#[cfg(feature = "fs-authenticated")]
mod fs_authenticated;
#[cfg(feature = "fs-watch")]
mod fs_watch;
#[cfg(feature = "jit")]
mod hook_userdata;
#[cfg(all(feature = "dns", feature = "tls"))]
mod https;
#[cfg(feature = "intern")]
mod intern;
#[cfg(feature = "intl")]
mod intl;
mod iterator;
mod layouts;
mod libraries;
mod local_else;
mod lowering;
mod luau_0747;
mod luau_0748;
mod luau_0750;
mod luau_exports;
mod match_statement;
mod memory;
mod metatable;
mod module;
#[cfg(feature = "jit")]
mod native_code;
mod nesting;
mod nil_guard;
mod packed_carrier;
mod patterns;
mod primitives;
#[cfg(feature = "process")]
mod process;
#[cfg(all(feature = "process", target_os = "linux"))]
mod process_leaks;
#[cfg(all(feature = "process", target_os = "linux"))]
mod process_secret_leaks;
mod quat;
mod raster;
mod require;
mod safe_navigation;
mod sandbox;
mod seal;
#[cfg(feature = "soft-render")]
mod soft_render;
mod source;
mod stack_limits;
#[cfg(feature = "syntax")]
mod syntax;
mod tagged;
#[cfg(feature = "tcp")]
mod tcp;
mod thread;
#[cfg(feature = "tls")]
mod tls;
mod type_surface;
#[cfg(all(feature = "analysis", feature = "soft-render"))]
mod typed_definitions;
#[cfg(feature = "jit")]
mod typed_fields;
mod udp;
mod untagged;
mod vector_writer;
mod watchdog;
