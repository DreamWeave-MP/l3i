#!/bin/sh
# Every check a commit needs, stopping at the first that fails. A step that fails prints the end of
# its log; all logs stay in target/gate.
#
#   scripts/gate.sh               no link-time optimization (scripts/quick.sh)
#   scripts/gate.sh --verified    tests with the verified toolchain, as CI runs them: for a change to
#                                 build.rs, the toolchain or the FFI
#
# On Linux each step runs in a cgroup capped at L3I_GATE_MEMORY (7G), so one that runs away is killed
# alone. `peak` is that cgroup's memory, page cache included.
set -u
cd "$(dirname "$0")/.." || exit 1
verified=
case "${1:-}" in
    '') ;;
    --verified) verified=1 ;;
    *) echo "usage: scripts/gate.sh [--verified]" >&2; exit 64 ;;
esac
logs=target/gate
mkdir -p "$logs"
memory=${L3I_GATE_MEMORY:-7G}
capped=
if systemd-run --user --scope --quiet true 2>/dev/null; then capped=1; fi

step() {
    name=$1
    shift
    log=$logs/$name.log
    rm -f "$logs/peak"
    started=$(date +%s)
    if [ -n "$capped" ]; then
        # The inner shell reads the cgroup's peak before the cgroup is gone.
        # shellcheck disable=SC2016
        systemd-run --user --scope --quiet --collect --expand-environment=no \
            -p MemoryMax="$memory" -p MemorySwapMax=1G -p OOMPolicy=continue -- \
            sh -c 'peak=$1; shift; "$@"; status=$?
                cat "/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.peak" > "$peak" 2>/dev/null
                exit $status' sh "$logs/peak" "$@" > "$log" 2>&1
    else
        "$@" > "$log" 2>&1
    fi
    status=$?
    took=$(($(date +%s) - started))s
    if [ -s "$logs/peak" ]; then took="$took, peak $(($(cat "$logs/peak") / 1048576)) MB"; fi
    if [ "$status" -ne 0 ]; then
        tail -n 60 "$log"
        echo "gate: $name FAILED with $status ($took): $log"
        exit "$status"
    fi
    echo "gate: $name passed ($took)"
}

msrv=$(sed -n 's/^rust-version = "\(.*\)"$/\1/p' Cargo.toml)
quick=scripts/quick.sh
step fmt cargo fmt --all --check
# None of these links, so none of them needs Luau compiled.
export L3I_CHECK_ONLY=1
step clippy-all "$quick" clippy --workspace --all-targets --all-features -- -W clippy::pedantic -D warnings
step clippy-default "$quick" clippy --workspace -- -W clippy::pedantic -D warnings
# dream-net's own C++ is built for LTO by a clang newer than this toolchain's LLVM unless told not to.
step msrv env DREAM_NET_NATIVE_LTO=off "$quick" "+$msrv" check --all-features
step doc env RUSTDOCFLAGS=-Dwarnings "$quick" doc --all-features --no-deps
unset L3I_CHECK_ONLY
if [ -n "$verified" ]; then
    # Each link is a whole ThinLTO run of several gigabytes: a few at a time.
    step test-verified cargo test --workspace --all-features -j 4
else
    # Clippy has checked the examples, so they are not linked here; that leaves out the doctests too.
    step test "$quick" test --workspace --all-features --lib --tests
    step doctest "$quick" test --workspace --all-features --doc
fi
echo "gate: passed"
