#!/bin/sh
# Runs cargo without link-time optimization, for the edit-compile-test loop: a one-file change
# relinks in about a second instead of about four. `scripts/quick.sh test --features data data::`
#
# This is not the verified toolchain: nothing measured here means anything, and a passing run says
# nothing about what LLVM does to an optimized loop. Its builds live in target/quick, so switching
# back and forth rebuilds neither side. `scripts/gate.sh` runs the checks a commit needs.
#
# With ccache installed, a change to one C++ file compiles one file instead of all of Luau, and
# worktrees share what they have compiled. CC or CXX set in the environment is left alone.
set -eu
export RUSTFLAGS="-Clinker=clang -Clink-arg=-fuse-ld=lld"
export L3I_UNVERIFIED_TOOLCHAIN=1
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target/quick}"
if command -v ccache >/dev/null 2>&1; then
    export CC="${CC:-ccache clang}" CXX="${CXX:-ccache clang++}"
    # dream-net refuses a compiler behind a wrapper.
    export DREAM_NET_NATIVE_CC="${DREAM_NET_NATIVE_CC:-clang}"
    # Paths under the checkout are hashed relative to it, so another worktree's object is a hit.
    CCACHE_BASEDIR="$(cd "$(dirname "$0")/.." && pwd)"
    export CCACHE_BASEDIR CCACHE_NOHASHDIR=1 CCACHE_FILECLONE=1
    # An image-based system gives every version of clang the same modification time.
    export CCACHE_COMPILERCHECK="${CCACHE_COMPILERCHECK:-content}"
fi
exec cargo "$@"
