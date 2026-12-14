//! Process-global Luau feature-flag policy (`components/luau/runtimeflags.cpp`).
//!
//! Flags are global to the process and several of them change the bytecode the compiler
//! emits, so both VM creation and standalone compilation freeze the same policy before doing
//! anything else. Never Luau's CLI "enable everything": exactly the lists below.

use std::ffi::CString;
use std::sync::OnceLock;

use crate::error::{Error, Result};
use crate::raw::ffi;

/// l3i's flag policy for the Ast, Bytecode, Compiler, and VM components, which are always
/// linked: every flag here is on for the reason beside it. Runtime flags must be set before
/// `luaL_openlibs`. A flag Luau graduates, its enabled behavior made unconditional, comes off
/// the list: 0.741 graduated `LuauNoDuplicateBinaryPrefix` and `LuauCompileIifeInline`, and
/// 0.743 and 0.744 the compiler's `LuauCompileCleanBlockDeadClose`, `LuauCompileUndoEmitAdjust`,
/// `LuauCompileLoopUnrollZero` and `LuauCompileRecursiveAliases` and the runtime's
/// `LuauTableArrayAdjustCheck`, `LuauSplitTableLookups`, `LuauTableMoveTimeoutFix`,
/// `LuauNewPointerEncode`, `LuauPcallOptimize`, `LuauCallLuauTm`, `LuauBackedgeHeapCheck` and
/// `LuauFastpcallInterrupt`. 0.747 graduated `LuauCompileNoFoldVectorEqW`,
/// `LuauCompileMoveElision`, `LuauCompileFastpcall`, `LuauFastpcall` and `LuauTableRobustOom`,
/// and removed the integer type with its four flags here (`LuauIntegerType2`,
/// `LuauIntegerFastcalls`, `LuauIntegerBufferFastcalls`, `LuauIntegerLibrary`). 0.748 graduated
/// `LuauCompileConcatTargetTop`, `LuauCompileMoveElisionFix`, `LuauCompileReuseLocalRegs`,
/// `LuauCompileReuseLowersLimit`, `LuauLoadRemapOptionalUserdata` and `LuauTableFindImprovement`.
///
/// `LuauBytecodeFold`, which folds constants in the code the inliner builds, stays off: it turns
/// `0.5 * x` into `x * 0.5`, so a metamethod gets its operands the wrong way round. It is also
/// absent from a binary that never uses the inliner, so it could not be on this list.
pub const LUAU_FLAGS: &[&str] = &[
    // Compiler side
    // Luau 0.747: an unrolled loop's first iteration binds the loop variable to `from` exactly,
    // where it used to compute `from + 0 * step`, which turned a -0 start into +0.
    "LuauCompileLoopUnrollNegativeZero",
    // Luau 0.748: an inlined call whose result goes to a captured local is made in a fresh
    // register, where it used to run in the local's own, which the called function could clear.
    "LuauCompileCapturedCallTarget",
    // Luau 0.748: a bad character in a `declare extern type` definition is a parse error, where
    // the parser used to compare a name it did not have.
    "LuauDeclarationFixCrashOnBadUnicode",
    // Luau 0.742's fix for a miscompile: table constant folding, which no flag gates, kept folding
    // `t.a` after `t` had been an operand whose metamethod could write to it.
    "LuauCompileTableFoldFix",
    // `if local x = f() then ... end` syntax. The C++ binder leaves this off.
    "LuauExperimentalIfLocalSyntax",
    // Luau 0.745: `while local x = f() do ... end`, the condition re-evaluated and rebound every
    // iteration. Luau gates it behind a flag while the syntax is experimental; 0.746 renamed it
    // from `DebugLuauWhileLocalSyntax`.
    "LuauExperimentalWhileLocalSyntax",
    // Luau 0.746: a function that calls the global `require` is never inlined into its caller,
    // so `require` always runs in a frame of the function the script wrote.
    "LuauCompileRequireNoInline",
    // `export local`, `export const` and `export function`: a module returns its exports as a
    // frozen table, with the constant ones built into it.
    "LuauExportValueSyntax",
    "LuauOptimizeExportTable",
    // Runtime side
    "LuauOptimizeStringSplit",
    "FixMathNoisePrecision",
    // Luau 0.742: a protected call an error continuation starts inside a resumed coroutine is
    // resumed, where it used to be dropped.
    "LuauPcallErrorContinuationReentry",
    // Luau 0.742: `string.gsub` with a pattern that has no special characters searches for the
    // text directly, 1.9 to 6.9 times faster on literal patterns measured here. A dynamic flag,
    // off upstream by default.
    "LuauOptimizeStringGsub",
    // Luau 0.744: `table.create` and `table.clear` compile to fastcalls, 14 to 34% faster for
    // create and about 4 ns off a clear, measured here.
    "LuauCompileTableBuiltinsCreateClear",
    // A function the inliner has rebuilt runs as the rebuilt version; without this flag
    // `Runtime::set_jit_inliner` builds inlined versions that never run. With the inliner on, hot
    // interpreted calls to one function were 12 to 33% faster, measured here. Every script call
    // checks for a rebuilt version even with the inliner off: 3 more instructions, 0.8 to 0.9% on
    // the filter benchmarks. It is not raised by `set_jit_inliner`: the flag is process-wide, and
    // other threads may be running VMs that read it.
    "LuauPromoteProto",
    // Luau 0.748: a breakpoint lands in the code the inliner built, so the next call stops at it,
    // where it used to go into the code that had been replaced; and the inliner leaves a function
    // that has one alone. A call already running the replaced code goes on without stopping.
    "LuauSkipDebugLocked",
    // These two gate APIs the binder exposes (embedder GC integration with userdata marks and
    // weak references; the memory cage). Both are inert until a host installs the corresponding
    // callback.
    "LuauGcTraceUdata",
    "LuauBufferCage",
    // Luau 0.745: a caged buffer page keeps its header in ordinary memory and only its data in
    // the cage, so memory corruption inside the cage cannot reach the allocator's bookkeeping.
    // Inert until a host installs a cage.
    "LuauCageSplitData",
    // Luau 0.741's fix for GC pacing, which read a heap that shrank between measurements as an
    // enormous allocation rate. A dynamic flag, off upstream by default.
    "LuauGcHeapShrinkFix",
    // Luau 0.746: loading bytecode turns the collector off with its own switch, where it used to
    // raise the threshold, and a `collectgarbage` step or full collection requested while it is
    // off does nothing, so a collection cannot run on a half-loaded chunk.
    "LuauLoadExplicitGcDisable",
    // Luau 0.746: the string interning table hashes with a salt derived from the pointer
    // encoding key, so a script cannot choose strings that all land in one bucket. Inert in a
    // runtime with pointer encoding off.
    "LuauSaltedInterningTable",
];

/// The rest of the policy, defined in Luau's CodeGen component. CodeGen is compiled only
/// with the `jit` feature; without it these symbols do not exist. The X64/A64 flags are defined
/// in the per-architecture lowering files, which the linker only keeps for the target
/// architecture, so each of those exists at run time on its own architecture only.
/// Luau 0.742 removed `AddReturnExectargetCheck` together with
/// `disableNativeExecutionForFunction`, the one function that needed it; 0.743 and 0.744
/// graduated `LuauCodegenNoLinearFastpcall` and `LuauCodegenLimitVersions`; 0.745 graduated
/// `LuauCodegenX64IntSpillRestore`, `LuauCodegenExitSyncUpdate`,
/// `LuauCodegenScopedSpillKeepLazy`, `LuauCodegenNoZeroScale` and
/// `LuauCodegenLimitVersionsExtra`; 0.747 graduated `LuauCodegenPropagateFallbackTags` and removed
/// the integer type with its three flags here (`LuauCodegenInteger3`, `LuauCodegenIntegerCompare`,
/// `LuauCodegenBufferInteger`). 0.747's runtime recompilation (`LuauCodegenRuntimeFeedback`)
/// is a feature and stays off until it is measured on its own. Split-store forwarding
/// (`LuauCodegenForwardSplitStore`) was measured and changed nothing, and multi-lane dot products
/// (`LuauCodegenMultiLaneDot`) apply to nothing l3i lowers. 0.748 graduated
/// `LuauCodegenA64ForgLoopArray`, `LuauCodegenA64BitlrotateSelf`, `LuauCodegenUpdateSafeEnvList`,
/// `LuauCodegenImprovedExitSync` and `LuauCodegenDseTrackTagInvalidation`.
pub const LUAU_CODEGEN_FLAGS: &[&str] = &[
    // Luau 0.745's fixes. A comparison can run `__eq`, but one whose result went unused was
    // deleted with its metamethod; and a store removed from a register marked dead left the
    // register dead at a VM exit that still read it.
    "LuauCodegenCmpAnySideEffecting",
    "LuauCodegenMarkUsed",
    "LuauCodeGenFastpcall",
    // Luau 0.744's fix: code with a libunwind unwinder registers each FDE where it used to
    // register the whole frame, which Intel macOS needs.
    "LuauCodegenIntelMacUnwind",
    // Luau 0.744's A64 fix: a function with more than 256 constants reloads one past the
    // immediate offset instead of crashing.
    "LuauCodegenA64ReloadLargeConstOffset",
    // Luau 0.746: the final x64 pass folds a tag or integer load into the check that uses it only
    // when nothing between the two writes the register it reads.
    "LuauCodegenX64ConflictCheck",
    // Luau 0.747's fixes. A VM exit that restores a register stored in part (the value without the
    // tag) restores it under the tag the code expected there; and a fastcall's argument registers
    // get types only when the call's argument count is fixed, where a variable count used to give
    // registers the call never wrote a type.
    "LuauCodegenExitSyncExpectedTag",
    "LuauCodegenFastcallAnalysisLimit",
    // Native code reaches a tagged userdata's direct handlers as the interpreter does, through the
    // slot cached at the access, and looks a method up and calls it in one step. Measured here: a
    // method call takes 9 to 13% fewer instructions and a getter 26% fewer.
    "LuauCodegenUserdataDirect",
    // A native method call on a table reads `__index` from the cache `table.freeze` gives its
    // metatable, without a call of its own. Measured here: 10% fewer instructions.
    "LuauCodegenMetatableCache",
];

/// The flags defined in Luau's Analysis component, which only the `analysis` feature compiles.
/// `LuauExperimentalWhileLocalAnalysis` (0.745's `DebugLuauWhileLocalAnalysis`) types the
/// `while local` binding the parser flag lets through. `LuauBanGlobalsInTypeFunctions`, which 0.748
/// finishes, keeps a type function's globals apart from its module's. The linker keeps the file that defines it
/// only in a binary that uses the type checker, so a binary that doesn't has no such flag, and
/// none of its checks to apply it to.
pub const LUAU_ANALYSIS_FLAGS: &[&str] = &[
    "LuauExperimentalWhileLocalAnalysis",
    "LuauBanGlobalsInTypeFunctions",
    "LuauExportValueTypecheck",
    // Types the `if local` binding the parser flag lets through; without it the checker stops on an
    // internal error at the first one.
    "LuauExperimentalIfLocalAnalysis",
    // An export has the type written on it in the modules that require it, where it used to have
    // its initializer's; and all the names of `export local a, b = f()` are read-only there, as
    // other exports already were.
    "LuauExportAnnotationBinding",
    // An export initialized by a call has the type the call returns, where it used to have none.
    "LuauExportTypecheckTypepacks",
    // `function Library.f(...)` is checked against the type `Library` declares for `f`, where a
    // mismatch used to pass.
    "LuauCheckFunctionStatementTypes",
    // A `for` over a value that may not be iterable, as `number | { number }`, is an error, where
    // only a value that never was used to be; and the error says "not iterable" where it used to
    // say the value cannot be called.
    "LuauTypeCheckGeneralizedIterationSoundness",
    "LuauTypeCheckUseNotIterable",
    // `type number = string` is an error, where it used to be accepted.
    "LuauDisallowRedefiningBuiltinTypes",
    // `(assert)(x)` narrows `x` and `(error)(..)` ends its block, as they do without the
    // parentheses.
    "LuauDoesCallErrorUnwrapsGroups",
];

static INITIALIZED: OnceLock<std::result::Result<(), String>> = OnceLock::new();

/// True for a CodeGen flag that belongs to a lowering backend other than this target's, whose
/// object file (and flag registration) the linker leaves out.
fn is_foreign_architecture_flag(flag: &str) -> bool {
    (flag.contains("A64") && !cfg!(target_arch = "aarch64")) || (flag.contains("X64") && !cfg!(target_arch = "x86_64"))
}

/// Freezes the flag policy. Idempotent and thread-safe; [`crate::Runtime`] creation and
/// [`crate::source::compile`] both call it. An unknown flag name is a logic error rather than a
/// silent no-op, so drift against the linked Luau release is caught immediately.
pub fn initialize() -> Result<()> {
    INITIALIZED
        .get_or_init(|| {
            let codegen: &[&str] = if cfg!(feature = "jit") { LUAU_CODEGEN_FLAGS } else { &[] };
            for flag in LUAU_FLAGS.iter().chain(codegen) {
                let name = CString::new(*flag).expect("flag names are literals");
                // SAFETY: luau_setfflag only walks the static flag list and writes a bool.
                if unsafe { ffi::luau_setfflag(name.as_ptr(), 1) } == 0 && !is_foreign_architecture_flag(flag) {
                    return Err(format!("Luau {} has no fast flag named {flag}", crate::LUAU_VERSION));
                }
            }
            for flag in LUAU_ANALYSIS_FLAGS {
                let name = CString::new(*flag).expect("flag names are literals");
                // SAFETY: as above. Absent from a binary that does not use the type checker.
                unsafe { ffi::luau_setfflag(name.as_ptr(), 1) };
            }
            Ok(())
        })
        .clone()
        .map_err(Error::Logic)
}

/// Verify Analysis flags when the frontend is actually linked and used. Merely enabling the
/// feature does not keep its object files in a binary that never invokes Analysis.
#[cfg(feature = "analysis")]
pub(crate) fn validate_analysis() -> Result<()> {
    for flag in LUAU_ANALYSIS_FLAGS {
        if crate::memory::fast_flag(flag) != Some(true) {
            return Err(Error::logic(format!(
                "Luau {} Analysis fast flag {flag} is missing or disabled",
                crate::LUAU_VERSION
            )));
        }
    }
    Ok(())
}

static COROUTINE_FINALIZERS: OnceLock<std::result::Result<bool, String>> = OnceLock::new();

/// Decides, once per process, whether Luau's coroutine finalizers are on, and returns the
/// decision. `LuauCoroutineFinally` is process-wide, and a VM has to open its coroutine library
/// and collect its threads under the value it goes on to run with, so the flag can only be
/// raised before any VM exists: the first runtime built decides. A later runtime that asks for
/// finalizers in a process that went without them is refused; one that does not ask in a process
/// that has them gets them anyway.
pub(crate) fn decide_coroutine_finalizers(requested: bool) -> Result<bool> {
    let decided = COROUTINE_FINALIZERS
        .get_or_init(|| {
            if requested {
                // SAFETY: luau_setfflag only walks the static flag list and writes a bool. This
                // is the first runtime build of the process, so no VM made by this crate has
                // opened its libraries without the flag.
                unsafe {
                    if ffi::luau_setfflag(c"LuauCoroutineFinally".as_ptr(), 1) == 0 {
                        return Err(format!(
                            "Luau {} has no fast flag named LuauCoroutineFinally",
                            crate::LUAU_VERSION
                        ));
                    }
                    // Types `coroutine.finally`; defined in Analysis, which only the `analysis`
                    // feature links, so its absence is not an error.
                    ffi::luau_setfflag(c"LuauCoroutineFinallyAnalysis".as_ptr(), 1);
                }
            }
            Ok(requested)
        })
        .clone()
        .map_err(Error::Logic)?;
    if requested && !decided {
        return Err(Error::logic(
            "Coroutine finalizers must be chosen by the first runtime of the process: Luau's flag is process-wide and a runtime was already built without them",
        ));
    }
    Ok(decided)
}

/// Whether this build of Luau checks its internal assertions (`LUAU_ASSERT`, `api_check`): on in
/// builds with Rust debug assertions, off otherwise, where a failed check would trap.
pub fn luau_assertions() -> bool {
    // SAFETY: a constant the C++ build fixed; no VM involved.
    unsafe { ffi::l3i_luau_assertions() != 0 }
}

/// Whether this process runs with coroutine finalizers
/// ([`crate::runtime::RuntimeBuilder::coroutine_finalizers`]). False until a runtime is built.
pub fn coroutine_finalizers() -> bool {
    matches!(COROUTINE_FINALIZERS.get(), Some(Ok(true)))
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_flag_exists_in_the_linked_luau() {
        super::initialize().unwrap();
        super::initialize().unwrap();
    }
}
