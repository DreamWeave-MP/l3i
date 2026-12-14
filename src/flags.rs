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
/// 0.750 graduated `LuauCompileLoopUnrollNegativeZero`, `LuauCompileCapturedCallTarget`,
/// `LuauCompileTableFoldFix`, `LuauPcallErrorContinuationReentry`, `LuauCoroutineFinally`,
/// `LuauPromoteProto`, `LuauCageSplitData` and `LuauLoadExplicitGcDisable`.
///
/// `LuauBytecodeFold`, which folds constants in the code the inliner builds, stays off: it turns
/// `0.5 * x` into `x * 0.5`, so a metamethod gets its operands the wrong way round. It is also
/// absent from a binary that never uses the inliner, so it could not be on this list.
pub const LUAU_FLAGS: &[&str] = &[
    // Compiler side
    // Luau 0.748: a bad character in a `declare extern type` definition is a parse error, where
    // the parser used to compare a name it did not have.
    "LuauDeclarationFixCrashOnBadUnicode",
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
    // Luau 0.742: `string.gsub` with a pattern that has no special characters searches for the
    // text directly, 1.9 to 6.9 times faster on literal patterns measured here. A dynamic flag,
    // off upstream by default.
    "LuauOptimizeStringGsub",
    // Luau 0.744: `table.create` and `table.clear` compile to fastcalls, 14 to 34% faster for
    // create and about 4 ns off a clear, measured here.
    "LuauCompileTableBuiltinsCreateClear",
    // Luau 0.748: a breakpoint lands in the code the inliner built, so the next call stops at it,
    // where it used to go into the code that had been replaced; and the inliner leaves a function
    // that has one alone. A call already running the replaced code goes on without stopping.
    "LuauSkipDebugLocked",
    // These two gate APIs the binder exposes (embedder GC integration with userdata marks and
    // weak references; the memory cage). Both are inert until a host installs the corresponding
    // callback.
    "LuauGcTraceUdata",
    "LuauBufferCage",
    // Luau 0.741's fix for GC pacing, which read a heap that shrank between measurements as an
    // enormous allocation rate. A dynamic flag, off upstream by default.
    "LuauGcHeapShrinkFix",
    // Luau 0.746: the string interning table hashes with a salt derived from the pointer
    // encoding key, so a script cannot choose strings that all land in one bucket. Inert in a
    // runtime with pointer encoding off.
    "LuauSaltedInterningTable",
    // Luau 0.750: a value that was a constant in one copy of inlined or unrolled code and a table in
    // the next is the table there, where it stayed the constant.
    "LuauCompileConstantRecordFix",
    // Luau 0.750: a write through the name an `if local`, `while local` or `if` expression binds is
    // seen by later reads of the table, which were compiled to the value it was made with.
    "LuauCompileTableFoldConditionLocals",
    // Luau 0.750: a wrapped coroutine that fails drops the finalizers it could not run, which
    // `coroutine.close` then took for those of a suspended one.
    "LuauCoroWrapFinalizeClear",
    // Luau 0.750: `@noinline` on a function keeps the compiler and the inliner from copying it into
    // its callers.
    "LuauNoInline",
    // Luau 0.750: `(A | B)` in `G<(A | B)?>` has a span that includes its parentheses.
    "LuauTypeGroupInTypeArgumentsLocation",
    // Luau 0.750: a resume that returns a few values checks that the stack has room for them, as it
    // did for many. No script is known to run out there.
    "LuauCoroResumeSpace",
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
/// `LuauCodegenBufferInteger`). Runtime recompilation
/// (`LuauRuntimeFeedback`, `LuauCodegenRuntimeFeedback`) stays off: Luau builds every function that
/// became hot in one step of the garbage collector, with no limit, and 100 small ones took 29 ms on
/// 0.750. Multi-lane dot products
/// (`LuauCodegenMultiLaneDot`) apply to nothing l3i lowers. 0.748 graduated
/// `LuauCodegenA64ForgLoopArray`, `LuauCodegenA64BitlrotateSelf`, `LuauCodegenUpdateSafeEnvList`,
/// `LuauCodegenImprovedExitSync` and `LuauCodegenDseTrackTagInvalidation`; 0.750
/// `LuauCodegenCmpAnySideEffecting`, `LuauCodegenMarkUsed`, `LuauCodeGenFastpcall`,
/// `LuauCodegenIntelMacUnwind`, `LuauCodegenA64ReloadLargeConstOffset`,
/// `LuauCodegenX64ConflictCheck`, `LuauCodegenUserdataDirect` and `LuauCodegenMetatableCache`.
pub const LUAU_CODEGEN_FLAGS: &[&str] = &[
    // Luau 0.747's fixes. A VM exit that restores a register stored in part (the value without the
    // tag) restores it under the tag the code expected there; and a fastcall's argument registers
    // get types only when the call's argument count is fixed, where a variable count used to give
    // registers the call never wrote a type.
    "LuauCodegenExitSyncExpectedTag",
    "LuauCodegenFastcallAnalysisLimit",
    // Luau 0.750: storing one value can settle where another is kept to be restored from; the
    // generator looks that up again, where it went on with the place from before.
    "LuauCodegenMaterializingInvalidation",
    // Luau 0.750: discarding a long chain of values nothing reads is a loop, where it was a recursion
    // that could overflow the native stack.
    "LuauCodegenIterativeKill",
    // Luau 0.750: on ARM64 a constant table key that native code passes by address is aligned to 8
    // bytes, as its type requires, where it was aligned to 4.
    "LuauCodegenA64AlignTValue",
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
    // A global used in its own first assignment, as `x = setmetatable(x, f())`, is checked, where it
    // failed one of Luau's assertions.
    "LuauFillInUninitializedGlobals",
    // Luau 0.750: a `for` over a table made by `x = setmetatable(x, {})` is checked, where the checker
    // overflowed its stack.
    "LuauIterableMetatableSelfReference",
    // A type function can negate an intersection, where that failed one of Luau's assertions.
    "LuauSupportNegationOfIntersectionType",
    // Luau 0.750: what a generic is matched with in one member of a union that does not fit is dropped
    // before the next. `pcall(pcall)` is an error for its missing argument.
    "LuauReworkSubtypingSubstitutions2",
    // Luau 0.750: `any` passes through a generic function given another, where that was an error.
    "LuauErrorSuppressionIncludedInGenerics",
    // Luau 0.750: a recursive type can leave out its type pack, where the checker gave up on it.
    "LuauSaturateMissingPackWithSharedEmptyPack",
    // Luau 0.750: a type that recurs with its type pack in another place is reported as recursive, where
    // the checker expanded it until it gave up.
    "LuauInfiniteTypeFinderSaturatesArguments",
    // Luau 0.750: `select` past the last argument has no values, where the checker never finished.
    "LuauAlwaysFillInSelectCall",
    // An intersection of functions keeps their results, where two that take the same arguments passed
    // for a function that returns nothing.
    "LuauFixNormalizeFunctionIntersections",
    // Luau 0.750: a value assigned to an element of `{ string } | { number }` has to fit both, where
    // it was not checked.
    "LuauAssignIndexHandlesUnions",
    // The name of a function being declared completes, where nothing was offered.
    "LuauRefactorAutocompleteAncestry",
    // A callback in a method call with explicit type arguments completes with their types, where it
    // had the method's generic ones.
    "LuauUseExplicitTypeArgsInGenerics",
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

/// Whether this build of Luau checks its internal assertions (`LUAU_ASSERT`, `api_check`): on in
/// builds with Rust debug assertions, off otherwise, where a failed check would trap.
pub fn luau_assertions() -> bool {
    // SAFETY: a constant the C++ build fixed; no VM involved.
    unsafe { ffi::l3i_luau_assertions() != 0 }
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_flag_exists_in_the_linked_luau() {
        super::initialize().unwrap();
        super::initialize().unwrap();
    }
}
