//! Source compilation: an explicit `CompileOptions` always travels with the source, never
//! Luau's silent defaults (`components/luau/compileoptions.hpp`, `bytecode.cpp`). And
//! [`LoadScope`], loading a chunk on the thread of any scope with the runtime's native code
//! policy applied.

use std::ffi::{CString, c_char, c_int};
use std::ptr;

use crate::error::{Error, Result};
use crate::raw::ffi;
use crate::stack::Scope;
use crate::value::{Function, Value};

/// Luau compiler policy. Defaults match OpenMW: optimisation 2, line info and function names,
/// no type information, no coverage.
#[derive(Clone)]
pub struct CompileOptions {
    pub optimization_level: u8,
    pub debug_level: u8,
    pub type_info_level: u8,
    pub coverage_level: u8,
    /// Alternative global vector constructor `vector_lib.vector_ctor`, in addition to `vector.create`.
    pub vector_lib: Option<CString>,
    pub vector_ctor: Option<CString>,
    /// Alternative vector type name for type tables, in addition to `vector`.
    pub vector_type: Option<CString>,
    pub mutable_globals: Vec<CString>,
    pub userdata_types: Vec<CString>,
    /// Type names compiled as `any`: the packed scalar kinds (`crate::packed::carrier`), which
    /// the compiler would otherwise take for userdata, so a native function annotated with one
    /// would refuse its own arguments at the entry guard and run at interpreter speed. Only the
    /// bytecode compile sees this; analysis keeps the names. The default lists l3i's own kinds; a
    /// plan adds its host kinds, and `Runtime::register_packed` adds the kind it registers.
    pub packed_types: Vec<CString>,
    pub disabled_builtins: Vec<CString>,
    /// Libraries whose members the compiler may ask about through `library_members`
    /// (`librariesWithKnownMembers`); the compiler folds constant members and specialises on
    /// member types.
    pub known_libraries: Vec<CString>,
    /// Answers the compiler's member queries for the known libraries.
    pub library_members: Option<std::rc::Rc<dyn LibraryMembers>>,
}

/// Compile-time knowledge about a library's members (`lua_LibraryMemberTypeCallback` and
/// `lua_LibraryMemberConstantCallback`).
pub trait LibraryMembers {
    /// The bytecode type of `library.member`, as a `LuauBytecodeType` value
    /// (`native_code::ir::bytecode_type` constants), or `None` for unknown.
    fn member_type(&self, library: &str, member: &str) -> Option<u8> {
        let _ = (library, member);
        None
    }
    /// The constant value of `library.member`, if it is one.
    fn member_constant(&self, library: &str, member: &str) -> Option<CompileConstant> {
        let _ = (library, member);
        None
    }
    /// What identifies these answers, for caches of what is compiled with them: two values with
    /// one identity answer every query alike. `None`, the default, keys nothing: export-inlining
    /// cache keys ([`crate::exports::cache_key`]) are then refused.
    fn identity(&self) -> Option<u128> {
        None
    }
}

/// A constant the compiler may fold in place of a library member access.
#[derive(Clone, Debug, PartialEq)]
pub enum CompileConstant {
    Nil,
    Boolean(bool),
    Number(f64),
    Vector(f32, f32, f32),
    String(String),
}

thread_local! {
    static ACTIVE_MEMBERS: std::cell::RefCell<Option<std::rc::Rc<dyn LibraryMembers>>> = const { std::cell::RefCell::new(None) };
    /// String constants handed to the compiler are borrowed, not copied, until compilation ends.
    static CONSTANT_STRINGS: std::cell::RefCell<Vec<Box<str>>> = const { std::cell::RefCell::new(Vec::new()) };
}

unsafe fn member_names<'a>(library: *const c_char, member: *const c_char) -> Option<(&'a str, &'a str)> {
    if library.is_null() || member.is_null() {
        return None;
    }
    // SAFETY: the compiler passes NUL-terminated names valid for the call.
    unsafe { Some((std::ffi::CStr::from_ptr(library).to_str().ok()?, std::ffi::CStr::from_ptr(member).to_str().ok()?)) }
}

unsafe extern "C" fn member_type_callback(library: *const c_char, member: *const c_char) -> c_int {
    let _guard = crate::raw::trampoline::AbortOnPanic::new();
    let Some((library, member)) = (unsafe { member_names(library, member) }) else { return -1 };
    // Cloned out first: the host's answer may itself compile, which installs its own members.
    let members = ACTIVE_MEMBERS.with(|active| active.borrow().clone());
    members.and_then(|members| members.member_type(library, member)).map_or(-1, c_int::from)
}

unsafe extern "C" fn member_constant_callback(
    library: *const c_char,
    member: *const c_char,
    constant: *mut ffi::lua_CompileConstant,
) {
    let _guard = crate::raw::trampoline::AbortOnPanic::new();
    let Some((library, member)) = (unsafe { member_names(library, member) }) else { return };
    // Cloned out first, as in `member_type_callback`.
    let members = ACTIVE_MEMBERS.with(|active| active.borrow().clone());
    let value = members.and_then(|members| members.member_constant(library, member));
    // SAFETY: `constant` is the compiler's slot for this query.
    unsafe {
        match value {
            None => {}
            Some(CompileConstant::Nil) => ffi::luau_set_compile_constant_nil(constant),
            Some(CompileConstant::Boolean(b)) => ffi::luau_set_compile_constant_boolean(constant, c_int::from(b)),
            Some(CompileConstant::Number(n)) => ffi::luau_set_compile_constant_number(constant, n),
            Some(CompileConstant::Vector(x, y, z)) => ffi::luau_set_compile_constant_vector(constant, x, y, z, 0.0),
            Some(CompileConstant::String(text)) => {
                let kept: Box<str> = text.into_boxed_str();
                ffi::luau_set_compile_constant_string(constant, kept.as_ptr().cast(), kept.len());
                CONSTANT_STRINGS.with(|strings| strings.borrow_mut().push(kept));
            }
        }
    }
}

impl std::fmt::Debug for CompileOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompileOptions")
            .field("optimization_level", &self.optimization_level)
            .field("debug_level", &self.debug_level)
            .field("type_info_level", &self.type_info_level)
            .field("coverage_level", &self.coverage_level)
            .field("vector_lib", &self.vector_lib)
            .field("vector_ctor", &self.vector_ctor)
            .field("vector_type", &self.vector_type)
            .field("mutable_globals", &self.mutable_globals)
            .field("userdata_types", &self.userdata_types)
            .field("packed_types", &self.packed_types)
            .field("disabled_builtins", &self.disabled_builtins)
            .field("known_libraries", &self.known_libraries)
            .field("library_members", &self.library_members.is_some())
            .finish()
    }
}

impl Default for CompileOptions {
    fn default() -> Self {
        CompileOptions {
            optimization_level: 2,
            debug_level: 1,
            type_info_level: 0,
            coverage_level: 0,
            vector_lib: None,
            vector_ctor: None,
            vector_type: None,
            mutable_globals: Vec::new(),
            userdata_types: Vec::new(),
            packed_types: crate::packed::builtin_kinds()
                .iter()
                .map(|kind| kind.name)
                .chain(crate::packed::WIDE_NAMES)
                .map(|name| CString::new(name).expect("kind names have no NUL"))
                .collect(),
            disabled_builtins: Vec::new(),
            known_libraries: Vec::new(),
            library_members: None,
        }
    }
}

fn c_ptr(value: Option<&CString>) -> *const c_char {
    value.map_or(ptr::null(), |s| s.as_ptr())
}

/// NUL-terminated array of C strings, or null when empty (Luau treats null as "none").
fn c_array(values: &[CString], storage: &mut Vec<*const c_char>) -> *const *const c_char {
    if values.is_empty() {
        return ptr::null();
    }
    storage.extend(values.iter().map(|s| s.as_ptr()));
    storage.push(ptr::null());
    storage.as_ptr()
}

/// A parameter of a native function that Luau's compiler still types as a plain userdata after
/// the packed-kind erasure: its entry guard refuses a packed scalar on every call, so the
/// function runs, correctly, at interpreter speed. Positions are 1-based, in the source as
/// written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeAnnotationWarning {
    pub line: u32,
    pub column: u32,
    pub parameter: String,
    /// The type name the compiler did not know.
    pub type_name: String,
}

impl std::fmt::Display for NativeAnnotationWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{}: parameter '{}' is annotated '{}', which this compile types as a userdata: a native entry guard will refuse a packed scalar there",
            self.line, self.column, self.parameter, self.type_name
        )
    }
}

/// #30's lint: the parameters of native functions (a `--!native` module, or an `@native`
/// function) whose annotation `options` still compiles to a plain userdata guard after erasing
/// `options.packed_types`. The packed kinds the list names never appear here, nor do prefixed
/// names, generic parameters, unions of different types or `typeof`, which the compiler types as
/// `any`. What does is a name the compile knows nothing about: a packed kind missing from
/// `packed_types` (a standalone compile without the host's kinds, a kind registered after the
/// compile), or a misspelt type. `known_userdata` names the host's own userdata types, whose
/// guard is the right one. A parse error is `Error::Runtime`.
pub fn lint_native_annotations(
    source: &str,
    options: &CompileOptions,
    known_userdata: &[&str],
) -> Result<Vec<NativeAnnotationWarning>> {
    let mut userdata_types = Vec::new();
    let mut packed_types = Vec::new();
    let mut known_names = Vec::new();
    let known: Vec<CString> = known_userdata
        .iter()
        .map(|name| CString::new(*name).map_err(|_| Error::logic("A userdata type name cannot contain NUL")))
        .collect::<Result<_>>()?;
    let raw = ffi::lua_CompileOptions {
        optimizationLevel: 0,
        debugLevel: 0,
        typeInfoLevel: 0,
        coverageLevel: 0,
        vectorLib: ptr::null(),
        vectorCtor: ptr::null(),
        vectorType: c_ptr(options.vector_type.as_ref()),
        vectorPrecision: 0,
        mutableGlobals: ptr::null(),
        userdataTypes: c_array(&options.userdata_types, &mut userdata_types),
        librariesWithKnownMembers: ptr::null(),
        libraryMemberTypeCb: None,
        libraryMemberConstantCb: None,
        disabledBuiltins: ptr::null(),
    };
    let erased = c_array(&options.packed_types, &mut packed_types);
    let known = c_array(&known, &mut known_names);
    let mut size = 0usize;
    // SAFETY: every pointer in `raw`, `erased` and `known` outlives the call (locals of this
    // function or borrowed from `options`); the shim catches every C++ exception and reports a
    // parse error in-band.
    let out =
        unsafe { ffi::l3i_luau_lint_native(source.as_ptr().cast(), source.len(), &raw, erased, known, &mut size) };
    if out.is_null() {
        return Err(Error::runtime("the native annotation lint ran out of memory"));
    }
    // SAFETY: the shim returned `size` valid bytes, ours until `free`.
    let text = unsafe { std::slice::from_raw_parts(out.cast::<u8>(), size) }.to_vec();
    unsafe { ffi::free(out.cast()) };
    if let Some(message) = text.strip_prefix(b"\0") {
        return Err(Error::runtime(String::from_utf8_lossy(message).into_owned()));
    }
    let text = String::from_utf8_lossy(&text);
    Ok(text
        .lines()
        .filter_map(|line| {
            let mut fields = line.splitn(4, '\t');
            Some(NativeAnnotationWarning {
                line: fields.next()?.parse().ok()?,
                column: fields.next()?.parse().ok()?,
                parameter: fields.next()?.to_owned(),
                type_name: fields.next()?.to_owned(),
            })
        })
        .collect())
}

/// The environment a chunk is compiled for: what its lowering may take as stable
/// (`csrc/surface_frontend.h`, `Bindings`; `src/seal.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Environment {
    /// Host initialization's, not sealed: no global is stable.
    Initialization,
    /// A sealed one holding these of Luau's libraries as tables.
    Sealed(crate::seal::Libraries),
}

impl Environment {
    /// What bytecode compiled for no runtime assumes: sealed, with Luau's standard libraries.
    pub(crate) const STANDARD: Environment = Environment::Sealed(crate::seal::Libraries::STANDARD);

    /// The `sealed` and `libraries` arguments the compiler shims take for it.
    pub(crate) fn bindings(self) -> (c_int, std::ffi::c_uint) {
        match self {
            Environment::Initialization => (0, 0),
            Environment::Sealed(libraries) => (1, libraries.bits()),
        }
    }

    /// The environment [`Environment::bindings`] gave these arguments for; `None` where they
    /// name none.
    pub(crate) fn from_bindings(sealed: c_int, libraries: std::ffi::c_uint) -> Option<Environment> {
        match sealed {
            0 if libraries == 0 => Some(Environment::Initialization),
            1 => crate::seal::Libraries::from_bits(libraries).map(Environment::Sealed),
            _ => None,
        }
    }
}

/// Compiles Luau source to bytecode. A compile error is returned as `Error::Runtime` carrying
/// Luau's message (without a chunk name) rather than as error bytecode.
/// L3i surface forms are lowered before parsing; compiler errors and emitted debug line
/// metadata refer to original source. Cached bytecode keeps the metadata it was built with.
///
/// The bytecode assumes the sealed environment every runtime load provides (`src/seal.rs`), holding
/// Luau's standard libraries: a call to a global or a library member may read its callee after its
/// arguments. A runtime's own loads compile for the libraries its environment actually holds.
pub fn compile(source: &str, options: &CompileOptions) -> Result<Vec<u8>> {
    let bytes = compile_raw(source, options, Environment::STANDARD)?;
    if bytes.first() == Some(&0) {
        return Err(Error::runtime(String::from_utf8_lossy(&bytes[1..]).into_owned()));
    }
    Ok(bytes)
}

/// Returns Luau's textual disassembly for `source`, compiled with the same explicit options as
/// [`compile`]. The output includes every function's bytecode instructions, source lines, locals,
/// and constants.
/// Surface forms use original-source lines, including intentional anchors for synthetic code.
///
/// # Errors
///
/// Returns the Luau parse or compile error, or an error if the disassembly is not UTF-8.
pub fn disassemble(source: &str, options: &CompileOptions) -> Result<String> {
    let output = compile_native(source, options, true, Environment::STANDARD)?;
    if output.first() == Some(&0) {
        return Err(Error::runtime(String::from_utf8_lossy(&output[1..]).into_owned()));
    }
    String::from_utf8(output).map_err(|_| Error::runtime("Luau disassembler returned invalid UTF-8"))
}

/// Which consumer's lowering policy a [`lowering_snapshot`] reproduces.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoweringMode {
    /// Strict compilation: no recovery, length fusion, runtime representation dispatch.
    Compile,
    /// Analysis with stock types: recovery, length fusion, no buffer specialization.
    Analysis,
    /// Analysis after every slice generator source was typed as a buffer.
    AnalysisBuffers,
    /// `@dream/luau` syntax tooling: recovery, unary length kept in the tree.
    Tooling,
}

/// The lowerer's complete output for `source` under `mode`: generated text, provenance
/// segments, tooling sites, and structural errors, as one text. A test fixture, not an API:
/// the golden tests pin it so lowering refactors prove they changed nothing observable.
#[doc(hidden)]
pub fn lowering_snapshot(source: &str, mode: LoweringMode) -> Result<String> {
    let (recovery, fuse, dynamic, buffers) = match mode {
        LoweringMode::Compile => (0, 1, 1, 0),
        LoweringMode::Analysis => (1, 1, 0, 0),
        LoweringMode::AnalysisBuffers => (1, 1, 0, 1),
        LoweringMode::Tooling => (1, 0, 0, 0),
    };
    let mut size = 0usize;
    // SAFETY: the source outlives the call; the shim catches every exception and reports
    // failure as null with size zero, and a non-null result is `size` malloc'd bytes we free.
    let dump = unsafe {
        ffi::l3i_surface_dump(source.as_ptr().cast(), source.len(), recovery, fuse, dynamic, buffers, &mut size)
    };
    if dump.is_null() {
        return Err(Error::runtime("surface lowering snapshot failed"));
    }
    // SAFETY: `dump` is `size` valid bytes owned by us until `free`.
    let bytes = unsafe { std::slice::from_raw_parts(dump.cast::<u8>(), size) }.to_vec();
    unsafe { ffi::free(dump.cast()) };
    String::from_utf8(bytes).map_err(|_| Error::runtime("surface lowering snapshot is not UTF-8"))
}

/// Compiles to bytecode, returning Luau's error bytecode (leading NUL byte) as-is so that
/// `luau_load` reports the failure with the chunk name, as OpenMW's `loadBytecode` does.
pub(crate) fn compile_raw(source: &str, options: &CompileOptions, environment: Environment) -> Result<Vec<u8>> {
    compile_native(source, options, false, environment)
}

/// Runs either the bytecode compiler or its textual disassembler with identical option setup.
fn compile_native(
    source: &str,
    options: &CompileOptions,
    disassemble: bool,
    environment: Environment,
) -> Result<Vec<u8>> {
    compile_with_exports(source, options, disassemble, environment, None).map(|(bytes, _)| bytes)
}

/// [`compile_native`], copying from the export `summaries` ([`crate::exports`]) where given;
/// also returns the specifiers it copied from, hex-encoded, one per line.
pub(crate) fn compile_with_exports(
    source: &str,
    options: &CompileOptions,
    disassemble: bool,
    environment: Environment,
    summaries: Option<&str>,
) -> Result<(Vec<u8>, String)> {
    // Several flags change emitted bytecode; standalone compilation must see the same policy
    // a Runtime would.
    crate::flags::initialize()?;
    let mut mutable_globals = Vec::new();
    let mut userdata_types = Vec::new();
    let mut disabled_builtins = Vec::new();
    let mut known_libraries = Vec::new();
    let with_members = options.library_members.is_some() && !options.known_libraries.is_empty();
    let mut raw = ffi::lua_CompileOptions {
        optimizationLevel: c_int::from(options.optimization_level),
        debugLevel: c_int::from(options.debug_level),
        typeInfoLevel: c_int::from(options.type_info_level),
        coverageLevel: c_int::from(options.coverage_level),
        vectorLib: c_ptr(options.vector_lib.as_ref()),
        vectorCtor: c_ptr(options.vector_ctor.as_ref()),
        vectorType: c_ptr(options.vector_type.as_ref()),
        vectorPrecision: 0,
        mutableGlobals: c_array(&options.mutable_globals, &mut mutable_globals),
        userdataTypes: c_array(&options.userdata_types, &mut userdata_types),
        librariesWithKnownMembers: if with_members {
            c_array(&options.known_libraries, &mut known_libraries)
        } else {
            ptr::null()
        },
        libraryMemberTypeCb: with_members.then_some(member_type_callback as ffi::lua_LibraryMemberTypeCallback),
        libraryMemberConstantCb: with_members
            .then_some(member_constant_callback as ffi::lua_LibraryMemberConstantCallback),
        disabledBuiltins: c_array(&options.disabled_builtins, &mut disabled_builtins),
    };

    let mut size = 0usize;
    // A member callback may compile too: each compile installs its own members over the ones
    // it found and puts those back after, and frees only the constant strings it added, since
    // an outer compile still points into its own.
    let outer = with_members.then(|| ACTIVE_MEMBERS.with(|active| active.replace(options.library_members.clone())));
    let strings = CONSTANT_STRINGS.with(|strings| strings.borrow().len());
    let mut packed_types = Vec::new();
    let erased = c_array(&options.packed_types, &mut packed_types);
    let (sealed, libraries) = environment.bindings();
    let (mut used, mut used_size) = (ptr::null_mut(), 0usize);
    // SAFETY: every pointer in `raw` and `erased` outlives this call (the CStrings and the
    // pointer arrays are locals of this function or borrowed from `options`), and `summaries`
    // is borrowed for it. The C++ shim owns lowering, mapping, erasure and parsing and catches
    // all compiler exceptions, reporting failure in-band.
    let bytecode = unsafe {
        match summaries {
            Some(summaries) => ffi::l3i_luau_compile_exports(
                source.as_ptr().cast(),
                source.len(),
                &mut raw,
                erased,
                summaries.as_ptr().cast(),
                summaries.len(),
                c_int::from(disassemble),
                sealed,
                libraries,
                &mut used,
                &mut used_size,
                &mut size,
            ),
            None => ffi::l3i_luau_compile_for(
                source.as_ptr().cast(),
                source.len(),
                &mut raw,
                erased,
                &mut size,
                c_int::from(disassemble),
                sealed,
                libraries,
            ),
        }
    };
    if let Some(outer) = outer {
        ACTIVE_MEMBERS.with(|active| *active.borrow_mut() = outer);
        CONSTANT_STRINGS.with(|kept| kept.borrow_mut().truncate(strings));
    }
    // SAFETY: a non-null list is `used_size` malloc'd bytes, ours to free.
    let specifiers = if used.is_null() {
        String::new()
    } else {
        let text =
            String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(used.cast::<u8>(), used_size) }).into_owned();
        unsafe { ffi::free(used.cast()) };
        text
    };
    if bytecode.is_null() {
        return Err(Error::runtime("Luau compiler returned no bytecode"));
    }
    // SAFETY: the selected compiler function returned `size` valid bytes, owned by us until `free`.
    let bytes = unsafe { std::slice::from_raw_parts(bytecode.cast::<u8>(), size) }.to_vec();
    unsafe { ffi::free(bytecode.cast()) };
    Ok((bytes, specifiers))
}

/// Loading chunks on the thread of any scope: a bound function's `Call`, a frame of a host
/// thread, the root stack. Implemented for every [`Scope`].
///
/// A chunk loads on the scope's own thread, so Luau resolves its builtin imports (`math.sqrt`,
/// `string.format`, ...) against that thread's globals when they are marked safe
/// (`Runtime::sandbox_globals`, `Thread::sandbox`), and the chunk takes the fast import path
/// from its first run; a template loaded on the sandbox's loader thread resolves against the
/// base environment instead. With the `jit` feature and a runtime built with native code, the
/// loaded chunk is compiled according to the runtime's mode: always under `Eager`, when it is
/// marked `--!native` under `Annotated`, never under `Off`. Without a generator the chunk simply
/// loads. The chunk runs in the thread's globals until the host sets another environment.
pub trait LoadScope: Scope + Sized {
    /// Loads `bytecode` (from [`compile`], or a cache of it) under `chunk_name` and pins the
    /// chunk as a `Function`. A chunk name starting with `@` or `=` is stripped of that prefix
    /// in debug records, as Luau does. A load failure is `Error::Runtime` with Luau's message;
    /// a chunk name containing NUL is a logic error.
    ///
    /// Bytecode from a cache may come from an older build. Luau 0.746 through 0.748 all write
    /// version 14, so before loading, the chunk's constants are walked: one holding a 64-bit
    /// integer constant (which 0.747 removed and would misread), a constant kind this build does
    /// not know, or a function cut short is refused with `Error::Runtime` naming the chunk.
    ///
    /// The same version number does not mean the same bytecode: 0.748 writes call instructions
    /// 0.747 did not. Only a chunk from this build is supported, so a cache that outlives the
    /// build should be keyed on the l3i version, [`crate::LUAU_VERSION`] and the compile options.
    fn load_bytecode(&self, chunk_name: &str, bytecode: &[u8]) -> Result<Function> {
        crate::bytecode_scan::check(bytecode).map_err(|refusal| refusal.into_error(chunk_name))?;
        load_checked(self, chunk_name, bytecode)
    }

    /// Compiles `source` with `options` and loads it as [`LoadScope::load_bytecode`] does. A
    /// compile error is `Error::Runtime` carrying Luau's message with the chunk name, as a
    /// failed `luau_load` reports it.
    fn load_source(&self, chunk_name: &str, source: &str, options: &CompileOptions) -> Result<Function> {
        // Sealed first, so the compile knows which of Luau's libraries the chunk will find.
        let libraries = self.with_frame(crate::seal::seal_globals)?;
        let bytecode = compile_raw(source, options, Environment::Sealed(libraries))?;
        // This build just wrote it: there is nothing older to refuse. The globals were sealed
        // above, and nothing unseals them.
        load_into_sealed(self, chunk_name, &bytecode)
    }
}

/// [`LoadScope::load_bytecode`] past the walk over its constants.
fn load_checked(scope: &impl Scope, chunk_name: &str, bytecode: &[u8]) -> Result<Function> {
    scope.with_frame(crate::seal::seal_globals)?;
    load_into_sealed(scope, chunk_name, bytecode)
}

/// Loads `bytecode` into the scope's globals, which a seal has already sealed.
fn load_into_sealed(scope: &impl Scope, chunk_name: &str, bytecode: &[u8]) -> Result<Function> {
    let name = CString::new(chunk_name).map_err(|_| Error::logic("Chunk name cannot contain NUL"))?;
    scope.with_frame(|frame| {
        let state = frame.state();
        // SAFETY: the frame's thread is live; the bytecode and name outlive the call.
        // luau_load reports failure by status and leaves the message on top of the frame.
        let status = unsafe { ffi::luau_load(state, name.as_ptr(), bytecode.as_ptr().cast(), bytecode.len(), 0) };
        if status != ffi::LUA_OK {
            // SAFETY: the message is on the frame's thread.
            return Err(unsafe { crate::raw::protect::pop_error(state, status) });
        }
        #[cfg(feature = "jit")]
        if let Some(generator) = crate::native_code::NativeCodeGen::for_scope(frame) {
            generator.compile(frame, -1, bytecode)?;
        }
        Function::from_value(Value::store(frame.top_value())?)
    })
}

impl<S: Scope> LoadScope for S {}
