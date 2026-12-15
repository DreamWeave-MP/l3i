//! Sandboxes: a frozen base environment, per-script instance environments, and compile-once
//! script templates (`Lua::State` in `components/lua/luastate.cpp`).
//!
//! The model, as OpenMW has it:
//! - A **base environment** copies every string-keyed global except `_G` and the environment
//!   escape hatches (`getfenv`, `setfenv`, `newproxy`), exposing tables as read-only views and
//!   replacing `getmetatable` with a tables-only version. `print` and `require` are left out
//!   because every instance gets its own. The base env is frozen and marked safe so Luau's
//!   import fast paths apply. The real `_G` is never frozen; `luaL_sandbox` is not used.
//! - An **instance** is a writable table whose frozen metatable indexes the base env, with
//!   `_G`, a named `print`, a `loaded` table of packages (function packages are factories
//!   called once with the instance's hidden data) and a `require` reading from it.
//! - A **template** is a chunk compiled once and loaded on a loader thread whose globals are the
//!   base env, then instantiated per script with `lua_clonefunction` + `lua_setfenv`. Since the
//!   base env is marked safe, Luau resolves the chunk's builtin imports against it at load time
//!   (`lvmload.cpp`, `resolveImportSafe`), and every instance, whose environment is marked safe
//!   too, takes the fast import path from its first run. OpenMW loads templates on a thread with
//!   empty, unsafe globals, which leaves every import to be looked up at run time.
//!
//! Hosts supply the log sink, the loader function behind `require`, and the packages; nothing
//! here knows about scripts, files, or OpenMW.

#[cfg(feature = "script-sandbox")]
pub mod script;

use std::collections::BTreeMap;
use std::ffi::{CString, c_int};

use crate::error::{Error, Result};
use crate::raw::protect::pop_error;
use crate::raw::{ffi, trampoline};
use crate::readonly;
use crate::runtime::{CallContext, CallKind, INITIALIZATION_CONTEXT, Runtime};
use crate::source::{CompileOptions, Environment, compile_raw};
use crate::stack::{Frame, Scope};
use crate::value::{Function, Table, Value};

/// Globals that never reach a sandbox: environment escape hatches, and the three names every
/// instance defines for itself.
const EXCLUDED_GLOBALS: [&str; 7] = ["_G", "getfenv", "setfenv", "newproxy", "getmetatable", "print", "require"];

/// The prelude: the generators every instance is built from. Runs once in the real globals with
/// the log sink, the raw metamethod reader, and the native `pairs`/`ipairs` as arguments;
/// leaks no globals.
const PRELUDE: &str = r"
local writeToLog, rawMetamethod, nativePairs, nativeIpairs = ...
local function printToLog(...)
    local t = {}
    for i = 1, select('#', ...) do t[i] = tostring(select(i, ...)) end
    return writeToLog(table.concat(t, '\t'))
end
local function printGen(name) return function(...) return printToLog(name, ...) end end
local function requireGen(env, loaded, loadFn)
    return function(name)
        local p = loaded[name]
        if p == nil then
            local loader = loadFn(name, env)
            p = loader(name)
            loaded[name] = p
        end
        return p
    end
end
local function getSafeMetatable(v)
    if type(v) ~= 'table' then error('getmetatable is allowed only for tables', 2) end
    return getmetatable(v)
end
local function compatIterator(native, legacyName)
    return function(v)
        local kind = type(v)
        if kind == 'userdata' then
            local iter = rawMetamethod(v, legacyName)
            if iter ~= nil then return iter(v) end
            error('attempt to iterate a userdata value of type ' .. typeof(v) .. ' without iterator support', 2)
        end
        if kind == 'table' then
            local iter = rawMetamethod(v, legacyName)
            if iter ~= nil then return iter(v) end
        end
        return native(v)
    end
end
return printGen, requireGen, getSafeMetatable, compatIterator(nativePairs, '__pairs'), compatIterator(nativeIpairs, '__ipairs')
";

/// Host choices for a sandbox.
#[derive(Clone, Debug)]
pub struct SandboxOptions {
    /// Compile options for templates.
    pub compile_options: CompileOptions,
    /// Replace the global `pairs`/`ipairs` with versions honouring `__pairs`/`__ipairs` (stock
    /// Luau ignores both). Default on: read-only views and iterable userdata depend on it.
    pub compat_iterators: bool,
    /// Wrap `string.format` so `%s` applies `tostring` to any value, as LuaJIT does. Default off.
    pub compat_string_format: bool,
    /// Seed `math.random` once from the clock and make `math.randomseed` a no-op. Default off.
    pub neuter_randomseed: bool,
}

impl Default for SandboxOptions {
    fn default() -> Self {
        SandboxOptions {
            compile_options: CompileOptions::default(),
            compat_iterators: true,
            compat_string_format: false,
            neuter_randomseed: false,
        }
    }
}

/// A prepared sandbox for one VM: the base environment and the generators.
pub struct Sandbox {
    base_env: Table,
    common_packages: BTreeMap<String, Value>,
    print_gen: Function,
    require_gen: Function,
    loader_thread: Value,
    compile_options: CompileOptions,
}

/// A compiled script, loaded once, instantiated many times.
#[derive(Debug)]
pub struct Template {
    closure: Function,
    chunk_name: String,
    /// The chunk, for an environment whose imports would resolve differently ([`Template::imports`]).
    bytecode: Box<[u8]>,
    /// What `luau_load` resolved the chunk's imports to, every prototype's, nil ones included
    /// (`l3i_push_resolved_imports`): an array of `{value, name1[, name2[, name3]]}`. A clone keeps
    /// these, so it is made only where each path resolves the same in its environment.
    imports: Table,
    /// The export summaries the chunk was compiled with.
    export_uses: Vec<crate::exports::SummaryUse>,
    /// The libraries the base environment held when it compiled: every environment it runs in
    /// must hold them too (`src/seal.rs`).
    libraries: crate::seal::Libraries,
    #[cfg(feature = "jit")]
    native: Option<crate::native_code::NativeCodeResult>,
}

impl Template {
    /// The export summaries the chunk was compiled with
    /// ([`Sandbox::load_template_with_exports_in`]); empty for a template compiled without.
    pub fn export_uses(&self) -> &[crate::exports::SummaryUse] {
        &self.export_uses
    }

    pub fn chunk_name(&self) -> &str {
        &self.chunk_name
    }

    /// Whether a clone of the template reads in the environment at `dest` what the chunk loaded
    /// there now would: every import the template resolved must resolve in `dest` to the same
    /// value. A path is followed raw, through tables and table-valued `__index` chains; where a
    /// step would run code (a function `__index`, a userdata) the answer is no, and the chunk is
    /// loaded anew for Luau to resolve it. Numbers and vectors compare by representation (`0`
    /// and `-0` differ), anything else by identity. Values the template resolved through
    /// mutable tables are compared as they are now, so a host change to one between the load and
    /// this instantiation is seen.
    ///
    /// # Safety
    /// `state` is live, `imports` and `dest` are absolute indexes of the import list and a sealed
    /// environment, and the call is protected or inside a Lua call (it may raise on out of memory).
    unsafe fn imports_agree(state: *mut ffi::lua_State, imports: c_int, dest: c_int) -> bool {
        unsafe {
            ffi::l3i_checkstack(state, 16, c"comparing a template's imports".as_ptr());
            let top = ffi::lua_gettop(state);
            let count = ffi::lua_objlen(state, imports);
            for at in 1..=count {
                ffi::lua_rawgeti(state, imports, at);
                let entry = ffi::lua_gettop(state);
                let parts = ffi::lua_objlen(state, entry) - 1;
                ffi::lua_pushvalue(state, dest);
                let mut known = true;
                for part in 0..parts {
                    ffi::lua_rawgeti(state, entry, part + 2);
                    known = push_resolved(state, ffi::lua_gettop(state) - 1, ffi::lua_gettop(state));
                    if !known {
                        break;
                    }
                    // Stack: entry, current, key, next.
                    ffi::lua_replace(state, -3);
                    ffi::lua_pop(state, 1);
                }
                let agrees = known && {
                    ffi::lua_rawgeti(state, entry, 1);
                    same_value(state, -1, -2)
                };
                ffi::lua_settop(state, top);
                if !agrees {
                    return false;
                }
            }
            true
        }
    }

    /// How native compilation of this template went, when the runtime has a generator.
    #[cfg(feature = "jit")]
    pub fn native_code(&self) -> Option<crate::native_code::NativeCodeResult> {
        self.native
    }
}

/// Pushes what the key at `key` reads through the value at `value` (absolute indexes) and returns
/// true, where that reads without running code: through a table and its table-valued `__index`
/// chain, or through nil, which reads nil as `luau_load` resolves an import. Returns false,
/// pushing nothing, where the read would run code or the chain is too deep.
unsafe fn push_resolved(state: *mut ffi::lua_State, value: c_int, key: c_int) -> bool {
    unsafe {
        if ffi::lua_isnil(state, value) {
            ffi::lua_pushnil(state);
            return true;
        }
        if !ffi::lua_istable(state, value) {
            return false;
        }
        let top = ffi::lua_gettop(state);
        ffi::lua_pushvalue(state, value);
        for _ in 0..16 {
            ffi::lua_pushvalue(state, key);
            if ffi::lua_rawget(state, -2) != ffi::LUA_TNIL || ffi::lua_getmetatable(state, -2) == 0 {
                ffi::lua_remove(state, -2);
                return true;
            }
            // Stack: table, nil, metatable.
            match ffi::lua_rawgetfield(state, -1, c"__index".as_ptr()) {
                ffi::LUA_TNIL => {
                    ffi::lua_settop(state, top);
                    ffi::lua_pushnil(state);
                    return true;
                }
                ffi::LUA_TTABLE => {
                    ffi::lua_replace(state, -4);
                    ffi::lua_pop(state, 2);
                }
                _ => break,
            }
        }
        ffi::lua_settop(state, top);
        false
    }
}

/// Whether the values at `a` and `b` are the same to a chunk: numbers and vectors by their bits,
/// so that `0` and `-0` differ and a NaN matches itself, anything else by identity.
pub(crate) unsafe fn same_value(state: *mut ffi::lua_State, a: c_int, b: c_int) -> bool {
    unsafe {
        let kind = ffi::lua_type(state, a);
        if kind != ffi::lua_type(state, b) {
            return false;
        }
        match kind {
            ffi::LUA_TNUMBER => ffi::lua_tonumber(state, a).to_bits() == ffi::lua_tonumber(state, b).to_bits(),
            ffi::LUA_TVECTOR => {
                let (x, y) = (ffi::lua_tovector(state, a), ffi::lua_tovector(state, b));
                (0..ffi::LUA_VECTOR_SIZE).all(|i| (*x.add(i)).to_bits() == (*y.add(i)).to_bits())
            }
            _ => ffi::lua_rawequal(state, a, b) != 0,
        }
    }
}

/// How to build one instance environment.
pub struct InstanceSpec<'a> {
    /// The instance's name; `print` prefixes its output with `name:`.
    pub name: &'a str,
    /// Per-instance packages, added after the common ones (and overriding them by name).
    /// Functions are factories called once with the hidden data.
    pub packages: &'a [(&'a str, &'a Value)],
    /// Passed to package factories; nil when absent.
    pub hidden_data: Option<&'a Value>,
    /// Behind `require`: called as `loader(name, env)` for a name missing from `loaded`, and
    /// must return a function that, called with `name`, produces the package.
    pub loader: &'a Function,
}

/// One script's environment.
pub struct Instance {
    pub env: Table,
    pub loaded: Table,
}

impl Runtime {
    /// Prepares a sandbox on this VM, installing the prelude and the chosen compatibility
    /// shims into the real globals. Call once, after every module the base env should expose is
    /// registered and before the first chunk loaded seals the globals. `log` receives
    /// each `print` line, already tab-joined and prefixed.
    pub fn sandbox(&self, log: impl Fn(&str) + 'static, options: SandboxOptions) -> Result<Sandbox> {
        self.sandbox_excluding(log, options, &[])
    }

    fn sandbox_excluding(
        &self,
        log: impl Fn(&str) + 'static,
        options: SandboxOptions,
        excluded: &[&str],
    ) -> Result<Sandbox> {
        let root = self
            .debug_roots()
            .first()
            .map(std::string::ToString::to_string)
            .ok_or_else(|| Error::logic("A sandbox needs at least one debug root for its internal functions"))?;
        if self.is_sealed() {
            return Err(Error::logic("A sandbox is prepared before the first chunk seals the globals"));
        }
        if options.neuter_randomseed {
            self.initialize("math.randomseed(os.time()); math.randomseed = function() end")?;
        }
        if options.compat_string_format {
            self.install_compat_string_format()?;
        }
        let write_to_log =
            self.bind_function(&format!("{root}.internal.writeToLog"), move |message: &str| log(message))?;
        let generated = self.stack().with_frame(|frame| {
            // SAFETY: the name is a static C string, valid until the VM closes.
            let raw_metamethod =
                unsafe { frame.push_c_function(compat_metamethod, c"l3i.internal.getCompatMetamethod".as_ptr()) }?;
            let raw_metamethod = Function::from_value(Value::store(raw_metamethod)?)?;
            let pairs = Value::get_global(frame, "pairs")?;
            let ipairs = Value::get_global(frame, "ipairs")?;
            let chunk = self.load_into_globals(frame, "=l3i.prelude", PRELUDE, &options.compile_options, false)?;
            let prelude = Function::from_value(Value::store(chunk)?)?;
            prelude.invoke_multi(frame, (&write_to_log, &raw_metamethod, &pairs, &ipairs))
        })?;
        let mut generated = generated.into_iter();
        let mut next = || {
            generated
                .next()
                .ok_or_else(|| Error::logic("The sandbox prelude returned too few values"))
                .and_then(Function::from_value)
        };
        let print_gen = next()?;
        let require_gen = next()?;
        let get_safe_metatable = next()?;
        let pairs = next()?;
        let ipairs = next()?;
        if options.compat_iterators {
            self.set_global("pairs", &pairs)?;
            self.set_global("ipairs", &ipairs)?;
        }
        let mut common_packages = BTreeMap::new();
        let base_env = self.build_base_env(&get_safe_metatable, &mut common_packages, excluded)?;
        let loader_thread = self.new_loader_thread(&base_env)?;
        Ok(Sandbox {
            base_env,
            common_packages,
            print_gen,
            require_gen,
            loader_thread,
            compile_options: options.compile_options,
        })
    }

    fn install_compat_string_format(&self) -> Result<()> {
        let stack = self.stack();
        stack.with_frame(|frame| {
            let state = frame.state();
            // SAFETY: balanced pushes on the frame; the closure captures the original formatter
            // as its only upvalue and is stored back into the (unfrozen) string library.
            unsafe {
                if ffi::lua_getglobal(state, c"string".as_ptr()) != ffi::LUA_TTABLE {
                    return Err(Error::logic("Luau string library is not available"));
                }
                if ffi::lua_getfield(state, -1, c"format".as_ptr()) != ffi::LUA_TFUNCTION {
                    return Err(Error::logic("Luau string.format is not available"));
                }
                ffi::lua_pushcclosure(state, compat_string_format, c"string.format".as_ptr(), 1);
                ffi::lua_setfield(state, -2, c"format".as_ptr());
            }
            Ok(())
        })
    }

    fn build_base_env(
        &self,
        get_safe_metatable: &Function,
        common: &mut BTreeMap<String, Value>,
        excluded: &[&str],
    ) -> Result<Table> {
        let stack = self.stack();
        stack.with_frame(|frame| {
            let env = frame.push_table(0, 64)?;
            frame.with_frame(|inner| {
                let state = inner.state();
                // SAFETY: the globals pseudo-index always names a table; the copy lives on `inner`.
                unsafe { ffi::lua_pushvalue(state, ffi::LUA_GLOBALSINDEX) };
                let globals = inner.top_value().as_table()?;
                globals.for_each(inner, |step, key, value| {
                    let Ok(name) = key.read::<&str>() else { return Ok(()) };
                    if EXCLUDED_GLOBALS.contains(&name) || excluded.contains(&name) {
                        return Ok(());
                    }
                    let name = name.to_owned();
                    step.push_value(value)?;
                    if value.is_table() {
                        // SAFETY: the library table is on top of `step`. The view protects the table
                        // itself; what it reaches is frozen in place, since a view's reads hand out
                        // nested tables as they are.
                        unsafe { readonly::freeze_reachable(step.state(), -1, false)? };
                        readonly::build_read_only_view(self, step, false)?;
                        common.insert(name.clone(), Value::store(step.top_value())?);
                    } else if value.is_userdata() {
                        common.insert(name.clone(), Value::store(step.top_value())?);
                    }
                    env.raw_set(step, &name)
                })
            })?;
            env.raw_set_value(frame, "getmetatable", get_safe_metatable)?;
            let state = frame.state();
            // SAFETY: the env table is on the frame; freezing and marking safe are plain flag writes.
            unsafe {
                ffi::lua_setreadonly(state, env.index(), 1);
                ffi::lua_setsafeenv(state, env.index(), 1);
            }
            Table::from_value(Value::store(env.value())?)
        })
    }

    /// A thread whose globals are the frozen, safe base env (`pushTemplateLoaderThread`, with
    /// the base env in place of OpenMW's empty unsafe table): `luau_load` resolves a chunk's
    /// builtin imports against the loading thread's globals when they are marked safe, so a
    /// template loaded here carries them resolved into every instance. The closure it produces
    /// is never run as is; `instantiate` clones it into its environment.
    fn new_loader_thread(&self, base_env: &Table) -> Result<Value> {
        let stack = self.stack();
        stack.with_frame(|frame| {
            let state = frame.state();
            // SAFETY: lua_newthread pushes the thread on `state`; the base env is pushed above
            // it, moved onto the loader's own stack and made its globals, so the loader's stack
            // stays empty and the thread is left on top of the frame.
            unsafe {
                frame.raising(0, 1, |state| {
                    ffi::lua_newthread(state);
                    1
                })?;
                let loader = ffi::lua_tothread(state, -1);
                base_env.push_to(frame)?;
                ffi::lua_xmove(state, loader, 1);
                ffi::lua_replace(loader, ffi::LUA_GLOBALSINDEX);
            }
            Value::store(frame.top_value())
        })
    }
}

impl Sandbox {
    /// The frozen base environment every instance indexes.
    pub fn base_env(&self) -> &Table {
        &self.base_env
    }

    /// Packages every instance receives: the base env's tables and userdata plus those added
    /// with [`Sandbox::add_common_package`].
    pub fn common_packages(&self) -> &BTreeMap<String, Value> {
        &self.common_packages
    }

    /// Adds (or replaces) a package every instance receives. A table is frozen in place, with
    /// every table and metatable it reaches, since every instance shares it; a function is a
    /// factory called per instance with the hidden data.
    pub fn add_common_package(&mut self, runtime: &Runtime, name: impl Into<String>, package: Value) -> Result<()> {
        require_same_vm(runtime, &package, "Common package")?;
        if package.is_table() {
            // SAFETY: the pinned table is pushed onto a frame of the live main thread.
            package.with_value(&runtime.stack(), |frame, view| unsafe {
                readonly::freeze_reachable(frame.state(), view.index(), true)
            })?;
        }
        self.common_packages.insert(name.into(), package);
        Ok(())
    }

    /// Builds one instance environment (`runInNewSandbox` up to the script call). Runs inside
    /// an initialization call scope.
    pub fn new_instance(&self, runtime: &Runtime, spec: &InstanceSpec<'_>) -> Result<Instance> {
        let _scope = runtime.call_scope(runtime.initialization_context(), CallKind::Initialization);
        self.new_instance_in(&runtime.stack(), spec)
    }

    /// Build an instance on the active stack, retaining the caller's budget and context.
    /// Unlike [`Self::new_instance`], this can be called from a native binding.
    pub fn new_instance_in(&self, scope: &impl Scope, spec: &InstanceSpec<'_>) -> Result<Instance> {
        let check = |value: &Value, what: &str| {
            if value.is_valid_on(scope.state()) {
                Ok(())
            } else {
                Err(Error::logic(format!("{what} belongs to a different Lua state")))
            }
        };
        check(self.base_env.value(), "Sandbox")?;
        check(spec.loader.value(), "Package loader")?;
        if let Some(hidden) = spec.hidden_data {
            check(hidden, "Hidden data")?;
        }
        for (name, package) in spec.packages {
            check(package, &format!("Package {name}"))?;
        }
        scope.with_frame(|frame| {
            let env = self.new_environment(frame)?;
            env.raw_set_value(frame, "_G", &env.value())?;
            let print = self.print_gen.invoke::<Function, _>(frame, (format!("{}:", spec.name),))?;
            env.raw_set_value(frame, "print", &print)?;

            let loaded = frame.push_table(0, self.common_packages.len() + spec.packages.len())?;
            let add_package = |name: &str, package: &Value| -> Result<()> {
                if package.is_function() {
                    let factory = Function::from_value(package.clone())?;
                    let mut produced = factory.invoke_multi(frame, (spec.hidden_data,))?;
                    match produced.drain(..).next() {
                        Some(value) => loaded.raw_set_value(frame, name, &value),
                        None => Ok(()),
                    }
                } else {
                    loaded.raw_set_value(frame, name, package)
                }
            };
            for (name, package) in &self.common_packages {
                add_package(name, package)?;
            }
            for (name, package) in spec.packages {
                add_package(name, package)?;
            }
            let require =
                self.require_gen.invoke::<Function, _>(frame, (&env.value(), &loaded.value(), spec.loader))?;
            env.raw_set_value(frame, "require", &require)?;
            // SAFETY: the env table is on the frame; marking safe is a flag write.
            unsafe { ffi::lua_setsafeenv(frame.state(), env.index(), 1) };
            Ok(Instance {
                env: Table::from_value(Value::store(env.value())?)?,
                loaded: Table::from_value(Value::store(loaded.value())?)?,
            })
        })
    }

    /// A writable table indexing the base env through a frozen, protected metatable
    /// (`newEnvironment`). Left on top of `frame`.
    fn new_environment<'f>(&self, frame: &'f Frame<'_>) -> Result<crate::stack::TableView<'f>> {
        let env = frame.push_table(0, 4)?;
        frame.with_frame(|inner| {
            let metatable = inner.push_table(0, 2)?;
            metatable.raw_set_value(inner, "__index", &self.base_env)?;
            metatable.raw_set_value(inner, "__metatable", &false)?;
            let state = inner.state();
            // SAFETY: metatable on top of `inner`, env below it on `frame`; setmetatable pops.
            unsafe {
                ffi::lua_setreadonly(state, metatable.index(), 1);
                ffi::lua_setmetatable(state, env.index());
            }
            Ok(())
        })?;
        Ok(env)
    }

    /// Compiles `source` once and loads it on the loader thread (`loadScriptTemplate`). Binary
    /// chunks are rejected. With the `jit` feature and a runtime built with native code, the
    /// closure is compiled natively and the outcome is kept on the template. Takes the root
    /// stack; from inside a bound function (a `require` loader, say) use
    /// [`Sandbox::load_template_in`] with the call's scope.
    pub fn load_template(&self, runtime: &Runtime, chunk_name: &str, source: &str) -> Result<Template> {
        self.load_template_in(&runtime.stack(), chunk_name, source)
    }

    /// [`Sandbox::load_template`] on an existing scope of this runtime's VM.
    pub fn load_template_in(&self, scope: &impl Scope, chunk_name: &str, source: &str) -> Result<Template> {
        if source.as_bytes().starts_with(b"\x1bLua") {
            return Err(Error::runtime(format!("Binary Lua/Luau chunks are not supported: {chunk_name}")));
        }
        self.load_compiled_template(scope, chunk_name, source, None)
    }

    /// [`Sandbox::load_template_in`], compiling `source` with the export summaries `imports`
    /// ([`crate::exports::compile_with_exports`]). Every instance shares the compiled copies;
    /// each binds, at its own `require`, the module instance that `require` returns
    /// ([`Template::export_uses`] lists the summaries it was compiled with). Only summaries made
    /// for this sandbox's environment are copied from: [`Sandbox::export_summary_in`] makes
    /// them, and [`crate::exports::ExportSummary::new`] does for one holding Luau's standard
    /// libraries.
    ///
    /// # Errors
    /// As [`Sandbox::load_template_in`].
    pub fn load_template_with_exports_in(
        &self,
        scope: &impl Scope,
        chunk_name: &str,
        source: &str,
        imports: &[(&str, &crate::exports::ExportSummary)],
    ) -> Result<Template> {
        if source.as_bytes().starts_with(b"\x1bLua") {
            return Err(Error::runtime(format!("Binary Lua/Luau chunks are not supported: {chunk_name}")));
        }
        self.load_compiled_template(scope, chunk_name, source, Some(imports))
    }

    /// The export summary of the module `source` as this sandbox's templates compile it: for the
    /// libraries its environment holds, with its compile options.
    ///
    /// # Errors
    /// The source does not compile.
    pub fn export_summary_in(&self, scope: &impl Scope, source: &str) -> Result<crate::exports::ExportSummary> {
        let libraries = scope.with_frame(|frame| {
            self.base_env.push_to(frame)?;
            crate::seal::seal_top(frame)
        })?;
        crate::exports::ExportSummary::new_for(source, &self.compile_options, Environment::Sealed(libraries))
    }

    fn load_compiled_template(
        &self,
        scope: &impl Scope,
        chunk_name: &str,
        source: &str,
        imports: Option<&[(&str, &crate::exports::ExportSummary)]>,
    ) -> Result<Template> {
        let name = CString::new(chunk_name).map_err(|_| Error::logic("Chunk name cannot contain NUL"))?;
        // Everything the load needs from the runtime, the initialization context and the native
        // code generator, lives in the VM's shared block, so a thread of the VM is enough: a
        // `require` loader running inside a call has one and needs no handle to the `Runtime`.
        let state = scope.state();
        // SAFETY: the scope's thread is live for the call, and the runtime owning it outlives
        // every scope on it.
        let shared = unsafe { crate::runtime::shared_for(state) }
            .ok_or_else(|| Error::logic("Templates load only on a VM made by l3i::Runtime"))?;
        // SAFETY: `state` is a live thread of the VM.
        let main = unsafe { ffi::lua_mainthread(state) };
        let context = CallContext { id: INITIALIZATION_CONTEXT, category: shared.initialization_category() };
        let _scope = crate::runtime::call_scope::open_scope(shared, main, context, CallKind::Initialization);
        scope.with_frame(|frame| {
            // The loader thread's globals are the base environment.
            self.base_env.push_to(frame)?;
            let libraries = crate::seal::seal_top(frame)?;
            let environment = Environment::Sealed(libraries);
            let (bytecode, export_uses) = match imports {
                None => (compile_raw(source, &self.compile_options, environment)?, Vec::new()),
                Some(imports) => {
                    let chunk = crate::exports::compile_for(source, &self.compile_options, imports, environment)?;
                    (chunk.bytecode, chunk.uses)
                }
            };
            let thread = self.loader_thread.push_to(frame)?;
            let state = frame.state();
            // SAFETY: the loader thread is pinned and belongs to this VM; luau_load leaves one
            // value on it which xmove transfers to the frame, so the loader stays empty.
            unsafe {
                let loader = ffi::lua_tothread(state, thread.index());
                if loader.is_null() {
                    return Err(Error::logic("The template loader thread is missing"));
                }
                let status = ffi::luau_load(loader, name.as_ptr(), bytecode.as_ptr().cast(), bytecode.len(), 0);
                ffi::lua_xmove(loader, state, 1);
                if status != ffi::LUA_OK {
                    return Err(pop_error(state, status));
                }
            }
            #[cfg(feature = "jit")]
            let native = match shared.native_code() {
                Some(generator) => Some(generator.compile(frame, -1, &bytecode)?),
                None => None,
            };
            let closure = Function::from_value(Value::store(frame.top_value())?)?;
            closure.push_to(frame)?;
            // SAFETY: the closure is the operand; the shim reads its prototypes and pushes one
            // table, raising only on out of memory.
            unsafe {
                frame.raising(1, 1, |state| {
                    ffi::l3i_push_resolved_imports(state, -1);
                    ffi::lua_remove(state, -2);
                    1
                })?;
            }
            Ok(Template {
                closure,
                chunk_name: chunk_name.to_owned(),
                libraries,
                bytecode: bytecode.into(),
                export_uses,
                imports: Table::from_value(Value::store(frame.top_value())?)?,
                #[cfg(feature = "jit")]
                native,
            })
        })
    }

    /// A fresh closure sharing the template's prototype, running in `env` (or in the real
    /// globals when `None`) (`instantiateScriptTemplate`), sealing it first. Where an import the
    /// template resolved when it loaded would read differently there now, the chunk is
    /// loaded anew there instead ([`Template`] keeps it). Takes the root stack; from inside a
    /// bound function use [`Sandbox::instantiate_in`].
    pub fn instantiate(&self, runtime: &Runtime, template: &Template, env: Option<&Table>) -> Result<Function> {
        self.instantiate_in(&runtime.stack(), template, env)
    }

    /// [`Sandbox::instantiate`] on an existing scope of the template's VM.
    pub fn instantiate_in(&self, scope: &impl Scope, template: &Template, env: Option<&Table>) -> Result<Function> {
        let state = scope.state();
        if !template.closure.value().belongs_to(state) {
            return Err(Error::logic("Script template belongs to a different Lua state"));
        }
        if let Some(env) = env
            && !env.value().is_valid_on(state)
        {
            return Err(Error::logic("Script environment belongs to a different Lua state"));
        }
        scope.with_frame(|frame| {
            // One protected call seals the destination, compares the imports the template
            // resolved when it loaded, which a clone keeps, with what they resolve to there now,
            // and clones the template where they all agree and the destination holds the
            // libraries it was compiled for. Cloning allocates, so it belongs in the protected
            // call too. Where an import differs, the chunk is loaded anew instead.
            let mut libraries = crate::seal::Libraries::default();
            template.closure.push_to(frame)?;
            template.imports.push_to(frame)?;
            let operands = match env {
                Some(env) => {
                    env.push_to(frame)?;
                    3
                }
                None => 2,
            };
            // SAFETY: the operands are on top: the template, the import list, then the
            // destination unless it is the thread's globals. The body seals the destination,
            // reads the list, and leaves one value in place of the operands: the clone, or nil
            // where the imports disagree. It raises where the destination cannot be sealed and on
            // out of memory.
            unsafe {
                frame.raising(operands, 1, |state| {
                    let top = ffi::lua_gettop(state);
                    let first = top + 1 - operands;
                    if operands == 2 {
                        ffi::lua_pushvalue(state, ffi::LUA_GLOBALSINDEX);
                    } else if !ffi::lua_istable(state, -1) {
                        ffi::luaL_errorL(state, c"an environment must be a table".as_ptr());
                    }
                    let dest = ffi::lua_gettop(state);
                    libraries = crate::seal::seal(state, dest);
                    if libraries.holds(template.libraries) && Template::imports_agree(state, first + 1, dest) {
                        // The clone takes the thread's globals; a given environment replaces them.
                        ffi::lua_clonefunction(state, first);
                        if operands == 3 {
                            ffi::lua_pushvalue(state, dest);
                            ffi::lua_setfenv(state, -2);
                        }
                    } else {
                        ffi::lua_pushnil(state);
                    }
                    ffi::lua_replace(state, first);
                    ffi::lua_settop(state, first);
                    1
                })?;
            }
            // The template's lowering took members of these libraries as stable.
            if !libraries.holds(template.libraries) {
                return Err(Error::runtime(format!(
                    "{}: the environment lacks a Luau library the template was compiled for",
                    template.chunk_name
                )));
            }
            if frame.top_value().is_nil() {
                return Self::load_anew(frame, template, env);
            }
            Function::from_value(Value::store(frame.top_value())?)
        })
    }

    /// The template's chunk loaded again, on a thread whose globals are `env` (or the frame's
    /// thread's globals), so that Luau resolves its imports there; compiled natively when the
    /// template was.
    fn load_anew(frame: &Frame<'_>, template: &Template, env: Option<&Table>) -> Result<Function> {
        let name =
            CString::new(template.chunk_name.as_str()).map_err(|_| Error::logic("Chunk name cannot contain NUL"))?;
        // Loading is initialization, as for the template itself: no deadline, and what it
        // allocates is the initialization category's.
        let state = frame.state();
        // SAFETY: the frame's thread is live, and the runtime owning it outlives the frame.
        let shared = unsafe { crate::runtime::shared_for(state) }
            .ok_or_else(|| Error::logic("Templates load only on a VM made by l3i::Runtime"))?;
        // SAFETY: `state` is a live thread of the VM.
        let main = unsafe { ffi::lua_mainthread(state) };
        let category = shared.initialization_category();
        let context = CallContext { id: INITIALIZATION_CONTEXT, category };
        let _scope = crate::runtime::call_scope::open_scope(shared, main, context, CallKind::Initialization);
        let operands = match env {
            Some(env) => {
                env.push_to(frame)?;
                1
            }
            None => 0,
        };
        // SAFETY: the body consumes the environment, if given, and leaves a new thread whose
        // globals are it; lua_newthread raises only on out of memory.
        unsafe {
            frame.raising(operands, 1, |state| {
                ffi::lua_newthread(state);
                ffi::lua_setmemcat(ffi::lua_tothread(state, -1), c_int::from(category.0));
                if operands == 1 {
                    let loader = ffi::lua_tothread(state, -1);
                    ffi::lua_pushvalue(state, -2);
                    ffi::lua_xmove(state, loader, 1);
                    ffi::lua_replace(loader, ffi::LUA_GLOBALSINDEX);
                    ffi::lua_remove(state, -2);
                }
                1
            })?;
        }
        let state = frame.state();
        // SAFETY: the thread is on top and idle; luau_load leaves one value on it, which xmove
        // moves above the thread, which is then removed.
        unsafe {
            let loader = ffi::lua_tothread(state, -1);
            let status =
                ffi::luau_load(loader, name.as_ptr(), template.bytecode.as_ptr().cast(), template.bytecode.len(), 0);
            ffi::lua_xmove(loader, state, 1);
            ffi::lua_remove(state, -2);
            if status != ffi::LUA_OK {
                return Err(pop_error(state, status));
            }
        }
        #[cfg(feature = "jit")]
        if let Some(generator) = shared.native_code()
            && template.native.is_some()
        {
            generator.compile(frame, -1, &template.bytecode)?;
        }
        Function::from_value(Value::store(frame.top_value())?)
    }

    /// Instantiates `template` in `instance` and runs it inside a script call scope for
    /// `context`, returning everything the chunk returned.
    pub fn run(
        &self,
        runtime: &Runtime,
        template: &Template,
        instance: &Instance,
        context: CallContext,
    ) -> Result<Vec<Value>> {
        let script = self.instantiate(runtime, template, Some(&instance.env))?;
        let _scope = runtime.call_scope(context, CallKind::ScriptCall);
        script.invoke_multi(&runtime.stack(), ())
    }
}

fn require_same_vm(runtime: &Runtime, value: &Value, what: &str) -> Result<()> {
    if !value.is_valid() || !value.belongs_to(runtime.stack().state_ptr()) {
        return Err(Error::logic(format!("{what} belongs to a different Lua state")));
    }
    Ok(())
}

/// `getCompatMetamethod(value, name)`: the raw metatable field `name` of `value`, ignoring
/// `__metatable` protection, or nil. Lets the prelude honour `__pairs`/`__ipairs` on protected
/// tables and userdata.
unsafe extern "C-unwind" fn compat_metamethod(state: *mut ffi::lua_State) -> c_int {
    unsafe {
        trampoline::enter(state, || {
            if ffi::lua_type(state, 2) != ffi::LUA_TSTRING {
                return Err(Error::runtime("getCompatMetamethod expects a metamethod name"));
            }
            if ffi::lua_getmetatable(state, 1) == 0 {
                ffi::lua_pushnil(state);
                return Ok(1);
            }
            ffi::lua_pushvalue(state, 2);
            ffi::lua_rawget(state, -2);
            Ok(1)
        })
    }
}

fn is_string_format_flag(byte: u8) -> bool {
    matches!(byte, b'-' | b'+' | b' ' | b'#' | b'0')
}

/// `string.format` with LuaJIT's `%s` semantics: any non-string argument matched by `%s` is
/// passed through `tostring` first, then the original formatter (upvalue 1) runs.
unsafe extern "C-unwind" fn compat_string_format(state: *mut ffi::lua_State) -> c_int {
    unsafe {
        trampoline::enter(state, || {
            let top = ffi::lua_gettop(state);
            let mut length = 0usize;
            let data = ffi::lua_tolstring(state, 1, &mut length);
            if data.is_null() {
                return Err(crate::diagnostics::type_error_at(crate::stack::ValueView::resolve(state, 1), 1, "string"));
            }
            let format = std::slice::from_raw_parts(data.cast::<u8>(), length).to_vec();
            let mut argument: c_int = 1;
            let mut position = 0usize;
            while position < format.len() {
                let byte = format[position];
                position += 1;
                if byte != b'%' {
                    continue;
                }
                if position >= format.len() {
                    break;
                }
                if format[position] == b'%' {
                    position += 1;
                    continue;
                }
                argument += 1;
                if format[position] == b'*' {
                    position += 1;
                    continue;
                }
                while position < format.len() && is_string_format_flag(format[position]) {
                    position += 1;
                }
                let mut digits = 0;
                while digits < 2 && position < format.len() && format[position].is_ascii_digit() {
                    position += 1;
                    digits += 1;
                }
                if position < format.len() && format[position] == b'.' {
                    position += 1;
                    let mut digits = 0;
                    while digits < 2 && position < format.len() && format[position].is_ascii_digit() {
                        position += 1;
                        digits += 1;
                    }
                }
                if position >= format.len() {
                    break;
                }
                let indicator = format[position];
                position += 1;
                if indicator == b's' && argument <= top && ffi::lua_isstring(state, argument) == 0 {
                    ffi::luaL_tolstring(state, argument, std::ptr::null_mut());
                    ffi::lua_replace(state, argument);
                }
            }
            ffi::lua_pushvalue(state, ffi::lua_upvalueindex(1));
            ffi::lua_insert(state, 1);
            {
                let _lua_call = crate::runtime::shared::LuaCall::enter(state);
                ffi::lua_call(state, top, ffi::LUA_MULTRET);
            }
            Ok(ffi::lua_gettop(state))
        })
    }
}
