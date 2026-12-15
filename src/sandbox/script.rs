//! Compile-once script templates and same-VM instances for Luau.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use super::{Instance, InstanceSpec, Sandbox, SandboxOptions, Template};
use crate::bind::Call;
use crate::extension::{Extension, ExtensionDescriptor, InstallContext, TagPolicy};
use crate::stack::Scope;
use crate::userdata::{Owned, Userdata};
use crate::value::{Function, Table, Value};
use crate::{Error, Result};

/// Extension state owner.
pub const EXTENSION_ID: &str = "dream.sandbox";
/// Script module path.
pub const MODULE: &str = "@dream/sandbox";
/// Permission to compile source supplied by a script.
pub const COMPILE: &str = "script.compile";

/// Diagnostic prefix of chunks compiled from script-supplied text, without Luau's '=' marker.
pub const SOURCE_PREFIX: &str = "sandbox:";

const MAX_NAME: usize = 4096;
const MAX_SOURCE: usize = 4 << 20;
const MAX_RETAINED: usize = 64 << 20;
const MAX_TEMPLATES: usize = 512;

/// A script handle never owns registry pins. The VM's pool reuses its slot after collection.
pub struct ScriptTemplate {
    ticket: Rc<()>,
}

// SAFETY: only the ticket's Rust reference count changes during collection.
unsafe impl Userdata for ScriptTemplate {
    const NAME: &'static str = "dream.sandbox.Template";
}

struct Slot {
    ticket: Weak<()>,
    source: String,
    template: Rc<Template>,
}

/// The extension's per-VM template pool, also available to a host's own module resolver.
pub struct ScriptSandbox {
    sandbox: Sandbox,
    slots: RefCell<Vec<Slot>>,
    missing: Function,
}

fn check_capacity(slots: &[Slot], additional: usize) -> Result<()> {
    let used: usize = slots.iter().map(|slot| slot.source.len() + slot.template.bytecode.len()).sum();
    if slots.len() >= MAX_TEMPLATES || additional > MAX_RETAINED - used {
        return Err(Error::runtime("sandbox template limit reached"));
    }
    Ok(())
}

impl ScriptSandbox {
    /// Compile a host-resolved script, reusing a live template for identical name and source.
    /// The name is the diagnostic and module origin. Never accept it verbatim from scripts.
    pub fn compile_in(&self, scope: &impl Scope, name: &str, source: &str) -> Result<ScriptTemplate> {
        if !self.sandbox.base_env.value().is_valid_on(scope.state()) {
            return Err(Error::logic("Sandbox belongs to a different Lua state"));
        }
        if source.len() > MAX_SOURCE || name.len() > MAX_NAME + 1 + SOURCE_PREFIX.len() {
            return Err(Error::runtime("sandbox source or name too long"));
        }
        {
            let mut slots = self.slots.borrow_mut();
            // Unpin dead closures before the loader needs room on the Luau heap.
            slots.retain(|slot| slot.ticket.strong_count() > 0);
            for slot in slots.iter() {
                if slot.template.chunk_name() == name
                    && slot.source == source
                    && let Some(ticket) = slot.ticket.upgrade()
                {
                    return Ok(ScriptTemplate { ticket });
                }
            }
            check_capacity(&slots, source.len())?;
        }
        let template = self.sandbox.load_template_in(scope, name, source)?;
        // Loading imports can call back into the host. Check the current pool
        // again, including the bytecode, under the same borrow as insertion.
        let mut slots = self.slots.borrow_mut();
        check_capacity(&slots, source.len() + template.bytecode.len())?;
        let ticket = Rc::new(());
        let slot = Slot { ticket: Rc::downgrade(&ticket), source: source.to_owned(), template: Rc::new(template) };
        slots.push(slot);
        Ok(ScriptTemplate { ticket })
    }

    /// Create an environment with the common packages. A host can install its own
    /// resolver before the first instantiation seals the environment.
    pub fn create_in(&self, scope: &impl Scope, name: &str) -> Result<Instance> {
        if name.len() > MAX_NAME {
            return Err(Error::runtime("sandbox instance name too long"));
        }
        self.sandbox
            .new_instance_in(scope, &InstanceSpec { name, packages: &[], hidden_data: None, loader: &self.missing })
    }

    /// Bind a template to this instance. No script runs until the returned function is called.
    pub fn instantiate_in(&self, scope: &impl Scope, handle: &ScriptTemplate, env: &Table) -> Result<Function> {
        let template = self
            .slots
            .borrow()
            .iter()
            .find(|slot| slot.ticket.ptr_eq(&Rc::downgrade(&handle.ticket)))
            .map(|slot| slot.template.clone())
            .ok_or_else(|| Error::logic("Template belongs to a different sandbox"))?;
        self.sandbox.instantiate_in(scope, &template, Some(env))
    }
}

/// Install the sandbox before registering any globals scripts must not inherit.
#[derive(Default)]
pub struct SandboxExtension {
    check: Option<fn() -> Result<()>>,
}

impl SandboxExtension {
    /// Check the active caller as well as the plan grant on every source compilation.
    #[must_use]
    pub fn with_compile_check(mut self, check: fn() -> Result<()>) -> Self {
        self.check = Some(check);
        self
    }
}

const API: &str = r"
local create, bind = ...
return function(options)
    options = options or {}
    local env, loaded = create(options.name or 'script')
    for name, value in options.modules or {} do
        loaded[name] = value
    end
    for name, factory in options.factories or {} do
        loaded[name] = factory(options.data)
    end
    return table.freeze({
        run = function(self, template, ...)
            assert(env, 'sandbox instance is closed')
            local chunk = bind(template, env)
            return chunk(...)
        end,
        close = function(self)
            env = nil
        end,
    })
end
";

impl Extension for SandboxExtension {
    fn id(&self) -> &'static str {
        EXTENSION_ID
    }

    fn describe(&self, d: &mut ExtensionDescriptor) -> Result<()> {
        d.optional_capability(COMPILE);
        d.userdata::<ScriptTemplate>(ScriptTemplate::NAME)
            .tag(TagPolicy::Preferred)
            .doc("A compiled chunk usable by any instance in this VM.");
        d.type_alias("dream_sandbox_Options", "{ name: string?, modules: { [string]: unknown }?, factories: { [string]: (unknown) -> unknown }?, data: unknown }");
        d.type_alias("dream_sandbox_Instance", "{ read run: (self: dream_sandbox_Instance, template: dream_sandbox_Template, ...unknown) -> ...unknown, read close: (self: dream_sandbox_Instance) -> () }");
        d.module(MODULE)
            .doc("Separate sealed environments in one VM.")
            .installed("compile")
            .signature("(name: string, source: string) -> dream_sandbox_Template")
            .doc("Compile source for reuse. Requires script.compile.")
            .installed("create")
            .signature("(options: dream_sandbox_Options?) -> dream_sandbox_Instance")
            .doc("Create an instance with a private module cache. Close releases the instance's environment.");
        Ok(())
    }

    fn install(&self, cx: &mut InstallContext<'_>) -> Result<()> {
        let runtime = cx.runtime();
        // A script can run inline on the host caller's stack. Do not expose outer
        // functions through debug.info, either globally or as a common package.
        let sandbox = runtime.sandbox_excluding(
            |line| {
                use std::io::Write;
                let _ = writeln!(std::io::stdout().lock(), "{line}");
            },
            SandboxOptions {
                compile_options: runtime.compile_options(),
                compat_iterators: false,
                ..SandboxOptions::default()
            },
            &["debug"],
        )?;
        let missing = runtime.bind_function("dream.sandbox.missing", |name: &str| -> Result<()> {
            if name.len() > MAX_NAME {
                return Err(Error::runtime("sandbox module name too long"));
            }
            Err(Error::runtime(format!("sandbox module not found: {name}")))
        })?;
        let pool = cx.insert_state(ScriptSandbox { sandbox, slots: RefCell::new(Vec::new()), missing });
        let instances = pool.clone();
        let create = runtime.bind_function("dream.sandbox.environment", move |call: &Call<'_>, name: &str| {
            let instance = instances.create_in(call, name)?;
            Ok((instance.env, instance.loaded))
        })?;
        let templates = pool.clone();
        let bind = runtime.bind_function(
            "dream.sandbox.bind",
            move |call: &Call<'_>, template: &ScriptTemplate, env: Table| {
                templates.instantiate_in(call, template, &env)
            },
        )?;
        let factory: Function = runtime.stack().with_frame(|frame| {
            let chunk = runtime.load_into_globals(frame, "=sandbox.api", API, &runtime.compile_options(), false)?;
            Function::from_value(Value::store(chunk)?)?.invoke(frame, (&create, &bind))
        })?;
        let granted = cx.has_capability(COMPILE)?;
        let check = self.check;
        let module = cx.module(MODULE)?;
        module.set("create", &factory)?;
        module.gated("compile", COMPILE, granted, move |call: &Call<'_>, name: &str, source: &str| {
            if let Some(check) = check {
                check()?;
            }
            if name.len() > MAX_NAME || source.len() > MAX_SOURCE {
                return Err(Error::runtime("sandbox source or name too long"));
            }
            pool.compile_in(call, &format!("={SOURCE_PREFIX}{name}"), source).map(Owned)
        })?;
        Ok(())
    }
}
