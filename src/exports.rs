//! Export inlining: a chunk compiled with the summaries of the modules it requires calls copies
//! of their exports, which Luau's optimizer can inline, instead of looking each one up in the
//! module's table and calling it there.
//!
//! A host makes an [`ExportSummary`] of each module from its source and the compile options it
//! compiles the module with, and compiles an importer with the summaries of what its `require`
//! calls resolve to ([`compile_with_exports`]). The importer keeps its `require` calls where
//! they were, so modules load as they would without summaries, in the same order and once. What
//! changes is the code after them:
//!
//! - `local M = require("...")` at the importer's top level, with `M` never assigned, is a site.
//!   A call `M.f(...)` of an exported function the summary lists calls a copy of `f`, and a read
//!   of an `export const` the summary lists is its literal. A reference to `M.f` as a value, a
//!   method call, and anything else stays as it was, so a function's identity is the module's.
//! - The copies follow the `require`, which is wrapped in a guard that checks once, when the
//!   `require` returns, that the module it returned is the one the summary describes: a frozen
//!   table holding each constant read and each copied function, every function compiled to the
//!   same code and constants as the summary's source, and every global path a copy reads
//!   resolving to the same value in the importer's environment as in the module's. The guard
//!   raises where any of that fails. Nothing is checked after it: the environments are sealed
//!   ([`crate::sandbox`]), the module table is frozen, and a copy reads only what was checked.
//! - A copied function that reads a variable of its module that is never assigned again (a
//!   table of state, a helper it calls, its own name used as a value) reads the value the
//!   module's instance holds: the guard takes it from the original function's upvalue, once, so
//!   every instance of an importer is bound to the instance of the module its `require` returned
//!   and keeps it across a reload. A function that reads a module variable assigned anywhere is
//!   not copied, since Luau cannot share a variable between functions of two chunks.
//! - A copy of a `--!native` or `@native` function makes the function that calls it `@native`:
//!   an inlined body runs as its caller does, and a native export should stay native.
//!
//! The global the guard is reached through, `__l3i_exports`, is installed by [`ExportsExtension`];
//! without it, an importer compiled with summaries fails at its first such `require`.
//!
//! Bytecode compiled with summaries is valid only against modules whose summaries are the same.
//! [`cache_key`] keys a cache of it; [`SpecializedChunk::is_current`] tells whether cached
//! bytecode still matches what the host's loader resolves now. The guard is the last line: an
//! importer whose summaries are stale raises at its `require` rather than running stale copies.

use std::collections::{HashMap, HashSet};
use std::ffi::c_int;
use std::fmt::{self, Write as _};
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::extension::{Extension, ExtensionDescriptor, InstallContext};
use crate::raw::{ffi, trampoline};
use crate::source::{CompileOptions, Environment, compile_with_exports as compile_raw_with_exports};

/// The extension id.
pub const EXTENSION_ID: &str = "l3i.exports";
/// The global an importer compiled with summaries reaches its guard through.
pub const GUARD_GLOBAL: &str = "__l3i_exports";
/// The summary format; part of every hash and key.
const FORMAT: &str = "l3i-export-summary 2";

/// [`SummaryHash`] taken part by part, each length-prefixed, so parts are hashed where they lie.
struct SummaryHasher(u128);

impl Default for SummaryHasher {
    fn default() -> Self {
        SummaryHasher(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d)
    }
}

impl SummaryHasher {
    fn part(mut self, part: &[u8]) -> Self {
        for byte in (part.len() as u64).to_le_bytes().iter().chain(part) {
            self.0 ^= u128::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        }
        self
    }

    fn finish(self) -> SummaryHash {
        SummaryHash(self.0)
    }
}

/// A 128-bit hash (FNV-1a): of a summary, a source revision, or a cache key. Not cryptographic:
/// it tells versions apart, it does not resist someone making two collide.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SummaryHash(u128);

impl SummaryHash {
    fn of(parts: &[&[u8]]) -> SummaryHash {
        parts.iter().fold(SummaryHasher::default(), |hasher, part| hasher.part(part)).finish()
    }

    /// The hash as 16 bytes, for storing.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    /// A hash [`SummaryHash::to_bytes`] stored.
    #[must_use]
    pub fn from_bytes(bytes: [u8; 16]) -> SummaryHash {
        SummaryHash(u128::from_le_bytes(bytes))
    }
}

impl fmt::Display for SummaryHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

impl fmt::Debug for SummaryHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SummaryHash({self})")
    }
}

/// What of a module an importer may copy: its exported literal constants, and each function it
/// exports, or that those call, that is small, makes no closure, and reads of its module only
/// constants, functions it may copy too, and variables never assigned again. Made from the
/// module's source and the options the module is compiled with; cheap to clone.
#[derive(Clone)]
pub struct ExportSummary {
    inner: Arc<Summary>,
}

struct Summary {
    hash: SummaryHash,
    revision: SummaryHash,
    /// What the module was compiled for.
    environment: Environment,
    /// The summary as `csrc/export_inlining.cpp` reads it, without its `module` line.
    wire: String,
    functions: Vec<String>,
    constants: Vec<String>,
}

impl fmt::Debug for ExportSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExportSummary")
            .field("hash", &self.inner.hash)
            .field("functions", &self.inner.functions)
            .field("constants", &self.inner.constants)
            .finish_non_exhaustive()
    }
}

/// A function of the module, as `candidates` lists it.
#[derive(Default)]
struct Candidate {
    name: String,
    exported: bool,
    native: bool,
    text: String,
    line: i64,
    calls: Vec<String>,
    bound: Vec<String>,
    paths: Vec<String>,
}

/// A prototype of the module's compiled chunk, as `l3i_export_protos` lists it.
struct Proto {
    name: String,
    line: i64,
    fingerprint: Option<String>,
    nups: String,
    nparams: String,
    vararg: String,
    upvalues: Vec<String>,
}

fn unhex(text: &str) -> Option<String> {
    if text == "-" {
        return Some(String::new());
    }
    let bytes: Option<Vec<u8>> = (0..text.len())
        .step_by(2)
        .map(|i| text.get(i..i + 2).and_then(|pair| u8::from_str_radix(pair, 16).ok()))
        .collect();
    String::from_utf8(bytes?).ok()
}

fn hex(text: &str) -> String {
    use fmt::Write;
    if text.is_empty() {
        return "-".to_owned();
    }
    text.bytes().fold(String::with_capacity(text.len() * 2), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

/// Takes a malloc'd, `size`-byte result of the shim, or an error where it is null.
///
/// # Safety
/// `data` is null or `size` bytes the shim malloc'd, which this frees.
unsafe fn take(data: *mut std::ffi::c_char, size: usize, what: &str) -> Result<Vec<u8>> {
    if data.is_null() {
        return Err(Error::runtime(format!("{what}: out of memory")));
    }
    // SAFETY: per the contract, `size` readable bytes, freed once here.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size) }.to_vec();
    unsafe { ffi::free(data.cast()) };
    if bytes.first() == Some(&0) {
        return Err(Error::runtime(String::from_utf8_lossy(&bytes[1..]).into_owned()));
    }
    Ok(bytes)
}

/// What of the options a summary depends on: everything that changes the compiled code. The
/// debug level does not. Library member answers count by their
/// [`crate::source::LibraryMembers::identity`] (`-` for none, `?` for answers that have no identity).
fn options_text(options: &CompileOptions) -> String {
    format!(
        "{} {} {} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {}",
        options.optimization_level,
        options.type_info_level,
        options.coverage_level,
        options.vector_lib,
        options.vector_ctor,
        options.vector_type,
        options.mutable_globals,
        options.userdata_types,
        options.packed_types,
        options.disabled_builtins,
        options.known_libraries,
        options.library_members.as_ref().map_or_else(
            || "-".to_owned(),
            |members| members.identity().map_or_else(|| "?".to_owned(), |id| format!("{id:032x}"))
        )
    )
}

impl ExportSummary {
    /// Summarizes the module `source`, compiled with `options`: the options the host compiles
    /// the module itself with, since the guard compares the module's compiled functions with
    /// the ones the summary's are compiled to.
    ///
    /// The summary is made for a sandbox holding Luau's standard libraries, as
    /// [`crate::source::compile`] compiles; for another one, use
    /// [`crate::sandbox::Sandbox::export_summary_in`]. An importer copies only from summaries
    /// made for the environment it is compiled for.
    ///
    /// # Errors
    /// The source does not compile.
    pub fn new(source: &str, options: &CompileOptions) -> Result<ExportSummary> {
        Self::new_for(source, options, Environment::STANDARD)
    }

    /// [`ExportSummary::new`] for a module compiled for `environment`: its lowering, and so its
    /// functions, depend on which globals are stable there.
    pub(crate) fn new_for(source: &str, options: &CompileOptions, environment: Environment) -> Result<ExportSummary> {
        crate::flags::initialize()?;
        let mut size = 0usize;
        let (sealed, libraries) = environment.bindings();
        // SAFETY: the source is borrowed for the call; the result is the shim's to give.
        let candidates = unsafe {
            take(
                ffi::l3i_export_candidates(source.as_ptr().cast(), source.len(), sealed, libraries, &mut size),
                size,
                "export summary",
            )?
        };
        // Upvalue names come with debug level 2, which changes no code.
        let named = CompileOptions { debug_level: 2, ..options.clone() };
        let bytecode = crate::source::compile_raw(source, &named, environment)?;
        if bytecode.first() == Some(&0) {
            return Err(Error::runtime(String::from_utf8_lossy(&bytecode[1..]).into_owned()));
        }
        // SAFETY: the bytecode is borrowed for the call; the result is the shim's to give.
        let protos = unsafe {
            take(ffi::l3i_export_protos(bytecode.as_ptr().cast(), bytecode.len(), &mut size), size, "export summary")?
        };
        let protos = read_protos(&String::from_utf8_lossy(&protos));
        let (constants, candidates) = read_candidates(&String::from_utf8_lossy(&candidates));
        Ok(Self::settle(source, options, environment, &constants, candidates, &protos))
    }

    /// Settles which candidates may be copied against the compiled prototypes, and writes the
    /// summary.
    fn settle(
        source: &str,
        options: &CompileOptions,
        environment: Environment,
        constants: &[(String, String)],
        candidates: Vec<Candidate>,
        protos: &[Proto],
    ) -> ExportSummary {
        // Names and prototypes are looked up once each, by index (the first of a name, as a
        // search from the start would find it).
        let mut by_name: HashMap<&str, usize> = HashMap::with_capacity(candidates.len());
        for (i, candidate) in candidates.iter().enumerate() {
            by_name.entry(candidate.name.as_str()).or_insert(i);
        }
        let mut by_place: HashMap<(&str, i64), &Proto> = HashMap::with_capacity(protos.len());
        for proto in protos.iter().filter(|p| p.fingerprint.is_some()) {
            by_place.entry((proto.name.as_str(), proto.line)).or_insert(proto);
        }
        let proto_of: Vec<Option<&Proto>> =
            candidates.iter().map(|c| by_place.get(&(c.name.as_str(), c.line)).copied()).collect();
        let index_of = |name: &str| by_name.get(name).copied();

        let eligible = eligibility(&candidates, &proto_of, &by_name);

        let id = |name: &str| index_of(name).map(|i| i + 1);
        let mut wire = String::new();
        for (name, value) in constants {
            let _ = writeln!(wire, "const {name} {value}");
        }
        for (i, candidate) in candidates.iter().enumerate() {
            if !eligible[i] {
                continue;
            }
            let proto = proto_of[i].expect("eligible candidates have a prototype");
            let upvalue = |name: &str| proto.upvalues.iter().position(|u| u == name);
            let _ = writeln!(
                wire,
                "fn {} {} {} {} {} {} {} {} {}",
                i + 1,
                candidate.name,
                if candidate.exported { "e" } else { "h" },
                u8::from(candidate.native),
                proto.fingerprint.as_deref().unwrap_or("-"),
                proto.nups,
                proto.nparams,
                proto.vararg,
                hex(&candidate.text)
            );
            for name in &candidate.calls {
                match id(name) {
                    Some(j) if *name == candidate.name || eligible[j - 1] => {
                        let _ = writeln!(wire, "call {name} copy {j}");
                    }
                    _ => {
                        let _ = writeln!(wire, "call {name} bound {}", upvalue(name).unwrap_or_default());
                    }
                }
            }
            for name in &candidate.bound {
                let _ = writeln!(wire, "bound {name} {}", upvalue(name).unwrap_or_default());
            }
            // A helper this function holds is verified through it.
            for (index, name) in proto.upvalues.iter().enumerate() {
                if let Some(j) = id(name)
                    && eligible[j - 1]
                    && !candidates[j - 1].exported
                    && candidate.calls.contains(name)
                {
                    let _ = writeln!(wire, "edge {index} {j}");
                }
            }
            for path in &candidate.paths {
                let _ = writeln!(wire, "path {}", hex(path));
            }
        }
        // The environment changes the module's lowering: it is part of what a summary describes.
        let (sealed, libraries) = environment.bindings();
        let options = format!("{} {sealed} {libraries}", options_text(options));
        let functions =
            candidates.iter().zip(&eligible).filter(|(c, e)| **e && c.exported).map(|(c, _)| c.name.clone()).collect();
        ExportSummary {
            inner: Arc::new(Summary {
                hash: SummaryHash::of(&[
                    FORMAT.as_bytes(),
                    crate::LUAU_VERSION.as_bytes(),
                    options.as_bytes(),
                    wire.as_bytes(),
                ]),
                revision: SummaryHash::of(&[source.as_bytes()]),
                environment,
                wire,
                functions,
                constants: constants.iter().map(|(name, _)| name.clone()).collect(),
            }),
        }
    }

    /// The summary's hash: two summaries with one hash copy the same, so bytecode an importer
    /// was compiled to with one is valid with the other ([`cache_key`]).
    #[must_use]
    pub fn hash(&self) -> SummaryHash {
        self.inner.hash
    }

    /// The hash of the exact source the summary was made from: which revision of the module it
    /// describes. Two revisions may have one summary (a change to a function nothing copies).
    #[must_use]
    pub fn revision(&self) -> SummaryHash {
        self.inner.revision
    }

    /// The exported functions an importer may copy.
    pub fn functions(&self) -> impl Iterator<Item = &str> {
        self.inner.functions.iter().map(String::as_str)
    }

    /// The exported constants an importer may read as literals.
    pub fn constants(&self) -> impl Iterator<Item = &str> {
        self.inner.constants.iter().map(String::as_str)
    }

    /// The summary as bytes, for a cache: [`ExportSummary::from_bytes`] reads it back.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let (sealed, libraries) = self.inner.environment.bindings();
        format!("{FORMAT}\n{}\n{}\n{sealed} {libraries}\n{}", self.inner.hash, self.inner.revision, self.inner.wire)
            .into_bytes()
    }

    /// A summary [`ExportSummary::to_bytes`] wrote, by this build. `None` where it is not one, or
    /// another build's.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<ExportSummary> {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut lines = text.splitn(5, '\n');
        if lines.next()? != FORMAT {
            return None;
        }
        let hash = u128::from_str_radix(lines.next()?, 16).ok()?;
        let revision = u128::from_str_radix(lines.next()?, 16).ok()?;
        let (sealed, libraries) = lines.next()?.split_once(' ')?;
        let environment = Environment::from_bindings(sealed.parse().ok()?, libraries.parse().ok()?)?;
        let wire = lines.next().unwrap_or_default().to_owned();
        let (mut functions, mut constants) = (Vec::new(), Vec::new());
        for line in wire.lines() {
            let words: Vec<&str> = line.split(' ').collect();
            match words.as_slice() {
                ["fn", _, name, "e", ..] => functions.push((*name).to_owned()),
                ["const", name, ..] => constants.push((*name).to_owned()),
                _ => {}
            }
        }
        // The hash covers the options, which the bytes do not hold: a summary is taken as it was
        // written, and the guard checks what it describes against the module whatever it says.
        Some(ExportSummary {
            inner: Arc::new(Summary {
                hash: SummaryHash(hash),
                revision: SummaryHash(revision),
                environment,
                wire,
                functions,
                constants,
            }),
        })
    }
}

/// Which candidates may be copied. Each is first checked on its own, and lists the candidates it
/// needs copied: a call it cannot make through a value it holds needs the callee's copy.
/// `needed_by[j]` lists who needs `j`, so dropping `j` drops them in turn, each edge followed once.
fn eligibility(candidates: &[Candidate], proto_of: &[Option<&Proto>], by_name: &HashMap<&str, usize>) -> Vec<bool> {
    let index_of = |name: &str| by_name.get(name).copied();
    let mut eligible = vec![false; candidates.len()];
    let mut needed_by: Vec<Vec<usize>> = vec![Vec::new(); candidates.len()];
    for (i, candidate) in candidates.iter().enumerate() {
        let Some(proto) = proto_of[i] else { continue };
        let holds = |name: &str| proto.upvalues.iter().any(|upvalue| upvalue == name);
        // A helper is reached only through the copies that call it, so it cannot bind values.
        let binds = candidate.exported;
        eligible[i] = candidate.bound.iter().all(|name| binds && holds(name));
        for name in &candidate.calls {
            if *name == candidate.name || (binds && holds(name)) {
                continue;
            }
            match index_of(name) {
                Some(j) => needed_by[j].push(i),
                None => eligible[i] = false,
            }
        }
    }
    let mut dropped: Vec<usize> = (0..candidates.len()).filter(|&i| !eligible[i]).collect();
    let drop_dependents = |eligible: &mut [bool], dropped: &mut Vec<usize>| {
        while let Some(j) = dropped.pop() {
            for &i in &needed_by[j] {
                if eligible[i] {
                    eligible[i] = false;
                    dropped.push(i);
                }
            }
        }
    };
    drop_dependents(&mut eligible, &mut dropped);
    // A copy follows the ones it calls: no cycles but a function calling itself. Dropping
    // removes calls, so it makes no new cycle, and one pass settles it.
    let calls: Vec<Vec<usize>> = candidates
        .iter()
        .enumerate()
        .map(|(i, candidate)| {
            if !eligible[i] {
                return Vec::new();
            }
            candidate.calls.iter().filter_map(|name| index_of(name)).filter(|&j| j != i && eligible[j]).collect()
        })
        .collect();
    for (i, on_cycle) in on_cycles(&calls).into_iter().enumerate() {
        if on_cycle && eligible[i] {
            eligible[i] = false;
            dropped.push(i);
        }
    }
    drop_dependents(&mut eligible, &mut dropped);
    eligible
}

/// Which nodes of the graph `calls` (each node's successors, no self edges) lie on a cycle: the
/// members of its strongly connected components of more than one node. Tarjan's algorithm on a
/// stack of its own, so a long chain of calls takes no native stack; each edge is looked at once.
fn on_cycles(calls: &[Vec<usize>]) -> Vec<bool> {
    const UNSEEN: usize = usize::MAX;
    struct Tarjan {
        order: Vec<usize>, // When each node was reached.
        low: Vec<usize>,   // The earliest-reached node still on the component stack it reaches.
        stacked: Vec<bool>,
        component: Vec<usize>,
        walk: Vec<(usize, usize)>, // A node and its next successor.
        next: usize,
    }
    impl Tarjan {
        fn reach(&mut self, node: usize) {
            self.order[node] = self.next;
            self.low[node] = self.next;
            self.next += 1;
            self.stacked[node] = true;
            self.component.push(node);
            self.walk.push((node, 0));
        }
    }
    let mut t = Tarjan {
        order: vec![UNSEEN; calls.len()],
        low: vec![0; calls.len()],
        stacked: vec![false; calls.len()],
        component: Vec::new(),
        walk: Vec::new(),
        next: 0,
    };
    let mut out = vec![false; calls.len()];
    for root in 0..calls.len() {
        if t.order[root] != UNSEEN {
            continue;
        }
        t.reach(root);
        while let Some(&(node, k)) = t.walk.last() {
            if let Some(&successor) = calls[node].get(k) {
                if let Some(top) = t.walk.last_mut() {
                    top.1 += 1;
                }
                if t.order[successor] == UNSEEN {
                    t.reach(successor);
                } else if t.stacked[successor] {
                    t.low[node] = t.low[node].min(t.order[successor]);
                }
                continue;
            }
            t.walk.pop();
            if let Some(&(parent, _)) = t.walk.last() {
                t.low[parent] = t.low[parent].min(t.low[node]);
            }
            if t.low[node] == t.order[node] {
                let at = t.component.iter().rposition(|&member| member == node).expect("a reached node is stacked");
                let cyclic = t.component.len() - at > 1;
                for member in t.component.drain(at..) {
                    t.stacked[member] = false;
                    out[member] = cyclic;
                }
            }
        }
    }
    out
}

fn read_protos(text: &str) -> Vec<Proto> {
    text.lines()
        .filter_map(|line| {
            let words: Vec<&str> = line.split(' ').collect();
            if words.len() < 6 {
                return None;
            }
            Some(Proto {
                name: unhex(words[0])?,
                line: words[1].parse().ok()?,
                fingerprint: (words[2] != "-").then(|| words[2].to_owned()),
                nups: words[3].to_owned(),
                nparams: words[4].to_owned(),
                vararg: words[5].to_owned(),
                upvalues: words[6..].iter().map(|name| unhex(name).unwrap_or_default()).collect(),
            })
        })
        .collect()
}

fn read_candidates(text: &str) -> (Vec<(String, String)>, Vec<Candidate>) {
    let (mut constants, mut candidates) = (Vec::new(), Vec::new());
    let mut current: Option<Candidate> = None;
    for line in text.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        match (words.as_slice(), current.as_mut()) {
            (["const", name, kind, value], _) => constants.push(((*name).to_owned(), format!("{kind} {value}"))),
            (["fn", name, kind, native, _nodes, text], _) => {
                current = Some(Candidate {
                    name: (*name).to_owned(),
                    exported: *kind == "e",
                    native: *native == "1",
                    text: unhex(text).unwrap_or_default(),
                    ..Candidate::default()
                });
            }
            (["call", name], Some(c)) => c.calls.push((*name).to_owned()),
            (["bound", name], Some(c)) => c.bound.push((*name).to_owned()),
            (["path", path], Some(c)) => c.paths.push(unhex(path).unwrap_or_default()),
            (["line", line], Some(c)) => c.line = line.parse().unwrap_or(-1),
            (["end"], Some(_)) => candidates.extend(current.take()),
            _ => {}
        }
    }
    (constants, candidates)
}

/// A summary a chunk was compiled with: which specifier, and the summary's hash.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryUse {
    pub specifier: String,
    pub hash: SummaryHash,
}

/// An importer compiled with summaries.
#[derive(Clone, Debug)]
pub struct SpecializedChunk {
    /// The bytecode, for [`crate::source::LoadScope::load_bytecode`] or a cache.
    pub bytecode: Vec<u8>,
    /// The summaries it copied from; empty where it copied nothing, and is then the bytecode
    /// [`crate::source::compile`] makes.
    pub uses: Vec<SummaryUse>,
}

impl SpecializedChunk {
    /// Whether the bytecode is still valid: `resolve` gives, for a specifier, the hash of the
    /// summary of the module the host's loader would return for it now, and each one used must
    /// be the one compiled with. Where it is not, compile the importer again.
    pub fn is_current(&self, mut resolve: impl FnMut(&str) -> Option<SummaryHash>) -> bool {
        self.uses.iter().all(|used| resolve(&used.specifier) == Some(used.hash))
    }
}

/// What [`compile_for`] hands the compiler: `None` where nothing is to be copied, with coverage on
/// (a copy would take its coverage from the module's chunk) or no imports. A summary made for
/// another environment than `environment` is left out: its functions were lowered for other
/// stable globals.
///
/// # Errors
/// A specifier is listed twice: which summary it names would be ambiguous.
fn import_wire(
    options: &CompileOptions,
    imports: &[(&str, &ExportSummary)],
    environment: Environment,
) -> Result<Option<String>> {
    if options.coverage_level > 0 || imports.is_empty() {
        return Ok(None);
    }
    let mut seen = HashSet::with_capacity(imports.len());
    if let Some((specifier, _)) = imports.iter().find(|(specifier, _)| !seen.insert(*specifier)) {
        return Err(Error::runtime(format!("the module '{specifier}' is listed twice among the imports")));
    }
    let wire = imports.iter().filter(|(_, summary)| summary.inner.environment == environment).fold(
        String::new(),
        |mut wire, (specifier, summary)| {
            let _ = write!(wire, "module {} {}\n{}", hex(specifier), summary.hash(), summary.inner.wire);
            wire
        },
    );
    Ok((!wire.is_empty()).then_some(wire))
}

/// Compiles the importer `source` with `options`, copying from the modules `imports` names: each
/// a specifier exactly as the importer's `require` calls spell it, and the summary of the module
/// the host's loader resolves it to from this importer. Where a site cannot be rewritten (the
/// module variable is assigned, the importer has too many locals, it names the guard), it is
/// compiled as it would be without summaries. With coverage on, nothing is copied. Like
/// [`crate::source::compile`], it compiles for a sandbox holding Luau's standard libraries, and
/// copies from summaries made for one ([`ExportSummary::new`]).
///
/// # Errors
/// The source does not compile, or a specifier is listed twice in `imports`.
pub fn compile_with_exports(
    source: &str,
    options: &CompileOptions,
    imports: &[(&str, &ExportSummary)],
) -> Result<SpecializedChunk> {
    compile_for(source, options, imports, Environment::STANDARD)
}

/// [`compile_with_exports`] for a chunk that runs in `environment`.
pub(crate) fn compile_for(
    source: &str,
    options: &CompileOptions,
    imports: &[(&str, &ExportSummary)],
    environment: Environment,
) -> Result<SpecializedChunk> {
    let wire = import_wire(options, imports, environment)?;
    let (bytecode, used) = compile_raw_with_exports(source, options, false, environment, wire.as_deref())?;
    if bytecode.first() == Some(&0) {
        return Err(Error::runtime(String::from_utf8_lossy(&bytecode[1..]).into_owned()));
    }
    // One hex specifier a line: a specifier may hold any byte. Specifiers are unique (checked
    // above), so each is found by name.
    let by_specifier: HashMap<&str, &ExportSummary> = imports.iter().copied().collect();
    let uses = used
        .lines()
        .filter_map(unhex)
        .filter_map(|specifier| {
            by_specifier.get(specifier.as_str()).map(|summary| SummaryUse { specifier, hash: summary.hash() })
        })
        .collect();
    Ok(SpecializedChunk { bytecode, uses })
}

/// [`compile_with_exports`]'s disassembly, for inspecting what was copied and inlined.
///
/// # Errors
/// The source does not compile, or a specifier is listed twice in `imports`.
pub fn disassemble_with_exports(
    source: &str,
    options: &CompileOptions,
    imports: &[(&str, &ExportSummary)],
) -> Result<String> {
    let environment = Environment::STANDARD;
    let wire = import_wire(options, imports, environment)?;
    let (bytes, _) = compile_raw_with_exports(source, options, true, environment, wire.as_deref())?;
    if bytes.first() == Some(&0) {
        return Err(Error::runtime(String::from_utf8_lossy(&bytes[1..]).into_owned()));
    }
    String::from_utf8(bytes).map_err(|_| Error::runtime("disassembly is not UTF-8"))
}

/// The key of the bytecode [`compile_with_exports`] makes from these arguments: the source, every
/// option, this build of l3i and Luau, and each import's specifier and summary hash, in order.
/// Two revisions of a module with one summary give one key. A hit is valid only while
/// [`SpecializedChunk::is_current`] holds.
///
/// `None` where the options carry library member answers without an identity
/// ([`crate::source::LibraryMembers::identity`]): what they fold into the bytecode cannot be keyed.
#[must_use]
pub fn cache_key(source: &str, options: &CompileOptions, imports: &[(&str, &ExportSummary)]) -> Option<SummaryHash> {
    if options.library_members.as_ref().is_some_and(|members| members.identity().is_none()) {
        return None;
    }
    let options = format!("{} {}", options.debug_level, options_text(options));
    // Each part hashed where it lies: nothing is copied, the source included.
    let mut hasher = SummaryHasher::default()
        .part(FORMAT.as_bytes())
        .part(env!("CARGO_PKG_VERSION").as_bytes())
        .part(crate::LUAU_VERSION.as_bytes())
        .part(options.as_bytes())
        .part(source.as_bytes());
    for (specifier, summary) in imports {
        hasher = hasher.part(specifier.as_bytes()).part(&summary.hash().to_bytes());
    }
    Some(hasher.finish())
}

/// Installs the guard importers compiled with summaries call ([`GUARD_GLOBAL`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct ExportsExtension;

impl Extension for ExportsExtension {
    fn id(&self) -> &'static str {
        EXTENSION_ID
    }

    fn describe(&self, _descriptor: &mut ExtensionDescriptor) -> Result<()> {
        Ok(())
    }

    fn install(&self, context: &mut InstallContext<'_>) -> Result<()> {
        context.runtime().stack().with_frame(|frame| {
            // SAFETY: pushing a C function allocates and may raise: inside the frame's protected call.
            unsafe {
                frame.raising(0, 1, |state| {
                    ffi::lua_pushcclosure(state, guard, c"__l3i_exports".as_ptr(), 0);
                    1
                })?;
            }
            frame.set_global(GUARD_GLOBAL)
        })
    }
}

/// The registry key of the guard's memo: a weak-keyed table from each module table to the last
/// token it was found to match. The table is frozen and its functions' code fixed, so a match
/// holds for as long as the table lives.
static MEMO_KEY: u8 = 0;

/// The registry key of the functions a guard checked an importer's copies against, as weak keys:
/// a copy keeps what it took from them, so their upvalues stay as checked too, and
/// [`crate::debug`] refuses to set one.
static VERIFIED_KEY: u8 = 0;

/// Records the functions at the absolute `indices` as checked.
///
/// # Safety
/// `state` is live inside a protected call with room for three values; each index holds a function.
unsafe fn mark_verified(state: *mut ffi::lua_State, indices: impl Iterator<Item = c_int>) {
    unsafe {
        crate::readonly::push_weak_registry_table(state, std::ptr::from_ref(&VERIFIED_KEY).cast_mut().cast(), c"k");
        for index in indices {
            ffi::lua_pushvalue(state, index);
            ffi::lua_pushboolean(state, 1);
            ffi::lua_rawset(state, -3);
        }
        ffi::lua_pop(state, 1);
    }
}

/// Whether the value at `index` is a function a guard checked copies against. Allocates nothing.
///
/// # Safety
/// `state` is live with room for two values; `index` is valid.
pub(crate) unsafe fn is_verified(state: *mut ffi::lua_State, index: c_int) -> bool {
    unsafe {
        let index = ffi::lua_absindex(state, index);
        if ffi::lua_rawgetp(state, ffi::LUA_REGISTRYINDEX, std::ptr::from_ref(&VERIFIED_KEY).cast_mut().cast())
            != ffi::LUA_TTABLE
        {
            ffi::lua_pop(state, 1);
            return false;
        }
        ffi::lua_pushvalue(state, index);
        ffi::lua_rawget(state, -2);
        let verified = ffi::lua_toboolean(state, -1) != 0;
        ffi::lua_pop(state, 2);
        verified
    }
}

/// Decodes hex `text` into `out`, returning the bytes written; `None` where it is not hex or does
/// not fit. `-` is empty.
fn unhex_into<'b>(text: &str, out: &'b mut [u8]) -> Option<&'b [u8]> {
    if text == "-" {
        return Some(&out[..0]);
    }
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(2) || bytes.len() / 2 > out.len() {
        return None;
    }
    let digit = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
        out[i] = digit(pair[0])? << 4 | digit(pair[1])?;
    }
    Some(&out[..bytes.len() / 2])
}

/// Whether lowercase hex `text` spells exactly `bytes`; compares in place, at any length.
fn hex_matches(text: &str, bytes: &[u8]) -> bool {
    let digit = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    if text == "-" {
        return bytes.is_empty();
    }
    text.len() == 2 * bytes.len()
        && text
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .zip(bytes)
            .all(|(pair, byte)| digit(pair[0]).zip(digit(pair[1])).is_some_and(|(high, low)| high << 4 | low == *byte))
}

/// Pushes `module[name]`, raw.
///
/// # Safety
/// `state` is live with a slot to spare; `module` is an absolute index of a table.
unsafe fn push_field(state: *mut ffi::lua_State, module: c_int, name: &str) {
    unsafe {
        ffi::lua_pushlstring(state, name.as_ptr().cast(), name.len());
        ffi::lua_rawget(state, module);
    }
}

/// `__l3i_exports(module, token)`: checks the module a `require` returned against the summary
/// the importer was compiled with, once, and returns it with the values the copies bind.
unsafe extern "C-unwind" fn guard(state: *mut ffi::lua_State) -> c_int {
    // SAFETY: called by Luau with its arguments on `state`; every push is within the room
    // checked in `check_module`, and an error raises through `enter`.
    unsafe { trampoline::enter(state, || check_module(state)) }
}

/// One site's checks, borrowed from the token `csrc/export_inlining.cpp` wrote: `spec`, `hash`,
/// then sections of `c` constants, `f` functions, `v` fingerprints, `u` verified upvalues, `p`
/// paths and `b` bound values, in that order, one a line. Read in place: a guard call the memo
/// answers allocates nothing and checks no line again: it finds the sections and reads each kind
/// from its own.
struct Site<'t> {
    specifier: &'t str,
    /// Each kind's lines: `c`, `f`, `v`, `u`, `p`, `b`.
    sections: [&'t str; 6],
    exports: usize,
    edges: usize,
    bound: usize,
    paths: usize,
}

/// The words after the kind of each line of `section`: the first two, then the rest of the line.
/// `Site::locate` found each line to start with its kind and a space.
fn words(section: &str) -> impl Iterator<Item = [&str; 3]> {
    section.split_terminator('\n').map(|line| {
        let rest = line.get(2..).unwrap_or("");
        let (first, rest) = rest.split_once(' ').unwrap_or((rest, ""));
        let (second, rest) = rest.split_once(' ').unwrap_or((rest, ""));
        [first, second, rest]
    })
}

impl<'t> Site<'t> {
    /// Finds each section and counts what the checks need room for, by the first byte of each
    /// line: what a guard call the memo answers needs. [`Site::valid`] checks the lines themselves.
    fn locate(token: &'t str) -> Option<Site<'t>> {
        let rest = token.strip_prefix("l3i-exports 2\nspec ")?;
        let (specifier, rest) = rest.split_once('\n')?;
        let (_, body) = rest.strip_prefix("hash ")?.split_once('\n')?;
        let mut site = Site { specifier, sections: [""; 6], exports: 0, edges: 0, bound: 0, paths: 0 };
        let bytes = body.as_bytes();
        let (mut kind, mut start, mut at) = (0, 0, 0);
        while at < bytes.len() {
            let next = bytes[at..].iter().position(|&b| b == b'\n').map_or(bytes.len(), |end| at + end + 1);
            let this = match bytes[at] {
                b'c' => 0,
                b'f' => 1,
                b'v' => 2,
                b'u' => 3,
                b'p' => 4,
                b'b' => 5,
                _ => return None,
            };
            if bytes.get(at + 1) != Some(&b' ') || this < kind {
                return None;
            }
            if this > kind {
                site.sections[kind] = &body[start..at];
                (kind, start) = (this, at);
            }
            match this {
                // `f <id> e <name>` or `f <id> h`.
                1 => {
                    let id_end = bytes[at + 2..next].iter().position(|&b| b == b' ')?;
                    if bytes.get(at + 2 + id_end + 1) == Some(&b'e') {
                        site.exports += 1;
                    }
                }
                3 => site.edges += 1,
                4 => site.paths += 1,
                5 => site.bound += 1,
                _ => {}
            }
            at = next;
        }
        site.sections[kind] = &body[start..at];
        Some(site)
    }

    /// Whether every line is well formed, its numbers included: checked on a first match only;
    /// the memo holds only tokens that were.
    fn valid(&self) -> bool {
        if self.specifier.contains(' ') {
            return false;
        }
        self.sections.iter().enumerate().all(|(kind, section)| {
            section.lines().all(|line| {
                let mut w = line.split(' ').skip(1);
                match (kind, w.next(), w.next(), w.next(), w.next()) {
                    (0, Some(_), Some(_), Some(_), None)
                    | (1, Some(_), Some("h"), None, None)
                    | (1, Some(_), Some("e"), Some(_), None)
                    | (4, Some(_), Some(_), None, None) => true,
                    (2, Some(_), Some(hash), _, _) => u64::from_str_radix(hash, 16).is_ok(),
                    (3, Some(_), Some(upvalue), Some(_), None) | (5, Some(_), Some(upvalue), None, None) => {
                        upvalue.parse::<c_int>().is_ok()
                    }
                    _ => false,
                }
            })
        })
    }

    /// `[name, kind, value]` of each constant.
    fn constants(&self) -> impl Iterator<Item = [&'t str; 3]> + 't {
        words(self.sections[0])
    }

    /// `(id, name)` of each function reached through the module, in the order pushed.
    fn exports(&self) -> impl Iterator<Item = (&'t str, &'t str)> + 't {
        words(self.sections[1]).filter(|[_, kind, _]| *kind == "e").map(|[id, _, name]| (id, name))
    }

    fn fingerprint(&self, id: &str) -> Option<u64> {
        words(self.sections[2]).find(|[f, _, _]| *f == id).and_then(|[_, hash, _]| u64::from_str_radix(hash, 16).ok())
    }

    /// `(holder, upvalue, child)` of each verified upvalue.
    fn edges(&self) -> impl Iterator<Item = (&'t str, c_int, &'t str)> + 't {
        words(self.sections[3]).map(|[id, upvalue, child]| (id, upvalue.parse().unwrap_or_default(), child))
    }

    /// Each global path a copy reads, hex.
    fn paths(&self) -> impl Iterator<Item = &'t str> + 't {
        words(self.sections[4]).map(|[_, path, _]| path)
    }

    /// `(id, upvalue)` of each value a copy binds, in the order the importer declares them; a
    /// binding function is an exported one.
    fn bound(&self) -> impl Iterator<Item = (&'t str, c_int)> + 't {
        words(self.sections[5]).map(|[id, upvalue, _]| (id, upvalue.parse().unwrap_or_default()))
    }
}

/// # Safety
/// `state` is the guard's call: the module at 1, the token at 2.
#[allow(clippy::too_many_lines)]
unsafe fn check_module(state: *mut ffi::lua_State) -> Result<c_int> {
    unsafe {
        let mut length = 0usize;
        let data = ffi::lua_tolstring(state, 2, &mut length);
        // The token is a string constant of the importer, which holds it while this runs.
        let site = (!data.is_null())
            .then(|| std::str::from_utf8(std::slice::from_raw_parts(data.cast::<u8>(), length)).ok())
            .flatten()
            .and_then(Site::locate)
            .ok_or_else(|| Error::runtime("__l3i_exports: the summary token is malformed"))?;
        let fail = |what: &str| {
            // Only on failure: the specifier, at any length.
            let mut buffer = vec![0u8; site.specifier.len() / 2];
            let specifier = unhex_into(site.specifier, &mut buffer).map_or("?".into(), String::from_utf8_lossy);
            Error::runtime(format!("{specifier}: {what}; compile the importer again"))
        };
        if ffi::lua_type(state, 1) != ffi::LUA_TTABLE || ffi::lua_getreadonly(state, 1) == 0 {
            return Err(fail("the module is not the frozen export table its summary describes"));
        }
        let needed = c_int::try_from(site.exports + site.edges + site.bound + 16).unwrap_or(c_int::MAX);
        ffi::l3i_checkstack(state, needed, c"checking a module against its summary".as_ptr());

        // Whether this table was already found to match this token.
        ffi::lua_pushlightuserdata(state, std::ptr::from_ref(&MEMO_KEY).cast_mut().cast());
        if ffi::lua_rawget(state, ffi::LUA_REGISTRYINDEX) != ffi::LUA_TTABLE {
            ffi::lua_pop(state, 1);
            ffi::lua_createtable(state, 0, 0);
            ffi::lua_createtable(state, 0, 1);
            ffi::lua_pushstring(state, c"k".as_ptr());
            ffi::lua_setfield(state, -2, c"__mode".as_ptr());
            ffi::lua_setmetatable(state, -2);
            ffi::lua_pushlightuserdata(state, std::ptr::from_ref(&MEMO_KEY).cast_mut().cast());
            ffi::lua_pushvalue(state, -2);
            ffi::lua_rawset(state, ffi::LUA_REGISTRYINDEX);
        }
        let memo = ffi::lua_gettop(state);
        ffi::lua_pushvalue(state, 1);
        ffi::lua_rawget(state, memo);
        let known = ffi::lua_rawequal(state, -1, 2) != 0;
        ffi::lua_pop(state, 1);
        let base = ffi::lua_gettop(state);
        if !known && !site.valid() {
            return Err(Error::runtime("__l3i_exports: the summary token is malformed"));
        }

        if !known {
            for [name, kind, value] in site.constants() {
                push_field(state, 1, name);
                let same = match kind {
                    "n" => {
                        ffi::lua_type(state, -1) == ffi::LUA_TNUMBER
                            && u64::from_str_radix(value, 16)
                                .is_ok_and(|bits| ffi::lua_tonumber(state, -1).to_bits() == bits)
                    }
                    "b" => {
                        ffi::lua_type(state, -1) == ffi::LUA_TBOOLEAN
                            && (ffi::lua_toboolean(state, -1) != 0) == (value == "1")
                    }
                    "s" => {
                        let mut size = 0usize;
                        let at = ffi::lua_tolstring(state, -1, &mut size);
                        ffi::lua_type(state, -1) == ffi::LUA_TSTRING
                            && hex_matches(value, std::slice::from_raw_parts(at.cast::<u8>(), size))
                    }
                    _ => false,
                };
                ffi::lua_settop(state, base);
                if !same {
                    return Err(fail(&format!("the module's constant '{name}' is not the summary's")));
                }
            }
        }

        // The copied functions reached through the module, each at `base + 1 +` its position,
        // then (on a first match only) the helpers reached through them, each verified unless the
        // memo says they were.
        let verify = |id: &str, index: c_int| -> bool {
            let mut hash = 0u64;
            known || (ffi::l3i_function_fingerprint(state, index, &mut hash) != 0 && Some(hash) == site.fingerprint(id))
        };
        for (id, name) in site.exports() {
            push_field(state, 1, name);
            if !verify(id, -1) {
                return Err(fail(&format!("the module's function '{name}' is not the summary's")));
            }
        }
        let export_at = |id: &str| {
            site.exports()
                .position(|(export, _)| export == id)
                .and_then(|k| c_int::try_from(k).ok())
                .map(|k| base + 1 + k)
        };
        // Every function after the first, with its slot: the helpers are found only on a first match.
        let mut others: Vec<c_int> = Vec::new();
        if !known {
            others.extend((1..site.exports).filter_map(|k| c_int::try_from(k).ok()).map(|k| base + 1 + k));
            // Each holder's edges found by binary search, in the token's order; each function
            // placed once.
            let mut edges: Vec<(&str, c_int, &str)> = site.edges().collect();
            edges.sort_by_key(|(id, _, _)| *id);
            let mut slots: Vec<(&str, c_int)> =
                site.exports().zip(base + 1..).map(|((id, _), index)| (id, index)).collect();
            let mut placed: HashSet<&str> = slots.iter().map(|(id, _)| *id).collect();
            let mut at = 0;
            while at < slots.len() {
                let (holder, index) = slots[at];
                let from = edges.partition_point(|(id, _, _)| *id < holder);
                for &(_, upvalue, child) in edges[from..].iter().take_while(|(id, _, _)| *id == holder) {
                    if !placed.insert(child) {
                        continue;
                    }
                    ffi::lua_getupvalue(state, index, upvalue + 1);
                    if !verify(child, -1) {
                        return Err(fail("a function the module's functions call is not the summary's"));
                    }
                    let slot = ffi::lua_gettop(state);
                    slots.push((child, slot));
                    others.push(slot);
                }
                at += 1;
            }
        }

        // Every global path a copy reads, read in the importer's environment and the module's.
        // The importer's differs per instance, so this is checked each time.
        if site.paths > 0 {
            if site.exports == 0 {
                return Err(fail("the summary's paths have no function to read them for"));
            }
            ffi::lua_getfenv(state, base + 1);
            let module_env = ffi::lua_gettop(state);
            let mut ar = std::mem::MaybeUninit::<ffi::lua_Debug>::zeroed();
            if ffi::lua_getinfo(state, 1, c"f".as_ptr(), ar.as_mut_ptr()) == 0 {
                return Err(fail("the importer cannot be found"));
            }
            ffi::lua_getfenv(state, -1);
            let importer_env = ffi::lua_gettop(state);
            for &index in &others {
                ffi::lua_getfenv(state, index);
                let same = ffi::lua_rawequal(state, -1, module_env) != 0;
                ffi::lua_pop(state, 1);
                if !same {
                    return Err(fail("the module's functions run in different environments"));
                }
            }
            for path in site.paths() {
                // `csrc/export_inlining.cpp` copies no function reading a longer path.
                let mut buffer = [0u8; 256];
                let path = unhex_into(path, &mut buffer).ok_or_else(|| fail("the summary token is malformed"))?;
                let same = read_path(state, importer_env, path, false)
                    && read_path(state, module_env, path, false)
                    && crate::sandbox::same_value(state, -1, -2);
                ffi::lua_settop(state, importer_env);
                if !same {
                    return Err(fail(&format!(
                        "'{}' does not read the same, frozen, in the importer as in the module",
                        String::from_utf8_lossy(path)
                    )));
                }
            }
            // Every path reads the same: what they read through stays frozen from now on, for the
            // host too (`Table::set_read_only`, `set_read_only_field` refuse a sealed table), so
            // the copies may rely on it for as long as they live.
            for path in site.paths() {
                let mut buffer = [0u8; 256];
                let path = unhex_into(path, &mut buffer).ok_or_else(|| fail("the summary token is malformed"))?;
                read_path(state, importer_env, path, true);
                read_path(state, module_env, path, true);
                ffi::lua_settop(state, importer_env);
            }
        }
        if !known {
            // The memo skips every later check of this table, so the table must stay as checked:
            // frozen is not enough, since the host can thaw it and replace a function. Pinned, it
            // cannot.
            if !crate::seal::is_sealed_table(state, 1) {
                crate::seal::pin(state, 1);
            }
            // Nor may a debugger set an upvalue a copy took its value from (`set_upvalue`).
            mark_verified(state, (site.exports > 0).then_some(base + 1).into_iter().chain(others.iter().copied()));
            ffi::lua_pushvalue(state, 1);
            ffi::lua_pushvalue(state, 2);
            ffi::lua_rawset(state, memo);
        }

        // The module, then each bound value from its exported function's upvalue.
        ffi::lua_pushvalue(state, 1);
        for (id, upvalue) in site.bound() {
            let Some(index) = export_at(id) else {
                return Err(fail("a value a copy binds has no function to take it from"));
            };
            ffi::lua_getupvalue(state, index, upvalue + 1);
        }
        Ok(c_int::try_from(site.bound + 1).unwrap_or(c_int::MAX))
    }
}

/// Pushes what `path` (names joined by dots) reads in the sealed environment at `env`, and
/// returns true, where the value cannot change: the environment is sealed, and each table the
/// path reads through after it, and each metatable whose `__index` it follows, is frozen. Pushes
/// one value either way. With `pin`, each of those tables is recorded as sealed
/// ([`crate::seal::pin`]), so the host cannot thaw it either.
///
/// # Safety
/// `state` is live inside a protected call with room for four values; `env` is an absolute index.
unsafe fn read_path(state: *mut ffi::lua_State, env: c_int, path: &[u8], pin: bool) -> bool {
    unsafe {
        let top = ffi::lua_gettop(state);
        let stable = crate::seal::is_committed(state, env);
        // A table after the environment's own chain must be frozen; the chain is the seal's.
        let frozen = |step: usize| {
            if step == 0 {
                return true;
            }
            if ffi::lua_getreadonly(state, -1) == 0 {
                return false;
            }
            if pin && !crate::seal::is_sealed_table(state, -1) {
                crate::seal::pin(state, -1);
            }
            true
        };
        ffi::lua_pushvalue(state, env);
        for (step, part) in path.split(|byte| *byte == b'.').enumerate() {
            // Stack: current. Walk its table-valued `__index` chain with raw reads.
            let mut found = false;
            for _ in 0..16 {
                if ffi::lua_type(state, -1) != ffi::LUA_TTABLE || !frozen(step) {
                    break;
                }
                ffi::lua_pushlstring(state, part.as_ptr().cast(), part.len());
                if ffi::lua_rawget(state, -2) != ffi::LUA_TNIL {
                    ffi::lua_remove(state, -2);
                    found = true;
                    break;
                }
                ffi::lua_pop(state, 1);
                if ffi::lua_getmetatable(state, -1) == 0 {
                    ffi::lua_pop(state, 1);
                    ffi::lua_pushnil(state);
                    found = true;
                    break;
                }
                // A metatable that is not frozen could take another `__index`.
                if !frozen(step) {
                    break;
                }
                ffi::lua_rawgetfield(state, -1, c"__index".as_ptr());
                ffi::lua_remove(state, -2);
                ffi::lua_remove(state, -2);
                if ffi::lua_type(state, -1) == ffi::LUA_TNIL {
                    found = true;
                    break;
                }
            }
            if !found {
                ffi::lua_settop(state, top);
                ffi::lua_pushnil(state);
                return false;
            }
        }
        stable
    }
}

#[cfg(test)]
mod tests {
    use super::on_cycles;

    #[test]
    fn cycles_are_found_whole_and_nothing_else() {
        assert_eq!(on_cycles(&[]), Vec::<bool>::new());
        // 0 -> 1 -> 2 -> 0 is a cycle; 3 calls into it and 4 is called by it, neither on it.
        let calls = vec![vec![1], vec![2, 4], vec![0], vec![0], vec![]];
        assert_eq!(on_cycles(&calls), [true, true, true, false, false]);
        // Two cycles joined one way only stay apart: 0 <-> 1 -> 2 <-> 3, and 4 alone.
        let calls = vec![vec![1], vec![0, 2], vec![3], vec![2], vec![]];
        assert_eq!(on_cycles(&calls), [true, true, true, true, false]);
    }

    /// A chain of calls longer than any native stack would hold frames for.
    #[test]
    fn a_long_chain_takes_no_native_stack() {
        let n = 200_000;
        let mut calls: Vec<Vec<usize>> = (0..n).map(|i| if i + 1 < n { vec![i + 1] } else { vec![] }).collect();
        assert!(on_cycles(&calls).iter().all(|on| !on));
        calls[n - 1].push(0);
        assert!(on_cycles(&calls).iter().all(|on| *on));
    }
}
