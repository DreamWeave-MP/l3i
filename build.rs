//! Builds Luau from the `luau/` git submodule (pinned at the 0.750 release), the binder's own C
//! additions (`csrc/extra.cpp`), and, per feature, the C++ shims over
//! Luau's code generator and analysis libraries. Everything is compiled with `cc`, with no
//! network access at build time and nothing outside the package. The compiler must be clang or
//! clang-cl and the link cross-language LTO (`toolchain_policy` below, and the toolchain rule on
//! <https://DreamWeave-MP.github.io/l3i/docs/building/>): the crate does not build with GCC.

// The shared CI runs `-W clippy::pedantic -D warnings`.
#![allow(clippy::doc_markdown)]

use std::env;
use std::path::{Path, PathBuf};

// Max stack slots a C function may use. Luau's default; OpenMW builds with it too, and
// LUA_REGISTRYINDEX in src/raw/ffi.rs is derived from this same number.
const MAX_CSTACK: usize = 8000;

// Luau's default is 128 userdata tags. The binder uses every tag Luau can address: Udata::tag
// is a uint8_t and Luau keeps LUA_UTAG_LIMIT itself for LU_TAG_ITERATOR, so 254 is the ceiling
// and the value OpenMW builds with. l3i owns the Luau build, so it owns this ABI
// choice; src/lib.rs mirrors it as TAG_LIMIT. Hosts may append their own flags through
// LUAU_CXXFLAGS but cannot lower this one.
const TAG_LIMIT: u32 = 254;

// Luau's default is 128 light userdata tags. Hosts keep 0..128; l3i's packed scalars take
// 128..160 (src/packed/carrier.rs): 128 + kind for the fifteen nibble kinds, 144.. for the wide
// kinds. src/raw/ffi.rs mirrors it as LUA_LUTAG_LIMIT and csrc/extra.cpp checks the two agree.
const LIGHT_TAG_LIMIT: u32 = 160;

// Three-component vectors, as OpenMW.
const VECTOR_SIZE: u32 = 3;

/// The Luau value a packed scalar rides in (src/packed/carrier.rs), as one
/// `cfg(l3i_carrier = "...")`. Tagged light userdata only on the architectures where it has been
/// proven to keep all 64 bits (an allowlist, not a pointer-width test: a new 64-bit target boxes
/// until it is added with its tests); boxed userdata everywhere else. `L3I_CARRIER=boxed` runs the
/// boxed carrier on a desktop build for testing. It is an environment variable rather than a
/// feature because the gates build with `--all-features`, which would combine it with `jit`.
fn carrier(jit: bool) -> &'static str {
    println!("cargo:rerun-if-env-changed=L3I_CARRIER");
    println!("cargo:rustc-check-cfg=cfg(l3i_carrier, values(\"light\", \"boxed\"))");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let allowlisted = arch == "x86_64" || arch == "aarch64";
    let carrier = match env::var("L3I_CARRIER").as_deref() {
        Err(_) if allowlisted => "light",
        Err(_) | Ok("boxed") => "boxed",
        Ok("light") => {
            assert!(allowlisted, "L3I_CARRIER=light: the light userdata carrier is not proven on {arch}");
            "light"
        }
        Ok(other) => panic!("L3I_CARRIER={other}: expected light or boxed"),
    };
    // Luau generates native code for x86-64 and AArch64 only, and no lowering hook is written
    // against the boxed carrier: refuse the combination rather than compile one.
    assert!(
        !(jit && carrier == "boxed"),
        "the `jit` feature needs the light userdata carrier; the boxed carrier ({arch}, or L3I_CARRIER=boxed) has no native lowering"
    );
    println!("cargo:rustc-cfg=l3i_carrier=\"{carrier}\"");
    carrier
}

// The Luau release the `luau/` submodule is pinned at. Bumping the submodule means bumping this,
// re-auditing src/raw/ffi.rs against the new headers, and re-checking the flag policy.
const LUAU_VERSION: &str = "0.750";

struct Luau {
    root: PathBuf,
    base: cc::Build,
    /// Every library of this build and its name, in the order it is linked.
    libraries: Vec<(&'static str, cc::Build)>,
}

impl Luau {
    fn dir(&self, component: &str, part: &str) -> PathBuf {
        self.root.join(component).join(part)
    }

    /// Adds one Luau component library: its own include and source directories plus `extra`
    /// include directories, compiled with the shared base configuration.
    fn library(&mut self, name: &'static str, component: &str, extra_includes: &[PathBuf], defines: &[(&str, &str)]) {
        let mut build = self.base.clone();
        build.include(self.dir(component, "include"));
        for include in extra_includes {
            build.include(include);
        }
        for (key, value) in defines {
            build.define(key, Some(*value));
        }
        if component == "Analysis" {
            // TableLiteralInference.cpp calls std::abs without including <cmath>, which Apple's
            // libc++ no longer pulls in through other headers; the submodule stays untouched.
            if build.get_compiler().is_like_msvc() {
                build.flag("/FIcmath");
            } else {
                build.flag("-include").flag("cmath");
            }
        }
        for source in sources(&self.dir(component, "src")) {
            build.file(source);
        }
        self.libraries.push((name, build));
    }

    /// Compiles every library at once, then archives them one by one, which is when cc prints each one's
    /// link line. One library after another left most cores idle at the end of each. cc takes its jobs from
    /// Cargo's jobserver, except for a library of one file, so the shims can run up to three compilers more
    /// than Cargo allows.
    fn compile(&self) {
        let compiled: Vec<Result<Vec<PathBuf>, cc::Error>> = std::thread::scope(|scope| {
            let compiling: Vec<_> =
                self.libraries.iter().map(|(_, build)| scope.spawn(|| build.try_compile_intermediates())).collect();
            compiling
                .into_iter()
                .map(|library| library.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
                .collect()
        });
        // Only now that every compiler has finished: one left running would write its object into the next build.
        let objects: Vec<Vec<PathBuf>> = compiled
            .into_iter()
            .zip(&self.libraries)
            .map(|(objects, (name, _))| objects.unwrap_or_else(|error| panic!("cannot compile {name}: {error}")))
            .collect();
        for ((name, _), objects) in self.libraries.iter().zip(&objects) {
            let mut archive = self.base.clone();
            archive.objects(objects).compile(name);
            // The archive has a copy, and cc never reuses an object.
            for object in objects {
                let _ = std::fs::remove_file(object);
            }
        }
    }
}

/// Every `.cpp` under `dir`, sorted for reproducible archives.
fn sources(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", dir.display()))
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "cpp"))
        .collect();
    files.sort();
    files
}

/// Reruns this script when a file of `csrc/` that it compiles changes. The C++ suites are built by hand, so a
/// change to one of those rebuilds nothing.
fn watch_csrc() {
    for entry in std::fs::read_dir("csrc").expect("csrc").flatten() {
        let path = entry.path();
        if !path.to_string_lossy().ends_with("_test.cpp") {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

// A build script is one linear recipe; splitting it into functions would only scatter the order.
#[allow(clippy::too_many_lines)]
fn main() {
    println!("cargo:rerun-if-env-changed=LUAU_CXXFLAGS");
    println!("cargo:rustc-check-cfg=cfg(l3i_compare)");
    println!("cargo:rustc-check-cfg=cfg(l3i_matrix)");
    println!("cargo:rerun-if-changed=luau");
    watch_csrc();
    println!("cargo:rustc-env=L3I_TAG_LIMIT={TAG_LIMIT}");

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("luau");
    assert!(
        root.join("VM/include/lua.h").is_file(),
        "the Luau submodule is not checked out; run `git submodule update --init` in {}",
        root.parent().unwrap().display()
    );
    println!("cargo:rustc-env=LUAU_VERSION={LUAU_VERSION}");

    let target = env::var("TARGET").unwrap_or_default();
    // Luau's internal assertions follow Rust's debug assertions, not the debuginfo setting: a
    // release build with symbols (what gets profiled) must not carry an asserting VM.
    let debug = env::var_os("CARGO_CFG_DEBUG_ASSERTIONS").is_some();
    let jit = env::var_os("CARGO_FEATURE_JIT").is_some();
    let analysis = env::var_os("CARGO_FEATURE_ANALYSIS").is_some();
    let syntax = env::var_os("CARGO_FEATURE_SYNTAX").is_some();
    carrier(jit);
    // For a check, Clippy or rustdoc, which never link: everything the Rust side reads, and no C++.
    println!("cargo:rerun-if-env-changed=L3I_CHECK_ONLY");
    if env::var("L3I_CHECK_ONLY").is_ok_and(|value| value == "1") {
        println!("cargo:rustc-check-cfg=cfg(l3i_verified_toolchain)");
        println!("cargo:warning=L3I_CHECK_ONLY is set: l3i is built without Luau, and nothing can link it");
        if jit {
            generate_ir_enums(&root.join("CodeGen/include"));
        }
        return;
    }
    if env::var_os("CARGO_FEATURE_AUDIO").is_some() {
        build_opus(&target, debug);
    }

    let mut base = cc::Build::new();
    base.cpp(true).std("c++17").warnings(false);
    toolchain_policy(&mut base);
    base.define("LUAI_MAXCSTACK", Some(MAX_CSTACK.to_string().as_str()));
    base.define("LUA_VECTOR_SIZE", Some(VECTOR_SIZE.to_string().as_str()));
    base.define("LUA_UTAG_LIMIT", Some(TAG_LIMIT.to_string().as_str()));
    base.define("LUA_LUTAG_LIMIT", Some(LIGHT_TAG_LIMIT.to_string().as_str()));
    base.define("LUA_API", Some("extern \"C\""));
    base.define("LUALIB_API", Some("extern \"C\""));
    if debug {
        // Luau's internal api_check assertions, as OpenMW's debug builds have them.
        base.define("LUAU_ENABLE_ASSERT", None);
    } else {
        // Luau enables its assertions whenever NDEBUG is undefined (Luau/Common.h), and cc never
        // defines it: without this a release VM traps on every failed api_check.
        base.define("NDEBUG", None);
        // Lets the compiler lower sqrt() to one instruction.
        base.flag_if_supported("-fno-math-errno");
    }
    if target.ends_with("emscripten") {
        // cc adds -fno-exceptions for wasm32; Luau needs exceptions, in the ABI Rust uses.
        base.flag_if_supported("-fexceptions");
        base.flag_if_supported("-fwasm-exceptions");
    }
    if env::var("OPT_LEVEL").as_deref() == Ok("0") {
        // Luau's assertions stay on in debug builds, whatever the C++ is optimized at.
        if target.ends_with("emscripten") {
            // A page cannot raise the engine's stack, and unoptimized wasm frames take several times
            // the room of optimized ones: Luau's own recursion limits only fit in it optimized
            // (benches/wasm-stack.md).
            base.opt_level(2);
        } else {
            // The tests spend much of their time in Luau: they run in two thirds of the time they take
            // with it unoptimized, and it compiles about as fast. -O2 gains nothing more.
            base.opt_level(1);
        }
    }
    if target.ends_with("-msvc") {
        // cc passes no /EH flag, and clang-cl refuses try and throw without one (cl only warns).
        // Luau raises errors as C++ exceptions, out of its extern "C" API too, so /EHs without
        // the c that would let the compiler assume extern "C" functions never throw.
        base.flag("/EHs");
    }
    if let Ok(extra) = env::var("LUAU_CXXFLAGS") {
        assert!(
            !extra.contains("LUA_UTAG_LIMIT"),
            "LUA_UTAG_LIMIT is fixed at {TAG_LIMIT} by l3i; remove it from LUAU_CXXFLAGS"
        );
        assert!(
            !extra.contains("LUA_LUTAG_LIMIT"),
            "LUA_LUTAG_LIMIT is fixed at {LIGHT_TAG_LIMIT} by l3i; remove it from LUAU_CXXFLAGS"
        );
        for flag in extra.split_whitespace() {
            base.flag(flag);
        }
    }
    base.include(root.join("Common/include"));

    let mut luau = Luau { root: root.clone(), base, libraries: Vec::new() };
    let vm_include = luau.dir("VM", "include");
    let vm_src = luau.dir("VM", "src");
    let ast_include = luau.dir("Ast", "include");
    let bytecode_include = luau.dir("Bytecode", "include");
    let compiler_include = luau.dir("Compiler", "include");
    let config_include = luau.dir("Config", "include");
    let codegen_include = luau.dir("CodeGen", "include");

    luau.library("luaucommon", "Common", &[], &[]);
    luau.library("luauast", "Ast", &[], &[]);
    luau.library("luaubytecode", "Bytecode", &[], &[]);
    luau.library(
        "luauinliner",
        "Inliner",
        &[bytecode_include.clone(), luau.dir("Bytecode", "src"), vm_include.clone(), vm_src.clone()],
        &[("LUAJITINLINER_API", "extern \"C\"")],
    );
    luau.library(
        "luaucompiler",
        "Compiler",
        &[bytecode_include.clone(), ast_include.clone()],
        &[("LUACODE_API", "extern \"C\"")],
    );
    luau.library("luauconfig", "Config", &[ast_include.clone(), compiler_include.clone(), vm_include.clone()], &[]);
    luau.library(
        "luaurequire",
        "Require",
        &[ast_include.clone(), config_include.clone(), vm_include.clone()],
        &[("LUAREQUIRE_API", "extern \"C\"")],
    );
    luau.library("luauvm", "VM", &[], &[]);

    // The binder's own additions to the C API.
    let mut extra = luau.base.clone();
    extra
        .include(&vm_include)
        .include(&vm_src)
        .include(&ast_include)
        .include(&bytecode_include)
        .include(&compiler_include)
        .file("csrc/extra.cpp")
        .file("csrc/bytecode.cpp")
        .file("csrc/export_inlining.cpp")
        .file("csrc/source_locations.cpp");
    luau.libraries.push(("l3iextra", extra));

    if jit {
        assert!(!target.ends_with("emscripten"), "native code generation (jit) is not supported on emscripten");
        luau.library(
            "luaucodegen",
            "CodeGen",
            &[vm_include.clone(), vm_src.clone()],
            &[("LUACODEGEN_API", "extern \"C\"")],
        );
        let mut shim = luau.base.clone();
        shim.include(&codegen_include).include(&vm_include).include(&vm_src).file("csrc/codegen.cpp");
        luau.libraries.push(("l3icodegen", shim));
        generate_ir_enums(&codegen_include);
    }

    if syntax {
        // `@dream/luau`: the parser is the Ast library every build already has; the shim builds
        // its tree with the VM's API.
        let mut shim = luau.base.clone();
        shim.include(&ast_include).include(&vm_include).include(&vm_src).file("csrc/syntax.cpp");
        luau.libraries.push(("l3isyntax", shim));
    }

    if analysis {
        // Analysis runs user-defined type functions on a Luau VM, so it sees the VM, bytecode,
        // and compiler headers too.
        luau.library(
            "luauanalysis",
            "Analysis",
            &[
                ast_include.clone(),
                config_include.clone(),
                compiler_include.clone(),
                bytecode_include.clone(),
                vm_include.clone(),
            ],
            &[],
        );
        let mut shim = luau.base.clone();
        shim.include(luau.dir("Analysis", "include"))
            .include(&ast_include)
            .include(&config_include)
            .include(&compiler_include)
            .include(&bytecode_include)
            .include(&vm_include)
            .file("csrc/analysis.cpp");
        luau.libraries.push(("l3ianalysis", shim));
    }

    // L3i-owned surface syntax is deliberately separate from Luau and from the other shims.
    // Keep this archive last: both Rust compilation and the optional Analysis shim consume it.
    let mut surface = luau.base.clone();
    surface
        .include(&ast_include)
        .file("csrc/surface_constructs.cpp")
        .file("csrc/surface_frontend.cpp")
        .file("csrc/surface_syntax.cpp")
        .file("csrc/source_map.cpp");
    luau.libraries.push(("l3isurface", surface));
    luau.compile();
}

/// libopus for `@dream/audio`, from the `opus` submodule: the reference decoder in its float
/// build, under the same toolchain rule as Luau. The sources are the ones libopus's own makefile
/// fragments list, so a submodule bump needs no edit here. The encoder comes along (the
/// fragments don't separate it) and the linker drops it, since nothing calls it.
fn build_opus(target: &str, debug: bool) {
    println!("cargo:rerun-if-changed=opus");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("opus");
    assert!(
        root.join("include/opus.h").is_file(),
        "the libopus submodule is not checked out; run `git submodule update --init` in {}",
        root.parent().unwrap().display()
    );
    let mut build = cc::Build::new();
    build.warnings(false);
    toolchain_policy(&mut build);
    for include in ["include", "celt", "silk", "silk/float"] {
        build.include(root.join(include));
    }
    build.define("OPUS_BUILD", None).define("HAVE_LRINTF", None).define("USE_ALLOCA", None);
    if !target.contains("windows") {
        build.define("HAVE_ALLOCA_H", None);
    }
    if !debug {
        build.define("NDEBUG", None);
    }
    for (fragment, lists) in [
        ("celt_sources.mk", &["CELT_SOURCES"][..]),
        ("silk_sources.mk", &["SILK_SOURCES", "SILK_SOURCES_FLOAT"][..]),
        ("opus_sources.mk", &["OPUS_SOURCES", "OPUS_SOURCES_FLOAT"][..]),
    ] {
        let text = std::fs::read_to_string(root.join(fragment))
            .unwrap_or_else(|error| panic!("cannot read opus/{fragment}: {error}"));
        for list in lists {
            let files = make_list(&text, list);
            assert!(!files.is_empty(), "opus/{fragment} has no {list}");
            for file in files {
                build.file(root.join(file));
            }
        }
    }
    build.compile("l3iopus");
}

/// The words of `NAME = a \ b \ c` in a makefile fragment: the assignment and its continued
/// lines.
fn make_list<'a>(text: &'a str, name: &str) -> Vec<&'a str> {
    let mut words = Vec::new();
    let mut lines = text.lines().skip_while(|line| line.split_whitespace().next() != Some(name));
    let Some(first) = lines.next() else { return words };
    let mut line = first.split_once('=').map_or("", |(_, rest)| rest);
    loop {
        let continued = line.trim_end().ends_with('\\');
        words.extend(line.split_whitespace().filter(|word| *word != "\\"));
        if !continued {
            return words;
        }
        let Some(next) = lines.next() else { return words };
        line = next;
    }
}

/// Parses the `enum class` bodies the Rust IR layer mirrors and writes them to `OUT_DIR`.
/// Enforces the verified toolchain: clang for the C++ side, cross-language thin LTO, and an LLVM
/// major shared by clang and rustc. The toolchain campaign on the performance page
/// (<https://DreamWeave-MP.github.io/l3i/docs/performance/#the-toolchain-campaign>) holds the
/// measurements: the binder's hot paths
/// run 8 to 15 percent faster than under GCC only when the Rust thunks and Luau's API inline into
/// each other, and the same configuration also has the shortest clean build. Plain clang is
/// slower than GCC at runtime, so the LTO half is not optional. `L3I_UNVERIFIED_TOOLCHAIN=1`
/// downgrades the refusal to a warning for hosts that cannot meet the requirement; docs.rs
/// (which sets `DOCS_RS`) gets the same treatment, since it only renders documentation and
/// cannot be given a linker configuration.
fn toolchain_policy(base: &mut cc::Build) {
    println!("cargo:rerun-if-env-changed=L3I_UNVERIFIED_TOOLCHAIN");
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");
    println!("cargo:rustc-check-cfg=cfg(l3i_verified_toolchain)");
    let compiler = base.get_compiler();
    let rustflags = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default().replace('\u{1f}', " ");
    // Apple targets cannot take -Clinker-plugin-lto: rustc hands the linker GNU `-plugin-opt`
    // arguments that ld64.lld rejects. There the policy is clang, lld, and matching LLVM majors,
    // without the cross-language half (vetted in dream-ini's CI); the C++ side is built as plain
    // objects so the link never depends on bitcode support.
    let apple = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos" || os == "ios");
    let plugin_lto = apple || rustflags.contains("linker-plugin-lto");
    // The linker must consume LLVM bitcode: clang driving lld (GNU and Apple targets), or
    // lld-link itself (MSVC targets, where clang-cl compiles and rustc links with lld-link).
    let linker = rustflag_value(&rustflags, "linker")
        .and_then(|linker| Path::new(linker).file_stem())
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let linker_is_clang = linker.starts_with("clang");
    let linker_is_lld_link = linker == "lld-link";
    let uses_lld = linker_is_lld_link || rustflags.contains("-fuse-ld=lld");

    // clang-cl is clang with the MSVC driver, which is what the MSVC targets use to compile.
    let compiler_is_clang = compiler.is_like_clang() || compiler.is_like_clang_cl();
    let problem = if !compiler_is_clang {
        Some(format!("the C++ compiler is `{}`, not clang or clang-cl", compiler.path().display()))
    } else if !plugin_lto {
        Some("RUSTFLAGS lacks -Clinker-plugin-lto".to_string())
    } else if !(linker_is_clang || linker_is_lld_link) {
        Some("RUSTFLAGS lacks -Clinker=clang (or -Clinker=lld-link on MSVC targets); the final link must consume LLVM bitcode".to_string())
    } else if !uses_lld {
        Some("RUSTFLAGS lacks -Clink-arg=-fuse-ld=lld (ld.bfd cannot consume the LTO bitcode)".to_string())
    } else {
        match (llvm_major_of_clang(&compiler), llvm_major_of_rustc()) {
            (Some(clang), Some(rustc)) if clang == rustc => None,
            (Some(clang), Some(rustc)) => Some(format!(
                "clang is LLVM {clang} but rustc is LLVM {rustc}; cross-language LTO needs the same major"
            )),
            (None, _) => Some(format!("`{} --version` did not report an LLVM version", compiler.path().display())),
            (_, None) => Some("`rustc -vV` did not report an LLVM version".to_string()),
        }
    };

    if problem.is_none() {
        // `l3i::VERIFIED_TOOLCHAIN`: what a host checks before it trusts a measurement.
        println!("cargo:rustc-cfg=l3i_verified_toolchain");
    }
    match problem {
        None if apple => {}
        None => {
            // Bitcode objects, so the linker's LTO sees Luau and the Rust thunks as one module.
            base.flag("-flto=thin");
            thinlto_cache();
        }
        Some(problem) if env::var_os("DOCS_RS").is_some() => {
            println!(
                "cargo:warning=l3i is building for docs.rs with an unverified toolchain ({problem}); documentation only"
            );
        }
        Some(problem) if env::var_os("L3I_UNVERIFIED_TOOLCHAIN").is_some() => {
            println!(
                "cargo:warning=l3i is building with an unverified toolchain ({problem}); expect slower binder hot paths, see https://DreamWeave-MP.github.io/l3i/docs/building/"
            );
        }
        Some(problem) => panic!(
            "l3i builds only with the verified toolchain ({problem}).\n\
             Required: clang++ as the C++ compiler (CXX=clang++), lld, and RUSTFLAGS containing\n\
             `-Clinker-plugin-lto -Clinker=clang -Clink-arg=-fuse-ld=lld` (without the plugin flag on\n\
             Apple targets, where ld64.lld rejects it), with clang and rustc on the same LLVM major. This repository's .cargo/config.toml sets them; a dependent crate adds the\n\
             same lines to its own .cargo/config.toml. Set L3I_UNVERIFIED_TOOLCHAIN=1 to build anyway\n\
             with a warning. https://DreamWeave-MP.github.io/l3i/docs/building/ has the rule and the\n\
             measurements behind it."
        ),
    }
}

/// Keeps the native code each ThinLTO module compiles to, so a link only recompiles the modules an
/// edit changed: about 24 seconds becomes about 4 for a one-file change to a test. The output is
/// the same machine code. These link arguments reach only this package's own binaries, tests and
/// benches. Linux only, where it has been measured; the cache sits with the profile's other output
/// and is capped, since every changed build adds to it.
fn thinlto_cache() {
    if env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "linux")
        // `OUT_DIR` is under the profile's `build/`, at a depth that depends on Cargo's version.
        && let Some(profile) = env::var_os("OUT_DIR")
            .as_deref()
            .map(Path::new)
            .and_then(|out| out.ancestors().find(|directory| directory.ends_with("build")))
            .and_then(Path::parent)
    {
        println!("cargo:rustc-link-arg=-Wl,--thinlto-cache-dir={}", profile.join("thinlto-cache").display());
        println!("cargo:rustc-link-arg=-Wl,--thinlto-cache-policy=cache_size_bytes=2g");
    }
}

/// The value of `-C<name>=<value>` (or `-C <name>=<value>`) in space-separated rustflags.
/// Unrelated flags (`-Dwarnings`, `--cfg ...`) are skipped, not treated as the end.
fn rustflag_value<'a>(rustflags: &'a str, name: &str) -> Option<&'a str> {
    let mut words = rustflags.split_whitespace();
    while let Some(word) = words.next() {
        let option = if word == "-C" {
            match words.next() {
                Some(option) => option,
                None => break,
            }
        } else if let Some(option) = word.strip_prefix("-C") {
            option
        } else {
            continue;
        };
        if let Some(value) = option.strip_prefix(name).and_then(|rest| rest.strip_prefix('=')) {
            return Some(value);
        }
    }
    None
}

/// The LLVM major of the C++ compiler, from `clang++ --version`.
fn llvm_major_of_clang(compiler: &cc::Tool) -> Option<u32> {
    let output = compiler.to_command().arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let after = text.split("clang version ").nth(1)?;
    after.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

/// The LLVM major rustc was built against, from `rustc -vV`.
fn llvm_major_of_rustc() -> Option<u32> {
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let output = std::process::Command::new(rustc).arg("-vV").output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let after = text.split("LLVM version: ").nth(1)?;
    after.split('.').next()?.trim().parse().ok()
}

fn generate_ir_enums(codegen_include: &Path) {
    let ir_data = std::fs::read_to_string(codegen_include.join("Luau/IrData.h")).expect("IrData.h");
    let options = std::fs::read_to_string(codegen_include.join("Luau/CodeGenOptions.h")).expect("CodeGenOptions.h");
    let mut out = String::new();
    out.push_str(&mirror_enum(&ir_data, "IrCmd", "u8", "IrCmd"));
    out.push_str(&mirror_enum(&ir_data, "IrCondition", "u8", "IrCondition"));
    out.push_str(&mirror_enum(&ir_data, "IrBlockKind", "u8", "IrBlockKind"));
    out.push_str(&mirror_enum(&options, "HostMetamethod", "i32", "HostMetamethod"));
    let path = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("ir_enums.rs");
    std::fs::write(&path, out).expect("write ir_enums.rs");
}

/// Mirrors `enum class <name> ... { A, B, ... }` as a Rust `#[repr]` enum with the same order
/// and values (implicit consecutive numbering; Luau's IR enums use no explicit values).
fn mirror_enum(header: &str, name: &str, repr: &str, rust_name: &str) -> String {
    let start = header.find(&format!("enum class {name}")).unwrap_or_else(|| panic!("{name} not found"));
    let body_start = header[start..].find('{').unwrap() + start + 1;
    let body_end = header[body_start..].find("};").unwrap() + body_start;
    let body = &header[body_start..body_end];
    let mut variants = Vec::new();
    for raw_line in body.lines() {
        let line = raw_line.split("//").next().unwrap().trim().trim_end_matches(',').trim();
        if line.is_empty() {
            continue;
        }
        assert!(!line.contains('='), "{name}::{line} has an explicit value; extend the mirror");
        variants.push(line.to_owned());
    }
    let mut out = format!(
        "/// Mirror of Luau's `Luau::CodeGen::{name}` for this exact Luau build, generated by build.rs.\n\
         #[allow(non_camel_case_types, clippy::upper_case_acronyms)]\n\
         #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]\n#[repr({repr})]\npub enum {rust_name} {{\n"
    );
    for (index, variant) in variants.iter().enumerate() {
        use std::fmt::Write;
        writeln!(out, "    {variant} = {index},").expect("writing to a String cannot fail");
    }
    out.push_str("}\n\n");
    out
}
