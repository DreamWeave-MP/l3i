// This file is part of l3i and is licensed under MIT OR Apache-2.0.
#include "Luau/BytecodeBuilder.h"
#include "Luau/Compiler.h"
#include "Luau/Parser.h"
#include "export_inlining.h"
#include "luacode.h"
#include "source_locations.h"
#include "surface_syntax.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace
{
class Positions
{
public:
    explicit Positions(std::string_view text)
    {
        for (size_t i = 0; i < text.size(); ++i)
            if (text[i] == '\n') starts.push_back(i + 1);
    }
    Luau::Position at(size_t offset) const
    {
        const size_t line = size_t(std::upper_bound(starts.begin(), starts.end(), offset) - starts.begin()) - 1;
        return Luau::Position(unsigned(line), unsigned(offset - starts[line]));
    }

private:
    std::vector<size_t> starts{0};
};

// The binary expressions at the wanted places, in one walk.
struct BinariesAt final : Luau::AstVisitor
{
    std::unordered_map<uint64_t, std::pair<Luau::Position, Luau::AstExprBinary*>> wanted; // By begin; the end.
    static uint64_t key(Luau::Position position) { return uint64_t(position.line) << 32 | position.column; }
    bool visit(Luau::AstExprBinary* node) override
    {
        const auto it = wanted.find(key(node->location.begin));
        if (it != wanted.end() && node->location.end == it->second.first) it->second.second = node;
        return true;
    }
};

// The compile lowering and Luau's parse of it.

struct Parsed
{
    L3i::Surface::LoweredSource lowered;
    Luau::ParseResult result;
};

// The compile-path lowering. A recognized pipeline whose filter compares the binding against
// an identifier is lowered as a data operation when the source seems to declare that name. The
// parse then tells whether the identifier is a local (or upvalue) declared outside the
// comprehension, in which case reading it once is indistinguishable from reading it per element.
// Where the guess was wrong the source is lowered and parsed again with what the parse said:
// globals, and anything it cannot resolve, keep the scalar loop. Not parsed with structural errors.
Parsed lowerForCompile(std::string_view source, bool estimated, Luau::AstNameTable& names, Luau::Allocator& allocator, const L3i::Surface::Bindings& bindings,
    bool constructs = false)
{
    Parsed parsed;
    const auto lower = [&](const std::vector<size_t>& locals) {
        parsed.lowered = L3i::Surface::lower(source, false, true, {}, true, locals, estimated, constructs, bindings);
        if (constructs && !parsed.lowered.constructs) return; // There are none: nothing was lowered.
        if (parsed.lowered.document.errors.empty())
            parsed.result = Luau::Parser::parse(parsed.lowered.source.data(), parsed.lowered.source.size(), names, allocator);
    };
    lower(L3i::Surface::assumeLocalFilters);
    const auto& lowered = parsed.lowered;
    if (lowered.pendingLocalFilters.empty() || !lowered.document.errors.empty())
        return parsed;
    std::vector<size_t> verified;
    if (parsed.result.root && parsed.result.errors.empty())
    {
        const Positions positions(lowered.source);
        std::unordered_map<size_t, const L3i::Surface::ComprehensionSite*> sites;
        for (const auto& site : lowered.sites) sites.emplace(site.comprehension, &site);
        BinariesAt binaries;
        // A reduction's threshold sits in its filter clause; any/all compare in the projection.
        const auto range = [](const L3i::Surface::ComprehensionSite& site) {
            return site.clauses.size() >= 2 ? site.clauses[1].expression : site.projection;
        };
        for (const size_t index : lowered.pendingLocalFilters)
            if (const auto site = sites.find(index); site != sites.end())
                binaries.wanted.insert_or_assign(BinariesAt::key(positions.at(range(*site->second).begin)),
                    std::pair<Luau::Position, Luau::AstExprBinary*>(positions.at(range(*site->second).end), nullptr));
        parsed.result.root->visit(&binaries);
        for (const size_t index : lowered.pendingLocalFilters)
        {
            const auto site = sites.find(index);
            if (site == sites.end()) continue;
            const auto* binary = binaries.wanted.find(BinariesAt::key(positions.at(range(*site->second).begin)))->second.second;
            if (!binary) continue;
            // Declared before the generated call begins: an outer local, not a loop binding. One
            // side of a scaling is that binding, declared after it; a comparison's name is on the right.
            const Luau::Position call = positions.at(site->second->call.begin);
            const auto outer = [&](const Luau::AstExpr* side) {
                const auto* local = side->as<Luau::AstExprLocal>();
                return local && local->local->location.begin < call;
            };
            if (outer(binary->right) || (binary->op == Luau::AstExprBinary::Mul && outer(binary->left)))
                verified.push_back(index);
        }
    }
    if (verified != lowered.assumedLocalFilters)
        lower(verified);
    return parsed;
}

void throwStructural(const L3i::Surface::LoweredSource& lowered, std::string_view source)
{
    if (lowered.document.errors.empty())
        return;
    const auto& error = lowered.document.errors.front();
    Luau::Position begin(0, 0), end(0, 0);
    for (size_t i = 0; i < error.range.end; ++i)
    {
        if (i == error.range.begin)
            begin = end;
        if (source[i] == '\n')
            end = Luau::Position(end.line + 1, 0);
        else
            ++end.column;
    }
    if (error.range.empty())
        begin = end;
    throw Luau::ParseError(Luau::Location(begin, end), error.message);
}

Parsed parseForCompile(std::string_view source, Luau::AstNameTable& names, Luau::Allocator& allocator, const L3i::Surface::Bindings& bindings = {})
{
    if (L3i::Surface::surelyConstructs(source))
    {
        Parsed sure = lowerForCompile(source, false, names, allocator, bindings, true);
        throwStructural(sure.lowered, source);
        return sure;
    }
    // One parse when it confirms the frontend's record pattern boundaries; otherwise the boundaries
    // are located and it is parsed again.
    Parsed parsed = lowerForCompile(source, true, names, allocator, bindings);

    // Not stock Luau with the older constructs: perhaps with the ones that only then exist.
    if ((!parsed.lowered.document.errors.empty() || !parsed.result.errors.empty()) && L3i::Surface::mayHaveConstructs(source))
        if (Parsed other = lowerForCompile(source, false, names, allocator, bindings, true); other.lowered.constructs)
        {
            throwStructural(other.lowered, source);
            return other;
        }
    throwStructural(parsed.lowered, source);
    if (L3i::Surface::boundariesHold(parsed.lowered, parsed.result))
        return parsed;
    parsed = lowerForCompile(source, false, names, allocator, bindings);
    throwStructural(parsed.lowered, source);
    return parsed;
}

// Renames every annotation that names a packed scalar kind (src/packed/carrier.rs) to `any`,
// between the parse and the compile. Luau's compiler takes a type name it does not know for a
// userdata, and a native function's entry guard then refuses the light userdata a packed scalar
// is, on every call: correct results at interpreter speed. Only the name changes, never a
// location, so line info and source maps are untouched; analysis parses on its own and never
// sees this. The compiler's own rules decide what is left alone: a prefixed name (`mod.Color`),
// a name a type alias in an enclosing block binds (`type Color = { r: number }`; every alias in a
// block covers the whole block, as the compiler's do), and a generic parameter in scope. Erasing
// to `any` is never wrong at run time; it only gives up a type the compiler would have used.
class ErasePackedTypes final : public Luau::AstVisitor
{
public:
    ErasePackedTypes(Luau::AstNameTable& names, const char* const* erased)
    {
        for (; erased && *erased; ++erased)
        {
            // A name the parse never interned appears nowhere in this source.
            Luau::AstName name = names.get(*erased);
            if (name.value)
                targets.push_back(name);
        }
        if (!targets.empty())
            any = names.getOrAdd("any");
    }

    bool active() const
    {
        return !targets.empty();
    }

    bool visit(Luau::AstStatBlock* block) override
    {
        size_t mark = bound.size();
        for (Luau::AstStat* stat : block->body)
        {
            if (auto alias = stat->as<Luau::AstStatTypeAlias>())
                bound.push_back(alias->name);
            else if (auto function = stat->as<Luau::AstStatTypeFunction>())
                bound.push_back(function->name);
        }
        for (Luau::AstStat* stat : block->body)
            stat->visit(this);
        bound.resize(mark);
        return false;
    }

    bool visit(Luau::AstExprFunction* function) override
    {
        size_t mark = bindGenerics(function->generics, function->genericPacks);
        for (Luau::AstLocal* arg : function->args)
            if (arg->annotation)
                arg->annotation->visit(this);
        if (function->varargAnnotation)
            function->varargAnnotation->visit(this);
        if (function->returnAnnotation)
            function->returnAnnotation->visit(this);
        function->body->visit(this);
        bound.resize(mark);
        return false;
    }

    bool visit(Luau::AstStatTypeAlias* alias) override
    {
        size_t mark = bindGenerics(alias->generics, alias->genericPacks);
        alias->type->visit(this);
        bound.resize(mark);
        return false;
    }

    bool visit(Luau::AstTypeFunction* function) override
    {
        size_t mark = bindGenerics(function->generics, function->genericPacks);
        for (Luau::AstType* arg : function->argTypes.types)
            arg->visit(this);
        if (function->argTypes.tailType)
            function->argTypes.tailType->visit(this);
        if (function->returnTypes)
            function->returnTypes->visit(this);
        bound.resize(mark);
        return false;
    }

    // AstVisitor skips type annotations by default; this pass is about nothing else, so it walks
    // every type and type pack: unions (`Color?`), tables, groups, function types, packs.
    bool visit(Luau::AstType*) override
    {
        return true;
    }

    bool visit(Luau::AstTypePack*) override
    {
        return true;
    }

    bool visit(Luau::AstTypeReference* reference) override
    {
        if (!reference->prefix && isTarget(reference->name) && !isBound(reference->name))
            reference->name = any;
        return true;
    }

private:
    std::vector<Luau::AstName> targets;
    std::vector<Luau::AstName> bound;
    Luau::AstName any;

    size_t bindGenerics(const Luau::AstArray<Luau::AstGenericType*>& generics, const Luau::AstArray<Luau::AstGenericTypePack*>& packs)
    {
        size_t mark = bound.size();
        for (Luau::AstGenericType* generic : generics)
            bound.push_back(generic->name);
        for (Luau::AstGenericTypePack* pack : packs)
            bound.push_back(pack->name);
        return mark;
    }

    bool isTarget(Luau::AstName name) const
    {
        return std::find(targets.begin(), targets.end(), name) != targets.end();
    }

    bool isBound(Luau::AstName name) const
    {
        return std::find(bound.begin(), bound.end(), name) != bound.end();
    }
};

// #30's lint, run on the erased tree: a parameter of a native function (a `--!native` module, or
// `@native`) whose annotation Luau's compiler still types as a plain userdata. Its entry guard
// refuses a packed scalar on every call, so the function returns the right answer at interpreter
// speed. After the erasure that happens only for a name the compile does not know: a packed kind
// missing from the erasure list, or a misspelt type. Classification mirrors `getType` in
// luau/Compiler/src/Types.cpp; `known` names a host's own userdata types, whose guard is right.
class NativeAnnotationLint final : public Luau::AstVisitor
{
public:
    struct Warning
    {
        Luau::Location location;
        std::string parameter;
        std::string type;
    };

    NativeAnnotationLint(Luau::AstNameTable& names, bool moduleNative, const lua_CompileOptions* options, const char* const* known)
        : moduleNative(moduleNative)
    {
        auto add = [&](const char* name)
        {
            Luau::AstName interned = names.get(name);
            if (interned.value)
                knownNames.push_back(interned);
        };
        for (; known && *known; ++known)
            add(*known);
        if (options && options->userdataTypes)
            for (const char* const* type = options->userdataTypes; *type; ++type)
                add(*type);
        if (options && options->vectorType)
            vectorName = names.get(options->vectorType);
    }

    std::vector<Warning> warnings;

    bool visit(Luau::AstStatBlock* block) override
    {
        size_t mark = aliases.size();
        for (Luau::AstStat* stat : block->body)
            if (auto alias = stat->as<Luau::AstStatTypeAlias>())
                aliases.push_back(alias);
        for (Luau::AstStat* stat : block->body)
            stat->visit(this);
        aliases.resize(mark);
        return false;
    }

    bool visit(Luau::AstExprFunction* function) override
    {
        if (moduleNative || function->hasNativeAttribute())
            for (Luau::AstLocal* arg : function->args)
            {
                if (!arg->annotation)
                    continue;
                Luau::AstName offending;
                if ((classify(arg->annotation, function->generics, offending) & ~kOptional) == kUserdata && offending.value)
                    warnings.push_back({arg->location, arg->name.value, offending.value});
            }
        function->body->visit(this);
        return false;
    }

private:
    // LuauBytecodeType's numbers for what matters here; `kKnown` stands for a tagged or declared
    // userdata, which the guard is right to expect.
    static constexpr int kNil = 0, kBoolean = 1, kNumber = 2, kString = 3, kTable = 4, kFunction = 5, kThread = 6, kUserdata = 7,
                         kVector = 8, kBuffer = 9, kAny = 15, kKnown = 64, kOptional = 128, kInvalid = 256;

    bool moduleNative;
    std::vector<Luau::AstName> knownNames;
    Luau::AstName vectorName;
    std::vector<Luau::AstStatTypeAlias*> aliases;
    std::vector<Luau::AstName> seen;

    static int primitive(Luau::AstName name)
    {
        if (name == "nil")
            return kNil;
        if (name == "boolean")
            return kBoolean;
        if (name == "number")
            return kNumber;
        if (name == "string")
            return kString;
        if (name == "thread")
            return kThread;
        if (name == "buffer")
            return kBuffer;
        if (name == "vector")
            return kVector;
        if (name == "any" || name == "unknown")
            return kAny;
        return kInvalid;
    }

    Luau::AstStatTypeAlias* aliasFor(Luau::AstName name) const
    {
        for (auto it = aliases.rbegin(); it != aliases.rend(); ++it)
            if ((*it)->name == name)
                return *it;
        return nullptr;
    }

    int classify(Luau::AstType* type, const Luau::AstArray<Luau::AstGenericType*>& generics, Luau::AstName& offending)
    {
        if (auto reference = type->as<Luau::AstTypeReference>())
        {
            if (reference->prefix)
                return kAny;
            if (Luau::AstStatTypeAlias* alias = aliasFor(reference->name))
            {
                if (std::find(seen.begin(), seen.end(), reference->name) != seen.end())
                    return kAny;
                seen.push_back(reference->name);
                int result = classify(alias->type, alias->generics, offending);
                seen.pop_back();
                return result;
            }
            for (Luau::AstGenericType* generic : generics)
                if (generic->name == reference->name)
                    return kAny;
            if (vectorName.value && reference->name == vectorName)
                return kVector;
            if (int prim = primitive(reference->name); prim != kInvalid)
                return prim;
            if (std::find(knownNames.begin(), knownNames.end(), reference->name) != knownNames.end())
                return kKnown;
            offending = reference->name;
            return kUserdata;
        }
        if (type->is<Luau::AstTypeTable>())
            return kTable;
        if (type->is<Luau::AstTypeFunction>())
            return kFunction;
        if (auto un = type->as<Luau::AstTypeUnion>())
        {
            bool optional = false;
            int result = kInvalid;
            for (Luau::AstType* member : un->types)
            {
                int each = classify(member, generics, offending);
                if (each == kNil)
                {
                    optional = true;
                    continue;
                }
                if (result == kInvalid)
                {
                    result = each;
                    continue;
                }
                if (result != each)
                    return kAny;
            }
            if (result == kInvalid)
                return kAny;
            return result | (optional && result != kAny ? kOptional : 0);
        }
        if (type->is<Luau::AstTypeIntersection>())
            return kAny;
        if (auto group = type->as<Luau::AstTypeGroup>())
            return classify(group->type, generics, offending);
        if (type->is<Luau::AstTypeOptional>())
            return kNil;
        if (type->is<Luau::AstTypeSingletonBool>())
            return kBoolean;
        if (type->is<Luau::AstTypeSingletonString>())
            return kString;
        return kAny;
    }
};

// One line per warning, `line<TAB>column<TAB>parameter<TAB>type`, 1-based, in source coordinates;
// a leading NUL and a message on a parse error, as the compiler reports one.
std::string lintImpl(const char* source, size_t size, const lua_CompileOptions* options, const char* const* erased, const char* const* known)
{
    try
    {
        Luau::Allocator allocator;
        Luau::AstNameTable names(allocator);
        Parsed parsed = parseForCompile(std::string_view(source, size), names, allocator);
        L3i::Surface::remapLocations(parsed.result, parsed.lowered.map);
        if (!parsed.result.errors.empty())
            throw parsed.result.errors.front();
        bool moduleNative = false;
        for (const Luau::HotComment& comment : parsed.result.hotcomments)
            if (comment.header && comment.content == "native")
                moduleNative = true;
        ErasePackedTypes erase(names, erased);
        if (erase.active())
            parsed.result.root->visit(&erase);
        NativeAnnotationLint lint(names, moduleNative, options, known);
        parsed.result.root->visit(&lint);
        std::string out;
        for (const auto& warning : lint.warnings)
            out += std::to_string(warning.location.begin.line + 1) + "\t" + std::to_string(warning.location.begin.column + 1) + "\t" +
                   warning.parameter + "\t" + warning.type + "\n";
        return out;
    }
    catch (const Luau::ParseError& error)
    {
        return std::string(1, '\0') + ":" + std::to_string(error.getLocation().begin.line + 1) + ": " + error.what();
    }
    catch (const std::exception& error)
    {
        return std::string(1, '\0') + error.what();
    }
}

char* compileImpl(const char* source, size_t size, lua_CompileOptions* options, const char* const* erased, size_t* outsize, bool dump,
    const L3i::Surface::Bindings& bindings, std::string_view summaries = {}, std::string* used = nullptr)
{

    if (!outsize)
        return nullptr;

    std::string output;
    try
    {
        Luau::BytecodeBuilder bytecode;
        if (dump)
            bytecode.setDumpFlags(
                Luau::BytecodeBuilder::Dump_Code | Luau::BytecodeBuilder::Dump_Lines | Luau::BytecodeBuilder::Dump_Locals |
                Luau::BytecodeBuilder::Dump_Constants
            );

        Luau::CompileOptions compileOptions;
        if (options)
        {
            static_assert(sizeof(lua_CompileOptions) == sizeof(Luau::CompileOptions), "C and C++ compile options must match");
            std::memcpy(&compileOptions, options, sizeof(compileOptions));
        }
        Luau::Allocator allocator;
        Luau::AstNameTable names(allocator);
        Parsed parsed = parseForCompile(std::string_view(source, size), names, allocator, bindings);
        L3i::Surface::remapLocations(parsed.result, parsed.lowered.map);
        if (!parsed.result.errors.empty())
            throw parsed.result.errors.front();
        if (!parsed.lowered.map.empty())
            L3i::Surface::orderLocalReads(parsed.result, allocator);
        if (!summaries.empty() && used)
            *used = L3i::Exports::splice(parsed.result, names, allocator, summaries);
        ErasePackedTypes erase(names, erased);
        if (erase.active())
            parsed.result.root->visit(&erase);
        Luau::compileOrThrow(bytecode, parsed.result, names, compileOptions);
        output = dump ? bytecode.dumpEverything() : bytecode.getBytecode();
    }
    catch (const Luau::ParseError& error)
    {
        output = Luau::BytecodeBuilder::getError(":" + std::to_string(error.getLocation().begin.line + 1) + ": " + error.what());
    }
    catch (const Luau::CompileError& error)
    {
        output = Luau::BytecodeBuilder::getError(":" + std::to_string(error.getLocation().begin.line + 1) + ": " + error.what());
    }
    catch (const std::exception& error)
    {
        // Match luau_compile's in-band error convention so Rust can translate compiler failures
        // into ordinary host errors without allowing a C++ exception across the FFI boundary.
        output.push_back('\0');
        output += error.what();
    }
    catch (...)
    {
        output = std::string(1, '\0') + "unknown Luau compiler failure";
    }

    char* result = static_cast<char*>(std::malloc(output.size()));
    if (!result)
        return nullptr;
    std::memcpy(result, output.data(), output.size());
    *outsize = output.size();
    return result;
}

char* compile(const char* source, size_t size, lua_CompileOptions* options, const char* const* erased, size_t* outsize, bool dump,
    const L3i::Surface::Bindings& bindings = {}, std::string_view summaries = {}, std::string* used = nullptr) noexcept
{
    if (!outsize)
        return nullptr;
    *outsize = 0;
    try
    {
        return compileImpl(source, size, options, erased, outsize, dump, bindings, summaries, used);
    }
    catch (...)
    {
        // Formatting an error can itself allocate and throw. This outer barrier must
        // include the inner catch handlers; its fallback performs no allocation.
        return nullptr;
    }
}
}

extern "C" char* l3i_luau_compile(const char* source, size_t size, lua_CompileOptions* options, size_t* outsize)
{
    return compile(source, size, options, nullptr, outsize, false);
}

extern "C" char* l3i_luau_disassemble(const char* source, size_t size, lua_CompileOptions* options, size_t* outsize)
{
    return compile(source, size, options, nullptr, outsize, true);
}

// The two above with `erased`, a null-terminated list of type names compiled as `any`
// (ErasePackedTypes), or null for none.
extern "C" char* l3i_luau_compile_erasing(
    const char* source, size_t size, lua_CompileOptions* options, const char* const* erased, size_t* outsize
)
{
    return compile(source, size, options, erased, outsize, false);
}

// The compile (`dump` 0) or disassembly (`dump` 1) of the entries above, for a chunk that runs in
// a sealed environment (`sealed` 1) holding the Luau libraries `libraries` has a bit set for, as
// L3i::Surface::libraryNames orders them, or (`sealed` 0, `libraries` ignored) in host
// initialization's unsealed one (L3i::Surface::Bindings). The entries above assume a sealed
// environment with Luau's standard libraries.
extern "C" char* l3i_luau_compile_for(const char* source, size_t size, lua_CompileOptions* options, const char* const* erased,
    size_t* outsize, int dump, int sealed, unsigned libraries)
{
    return compile(source, size, options, erased, outsize, dump != 0, {sealed != 0, libraries});
}

// `l3i_luau_compile_for` with the export summaries `summaries` (`src/exports.rs`): sets `*used`
// to a malloc'd list of the specifiers it copied from, hex-encoded, one per line, `*usedSize`
// bytes, or to null where it copied nothing.
extern "C" char* l3i_luau_compile_exports(const char* source, size_t size, lua_CompileOptions* options, const char* const* erased,
    const char* summaries, size_t summariesSize, int dump, int sealed, unsigned libraries, char** used, size_t* usedSize, size_t* outsize)
{
    *used = nullptr;
    *usedSize = 0;
    std::string specifiers;
    char* bytecode;
    try
    {
        bytecode = compile(source, size, options, erased, outsize, dump != 0, {sealed != 0, libraries},
            std::string_view(summaries, summariesSize), &specifiers);
    }
    catch (...)
    {
        return nullptr;
    }
    if (bytecode && !specifiers.empty())
    {
        *used = static_cast<char*>(std::malloc(specifiers.size()));
        if (!*used)
        {
            std::free(bytecode);
            return nullptr;
        }
        std::memcpy(*used, specifiers.data(), specifiers.size());
        *usedSize = specifiers.size();
    }
    return bytecode;
}

// What of the module `source`, lowered for the environment `l3i_luau_compile_for` describes with
// `sealed` and `libraries`, may be copied (`L3i::Exports::candidates`), malloc'd, `*outsize`
// bytes; a leading NUL and a message where it does not compile, null where even that fails.
extern "C" char* l3i_export_candidates(const char* source, size_t size, int sealed, unsigned libraries, size_t* outsize)
{
    if (!outsize)
        return nullptr;
    *outsize = 0;
    try
    {
        std::string out;
        try
        {
            Luau::Allocator allocator;
            Luau::AstNameTable names(allocator);
            Parsed parsed = parseForCompile(std::string_view(source, size), names, allocator, {sealed != 0, libraries});
            if (!parsed.result.errors.empty())
                throw parsed.result.errors.front();
            out = L3i::Exports::candidates(parsed.result, parsed.lowered.source, [&] {
                L3i::Surface::remapLocations(parsed.result, parsed.lowered.map);
            });
        }
        catch (const Luau::ParseError& error)
        {
            out = std::string(1, '\0') + ":" + std::to_string(error.getLocation().begin.line + 1) + ": " + error.what();
        }
        catch (const std::exception& error)
        {
            out = std::string(1, '\0') + error.what();
        }
        char* result = static_cast<char*>(std::malloc(out.size() + 1));
        if (!result)
            return nullptr;
        std::memcpy(result, out.data(), out.size());
        *outsize = out.size();
        return result;
    }
    catch (...)
    {
        return nullptr;
    }
}

// The native annotation lint (NativeAnnotationLint) over `source` compiled with `options` and
// `erased`; `known` is a null-terminated list of host userdata type names, or null. Returns a
// malloc'd buffer of `*outsize` bytes, or null when even that allocation failed.
extern "C" char* l3i_luau_lint_native(
    const char* source, size_t size, const lua_CompileOptions* options, const char* const* erased, const char* const* known, size_t* outsize
)
{
    if (!outsize)
        return nullptr;
    *outsize = 0;
    try
    {
        std::string out = lintImpl(source, size, options, erased, known);
        char* result = static_cast<char*>(std::malloc(out.size() + 1));
        if (!result)
            return nullptr;
        std::memcpy(result, out.data(), out.size());
        *outsize = out.size();
        return result;
    }
    catch (...)
    {
        return nullptr;
    }
}

extern "C" char* l3i_luau_disassemble_erasing(
    const char* source, size_t size, lua_CompileOptions* options, const char* const* erased, size_t* outsize
)
{
    return compile(source, size, options, erased, outsize, true);
}

namespace
{
void dumpRange(std::string& out, const char* label, L3i::Surface::Range range)
{
    out += ' ';
    out += label;
    out += '=';
    out += std::to_string(range.begin);
    out += ',';
    out += std::to_string(range.end);
}

void dumpPattern(std::string& out, const L3i::Surface::PatternSite& site)
{
    dumpRange(out, "holder", site.holder);
    for (const auto& target : site.targets)
        dumpRange(out, "target", target);
    for (const auto& read : site.reads)
        dumpRange(out, "read", read);
    for (const auto& probe : site.probes)
        dumpRange(out, "probe", probe);
}

// Every observable product of lowering, in one text: the generated source, its provenance
// segments, the tooling sites, and the document's structural errors. Snapshot tests compare
// this text, so a refactor of the lowerer proves itself by leaving every line unchanged.
std::string dumpImpl(std::string_view source, bool recovery, bool fuseLength, bool dynamic, bool bufferAll)
{
    std::vector<L3i::Surface::Range> buffers;
    if (bufferAll)
    {
        const auto document = L3i::Surface::parseSurface(source);
        for (const auto& comprehension : document.comprehensions)
            for (const auto& clause : comprehension.clauses)
                if (!clause.sliceSource.empty())
                    buffers.push_back(clause.sliceSource);
    }
    // The compile policy takes the compiler's own path, estimate and verification included, so
    // snapshots show exactly what compiles.
    L3i::Surface::LoweredSource lowered;
    if (!recovery && fuseLength && dynamic && !bufferAll)
    {
        Luau::Allocator allocator;
        Luau::AstNameTable names(allocator);
        try
        {
            lowered = parseForCompile(source, names, allocator).lowered;
        }
        catch (const Luau::ParseError&)
        {
            lowered = L3i::Surface::lower(source, false, true, {}, true); // Structural errors: the snapshot records them.
            if (L3i::Surface::mayHaveConstructs(source))
                if (auto other = L3i::Surface::lower(source, false, true, {}, true, {}, false, true); other.constructs)
                    lowered = std::move(other);
        }
    }
    else
    {
        lowered = L3i::Surface::lower(source, recovery, fuseLength, buffers, dynamic);
        if (L3i::Surface::constructsNeeded(lowered, source))
            if (auto other = L3i::Surface::lower(source, recovery, fuseLength, buffers, dynamic, {}, false, true); other.constructs)
                lowered = std::move(other);
    }
    std::string out = lowered.source;
    out += "\n--prelude ";
    out += std::to_string(lowered.preludeStatements);
    for (const auto& segment : lowered.map.provenance())
    {
        out += "\n--segment ";
        out += std::to_string(segment.begin) + ' ' + std::to_string(segment.end) + ' ' + std::to_string(segment.originalBegin) +
            ' ' + std::to_string(segment.originalEnd) + (segment.copied ? " copied" : " synthetic");
    }
    for (const auto& site : lowered.sites)
    {
        out += "\n--site " + std::to_string(site.comprehension);
        dumpRange(out, "call", site.call);
        dumpRange(out, "projection", site.projection);
        if (!site.key.empty())
            dumpRange(out, "key", site.key);
        for (const auto& clause : site.clauses)
        {
            out += "\n--clause";
            // Tooling reads `bindings` when present and falls back to `binding`: dump the effective list.
            if (clause.bindings.empty())
                dumpRange(out, "binding", clause.binding);
            else
                for (const auto& binding : clause.bindings)
                    dumpRange(out, "binding", binding);
            dumpRange(out, "expression", clause.expression);
            for (const auto& argument : clause.rangeArguments)
                dumpRange(out, "range", argument);
            for (const auto& argument : clause.zipArguments)
                dumpRange(out, clause.zipStrict ? "zipStrict" : "zip", argument);
            if (!clause.sliceSource.empty())
            {
                dumpRange(out, "sliceSource", clause.sliceSource);
                dumpRange(out, "sliceFirst", clause.sliceFirst);
                dumpRange(out, "sliceLast", clause.sliceLast);
            }
            for (const auto& pattern : clause.patterns)
                if (!pattern.holder.empty())
                {
                    out += "\n--slot";
                    dumpPattern(out, pattern);
                }
        }
        if (!site.sink.empty())
        {
            out += "\n--sink";
            dumpRange(out, "destination", site.sink);
            if (!site.sinkOffset.empty())
                dumpRange(out, "offset", site.sinkOffset);
        }
    }
    for (size_t k = 0; k < lowered.localSites.size(); ++k)
    {
        out += "\n--local " + std::to_string(k);
        dumpPattern(out, lowered.localSites[k]);
    }
    for (size_t k = 0; k < lowered.parameterSites.size(); ++k)
    {
        out += "\n--parameter " + std::to_string(k);
        dumpPattern(out, lowered.parameterSites[k]);
    }
    for (const auto& site : lowered.sliceSites)
    {
        out += "\n--slice " + std::to_string(site.slice);
        dumpRange(out, "call", site.call);
        dumpRange(out, "source", site.source);
        dumpRange(out, "first", site.first);
        dumpRange(out, "last", site.last);
    }
    for (const auto& error : lowered.document.errors)
    {
        out += "\n--error ";
        out += std::to_string(error.range.begin) + ' ' + std::to_string(error.range.end) + ' ' + error.message;
    }
    out += '\n';
    return out;
}
}

// Lowering snapshot for tests: the generated text and every record the lowerer produces.
// Same malloc/free ownership as l3i_luau_compile; null on any failure, never an exception.
extern "C" char* l3i_surface_dump(
    const char* source, size_t size, int recovery, int fuseLength, int dynamic, int bufferAll, size_t* outsize) noexcept
{
    if (!outsize)
        return nullptr;
    *outsize = 0;
    try
    {
        const std::string out = dumpImpl(std::string_view(source, size), recovery != 0, fuseLength != 0, dynamic != 0, bufferAll != 0);
        char* result = static_cast<char*>(std::malloc(out.size()));
        if (!result)
            return nullptr;
        std::memcpy(result, out.data(), out.size());
        *outsize = out.size();
        return result;
    }
    catch (...)
    {
        return nullptr;
    }
}

