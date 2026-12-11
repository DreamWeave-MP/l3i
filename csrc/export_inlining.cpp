// This file is part of l3i and is licensed under MIT OR Apache-2.0.
//
// Copying a module's exports into the chunks that require it. `candidates` reads an exporting
// module and lists what of it could be copied; `src/exports.rs` settles that against the module's
// compiled prototypes and writes the summaries `splice` reads. `splice` rewrites an importer's
// AST: a copy of each export it calls, and of what those call, follows the `require`, which is
// wrapped in the guard that checks the module it returns once (`__l3i_exports`), and the calls
// and constant reads go to the copies. The formats are private to the two files.
#include "export_inlining.h"

#include "Luau/Parser.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace L3i::Exports
{
namespace
{
// The guard's global name. A chunk that names it anywhere is never rewritten.
constexpr const char* kGuard = "__l3i_exports";
// Placeholders a copy's text holds for what it reaches outside itself.
constexpr std::string_view kCall = "__l3i_call_";
constexpr std::string_view kBound = "__l3i_bound_";
// Nodes in a copied function's body, and the top-level locals an importer may reach with copies.
constexpr size_t kBodyBudget = 160;
constexpr size_t kLocalBudget = 160;
// The longest global path a copy may read: the guard decodes one into a buffer this size.
constexpr size_t kPathBytes = 255;
// Generated names start with this, so a function whose source spells it is not copied: one of its
// own names could capture a placeholder.
constexpr std::string_view kReserved = "__l3i_";

std::string hex(std::string_view text)
{
    static const char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(text.size() * 2 + 1);
    for (unsigned char c : text)
    {
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out.empty() ? "-" : out;
}

bool unhex(std::string_view text, std::string& out)
{
    out.clear();
    if (text == "-")
        return true;
    if (text.size() % 2)
        return false;
    const auto digit = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    for (size_t i = 0; i < text.size(); i += 2)
    {
        const int high = digit(text[i]), low = digit(text[i + 1]);
        if (high < 0 || low < 0)
            return false;
        out += char(high << 4 | low);
    }
    return true;
}

std::vector<std::string_view> words(std::string_view line)
{
    std::vector<std::string_view> out;
    size_t at = 0;
    while (at < line.size())
    {
        const size_t end = std::min(line.find(' ', at), line.size());
        if (end > at)
            out.push_back(line.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

class Offsets
{
public:
    explicit Offsets(std::string_view text)
    {
        for (size_t i = 0; i < text.size(); ++i)
            if (text[i] == '\n')
                starts.push_back(i + 1);
    }
    size_t at(Luau::Position position) const
    {
        return position.line < starts.size() ? starts[position.line] + position.column : SIZE_MAX;
    }

private:
    std::vector<size_t> starts{0};
};

// Locals a statement anywhere assigns, a function declaration included.
struct Assigned : Luau::AstVisitor
{
    std::unordered_set<Luau::AstLocal*> locals;
    std::unordered_set<Luau::AstExpr*> targets;
    std::set<std::string> globals; // Globals assigned anywhere.
    void target(Luau::AstExpr* expr)
    {
        targets.insert(expr);
        if (auto local = expr->as<Luau::AstExprLocal>())
            locals.insert(local->local);
        else if (auto global = expr->as<Luau::AstExprGlobal>())
            globals.insert(global->name.value);
    }
    bool visit(Luau::AstStatAssign* node) override
    {
        for (Luau::AstExpr* var : node->vars)
            target(var);
        return true;
    }
    bool visit(Luau::AstStatCompoundAssign* node) override
    {
        target(node->var);
        return true;
    }
    bool visit(Luau::AstStatFunction* node) override
    {
        target(node->name);
        return true;
    }
};

// A literal's lowered text, or empty where `expr` is not one: what a never-assigned local holds.
std::string literalText(const Luau::AstExpr* expr, std::string_view lowered, const Offsets& offsets)
{
    const auto text = [&](const Luau::AstExpr* node) {
        const size_t from = offsets.at(node->location.begin), to = offsets.at(node->location.end);
        return from <= to && to <= lowered.size() ? "(" + std::string(lowered.substr(from, to - from)) + ")" : std::string();
    };
    if (expr->is<Luau::AstExprConstantNumber>() || expr->is<Luau::AstExprConstantBool>() || expr->is<Luau::AstExprConstantNil>())
        return text(expr);
    if (auto string = expr->as<Luau::AstExprConstantString>(); string && string->isQuoted())
        return text(expr);
    if (auto unary = expr->as<Luau::AstExprUnary>(); unary && unary->op == Luau::AstExprUnary::Op::Minus && unary->expr->is<Luau::AstExprConstantNumber>())
        return text(expr);
    return {};
}

// An exported constant's value, as `src/exports.rs` and the guard compare it: `n <bits>`,
// `s <hex>` or `b 0|1`; empty where it is not one of those.
std::string constantValue(const Luau::AstExpr* expr)
{
    double number = 0;
    if (auto constant = expr->as<Luau::AstExprConstantNumber>())
        number = constant->value;
    else if (auto unary = expr->as<Luau::AstExprUnary>(); unary && unary->op == Luau::AstExprUnary::Op::Minus)
    {
        auto inner = unary->expr->as<Luau::AstExprConstantNumber>();
        if (!inner)
            return {};
        number = -inner->value;
    }
    else if (auto string = expr->as<Luau::AstExprConstantString>(); string && string->isQuoted())
        return "s " + hex(std::string_view(string->value.data, string->value.size));
    else if (auto boolean = expr->as<Luau::AstExprConstantBool>())
        return boolean->value ? "b 1" : "b 0";
    else
        return {};
    uint64_t bits = 0;
    std::memcpy(&bits, &number, sizeof(bits));
    char buffer[24];
    std::snprintf(buffer, sizeof(buffer), "n %016llx", static_cast<unsigned long long>(bits));
    return buffer;
}

// What a function's body reaches outside itself, and whether it may be copied at all.
struct Body : Luau::AstVisitor
{
    const std::unordered_set<Luau::AstLocal*>& assigned;
    const std::unordered_map<Luau::AstLocal*, std::string>& literals;
    const std::unordered_set<Luau::AstLocal*>& functions; // Top-level local functions.
    size_t nodes = 0;
    bool copyable = true;
    std::unordered_set<Luau::AstExprLocal*> callees;
    std::unordered_set<Luau::AstExpr*> inner; // Index chains inside a longer one.
    std::vector<std::pair<Luau::Location, std::string>> edits; // In lowered coordinates.
    std::set<std::string> calls, bound, paths;

    Body(const std::unordered_set<Luau::AstLocal*>& assigned, const std::unordered_map<Luau::AstLocal*, std::string>& literals,
        const std::unordered_set<Luau::AstLocal*>& functions)
        : assigned(assigned)
        , literals(literals)
        , functions(functions)
    {
    }

    bool visit(Luau::AstNode*) override
    {
        ++nodes;
        return copyable;
    }
    bool visit(Luau::AstExprFunction*) override
    {
        copyable = false; // A closure made in the copy would capture the importer's locals.
        return false;
    }
    bool visit(Luau::AstExprCall* node) override
    {
        ++nodes;
        if (auto local = node->func->as<Luau::AstExprLocal>())
            callees.insert(local);
        return copyable;
    }
    bool visit(Luau::AstExprGlobal* node) override
    {
        ++nodes;
        const std::string name = node->name.value;
        // These read the running function's environment, which a copy changes.
        if (name == "getfenv" || name == "setfenv" || name == kGuard)
            copyable = false;
        if (!inner.count(node))
            paths.insert(name);
        return copyable;
    }
    bool visit(Luau::AstExprIndexName* node) override
    {
        ++nodes;
        if (inner.count(node) || node->op != '.')
            return copyable;
        // The longest global path this chain reads: what a lookup of it depends on.
        std::vector<std::string> path;
        Luau::AstExpr* at = node;
        std::vector<Luau::AstExpr*> chain;
        for (auto index = at->as<Luau::AstExprIndexName>(); index && index->op == '.'; index = at->as<Luau::AstExprIndexName>())
        {
            path.push_back(index->index.value);
            chain.push_back(index->expr);
            at = index->expr;
        }
        if (auto global = at->as<Luau::AstExprGlobal>())
        {
            path.push_back(global->name.value);
            std::reverse(path.begin(), path.end());
            std::string joined;
            for (const auto& part : path)
                joined += (joined.empty() ? "" : ".") + part;
            paths.insert(joined);
            for (Luau::AstExpr* expr : chain)
                inner.insert(expr);
        }
        return copyable;
    }
    bool visit(Luau::AstExprLocal* node) override
    {
        ++nodes;
        Luau::AstLocal* local = node->local;
        if (local->functionDepth != 0)
            return copyable; // The function's own.
        const std::string name = local->name.value;
        if (auto literal = literals.find(local); literal != literals.end() && !assigned.count(local))
            edits.push_back({node->location, literal->second});
        else if (assigned.count(local))
            copyable = false; // A module variable a copy could not share.
        else if (callees.count(node) && functions.count(local))
        {
            calls.insert(name);
            edits.push_back({node->location, std::string(kCall) + name});
        }
        else
        {
            bound.insert(name);
            edits.push_back({node->location, std::string(kBound) + name});
        }
        return copyable;
    }
};
} // namespace

std::string candidates(Luau::ParseResult& result, std::string_view lowered, const std::function<void()>& remap)
{
    std::string out;
    if (!result.root || !result.errors.empty())
        return out;
    const Offsets offsets(lowered);
    bool moduleNative = false;
    for (const Luau::HotComment& comment : result.hotcomments)
        if (comment.header && comment.content == "native")
            moduleNative = true;
    Assigned assigned;
    result.root->visit(&assigned);

    std::unordered_map<Luau::AstLocal*, std::string> literals;
    std::unordered_set<Luau::AstLocal*> functions;
    // How often each name is declared at the top level: summaries name functions, so a name
    // declared twice cannot say which one a call means.
    std::unordered_map<std::string, int> declared;
    for (Luau::AstStat* stat : result.root->body)
    {
        if (auto local = stat->as<Luau::AstStatLocal>())
        {
            for (Luau::AstLocal* var : local->vars)
                ++declared[var->name.value];
            for (size_t i = 0; i < local->vars.size && i < local->values.size; ++i)
            {
                // The last value may be a call's several: only one literal per name counts.
                std::string text = literalText(local->values.data[i], lowered, offsets);
                if (!text.empty())
                    literals[local->vars.data[i]] = text;
                if (local->vars.data[i]->isExported && local->isConst && !assigned.locals.count(local->vars.data[i]))
                    if (std::string value = constantValue(local->values.data[i]); !value.empty())
                        out += "const " + std::string(local->vars.data[i]->name.value) + " " + value + "\n";
            }
        }
        else if (auto function = stat->as<Luau::AstStatLocalFunction>())
        {
            functions.insert(function->name);
            ++declared[function->name->name.value];
        }
    }

    struct Found
    {
        Luau::AstStatLocalFunction* stat;
        std::string head;
    };
    std::vector<Found> found;
    for (Luau::AstStat* stat : result.root->body)
    {
        auto function = stat->as<Luau::AstStatLocalFunction>();
        if (!function || assigned.locals.count(function->name))
            continue;
        Body body(assigned.locals, literals, functions);
        function->func->body->visit(&body);
        // A global the module assigns can read differently in its environment than in an importer's.
        for (const auto& path : body.paths)
            if (assigned.globals.count(path.substr(0, path.find('.'))))
                body.copyable = false;
        // A path the guard could not decode.
        for (const auto& path : body.paths)
            if (path.size() > kPathBytes)
                body.copyable = false;
        // A name declared twice at the top level: which function a summary line names is unclear.
        if (declared[function->name->name.value] > 1)
            body.copyable = false;
        for (const auto& name : body.calls)
            if (declared[name] > 1)
                body.copyable = false;
        if (!body.copyable || body.nodes > kBodyBudget)
            continue;
        // The copy's text: from after the name to the end, with each outside reference replaced.
        const size_t from = offsets.at(function->name->location.end), to = offsets.at(function->func->location.end);
        if (from > to || to > lowered.size())
            continue;
        // The placeholders are spliced in as text and bound by name when the copy is parsed: a
        // name of the function's own, its own name included, that spells one could capture it.
        if (std::string_view(function->name->name.value).find(kReserved) != std::string_view::npos ||
            lowered.substr(from, to - from).find(kReserved) != std::string_view::npos)
            continue;
        std::sort(body.edits.begin(), body.edits.end(), [&](const auto& a, const auto& b) {
            return offsets.at(a.first.begin) > offsets.at(b.first.begin);
        });
        std::string text(lowered.substr(from, to - from));
        bool fits = true;
        for (const auto& [location, replacement] : body.edits)
        {
            const size_t begin = offsets.at(location.begin), end = offsets.at(location.end);
            if (begin < from || end > to || begin > end)
            {
                fits = false;
                break;
            }
            text.replace(begin - from, end - begin, replacement);
        }
        if (!fits)
            continue;
        const bool native = moduleNative || function->func->hasNativeAttribute();
        std::string head = "fn " + std::string(function->name->name.value) + (function->name->isExported ? " e " : " h ") +
                           (native ? "1 " : "0 ") + std::to_string(body.nodes) + " " + hex(text) + "\n";
        for (const auto& name : body.calls)
            head += "call " + name + "\n";
        for (const auto& name : body.bound)
            head += "bound " + name + "\n";
        for (const auto& path : body.paths)
            head += "path " + hex(path) + "\n";
        found.push_back({function, head});
    }
    // The line Luau records as the prototype's: the source's, once remapped.
    remap();
    for (const auto& [stat, head] : found)
        out += head + "line " + std::to_string(stat->func->location.begin.line + 1) + "\nend\n";
    return out;
}

namespace
{
struct Constant
{
    std::string kind, value; // `n` and its bits, `s` and its bytes, `b` and `0` or `1`.
};

struct Function
{
    std::string id, name, text;
    bool exported = false, native = false;
    std::string fingerprint, nups, nparams, vararg;
    std::vector<std::pair<std::string, std::string>> callCopies;  // Placeholder name, the copy's id.
    std::vector<std::pair<std::string, std::string>> callBound;   // Placeholder name, upvalue index.
    std::vector<std::pair<std::string, std::string>> bound;       // Placeholder name, upvalue index.
    std::vector<std::pair<std::string, std::string>> edges;       // Upvalue index, a copied helper's id.
    std::vector<std::string> paths;
};

struct Module
{
    std::string specifier, hash;
    std::map<std::string, Constant> constants;
    std::vector<Function> functions;
    std::unordered_map<std::string, size_t> byId, exports;
};

bool readSummaries(std::string_view text, std::map<std::string, Module>& modules)
{
    Module* module = nullptr;
    Function* function = nullptr;
    std::string decoded;
    size_t at = 0;
    while (at < text.size())
    {
        const size_t end = std::min(text.find('\n', at), text.size());
        const auto w = words(text.substr(at, end - at));
        at = end + 1;
        if (w.empty())
            continue;
        if (w[0] == "module" && w.size() == 3)
        {
            if (!unhex(w[1], decoded))
                return false;
            module = &modules[decoded];
            module->specifier = decoded;
            module->hash = std::string(w[2]);
            function = nullptr;
        }
        else if (!module)
            return false;
        else if (w[0] == "const" && w.size() == 4)
            module->constants[std::string(w[1])] = {std::string(w[2]), std::string(w[3])};
        else if (w[0] == "fn" && w.size() == 10)
        {
            Function f;
            f.id = w[1];
            f.name = w[2];
            f.exported = w[3] == "e";
            f.native = w[4] == "1";
            f.fingerprint = w[5];
            f.nups = w[6];
            f.nparams = w[7];
            f.vararg = w[8];
            if (!unhex(w[9], f.text))
                return false;
            module->byId[f.id] = module->functions.size();
            if (f.exported)
                module->exports[f.name] = module->functions.size();
            module->functions.push_back(std::move(f));
            function = &module->functions.back();
        }
        else if (!function)
            return false;
        else if (w[0] == "call" && w.size() == 4 && w[2] == "copy")
            function->callCopies.push_back({std::string(w[1]), std::string(w[3])});
        else if (w[0] == "call" && w.size() == 4 && w[2] == "bound")
            function->callBound.push_back({std::string(w[1]), std::string(w[3])});
        else if (w[0] == "bound" && w.size() == 3)
            function->bound.push_back({std::string(w[1]), std::string(w[2])});
        else if (w[0] == "edge" && w.size() == 3)
            function->edges.push_back({std::string(w[1]), std::string(w[2])});
        else if (w[0] == "path" && w.size() == 2)
            function->paths.push_back(std::string(w[1]));
        else
            return false;
    }
    return true;
}

// Replaces expressions in the slots that hold them; one it does not know keeps its expression,
// which is always correct.
struct Replace : Luau::AstVisitor
{
    std::unordered_map<Luau::AstExpr*, Luau::AstExpr*> with;
    void slot(Luau::AstExpr*& expr)
    {
        if (!expr)
            return;
        if (auto it = with.find(expr); it != with.end())
            expr = it->second;
    }
    void slots(Luau::AstArray<Luau::AstExpr*>& exprs)
    {
        for (size_t i = 0; i < exprs.size; ++i)
            slot(exprs.data[i]);
    }
    bool visit(Luau::AstExprGroup* node) override { slot(node->expr); return true; }
    bool visit(Luau::AstExprCall* node) override { slot(node->func); slots(node->args); return true; }
    bool visit(Luau::AstExprIndexName* node) override { slot(node->expr); return true; }
    bool visit(Luau::AstExprIndexExpr* node) override { slot(node->expr); slot(node->index); return true; }
    bool visit(Luau::AstExprTable* node) override
    {
        for (size_t i = 0; i < node->items.size; ++i)
        {
            slot(node->items.data[i].key);
            slot(node->items.data[i].value);
        }
        return true;
    }
    bool visit(Luau::AstExprUnary* node) override { slot(node->expr); return true; }
    bool visit(Luau::AstExprBinary* node) override { slot(node->left); slot(node->right); return true; }
    bool visit(Luau::AstExprTypeAssertion* node) override { slot(node->expr); return true; }
    bool visit(Luau::AstExprIfElse* node) override
    {
        slot(node->condition);
        slot(node->trueExpr);
        slot(node->falseExpr);
        return true;
    }
    bool visit(Luau::AstExprInterpString* node) override { slots(node->expressions); return true; }
    bool visit(Luau::AstStatIf* node) override { slot(node->condition); return true; }
    bool visit(Luau::AstStatWhile* node) override { slot(node->condition); return true; }
    bool visit(Luau::AstStatRepeat* node) override { slot(node->condition); return true; }
    bool visit(Luau::AstStatReturn* node) override { slots(node->list); return true; }
    bool visit(Luau::AstStatExpr* node) override { slot(node->expr); return true; }
    bool visit(Luau::AstStatLocal* node) override { slots(node->values); return true; }
    bool visit(Luau::AstStatFor* node) override
    {
        slot(node->from);
        slot(node->to);
        slot(node->step);
        return true;
    }
    bool visit(Luau::AstStatForIn* node) override { slots(node->values); return true; }
    bool visit(Luau::AstStatAssign* node) override { slots(node->values); return true; }
    bool visit(Luau::AstStatCompoundAssign* node) override { slot(node->value); return true; }
};

// Gives a copy the location of the `require` it follows: errors raised in it point there.
struct Relocate : Luau::AstVisitor
{
    Luau::Location location;
    bool visit(Luau::AstNode* node) override
    {
        node->location = location;
        return true;
    }
    bool visit(Luau::AstType*) override { return false; }
    bool visit(Luau::AstTypePack*) override { return false; }
};

// Points a copy's placeholders at what they stand for.
struct Rebind : Luau::AstVisitor
{
    std::unordered_map<Luau::AstLocal*, Luau::AstLocal*> to;
    bool visit(Luau::AstExprLocal* node) override
    {
        if (auto it = to.find(node->local); it != to.end())
            node->local = it->second;
        return true;
    }
};

// What the importer does with each site's module, in one walk for every site: the calls of
// exports the summary lists, and the reads of its constants.
struct Uses : Luau::AstVisitor
{
    struct Found
    {
        std::vector<Luau::AstExprCall*> calls;
        std::vector<Luau::AstExprIndexName*> reads;
    };
    // Each site's module local, with the site's position and summary.
    const std::unordered_map<Luau::AstLocal*, std::pair<size_t, const Module*>>& modules;
    const std::unordered_set<Luau::AstExpr*>& targets;
    std::vector<Found> found;
    // The innermost function around each call, null at the top level.
    std::vector<Luau::AstExprFunction*> enclosing;
    std::unordered_map<Luau::AstExprCall*, Luau::AstExprFunction*> owner;
    Uses(const std::unordered_map<Luau::AstLocal*, std::pair<size_t, const Module*>>& modules, size_t sites,
        const std::unordered_set<Luau::AstExpr*>& targets)
        : modules(modules)
        , targets(targets)
        , found(sites)
    {
    }
    bool visit(Luau::AstExprFunction* node) override
    {
        enclosing.push_back(node);
        node->body->visit(this);
        enclosing.pop_back();
        return false;
    }
    // `M.name` of a site's `M`: the site's position and summary.
    const std::pair<size_t, const Module*>* member(Luau::AstExpr* expr) const
    {
        auto index = expr->as<Luau::AstExprIndexName>();
        if (!index || index->op != '.')
            return nullptr;
        auto local = index->expr->as<Luau::AstExprLocal>();
        if (!local)
            return nullptr;
        auto it = modules.find(local->local);
        return it == modules.end() ? nullptr : &it->second;
    }
    bool visit(Luau::AstExprCall* node) override
    {
        if (!node->self)
            if (auto site = member(node->func); site && site->second->exports.count(node->func->as<Luau::AstExprIndexName>()->index.value))
            {
                found[site->first].calls.push_back(node);
                owner[node] = enclosing.empty() ? nullptr : enclosing.back();
            }
        return true;
    }
    bool visit(Luau::AstExprIndexName* node) override
    {
        if (auto site = member(node); site && !targets.count(node) && site->second->constants.count(node->index.value))
            found[site->first].reads.push_back(node);
        return true;
    }
};

template<typename T>
Luau::AstArray<T> array(Luau::Allocator& allocator, const std::vector<T>& items)
{
    T* data = static_cast<T*>(allocator.allocate(sizeof(T) * std::max<size_t>(items.size(), 1)));
    std::copy(items.begin(), items.end(), data);
    return {data, items.size()};
}

Luau::AstArray<char> chars(Luau::Allocator& allocator, std::string_view text)
{
    char* data = static_cast<char*>(allocator.allocate(text.size() + 1));
    std::memcpy(data, text.data(), text.size());
    data[text.size()] = 0;
    return {data, text.size()};
}

Luau::AstExpr* constantExpr(Luau::Allocator& allocator, const Luau::Location& location, const Constant& constant)
{
    std::string bytes;
    if (constant.kind == "n" && constant.value.size() == 16)
    {
        const uint64_t bits = std::strtoull(constant.value.c_str(), nullptr, 16);
        double value = 0;
        std::memcpy(&value, &bits, sizeof(value));
        return allocator.alloc<Luau::AstExprConstantNumber>(location, value);
    }
    if (constant.kind == "s" && unhex(constant.value, bytes))
        return allocator.alloc<Luau::AstExprConstantString>(location, chars(allocator, bytes), Luau::AstExprConstantString::QuoteStyle::QuotedSimple);
    if (constant.kind == "b")
        return allocator.alloc<Luau::AstExprConstantBool>(location, constant.value == "1");
    return nullptr;
}

struct Site
{
    size_t index; // In the root block.
    Luau::AstStatLocal* stat;
    const Module* module;
};
} // namespace

std::string splice(Luau::ParseResult& result, Luau::AstNameTable& names, Luau::Allocator& allocator, std::string_view summaries)
{
    std::map<std::string, Module> modules;
    if (!result.root || !readSummaries(summaries, modules) || modules.empty())
        return {};
    // A chunk that names the guard could stand in for it.
    struct Names : Luau::AstVisitor
    {
        bool guard = false;
        bool visit(Luau::AstExprGlobal* node) override
        {
            guard |= std::strcmp(node->name.value, kGuard) == 0;
            return true;
        }
        bool visit(Luau::AstStatLocal* node) override
        {
            for (Luau::AstLocal* local : node->vars)
                guard |= std::strcmp(local->name.value, kGuard) == 0;
            return true;
        }
    } named;
    result.root->visit(&named);
    if (named.guard)
        return {};
    Assigned assigned;
    result.root->visit(&assigned);

    size_t locals = 0;
    std::vector<Site> sites;
    for (size_t i = 0; i < result.root->body.size; ++i)
    {
        Luau::AstStat* stat = result.root->body.data[i];
        if (auto function = stat->as<Luau::AstStatLocalFunction>())
        {
            (void)function;
            ++locals;
            continue;
        }
        auto local = stat->as<Luau::AstStatLocal>();
        if (!local)
            continue;
        locals += local->vars.size;
        if (local->vars.size != 1 || local->values.size != 1 || assigned.locals.count(local->vars.data[0]))
            continue;
        auto call = local->values.data[0]->as<Luau::AstExprCall>();
        if (!call || call->self || call->args.size != 1)
            continue;
        auto require = call->func->as<Luau::AstExprGlobal>();
        auto specifier = call->args.data[0]->as<Luau::AstExprConstantString>();
        if (!require || std::strcmp(require->name.value, "require") != 0 || !specifier)
            continue;
        auto module = modules.find(std::string(specifier->value.data, specifier->value.size));
        if (module != modules.end())
            sites.push_back({i, local, &module->second});
    }

    // Each accepted site takes a local at least: past the budget, nothing more is copied.
    if (sites.empty() || locals >= kLocalBudget)
        return {};
    std::unordered_map<Luau::AstLocal*, std::pair<size_t, const Module*>> byLocal;
    for (size_t k = 0; k < sites.size(); ++k)
        byLocal[sites[k].stat->vars.data[0]] = {k, sites[k].module};
    Uses all(byLocal, sites.size(), assigned.targets);
    result.root->visit(&all);

    std::string used;
    std::unordered_map<size_t, std::vector<Luau::AstStat*>> inserted; // After each site's index.
    Replace replace;
    std::vector<size_t> order;                   // A site's copies, each after the ones it calls.
    std::vector<char> state;                     // By function: 1 while on the walk, 2 once placed.
    std::vector<size_t> touched;                 // The functions `state` marks.
    std::vector<std::pair<size_t, size_t>> walk; // A function and its next callee.
    for (size_t k = 0; k < sites.size() && locals < kLocalBudget; ++k)
    {
        const Site& site = sites[k];
        const Module& module = *site.module;
        const Uses::Found& uses = all.found[k];
        if (uses.calls.empty() && uses.reads.empty())
            continue;

        // The copies, each after the ones it calls: a depth-first walk on a stack of its own, which
        // counts the locals each copy takes as it is reached and stops once the site cannot fit.
        // The walk's vectors are kept across sites: each resets only the entries the last one touched.
        for (size_t f : touched)
            state[f] = 0;
        touched.clear();
        order.clear();
        walk.clear();
        if (state.size() < module.functions.size())
            state.resize(module.functions.size(), 0);
        size_t added = 1; // The module's own local.
        bool fits = true;
        const auto reach = [&](size_t f) {
            if (state[f] == 2)
                return true;
            if (state[f] == 1) // A cycle: summaries have none, but a copy cannot follow its own caller.
                return false;
            state[f] = 1;
            touched.push_back(f);
            added += 1 + module.functions[f].bound.size() + module.functions[f].callBound.size();
            if (locals + added > kLocalBudget)
                return false;
            walk.push_back({f, 0});
            return true;
        };
        for (size_t c = 0; fits && c < uses.calls.size(); ++c)
        {
            fits = reach(module.exports.at(uses.calls[c]->func->as<Luau::AstExprIndexName>()->index.value));
            while (fits && !walk.empty())
            {
                const size_t f = walk.back().first;
                const auto& callees = module.functions[f].callCopies;
                if (walk.back().second == callees.size())
                {
                    state[f] = 2;
                    order.push_back(f);
                    walk.pop_back();
                    continue;
                }
                const std::string& id = callees[walk.back().second++].second;
                if (auto dep = module.byId.find(id); dep != module.byId.end() && dep->second != f)
                    fits = reach(dep->second);
            }
        }
        if (!fits)
            continue;
        // A global the importer assigns can read differently in its environment than in the module's.
        bool stable = true;
        for (size_t f : order)
        {
            std::string path;
            for (const auto& encoded : module.functions[f].paths)
                if (unhex(encoded, path) && assigned.globals.count(path.substr(0, path.find('.'))))
                    stable = false;
        }
        if (!stable)
            continue;
        locals += added;

        const Luau::Location at = site.stat->location;
        std::string token = "l3i-exports 2\nspec " + hex(module.specifier) + "\nhash " + module.hash + "\n";
        std::set<std::string> constants;
        for (Luau::AstExprIndexName* read : uses.reads)
            constants.insert(read->index.value);
        for (const auto& name : constants)
        {
            const Constant& constant = module.constants.at(name);
            token += "c " + name + " " + constant.kind + " " + constant.value + "\n";
        }
        std::vector<Luau::AstLocal*> vars{site.stat->vars.data[0]};
        std::unordered_map<std::string, Luau::AstLocal*> copies; // By id.
        std::vector<Luau::AstStat*> statements;
        bool parsed = true;
        // Each kind of line in a section of its own, in this order, so the guard reads a kind
        // without passing the others; within a kind, the order of `order`.
        std::string fLines, vLines, uLines, pLines, bLines;
        for (size_t f : order)
        {
            const Function& function = module.functions[f];
            fLines += function.exported ? "f " + function.id + " e " + function.name + "\n" : "f " + function.id + " h\n";
            vLines += "v " + function.id + " " + function.fingerprint + " " + function.nups + " " + function.nparams + " " + function.vararg + "\n";
            for (const auto& [upvalue, child] : function.edges)
                if (auto dep = module.byId.find(child); dep != module.byId.end() && state[dep->second] == 2)
                    uLines += "u " + function.id + " " + upvalue + " " + child + "\n";
            for (const auto& path : function.paths)
                pLines += "p " + function.id + " " + path + "\n";

            // Placeholders are locals of the copy's own parse, then rebound.
            std::string text;
            std::vector<std::pair<std::string, Luau::AstLocal*>> placeholders;
            const auto bind = [&](const std::string& placeholder, const std::string& upvalue) {
                Luau::AstLocal* local = allocator.alloc<Luau::AstLocal>(names.getOrAdd(placeholder.c_str()), at, nullptr, 0, 0, nullptr);
                vars.push_back(local);
                bLines += "b " + function.id + " " + upvalue + "\n";
                placeholders.push_back({placeholder, local});
            };
            for (const auto& [name, upvalue] : function.bound)
                bind(std::string(kBound) + name, upvalue);
            for (const auto& [name, upvalue] : function.callBound)
                bind(std::string(kCall) + name, upvalue);
            for (const auto& [name, id] : function.callCopies)
                placeholders.push_back({std::string(kCall) + name, copies.count(id) ? copies[id] : nullptr});
            for (const auto& [placeholder, local] : placeholders)
                text += (text.empty() ? "local " : ", ") + placeholder;
            text += (text.empty() ? "" : "\n") + std::string(function.native ? "@native " : "") + "local function " + function.name +
                    function.text;
            Luau::ParseResult copy = Luau::Parser::parse(text.data(), text.size(), names, allocator);
            Luau::AstStatLocalFunction* stat =
                copy.errors.empty() && copy.root->body.size >= 1 ? copy.root->body.data[copy.root->body.size - 1]->as<Luau::AstStatLocalFunction>() : nullptr;
            if (!stat)
            {
                parsed = false;
                break;
            }
            Rebind rebind;
            if (copy.root->body.size == 2)
            {
                auto declared = copy.root->body.data[0]->as<Luau::AstStatLocal>();
                for (size_t i = 0; declared && i < declared->vars.size && i < placeholders.size(); ++i)
                    rebind.to[declared->vars.data[i]] = placeholders[i].second ? placeholders[i].second : stat->name;
            }
            stat->func->body->visit(&rebind);
            Relocate relocate;
            relocate.location = at;
            stat->visit(&relocate);
            copies[function.id] = stat->name;
            statements.push_back(stat);
        }
        if (!parsed)
            continue;
        token += fLines + vLines + uLines + pLines + bLines;

        // The guard takes what `require` returned and hands back the module and the bound values.
        std::vector<Luau::AstExpr*> args{site.stat->values.data[0],
            allocator.alloc<Luau::AstExprConstantString>(at, chars(allocator, token), Luau::AstExprConstantString::QuoteStyle::QuotedSimple)};
        Luau::AstExpr* guard = allocator.alloc<Luau::AstExprGlobal>(at, names.getOrAdd(kGuard));
        Luau::AstExpr* wrapped = allocator.alloc<Luau::AstExprCall>(
            at, guard, array(allocator, args), false, false, Luau::AstArray<Luau::AstTypeOrPack>{}, at);
        site.stat->vars = array(allocator, vars);
        site.stat->values = array(allocator, std::vector<Luau::AstExpr*>{wrapped});
        inserted[site.index] = statements;
        for (Luau::AstExprCall* call : uses.calls)
        {
            auto index = call->func->as<Luau::AstExprIndexName>();
            const Function& function = module.functions[module.exports.at(index->index.value)];
            // The copy is a top-level local as the module's is: an upvalue exactly where that is.
            const bool upvalue = index->expr->as<Luau::AstExprLocal>()->upvalue;
            call->func = allocator.alloc<Luau::AstExprLocal>(call->func->location, copies.at(function.id), upvalue);
            // A copy of a native function is inlined into its caller, where it runs as the caller
            // does: the caller is made native too, so the export's native intent is kept.
            if (Luau::AstExprFunction* caller = all.owner.at(call); function.native && caller && !caller->hasNativeAttribute())
            {
                std::vector<Luau::AstAttr*> attributes(caller->attributes.begin(), caller->attributes.end());
                attributes.push_back(allocator.alloc<Luau::AstAttr>(
                    caller->location, Luau::AstAttr::Type::Native, Luau::AstArray<Luau::AstExpr*>{}));
                caller->attributes = array(allocator, attributes);
            }
        }
        for (Luau::AstExprIndexName* read : uses.reads)
            if (Luau::AstExpr* constant = constantExpr(allocator, read->location, module.constants.at(read->index.value)))
                replace.with[read] = constant;
        used += hex(module.specifier) + "\n";
    }
    if (used.empty())
        return used;
    result.root->visit(&replace);
    std::vector<Luau::AstStat*> body;
    for (size_t i = 0; i < result.root->body.size; ++i)
    {
        body.push_back(result.root->body.data[i]);
        if (auto it = inserted.find(i); it != inserted.end())
            body.insert(body.end(), it->second.begin(), it->second.end());
    }
    result.root->body = array(allocator, body);
    return used;
}
} // namespace L3i::Exports
