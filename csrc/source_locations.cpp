// This file is part of l3i and is licensed under MIT OR Apache-2.0.
#include "source_locations.h"

#include "Luau/Ast.h"
#include "Luau/DenseHash.h"
#include "Luau/ParseResult.h"

#include <algorithm>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace L3i::Surface
{
namespace
{
class LocationRemapper final : public Luau::AstVisitor
{
public:
    LocationRemapper(const SourceMap& map, bool skipUnchanged)
        : map(map)
        , skipUnchanged(skipUnchanged)
    {
    }

    void remap(Luau::Location& location) const
    {
        // Map the whole range: provenance may be non-monotonic, so independently
        // mapping its endpoints would not necessarily produce an ordered span.
        bool unchanged = false;
        const Span original = map.originalSpan(
            {
                {location.begin.line, location.begin.column},
                {location.end.line, location.end.column},
            },
            unchanged, cursor);
        location = Luau::Location(
            Luau::Position(original.begin.line, original.begin.column),
            Luau::Position(original.end.line, original.end.column)
        );
    }

    bool visit(Luau::AstNode* node) override
    {
        // Every location of a subtree lies inside its root's span (a function's span starts at
        // its attributes), so a subtree that maps to itself needs no walk. One lookup gives both.
        bool unchanged = false;
        const Span original = map.originalSpan(
            {{node->location.begin.line, node->location.begin.column}, {node->location.end.line, node->location.end.column}}, unchanged,
            cursor);
        if (skipUnchanged && unchanged)
            return false;
        if (!nodes.try_insert(node))
            return false;

        node->location = Luau::Location(
            Luau::Position(original.begin.line, original.begin.column), Luau::Position(original.end.line, original.end.column));

        if (auto* expr = node->as<Luau::AstExprLocal>())
            remapLocal(expr->local);
        else if (auto* expr = node->as<Luau::AstExprCall>())
            remap(expr->argLocation);
        else if (auto* expr = node->as<Luau::AstExprIndexName>())
        {
            remap(expr->indexLocation);
            remap(expr->opPosition);
        }
        else if (auto* expr = node->as<Luau::AstExprFunction>())
        {
            if (expr->vararg)
                remap(expr->varargLocation);
            remap(expr->argLocation);
            remapLocal(expr->self);
            for (Luau::AstLocal* arg : expr->args)
                remapLocal(arg);
            visitFunctionMetadata(expr);
            // Stock traversal visits the body, including its independent end location.
        }
        else if (auto* expr = node->as<Luau::AstExprIfElse>())
        {
            remap(expr->conditionKeywordLocation);
            remap(expr->conditionEqualsLocation);
            remapLocal(expr->conditionLocal);
        }
        else if (auto* stat = node->as<Luau::AstStatIf>())
        {
            remap(stat->thenLocation);
            remap(stat->elseLocation);
            remap(stat->conditionKeywordLocation);
            remap(stat->conditionEqualsLocation);
            remapLocal(stat->conditionLocal);
        }
        else if (auto* stat = node->as<Luau::AstStatWhile>())
        {
            if (stat->hasDo)
                remap(stat->doLocation);
            remap(stat->conditionKeywordLocation);
            remap(stat->conditionEqualsLocation);
            remapLocal(stat->conditionLocal);
        }
        else if (auto* stat = node->as<Luau::AstStatFor>())
        {
            remapLocal(stat->var);
            if (stat->hasDo)
                remap(stat->doLocation);
        }
        else if (auto* stat = node->as<Luau::AstStatForIn>())
        {
            for (Luau::AstLocal* var : stat->vars)
                remapLocal(var);
            if (stat->hasIn)
                remap(stat->inLocation);
            if (stat->hasDo)
                remap(stat->doLocation);
        }
        else if (auto* stat = node->as<Luau::AstStatLocal>())
        {
            remap(stat->keywordLocation);
            remap(stat->equalsSignLocation);
            for (Luau::AstLocal* var : stat->vars)
                remapLocal(var);
        }
        else if (auto* stat = node->as<Luau::AstStatLocalFunction>())
        {
            remap(stat->constKeywordBegin);
            remapLocal(stat->name);
        }
        else if (auto* stat = node->as<Luau::AstStatTypeAlias>())
            remap(stat->nameLocation);
        else if (auto* stat = node->as<Luau::AstStatTypeFunction>())
            remap(stat->nameLocation);
        else if (auto* stat = node->as<Luau::AstStatDeclareGlobal>())
            remap(stat->nameLocation);
        else if (auto* stat = node->as<Luau::AstStatDeclareFunction>())
        {
            remap(stat->nameLocation);
            if (stat->vararg)
                remap(stat->varargLocation);
            for (size_t i = 0; i < stat->paramNames.size; ++i)
                remap(stat->paramNames.data[i].second);
            visitFunctionMetadata(stat);
        }
        else if (auto* stat = node->as<Luau::AstStatClass>())
        {
            // A `class a.b` name is an expression, remapped where the walk visits it.
            if (stat->declModifier != Luau::AstStatClass::DeclModifier::None)
                remapLocal(stat->localName);
            for (size_t i = 0; i < stat->members.size; ++i)
            {
                Luau::visit(
                    Luau::overloaded{
                        [&](Luau::AstClassProperty& property)
                        {
                            remap(property.qualifierLocation);
                            remap(property.nameLocation);
                            remap(property.typeColonLocation);
                        },
                        [&](Luau::AstClassMethod& method)
                        {
                            remap(method.qualifierLocation);
                            remap(method.keywordLocation);
                            remap(method.nameLocation);
                        },
                    },
                    stat->members.data[i]
                );
            }
        }
        else if (auto* stat = node->as<Luau::AstStatDeclareExternType>())
        {
            for (size_t i = 0; i < stat->props.size; ++i)
            {
                remap(stat->props.data[i].location);
                remap(stat->props.data[i].nameLocation);
            }
            // Stock traversal omits the extern type's indexer entirely.
            remapIndexer(stat->indexer);
        }
        else if (auto* type = node->as<Luau::AstTypeReference>())
        {
            remap(type->prefixLocation);
            remap(type->nameLocation);
            remapLocal(type->prefixLocal);
        }
        else if (auto* type = node->as<Luau::AstTypeTable>())
        {
            for (size_t i = 0; i < type->props.size; ++i)
            {
                remap(type->props.data[i].location);
                remap(type->props.data[i].accessLocation);
            }
            remapIndexer(type->indexer);
        }
        else if (auto* type = node->as<Luau::AstTypeFunction>())
        {
            for (size_t i = 0; i < type->argNames.size; ++i)
            {
                if (type->argNames.data[i])
                    remap(type->argNames.data[i]->second);
            }
            visitFunctionMetadata(type);
        }

        return true;
    }

    // Luau intentionally disables annotation traversal in its base visitor.
    bool visit(Luau::AstType* node) override { return visit(static_cast<Luau::AstNode*>(node)); }
    bool visit(Luau::AstTypePack* node) override { return visit(static_cast<Luau::AstNode*>(node)); }

private:
    const SourceMap& map;
    bool skipUnchanged;
    mutable size_t cursor = 0; // The walk is roughly in source order: lookups start where the last ended.
    // Each reachable object is remapped once; open addressing, not a node per entry.
    Luau::DenseHashSet<Luau::AstNode*> nodes;
    Luau::DenseHashSet<Luau::AstLocal*> locals;
    Luau::DenseHashSet<Luau::AstTableIndexer*> indexers;

    void remap(Luau::Position& position) const
    {
        if (position == Luau::Position::missing())
            return;
        const Position original = map.originalPosition({position.line, position.column});
        position = Luau::Position(original.line, original.column);
    }

    void remap(std::optional<Luau::Location>& location) const
    {
        if (location)
            remap(*location);
    }

    void visitNode(Luau::AstNode* node)
    {
        if (node)
            node->visit(this);
    }

    void remapLocal(Luau::AstLocal* local)
    {
        // Shadow links can reference locals outside the immediate subtree, and a chain is as
        // long as a name has redeclarations, so it is walked, not recursed. Annotations come
        // after the whole chain is marked: `local x: typeof(x)` reaches the previous x through
        // its annotation, which must find it done rather than start a nested walk.
        Luau::AstLocal* const first = local;
        while (local && locals.try_insert(local))
        {
            remap(local->location);
            local = local->shadow;
        }
        for (Luau::AstLocal* at = first; at != local; at = at->shadow)
            visitNode(at->annotation);
    }

    void remapIndexer(Luau::AstTableIndexer* indexer)
    {
        if (!indexer || !indexers.try_insert(indexer))
            return;
        remap(indexer->location);
        remap(indexer->accessLocation);
        visitNode(indexer->indexType);
        visitNode(indexer->resultType);
    }

    template<typename Function>
    void visitFunctionMetadata(Function* function)
    {
        // These edges are omitted by the stock function visitors. Generic
        // visitors in turn traverse their default types/type packs.
        for (Luau::AstAttr* attribute : function->attributes)
            visitNode(attribute);
        for (Luau::AstGenericType* generic : function->generics)
            visitNode(generic);
        for (Luau::AstGenericTypePack* generic : function->genericPacks)
            visitNode(generic);
    }
};

// Walks in Luau's value-tracking order, which is the order the code runs in for this purpose:
// every statement before a read is seen before it, nested ones included, as a `repeat` body is
// before its `until`. A read's end is the line a call through it is attributed to, so reads
// move only where one local's reads would otherwise go backwards; statements give way instead.
class LocalReadOrder final : public Luau::AstVisitor
{
public:
    explicit LocalReadOrder(Luau::Allocator& allocator) : allocator(allocator) {}

    bool visit(Luau::AstStat* stat) override
    {
        events.push_back({stat, nullptr});
        return true;
    }

    // Luau takes a call's line from the end of what it calls: note the calls that end is raised for.
    bool visit(Luau::AstExprCall* call) override
    {
        Luau::AstExprLocal* callee = call->func->as<Luau::AstExprLocal>();
        const Luau::Location written = call->func->location;
        call->func->visit(this);
        if (callee && callee->location.end.line != written.end.line) raised.push_back({call, callee->local, written});
        for (Luau::AstExpr* argument : call->args)
            argument->visit(this);
        return false;
    }

    // A group around the callee keeps its call's line, and compiles to what it holds. Not where
    // Luau asks what the local itself is: a builtin would lose its fast call, and a function the
    // return type that native code goes by.
    void keepLines(Luau::AstStatBlock* root)
    {
        if (raised.empty()) return;
        struct Known final : Luau::AstVisitor
        {
            Luau::DenseHashSet<Luau::AstLocal*> locals;
            Luau::DenseHashSet<Luau::AstLocal*> libraries; // Such as `local m = math` or `math or other`.
            // As Luau follows a local to the builtin it holds. It has none for `error`.
            bool builtin(Luau::AstExpr* value) const
            {
                if (auto* global = value->as<Luau::AstExprGlobal>()) return global->name != "error";
                if (auto* local = value->as<Luau::AstExprLocal>()) return locals.contains(local->local);
                auto* index = value->as<Luau::AstExprIndexName>();
                if (!index) return false;
                auto* base = index->expr->as<Luau::AstExprLocal>();
                return index->expr->is<Luau::AstExprGlobal>() || (base && libraries.contains(base->local));
            }
            bool visit(Luau::AstStatLocal* stat) override
            {
                for (size_t i = 0; i < stat->vars.size && i < stat->values.size; ++i)
                {
                    Luau::AstExpr* value = stat->values.data[i];
                    if (builtin(value)) locals.insert(stat->vars.data[i]);
                    auto* either = value->as<Luau::AstExprBinary>();
                    if (either && either->op == Luau::AstExprBinary::Or) value = either->left;
                    if (value->is<Luau::AstExprGlobal>()) libraries.insert(stat->vars.data[i]);
                }
                return true;
            }
            bool visit(Luau::AstStatLocalFunction* stat) override
            {
                if (stat->func->returnAnnotation) locals.insert(stat->name);
                return true;
            }
        } known;
        root->visit(&known);
        for (const Raised& at : raised)
            if (!known.locals.contains(at.callee))
                at.call->func = allocator.alloc<Luau::AstExprGroup>(at.written, at.call->func);
    }

    bool visit(Luau::AstExprFunction* function) override
    {
        // Liveness compares a function's statements with reads of its own locals only; an
        // enclosing function's locals are upvalues here, which Luau never frees early.
        std::vector<Event> outer = std::move(events);
        events.clear();
        function->body->visit(this);
        settle();
        events = std::move(outer);
        return false;
    }

    bool visit(Luau::AstExprLocal* read) override
    {
        if (Luau::AstExprLocal* const* previous = lastReads.find(read->local))
            read->location.end = std::max(read->location.end, (*previous)->location.end);
        lastReads[read->local] = read;
        events.push_back({nullptr, read});
        return false;
    }

    // No statement of the current function begins past a read that follows it.
    void settle()
    {
        std::optional<Luau::Position> earliest;
        for (auto event = events.rbegin(); event != events.rend(); ++event)
            if (event->read)
                earliest = earliest ? std::min(*earliest, event->read->location.end) : event->read->location.end;
            else if (earliest && event->stat->location.begin > *earliest)
                event->stat->location.begin = *earliest;
        events.clear();
    }

private:
    struct Event
    {
        Luau::AstStat* stat;
        Luau::AstExprLocal* read;
    };
    Luau::Allocator& allocator;
    std::vector<Event> events;
    Luau::DenseHashMap<Luau::AstLocal*, Luau::AstExprLocal*> lastReads;
    struct Raised
    {
        Luau::AstExprCall* call;
        Luau::AstLocal* callee;
        Luau::Location written;
    };
    std::vector<Raised> raised;
};
} // namespace

void orderLocalReads(Luau::ParseResult& result, Luau::Allocator& allocator)
{
    LocalReadOrder order(allocator);
    if (!result.root)
        return;
    result.root->visit(&order);
    order.settle();
    order.keepLines(result.root);
}

std::string originalParseMessage(std::string text, Position context, const SourceMap& map)
{
    // Match known Luau parser templates, never arbitrary numbers in quoted input.
    const size_t close = text.find(" (to close ");
    const size_t got = text.find(", got ");
    if (text.substr(0, 9) == "Expected " && close != std::string::npos && close < got)
    {
        const size_t at = text.find(" at ", close);
        if (at != std::string::npos && at < got)
            text = map.referenceText(std::move(text), at + 1, context);
        const size_t suggestion = text.rfind("; did you forget to close ");
        if (suggestion != std::string::npos && text.back() == '?')
        {
            const size_t suggestedAt = text.find(" at ", suggestion);
            if (suggestedAt != std::string::npos)
                text = map.referenceText(std::move(text), suggestedAt + 1, context);
        }
    }
    const size_t identifierEnd = text.find('\'', 1);
    constexpr std::string_view classTemplate = " refers to a class and cannot be used as a variable name (defined on line ";
    if (!text.empty() && text.front() == '\'' && identifierEnd != std::string::npos
        && text.compare(identifierEnd + 1, classTemplate.size(), classTemplate) == 0 && text.back() == ')')
    {
        const size_t number = identifierEnd + 1 + classTemplate.size();
        if (number < text.size() - 1
            && std::all_of(text.begin() + number, text.end() - 1, [](char c) { return c >= '0' && c <= '9'; }))
            text = map.referenceText(std::move(text), number - 8, context);
    }
    return text;
}

void remapLocations(Luau::ParseResult& result, const SourceMap& map, bool skipUnchanged)
{
    if (map.empty())
        return;
    LocationRemapper remapper(map, skipUnchanged);
    if (result.root)
        result.root->visit(&remapper);

    for (Luau::Comment& comment : result.commentLocations)
        remapper.remap(comment.location);
    for (Luau::HotComment& comment : result.hotcomments)
        remapper.remap(comment.location);
    for (Luau::ParseError& error : result.errors)
    {
        Luau::Location location = error.getLocation();
        std::string message = originalParseMessage(error.getMessage(), {location.begin.line, location.begin.column}, map);
        remapper.remap(location);
        error = Luau::ParseError(location, std::move(message));
    }
    result.lines = map.originalLines();
}
} // namespace L3i::Surface
