#include "surface_constructs.h"

#include "Luau/Ast.h"
#include "Luau/Lexer.h"
#include "Luau/Parser.h"

#include <algorithm>
#include <cctype>

namespace L3i::Surface
{
namespace
{
using T = Luau::Lexeme;

struct Token
{
    int type;
    Range range;
};

std::vector<Token> lex(std::string_view source)
{
    std::vector<size_t> lines{0};
    for (size_t i = 0; i < source.size(); ++i)
        if (source[i] == '\n') lines.push_back(i + 1);
    Luau::Allocator allocator;
    Luau::AstNameTable names(allocator);
    Luau::Lexer lexer(source.data(), source.size(), names);
    std::vector<Token> tokens;
    tokens.reserve(source.size() / 5 + 16);
    for (;;)
    {
        const auto& token = lexer.next();
        const auto offset = [&](Luau::Position p) { return lines[p.line] + p.column; };
        tokens.push_back({token.type, {offset(token.location.begin), offset(token.location.end)}});
        if (token.type == T::Eof) return tokens;
    }
}

// Whether the token leaves an expression to come, so an `if` after it is an if-expression.
bool expressionExpected(int t)
{
    switch (t)
    {
    case '+': case '-': case '*': case '/': case T::FloorDiv: case '%': case '^': case T::Dot2: case T::Equal: case T::NotEqual:
    case '<': case T::LessEqual: case '>': case T::GreaterEqual: case T::ReservedAnd: case T::ReservedOr: case T::ReservedNot: case '#':
    case '=': case '(': case '[': case '{': case ',': case T::ReservedReturn: case T::ReservedIn: case T::ReservedIf:
    case T::ReservedElseif: case T::ReservedWhile: case T::ReservedUntil: case T::InterpStringBegin: case T::InterpStringMid:
        return true;
    default:
        return t >= T::AddAssign && t <= T::ConcatAssign;
    }
}

// One pass over the tokens with the open blocks, brackets and if-expressions on a stack: enough
// to tell whose `else` an `else` is. Broken nesting ends the pass; Luau reports it.
class Scanner
{
public:
    Scanner(std::string_view source)
        : source(source), tokens(lex(source))
    {
        out.masked = std::string(source);
    }

    Candidates run()
    {
        open.push_back({Kind::Block});
        for (size_t i = 0; i < tokens.size() && !broken; ++i)
            step(i);
        return std::move(out);
    }

private:
    enum class Kind { Block, Repeat, If, IfExpression, Bracket, Handler };
    struct Open
    {
        Kind kind;
        int close = 0;              // Brackets: the closing token.
        bool comprehension = false; // Brackets: `[for`.
        bool hadElse = false;       // If statements.
        size_t local = SIZE_MAX;    // Blocks: the token of the last `local` in this block (or branch).
        size_t construct = SIZE_MAX; // Handlers: the candidate.
    };

    std::string_view source;
    std::vector<Token> tokens;
    std::vector<Open> open;
    Candidates out;
    bool broken = false;
    size_t expressionElse = SIZE_MAX; // The last `else` an if-expression took.

    int type(size_t i) const { return i < tokens.size() ? tokens[i].type : int(T::Eof); }
    int previous(size_t i) const { return i ? tokens[i - 1].type : int(T::Eof); }
    static bool block(Kind kind) { return kind == Kind::Block || kind == Kind::Repeat || kind == Kind::If || kind == Kind::Handler; }

    bool ifExpression(size_t i) const
    {
        const Open& top = open.back();
        if (top.kind == Kind::IfExpression) return true;
        return expressionExpected(previous(i)) || expressionElse == i - 1;
    }

    // Pops to the innermost block, which an `end` or `until` closes.
    bool popToBlock()
    {
        while (!open.empty() && !block(open.back().kind)) open.pop_back();
        return open.size() > 1;
    }

    void mask(Range range, std::string_view text)
    {
        for (size_t at = range.begin; at < range.end; ++at)
            out.masked[at] = at - range.begin < text.size() ? text[at - range.begin] : ' ';
    }

    void step(size_t i)
    {
        Open& top = open.back();
        switch (tokens[i].type)
        {
        case '(': case '[': case '{':
            open.push_back({Kind::Bracket, tokens[i].type == '(' ? ')' : tokens[i].type == '[' ? ']' : '}',
                tokens[i].type == '[' && type(i + 1) == T::ReservedFor});
            return;
        case T::InterpStringBegin:
            open.push_back({Kind::Bracket, T::InterpStringEnd});
            return;
        case ')': case ']': case '}': case T::InterpStringEnd:
            while (open.back().kind == Kind::IfExpression) open.pop_back();
            if (open.back().kind != Kind::Bracket || open.back().close != tokens[i].type) broken = true;
            else open.pop_back();
            return;
        case T::ReservedFunction: case T::ReservedDo:
            open.push_back({Kind::Block});
            return;
        case T::ReservedRepeat:
            open.push_back({Kind::Repeat});
            return;
        case T::ReservedLocal:
            if (block(top.kind) && type(i + 1) != T::ReservedFunction) top.local = i;
            return;
        case T::ReservedIf:
            // A comprehension's filter is neither kind of `if`.
            if (top.kind == Kind::Bracket && top.comprehension && !expressionExpected(previous(i))) return;
            open.push_back({ifExpression(i) || top.kind == Kind::Bracket ? Kind::IfExpression : Kind::If});
            return;
        case T::ReservedElseif:
            if (top.kind == Kind::If) top.local = SIZE_MAX;
            return;
        case T::ReservedThen:
            if (top.kind == Kind::If) top.local = SIZE_MAX;
            return;
        case T::ReservedElse:
            if (top.kind == Kind::IfExpression)
            {
                open.pop_back();
                expressionElse = i;
            }
            else if (top.kind == Kind::If && !top.hadElse)
            {
                top.hadElse = true;
                top.local = SIZE_MAX;
            }
            else if (block(top.kind) && top.local != SIZE_MAX)
            {
                mask(tokens[i].range, "  do");
                out.elses.push_back({tokens[top.local].range, tokens[i].range, {}, type(top.local + 1) == '{'});
                top.local = SIZE_MAX;
                Open handler{Kind::Handler};
                handler.construct = out.elses.size() - 1;
                open.push_back(handler);
            }
            return;
        case T::ReservedEnd:
        case T::ReservedUntil:
            if (!popToBlock())
            {
                broken = true;
                return;
            }
            if (open.back().kind == Kind::Handler && tokens[i].type == T::ReservedEnd)
                out.elses[open.back().construct].end = tokens[i].range;
            open.pop_back();
            return;
        default:
            return;
        }
    }
};

// Generated positions of Luau's tree as source offsets.
class Mapping
{
public:
    Mapping(const std::string& text, const std::vector<Segment>& segments)
        : segments(segments), size(text.size())
    {
        for (size_t i = 0; i < text.size(); ++i)
            if (text[i] == '\n') starts.push_back(i + 1);
    }
    size_t begin(Luau::Position position) const
    {
        const size_t at = offset(position);
        auto it = std::upper_bound(segments.begin(), segments.end(), at, [](size_t value, const Segment& s) { return value < s.begin; });
        if (it == segments.begin()) return SIZE_MAX;
        const Segment& segment = *--it;
        return segment.copied ? segment.originalBegin + (at - segment.begin) : segment.originalBegin;
    }
    // The end of a range: the byte before it is the range's last.
    size_t end(Luau::Position position) const
    {
        const size_t at = offset(position);
        if (at == 0) return 0;
        auto it = std::upper_bound(segments.begin(), segments.end(), at - 1, [](size_t value, const Segment& s) { return value < s.begin; });
        if (it == segments.begin()) return SIZE_MAX;
        const Segment& segment = *--it;
        return segment.copied ? segment.originalBegin + (at - segment.begin) : segment.originalEnd;
    }
    Range range(const Luau::Location& location) const { return {begin(location.begin), end(location.end)}; }

private:
    size_t offset(Luau::Position p) const { return p.line < starts.size() ? starts[p.line] + p.column : size; }
    const std::vector<Segment>& segments;
    std::vector<size_t> starts{0};
    size_t size;
};

Part literal(std::string text) { return {Part::Literal, std::move(text), 0}; }
Part operation(std::string text) { return {Part::Operation, std::move(text), 0}; }

class Locator final : public Luau::AstVisitor
{
public:
    Locator(const Candidates& candidates, const Mapping& map, bool clean, Document& document)
        : candidates(candidates), map(map), clean(clean), document(document), found(candidates.elses.size())
    {
    }

    bool visit(Luau::AstStatBlock* node) override
    {
        for (size_t i = 0; i + 1 < node->body.size; ++i)
            if (auto* handler = node->body.data[i + 1]->as<Luau::AstStatBlock>())
                localElse(node->body.data[i], handler);
        return true;
    }

    void finish()
    {
        for (size_t k = 0; k < found.size(); ++k)
            if (!found[k])
                error(candidates.elses[k].token, "expected 'else' right after the values of a local declaration");
    }

private:
    const Candidates& candidates;
    const Mapping& map;
    bool clean; // Luau reported no syntax error.
    Document& document;
    std::vector<bool> found;

    void error(Range range, std::string message) { document.errors.push_back({range, std::move(message)}); }

    void localElse(Luau::AstStat* statement, Luau::AstStatBlock* handler)
    {
        const size_t at = map.begin(handler->location.begin);
        const auto it = std::find_if(candidates.elses.begin(), candidates.elses.end(),
            [&](const ElseCandidate& candidate) { return candidate.token.begin + 2 == at; });
        auto* local = statement->as<Luau::AstStatLocal>();
        if (it == candidates.elses.end() || !local || local->vars.size == 0) return;
        const size_t index = size_t(it - candidates.elses.begin());
        if (found[index]) return;
        found[index] = true;
        const Luau::AstLocal* first = local->vars.data[0];
        const Range name = map.range(first->location);
        if (it->pattern) error(it->token, "a record pattern declaration cannot have an 'else'");
        else if (local->isExported || local->isConst)
            error(it->token, std::string("'") + (local->isExported ? "export local" : "const") + "' declarations cannot have an 'else'");
        else if (local->values.size == 0) error(it->token, "a local declaration with an 'else' needs a value");
        else if (it->end.empty()) error(it->token, "expected 'end' to close the local declaration's 'else'");
        if (it->pattern || local->values.size == 0) return;

        LocalElse construct;
        construct.local = it->local;
        construct.token = it->token;
        construct.end = it->end;
        construct.name = name;
        document.localElses.push_back(construct);
        document.rewrites.push_back({it->token, Rewrite::Replace, it->token, {literal(" if not " + std::string(first->name.value) + " then")}});
        if (it->end.empty()) return;
        // A handler that does not leave would let the rest of the block run with no value.
        const Luau::AstStat* last = handler->body.size ? handler->body.data[handler->body.size - 1] : nullptr;
        if (last && (last->is<Luau::AstStatReturn>() || last->is<Luau::AstStatBreak>() || last->is<Luau::AstStatContinue>()))
            return;
        if (last && last->is<Luau::AstStatExpr>())
            document.rewrites.push_back({{it->end.begin, it->end.begin}, Rewrite::Raise, it->end,
                {operation("_error"), literal("(\"JSL local-else handler must leave the scope\") ")}});
        else if (clean)
            error(it->token, "the 'else' of a local declaration must end with return, break, continue or a call that does not return");
    }
};
}

std::vector<Range> comments(std::string_view source)
{
    std::vector<size_t> lines{0};
    for (size_t i = 0; i < source.size(); ++i)
        if (source[i] == '\n') lines.push_back(i + 1);
    Luau::Allocator allocator;
    Luau::AstNameTable names(allocator);
    Luau::Lexer lexer(source.data(), source.size(), names);
    lexer.setSkipComments(false);
    std::vector<Range> out;
    for (;;)
    {
        const auto& token = lexer.next();
        if (token.type == T::Eof) return out;
        if (token.type == T::Comment || token.type == T::BlockComment || token.type == T::BrokenComment)
            out.push_back({lines[token.location.begin.line] + token.location.begin.column,
                lines[token.location.end.line] + token.location.end.column});
    }
}

bool mayHaveConstructs(std::string_view source)
{
    return source.find("else") != std::string_view::npos && source.find("local") != std::string_view::npos;
}

Candidates scanConstructs(std::string_view source)
{
    return mayHaveConstructs(source) ? Scanner(source).run() : Candidates{std::string(source), {}};
}

void locateConstructs(const Candidates& candidates, const std::string& text, const std::vector<Segment>& segments, Document& document)
{
    Luau::Allocator allocator;
    Luau::AstNameTable names(allocator);
    const Luau::ParseResult parsed = Luau::Parser::parse(text.data(), text.size(), names, allocator);
    if (!parsed.root) return;
    const Mapping map(text, segments);
    Locator locator(candidates, map, parsed.errors.empty(), document);
    parsed.root->visit(&locator);
    if (parsed.errors.empty()) locator.finish();
    std::stable_sort(document.rewrites.begin(), document.rewrites.end(), [](const Rewrite& a, const Rewrite& b) {
        return a.range.begin != b.range.begin ? a.range.begin < b.range.begin : a.kind < b.kind;
    });
}
}
