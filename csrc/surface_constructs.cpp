#include "surface_constructs.h"

#include "Luau/Ast.h"
#include "Luau/Lexer.h"
#include "Luau/Parser.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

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
    lexer.setSkipComments(true);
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

bool expressionEnd(int t)
{
    return t == T::Name || t == T::Number || t == T::QuotedString || t == T::RawString || t == T::InterpStringSimple ||
        t == T::InterpStringEnd || t == T::ReservedNil || t == T::ReservedTrue || t == T::ReservedFalse || t == T::Dot3 || t == ')' ||
        t == ']' || t == '}';
}

// The bytes a layout kind takes; 0 for none.
size_t kindSize(std::string_view kind)
{
    if (kind == "u8" || kind == "i8") return 1;
    if (kind == "u16" || kind == "i16") return 2;
    if (kind == "u32" || kind == "i32" || kind == "f32") return 4;
    if (kind == "f64") return 8;
    return kind == "f32x3" ? 12 : 0;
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
        pairBrackets();
        pairAngles();
        budget = tokens.size() * 64;
        open.push_back({Kind::Block});
        for (size_t i = 0; i < tokens.size() && !broken; i = std::max(next, i + 1))
        {
            next = 0;
            step(i);
        }
        // A match that begins with a function literal was found after what the function holds.
        const auto before = [](const auto& a, const auto& b) { return a.keyword.begin < b.keyword.begin; };
        if (!std::is_sorted(out.matches.begin(), out.matches.end(), before))
        {
            std::sort(out.matches.begin(), out.matches.end(), before);
            std::stable_sort(out.masks.begin(), out.masks.end(), [](const auto& a, const auto& b) { return a.range.begin < b.range.begin; });
        }
        return std::move(out);
    }

private:
    enum class Kind { Block, Repeat, If, IfExpression, Bracket, Handler, Subject, Guard, Match };
    struct Open
    {
        Kind kind;
        int close = 0;              // Brackets: the closing token.
        bool comprehension = false; // Brackets: `[for`.
        bool hadElse = false;       // If statements and matches.
        size_t local = SIZE_MAX;    // Blocks: the token of the last `local` in this block (or branch).
        size_t construct = SIZE_MAX; // Handlers, matches and their subjects: the candidate.
        size_t when = SIZE_MAX;      // Subjects: the first `when`'s token; SIZE_MAX until it is found.
        size_t match = SIZE_MAX;     // Such subjects: the `match`, which its `when` confirms,
        size_t typed = SIZE_MAX;     // and the token after the last cast.
        bool attributes = false;     // Brackets: `@[`.
    };

    std::string_view source;
    std::vector<Token> tokens;
    std::vector<Open> open;
    Candidates out;
    bool broken = false;
    size_t next = 0; // Where the pass goes on when a step read more than its token.
    size_t expressionElse = SIZE_MAX; // The last `else` an if-expression took.
    size_t attributesEnd = SIZE_MAX;  // The token after the last `@[...]`.
    size_t nilOperatorEnd = SIZE_MAX; // The token after the last `??` or `??=`.
    std::unordered_set<std::string> layoutNames;
    std::vector<size_t> partners;     // Each opening bracket's (or interpolated string's) closer; SIZE_MAX without one.
    std::vector<size_t> openers;      // Each `>`'s `<`, were both a type's; SIZE_MAX without one.
    mutable size_t budget = 0;        // Tokens `across` may still read: only broken sources use it up.

    int type(size_t i) const { return i < tokens.size() ? tokens[i].type : int(T::Eof); }
    int previous(size_t i) const { return i ? tokens[i - 1].type : int(T::Eof); }
    static bool block(Kind kind) { return kind == Kind::Block || kind == Kind::Repeat || kind == Kind::If || kind == Kind::Handler || kind == Kind::Match; }

    bool ifExpression(size_t i) const
    {
        const Open& top = open.back();
        if (top.kind == Kind::IfExpression || top.kind == Kind::Subject || top.kind == Kind::Guard) return true;
        if (i == 0) return false;
        return operand(i) || expressionElse == i - 1;
    }

    // Whether the token before i leaves an expression to come, as an operator does.
    bool operand(size_t i) const
    {
        return i != 0 && (nilOperatorEnd == i || (expressionExpected(previous(i)) && !(previous(i) == '>' && closesType(i - 1))));
    }

    // Whether the `>` at `i` ends a type's arguments, as in `type A = B<C>` or `x :: B<C>`, rather
    // than compares: a name in a type's place comes before its `<`.
    bool closesType(size_t i) const
    {
        size_t head = openers[i];
        if (head == SIZE_MAX || head == 0) return false;
        if (type(head + 1) == '<') return true; // `f<<T>>`: no comparison has two.
        if (type(head - 1) != T::Name) return false;
        --head;
        while (head >= 2 && type(head - 1) == '.' && type(head - 2) == T::Name) head -= 2;
        switch (previous(head))
        {
        case ':': case T::DoubleColon: case T::SkinnyArrow: case '|': case '&': case T::Dot3:
            return true;
        case '=': // Of `type Name` or `type Name<...>`.
        {
            size_t name = head - 1;
            if (name == 0) return false;
            if (type(--name) == '>' && (name = openers[name]) != SIZE_MAX && name > 0) --name;
            return name != SIZE_MAX && name > 0 && type(name) == T::Name && type(name - 1) == T::Name &&
                source.substr(tokens[name - 1].range.begin, tokens[name - 1].range.end - tokens[name - 1].range.begin) == "type";
        }
        default:
            return false;
        }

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

    bool adjacent(size_t i) const { return i + 1 < tokens.size() && tokens[i].range.end == tokens[i + 1].range.begin; }

    // Past the closer of the bracket at i; SIZE_MAX when it never closes.
    size_t balanced(size_t i) const
    {
        return i < partners.size() && partners[i] != SIZE_MAX ? partners[i] + 1 : SIZE_MAX;
    }

    void pairBrackets()
    {
        partners.assign(tokens.size(), SIZE_MAX);
        std::vector<size_t> opened;
        for (size_t i = 0; i < tokens.size(); ++i)
        {
            const int t = tokens[i].type;
            if (t == '(' || t == '[' || t == '{' || t == T::AttributeOpen || t == T::InterpStringBegin) opened.push_back(i);
            else if ((t == ')' || t == ']' || t == '}' || t == T::InterpStringEnd) && !opened.empty())
            {
                partners[opened.back()] = i;
                opened.pop_back();
            }
        }
    }

    // Pairs every `>` with the `<` it would close. No pair crosses a bracket, or a token that no
    // type has between its brackets but the `=` of a parameter's default, in `type Name<T = X>`.
    void pairAngles()
    {
        const auto parameters = [&](size_t i) {
            return i >= 2 && type(i - 1) == T::Name && type(i - 2) == T::Name &&
                source.substr(tokens[i - 2].range.begin, tokens[i - 2].range.end - tokens[i - 2].range.begin) == "type";
        };
        openers.assign(tokens.size(), SIZE_MAX);
        std::vector<size_t> angles;    // The `<` still open, in every open bracket.
        std::vector<size_t> bases{0}; // Where each open bracket's begin.
        for (size_t i = 0; i < tokens.size(); ++i)
        {
            const int t = tokens[i].type;
            if (t == '(' || t == '[' || t == '{' || t == T::AttributeOpen) bases.push_back(angles.size());
            else if (t == ')' || t == ']' || t == '}')
            {
                angles.resize(bases.back());
                if (bases.size() > 1) bases.pop_back();
            }
            else if (t == '<') angles.push_back(i);
            else if (t == '>')
            {
                if (angles.size() == bases.back()) continue;
                openers[i] = angles.back();
                angles.pop_back();
            }
            else if (t == '=' && angles.size() > bases.back() && parameters(angles.back())) continue;
            else if (t == ';' || t == '=' || (t >= T::Reserved_BEGIN && t != T::ReservedNil && t != T::ReservedTrue && t != T::ReservedFalse))
                angles.resize(bases.back());
        }
    }

    // Past the type at i, so that no `?` in it is taken for an operator. Luau's parse of the
    // masked source has the last word.
    size_t pastType(size_t i) const
    {
        for (;;)
        {
            while (type(i) == '|' || type(i) == '&') ++i;
            const size_t from = i;
            if (type(i) == '(' || type(i) == '{') i = balanced(i);
            else if (type(i) == T::Dot3) ++i;
            else if (type(i) == T::Name)
            {
                ++i;
                while (type(i) == '.' && type(i + 1) == T::Name) i += 2;
                if (tokens[from].range.end - tokens[from].range.begin == 6 && source.substr(tokens[from].range.begin, 6) == "typeof" &&
                    type(i) == '(')
                    i = balanced(i);
                else if (type(i) == '<') i = pastAngles(i);
                if (i != SIZE_MAX && type(i) == T::Dot3) ++i;
            }
            else if (type(i) == T::QuotedString || type(i) == T::RawString || type(i) == T::ReservedNil || type(i) == T::ReservedTrue ||
                type(i) == T::ReservedFalse)
                ++i;
            if (i == SIZE_MAX || i == from) return from;
            while (type(i) == '?') ++i;
            if (type(i) == T::SkinnyArrow) ++i;
            else if (type(i) != '|' && type(i) != '&') return i;
        }
    }

    size_t pastAngles(size_t i) const
    {
        int nested = 0;
        for (; i < tokens.size(); ++i)
        {
            const int t = tokens[i].type;
            if (t == '(' || t == '{' || t == '[')
            {
                i = balanced(i);
                if (i == SIZE_MAX) return SIZE_MAX;
                --i;
            }
            else if (t == '<') ++nested;
            else if (t == '>')
            {
                if (--nested == 0) return i + 1;
            }
            else if (t == ')' || t == '}' || t == ']' || t == ';' || t == T::Number || t == T::DoubleColon ||
                (t == T::Name && type(i + 1) == T::Name) || (t >= T::Reserved_BEGIN && t != T::ReservedNil && t != T::ReservedTrue && t != T::ReservedFalse))
                return SIZE_MAX; // No type holds it.
        }
        return SIZE_MAX;
    }

    // Past `names [: type], ...` after `local` or `for`.
    size_t pastBindings(size_t i) const
    {
        for (;;)
        {
            if (type(i) == '{') i = balanced(i);
            else if (type(i) == T::Name) ++i;
            else return i;
            if (i == SIZE_MAX) return 0;
            if (type(i) == ':') i = pastType(i + 1);
            if (type(i) != ',') return i;
            ++i;
        }
    }

    void nilOperator(size_t i)
    {
        if (!adjacent(i)) return;
        const int after = type(i + 1);
        const size_t begin = tokens[i].range.begin;
        if (after == '.' || after == '[' || after == ':')
        {
            out.operators.push_back({after == '.' ? NilOperator::Name : after == '[' ? NilOperator::Index : NilOperator::Method, tokens[i].range});
            mask(tokens[i].range, " ");
        }
        else if (after == '?' && adjacent(i + 1) && type(i + 2) == '=')
        {
            out.operators.push_back({NilOperator::Assign, {begin, tokens[i + 2].range.end}});
            mask({begin, tokens[i + 2].range.end}, "  =");
            next = nilOperatorEnd = i + 3;
        }
        else if (after == '?')
        {
            const Range token{begin, tokens[i + 1].range.end};
            out.operators.push_back({NilOperator::Coalesce, token});
            mask(token, "^ ");
            out.masks.push_back({token, Rewrite::Replace, token, {{Part::Literal, " or ", 0}}});
            next = nilOperatorEnd = i + 2;
        }
    }

    bool word(size_t i, std::string_view text) const
    {
        return type(i) == T::Name && source.substr(tokens[i].range.begin, tokens[i].range.end - tokens[i].range.begin) == text;
    }

    // A word that a statement's first token is. Where a statement begins is for Luau to say; here
    // it is enough that no expression could go on with it.
    bool statementWord(size_t i, std::string_view text) const
    {
        const int p = previous(i);
        return word(i, text) && block(open.back().kind) && !operand(i) && p != '.' && p != ':' &&
            p != T::ReservedFunction && p != T::ReservedLocal && p != T::ReservedFor && (i == 0 || expressionElse != i - 1);
    }

    // Whether the token at i begins a function literal: a statement's comes after an expression.
    bool functionLiteral(size_t i) const
    {
        const int t = type(i);
        return (t == T::ReservedFunction || t == T::Attribute || t == T::AttributeOpen) && !expressionEnd(previous(i));
    }

    // Whether the `when` at i comes after a whole subject.
    bool whenAfterSubject(size_t i, bool typed) const
    {
        return word(i, "when") && (typed || (!expressionExpected(previous(i)) && previous(i) != '.' && previous(i) != ':' &&
                                                previous(i) != T::ReservedNot && previous(i) != '?'));
    }

    // Runs over expressions, from i to the first token outside brackets that `stop` accepts;
    // SIZE_MAX when a statement, a function literal or the end comes first. `literal` is told of
    // the function.
    template<class Stop>
    size_t across(size_t i, Stop stop, bool* literal = nullptr) const
    {
        int conditions = 0;
        const size_t from = i;
        size_t typed = SIZE_MAX; // The token after a cast.
        for (; i < tokens.size(); ++i)
        {
            const int t = tokens[i].type;
            if (budget == 0) return SIZE_MAX;
            --budget;
            if (conditions == 0 && stop(i, i == typed)) return i;
            // Two expressions side by side are two statements.
            if (i > from && expressionEnd(previous(i)) &&
                (t == T::Name || t == T::Number || t == T::ReservedNil || t == T::ReservedTrue || t == T::ReservedFalse || t == T::ReservedNot ||
                    t == T::ReservedIf || t == T::ReservedFunction || t == T::Attribute || t == T::AttributeOpen))
                return SIZE_MAX;
            if (literal && functionLiteral(i))
            {
                *literal = true;
                return SIZE_MAX;
            }
            switch (t)
            {
            case '(': case '[': case '{': case T::InterpStringBegin:
                i = balanced(i);
                if (i == SIZE_MAX) return SIZE_MAX;
                --i;
                break;
            case T::DoubleColon:
                typed = pastType(i + 1);
                if (typed > i + 1)
                {
                    budget -= std::min(budget, typed - i);
                    i = typed - 1;
                }
                break;
            case T::ReservedIf:
                ++conditions;
                break;
            case T::ReservedElse:
                if (conditions-- == 0) return SIZE_MAX;
                break;
            case T::ReservedThen: case T::ReservedElseif:
                if (conditions == 0) return SIZE_MAX;
                break;
            case T::ReservedLocal: case T::ReservedFunction: case T::ReservedEnd: case T::ReservedDo: case T::ReservedWhile:
            case T::ReservedRepeat: case T::ReservedUntil: case T::ReservedReturn: case T::ReservedBreak: case T::ReservedFor: case T::Eof:
            case '=': case ';':
                return SIZE_MAX;
            default:
                if (t >= T::AddAssign && t <= T::ConcatAssign) return SIZE_MAX;
            }
        }
        return SIZE_MAX;
    }

    // The `then` or `if` after the patterns of an arm, when `when` at i begins one.
    size_t patternsEnd(size_t i) const
    {
        switch (type(i + 1))
        {
        case '.': case ':': case '=': case '[': case ',': case T::ReservedThen: case T::Eof:
            return SIZE_MAX;
        default:
            return across(i + 1, [&](size_t at, bool typed) {
                return type(at) == T::ReservedThen || (type(at) == T::ReservedIf && (typed || expressionEnd(previous(at))));
            });
        }
    }

    // Past the calls and fields that Luau reads on from i; SIZE_MAX when the last is no call.
    size_t pastCalls(size_t i) const
    {
        for (bool call = false;;)
        {
            switch (type(i))
            {
            case '(': case '{': case T::InterpStringBegin: case '[':
                call = type(i) != '[';
                i = balanced(i);
                if (i == SIZE_MAX) return SIZE_MAX;
                break;
            case T::QuotedString: case T::RawString: case T::InterpStringSimple:
                call = true;
                ++i;
                break;
            case '.': case ':':
                call = false;
                i += 2;
                break;
            default:
                return call ? i : SIZE_MAX;
            }
        }
    }

    // The first `when` of the match at i, when it is one. A function literal in the subject leaves
    // that to the pass, which tells where a function ends.
    size_t firstWhen(size_t i, bool& literal) const
    {
        const int t = type(i + 1);
        const bool sugar = t == '(' || t == '{' || t == T::QuotedString || t == T::RawString || t == T::InterpStringSimple;
        if (!sugar && t != T::InterpStringBegin && t != T::Name && t != T::Number && t != '-' && t != '#' && t != T::ReservedNot &&
            t != T::ReservedIf && t != T::ReservedNil && t != T::ReservedTrue && t != T::ReservedFalse && t != T::Dot3 &&
            t != T::ReservedFunction && t != T::Attribute && t != T::AttributeOpen && !(t == '[' && type(i + 2) == T::ReservedFor))
            return SIZE_MAX;
        // The word `match` is no operand: a function right after it is a literal.
        if (t == T::ReservedFunction || t == T::Attribute || t == T::AttributeOpen) literal = true;
        if (literal) return SIZE_MAX;
        const size_t when = across(i + 1, [&](size_t at, bool typed) { return at > i + 1 && whenAfterSubject(at, typed); }, &literal);
        if (when == SIZE_MAX) return SIZE_MAX;
        const size_t after = patternsEnd(when);
        // `match x when`: never two stock statements, so a match whose header is unfinished.
        if (after == SIZE_MAX) return sugar || (t == T::Name && when != i + 2) ? SIZE_MAX : when;
        // `match 'a' when 'b' if c then f() end` is three stock statements, and Luau's own.
        const bool stock = type(after) == T::ReservedIf && pastCalls(i + 1) == when && pastCalls(when + 1) == after;
        return stock ? SIZE_MAX : when;
    }

    void beginMatch(size_t i)
    {
        Match match;
        match.keyword = tokens[i].range;
        remask(match.keyword, "do _=", {text("do "), {Part::Stem, " = ", match.keyword.begin}});
        out.matches.push_back(std::move(match));
    }

    // Whether the token at i ends the expression that the subject on top of the stack is, so that
    // it is no match after all.
    bool pastSubject(size_t i) const
    {
        const int t = type(i);
        if (i > open.back().match + 1 && i != open.back().typed && i != attributesEnd && expressionEnd(previous(i)) &&
            (t == T::Name || t == T::Number || t == T::ReservedNil || t == T::ReservedTrue || t == T::ReservedFalse || t == T::ReservedNot ||
                t == T::ReservedIf || t == T::ReservedFunction || t == T::Attribute || t == T::AttributeOpen))
            return true;
        switch (t)
        {
        case T::ReservedLocal: case T::ReservedEnd: case T::ReservedDo: case T::ReservedWhile: case T::ReservedRepeat: case T::ReservedUntil:
        case T::ReservedReturn: case T::ReservedBreak: case T::ReservedFor: case T::ReservedThen: case T::ReservedElse:
        case T::ReservedElseif: case T::ReservedIn: case T::Eof: case '=': case ';': case ')': case ']': case '}': case T::InterpStringEnd:
            return true;
        default:
            return t >= T::AddAssign && t <= T::ConcatAssign;
        }
    }

    // Both masks of one token: the source's length, and what Luau reads.
    void remask(Range range, std::string_view text, std::vector<Part> parsed)
    {
        mask(range, text);
        out.masks.push_back({range, Rewrite::Replace, range, std::move(parsed)});
    }

    static Part text(std::string_view value) { return {Part::Literal, std::string(value), 0}; }

    // The arm whose `when` is at i, in the match on top of the stack.
    void arm(size_t i)
    {
        Match& match = out.matches[open.back().construct];
        const size_t id = match.keyword.begin;
        open.back().local = SIZE_MAX;
        if (match.arms.empty()) remask(tokens[i].range, ";", {text(" ; do "), {Part::Stem, " = ", id}});
        else remask(tokens[i].range, ";", {text(" end do "), {Part::Stem, " = ", id}});
        MatchArm result;
        result.when = tokens[i].range;
        const size_t after = patternsEnd(i);
        size_t last = after == SIZE_MAX ? i : after - 1;
        if (after == SIZE_MAX)
            while (type(last + 1) == T::QuotedString || type(last + 1) == T::Number || (type(last + 1) == T::Name && last == i)) ++last;
        int nested = 0;
        for (size_t at = i + 1; at <= last; ++at)
        {
            const int t = type(at);
            nested += t == '(' || t == '[' || t == '{' ? 1 : t == ')' || t == ']' || t == '}' ? -1 : 0;
            if (t == ',' && nested == 0) result.commas.push_back(tokens[at].range);
            if (t == '?') nilOperator(at);
        }
        next = last + 1;
        if (after == SIZE_MAX)
            result.then = {tokens[last].range.end, tokens[last].range.end};
        else if (type(after) == T::ReservedThen)
        {
            result.then = tokens[after].range;
            remask(result.then, ";", {text(" ; ")});
            next = after + 1;
        }
        else
        {
            result.guard = tokens[after].range;
            remask(result.guard, "_=", {text(" ; "), {Part::Stem, " = ", id}});
            next = after + 1;
            Open guard{Kind::Guard};
            open.push_back(guard);
        }
        match.arms.push_back(std::move(result));
    }

    std::string spelled(size_t i) const { return std::string(source.substr(tokens[i].range.begin, tokens[i].range.end - tokens[i].range.begin)); }

    // `[Name @` or `[Name.field @`. The lexer reads `@` with the name right after it, if any.
    void layoutAccess(size_t i)
    {
        if (type(i + 1) != T::Name) return;
        const bool field = type(i + 2) == '.' && type(i + 3) == T::Name;
        const size_t at = field ? i + 4 : i + 2;
        if (type(at) != T::Attribute) return;
        LayoutAccess access;
        access.bracket = tokens[i].range;
        access.name = tokens[i + 1].range;
        if (field) access.field = tokens[i + 3].range;
        for (size_t k = i + 1; k < at; ++k) mask(tokens[k].range, "");
        mask({tokens[at].range.begin, tokens[at].range.begin + 1}, "");
        out.accesses.push_back(access);
        next = at + 1;
    }

    void layout(size_t i)
    {
        Layout result;
        result.nameRange = tokens[i + 1].range;
        result.name = spelled(i + 1);
        const auto wrong = [&](size_t at, std::string message) { out.errors.push_back({tokens[at].range, std::move(message)}); };
        if (open.size() > 1) wrong(i, "a layout is declared at the top level of a module");
        if (!layoutNames.insert(result.name).second)
            wrong(i + 1, "layout '" + result.name + "' is already declared");
        std::unordered_set<std::string> fieldNames;
        size_t at = i + 4, cursor = 0;
        std::map<size_t, size_t> taken; // The bytes of the fields so far: from where, to where.
        while (type(at) != '}')
        {
            if (type(at) != T::Name || type(at + 1) != ':' || type(at + 2) != T::Name)
            {
                wrong(std::min(at, tokens.size() - 1), "expected 'field: kind' in a layout");
                break;
            }
            LayoutField field;
            field.key = tokens[at].range;
            field.kindRange = tokens[at + 2].range;
            field.name = spelled(at);
            field.kind = spelled(at + 2);
            const size_t size = kindSize(field.kind);
            if (size == 0) wrong(at + 2, "unknown layout kind '" + field.kind + "'; the kinds are u8, i8, u16, i16, u32, i32, f32, f64 and f32x3");
            if (!fieldNames.insert(field.name).second)
                wrong(at, "layout '" + result.name + "' already has a field '" + field.name + "'");
            at += 3;
            const bool placed = type(at) == T::Attribute;
            if (placed)
            {
                const bool number = tokens[at].range.end - tokens[at].range.begin == 1 && type(at + 1) == T::Number;
                const std::string digits = number ? spelled(at + 1) : "";
                if (digits.empty() || digits.size() > 9 || digits.find_first_not_of("0123456789") != std::string::npos)
                    wrong(at, "a field's offset is a whole number of bytes");
                else
                    cursor = std::stoul(digits);
                at += number ? 2 : 1;
            }
            field.offset = cursor;
            cursor += size;
            // Runs of bytes apart from each other, or a field with no offset of its own overlaps one.
            auto run = taken.upper_bound(field.offset);
            if (run != taken.begin() && std::prev(run)->second > field.offset) --run;
            if (run != taken.end() && run->first < cursor && !placed)
                wrong(at - 3, "field '" + field.name + "' overlaps one before it: give it an offset if it should");
            size_t from = field.offset, to = cursor;
            while (run != taken.end() && run->first < cursor)
            {
                from = std::min(from, run->first);
                to = std::max(to, run->second);
                run = taken.erase(run);
            }
            if (from < to) taken[from] = to;
            result.size = std::max(result.size, cursor);
            result.fields.push_back(std::move(field));
            if (type(at) == ',' || type(at) == ';') ++at;
            else if (type(at) != '}')
            {
                wrong(std::min(at, tokens.size() - 1), "expected ',' or '}' in a layout");
                break;
            }
        }
        if (type(at) != '}')
        {
            // Unfinished: what was read of it, so that the rest of the file stands.
            at = std::min(at, tokens.size() - 1);
            if (at > i + 3) --at;
        }
        result.range = {tokens[i].range.begin, tokens[at].range.end};
        std::string marker = "do end";
        for (size_t k = i; k <= at; ++k) mask(tokens[k].range, "");
        for (const char c : source.substr(result.range.begin, result.range.end - result.range.begin))
            if (c == '\n') marker += '\n';
        marker += ' ';
        out.masks.push_back({result.range, Rewrite::Replace, result.range, {text(marker)}});
        out.layouts.push_back(std::move(result));
        next = at + 1;
    }

    void step(size_t i)
    {
        while (open.back().kind == Kind::Subject && open.back().when == SIZE_MAX)
        {
            // No stock statement has a function literal there: an unfinished arm is one, too.
            if (i > open.back().match + 1 && whenAfterSubject(i, i == open.back().typed))
            {
                beginMatch(open.back().match);
                open.back().construct = out.matches.size() - 1;
                open.back().when = i;
            }
            else if (pastSubject(i)) open.pop_back();
            else break;
        }
        if (open.back().kind == Kind::Subject && open.back().when == i)
        {
            Open match{Kind::Match};
            match.construct = open.back().construct;
            open.pop_back();
            open.push_back(match);
            arm(i);
            return;
        }
        Open& top = open.back();
        switch (tokens[i].type)
        {
        case '?':
            nilOperator(i);
            return;
        case T::DoubleColon:
            next = pastType(i + 1);
            if (top.kind == Kind::Subject) top.typed = next;
            return;
        case T::ReservedFor:
            if (!(top.kind == Kind::Bracket && top.comprehension)) next = pastBindings(i + 1);
            return;
        case T::Name:
            // A `return` ends its arm: no `then` or guard follows what it returns.
            if (top.kind == Kind::Match && !top.hadElse &&
                (statementWord(i, "when") || (previous(i) == T::ReservedReturn && word(i, "when"))) && patternsEnd(i) != SIZE_MAX)
            {
                arm(i);
                return;
            }
            if (type(i + 1) == T::Name && type(i + 2) == '=' && type(i + 3) == '{' && statementWord(i, "layout") &&
                (type(i + 4) == '}' || (type(i + 4) == T::Name && type(i + 5) == ':')))
            {
                layout(i);
                return;
            }
            if (statementWord(i, "match"))
            {
                bool literal = false;
                const size_t when = firstWhen(i, literal);
                if (when != SIZE_MAX || literal)
                {
                    Open subject{Kind::Subject};
                    if (literal) subject.match = i;
                    else
                    {
                        beginMatch(i);
                        subject.construct = out.matches.size() - 1;
                        subject.when = when;
                    }
                    open.push_back(subject);
                    return;
                }
            }
            // `type Name [<...>] = ...`
            if (source.substr(tokens[i].range.begin, tokens[i].range.end - tokens[i].range.begin) == "type" && type(i + 1) == T::Name &&
                (type(i + 2) == '=' || type(i + 2) == '<') && previous(i) != '.' && previous(i) != ':' && !operand(i) &&
                (i == 0 || expressionElse != i - 1) && block(top.kind))
            {
                size_t at = i + 2;
                if (type(at) == '<') at = pastAngles(at);
                if (at != SIZE_MAX && type(at) == '=') next = pastType(at + 1);
            }
            return;
        case '(': case '[': case '{':
            if (tokens[i].type == '[')
            {
                out.brackets.push_back(tokens[i].range.begin);
                layoutAccess(i);
            }
            open.push_back({Kind::Bracket, tokens[i].type == '(' ? ')' : tokens[i].type == '[' ? ']' : '}',
                tokens[i].type == '[' && type(i + 1) == T::ReservedFor});
            return;
        case T::AttributeOpen:
            open.push_back({Kind::Bracket, ']'});
            open.back().attributes = true;
            return;
        case T::InterpStringBegin:
            open.push_back({Kind::Bracket, T::InterpStringEnd});
            return;
        case ')': case ']': case '}': case T::InterpStringEnd:
            while (open.back().kind == Kind::IfExpression) open.pop_back();
            if (open.back().kind != Kind::Bracket || open.back().close != tokens[i].type) broken = true;
            else
            {
                if (open.back().attributes) attributesEnd = i + 1;
                open.pop_back();
            }
            return;
        case T::ReservedFunction:
        {
            open.push_back({Kind::Block});
            // The signature holds types and patterns only.
            size_t at = i + 1;
            while (type(at) == T::Name || type(at) == '.' || type(at) == ':') ++at;
            if (type(at) == '<') at = pastAngles(at);
            if (at == SIZE_MAX || type(at) != '(') return;
            at = balanced(at);
            if (at == SIZE_MAX) return;
            next = type(at) == ':' ? pastType(at + 1) : at;
            return;
        }
        case T::ReservedDo:
            open.push_back({Kind::Block});
            return;
        case T::ReservedRepeat:
            open.push_back({Kind::Repeat});
            return;
        case T::ReservedLocal:
            if (type(i + 1) == T::ReservedFunction) return;
            if (block(top.kind)) top.local = i;
            next = pastBindings(i + 1);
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
            if (top.kind == Kind::Guard)
            {
                open.pop_back();
                Match& match = out.matches[open.back().construct];
                match.arms.back().then = tokens[i].range;
                remask(tokens[i].range, ";", {text(" ; ")});
            }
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
            else if (top.kind == Kind::Match && !top.hadElse)
            {
                top.hadElse = true;
                top.local = SIZE_MAX;
                out.matches[top.construct].otherwise = tokens[i].range;
                remask(tokens[i].range, ";", {text(" end do ")});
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
            if (open.back().kind == Kind::Match && tokens[i].type == T::ReservedEnd)
            {
                out.matches[open.back().construct].end = tokens[i].range;
                out.masks.push_back({tokens[i].range, Rewrite::Replace, tokens[i].range, {text(" end end")}});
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
    Mapping(const std::string& text, const std::vector<Segment>& segments, const std::vector<std::pair<Range, Range>>& calls)
        : segments(segments), size(text.size())
    {
        for (const auto& [generated, original] : calls)
        {
            begins.emplace(generated.begin, original.begin);
            ends.emplace(generated.end, original.end);
        }
        for (size_t i = 0; i < text.size(); ++i)
            if (text[i] == '\n') starts.push_back(i + 1);
    }
    size_t begin(Luau::Position position) const
    {
        const size_t at = offset(position);
        if (auto call = begins.find(at); call != begins.end()) return call->second;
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
        if (auto call = ends.find(at); call != ends.end()) return call->second;
        auto it = std::upper_bound(segments.begin(), segments.end(), at - 1, [](size_t value, const Segment& s) { return value < s.begin; });
        if (it == segments.begin()) return SIZE_MAX;
        const Segment& segment = *--it;
        return segment.copied ? segment.originalBegin + (at - segment.begin) : segment.originalEnd;
    }
    Range range(const Luau::Location& location) const { return {begin(location.begin), end(location.end)}; }
    // Whether the source's own text, or a slice of it, begins there.
    bool written(Luau::Position position) const
    {
        const size_t at = offset(position);
        auto it = std::upper_bound(segments.begin(), segments.end(), at, [](size_t value, const Segment& s) { return value < s.begin; });
        return begins.count(at) || (it != segments.begin() && std::prev(it)->copied);
    }
    // Whether the source's own text ends there.
    bool endsWritten(Luau::Position end) const { return verbatim({end.line, end.column ? end.column - 1 : 0}, end); }
    // Whether what stands between the two is the source's own text, with no edit in it.
    bool verbatim(Luau::Position first, Luau::Position last) const
    {
        const size_t from = offset(first), to = offset(last);
        auto it = std::upper_bound(segments.begin(), segments.end(), from, [](size_t value, const Segment& s) { return value < s.begin; });
        return from <= to && it != segments.begin() && std::prev(it)->copied && to <= std::prev(it)->end;

    }

private:
    size_t offset(Luau::Position p) const { return p.line < starts.size() ? starts[p.line] + p.column : size; }
    const std::vector<Segment>& segments;
    std::unordered_map<size_t, size_t> begins, ends;
    std::vector<size_t> starts{0};
    size_t size;
};

Part literal(std::string text) { return {Part::Literal, std::move(text), 0}; }
Part operation(std::string text) { return {Part::Operation, std::move(text), 0}; }
Part stem(size_t offset, std::string text) { return {Part::Stem, std::move(text), offset}; }

// Match compileOrThrow's directive order. Native attributes outside type
// functions raise the optimization level for the whole chunk afterwards.
bool fastcallOptimizationEnabled(const Luau::ParseResult& parsed, int level)
{
    for (const Luau::HotComment& comment : parsed.hotcomments)
    {
        if (!comment.header) continue;
        if (comment.content.compare(0, 9, "optimize ") == 0)
            level = std::clamp(std::atoi(comment.content.c_str() + 9), 0, 2);
        if (comment.content == "native") level = 2;
    }
    if (level >= 1) return true;

    struct NativeFunction final : Luau::AstVisitor
    {
        bool found = false;
        bool visit(Luau::AstExprFunction* node) override
        {
            found = found || node->hasNativeAttribute();
            if (!found) node->body->visit(this);
            return false;
        }
        bool visit(Luau::AstStatTypeFunction*) override { return false; }
    } native;
    parsed.root->visit(&native);
    return native.found;
}

// Track direct writes, as Luau's ValueTracking does. Visit nested expressions even
// when they occur in assignment targets. The default visitor skips types, like ValueTracking.
struct GlobalWrites final : Luau::AstVisitor
{
    std::unordered_set<std::string_view> names;

    void assign(Luau::AstExpr* target)
    {
        if (const auto* global = target->as<Luau::AstExprGlobal>()) names.insert(global->name.value);
    }
    bool visit(Luau::AstStatAssign* stat) override
    {
        for (Luau::AstExpr* target : stat->vars) assign(target);
        return true;
    }
    bool visit(Luau::AstStatCompoundAssign* stat) override
    {
        assign(stat->var);
        return true;
    }
    bool visit(Luau::AstStatFunction* stat) override
    {
        assign(stat->name);
        return true;
    }
    bool visit(Luau::AstStatClass* stat) override
    {
        if (stat->declModifier == Luau::AstStatClass::DeclModifier::None) assign(stat->exprName);
        return true;
    }
};

const Luau::AstExprGlobal* globalCallee(const Luau::AstExprCall* call)
{
    const auto* member = call->func->as<Luau::AstExprIndexName>();
    return (member ? member->expr : call->func)->as<Luau::AstExprGlobal>();
}

class Locator final : public Luau::AstVisitor
{
public:
    Locator(const Candidates& candidates, std::string_view source, const Mapping& map, bool clean, Rewrite::Policy wanted, Document& document,
        const Fastcalls& fastcalls, bool fastcallsEnabled, const GlobalWrites& writes)
        : candidates(candidates), source(source), map(map), clean(clean), wanted(wanted), document(document), fastcalls(fastcalls),
          fastcallsEnabled(fastcallsEnabled), writes(writes),
          found(candidates.elses.size()),
          used(candidates.operators.size()), matchFound(candidates.matches.size())
    {
        for (size_t k = 0; k < candidates.layouts.size(); ++k) layoutAt.emplace(candidates.layouts[k].name, k);
    }

    std::unordered_set<Luau::AstExpr*> assigning; // Assignment targets, as they come.

    // A local is assigned: whether by a function inside the one that declares it.
    void assigned(Luau::AstExpr* target)
    {
        assigning.insert(target);
        if (auto* index = target->as<Luau::AstExprIndexName>())
            if (auto* global = index->expr->as<Luau::AstExprGlobal>(); global && layoutNamed(global->name.value))
                error(map.range(target->location), "layout '" + std::string(global->name.value) + "' is not a table to assign to");
        if (auto* local = target->as<Luau::AstExprLocal>(); local && local->local->functionDepth != depth)
            reassigned.insert(local->local);
        if (auto* local = target->as<Luau::AstExprLocal>()) everAssigned.insert(local->local);
    }

    // The expressions a statement evaluates first, from the outside in: nothing with an effect
    // comes before any of them.
    struct Leading
    {
        Luau::AstStat* statement;
        Luau::AstExprFunction* function;
        std::vector<Luau::AstExpr*> path;
        bool unrolled; // In a loop short enough that Luau may unroll it.
        bool tight;    // In one that it does unroll: a few times, with no call in it.
        bool straight; // In one with no `continue` or `break`, and in no `if` in it.
        size_t depth;  // Statements around it.
    };
    struct Loop
    {
        Luau::AstExprFunction* function = nullptr;
        Luau::Position end{0, 0};
        bool holds(Luau::AstExprFunction* in, Luau::Position at) const { return function == in && at < end; }
    };
    // The last of each kind: up to 32, 8 and 6 times, and as that with no `continue` or `break`.
    Loop shortLoop, fewLoop, tightLoop, straightLoop;
    size_t straightDepth = 0;
    std::vector<Leading> leading;
    std::vector<Luau::Position> enclosing; // The ends of the statements around, innermost last.

    // Whether evaluating it earlier or later makes no difference.
    bool inert(const Luau::AstExpr* node) const
    {
        if (auto* local = node->as<Luau::AstExprLocal>()) return !changes(local);
        if (auto* group = node->as<Luau::AstExprGroup>()) return inert(group->expr);
        return node->is<Luau::AstExprConstantNil>() || node->is<Luau::AstExprConstantBool>() || node->is<Luau::AstExprConstantNumber>() ||
            node->is<Luau::AstExprConstantString>();
    }
    // Whether Luau evaluates this call's arguments before it reads the callee, so that an argument
    // may be evaluated before the statement. A name proves nothing about what it holds: `getfenv`, a
    // metamethod or a field write may replace it. But a call that Luau resolves to a builtin, of
    // any shape, evaluates its arguments, tries the builtin, and only then reads the callee for its
    // fallback, whatever it holds (Compiler.cpp, compileExprCall: `bfid < 0` alone reads it first).
    // Every other call reads its callee first. This is the one place that decides it, and it says
    // yes only where Luau resolves a builtin, for every compile option Luau reads (Builtins.cpp,
    // analyzeBuiltins and getBuiltinFunctionId): optimization on; a global no statement assigns and
    // no option makes mutable, or a `.` member of one; a name Luau 0.742 has a builtin for with no
    // flag; that builtin disabled under none of its names. `select` is left out: Luau resolves it
    // only over `...`, and only where one value is taken. It says no in more places than it must,
    // as margin, not as a rule: past two arguments, after a last one of many values, for a local
    // that names a builtin, for the vector constructor an option adds. A wrong no costs a held
    // value; a wrong yes reorders the program.
    bool builtin(const Luau::AstExprCall* call) const
    {
        static const std::unordered_set<std::string_view> functions{"assert", "type", "typeof", "tostring", "tonumber", "rawget", "rawequal",
            "rawlen"};
        static const std::unordered_set<std::string_view> maths{"abs", "acos", "asin", "atan", "atan2", "ceil", "clamp", "cos", "cosh", "deg",
            "exp", "floor", "fmod", "ldexp", "lerp", "log", "log10", "max", "min", "pow", "rad", "round", "sign", "sin", "sinh", "sqrt", "tan",
            "tanh"};
        static const std::unordered_set<std::string_view> bits{"arshift", "band", "bnot", "bor", "btest", "bxor", "byteswap", "countlz",
            "countrz", "extract", "lrotate", "lshift", "replace", "rrotate", "rshift"};
        static const std::unordered_set<std::string_view> vectors{"create", "magnitude", "normalize", "cross", "dot", "floor", "ceil", "abs",
            "sign", "clamp", "min", "max"};
        // Not the vector ones: Luau has them as builtins only under a debug flag.
        static const std::unordered_set<std::string_view> buffers{"readi8", "readu8", "readi16", "readu16", "readi32", "readu32", "readf32",
            "readf64", "writei8", "writeu8", "writei16", "writeu16", "writei32", "writeu32", "writef32", "writef64"};
        if (!fastcallsEnabled || call->self || call->args.size < 1 || call->args.size > 2) return false;
        const Luau::AstExpr* last = call->args.data[call->args.size - 1];
        if (last->is<Luau::AstExprCall>() || last->is<Luau::AstExprVarargs>()) return false;
        auto* index = call->func->as<Luau::AstExprIndexName>();
        const auto* global = globalCallee(call);
        if (!global || (index && index->op != '.') || writes.names.count(global->name.value)) return false;
        const std::string_view name = global->name.value;
        for (const std::string& mutableGlobal : fastcalls.mutableGlobals)
            if (mutableGlobal == name) return false;
        const std::string_view member = index ? std::string_view(index->index.value) : std::string_view();
        const bool known = index ? (name == "math" && maths.count(member)) || (name == "bit32" && bits.count(member)) ||
                                       (name == "vector" && vectors.count(member)) || (name == "buffer" && buffers.count(member))
                                 : functions.count(name) != 0;
        if (!known) return false;
        const std::string spelled = index ? std::string(name) + "." + std::string(member) : std::string(name);
        // Signed and unsigned buffer writes of the same width share an ID.
        constexpr std::string_view writePrefix = "buffer.write";
        std::string alias;
        if (spelled.compare(0, writePrefix.size(), writePrefix) == 0)
        {
            const char sign = spelled[writePrefix.size()];
            if (sign == 'i' || sign == 'u')
            {
                alias = spelled;
                alias[writePrefix.size()] = sign == 'i' ? 'u' : 'i';
            }
        }
        for (const std::string& disabled : fastcalls.disabled)
            if (disabled == spelled || (!alias.empty() && disabled == alias) ||
                (spelled == "vector.create" && disabled == fastcalls.vectorConstructor))
                return false;
        return true;
    }

    void evaluatesFirst(Luau::AstStat* statement, Luau::AstExpr* expression)
    {
        if (candidates.operators.empty() || !clean) return;
        const Luau::Location at = statement->location;
        while (!enclosing.empty() && enclosing.back() <= at.begin) enclosing.pop_back();
        const bool holds = !expression->is<Luau::AstExprLocal>() && !expression->is<Luau::AstExprGlobal>() &&
            !expression->is<Luau::AstExprFunction>() && !expression->is<Luau::AstExprConstantNumber>() &&
            !expression->is<Luau::AstExprConstantString>() && !expression->is<Luau::AstExprConstantNil>() &&
            !expression->is<Luau::AstExprConstantBool>() && !expression->is<Luau::AstExprTable>();
        if (holds)
            leading.push_back({statement, function, {expression}, shortLoop.holds(function, at.begin), tightLoop.holds(function, at.begin),
                straightLoop.holds(function, at.begin) && enclosing.size() == straightDepth, enclosing.size()});
        if (statement->is<Luau::AstStatIf>() || statement->is<Luau::AstStatFor>() || statement->is<Luau::AstStatForIn>())
            enclosing.push_back(at.end);
        if (auto* counted = statement->as<Luau::AstStatFor>())
        {
            const double from = constant(counted->from), to = constant(counted->to), step = counted->step ? constant(counted->step) : 1;
            const double times = (to - from) / step + 1;
            if (!(times < 33)) return; // Not a number where a bound is no constant.
            shortLoop = {function, at.end};
            if (times < 9) fewLoop = shortLoop;
            if (times >= 7) return;
            struct Calls final : Luau::AstVisitor
            {
                bool found = false, branches = false;
                size_t operations = 0;
                bool visit(Luau::AstExprBinary*) override { return ++operations; }
                bool visit(Luau::AstStatContinue*) override { return branches = true; }
                bool visit(Luau::AstStatBreak*) override { return branches = true; }
                bool visit(Luau::AstExprCall*) override { return !(found = true); }
                bool visit(Luau::AstExprFunction*) override { return !(found = true); }
                bool visit(Luau::AstStatWhile*) override { return !(found = true); }
                bool visit(Luau::AstStatRepeat*) override { return !(found = true); }
                bool visit(Luau::AstStatForIn*) override { return !(found = true); }
                bool visit(Luau::AstStatFor*) override { return !(found = true); }
            } calls;
            counted->body->visit(&calls);
            // Past a few statements or one operator it is too big to unroll more than once.
            const size_t begin = map.begin(counted->body->location.begin), end = map.end(counted->body->location.end);
            const auto one = std::lower_bound(candidates.operators.begin(), candidates.operators.end(), begin,
                [](const NilOperator& op, size_t at) { return op.token.begin < at; });
            const auto holdsMore = [&](ptrdiff_t than) { return candidates.operators.end() - one > than && one[than].token.begin < end; };
            if (calls.found || holdsMore(2) || (times >= 3 && (holdsMore(1) || (times < 5 ? times * double(counted->body->body.size) > 12 : counted->body->body.size > 2)))) return;
            if (times < 5 || counted->body->body.size < 2) tightLoop = shortLoop;
            if (calls.branches || (times >= 5 && calls.operations > 1)) return;
            straightLoop = shortLoop;
            straightDepth = enclosing.size();
        }
    }
    // A number as written, with its sign, or none.
    static double constant(const Luau::AstExpr* node)
    {
        auto* unary = node->as<Luau::AstExprUnary>();
        const bool minus = unary && unary->op == Luau::AstExprUnary::Op::Minus;
        auto* number = (minus ? unary->expr : node)->as<Luau::AstExprConstantNumber>();
        return !number ? std::numeric_limits<double>::quiet_NaN() : minus ? -number->value : number->value;
    }
    // Follows each statement's first expression inwards, once every assignment was seen.
    void followLeading()
    {
        for (Leading& first : leading)
            for (Luau::AstExpr* next = first.path.back(); next;)
            {
                if (first.path.back() != next) first.path.push_back(next);
                Luau::AstExpr* node = next;
                next = nullptr;
                if (auto* group = node->as<Luau::AstExprGroup>()) next = group->expr;
                else if (auto* cast = node->as<Luau::AstExprTypeAssertion>()) next = cast->expr;
                else if (auto* unary = node->as<Luau::AstExprUnary>()) next = unary->expr;
                else if (auto* branch = node->as<Luau::AstExprIfElse>()) next = branch->conditionLocal ? nullptr : branch->condition;
                else if (auto* name = node->as<Luau::AstExprIndexName>()) next = name->expr;
                else if (auto* index = node->as<Luau::AstExprIndexExpr>()) next = inert(index->expr) ? index->index : index->expr;
                else if (auto* binary = node->as<Luau::AstExprBinary>())
                {
                    const bool decides = binary->op == Luau::AstExprBinary::And || binary->op == Luau::AstExprBinary::Or;
                    next = !decides && inert(binary->left) ? binary->right : binary->left;
                }
                else if (auto* call = node->as<Luau::AstExprCall>())
                {
                    next = call->func;
                    if (!call->self && (inert(call->func) || builtin(call)))
                        for (Luau::AstExpr* argument : call->args)
                        {
                            next = argument;
                            if (!inert(argument)) break;
                        }
                }
            }
    }

    bool visit(Luau::AstStatIf* node) override
    {
        if (!node->conditionLocal && !elseBranches.count(node)) evaluatesFirst(node, node->condition);
        if (node->elsebody) elseBranches.insert(node->elsebody);
        return true;
    }

    bool visit(Luau::AstStatFor* node) override
    {
        evaluatesFirst(node, node->from);
        if (node->var->annotation) node->var->annotation->visit(this);
        for (Luau::AstExpr* bound : {node->from, node->to, node->step})
            if (bound) bound->visit(this);
        const Shadowed around = shadowed;
        opaque.insert(node->var);
        declared(node->var);
        counters.insert(node->var);
        node->body->visit(this);
        shadowed = around;
        return false;
    }

    bool visit(Luau::AstStatForIn* node) override
    {
        if (node->values.size) evaluatesFirst(node, node->values.data[0]);
        for (Luau::AstLocal* local : node->vars) opaque.insert(local);
        for (Luau::AstLocal* local : node->vars)
            if (local->annotation) local->annotation->visit(this);
        for (Luau::AstExpr* value : node->values) value->visit(this);
        const Shadowed around = shadowed;
        for (Luau::AstLocal* local : node->vars) declared(local);
        node->body->visit(this);
        shadowed = around;
        return false;
    }

    bool visit(Luau::AstStatLocalFunction* node) override
    {
        declared(node->name);
        return true;
    }

    bool visit(Luau::AstExprGlobal* node) override
    {
        if (assigning.count(node)) library(node->name.value);
        if (const Layout* layout = layoutNamed(node->name.value))
            error(map.range(node->location), "layout '" + layout->name + "' is not a value");
        return true;
    }

    const Layout* layoutNamed(std::string_view name) const
    {
        const auto found = layoutAt.empty() ? layoutAt.end() : layoutAt.find(std::string(name));
        return found == layoutAt.end() ? nullptr : &candidates.layouts[found->second];
    }

    // `Name.size` is a number; a layout has nothing else.
    bool layoutMember(Luau::AstExprIndexName* node)
    {
        auto* global = node->expr->as<Luau::AstExprGlobal>();
        const Layout* layout = global ? layoutNamed(global->name.value) : nullptr;
        if (!layout) return false;
        const Range range = map.range(node->location);
        if (node->op != '.' || std::string_view(node->index.value) != "size")
            error(map.range(node->indexLocation), "layout '" + layout->name + "' has no '" + node->index.value + "': only 'size' is a value");
        else
            document.rewrites.push_back(gap(range, {literal(" " + std::to_string(layout->size) + " ")}, range)); // Beside a `..`, no number takes a dot.
        return true;
    }

    bool visit(Luau::AstExprFunction* node) override
    {
        Luau::AstExprFunction* outer = function;
        function = node;
        const Shadowed around = shadowed;
        ++depth;
        for (Luau::AstLocal* argument : node->args)
        {
            opaque.insert(argument);
            parameters.insert(argument);
            declared(argument);
        }
        for (Luau::AstLocal* argument : node->args)
            if (argument->annotation) argument->annotation->visit(this);
        node->body->visit(this);
        shadowed = around;
        --depth;
        function = outer;
        return false;
    }

    bool visit(Luau::AstExprLocal* node) override
    {
        if (node->upvalue) captured.insert(node->local);
        return true;
    }

    bool visit(Luau::AstExprVarargs* node) override
    {
        varargs.emplace_back(map.begin(node->location.begin), function);
        return true;
    }

    bool visit(Luau::AstExprIndexName* node) override
    {
        link(node->expr, node);
        const size_t before = accesses.size();
        access(node, node->expr, map.begin(node->indexLocation.begin));
        if (!layoutMember(node)) return true;
        if (accesses.size() > before)
        {
            error(candidates.operators[accesses.back().at].token, "a layout is never nil");
            accesses.pop_back();
        }
        return false;
    }

    bool visit(Luau::AstExprIndexExpr* node) override
    {
        link(node->expr, node);
        access(node, node->expr, map.begin(node->index->location.begin));
        auto it = std::lower_bound(candidates.accesses.begin(), candidates.accesses.end(), map.end(node->expr->location.end),
            [](const LayoutAccess& found, size_t at) { return found.bracket.begin < at; });
        if (it != candidates.accesses.end() && it->bracket.begin < map.begin(node->index->location.begin) && !laid.count(node))
        {
            laid.emplace(node, size_t(it - candidates.accesses.begin()));
            laidOrder.push_back(node);
            owners.emplace(node, function);
        }
        return true;
    }

    bool visit(Luau::AstExprCall* node) override
    {
        link(node->func, node);
        return true;
    }

    bool visit(Luau::AstExprInstantiate* node) override
    {
        link(node->expr, node);
        return true;
    }

    bool visit(Luau::AstStatExpr* node) override
    {
        statements.insert(node->expr);
        evaluatesFirst(node, node->expr);
        // Not the statement's end: Luau counts a semicolon, which a slice after it may bring.
        // Nor a statement that the lowering made: what it begins with may be in an expression.
        if (!candidates.accesses.empty() && map.written(node->location.begin))
            statementEnds.emplace(map.begin(node->location.begin), map.end(node->expr->location.end));
        return true;
    }

    bool visit(Luau::AstExprBinary* node) override
    {
        if (node->op != Luau::AstExprBinary::Or && node->op != Luau::AstExprBinary::And) return true;
        const size_t at = operatorBetween(map.end(node->left->location.end), map.begin(node->right->location.begin), NilOperator::Coalesce,
            NilOperator::Coalesce);
        const bool coalesce = at != SIZE_MAX && node->op == Luau::AstExprBinary::Or;
        for (Luau::AstExpr* operand : {node->left, node->right})
            if (auto* inner = operand->as<Luau::AstExprBinary>();
                inner && (inner->op == Luau::AstExprBinary::Or || inner->op == Luau::AstExprBinary::And))
                if ((operatorBetween(map.end(inner->left->location.end), map.begin(inner->right->location.begin), NilOperator::Coalesce,
                         NilOperator::Coalesce) != SIZE_MAX) != coalesce)
                    error(map.range(node->location), "'\?\?' cannot be mixed with 'and' or 'or' without parentheses");
        if (coalesce)
        {
            used[at] = true;
            coalesces.push_back({node, at, function, fewLoop.holds(function, node->location.begin)});
        }
        return true;
    }

    bool visit(Luau::AstStatLocal* node) override
    {
        for (Luau::AstLocal* local : node->vars)
            if (local->annotation) local->annotation->visit(this);
        for (Luau::AstExpr* value : node->values) value->visit(this);
        for (size_t k = 0; k < node->vars.size; ++k)
        {
            const Luau::AstExpr* value = k < node->values.size ? node->values.data[k] : nullptr;
            if (value && (value->is<Luau::AstExprCall>() || value->is<Luau::AstExprIndexName>() || value->is<Luau::AstExprIndexExpr>()))
                opaque.insert(node->vars.data[k]);
            if (value && !value->is<Luau::AstExprConstantNil>() && !value->is<Luau::AstExprConstantBool>() && !value->is<Luau::AstExprConstantNumber>() &&
                !value->is<Luau::AstExprConstantString>() && !value->is<Luau::AstExprTable>())
                begun.insert(node->vars.data[k]);
            declared(node->vars.data[k]);
        }
        if (node->values.size) evaluatesFirst(node, node->values.data[0]);
        if (node->values.size == 1) locals.push_back(node);
        if (node->values.size == 1 && node->vars.size == 1) aloneIn(node->values.data[0], node);
        return false;
    }

    bool visit(Luau::AstStatReturn* node) override
    {
        if (node->list.size == 1) alone.emplace(node->list.data[0], node);
        if (node->list.size) evaluatesFirst(node, node->list.data[0]);
        return true;
    }

    // The source means something else by a library's name.
    void library(std::string_view name)
    {
        bufferShadowed = bufferShadowed || name == "buffer";
        vectorShadowed = vectorShadowed || name == "vector";
    }

    // The library as the source would spell it, which compiles as handwritten code does, or the
    // prelude's when the source means something else by that name.
    Part library(const char* name, bool isShadowed, std::string after) const
    {
        return isShadowed ? operation(std::string("_") + name + after) : literal(name + after);
    }
    Part bufferCall(std::string after) const { return library("buffer", bufferShadowed, std::move(after)); }

    void declared(Luau::AstLocal* local)
    {
        const std::string_view name(local->name.value);
        if (!candidates.operators.empty()) ++declarationsIn[function];
        shadowed.error = shadowed.error || name == "error";
        shadowed.type = shadowed.type || name == "type";
        shadowed.typeof_ = shadowed.typeof_ || name == "typeof";
        library(name);
        if (const Layout* layout = layoutNamed(local->name.value))
            error(map.range(local->location), "'" + layout->name + "' is the name of a layout");
    }

    bool visit(Luau::AstStatAssign* node) override
    {
        for (Luau::AstExpr* target : node->vars)
        {
            assigned(target);
            targets.push_back(target);
        }
        assignments.push_back(node);
        if (node->vars.size == 1 && node->values.size == 1 && node->vars.data[0]->is<Luau::AstExprLocal>())
            aloneIn(node->values.data[0], node);
        if (node->vars.size == 1 && node->values.size == 1) evaluatesFirst(node, node->values.data[0]);
        if (node->vars.size == 0 || node->values.size == 0) return true;
        const size_t at = operatorBetween(map.end(node->vars.data[node->vars.size - 1]->location.end),
            map.begin(node->values.data[0]->location.begin), NilOperator::Assign, NilOperator::Assign);
        if (at == SIZE_MAX) return true;
        used[at] = true;
        if (node->vars.size != 1 || node->values.size != 1)
            error(candidates.operators[at].token, "'\?\?=' assigns one value to one target");
        else
            assigns.emplace_back(node, at);
        return true;
    }

    bool visit(Luau::AstStatCompoundAssign* node) override
    {
        assigned(node->var);
        compounds.push_back(node);
        // Upvalues and export-table entries are read before the RHS.
        if (auto* local = node->var->as<Luau::AstExprLocal>(); local && !local->upvalue && !local->local->isExported)
        {
            alone.emplace(node->value, node);
            evaluatesFirst(node, node->value);
        }
        targets.push_back(node->var);
        return true;
    }

    bool visit(Luau::AstStatFunction* node) override
    {
        assigned(node->name);
        targets.push_back(node->name);
        return true;
    }

    bool visit(Luau::AstStatBlock* node) override
    {
        if (!candidates.matches.empty())
        {
            const size_t at = map.begin(node->location.begin);
            // The scan met them in order.
            const auto it = std::lower_bound(candidates.matches.begin(), candidates.matches.end(), at,
                [](const Match& match, size_t value) { return match.keyword.begin < value; });
            auto* subject = it != candidates.matches.end() && it->keyword.begin == at && node->body.size
                ? node->body.data[0]->as<Luau::AstStatAssign>()
                : nullptr;
            if (subject && subject->values.size == 1 && !matchFound[it - candidates.matches.begin()])
            {
                matchFound[it - candidates.matches.begin()] = true;
                matched.push_back({node, &*it, shadowed, inTypeFunction});
            }
        }
        for (size_t i = 0; i + 1 < node->body.size; ++i)
            if (auto* handler = node->body.data[i + 1]->as<Luau::AstStatBlock>())
            {
                localElse(node->body.data[i], handler);
                handled.insert(node->body.data[i]);
            }
        const Shadowed around = shadowed;
        for (Luau::AstStat* statement : node->body) statement->visit(this);
        shadowed = around;
        return false;
    }

    // A type function cannot see the chunk's locals.
    bool visit(Luau::AstStatTypeFunction* node) override
    {
        const bool outer = std::exchange(inTypeFunction, true);
        node->body->visit(this);
        inTypeFunction = outer;
        return false;
    }

    // The names of a local or a field path of one, or of a global; empty for anything else.
    std::string path(const Luau::AstExpr* node) const
    {
        if (auto* local = node->as<Luau::AstExprLocal>()) return local->local->name.value;
        if (auto* global = node->as<Luau::AstExprGlobal>()) return global->name.value;
        auto* index = node->as<Luau::AstExprIndexName>();
        if (!index || index->op != '.' || safe.count(node)) return "";
        if (auto* global = index->expr->as<Luau::AstExprGlobal>(); global && layoutNamed(global->name.value)) return "";
        const std::string base = path(index->expr);
        return base.empty() ? base : base + "." + index->index.value;
    }

    // Why an expression is not a pattern; null when it is one.
    const char* unsupported(const Luau::AstExpr* node) const
    {
        if (node->is<Luau::AstExprConstantNil>() || node->is<Luau::AstExprConstantBool>() || node->is<Luau::AstExprConstantNumber>() ||
            node->is<Luau::AstExprConstantString>())
            return nullptr;
        if (auto* unary = node->as<Luau::AstExprUnary>())
            return unary->op == Luau::AstExprUnary::Op::Minus && unary->expr->is<Luau::AstExprConstantNumber>()
                ? nullptr
                : "an operator";
        if (node->is<Luau::AstExprTable>()) return "a record or list pattern";
        if (node->is<Luau::AstExprCall>()) return "a call";
        if (node->is<Luau::AstExprInterpString>()) return "an interpolated string";
        if (node->is<Luau::AstExprGroup>()) return "a group";
        if (node->is<Luau::AstExprVarargs>()) return "'...'";
        if (node->is<Luau::AstExprIndexExpr>()) return "an index";
        if (node->is<Luau::AstExprFunction>()) return "a function";
        if (auto* binary = node->as<Luau::AstExprBinary>())
            return binary->op == Luau::AstExprBinary::Concat ? "a range pattern" : "an operator";
        if (node->is<Luau::AstExprError>()) return "";
        if (auto* size = node->as<Luau::AstExprIndexName>(); size && size->expr->is<Luau::AstExprGlobal>() &&
            layoutNamed(size->expr->as<Luau::AstExprGlobal>()->name.value))
            return nullptr;
        for (const Luau::AstExpr* base = node; base;)
        {
            if (safe.count(base)) return "a safe access";
            auto* index = base->as<Luau::AstExprIndexName>();
            base = index ? index->expr : nullptr;
        }
        return path(node).empty() ? "an expression" : nullptr;
    }

    struct Shadowed // The globals that a local hides where the visit is.
    {
        bool error = false, type = false, typeof_ = false;
    };
    struct Matched
    {
        Luau::AstStatBlock* node;
        const Match* record;
        Shadowed shadowed;
        bool inTypeFunction;
    };

    void match(const Matched& found)
    {
        const Luau::AstStatBlock* node = found.node;
        const Match& record = *found.record;
        const Luau::AstExpr* condition = node->body.data[0]->as<Luau::AstStatAssign>()->values.data[0];
        const Range subject = map.range(condition->location);
        if (record.end.empty()) error(record.keyword, "expected 'end' to close 'match'");
        bool booleans[2] = {}; // Whether an unguarded arm takes it.
        bool runs = false; // Whether comparing can run code, which could assign the subject.
        size_t comparisons = 0;
        for (size_t k = 0; k < record.arms.size(); ++k)
        {
            const MatchArm& arm = record.arms[k];
            if (arm.then.empty()) error(arm.when, "expected 'then' after the patterns of 'when'");
            runs = runs || !arm.guard.empty();
            auto* body = k + 1 < node->body.size ? node->body.data[k + 1]->as<Luau::AstStatBlock>() : nullptr;
            auto* patterns = body && body->body.size ? body->body.data[0]->as<Luau::AstStatAssign>() : nullptr;
            if (!patterns) continue;
            comparisons += patterns->values.size;
            for (Luau::AstExpr* pattern : patterns->values)
            {
                const char* what = unsupported(pattern);
                if (what && *what)
                    error(map.range(pattern->location), std::string("match patterns are literals, names and dotted paths; ") + what + " is not one");
                if (auto* constant = pattern->as<Luau::AstExprConstantBool>(); constant && arm.guard.empty()) booleans[constant->value] = true;
                // A name's value may have a metatable, with an `__eq` or an `__index`.
                runs = runs || pattern->is<Luau::AstExprIndexName>() || pattern->is<Luau::AstExprGlobal>() || pattern->is<Luau::AstExprLocal>();
            }
        }
        const size_t id = record.keyword.begin;
        const auto* local = condition->as<Luau::AstExprLocal>();
        // What belongs to another function is read once, not for every pattern.
        const bool direct = local && !(runs && changes(local)) && !(local->upvalue && comparisons > 1);
        const std::string names = path(condition);
        const std::string named = local ? std::string(local->local->name.value) : std::string();
        // What is stock Luau on one line can be written twice in the text that types read.
        const std::string text = subject.begin < subject.end && subject.end <= source.size()
            ? std::string(source.substr(subject.begin, subject.end - subject.begin))
            : std::string();
        const bool plain = !text.empty() && (candidates.layouts.empty() || text.find("size") == std::string::npos) && text.size() < 200 && text.find_first_of("?\n@{") == std::string::npos &&
            text.find("=>") == std::string::npos && text.find("--") == std::string::npos && text.find("match") == std::string::npos &&
            text.find("function") == std::string::npos && (text.find('[') == std::string::npos || text.find(':') == std::string::npos);
        const auto add = [&](Range range, std::vector<Part> parts, Rewrite::Policy policy, Range anchor) {
            document.rewrites.push_back({range, range.empty() ? Rewrite::Open : Rewrite::Replace, anchor, std::move(parts), {}, policy});
        };
        const Rewrite::Policy policy = wanted;
        {
            const bool compiled = policy == Rewrite::Compile;
            const bool held = !compiled || !direct;
            // Each test names the subject again: what is wrong with it is reported there, once.
            const auto at = [&](Range token) { return compiled || names.empty() ? token : subject; };
            const auto tested = [&](std::string before, std::string after) {
                const std::string text = compiled ? (direct ? named : "") : names;
                return text.empty() ? std::vector<Part>{literal(std::move(before)), stem(id, std::move(after))}
                                    : std::vector<Part>{literal(before + text + after)};
            };
            if (held && !compiled && names.empty() && plain)
                // The old solver forgets which strings or booleans an unannotated local can hold.
                add(record.keyword, {literal("do local "), stem(id, ": typeof("), {Part::Source, text, subject.begin}, literal(") =")}, policy,
                    record.keyword);
            else if (held) add(record.keyword, {literal("do local "), stem(id, " =")}, policy, record.keyword);
            else
            {
                add(record.keyword, {}, policy, record.keyword);
                add(subject, {}, policy, subject);
            }
            for (size_t k = 0; k < record.arms.size(); ++k)
            {
                const MatchArm& arm = record.arms[k];
                const bool guarded = !arm.guard.empty();
                add(arm.when, tested(std::string(k ? "elseif " : " if ") + (guarded ? "(" : ""), " =="), policy, at(arm.when));
                for (const Range comma : arm.commas) add(comma, tested(" or ", " =="), policy, at(comma));
                if (guarded) add(arm.guard, {literal(") and (")}, policy, arm.guard);
                if (guarded && !arm.then.empty()) add(arm.then, {literal(") then")}, policy, arm.then);
                if (arm.then.empty()) add(arm.then, {literal(guarded ? ") then " : " then ")}, policy, arm.when);
            }
            if (record.otherwise.empty() && !record.end.empty())
            {
                std::vector<Part> parts;
                // Control flow analysis knows `error` by that name only, and a type function
                // cannot see the chunk's locals.
                const bool raised = !found.inTypeFunction && (compiled || found.shadowed.error);
                // The old solver does not take `false` from what is left of a boolean without `true`.
                // It narrows by `type` or `typeof` under their global names only; where locals hide
                // both, it still splits a boolean into `true` and `false` by truthiness, so the
                // rest is checked on each side.
                const bool booleansLeft = !compiled && booleans[0] && booleans[1];
                const bool split = booleansLeft && found.shadowed.type && found.shadowed.typeof_;
                if (booleansLeft && !split)
                {
                    parts = tested(found.shadowed.type ? " elseif typeof(" : " elseif type(", ") == \"boolean\" then ");
                    parts.push_back(raised ? operation("_error") : literal("error"));
                    parts.push_back(literal("(\"\")"));
                }
                parts.push_back(literal(" else "));
                const auto subject = [&](std::string before, std::string after) {
                    for (Part part : tested(std::move(before), std::move(after))) parts.push_back(std::move(part));
                };
                if (split)
                {
                    subject("if ", " then if ");
                    subject("", " ~= true then local ");
                    parts.push_back(stem(id, "_case: never = "));
                    subject("", " end elseif ");
                    subject("", " ~= false then local ");
                    parts.push_back(stem(id, "_case: never = "));
                    subject("", " end ");
                }
                else if (!compiled)
                {
                    parts.push_back(literal("local "));
                    parts.push_back(stem(id, "_case: never = "));
                    subject("", " ");
                }
                if (raised) parts.push_back(operation("_error"));
                else parts.push_back(literal("error"));
                parts.push_back(literal("(\"JSL match had no matching case\") "));
                document.rewrites.push_back({{record.end.begin, record.end.begin}, Rewrite::Split, record.keyword, std::move(parts), {}, policy});
            }
            if (held && !record.end.empty()) add(record.end, {literal("end end")}, policy, record.end);
        }
    }

    // Generated text in place of a range, which keeps its line breaks.
    Rewrite gap(Range range, std::vector<Part> parts, Range anchor, Rewrite::Policy policy = Rewrite::Both) const
    {
        std::string lines;
        for (size_t at = range.begin; at < range.end; ++at)
            if (source[at] == '\n') lines += '\n';
        if (!lines.empty()) parts.push_back(literal(lines));
        return {range, range.empty() ? Rewrite::Split : Rewrite::Replace, anchor, std::move(parts), {}, policy};
    }
    // `span` is what an insertion belongs to: a slice that begins there must not repeat it.
    void put(Range range, std::vector<Part> parts, Range anchor, Rewrite::Policy policy = Rewrite::Both, Range span = {})
    {
        document.rewrites.push_back(gap(range, std::move(parts), anchor, policy));
        if (range.empty()) document.rewrites.back().span = span;
    }

    // The buffer and offset of a layout access: as written when that is a name or a number no
    // code in between can change, and otherwise what the access holds in locals.
    struct Place
    {
        Range base, index, bracket;
        size_t id = 0;
        std::string baseText, indexText; // Empty when held.
        const Layout* layout = nullptr;
        const LayoutField* field = nullptr;
    };

    std::string settled(const Luau::AstExpr* node, bool runs) const
    {
        if (auto* local = node->as<Luau::AstExprLocal>(); local && !(runs && changes(local))) return local->local->name.value;
        if (node->is<Luau::AstExprConstantNumber>())
        {
            const Range range = map.range(node->location);
            return std::string(source.substr(range.begin, range.end - range.begin));
        }
        return "";
    }

    // False when the access cannot be lowered; the reason is reported.
    bool place(Luau::AstExprIndexExpr* node, bool runs, Place& out)
    {
        const LayoutAccess& record = candidates.accesses[laid.at(node)];
        const std::string name(source.substr(record.name.begin, record.name.end - record.name.begin));
        out.layout = layoutNamed(name);
        out.base = map.range(node->expr->location);
        out.index = map.range(node->index->location);
        out.bracket = record.bracket;
        out.id = record.name.begin;
        out.baseText = settled(node->expr, runs);
        if (!node->expr->is<Luau::AstExprLocal>()) out.baseText.clear();
        out.indexText = settled(node->index, runs);
        if (!out.layout)
        {
            error(record.name, "unknown layout '" + name + "'");
            return false;
        }
        if (record.field.empty()) return true;
        out.field = fieldOf(*out.layout, record.field);
        return out.field != nullptr;
    }

    const LayoutField* fieldOf(const Layout& layout, Range key)
    {
        const std::string_view name = source.substr(key.begin, key.end - key.begin);
        auto& fields = fieldsOf[&layout];
        if (fields.empty())
            for (const LayoutField& field : layout.fields) fields.emplace(field.name, &field);
        if (const auto found = fields.find(std::string(name)); found != fields.end()) return kindSize(found->second->kind) ? found->second : nullptr;
        error(key, "layout '" + layout.name + "' has no field '" + std::string(name) + "'");
        return nullptr;
    }

    static void append(std::vector<Part>& out, std::vector<Part> more)
    {
        for (Part& part : more) out.push_back(std::move(part));
    }
    static Part baseOf(const Place& at, std::string after)
    {
        return at.baseText.empty() ? stem(at.id, "_buffer" + after) : literal(at.baseText + after);
    }
    static Part indexOf(const Place& at, std::string after)
    {
        return at.indexText.empty() ? stem(at.id, "_at" + after) : literal(at.indexText + after);
    }
    static std::string plus(size_t offset) { return offset ? " + " + std::to_string(offset) : ""; }

    std::vector<Part> reading(const Place& at, const LayoutField& field) const
    {
        if (field.kind != "f32x3")
            return {bufferCall(".read" + field.kind + "("), baseOf(at, ", "), indexOf(at, plus(field.offset) + ")")};
        std::vector<Part> out{library("vector", vectorShadowed, ".create(")};
        for (size_t k = 0; k < 3; ++k)
            append(out, {bufferCall(".readf32("), baseOf(at, ", "), indexOf(at, plus(field.offset + 4 * k) + (k < 2 ? "), " : "))"))});
        return out;
    }

    // Writes `value`, a name or a constant when the kind is f32x3.
    std::vector<Part> writing(const Place& at, const LayoutField& field, std::vector<Part> value, Rewrite::Policy policy) const
    {
        std::vector<Part> out;
        if (field.kind != "f32x3")
        {
            out = {bufferCall(".write" + field.kind + "("), baseOf(at, ", "), indexOf(at, plus(field.offset) + ", ")};
            append(out, std::move(value));
            out.push_back(literal(") "));
        }
        else if (policy == Rewrite::Compile)
        {
            append(out, std::move(value));
            append(out, {literal(":writef32x3("), baseOf(at, ", "), indexOf(at, plus(field.offset) + ") ")});
        }
        else
            for (size_t k = 0; k < 3; ++k)
            {
                append(out, {bufferCall(".writef32("), baseOf(at, ", "), indexOf(at, plus(field.offset + 4 * k) + ", ")});
                append(out, value);
                out.push_back(literal(k == 0 ? ".x) " : k == 1 ? ".y) " : ".z) "));
            }
        return out;
    }

    // Rewrites `from` through the access's ']' into the declarations of what is held, between
    // `before` and `after`. `ends` is where the text after it stops.
    void hold(const Place& at, size_t from, size_t ends, const char* before, std::vector<Part> after, Range anchor, bool declared,
        Rewrite::Policy policy = Rewrite::Both)
    {
        std::vector<Part> head{literal(before)};
        size_t cursor = from;
        if (at.baseText.empty())
        {
            if (!declared) head.push_back(literal("local "));
            declared = false;
            head.push_back(stem(at.id, "_buffer = "));
            put({cursor, at.base.begin}, std::move(head), anchor, policy, {from, ends});
            head = {literal(" ")};
            cursor = at.base.end;
        }
        if (at.indexText.empty())
        {
            if (!declared) head.push_back(literal("local "));
            declared = false;
            head.push_back(stem(at.id, "_at = "));
            put({cursor, at.index.begin}, std::move(head), anchor, policy);
            head = {literal(" ")};
            cursor = at.index.end;
        }
        // Still inside the source's own `local`: the first name is the first read's.
        if (declared && !after.empty() && after.front().text == "local ") after.erase(after.begin());
        append(head, std::move(after));
        put({cursor, ends}, std::move(head), anchor, policy);
    }

    // Whether a held vector read is the value of a statement that can declare what is held, as
    // handwritten code would: types keep the wrapper, which changes no declaration.
    bool heldByStatement(Luau::AstExprIndexExpr* node, Range span, Range bracket)
    {
        const auto found = alone.find(node);
        if (found == alone.end() || coalescing.count(found->second)) return false;
        for (Luau::AstExpr* base = node->expr; base; base = baseOf(base))
            if (safe.count(base)) return false;
        Luau::AstStat* statement = found->second;
        // `..=` reads its target first; the offset may assign that.
        if (auto* compound = statement->as<Luau::AstStatCompoundAssign>(); compound && compound->op == Luau::AstExprBinary::Concat) return false;
        // A pattern rewrites its declaration itself.
        if (auto* local = statement->as<Luau::AstStatLocal>(); local && patternAt.count(map.begin(local->vars.data[0]->location.begin))) return false;
        const size_t begin = map.begin(statement->location.begin);
        if (begin == SIZE_MAX || begin >= span.begin) return false;
        // An `export` before it would export what is held.
        const size_t word = source.find_last_not_of(" \t\r\n", begin ? begin - 1 : 0);
        if (begin != 0 && word != std::string_view::npos && word >= 5 && source.substr(word - 5, 6) == "export") return false;
        const std::string prefix(source.substr(begin, span.begin - begin));
        if (prefix.find("typeof") != std::string::npos) return false; // Its expression has rewrites of its own.
        if (prefix.find('\n') != std::string::npos || prefix.find("--") != std::string::npos) return false;
        const bool closed = statement->is<Luau::AstStatAssign>() || statement->is<Luau::AstStatCompoundAssign>();
        // A function has 200 locals at most.
        if (!closed && !statement->is<Luau::AstStatReturn>() && ++holders[owners[node]] > 16) return false;
        Place at;
        if (!place(node, true, at) || (!at.baseText.empty() && !at.indexText.empty())) return false;
        std::vector<Part> parts{literal(" "), {Part::Source, prefix, begin}};
        append(parts, reading(at, *at.field));
        if (closed) parts.push_back(literal(apart(" end", span.end)));
        hold(at, begin, span.end, closed ? "do " : "", std::move(parts), bracket, false, Rewrite::Compile);
        return true;
    }

    void layouts()
    {
        document.layouts = candidates.layouts;
        document.layoutAccesses = candidates.accesses;
        for (LayoutAccess& access : document.layoutAccesses)
            if (const auto known = layoutAt.find(std::string(source.substr(access.name.begin, access.name.end - access.name.begin))); known != layoutAt.end())
                access.layout = known->second;
        for (const Diagnostic& wrong : candidates.errors) document.errors.push_back(wrong);
        // A statement stays, so that what is around it does not join.
        for (const Layout& layout : candidates.layouts) put(layout.range, {literal(apart("do end", layout.range.end))}, layout.range);
        for (size_t k = 0; k < document.locals.size(); ++k) patternAt.emplace(document.locals[k].pattern.range.begin, k);
        for (const auto& found : assigns) coalescing.insert(found.first);
        for (Luau::AstStatLocal* node : locals) layoutRead(node);
        for (Luau::AstStatAssign* node : assignments)
            for (Luau::AstExpr* target : node->vars)
                if (auto* index = target->as<Luau::AstExprIndexExpr>(); index && laid.count(index) && !done.count(index))
                {
                    done.insert(index);
                    if (coalescing.count(node)) error(candidates.accesses[laid[index]].bracket, "'\?\?=' does not assign to a layout");
                    else if (node->vars.size != 1 || node->values.size != 1)
                        error(candidates.accesses[laid[index]].bracket, "a layout is written by an assignment of one value");
                    else
                        layoutWrite(index, node->values.data[0]);
                }
        for (Luau::AstStatCompoundAssign* node : compounds)
            if (auto* index = node->var->as<Luau::AstExprIndexExpr>(); index && laid.count(index) && !done.count(index))
            {
                done.insert(index);
                layoutCompound(index, node);
            }
        for (Luau::AstExprIndexExpr* node : laidOrder)
            if (!done.count(node)) layoutField(node);
    }

    void layoutRead(Luau::AstStatLocal* node)
    {
        auto* index = node->values.data[0]->as<Luau::AstExprIndexExpr>();
        if (!index || !laid.count(index) || !candidates.accesses[laid[index]].field.empty()) return;
        const size_t at = node->vars.size ? map.begin(node->vars.data[0]->location.begin) : SIZE_MAX;
        const auto pattern = patternAt.find(at);
        if (pattern == patternAt.end()) return; // Reported as any other use of a whole layout.
        LocalPattern* const local = &document.locals[pattern->second];
        done.insert(index);
        if (throughSafe(index)) return;
        Place place;
        if (!this->place(index, true, place)) return;
        local->layout = true;
        if (!local->colon.empty()) error(local->colon, "a pattern over a layout takes no annotation");
        if (!local->exported.empty()) error(local->exported, "a pattern over a layout cannot be exported");
        std::vector<Part> parts;
        for (const PatternField& field : local->pattern.fields)
        {
            if (field.key.empty() || (!field.target.record && field.target.range.empty())) continue;
            if (field.target.record)
            {
                error(field.target.range, "a layout field is a number or a vector: there is nothing to destructure");
                continue;
            }
            const Range name = field.target.range;
            const std::string bound(source.substr(name.begin, name.end - name.begin));
            // A read would see the new name instead.
            if (bound == place.baseText) place.baseText.clear();
            if (bound == place.indexText) place.indexText.clear();
        }
        // What belongs to another function is read once, not for every field.
        if (auto* outer = index->expr->as<Luau::AstExprLocal>(); wanted == Rewrite::Compile && outer && outer->upvalue && local->pattern.fields.size() > 1) place.baseText.clear();
        for (const PatternField& field : local->pattern.fields)
        {
            if (field.key.empty() || field.target.record || field.target.range.empty()) continue;
            const LayoutField* found = fieldOf(*place.layout, field.key);
            if (!found) continue;
            const Range name = field.target.range;
            parts.push_back(literal("local "));
            parts.push_back({Part::Source, std::string(source.substr(name.begin, name.end - name.begin)), name.begin});
            parts.push_back(literal(" = "));
            append(parts, reading(place, *found));
            parts.push_back(literal(" "));
        }
        // A pattern that binds nothing still evaluates what it would read from.
        if (local->pattern.fields.empty())
        {
            place.baseText.clear();
            place.indexText.clear();
        }
        else if (parts.empty()) return;
        hold(place, local->pattern.range.begin, map.end(index->location.end), "", std::move(parts), local->pattern.range, true);
    }

    // Whether a layout access belongs to a safe chain it cannot be lowered in, which is reported.
    bool throughSafe(Luau::AstExprIndexExpr* node)
    {
        if (safe.count(node))
        {
            error(candidates.accesses[laid[node]].bracket, "'?[' does not read a layout: test the buffer first");
            return true;
        }
        if (safe.empty()) return false;
        for (Luau::AstExpr* base = node->expr; base; base = baseOf(base))
            if (safe.count(base))
            {
                const Access* access = safe.at(base);
                if (access->base->is<Luau::AstExprLocal>() && !candidates.accesses[laid[node]].field.empty()) return false;
                error(candidates.operators[access->at].token, "a safe access that goes on through a layout takes one operator, after a local, and one field");
                return true;
            }
        return false;
    }

    // Whether `expression` is a number without running code: a numeric literal, a numeric `for`
    // variable nothing assigns, or arithmetic of those.
    bool numeric(const Luau::AstExpr* expression) const
    {
        for (;;)
            if (auto* group = expression->as<Luau::AstExprGroup>()) expression = group->expr;
            else if (auto* cast = expression->as<Luau::AstExprTypeAssertion>()) expression = cast->expr;
            else break;
        if (expression->is<Luau::AstExprConstantNumber>()) return true;
        if (auto* local = expression->as<Luau::AstExprLocal>())
            return counters.count(local->local) && !everAssigned.count(local->local);
        if (auto* unary = expression->as<Luau::AstExprUnary>())
            return unary->op == Luau::AstExprUnary::Op::Minus && numeric(unary->expr);
        if (auto* binary = expression->as<Luau::AstExprBinary>())
            switch (binary->op)
            {
            case Luau::AstExprBinary::Add: case Luau::AstExprBinary::Sub: case Luau::AstExprBinary::Mul:
            case Luau::AstExprBinary::Div: case Luau::AstExprBinary::FloorDiv: case Luau::AstExprBinary::Mod:
            case Luau::AstExprBinary::Pow:
                return numeric(binary->left) && numeric(binary->right);
            default:
                return false;
            }
        return false;
    }

    // Whether the offset can assign the local that the buffer is read from: it calls, indexes,
    // or applies an operator that can reach a metamethod.
    bool offsetChanges(Luau::AstExprIndexExpr* node) const
    {
        const Luau::AstExpr* base = node->expr;
        for (;;)
            if (auto* group = base->as<Luau::AstExprGroup>()) base = group->expr;
            else if (auto* cast = base->as<Luau::AstExprTypeAssertion>()) base = cast->expr;
            else break;
        const auto* local = base->as<Luau::AstExprLocal>();
        if (!local || !changes(local)) return false;
        struct Runs final : Luau::AstVisitor
        {
            const Locator* self;
            bool found = false;
            explicit Runs(const Locator* self) : self(self) {}
            bool visit(Luau::AstExprCall*) override { return !(found = true); }
            bool visit(Luau::AstExprIndexName*) override { return !(found = true); }
            bool visit(Luau::AstExprIndexExpr*) override { return !(found = true); }
            bool visit(Luau::AstExprFunction*) override { return false; }
            // `{x}` converts with tostring, which may run `__tostring`.
            bool visit(Luau::AstExprInterpString*) override { return !(found = true); }
            bool visit(Luau::AstExprUnary* unary) override
            {
                if (unary->op != Luau::AstExprUnary::Op::Not && !self->numeric(unary->expr)) found = true;
                return !found;
            }
            bool visit(Luau::AstExprBinary* binary) override
            {
                // `and` and `or` only test; `==` and `~=` reach `__eq` only between two tables
                // or two userdata, never against a literal.
                const auto literal = [](const Luau::AstExpr* e) {
                    return e->is<Luau::AstExprConstantNumber>() || e->is<Luau::AstExprConstantString>() ||
                           e->is<Luau::AstExprConstantNil>() || e->is<Luau::AstExprConstantBool>();
                };
                switch (binary->op)
                {
                case Luau::AstExprBinary::And: case Luau::AstExprBinary::Or:
                    break;
                case Luau::AstExprBinary::CompareEq: case Luau::AstExprBinary::CompareNe:
                    if (!literal(binary->left) && !literal(binary->right)) found = true;
                    break;
                default:
                    if (!self->numeric(binary->left) || !self->numeric(binary->right)) found = true;
                }
                return !found;
            }
        } runs(this);
        node->index->visit(&runs);
        return runs.found;
    }

    // `buffer[Name.field @ offset]`, and the safe access or chain it may be part of, around it.
    void layoutField(Luau::AstExprIndexExpr* node)
    {
        const LayoutAccess& record = candidates.accesses[laid[node]];
        if (record.field.empty())
        {
            error(record.name, "a whole layout is read by 'local {...} =' and written by '= {...}'");
            return;
        }
        Place at;
        if (throughSafe(node) || !place(node, false, at)) return;
        const Range span{at.base.begin, map.end(node->location.end)};
        const bool simple = !at.baseText.empty() && !at.indexText.empty();
        if (!simple && (at.field->kind == "f32x3" || offsetChanges(node)))
        {
            // Read in order, or three times: held by a wrapper, which -O2 inlines.
            const Rewrite::Policy policy = heldByStatement(node, span, record.bracket) ? Rewrite::Types : Rewrite::Both;
            const bool variadic = usesVarargs(span, owners[node]);
            // A statement cannot begin with a bracket: it would call what is before it.
            if (const auto statement = statementEnds.find(span.begin); statement != statementEnds.end())
            {
                const Range whole{span.begin, statement->second};
                document.rewrites.push_back({{whole.begin, whole.begin}, Rewrite::Open, record.bracket, {literal("do ")}, whole});
                document.rewrites.push_back({{whole.end, whole.end}, Rewrite::Close, record.bracket, {literal(apart(" end", whole.end))}, whole});
                statementEnds.erase(statement);
            }
            document.rewrites.push_back({{span.begin, span.begin}, Rewrite::Open, record.bracket,
                {literal(variadic ? "(function(...) local " : "(function() local "), stem(at.id, "_buffer = ")}, span, policy});
            put({at.base.end, at.index.begin}, {literal(" local "), stem(at.id, "_at = ")}, record.bracket, policy);
            at.baseText.clear();
            at.indexText.clear();
            std::vector<Part> parts{literal(" return ")};
            append(parts, reading(at, *at.field));
            parts.push_back(literal(variadic ? " end)(...)" : " end)()"));
            put({at.index.end, span.end}, std::move(parts), record.bracket, policy);
        }
        else if (simple)
            put(span, reading(at, *at.field), record.bracket);
        else
        {
            insert(span.begin, record.bracket, {bufferCall(".read" + at.field->kind + "(")}, span);
            put({at.base.end, at.index.begin}, {literal(", (")}, record.bracket);
            put({at.index.end, span.end}, {literal(")" + plus(at.field->offset) + ")")}, record.bracket);
        }
    }

    void layoutWrite(Luau::AstExprIndexExpr* node, Luau::AstExpr* value)
    {
        const LayoutAccess& record = candidates.accesses[laid[node]];
        Place at;
        if (throughSafe(node) || !place(node, true, at)) return;
        const Range bracket = record.bracket, written = map.range(value->location);
        const Range span{at.base.begin, written.end};
        if (at.field && at.field->kind != "f32x3")
        {
            // Both are read before the value runs: a builtin would read a local after it.
            const auto changes = [](const Luau::AstExpr* expression, const std::string& text) {
                for (;;)
                    if (auto* group = expression->as<Luau::AstExprGroup>()) expression = group->expr;
                    else if (auto* cast = expression->as<Luau::AstExprTypeAssertion>()) expression = cast->expr;
                    else return text.empty() && expression->is<Luau::AstExprLocal>();
            };
            if (offsetChanges(node) || (settled(value, true).empty() && (changes(node->expr, at.baseText) || changes(node->index, at.indexText))))
            {
                hold(at, at.base.begin, written.begin, "do ",
                    {literal(" "), bufferCall(".write" + at.field->kind + "("), baseOf(at, ", "), indexOf(at, plus(at.field->offset) + ", (")}, bracket,
                    false);
                document.rewrites.push_back({{written.end, written.end}, Rewrite::Close, bracket, {literal(apart(")) end", written.end))}, span});
                return;
            }
            insert(span.begin, bracket, {literal("do ")}, span);
            insert(span.begin, bracket, {bufferCall(".write" + at.field->kind + "(")}, span);
            put({at.base.end, at.index.begin}, {literal(", (")}, bracket);
            put({at.index.end, written.begin}, {literal(")" + plus(at.field->offset) + ", (")}, bracket);
            document.rewrites.push_back({{written.end, written.end}, Rewrite::Close, bracket, {literal(apart(")) end", written.end))}, span});
            return;
        }
        struct Item
        {
            const LayoutField* field;
            Range value;
            std::string text; // Written as it is; empty when held.
        };
        std::vector<Item> items;
        if (at.field)
            items.push_back({at.field, written, ""});
        else
        {
            auto* table = value->as<Luau::AstExprTable>();
            if (!table)
            {
                error(written, "a whole layout is written from a table constructor of its fields");
                return;
            }
            std::unordered_set<std::string> seen;
            for (const Luau::AstExprTable::Item& item : table->items)
            {
                auto* key = item.key ? item.key->as<Luau::AstExprConstantString>() : nullptr;
                if (item.kind != Luau::AstExprTable::Item::Kind::Record || !key)
                {
                    error(map.range(item.value->location), "a whole layout is written from a table constructor of its fields");
                    return;
                }
                const Range keyed = map.range(key->location);
                const LayoutField* field = fieldOf(*at.layout, keyed);
                if (!field) return;
                if (!seen.insert(field->name).second)
                {
                    error(keyed, "field '" + field->name + "' is written twice");
                    return;
                }
                items.push_back({field, map.range(item.value->location), settled(item.value, true)});
            }
        }
        if (auto* outer = node->expr->as<Luau::AstExprLocal>(); wanted == Rewrite::Compile && outer && outer->upvalue && items.size() > 1) at.baseText.clear();
        // The declarations of what is held, the values in source order, then the writes.
        std::vector<std::pair<Range, std::vector<Part>>> kept; // Copied ranges, and what precedes each.
        std::unordered_map<size_t, size_t> vectors;            // Of those, the vectors, to their items.
        std::vector<Part> head{literal("do ")};
        const auto keep = [&](Range range, Part name) {
            head.push_back(literal("local "));
            head.push_back(std::move(name));
            kept.emplace_back(range, std::move(head));
            head = {literal(" ")};
        };
        if (at.baseText.empty()) keep(at.base, stem(at.id, "_buffer = "));
        if (at.indexText.empty()) keep(at.index, stem(at.id, "_at = "));
        for (size_t k = 0; k < items.size(); ++k)
            if (items[k].text.empty() || items[k].field->kind == "f32x3")
            {
                items[k].text.clear();
                if (items[k].field->kind == "f32x3") vectors.emplace(kept.size(), k);
                keep(items[k].value, stem(at.id, "_v" + std::to_string(k) + " = "));
            }
        const Rewrite::Policy policy = wanted;
        {
            size_t cursor = span.begin;
            for (size_t n = 0; n < kept.size(); ++n)
            {
                const auto& [range, before] = kept[n];
                std::vector<Part> parts = before;
                // Native code writes what it knows to be a vector with three stores.
                if (const auto found = vectors.find(n); policy == Rewrite::Compile && found != vectors.end())
                    parts.back() = stem(at.id, "_v" + std::to_string(found->second) + ": vector = ");
                put({cursor, range.begin}, std::move(parts), bracket, policy, span);
                cursor = range.end;
            }
            std::vector<Part> tail = head;
            for (size_t k = 0; k < items.size(); ++k)
                append(tail, writing(at, *items[k].field,
                                 {items[k].text.empty() ? stem(at.id, "_v" + std::to_string(k)) : literal(items[k].text)}, policy));
            tail.push_back(literal(apart("end", span.end)));
            put({cursor, span.end}, std::move(tail), bracket, policy);
        }
    }

    void layoutCompound(Luau::AstExprIndexExpr* node, Luau::AstStatCompoundAssign* statement)
    {
        const LayoutAccess& record = candidates.accesses[laid[node]];
        Place at;
        if (record.field.empty())
        {
            error(record.name, "a whole layout is read by 'local {...} =' and written by '= {...}'");
            return;
        }
        if (throughSafe(node) || !place(node, true, at)) return;
        const Range value = map.range(statement->value->location);
        if (at.field->kind == "f32x3")
        {
            const Rewrite::Policy policy = wanted;
            {
                std::vector<Part> parts{literal(" local "), stem(at.id, policy == Rewrite::Compile ? "_v: vector = " : "_v = ")};
                append(parts, reading(at, *at.field));
                parts.push_back(literal(" " + Luau::toString(statement->op) + " ("));
                hold(at, at.base.begin, value.begin, "do ", std::move(parts), record.bracket, false, policy);
                parts = {literal(") ")};
                append(parts, writing(at, *at.field, {stem(at.id, "_v")}, policy));
                parts.push_back(literal(apart("end", value.end)));
                document.rewrites.push_back(
                    {{value.end, value.end}, Rewrite::Close, record.bracket, std::move(parts), {at.base.begin, value.end}, policy});
            }
            return;
        }
        std::vector<Part> parts{literal(" "), bufferCall(".write" + at.field->kind + "("), baseOf(at, ", "),
            indexOf(at, plus(at.field->offset) + ", ")};
        append(parts, reading(at, *at.field));
        parts.push_back(literal(" " + Luau::toString(statement->op) + " ("));
        hold(at, at.base.begin, value.begin, "do ", std::move(parts), record.bracket, false);
        document.rewrites.push_back({{value.end, value.end}, Rewrite::Close, record.bracket, {literal(apart(")) end", value.end))}, {at.base.begin, value.end}});
    }

    // What the tree says once all of it was seen: chains are followed outward.
    void operators()
    {
        for (const Access& access : accesses) safe.emplace(access.node, &access);
        for (const Matched& found : matched) match(found);
        struct Piece
        {
            Range range;
            size_t at; // The operator, outermost first within one range.
            std::vector<Part> open, close;
            Rewrite::Policy policy = Rewrite::Both;
        };
        std::vector<Piece> pieces;
        std::vector<Rewrite> ends; // Of the blocks around hoisted values, in opening order.
        // Chains by their range: the operators of one share it, and are lowered together.
        std::map<std::pair<size_t, size_t>, Chain> chains;
        std::unordered_map<size_t, std::vector<size_t>> slicesByEnd; // By the end of what they slice.
        for (size_t k = 0; k < document.slices.size(); ++k) slicesByEnd[document.slices[k].source.end].push_back(k);
        std::sort(varargs.begin(), varargs.end());
        for (const Access& access : accesses)
        {
            Luau::AstExpr* top = access.node;
            bool sliced = false;
            const size_t begin = map.begin(access.base->location.begin);
            size_t end = map.end(top->location.end);
            for (;;)
            {
                if (auto it = chain.find(top); top && it != chain.end())
                    top = it->second;
                else
                {
                    Slice* slice = nullptr;
                    if (const auto ending = slicesByEnd.find(end); ending != slicesByEnd.end())
                        for (const size_t k : ending->second)
                            if (!slice && document.slices[k].source.begin <= begin && document.slices[k].range.end > end) slice = &document.slices[k];
                    if (!slice) break;
                    // The lowered slice is a call of its own in Luau's tree, found by its range.
                    slice->loop = SIZE_MAX;
                    sliced = true;
                    end = slice->range.end;
                    auto next = bases.find({slice->range.begin, end});
                    top = next == bases.end() ? nullptr : next->second;
                    if (!top) break;
                }
                end = map.end(top->location.end);
            }
            Chain& whole = chains[{begin, end}];
            whole.top = top;
            whole.statement = top && statements.count(top) && top->is<Luau::AstExprCall>();
            whole.links.push_back(&access);
            whole.sliced = whole.sliced || sliced;
        }
        for (const auto& [node, at] : assigns) coalescing.insert(node);
        std::unordered_map<const Luau::AstExpr*, size_t> coalescedAt;
        for (size_t k = 0; k < coalesces.size(); ++k) coalescedAt.emplace(coalesces[k].node, k);
        const auto operatorOf = [&](size_t k) { return candidates.operators[coalesces[k].at].token; };
        // `a ?? b ?? c` is lowered together, and reads left to right. A long one is split: a
        // function has 200 locals at most.
        std::vector<Group> groups;
        std::vector<bool> lowered(coalesces.size());
        for (size_t outer = 0; outer < coalesces.size(); ++outer) // A parent comes before its operands.
        {
            if (lowered[outer]) continue;
            Group group{};
            for (size_t k = outer;;)
            {
                lowered[k] = true;
                group.links.push_back(k);
                const auto left = coalescedAt.find(coalesces[k].node->left);
                if (left == coalescedAt.end() || group.links.size() == 100) break;
                k = left->second;
            }
            std::reverse(group.links.begin(), group.links.end());
            group.first = coalesces[group.links.front()].node->left;
            group.wrapped = !group.first->is<Luau::AstExprLocal>() || group.links.size() > 1;
            std::vector<Luau::AstExpr*> rest;
            for (const size_t k : group.links) rest.push_back(coalesces[k].node->right);
            // A first local alone is an if-expression, which Luau folds.
            group.holds = group.wrapped || (!coalesces[outer].unrolled && heldCheaper(group.first->as<Luau::AstExprLocal>()));
            if (group.holds) group.taken = taker(coalesces[outer].node, operatorOf(group.links.front()).begin, coalesces[outer].function, rest);
            groups.push_back(std::move(group));
        }
        std::vector<Chain*> chained;
        const bool namesVectors = !chains.empty() && source.find("vector") != std::string_view::npos;
        for (auto& [range, whole] : chains)
        {
            std::sort(whole.links.begin(), whole.links.end(), [](const Access* a, const Access* b) { return a->at < b->at; });
            const auto* local = whole.links[0]->base->as<Luau::AstExprLocal>();
            whole.held = !local || heldCheaper(local);
            if (whole.statement || whole.sliced || (whole.links.size() == 1 && !whole.held)) continue;
            if (whole.top)
                whole.taken = taker(whole.top, candidates.operators[whole.links[0]->at].token.begin, whole.links[0]->function, {whole.top});
            whole.wrapped = mayBeVector(whole.taken) || startsTyped(whole.links[0]->base) || (namesVectors && !startsUnknown(whole.links[0]->base));
            if (whole.wrapped) whole.taken = {};
            chained.push_back(&whole);
        }
        followLeading();
        std::unordered_map<const Luau::AstExpr*, Group*> groupOf;
        for (Group& group : groups) groupOf.emplace(coalesces[group.links.back()].node, &group);
        std::unordered_map<const Luau::AstExpr*, Chain*> chainOf;
        for (Chain* whole : chained)
            if (whole->top) chainOf.emplace(whole->top, whole);
        for (Group& group : groups)
            if (const auto found = chainOf.find(group.first); found != chainOf.end() && (mayBeVector(group.taken) || found->second->wrapped))
            {
                group.taken = {};
                group.kept = found->second->wrapped = true;
            }
        for (const Leading& first : leading)
            for (Luau::AstExpr* node : first.path)
            {
                const auto group = groupOf.find(node);
                const auto whole = chainOf.find(node);
                // The first that has edits is the only one that can be moved.
                if (group == groupOf.end() && whole == chainOf.end() && !coalescedAt.count(node) && !safe.count(node) &&
                    !(node->is<Luau::AstExprIndexExpr>() && laid.count(node->as<Luau::AstExprIndexExpr>())))
                    continue;
                if (group != groupOf.end() && group->second->holds && !group->second->kept && !group->second->taken)
                    group->second->taken = hoisted(first, node, operatorOf(group->second->links.front()).begin);
                else if (whole != chainOf.end() && !whole->second->taken && !whole->second->wrapped)
                    whole->second->taken = hoisted(first, node, candidates.operators[whole->second->links[0]->at].token.begin);
                break;
            }
        withholdCaptured(groups, chained);
        const auto opens = [&](const Taker& taken, Range anchor, bool untypedFirst) {
            if (!taken || taken.inner) return;
            for (std::string_view name : taken.builtinGlobals)
                if (std::find(document.hoistedBuiltinGlobals.begin(), document.hoistedBuiltinGlobals.end(), name) == document.hoistedBuiltinGlobals.end())
                    document.hoistedBuiltinGlobals.emplace_back(name);
            std::vector<Part> parts;
            if (!taken.before.empty())
                parts = {literal(taken.end ? "do local " : "local "), taken.held(untypedFirst ? ": any = " : " = ")};
            else if (!taken.local) parts = {literal("do local "), taken.held(" =")};
            else return;
            document.rewrites.push_back({taken.before.empty() ? taken.keyword : taken.before, Rewrite::Replace, anchor, std::move(parts), {}, Rewrite::Compile});
            if (taken.end)
                ends.push_back({{taken.end, taken.end}, Rewrite::Close, anchor, {literal(apart(" end", taken.end))}, {taken.before.begin, taken.end},
                    Rewrite::Compile});
        };
        const auto closes = [&](const Taker& taken, std::vector<Part>& parts, size_t at) {
            if (!taken) return;
            if (!taken.inner && !taken.before.empty())
            {
                parts.push_back(literal(" "));
                parts.push_back({Part::Source, taken.prefix, taken.before.begin});
                parts.push_back(taken.held(""));
            }
            else if (!taken.inner && !taken.local)
                for (Part part : {literal(" return "), taken.held(" end")}) parts.push_back(std::move(part));
            // What is left out goes with the text that the statement ends in.
            for (const Range &around : {taken.head, taken.tail})
                if (!taken.inner && !around.empty()) document.rewrites.push_back({around, Rewrite::Replace, around, {}, {}, Rewrite::Compile});
            parts.push_back(literal(apart("", taken.inner || taken.tail.empty() ? at : taken.tail.end)));
        };
        // A chain that a held value begins as is held in the same local.
        for (Group& group : groups)
            if (const auto found = chainOf.find(group.first); group.taken && found != chainOf.end() && !found->second->taken &&
                (!group.taken.local || !names(group.first, group.taken.local->name)))
            {
                found->second->taken = group.taken;
                found->second->taken.inner = true;
                found->second->taken.declares = false;
                found->second->taken.head = found->second->taken.tail = {};
            }
        // Native code would give a local the declared type of the one it begins as.
        const auto untyped = [&](const Taker& taken, bool last) {
            if ((last && taken.type.empty()) || !taken.declares || taken.local->annotation) return;
            const Range name = map.range(taken.local->location);
            document.rewrites.push_back({{name.end, name.end}, Rewrite::Split, name, {literal(last ? ": " + taken.type : ": any")}, {}, Rewrite::Compile});
        };
        std::vector<bool> untypedGroups;
        for (const Group& group : groups)
        {
            const Luau::AstExpr* first = group.first;
            for (;;)
                if (auto* inner = first->as<Luau::AstExprGroup>()) first = inner->expr;
                else if (auto* cast = first->as<Luau::AstExprTypeAssertion>()) first = cast->expr;
                else break;
            // An if-expression has its branches' type.
            const bool typed = first->is<Luau::AstExprLocal>() || first->is<Luau::AstExprIfElse>();
            untypedGroups.push_back(typed);
            untyped(group.taken, !typed);
        }
        for (const Chain* whole : chained) untyped(whole->taken, false);
        for (auto& entry : chains)
        {
            const std::pair<size_t, size_t> range = entry.first;
            Chain& whole = entry.second;
            const size_t count = whole.links.size();
            const auto* local = whole.links[0]->base->as<Luau::AstExprLocal>();
            // A statement of a wrapper cannot begin outside a slice and end inside its source.
            if (whole.sliced && (!local || count > 1))
            {
                error(candidates.operators[whole.links[0]->at].token,
                    "a safe access that goes on through a slice takes one operator, after a local: put what comes before it in one");
                // Read as plain accesses, so that nothing else is reported.
                for (const Access* link : whole.links)
                {
                    const Range at = candidates.operators[link->at].token;
                    document.rewrites.push_back({at, Rewrite::Replace, at, {}, {}});
                }
                continue;
            }
            const auto id = [&](size_t k) { return candidates.operators[whole.links[k]->at].token.begin; };
            // The value link k tests.
            const auto held = [&](size_t k, std::string text) {
                return k == 0 && local ? literal(local->local->name.value + text) : stem(id(k), std::move(text));
            };
            // What tests it: the next link's value, or the chain's.
            const auto test = [&](size_t k, std::vector<Part>& out) {
                if (k + 1 < count)
                    for (Part part : {literal("local "), stem(id(k + 1), " = if "), held(k, " == nil then nil else ")}) out.push_back(std::move(part));
                else if (whole.statement)
                    for (Part part : {literal("if "), held(k, " ~= nil then ")}) out.push_back(std::move(part));
                else
                    for (Part part : {literal(local && count == 1 ? "if " : "return if "), held(k, " == nil then nil else ")})
                        out.push_back(std::move(part));
            };
            Piece piece{{range.first, range.second}, id(0), {}, {}};
            const bool bare = local && count == 1;
            // A wrapper's result may share its register with a variable that Luau reads as a vector.
            whole.wrapped = whole.wrapped || (!whole.taken && namesVectors);
            if ((!bare || whole.taken) && !whole.statement && !whole.sliced && !whole.wrapped)
            {
                // What runs holds one local and stops at the first nil: every link is inside the
                // test of the one before it.
                piece.policy = Rewrite::Types;
                const bool variadic = usesVarargs(piece.range, whole.links[0]->function);
                const Taker& taken = whole.taken;
                const auto held = [&](std::string after) { return taken ? taken.held(std::move(after)) : stem(id(0), std::move(after)); };
                Piece runs{piece.range, id(0), {}, {}, Rewrite::Compile};
                const auto* direct = whole.held ? nullptr : local;
                opens(taken, candidates.operators[whole.links[0]->at].token, true);
                if (!taken)
                    for (Part part : {literal(variadic ? "(function(...) local " : "(function() local "), held(" = ")}) runs.open.push_back(std::move(part));
                if (direct) runs.open.push_back(literal("if " + std::string(local->local->name.value) + " == nil then nil else "));
                std::string ends;
                for (size_t k = 0; k < count; ++k)
                {
                    const Range at = candidates.operators[whole.links[k]->at].token;
                    std::vector<Part> token;
                    if (k > 0 || !direct)
                    {
                        token = {literal(" if "), held(" ~= nil then "), held(" = "), held("")};
                        ends += " end";
                    }
                    document.rewrites.push_back({at, Rewrite::Replace, at, std::move(token), {}, Rewrite::Compile});
                }
                runs.close = {literal(ends)};
                if (!taken)
                    for (Part part : {literal(" return "), stem(id(0), variadic ? " end)(...)" : " end)()")}) runs.close.push_back(std::move(part));
                closes(taken, runs.close, range.second);
                pieces.push_back(std::move(runs));
            }
            if (local && count == 1)
            {
                if (!whole.statement) piece.open.push_back(literal("("));
                piece.close = {literal(whole.statement ? apart(" end", range.second) : ")")};
            }
            else if (whole.statement)
            {
                piece.open.push_back(literal("do "));
                piece.close = {literal(apart(" end end", range.second))};
            }
            else
            {
                const bool variadic = usesVarargs(piece.range, whole.links[0]->function);
                piece.open.push_back(literal(variadic ? "(function(...) " : "(function() "));
                piece.close = {literal(variadic ? " end)(...)" : " end)()")};
            }
            if (local) test(0, piece.open);
            else
            {
                piece.open.push_back(literal("local "));
                piece.open.push_back(stem(id(0), " = "));
            }
            for (size_t k = 0; k < count; ++k)
            {
                std::vector<Part> token;
                if (k > 0 || !local)
                {
                    token.push_back(literal(" "));
                    test(k, token);
                    token.push_back(held(k, ""));
                }
                const Range at = candidates.operators[whole.links[k]->at].token;
                document.rewrites.push_back({at, Rewrite::Replace, at, std::move(token), {}, piece.policy});
            }
            pieces.push_back(std::move(piece));
        }
        for (const Group& group : groups)
        {
            const std::vector<size_t>& links = group.links;
            const size_t outer = links.back();
            const Luau::AstExpr* first = group.first;
            const auto* local = first->as<Luau::AstExprLocal>();
            const Range range{map.begin(first->location.begin), map.end(coalesces[outer].node->right->location.end)};
            const auto id = [&](size_t k) { return candidates.operators[coalesces[links[k]].at].token.begin; };
            Piece piece{range, id(0), {}, {}};
            const size_t count = links.size();
            const bool wrapped = group.wrapped;
            const Taker& taken = group.taken;
            const bool variadic = wrapped && usesVarargs(range, coalesces[outer].function);
            // What link k's test begins: the next link's value, or the result.
            const auto begins = [&](size_t k, std::vector<Part>& out) {
                if (k + 1 == count) out.push_back(literal("return "));
                else
                    for (Part part : {literal("local "), stem(id(k + 1), " = ")}) out.push_back(std::move(part));
            };
            if (wrapped) piece.open.push_back(literal(variadic ? "(function(...) " : "(function() "));
            if (local)
            {
                if (wrapped) begins(0, piece.open);
                piece.open.push_back(literal((wrapped ? "if " : "(if ") + std::string(local->local->name.value) + " ~= nil then "));
            }
            else
                for (Part part : {literal("local "), stem(id(0), " = ")}) piece.open.push_back(std::move(part));
            piece.close = {literal(!wrapped ? ")" : variadic ? " end)(...)" : " end)()")};
            for (size_t k = 0; k < count; ++k)
            {
                std::vector<Part> token{literal(k == 0 && local ? " else " : " ")};
                if (k > 0 || !local)
                {
                    begins(k, token);
                    for (Part part : {literal("if "), stem(id(k), " ~= nil then "), stem(id(k), " else ")}) token.push_back(std::move(part));
                }
                const Range at = candidates.operators[coalesces[links[k]].at].token;
                document.rewrites.push_back({at, Rewrite::Replace, at, std::move(token), {}, wrapped || taken ? Rewrite::Types : Rewrite::Both});
            }
            if (taken)
            {
                // `local x = a if x == nil then x = b end`: no function, so Luau still unrolls the
                // loop around it and inlines the function it is in.
                piece.policy = Rewrite::Types;
                const auto held = [&](std::string after) { return taken.held(std::move(after)); };
                opens(taken, candidates.operators[coalesces[links[0]].at].token, untypedGroups[&group - groups.data()]);
                for (size_t k = 0; k < count; ++k)
                {
                    const Range at = candidates.operators[coalesces[links[k]].at].token;
                    document.rewrites.push_back({at, Rewrite::Replace, at,
                        {literal(k ? " end if " : " if "), held(" == nil then "), held(" = ")}, {}, Rewrite::Compile});
                }
                Piece runs{range, id(0), {}, {}, Rewrite::Compile};
                runs.close = {literal(" end")};
                closes(taken, runs.close, range.end);
                pieces.push_back(std::move(runs));
            }
            else if (wrapped)
            {
                // What runs tests one local and assigns it: no move or jump when it is not nil.
                // Types take the if-expression, whose result both solvers know.
                piece.policy = Rewrite::Types;
                Piece runs{range, id(0), {}, {}, Rewrite::Compile};
                runs.open = {literal(variadic ? "(function(...) local " : "(function() local "), stem(id(0), " = ")};
                for (size_t k = 0; k < count; ++k)
                {
                    const Range at = candidates.operators[coalesces[links[k]].at].token;
                    document.rewrites.push_back({at, Rewrite::Replace, at,
                        {literal(k ? " end if " : " if "), stem(id(0), " == nil then "), stem(id(0), " = ")}, {}, Rewrite::Compile});
                }
                runs.close = {literal(" end return "), stem(id(0), variadic ? " end)(...)" : " end)()")};
                pieces.push_back(std::move(runs));
            }
            pieces.push_back(std::move(piece));
        }
        std::stable_sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) {
            return a.range.begin != b.range.begin ? a.range.begin < b.range.begin
                : a.range.end != b.range.end      ? a.range.end > b.range.end
                                                  : a.at < b.at;
        });
        const auto anchor = [&](size_t at) { return Range{at, at + 1}; };
        for (const Piece& piece : pieces)
            document.rewrites.push_back({{piece.range.begin, piece.range.begin}, Rewrite::Open, anchor(piece.at), piece.open, piece.range, piece.policy});
        // The last to open is the first to close.
        for (auto it = pieces.rbegin(); it != pieces.rend(); ++it)
            document.rewrites.push_back({{it->range.end, it->range.end}, Rewrite::Close, anchor(it->at), it->close, it->range, it->policy});
        std::sort(ends.begin(), ends.end(), [](const Rewrite& a, const Rewrite& b) { return a.span.begin > b.span.begin; });
        for (Rewrite& end : ends) document.rewrites.push_back(std::move(end));
        for (const auto& [node, at] : assigns)
            assign(node, candidates.operators[at]);
        std::unordered_map<const Luau::AstExpr*, size_t> accessAt;
        for (const Access& access : accesses) accessAt.emplace(access.node, access.at);
        for (Luau::AstExpr* target : targets)
            for (Luau::AstExpr* base = target; base && !accessAt.empty(); base = baseOf(base))
                if (const auto access = accessAt.find(base); access != accessAt.end())
                    error(candidates.operators[access->second].token, "a safe access is not an assignment target");
    }

    void finish()
    {
        // What a rewrite opens a statement with separates it: a slice or sink there must not.
        std::unordered_set<size_t> opened;
        for (const Rewrite& rewrite : document.rewrites)
            if (rewrite.kind == Rewrite::Open || (rewrite.kind == Rewrite::Split && rewrite.range.empty())) opened.insert(rewrite.range.begin);
        for (Slice& slice : document.slices)
            if (opened.count(slice.range.begin)) slice.statement = false;
        for (Comprehension& sink : document.comprehensions)
            if (sink.sinkStatement && opened.count(sink.sinkPrefix.begin)) sink.sinkStatement = false;
    }

    void unfound()
    {
        if (matched.size() < candidates.matches.size()) // Luau found no such statement there.
            for (size_t k = 0; k < matchFound.size(); ++k)
                if (!matchFound[k]) error(candidates.matches[k].keyword, "'match' is a statement");
        for (size_t k = 0; k < used.size(); ++k)
            if (!used[k])
                error(candidates.operators[k].token, "'" + std::string(spelling(candidates.operators[k].kind)) + "' is an operator of expressions");
        for (size_t k = 0; k < found.size(); ++k)
            if (!found[k])
                error(candidates.elses[k].token, "expected 'else' right after the values of a local declaration");
    }

private:
    const Candidates& candidates;
    std::string_view source;
    const Mapping& map;
    bool clean; // Luau reported no syntax error.
    Rewrite::Policy wanted; // Who reads the lowering: the other's rewrites need not be made.
    Document& document;
    const Fastcalls& fastcalls; // Which calls read their arguments first.
    bool fastcallsEnabled;
    const GlobalWrites& writes;
    std::vector<bool> found;
    bool inTypeFunction = false;


    std::vector<bool> used;
    std::vector<bool> matchFound;
    std::unordered_map<std::string, size_t> layoutAt; // By name.
    std::unordered_map<const Layout*, std::unordered_map<std::string, const LayoutField*>> fieldsOf;
    std::unordered_set<const Luau::AstStat*> coalescing; // The `??=` assignments.
    std::unordered_map<const Luau::AstExpr*, Luau::AstStat*> alone; // The one value of a statement.
    std::unordered_map<const Luau::AstExpr*, std::pair<Luau::AstStat*, Luau::AstExpr*>> within; // And inside its parentheses and casts.
    std::unordered_map<Luau::AstExprFunction*, size_t> holders;     // Such reads that declare locals in a function's scope.
    struct Access
    {
        Luau::AstExpr* node;
        Luau::AstExpr* base;
        size_t at;
        Luau::AstExprFunction* function;
    };
    std::unordered_map<const Luau::AstExpr*, const Access*> safe; // The safe accesses, once all were seen.
    // The statement that only takes a value, when what it names can hold the value while the rest
    // of it is computed: nothing else reads that variable, so no wrapper is needed.
    struct Taker
    {
        Luau::AstLocal* local = nullptr; // Null for a `return`, whose value is held in a local of its own.
        Range keyword{};                 // The `return`.
        size_t id = 0;                   // Names that local.
        bool declares = false;
        // The text before the value, put after it: the statement around reads what is held.
        Range before{};
        size_t end = 0; // Where what is held goes out of scope; 0 to stay in it.
        std::string prefix{};
        bool inner = false; // Another value's, which begins as this one.
        std::vector<std::string_view> builtinGlobals{};
        Range head{}, tail{}; // Parentheses and casts around the value, which its variable does not need.
        std::string type{};   // The last cast's.
        explicit operator bool() const { return local || !keyword.empty() || !before.empty() || inner; }
        Part held(std::string after) const { return local ? literal(local->name.value + after) : stem(id, std::move(after)); }
    };
    struct Chain
    {
        bool wrapped = false; // Its steps do not share what Luau may read as a vector.
        std::vector<const Access*> links;
        Luau::AstExpr* top = nullptr; // Where the chain ends.
        Taker taken;
        bool held = false; // Its base is read once, into a local.
        bool statement = false;
        bool sliced = false;
    };
    struct Coalesced
    {
        Luau::AstExprBinary* node;
        size_t at;
        Luau::AstExprFunction* function;
        bool unrolled; // In a loop that Luau unrolls around an if-expression.
    };
    Luau::AstExprFunction* function = nullptr;
    Shadowed shadowed;
    std::vector<Matched> matched;

    std::unordered_set<const Luau::AstStat*> elseBranches;
    std::unordered_set<const Luau::AstStat*> handled; // Declarations with a block right after them.
    std::unordered_set<const Luau::AstLocal*> opaque; // What Luau cannot know the value of.
    std::unordered_set<const Luau::AstLocal*> parameters;
    std::unordered_set<const Luau::AstLocal*> begun; // Declared with a value that is no constant.
    // Read once, a local of another function is cheaper; one that Luau knows costs nothing to read.
    bool heldCheaper(const Luau::AstExprLocal* node) const
    {
        return node && node->upvalue && (opaque.count(node->local) || everAssigned.count(node->local));
    }
    std::unordered_set<Luau::AstLocal*> captured;   // By a function inside the one that declares it.
    std::unordered_set<Luau::AstLocal*> reassigned; // By a function inside the one that declares it.
    std::unordered_set<Luau::AstLocal*> counters;   // Variables of numeric `for` loops.
    std::unordered_set<Luau::AstLocal*> everAssigned;

    // Whether code that runs in between may assign what `node` reads: another function that has
    // it, or, while this one yields, the function it belongs to.
    bool changes(const Luau::AstExprLocal* node) const
    {
        return reassigned.count(node->local) || (node->upvalue && everAssigned.count(node->local));
    }

    // Whether an expression reads a variable of this name, at any depth.
    static bool names(Luau::AstExpr* expression, const Luau::AstName& name)
    {
        struct Finder final : Luau::AstVisitor
        {
            const Luau::AstName& name;
            bool found = false;
            explicit Finder(const Luau::AstName& name) : name(name) {}
            bool visit(Luau::AstExprLocal* node) override { return !(found = found || node->local->name == name); }
            bool visit(Luau::AstExprGlobal* node) override { return !(found = found || node->name == name); }
            bool visit(Luau::AstNode*) override { return !found; }
        } finder(name);
        expression->visit(&finder);
        return finder.found;
    }

    void aloneIn(Luau::AstExpr* value, Luau::AstStat* statement)
    {
        alone.emplace(value, statement);
        Luau::AstExpr* inner = value;
        for (;;)
            if (auto* group = inner->as<Luau::AstExprGroup>()) inner = group->expr;
            else if (auto* cast = inner->as<Luau::AstExprTypeAssertion>()) inner = cast->expr;
            else break;
        if (inner != value) within.emplace(inner, std::make_pair(statement, value));
    }

    // Whether Luau cannot know that type: a field of a parameter that has no type.
    bool startsUnknown(const Luau::AstExpr* node) const
    {
        if (!node->is<Luau::AstExprIndexName>()) return false;
        while (auto* index = node->as<Luau::AstExprIndexName>()) node = index->expr;
        auto* local = node->as<Luau::AstExprLocal>();
        return local && parameters.count(local->local) && !startsTyped(local);
    }

    // Whether Luau may know the type of what a chain begins with, which its result need not have.
    bool startsTyped(const Luau::AstExpr* node) const
    {
        while (auto* group = node->as<Luau::AstExprGroup>()) node = group->expr;
        if (auto* index = node->as<Luau::AstExprIndexExpr>()) node = index->expr;
        auto* local = node->as<Luau::AstExprLocal>();
        if (!local || !local->local->annotation) return false;
        const Range at = map.range(local->local->annotation->location);
        const std::string_view type = at.end <= source.size() ? source.substr(at.begin, at.end - at.begin) : std::string_view();
        return type != "any" && type != "unknown";
    }

    // Native code that takes a variable for a vector gives up where it holds the table that a
    // chain goes through.
    bool mayBeVector(const Taker& taken) const
    {
        if (!taken.local) return false;
        std::string_view type = taken.type;
        if (taken.local->annotation)
        {
            const Range at = map.range(taken.local->annotation->location);
            type = at.end <= source.size() ? source.substr(at.begin, at.end - at.begin) : std::string_view("?");
        }
        else if (!taken.declares) type = {};
        if (!type.empty() && type.back() == '?') type.remove_suffix(1);
        for (const char* plain : {"number", "string", "boolean", "buffer"})
            if (type == plain) return false;
        if (!type.empty() && type != "any" && type != "unknown") return true;
        return !taken.declares && begun.count(taken.local);
    }

    // Whether what is around the value is only parentheses and casts to named types, on one line.
    bool strips(Taker& taken, const Luau::AstExpr* outer, const Luau::AstExpr* value) const
    {
        if (!map.verbatim(outer->location.begin, value->location.begin) || !map.verbatim(value->location.end, outer->location.end)) return false;
        taken.head = {map.begin(outer->location.begin), map.begin(value->location.begin)};
        taken.tail = {map.end(value->location.end), map.end(outer->location.end)};
        if (taken.head.end > taken.tail.begin || taken.tail.end > source.size()) return false;
        const auto text = [&](Range at) { return source.substr(at.begin, at.end - at.begin); };
        if (text(taken.head).find_first_not_of("( ") != std::string_view::npos) return false;
        for (const char c : text(taken.tail))
            if (!std::isalnum(static_cast<unsigned char>(c)) && std::string_view("_.?:) ").find(c) == std::string_view::npos) return false;
        for (const Luau::AstExpr* node = outer; node != value;)
        {
            auto* cast = node->as<Luau::AstExprTypeAssertion>();
            if (cast && !map.verbatim(cast->annotation->location.begin, cast->annotation->location.end)) return false;
            if (cast && taken.type.empty()) taken.type = std::string(text(map.range(cast->annotation->location)));
            node = cast ? cast->expr : node->as<Luau::AstExprGroup>()->expr;
        }
        return true;
    }

    // `rest` is what is evaluated once the variable is written.
    Taker taker(Luau::AstExpr* value, size_t id, Luau::AstExprFunction* owner, const std::vector<Luau::AstExpr*>& rest) const
    {
        // What follows the statement must not become one of its own where Luau reads an error.
        const auto it = clean ? alone.find(value) : alone.end();
        const auto deep = clean && it == alone.end() ? within.find(value) : within.end();
        if (it == alone.end() && deep == within.end()) return {};
        const Luau::AstStat* statement = it != alone.end() ? it->second : deep->second.first;
        Luau::AstLocal* local = nullptr;
        bool declares = false;
        if (const auto* declaration = statement->as<Luau::AstStatLocal>())
        {
            // A pattern, or a name that is not assigned: what is written is not a plain local.
            const Range range = map.range(declaration->vars.data[0]->location);
            local = declaration->vars.data[0];
            declares = true;
            if (declaration->isConst || declaration->isExported || source.substr(range.begin, range.end - range.begin) != local->name.value) return {};
        }
        else if (const auto* assignment = statement->as<Luau::AstStatAssign>())
        {
            const auto* target = assignment->vars.data[0]->as<Luau::AstExprLocal>();
            if (!target || target->upvalue || target->local->isExported || coalescing.count(statement)) return {};
            local = target->local;
        }
        else if (statement->is<Luau::AstStatReturn>())
        {
            const size_t at = map.begin(statement->location.begin);
            // The local is one more of the 200 that a function has.
            const auto declarations = declarationsIn.find(owner);
            if (source.substr(at, 6) != "return" || (declarations != declarationsIn.end() && declarations->second > 100)) return {};
            return {nullptr, {at, at + 6}, id};
        }
        if (!local || captured.count(local)) return {};
        for (Luau::AstExpr* expression : rest)
            if (names(expression, local->name)) return {};
        Taker taken{local, {}, id, declares};
        if (deep != within.end() && !strips(taken, deep->second.second, value)) return {};
        return taken;
    }
    // Whether it helps that Luau may inline the function once nothing in it is a function: a short
    // one, with more than one operator or more than a few statements.
    bool inlined(const Leading& first) const
    {
        if (!first.function || first.function->body->body.size > 16) return false;
        const auto& body = first.function->body->body;
        if (std::find(body.begin(), body.end(), first.statement) == body.end()) return false;
        if (body.size >= 8) return true;
        const size_t begin = map.begin(first.function->body->location.begin), end = map.end(first.function->body->location.end);
        const auto one = std::lower_bound(candidates.operators.begin(), candidates.operators.end(), begin,
            [](const NilOperator& op, size_t at) { return op.token.begin < at; });
        return candidates.operators.end() - one > 1 && one[1].token.begin < end;
    }
    // What a statement evaluates first, held before it.
    Taker hoisted(const Leading& first, Luau::AstExpr* value, size_t id)
    {
        Luau::AstStat* statement = first.statement;
        if (coalescing.count(statement)) return {};
        // Where the wrapper's result is already in its register, a held value would be moved there.
        const Luau::AstExpr* outer = nullptr;
        for (const Luau::AstExpr* node : first.path)
        {
            if (node == value) break;
            if (!node->is<Luau::AstExprGroup>() && !node->is<Luau::AstExprTypeAssertion>()) outer = node;
            // Nor beside a call that may take every register.
            if (auto* call = node->as<Luau::AstExprCall>(); call && call->args.size > 64) return {};
        }
        if (first.depth > 50) return {};
        if (auto* joined = outer ? outer->as<Luau::AstExprBinary>() : nullptr; joined && joined->op == Luau::AstExprBinary::Concat) return {};
        // That is cheaper than a loop which a wrapper keeps from being unrolled, as a call does, or
        // than a value that the wrapper reads from another function.
        auto* coalesced = value->as<Luau::AstExprBinary>();
        const Luau::AstExpr* read = coalesced ? coalesced->left : nullptr;
        bool plain = true; // A field by its name, or an item by a plain value.
        if (auto* name = read ? read->as<Luau::AstExprIndexName>() : nullptr) read = name->expr;
        else if (auto* index = read ? read->as<Luau::AstExprIndexExpr>() : nullptr)
        {
            plain = inert(index->index);
            read = index->expr;
        }
        else if (read && !read->is<Luau::AstExprGlobal>()) read = nullptr; // A bare local is tested as it is.
        auto* base = read ? read->as<Luau::AstExprLocal>() : nullptr;
        const bool field = base || (read && read->is<Luau::AstExprGlobal>() && (read == coalesced->left || first.straight));
        const bool unrolled = first.unrolled && field && plain && (inert(coalesced->right) || coalesced->right->is<Luau::AstExprLocal>());
        const bool tight = first.tight && field;
        const bool inlines = base && base->upvalue && !everAssigned.count(base->local) && inlined(first);
        if (auto* call = outer ? outer->as<Luau::AstExprCall>() : nullptr; call && !(unrolled && builtin(call)))
        {
            const auto is = [&](const Luau::AstExpr* node) {
                for (;;)
                    if (auto* group = node->as<Luau::AstExprGroup>()) node = group->expr;
                    else if (auto* cast = node->as<Luau::AstExprTypeAssertion>()) node = cast->expr;
                    else return node == value;
            };
            if (is(call->func) || std::any_of(call->args.begin(), call->args.end(), is)) return {};
        }
        if (!outer && (statement->is<Luau::AstStatReturn>() || statement->is<Luau::AstStatFor>() || statement->is<Luau::AstStatForIn>())) return {};
        if (auto* declaration = !outer ? statement->as<Luau::AstStatLocal>() : nullptr)
            for (size_t k = 0; k < declaration->values.size; ++k)
                if (((!first.straight || !field) && !inlines) || captured.count(declaration->vars.data[0]) || (k > 0 && !inert(declaration->values.data[k]))) return {};
        if (auto* assignment = !outer && !tight && !inlines && first.path.front() != value ? statement->as<Luau::AstStatAssign>() : nullptr)
            if (assignment->vars.data[0]->is<Luau::AstExprLocal>()) return {};
        const Luau::Location location = statement->location;
        if (value->location.begin <= location.begin || !map.verbatim(location.begin, value->location.begin)) return {};
        const Range before{map.begin(location.begin), map.begin(value->location.begin)};
        const size_t after = map.end(value->location.end);
        if (before.empty() || after > source.size() || source.substr(before.begin, after - before.begin).find('\n') != std::string_view::npos) return {};
        const std::string prefix(source.substr(before.begin, before.end - before.begin));
        for (const char* word : {"--", "typeof", "{", "@", "?"})
            if (prefix.find(word) != std::string::npos) return {};
        if (!candidates.layouts.empty() && prefix.find("size") != std::string::npos) return {};
        size_t at = before.begin;
        while (at > 0 && std::isspace(static_cast<unsigned char>(source[at - 1]))) --at;
        if (at >= 6 && source.substr(at - 6, 6) == "export") return {};
        // A function has 200 locals at most.
        const auto declarations = declarationsIn.find(first.function);
        if (declarations != declarationsIn.end() && declarations->second > 100) return {};
        Taker taken;
        taken.id = id;
        taken.before = before;
        taken.prefix = prefix;
        for (const Luau::AstExpr* node : first.path)
        {
            if (node == value) break;
            if (const auto* call = node->as<Luau::AstExprCall>(); call && builtin(call))
                taken.builtinGlobals.push_back(globalCallee(call)->name.value);
        }
        const auto starts = [&](const char* word) { return prefix.rfind(word, 0) == 0; };
        if (auto* local = statement->as<Luau::AstStatLocal>())
        {
            if (!starts("local") || local->isExported || handled.count(statement) || ++holders[first.function] > 16) return {};
            return taken;
        }
        if (auto* returned = statement->as<Luau::AstStatReturn>())
        {
            if (!starts("return")) return {};
            taken.end = map.end(returned->list.data[returned->list.size - 1]->location.end);
        }
        else if (statement->is<Luau::AstStatIf>() || statement->is<Luau::AstStatFor>() || statement->is<Luau::AstStatForIn>())
        {
            if (!starts(statement->is<Luau::AstStatIf>() ? "if" : "for") || !map.endsWritten(location.end)) return {};
            taken.end = map.end(location.end);
        }
        else
        {
            Luau::AstExpr* target = nullptr;
            Luau::AstExpr* last = nullptr;
            if (auto* called = statement->as<Luau::AstStatExpr>()) target = last = called->expr;
            else if (auto* assignment = statement->as<Luau::AstStatAssign>())
            {
                target = assignment->vars.data[0];
                last = assignment->values.data[0];
                auto* name = target->as<Luau::AstExprIndexName>();
                auto* index = target->as<Luau::AstExprIndexExpr>();
                // The wrapper is read before an upvalue is, and natively costs less.
                auto* base = name ? name->expr->as<Luau::AstExprLocal>() : index ? index->expr->as<Luau::AstExprLocal>() : nullptr;
                if (base && base->upvalue && !first.unrolled) return {};
                if ((name && !name->expr->is<Luau::AstExprLocal>()) || (name && !inert(name->expr))) return {};
                if (index && (!index->expr->is<Luau::AstExprLocal>() || !inert(index->expr) || !inert(index->index) || laid.count(index))) return {};
            }
            else if (auto* compound = statement->as<Luau::AstStatCompoundAssign>())
            {
                // `..=` reads its target first; what is held may assign that.
                if (compound->op == Luau::AstExprBinary::Concat && (!outer || changes(compound->var->as<Luau::AstExprLocal>()))) return {};
                target = compound->var;
                last = compound->value;
            }
            if (!target) return {};
            Luau::AstExpr* root = target;
            while (Luau::AstExpr* base = baseOf(root)) root = base;
            const char* spelled = root->is<Luau::AstExprLocal>() ? root->as<Luau::AstExprLocal>()->local->name.value
                : root->is<Luau::AstExprGlobal>()                ? root->as<Luau::AstExprGlobal>()->name.value
                                                                 : nullptr;
            if (!spelled || !starts(spelled)) return {};
            taken.end = map.end(last->location.end);
        }
        return taken.end >= after && taken.end <= source.size() ? taken : Taker{};
    }

    // Everything but its first operand that a coalescing is taken with.
    struct Group
    {
        std::vector<size_t> links;
        Luau::AstExpr* first;
        Taker taken;
        bool wrapped;
        bool holds = false; // It is cheaper held.
        bool kept = false;  // In its wrapper, whose steps the variable must not hold.
    };
    // A wrapper that Luau inlines still captures what it names, and a captured local that is
    // assigned costs more than the wrapper did. So nothing a wrapper names takes a value.
    void withholdCaptured(std::vector<Group>& groups, std::vector<Chain*>& chained)
    {
        struct Unit
        {
            Luau::AstExpr* expression;
            Taker* taken;
            bool wrapped;
        };
        std::vector<Unit> units;
        std::unordered_map<const Luau::AstLocal*, std::vector<size_t>> takes;
        std::vector<size_t> queue;
        const auto add = [&](Luau::AstExpr* expression, Taker* taken, bool wrapped) {
            if (*taken && taken->local) takes[taken->local].push_back(units.size());
            if (!*taken && wrapped) queue.push_back(units.size());
            units.push_back({expression, taken, wrapped});
        };
        for (Group& group : groups) add(coalesces[group.links.back()].node, &group.taken, group.wrapped);
        for (Chain* whole : chained)
            if (whole->top) add(whole->top, &whole->taken, true);
        std::vector<Luau::AstLocal*> named;
        struct Names final : Luau::AstVisitor
        {
            std::vector<Luau::AstLocal*>& named;
            explicit Names(std::vector<Luau::AstLocal*>& named) : named(named) {}
            bool visit(Luau::AstExprLocal* node) override
            {
                named.push_back(node->local);
                return true;
            }
        } names(named);
        const auto capture = [&] {
            for (Luau::AstLocal* local : named)
                if (captured.insert(local).second)
                    if (const auto found = takes.find(local); found != takes.end())
                        for (const size_t unit : found->second)
                            if (*units[unit].taken)
                            {
                                *units[unit].taken = {};
                                if (units[unit].wrapped) queue.push_back(unit);
                            }
            named.clear();
        };
        for (Luau::AstExprIndexExpr* node : laidOrder) node->visit(&names);
        capture();
        while (!queue.empty())
        {
            const size_t unit = queue.back();
            queue.pop_back();
            units[unit].expression->visit(&names);
            capture();
        }
    }

    std::unordered_map<Luau::AstExprFunction*, size_t> declarationsIn; // Locals declared in a function's scope.
    size_t depth = 0;
    std::unordered_map<Luau::AstExprIndexExpr*, size_t> laid; // Layout accesses.
    std::vector<Luau::AstExprIndexExpr*> laidOrder;
    std::unordered_set<Luau::AstExprIndexExpr*> done;
    std::unordered_map<size_t, size_t> patternAt; // Destructuring locals by their pattern's begin.
    std::unordered_map<size_t, size_t> statementEnds; // Calls that are statements, by their begin.
    std::unordered_map<Luau::AstExprIndexExpr*, Luau::AstExprFunction*> owners;
    bool bufferShadowed = false; // The source has its own `buffer`, or `vector`.
    bool vectorShadowed = false;
    std::vector<Luau::AstStatLocal*> locals;
    std::vector<Luau::AstStatAssign*> assignments;
    std::vector<Luau::AstStatCompoundAssign*> compounds;


    std::vector<std::pair<size_t, Luau::AstExprFunction*>> varargs;
    std::unordered_map<Luau::AstExpr*, Luau::AstExpr*> chain; // A postfix expression's base to it.
    std::map<std::pair<size_t, size_t>, Luau::AstExpr*> bases; // The same, by the base's range.
    std::unordered_set<Luau::AstExpr*> statements;
    std::vector<Access> accesses;
    std::vector<Coalesced> coalesces;
    std::vector<std::pair<Luau::AstStatAssign*, size_t>> assigns;
    std::vector<Luau::AstExpr*> targets;

    static const char* spelling(NilOperator::Kind kind)
    {
        switch (kind)
        {
        case NilOperator::Name: return "?.";
        case NilOperator::Index: return "?[";
        case NilOperator::Method: return "?:";
        case NilOperator::Coalesce: return "??";
        case NilOperator::Assign: return "\?\?=";
        }
        return "?";
    }

    size_t operatorBetween(size_t begin, size_t end, NilOperator::Kind first, NilOperator::Kind last) const
    {
        auto it = std::lower_bound(candidates.operators.begin(), candidates.operators.end(), begin,
            [](const NilOperator& op, size_t at) { return op.token.begin < at; });
        return it != candidates.operators.end() && it->token.end <= end && it->kind >= first && it->kind <= last
            ? size_t(it - candidates.operators.begin())
            : SIZE_MAX;
    }

    void link(Luau::AstExpr* base, Luau::AstExpr* node)
    {
        chain[base] = node;
        if (!document.slices.empty()) bases[{map.begin(base->location.begin), map.end(base->location.end)}] = node;
    }

    void access(Luau::AstExpr* node, Luau::AstExpr* base, size_t member)
    {
        const size_t at = operatorBetween(map.end(base->location.end), member, NilOperator::Name, NilOperator::Method);
        if (at == SIZE_MAX || used[at]) return;
        used[at] = true;
        accesses.push_back({node, base, at, function});
    }

    bool usesVarargs(Range range, Luau::AstExprFunction* owner) const
    {
        for (auto use = std::lower_bound(varargs.begin(), varargs.end(), range.begin, [](const auto& v, size_t at) { return v.first < at; });
             use != varargs.end() && use->first < range.end; ++use)
            if (use->second == owner) return true;
        return false;
    }

    // `text`, apart from a word right after it: `t?.f()print()` needs no space.
    std::string apart(std::string text, size_t at) const
    {
        if (at < source.size() && (std::isalnum(static_cast<unsigned char>(source[at])) || source[at] == '_')) text += ' ';
        return text;
    }

    static Luau::AstExpr* baseOf(Luau::AstExpr* target)
    {
        if (auto* name = target->as<Luau::AstExprIndexName>()) return name->expr;
        if (auto* index = target->as<Luau::AstExprIndexExpr>()) return index->expr;
        if (auto* called = target->as<Luau::AstExprCall>()) return called->func;
        if (auto* typed = target->as<Luau::AstExprInstantiate>()) return typed->expr;
        return nullptr;
    }

    void insert(size_t at, Range anchor, std::vector<Part> parts, Range span)
    {
        document.rewrites.push_back({{at, at}, Rewrite::Open, anchor, std::move(parts), span});
    }

    // `x ??= v`: the target's table and key are evaluated once.
    void assign(Luau::AstStatAssign* node, const NilOperator& op)
    {
        Luau::AstExpr* target = node->vars.data[0];
        const size_t id = op.token.begin, begin = map.begin(target->location.begin), end = map.end(node->values.data[0]->location.end);
        const Range span{begin, end};
        std::string close = " end";
        auto* name = target->as<Luau::AstExprIndexName>();
        auto* index = target->as<Luau::AstExprIndexExpr>();
        Luau::AstExpr* base = name ? name->expr : index ? index->expr : nullptr;
        const auto* local = base ? base->as<Luau::AstExprLocal>() : nullptr;
        // Reading the field, or the value, may run code: the table is the one read first.
        if (name && local && !changes(local))
            insert(begin, op.token, {literal("if " + std::string(local->local->name.value) + "." + name->index.value + " == nil then ")}, span);
        else if (name)
        {
            insert(begin, op.token, {literal("do local "), stem(id, " = ")}, span);
            document.rewrites.push_back({{map.end(base->location.end), map.end(base->location.end)}, Rewrite::Split, op.token,
                {literal(" if "), stem(id, "." + std::string(name->index.value) + " == nil then "), stem(id, "")}, span});
            close = " end end";
        }
        else if (index)
        {
            const size_t after = map.end(base->location.end);
            const auto bracket = std::lower_bound(candidates.brackets.begin(), candidates.brackets.end(), after);
            const size_t last = map.end(index->location.end);
            if (bracket == candidates.brackets.end() || last <= *bracket) return;
            insert(begin, op.token, {literal("do local "), stem(id, " = ")}, span);
            document.rewrites.push_back({{*bracket, *bracket + 1}, Rewrite::Replace, op.token, {literal(" local "), stem(id, "_key = ")}});
            document.rewrites.push_back({{last - 1, last}, Rewrite::Replace, op.token,
                {literal(" if "), stem(id, "["), stem(id, "_key] == nil then "), stem(id, "["), stem(id, "_key]")}});
            close = " end end";
        }
        else if (auto* variable = target->as<Luau::AstExprLocal>())
            insert(begin, op.token, {literal("if " + std::string(variable->local->name.value) + " == nil then ")}, span);
        else if (auto* global = target->as<Luau::AstExprGlobal>())
            insert(begin, op.token, {literal("if " + std::string(global->name.value) + " == nil then ")}, span);
        else
            return; // Luau rejects the target.
        document.rewrites.push_back({op.token, Rewrite::Replace, op.token, {literal("=")}});
        document.rewrites.push_back({{end, end}, Rewrite::Close, op.token, {literal(apart(close, end))}, span});
    }

    void error(Range range, std::string message) { document.errors.push_back({range, std::move(message)}); }

    void localElse(Luau::AstStat* statement, Luau::AstStatBlock* handler)
    {
        auto* local = statement->as<Luau::AstStatLocal>();
        if (!local || local->vars.size == 0) return;
        const size_t at = map.begin(handler->location.begin);
        if (at == SIZE_MAX) return;
        const auto it = std::lower_bound(candidates.elses.begin(), candidates.elses.end(), at,
            [](const ElseCandidate& candidate, size_t value) { return candidate.token.begin + 2 < value; });
        if (it == candidates.elses.end() || it->token.begin + 2 != at) return;
        const size_t index = size_t(it - candidates.elses.begin());
        if (found[index]) return;
        found[index] = true;
        const Luau::AstLocal* first = local->vars.data[0];
        const Range name = map.range(first->location);
        if (it->pattern) error(it->token, "a record pattern declaration cannot have an 'else'");
        else if (local->isExported || local->isConst)
            error(it->token, std::string("'") + (local->isExported ? "export local" : "const") + "' declarations cannot have an 'else'");
        else if (local->values.size == 0) error(it->token, "a local declaration with an 'else' needs a value");
        else if (local->hasSemicolon) error(it->token, "expected 'else' right after the values of a local declaration");
        else if (it->end.empty()) error(it->token, "expected 'end' to close the local declaration's 'else'");
        for (size_t i = 1; i < local->vars.size; ++i)
            if (local->vars.data[i]->name == first->name)
            {
                error(it->token, "a local declaration with an 'else' cannot repeat its first name");
                break;
            }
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
        {
            // No call is known not to return, not even of the global `error`: the host may bind
            // one that returns, before or after the seal. So the handler ends in a raise that needs
            // no global: indexing nil names the key in its message. Luau runs it only when the
            // handler falls through, and it is short enough that a function holding it inlines
            // as one with the plain `if` does.
            document.rewrites.push_back({{it->end.begin, it->end.begin}, Rewrite::Split, it->end,
                {literal("local _ = (nil :: any)[\"JSL local-else handler must leave the scope\"] ")}, {},
                Rewrite::Compile});
        }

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

// Whether a '?' is followed by one of `after`.
bool questioned(std::string_view source, std::string_view after)
{
    for (size_t at = source.find('?'); at != std::string_view::npos; at = source.find('?', at + 1))
        if (at + 1 < source.size() && after.find(source[at + 1]) != std::string_view::npos) return true;
    return false;
}

// `layout Name = {`, or a comment somewhere in it. It may be inside a comment or a string.
static bool layoutDeclared(std::string_view source)
{
    const auto wordByte = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    for (size_t at = source.find("layout"); at != std::string_view::npos; at = source.find("layout", at + 1))
    {
        size_t i = at + 6;
        const auto space = [&] {
            while (i < source.size() && std::isspace(static_cast<unsigned char>(source[i]))) ++i;
            return i + 1 < source.size() && source[i] == '-' && source[i + 1] == '-';
        };
        if ((at != 0 && wordByte(source[at - 1])) || i >= source.size() || wordByte(source[i])) continue;
        if (space()) return true;
        const size_t name = i;
        while (i < source.size() && wordByte(source[i])) ++i;
        if (i == name) continue;
        if (space()) return true;
        if (i >= source.size() || source[i] != '=') continue;
        ++i;
        if (space() || (i < source.size() && source[i] == '{')) return true;
    }
    return false;
}

bool mayHaveConstructs(std::string_view source)
{
    return (source.find("else") != std::string_view::npos && source.find("local") != std::string_view::npos) || questioned(source, ".[:?") ||
        layoutDeclared(source) ||
        (source.find("match") != std::string_view::npos && source.find("when") != std::string_view::npos);
}

// Whether one is outside every comment and quote that its own line shows. A guess: it decides
// only whether a stock parse is worth trying first.
bool questionedInCode(std::string_view source, std::string_view after)
{
    // The line's state at `i`, kept from one to the next: a long line is read once.
    size_t i = 0;
    char quote = 0;
    bool comment = false;
    for (size_t at = source.find('?'); at != std::string_view::npos; at = source.find('?', at + 1))
    {
        if (at + 1 >= source.size() || after.find(source[at + 1]) == std::string_view::npos) continue;
        const size_t newline = source.substr(i, at - std::min(i, at)).rfind('\n');
        if (newline != std::string_view::npos)
        {
            i += newline + 1;
            quote = 0;
            comment = false;
        }
        for (; i < at; ++i)
        {
            const char c = source[i];
            if (comment) continue;
            if (quote)
            {
                if (c == '\\') ++i;
                else if (c == quote) quote = 0;
            }
            else if (c == '"' || c == '\'') quote = c;
            else if (c == '-' && source[i + 1] == '-') comment = true;
        }
        if (!quote && !comment) return true;
    }
    return false;
}

bool surelyConstructs(std::string_view source)
{
    if (!questionedInCode(source, ".[:")) return false;
    const Candidates candidates = Scanner(source).run();
    return std::any_of(candidates.operators.begin(), candidates.operators.end(), [](const NilOperator& op) { return op.kind <= NilOperator::Method; });
}

Candidates scanConstructs(std::string_view source)
{
    if (mayHaveConstructs(source)) return Scanner(source).run();
    Candidates none;
    none.masked = std::string(source);
    return none;
}

void locateConstructs(const Candidates& candidates, std::string_view source, const std::string& text, const std::vector<Segment>& segments,
    const std::vector<std::pair<Range, Range>>& calls, Rewrite::Policy policy, Document& document, const Fastcalls& fastcalls)
{
    Luau::Allocator allocator;
    Luau::AstNameTable names(allocator);
    const Luau::ParseResult parsed = Luau::Parser::parse(text.data(), text.size(), names, allocator);
    if (!parsed.root) return;
    const Mapping map(text, segments, calls);
    const bool fastcallsEnabled = parsed.errors.empty() && fastcalls.allowHoisting && !candidates.operators.empty() &&
        fastcallOptimizationEnabled(parsed, fastcalls.optimizationLevel);
    GlobalWrites writes;
    if (fastcallsEnabled) parsed.root->visit(&writes);
    Locator locator(candidates, source, map, parsed.errors.empty(), policy, document, fastcalls, fastcallsEnabled, writes);
    document.nilOperators = candidates.operators;
    document.matches = candidates.matches;
    // Lowered, such a statement could become a call: `g(1) x?.y` would call what `g(1)` returns.
    for (const auto& problem : parsed.errors)
        if (candidates.errors.empty() && problem.getMessage().compare(0, 20, "Incomplete statement") == 0)
        {
            const Range at = map.range(problem.getLocation());
            if (at.begin != SIZE_MAX && at.end != SIZE_MAX && at.begin <= at.end) document.errors.push_back({at, problem.getMessage()});
        }

    parsed.root->visit(&locator);
    locator.operators();
    locator.layouts();
    locator.finish();
    if (parsed.errors.empty()) locator.unfound();
    std::stable_sort(document.rewrites.begin(), document.rewrites.end(), [](const Rewrite& a, const Rewrite& b) {
        return a.range.begin != b.range.begin ? a.range.begin < b.range.begin : a.kind < b.kind;
    });
}

bool fastcallHoistsHold(const Document& document, const Luau::ParseResult& parsed, int optimizationLevel)
{
    if (document.hoistedBuiltinGlobals.empty()) return true;
    if (!fastcallOptimizationEnabled(parsed, optimizationLevel)) return false;

    // The preliminary lowering emits representative bodies and temporary assignments.
    // Check the final tree because rewritten scopes and generated statements can differ.
    GlobalWrites writes;
    parsed.root->visit(&writes);
    return std::none_of(document.hoistedBuiltinGlobals.begin(), document.hoistedBuiltinGlobals.end(),
        [&](const std::string& name) { return writes.names.count(name) != 0; });
}
}
