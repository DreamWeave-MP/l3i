#include "surface_frontend.h"
#include "Luau/Allocator.h"
#include "Luau/Lexer.h"
#include "Luau/Parser.h"
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace L3i::Surface
{
namespace
{
using T = Luau::Lexeme;
constexpr size_t maxDepth = 128;
// How far back from `[for` an `into(...)` destination may reach, in tokens: hostile input with
// unmatched parentheses before many openers must not make every opener rescan the file.
constexpr size_t maxSinkTokens = 4096;
struct Token { T::Type type; Range range; };
class Frontend
{
public:
    // Prefix validation parses candidate text. Candidates that do not nest cost no more than
    // the source between them, so the byte budget is a fixed amount plus a multiple of the
    // source: it stops only nested candidates that parse the same text over and over, never a
    // large module. Every candidate is a distinct bracket or clause, so the call budget the
    // size of the source does not bind on such a module either.
    Frontend(std::string_view source, const std::vector<Rewrite>* given)
        : source(source)
        , given(given)
        , names(namesAllocator)
        , maxPrefixBytes(8388608 + 8 * source.size())
        , maxPrefixCalls(4096 + source.size())
    {
    }
    Document run()
    {
        // Record patterns first: prefix validation of comprehension clauses masks them. A source
        // that cannot hold a pattern is not scanned for them, and without a bracket not lexed.
        if (mayHavePatterns(source))
            scanPatterns();
        scan();
        limitNesting();
        // A `for {` that no comprehension claimed as a clause is a statement loop. The patterns
        // were recorded in source order, so each clause finds its own by binary search and marks
        // it claimed by emptying its range in place: no set is built, and a source without
        // patterns walks no clause.
        if (!loopPatterns.empty())
        {
            for (const Comprehension& c : document.comprehensions)
                for (const Clause& k : c.clauses)
                {
                    const auto at = std::lower_bound(loopPatterns.begin(), loopPatterns.end(), k.keyword.begin,
                        [](const Range& loop, size_t begin) { return loop.begin < begin; });
                    if (at != loopPatterns.end() && at->begin == k.keyword.begin) at->end = at->begin;
                }
            for (const Range loop : loopPatterns)
                if (!loop.empty())
                    error(loop, "record patterns are not supported in generic for loops; destructure the loop variable in the body");
        }
        // Each lowers to a function call, which must forward the varargs it uses.
        if (source.find("...") != std::string_view::npos)
        {
            for (Comprehension& c : document.comprehensions)
            {
                size_t begin = c.range.begin;
                for (const Range prefix : {c.lengthPrefix, c.reducerPrefix, c.sinkPrefix})
                    if (!prefix.empty()) begin = std::min(begin, prefix.begin);
                c.varargs = usesVarargs({begin, c.range.end});
            }
            for (Slice& s : document.slices)
                s.varargs = usesVarargs(s.range);
        }
        return std::move(document);
    }
private:
    // The lowering lowers each comprehension or slice inside another inside its own, so it goes
    // as deep as they nest by range. Brackets limit how deeply they nest inside one another's
    // brackets, but not a chain: in `t[1:2][3:4]` the second slice's source holds the first,
    // and a chain is as deep as it is long. What is nested deeper than the limit is reported
    // once and taken out, so that a recovering lowering does not go that deep either.
    void limitNesting()
    {
        struct Span
        {
            Range range;
            bool slice;
            size_t index;
        };
        std::vector<Span> spans;
        spans.reserve(document.comprehensions.size() + document.slices.size());
        for (size_t k = 0; k < document.comprehensions.size(); ++k)
        {
            const Comprehension& c = document.comprehensions[k];
            size_t begin = c.range.begin;
            for (const Range prefix : {c.lengthPrefix, c.reducerPrefix, c.sinkPrefix})
                if (!prefix.empty()) begin = std::min(begin, prefix.begin);
            spans.push_back({{begin, c.range.end}, false, k});
        }
        for (size_t k = 0; k < document.slices.size(); ++k) spans.push_back({document.slices[k].range, true, k});
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return a.range.begin != b.range.begin ? a.range.begin < b.range.begin : a.range.end > b.range.end;
        });
        std::vector<size_t> open; // Ends of the spans around the current one.
        std::vector<bool> deepComprehensions(document.comprehensions.size()), deepSlices(document.slices.size());
        bool deep = false;
        for (const Span& span : spans)
        {
            while (!open.empty() && open.back() <= span.range.begin) open.pop_back();
            if (open.size() >= maxDepth)
            {
                if (!deep) error({span.range.begin, span.range.begin}, "surface nesting limit exceeded (128)");
                deep = stopped = true;
                (span.slice ? deepSlices : deepComprehensions)[span.index] = true;
            }
            open.push_back(span.range.end);
        }
        if (!deep) return;
        const auto keep = [](auto& items, const std::vector<bool>& drop) {
            size_t kept = 0;
            for (size_t k = 0; k < items.size(); ++k)
                if (!drop[k])
                {
                    // Not onto itself: a vector moved onto itself is left empty.
                    if (kept != k) items[kept] = std::move(items[k]);
                    ++kept;
                }
            items.erase(items.begin() + kept, items.end());
        };
        keep(document.comprehensions, deepComprehensions);
        keep(document.slices, deepSlices);
    }

    // Negative-only shortcut, like the substring checks before lexing: false only when no
    // record pattern can begin anywhere in the text, read conservatively as plain characters.
    // A pattern needs `local {`, `for {`, or a function parameter list holding a '{' that
    // starts a parameter; any comment, string or long bracket where one could hide counts as
    // "maybe". It never decides syntax: "maybe" means the source is lexed as usual.
    static bool mayHavePatterns(std::string_view s)
    {
        const auto space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; };
        const auto opaque = [&](size_t at) {
            const char c = s[at];
            return c == '"' || c == '\'' || c == '`' || (c == '-' && at + 1 < s.size() && s[at + 1] == '-') ||
                (c == '[' && at + 1 < s.size() && (s[at + 1] == '[' || s[at + 1] == '='));
        };
        const auto nameChar = [](char c) { return c == '_' || std::isalnum(static_cast<unsigned char>(c)); };
        // `local [`, for its diagnostic, needs a bracket.
        if (s.find('[') != std::string_view::npos)
            for (size_t at = s.find("local"); at != std::string_view::npos; at = s.find("local", at + 1))
            {
                size_t next = at + 5;
                while (next < s.size() && space(s[next])) ++next;
                if (next < s.size() && (s[next] == '[' || opaque(next))) return true;
            }
        // Every pattern opens with a '{' after `local`, `for`, '(' or ','. Each brace is judged by
        // what precedes it: a keyword is a maybe; '(' or ',' means signatures must be read; a
        // comment that could hide either (a ']' ending a long one, or a line holding `--`) is a
        // maybe. With no brace-led parameter anywhere, no signature needs reading.
        bool braceLed = false;
        for (size_t at = s.find('{'); at != std::string_view::npos; at = s.find('{', at + 1))
        {
            size_t before = at;
            bool newline = false;
            while (before > 0 && space(s[before - 1]))
                newline = s[--before] == '\n' || newline;
            if (before == 0) continue;
            const char previous = s[before - 1];
            if (previous == ']') return true;
            if (previous == '(' || previous == ',')
            {
                braceLed = true;
                continue;
            }
            for (std::string_view keyword : {std::string_view("local"), std::string_view("for")})
                if (before >= keyword.size() && s.substr(before - keyword.size(), keyword.size()) == keyword &&
                    (before == keyword.size() || !nameChar(s[before - keyword.size() - 1])))
                    return true;
            if (newline)
            {
                const size_t line = s.rfind('\n', before - 1);
                const size_t from = line == std::string_view::npos ? 0 : line + 1;
                if (s.substr(from, before - from).find("--") != std::string_view::npos) return true;
            }
        }
        if (!braceLed)
            return false;
        // Signatures can overlap (`function function ... (`, or lists that never close), so the
        // reading is budgeted in proportion to the source; running out is a maybe.
        size_t steps = 4 * s.size() + 4096;
        for (size_t at = s.find("function"); at != std::string_view::npos; at = s.find("function", at + 1))
        {
            size_t i = at + 8;
            // The name path and generics, up to the parameter list.
            while (i < s.size() && s[i] != '(')
            {
                if (--steps == 0 || opaque(i)) return true;
                if (s[i] == ')' || s[i] == '=' || s[i] == '{' || s[i] == ';') break;
                ++i;
            }
            if (i >= s.size() || s[i] != '(') continue;
            int depth = 0;
            bool start = true; // At a parameter's first character.
            for (; i < s.size(); ++i)
            {
                const char c = s[i];
                if (--steps == 0 || opaque(i)) return true;
                if (space(c)) continue;
                if (c == '-' && i + 1 < s.size() && s[i + 1] == '>')
                {
                    ++i; // A function type's arrow, not a closing angle.
                    start = false;
                    continue;
                }
                if (c == '{' && depth == 1 && start) return true;
                if (c == '(' || c == '[' || c == '{' || c == '<') ++depth;
                else if (c == ')' || c == ']' || c == '}' || c == '>')
                {
                    if (--depth == 0) break;
                }
                start = depth == 1 && (c == '(' || c == ',');
            }
        }
        return false;
    }

    void scan()
    {
        // Negative-only shortcut: substring hits are never treated as syntax.
        if (source.find('[') == std::string_view::npos)
            return;
        if (source.find("for") == std::string_view::npos)
        {
            scanSlices();
            if (!document.slices.empty()) keepComments(); // The declarations go after those that lead.
            return;
        }
        // The code tokens, lexed once, are the list every scan reads; comments are kept apart
        // (trivia never interrupts `[ for`) and recorded for the lowering.
        const std::vector<Token>& all = codeTokens();
        keepComments();
        bool surfaceSeen = false;
        for (size_t i = 0; i + 1 < all.size(); ++i)
            if (all[i].type == '[' && all[i + 1].type == T::ReservedFor)
            {
                surfaceSeen = true;
                break;
            }
        if (!surfaceSeen)
        {
            scanSlices();
            return;
        }
        prepareConditionalShapes();
        size_t i = 0;
        while (!stopped && type(i) != T::Eof)
            if (isComprehension(i)) comprehension(i, 0);
            else ++i;
        scanSlices();
    }
    std::string_view source;
    const std::vector<Rewrite>* given; // The masks, in no order.
    std::vector<std::pair<Range, std::string>> masks; // In order, with what each stands for. Made when first read.
    void keepComments()
    {
        document.comments.reserve(comments.size());
        for (const Token& comment : comments)
            document.comments.push_back(comment.range);
    }
    // The source lexed once into its code tokens (ending with Eof) and, apart, its comments.
    // The pattern, comprehension and slice scans all read these; none lexes again.
    std::vector<Token> tokens, comments;
    Document document;
    bool lexed = false;
    // One name table for the lexer and every expression the scans validate: building one
    // interns Luau's reserved words, which is most of what a small parse costs.
    Luau::Allocator namesAllocator;
    Luau::AstNameTable names;
    const std::vector<Token>& codeTokens()
    {
        if (lexed) return tokens;
        lexed = true;
        std::vector<size_t> lines{0};
        for (size_t i = 0; i < source.size(); ++i)
            if (source[i] == '\n') lines.push_back(i + 1);
        tokens.reserve(source.size() / 5 + 16);
        Luau::Lexer lexer(source.data(), source.size(), names);
        lexer.setSkipComments(false);
        for (;;)
        {
            const auto& token = lexer.next();
            const auto offset = [&](Luau::Position p) { return lines[p.line] + p.column; };
            const Token current{token.type, {offset(token.location.begin), offset(token.location.end)}};
            if (current.type == T::Comment || current.type == T::BlockComment || current.type == T::BrokenComment)
                comments.push_back(current);
            else
                tokens.push_back(current);
            if (token.type == T::Eof) break;
        }
        return tokens;
    }
    // `for` keywords followed by `{`: comprehension clauses, or unsupported statement loops.
    std::vector<Range> loopPatterns;

    std::vector<unsigned char> conditionalShapes;
    const size_t maxPrefixBytes, maxPrefixCalls;
    size_t prefixBytes = 0, prefixCalls = 0;
    bool stopped = false;
    T::Type type(size_t i) const { return tokens[std::min(i, tokens.size() - 1)].type; }
    Range point(size_t i) const { return {tokens[i].range.begin, tokens[i].range.begin}; }
    void error(Range r, std::string message) { document.errors.push_back({r, std::move(message)}); }
    void scanSlices()
    {
        const std::vector<Token>& all = codeTokens();
        // One pass over the tokens records each `[`: its `]` (0 when unclosed, `[` matched on
        // its own as counting that kind alone would), the last `:` directly inside it (nested
        // `[` excluded, parentheses not), the first `,` after that colon at the colon's nesting
        // (an optional `, "kind"`), and how many `[` enclose it. Only `[` tokens get a record,
        // so a module full of indexing costs a few bytes per bracket, not several per token.
        const size_t count = all.size();
        struct Bracket
        {
            size_t open, depth;
            size_t close = 0, colon = 0, comma = 0;
            long colonNesting = 0;
        };
        std::vector<Bracket> brackets;
        {
            std::vector<size_t> stack; // The open `[`s, as indices into brackets.
            long nesting = 0;          // Brackets of every kind opened minus closed so far.
            for (size_t i = 0; i < count; ++i)
            {
                const int token = all[i].type;
                if (token == '[')
                {
                    stack.push_back(brackets.size());
                    brackets.push_back({i, stack.size() - 1});
                }
                else if (token == ']')
                {
                    if (!stack.empty())
                    {
                        brackets[stack.back()].close = i;
                        stack.pop_back();
                    }
                }
                else if (!stack.empty())
                {
                    Bracket& top = brackets[stack.back()];
                    if (token == ':')
                    {
                        top.colon = i;
                        top.colonNesting = nesting;
                        top.comma = 0;
                    }
                    else if (token == ',' && top.colon && !top.comma && nesting == top.colonNesting)
                        top.comma = i;
                }
                if (token == '(' || token == '[' || token == '{') ++nesting;
                else if (token == ')' || token == ']' || token == '}') --nesting;
            }
        }
        // Clause expressions that are generator slices, which their comprehension owns.
        std::vector<std::pair<size_t, size_t>> generatorSlices;
        for (const Comprehension& comprehension : document.comprehensions)
            for (const Clause& clause : comprehension.clauses)
                if (!clause.sliceSource.empty()) generatorSlices.emplace_back(clause.expression.begin, clause.expression.end);
        std::sort(generatorSlices.begin(), generatorSlices.end());
        for (const Bracket& bracket : brackets)
        {
            if (stopped) return;
            const size_t open = bracket.open;
            // A comprehension is never a slice, whatever colons its clauses contain.
            if (open == 0 || (open + 1 < count && all[open + 1].type == T::ReservedFor)) continue;
            if (!bracket.close || !bracket.colon) continue;
            const size_t close = bracket.close + 1, colon = bracket.colon;
            // A slice is validated again inside each enclosing one's text and lowered inside it,
            // so an index nested as deeply as comprehensions may be is left to Luau as stock
            // syntax: the validation stays linear in the source, and no valid Luau is refused.
            if (bracket.depth >= maxDepth) continue;
            // An optional `, "kind"` after the last bound makes the slice typed.
            const size_t comma = bracket.comma;
            const size_t lastEnd = comma ? comma - 1 : close - 2;
            // `x:method(...)` is a stock method call whenever the content parses at all, so it
            // needs no parse to know that stock syntax wins (the dialect page, "Slices"); with a `, "kind"`
            // the content is never one stock expression and the slice reading stands.
            if (!comma && colon > open + 1 && colon + 2 < close - 1 && isMethodReceiver(all[colon - 1].type) &&
                all[colon + 1].type == T::Name && startsCallArguments(all[colon + 2].type))
                continue;
            // The source is the whole prefix expression before the bracket (`t.a`, `o:get()`,
            // `f()[1]`, `t[1:3]`), so a slice after a chain is one slice, not a slice of its
            // last link, and a slice of a slice lowers the outer one around the inner.
            const size_t start = prefixStart(all, open);
            if (start == SIZE_MAX) continue;
            Slice slice;
            slice.source = {all[start].range.begin, all[open - 1].range.end};
            slice.statement = all[start].type == T::Name && startsStatement(start);
            // The whole source of a `for ... in` header: `in` before, `do` after. Only bindings
            // and their annotations lie between the loop's `for` and the `in`.
            if (start >= 2 && all[start - 1].type == T::ReservedIn && close < count && all[close].type == T::ReservedDo)
                for (size_t at = start - 1; at-- > 0;)
                {
                    const auto t = all[at].type;
                    if (t == T::ReservedFor)
                    {
                        if (at == 0 || all[at - 1].type != '[') slice.loop = all[at].range.begin;
                        break;
                    }
                    if (t == T::ReservedIn || t == T::ReservedDo || t == T::ReservedEnd || t == T::ReservedThen ||
                        t == T::ReservedLocal || t == '=' || t == ';')
                        break;
                }
            if (stopped) return;
            const bool missingFirst = colon == open + 1;
            const bool missingLast = colon == lastEnd;
            slice.first = missingFirst ? Range{all[colon].range.begin, all[colon].range.begin}
                                       : Range{all[open + 1].range.begin, all[colon - 1].range.end};
            slice.last = missingLast ? Range{all[colon].range.end, all[colon].range.end}
                                     : Range{all[colon + 1].range.begin, all[lastEnd].range.end};
            slice.range = {slice.source.begin, all[close - 1].range.end};
            bool badKind = false;
            if (comma)
            {
                if (comma + 1 == close - 2 && all[comma + 1].type == T::QuotedString && bufferKindLiteral(all[comma + 1].range))
                    slice.kind = all[comma + 1].range;
                else
                    badKind = true;
            }
            if (std::binary_search(generatorSlices.begin(), generatorSlices.end(), std::make_pair(slice.range.begin, slice.range.end)))
                continue;
            // A colon inside an otherwise valid Luau index can be a method call,
            // e.g. values[obj:method()]. Stock syntax wins over JSL slicing.
            if (++prefixCalls > maxPrefixCalls || slice.range.end - slice.range.begin > maxPrefixBytes - prefixBytes)
            {
                error({slice.range.end, slice.range.end}, prefixLimitMessage());
                return;
            }
            prefixBytes += slice.range.end - slice.range.begin;
            Luau::Allocator expressionAllocator;
            const auto text = source.substr(slice.range.begin, slice.range.end - slice.range.begin);
            const auto parsed = Luau::Parser::parseExpr(text.data(), text.size(), names, expressionAllocator);
            if (parsed.root && parsed.errors.empty()) continue;
            if (missingFirst) error(slice.first, "expected slice first bound before ':'");
            if (missingLast) error(slice.last, "expected slice last bound after ':'");
            if (badKind)
                error(comma + 1 < close - 1 ? Range{all[comma + 1].range.begin, all[close - 2].range.end} : Range{all[comma].range.begin, all[comma].range.begin},
                    "slice element kind must be a string literal naming an element kind, e.g. \"f32\" or \"f32@16\"");
            slice.complete = !missingFirst && !missingLast && !badKind;
            document.slices.push_back(slice);
        }
        // Enclosing slices first: the lowering copies a slice's range whole and lowers the
        // slices inside its source recursively, so an inner slice sorted first would leave the
        // outer bracket behind as stock text.
        std::sort(document.slices.begin(), document.slices.end(), [](const Slice& a, const Slice& b) {
            return a.range.begin != b.range.begin ? a.range.begin < b.range.begin : a.range.end > b.range.end;
        });
    }
    // Tokens that can end the receiver of a stock method call (`a:m()`, `f():m()`, `t[1]:m()`),
    // and tokens that can begin a call's arguments after the method name.
    static bool isMethodReceiver(int t) { return t == T::Name || t == ')' || t == ']'; }
    static bool startsCallArguments(int t)
    {
        return t == '(' || t == '{' || t == T::QuotedString || t == T::RawString || t == T::InterpStringSimple ||
            t == T::InterpStringBegin;
    }
    // The opener of the closer at list[at], matching its own kind as a stack would, or SIZE_MAX
    // when none. The bytes walked count against the prefix byte budget, so unmatched closers
    // before many brackets cannot make every bracket rescan the file.
    size_t matchingOpen(const std::vector<Token>& list, size_t at)
    {
        const int close = list[at].type;
        const int open = close == ')' ? '(' : close == ']' ? '[' : '{';
        size_t depth = 0;
        for (size_t i = at + 1; i-- > 0;)
        {
            if (list[at].range.end - list[i].range.begin > maxPrefixBytes - prefixBytes)
            {
                error({list[at].range.end, list[at].range.end}, prefixLimitMessage());
                stopped = true;
                return SIZE_MAX;
            }
            if (list[i].type == close) ++depth;
            else if (list[i].type == open && --depth == 0) return i;
        }
        prefixBytes += list[at].range.end - list[0].range.begin;
        return SIZE_MAX;
    }
    // The first token of the prefix expression ending just before list[end], or SIZE_MAX when
    // none ends there: a literal stands alone, and a name or a closer is preceded by `.name`,
    // `:name`, call arguments or index brackets as long as the chain continues. Each closer
    // jumps to its opener, so the walk costs the chain's tokens.
    size_t prefixStart(const std::vector<Token>& list, size_t end)
    {
        if (end == 0) return SIZE_MAX;
        size_t at = end - 1;
        const auto closer = [](int t) { return t == ')' || t == ']' || t == '}'; };
        if (list[at].type == T::Number || list[at].type == T::QuotedString || list[at].type == T::RawString) return at;
        if (list[at].type != T::Name && !closer(list[at].type)) return SIZE_MAX;
        for (;;)
        {
            if (closer(list[at].type))
            {
                at = matchingOpen(list, at);
                if (at == SIZE_MAX) return SIZE_MAX;
                if (at > 0 && (list[at - 1].type == T::Name || closer(list[at - 1].type)))
                {
                    --at;
                    continue;
                }
                return at;
            }
            // A name: part of a chain when `.` or `:` joins it to a name or a closer before it.
            if (at >= 2 && (list[at - 1].type == '.' || list[at - 1].type == ':') &&
                (list[at - 2].type == T::Name || closer(list[at - 2].type)))
            {
                at -= 2;
                continue;
            }
            return at;
        }
    }
    static T::Type typeIn(const std::vector<Token>& list, size_t i) { return list[std::min(i, list.size() - 1)].type; }
    static Range pointIn(const std::vector<Token>& list, size_t i)
    {
        const Range at = list[std::min(i, list.size() - 1)].range;
        return {at.begin, at.begin};
    }
    std::string_view text(Range range) const { return source.substr(range.begin, range.end - range.begin); }

    // A record pattern at `list[i] == '{'`, consumed through its `}`. Recovery stops at the
    // first token that cannot continue the pattern and leaves it to the enclosing construct.
    // Nested records are read without recursion: one frame per record still open.
    Pattern recordPattern(const std::vector<Token>& list, size_t& i, size_t depth)
    {
        struct Frame
        {
            Pattern pattern;
            PatternField field; // The field being read; while a nested record is, the one it is the target of.
            size_t errorsBefore = 0;
        };
        enum class Step
        {
            Next,    // On to the frame's next field.
            Descend, // The field's target is a record at `list[i]`.
            Close,   // The frame's record is done.
            Resume,  // `done` is the target of the top frame's field.
        };
        std::vector<Frame> open;
        Pattern done;
        // Opens the record at `list[i]`; at the nesting limit, `done` is what stands for it.
        const auto begin = [&]() {
            Frame frame;
            Pattern& pattern = frame.pattern;
            pattern.record = true;
            pattern.open = pattern.range = list[i].range;
            pattern.close = pointIn(list, ++i);
            frame.errorsBefore = document.errors.size();
            if (depth + open.size() >= maxDepth)
            {
                // Fatal, like the comprehension nesting limit: one diagnostic, nothing further.
                error(pattern.open, "record pattern nesting limit exceeded (128)");
                stopped = true;
                done = std::move(pattern);
                return false;
            }
            open.push_back(std::move(frame));
            return true;
        };
        // Past an unsupported form to the next ',' or '}' of this record, so one mistake is one
        // diagnostic; a statement keyword means the record was never closed.
        const auto resync = [&]() {
            int nested = 0;
            for (;; ++i)
            {
                const int t = typeIn(list, i);
                if (t == T::Eof || (nested == 0 && (t == ',' || t == '}')) || (keywordStop(t) && t != T::ReservedFunction && t != T::ReservedEnd))
                    return t == ',' || t == '}';
                if (t == '(' || t == '[' || t == '{') ++nested;
                else if ((t == ')' || t == ']' || t == '}') && nested > 0) --nested;
            }
        };
        // The field read, with its target: what follows it.
        const auto finishField = [&](Frame& frame) {
            Pattern& pattern = frame.pattern;
            PatternField& field = frame.field;
            field.range = {field.key.begin, field.target.range.empty() ? field.colon.end : field.target.range.end};
            pattern.range.end = field.range.end;
            pattern.fields.push_back(std::move(field));
            const int next = typeIn(list, i);
            if (next == '=')
            {
                error(list[i].range, "defaults are not supported in record patterns; a missing field binds nil");
                if (!resync())
                {
                    pattern.close = pointIn(list, i);
                    return Step::Close;
                }
                if (typeIn(list, i) == ',') pattern.range.end = list[i++].range.end;
                return Step::Next;
            }
            if (next == ',')
            {
                pattern.range.end = list[i++].range.end;
                return Step::Next;
            }
            if (next != '}')
            {
                pattern.close = pointIn(list, i);
                error(pattern.close, next == T::Name || next == '{' ? "expected ',' or '}' in record pattern"
                                                                    : "expected '}' to close record pattern");
                return Step::Close;
            }
            return Step::Next;
        };
        // The frame's next field, or its `}`.
        const auto readField = [&](Frame& frame) {
            Pattern& pattern = frame.pattern;
            const int t = typeIn(list, i);
            if (t == '}')
            {
                pattern.close = list[i++].range;
                pattern.range.end = pattern.close.end;
                return Step::Close;
            }
            if (t != T::Name)
            {
                pattern.close = pointIn(list, i);
                if (t == T::Dot3 || t == '[')
                {
                    error(list[i].range, t == T::Dot3 ? "rest patterns are not supported; a record pattern names every field it binds"
                                                      : "computed keys are not supported in record patterns; fields are named, e.g. {name: binding}");
                    if (!resync()) return Step::Close;
                    if (typeIn(list, i) == ',') pattern.range.end = list[i++].range.end;
                    return Step::Next;
                }
                if (t == ',')
                    error(list[i].range, "expected field name in record pattern");
                else
                    error(pattern.close, "expected '}' to close record pattern");
                return Step::Close;
            }
            PatternField& field = frame.field;
            field = PatternField{};
            field.key = list[i++].range;
            if (typeIn(list, i) == ':')
            {
                field.colon = list[i++].range;
                const int target = typeIn(list, i);
                if (target == T::Name)
                    field.target.range = list[i++].range;
                else if (target == '{')
                    return Step::Descend;
                else if (target == '[')
                {
                    field.target.range = pointIn(list, i);
                    error(list[i].range, "indexed patterns are not supported; a field binds a name or a record pattern");
                    field.range = {field.key.begin, field.colon.end};
                    pattern.fields.push_back(std::move(field));
                    if (!resync())
                    {
                        pattern.close = pointIn(list, i);
                        return Step::Close;
                    }
                    if (typeIn(list, i) == ',') pattern.range.end = list[i++].range.end;
                    return Step::Next;
                }
                else
                {
                    field.target.range = pointIn(list, i);
                    error(field.target.range, "expected binding name or record pattern after ':'");
                }
            }
            else
                field.target.range = field.key;
            return finishField(frame);
        };

        if (!begin()) return done;
        Step step = Step::Next;
        for (;;)
        {
            if (step == Step::Next) step = readField(open.back());
            if (step == Step::Descend) step = begin() ? Step::Next : Step::Resume;
            if (step == Step::Close)
            {
                Frame& frame = open.back();
                frame.pattern.complete = !frame.pattern.close.empty() && document.errors.size() == frame.errorsBefore;
                done = std::move(frame.pattern);
                open.pop_back();
                if (open.empty()) return done;
                step = Step::Resume;
            }
            if (step == Step::Resume)
            {
                Frame& frame = open.back();
                frame.field.target = std::move(done);
                if (!stopped)
                {
                    step = finishField(frame);
                    continue;
                }
                // Past the limit nothing further is read: every open record ends as it stands.
                frame.pattern.fields.push_back(std::move(frame.field));
                done = std::move(frame.pattern);
                open.pop_back();
                if (open.empty()) return done;
            }
        }
    }

    // Every name one binding list introduces, in source order: plain names and record targets.
    // Walked without recursion.
    static void patternNames(const Pattern& root, std::vector<Range>& names)
    {
        std::vector<const Pattern*> pending{&root};
        while (!pending.empty())
        {
            const Pattern* pattern = pending.back();
            pending.pop_back();
            if (!pattern->record)
            {
                if (!pattern->range.empty()) names.push_back(pattern->range);
                continue;
            }
            for (auto field = pattern->fields.rbegin(); field != pattern->fields.rend(); ++field)
                pending.push_back(&field->target);
        }
    }

    // One binding list may not introduce a name twice, through aliases and nesting included:
    // the later declaration would silently shadow the earlier one.
    void duplicates(const std::vector<Range>& names)
    {
        std::unordered_set<std::string_view> seen;
        for (const Range name : names)
            if (!seen.insert(text(name)).second)
                error(name, "duplicate binding '" + std::string(text(name)) + "' in record pattern");
    }

    bool keywordStop(int t) const
    {
        return t == T::ReservedLocal || t == T::ReservedReturn || t == T::ReservedFunction || t == T::ReservedIf ||
            t == T::ReservedFor || t == T::ReservedWhile || t == T::ReservedRepeat || t == T::ReservedDo || t == T::ReservedEnd ||
            t == T::ReservedThen || t == T::ReservedElse || t == T::ReservedElseif || t == T::ReservedUntil ||
            t == T::ReservedBreak || t == T::ReservedIn || t == ';' || t == T::Eof;
    }

    // Record patterns outside comprehensions: `local {...} = value` declarations and function
    // parameters. Generator patterns are parsed with their comprehension clause.
    void scanPatterns()
    {
        const std::vector<Token>& all = codeTokens();
        indexPartners();
        for (size_t i = 0; i + 1 < all.size() && !stopped; ++i)
        {
            const int t = all[i].type, next = all[i + 1].type;
            if (t == T::ReservedLocal && next == '{')
                localPattern(all, i);
            else if (t == T::ReservedLocal && next == '[')
                error(all[i + 1].range, "indexed destructuring is not supported; record patterns bind named fields, e.g. local {x, y} = value");
            else if (t == T::ReservedFunction)
                parameterPatterns(all, i);
            else if (t == T::ReservedFor && next == '{')
                loopPatterns.push_back(all[i].range);
        }
    }

    void localPattern(const std::vector<Token>& all, size_t at)
    {
        LocalPattern local;
        local.keyword = all[at].range;
        if (at > 0 && all[at - 1].type == T::Name && text(all[at - 1].range) == "export")
            local.exportName = all[at - 1].range;
        size_t i = at + 1;
        local.pattern = recordPattern(all, i, 0);
        if (stopped) return;
        std::vector<Range> bound;
        patternNames(local.pattern, bound);
        duplicates(bound);
        local.equals = pointIn(all, i);
        if (typeIn(all, i) == ',')
            error(all[i].range, "a record pattern declaration binds exactly one pattern to one value");
        else
        {
            if (typeIn(all, i) == ':')
            {
                // The annotation is Luau's to parse; only the '=' that ends it matters here.
                // Inside brackets nothing but the closer matters, so the scan jumps to it.
                local.colon = all[i++].range;
                for (;; ++i)
                {
                    const int t = typeIn(all, i);
                    if (t == '=' || keywordStop(t)) break;
                    if (t == '(' || t == '[' || t == '{')
                    {
                        if (anyClose[i] == SIZE_MAX)
                        {
                            i = all.size() - 1;
                            break;
                        }
                        i = anyClose[i];
                    }
                }
            }
            if (typeIn(all, i) == '=')
            {
                local.equals = all[i].range;
                // Where the value ends, when the token skipper is sure: after a ';', or before a
                // token that cannot continue the expression. Luau's parse verifies it.
                const size_t end = skipExpression(all, i + 1, 0);
                if (end != SIZE_MAX && end > i + 1)
                {
                    if (typeIn(all, end) == ';')
                        local.extract = all[end].range.end;
                    else if (!continuesExpression(typeIn(all, end)) && typeIn(all, end) != ',')
                        local.extract = all[end - 1].range.end;
                }
            }
            else
            {
                local.equals = pointIn(all, i);
                error(local.equals, "expected '=' after record pattern; a record pattern declaration needs a value");
            }
        }
        document.locals.push_back(std::move(local));
    }

    // `function [name {. name} [: name]] [<generics>] (params)`: every parameter that begins
    // with '{' is a record pattern; the annotation after it is Luau's.
    void parameterPatterns(const std::vector<Token>& all, size_t at)
    {
        size_t i = at + 1;
        if (typeIn(all, i) == T::Name)
        {
            ++i;
            while ((typeIn(all, i) == '.' || typeIn(all, i) == ':') && typeIn(all, i + 1) == T::Name)
                i += 2;
        }
        // Generics hold names and packs, never a statement keyword, at which the skip stops.
        if (typeIn(all, i) == '<' && (i = skipAngles(all, i)) == SIZE_MAX) return;
        if (typeIn(all, i) != '(') return;
        ++i;
        size_t parameter = 0;
        bool start = true;
        int depth = 0;
        std::vector<Range> bound;
        bool patterns = false;
        const size_t first = document.parameters.size();
        for (;;)
        {
            const int t = typeIn(all, i);
            // A parameter list holds names, '...', patterns and types: a statement keyword or
            // an assignment means the list was never closed; Luau reports that.
            if (t == '=' || keywordStop(t) || (depth == 0 && t == ')'))
                break;
            if (depth == 0 && start && t == '{')
            {
                ParameterPattern pattern;
                pattern.function = all[at].range;
                pattern.parameter = parameter;
                pattern.pattern = recordPattern(all, i, 0);
                if (stopped) return;
                patternNames(pattern.pattern, bound);
                if (typeIn(all, i) == ':') pattern.colon = all[i].range;
                document.parameters.push_back(std::move(pattern));
                patterns = true;
                start = false;
                continue;
            }
            if (depth == 0 && start && t == T::Name) bound.push_back(all[i].range);
            start = false;
            if (t == '(' || t == '[' || t == '{' || t == '<') ++depth;
            else if ((t == ')' || t == ']' || t == '}' || t == '>') && depth > 0) --depth;
            else if (t == ',' && depth == 0)
            {
                ++parameter;
                start = true;
            }
            ++i;
        }
        if (patterns) duplicates(bound);
        // Where the body starts, when the skipper is sure: right after ')' or after a return
        // type no token could extend. Luau's parse verifies it.
        if (!patterns || typeIn(all, i) != ')') return;
        size_t body = i + 1;
        if (typeIn(all, body) == ':')
        {
            body = skipType(all, body + 1, 0);
            if (body == SIZE_MAX || continuesType(typeIn(all, body))) return;
        }
        for (size_t k = first; k < document.parameters.size(); ++k)
            document.parameters[k].extract = all[body - 1].range.end;
    }

    // A token skipper for boundary estimates. It mirrors Luau's grammar closely enough to be
    // right almost always; it never has to be right, because Luau's parse of the lowering
    // checks every estimate and a mismatch falls back to locating boundaries with that parse.
    // Each returns the index just past what it skipped, or SIZE_MAX when unsure.
    static constexpr size_t maxSkipDepth = 64;

    static bool binaryOperator(int t)
    {
        return t == '+' || t == '-' || t == '*' || t == '/' || t == T::FloorDiv || t == '%' || t == '^' || t == T::Dot2 ||
            t == T::Equal || t == T::NotEqual || t == '<' || t == T::LessEqual || t == '>' || t == T::GreaterEqual ||
            t == T::ReservedAnd || t == T::ReservedOr;
    }

    // Tokens that, after a complete expression, continue it: Luau would read them as part of it.
    static bool continuesExpression(int t)
    {
        return binaryOperator(t) || t == '.' || t == ':' || t == '(' || t == '[' || t == '{' || t == T::QuotedString ||
            t == T::RawString || t == T::InterpStringBegin || t == T::InterpStringSimple || t == T::DoubleColon;
    }

    // Tokens that, after a complete type, continue it.
    static bool continuesType(int t)
    {
        return t == '?' || t == '|' || t == '&' || t == T::SkinnyArrow || t == '.' || t == '<' || t == '(';
    }

    // Partners over the code tokens, found once so that no scan or skip rescans the source:
    // strictClose[i] is just past the closer of the '(', '[', '{' or interpolated string that
    // opens at i when everything between nests by kind (SIZE_MAX when it does not, or never
    // closes); anyClose[i] is the closer of the '(', '[' or '{' at i counting every kind alike
    // (SIZE_MAX when unclosed); blockEnd[i] is just past the `end` of the block that the
    // `function`, `do`, `repeat` or statement `if` at i opens (SIZE_MAX when none closes it).
    std::vector<size_t> strictClose, anyClose, blockEnd;
    std::vector<size_t> functions; // The `function` tokens, in order.
    void indexPartners()
    {
        const std::vector<Token>& all = codeTokens();
        strictClose.assign(all.size(), SIZE_MAX);
        anyClose.assign(all.size(), SIZE_MAX);
        blockEnd.assign(all.size(), SIZE_MAX);
        functions.clear();
        std::vector<std::pair<size_t, int>> strict;
        std::vector<size_t> any, blocks;
        for (size_t i = 0; i < all.size(); ++i)
        {
            const int t = all[i].type;
            const int close = t == '(' ? ')' : t == '[' ? ']' : t == '{' ? '}' : t == T::InterpStringBegin ? int(T::InterpStringEnd) : 0;
            if (close)
            {
                strict.emplace_back(i, close);
                if (t != T::InterpStringBegin) any.push_back(i);
            }
            else if (t == ')' || t == ']' || t == '}' || t == T::InterpStringEnd)
            {
                if (!strict.empty() && strict.back().second == t)
                {
                    strictClose[strict.back().first] = i + 1;
                    strict.pop_back();
                }
                else
                    strict.clear(); // Every opener still open meets this closer of another kind first.
                if (t != T::InterpStringEnd && !any.empty())
                {
                    anyClose[any.back()] = i;
                    any.pop_back();
                }
            }
            if (t == T::ReservedFunction) functions.push_back(i);
            if (t == T::ReservedFunction || t == T::ReservedDo || t == T::ReservedRepeat ||
                (t == T::ReservedIf && (i == 0 || !expressionExpected(all[i - 1].type))))
                blocks.push_back(i);
            else if ((t == T::ReservedEnd || t == T::ReservedUntil) && !blocks.empty())
            {
                if (t == T::ReservedEnd) blockEnd[blocks.back()] = i + 1;
                blocks.pop_back();
            }
        }
    }

    // From an opening '(', '[', '{' or interpolated string to just past its matching closer.
    size_t skipBalanced(const std::vector<Token>&, size_t i) const { return i < strictClose.size() ? strictClose[i] : SIZE_MAX; }

    // Whether `range` uses its enclosing function's varargs: a `...` expression in it that no
    // function literal inside it owns. A `...` after a name, or before a name or ':', is a type
    // pack (`T...`, `...number`), not an expression.
    bool usesVarargs(Range range)
    {
        const std::vector<Token>& all = codeTokens();
        if (blockEnd.size() != all.size())
            indexPartners();
        size_t i = size_t(std::lower_bound(all.begin(), all.end(), range.begin, [](const Token& token, size_t at) {
            return token.range.begin < at;
        }) - all.begin());
        for (; i < all.size() && all[i].range.begin < range.end; ++i)
        {
            const int t = all[i].type;
            if (t == T::ReservedFunction)
            {
                if (blockEnd[i] == SIZE_MAX) return false; // Never closed: Luau reports that.
                i = blockEnd[i] - 1;
            }
            else if (t == T::Dot3 && (i == 0 || all[i - 1].type != T::Name) &&
                (i + 1 >= all.size() || (all[i + 1].type != T::Name && all[i + 1].type != ':')))
                return true;
        }
        return false;
    }

    // From '<' to just past its matching '>', brackets inside balanced.
    size_t skipAngles(const std::vector<Token>& all, size_t i) const
    {
        int depth = 0;
        for (; i < all.size(); ++i)
        {
            const int t = all[i].type;
            if (t == T::Eof || t == ';' || keywordStop(t)) return SIZE_MAX;
            if (t == '(' || t == '[' || t == '{')
            {
                i = skipBalanced(all, i);
                if (i == SIZE_MAX) return SIZE_MAX;
                --i;
            }
            else if (t == '<') ++depth;
            else if (t == '>' && --depth == 0) return i + 1;
        }
        return SIZE_MAX;
    }

    size_t skipType(const std::vector<Token>& all, size_t i, size_t depth) const
    {
        if (depth > maxSkipDepth) return SIZE_MAX;
        for (;;)
        {
            if (typeIn(all, i) == '|' || typeIn(all, i) == '&') ++i;
            if (typeIn(all, i) == T::Dot3) ++i;
            const int t = typeIn(all, i);
            if (t == T::Name)
            {
                const bool typeOf = text(all[i].range) == "typeof";
                ++i;
                if (typeOf && typeIn(all, i) == '(')
                    i = skipBalanced(all, i);
                else
                {
                    while (typeIn(all, i) == '.' && typeIn(all, i + 1) == T::Name) i += 2;
                    if (typeIn(all, i) == '<') i = skipAngles(all, i);
                }
            }
            else if (t == '{')
                i = skipBalanced(all, i);
            else if (t == '(' || t == '<')
            {
                if (t == '<' && (i = skipAngles(all, i)) == SIZE_MAX) return SIZE_MAX;
                if (typeIn(all, i) != '(') return SIZE_MAX;
                i = skipBalanced(all, i);
                if (i != SIZE_MAX && typeIn(all, i) == T::SkinnyArrow) i = skipType(all, i + 1, depth + 1);
            }
            else if (t == T::ReservedNil || t == T::ReservedTrue || t == T::ReservedFalse || t == T::QuotedString || t == T::RawString)
                ++i;
            else
                return SIZE_MAX;
            if (i == SIZE_MAX) return SIZE_MAX;
            while (typeIn(all, i) == '?') ++i;
            if (typeIn(all, i) != '|' && typeIn(all, i) != '&') return i;
        }
    }

    size_t skipExpression(const std::vector<Token>& all, size_t i, size_t depth) const
    {
        if (depth > maxSkipDepth) return SIZE_MAX;
        for (;;)
        {
            while (typeIn(all, i) == T::ReservedNot || typeIn(all, i) == '-' || typeIn(all, i) == '#') ++i;
            i = skipSimple(all, i, depth);
            if (i == SIZE_MAX) return SIZE_MAX;
            if (typeIn(all, i) == T::DoubleColon && (i = skipType(all, i + 1, depth + 1)) == SIZE_MAX) return SIZE_MAX;
            if (!binaryOperator(typeIn(all, i))) return i;
            ++i;
        }
    }

    size_t skipSimple(const std::vector<Token>& all, size_t i, size_t depth) const
    {
        const int t = typeIn(all, i);
        switch (t)
        {
        case T::Number: case T::QuotedString: case T::RawString: case T::InterpStringSimple: case T::ReservedNil:
        case T::ReservedTrue: case T::ReservedFalse: case T::Dot3:
            return i + 1;
        case '{': case T::InterpStringBegin:
            return skipBalanced(all, i);
        case T::Attribute: case T::AttributeOpen:
            while (typeIn(all, i) == T::Attribute || typeIn(all, i) == T::AttributeOpen)
            {
                if (typeIn(all, i) == T::Attribute) { ++i; continue; }
                int nested = 1; // `@[` ... `]`, which holds no statement keyword.
                for (++i; nested && !keywordStop(typeIn(all, i)); ++i)
                    nested += typeIn(all, i) == '[' ? 1 : typeIn(all, i) == ']' ? -1 : 0;
                if (nested) return SIZE_MAX;
            }
            if (typeIn(all, i) != T::ReservedFunction) return SIZE_MAX;
            return skipFunction(all, i + 1, depth + 1);
        case T::ReservedFunction:
            return skipFunction(all, i + 1, depth + 1);
        case T::ReservedIf:
        {
            i = skipExpression(all, i + 1, depth + 1);
            if (i == SIZE_MAX || typeIn(all, i) != T::ReservedThen) return SIZE_MAX;
            i = skipExpression(all, i + 1, depth + 1);
            while (i != SIZE_MAX && typeIn(all, i) == T::ReservedElseif)
            {
                i = skipExpression(all, i + 1, depth + 1);
                if (i == SIZE_MAX || typeIn(all, i) != T::ReservedThen) return SIZE_MAX;
                i = skipExpression(all, i + 1, depth + 1);
            }
            if (i == SIZE_MAX || typeIn(all, i) != T::ReservedElse) return SIZE_MAX;
            return skipExpression(all, i + 1, depth + 1);
        }
        case T::Name: case '(':
        {
            i = t == '(' ? skipBalanced(all, i) : i + 1;
            while (i != SIZE_MAX)
            {
                const int next = typeIn(all, i);
                if (next == '.' && typeIn(all, i + 1) == T::Name) i += 2;
                else if (next == ':' && typeIn(all, i + 1) == T::Name)
                {
                    i += 2;
                    const int argument = typeIn(all, i);
                    if (argument == '(' || argument == '{' || argument == T::InterpStringBegin) i = skipBalanced(all, i);
                    else if (argument == T::QuotedString || argument == T::RawString || argument == T::InterpStringSimple) ++i;
                    else return SIZE_MAX;
                }
                else if (next == '[' || next == '(' || next == '{' || next == T::InterpStringBegin) i = skipBalanced(all, i);
                else if (next == T::QuotedString || next == T::RawString || next == T::InterpStringSimple) ++i;
                else break;
            }
            return i;
        }
        default:
            return SIZE_MAX;
        }
    }

    // A function literal after `function`: signature, then its body to the matching `end`.
    // Block keywords are counted; an `if` opens a block only where it starts a statement.
    size_t skipFunction(const std::vector<Token>& all, size_t i, size_t depth) const
    {
        if (depth > maxSkipDepth) return SIZE_MAX;
        const size_t keyword = i - 1;
        if (typeIn(all, i) == '<' && (i = skipAngles(all, i)) == SIZE_MAX) return SIZE_MAX;
        if (typeIn(all, i) != '(' || (i = skipBalanced(all, i)) == SIZE_MAX) return SIZE_MAX;
        if (typeIn(all, i) == ':' && (i = skipType(all, i + 1, depth + 1)) == SIZE_MAX) return SIZE_MAX;
        return keyword < blockEnd.size() && blockEnd[keyword] != SIZE_MAX && blockEnd[keyword] > i ? blockEnd[keyword] : SIZE_MAX;
    }

    // Whether the expression in tokens [i, end) cannot be nil whatever metamethods exist. `numbers`
    // are names known to hold numbers. False when in doubt: the projection then keeps its guard.
    bool neverNil(size_t i, size_t end, const std::unordered_set<std::string_view>& numbers, size_t depth) const
    {
        if (depth > maxSkipDepth || i >= end) return false;
        if (comprehensionSpan(i, end)) return true;
        size_t at = i, operand = i, lastOr = SIZE_MAX, lastAnd = SIZE_MAX;
        bool comparison = false, other = false;
        for (;;)
        {
            while (type(at) == T::ReservedNot || type(at) == '-' || type(at) == '#') ++at;
            // A comprehension operand has no simple expression to skip: it ends at its bracket.
            size_t next = type(at) == '[' && type(at + 1) == T::ReservedFor ? skipBalanced(tokens, at) : skipSimple(tokens, at, depth);
            if (next != SIZE_MAX && type(next) == T::DoubleColon) next = skipType(tokens, next + 1, depth + 1);
            if (next == SIZE_MAX || next > end) return false;
            at = next;
            if (at == end) break;
            const int op = type(at);
            if (!binaryOperator(op)) return false;
            if (op == T::ReservedOr) lastOr = at;
            else if (op == T::ReservedAnd) lastAnd = at;
            else if (op == T::Equal || op == T::NotEqual || op == '<' || op == T::LessEqual || op == '>' || op == T::GreaterEqual) comparison = true;
            else other = true;
            ++at;
        }
        if (lastOr != SIZE_MAX) return neverNil(lastOr + 1, end, numbers, depth + 1);
        if (lastAnd != SIZE_MAX) // Either side can be the value.
            return neverNil(lastAnd + 1, end, numbers, depth + 1) && neverNil(i, lastAnd, numbers, depth + 1);
        if (comparison) return true; // Comparisons bind looser than everything left.
        if (other) return numeric(i, end, numbers, depth + 1);
        // One operand: its prefixes, then a simple expression and perhaps a cast.
        if (type(operand) == T::ReservedNot || type(operand) == '#') return true;
        switch (int(type(operand)))
        {
        case T::Number: case T::QuotedString: case T::RawString: case T::InterpStringSimple: case T::InterpStringBegin:
        case T::ReservedTrue: case T::ReservedFalse: case '{': case T::ReservedFunction:
            return true;
        case '(':
        {
            const size_t close = skipBalanced(tokens, operand);
            return (close == end || type(close) == T::DoubleColon) && neverNil(operand + 1, close - 1, numbers, depth + 1);
        }
        case T::ReservedIf:
        {
            // `if c then A {elseif c then B} else C`: every branch. The last one reaches the end.
            for (;;)
            {
                at = skipExpression(tokens, operand + 1, depth + 1);
                if (at == SIZE_MAX || at >= end || type(at) != T::ReservedThen) return false;
                const size_t branch = at + 1;
                at = skipExpression(tokens, branch, depth + 1);
                if (at == SIZE_MAX || at >= end || !neverNil(branch, at, numbers, depth + 1)) return false;
                if (type(at) == T::ReservedElse) return neverNil(at + 1, end, numbers, depth + 1);
                if (type(at) != T::ReservedElseif) return false;
                operand = at;
            }
        }
        default:
            return numeric(i, end, numbers, depth + 1);
        }
    }

    // Tokens [i, end) are one whole comprehension, reduction or sink whose value cannot be nil.
    // `sum` is not one: it adds, and an `__add` may return nil.
    bool comprehensionSpan(size_t i, size_t end) const
    {
        if (type(i) == T::Name)
        {
            const std::string_view name = text(tokens[i].range);
            if (name == "into" && type(i + 1) == '(')
                i = skipBalanced(tokens, i + 1);
            else if (name == "min" || name == "max" || name == "any" || name == "all" || name == "first" || name == "keyed")
                ++i;
            else
                return false;
            if (i == SIZE_MAX) return false;
        }
        return type(i) == '[' && type(i + 1) == T::ReservedFor && skipBalanced(tokens, i) == end;
    }

    // Arithmetic over number literals and `numbers` alone, which no metamethod can see.
    bool numeric(size_t i, size_t end, const std::unordered_set<std::string_view>& numbers, size_t depth) const
    {
        if (depth > maxSkipDepth) return false;
        for (;;)
        {
            while (type(i) == '-') ++i;
            if (i >= end) return false;
            if (type(i) == '(')
            {
                const size_t close = skipBalanced(tokens, i);
                if (close == SIZE_MAX || close > end || !numeric(i + 1, close - 1, numbers, depth + 1)) return false;
                i = close;
            }
            else if (type(i) == T::Number || (type(i) == T::Name && numbers.count(text(tokens[i].range))))
                ++i;
            else
                return false;
            if (i == end) return true;
            const int op = type(i);
            if (op != '+' && op != '-' && op != '*' && op != '/' && op != T::FloorDiv && op != '%' && op != '^') return false;
            ++i;
        }
    }

    // The bindings of `c` that always hold numbers: a range's, an enumerate's index and a typed
    // slice's element, each bound once. A function literal anywhere in it could assign one, so then none.
    // Counted, not searched: a comprehension of many clauses lowers in linear time.
    std::unordered_set<std::string_view> numberBindings(const Comprehension& c, size_t openAt, size_t end)
    {
        // Looked up, not searched for: each level of nested comprehensions holds the ones inside.
        const auto function = std::lower_bound(functions.begin(), functions.end(), openAt);
        if (function != functions.end() && *function < end) return {};
        std::unordered_map<std::string_view, size_t> bound;
        std::vector<std::string_view> candidates;
        std::vector<Range> names;
        for (const Clause& clause : c.clauses)
        {
            names.clear();
            for (const Pattern& pattern : clause.patterns) patternNames(pattern, names);
            for (const Range name : names) ++bound[text(name)];
            if (!clause.patterns.empty() && !clause.patterns.front().record &&
                (!clause.rangeArguments.empty() || !clause.enumerateArgument.empty() || !clause.sliceKind.empty()))
                candidates.push_back(text(clause.binding));
        }
        std::unordered_set<std::string_view> numbers;
        for (const std::string_view name : candidates)
            if (bound[name] == 1) numbers.insert(name);
        return numbers;
    }

    // Whether the token before an `if` leaves an expression to come, making it an if-expression.
    static bool expressionExpected(int previous)
    {
        return binaryOperator(previous) || previous == '=' || previous == '(' || previous == '[' || previous == '{' ||
            previous == ',' || previous == T::ReservedNot || previous == '#' || previous == T::ReservedReturn ||
            previous == T::ReservedIn || (previous >= T::AddAssign && previous <= T::ConcatAssign);
    }

    bool isComprehension(size_t i) const { return type(i) == '[' && type(i + 1) == T::ReservedFor; }
    Reducer reducerOf(const Token& token, T::Type preceding) const
    {
        if (token.type != T::Name || preceding == '.' || preceding == ':') return Reducer::None;
        const auto name = source.substr(token.range.begin, token.range.end - token.range.begin);
        if (name == "sum") return Reducer::Sum;
        if (name == "min") return Reducer::Min;
        if (name == "max") return Reducer::Max;
        if (name == "any") return Reducer::Any;
        if (name == "all") return Reducer::All;
        if (name == "first") return Reducer::First;
        if (name == "keyed") return Reducer::Keyed;
        return Reducer::None;
    }
    // The content of a quoted string token names an element kind, optionally `@stride`.
    bool bufferKindLiteral(Range token) const
    {
        if (token.end - token.begin < 3) return false;
        std::string_view text = source.substr(token.begin + 1, token.end - token.begin - 2);
        static constexpr std::string_view kinds[] = {"u8", "i8", "u16", "i16", "u32", "i32", "f32", "f64"};
        const size_t at = text.find('@');
        const std::string_view kind = text.substr(0, at);
        if (std::find(std::begin(kinds), std::end(kinds), kind) == std::end(kinds)) return false;
        if (at == std::string_view::npos) return true;
        // `kind@stride` or `kind@stride+offset`: digits only, the field inside the stride.
        const std::string_view rest = text.substr(at + 1);
        const size_t plus = rest.find('+');
        const std::string_view stride = rest.substr(0, plus);
        const std::string_view offset = plus == std::string_view::npos ? std::string_view() : rest.substr(plus + 1);
        const auto digits = [](std::string_view digits) {
            if (digits.empty() || digits.size() > 9) return false;
            for (const char c : digits)
                if (!std::isdigit(static_cast<unsigned char>(c))) return false;
            return true;
        };
        if (!digits(stride) || (plus != std::string_view::npos && !digits(offset))) return false;
        const size_t size = kind == "u8" || kind == "i8" ? 1 : kind == "u16" || kind == "i16" ? 2 : kind == "f64" ? 8 : 4;
        const size_t strideBytes = std::stoul(std::string(stride));
        const size_t offsetBytes = offset.empty() ? 0 : std::stoul(std::string(offset));
        return strideBytes >= size && offsetBytes + size <= strideBytes;
    }
    bool arrow(size_t i) const
    {
        return type(i) == '=' && type(i + 1) == '>' && tokens[i].range.end == tokens[i + 1].range.begin;
    }
    bool limit(size_t i, size_t depth)
    {
        if (depth < maxDepth) return false;
        error(point(i), "surface nesting limit exceeded (128)");
        stopped = true;
        return true;
    }
    bool isPostfix(const Token& previous, const Token& before) const
    {
        const int t = previous.type;
        if (t == '>') return before.type == '>' && before.range.end == previous.range.begin;
        return t == T::Name || t == T::Number || t == T::QuotedString || t == T::RawString ||
            t == T::InterpStringSimple || t == T::InterpStringEnd || t == T::ReservedNil ||
            t == T::ReservedTrue || t == T::ReservedFalse || t == ')' || t == ']' || t == '}';
    }
    // Whether the name at code token `at` begins a statement that the one before it would call: a
    // name right after a token that ends an expression can only begin one, and the first of a
    // function's body has none before it to end.
    bool startsStatement(size_t at)
    {
        return at > 0 && isPostfix(tokens[at - 1], at > 1 ? tokens[at - 2] : Token{T::Eof, {0, 0}}) && !opensFunctionBody(at);
    }
    // The ')' that closes each function's parameter list, in source order, found once.
    std::vector<size_t> headerCloses;
    bool headersIndexed = false;
    void indexHeaders()
    {
        if (headersIndexed) return;
        headersIndexed = true;
        const std::vector<Token>& all = codeTokens();
        if (anyClose.size() != all.size())
            indexPartners();
        for (size_t i = 0; i < all.size(); ++i)
        {
            if (all[i].type != T::ReservedFunction) continue;
            size_t at = i + 1;
            if (typeIn(all, at) == T::Name)
            {
                ++at;
                while ((typeIn(all, at) == '.' || typeIn(all, at) == ':') && typeIn(all, at + 1) == T::Name)
                    at += 2;
            }
            if (typeIn(all, at) == '<' && (at = skipAngles(all, at)) == SIZE_MAX) continue;
            if (typeIn(all, at) == '(' && anyClose[at] != SIZE_MAX) headerCloses.push_back(anyClose[at]);
        }
        std::sort(headerCloses.begin(), headerCloses.end());
    }
    // Whether the statement that starts at code token `at`, after a token that could end an
    // expression, is the first of a function's body. Luau has no empty statement, so no ';' may
    // stand before it, and it needs none: a parameter list or a return type is not called. A
    // body opens right after the parameter list or after the return type, and where a type ends
    // is Luau's parser's decision: the tokens between the ':' and the statement are the return
    // type exactly when a function declared with them parses with an empty body.
    bool opensFunctionBody(size_t at)
    {
        indexHeaders();
        const std::vector<Token>& all = tokens;
        // The last parameter list that closes before the statement.
        const auto after = std::lower_bound(headerCloses.begin(), headerCloses.end(), at);
        if (after == headerCloses.begin()) return false;
        const size_t close = *(after - 1);
        if (close + 1 == at) return true;
        if (typeIn(all, close + 1) != ':' || close + 2 >= at) return false;
        // No type holds a statement keyword, an assignment or a ';' outside its brackets: one
        // before the statement means the body began earlier, and no parse is spent finding out.
        for (size_t i = close + 2; i < at; ++i)
        {
            const int t = all[i].type;
            if (t == '=' || keywordStop(t)) return false;
            if ((t == '(' || t == '[' || t == '{') && anyClose[i] != SIZE_MAX && anyClose[i] < at) i = anyClose[i];
        }
        const Range type{all[close + 2].range.begin, all[at - 1].range.end};
        if (++prefixCalls > maxPrefixCalls || type.end - type.begin > maxPrefixBytes - prefixBytes)
        {
            error({type.end, type.end}, prefixLimitMessage());
            stopped = true;
            return false;
        }
        prefixBytes += type.end - type.begin;
        std::string declaration = "local function f(): ";
        declaration += source.substr(type.begin, type.end - type.begin);
        declaration += "\nend";
        Luau::Allocator allocator;
        const Luau::ParseResult parsed = Luau::Parser::parse(declaration.data(), declaration.size(), names, allocator);
        if (!parsed.root || !parsed.errors.empty() || parsed.root->body.size != 1) return false;
        const Luau::AstStatLocalFunction* declared = parsed.root->body.data[0]->as<Luau::AstStatLocalFunction>();
        return declared && declared->func->body->body.size == 0;
    }
    // Linear shape hints, not an expression parser. A failed prefix may still
    // precede an ordinary conditional; then/else at the same delimiter level
    // distinguish it from a damaged expression followed by a filter. Nested
    // delimiters/comprehensions have separate scopes, so their keywords cannot
    // lend a conditional shape to an enclosing filter.
    void prepareConditionalShapes()
    {
        struct Pending { size_t index; bool thenSeen; };
        struct Scope { int closer; std::vector<Pending> pending; std::vector<size_t> awaitingThen; };
        std::vector<Scope> scopes(1);
        conditionalShapes.resize(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i)
        {
            const int t = type(i);
            int close = 0;
            if (t == '(') close = ')';
            if (t == '[') close = ']';
            if (t == '{') close = '}';
            if (t == T::InterpStringBegin) close = T::InterpStringEnd;
            if (close) scopes.push_back({close, {}, {}});
            else if (scopes.size() > 1 && t == scopes.back().closer) scopes.pop_back();
            else if (arrow(i) || t == ';' || t == T::Eof || t == ')' || t == ']' || t == '}' ||
                t == T::InterpStringMid || t == T::InterpStringEnd)
            {
                scopes.back().pending.clear();
                scopes.back().awaitingThen.clear();
            }
            else if (t == T::ReservedIf)
            {
                scopes.back().awaitingThen.push_back(scopes.back().pending.size());
                scopes.back().pending.push_back({i, false});
            }
            else if (t == T::ReservedThen && !scopes.back().awaitingThen.empty())
            {
                scopes.back().pending[scopes.back().awaitingThen.back()].thenSeen = true;
                scopes.back().awaitingThen.pop_back();
            }
            else if (t == T::ReservedElse)
            {
                // A conservative hint is enough; Luau still owns validity.
                // Mark enclosing then-arms too, including an outer conditional
                // whose branch contains a nested conditional/function literal.
                while (!scopes.back().pending.empty() && scopes.back().pending.back().thenSeen)
                {
                    conditionalShapes[scopes.back().pending.back().index] = 1;
                    scopes.back().pending.pop_back();
                }
            }
        }
    }

    std::string prefixLimitMessage() const
    {
        return "surface expression prefix work limit exceeded (" + std::to_string(maxPrefixCalls) + " calls / " +
            std::to_string(maxPrefixBytes) + " bytes)";
    }

    bool validPrefix(Range r)
    {
        if (r.empty()) return false;
        if (++prefixCalls > maxPrefixCalls || r.end - r.begin > maxPrefixBytes - prefixBytes)
        {
            error({r.end, r.end}, prefixLimitMessage());
            stopped = true;
            return false;
        }
        prefixBytes += r.end - r.begin;
        std::string text(source.substr(r.begin, r.end - r.begin));
        // A record pattern of a declaration or parameter inside the prefix (in a function
        // literal) validates as the one name it lowers to.
        const auto mask = [&](Range pattern) {
            if (pattern.begin < r.begin || pattern.end > r.end || pattern.empty()) return;
            for (size_t j = pattern.begin - r.begin; j < pattern.end - r.begin; ++j)
                if (text[j] != '\n' && text[j] != '\r') text[j] = ' ';
            text[pattern.begin - r.begin] = '_';
        };
        // Both lists are in source order (scanPatterns fills them in one forward pass), so only
        // those starting inside the prefix are looked at.
        const auto maskWithin = [&](const auto& list) {
            auto at = std::lower_bound(list.begin(), list.end(), r.begin,
                [](const auto& item, size_t offset) { return item.pattern.range.begin < offset; });
            for (; at != list.end() && at->pattern.range.begin < r.end; ++at) mask(at->pattern.range);
        };
        maskWithin(document.locals);
        maskWithin(document.parameters);
        // Opaque placeholders ONLY for stock validation, never returned source.
        auto it = std::lower_bound(document.comprehensions.begin(), document.comprehensions.end(), r.begin,
            [](const Comprehension& c, size_t offset) { return c.open.begin < offset; });
        size_t covered = r.begin;
        for (; it != document.comprehensions.end() && it->open.begin < r.end; ++it)
        {
            if (it->range.begin < covered || it->range.end > r.end || it->range.end - it->range.begin < 3) continue;
            // A JSL reducer consumer has no stock-Luau expression spelling. Hide
            // it together with its comprehension ONLY in validation; otherwise
            // `sum <trivia> nil` would reject a valid enclosing clause prefix.
            const size_t originalBegin = !it->sinkPrefix.empty() && it->sinkPrefix.begin >= r.begin ? it->sinkPrefix.begin
                : !it->reducerPrefix.empty() && it->reducerPrefix.begin >= r.begin                      ? it->reducerPrefix.begin
                                                                                                         : it->range.begin;
            const size_t begin = originalBegin - r.begin, end = it->range.end - r.begin;
            for (size_t j = begin; j < end; ++j)
                if (text[j] != '\n' && text[j] != '\r') text[j] = ' ';
            text.replace(begin, 3, "nil");
            covered = it->range.end;
        }
        // What a construct is masked by holds its place; what that stands for is what Luau reads.
        if (given)
        {
            for (const Rewrite& mask : *given)
            {
                std::string stands;
                for (const Part& part : mask.parts) stands += part.kind == Part::Stem ? "_" + part.text : part.text;
                masks.emplace_back(mask.range, std::move(stands));
            }
            std::sort(masks.begin(), masks.end(), [](const auto& a, const auto& b) { return a.first.begin < b.first.begin; });
            given = nullptr;
        }
        auto found = std::lower_bound(masks.begin(), masks.end(), r.begin, [](const auto& mask, size_t at) { return mask.first.begin < at; });
        if (found != masks.end() && found->first.begin < r.end)
        {
            std::string read;
            read.reserve(text.size() + text.size() / 4);
            size_t from = r.begin;
            for (; found != masks.end() && found->first.begin < r.end; ++found)
            {
                const Range range = found->first;
                if (range.empty() || range.begin < from || range.end > r.end ||
                    source.compare(range.begin, range.end - range.begin, text, range.begin - r.begin, range.end - range.begin))
                    continue;
                read.append(text, from - r.begin, range.begin - from);
                read += found->second;
                from = range.end;
            }
            read.append(text, from - r.begin, std::string::npos);
            text = std::move(read);
        }
        while (!text.empty() && Luau::isSpace(text.back())) text.pop_back();
        Luau::Allocator allocator;
        const auto parsed = Luau::Parser::parseExpr(text.data(), text.size(), names, allocator);
        if (!parsed.root || !parsed.errors.empty()) return false;
        // parseExpr's EOF check advances once; requiring the AST to reach the
        // final token also rejects a single unconsumed trailing token.
        Luau::Position end{0, 0};
        for (char ch : text)
            if (ch == '\n') { ++end.line; end.column = 0; }
            else ++end.column;
        return parsed.root->location.end == end;
    }
    // Delimiters shield nested syntax; Luau owns expression grammar. Prefix
    // Checks occur at potential separators, statement recovery points, and
    // function-end candidates (which establish where separator shielding ends).
    Range expression(size_t& i, size_t depth, bool projection, std::string& suffix)
    {
        const size_t start = i;
        suffix.clear();
        size_t end = point(i).begin;
        std::vector<int> closers;
        size_t braces = 0; // The `}` on `closers`: a `;` is a table's separator only inside one.
        bool functionSeen = false;
        size_t functionStart = i;
        while (!stopped && type(i) != T::Eof)
        {
            const int t = type(i);
            if (isComprehension(i))
            {
                comprehension(i, depth + 1);
                end = i > start ? tokens[i - 1].range.end : end;
                continue;
            }
            // No ordinary expression can own =>, even with unmatched opening
            // delimiters. Genuine nested comprehensions consumed theirs above;
            // strings/comments are opaque lexer tokens, not character scans.
            if (arrow(i)) break;
            // Statement fences cannot belong to an ordinary parenthesized
            // expression. Only function bodies (and table-field semicolons)
            // own these tokens; an unmatched '(' must not swallow the file.
            if (!functionSeen && (t == T::ReservedLocal || t == T::ReservedReturn ||
                (t == ';' && braces == 0))) break;
            const bool separator = !projection && (t == T::ReservedFor || t == T::ReservedIf);
            const bool sync = t == T::ReservedLocal || t == T::ReservedReturn || t == ';' || t == ',';
            if (closers.empty())
            {
                if (t == ']' || t == ')' || t == '}' || t == T::InterpStringMid || t == T::InterpStringEnd) break;

                // Unlike 'if', 'for' cannot start an ordinary expression. Even
                // a malformed prefix (xs.) must not hide the next generator.
                // Function bodies remain protected by stock prefix validation.
                if (!projection && t == T::ReservedFor && !functionSeen) break;
                if (separator && ((i == start && t != T::ReservedIf) ||
                    (i != start && validPrefix({tokens[start].range.begin, end})))) break;
                if (!projection && t == T::ReservedIf && i != start && !functionSeen &&
                    !conditionalShapes[i]) break;
                // A complete prefix proves local/return/semicolon/comma is outside
                // a function literal; its body isn't a comprehension clause.
                if (sync && (!functionSeen || validPrefix({tokens[start].range.begin, end}))) break;
            }
            if (stopped) break;
            if (t == T::ReservedFunction && !functionSeen)
            {
                functionSeen = true;
                functionStart = i;
            }
            int close = 0;
            if (t == '(') close = ')';
            if (t == '[') close = ']';
            if (t == '{') close = '}';
            if (t == T::InterpStringBegin) close = T::InterpStringEnd;
            // Delimiters inside a clause are tracked on this vector, not the C stack, so only
            // comprehension nesting counts toward the limit; Luau's own parser bounds the rest.
            if (close)
            {
                closers.push_back(close);
                braces += close == '}';
            }
            else if (t == ')' || t == ']' || t == '}' || t == T::InterpStringEnd)
            {
                if (closers.empty() || closers.back() != t) break;
                closers.pop_back();
                braces -= t == '}';
            }
            end = tokens[i++].range.end;
            // Validate the literal itself, not the whole surrounding prefix:
            // malformed syntax AFTER a completed literal must not continue
            // shielding a subsequent generator or parent comma. Inner block
            // and nested-function ends fail this check until the outer end.
            if (functionSeen && t == T::ReservedEnd &&
                validPrefix({tokens[functionStart].range.begin, end})) functionSeen = false;
        }
        for (auto closer = closers.rbegin(); closer != closers.rend(); ++closer)
        {
            if (*closer == ')' || *closer == ']' || *closer == '}')
            {
                suffix += char(*closer);
                error(point(i), std::string("expected '") + char(*closer) + "' to close expression delimiter");
            }
            else error(point(i), "expected end of interpolated string");
        }
        return i == start ? point(i) : Range{tokens[start].range.begin, end};
    }
    void recognizeRange(size_t begin, size_t end, Clause& clause)
    {
        if (end < begin + 5 || type(begin) != T::Name || type(begin + 1) != '(' || type(end - 1) != ')' ||
            source.substr(tokens[begin].range.begin, tokens[begin].range.end - tokens[begin].range.begin) != "range")
            return;
        std::vector<Range> arguments;
        size_t start = begin + 2;
        int depth = 1;
        for (size_t at = start; at + 1 < end; ++at)
        {
            const int token = type(at);
            if (token == '(' || token == '[' || token == '{') ++depth;
            else if (token == ')' || token == ']' || token == '}') --depth;
            if (token == ',' && depth == 1)
            {
                if (at == start) return;
                arguments.push_back({tokens[start].range.begin, tokens[at - 1].range.end});
                start = at + 1;
            }
        }
        if (start >= end - 1) return;
        arguments.push_back({tokens[start].range.begin, tokens[end - 2].range.end});
        if (arguments.size() == 2 || arguments.size() == 3)
            clause.rangeArguments = std::move(arguments);
        else
            error(clause.expression, "JSL range generator expects two or three arguments");
    }
    void recognizeEnumerate(size_t begin, size_t end, Clause& clause)
    {
        if (end < begin + 4 || type(begin) != T::Name || type(begin + 1) != '(' || type(end - 1) != ')' ||
            source.substr(tokens[begin].range.begin, tokens[begin].range.end - tokens[begin].range.begin) != "enumerate")
            return;
        int depth = 1;
        for (size_t at = begin + 2; at + 1 < end; ++at)
        {
            const int token = type(at);
            if (token == '(' || token == '[' || token == '{') ++depth;
            else if (token == ')' || token == ']' || token == '}') --depth;
            if (token == ',' && depth == 1)
            {
                error(clause.expression, "JSL enumerate generator expects one argument");
                return;
            }
        }
        if (begin + 2 == end - 1)
            error(clause.expression, "JSL enumerate generator expects one argument");
        else
            clause.enumerateArgument = {tokens[begin + 2].range.begin, tokens[end - 2].range.end};
    }
    void recognizeZip(size_t begin, size_t end, Clause& clause)
    {
        if (end < begin + 4 || type(begin) != T::Name || type(begin + 1) != '(' || type(end - 1) != ')')
            return;
        const auto name = source.substr(tokens[begin].range.begin, tokens[begin].range.end - tokens[begin].range.begin);
        if (name != "zipShortest" && name != "zipStrict") return;
        std::vector<Range> arguments;
        size_t start = begin + 2;
        int depth = 1;
        for (size_t at = start; at + 1 < end; ++at)
        {
            const int token = type(at);
            if (token == '(' || token == '[' || token == '{') ++depth;
            else if (token == ')' || token == ']' || token == '}') --depth;
            if (token == ',' && depth == 1)
            {
                if (at == start) return;
                arguments.push_back({tokens[start].range.begin, tokens[at - 1].range.end});
                start = at + 1;
            }
        }
        if (start >= end - 1) return;
        arguments.push_back({tokens[start].range.begin, tokens[end - 2].range.end});
        if (arguments.size() < 2)
        {
            error(clause.expression, "JSL zip generator expects at least two arguments");
            return;
        }
        clause.zipArguments = std::move(arguments);
        clause.zipStrict = name == "zipStrict";
    }
    void recognizeSlice(size_t begin, size_t end, Clause& clause)
    {
        if (end <= begin || type(end - 1) != ']') return;
        size_t open = end - 1;
        int depth = 0;
        for (;;)
        {
            const int token = type(open);
            if (token == ']') ++depth;
            else if (token == '[' && --depth == 0) break;
            if (open == begin) return;
            --open;
        }
        if (open == begin) return;
        size_t colon = 0;
        int nested = 0;
        for (size_t at = open + 1; at + 1 < end; ++at)
        {
            const int token = type(at);
            if (token == '(' || token == '[' || token == '{') ++nested;
            else if (token == ')' || token == ']' || token == '}') --nested;
            else if (token == ':' && nested == 0)
            {
                if (colon) return;
                colon = at;
            }
        }
        if (!colon) return;
        // An optional `, "kind"` after the last bound makes the slice typed.
        size_t comma = 0;
        nested = 0;
        for (size_t at = colon + 1; at + 1 < end; ++at)
        {
            const int token = type(at);
            if (token == '(' || token == '[' || token == '{') ++nested;
            else if (token == ')' || token == ']' || token == '}') --nested;
            else if (token == ',' && nested == 0 && !comma) comma = at;
        }
        const size_t lastEnd = comma ? comma - 1 : end - 2; // Last token of the last bound.
        clause.sliceSource = {tokens[begin].range.begin, tokens[open - 1].range.end};
        const bool missingFirst = colon == open + 1;
        const bool missingLast = colon == lastEnd;
        clause.sliceFirst = missingFirst ? point(colon) : Range{tokens[open + 1].range.begin, tokens[colon - 1].range.end};
        clause.sliceLast = missingLast ? Range{tokens[colon].range.end, tokens[colon].range.end}
                                       : Range{tokens[colon + 1].range.begin, tokens[lastEnd].range.end};
        if (missingFirst) error(clause.sliceFirst, "expected slice first bound before ':'");
        if (missingLast) error(clause.sliceLast, "expected slice last bound after ':'");
        if (comma)
        {
            if (comma + 1 == end - 2 && type(comma + 1) == T::QuotedString && bufferKindLiteral(tokens[comma + 1].range))
                clause.sliceKind = tokens[comma + 1].range;
            else
                error(comma + 1 < end - 1 ? Range{tokens[comma + 1].range.begin, tokens[end - 2].range.end} : point(comma),
                    "slice element kind must be a string literal naming an element kind, e.g. \"f32\" or \"f32@16\"");
        }
    }

    void comprehension(size_t& i, size_t depth)
    {
        if (limit(i, depth)) return;
        const size_t index = document.comprehensions.size();
        document.comprehensions.emplace_back(); // Parent before children.
        Comprehension c;
        c.lengthPrefix = point(i);
        if (i > 0 && type(i - 1) == '#') c.lengthPrefix = tokens[i - 1].range;
        c.reducerPrefix = point(i);
        if (i > 0 && (c.reducer = reducerOf(tokens[i - 1], i > 1 ? type(i - 2) : T::Eof)) != Reducer::None)
        {
            c.reducerPrefix = tokens[i - 1].range;
            c.statement = startsStatement(i - 1);
        }
        c.sinkPrefix = point(i);
        c.sinkDestination = point(i);
        if (i > 0 && type(i - 1) == ')')
        {
            // `into(...)` ends at the token before the opener: find its `(` and the Name before.
            size_t open = i - 1;
            int nested = 0;
            for (;; --open)
            {
                if (type(open) == ')') ++nested;
                else if (type(open) == '(' && --nested == 0) break;
                if (open == 0 || i - open >= maxSinkTokens) { nested = -1; break; }
            }
            if (nested == 0 && open > 0 && type(open - 1) == T::Name && (open < 2 || (type(open - 2) != '.' && type(open - 2) != ':')) &&
                source.substr(tokens[open - 1].range.begin, tokens[open - 1].range.end - tokens[open - 1].range.begin) == "into")
            {
                c.sinkPrefix = {tokens[open - 1].range.begin, tokens[i - 1].range.end};
                c.statement = startsStatement(open - 1);
                if (open + 1 < i - 1)
                {
                    // Top-level commas split `into(destination[, "kind"[, offset]])`.
                    std::vector<size_t> commas;
                    int nested = 0;
                    for (size_t at = open + 1; at < i - 1; ++at)
                    {
                        const int t = type(at);
                        if (t == '(' || t == '[' || t == '{') ++nested;
                        else if (t == ')' || t == ']' || t == '}') --nested;
                        else if (t == ',' && nested == 0) commas.push_back(at);
                    }
                    const size_t destinationEnd = commas.empty() ? i - 2 : commas[0] - 1;
                    if (destinationEnd < open + 1)
                    {
                        c.sinkDestination = point(open + 1);
                        error(c.sinkDestination, "expected sink destination inside into()");
                    }
                    else
                        c.sinkDestination = {tokens[open + 1].range.begin, tokens[destinationEnd].range.end};
                    if (commas.size() > 2)
                        error(point(commas[2]), "into() takes a destination, an optional buffer kind and an optional offset");
                    if (!commas.empty())
                    {
                        const size_t kindAt = commas[0] + 1;
                        const size_t kindEnd = commas.size() > 1 ? commas[1] - 1 : i - 2;
                        if (kindAt == kindEnd && type(kindAt) == T::QuotedString && bufferKindLiteral(tokens[kindAt].range))
                            c.sinkKind = tokens[kindAt].range;
                        else
                            error(kindAt <= kindEnd ? Range{tokens[kindAt].range.begin, tokens[kindEnd].range.end} : point(kindAt),
                                "sink buffer kind must be a string literal naming an element kind, e.g. \"f32\" or \"f32@16\"");
                        if (commas.size() > 1)
                        {
                            const size_t offsetAt = commas[1] + 1;
                            if (offsetAt <= i - 2) c.sinkOffset = {tokens[offsetAt].range.begin, tokens[i - 2].range.end};
                            else error(point(offsetAt), "expected sink buffer offset after ','");
                        }
                    }
                }
                else
                {
                    c.sinkDestination = point(i - 1);
                    error(c.sinkDestination, "expected sink destination inside into()");
                }

            }
        }
        c.postfix = c.lengthPrefix.empty() && c.reducerPrefix.empty() && c.sinkPrefix.empty() && i > 0 &&
            isPostfix(tokens[i - 1], i > 1 ? tokens[i - 2] : Token{T::Eof, {0, 0}});
        const size_t openAt = i;
        c.open = tokens[i++].range;
        // Set the opening immediately so binary search remains ordered even
        // while an ancestor record is still being constructed.
        document.comprehensions[index].open = c.open;
        const size_t errorsBefore = document.errors.size();
        if (c.postfix) error(c.open, "invalid postfix comprehension; use an explicit parenthesized collection index, e.g. values[([for ...])]");
        while (!stopped && (type(i) == T::ReservedFor || type(i) == T::ReservedIf))
        {
            Clause clause;
            clause.kind = type(i) == T::ReservedFor ? ClauseKind::Generator : ClauseKind::Filter;
            clause.keyword = tokens[i++].range;
            clause.binding = clause.in = point(i);
            if (clause.kind == ClauseKind::Generator)
            {
                // One binding slot: a name or a record pattern.
                const auto slot = [&]() {
                    Pattern pattern;
                    if (type(i) == T::Name) pattern.range = tokens[i++].range;
                    else if (type(i) == '{') pattern = recordPattern(tokens, i, depth);
                    else return false;
                    clause.bindings.push_back(pattern.range);
                    clause.patterns.push_back(std::move(pattern));
                    return true;
                };
                if (slot())
                {
                    while (type(i) == ',')
                    {
                        ++i;
                        if (!slot())
                        {
                            error(point(i), "expected generator binding name after ','");
                            break;
                        }
                    }
                    clause.binding = clause.bindings.front();
                    std::vector<Range> bound;
                    for (const Pattern& pattern : clause.patterns) patternNames(pattern, bound);
                    if (std::any_of(clause.patterns.begin(), clause.patterns.end(), [](const Pattern& p) { return p.record; }))
                        duplicates(bound);
                }
                else error(point(i), "expected generator binding name after 'for'");
                clause.in = point(i);
                // After a fatal limit nothing further is diagnosed: the limit is the one error.
                if (type(i) == T::ReservedIn) clause.in = tokens[i++].range;
                else if (!stopped) error(point(i), "expected 'in' after generator binding");
            }
            const size_t expressionBegin = i;
            clause.expression = expression(i, depth, false, clause.expressionSuffix);
            if (clause.kind == ClauseKind::Generator && clause.expressionSuffix.empty())
            {
                recognizeRange(expressionBegin, i, clause);
                recognizeEnumerate(expressionBegin, i, clause);
                recognizeZip(expressionBegin, i, clause);
                recognizeSlice(expressionBegin, i, clause);
                if (!clause.enumerateArgument.empty() && clause.bindings.size() != 2)
                    error(clause.binding, "JSL enumerate generator requires two bindings");
                else if (!clause.zipArguments.empty() && clause.bindings.size() != clause.zipArguments.size())
                    error(clause.binding, "JSL zip generator binding count must match its arguments");
                else if (clause.enumerateArgument.empty() && clause.zipArguments.empty() && clause.bindings.size() > 1)
                    error(clause.binding, "multiple generator bindings require a recognized multi-value source");
            }
            if (clause.expression.empty() && !stopped)
                error(clause.expression, clause.kind == ClauseKind::Generator ? "expected generator expression" : "expected filter expression");
            clause.range = {clause.keyword.begin, clause.expression.end};
            c.clauses.push_back(clause);
        }
        c.arrow = c.projection = point(i);
        if (!stopped && arrow(i))
        {
            c.arrow = {tokens[i].range.begin, tokens[i + 1].range.end};
            i += 2;
            const size_t keyAt = i;
            size_t keyEnd = i;
            if (c.reducer == Reducer::Keyed)
            {
                c.key = expression(i, depth, true, c.keySuffix);
                keyEnd = i;
                if (c.key.empty()) error(c.key, "expected key expression after '=>'");
                else if (type(i) == ',') ++i;
                else if (!stopped) error(point(i), "expected ',' and a value after the keyed reducer's key");
            }
            const size_t projectionAt = i;
            c.projection = c.reducer == Reducer::Keyed && type(i - 1) != ',' ? point(i) : expression(i, depth, true, c.projectionSuffix);
            if (!c.projection.empty() && c.projectionSuffix.empty())
            {
                if (strictClose.empty()) indexPartners();
                const auto numbers = numberBindings(c, openAt, i);
                c.neverNil = neverNil(projectionAt, i, numbers, 0);
                c.keyNeverNil = !c.key.empty() && c.keySuffix.empty() && neverNil(keyAt, keyEnd, numbers, 0);
            }
            if (c.projection.empty() && (c.reducer != Reducer::Keyed || type(projectionAt - 1) == ','))
                error(c.projection, c.reducer == Reducer::Keyed ? "expected value expression after the keyed reducer's key"
                                                               : "expected projection expression after '=>'");
        }
        else if (!stopped) error(c.arrow, "expected '=>' and projection expression");
        c.close = point(i);
        if (!stopped && type(i) == ']') c.close = tokens[i++].range;
        else if (!stopped) error(c.close, "expected ']' to close comprehension");
        c.range = {c.open.begin, c.close.end};
        c.complete = !c.postfix && !c.close.empty() && document.errors.size() == errorsBefore;
        if (c.complete && c.lengthPrefix.empty() && c.reducerPrefix.empty() && c.sinkPrefix.empty())
        {
            c.annotation = initializedAnnotation(openAt, i);
            // A `return` is its block's last statement, so only these can follow its one value.
            const int next = type(i);
            c.returned = openAt > 0 && type(openAt - 1) == T::ReservedReturn &&
                (next == T::ReservedEnd || next == T::ReservedElse || next == T::ReservedElseif || next == T::ReservedUntil ||
                    next == ';' || next == T::Eof);
        }
        document.comprehensions[index] = std::move(c);
    }

    // The annotation of `local name: T = [...]` when the comprehension opening at code token
    // `open` and ending before `after` is that local's whole initializer; empty otherwise. Only
    // one name may be declared, and the next token must begin a statement, not continue the
    // value (`or {}`, a cast, a call).
    Range initializedAnnotation(size_t open, size_t after)
    {
        const int next = type(after);
        if (!(next == T::Name || keywordStop(next)) || next == T::ReservedIn) return {};
        if (open < 4 || type(open - 1) != '=') return {};
        const size_t last = open - 2;
        int nested = 0;
        for (size_t k = last + 1; k-- > 0;)
        {
            const int t = type(k);
            if (t == ')' || t == ']' || t == '}' || t == '>') ++nested;
            else if (t == '(' || t == '[' || t == '{' || t == '<') --nested;
            else if (nested == 0 && t == T::ReservedLocal)
            {
                if (k + 3 > last || type(k + 1) != T::Name || type(k + 2) != ':') return {};
                return {tokens[k + 3].range.begin, tokens[last].range.end};
            }
            else if (nested == 0 && (t == ',' || t == '=' || keywordStop(t))) return {};
            if (nested < 0) return {};
        }
        return {};
    }
};
}
Document parseSurface(std::string_view source, const std::vector<Rewrite>* masks) { return Frontend(source, masks).run(); }
}
