#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace L3i::Surface
{
struct Range
{
    size_t begin = 0;
    size_t end = 0;
    bool empty() const { return begin == end; }
};

struct Diagnostic
{
    Range range;
    std::string message;
};

enum class ClauseKind { Generator, Filter };

struct PatternField;

// A binding pattern: a name, or a record pattern `{field, field: target, ...}` whose fields
// bind the same-named field of one source value (`{x}`), rename it (`{x: px}`), or bind it to a
// nested record pattern (`{position: {x, y}}`). Fields are read with ordinary Luau indexing, in
// source order, depth first. Records introduce no runtime record; names are ordinary locals.
struct Pattern
{
    // The name, or `{` through `}`; an unclosed record ends at its last consumed token. A
    // missing name is an empty range at the insertion point.
    Range range;
    bool record = false;
    Range open;  // Records: `{`.
    Range close; // Records: `}`; empty when missing.
    std::vector<PatternField> fields;
    // Records: closed, with every field and nested pattern present and well formed.
    bool complete = false;
};

struct PatternField
{
    Range range; // The key through the target.
    Range key;   // The source field name; empty when missing.
    Range colon; // Empty for the shorthand `{key}`, whose target is a name spelled like the key.
    Pattern target;
};

// A record pattern declaration, `local {...}[: Type] = value`: one pattern and one value. The
// value's first value is destructured, exactly as `local holder[: Type] = value` would bind it.
struct LocalPattern
{
    Range exportName; // The name `export` right before it, a keyword or an ordinary name; empty without one.
    Range exported;   // The same once Luau's parse says it is the keyword: filled by lowering.
    Range keyword;    // `local`
    Pattern pattern;
    Range colon;  // The whole-pattern annotation's ':'; empty without an annotation.
    Range equals; // '='; empty when missing.
    // Filled by lowering from Luau's own parse of the declaration: where the value ends, and so
    // where the field reads go. SIZE_MAX until known (or when the declaration did not parse).
    size_t extract = SIZE_MAX;
    // The value is a whole buffer layout: its rewrites bind the names, with no field reads.
    bool layout = false;
};

// A record pattern parameter of a function: the argument in that position is destructured on
// entry, before the body, in parameter order. The function's public type is unchanged.
struct ParameterPattern
{
    Range function;       // The declaring function's `function` keyword.
    size_t parameter = 0; // Zero-based position in the parameter list.
    Pattern pattern;
    Range colon; // The parameter annotation's ':'; empty without one.
    // Filled by lowering: the function body's first offset. SIZE_MAX until known.
    size_t extract = SIZE_MAX;
};

// The JSL reducer consuming a comprehension: `sum`, `min`, `max` accumulate every accepted
// projection; `any`, `all` and `first` are language-level short-circuit reducers; `keyed` builds
// a table from a key and a value.
enum class Reducer { None, Sum, Min, Max, Any, All, First, Keyed };

struct Clause
{
    ClauseKind kind = ClauseKind::Generator;
    Range range;
    Range keyword;
    // Ordered source bindings. Empty when missing; never contains invented identifiers.
    // Ordinary and range generators have one binding; enumerate has exactly two. A binding slot
    // may be a record pattern; its range is then the pattern's.
    std::vector<Range> bindings;
    Range binding; // First binding, retained as the compatibility/tooling shorthand.
    // One pattern per binding slot, parallel to `bindings`: a name or a record pattern.
    std::vector<Pattern> patterns;
    Range in;
    Range expression;
    // Direct JSL range(first, last[, step]) generator arguments. Empty for
    // ordinary source expressions; each range excludes commas and parentheses.
    std::vector<Range> rangeArguments;
    // Direct JSL enumerate(source) generator argument. Empty for ordinary
    // source expressions. The range excludes the call parentheses.
    Range enumerateArgument;
    // Direct JSL zipShortest/zipStrict generator arguments. Empty for other sources.
    std::vector<Range> zipArguments;
    bool zipStrict = false;
    // Direct dense-table slice source `source[first:last]`, with inclusive,
    // 1-based bounds. Empty for ordinary sources.
    Range sliceSource;
    Range sliceFirst;
    Range sliceLast;
    // A typed slice `source[first:last, "kind"]`: the kind string literal (quotes included; a
    // kind or `kind@stride` layout). The source must then be a buffer read as that layout.
    Range sliceKind;
    // Recovery-only unmatched ordinary delimiters, closed at the original fence.
    // Not part of expression's source range; strict consumers reject recovery.
    std::string expressionSuffix;
};

struct Comprehension
{
    Range range;
    // Immediately preceding real '#' token, ignoring comment trivia. Empty
    // when absent; unary length stays separate from the comprehension range.
    Range lengthPrefix;
    // Immediately preceding code Name naming a reducer (`sum`, `min`, `max`, `any`, `all`,
    // `first`, `keyed`), ignoring trivia, unless preceded by '.' or ':'. JSL-owned reducer syntax,
    // not a lexical/global helper call. Empty when absent; the consumer is excluded from
    // the comprehension range.
    Range reducerPrefix;
    Reducer reducer = Reducer::None;
    // Immediately preceding `into(destination)`, ignoring trivia, unless `into` follows '.'
    // or ':'. JSL-owned sink syntax: the pipeline fills the destination table in place and
    // evaluates to it. Empty when absent. The destination range excludes the parentheses.
    Range sinkPrefix;
    Range sinkDestination;
    // A buffer sink, `into(buffer, "kind"[, offset])`: the kind string literal (quotes
    // included; a kind or `kind@stride` layout) and the optional byte offset expression.
    // Both empty for a table sink.
    Range sinkKind;
    Range sinkOffset;
    // A sink whose `into` follows a token that can end an expression statement, so it begins
    // a new statement; the lowered call then needs a separator from the previous statement.
    bool sinkStatement = false;
    Range open;
    Range close;
    Range arrow;
    Range projection;
    std::string projectionSuffix; // Recovery-only, like Clause::expressionSuffix.
    // The projection cannot be nil whatever metamethods exist, so compiling it needs no guard.
    bool neverNil = false;
    // `keyed[... => key, value]`: the key; the projection is then the value. Empty otherwise.
    Range key;
    std::string keySuffix;
    bool keyNeverNil = false;
    std::vector<Clause> clauses;
    bool postfix = false; // Invalid unparenthesized collection-index usage.
    bool complete = false;
    // Uses the enclosing function's `...`: the lowered call forwards them.
    bool varargs = false;
    // The type annotation of the one local this comprehension is the whole initializer of,
    // `local name: T = [...]`; empty otherwise. Analysis gives the projection T's element type
    // from it, as the loop the comprehension stands for would get from its assignment. For a
    // `return [...]`, the lowering fills it with the declared result of the function returned
    // from, which Luau's parse of a first lowering finds.
    Range annotation;
    // The whole value of a `return` statement.
    bool returned = false;
};

struct Slice
{
    Range range;
    Range source;
    Range first;
    Range last;
    Range kind; // The kind literal of a typed slice `source[first:last, "kind"]`; empty otherwise.
    bool complete = false;
    // Starts a statement right after an expression (`local f = g` then `t[1:2][1] = 5`): its
    // lowered call needs a ';' before it, or Luau would call the expression with it.
    bool statement = false;
    // Uses the enclosing function's `...`: the lowered call forwards them.
    bool varargs = false;
    // The offset of the `for` keyword when the slice is the whole source of a `for ... in`
    // header (`for _, v in xs[a:b] do`); SIZE_MAX otherwise. The lowering binds the slice to a
    // local before that `for`, because the new solver checks a function literal called as a
    // `for ... in` source against the iterator protocol rather than as the literal's result.
    size_t loop = SIZE_MAX;
};

// `local names = values else block end`: when the first name is falsy the block runs, and must
// leave the enclosing block.
struct LocalElse
{
    Range local; // `local`
    Range name;  // The first name.
    Range token; // `else`
    Range end;   // `end`; empty when missing.
};

// `a?.b`, `a?[k]`, `a?:m()`, `a ?? b` and `x ??= v`.
struct NilOperator
{
    enum Kind { Name, Index, Method, Coalesce, Assign } kind;
    Range token; // The `?`, `??` or `??=`.
};

// `match subject when patterns [if guard] then block ... [else block] end`.
struct MatchArm
{
    Range when;
    std::vector<Range> commas; // Between its patterns.
    Range guard;               // `if`; empty without one.
    Range then;                // Empty when missing.
};
struct Match
{
    Range keyword; // `match`
    std::vector<MatchArm> arms;
    Range otherwise; // `else`; empty without one.
    Range end;       // `end`; empty when missing.
};

// `layout Name = { field: kind [@ offset], ... }`. Compile-time only: what a field access needs is
// its kind and its byte offset, so a layout could also come from outside its source.
struct LayoutField
{
    Range key;
    Range kindRange;
    std::string name;
    std::string kind;
    size_t offset = 0;
};
struct Layout
{
    Range range; // `layout` through `}`.
    Range nameRange;
    std::string name;
    std::vector<LayoutField> fields;
    size_t size = 0;
};

// `[Name @ offset]` or `[Name.field @ offset]` after a buffer.
struct LayoutAccess
{
    Range bracket;
    Range name;
    Range field; // Empty for the whole layout.
    size_t layout = SIZE_MAX; // Indexes the document's layouts; SIZE_MAX when there is none.
};

// One piece of a rewrite's text: as written, after the name of the lowering's operations, after
// the generated name of the construct at `offset`, or a copy of that much source at `offset`.
struct Part
{
    enum Kind { Literal, Operation, Stem, Source } kind;
    std::string text;
    size_t offset;
};

// Luau's libraries, in the order of `src/seal.rs`'s LIBRARIES: bit `i` of Bindings::libraries is
// `libraryNames[i]`.
inline constexpr const char* libraryNames[] = {"coroutine", "table", "os", "string", "bit32", "buffer", "utf8", "math", "debug", "vector", "class"};

// What the environment a chunk runs in guarantees (`src/seal.rs`). L3i loads every chunk into a
// sealed environment: a global never changes while the chunk runs, and reading one runs no code.
// Only host initialization runs unsealed. Of Luau's libraries, `libraries` has a bit set for each
// the environment holds as a frozen table: reading a member of one runs no code and cannot fail.
// The default is a sealed environment with Luau's standard libraries (all but `class`), as a
// runtime has by default.
struct Bindings
{
    bool sealed = true;
    unsigned libraries = (1u << 10) - 1;
};

// Generated text in place of `range` (an insertion when it is empty), attributed to `anchor`.
// Insertions at one offset keep the order of their kinds.
struct Rewrite
{
    Range range;
    enum Kind { Close, Split, Open, Replace } kind;
    Range anchor;
    std::vector<Part> parts;
    // What an insertion and its partner enclose. Empty: it stands alone.
    Range span{};
    // The lowering it belongs to: types and the program may be told the same thing differently.
    enum Policy { Both, Compile, Types } policy = Both;
    // A Close after an operand nothing can call, as the 1 of `a ?? 1`: a parenthesis that follows
    // begins a statement, and would call what this closes.
    bool uncallable = false;
};

struct Document
{
    // Flat, sorted by opening offset; nested ranges retain their original offsets.
    std::vector<Comprehension> comprehensions;
    // Standalone dense-table slices, in source order. Comprehension generator
    // slices remain represented on their Clause and are excluded here.
    std::vector<Slice> slices;
    std::vector<Diagnostic> errors;
    // Record pattern declarations and parameters, each in source order. Generator patterns
    // remain on their Clause.
    std::vector<LocalPattern> locals;
    std::vector<ParameterPattern> parameters;
    // Constructs masked before this document was parsed (surface_constructs.h), and what lowers them.
    std::vector<LocalElse> localElses;
    std::vector<NilOperator> nilOperators;
    std::vector<Match> matches;
    std::vector<Layout> layouts;
    std::vector<LayoutAccess> layoutAccesses;
    std::vector<Rewrite> rewrites;
    // Original Comment/BlockComment/BrokenComment token ranges, in source order.
    // The no-surface fast path may leave this empty; stock parsing owns trivia
    // when no rewrite is needed. Resource truncation retains only lexed trivia.
    std::vector<Range> comments;
};

// Tolerant structural parse using stock Luau tokens. Ordinary expression/type checking
// belongs to Luau; strict consumers reject structural recovery before emitting bytecode.
// `masks` stand for constructs of it where Luau validates a function literal.
Document parseSurface(std::string_view source, const std::vector<Rewrite>* masks = nullptr);
}
