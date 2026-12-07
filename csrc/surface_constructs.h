#pragma once

#include "source_map.h"
#include "surface_frontend.h"

#include <functional>

// The dialect's statement and operator constructs, which replace stock syntax rather than nest
// inside it. Each is masked by stock Luau of the same length (`else` by `  do`), so one text
// serves the older frontend, whose offsets stay the source's, and Luau's parser, whose tree says
// where every value, block and operand begins and ends. Nothing here decides that itself.
//
// A source is only masked when stock Luau cannot parse it, so no program that compiles as stock
// Luau can change its meaning.
namespace Luau
{
struct ParseResult;
}

namespace L3i::Surface
{
struct ElseCandidate
{
    Range local;  // The declaration's `local`.
    Range token;  // The `else`.
    Range end;    // The handler's `end`; empty when missing.
    bool pattern = false; // The declaration binds a record pattern.
};

struct Candidates
{
    std::string masked; // The source's length exactly.
    // What Luau's parse of the masked source needs beyond it: ` or ` for a `??`, whose mask has no
    // room for the spaces.
    std::vector<Rewrite> masks;
    std::vector<ElseCandidate> elses;
    std::vector<NilOperator> operators;
    std::vector<Match> matches;
    std::vector<Layout> layouts;
    std::vector<LayoutAccess> accesses;
    std::vector<Diagnostic> errors; // What is wrong with the layouts themselves.
    std::vector<size_t> brackets; // Every '[' token.
    bool empty() const { return elses.empty() && operators.empty() && matches.empty() && layouts.empty() && accesses.empty(); }
};

// Negative-only and cheap: false when no construct can appear anywhere in the text.
bool mayHaveConstructs(std::string_view source);

// Whether the source holds a construct that no stock Luau source can, so that a lowering without
// constructs need not be tried first.
bool surelyConstructs(std::string_view source);

Candidates scanConstructs(std::string_view source);

// Every comment's range, in source order.
std::vector<Range> comments(std::string_view source);

// Fills the document's constructs and the rewrites that lower them, from Luau's parse of the
// masked source's lowering (`text`, with its provenance). `calls` pairs each generated slice call
// with the slice's source range.
void locateConstructs(const Candidates& candidates, std::string_view source, const std::string& text, const std::vector<Segment>& segments,
    const std::vector<std::pair<Range, Range>>& calls, Rewrite::Policy policy, Document& document, const Fastcalls& fastcalls = {});

bool fastcallHoistsHold(const Document& document, const Luau::ParseResult& parsed, int optimizationLevel);
}
