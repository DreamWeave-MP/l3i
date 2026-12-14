// Semantic lowering of the canonical surface document. Recognition and recovery live
// exclusively in surface_frontend.cpp; there is no legacy comprehension grammar here.
#include "surface_syntax.h"

#include "Luau/Allocator.h"
#include "Luau/Ast.h"
#include "Luau/Parser.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace L3i::Surface
{
namespace
{
// Calls `at` on each output position a site records.
template <typename F>
void positions(Range& range, const F& at)
{
    at(range.begin);
    at(range.end);
}

template <typename F>
void positions(PatternSite& site, const F& at)
{
    positions(site.holder, at);
    if (site.boundary != SIZE_MAX)
        at(site.boundary);
    for (auto* list : {&site.declarations, &site.targets, &site.reads, &site.probes})
        for (Range& range : *list)
            positions(range, at);
}

template <typename F>
void positions(std::pair<size_t, PatternSite>& entry, const F& at)
{
    positions(entry.second, at);
}

template <typename F>
void positions(ComprehensionSite& site, const F& at)
{
    for (Range* range : {&site.call, &site.projection, &site.key, &site.sink, &site.sinkOffset})
        positions(*range, at);
    for (auto& clause : site.clauses)
    {
        for (Range* range : {&clause.binding, &clause.expression, &clause.sliceSource, &clause.sliceFirst, &clause.sliceLast})
            positions(*range, at);
        for (auto* list : {&clause.bindings, &clause.rangeArguments, &clause.zipArguments})
            for (Range& range : *list)
                positions(range, at);
        for (auto& pattern : clause.patterns)
            positions(pattern, at);
    }
}

template <typename F>
void positions(SliceSite& site, const F& at)
{
    for (Range* range : {&site.call, &site.source, &site.first, &site.last})
        positions(*range, at);
}

struct Text
{
    std::string text;
    std::vector<Segment> segments;
    std::vector<ComprehensionSite> sites;
    std::vector<SliceSite> sliceSites;
    // Record pattern sites by declaration/parameter index. One pattern can contribute more than
    // one entry (its holder and its reads); the final assembly merges them.
    std::vector<std::pair<size_t, PatternSite>> localSites;
    std::vector<std::pair<size_t, PatternSite>> parameterSites;
    Range anchor;
    // Where the construct being written began: `apart` treats it as the start of the text, as a
    // construct written into a fresh Text of its own would.
    size_t floor = 0;
    // Whether the next segment begins a job's: it never merges into the one before, another's.
    bool sealed = false;

    size_t size() const { return text.size(); }
    void record(Segment segment)
    {
        if (segment.begin == segment.end)
            return;
        if (!sealed && !segments.empty())
        {
            auto& previous = segments.back();
            if (previous.end == segment.begin && previous.copied == segment.copied
                && (segment.copied ? previous.originalEnd == segment.originalBegin
                                   : previous.originalBegin == segment.originalBegin && previous.originalEnd == segment.originalEnd))
            {
                previous.end = segment.end;
                previous.originalEnd = segment.originalEnd;
                return;
            }
        }
        segments.push_back(segment);
        sealed = false;
    }
    Text& operator+=(std::string_view value)
    {
        const size_t begin = size();
        text.append(value.data(), value.size());
        record({begin, size(), anchor.begin, anchor.end, false});
        return *this;
    }
    // How many sites of each kind are recorded: where a construct written in place starts.
    struct Marks
    {
        size_t sites, slices, locals, parameters;
    };
    Marks marks() const { return {sites.size(), sliceSites.size(), localSites.size(), parameterSites.size()}; }
    // The sites recorded since `from` belong to a construct written in place from `floor`: a
    // position one never set is 0, where a construct written into a Text of its own and copied
    // in would have had it moved to where it began. Set or not, no position lies below `floor`.
    void settle(Marks from, size_t floor)
    {
        if (floor == 0)
            return;
        const auto at = [floor](size_t& position) {
            if (position == 0)
                position = floor;
        };
        for (size_t k = from.sites; k < sites.size(); ++k)
            positions(sites[k], at);
        for (size_t k = from.slices; k < sliceSites.size(); ++k)
            positions(sliceSites[k], at);
        for (size_t k = from.locals; k < localSites.size(); ++k)
            positions(localSites[k], at);
        for (size_t k = from.parameters; k < parameterSites.size(); ++k)
            positions(parameterSites[k], at);
    }
    void copy(std::string_view source, Range range)
    {
        const size_t begin = size();
        text.append(source.data() + range.begin, range.end - range.begin);
        record({begin, size(), range.begin, range.end, true});
    }
};

// A construct written straight into the Text it is part of, as if into a fresh one: its anchor
// starts empty, `apart` sees nothing before it, and the positions its sites leave unset are where
// it began, as copied in they would be; anchor and floor are given back when it is done. Writing
// in place spares a copy of the text and its sites at every level of nesting.
class Nested
{
public:
    explicit Nested(Text& out) : out(out), anchor(out.anchor), floor(out.floor), from(out.marks())
    {
        out.anchor = {};
        out.floor = out.size();
    }
    ~Nested()
    {
        out.settle(from, out.floor);
        out.anchor = anchor;
        out.floor = floor;
    }
    Nested(const Nested&) = delete;
    Nested& operator=(const Nested&) = delete;

private:
    Text& out;
    Range anchor;
    size_t floor;
    Text::Marks from;
};

class Lowerer
{
public:
    Lowerer(std::string_view source, const Document& document, bool recovery, bool fuse,
        const std::vector<Range>& bufferGenerators, bool dynamicGenerators, const std::vector<size_t>& localFilters,
        size_t nestingLimit)
        : source(source), document(document), recovery(recovery), fuse(fuse), bufferGenerators(bufferGenerators),
          dynamicGenerators(dynamicGenerators), localFilters(localFilters), nestingLimit(nestingLimit)
    {
        // Source names spelled like generated ones, found by their prefix rather than by
        // collecting every name. Names are read as before, strings and comments included: in
        // a run of name characters the one name starts at its first letter or '_' (leading
        // digits never begin a name) and runs to the end. Each run is examined once.
        const auto nameChar = [](char c) { return c == '_' || std::isalnum(static_cast<unsigned char>(c)); };
        size_t runEnd = 0;
        for (size_t at = source.find("__l3i_comp_"); at != std::string_view::npos; at = source.find("__l3i_comp_", at + 1))
        {
            if (at < runEnd) continue; // The run holding this occurrence was already examined.
            size_t begin = at;
            while (begin > 0 && nameChar(source[begin - 1])) --begin;
            runEnd = at;
            while (runEnd < source.size() && nameChar(source[runEnd])) ++runEnd;
            while (begin < at && std::isdigit(static_cast<unsigned char>(source[begin]))) ++begin;
            if (begin != at) continue;
            // A generated name is a stem, or a stem extended with '_': this spelling collides
            // with itself and with each of its prefixes that stops before an '_'.
            const std::string_view used = source.substr(at, runEnd - at);
            spelled.insert(used);
            for (size_t underscore = used.find('_', 11); underscore != std::string_view::npos; underscore = used.find('_', underscore + 1))
                spelled.insert(used.substr(0, underscore));
        }
        operations = stem(source.size());
        for (size_t k = 0; k < document.locals.size(); ++k)
        {
            const LocalPattern& local = document.locals[k];
            if (local.layout) continue;
            if (!local.exported.empty())
                edits.push_back({local.exported.begin, local.exported.end, false, false, k, true});
            edits.push_back({local.pattern.range.begin, local.pattern.range.end, false, false, k});
            if (local.extract != SIZE_MAX)
                edits.push_back({local.extract, local.extract, false, true, k});
        }
        for (size_t k = 0; k < document.parameters.size(); ++k)
        {
            const ParameterPattern& parameter = document.parameters[k];
            edits.push_back({parameter.pattern.range.begin, parameter.pattern.range.end, true, false, k});
            if (parameter.extract != SIZE_MAX)
                edits.push_back({parameter.extract, parameter.extract, true, true, k});
        }
        for (size_t k = 0; k < document.rewrites.size(); ++k)
        {
            const Rewrite& rewrite = document.rewrites[k];
            if (rewrite.policy != Rewrite::Both && (rewrite.policy == Rewrite::Compile) != dynamicGenerators) continue;
            for (const Part& part : rewrite.parts)
            {
                if (part.kind != Part::Operation) continue;
                raises = raises || part.text.rfind("_error", 0) == 0;
                usesBuffer = usesBuffer || part.text.rfind("_buffer", 0) == 0;
                usesVector = usesVector || part.text.rfind("_vector", 0) == 0;
            }
            edits.push_back({rewrite.range.begin, rewrite.range.end, false, false, k, false, 1 + int(rewrite.kind)});
        }
        // Parameters of one function share their body's insertion point and keep parameter order.
        // What closes an expression comes before the reads of a pattern it is the value of.
        const auto rank = [](const Edit& e) { return e.rewrite == 1 + Rewrite::Close ? 0 : e.rewrite ? 2 + e.rewrite : 1; };
        std::stable_sort(edits.begin(), edits.end(), [&](const Edit& a, const Edit& b) {
            return a.begin != b.begin ? a.begin < b.begin : rank(a) < rank(b);
        });
        // A sink begins at its `into`, before what its parentheses hold and its own bracket: the
        // two lists are then each other's order only without one.
        constructs.reserve(document.comprehensions.size() + document.slices.size());
        bool sinks = false;
        for (size_t k = 0; k < document.comprehensions.size(); ++k)
        {
            const Comprehension& node = document.comprehensions[k];
            sinks = sinks || !node.sinkPrefix.empty();
            constructs.push_back({node.sinkPrefix.empty() ? node.range.begin : node.sinkPrefix.begin, node.range.end, k, false});
        }
        const auto slices = constructs.size();
        for (size_t k = 0; k < document.slices.size(); ++k)
            constructs.push_back({document.slices[k].range.begin, document.slices[k].range.end, k, true});
        // At one offset, the one that ends last is around the others; but a comprehension is
        // before the slice of a broken source that begins at its bracket.
        const auto before = [&](const Construct& a, const Construct& b) {
            if (a.begin != b.begin) return a.begin < b.begin;
            const bool aBare = !a.slice && document.comprehensions[a.index].sinkPrefix.empty();
            const bool bBare = !b.slice && document.comprehensions[b.index].sinkPrefix.empty();
            return aBare != bBare ? aBare : a.end > b.end;
        };
        if (sinks)
            std::sort(constructs.begin(), constructs.end(), before);
        else if (slices && slices != constructs.size())
            std::inplace_merge(constructs.begin(), constructs.begin() + ptrdiff_t(slices), constructs.end(), before);
    }

    // The holder local of a record pattern, keyed by the record's opening brace.
    std::string holder(const Pattern& record) const { return stem(record.open.begin); }

    // The lowering. The text is written as a rope: what nests in a construct's expression is a
    // job of its own (`nest`), written after the job that holds it into the same arena, so the
    // emitter takes no stack for depth; `flatten` splices the jobs into one text.
    Text lower()
    {
        Text arena;
        write(arena);
        if (jobs.empty())
            return arena;
        jobs.front().end = ends(arena);
        for (size_t k = 1; k < jobs.size(); ++k)
        {
            depth = jobs[k].depth;
            arena.anchor = {};
            arena.sealed = true;
            const Job::Ends begin = ends(arena);
            range(arena, jobs[k].input, jobs[k].first);
            jobs[k].begin = begin;
            jobs[k].end = ends(arena);
        }
        return flatten(arena);
    }

    // Where a construct nested deeper than the frontend allows begins, if the frontend let one by.
    std::optional<size_t> tooDeep() const { return deepest; }

    void write(Text& result)
    {
        if (document.comprehensions.empty() && document.slices.empty() && !raises && !usesBuffer && !usesVector)
        {
            // Record patterns alone need no lowering-owned operations, so no prelude.
            preludeStatements = 0;
            range(result, {0, source.size()}, 0);
            return;
        }
        result.anchor = !document.comprehensions.empty() ? document.comprehensions.front().range
            : !document.slices.empty()                   ? document.slices.front().range
                                                         : document.rewrites.front().anchor;
        size_t prefix = 0;
        auto comment = document.comments.begin();
        for (;;)
        {
            while (prefix < source.size() && std::isspace(static_cast<unsigned char>(source[prefix])))
                ++prefix;
            while (comment != document.comments.end() && comment->end <= prefix)
                ++comment;
            if (comment == document.comments.end() || comment->begin != prefix)
                break;
            prefix = comment->end;
            ++comment;
        }
        result.copy(source, {0, prefix});
        result += "local " + operations + "_error = error ";
        const bool hasSlices = !document.slices.empty() ||
            std::any_of(document.comprehensions.begin(), document.comprehensions.end(), [](const Comprehension& node) {
                return std::any_of(node.clauses.begin(), node.clauses.end(),
                    [](const Clause& clause) { return !clause.sliceSource.empty(); });
            });
        const bool hasSinks = std::any_of(document.comprehensions.begin(), document.comprehensions.end(),
            [](const Comprehension& node) { return !node.sinkPrefix.empty(); });
        if (hasSlices || hasSinks)
        {
            result += "local " + operations + "_typeof = typeof ";
            ++preludeStatements;
        }
        if (hasSinks)
        {
            result += "local " + operations + "_rawequal = rawequal ";
            ++preludeStatements;
        }
        // One receiver per distinct layout the recognized pipelines read (byte slices are u8).
        std::vector<SliceLayout> layouts;
        bool data = false;
        for (size_t index = 0; dynamicGenerators && index < document.comprehensions.size(); ++index)
        {
            const Comprehension& node = document.comprehensions[index];
            const auto op = knownDataOp(node, plan(node, {}, fuse && !node.lengthPrefix.empty(), node.reducer), index);
            if (!op || op->copy) continue;
            data = true;
            if (op->consumer == Consumer::Sink) continue; // A bound call: no receiver.
            const auto layout = sliceLayout(node.clauses.front().sliceKind).value_or(SliceLayout{"u8", 1, 1});
            if (std::none_of(layouts.begin(), layouts.end(), [&](const SliceLayout& known) { return known.receiver() == layout.receiver(); }))
                layouts.push_back(layout);
        }
        if (data)
        {
            // The data plane's alias global (nil when the runtime did not install the extension)
            // and the receivers, annotated so Luau's code generator lowers the calls.
            result += "local " + operations + "_data = __l3i_data ";
            ++preludeStatements;
            for (const SliceLayout& layout : layouts)
            {
                result += "local " + operations + layout.receiver() + ": dream_data_Kind_" + layout.kind + " = if " + operations +
                    "_data then " + operations + "_data." + layout.kind + "(" +
                    (layout.stride == layout.size ? "" : std::to_string(layout.stride)) + ") else nil ";
                ++preludeStatements;
            }
        }


        const bool hasBufferSinks = std::any_of(document.comprehensions.begin(), document.comprehensions.end(),
            [](const Comprehension& node) { return !node.sinkKind.empty(); });
        const bool hasTypedSlices = std::any_of(document.comprehensions.begin(), document.comprehensions.end(), [](const Comprehension& node) {
            return std::any_of(node.clauses.begin(), node.clauses.end(), [](const Clause& clause) { return !clause.sliceKind.empty(); });
        });
        if (!document.slices.empty() || !bufferGenerators.empty() || (dynamicGenerators && !document.comprehensions.empty()) ||
            hasBufferSinks || hasTypedSlices || usesBuffer)
        {
            result += "local " + operations + "_buffer = buffer ";
            ++preludeStatements;
        }
        if (usesVector)
        {
            result += "local " + operations + "_vector = vector ";
            ++preludeStatements;
        }
        // Sized materialization is the one shape that preallocates (see Pipeline::single).
        const bool needsTable = std::any_of(document.comprehensions.begin(), document.comprehensions.end(), [&](const Comprehension& node) {
            const Pipeline pipeline = plan(node, {}, fuse && !node.lengthPrefix.empty(), node.reducer);
            return pipeline.consumer == Consumer::Materialize && pipeline.single() &&
                pipeline.stages.front().kind != SourceKind::Range;
        });
        if (needsTable)
        {
            result += "local " + operations + "_table_create = table.create ";
            ++preludeStatements;
        }
        if (!document.slices.empty())
        {
            if (!needsTable)
            {
                result += "local " + operations + "_table_create = table.create ";
                ++preludeStatements;
            }
            result += "local " + operations + "_table_move = table.move ";
            ++preludeStatements;
        }
        const size_t first = result.size();
        range(result, {prefix, source.size()}, 0);
        // The last declaration above ends in a name, which a chunk that begins with a parenthesis
        // would call: a sink, or one of the source's own.
        if (first < result.size() && result.text[first] == '(') result.text[first - 1] = ';';
    }

    size_t prelude() const { return preludeStatements; }

    // Lowers `input`, in which no construct before `constructs[k]` begins.
    void range(Text& result, Range input, size_t k)
    {
        const Nested nested(result);
        size_t copied = input.begin;
        while (k < constructs.size() && constructs[k].begin < input.end)
        {
            const Construct construct = constructs[k];
            if (construct.begin < copied || construct.end > input.end || construct.end <= construct.begin)
            {
                ++k;
                continue;
            }
            if (construct.slice)
            {
                const Slice& node = document.slices[construct.index];
                if (node.loop != SIZE_MAX && node.loop >= copied)
                {
                    // The whole source of a `for ... in` header is bound to a local just before
                    // the `for`, where the header would have evaluated it: the new solver checks
                    // a function literal called as the source against the iterator protocol, and
                    // reads a local holding its result as the table it is.
                    const std::string name = stem(node.range.begin) + "_slice_for";
                    copy(result, copied, node.loop, input);
                    const Range outer = result.anchor;
                    result.anchor = node.range;
                    result += "local " + name + " = ";
                    slice(result, k);
                    result += " ";
                    result.anchor = outer;
                    // Past the `for`: what ends right before it was written above.
                    result.copy(source, {node.loop, node.loop + 3});
                    copy(result, node.loop + 3, node.range.begin, input, node.range);
                    result.anchor = node.range;
                    apart(result, name.front()); // `in(xs)[1:2]do` needs no space on either side.
                    result += name;
                    if (node.range.end < source.size() && source[node.range.end] == 'd') result += " ";
                    result.anchor = outer;
                }
                else
                {
                    copy(result, copied, node.range.begin, input, node.range);
                    slice(result, k);
                }
            }
            else
            {
                const Comprehension& node = document.comprehensions[construct.index];
                const bool count = fuse && !node.lengthPrefix.empty() && node.lengthPrefix.begin >= copied;
                const Reducer reducer = !node.reducerPrefix.empty() && node.reducerPrefix.begin >= copied ? node.reducer : Reducer::None;
                const size_t begin = !node.sinkPrefix.empty() ? node.sinkPrefix.begin
                    : reducer != Reducer::None                ? node.reducerPrefix.begin
                    : count                                   ? node.lengthPrefix.begin
                                                              : node.range.begin;
                copy(result, copied, begin, input, {begin, node.range.end});
                comprehension(result, k, count, reducer);
            }
            copied = construct.end;
            k = firstFrom(k + 1, copied);
        }
        copy(result, copied, input.end, input);
    }

    // Copies source[from, to) and lowers the record pattern edits inside it. Comprehension and
    // slice ranges are never copied here, so an edit inside one is lowered by its own recursion.
    // `input` is what is being lowered and `nested` the comprehension or slice that follows: an
    // insertion that encloses part of one only is that one's, though they share an offset.
    void copy(Text& out, size_t from, size_t to, Range input, Range nested = {})
    {
        const auto inside = [](Range inner, Range outer) { return inner.begin >= outer.begin && inner.end <= outer.end; };
        auto it = std::lower_bound(edits.begin(), edits.end(), from, [](const Edit& edit, size_t at) { return edit.begin < at; });
        for (; it != edits.end() && it->end <= to; ++it)
        {
            // Reads where an expression begins end the statement before it: they are not inside.
            if (it->extract && it->begin == input.begin) continue;
            if (it->rewrite)
            {
                const Range span = document.rewrites[it->index].span;
                if (!span.empty() && (!inside(span, input) ||
                        (!nested.empty() && inside(span, nested) && span.end - span.begin < nested.end - nested.begin)))
                    continue;
            }
            // In a source that does not parse, one may begin inside another.
            if (it->begin < from && it->begin != it->end) continue;
            if (it->begin > from) out.copy(source, {from, it->begin});
            edit(out, *it);
            from = std::max(from, it->end);
            if (it->rewrite && document.rewrites[it->index].uncallable && endsStatement(it))
            {
                const Range outer = out.anchor;
                out.anchor = {it->end, it->end};
                out += ";";
                out.anchor = outer;
            }
        }
        out.copy(source, {from, to});
    }

private:
    std::string_view source;
    const Document& document;
    bool recovery;
    bool fuse;
    // The generated names a source spelling collides with; each '_' in the source adds at most
    // one, so a stem is checked in constant time however many such spellings there are.
    std::unordered_set<std::string_view> spelled;
    std::string operations;

    // Record patterns of declarations and parameters, lowered where the copy of the source
    // reaches them: the pattern becomes its holder name, and the field reads are inserted where
    // Luau's own parse put the end of the value or the start of the body.
    struct Edit
    {
        size_t begin = 0;
        size_t end = 0;
        bool parameter = false; // Indexes document.parameters, else document.locals.
        bool extract = false;   // Inserts the field reads, else replaces the pattern by its holder.
        size_t index = 0;
        bool unexport = false; // Drops a declaration's `export`: its names are exported, not its holder.
        int rewrite = 0;       // Indexes document.rewrites, when not 0.
    };
    std::vector<Edit> edits;
    // Where the code that is at or after `at` begins.
    size_t code(size_t at) const
    {
        const auto skip = [&] {
            while (at < source.size() && std::isspace(static_cast<unsigned char>(source[at]))) ++at;
        };
        skip();
        if (at < source.size() && source[at] == '-')
            for (auto comment = std::lower_bound(document.comments.begin(), document.comments.end(), at,
                     [](Range comment, size_t begin) { return comment.begin < begin; });
                 comment != document.comments.end() && comment->begin == at; ++comment)
            {
                at = comment->end;
                skip();
            }
        return at;
    }
    // Whether a statement follows `closer`, the last thing written where it stands, that begins
    // with a parenthesis or is written as one that does not separate itself; a pattern's reads
    // end their own statement.
    bool endsStatement(std::vector<Edit>::const_iterator closer) const
    {
        const auto next = closer + 1;
        if (next != edits.end() && next->begin == closer->end && (next->rewrite == closer->rewrite || writesReads(*next))) return false;
        const size_t at = code(closer->end);
        if (at >= source.size()) return false;
        if (source[at] == '(') return true;
        auto construct = std::lower_bound(constructs.begin(), constructs.end(), at,
            [](const Construct& construct, size_t begin) { return construct.begin < begin; });
        if (construct == constructs.end()) return false;
        if (construct->slice) return construct->begin == at && !document.slices[construct->index].statement;
        const Comprehension& node = document.comprehensions[construct->index];
        const bool starts = construct->begin == at || (!node.reducerPrefix.empty() && node.reducerPrefix.begin == at);
        return starts && !node.statement;
    }
    // A pattern without fields has none to write.
    bool writesReads(const Edit& edit) const
    {
        return edit.extract && (recovery || edit.parameter || !document.locals[edit.index].pattern.fields.empty());
    }
    // Ends the statement before construct `k`, which begins one at `begin`: Luau would call its
    // result. A pattern's reads already did, or the slice around `k` that begins there too, as
    // both of `t[1:2][1:1]` do; and Luau has no empty statement.
    void separate(Text& out, size_t begin, size_t k) const
    {
        const auto first = std::lower_bound(constructs.begin(), constructs.begin() + ptrdiff_t(k), begin,
            [](const Construct& construct, size_t at) { return construct.begin < at; });
        if (first != constructs.begin() + ptrdiff_t(k) && first->begin == begin) return;
        for (auto it = std::upper_bound(edits.begin(), edits.end(), begin, [](size_t at, const Edit& edit) { return at < edit.begin; });
             it != edits.begin();)
        {
            --it;
            if (code(it->end) != begin) break;
            if (writesReads(*it)) return;
        }
        out += ";";
    }
    // What the rewrites need of the prelude.
    bool raises = false;
    bool usesBuffer = false;
    bool usesVector = false;
    // A comprehension or a slice by all the source it replaces, in source order: what one holds
    // follows it.
    struct Construct
    {
        size_t begin, end;
        size_t index; // Into document.slices or document.comprehensions.
        bool slice;
    };
    std::vector<Construct> constructs;
    size_t current = 0; // The one being written: what it holds comes after it.
    size_t preludeStatements = 1;
    const std::vector<Range>& bufferGenerators;
    bool dynamicGenerators;
    const std::vector<size_t>& localFilters;
    size_t nestingLimit;

public:
    std::vector<size_t> pendingLocalFilters, assumedLocalFilters;
    std::unordered_set<std::string_view> declaredNames;
    bool declaredNamesKnown = false;

    // Whether the source may declare a local called `name`: some occurrence follows `local`,
    // `const`, `for`, `function`, a comma or an opening bracket. A guess the compiler checks.
    bool maybeDeclared(std::string_view name)
    {
        if (!declaredNamesKnown)
        {
            declaredNamesKnown = true;
            bool declares = false;
            for (size_t at = 0; at < source.size();)
            {
                const auto word = [&](size_t i) { return std::isalnum(static_cast<unsigned char>(source[i])) || source[i] == '_'; };
                if (!word(at))
                {
                    if (!std::isspace(static_cast<unsigned char>(source[at]))) declares = source[at] == ',' || source[at] == '(' || source[at] == '{';
                    ++at;
                    continue;
                }
                const size_t begin = at;
                while (at < source.size() && word(at)) ++at;
                const std::string_view text = std::string_view(source).substr(begin, at - begin);
                if (text == "local" || text == "const" || text == "for" || text == "function") declares = true;
                else
                {
                    if (declares) declaredNames.insert(text);
                    declares = false;
                }
            }
        }
        return declaredNames.count(name) != 0;
    }

private:

    bool bufferGenerator(Range sourceRange) const
    {
        return std::any_of(bufferGenerators.begin(), bufferGenerators.end(), [&](Range range) {
            return range.begin == sourceRange.begin && range.end == sourceRange.end;
        });
    }

    std::string stem(size_t offset) const
    {
        for (size_t salt = 0;; ++salt)
        {
            std::string name = "__l3i_comp_" + std::to_string(offset);
            if (salt)
                name += "_" + std::to_string(salt);
            // Every generated name is the stem or extends it with '_': a source name spelled
            // either way would be shadowed by, or capture, a generated local, so it salts the stem.
            if (!spelled.count(name))
                return name;
        }
    }

    // A range written after the one holding it, one construct deeper, for which a byte stands in
    // the arena until everything is written. The first job is the whole source.
    struct Job
    {
        // How far the arena reached.
        struct Ends
        {
            size_t text = 0, segments = 0, jobs = 1;
            Text::Marks sites{};
        };
        Range input;
        size_t first = 0; // Into constructs: none before it begins in `input`.
        size_t depth = 0;
        Ends hole;       // Its byte is at `hole.text`.
        Ends begin, end; // What it wrote; its own holes are those of jobs [begin.jobs, end.jobs).
        size_t start = 0, filled = 0; // Where its text begins and ends once flattened.
    };
    std::vector<Job> jobs;
    size_t depth = 0; // Of the construct being written.
    size_t level = 0; // As `depth`, from where its job began.
    static constexpr size_t levelsInPlace = 4; // Splicing costs about 5%, and few nest deeper.
    std::optional<size_t> deepest;

    // Keeps generated text apart from a word right before it: `local{x}` has no space. Only a
    // copy of the source asks, and what a construct wrote before it ends in a bracket: the byte
    // before is never a hole's.
    static void apart(Text& out, char first)
    {
        const auto part = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
        if (out.text.size() > out.floor && part(out.text.back()) && part(first)) out += " ";
    }

    // The first construct, not before constructs[k], that begins at `begin` or after.
    size_t firstFrom(size_t k, size_t begin) const
    {
        if (k >= constructs.size() || constructs[k].begin >= begin) return k;
        return size_t(std::lower_bound(constructs.begin() + ptrdiff_t(k) + 1, constructs.end(), begin,
                          [](const Construct& construct, size_t at) { return construct.begin < at; }) - constructs.begin());
    }

    // Writes `input` where it stands, unless the constructs in it are more than a few levels into
    // the job: those leave a hole for a job that writes them later, so that the stack holds a few
    // levels however many there are. Most source never leaves one.
    void nest(Text& out, Range input)
    {
        const size_t first = firstFrom(current + 1, input.begin);
        if (first == constructs.size() || constructs[first].begin >= input.end)
        {
            const Nested nested(out);
            copy(out, input.begin, input.end, input);
            return;
        }
        // The frontend refuses deeper nesting before the emitter sees it; a construct it let by
        // is refused here.
        if (depth + 1 >= nestingLimit)
        {
            if (!deepest) deepest = input.begin;
            return;
        }
        if (level < levelsInPlace)
        {
            const size_t around = current;
            ++depth, ++level;
            range(out, input, first);
            --depth, --level;
            current = around;
            return;
        }
        if (jobs.empty())
            jobs.emplace_back();
        Job job;
        job.input = input;
        job.first = first;
        job.depth = depth + 1;
        job.hole = ends(out);
        jobs.push_back(job);
        out.text.push_back('\0');
    }

    Job::Ends ends(const Text& arena) const { return {arena.size(), arena.segments.size(), jobs.size(), arena.marks()}; }

    // Splices every job into its hole, in one pass over an explicit stack in the order the text
    // reads: the text into one allocation of its final size, each position moved to where its
    // text lands, segments recorded and sites listed in the order writing in place gave them.
    Text flatten(Text& arena)
    {
        Text out;
        out.text.reserve(arena.size() - (jobs.size() - 1));
        out.segments.reserve(arena.segments.size());
        out.sites.reserve(arena.sites.size());
        out.sliceSites.reserve(arena.sliceSites.size());
        out.localSites.reserve(arena.localSites.size());
        out.parameterSites.reserve(arena.parameterSites.size());
        // A position `job` wrote, flattened: only holes before it count, and theirs are filled.
        // A site's positions lie close together, most of them between the same two holes.
        size_t near = 0;
        const auto at = [&](const Job& job, size_t position) {
            const auto first = jobs.begin() + ptrdiff_t(job.begin.jobs), last = jobs.begin() + ptrdiff_t(job.end.jobs);
            auto after = jobs.begin() + ptrdiff_t(std::clamp(near, job.begin.jobs, job.end.jobs));
            if ((after != first && (after - 1)->hole.text >= position) || (after != last && after->hole.text < position))
                after = std::lower_bound(first, last, position, [](const Job& child, size_t p) { return child.hole.text < p; });
            near = size_t(after - jobs.begin());
            if (after == first)
                return job.start + (position - job.begin.text);
            const Job& hole = *(after - 1);
            return hole.filled + (position - hole.hole.text - 1);
        };
        const auto move = [&](const Job& job, auto& from, auto& into, size_t begin, size_t end) {
            for (size_t k = begin; k < end; ++k)
            {
                positions(from[k], [&](size_t& position) { position = at(job, position); });
                into.push_back(std::move(from[k]));
            }
        };
        struct Frame
        {
            size_t job;
            Job::Ends next; // What of the job is still to splice.
        };
        std::vector<Frame> open{{0, {}}};
        while (!open.empty())
        {
            Frame& frame = open.back();
            Job& job = jobs[frame.job];
            const size_t child = frame.next.jobs;
            const Job::Ends& to = child < job.end.jobs ? jobs[child].hole : job.end;
            // No segment spans a hole, so what lies between two of them moves as one.
            const size_t moved = out.size() - frame.next.text;
            out.text.append(arena.text, frame.next.text, to.text - frame.next.text);
            if (frame.next.segments < to.segments)
            {
                const auto shifted = [moved](Segment segment) {
                    segment.begin += moved;
                    segment.end += moved;
                    return segment;
                };
                // The first may continue what was spliced before it; the rest are as they were recorded.
                const auto first = arena.segments.begin() + ptrdiff_t(frame.next.segments);
                out.record(shifted(*first));
                const size_t kept = out.segments.size();
                out.segments.insert(out.segments.end(), first + 1, arena.segments.begin() + ptrdiff_t(to.segments));
                for (size_t k = kept; k < out.segments.size(); ++k) out.segments[k] = shifted(out.segments[k]);
            }
            move(job, arena.sites, out.sites, frame.next.sites.sites, to.sites.sites);
            move(job, arena.sliceSites, out.sliceSites, frame.next.sites.slices, to.sites.slices);
            move(job, arena.localSites, out.localSites, frame.next.sites.locals, to.sites.locals);
            move(job, arena.parameterSites, out.parameterSites, frame.next.sites.parameters, to.sites.parameters);
            if (child == job.end.jobs)
            {
                job.filled = out.size();
                open.pop_back();
                continue;
            }
            frame.next = {to.text + 1, to.segments, child + 1, to.sites};
            jobs[child].start = out.size();
            open.push_back({child, jobs[child].begin}); // `frame` is not used past here.
        }
        return out;
    }

    // A pattern edit: the holder in place of the pattern, or the field reads after the value
    // (or before the body). Sites are recorded by index and merged by the final assembly.
    void edit(Text& out, const Edit& e)
    {
        if (e.rewrite)
        {
            const Rewrite& rewrite = document.rewrites[e.index];
            const Range saved = out.anchor;
            out.anchor = rewrite.anchor;
            bool begun = false;
            for (const Part& part : rewrite.parts)
            {
                std::string named;
                if (part.kind == Part::Stem) named = stem(part.offset);
                const std::string_view lead = part.kind == Part::Operation ? operations : part.kind == Part::Stem ? named : part.text;
                if (!begun && !lead.empty()) apart(out, lead.front());
                if (part.kind == Part::Operation || part.kind == Part::Stem) out += lead;
                if (part.kind == Part::Source) out.copy(source, {part.offset, part.offset + part.text.size()});
                else out += part.text;
                begun = part.kind != Part::Source && (begun || !lead.empty());
            }
            out.anchor = saved;
            return;
        }
        const Pattern& pattern = e.parameter ? document.parameters[e.index].pattern : document.locals[e.index].pattern;
        if (e.unexport) return;
        PatternSite site;
        const Range saved = out.anchor;
        out.anchor = pattern.range;
        if (!e.extract)
        {
            const std::string name = holder(pattern);
            apart(out, name.front());
            out += name;
            site.holder = {out.size() - name.size(), out.size()};
        }
        else
        {
            if (!e.parameter && document.locals[e.index].equals.empty())
            {
                // Recovery only: a declaration still missing its '=' gets an untyped hole.
                out.anchor = {e.begin, e.begin};
                out += " = (nil :: any)";
                out.anchor = pattern.range;
            }
            site.boundary = out.size();
            // Inserted between source tokens: each read leads with its separator, so nothing
            // trails into the source text that follows.
            reads(out, pattern, holder(pattern), site, true, !e.parameter && !document.locals[e.index].exported.empty());
        }
        out.anchor = saved;
        (e.parameter ? out.parameterSites : out.localSites).emplace_back(e.index, std::move(site));
    }

    // The field reads of a record pattern from its holder: `local target = holder.key`, or a
    // nested record's own holder then its reads, in source order, depth first. Ordinary
    // indexing, no record and no call; each read is attributed to its field. `lead` puts each
    // declaration's separator before it (insertions into copied source) instead of after it
    // (the comprehension emitter's convention).
    void reads(Text& out, const Pattern& root, const std::string& rootFrom, PatternSite& site, bool lead,
        bool exported = false)
    {
        const Range saved = out.anchor;
        // One frame per record being read, innermost last: a nested record's reads follow its
        // field's, before the next field of the enclosing record. Walked without recursion.
        struct Frame
        {
            const Pattern* record;
            std::string from;
            size_t next = 0;
            bool read = false;
        };
        std::vector<Frame> open;
        open.push_back({&root, rootFrom});
        while (!open.empty())
        {
            Frame& frame = open.back();
            const Pattern& record = *frame.record;
            if (frame.next == record.fields.size())
            {
                if (recovery && !frame.read)
                {
                    // Tooling only: a record with no field yet still gets one read of its holder, so an
                    // editor can complete its first field with Luau's own property completion. The name
                    // extends the holder's stem, so it is hygienic and hidden; strict lowering never
                    // emits it, and Analysis drops whatever it diagnoses.
                    out.anchor = {record.open.end, record.open.end};
                    const std::string probe = frame.from + "_probe";
                    out += lead ? " local " : "local ";
                    const size_t name = out.size();
                    out += probe;
                    site.declarations.push_back({name, out.size()});
                    out += " = " + frame.from + ".";
                    const size_t key = out.size();
                    out += probe;
                    site.probes.push_back({key, out.size()});
                    out += lead ? ";" : " ";
                }
                open.pop_back();
                continue;
            }
            const PatternField& field = record.fields[frame.next++];
            if (field.key.empty() || (!field.target.record && field.target.range.empty()))
                continue; // Recovery: nothing to bind yet.
            frame.read = true;
            out.anchor = field.range;
            out += lead ? " " : "";
            if (exported && !field.target.record) out += "export ";
            out += "local ";
            const size_t name = out.size();
            std::string nested = field.target.record ? holder(field.target) : std::string();
            if (field.target.record)
                out += nested;
            else
                out.copy(source, field.target.range);
            site.declarations.push_back({name, out.size()});
            if (!field.target.record)
                site.targets.push_back({name, out.size()});
            out += " = ";
            // The read is the key's: a missing field is diagnosed at its name, alias or not.
            out.anchor = field.key;
            const size_t read = out.size();
            out += frame.from + ".";
            out.copy(source, field.key);
            site.reads.push_back({read, out.size()});
            out.anchor = field.range;
            // An inserted read is terminated: source that follows it, such as a body starting
            // with `(g)()`, would otherwise continue it as a call.
            out += lead ? ";" : " ";
            if (field.target.record)
                open.push_back({&field.target, std::move(nested)}); // `frame` is not used past here.
        }
        out.anchor = saved;
    }

    Range expression(Text& out, Range original, std::string_view missing, std::string_view suffix = {})
    {
        out.anchor = original;
        if (recovery && !original.empty())
        {
            out.anchor = {original.begin, original.begin};
            out += "("; // Fence ordinary parser recovery away from generated statements.
            out.anchor = original;
        }
        const size_t begin = out.size();
        if (original.empty())
            out += missing; // Tooling only: strict lowering never reaches a structural hole.
        else
            nest(out, original);
        if (!suffix.empty())
        {
            out.anchor = {original.end, original.end};
            out += suffix;
            out.anchor = original;
        }
        const size_t end = out.size();
        if (recovery && !original.empty())
        {
            out.anchor = {original.end, original.end};
            out += ")";
            out.anchor = original;
        }
        return {begin, end};
    }

    void sliceChecks(Text& out, std::string_view prefix, Range sourceRange, Range firstRange, Range lastRange,
        bool allowBuffer = false)
    {
        out.anchor = sourceRange;
        out += "local " + std::string(prefix) + "_kind = " + operations + "_typeof(" + std::string(prefix) + "_src) ";
        if (allowBuffer)
            out += "if " + std::string(prefix) + "_kind ~= \"table\" and " + std::string(prefix) +
                "_kind ~= \"buffer\" then " + operations + "_error(\"JSL slice source must be a table or buffer\") end ";
        else
            out += "if " + std::string(prefix) + "_kind ~= \"table\" then " + operations +
                "_error(\"JSL comprehension slice source must be a table\") end ";
        boundChecks(out, prefix, firstRange, lastRange);
    }

    // Whether a bound's source is an integer literal (`9`, `1_000`, `0x10`, `0b11`): it is then a
    // finite integer by construction and needs no check at run time. A fraction, an exponent, a
    // sign or any expression keeps the check.
    static bool integerLiteral(std::string_view text)
    {
        if (text.empty() || !std::isdigit(static_cast<unsigned char>(text.front()))) return false;
        size_t i = 0;
        auto digits = [&](auto accept) {
            const size_t begin = i;
            while (i < text.size() && (accept(static_cast<unsigned char>(text[i])) || text[i] == '_')) ++i;
            return i > begin;
        };
        if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X'))
        {
            i = 2;
            return digits([](unsigned char c) { return std::isxdigit(c) != 0; }) && i == text.size();
        }
        if (text.size() > 2 && text[0] == '0' && (text[1] == 'b' || text[1] == 'B'))
        {
            i = 2;
            return digits([](unsigned char c) { return c == '0' || c == '1'; }) && i == text.size();
        }
        return digits([](unsigned char c) { return std::isdigit(c) != 0; }) && i == text.size();
    }

    void boundChecks(Text& out, std::string_view prefix, Range firstRange, Range lastRange)
    {
        if (firstRange.empty() || !integerLiteral(source.substr(firstRange.begin, firstRange.end - firstRange.begin)))
        {
            out.anchor = firstRange;
            out += "if " + operations + "_typeof(" + std::string(prefix) + "_first) ~= \"number\" or " +
                std::string(prefix) + "_first % 1 ~= 0 then " + operations +
                "_error(\"JSL slice first bound must be a finite integer\") end ";
        }
        if (lastRange.empty() || !integerLiteral(source.substr(lastRange.begin, lastRange.end - lastRange.begin)))
        {
            out.anchor = lastRange;
            out += "if " + operations + "_typeof(" + std::string(prefix) + "_last) ~= \"number\" or " +
                std::string(prefix) + "_last % 1 ~= 0 then " + operations +
                "_error(\"JSL slice last bound must be a finite integer\") end ";
        }
    }

    void slice(Text& out, size_t k)
    {
        current = k;
        const size_t index = constructs[k].index;
        const Slice& node = document.slices[index];
        const std::string prefix = stem(node.range.begin) + "_slice";
        const Nested nested(out);
        out.anchor = node.range;
        SliceSite site;
        site.slice = index;
        if (node.statement) separate(out, node.range.begin, k);
        const size_t callBegin = out.size();
        out += std::string(node.varargs ? "(function(...)" : "(function()") + " local " + prefix + "_src = ";
        site.source = expression(out, node.source, "({} :: {any})");
        out += " local " + prefix + "_first = ";
        site.first = expression(out, node.first, "(1 :: number)");
        out += " local " + prefix + "_last = ";
        site.last = expression(out, node.last, "(0 :: number)");
        out += " ";
        if (const auto typed = sliceLayout(node.kind))
        {
            // A typed slice copies elements of the layout into a new contiguous buffer: one
            // `buffer.copy` when the layout is contiguous, else an element loop.
            out.anchor = node.source;
            out += "if " + operations + "_typeof(" + prefix + "_src) ~= \"buffer\" then " + operations +
                "_error(\"JSL typed slice source must be a buffer\") end ";
            boundChecks(out, prefix, node.first, node.last);
            const std::string size = std::to_string(typed->size), stride = std::to_string(typed->stride);
            out += "local " + prefix + "_len = " + typed->count(operations + "_buffer.len(" + prefix + "_src)") + " if " + prefix +
                "_first < 1 then " + prefix + "_first = 1 end if " + prefix + "_last > " + prefix + "_len then " + prefix + "_last = " +
                prefix + "_len end local " + prefix + "_n = 0 if " + prefix + "_last >= " + prefix + "_first then " + prefix + "_n = " +
                prefix + "_last - " + prefix + "_first + 1 end local " + prefix + "_out = " + operations + "_buffer.create(" + prefix +
                "_n * " + size + ") ";
            if (typed->contiguous())
                out += "if " + prefix + "_n > 0 then " + operations + "_buffer.copy(" + prefix + "_out, 0, " + prefix + "_src, (" + prefix +
                    "_first - 1) * " + size + ", " + prefix + "_n * " + size + ") end ";
            else
                out += "for " + prefix + "_i = 0, " + prefix + "_n - 1 do " + operations + "_buffer.write" + typed->kind + "(" + prefix +
                    "_out, " + prefix + "_i * " + size + ", " + operations + "_buffer.read" + typed->kind + "(" + prefix + "_src, " +
                    typed->at(prefix + "_first + " + prefix + "_i") + ")) end ";
            out += "return " + prefix + "_out end)" + call(node.varargs);
            site.call = {callBegin, out.size()};
            out.sliceSites.push_back(std::move(site));
            return;
        }
        sliceChecks(out, prefix, node.source, node.first, node.last, true);
        out += "local " + prefix + "_len = 0 if " + prefix + "_kind == \"buffer\" then " + prefix + "_len = " + operations + "_buffer.len(" + prefix + "_src :: any) else " + prefix + "_len = #(" + prefix + "_src :: any) end if " + prefix + "_first < 1 then " + prefix + "_first = 1 end if " + prefix + "_last > " + prefix + "_len then " + prefix + "_last = " + prefix + "_len end local " + prefix + "_n = 0 if " + prefix + "_last >= " + prefix + "_first then " + prefix + "_n = " + prefix + "_last - " + prefix + "_first + 1 end if " + prefix + "_kind == \"buffer\" then local " + prefix + "_out = (" + operations + "_buffer.create(" + prefix + "_n) :: any) :: typeof(" + prefix + "_src) if " + prefix + "_n > 0 then " + operations + "_buffer.copy(" + prefix + "_out :: any, 0, " + prefix + "_src :: any, " + prefix + "_first - 1, " + prefix + "_n) end return " + prefix + "_out else local " + prefix + "_out = (" + operations + "_table_create(" + prefix + "_n) :: any) :: typeof(" + prefix + "_src) if " + prefix + "_n > 0 then " + operations + "_table_move(" + prefix + "_src :: any, " + prefix + "_first, " + prefix + "_last, 1, " + prefix + "_out :: any) end return " + prefix + "_out end end)" + call(node.varargs);
        site.call = {callBegin, out.size()};
        out.sliceSites.push_back(std::move(site));
        return;
    }

    void projection(Text& out, const Comprehension& node, const std::string& name, ComprehensionSite& site,
        const std::string& type = {})
    {
        out.anchor = node.projection;
        out += "local " + name + "_value" + (type.empty() ? "" : ": " + type) + " = ";
        site.projection = expression(out, node.projection, "(nil :: any)", node.projectionSuffix);
        out += " ";
    }

    void nilGuard(Text& out, const Comprehension& node, const std::string& name)
    {
        // Analysis keeps every guard: the check is what narrows the stored type.
        if (dynamicGenerators && node.neverNil) return;
        out.anchor = node.projection;
        out += "if " + name + "_value == nil then " + operations
            + "_error(\"L3i comprehension projection produced nil; filter nil explicitly\") end ";
    }

    void comments(Text& out, const Comprehension& node, size_t begin)
    {
        // Preserve trivia removed with surface punctuation. One inside an expression is copied
        // with it, and is that expression's to keep: the walk goes from one expression to the next
        // and never looks inside, so what nests there costs it nothing.
        const auto starts = [](Range comment, size_t at) { return comment.begin < at; };
        const auto last = document.comments.end();
        auto it = std::lower_bound(document.comments.begin(), last, begin, starts);
        if (it == last || it->end > node.range.end) return;
        bool newline = false;
        const auto until = [&](size_t end) {
            for (; it != last && it->begin < end; ++it)
            {
                if (!newline) out += "\n";
                newline = true;
                out.copy(source, *it);
                out += "\n";
            }
        };
        // Every expression written apart, in source order.
        const auto past = [&](Range expression) {
            if (expression.empty()) return;
            until(expression.begin);
            it = std::lower_bound(it, last, expression.end, starts);
        };
        past(node.sinkDestination);
        past(node.sinkOffset);
        for (const Clause& clause : node.clauses) past(clause.expression);
        past(node.key);
        past(node.projection);
        until(node.range.end);
    }

    // What a generator iterates. Every surface source form is one of these; lowering a
    // pipeline is then one walk over its stages rather than one emitter per combination.
    enum class SourceKind { Plain, Enumerate, Range, Zip, Slice };

    static SourceKind kindOf(const Clause& clause)
    {
        if (!clause.rangeArguments.empty()) return SourceKind::Range;
        if (!clause.sliceSource.empty()) return SourceKind::Slice;
        if (!clause.zipArguments.empty()) return SourceKind::Zip;
        if (!clause.enumerateArgument.empty()) return SourceKind::Enumerate;
        return SourceKind::Plain;
    }

    // What the pipeline feeds. Materialize builds the dense result; Count and Sum accumulate
    // a number from 0; Min and Max keep the least/greatest projection by Luau ordering and
    // reject an empty pipeline; Any and All return at the first deciding projection, First at the
    // first one of all; Keyed stores each value at its key in a new table.
    // Sink writes accepted projections into a caller-owned table and evaluates to it.
    enum class Consumer { Materialize, Count, Sum, Min, Max, Any, All, First, Keyed, Sink };

    static Consumer consumerOf(bool count, Reducer reducer, bool sink)
    {
        if (sink) return Consumer::Sink;
        switch (reducer)
        {
        case Reducer::Sum: return Consumer::Sum;
        case Reducer::Min: return Consumer::Min;
        case Reducer::Max: return Consumer::Max;
        case Reducer::Any: return Consumer::Any;
        case Reducer::All: return Consumer::All;
        case Reducer::First: return Consumer::First;
        case Reducer::Keyed: return Consumer::Keyed;
        case Reducer::None: break;
        }
        return count ? Consumer::Count : Consumer::Materialize;
    }

    // The accumulator's generated suffix; empty for consumers that keep no state.
    static const char* accumulator(Consumer consumer)
    {
        switch (consumer)
        {
        case Consumer::Sum: return "_sum";
        case Consumer::Min: return "_min";
        case Consumer::Max: return "_max";
        case Consumer::Any:
        case Consumer::All:
        case Consumer::First:
        case Consumer::Keyed: return "";
        case Consumer::Materialize:
        case Consumer::Count:
        case Consumer::Sink: break;
        }
        return "_n";
    }

    // One clause of the pipeline: a generator over a source, or a filter.
    struct Stage
    {
        size_t clause = 0; // Index into the comprehension's clauses.
        bool generator = false;
        SourceKind kind = SourceKind::Plain; // Generators only.
        std::string prefix;                  // Generators only: the loop's generated name stem.
    };

    // The collection pipeline a comprehension denotes: ordered stages feeding one consumer.
    struct Pipeline
    {
        Consumer consumer = Consumer::Materialize;
        std::vector<Stage> stages;
        size_t generators = 0;
        // One generator leading the pipeline: its element count is known before allocation
        // and (with no filters) its loop index is the output index.
        bool single() const { return generators == 1 && !stages.empty() && stages.front().generator; }
    };

    Pipeline plan(const Comprehension& node, const std::string& name, bool count, Reducer reducer) const
    {
        Pipeline pipeline;
        pipeline.consumer = consumerOf(count, reducer, !node.sinkPrefix.empty());
        for (size_t i = 0; i < node.clauses.size(); ++i)
        {
            const Clause& clause = node.clauses[i];
            Stage stage;
            stage.clause = i;
            stage.generator = clause.kind == ClauseKind::Generator;
            if (stage.generator)
            {
                stage.kind = kindOf(clause);
                stage.prefix = name + "_g" + std::to_string(pipeline.generators++);
            }
            pipeline.stages.push_back(std::move(stage));
        }
        return pipeline;
    }

    // A pipeline whose buffer path is a known data operation: a lone leading slice generator,
    // the projection exactly its binding, no filter or one `binding <op> literal` filter, and a
    // consumer the data plane computes bit for bit as the scalar loop would (sum, min, max,
    // count); or a float buffer scaled into another. Everything else keeps the fused scalar loop:
    // arbitrary expressions have effects.
    // How many identifier-threshold candidates one chunk may hand the compiler's second pass.
    static constexpr size_t maxLocalFilterCandidates = 256;
    // Below this many elements the receiver's unrolled native sum beats the bound call under
    // jit; above it the bound call's vectorized loop wins (dream.data, "What it costs").
    static constexpr size_t boundSumThreshold = 4096;
    // From here the bound `data.scale` call takes about what the native loop takes, and a fraction
    // of what the interpreted one does. Elements with gaps between them take the call longer.
    static constexpr size_t boundScaleThreshold = 10, boundStridedScaleThreshold = 13;
    // From here `buffer.copy` beats the loop.
    static constexpr size_t copyThreshold = 4;

    struct KnownDataOp
    {
        Consumer consumer = Consumer::Count;
        std::string comparison; // Data-plane comparison name; empty without a filter.
        std::string threshold;  // The literal or identifier, as written. A sink's factor.
        bool identifier = false; // The threshold is an identifier verified to be an outer local.
        bool copy = false;       // A sink that `buffer.copy` fills: no data plane is needed.
    };

    static bool identifierName(std::string_view text)
    {
        if (text.empty() || !(std::isalpha(static_cast<unsigned char>(text.front())) || text.front() == '_')) return false;
        for (const char c : text)
            if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) return false;
        static constexpr std::string_view keywords[] = {"and", "break", "do", "else", "elseif", "end", "false", "for", "function",
            "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while", "continue"};
        for (const auto keyword : keywords)
            if (text == keyword) return false;
        return true;
    }

    // `gt` to `Gt`: the receiver's comparison-count method suffix.
    static std::string capitalized(std::string_view name)
    {
        std::string result(name);
        if (!result.empty()) result[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(result[0])));
        return result;
    }

    static std::string_view trim(std::string_view text)
    {
        while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
        while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.remove_suffix(1);
        return text;
    }

    // `name <op> [-]<number literal>` and nothing else; the data plane's comparison name.
    static bool literalComparison(std::string_view text, std::string_view name, std::string& comparison, std::string& threshold)
    {
        text = trim(text);
        if (text.substr(0, name.size()) != name) return false;
        text.remove_prefix(name.size());
        if (!text.empty() && (std::isalnum(static_cast<unsigned char>(text.front())) || text.front() == '_')) return false;
        text = trim(text);
        static constexpr std::pair<std::string_view, std::string_view> operators[] = {
            {"<=", "le"}, {">=", "ge"}, {"==", "eq"}, {"~=", "ne"}, {"<", "lt"}, {">", "gt"}};
        comparison.clear();
        for (const auto& [spelling, named] : operators)
            if (text.substr(0, spelling.size()) == spelling)
            {
                comparison = named;
                text.remove_prefix(spelling.size());
                break;
            }
        if (comparison.empty()) return false;
        text = trim(text);
        if (!numberLiteral(text) && !(identifierName(text) && text != name)) return false;
        threshold = std::string(text);
        return true;
    }

    // `name * factor` or `factor * name`, a number literal or another name, and nothing else.
    static bool scaling(std::string_view text, std::string_view name, std::string& factor)
    {
        const size_t times = text.find('*');
        if (times == std::string_view::npos) return false;
        std::string_view left = trim(text.substr(0, times)), right = trim(text.substr(times + 1));
        if (right == name) std::swap(left, right);
        if (left != name || (!numberLiteral(right) && !(identifierName(right) && right != name))) return false;
        factor = std::string(right);
        return true;
    }

    // A whole Luau number literal, optionally negated: decimal with fraction/exponent, hex, or
    // binary, with digit separators. Conservative: anything else is not recognized.
    static bool numberLiteral(std::string_view text)
    {
        size_t at = 0;
        if (at < text.size() && text[at] == '-') ++at;
        const auto digitsWhile = [&](auto accept) {
            const size_t start = at;
            while (at < text.size() && (accept(static_cast<unsigned char>(text[at])) || text[at] == '_')) ++at;
            return at > start;
        };
        if (at + 1 < text.size() && text[at] == '0' && (text[at + 1] == 'x' || text[at + 1] == 'X'))
        {
            at += 2;
            if (!digitsWhile([](unsigned char c) { return std::isxdigit(c) != 0; })) return false;
        }
        else if (at + 1 < text.size() && text[at] == '0' && (text[at + 1] == 'b' || text[at + 1] == 'B'))
        {
            at += 2;
            if (!digitsWhile([](unsigned char c) { return c == '0' || c == '1'; })) return false;
        }
        else
        {
            const bool whole = digitsWhile([](unsigned char c) { return std::isdigit(c) != 0; });
            bool fraction = false;
            if (at < text.size() && text[at] == '.')
            {
                ++at;
                fraction = digitsWhile([](unsigned char c) { return std::isdigit(c) != 0; });
            }
            if (!whole && !fraction) return false;
            if (at < text.size() && (text[at] == 'e' || text[at] == 'E'))
            {
                ++at;
                if (at < text.size() && (text[at] == '+' || text[at] == '-')) ++at;
                if (!digitsWhile([](unsigned char c) { return std::isdigit(c) != 0; })) return false;
            }
        }
        return at == text.size();
    }


    std::optional<KnownDataOp> knownDataOp(const Comprehension& node, const Pipeline& pipeline, size_t index)
    {
        if (!pipeline.single() || pipeline.stages.front().kind != SourceKind::Slice || node.clauses.size() > 2) return std::nullopt;
        const Clause& generator = node.clauses.front();
        if (generator.binding.empty() || generator.bindings.size() > 1 || node.projection.empty()) return std::nullopt;
        // A record pattern reads fields of each element: not a data operation.
        if (!generator.patterns.empty() && generator.patterns.front().record) return std::nullopt;
        const auto text = [&](Range range) { return std::string_view(source).substr(range.begin, range.end - range.begin); };
        const std::string_view name = text(generator.binding);
        KnownDataOp op;
        op.consumer = pipeline.consumer;
        switch (op.consumer)
        {
        case Consumer::Sum:
        case Consumer::Min:
        case Consumer::Max:
        case Consumer::Count:
            // The projection is the binding; an optional filter compares it against a threshold.
            if (trim(text(node.projection)) != name) return std::nullopt;
            if (node.clauses.size() == 2 && !literalComparison(text(node.clauses[1].expression), name, op.comparison, op.threshold))
                return std::nullopt;
            break;
        case Consumer::Any:
        case Consumer::All:
            // No filter; the projection is the comparison, and the language-level short-circuit
            // of any/all is the receiver's early exit.
            if (node.clauses.size() != 1 || !literalComparison(text(node.projection), name, op.comparison, op.threshold))
                return std::nullopt;
            break;
        case Consumer::Sink:
        {
            // A buffer scaled into another of the same float layout, or copied as it is. A loop
            // quiets a NaN of f32, as scaling by one does; of the other kinds it changes no bit.
            const auto from = sliceLayout(generator.sliceKind), to = sliceLayout(node.sinkKind);
            if (node.clauses.size() != 1 || !from || !to || from->name() != to->name()) return std::nullopt;
            const bool copied = trim(text(node.projection)) == name;
            if (copied && from->kind == "f32") op.threshold = "1";
            else if (copied && from->contiguous() && to->contiguous()) op.copy = true;
            else if (copied || (from->kind != "f32" && from->kind != "f64") || !scaling(text(node.projection), name, op.threshold))
                return std::nullopt;
            break;
        }
        case Consumer::Materialize:
        case Consumer::First:
        case Consumer::Keyed:
            return std::nullopt;
        }
        if (!op.threshold.empty() && !numberLiteral(op.threshold))
        {
            // An identifier: only once the compiler has verified it names an outer local, read
            // once instead of per element with no observable difference. The candidate list is
            // bounded so hostile input cannot make the compiler's second pass unbounded.
            op.identifier = true;
            if (std::find(localFilters.begin(), localFilters.end(), index) == localFilters.end())
            {
                const bool assume = !localFilters.empty() && localFilters.front() == SIZE_MAX && maybeDeclared(op.threshold);
                if (std::find(pendingLocalFilters.begin(), pendingLocalFilters.end(), index) != pendingLocalFilters.end())
                {
                    if (!assume) return std::nullopt;
                }
                else
                {
                    if (pendingLocalFilters.size() >= maxLocalFilterCandidates) return std::nullopt;
                    pendingLocalFilters.push_back(index);
                    if (!assume) return std::nullopt;
                    assumedLocalFilters.push_back(index);
                }
            }
        }
        return op;
    }

    // The loop variable declaration for a generator: its user bindings copied verbatim, a
    // record pattern slot's holder, or the recovery-only placeholder when a binding is missing
    // and a placeholder is requested. Record slots read their fields in `slotReads`.
    void bindings(Text& out, const Clause& clause, ClauseSite& site, const std::string& missing = {})
    {
        site.patterns.assign(clause.patterns.size(), PatternSite{});
        const auto slot = [&](size_t i) {
            const size_t begin = out.size();
            if (i < clause.patterns.size() && clause.patterns[i].record)
            {
                const Range saved = out.anchor;
                out.anchor = clause.patterns[i].range;
                out += holder(clause.patterns[i]);
                out.anchor = saved;
                site.patterns[i].holder = {begin, out.size()};
            }
            else
                out.copy(source, clause.bindings[i]);
            return Range{begin, out.size()};
        };
        if (clause.bindings.size() > 1)
        {
            for (size_t i = 0; i < clause.bindings.size(); ++i)
            {
                if (i) out += ", ";
                site.bindings.push_back(slot(i));
            }
            site.binding = site.bindings.front();
            return;
        }
        const size_t begin = out.size();
        if (clause.binding.empty() && !missing.empty()) out += missing;
        else if (!clause.bindings.empty()) slot(0);
        else out.copy(source, clause.binding);
        site.binding = {begin, out.size()};
        site.bindings.push_back(site.binding);
    }

    // The field reads of every record slot, right after the loop has bound the element: before
    // the clause's filters, so extraction order is the pattern's, never the filters'.
    void slotReads(Text& out, const Clause& clause, ClauseSite& site)
    {
        for (size_t i = 0; i < clause.patterns.size(); ++i)
            if (clause.patterns[i].record)
                reads(out, clause.patterns[i], holder(clause.patterns[i]), site.patterns[i], false);
    }

    // Everything a pipeline walk needs besides the stage list.
    struct Emission
    {
        Emission(const Comprehension& node, const Pipeline& pipeline, ComprehensionSite& site, std::string name, std::string output,
            std::string cursor, size_t index)
            : node(node), pipeline(pipeline), site(site), name(std::move(name)), output(std::move(output)), cursor(std::move(cursor)),
              index(index)
        {
        }
        const Comprehension& node;
        const Pipeline& pipeline;
        ComprehensionSite& site;
        std::string name;
        std::string output;
        std::string cursor;
        size_t index; // The comprehension's index in the document.
        bool scalar = false;
        bool sized = false;       // A lone leading generator: allocate once its count is known.
        bool needsCursor = false; // False when the loop index is the output index, or no state is kept.
        bool directIndex = false;
        std::string seed = "0";   // The accumulator's initial value.
        std::string sink;         // The destination local of a sink consumer; empty otherwise.
        std::string sinkWrite;    // A buffer sink's `buffer.write<kind>` member; empty for a table sink.
        size_t sinkSize = 0;      // A buffer sink's element size and stride in bytes.
        size_t sinkStride = 0;
        size_t sinkField = 0;     // The field's position inside each record, `f32@16+12`.
        // Analysis only: the type of the local the result initializes, which the result, the
        // accumulator and each projected value are given; empty otherwise.
        std::string type;
    };

    // A sink destination may not also be a pipeline source: the pipeline would read elements
    // it has already overwritten. Checked once per source evaluation, never per element.
    void aliasCheck(Text& out, const Emission& e, const std::string& sourceLocal)
    {
        if (e.sink.empty()) return;
        out += "if " + operations + "_rawequal(" + sourceLocal + ", " + e.sink + ") then " + operations +
            "_error(\"JSL sink destination must not be a pipeline source\") end ";
    }

    // The result allocation and accumulator, emitted once the element count is known (sized)
    // or up front when it is not.
    void allocation(Text& out, const Emission& e, const std::string& size = {})
    {
        if (!e.scalar && !e.type.empty())
            // The guard removes nil from a type whose alias hides it, so `typeof(output[1])`
            // names the element type; it never runs, as analysis never does.
            out += "local " + e.output + " = (" + (size.empty() ? "{}" : operations + "_table_create(" + size + ")") +
                " :: any) :: (" + e.type + ") if not " + e.output + " then return (nil :: any) end ";
        else if (e.pipeline.consumer == Consumer::Keyed)
            out += "local " + e.output + " = {} ";
        else if (!e.scalar)
            out += "local " + e.output + " = " + (size.empty() ? "{} " : operations + "_table_create(" + size + ") :: typeof({}) ");
        if (e.needsCursor)
            out += "local " + e.cursor + " = " + e.seed + " ";
    }

    // The element layout a typed slice names: `"f32"` or `"f32@16"`, validated by the frontend.
    struct SliceLayout
    {
        std::string kind;
        size_t size = 1;
        size_t stride = 1;
        size_t offset = 0; // The field's position inside each record, `f32@16+12`.
        bool contiguous() const { return stride == size && offset == 0; }
        // The lowering-owned receiver local for this layout, `_data_f32` or `_data_f32_16`; the
        // field offset is an argument, not part of the receiver.
        std::string receiver() const { return "_data_" + kind + (stride == size ? "" : "_" + std::to_string(stride)); }
        std::string name() const { return stride == size ? kind : kind + "@" + std::to_string(stride); }
        // How many elements a buffer of `length` bytes holds: the last element's bytes must fit.
        // A field ends inside its stride, so a buffer without room for one divides to -1.
        std::string count(const std::string& length) const
        {
            if (stride == 1) return length;
            return "(" + length + " - " + std::to_string(offset + size) + ") // " + std::to_string(stride) + " + 1";
        }
        // The byte position of element `index` (a generated expression, 1-based).
        std::string at(const std::string& index) const
        {
            std::string position = "(" + index + " - 1)";
            if (stride != 1) position += " * " + std::to_string(stride);
            if (offset) position += " + " + std::to_string(offset);
            return position;
        }
    };

    std::optional<SliceLayout> sliceLayout(Range literal) const
    {
        if (literal.empty()) return std::nullopt;
        std::string_view text = std::string_view(source).substr(literal.begin + 1, literal.end - literal.begin - 2);
        SliceLayout layout;
        if (const size_t plus = text.find('+'); plus != std::string_view::npos)
        {
            layout.offset = size_t(std::stoul(std::string(text.substr(plus + 1))));
            text = text.substr(0, plus);
        }
        const size_t at = text.find('@');
        layout.kind = std::string(text.substr(0, at));
        layout.size = layout.kind == "u8" || layout.kind == "i8" ? 1 : layout.kind == "u16" || layout.kind == "i16" ? 2 : layout.kind == "f64" ? 8 : 4;
        layout.stride = at == std::string_view::npos ? layout.size : size_t(std::stoul(std::string(text.substr(at + 1))));
        return layout;
    }


    // A slice source evaluated and bounded: the loop below reads `P_src[P_i]` or, for bytes,
    // `buffer.readu8(P_src, P_i - 1)`, or for a typed slice `buffer.read<kind>(P_src, (P_i - 1)
    // * stride)`. Representation specialization exists only for a leading generator: Analysis
    // types it (bytes), the kind literal names it (typed), or compilation dispatches on the
    // runtime kind.
    void sliceSetup(Text& out, const Stage& stage, const Clause& clause, ClauseSite& site, Emission& e, bool bytes, bool dynamic,
        const SliceLayout* typed = nullptr)
    {
        const std::string& prefix = stage.prefix;
        out += "local " + prefix + "_src = ";
        const size_t sourceBegin = out.size();
        expression(out, clause.sliceSource, typed ? "(buffer.create(0) :: buffer)" : "({} :: {any})");
        site.sliceSource = {sourceBegin, out.size()};
        out += " local " + prefix + "_first = ";
        const size_t firstBegin = out.size();
        expression(out, clause.sliceFirst, "(1 :: number)");
        site.sliceFirst = {firstBegin, out.size()};
        out += " local " + prefix + "_last = ";
        const size_t lastBegin = out.size();
        expression(out, clause.sliceLast, "(0 :: number)");
        site.sliceLast = {lastBegin, out.size()};
        out += " ";
        if (typed)
        {
            out.anchor = clause.sliceSource;
            out += "if " + operations + "_typeof(" + prefix + "_src) ~= \"buffer\" then " + operations +
                "_error(\"JSL typed slice source must be a buffer\") end ";
            boundChecks(out, prefix, clause.sliceFirst, clause.sliceLast);
        }
        else
            sliceChecks(out, prefix, clause.sliceSource, clause.sliceFirst, clause.sliceLast, bytes || dynamic);
        aliasCheck(out, e, prefix + "_src");
        if (typed)
            out += "local " + prefix + "_len = " + typed->count(operations + "_buffer.len(" + prefix + "_src)") + " ";
        else if (dynamic)
            out += "local " + prefix + "_len = 0 if " + prefix + "_kind == \"buffer\" then " + prefix + "_len = " + operations + "_buffer.len(" + prefix + "_src) else " + prefix + "_len = #" + prefix + "_src end ";
        else
            out += "local " + prefix + "_len = " + (bytes ? operations + "_buffer.len(" + prefix + "_src)" : "#" + prefix + "_src") + " ";
        out += "if " + prefix + "_first < 1 then " + prefix + "_first = 1 end if " + prefix + "_last > " + prefix + "_len then " + prefix + "_last = " + prefix + "_len end ";
        if (e.sized)
        {
            out += "local " + prefix + "_n = 0 if " + prefix + "_last >= " + prefix + "_first then " + prefix + "_n = " + prefix + "_last - " + prefix + "_first + 1 end ";
            allocation(out, e, prefix + "_n");
        }
    }

    // Whether compiling may write the comprehension's body twice, once per representation of the
    // slice it walks: a lone generator's, when nothing but the running program knows which.
    bool dispatches(const Comprehension& node) const
    {
        if (!dynamicGenerators || node.clauses.empty()) return false;
        const Clause& first = node.clauses.front();
        return first.kind == ClauseKind::Generator && kindOf(first) == SourceKind::Slice && first.sliceKind.empty() &&
            !bufferGenerator(first.sliceSource) &&
            std::none_of(node.clauses.begin() + 1, node.clauses.end(), [](const Clause& clause) { return clause.kind == ClauseKind::Generator; });
    }
    // Two loops at every level would double the text at every level: a few hundred bytes of source
    // would lower to gigabytes. So at most this many bodies written twice are around any text, the
    // innermost ones, and no text is written more than 2^3 times. One further out is written
    // once, with a loop that asks at each element.
    static constexpr size_t twiceWithin = 3;
    bool writesBodyOnce(size_t index)
    {
        if (!onceKnown)
        {
            onceKnown = true;
            once.assign(document.comprehensions.size(), false);
            // The most bodies written twice around any text of what is open: in its own body, and
            // in what it writes once whatever its loops do, its source, bounds and destination.
            struct Open
            {
                const Construct* construct;
                size_t body = 0, beside = 0;
            };
            std::vector<Open> open;
            const auto close = [&] {
                const Open done = open.back();
                open.pop_back();
                const bool single = done.body >= twiceWithin;
                once[done.construct->index] = single;
                if (open.empty()) return;
                Open& around = open.back();
                const Clause& first = document.comprehensions[around.construct->index].clauses.front();
                size_t& levels = done.construct->begin >= first.range.end ? around.body : around.beside;
                levels = std::max({levels, done.beside, done.body + !single});
            };
            for (const Construct& construct : constructs)
            {
                // What is between two of them is written as often as the place it stands in.
                if (construct.slice || !dispatches(document.comprehensions[construct.index])) continue;
                while (!open.empty() && open.back().construct->end <= construct.begin) close();
                open.push_back({&construct});
            }
            while (!open.empty()) close();
        }
        return once[index];
    }
    std::vector<bool> once; // By comprehension, once something asks.
    bool onceKnown = false;

    void sliceLoop(Text& out, const Stage& stage, const Clause& clause, ClauseSite& site, bool bytes, const SliceLayout* typed = nullptr,
        bool either = false)
    {
        const std::string& prefix = stage.prefix;
        // Testing a local that holds the table costs a table's element nothing over a loop of
        // its own; comparing the kind's name at each costs a third more.
        if (either)
            out += "local " + prefix + "_table = if " + prefix + "_kind == \"table\" then " + prefix + "_src else nil ";
        out += "for " + prefix + "_i = " + prefix + "_first, " + prefix + "_last do local ";
        bindings(out, clause, site);
        if (typed)
            out += " = " + operations + "_buffer.read" + typed->kind + "(" + prefix + "_src, " + typed->at(prefix + "_i") + ") ";
        else if (either)
            out += " = if " + prefix + "_table then " + prefix + "_table[" + prefix + "_i] else " + operations + "_buffer.readu8(" +
                prefix + "_src, " + prefix + "_i - 1) ";
        else
            out += bytes ? " = " + operations + "_buffer.readu8(" + prefix + "_src, " + prefix + "_i - 1) " : " = " + prefix + "_src[" + prefix + "_i] ";
        slotReads(out, clause, site);
    }

    // One generator stage: evaluate its source once, open the loop, declare the bindings.
    // Sized generators emit the result allocation between the length computation and the loop.
    void generator(Text& out, const Stage& stage, const Clause& clause, ClauseSite& site, Emission& e)
    {
        const std::string& prefix = stage.prefix;
        switch (stage.kind)
        {
        case SourceKind::Range:
        {
            for (size_t i = 0; i < clause.rangeArguments.size(); ++i)
            {
                out += "local " + prefix + "_r" + std::to_string(i) + " = ";
                const size_t begin = out.size();
                expression(out, clause.rangeArguments[i], "(0 :: number)");
                site.rangeArguments.push_back({begin, out.size()});
                out += " ";
            }
            if (clause.rangeArguments.size() == 2)
                out += "local " + prefix + "_r2 = 1 ";
            out += "if " + prefix + "_r2 == 0 then " + operations + "_error(\"JSL range step must not be zero\") end for ";
            bindings(out, clause, site, (e.sized ? e.name : prefix) + "_missing");
            out += " = " + prefix + "_r0, " + prefix + "_r1, " + prefix + "_r2 do ";
            slotReads(out, clause, site);
            return;
        }
        case SourceKind::Slice:
        {
            const auto typed = sliceLayout(clause.sliceKind);
            const bool bytes = !typed && e.sized && bufferGenerator(clause.sliceSource);
            sliceSetup(out, stage, clause, site, e, bytes, false, typed ? &*typed : nullptr);
            sliceLoop(out, stage, clause, site, bytes, typed ? &*typed : nullptr);
            return;
        }
        case SourceKind::Zip:
        {
            for (size_t argument = 0; argument < clause.zipArguments.size(); ++argument)
            {
                out += "local " + prefix + "_src" + std::to_string(argument) + " = ";
                const size_t begin = out.size();
                expression(out, clause.zipArguments[argument], "({} :: {any})");
                site.zipArguments.push_back({begin, out.size()});
                out += " local " + prefix + "_len" + std::to_string(argument) + " = #" + prefix + "_src" + std::to_string(argument) + " ";
                aliasCheck(out, e, prefix + "_src" + std::to_string(argument));
            }
            out += "local " + prefix + "_n = " + prefix + "_len0 ";
            for (size_t argument = 1; argument < clause.zipArguments.size(); ++argument)
                out += "if " + prefix + "_len" + std::to_string(argument) + " < " + prefix + "_n then " + prefix + "_n = " + prefix + "_len" + std::to_string(argument) + " end ";
            // Every length against the first: `_n` is already the minimum, so a shorter later
            // argument would pass a comparison with it when the first is the longest.
            if (clause.zipStrict)
                for (size_t argument = 1; argument < clause.zipArguments.size(); ++argument)
                    out += "if " + prefix + "_len" + std::to_string(argument) + " ~= " + prefix + "_len0 then " + operations + "_error(\"JSL zipStrict inputs must have equal lengths\") end ";
            if (e.sized)
                allocation(out, e, prefix + "_n");
            out += "for " + prefix + "_i = 1, " + prefix + "_n do local ";
            bindings(out, clause, site);
            out += " = ";
            for (size_t argument = 0; argument < clause.zipArguments.size(); ++argument)
            {
                if (argument) out += ", ";
                out += prefix + "_src" + std::to_string(argument) + "[" + prefix + "_i]";
            }
            out += " ";
            slotReads(out, clause, site);
            return;
        }
        case SourceKind::Enumerate:
        case SourceKind::Plain:
        {
            out += "local " + prefix + "_src = ";
            site.expression = expression(out,
                stage.kind == SourceKind::Enumerate ? clause.enumerateArgument : clause.expression,
                "({} :: {any})", clause.expressionSuffix);
            out += " local " + prefix + "_len = #" + prefix + "_src ";
            aliasCheck(out, e, prefix + "_src");
            if (e.sized)
                allocation(out, e, prefix + "_len");
            out += "for " + prefix + "_i = 1, " + prefix + "_len do local ";
            if (stage.kind == SourceKind::Enumerate)
            {
                bindings(out, clause, site);
                out += " = " + prefix + "_i, " + prefix + "_src[" + prefix + "_i] ";
            }
            else
            {
                bindings(out, clause, site, (e.sized ? e.name : prefix) + "_missing");
                out += " = " + prefix + "_src[" + prefix + "_i] ";
            }
            slotReads(out, clause, site);
            return;
        }
        }
    }

    // The consumer's per-element step: the projection, then what the consumer does with it.
    void step(Text& out, Emission& e)
    {
        const Consumer consumer = e.pipeline.consumer;
        if (dynamicGenerators && e.node.neverNil && (consumer == Consumer::Any || consumer == Consumer::All))
        {
            // Nothing else reads the value, so a comparison branches without becoming a boolean.
            out.anchor = e.node.projection;
            out += consumer == Consumer::Any ? "if (" : "if not (";
            e.site.projection = expression(out, e.node.projection, "(nil :: any)", e.node.projectionSuffix);
            out += consumer == Consumer::Any ? ") then return true end " : ") then return false end ";
            return;
        }
        const std::string value = e.name + "_value", key = e.name + "_key";
        const bool keyed = e.pipeline.consumer == Consumer::Keyed;
        if (keyed)
        {
            out.anchor = e.node.key;
            out += "local " + key + " = ";
            e.site.key = expression(out, e.node.key, "(nil :: any)", e.node.keySuffix);
            out += " ";
        }
        projection(out, e.node, e.name, e.site, e.type.empty() ? std::string() : "typeof(" + e.output + "[1])");
        if (keyed && !(dynamicGenerators && e.node.keyNeverNil))
        {
            out.anchor = e.node.key;
            out += "if " + key + " == nil then " + operations + "_error(\"JSL keyed reducer produced a nil key\") end ";
            out.anchor = e.node.projection;
        }
        // The result is private to the wrapper and lost when the guard raises, so compiled code
        // stores first: the value is then in its table slot's path and the check is cheap. A
        // sink's destination is the caller's, so its guard comes before the write, and a keyed
        // store raises for a NaN key, which a nil value comes before.
        const bool storeFirst = dynamicGenerators && e.pipeline.consumer == Consumer::Materialize;
        if (!storeFirst) nilGuard(out, e.node, e.name);
        switch (e.pipeline.consumer)
        {
        case Consumer::Materialize:
            if (e.needsCursor)
                out += e.cursor + " += 1 ";
            out += e.output + "[" + (e.directIndex ? e.pipeline.stages.front().prefix + "_i" : e.cursor) + "] = " + value + " ";
            if (storeFirst) nilGuard(out, e.node, e.name);
            return;
        case Consumer::Count:
            out += e.cursor + " += 1 ";
            return;
        case Consumer::Sum:
            out += e.cursor + " += " + value + " ";
            return;
        case Consumer::Sink:
            if (e.sinkWrite.empty())
                out += e.cursor + " += 1 " + e.sink + "[" + e.cursor + "] = " + value + " ";
            else
            {
                // Capacity is checked per write; the write itself is the buffer library's, so a
                // non-number projection raises its ordinary error.
                const std::string field = e.sinkField ? " + " + std::to_string(e.sinkField) : std::string();
                out += "if " + e.sink + "_at + " + e.cursor + " * " + std::to_string(e.sinkStride) + field + " + " +
                    std::to_string(e.sinkSize) + " > " + e.sink + "_len then " + operations +
                    "_error(\"JSL sink buffer destination is full\") end " + operations + "_buffer." + e.sinkWrite + "(" + e.sink +
                    ", " + e.sink + "_at + " + e.cursor + " * " + std::to_string(e.sinkStride) + field + ", " + value + ") " +
                    e.cursor + " += 1 ";
            }
            return;
        case Consumer::Min:
        case Consumer::Max:
            // Luau ordering, as a handwritten loop would compare: a NaN that arrives first
            // stays; later NaNs never replace. The accumulator is nil only while empty.
            out += "if " + e.cursor + " == nil or " + value + (e.pipeline.consumer == Consumer::Min ? " < " : " > ") + e.cursor +
                " then " + e.cursor + " = " + value + " end ";
            return;
        case Consumer::Any:
            out += "if " + value + " then return true end ";
            return;
        case Consumer::All:
            out += "if not " + value + " then return false end ";
            return;
        case Consumer::First:
            // Inside a block: a `return` must end its own.
            out += "do return " + value + " end ";
            return;
        case Consumer::Keyed:
            out += e.output + "[" + key + "] = " + value + " ";
            return;
        }
    }

    // The arguments of a lowered call: the enclosing varargs when its body uses them.
    static std::string call(bool varargs) { return varargs ? "(...)" : "()"; }

    // What the pipeline returns once every stage has run.
    void epilogue(Text& out, const Emission& e)
    {
        const std::string args = call(e.node.varargs);
        switch (e.pipeline.consumer)
        {
        case Consumer::Materialize:
        case Consumer::Keyed:
            out += "return " + e.output + " end)" + args;
            return;
        case Consumer::First:
            // Typed `never`, so the result is the projection's type and not optional.
            out += "return (" + operations + "_error(\"JSL first reducer received no elements\") :: never) end)" + args;
            return;
        case Consumer::Count:
        case Consumer::Sum:
            out += "return " + e.cursor + " end)" + args;
            return;
        case Consumer::Min:
        case Consumer::Max:
            // An if-expression, not a guard statement: its error branch has type never, so
            // both Luau solvers type the result as the element type rather than optional.
            out += "return if " + e.cursor + " == nil then " + operations + "_error(\"JSL " +
                (e.pipeline.consumer == Consumer::Min ? "min" : "max") + " reducer received no elements\") else " + e.cursor + " end)" + args;
            return;
        case Consumer::Any:
            out += "return false end)" + args;
            return;
        case Consumer::All:
            out += "return true end)" + args;
            return;
        case Consumer::Sink:
            if (!e.sinkWrite.empty())
            {
                // A buffer sink evaluates to the destination and the count written.
                out += "return " + e.sink + ", " + e.cursor + " end)" + args;
                return;
            }
            // Replace semantics: entries past the written count are cleared so the result is
            // dense; the destination's prior length was captured before the pipeline ran.
            out += "for " + e.name + "_i = " + e.cursor + " + 1, " + e.sink + "_len do " + e.sink + "[" + e.name + "_i] = nil end return " +
                e.sink + " end)" + args;
            return;
        }
    }

    // The data-plane form of a recognized pipeline over a slice of `layout`, opened as
    // `if <data available> then ... ` for the caller to close with the scalar fallback. The
    // receiver's native loops (dream.data, "What it costs") beat the bound calls at every size except
    // the unfiltered sum above `boundSumThreshold`, which the bound call's vectorized loop wins.
    void dataOp(Text& out, Emission& e, const Stage& stage, const KnownDataOp& op, const SliceLayout& layout)
    {
        const std::string& p = stage.prefix;
        const std::string offset = layout.contiguous() && layout.stride == 1 ? p + "_first - 1" : layout.at(p + "_first");
        const std::string span = p + "_src, " + offset + ", " + p + "_n";
        const std::string receiver = operations + layout.receiver() + ":";
        if (op.copy)
        {
            const std::string bytes = p + "_n * " + std::to_string(layout.size);
            out += "if " + p + "_n >= " + std::to_string(copyThreshold) + " and " + e.sink + "_at + " + bytes + " <= " + e.sink + "_len then " +
                operations + "_buffer.copy(" + e.sink + ", " + e.sink + "_at, " + p + "_src, " + offset + ", " + bytes + ") " + e.cursor +
                " = " + p + "_n ";
            return;
        }
        // An empty span after normalization may start past the buffer (`buf[300:400]` of 256
        // bytes); the loop runs zero times and the data plane is not consulted.
        out += "if " + operations + "_data" +
            (op.identifier ? " and " + operations + "_typeof(" + op.threshold + ") == \"number\"" : "");
        if (op.consumer == Consumer::Sink)
        {
            // Only when every write fits: otherwise the loop writes what does, then raises.
            const std::string at = e.sink + "_at" + (e.sinkField ? " + " + std::to_string(e.sinkField) : "");
            // A NaN factor takes the loop too: which of two NaNs a multiply keeps is unspecified.
            if (op.identifier) out += " and " + op.threshold + " == " + op.threshold;
            const bool packed = e.sinkStride == e.sinkSize;
            out += " and " + p + "_n >= " + std::to_string(layout.contiguous() ? boundScaleThreshold : boundStridedScaleThreshold) +
                " and " + at + (packed ? " + " + p + "_n * " + std::to_string(e.sinkSize)
                                       : " + (" + p + "_n - 1) * " + std::to_string(e.sinkStride) + " + " + std::to_string(e.sinkSize)) +
                " <= " + e.sink + "_len then " + operations + "_data.scale(" + p + "_src, \"" + layout.name() + "\", " + offset + ", " + p + "_n, " + op.threshold + ", " + e.sink +
                ", " + at + ") " + e.cursor + " = " + p + "_n ";
            return;
        }
        out += " then ";
        // `sumGt(span, t)`, `min(span)`, `anyLe(span, t)`: the member and its arguments.
        const std::string suffix = op.comparison.empty() ? "" : capitalized(op.comparison);
        const std::string arguments = span + (op.comparison.empty() ? "" : ", " + op.threshold);
        const std::string guard = "if " + p + "_n > 0 then ";
        switch (op.consumer)
        {
        case Consumer::Count:
            out += op.comparison.empty() ? e.cursor + " = " + p + "_n "
                                         : guard + e.cursor + " = " + receiver + "count" + suffix + "(" + arguments + ") end ";
            break;
        case Consumer::Sum:
            if (op.comparison.empty())
                out += guard + "if " + p + "_n > " + std::to_string(boundSumThreshold) + " then " + e.cursor + " = " + operations +
                    "_data.sum(" + p + "_src, \"" + layout.name() + "\", " + offset + ", " + p + "_n) else " + e.cursor + " = " +
                    receiver + "sum(" + span + ") end end ";
            else
                out += guard + e.cursor + " = " + receiver + "sum" + suffix + "(" + arguments + ") end ";
            break;
        case Consumer::Min:
        case Consumer::Max:
            // nil for an empty span (or no accepted element) is the reducer's empty error.
            out += guard + e.cursor + " = " + receiver + (op.consumer == Consumer::Min ? "min" : "max") + suffix + "(" + arguments +
                ") end if " + e.cursor + " == nil then " + operations + "_error(\"JSL " +
                (op.consumer == Consumer::Min ? "min" : "max") + " reducer received no elements\") end ";
            break;
        case Consumer::Any:
        case Consumer::All:
            // An empty span falls through to the closer's `return false` / `return true`.
            out += guard + "return " + receiver + (op.consumer == Consumer::Any ? "any" : "all") + suffix + "(" + arguments + ") end ";
            break;
        default:
            break;
        }
    }

    // The pipeline's loops and tests, nested, then the step inside them. Each stage writes its
    // opener and leaves its closer, and what is inside, to a stack of work: a comprehension of many
    // clauses nests as deep as it likes without taking the thread's stack, and Luau's parser then
    // rejects one nested too deep. An untyped slice when compiling has a loop per representation,
    // and what is inside is written in each.
    void stages(Text& out, Emission& e, size_t first)
    {
        struct Work
        {
            enum Kind { Stage, Close, SecondLoop } kind;
            size_t from = 0;
            const char* text = nullptr; // A Close's.
        };
        std::vector<Work> work{{Work::Stage, first}};
        // Asked once: the answer looks at every clause. Only a lone, leading generator dispatches.
        const bool either = dispatches(e.node);
        const auto close = [&](const char* text) { work.push_back({Work::Close, 0, text}); };
        const auto inner = [&](size_t from) { work.push_back({Work::Stage, from + 1}); };
        while (!work.empty())
        {
            const Work next = work.back();
            work.pop_back();
            if (next.kind == Work::Close)
            {
                out.anchor = e.node.close;
                out += next.text;
                continue;
            }
            const size_t from = next.from;
            if (from == e.pipeline.stages.size())
            {
                step(out, e);
                continue;
            }
            const Stage& stage = e.pipeline.stages[from];
            const Clause& clause = e.node.clauses[stage.clause];
            ClauseSite& site = e.site.clauses[stage.clause];
            // Synthetic scaffolding of a clause is attributed to that clause; the loop closers to
            // the closing bracket. Copied user expressions keep their own provenance.
            out.anchor = clause.range;
            if (next.kind == Work::SecondLoop)
            {
                sliceLoop(out, stage, clause, site, false);
                continue;
            }
            // Pushed in reverse: the last to run first.
            if (!stage.generator)
            {
                out += "if ";
                site.expression = expression(out, clause.expression, "true", clause.expressionSuffix);
                out += " then ";
                close("end ");
                inner(from);
                continue;
            }
            const auto typed = stage.kind == SourceKind::Slice ? sliceLayout(clause.sliceKind) : std::nullopt;
            if (typed && e.sized)
            {
                // A typed slice reads a buffer as its layout: one loop, no representation dispatch,
                // and the data plane when the pipeline is a known operation.
                sliceSetup(out, stage, clause, site, e, false, false, &*typed);
                const auto op = dynamicGenerators ? knownDataOp(e.node, e.pipeline, e.index) : std::nullopt;
                if (op)
                {
                    dataOp(out, e, stage, *op, *typed);
                    out += "else ";
                }
                sliceLoop(out, stage, clause, site, false, &*typed);
                close(op ? "end end " : "end ");
                inner(from);
                continue;
            }
            if (either)
            {
                // Compilation has no types: dispatch on the runtime representation once, outside
                // the loop, and traverse each representation with its own specialized loop.
                sliceSetup(out, stage, clause, site, e, false, true);
                if (writesBodyOnce(e.index))
                {
                    sliceLoop(out, stage, clause, site, false, nullptr, true);
                    close("end ");
                    inner(from);
                    continue;
                }
                out += "if " + stage.prefix + "_kind == \"buffer\" then ";
                const auto op = knownDataOp(e.node, e.pipeline, e.index);
                if (op)
                {
                    // JSL byte slices are u8 spans; the data plane computes this consumer over the
                    // normalized span exactly as the scalar loop would.
                    dataOp(out, e, stage, *op, SliceLayout{"u8", 1, 1});
                    out += "else ";
                }
                sliceLoop(out, stage, clause, site, true);
                close("end end ");
                inner(from);
                work.push_back({Work::SecondLoop, from});
                close(op ? "end end else " : "end else ");
                inner(from);
                continue;
            }
            generator(out, stage, clause, site, e);
            close("end ");
            inner(from);
        }
    }

    void comprehension(Text& out, size_t k, bool count, Reducer reducer)
    {
        current = k;
        const size_t index = constructs[k].index;
        const Comprehension& node = document.comprehensions[index];
        const std::string name = stem(node.open.begin);
        const Pipeline pipeline = plan(node, name, count, reducer);
        const Nested nested(out);
        const bool sink = pipeline.consumer == Consumer::Sink;
        out.anchor = {sink ? node.sinkPrefix.begin : reducer != Reducer::None ? node.reducerPrefix.begin : count ? node.lengthPrefix.begin : node.range.begin, node.range.end};
        if (node.postfix)
            out += "["; // Recovery-only index fence; strict compilation rejects the document.
        if (node.statement) separate(out, out.anchor.begin, k);
        const size_t callBegin = out.size();
        // Analysis gives the result the type of the local it initializes, so the projection is
        // checked against its element type, as the loop the comprehension stands for would be.
        // An annotation over several lines, or holding a comment, keeps the untyped lowering: the
        // copy would add lines, or comment out the rest of the generated one.
        std::string type = !dynamicGenerators && pipeline.consumer == Consumer::Materialize && !node.annotation.empty()
            ? std::string(source.substr(node.annotation.begin, node.annotation.end - node.annotation.begin))
            : std::string();
        if (type.find('\n') != std::string::npos || type.find("--") != std::string::npos)
            type.clear();
        out += std::string(node.varargs ? "(function(...)" : "(function()") + (type.empty() ? "" : ": (" + type + ")") + " ";
        comments(out, node, out.anchor.begin);
        ComprehensionSite site;
        site.comprehension = index;
        site.clauses.resize(node.clauses.size());

        // A lone leading generator knows its element count before allocating, except a
        // numeric range, which keeps the growing-table shape; with no filters its loop index
        // is the output index and no cursor is needed. Everything else counts as it goes.
        const bool single = pipeline.single();
        const SourceKind first = single ? pipeline.stages.front().kind : SourceKind::Plain;
        const Consumer consumer = pipeline.consumer;
        Emission e(node, pipeline, site, name, name + "_out", name + accumulator(consumer), index);
        e.type = type;
        e.scalar = consumer != Consumer::Materialize && consumer != Consumer::Keyed;
        e.sized = single && first != SourceKind::Range;
        e.directIndex = single && node.clauses.size() == 1 && first != SourceKind::Range && first != SourceKind::Slice;
        e.needsCursor = consumer != Consumer::Any && consumer != Consumer::All && consumer != Consumer::First &&
            consumer != Consumer::Keyed && (e.scalar || !e.directIndex);
        if (consumer == Consumer::Min || consumer == Consumer::Max)
            e.seed = "nil";
        if (sink && node.sinkKind.empty())
        {
            // The destination is evaluated exactly once, before any source, and must be a table.
            e.sink = name + "_into";
            out.anchor = node.sinkDestination;
            out += "local " + e.sink + " = ";
            site.sink = expression(out, node.sinkDestination, "({} :: {any})");
            out += " if " + operations + "_typeof(" + e.sink + ") ~= \"table\" then " + operations +
                "_error(\"JSL sink destination must be a table\") end local " + e.sink + "_len = #" + e.sink + " ";
        }
        else if (sink)
        {
            // A buffer sink: the kind literal (validated by the frontend) picks the write, the
            // stride and the field at compile time, read as a typed slice reads them; the
            // destination, then the offset, evaluate once.
            e.sink = name + "_into";
            const SliceLayout layout = *sliceLayout(node.sinkKind);
            e.sinkWrite = "write" + layout.kind;
            e.sinkSize = layout.size;
            e.sinkStride = layout.stride;
            e.sinkField = layout.offset;
            out.anchor = node.sinkDestination;
            out += "local " + e.sink + " = ";
            site.sink = expression(out, node.sinkDestination, "(buffer.create(0) :: buffer)");
            out += " if " + operations + "_typeof(" + e.sink + ") ~= \"buffer\" then " + operations +
                "_error(\"JSL sink buffer destination must be a buffer\") end local " + e.sink + "_len = " + operations + "_buffer.len(" + e.sink + ") ";
            out.anchor = node.sinkOffset.empty() ? node.sinkKind : node.sinkOffset;
            out += "local " + e.sink + "_at = ";
            if (node.sinkOffset.empty())
                out += "0";
            else
                site.sinkOffset = expression(out, node.sinkOffset, "(0 :: number)");
            out += " if " + operations + "_typeof(" + e.sink + "_at) ~= \"number\" or " + e.sink + "_at % 1 ~= 0 or " + e.sink +
                "_at < 0 then " + operations + "_error(\"JSL sink buffer offset must be a non-negative integer\") end ";
        }

        if (!e.sized)
            allocation(out, e);
        stages(out, e, 0);
        out.anchor = node.close;
        epilogue(out, e);
        site.call = {callBegin, out.size()};
        if (node.postfix)
            out += "]";
        out.sites.push_back(std::move(site));
        return;
    }
};
}

namespace
{
// The original offset of a generated position that ends a token (a statement's end, a body's
// start): the byte before it is the token's last, and a copy maps affinely.
size_t originalEnd(const std::vector<Segment>& segments, size_t generated)
{
    auto it = std::upper_bound(segments.begin(), segments.end(), generated - 1, [](size_t at, const Segment& s) { return at < s.begin; });
    if (generated == 0 || it == segments.begin()) return 0;
    const Segment& segment = *--it;
    return segment.copied ? segment.originalBegin + (generated - segment.begin) : segment.originalEnd;
}

size_t originalBegin(const std::vector<Segment>& segments, size_t generated)
{
    auto it = std::upper_bound(segments.begin(), segments.end(), generated, [](size_t at, const Segment& s) { return at < s.begin; });
    if (it == segments.begin()) return 0;
    const Segment& segment = *--it;
    return segment.copied ? segment.originalBegin + (generated - segment.begin) : segment.originalBegin;
}

bool copied(const std::vector<Segment>& segments, size_t generated)
{
    auto it = std::upper_bound(segments.begin(), segments.end(), generated, [](size_t at, const Segment& s) { return at < s.begin; });
    return it != segments.begin() && (--it)->copied;
}

// A comprehension that is a whole `return` value gets, as its annotation, the one type the
// function it returns from declares as its result, read from Luau's parse of a first lowering.
// A function with no declared result, or a pack of other than one type, leaves it untyped.
void returnTypes(const Text& first, std::string_view source, Document& document)
{
    std::unordered_map<size_t, size_t> calls; // Generated call begin -> comprehension index.
    for (const ComprehensionSite& site : first.sites)
        if (document.comprehensions[site.comprehension].returned)
            calls.emplace(site.call.begin, site.comprehension);
    if (calls.empty()) return;
    Luau::Allocator allocator;
    Luau::AstNameTable names(allocator);
    const Luau::ParseResult parsed = Luau::Parser::parse(first.text.data(), first.text.size(), names, allocator);
    if (!parsed.root) return;
    std::vector<size_t> starts{0};
    for (size_t i = 0; i < first.text.size(); ++i)
        if (first.text[i] == '\n') starts.push_back(i + 1);
    const auto offset = [&](Luau::Position p) { return p.line < starts.size() ? starts[p.line] + p.column : first.text.size(); };
    struct Finder final : Luau::AstVisitor
    {
        std::vector<Luau::AstExprFunction*> functions;
        std::function<void(Luau::AstExprCall*, Luau::AstExprFunction*)> found;
        bool visit(Luau::AstExprFunction* node) override
        {
            functions.push_back(node);
            node->body->visit(this);
            functions.pop_back();
            return false;
        }
        bool visit(Luau::AstStatReturn* node) override
        {
            if (node->list.size == 1 && !functions.empty())
                if (auto* call = node->list.data[0]->as<Luau::AstExprCall>())
                    found(call, functions.back());
            return true;
        }
    } finder;
    finder.found = [&](Luau::AstExprCall* call, Luau::AstExprFunction* function) {
        auto it = calls.find(offset(call->location.begin));
        auto* pack = function->returnAnnotation ? function->returnAnnotation->as<Luau::AstTypePackExplicit>() : nullptr;
        if (it == calls.end() || !pack || pack->typeList.types.size != 1 || pack->typeList.tailType)
            return;
        const Luau::Location type = pack->typeList.types.data[0]->location;
        const size_t begin = offset(type.begin), end = offset(type.end);
        const Range original{originalBegin(first.segments, begin), originalEnd(first.segments, end)};
        // The result type lies outside every construct, so it is copied: the same bytes.
        if (original.end < original.begin || source.substr(original.begin, original.end - original.begin) !=
            std::string_view(first.text).substr(begin, end - begin))
            return;
        document.comprehensions[it->second].annotation = original;
    };
    parsed.root->visit(&finder);
}

bool bindsName(const Pattern& root)
{
    // Walked without recursion: a field binds a name, or a nested record of it does.
    std::vector<const Pattern*> pending{&root};
    while (!pending.empty())
    {
        const Pattern* pattern = pending.back();
        pending.pop_back();
        for (const PatternField& field : pattern->fields)
        {
            if (!field.target.record) return true;
            pending.push_back(&field.target);
        }
    }
    return false;
}

// Luau owns where a declaration's value ends and where a function body starts. The first
// lowering names every pattern by its holder; Luau's parse of it finds each holder's declaration
// or parameter, and the field reads go exactly there in the second lowering. Luau also owns whether
// a name `export` before a declaration is its keyword: the first lowering leaves it in place.
void locate(const Text& first, const std::function<std::string(const Pattern&)>& holder, Document& document)
{
    std::unordered_map<std::string, size_t> locals, parameters;
    for (size_t k = 0; k < document.locals.size(); ++k)
        locals.emplace(holder(document.locals[k].pattern), k);
    for (size_t k = 0; k < document.parameters.size(); ++k)
        parameters.emplace(holder(document.parameters[k].pattern), k);
    Luau::Allocator allocator;
    Luau::AstNameTable names(allocator);
    const Luau::ParseResult parsed = Luau::Parser::parse(first.text.data(), first.text.size(), names, allocator);
    if (!parsed.root) return;
    std::vector<size_t> starts{0};
    for (size_t i = 0; i < first.text.size(); ++i)
        if (first.text[i] == '\n') starts.push_back(i + 1);
    const auto offset = [&](Luau::Position p) { return p.line < starts.size() ? starts[p.line] + p.column : first.text.size(); };
    struct Finder final : Luau::AstVisitor
    {
        std::function<void(Luau::AstStatLocal*)> local;
        std::function<void(Luau::AstExprFunction*)> function;
        bool visit(Luau::AstStatLocal* node) override { local(node); return true; }
        bool visit(Luau::AstExprFunction* node) override { function(node); return true; }
    } finder;
    finder.local = [&](Luau::AstStatLocal* node) {
        if (node->vars.size == 0) return;
        auto it = locals.find(node->vars.data[0]->name.value);
        if (it == locals.end()) return;
        LocalPattern& local = document.locals[it->second];
        // Luau counts a ';' to the statement it ends. One that separates a construct from this
        // declaration is that construct's, and the reads go before it.
        size_t end = offset(node->location.end);
        if (end > 0 && first.text[end - 1] == ';' && node->values.size > 0 && !copied(first.segments, end - 1))
            end = offset(node->values.data[node->values.size - 1]->location.end);
        local.extract = originalEnd(first.segments, end);
        if (node->values.size > 1)
        {
            const size_t at = originalBegin(first.segments, offset(node->values.data[1]->location.begin));
            document.errors.push_back({{at, at}, "a record pattern declaration binds exactly one pattern to one value"});
        }
        if (node->isExported)
        {
            local.exported = local.exportName;
            if (local.pattern.complete && !bindsName(local.pattern))
                document.errors.push_back({local.pattern.range, "an exported record pattern must bind at least one name"});
        }
        locals.erase(it); // A holder is declared once; later same-named locals are not it.
    };
    finder.function = [&](Luau::AstExprFunction* node) {
        for (Luau::AstLocal* argument : node->args)
        {
            auto it = parameters.find(argument->name.value);
            if (it == parameters.end()) continue;
            document.parameters[it->second].extract = originalEnd(first.segments, offset(node->body->location.begin));
            parameters.erase(it);
        }
    };
    parsed.root->visit(&finder);
}

void merge(std::vector<PatternSite>& sites, std::vector<std::pair<size_t, PatternSite>>& entries)
{
    for (auto& [index, entry] : entries)
    {
        PatternSite& site = sites.at(index);
        if (!entry.holder.empty()) site.holder = entry.holder;
        if (entry.boundary != SIZE_MAX) site.boundary = entry.boundary;
        for (auto [into, from] : {std::pair{&site.declarations, &entry.declarations}, std::pair{&site.targets, &entry.targets},
                 std::pair{&site.reads, &entry.reads}, std::pair{&site.probes, &entry.probes}})
            into->insert(into->end(), from->begin(), from->end());
    }
}
}

LoweredSource lower(std::string_view source, bool recovery, bool fuseLength, const std::vector<Range>& bufferGenerators,
    bool dynamicGenerators, const std::vector<size_t>& localFilters, bool estimated, bool constructs, const Bindings& bindings,
    size_t nestingLimit)
{
    Candidates candidates;
    if (constructs) candidates = scanConstructs(source);
    if (constructs && candidates.empty())
    {
        // Whoever asks has a lowering without constructs already.
        LoweredSource none;
        none.source = std::string(source);
        return none;
    }
    // The masked source stands for the source until every boundary in it is known.
    const std::string_view given = source;
    const std::string_view structure = constructs ? std::string_view(candidates.masked) : source;
    Document document = parseSurface(structure, &candidates.masks);
    const bool patterns = !document.locals.empty() || !document.parameters.empty();
    LoweredSource result;
    result.constructs = constructs;
    if (constructs && document.comments.empty()) document.comments = comments(source);
    if ((document.comprehensions.empty() && document.slices.empty() && !patterns && !constructs) || (!recovery && !document.errors.empty()))
    {
        result.source = std::string(source);
        result.document = std::move(document);
        return result;
    }
    // The frontend's estimates are used only when every pattern has one; otherwise, or when not
    // asked to estimate, or when a name `export` comes right before a pattern, Luau's parse of a
    // first lowering locates every boundary and says which of those names are the keyword.
    const auto known = [](const auto& list) {
        return std::all_of(list.begin(), list.end(), [](const auto& pattern) { return pattern.extract != SIZE_MAX; });
    };
    const bool exportNames = std::any_of(document.locals.begin(), document.locals.end(),
        [](const LocalPattern& local) { return !local.exportName.empty(); });
    result.estimated = patterns && estimated && !exportNames && !constructs && known(document.locals) && known(document.parameters);
    // Luau reads the masked source with the masks that take more room than the source gave them.
    if (constructs) document.rewrites = candidates.masks;
    if (patterns && !result.estimated)
    {
        for (auto& local : document.locals) local.extract = SIZE_MAX;
        for (auto& parameter : document.parameters) parameter.extract = SIZE_MAX;
        Lowerer first(structure, document, recovery, fuseLength, bufferGenerators, dynamicGenerators, localFilters, nestingLimit);
        locate(first.lower(), [&](const Pattern& pattern) { return first.holder(pattern); }, document);
        if (!recovery && !document.errors.empty())
        {
            result.source = std::string(source);
            result.document = std::move(document);
            return result;
        }
    }
    if (constructs)
    {
        // Recovery, so that a hole elsewhere never hides a construct's structure.
        const std::vector<Range> noBuffers; // The lowerer keeps a reference.
        const std::vector<size_t> noFilters;
        Lowerer first(structure, document, true, false, noBuffers, false, noFilters, nestingLimit);
        const Text text = first.lower();
        std::vector<Rewrite> masks = std::move(document.rewrites);
        document.rewrites.clear();
        std::vector<std::pair<Range, Range>> calls;
        for (const SliceSite& site : text.sliceSites)
            calls.emplace_back(site.call, document.slices[site.slice].range);
        locateConstructs(candidates, given, text.text, text.segments, calls, dynamicGenerators ? Rewrite::Compile : Rewrite::Types,
            document, bindings);

        if (!fuseLength)
        {
            // The masked source's tree: its patterns are read as any other.
            document.rewrites = std::move(masks);
            for (LocalPattern& local : document.locals) local.layout = false;
        }

        if (!recovery && !document.errors.empty())
        {
            result.source = std::string(source);
            result.document = std::move(document);
            return result;
        }
        if (!fuseLength) source = structure;
    }
    // Analysis types a comprehension that is a whole `return` value by the declared result of
    // the function it returns from; which function that is, Luau's parse of a first lowering says.
    if (!dynamicGenerators && std::any_of(document.comprehensions.begin(), document.comprehensions.end(),
                                  [](const Comprehension& c) { return c.returned && c.annotation.empty(); }))
    {
        Lowerer first(source, document, recovery, fuseLength, bufferGenerators, dynamicGenerators, localFilters, nestingLimit);
        returnTypes(first.lower(), source, document);
    }
    Lowerer lowerer(source, document, recovery, fuseLength, bufferGenerators, dynamicGenerators, localFilters, nestingLimit);
    Text output = lowerer.lower();
    if (const auto deep = lowerer.tooDeep())
    {
        document.errors.push_back({{*deep, *deep}, "surface nesting limit exceeded (" + std::to_string(nestingLimit) + ")"});
        if (!recovery)
        {
            result.source = std::string(source);
            result.document = std::move(document);
            return result;
        }
    }
    result.map = SourceMap(given, output.text, std::move(output.segments));
    result.source = std::move(output.text);
    result.sites = std::move(output.sites);
    result.sliceSites = std::move(output.sliceSites);
    result.preludeStatements = lowerer.prelude();
    result.pendingLocalFilters = std::move(lowerer.pendingLocalFilters);
    result.assumedLocalFilters = std::move(lowerer.assumedLocalFilters);
    result.localSites.resize(document.locals.size());
    result.parameterSites.resize(document.parameters.size());
    merge(result.localSites, output.localSites);
    merge(result.parameterSites, output.parameterSites);
    result.document = std::move(document);
    return result;
}

bool constructsNeeded(const LoweredSource& lowered, std::string_view source)
{
    if (lowered.constructs || !mayHaveConstructs(source)) return false;
    if (!lowered.document.errors.empty()) return true;
    Luau::Allocator allocator;
    Luau::AstNameTable names(allocator);
    return !Luau::Parser::parse(lowered.source.data(), lowered.source.size(), names, allocator).errors.empty();
}

bool boundariesHold(const LoweredSource& lowered, const Luau::ParseResult& parsed)
{
    return boundariesHold(lowered, parsed.root);
}

bool boundariesHold(const LoweredSource& lowered, const Luau::AstStatBlock* root)
{
    if (!lowered.estimated)
        return true;
    if (!root)
        return false;
    // Each holder, by where its name was generated, with the boundary its reads were inserted
    // at. A holder's local is found by its location: no names are compared.
    struct Expected
    {
        size_t holder = 0;
        size_t boundary = 0;
        bool parameter = false;
        bool seen = false;
    };
    std::vector<Expected> expected;
    for (const auto* sites : {&lowered.localSites, &lowered.parameterSites})
        for (const PatternSite& site : *sites)
        {
            if (site.holder.empty() || site.boundary == SIZE_MAX)
                return false;
            expected.push_back({site.holder.begin, site.boundary, sites == &lowered.parameterSites});
        }
    std::sort(expected.begin(), expected.end(), [](const Expected& a, const Expected& b) { return a.holder < b.holder; });
    const std::string_view text = lowered.source;
    std::vector<size_t> starts{0};
    for (size_t at = text.find('\n'); at != std::string_view::npos; at = text.find('\n', at + 1))
        starts.push_back(at + 1);
    struct Check final : Luau::AstVisitor
    {
        std::vector<Expected>& expected;
        const std::vector<size_t>& starts;
        bool holds = true;
        Check(std::vector<Expected>& expected, const std::vector<size_t>& starts) : expected(expected), starts(starts) {}
        size_t offset(Luau::Position p) const { return p.line < starts.size() ? starts[p.line] + p.column : SIZE_MAX; }
        Expected* find(Luau::AstLocal* local, bool parameter)
        {
            const size_t at = offset(local->location.begin);
            auto it = std::lower_bound(expected.begin(), expected.end(), at, [](const Expected& e, size_t value) { return e.holder < value; });
            return it != expected.end() && it->holder == at && it->parameter == parameter && !it->seen ? &*it : nullptr;
        }
        bool visit(Luau::AstStatLocal* node) override
        {
            if (node->vars.size != 0)
                if (Expected* e = find(node->vars.data[0], false))
                {
                    e->seen = true;
                    holds = holds && node->values.size == 1 && offset(node->location.end) == e->boundary;
                }
            return true;
        }
        bool visit(Luau::AstExprFunction* node) override
        {
            for (Luau::AstLocal* argument : node->args)
                if (Expected* e = find(argument, true))
                {
                    e->seen = true;
                    holds = holds && offset(node->body->location.begin) == e->boundary;
                }
            return true;
        }
    } check(expected, starts);
    const_cast<Luau::AstStatBlock*>(root)->visit(&check); // Visiting reads; Luau's visit is not const.
    return check.holds && std::all_of(expected.begin(), expected.end(), [](const Expected& e) { return e.seen; });
}
}
