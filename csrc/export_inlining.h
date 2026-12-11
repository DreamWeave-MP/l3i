// This file is part of l3i and is licensed under MIT OR Apache-2.0.
// Copying a module's exports into the chunks that require it (`src/exports.rs`).
#pragma once

#include "Luau/Ast.h"
#include "Luau/ParseResult.h"

#include <functional>
#include <string>
#include <string_view>

namespace L3i::Exports
{
// What of a module may be copied, as `src/exports.rs` reads it. `result` is the parse of `lowered`,
// still in its coordinates; `remap` moves it to the source's, as the compile does, so that a
// function's line is the one its prototype records.
std::string candidates(Luau::ParseResult& result, std::string_view lowered, const std::function<void()>& remap);

// Rewrites the importer `result` (in source coordinates) with the copies `summaries` describes
// (`src/exports.rs` writes them). Returns the specifiers it used, hex-encoded, one per line.
std::string splice(Luau::ParseResult& result, Luau::AstNameTable& names, Luau::Allocator& allocator, std::string_view summaries);
} // namespace L3i::Exports
