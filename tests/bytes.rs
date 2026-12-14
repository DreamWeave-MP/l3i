//! `@dream/bytes` through Luau: searching, record strings, varints, the widths and orders
//! `buffer` lacks, the codecs, the digests, the text codecs, and (jit) the native lowering.

use l3i::Runtime;
use l3i::bytes::BytesExtension;
use l3i::extension::{RuntimePlan, RuntimePolicy};

fn runtime() -> Runtime {
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/bytes", "bytes").compat_global("@dream/bits64", "bits64"))
        .extension(BytesExtension)
        .finalize()
        .unwrap();
    Runtime::from_plan(&plan).unwrap()
}

#[test]
fn searching_comparing_and_slicing_work_on_buffers_and_strings() {
    runtime()
        .exec(
            "local hay = 'the quick brown fox jumps over the lazy dog' \
             assert(bytes.find(hay, 'quick') == 4, 'find') \
             assert(bytes.find(hay, 'the', 1) == 31, 'find from start') \
             assert(bytes.find(hay, 'cat') == nil, 'absent') \
             assert(bytes.find(hay, '') == 0 and bytes.find(hay, '', 5) == 5, 'empty needle') \
             assert(bytes.find(hay, 'dog', 100) == nil, 'start past the end') \
             assert(bytes.rfind(hay, 'the') == 31 and bytes.rfind(hay, 'the', 20) == 0, 'rfind') \
             assert(bytes.count('aaaa', 'aa') == 2 and bytes.count(hay, '') == 0, 'count') \
             local buf = buffer.fromstring(hay) \
             assert(bytes.find(buf, buffer.fromstring('fox')) == 16, 'buffers on both sides') \
             assert(bytes.equals(buf, hay) and not bytes.equals(buf, 'the'), 'equals') \
             assert(bytes.compare('abc', 0, 'abd', 0, 3) == -1 and bytes.compare('abc', 1, 'xbc', 1, 2) == 0 and bytes.compare('b', 0, 'a', 0, 1) == 1, 'compare') \
             local ok, err = pcall(bytes.compare, 'abc', 2, 'abc', 0, 2) assert(not ok and err:find('past the end'), err) \
             assert(bytes.startsWith(hay, 'the') and bytes.startsWith(hay, 'quick', 4) and not bytes.startsWith(hay, 'quick'), 'startsWith') \
             local piece = bytes.slice(hay, 16, 3) \
             assert(type(piece) == 'buffer' and buffer.tostring(piece) == 'fox', 'slice') \
             local ok2, err2 = pcall(bytes.slice, hay, 40, 10) assert(not ok2 and err2:find('10 bytes at offset 40'), err2) \
             assert(bytes.toHex('\\0\\255ab') == '00ff6162', 'toHex') \
             assert(buffer.tostring(bytes.fromHex('00 FF 61 62')) == '\\0\\255ab', 'fromHex') \
             local ok3, err3 = pcall(bytes.fromHex, 'abc') assert(not ok3 and err3:find('odd'), err3) \
             local ok4, err4 = pcall(bytes.fromHex, 'zz') assert(not ok4 and err4:find('not a hex digit'), err4)",
        )
        .unwrap();
}

/// `translate` normalizes by the rules table `intern.new` takes, hands back the same string when
/// nothing changes, and keeps bytes that aren't UTF-8.
#[test]
fn translate_normalizes_by_rules_and_returns_unchanged_text_as_is() {
    runtime()
        .exec(
            "local path = { nocase = true, replace = { ['\\\\'] = '/' } } \
             assert(bytes.translate('Meshes\\\\X\\\\Rock.NIF', path) == 'meshes/x/rock.nif') \
             local plain = 'already/plain' assert(rawequal(bytes.translate(plain, path), plain), 'unchanged') \
             assert(bytes.translate('', path) == '' and bytes.translate('Same') == 'Same', 'empty and no rules') \
             assert(bytes.translate('A\\255B', { nocase = true }) == 'a\\255b', 'other bytes kept') \
             assert(bytes.translate('A\\\\', { nocase = true, replace = { A = 'Z' } }) == 'Z\\\\', 'a replaced byte is not also lowered') \
             assert(bytes.translate('\\\\\\\\Data//Files\\\\', { nocase = true, replace = { ['\\\\'] = '/' }, collapse = '/', trimStart = '/' }) == 'data/files/', 'collapse and trim') \
             assert(bytes.translate('a//b//', { collapse = '/', trimEnd = '/' }) == 'a/b', 'trimEnd') \
             local ok, err = pcall(bytes.translate, 'x', { replace = { ab = 'a' } }) assert(not ok and err:find('one%-byte'), err) \
             ok, err = pcall(bytes.translate, 'x', { collapse = '//' }) assert(not ok and err:find('one byte'), err) \
             ok, err = pcall(bytes.translate, 'x', { colapse = '/' }) assert(not ok and err:find('colapse'), err) \
             local compiled = bytes.rules(path) \
             assert(bytes.translate('A\\\\B', compiled) == 'a/b' and rawequal(bytes.translate(plain, compiled), plain), 'compiled') \
             assert(tostring(compiled):find('dream.bytes.Rules') and not pcall(bytes.rules, { nocase = 1 }), 'rules') \
             ok, err = pcall(bytes.translate, buffer.create(1), path) assert(not ok and err:find('must be a string'), err)",
        )
        .unwrap();
}

/// The RFC 4648 test vectors, a range of a buffer, and what isn't base64.
#[test]
fn base64_matches_the_rfc_vectors_and_refuses_what_isnt_base64() {
    runtime()
        .exec(
            "local vectors = { [''] = '', f = 'Zg==', fo = 'Zm8=', foo = 'Zm9v', foob = 'Zm9vYg==', fooba = 'Zm9vYmE=', foobar = 'Zm9vYmFy' } \
             for plain, encoded in vectors do \
               assert(bytes.toBase64(plain) == encoded, plain) \
               assert(buffer.tostring(bytes.fromBase64(encoded)) == plain, encoded) \
             end \
             local all = buffer.create(256) for i = 0, 255 do buffer.writeu8(all, i, i) end \
             assert(buffer.tostring(bytes.fromBase64(bytes.toBase64(all))) == buffer.tostring(all), 'every byte') \
             assert(bytes.toBase64(all, 1, 2) == 'AQI=' and bytes.toBase64('xfoobar', 1) == 'Zm9vYmFy', 'ranges') \
             local ok, err = pcall(bytes.toBase64, 'abc', 2, 5) assert(not ok and err:find('past the end'), err) \
             local ok2, err2 = pcall(bytes.fromBase64, 'Zm9') assert(not ok2 and err2:find('multiple of four'), err2) \
             local ok3, err3 = pcall(bytes.fromBase64, 'Zm=v') assert(not ok3 and err3:find('is not base64'), err3) \
             local ok4, err4 = pcall(bytes.fromBase64, 'Zm9*') assert(not ok4 and err4:find('byte 42 at 3'), err4)",
        )
        .unwrap();
}

#[test]
fn record_strings_and_varints_round_trip() {
    runtime()
        .exec(
            "local buf = buffer.create(64) \
             local next = bytes.writeCString(buf, 0, 'name') assert(next == 5, 'terminator counted') \
             local text, after = bytes.readCString(buf, 0) assert(text == 'name' and after == 5, 'readCString') \
             next = bytes.writeCString(buf, 8, 'ab', 8) assert(next == 16, 'fixed field') \
             assert(buffer.readu8(buf, 10) == 0 and buffer.readu8(buf, 15) == 0, 'padded with NUL') \
             text, after = bytes.readCString(buf, 8, 8) assert(text == 'ab' and after == 16, 'fixed field read') \
             text, after = bytes.readCString('abc', 0) assert(text == 'abc' and after == 3, 'unterminated runs to the end') \
             text, after = bytes.readCString('abcdef', 1, 3) assert(text == 'bcd' and after == 4, 'full field, no NUL') \
             local ok, err = pcall(bytes.writeCString, buf, 0, 'toolong', 4) assert(not ok and err:find('do not fit'), err) \
             local ok2, err2 = pcall(bytes.writeCString, buf, 0, 'a\\0b') assert(not ok2 and err2:find('contains a NUL'), err2) \
             local ok3, err3 = pcall(bytes.readCString, buf, 64, 1) assert(not ok3 and err3:find('past the end'), err3) \
             -- Varints: the encodings of 300 and -1 are the protobuf ones. \
             next = bytes.writeVarint(buf, 0, 300) assert(next == 2, 'two bytes') \
             assert(buffer.readu8(buf, 0) == 0xAC and buffer.readu8(buf, 1) == 0x02, 'LEB128 bytes') \
             local value, after2 = bytes.readVarint(buf, 0) assert(value == 300 and after2 == 2, 'readVarint') \
             next = bytes.writeVarint(buf, 0, -1) assert(next == 10, 'the full 64 bits take ten bytes') \
             local okBig, errBig = pcall(bytes.readVarint, buf, 0) assert(not okBig and errBig:find('above 2%^53') and errBig:find('readVarint64'), errBig) \
             assert(bytes.readVarint64(buf, 0) == bits64.fromHex('ffffffffffffffff'), 'all ones round trip as Bits64') \
             next = bytes.writeVarint64(buf, 0, bits64.fromHex('8000000000000001')) assert(next == 10, 'writeVarint64') \
             assert(bytes.readVarint64(buf, 0) == bits64.fromHex('8000000000000001'), 'readVarint64') \
             bytes.writeVarint(buf, 0, 2^53) assert(bytes.readVarint(buf, 0) == 2^53, '2^53 is a number') \
             bytes.writeVarint64(buf, 0, bits64.fromParts(0x200000, 1)) assert(not pcall(bytes.readVarint, buf, 0), '2^53 + 1 is not') \
             next = bytes.writeSignedVarint(buf, 0, -1) assert(next == 1 and buffer.readu8(buf, 0) == 0x7F, 'signed -1') \
             next = bytes.writeSignedVarint(buf, 0, -123456) \
             value, after2 = bytes.readSignedVarint(buf, 0) assert(value == -123456 and after2 == next, 'signed round trip') \
             next = bytes.writeSignedVarint(buf, 0, 64) assert(next == 2, 'sign bit forces a second byte') \
             assert(bytes.readSignedVarint(buf, 0) == 64) \
             buffer.fill(buf, 0, 0xFF, 11) \
             local ok4, err4 = pcall(bytes.readVarint, buf, 0) assert(not ok4 and err4:find('overflows'), err4) \
             local ok5, err5 = pcall(bytes.readVarint, buffer.fromstring('\\128'), 0) assert(not ok5 and err5:find('unterminated'), err5)",
        )
        .unwrap();
}

#[test]
fn the_widths_and_orders_buffer_lacks_agree_with_buffer_and_with_the_receiver() {
    runtime()
        .exec(
            "local buf = buffer.create(32) \
             local B = bytes.math() \
             -- Big-endian 16 and 32: the same bits buffer writes little-endian, reversed. \
             bytes.writeu16be(buf, 0, 0x1234) assert(buffer.readu8(buf, 0) == 0x12 and buffer.readu8(buf, 1) == 0x34, 'be16 bytes') \
             assert(bytes.readu16be(buf, 0) == 0x1234 and B:readu16be(buf, 0) == 0x1234, 'readu16be') \
             bytes.writei16be(buf, 0, -2) assert(bytes.readi16be(buf, 0) == -2 and bytes.readu16be(buf, 0) == 0xFFFE, 'signed 16') \
             bytes.writeu32be(buf, 0, 0xDEADBEEF) assert(bytes.readu32be(buf, 0) == 0xDEADBEEF and buffer.readu32(buf, 0) == 0xEFBEADDE, 'be32') \
             assert(bytes.readi32be(buf, 0) == -559038737 and B:readi32be(buf, 0) == -559038737, 'signed 32') \
             bytes.writei32be(buf, 0, -1) assert(bytes.readu32be(buf, 0) == 0xFFFFFFFF, 'i32be of -1') \
             -- 24-bit, both orders. \
             bytes.writeu24(buf, 0, 0x010203) assert(buffer.readu8(buf, 0) == 3 and buffer.readu8(buf, 2) == 1, 'u24 little-endian bytes') \
             assert(bytes.readu24(buf, 0) == 0x010203 and B:readu24(buf, 0) == 0x010203, 'readu24') \
             bytes.writeu24be(buf, 0, 0x010203) assert(buffer.readu8(buf, 0) == 1 and buffer.readu8(buf, 2) == 3, 'u24be bytes') \
             assert(bytes.readu24be(buf, 0) == 0x010203 and B:readu24be(buf, 0) == 0x010203, 'readu24be') \
             bytes.writei24(buf, 0, -5) assert(bytes.readi24(buf, 0) == -5 and bytes.readu24(buf, 0) == 0xFFFFFB, 'signed 24') \
             bytes.writei24be(buf, 0, -70000) assert(bytes.readi24be(buf, 0) == -70000 and B:readi24be(buf, 0) == -70000, 'signed 24 be') \
             -- 64-bit integers and floats. \
             local pattern = bits64.fromHex('0102030405060708') \
             bytes.writei64be(buf, 0, pattern) assert(buffer.readu8(buf, 0) == 1 and buffer.readu8(buf, 7) == 8, 'i64be bytes') \
             assert(bytes.readi64be(buf, 0) == pattern and B:readi64be(buf, 0) == pattern, 'readi64be') \
             assert(typeof(bytes.readi64be(buf, 0)) == typeof(pattern), 'a Bits64') \
             assert(bits64.read(buf, 0) == bits64.fromHex('0807060504030201') and bits64.read(buf, 0, 'big') == pattern, 'little-endian sees the reverse') \
             bytes.writef32be(buf, 0, 1.5) assert(bytes.readf32be(buf, 0) == 1.5 and buffer.readu8(buf, 0) == 0x3F and buffer.readu8(buf, 1) == 0xC0, 'f32be') \
             bytes.writef64be(buf, 0, -0.125) assert(bytes.readf64be(buf, 0) == -0.125 and B:readf64be(buf, 0) == -0.125, 'f64be') \
             -- Half floats. \
             bytes.writef16(buf, 0, 1.0) assert(buffer.readu16(buf, 0) == 0x3C00 and bytes.readf16(buf, 0) == 1.0, 'f16 one') \
             bytes.writef16be(buf, 0, -2.0) assert(buffer.readu8(buf, 0) == 0xC0 and bytes.readf16be(buf, 0) == -2.0, 'f16be') \
             bytes.writef16(buf, 0, 65504) assert(bytes.readf16(buf, 0) == 65504, 'largest half') \
             bytes.writef16(buf, 0, 1e6) assert(bytes.readf16(buf, 0) == math.huge, 'overflow to infinity') \
             bytes.writef16(buf, 0, 0 / 0) local nan = bytes.readf16(buf, 0) assert(nan ~= nan, 'NaN survives') \
             B:writef16(buf, 2, 0.5) assert(B:readf16(buf, 2) == 0.5, 'receiver halves') \
             -- Strings are readable sources too. \
             assert(bytes.readu16be('\\1\\2', 0) == 0x0102 and bytes.readf32be(buffer.tostring(buf), 0) ~= nil, 'string sources') \
             -- Truncation matches buffer: the low bits of the integer form. \
             bytes.writeu16be(buf, 0, 0x12345) assert(bytes.readu16be(buf, 0) == 0x2345, 'truncated like buffer.writeu16') \
             -- Bounds: every width is checked with the name of the call. \
             local ok, err = pcall(bytes.readu32be, buf, 30) assert(not ok and err:find('bytes.readu32be: 4 bytes at offset 30 past the end %(length 32%)'), err) \
             local ok2, err2 = pcall(B.readi64be, B, buf, -1) assert(not ok2 and err2:find('negative offset'), err2) \
             local ok3, err3 = pcall(bytes.writef16, buf, 31, 1) assert(not ok3 and err3:find('bytes.writef16: 2 bytes at offset 31'), err3) \
             local ok4 = pcall(bytes.readu16be, buf, 1.5) assert(not ok4, 'a fractional offset is not exact')",
        )
        .unwrap();
}

#[test]
fn a_plan_runtime_lists_its_modules_as_registered() {
    assert!(runtime().registered_require_modules().iter().any(|module| module == "@dream/bytes"));
}

/// A RIFF-like file framed in one call: records, their fields checked, and every problem named.
#[test]
fn frame_walks_length_prefixed_chunks_and_names_what_stops_it() {
    runtime()
        .exec(
            "local function chunk(tag, header, payload) \
               return tag .. string.pack('<I4', #payload) .. string.rep('\\0', header - 8) .. payload \
             end \
             local fields = chunk('NAME', 8, 'id') .. chunk('DATA', 8, 'abcd') \
             local file = chunk('STAT', 16, fields) .. chunk('MISC', 16, '') \
             local layout = { header = 16, lengthAt = 4, inner = { header = 8, lengthAt = 4 } } \
             local spans, count, problem = bytes.frame(file, layout) \
             assert(count == 2 and problem == nil, 'two records') \
             assert(buffer.readu32(spans, 0) == 0 and buffer.readu32(spans, 4) == 16 + #fields, 'first') \
             assert(buffer.readu32(spans, 8) == 16 + #fields and buffer.readu32(spans, 12) == #file, 'second') \
             local _, inner = bytes.frame(file, { header = 8, lengthAt = 4 }, 16, 16 + #fields) \
             assert(inner == 2, 'a range') \
             local short = string.sub(file, 1, #file - 4) \
             local _, n, why, at = bytes.frame(short, layout) \
             assert(n == 1 and why == 'truncated' and at == 16 + #fields, why) \
             local long = string.sub(file, 1, 4) .. string.pack('<I4', 999) .. string.sub(file, 9) \
             local _, n2, why2, at2 = bytes.frame(long, layout) \
             assert(n2 == 0 and why2 == 'overrun' and at2 == 0, why2) \
             local bad = chunk('STAT', 16, chunk('NAME', 8, 'id') .. 'xyz') \
             local _, n3, why3, at3 = bytes.frame(bad, layout) \
             assert(n3 == 0 and why3 == 'innerTruncated' and at3 == 26, why3) \
             local png = string.pack('>I4', 3) .. 'IHDRabc' \
             local _, n4 = bytes.frame(png, { header = 8, lengthAt = 0, bigEndian = true }) \
             assert(n4 == 1, 'big-endian') \
             local ok, err = pcall(bytes.frame, file, { header = 4, lengthAt = 2 }) \
             assert(not ok and err:find('doesn.t fit'), err) \
             local ok2, err2 = pcall(bytes.frame, file, { header = 16, lengthAt = 4, size = 2 }) \
             assert(not ok2 and err2:find('size'), err2)",
        )
        .unwrap();
}

/// One pattern over one range and over many, Unicode-aware by default, bytes when asked.
#[cfg(feature = "bytes-regex")]
#[test]
fn regex_matches_ranges_and_many_spans_in_one_call() {
    runtime()
        .exec(
            "local re = bytes.regex([[\\b(position|positioncell)\\b]], { caseInsensitive = true }) \
             assert(re:isMatch('PositionCell 0 0 0 0 Balmora') and not re:isMatch('repositions'), 'isMatch') \
             assert(re:isMatch('xx Position', 3) and not re:isMatch('Position xx', 1), 'ranges') \
             local s, e = re:find('go Position now') assert(s == 3 and e == 11, 'find') \
             local s2 = re:find('go Position now', 2, 9) assert(s2 == 3, 'find in a range') \
             local text = 'Position A|nothing here|ok positioncell|' \
             local spans = buffer.create(24) \
             buffer.writeu32(spans, 0, 0) buffer.writeu32(spans, 4, 10) \
             buffer.writeu32(spans, 8, 11) buffer.writeu32(spans, 12, 23) \
             buffer.writeu32(spans, 16, 24) buffer.writeu32(spans, 20, 40) \
             local flags = re:matchSpans(text, spans) \
             assert(buffer.len(flags) == 3, 'one flag per span') \
             assert(buffer.readu8(flags, 0) == 1 and buffer.readu8(flags, 1) == 0 and buffer.readu8(flags, 2) == 1, 'flags') \
             assert(buffer.len(re:matchSpans(text, spans, 2)) == 2, 'a count') \
             local anchored = bytes.regex('^ok') \
             assert(buffer.readu8(anchored:matchSpans(text, spans), 2) == 1, '^ anchors to the span') \
             assert(bytes.regex('(?-u)\\\\xe9'):isMatch('caf\\233') and not bytes.regex('\\\\w$'):isMatch('caf\\233'), 'bytes') \
             local ok, err = pcall(bytes.regex, '(') assert(not ok and err:find('invalid pattern'), err) \
             local outside = buffer.create(8) buffer.writeu32(outside, 0, 0) buffer.writeu32(outside, 4, 99) \
             local ok2, err2 = pcall(re.matchSpans, re, text, outside) assert(not ok2 and err2:find('outside'), err2) \
             local ok3, err3 = pcall(re.matchSpans, re, text, spans, 4) assert(not ok3 and err3:find('holds 3'), err3)",
        )
        .unwrap();
}

#[cfg(feature = "bytes-codecs")]
#[test]
fn codecs_round_trip_and_decode_foreign_fixtures() {
    // Fixtures from Python 3.14: zstd.compress, lzma FORMAT_ALONE, lzma FORMAT_XZ (CRC32) and
    // gzip.compress, all of the same 144-byte payload.
    runtime()
        .exec(
            "local payload = string.rep('hello zstd, hello lzma, ', 6) \
             local function hex(h) return bytes.fromHex(h) end \
             assert(buffer.tostring(bytes.zstdDecompress(hex('28b52ffd2090dd00008068656c6c6f207a7374642c206c7a6d6103006f6702e091632509'))) == payload, 'zstd') \
             assert(buffer.tostring(bytes.lzmaDecompress(hex('5d00008000ffffffffffffffff00341949ee8de9185b6a698b936424a433162674d2afbdc1f189fffff8116000'))) == payload, 'lzma') \
             assert(buffer.tostring(bytes.lzmaDecompress(hex('fd377a585a0000016922de360200210116000000742fe5a3e0008f001a5d00341949ee8de9185b6a698b936424a433162674d2afbdb10e200000000084c8873b00013290010000000e325de33e300d8b020000000001595a'), { format = 'xz' })) == payload, 'xz') \
             assert(buffer.tostring(bytes.inflate(hex('1f8b08000000000002ffcb48cdc9c957a82a2e49d151c800b373aa7213616cfa8b030084c8873b90000000'), { format = 'gzip' })) == payload, 'gzip') \
             assert(buffer.tostring(bytes.inflate(hex('789ccb48cdc9c957a82a2e49d151c800b373aa7213616cfa8b0300868632d7'))) == payload, 'zlib from Python') \
             -- Round trips through our own encoders, every framing and a few levels. \
             local big = string.rep('The quick brown fox jumps over the lazy dog. ', 400) \
             for _, format in { 'zlib', 'raw', 'gzip' } do \
                 for _, level in { 0, 1, 6, 10 } do \
                     local packed = bytes.deflate(big, { format = format, level = level }) \
                     assert(buffer.tostring(bytes.inflate(packed, { format = format })) == big, format .. ' level ' .. level) \
                 end \
             end \
             assert(buffer.len(bytes.deflate(big)) < #big / 10, 'it compresses') \
             assert(buffer.tostring(bytes.inflate(bytes.deflate(big))) == big, 'defaults agree') \
             local block = bytes.lz4Compress(big) \
             assert(buffer.tostring(bytes.lz4Decompress(block, #big)) == big, 'lz4 block') \
             assert(buffer.tostring(bytes.lz4FrameDecompress(bytes.lz4FrameCompress(big))) == big, 'lz4 frame') \
             assert(buffer.tostring(bytes.lz4FrameDecompress(bytes.lz4FrameCompress(''))) == '', 'empty frame') \
             local zstd = bytes.zstdCompress(big) \
             assert(buffer.len(zstd) < #big / 10, 'zstd compresses') \
             assert(buffer.tostring(bytes.zstdDecompress(zstd)) == big, 'zstd round trip') \
             assert(buffer.tostring(bytes.zstdDecompress(bytes.zstdCompress(big, { level = 1 }))) == big, 'zstd level 1') \
             assert(buffer.tostring(bytes.zstdDecompress(bytes.zstdCompress(''))) == '', 'empty zstd frame') \
             assert(buffer.tostring(bytes.zstdCompress(big)) == buffer.tostring(zstd), 'zstd is deterministic') \
             local ok12, err12 = pcall(bytes.zstdCompress, big, { level = 3 }) assert(not ok12 and err12:find('bytes.zstdCompress: level 3 is not implemented'), err12) \
             -- Limits and corruption are errors in the call's name, never a truncated result. \
             local ok, err = pcall(bytes.inflate, bytes.deflate(big), { maxSize = 100 }) assert(not ok and err:find('bytes.inflate: output exceeds maxSize'), err) \
             local ok2, err2 = pcall(bytes.inflate, 'not deflate at all') assert(not ok2 and err2:find('corrupt'), err2) \
             local ok3, err3 = pcall(bytes.inflate, 'abc', { format = 'gzip' }) assert(not ok3 and err3:find('not a gzip stream'), err3) \
             local ok4, err4 = pcall(bytes.inflate, big, { format = 'bzip2' }) assert(not ok4 and err4:find('not zlib, raw or gzip'), err4) \
             local ok5, err5 = pcall(bytes.deflate, big, { level = 11 }) assert(not ok5 and err5:find('outside 0..=10'), err5) \
             local ok6, err6 = pcall(bytes.lz4Decompress, block, 10) assert(not ok6 and err6:find('bytes.lz4Decompress'), err6) \
             -- Caps hold while producing: a block size past maxSize allocates nothing, an LZMA stream stops at the byte that would exceed it. \
             local ok9, err9 = pcall(bytes.lz4Decompress, block, #big, { maxSize = 100 }) assert(not ok9 and err9:find('decompressedSize %d+ exceeds maxSize'), err9) \
             local ok10, err10 = pcall(bytes.lzmaDecompress, hex('5d00008000ffffffffffffffff00341949ee8de9185b6a698b936424a433162674d2afbdc1f189fffff8116000'), { maxSize = 100 }) assert(not ok10 and err10:find('bytes.lzmaDecompress: output exceeds maxSize'), err10) \
             local ok11, err11 = pcall(bytes.lzmaDecompress, hex('fd377a585a0000016922de360200210116000000742fe5a3e0008f001a5d00341949ee8de9185b6a698b936424a433162674d2afbdb10e200000000084c8873b00013290010000000e325de33e300d8b020000000001595a'), { format = 'xz', maxSize = 100 }) assert(not ok11 and err11:find('bytes.lzmaDecompress: output exceeds maxSize'), err11) \
             local ok7, err7 = pcall(bytes.zstdDecompress, 'garbage') assert(not ok7 and err7:find('bytes.zstdDecompress'), err7) \
             local ok8, err8 = pcall(bytes.deflate, big, { format = 'zlib', bogus = 1 }) assert(not ok8 and err8:find('bogus'), err8)",
        )
        .unwrap();
}

/// A runtime whose heap stops at `memory_bytes`, with `extension` for `@dream/bytes` and the
/// collector open to scripts.
#[cfg(feature = "bytes-codecs")]
fn runtime_with(extension: impl l3i::extension::Extension + 'static, memory_bytes: usize) -> Runtime {
    let limits = l3i::runtime::Limits { memory_bytes, ..l3i::runtime::Limits::default() };
    let plan = RuntimePlan::builder()
        .policy(RuntimePolicy::new().compat_global("@dream/bytes", "bytes").collectgarbage(true).limits(limits))
        .extension(extension)
        .finalize()
        .unwrap();
    Runtime::from_plan(&plan).unwrap()
}

/// The compressor has moved on by the time its output becomes a Luau buffer, so a buffer the
/// heap cannot hold loses bytes the stream needs: the deflater must not go on as if it hadn't.
#[cfg(feature = "bytes-codecs")]
#[test]
fn a_deflater_whose_output_cannot_be_delivered_fails_for_good() {
    let runtime = runtime_with(BytesExtension, 6 << 20);
    runtime
        .exec(
            "local deflater = bytes.deflater({ format = 'raw', level = 0 }) \
             local data = string.rep('x', 4 * 1024 * 1024) \
             local ok, err = pcall(deflater.write, deflater, data, 'sync') \
             assert(not ok, 'a stored block as large as the input did not fit, so the write failed') \
             data = nil \
             local again, problem = pcall(deflater.write, deflater, 'more') \
             assert(not again and tostring(problem):find('bytes.Deflater:write: the stream failed', 1, true), tostring(problem)) \
             local last, why = pcall(deflater.finish, deflater) \
             assert(not last and tostring(why):find('the stream failed', 1, true), tostring(why))",
        )
        .unwrap();
}

/// A runtime may hold only the host's number of live deflaters; the next is refused.
#[cfg(feature = "bytes-codecs")]
#[test]
fn a_runtime_holds_no_more_live_deflaters_than_its_host_allows() {
    let runtime = runtime_with(BytesExtension.with_max_deflaters(2), 0);
    runtime
        .exec(
            "local first, second = bytes.deflater(), bytes.deflater() \
             local ok, err = pcall(bytes.deflater) \
             assert(not ok and err:find('bytes.deflater: at most 2 deflaters may be live at once', 1, true), err) \
             assert(first and second, 'both still held')",
        )
        .unwrap();
    // The default is 32, and the limit belongs to each runtime: another starts with all of its own.
    let fresh = runtime_with(BytesExtension, 0);
    fresh
        .exec(
            "local held = {} \
             for i = 1, 32 do held[i] = bytes.deflater() end \
             local ok, err = pcall(bytes.deflater) \
             assert(not ok and err:find('at most 32', 1, true), err)",
        )
        .unwrap();
    let other = runtime_with(BytesExtension.with_max_deflaters(2), 0);
    other.exec("local a, b = bytes.deflater(), bytes.deflater()").unwrap();
}

/// Every way a stream ends gives its slot back: finishing, closing, a failure, and the collector
/// taking a deflater nobody ended.
#[cfg(feature = "bytes-codecs")]
#[test]
fn a_deflater_gives_its_slot_back_however_its_stream_ends() {
    let runtime = runtime_with(BytesExtension.with_max_deflaters(1), 0);
    runtime
        .exec(
            "local finished = bytes.deflater() \
             finished:finish('data') \
             local closed = bytes.deflater() \
             closed:close() \
             local dropped = bytes.deflater() \
             dropped:write('pending') \
             assert(not pcall(bytes.deflater), 'the dropped one still holds the slot') \
             dropped = nil \
             collectgarbage('collect') \
             local last = bytes.deflater() \
             assert(buffer.tostring(bytes.inflate(last:finish('ok'))) == 'ok', 'the collected slot came back')",
        )
        .unwrap();
}

/// A stream that cannot deliver its output fails, and its slot comes back with it.
#[cfg(feature = "bytes-codecs")]
#[test]
fn a_failed_deflater_gives_its_slot_back() {
    let runtime = runtime_with(BytesExtension.with_max_deflaters(1), 6 << 20);
    runtime
        .exec(
            "local deflater = bytes.deflater({ format = 'raw', level = 0 }) \
             local data = string.rep('x', 4 * 1024 * 1024) \
             assert(not pcall(deflater.write, deflater, data, 'sync'), 'the output did not fit') \
             data = nil \
             collectgarbage('collect') \
             local fresh = bytes.deflater() \
             assert(buffer.tostring(bytes.inflate(fresh:finish('ok'))) == 'ok', 'the failed slot came back') \
             assert(deflater, 'the failed deflater is still referenced')",
        )
        .unwrap();
}

/// `close` abandons a stream without output, as a caller cancelling or failing to write does;
/// it is idempotent and harmless on a stream that already ended, and nothing writes after it.
#[cfg(feature = "bytes-codecs")]
#[test]
fn closing_a_deflater_abandons_its_stream_and_refuses_what_follows() {
    let runtime = runtime_with(BytesExtension, 0);
    runtime
        .exec(
            "local deflater = bytes.deflater({ format = 'gzip' }) \
             deflater:write('half a stream') \
             assert(deflater:close() == nil, 'close returns nothing') \
             deflater:close() \
             local ok, err = pcall(deflater.write, deflater, 'more') \
             assert(not ok and err:find('bytes.Deflater:write: the stream is closed', 1, true), err) \
             local ok2, err2 = pcall(deflater.finish, deflater) \
             assert(not ok2 and err2:find('bytes.Deflater:finish: the stream is closed', 1, true), err2) \
             local done = bytes.deflater() \
             local packed = done:finish('whole') \
             done:close() \
             local ok3, err3 = pcall(done.write, done, 'more') \
             assert(not ok3 and err3:find('the stream is finished', 1, true), err3) \
             assert(buffer.tostring(bytes.inflate(packed)) == 'whole', 'closing after finish changes nothing')",
        )
        .unwrap();
}

// The script is one line (each `\` joins the next), so its comments are block comments: a `--`
// comment would swallow every statement after it.
#[cfg(feature = "bytes-codecs")]
#[test]
fn a_deflater_writes_one_stream_in_pieces_and_matches_whole_buffer_deflate() {
    runtime()
        .exec(
            "--[[ Text, then bytes from an LCG, then a long run: several blocks of each kind of input. ]] \
             local parts, seed = { string.rep('The quick brown fox jumps over the lazy dog. ', 1500) }, 1 \
             local noise = buffer.create(70000) \
             for i = 0, 69999 do seed = (seed * 1103515245 + 12345) % 2147483648 buffer.writeu8(noise, i, seed // 65536 % 256) end \
             table.insert(parts, buffer.tostring(noise)) \
             table.insert(parts, string.rep('a', 100000)) \
             local big = table.concat(parts) \
             local small = string.sub(big, 1, 3000) \
             local function stream(data, options, step, flush) \
                 local deflater, out = bytes.deflater(options), {} \
                 for at = 1, #data, step do table.insert(out, buffer.tostring(deflater:write(string.sub(data, at, at + step - 1), flush))) end \
                 table.insert(out, buffer.tostring(deflater:finish())) \
                 return table.concat(out) \
             end \
             for _, format in { 'zlib', 'raw', 'gzip' } do \
                 for _, level in { 0, 1, 6, 10 } do \
                     local options = { format = format, level = level } \
                     local whole = buffer.tostring(bytes.deflate(big, options)) \
                     local label = format .. ' level ' .. level \
                     assert(buffer.tostring(bytes.deflater(options):finish(big)) == whole, label .. ': finish takes the input') \
                     for _, step in { #big, 65537, 4096, 7 } do \
                         assert(stream(big, options, step) == whole, label .. ' in pieces of ' .. step) \
                     end \
                     assert(stream(small, options, 1) == buffer.tostring(bytes.deflate(small, options)), label .. ' a byte at a time') \
                     assert(buffer.tostring(bytes.deflater(options):finish()) == buffer.tostring(bytes.deflate('', options)), label .. ' empty') \
                     assert(buffer.tostring(bytes.inflate(bytes.deflater(options):finish(), { format = format })) == '', label .. ' empty round trip') \
                     for _, flush in { 'sync', 'full' } do \
                         local flushed = stream(big, options, 10000, flush) \
                         assert(buffer.tostring(bytes.inflate(flushed, { format = format })) == big, label .. ' with ' .. flush .. ' flushes') \
                     end \
                 end \
             end \
             assert(stream(big, nil, 4096) == buffer.tostring(bytes.deflate(big)), 'defaults agree') \
             --[[ Without a flush, a small write is held back; a sync flush hands it over, ending on the empty stored block. ]] \
             local held = bytes.deflater({ format = 'raw' }) \
             assert(buffer.len(held:write('hello')) == 0, 'nothing ready yet') \
             local synced = held:write(' world', 'sync') \
             assert(bytes.toHex(bytes.slice(synced, buffer.len(synced) - 4, 4)) == '0000ffff', 'sync flush marker') \
             local rest = held:finish() \
             assert(buffer.tostring(bytes.inflate(buffer.tostring(synced) .. buffer.tostring(rest), { format = 'raw' })) == 'hello world', 'flushed round trip') \
             --[[ The gzip trailer covers every piece, and a gzip stream starts with its header even when the first write is empty. ]] \
             local gz = bytes.deflater({ format = 'gzip' }) \
             local head = buffer.tostring(gz:write('')) \
             assert(bytes.toHex(head) == '1f8b08000000000000ff', 'gzip header first') \
             local packed = head .. buffer.tostring(gz:write('abc')) .. buffer.tostring(gz:write(buffer.fromstring('def'))) .. buffer.tostring(gz:finish('ghi')) \
             assert(buffer.tostring(bytes.inflate(packed, { format = 'gzip' })) == 'abcdefghi', 'gzip pieces') \
             assert(packed == buffer.tostring(bytes.deflate('abcdefghi', { format = 'gzip' })), 'gzip pieces match') \
             --[[ A finished stream takes nothing more; options are checked as deflate checks them. ]] \
             local ok, err = pcall(gz.write, gz, 'more') assert(not ok and err:find('bytes.Deflater:write: the stream is finished'), err) \
             local ok2, err2 = pcall(gz.finish, gz) assert(not ok2 and err2:find('bytes.Deflater:finish: the stream is finished'), err2) \
             local open = bytes.deflater() \
             local ok3, err3 = pcall(open.write, open, 'x', 'partial') assert(not ok3 and err3:find(\"flush 'partial' is not none, sync or full\"), err3) \
             assert(buffer.tostring(bytes.inflate(open:finish())) == '', 'a refused flush writes nothing') \
             local ok4, err4 = pcall(bytes.deflater, { level = 11 }) assert(not ok4 and err4:find('bytes.deflater: level 11 is outside 0..=10'), err4) \
             local ok5, err5 = pcall(bytes.deflater, { format = 'bzip2' }) assert(not ok5 and err5:find('not zlib, raw or gzip'), err5) \
             local ok6, err6 = pcall(bytes.deflater, { bogus = 1 }) assert(not ok6 and err6:find('bogus'), err6)",
        )
        .unwrap();
}

#[cfg(feature = "bytes-digests")]
#[test]
fn digests_match_their_published_vectors_and_the_hasher_matches_one_shot() {
    runtime()
        .exec(
            "local fox = 'The quick brown fox jumps over the lazy dog' \
             assert(bytes.crc32(fox) == 0x414FA339, 'crc32') \
             assert(bytes.crc32('') == 0 and bytes.crc32('') == bytes.crc32('', 0), 'crc32 empty') \
             assert(bytes.crc32(fox) == bytes.crc32(' jumps over the lazy dog', bytes.crc32('The quick brown fox')), 'crc32 seed continues') \
             assert(bytes.adler32('Wikipedia') == 0x11E60398, 'adler32') \
             assert(bytes.fnv1a32('') == 0x811C9DC5 and bytes.fnv1a32('a') == 0xE40C292C, 'fnv1a32') \
             assert(bytes.fnv1a64('a') == bits64.fromHex('AF63DC4C8601EC8C'), 'fnv1a64') \
             assert(bytes.xxh32('') == 0x02CC5D05 and bytes.xxh32('a', 0) == 0x550D7456, 'xxh32') \
             assert(bytes.xxh64('') == bits64.fromHex('EF46DB3751D8E999'), 'xxh64') \
             assert(bytes.xxh3('') == bits64.fromHex('2D06800538D394C2'), 'xxh3') \
             assert(bytes.md5('') == 'd41d8cd98f00b204e9800998ecf8427e', 'md5') \
             assert(bytes.sha1('abc') == 'a9993e364706816aba3e25717850c26c9cd0d89d', 'sha1') \
             assert(bytes.sha256('abc') == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad', 'sha256') \
             assert(bytes.blake3('') == 'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262', 'blake3') \
             assert(bytes.toHex(bytes.digest('abc', 'sha256')) == bytes.sha256('abc'), 'digest bytes') \
             assert(bytes.toHex(bytes.digest(fox, 'crc32')) == '414fa339', 'checksum digests are big-endian') \
             assert(bytes.sha256(buffer.fromstring('abc')) == bytes.sha256('abc'), 'buffers hash the same') \
             local h = bytes.hasher('sha256') \
             h:update('a') h:update(buffer.fromstring('b')) h:update('c') \
             assert(h:finish() == bytes.sha256('abc') and h:algorithm() == 'sha256', 'incremental') \
             assert(h:finish() == bytes.sha256('abc'), 'finish leaves the state alone') \
             h:update('d') assert(h:finish() == bytes.sha256('abcd'), 'and it continues') \
             h:reset() h:update('abc') assert(bytes.toHex(h:finishBytes()) == bytes.sha256('abc'), 'reset') \
             local c = bytes.hasher('crc32') c:update(fox) assert(c:value() == 0x414FA339 and c:value() == bytes.crc32(fox), 'checksum value') \
             local x = bytes.hasher('xxh3') x:update('') assert(x:value() == bytes.xxh3(''), 'xxh3 value') \
             local ok, err = pcall(h.value, h) assert(not ok and err:find('sha256 is a digest'), err) \
             local ok2, err2 = pcall(bytes.hasher, 'sha512') assert(not ok2 and err2:find('sha512'), err2) \
             local ok3, err3 = pcall(bytes.crc32, fox, -1) assert(not ok3 and err3:find('seed'), err3)",
        )
        .unwrap();
}

#[cfg(feature = "bytes-crypto")]
#[test]
fn random_bytes_are_fresh_and_hmac_matches_the_rfc_vectors() {
    runtime()
        .exec(
            "local a, b = bytes.random(32), bytes.random(32) \
             assert(buffer.len(a) == 32 and buffer.len(bytes.random(0)) == 0, 'length') \
             assert(not bytes.equals(a, b), 'two draws differ') \
             assert(buffer.len(bytes.random(65536)) == 65536, 'the most one call returns') \
             local ok, err = pcall(bytes.random, 65537) assert(not ok and err:find('65536'), err) \
             local ok2, err2 = pcall(bytes.random, -1) assert(not ok2 and err2:find('count'), err2) \
             local data, key = 'what do ya want for nothing?', 'Jefe' \
             local tag = bytes.hmac(data, key, 'sha256') \
             assert(bytes.toHex(tag) == '5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843', 'RFC 4231 case 2') \
             assert(bytes.toHex(bytes.hmac(data, key, 'sha1')) == 'effcdf6ae5eb2fa2d27416d5f184df9c259a7c79', 'RFC 2202 case 2') \
             assert(bytes.hmacVerify(buffer.fromstring(data), key, 'sha256', tag), 'verifies its own tag') \
             assert(not bytes.hmacVerify(data .. '!', key, 'sha256', tag), 'other data') \
             assert(not bytes.hmacVerify(data, key, 'sha256', bytes.slice(tag, 0, 31)), 'a short tag') \
             local ok3, err3 = pcall(bytes.hmac, data, key, 'md5') assert(not ok3 and err3:find('md5'), err3)",
        )
        .unwrap();
}

/// OpenSSL's signatures of `header.payload` under `tests/fixtures/rsa`'s key: PKCS#1 v1.5 is
/// deterministic, so AWS-LC's must be the same bytes.
#[cfg(feature = "bytes-crypto")]
const RS256: &str = "682ccdcda9080b5eb3733fe1ebb4684f94926e441645e691843f549440bd14a7c0708458486a4fa47d75d5a15f9392bce626e6e6d7056dbf888c5004440209c903db38b095fa9c00c67a44c8ae05ea1a62dfac2ed8e86cc1d28597286d4fce29a940d0673235b3baf870da57c4a871d1ec387fd26078004858d1318d4de89e876bbde40f681f71e635e8bb33aedc864429392ab7e1ad71aa153c9bf480890de8e3c6f675b086dd7a7b7e93a557014377a748e54372981a7d9afebcd22acc15eea5e2d79f3175d2080a65250922624b99897b4200dbddc9b9e923ba3956db1692b46c37a1622b24d06c9220c107fd349e1751aff166dc7a127afb15b372be5bec";
#[cfg(feature = "bytes-crypto")]
const RS512: &str = "2d7faeea555f5c893338b96010d8c424f4e034a0bd3f5eac39eb65748e5f868884422410eb3898f1e751708def38e67216b1d8fe9d5a04842c84c3c35c05c034b62cdc4cb6c29fea9df0971747c19c951cbfd877112b119436d29e3768483c9eb31bf9b7d5ff31a1634bfa36d0a146d331f7d7ba71dbba59d1dffda4c509efa5f363070766f70a3bea89643323a192a7d8093216726f8d563c4e6ddcc14ef6e0f328e3ff525227d4e13e7a4fe34b3957284c657cfc66bee1183e5585642dcb04ff3b5909d650ebc9c209ab40f52d0ca1d348ff4a99e4701e6e6d7f5816f95326f33efb31d0ddf62c494491425bd08021dd4838468aeac181c11d16c1a3602ee8";

#[cfg(feature = "bytes-crypto")]
#[test]
fn rsa_signatures_match_openssl_for_every_form_of_the_key() {
    let pkcs1 = include_str!("fixtures/rsa/pkcs1.pem");
    let pkcs8 = include_str!("fixtures/rsa/pkcs8.pem");
    use std::fmt::Write as _;

    let der = include_bytes!("fixtures/rsa/pkcs8.der").iter().fold(String::new(), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    });
    let ec = include_str!("fixtures/rsa/ec.pem");
    runtime()
        .exec(&format!(
            "local data = 'header.payload' \
             for name, key in {{ pkcs1 = {pkcs1:?}, pkcs8 = {pkcs8:?}, der = bytes.fromHex({der:?}) }} do \
               assert(bytes.toHex(bytes.rsaSign(data, key, 'sha256')) == {RS256:?}, name .. ' RS256') \
             end \
             assert(bytes.toHex(bytes.rsaSign(buffer.fromstring(data), {pkcs8:?}, 'sha512')) == {RS512:?}, 'RS512') \
             local ok, err = pcall(bytes.rsaSign, data, {ec:?}, 'sha256') \
             assert(not ok and err:find('not an RSA private key'), err) \
             local ok2, err2 = pcall(bytes.rsaSign, data, 'not a key', 'sha256') \
             assert(not ok2 and err2:find('not an RSA private key') and not err2:find('not a key'), err2) \
             local ok3, err3 = pcall(bytes.rsaSign, data, {pkcs8:?}, 'sha1') assert(not ok3 and err3:find('sha1'), err3) \
             local ok4, err4 = pcall(bytes.rsaSign, data, '-----BEGIN ENCRYPTED PRIVATE KEY-----\\nAAAA\\n-----END ENCRYPTED PRIVATE KEY-----', 'sha256') \
             assert(not ok4 and err4:find('unencrypted'), err4) \
             local ok5, err5 = pcall(bytes.rsaSign, data, '-----BEGIN PRIVATE KEY-----\\n!!!!\\n-----END PRIVATE KEY-----', 'sha256') \
             assert(not ok5 and err5:find('not base64') and not err5:find('!'), err5)",
        ))
        .unwrap();
}

/// The public points of `tests/fixtures/ecdsa`'s keys, uncompressed, as `openssl ec -pubout`
/// prints them.
#[cfg(feature = "bytes-crypto")]
const P256_PUBLIC: &str = "040c0af4709df7cb960cf5937006b93cd08a8ce34f822907fe250079444d7a729772ed7f0285ccd4b5cf2e805e3b028d7428802d9dd02e6df373d28ddb34adbed1";
#[cfg(feature = "bytes-crypto")]
const P384_PUBLIC: &str = "040534be15994d70ab2255b5cd1dbe5a426164b75af9bfd2d4db0976781a91194aab63fc2a3e0dadf51f2c36fd294b583a87dec44e5bce9271b7483f95cc2d4be1e6a004452bc4be4703a3b4a58d0322e53abc0510545ce7606ca0e054258595be";

#[cfg(feature = "bytes-crypto")]
fn from_hex(hex: &str) -> Vec<u8> {
    (0..hex.len()).step_by(2).map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap()).collect()
}

/// ECDSA is randomized, so each signature is checked against the key's public point instead of
/// against bytes, and two signatures of the same data must differ.
#[cfg(feature = "bytes-crypto")]
#[test]
fn ecdsa_signatures_verify_for_every_form_of_the_key() {
    use aws_lc_rs::signature::{ECDSA_P256_SHA256_FIXED, ECDSA_P384_SHA384_FIXED, UnparsedPublicKey};
    use std::fmt::Write as _;

    let sec1 = include_str!("fixtures/ecdsa/p256-sec1.pem");
    let pkcs8 = include_str!("fixtures/ecdsa/p256-pkcs8.pem");
    let p384 = include_str!("fixtures/ecdsa/p384-pkcs8.pem");
    let der = include_bytes!("fixtures/ecdsa/p256-sec1.der").iter().fold(String::new(), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    });
    let runtime = runtime();
    let p256 = UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, from_hex(P256_PUBLIC));
    let mut seen = Vec::new();
    for key in [format!("{sec1:?}"), format!("{pkcs8:?}"), format!("bytes.fromHex({der:?})")] {
        let signed: String =
            runtime.eval(&format!("return bytes.toHex(bytes.ecdsaSign('header.payload', {key}, 'sha256'))")).unwrap();
        let signed = from_hex(&signed);
        assert_eq!(signed.len(), 64, "{key}");
        p256.verify(b"header.payload", &signed).unwrap();
        assert!(p256.verify(b"header.payloaD", &signed).is_err(), "{key}");
        seen.push(signed);
    }
    assert!(seen[0] != seen[1] && seen[1] != seen[2], "every signature is fresh");

    let signed: String = runtime
        .eval(&format!("return bytes.toHex(bytes.ecdsaSign(buffer.fromstring('header.payload'), {p384:?}, 'sha384'))"))
        .unwrap();
    let signed = from_hex(&signed);
    assert_eq!(signed.len(), 96);
    UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, from_hex(P384_PUBLIC)).verify(b"header.payload", &signed).unwrap();

    let rsa = include_str!("fixtures/rsa/pkcs8.pem");
    runtime
        .exec(&format!(
            "local data = 'header.payload' \
             local ok, err = pcall(bytes.ecdsaSign, data, {p384:?}, 'sha256') \
             assert(not ok and err:find('not a P%-256 private key'), err) \
             local ok2, err2 = pcall(bytes.ecdsaSign, data, {sec1:?}, 'sha384') \
             assert(not ok2 and err2:find('not a P%-384 private key'), err2) \
             local ok3, err3 = pcall(bytes.ecdsaSign, data, {rsa:?}, 'sha256') \
             assert(not ok3 and err3:find('not a P%-256 private key'), err3) \
             local ok4, err4 = pcall(bytes.ecdsaSign, data, 'not a key', 'sha256') \
             assert(not ok4 and err4:find('not a P%-256') and not err4:find('not a key'), err4) \
             local ok5, err5 = pcall(bytes.ecdsaSign, data, {sec1:?}, 'sha512') assert(not ok5 and err5:find('sha512'), err5) \
             local ok6, err6 = pcall(bytes.ecdsaSign, data, '-----BEGIN RSA PRIVATE KEY-----\\nAAAA\\n-----END RSA PRIVATE KEY-----', 'sha256') \
             assert(not ok6 and err6:find('not an unencrypted EC private key'), err6) \
             local ok7, err7 = pcall(bytes.ecdsaSign, data, '-----BEGIN EC PRIVATE KEY-----\\n!!!!\\n-----END EC PRIVATE KEY-----', 'sha256') \
             assert(not ok7 and err7:find('not base64') and not err7:find('!'), err7)",
        ))
        .unwrap();
}

#[cfg(feature = "bytes-text")]
#[test]
fn text_decodes_and_encodes_the_codepages_old_formats_use() {
    runtime()
        .exec(
            "assert(bytes.decode('caf\\233', 'windows-1252') == 'caf\\u{e9}', 'cp1252') \
             assert(bytes.decode('caf\\233', 'latin1') == 'caf\\u{e9}', 'the latin1 label') \
             assert(bytes.encodingName('cp1252') == 'windows-1252' and bytes.encodingName('sjis') == 'Shift_JIS', 'labels') \
             assert(bytes.decode('\\130\\160', 'shift_jis') == '\\u{3042}', 'shift_jis') \
             assert(buffer.tostring(bytes.encode('\\u{3042}', 'shift_jis')) == '\\130\\160', 'encode shift_jis') \
             assert(buffer.tostring(bytes.encode('caf\\u{e9}', 'windows-1252')) == 'caf\\233', 'encode cp1252') \
             local utf16 = bytes.encode('hi\\u{20ac}', 'utf-16le') \
             assert(bytes.toHex(utf16) == '68006900ac20', 'utf-16le is real UTF-16') \
             assert(bytes.decode(utf16, 'utf-16le') == 'hi\\u{20ac}', 'utf-16le round trip') \
             assert(bytes.toHex(bytes.encode('\\u{1f600}', 'utf-16be')) == 'd83dde00', 'surrogate pairs') \
             assert(bytes.decode(buffer.fromstring('ok'), 'utf-8') == 'ok', 'buffers decode') \
             assert(bytes.decode('\\255', 'utf-8') == '\\u{fffd}', 'malformed becomes U+FFFD') \
             local ok, err = pcall(bytes.decode, '\\255', 'utf-8', { strict = true }) assert(not ok and err:find('not valid UTF%-8'), err) \
             local ok2, err2 = pcall(bytes.decode, 'x', 'klingon') assert(not ok2 and err2:find('not a known encoding label'), err2) \
             local ok3, err3 = pcall(bytes.encode, '\\u{3042}', 'windows-1252') assert(not ok3 and err3:find('cannot represent'), err3) \
             assert(bytes.isUtf8('caf\\u{e9}') and not bytes.isUtf8('caf\\233'), 'isUtf8')",
        )
        .unwrap();
}

/// Native lowering: the receiver's integer reads and writes compile to IR with no C call and
/// agree with the module functions; a bad offset exits to the interpreter, which raises.
#[cfg(feature = "jit")]
#[test]
fn integer_reads_and_writes_lower_to_native_code() {
    use l3i::bytes::lowering::lowered_sites;
    use l3i::extension::NativeCodePolicy;
    use l3i::native_code::{NativeCodeMode, NativeCodeStatus};
    use l3i::runtime::{CallContext, MemoryCategory};
    use l3i::sandbox::{InstanceSpec, SandboxOptions};

    let policy = RuntimePolicy::new()
        .compat_global("@dream/bytes", "bytes")
        .compat_global("@dream/bits64", "bits64")
        .native_code(NativeCodePolicy {
            mode: NativeCodeMode::Eager,
            record_counters: true,
            ..NativeCodePolicy::default()
        });
    let plan = RuntimePlan::builder().policy(policy).extension(BytesExtension).finalize().unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    let generator = runtime.native_code().expect("built with native code");
    if !generator.is_available() {
        eprintln!("no Luau code generator on this platform; skipping");
        return;
    }
    let sandbox = runtime
        .sandbox(|_| {}, SandboxOptions { compile_options: runtime.compile_options(), ..SandboxOptions::default() })
        .unwrap();
    let before = lowered_sites();
    let template = sandbox
        .load_template(
            &runtime,
            "bytes.lua",
            "--!native\n\
             local B: dream_bytes_Math = bytes.math()\n\
             local buf = buffer.create(64)\n\
             local worst = 0\n\
             for i = 0, 199 do\n\
                 local v = (i * 7919) % 65536\n\
                 B:writeu16be(buf, 0, v)\n\
                 worst = math.max(worst, math.abs(B:readu16be(buf, 0) - bytes.readu16be(buf, 0)))\n\
                 worst = math.max(worst, math.abs(B:readi16be(buf, 0) - bytes.readi16be(buf, 0)))\n\
                 local w = (i * 104729) % 16777216\n\
                 B:writeu24(buf, 4, w)\n\
                 worst = math.max(worst, math.abs(B:readu24(buf, 4) - w))\n\
                 worst = math.max(worst, math.abs(B:readi24(buf, 4) - bytes.readi24(buf, 4)))\n\
                 B:writeu24be(buf, 8, w)\n\
                 worst = math.max(worst, math.abs(B:readu24be(buf, 8) - w))\n\
                 worst = math.max(worst, math.abs(B:readi24be(buf, 8) - bytes.readi24be(buf, 8)))\n\
                 local x = (i * 2654435761) % 4294967296\n\
                 B:writeu32be(buf, 12, x)\n\
                 worst = math.max(worst, math.abs(B:readu32be(buf, 12) - x))\n\
                 worst = math.max(worst, math.abs(B:readi32be(buf, 12) - bytes.readi32be(buf, 12)))\n\
                 local big = bits64.fromParts((i * 40503) % 4294967296, (i * 2654435761) % 4294967296)\n\
                 B:writei64be(buf, 16, big)\n\
                 assert(B:readi64be(buf, 16) == big and bytes.readi64be(buf, 16) == big, 'i64be')\n\
             end\n\
             -- A read past the end exits to the interpreter, whose method raises the error.\n\
             local ok, err = pcall(function() local r = B:readu32be(buf, 62) return r end)\n\
             assert(not ok and string.find(err, 'past the end'), err)\n\
             return worst",
        )
        .unwrap();
    let native = template.native_code().expect("compiled");
    assert_eq!(native.status, NativeCodeStatus::Success, "{native:?}");
    assert_eq!(lowered_sites() - before, 15, "fourteen loop sites and the closure");
    let loader = runtime.load_function("return function(name) error('module ' .. name .. ' not found') end").unwrap();
    let instance = sandbox
        .new_instance(&runtime, &InstanceSpec { name: "b", packages: &[], hidden_data: None, loader: &loader })
        .unwrap();
    let results =
        sandbox.run(&runtime, &template, &instance, CallContext { id: 1, category: MemoryCategory(0) }).unwrap();
    let worst: f64 = results[0].push_to(&runtime.stack().frame()).map(|v| v.read::<f64>().unwrap()).unwrap();
    assert_eq!(worst, 0.0, "lowered results differ from the binder");
    let stats = generator.execution_stats(&runtime.stack());
    assert!(stats.regular_blocks_executed > 0, "{stats:?}");
    assert_eq!(stats.vm_exits_taken, 1, "only the out-of-bounds read exits: {stats:?}");
}

/// Groups, every match, replacement by template or function, and splitting.
#[cfg(feature = "bytes-regex")]
#[test]
fn regex_captures_iterates_replaces_and_splits() {
    runtime()
        .exec(
            r"
            local re = bytes.regex('(?<key>\\w+)=(\\d+)')
            assert(re:match('a x=1 y=22') == 'x=1' and re:match('nothing') == nil)
            local groups = re:captures('a x=1 y=22')
            assert(groups[0] == 'x=1' and groups[1] == 'x' and groups[2] == '1' and groups.key == 'x')
            assert(re:captures('a x=1 y=22', 5).key == 'y' and re:captures('none') == nil)
            local optional = bytes.regex('(a)|(b)'):captures('b')
            assert(optional[1] == nil and optional[2] == 'b')

            local seen = {}
            for text, first, last in re:matches('x=1 y=22', 0) do
                table.insert(seen, `{text}@{first}:{last}`)
            end
            assert(table.concat(seen, ',') == 'x=1@0:3,y=22@4:8', table.concat(seen, ','))
            local count = 0
            for text in bytes.regex('a*'):matches('baa') do count += 1 end
            assert(count == 3, `empty matches end: {count}`)
            local offsets = {}
            for _, first in bytes.regex('o'):matches('foo boo', 4) do table.insert(offsets, first) end
            assert(table.concat(offsets, ',') == '5,6', table.concat(offsets, ','))

            local text, replaced = re:replace('x=1 y=22', '${key}:$2')
            assert(text == 'x:1 y=22' and replaced == 1)
            text, replaced = re:replaceAll('x=1 y=22 z=3', '$2=$1', 2)
            assert(text == '1=x 22=y z=3' and replaced == 2, text)
            text, replaced = re:replaceAll('x=1 y=22', function(groups)
                if groups.key == 'x' then return nil end
                return groups[2] .. groups[2]
            end)
            assert(text == 'x=1 2222' and replaced == 1, text)
            text, replaced = bytes.regex('q'):replaceAll('abc', 'z')
            assert(text == 'abc' and replaced == 0)
            assert(not pcall(re.replace, re, 'x=1', 5))
            assert(not pcall(re.replaceAll, re, 'x=1', function() return 5 end))

            local parts = bytes.regex(',\\s*'):split('a, b,c')
            assert(#parts == 3 and parts[1] == 'a' and parts[2] == 'b' and parts[3] == 'c')
            parts = bytes.regex(','):split('a,b,c', 2)
            assert(#parts == 2 and parts[2] == 'b,c')

            assert(bytes.regexEscape('a.b*c') == 'a\\.b\\*c')
            assert(bytes.regex(bytes.regexEscape('1+1=2')):isMatch('is 1+1=2?'))
            assert(tostring(re) == re:pattern())
            ",
        )
        .unwrap();
}

/// Whitespace, Unicode-aware on UTF-8, or a byte set, at either end or both.
#[test]
fn trim_strips_whitespace_or_a_byte_set_and_returns_untouched_text_as_is() {
    runtime()
        .exec(
            "assert(bytes.trim('  a b \\t\\n') == 'a b' and bytes.trimStart('  a ') == 'a ' and bytes.trimEnd('  a ') == '  a') \
             assert(bytes.trim('\\u{3000}\\u{a0}text\\u{2003}') == 'text', 'Unicode White_Space') \
             assert(bytes.trim(' \\255 ') == '\\255', 'ASCII whitespace for bytes that are not UTF-8') \
             assert(bytes.trim('--x--', '-') == 'x' and bytes.trimStart('-+x+-', '+-') == 'x+-' and bytes.trimEnd('x\\0\\0', '\\0') == 'x') \
             assert(bytes.trim('   ') == '' and bytes.trim('') == '' and bytes.trim('aaa', 'a') == '') \
             local same = 'untouched' assert(rawequal(bytes.trim(same), same)) \
             assert(not pcall(bytes.trim, buffer.create(2)))",
        )
        .unwrap();
}

/// Shortest round-trip digits at either width, and rounding to single precision.
#[test]
fn shortest_digits_round_trip_at_their_width_and_to_f32_rounds() {
    runtime()
        .exec(
            "local function check(value, width, digits, exponent) \
               local d, e = bytes.shortest(value, width) \
               assert(d == digits and e == exponent, `{value} {width}: {d} {e}`) \
               local back = tonumber(d .. 'e' .. e) \
               if width == 'f32' then back, value = bytes.toF32(back), bytes.toF32(value) end \
               assert(back == value, `reads back {d}e{e}`) \
             end \
             check(0.1, nil, '1', -1) check(0.1, 'f32', '1', -1) check(1/3, nil, '3333333333333333', -16) \
             check(1/3, 'f32', '33333334', -8) check(100, nil, '1', 2) check(-2.5, nil, '-25', -1) \
             check(0, nil, '0', 0) check(1e300, nil, '1', 300) check(5e-324, nil, '5', -324) \
             check(16777217, 'f32', '16777216', 0) check(123456789, nil, '123456789', 0) \
             assert(bytes.shortest(-0) == '-0', 'negative zero') \
             assert(bytes.shortest(0/0) == nil and bytes.shortest(math.huge) == nil, 'non-finite') \
             assert(bytes.shortest(1e40, 'f32') == nil and bytes.shortest(-1e40, 'f32') == nil, 'past f32') \
             assert(not pcall(bytes.shortest, 0/0, 'f16'), 'a bad width, whatever the value') \
             assert(not pcall(bytes.shortest, 1, 'f16'), 'width') \
             assert(bytes.toF32(0.1) == 0.10000000149011612, `toF32 {bytes.toF32(0.1)}`) \
             assert(bytes.toF32(1e40) == math.huge and bytes.toF32(2) == 2, 'toF32 range')",
        )
        .unwrap();
}
