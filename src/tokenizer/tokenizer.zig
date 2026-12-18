//! Qwen3.5 字节级 BPE 分词器，移植来源为 3234d15:ref/c/tokenizer.c。
//!
//! Pipeline (matches HF tokenizer.json for `tokenizer.ggml.pre = "qwen35"`):
//!   text -> NFC normalize -> split on special tokens -> GPT-2 style
//!   pre-tokenization (7-branch state machine) -> byte-to-GPT2-unicode
//!   mapping -> greedy lowest-rank BPE merges -> vocab ids.
//!
//! Decoding is the inverse: id -> vocab string -> GPT-2 unicode back to
//! bytes -> concatenate. All vocab/merges data is borrowed from the parsed
//! GGUF (zero-copy); this struct owns only its hash maps and scratch.
//!
//! GPT-2 byte<->unicode mapping: bytes 0x21..0x7E and 0xA1..0xFF map to
//! themselves; every other byte b maps to codepoint 256+n where n is the
//! index of b in the (ascending) list of non-printable bytes.

const std = @import("std");
const nfc = @import("nfc_table.zig");
const gguf = @import("../gguf.zig");
const model_source = @import("../model_source.zig");
const Io = std.Io;

pub const TokenizerError = error{
    MissingTokenizerData,
    InvalidVocab,
    InvalidMerge,
    UnknownByteToken,
    TextTooLong,
};

/// Special tokens, pinned to the ids from Qwen3.5 tokenizer_config.json
/// added_tokens_decoder (verified against the GGUF vocab at 248044..248071).
const special_tokens = [_]struct { tok: []const u8, id: u32 }{
    .{ .tok = "<|endoftext|>", .id = 248044 },
    .{ .tok = "<|im_start|>", .id = 248045 },
    .{ .tok = "<|im_end|>", .id = 248046 },
    .{ .tok = "<|object_ref_start|>", .id = 248047 },
    .{ .tok = "<|object_ref_end|>", .id = 248048 },
    .{ .tok = "<|box_start|>", .id = 248049 },
    .{ .tok = "<|box_end|>", .id = 248050 },
    .{ .tok = "<|quad_start|>", .id = 248051 },
    .{ .tok = "<|quad_end|>", .id = 248052 },
    .{ .tok = "<|vision_start|>", .id = 248053 },
    .{ .tok = "<|vision_end|>", .id = 248054 },
    .{ .tok = "<|vision_pad|>", .id = 248055 },
    .{ .tok = "<|image_pad|>", .id = 248056 },
    .{ .tok = "<|video_pad|>", .id = 248057 },
    .{ .tok = "<tool_call>", .id = 248058 },
    .{ .tok = "</tool_call>", .id = 248059 },
    .{ .tok = "<|fim_prefix|>", .id = 248060 },
    .{ .tok = "<|fim_middle|>", .id = 248061 },
    .{ .tok = "<|fim_suffix|>", .id = 248062 },
    .{ .tok = "<|fim_pad|>", .id = 248063 },
    .{ .tok = "<|repo_name|>", .id = 248064 },
    .{ .tok = "<|file_sep|>", .id = 248065 },
    .{ .tok = "<tool_response>", .id = 248066 },
    .{ .tok = "</tool_response>", .id = 248067 },
    .{ .tok = "<think>", .id = 248068 },
    .{ .tok = "</think>", .id = 248069 },
    .{ .tok = "<|audio_start|>", .id = 248070 },
    .{ .tok = "<|audio_end|>", .id = 248071 },
};

const byte_encoding = @import("byte_encoding.zig");
pub const byteToUnicode = byte_encoding.byteToUnicode;
pub const unicodeToByte = byte_encoding.unicodeToByte;

// ---------------------------------------------------------------------------
// NFC normalization (ported from tokenizer.c:640-671; tables in nfc_table.zig)
// ---------------------------------------------------------------------------

/// 组合音标由 NFC 表决定。韩文尾音和部分印度文字元音可以参与合成，
/// 预分词器则按 Unicode 类别划分词边界。
const canonical_combiners = blk: {
    @setEvalBranchQuota(1 << 21);
    var all: [nfc.pairs.len]u21 = undefined;
    for (nfc.pairs, 0..) |row, i| all[i] = @intCast(row[1]);
    std.mem.sort(u21, &all, {}, std.sort.asc(u21));

    // Deduplicate in place.
    var uniq: [nfc.pairs.len]u21 = undefined;
    var n: usize = 0;
    for (all) |c| {
        if (n == 0 or uniq[n - 1] != c) {
            uniq[n] = c;
            n += 1;
        }
    }

    var out: [n]u21 = undefined;
    @memcpy(&out, uniq[0..n]);
    break :blk out;
};

/// True if `cp` can canonically compose onto a preceding character.
fn isCanonicalCombiner(cp: u21) bool {
    const t = &canonical_combiners;
    var lo: usize = 0;
    var hi: usize = t.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (t[mid] < cp) {
            lo = mid + 1;
        } else if (t[mid] > cp) {
            hi = mid;
        } else return true;
    }
    return false;
}

fn nfcLookupSingle(cp: u21) ?u21 {
    const t = &nfc.single;
    var lo: usize = 0;
    var hi: usize = t.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const row = t[mid];
        if (row[0] < cp) lo = mid + 1 else if (row[0] > cp) hi = mid else return @intCast(row[1]);
    }
    return null;
}

fn nfcLookupPair(starter: u21, combining: u21) ?u21 {
    const t = &nfc.pairs;
    var lo: usize = 0;
    var hi: usize = t.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const row = t[mid];
        if (row[0] < starter or (row[0] == starter and row[1] < combining)) {
            lo = mid + 1;
        } else if (row[0] > starter or (row[0] == starter and row[1] > combining)) {
            hi = mid;
        } else return @intCast(row[2]);
    }
    return null;
}

/// NFC normalize: single-codepoint replacement + canonical composition of
/// adjacent starter+combiner pairs.
///
/// Known deviation from full NFC: there is NO canonical-ordering (CCC) pass, so
/// inputs carrying several combining marks on one base — e.g. `A` + U+0300 +
/// U+0323, which NFC reorders to `Ạ` + U+0300 — are composed in input order
/// instead. Single-mark text (the overwhelming majority) is exact. Fixing this
/// properly needs a canonical combining class table, which is not in
/// `nfc_table.zig`.
pub fn nfcNormalize(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    // Decode + single replacement. Invalid UTF-8 is tolerated here: like the
    // reference `utf8_to_unicode`, each bad byte degrades to its own value as a
    // codepoint, so dirty input is normalized (and then tokenized) instead of
    // trapping. (`Utf8View.initUnchecked` + `catch unreachable` used to panic on
    // such input; `decodeAt` is the same degradation already used by the
    // pre-tokenizer.)
    var cps = try std.ArrayList(u21).initCapacity(allocator, text.len);
    defer cps.deinit(allocator);
    var pos: usize = 0;
    while (pos < text.len) {
        const d = decodeAt(text, pos);
        pos += d.len;
        try cps.append(allocator, nfcLookupSingle(d.cp) orelse d.cp);
    }

    // Composition: each canonical combiner merges into the nearest preceding
    // character (which may itself already be a composed char, e.g. Hangul LV).
    var m: usize = 0;
    for (cps.items) |cp_in| {
        var cp = cp_in;
        if (m > 0 and isCanonicalCombiner(cp)) {
            var j: usize = m - 1;
            while (true) {
                if (nfcLookupPair(cps.items[j], cp)) |composed| {
                    cps.items[j] = composed;
                    cp = 0;
                    break;
                }
                // Keep walking back over other combiners (Hangul LV+T chains,
                // mark-on-mark) until a starter that cannot combine is reached.
                if (!isCanonicalCombiner(cps.items[j])) break;
                if (j == 0) break;
                j -= 1;
            }
            if (cp == 0) continue;
        }
        cps.items[m] = cp;
        m += 1;
    }

    // Re-encode.
    var out = try std.ArrayList(u8).initCapacity(allocator, 4 * m);
    errdefer out.deinit(allocator);
    for (cps.items[0..m]) |cp| {
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &buf) catch continue;
        try out.appendSlice(allocator, buf[0..n]);
    }
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Pre-tokenization (ported from tokenizer.c:686-913)
// ---------------------------------------------------------------------------

const CharClass = enum(u3) {
    other,
    upper,
    lower,
    uncased,
    mark,
    number,
    newline,
    space,
    fn word(c: CharClass) bool {
        return c == .upper or c == .lower or c == .uncased or c == .mark;
    }
    fn whitespace(c: CharClass) bool {
        return c == .space or c == .newline;
    }
};
fn classifyChar(cp: u21) CharClass {
    const starts = &@import("pretoken_classes.zig").starts;
    var lo: usize = 0;
    var hi: usize = starts.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (starts[mid] >> 3 <= cp) lo = mid else hi = mid;
    }
    return @fromBackingInt(@intCast(@as(u3, @truncate(starts[lo]))));
}
fn contraction(s: []const u8) usize {
    if (s.len == 0 or s[0] != '\'') return 0;
    for ([_][]const u8{ "re", "ve", "ll", "s", "t", "m", "d" }) |suffix| {
        if (s.len > suffix.len and std.ascii.eqlIgnoreCase(s[1 .. 1 + suffix.len], suffix)) return 1 + suffix.len;
    }
    return 0;
}
/// Decode the UTF-8 codepoint at `s[i]`; on invalid encoding, treat the byte
/// as a latin-1 codepoint (matches ref behavior of classifying raw bytes).
fn decodeAt(s: []const u8, i: usize) struct { cp: u21, len: usize } {
    const n = std.unicode.utf8ByteSequenceLength(s[i]) catch return .{ .cp = s[i], .len = 1 };
    if (i + n > s.len) return .{ .cp = s[i], .len = 1 };
    const cp = std.unicode.utf8Decode(s[i .. i + n]) catch return .{ .cp = s[i], .len = 1 };
    return .{ .cp = cp, .len = n };
}

/// DeepSeek V4.1（tokenizer.ggml.pre = "joyai-llm"）的预分词规则，
/// 与 llama.cpp 的 LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM 正则一致：
///   \p{N}{1,3} | [CJK/假名]+ | [标点][A-Za-z]+ |
///   [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ |  ?[\p{P}\p{S}]+[\r\n]* |
///   \s*[\r\n]+ | \s+(?!\S) | \s+
fn joyaiAsciiPunct(c: u8) bool {
    return (c >= '!' and c <= '/') or (c >= ':' and c <= '@') or
        (c >= '[' and c <= '`') or (c >= '{' and c <= '~');
}
fn joyaiAsciiSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c;
}
fn joyaiAsciiNewline(c: u8) bool {
    return c == '\n' or c == '\r';
}
fn joyaiLetterLikeAt(s: []const u8, pos: usize) bool {
    if (pos >= s.len) return false;
    const c = s[pos];
    if (c < 128) return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
    return true;
}
fn joyaiCjkAt(s: []const u8, pos: usize) bool {
    if (pos >= s.len or s[pos] < 128) return false;
    const cp: u32 = decodeAt(s, pos).cp;
    return (cp >= 0x4e00 and cp <= 0x9fa5) or
        (cp >= 0x3040 and cp <= 0x309f) or
        (cp >= 0x30a0 and cp <= 0x30ff);
}
fn joyaiNextPretoken(s: []const u8) usize {
    var pos: usize = 0;
    const len = s.len;
    const c = s[pos];
    if (c >= '0' and c <= '9') {
        var n: usize = 0;
        while (pos < len and s[pos] >= '0' and s[pos] <= '9' and n < 3) : (n += 1) pos += 1;
    } else if (joyaiCjkAt(s, pos)) {
        while (pos < len and joyaiCjkAt(s, pos)) pos += decodeAt(s, pos).len;
    } else if (joyaiAsciiPunct(c) and pos + 1 < len and
        ((s[pos + 1] >= 'A' and s[pos + 1] <= 'Z') or (s[pos + 1] >= 'a' and s[pos + 1] <= 'z')))
    {
        pos += 1;
        while (pos < len and ((s[pos] >= 'A' and s[pos] <= 'Z') or (s[pos] >= 'a' and s[pos] <= 'z'))) pos += 1;
    } else if (joyaiLetterLikeAt(s, pos)) {
        while (joyaiLetterLikeAt(s, pos)) pos += decodeAt(s, pos).len;
    } else if (!joyaiAsciiNewline(c) and !joyaiAsciiPunct(c) and pos + 1 < len and joyaiLetterLikeAt(s, pos + 1)) {
        pos += decodeAt(s, pos).len;
        while (joyaiLetterLikeAt(s, pos)) pos += decodeAt(s, pos).len;
    } else if (c == ' ' and pos + 1 < len and joyaiAsciiPunct(s[pos + 1])) {
        pos += 1;
        while (pos < len and joyaiAsciiPunct(s[pos])) pos += 1;
        while (pos < len and joyaiAsciiNewline(s[pos])) pos += 1;
    } else if (joyaiAsciiPunct(c)) {
        while (pos < len and joyaiAsciiPunct(s[pos])) pos += 1;
        while (pos < len and joyaiAsciiNewline(s[pos])) pos += 1;
    } else if (joyaiAsciiSpace(c)) {
        var p = pos;
        var last_newline_end: usize = 0;
        while (p < len and joyaiAsciiSpace(s[p])) {
            const sc = s[p];
            p += 1;
            if (joyaiAsciiNewline(sc)) last_newline_end = p;
        }
        if (last_newline_end != 0) {
            pos = last_newline_end;
        } else if (p < len and p > pos + 1 and (joyaiLetterLikeAt(s, p) or joyaiAsciiPunct(s[p]))) {
            // 单个前导空格并入后面的词或标点串："    int" -> "   "、" int"。
            pos = p - 1;
        } else {
            pos = p;
        }
    } else {
        pos += decodeAt(s, pos).len;
    }
    if (pos == 0) pos = decodeAt(s, 0).len;
    return pos;
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

pub const Tokenizer = struct {
    allocator: std.mem.Allocator,
    /// id -> vocab string (GPT-2 unicode form); slices point into the GGUF.
    vocab: [][]const u8,
    /// "left right" -> rank. Keys point into the GGUF merges array.
    merge_rank: std.StringHashMapUnmanaged(u32) = .empty,
    /// Exact token string -> id (GPT-2 unicode form for normal tokens).
    token_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    /// Special token id, or null when not found at this position.
    special_map: std.StringHashMapUnmanaged(u32) = .empty,
    /// 由 initFromSource 加载的 merges key 内存（deinit 负责释放）；GGUF 路径为空。
    merge_keys: std.ArrayList([]const u8) = .empty,
    vocab_size: u32,
    inkling: bool = false,
    qwen4: bool = false,
    joyai: bool = false,

    /// Load vocab + merges + special tokens from a parsed GGUF.
    /// `file` must stay alive (and its data stable) for this Tokenizer's life.
    pub fn initFromGguf(allocator: std.mem.Allocator, file: *const gguf.File) !Tokenizer {
        const kv_tokens = file.findKey("tokenizer.ggml.tokens") orelse return error.MissingTokenizerData;
        const kv_merges = file.findKey("tokenizer.ggml.merges") orelse return error.MissingTokenizerData;
        const tokens_arr = switch (kv_tokens.*) {
            .array => |a| a,
            else => return error.InvalidVocab,
        };
        const merges_arr = switch (kv_merges.*) {
            .array => |a| a,
            else => return error.InvalidMerge,
        };
        if (tokens_arr.element_type != .string or merges_arr.element_type != .string) {
            return error.InvalidVocab;
        }

        var vocab = try allocator.alloc([]const u8, tokens_arr.count);
        errdefer allocator.free(vocab);

        // Fill vocab from the GGUF string array.
        var tr = gguf.arrayReader(file, tokens_arr);
        for (0..tokens_arr.count) |i| {
            vocab[i] = try tr.readString();
        }

        var self = Tokenizer{
            .allocator = allocator,
            .vocab = vocab,
            .vocab_size = @intCast(tokens_arr.count),
            .qwen4 = std.mem.eql(u8, file.getString("tokenizer.ggml.pre") orelse "", "qwen4"),
            .inkling = std.mem.eql(u8, file.getString("tokenizer.ggml.pre") orelse "", "inkling2"),
            .joyai = std.mem.eql(u8, file.getString("tokenizer.ggml.pre") orelse "", "joyai-llm"),
        };
        errdefer {
            self.merge_rank.deinit(allocator);
            self.token_to_id.deinit(allocator);
            self.special_map.deinit(allocator);
        }

        // token_to_id for every non-NULL vocab entry.
        for (vocab, 0..) |tok, i| {
            if (tok.len == 0) continue;
            try self.token_to_id.put(allocator, tok, @intCast(i));
        }

        // merge_rank: "left right" -> index (lower = earlier = higher priority).
        var mr = gguf.arrayReader(file, merges_arr);
        for (0..merges_arr.count) |i| {
            const pair = try mr.readString();
            try self.merge_rank.put(allocator, pair, @intCast(i));
        }

        if (file.findKey("tokenizer.ggml.token_type")) |value| {
            if (value.* != .array or value.array.element_type != .int32 or value.array.count != vocab.len) return error.InvalidVocab;
            var types = gguf.arrayReader(file, value.array);
            for (vocab, 0..) |token, id| {
                const kind = try types.readI32();
                if ((kind == 3 or kind == 4) and token.len != 0) try self.special_map.put(allocator, token, @intCast(id));
            }
        } else {
            // 早期文件缺少类型数组，保留原有 Qwen 词表回退。
            for (special_tokens) |st| {
                const id: u32 = self.token_to_id.get(st.tok) orelse st.id;
                if (id >= self.vocab_size) continue;
                try self.special_map.put(allocator, st.tok, id);
                vocab[id] = st.tok;
            }
        }

        return self;
    }

    /// 从统一模型源创建分词器：GGUF 走 `initFromGguf`；HF safetensors 目录读取
    /// `tokenizer.json` 的 BPE 词表、merges 与 added_tokens。
    pub fn initFromSource(allocator: std.mem.Allocator, io: std.Io, source: *const model_source.ModelSource.Loaded) !Tokenizer {
        switch (source.source) {
            .gguf => |*g| return initFromGguf(allocator, &g.file),
            .safetensors_dir => {
                const tok_path = source.tokenizer.path orelse return error.MissingTokenizerData;
                const raw = Io.Dir.cwd().readFileAlloc(io, tok_path, allocator, .limited(256 << 20)) catch return error.MissingTokenizerData;
                defer allocator.free(raw);
                var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .allocate = .alloc_always }) catch return error.InvalidVocab;
                defer parsed.deinit();
                if (parsed.value != .object) return error.InvalidVocab;
                const root = parsed.value.object;
                const model_v = root.get("model") orelse return error.InvalidVocab;
                if (model_v != .object) return error.InvalidVocab;
                const vocab_v = model_v.object.get("vocab") orelse return error.InvalidVocab;
                if (vocab_v != .object) return error.InvalidVocab;
                var max_id: usize = 0;
                var it0 = vocab_v.object.iterator();
                while (it0.next()) |e| {
                    if (e.value_ptr.* != .integer or e.value_ptr.*.integer < 0) return error.InvalidVocab;
                    max_id = @max(max_id, @as(usize, @intCast(e.value_ptr.*.integer)));
                }
                // added_tokens 可能比 vocab 的最大 id 更大（例如 Qwen3 的 248044..248071）。
                if (root.get("added_tokens")) |at_v| {
                    if (at_v == .array) for (at_v.array.items) |item| {
                        if (item != .object) continue;
                        const id_v = item.object.get("id") orelse continue;
                        if (id_v == .integer and id_v.integer >= 0) max_id = @max(max_id, @as(usize, @intCast(id_v.integer)));
                    };
                }
                const n = max_id + 1;
                const vocab = try allocator.alloc([]const u8, n);
                errdefer allocator.free(vocab);
                @memset(vocab, "");
                var filled: usize = 0;
                errdefer for (vocab[0..filled]) |tok| if (tok.len > 0) allocator.free(tok);
                var it = vocab_v.object.iterator();
                while (it.next()) |e| {
                    if (e.value_ptr.* != .integer or e.value_ptr.*.integer < 0) return error.InvalidVocab;
                    const id: usize = @intCast(e.value_ptr.*.integer);
                    vocab[id] = try allocator.dupe(u8, e.key_ptr.*);
                    filled = @max(filled, id + 1);
                }
                var special_map: std.StringHashMapUnmanaged(u32) = .empty;
                errdefer special_map.deinit(allocator);
                if (root.get("added_tokens")) |at_v| {
                    if (at_v == .array) for (at_v.array.items) |item| {
                        if (item != .object) continue;
                        const id_v = item.object.get("id") orelse continue;
                        const content_v = item.object.get("content") orelse continue;
                        if (id_v != .integer or id_v.integer < 0 or content_v != .string) continue;
                        const id: usize = @intCast(id_v.integer);
                        // added_tokens 与 vocab 重复时保留已有词（例如 <|endoftext|>）；空位补上。
                        if (vocab[id].len == 0) {
                            vocab[id] = try allocator.dupe(u8, content_v.string);
                            filled = @max(filled, id + 1);
                        }
                        // HF tokenizer.json 中不少 ChatML 控制符（如 <think>）标为
                        // special=false 但仍是 added_tokens；GGUF 导出把它们都视为特殊词元。
                        const special_v = item.object.get("special");
                        if (special_v == null or (special_v.? == .bool and special_v.?.bool)) {
                            try special_map.put(allocator, vocab[id], @intCast(id));
                        } else if (std.mem.startsWith(u8, content_v.string, "<") and std.mem.endsWith(u8, content_v.string, ">")) {
                            try special_map.put(allocator, vocab[id], @intCast(id));
                        }
                    };
                }
                var self = Tokenizer{
                    .allocator = allocator,
                    .vocab = vocab,
                    .vocab_size = @intCast(vocab.len),
                    .qwen4 = source.tokenizer.pre != null and std.mem.eql(u8, source.tokenizer.pre.?, "qwen4"),
                    .inkling = source.tokenizer.pre != null and std.mem.eql(u8, source.tokenizer.pre.?, "inkling2"),
                    .joyai = source.tokenizer.pre != null and std.mem.eql(u8, source.tokenizer.pre.?, "joyai-llm"),
                    .special_map = special_map,
                };
                errdefer {
                    self.merge_rank.deinit(allocator);
                    self.token_to_id.deinit(allocator);
                    self.special_map.deinit(allocator);
                    for (self.vocab) |tok| if (tok.len > 0) allocator.free(tok);
                    allocator.free(self.vocab);
                }
                for (self.vocab, 0..) |tok, i| {
                    if (tok.len == 0) continue;
                    try self.token_to_id.put(allocator, tok, @intCast(i));
                }
                try self.loadMergesJson(allocator, model_v.object.get("merges"));
                return self;
            },
        }
    }

    fn loadMergesJson(self: *Tokenizer, allocator: std.mem.Allocator, merges_v: ?std.json.Value) !void {
        const mv = merges_v orelse return error.InvalidMerge;
        if (mv != .array) return error.InvalidMerge;
        for (mv.array.items, 0..) |item, rank| {
            var key: []const u8 = undefined;
            switch (item) {
                .string => |str| key = try allocator.dupe(u8, str),
                .array => |arr| {
                    if (arr.items.len != 2 or arr.items[0] != .string or arr.items[1] != .string) return error.InvalidMerge;
                    key = try std.mem.concat(allocator, u8, &.{ arr.items[0].string, " ", arr.items[1].string });
                },
                else => return error.InvalidMerge,
            }
            // merge_rank 的 key 与 token 字符串一样，需要在 deinit 时释放；当前 Tokenizer.deinit
            // 只释放 map 不释放 key，因此使用 arena 语义会泄漏。改为把 key 存进专用列表由 deinit 释放。
            try self.merge_keys.append(allocator, key);
            try self.merge_rank.put(allocator, key, @intCast(rank));
        }
    }

    pub fn deinit(self: *Tokenizer) void {
        for (self.merge_keys.items) |k| self.allocator.free(k);
        self.merge_keys.deinit(self.allocator);
        self.allocator.free(self.vocab);
        self.merge_rank.deinit(self.allocator);
        self.token_to_id.deinit(self.allocator);
        self.special_map.deinit(self.allocator);
    }

    pub fn getId(self: *const Tokenizer, token: []const u8) ?u32 {
        return self.token_to_id.get(token);
    }

    pub fn getToken(self: *const Tokenizer, id: u32) ?[]const u8 {
        if (id >= self.vocab_size) return null;
        return self.vocab[id];
    }

    /// Length of the longest special token that starts at s[0], if any.
    fn specialAt(self: *const Tokenizer, s: []const u8) ?usize {
        var best: ?usize = null;
        var it = self.special_map.keyIterator();
        while (it.next()) |key| {
            const k = key.*;
            if (s.len >= k.len and std.mem.startsWith(u8, s, k)) {
                if (best == null or k.len > best.?) best = k.len;
            }
        }
        return best;
    }

    // 输入已按可信控制符分开，因此预分词期间只考虑普通文本。
    fn nextPretoken(self: *const Tokenizer, s: []const u8) usize {
        if (self.joyai) return joyaiNextPretoken(s);
        const first = decodeAt(s, 0);
        const class = classifyChar(first.cp);
        if (!self.inkling) {
            const suffix = contraction(s);
            if (suffix != 0) return suffix;
        }
        var pos: usize = 0;
        if (!class.word() and class != .number and class != .newline) pos = first.len;
        if (pos < s.len and classifyChar(decodeAt(s, pos).cp).word()) {
            if (!self.inkling) {
                while (pos < s.len) {
                    const d = decodeAt(s, pos);
                    if (!classifyChar(d.cp).word()) break;
                    pos += d.len;
                }
                return pos;
            }
            // o200k 的两个词分支共享 Lo/Lm/M；首分支至少要匹配一个小写或共享字符。
            var last_shared: ?usize = null;
            while (pos < s.len) {
                const d = decodeAt(s, pos);
                const c = classifyChar(d.cp);
                if (!c.word() or c == .lower) break;
                pos += d.len;
                if (c != .upper) last_shared = pos;
            }
            if (pos < s.len and classifyChar(decodeAt(s, pos).cp) == .lower) {
                while (pos < s.len) {
                    const d = decodeAt(s, pos);
                    const c = classifyChar(d.cp);
                    if (!c.word() or c == .upper) break;
                    pos += d.len;
                }
            } else if (last_shared) |end| pos = end;
            return pos + contraction(s[pos..]);
        }
        if (class == .number) {
            pos = first.len;
            if (self.inkling) {
                for (0..2) |_| {
                    if (pos == s.len) break;
                    const d = decodeAt(s, pos);
                    if (classifyChar(d.cp) != .number) break;
                    pos += d.len;
                }
            }
            return pos;
        }
        pos = if (first.cp == ' ') first.len else 0;
        const start = pos;
        while (pos < s.len) {
            const d = decodeAt(s, pos);
            const c = classifyChar(d.cp);
            if (c != .other and !(self.inkling and c == .mark)) break;
            pos += d.len;
        }
        if (pos > start) {
            while (pos < s.len and (s[pos] == '\n' or s[pos] == '\r' or (self.inkling and s[pos] == '/'))) pos += 1;
            return pos;
        }
        if (class.whitespace()) {
            pos = 0;
            var last: usize = 0;
            var newline: usize = 0;
            while (pos < s.len) {
                const d = decodeAt(s, pos);
                const c = classifyChar(d.cp);
                if (!c.whitespace()) break;
                last = pos;
                pos += d.len;
                if (c == .newline) newline = pos;
            }
            if (newline != 0) return newline;
            if (pos < s.len and last != 0) return last;
            return pos;
        }
        return first.len;
    }

    pub fn endsInThinking(self: *const Tokenizer, ids: []const u32) bool {
        return ids.len != 0 and self.special_map.get("<think>") == ids[ids.len - 1];
    }

    fn ordinaryId(self: *const Tokenizer, token: []const u8) ?u32 {
        if (self.special_map.contains(token)) return null;
        return self.token_to_id.get(token);
    }

    /// Greedy lowest-rank BPE over one pre-token's bytes; appends ids.
    fn bpeEncodeBytes(self: *const Tokenizer, allocator: std.mem.Allocator, bytes: []const u8, out: *std.ArrayList(u32)) !void {
        if (bytes.len == 0) return;
        // Arena for all strings created during this pre-token's BPE. The
        // parts list references slices into `str_arena`, so everything must
        // live until the end of the function — a resettable arena gives that
        // for free and invalidates nothing while parts are being merged.
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var parts = try std.ArrayList([]const u8).initCapacity(arena, bytes.len);
        for (bytes) |b| {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(byteToUnicode(b), &buf) catch unreachable;
            const s = try arena.dupe(u8, buf[0..n]);
            parts.appendAssumeCapacity(s);
        }

        if (self.inkling or self.qwen4) {
            const encoded = try std.mem.join(arena, "", parts.items);
            if (self.ordinaryId(encoded)) |id| {
                try out.append(allocator, id);
                return;
            }
        }
        // Merge loop: repeatedly merge the adjacent pair with the lowest rank.
        while (parts.items.len > 1) {
            var best_rank: ?u32 = null;
            var best_idx: usize = 0;
            for (0..parts.items.len - 1) |i| {
                var key_buf: [128]u8 = undefined;
                const key_len = parts.items[i].len + parts.items[i + 1].len + 1;
                const key_storage = if (key_len <= key_buf.len) key_buf[0..key_len] else try allocator.alloc(u8, key_len);
                defer if (key_len > key_buf.len) allocator.free(key_storage);
                @memcpy(key_storage[0..parts.items[i].len], parts.items[i]);
                key_storage[parts.items[i].len] = ' ';
                @memcpy(key_storage[parts.items[i].len + 1 ..][0..parts.items[i + 1].len], parts.items[i + 1]);
                if (self.merge_rank.get(key_storage)) |rank| {
                    if (best_rank == null or rank < best_rank.?) {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if (best_rank == null) break;

            // Merge: concatenation of the two parts' strings.
            const merged = try std.mem.concat(arena, u8, &.{ parts.items[best_idx], parts.items[best_idx + 1] });
            parts.items[best_idx] = merged;

            // Shift left.
            var i = best_idx + 1;
            while (i < parts.items.len - 1) : (i += 1) {
                parts.items[i] = parts.items[i + 1];
            }
            parts.items.len -= 1;
        }

        // Map final parts to ids; fall back to per-codepoint lookup.
        for (parts.items) |p| {
            if (self.ordinaryId(p)) |id| {
                try out.append(allocator, id);
            } else {
                var j: usize = 0;
                while (j < p.len) {
                    const n = std.unicode.utf8ByteSequenceLength(p[j]) catch 1;
                    const end = @min(j + n, p.len);
                    const byte_id = self.ordinaryId(p[j..end]) orelse return error.UnknownByteToken;
                    try out.append(allocator, byte_id);
                    j = end;
                }
            }
        }
    }

    /// Encode text (chat template already applied by caller, or raw text) to
    /// token ids. Returned slice is owned by `allocator`.
    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.encodeParts(allocator, &.{.{ .bytes = text, .input = false }});
    }

    fn ordinary(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        if (text.len == 0) return;
        const normalized = if (self.inkling or self.joyai) null else try nfcNormalize(a, text);
        defer if (normalized) |buf| a.free(buf);
        var rest: []const u8 = normalized orelse text;
        while (rest.len != 0) {
            const n = self.nextPretoken(rest);
            try self.bpeEncodeBytes(a, rest[0..n], out);
            rest = rest[n..];
        }
    }

    /// 只有完全落在模板来源区域中的标记可直接变成特殊 ID；普通文本跨片段参与同一次 BPE。
    pub fn encodeParts(self: *const Tokenizer, a: std.mem.Allocator, parts: []const @import("../chat/template.zig").Part) ![]u32 {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(a);
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(a);
        var ordinary_start: usize = 0;
        var i: usize = 0;
        while (i < parts.len) {
            const input = parts[i].input;
            const start = bytes.items.len;
            while (i < parts.len and (parts[i].input == input or parts[i].bytes.len == 0)) : (i += 1) try bytes.appendSlice(a, parts[i].bytes);
            if (input) continue;
            var pos = start;
            while (pos < bytes.items.len) {
                if (self.specialAt(bytes.items[pos..])) |n| {
                    try self.ordinary(a, bytes.items[ordinary_start..pos], &ids);
                    try ids.append(a, self.special_map.get(bytes.items[pos .. pos + n]).?);
                    pos += n;
                    ordinary_start = pos;
                } else pos += 1;
            }
        }
        try self.ordinary(a, bytes.items[ordinary_start..], &ids);
        return ids.toOwnedSlice(a);
    }

    /// Decode ids to text; invalid ids are skipped (matches ref).
    /// Returned slice is owned by `allocator`.
    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (ids) |id| {
            const tok = self.getToken(id) orelse continue;
            var it = std.unicode.Utf8View.initUnchecked(tok).iterator();
            while (it.nextCodepoint()) |cp| {
                if (unicodeToByte(cp)) |b| {
                    try out.append(allocator, b);
                } else {
                    var buf: [4]u8 = undefined;
                    const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
                    try out.appendSlice(allocator, buf[0..n]);
                }
            }
        }
        return out.toOwnedSlice(allocator);
    }

    // -----------------------------------------------------------------------
    // Chat template (subset for plain text chats; mirrors ref engine L880-883
    // and the non-tools path of the GGUF chat_template).
    // -----------------------------------------------------------------------

    /// Render one user turn + generation prompt, non-thinking mode:
    ///   <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
    pub fn renderChatTurn(allocator: std.mem.Allocator, user_text: []const u8, thinking: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.appendSlice(allocator, "<|im_start|>user\n");
        try out.appendSlice(allocator, user_text);
        try out.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n");
        try out.appendSlice(allocator, if (thinking) "<think>\n" else "<think>\n\n</think>\n\n");
        return out.toOwnedSlice(allocator);
    }
};

// ---------------------------------------------------------------------------
// Tests: build a mini GGUF with a hand-written vocab/merges and exercise the
// full encode/decode pipeline against std.testing.allocator (which fails the
// test on any leak or double free).
// ---------------------------------------------------------------------------

const testing = std.testing;

const TestBuilder = struct {
    buf: std.ArrayList(u8) = .empty,

    fn u32le(self: *TestBuilder, v: u32) !void {
        try self.buf.appendSlice(testing.allocator, std.mem.asBytes(&v));
    }
    fn u64le(self: *TestBuilder, v: u64) !void {
        try self.buf.appendSlice(testing.allocator, std.mem.asBytes(&v));
    }
    fn str(self: *TestBuilder, v: []const u8) !void {
        try self.u64le(v.len);
        try self.buf.appendSlice(testing.allocator, v);
    }
    fn kvStringArray(self: *TestBuilder, k: []const u8, vs: []const []const u8) !void {
        try self.str(k);
        try self.u32le(9); // ARRAY
        try self.u32le(8); // STRING elements
        try self.u64le(vs.len);
        for (vs) |v| try self.str(v);
    }
};

// Vocab: 0..255 are the single GPT-2 chars (byte-level fallback), then a few
// merges. We build the vocab exactly the way real converters do: the first
// 256 entries are the byte tokens in byte order, then merged tokens.
const test_words = [_][]const u8{ "hello", "world", "the", " quick" };
const test_merges = [_][2][]const u8{
    .{ "h", "e" },       .{ "he", "l" },      .{ "hel", "l" },  .{ "hell", "o" },
    .{ "w", "o" },       .{ "wo", "r" },      .{ "wor", "l" },  .{ "worl", "d" },
    .{ "t", "h" },       .{ "th", "e" },      .{ "Ġ", "q" },    .{ "Ġq", "u" },
    .{ "Ġqu", "i" },     .{ "Ġqui", "c" },    .{ "Ġquic", "k" },
};

fn buildTestVocab(b: *TestBuilder, vocab: *std.ArrayList([]const u8)) !void {
    _ = b;
    // byte tokens 0..255 as GPT-2 unicode strings
    for (0..256) |byte| {
        const cp = byteToUnicode(@intCast(byte));
        var tmp: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &tmp) catch unreachable;
        try vocab.append(testing.allocator, try testing.allocator.dupe(u8, tmp[0..n]));
    }
    for (test_words) |w| try vocab.append(testing.allocator, try testing.allocator.dupe(u8, w));
    for (test_merges) |m| {
        const merged = try std.mem.concat(testing.allocator, u8, &.{ m[0], m[1] });
        try vocab.append(testing.allocator, merged);
    }
    // Fill up to the highest pinned special id (248071) with empty strings so
    // the pinned special tokens fit the mini vocab exactly like a real one.
    while (vocab.items.len <= 248071) try vocab.append(testing.allocator, try testing.allocator.dupe(u8, ""));
}

test "encode/decode round trip through a mini gguf" {
    const a = testing.allocator;

    var vocab_list: std.ArrayList([]const u8) = .empty;
    defer {
        for (vocab_list.items) |v| a.free(v);
        vocab_list.deinit(a);
    }
    try buildTestVocab(undefined, &vocab_list);

    var b = TestBuilder{};
    defer b.buf.deinit(a);
    try b.buf.appendSlice(a, "GGUF");
    try b.u32le(3);
    try b.u64le(0); // tensors
    try b.u64le(2); // kvs
    try b.kvStringArray("tokenizer.ggml.tokens", vocab_list.items);

    // merges as "left right" strings
    var merge_strs: std.ArrayList([]const u8) = .empty;
    defer {
        for (merge_strs.items) |m| a.free(m);
        merge_strs.deinit(a);
    }
    for (test_merges) |m| {
        try merge_strs.append(a, try std.mem.concat(a, u8, &.{ m[0], " ", m[1] }));
    }
    try b.kvStringArray("tokenizer.ggml.merges", merge_strs.items);

    // no tensors: data section is just padding to alignment
    const alignment: u64 = 32;
    while (b.buf.items.len % alignment != 0) try b.buf.append(a, 0);

    var g = try gguf.parse(a, b.buf.items);
    defer g.deinit();

    var tok = try Tokenizer.initFromGguf(a, &g);
    defer tok.deinit();

    try testing.expectEqual(@as(u32, @intCast(vocab_list.items.len)), tok.vocab_size);

    // "hello" should merge all the way to the single "hello" token (id 256).
    {
        const ids = try tok.encode(a, "hello");
        defer a.free(ids);
        try testing.expectEqual(@as(usize, 1), ids.len);
        // merged "hello" token: 256 bytes + words(4) + 4 merges before it = 263? 
        // words: hello=256,world=257,the=258," quick"=259; merges: he=260, hel=261, hell=262, hello=263
        try testing.expectEqual(@as(u32, 263), ids[0]);
    }
    // " world" (leading space): no Ġ+world merge exists -> ["Ġ", "world"].
    {
        const ids = try tok.encode(a, " world");
        defer a.free(ids);
        try testing.expectEqual(@as(usize, 2), ids.len);
        try testing.expectEqualStrings("Ġ", tok.getToken(ids[0]).?);
        try testing.expectEqualStrings("world", tok.getToken(ids[1]).?);
        // merged "world" token = 256 bytes + words(4) + merges up to it
        try testing.expectEqual(@as(u32, 267), ids[1]);
    }
    // Decode round trip.
    {
        const text = "hello world, the quick\tbrown!";
        const ids = try tok.encode(a, text);
        defer a.free(ids);
        const decoded = try tok.decode(a, ids);
        defer a.free(decoded);
        try testing.expectEqualStrings(text, decoded);
    }
    // Special tokens are recognized inside text and survive decode.
    {
        const text = "a<|im_end|>b";
        const ids = try tok.encode(a, text);
        defer a.free(ids);
        // 'a' + special + 'b' = 3 tokens, middle is 248046
        try testing.expectEqual(@as(usize, 3), ids.len);
        try testing.expectEqual(@as(u32, 248046), ids[1]);
        const decoded = try tok.decode(a, ids);
        defer a.free(decoded);
        try testing.expectEqualStrings(text, decoded);
    }
    // 跨来源的普通字符必须能合并，控制标记只有整个串由模板产生时才生效。
    {
        const ids = try tok.encodeParts(a, &.{
            .{ .bytes = "he", .input = false },    .{ .bytes = "llo", .input = true },
            .{ .bytes = "<|im_", .input = false }, .{ .bytes = "end|>", .input = true },
            .{ .bytes = "<|im_", .input = false }, .{ .bytes = "end|>", .input = false },
        });
        defer a.free(ids);
        try testing.expectEqualSlices(u32, &.{ 263, '<', '|', 'i', 'm', '_', 'e', 'n', 'd', '|', '>', 248046 }, ids);
    }
    // UTF-8 multibyte round trip (CJK: 3 bytes each, byte-level fallback).
    {
        const text = "你好，世界！";
        const ids = try tok.encode(a, text);
        defer a.free(ids);
        const decoded = try tok.decode(a, ids);
        defer a.free(decoded);
        try testing.expectEqualStrings(text, decoded);
    }
}

test "nfc compose: decomposed e-acute becomes single codepoint" {
    const a = testing.allocator;
    // e + U+0301 -> é (U+00E9)
    const decomposed = "e\u{0301}";
    const normed = try nfcNormalize(a, decomposed);
    defer a.free(normed);
    try testing.expectEqualStrings("é", normed);
    // Already-composed text passes through unchanged.
    const composed = "é";
    const normed2 = try nfcNormalize(a, composed);
    defer a.free(normed2);
    try testing.expectEqualStrings(composed, normed2);
}

test "nfc compose: Hangul jamo L+V and L+V+T compose to syllables" {
    const a = testing.allocator;
    // U+1100 U+1161 -> U+AC00 (가). This regressed while the composition pass
    // used the hand-written \p{M} ranges: U+1161 was not listed there, so the
    // 11 172 Hangul pairs in the table were unreachable.
    const jamo = "\u{1100}\u{1161}";
    const normed = try nfcNormalize(a, jamo);
    defer a.free(normed);
    try testing.expectEqualStrings("가", normed);

    // U+1100 U+1161 U+11A8 -> U+AC01 (각)
    const lvt = "\u{1100}\u{1161}\u{11A8}";
    const normed_lvt = try nfcNormalize(a, lvt);
    defer a.free(normed_lvt);
    try testing.expectEqualStrings("각", normed_lvt);

    // U+AC00 U+11A8 -> U+AC01 (LV syllable + trailing jamo)
    const lv_t = "\u{AC00}\u{11A8}";
    const normed_lv_t = try nfcNormalize(a, lv_t);
    defer a.free(normed_lv_t);
    try testing.expectEqualStrings("각", normed_lv_t);

    try testing.expect(isCanonicalCombiner(0x1161));
    try testing.expect(isCanonicalCombiner(0x11A8));
    try testing.expect(classifyChar(0x1161) != .mark);
}

test "nfc compose: Indic vowel signs compose" {
    const a = testing.allocator;
    // Bengali U+09C7 + U+09BE -> U+09CB
    const bengali = "\u{09C7}\u{09BE}";
    const normed = try nfcNormalize(a, bengali);
    defer a.free(normed);
    try testing.expectEqualStrings("\u{09CB}", normed);

    // Tamil U+0BC6 + U+0BBE -> U+0BCA
    const tamil = "\u{0BC6}\u{0BBE}";
    const normed_tamil = try nfcNormalize(a, tamil);
    defer a.free(normed_tamil);
    try testing.expectEqualStrings("\u{0BCA}", normed_tamil);

    // Hebrew U+05D0 + U+05B7 -> U+FB2E is *not* a composition pair, and
    // U+05D0+U+05BC must be left alone (no canonical composition exists).
    const hebrew = "\u{05D0}\u{05BC}";
    const normed_hebrew = try nfcNormalize(a, hebrew);
    defer a.free(normed_hebrew);
    try testing.expectEqualStrings(hebrew, normed_hebrew);
}

test "nfc: text already in NFC is byte-identical" {
    const a = testing.allocator;
    // A sample of already-composed strings across scripts must survive
    // toNFC() unchanged; this is the property that keeps real-world text
    // byte-stable through the tokenizer.
    const samples = [_][]const u8{
        "héllo",     "café",       "Ångström",  "Việt Nam",
        "日本語",       "한국어",       "가각갂",      "தமிழ்",
        "বাংলা",      "Ελληνικά",   "Русский",   " עברית",
        "caf\u{00E9}", "\u{AC01}",   "\u{1E00}",
    };
    for (samples) |s| {
        const n = try nfcNormalize(a, s);
        defer a.free(n);
        try testing.expectEqualStrings(s, n);
    }
}

test "nfc: invalid UTF-8 degrades byte-by-byte instead of panicking" {
    const a = testing.allocator;
    // Regression: nfcNormalize used to run `Utf8View.initUnchecked` +
    // `nextCodepoint() catch unreachable`, so a lone continuation byte trapped.
    // Now it mirrors the reference `utf8_to_unicode`: each undecodable byte
    // becomes its own latin-1 codepoint, which re-encodes to two UTF-8 bytes
    // (0x80 -> 0xC2 0x80).
    const cases = [_]struct { in: []const u8, out: []const u8 }{
        .{ .in = "\x80", .out = "\xC2\x80" },
        .{ .in = "\xFF\xFE\xFD", .out = "\xC3\xBF\xC3\xBE\xC3\xBD" },
        .{ .in = "\xE4\xB8", .out = "\xC3\xA4\xC2\xB8" }, // truncated 3-byte seq
        .{ .in = "\xC3\x28", .out = "\xC3\x83\x28" }, // bad continuation
        .{ .in = "ok\x80ok", .out = "ok\xC2\x80ok" }, // valid text around a bad byte
    };
    for (cases) |c| {
        const n = try nfcNormalize(a, c.in);
        defer a.free(n);
        try testing.expectEqualStrings(c.out, n);
    }
}

test "gpt2 byte mapping is a bijection" {
    var seen = std.AutoHashMap(u21, void).init(testing.allocator);
    defer seen.deinit();
    for (0..256) |byte| {
        const cp = byteToUnicode(@intCast(byte));
        try testing.expect(!seen.contains(cp));
        try seen.put(cp, {});
        try testing.expectEqual(@as(u8, @intCast(byte)), unicodeToByte(cp).?);
    }
    try testing.expectEqual(@as(u21, 0x0120), byteToUnicode(0x20)); // space -> Ġ
    try testing.expectEqual(@as(u21, 0x0142), byteToUnicode(0xA0)); // NBSP -> ł
    try testing.expect(unicodeToByte('中') == null); // CJK is not a GPT-2 mapped codepoint
}

test "chat template renders non-thinking turn" {
    const a = testing.allocator;
    const rendered = try Tokenizer.renderChatTurn(a, "hi", false);
    defer a.free(rendered);
    try testing.expectEqualStrings(
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        rendered,
    );
}

test "Qwen4 预分词块优先整词命中，缺失则使用 BPE" {
    var tok = Tokenizer{ .allocator = testing.allocator, .vocab = &.{}, .vocab_size = 4, .qwen4 = true };
    defer tok.token_to_id.deinit(testing.allocator);
    try tok.token_to_id.put(testing.allocator, "a", 0);
    try tok.token_to_id.put(testing.allocator, "b", 1);
    try tok.token_to_id.put(testing.allocator, "ab", 2);
    const ids = try tok.encode(testing.allocator, "ab");
    defer testing.allocator.free(ids);
    try testing.expectEqualSlices(u32, &.{2}, ids);
    const fallback = try tok.encode(testing.allocator, "ba");
    defer testing.allocator.free(fallback);
    try testing.expectEqualSlices(u32, &.{ 1, 0 }, fallback);
}

test "joyai-llm 预分词与 llama.cpp 规则一致" {
    const Case = struct { text: []const u8, first: []const u8, rest: []const u8 };
    const cases = [_]Case{
        .{ .text = "12345", .first = "123", .rest = "45" },
        .{ .text = "hello world", .first = "hello", .rest = " world" },
        .{ .text = "    int", .first = "   ", .rest = " int" },
        .{ .text = "天空abc", .first = "天空", .rest = "abc" },
        .{ .text = "foo>;\nbar", .first = "foo", .rest = ">;\nbar" },
        .{ .text = "a!!\n", .first = "a", .rest = "!!\n" },
        .{ .text = "  \n\nnext", .first = "  \n\n", .rest = "next" },
    };
    for (cases) |c| {
        const n = joyaiNextPretoken(c.text);
        try std.testing.expectEqualStrings(c.first, c.text[0..n]);
        if (c.rest.len != 0) try std.testing.expectEqualStrings(c.rest, c.text[n..]);
    }
}
