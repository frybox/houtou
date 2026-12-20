//! 统一模型目录/文件入口。
//!
//! 目前支持两种权重容器与两种模型配置文件：
//!   * GGUF 文件（单文件或 `-00001-of-0000N.gguf` 分片） + GGUF KV 元数据
//!   * safetensors 目录（`model.safetensors.index.json` 或多分片/单文件）
//!     * Hugging Face 目录：`config.json`、`tokenizer.json` / `tokenizer_config.json`
//!     * Mistral 原生目录：`params.json`、`tekken.json`
//!
//! 这一层不解释具体架构参数；引擎拿到 `ModelSource` 后仍按各自 Config
//! 解析。它只把“目录里有什么文件、张量在哪、配置与分词器是什么格式”
//! 从各引擎里集中出来，避免每个引擎各写一套文件探测逻辑。
const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const adapters = @import("model_adapters.zig");
pub const TensorView = adapters.TensorView;

pub const ContainerFormat = enum { gguf, safetensors_dir };
pub const ConfigFormat = enum { gguf_kv, hf_config_json, mistral_params_json };
pub const TokenizerFormat = enum { gguf_vocab, hf_tokenizer_json, tekken_json, none };

pub const Error = error{
    EmptyPath,
    UnsupportedModel,
    MissingConfig,
    InvalidConfig,
    MissingTokenizer,
    InvalidTokenizer,
    MissingTensor,
    UnexpectedEof,
};

pub const GGUF = struct {
    /// 第一片（`files[0]` 的拷贝，保留给只需首片元数据的调用方）。
    file: gguf.File,
    /// 第一片的只读 mmap（`maps[0]` 的拷贝）。
    map: Io.File.MemoryMap,
    /// 全部已解析分片（`split.count` 片；单文件长度 1）。
    files: []gguf.File,
    /// 与 `files` 一一对应的只读 mmap；由 `deinit` 负责释放。
    maps: []Io.File.MemoryMap,
    /// 第一片文件路径。
    path: []const u8,
    /// 整个 GGUF split 的分片数（`split.count`，单文件为 1）。
    shard_count: u64,
    /// 该文件是否是分片的第一片。
    first_shard: bool,
};

pub const Safetensors = struct {
    store: safetensors.FileSet,
    /// 模型目录路径（调用方提供的 path）。
    directory: []const u8,
    /// 配置解析后的 JSON 值；引擎的 Config 适配器直接读取它。
    config: std.json.Value = .null,
    /// 配置文件名：`config.json` 或 `params.json`。
    config_name: []const u8,
    config_format: ConfigFormat,
};

pub const TokenizerInfo = struct {
    format: TokenizerFormat,
    /// `tokenizer.json` / `tokenizer_config.json` / `tekken.json` 的路径；
    /// GGUF 时为 null。
    path: ?[]const u8 = null,
    /// HF/GGUF 的 pre-tokenizer 名（例如 `qwen35`、`qwen4`、`tekken-num3`），
    /// 目录格式从 tokenizer.json / params / tekken 推不出来时为 null。
    pre: ?[]const u8 = null,
};

pub const ModelSource = union(ContainerFormat) {
    gguf: GGUF,
    safetensors_dir: Safetensors,

    pub const Loaded = struct {
        source: ModelSource,
        config_format: ConfigFormat,
        tokenizer: TokenizerInfo,
        /// 统一探测出的架构名（`general.architecture` 或 `config.json` 的
        /// `architectures[0]` / `params.json` 的 `model_type`）。
        architecture: []const u8,
        /// 模型提供给引擎的场景名（例如 `qwen4_moe`、`deepseek41`）。
        model_type: ?[]const u8 = null,
        /// GGUF 元数据或 safetensors 目录中的模型名。
        name: []const u8,
        /// 第一片 / 目录。
        path: []const u8,
        /// 可选 chat template 原文（GGUF `tokenizer.chat_template` 或目录的
        /// `chat_template.jinja` / `tokenizer_config.json` 内嵌模板）。
        chat_template: ?[]const u8 = null,
        /// safetensors 目录的 tokenizer 自身声明的 eos 词元 id（来自
        /// `tokenizer_config.json` 的 `eos_token` 在 tokenizer.json 中的 id）。
        /// GGUF 的 `tokenizer.ggml.eos_token_id` 就是同一个来源；Qwen4 等模型
        /// 的 `config.json` 里 eos_token_id 可能是 PLE 哈希用的 EOS（<|endoftext|>），
        /// 与生成长度停止用的 <|im_end|> 不同，所以单独记录。
        tokenizer_eos_token_id: ?u32 = null,
        /// safetensors 目录 tokenizer_config.json 声明的 bos token 文本（chat 模板
        /// 开头要逐字发出的特殊标记，如 Muse 的 `<|begin_of_text|>`）。
        tokenizer_bos_token: ?[]const u8 = null,
        /// 张量数量。
        tensor_count: usize,
        started_maps: bool = false,
        pub fn isGguf(self: *const Loaded) bool {
            return self.source == .gguf;
        }

        pub fn isSafetensors(self: *const Loaded) bool {
            return self.source == .safetensors_dir;
        }

        pub fn ggufFile(self: *const Loaded) ?*const gguf.File {
            return switch (self.source) {
                .gguf => |*g| &g.file,
                .safetensors_dir => null,
            };
        }

        pub fn safetensorsStore(self: *const Loaded) ?*const safetensors.FileSet {
            return switch (self.source) {
                .safetensors_dir => |*s| &s.store,
                .gguf => null,
            };
        }

        pub fn configUint(self: *const Loaded, key: []const u8) ?u64 {
            return switch (self.source) {
                .gguf => |*g| g.file.getUint(key),
                .safetensors_dir => |*s| if (s.config == .object) valueUint(s.config.object.get(key) orelse .null) else null,
            };
        }

        pub fn configFloat(self: *const Loaded, key: []const u8) ?f64 {
            return switch (self.source) {
                .gguf => |*g| g.file.getFloat(key),
                .safetensors_dir => |*s| if (s.config == .object) blk: {
                    const v = s.config.object.get(key) orelse break :blk null;
                    break :blk switch (v) {
                        .float => |x| x,
                        .integer => |x| @floatFromInt(x),
                        else => null,
                    };
                } else null,
            };
        }

        pub fn configString(self: *const Loaded, key: []const u8) ?[]const u8 {
            return switch (self.source) {
                .gguf => |*g| g.file.getString(key),
                .safetensors_dir => |*s| if (s.config == .object) valueString(s.config.object.get(key) orelse .null) else null,
            };
        }

        /// 读取顶层 JSON 中某个对象下的整型字段（例如 HF `text_config`、
        /// `rope_parameters`、`rope_scaling`、`moe`）；GGUF 返回 null。
        pub fn configSectionUint(self: *const Loaded, section: []const u8, key: []const u8) ?u64 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| if (s.config == .object and s.config.object.get(section) != null and s.config.object.get(section).? == .object)
                    valueUint(s.config.object.get(section).?.object.get(key) orelse .null)
                else
                    null,
            };
        }

        pub fn configSectionFloat(self: *const Loaded, section: []const u8, key: []const u8) ?f64 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| if (s.config == .object and s.config.object.get(section) != null and s.config.object.get(section).? == .object) blk: {
                    const v = s.config.object.get(section).?.object.get(key) orelse break :blk null;
                    break :blk switch (v) {
                        .float => |x| x,
                        .integer => |x| @floatFromInt(x),
                        else => null,
                    };
                } else null,
            };
        }

        pub fn configSectionString(self: *const Loaded, section: []const u8, key: []const u8) ?[]const u8 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| if (s.config == .object and s.config.object.get(section) != null and s.config.object.get(section).? == .object)
                    valueString(s.config.object.get(section).?.object.get(key) orelse .null)
                else
                    null,
            };
        }

        pub fn configValue(self: *const Loaded, key: []const u8) ?std.json.Value {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| if (s.config == .object) s.config.object.get(key) else null,
            };
        }

        /// 读取文本配置段（HF `text_config`，否则根对象）下的整型字段；GGUF 返回 null。
        pub fn textUint(self: *const Loaded, key: []const u8) ?u64 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    break :blk if (tc == .object) valueUint(tc.object.get(key) orelse .null) else null;
                },
            };
        }

        pub fn textInt(self: *const Loaded, key: []const u8) ?i64 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    break :blk if (tc == .object) blk2: {
                        const v = tc.object.get(key) orelse break :blk2 null;
                        break :blk2 switch (v) {
                            .integer => |x| x,
                            else => null,
                        };
                    } else null;
                },
            };
        }

        pub fn textFloat(self: *const Loaded, key: []const u8) ?f64 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    break :blk if (tc == .object) blk2: {
                        const v = tc.object.get(key) orelse break :blk2 null;
                        break :blk2 switch (v) {
                            .float => |x| x,
                            .integer => |x| @floatFromInt(x),
                            else => null,
                        };
                    } else null;
                },
            };
        }

        pub fn textBool(self: *const Loaded, key: []const u8) ?bool {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    break :blk if (tc == .object) blk2: {
                        const v = tc.object.get(key) orelse break :blk2 null;
                        break :blk2 if (v == .bool) v.bool else null;
                    } else null;
                },
            };
        }

        pub fn textString(self: *const Loaded, key: []const u8) ?[]const u8 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    break :blk if (tc == .object) valueString(tc.object.get(key) orelse .null) else null;
                },
            };
        }

        pub fn textValue(self: *const Loaded, key: []const u8) ?std.json.Value {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    break :blk if (tc == .object) tc.object.get(key) else null;
                },
            };
        }

        /// 读取 `text_config.<section>.<key>`（例如 `rope_parameters.rope_theta`、`mtp.num_hidden_layers`）。
        pub fn textSectionUint(self: *const Loaded, section: []const u8, key: []const u8) ?u64 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    if (tc != .object) break :blk null;
                    const sec = tc.object.get(section) orelse break :blk null;
                    break :blk if (sec == .object) valueUint(sec.object.get(key) orelse .null) else null;
                },
            };
        }

        pub fn textSectionFloat(self: *const Loaded, section: []const u8, key: []const u8) ?f64 {
            return switch (self.source) {
                .gguf => null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    if (tc != .object) break :blk null;
                    const sec = tc.object.get(section) orelse break :blk null;
                    if (sec != .object) break :blk null;
                    const v = sec.object.get(key) orelse break :blk null;
                    break :blk switch (v) {
                        .float => |x| x,
                        .integer => |x| @floatFromInt(x),
                        else => null,
                    };
                },
            };
        }

        pub fn vocabSize(self: *const Loaded) ?u64 {
            return switch (self.source) {
                .gguf => |*g| g.file.getUint("tokenizer.ggml.vocab_size") orelse
                    (if (g.file.findKey("tokenizer.ggml.tokens")) |v| if (v.* == .array) v.array.count else null else null),
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    break :blk if (tc == .object) valueUint(tc.object.get("vocab_size") orelse .null) else null;
                },
            };
        }

        /// 释放底层文件映射（GGUF 各分片 / safetensors 各 shard）。
        pub fn deinit(self: *Loaded, io: Io) void {
            self.source.deinit(io);
        }

        /// 全部张量字节数之和，可排除名字包含 `exclude` 的张量。
        pub fn weightBytes(self: *const Loaded, exclude: ?[]const u8) usize {
            return self.source.weightBytes(exclude);
        }

        /// GGUF 的 `general.file_type`（量化类型编号）；非 GGUF 源返回 null。
        pub fn fileType(self: *const Loaded) ?u64 {
            return switch (self.source) {
                .gguf => |*g| g.file.getUint("general.file_type"),
                .safetensors_dir => null,
            };
        }

        /// 首片文件映射的字节（adapter 校验 base sha256 用）；非 GGUF 源返回 null。
        pub fn firstShardBytes(self: *const Loaded) ?[]const u8 {
            return switch (self.source) {
                .gguf => |*g| g.map.memory,
                .safetensors_dir => null,
            };
        }

        /// 全部文件映射（锁页等按地址归属判断用）。
        pub fn fileMappings(self: *const Loaded) []const Io.File.MemoryMap {
            return self.source.fileMappings();
        }

        /// 判断模型是否属于给定架构族（GGUF 的 architecture 名，如 "qwen4exp"）。
        pub fn isArch(self: *const Loaded, gguf_arch: []const u8) bool {
            return switch (self.source) {
                .gguf => std.mem.eql(u8, self.architecture, gguf_arch),
                .safetensors_dir => (std.mem.eql(u8, gguf_arch, "qwen4exp") and adapters.isQwen4(self.architecture, self.model_type)) or
                    (std.mem.eql(u8, gguf_arch, "qwen35") and adapters.isQwen35(self.architecture, self.model_type)) or
                    (std.mem.eql(u8, gguf_arch, "qwen3") and adapters.isQwen3(self.architecture, self.model_type)) or
                    (std.mem.eql(u8, gguf_arch, "muse-glimmer") and adapters.isMuseGlimmer(self.architecture, self.model_type)),
            };
        }

        const QwenKind = enum { none, qwen4, qwen35, qwen3, muse };
        fn adapterKind(self: *const Loaded) QwenKind {
            return switch (self.source) {
                .gguf => .none,
                .safetensors_dir => if (adapters.isQwen4(self.architecture, self.model_type))
                    .qwen4
                else if (adapters.isQwen35(self.architecture, self.model_type))
                    .qwen35
                else if (adapters.isQwen3(self.architecture, self.model_type))
                    .qwen3
                else if (adapters.isMuseGlimmer(self.architecture, self.model_type))
                    .muse
                else
                    .none,
            };
        }

        /// 生成停止用的 eos：GGUF 取 tokenizer.ggml.eos_token_id；
        /// HF 取 tokenizer_config 的 eos（<|im_end|>），缺失时退回 config 的 eos_token_id。
        pub fn stopTokenId(self: *const Loaded) ?u32 {
            return switch (self.source) {
                .gguf => |*g| if (g.file.getUint("tokenizer.ggml.eos_token_id")) |v| @intCast(v) else null,
                .safetensors_dir => self.tokenizer_eos_token_id orelse self.eosTokenId(),
            };
        }

        fn logicalKey(self: *const Loaded, buf: []u8, key: []const u8) ?[]const u8 {
            return std.fmt.bufPrint(buf, "{s}.{s}", .{ self.architecture, key }) catch null;
        }

        /// 逻辑键是否存在（GGUF 看 KV 是否有该键；目前 HF 适配层按需提供）。
        pub fn infoHas(self: *const Loaded, key: []const u8) bool {
            return switch (self.source) {
                .gguf => |*g| blk: {
                    var buf: [128]u8 = undefined;
                    const k = self.logicalKey(&buf, key) orelse break :blk false;
                    break :blk g.file.findKey(k) != null;
                },
                .safetensors_dir => false,
            };
        }

        /// 逻辑配置（GGUF 键名，无架构前缀）读取。GGUF 直接读 KV；HF 目录走
        /// qwen4exp 适配层映射到 text_config / I64 张量。
        pub fn infoUint(self: *const Loaded, key: []const u8) ?u64 {
            return switch (self.source) {
                .gguf => |*g| blk: {
                    var buf: [128]u8 = undefined;
                    const k = self.logicalKey(&buf, key) orelse break :blk null;
                    break :blk g.file.getUint(k);
                },
                .safetensors_dir => |*s| switch (self.adapterKind()) {
                    .qwen4 => adapters.qwen4ConfigUint(&s.store, s.config, key),
                    .qwen35 => adapters.qwenConfigUint(&s.store, s.config, key, true),
                    .qwen3 => adapters.qwenConfigUint(&s.store, s.config, key, false),
                    .muse => adapters.museConfigUint(&s.store, s.config, key),
                    .none => null,
                },
            };
        }

        pub fn infoFloat(self: *const Loaded, key: []const u8) ?f64 {
            return switch (self.source) {
                .gguf => |*g| blk: {
                    var buf: [128]u8 = undefined;
                    const k = self.logicalKey(&buf, key) orelse break :blk null;
                    break :blk g.file.getFloat(k);
                },
                .safetensors_dir => |*s| switch (self.adapterKind()) {
                    .qwen4 => adapters.qwen4ConfigFloat(&s.store, s.config, key),
                    .qwen35, .qwen3 => adapters.qwenConfigFloat(&s.store, s.config, key),
                    .muse => adapters.museConfigFloat(&s.store, s.config, key),
                    .none => null,
                },
            };
        }

        pub fn infoBool(self: *const Loaded, key: []const u8) ?bool {
            return switch (self.source) {
                .gguf => |*g| blk: {
                    var buf: [128]u8 = undefined;
                    const k = self.logicalKey(&buf, key) orelse break :blk null;
                    const v = g.file.findKey(k) orelse break :blk null;
                    break :blk if (v.* == .boolean) v.boolean else null;
                },
                .safetensors_dir => |*s| switch (self.adapterKind()) {
                    .qwen4 => adapters.qwen4ConfigBool(&s.store, s.config, key),
                    .muse => adapters.museConfigBool(&s.store, s.config, key),
                    else => null,
                },
            };
        }

        pub fn infoString(self: *const Loaded, key: []const u8) ?[]const u8 {
            return switch (self.source) {
                .gguf => |*g| blk: {
                    var buf: [128]u8 = undefined;
                    const k = self.logicalKey(&buf, key) orelse break :blk null;
                    break :blk g.file.getString(k);
                },
                .safetensors_dir => |*s| switch (self.adapterKind()) {
                    .qwen4 => adapters.qwen4ConfigString(&s.store, s.config, key),
                    else => null,
                },
            };
        }

        /// 逻辑数组配置（GGUF 的 ARRAY 值 / HF 适配层推导的列表）。
        pub fn infoUintList(self: *const Loaded, a: Allocator, key: []const u8) !?[]u64 {
            return switch (self.source) {
                .gguf => |*g| {
                    var buf: [128]u8 = undefined;
                    const k = self.logicalKey(&buf, key) orelse return null;
                    const v = g.file.findKey(k) orelse return null;
                    if (v.* != .array) return error.InvalidConfig;
                    const out = try a.alloc(u64, v.array.count);
                    var r = gguf.arrayReader(&g.file, v.array);
                    for (out) |*z| z.* = try gguf.arrayElemU64(&r, v.array.element_type);
                    return out;
                },
                .safetensors_dir => |*s| switch (self.adapterKind()) {
                    .qwen4 => try adapters.qwen4ConfigUintList(a, &s.store, s.config, key),
                    .qwen35, .qwen3 => try adapters.qwenConfigUintList(a, &s.store, s.config, key),
                    .muse => try adapters.museConfigUintList(a, &s.store, s.config, key),
                    .none => null,
                },
            };
        }

        /// 逻辑浮点数组配置（GGUF 的 float32/float64/整型 ARRAY 值）。
        pub fn infoFloatList(self: *const Loaded, a: Allocator, key: []const u8) !?[]f32 {
            return switch (self.source) {
                .gguf => |*g| blk: {
                    var buf: [128]u8 = undefined;
                    const k = self.logicalKey(&buf, key) orelse break :blk null;
                    const v = g.file.findKey(k) orelse break :blk null;
                    if (v.* != .array) return error.InvalidConfig;
                    const out = try a.alloc(f32, @intCast(v.array.count));
                    var r = gguf.arrayReader(&g.file, v.array);
                    for (out) |*x| {
                        const raw = try gguf.arrayElemU64(&r, v.array.element_type);
                        x.* = switch (v.array.element_type) {
                            .float32 => @bitCast(@as(u32, @intCast(raw))),
                            .float64 => @floatCast(@as(f64, @bitCast(raw))),
                            .int32 => @floatFromInt(@as(i32, @bitCast(@as(u32, @intCast(raw))))),
                            .uint32 => @floatFromInt(@as(u32, @intCast(raw))),
                            .int64 => @floatFromInt(@as(i64, @bitCast(raw))),
                            .uint64 => @floatFromInt(raw),
                            else => return error.InvalidConfig,
                        };
                    }
                    break :blk out;
                },
                .safetensors_dir => null,
            };
        }

        /// 逻辑张量（GGUF 张量名）访问。GGUF 在所有分片中查找；HF 目录由适配层
        /// 完成命名映射与格式转换。返回的 `dims` 为 GGUF 顺序（ne0 在前）。
        pub fn tensor(self: *const Loaded, a: Allocator, name: []const u8) !?TensorView {
            return switch (self.source) {
                .gguf => |*g| blk: {
                    for (g.files) |*f| {
                        if (f.findTensor(name)) |t| {
                            const data = f.tensorData(t) catch return error.UnexpectedEof;
                            break :blk TensorView{ .data = data, .ttype = t.ttype, .dims = t.dims };
                        }
                    }
                    break :blk null;
                },
                .safetensors_dir => |*s| switch (self.adapterKind()) {
                    .qwen4 => try adapters.qwen4Tensor(a, &s.store, s.config, name),
                    .qwen35 => try adapters.qwenTensor(a, &s.store, s.config, name, true),
                    .qwen3 => try adapters.qwenTensor(a, &s.store, s.config, name, false),
                    .muse => try adapters.museTensor(a, &s.store, s.config, name),
                    .none => null,
                },
            };
        }

        /// 把张量展宽/反量化为 f32（1D 向量加载用）。
        pub fn tensorToF32(self: *const Loaded, a: Allocator, tv: TensorView) ![]f32 {
            _ = self;
            const n = tv.nElems();
            const out = try a.alloc(f32, n);
            switch (tv.ttype) {
                .f32 => @memcpy(out, @as([*]const f32, @ptrCast(@alignCast(tv.data.ptr)))[0..n]),
                .f16 => {
                    const src: [*]const u16 = @ptrCast(@alignCast(tv.data.ptr));
                    for (0..n) |i| out[i] = @floatCast(@as(f16, @bitCast(src[i])));
                },
                .bf16 => {
                    const src: [*]const u16 = @ptrCast(@alignCast(tv.data.ptr));
                    for (0..n) |i| out[i] = @as(f32, @bitCast(@as(u32, @intCast(src[i])) << 16));
                },
                else => {
                    const deq = dequantFnFor(tv.ttype) orelse return error.UnsupportedTensorType;
                    const be = gguf.blockElems(tv.ttype);
                    const bb = gguf.blockBytes(tv.ttype);
                    if (n % be != 0) return error.NotMultipleOfBlock;
                    var b: usize = 0;
                    while (b < n / be) : (b += 1) deq(tv.data[b * bb ..][0..bb], out[b * be ..][0..be]);
                },
            }
            return out;
        }

        pub fn eosTokenId(self: *const Loaded) ?u32 {
            return switch (self.source) {
                .gguf => |*g| if (g.file.getUint("tokenizer.ggml.eos_token_id")) |v| @intCast(v) else null,
                .safetensors_dir => |*s| blk: {
                    const tc = textConfig(s.config);
                    if (tc != .object) break :blk null;
                    if (valueUint(tc.object.get("eos_token_id") orelse .null)) |v| break :blk @intCast(v);
                    if (tc.object.get("eos_token_id")) |v| if (v == .array and v.array.items.len > 0 and v.array.items[0] == .integer) break :blk @intCast(v.array.items[0].integer);
                    break :blk null;
                },
            };
        }
    };

    pub fn deinit(self: *ModelSource, io: Io) void {
        switch (self.*) {
            .gguf => |*g| {
                for (g.files, 0..) |*f, i| {
                    f.deinit();
                    g.maps[i].destroy(io);
                }
            },
            .safetensors_dir => |*s| {
                s.store.deinit(io);
            },
        }
    }

    pub fn tensorCount(self: *const ModelSource) usize {
        return switch (self.*) {
            .gguf => |*g| blk: {
                var n: usize = 0;
                for (g.files) |f| n += f.tensors.len;
                break :blk n;
            },
            .safetensors_dir => |*s| s.store.tensors.len,
        };
    }

    /// 全部文件映射（GGUF 各分片 / safetensors 各 shard），用于锁页等按地址归属判断。
    pub fn fileMappings(self: *const ModelSource) []const Io.File.MemoryMap {
        return switch (self.*) {
            .gguf => |*g| g.maps,
            .safetensors_dir => |*s| s.store.maps,
        };
    }

    /// 全部张量字节数之和，可排除名字包含 `exclude` 的张量（例如 PLE 词表）。
    pub fn weightBytes(self: *const ModelSource, exclude: ?[]const u8) usize {
        var total: usize = 0;
        switch (self.*) {
            .gguf => |*g| for (g.files) |f| for (f.tensors) |t| {
                if (exclude) |ex| if (std.mem.indexOf(u8, t.name, ex) != null) continue;
                total += t.nbytes;
            },
            .safetensors_dir => |*s| for (s.store.tensors) |t| {
                if (exclude) |ex| if (std.mem.indexOf(u8, t.name, ex) != null) continue;
                total += @intCast(t.nbytes);
            },
        }
        return total;
    }
    pub fn isGguf(self: *const ModelSource) bool {
        return self.* == .gguf;
    }

    pub fn isSafetensors(self: *const ModelSource) bool {
        return self.* == .safetensors_dir;
    }

    pub fn ggufFile(self: *const ModelSource) ?*const gguf.File {
        return switch (self.*) {
            .gguf => |*g| &g.file,
            .safetensors_dir => null,
        };
    }

    pub fn safetensorsStore(self: *const ModelSource) ?*const safetensors.FileSet {
        return switch (self.*) {
            .safetensors_dir => |*s| &s.store,
            .gguf => null,
        };
    }
};

pub fn configValue(self: *const ModelSource.Loaded) ?std.json.Value {
    return switch (self.source) {
        .safetensors_dir => |*s| s.config,
        .gguf => null,
    };
}

pub fn findSafetensorsTensor(self: *const ModelSource.Loaded, name: []const u8) ?*const safetensors.Tensor {
    return switch (self.source) {
        .safetensors_dir => |*s| s.store.findTensor(name),
        .gguf => null,
    };
}

pub fn tensorData(self: *const ModelSource.Loaded, name: []const u8) ![]const u8 {
    return switch (self.source) {
        .safetensors_dir => |*s| s.store.tensorDataByName(name),
        .gguf => |*g| {
            const t = g.file.findTensor(name) orelse return error.MissingTensor;
            return g.file.tensorData(t) catch return error.UnexpectedEof;
        },
    };
}

fn dequantFnFor(t: gguf.TensorType) ?*const fn ([]const u8, []f32) void {
    const q = @import("quant_dequant.zig");
    return switch (t) {
        .q8_0 => &q.dequantQ8_0,
        .q4_0 => &q.dequantQ4_0,
        .q4_1 => &q.dequantQ4_1,
        .q4_k => &q.dequantQ4K,
        .q5_k => &q.dequantQ5K,
        .q6_k => &q.dequantQ6K,
        .q3_k => &q.dequantQ3K,
        .iq4_xs => &q.dequantIQ4XS,
        .iq4_nl => &q.dequantIQ4NL,
        .iq3_s => &q.dequantIQ3S,
        .iq3_xxs => &q.dequantIQ3XXS,
        .iq2_xxs => &q.dequantIQ2XXS,
        .iq2_xs => &q.dequantIQ2XS,
        .iq2_s => &q.dequantIQ2S,
        .q2_k => &q.dequantQ2K,
        .iq1_s => &q.dequantIQ1S,
        .iq1_m => &q.dequantIQ1M,
        .f16 => &q.dequantF16,
        .bf16 => &q.dequantBF16,
        else => null,
    };
}

fn isDirectory(io: Io, path: []const u8) bool {
    const st = (Io.Dir.cwd().statFile(io, path, .{})) catch return false;
    return st.kind == .directory;
}

fn pathJoin(a: Allocator, dir: []const u8, name: []const u8) ![]u8 {
    if (dir.len == 0) return a.dupe(u8, name);
    if (dir[dir.len - 1] == '/') return std.fmt.allocPrint(a, "{s}{s}", .{ dir, name });
    return std.fmt.allocPrint(a, "{s}/{s}", .{ dir, name });
}

fn readJsonValue(a: Allocator, io: Io, path: []const u8) !std.json.Value {
    const raw = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(raw);
    return std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{ .allocate = .alloc_always }) catch return error.InvalidConfig;
}

fn valueString(v: std.json.Value) ?[]const u8 {
    return if (v == .string) v.string else null;
}

fn valueUint(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => if (v.integer >= 0) @intCast(v.integer) else null,
        else => null,
    };
}

/// JSON 对象中读取整型字段；非对象或字段缺失/类型不符都返回 null。
pub fn jsonUint(obj: std.json.Value, key: []const u8) ?u64 {
    if (obj != .object) return null;
    return valueUint(obj.object.get(key) orelse .null);
}
pub fn jsonInt(obj: std.json.Value, key: []const u8) ?i64 {
    if (obj != .object) return null;
    const v = obj.object.get(key) orelse return null;
    return switch (v) {
        .integer => |x| x,
        else => null,
    };
}
pub fn jsonFloat(obj: std.json.Value, key: []const u8) ?f64 {
    if (obj != .object) return null;
    const v = obj.object.get(key) orelse return null;
    return switch (v) {
        .float => |x| x,
        .integer => |x| @floatFromInt(x),
        else => null,
    };
}
pub fn jsonBool(obj: std.json.Value, key: []const u8) ?bool {
    if (obj != .object) return null;
    const v = obj.object.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}
pub fn jsonString(obj: std.json.Value, key: []const u8) ?[]const u8 {
    if (obj != .object) return null;
    return valueString(obj.object.get(key) orelse .null);
}
pub fn jsonArray(obj: std.json.Value, key: []const u8) ?[]const std.json.Value {
    if (obj != .object) return null;
    const v = obj.object.get(key) orelse return null;
    return if (v == .array) v.array.items else null;
}
pub fn jsonObject(obj: std.json.Value, key: []const u8) ?std.json.Value {
    if (obj != .object) return null;
    const v = obj.object.get(key) orelse return null;
    return if (v == .object) v else null;
}
/// HF `config.json` 的文本配置段：优先返回 `text_config`，没有则返回整个根对象。
pub fn textConfig(root: std.json.Value) std.json.Value {
    if (root == .object) {
        if (root.object.get("text_config")) |tc| if (tc == .object) return tc;
    }
    return root;
}
/// 把 JSON 值数组转成 u64 切片，元素必须是整数或浮点整数值。
pub fn jsonU64List(a: Allocator, v: std.json.Value) ![]u64 {
    if (v != .array) return error.InvalidConfig;
    const items = v.array.items;
    const out = try a.alloc(u64, items.len);
    for (items, 0..) |item, i| out[i] = switch (item) {
        .integer => |x| if (x >= 0) @as(u64, @intCast(x)) else return error.InvalidConfig,
        .float => |x| if (x >= 0 and @floor(x) == x) @as(u64, @intFromFloat(x)) else return error.InvalidConfig,
        else => return error.InvalidConfig,
    };
    return out;
}
pub fn jsonF32List(a: Allocator, v: std.json.Value) ![]f32 {
    if (v != .array) return error.InvalidConfig;
    const items = v.array.items;
    const out = try a.alloc(f32, items.len);
    for (items, 0..) |item, i| out[i] = switch (item) {
        .integer => |x| @floatFromInt(x),
        .float => |x| @floatCast(x),
        else => return error.InvalidConfig,
    };
    return out;
}

fn ggufArchitecture(g: *const gguf.File) ![]const u8 {
    return g.getString("general.architecture") orelse return error.UnsupportedModel;
}

fn ggufShardInfo(g: *const gguf.File) struct { count: u64, no: u64 } {
    const count = g.getUint("split.count") orelse 1;
    const no = g.getUint("split.no") orelse 0;
    return .{ .count = if (count == 0) 1 else count, .no = no };
}

fn ggufTokenizer(g: *const gguf.File) TokenizerInfo {
    if (g.findKey("tokenizer.ggml.tokens") == null) return .{ .format = .none };
    return .{
        .format = .gguf_vocab,
        .pre = g.getString("tokenizer.ggml.pre"),
    };
}

fn detectConfigPath(a: Allocator, io: Io, dir: []const u8) !struct { path: []const u8, name: []const u8, format: ConfigFormat, value: std.json.Value } {
    const config_path = try pathJoin(a, dir, "config.json");
    if (Io.Dir.cwd().access(io, config_path, .{})) |_| {
        return .{ .path = config_path, .name = "config.json", .format = .hf_config_json, .value = try readJsonValue(a, io, config_path) };
    } else |_| {}
    const params_path = try pathJoin(a, dir, "params.json");
    if (Io.Dir.cwd().access(io, params_path, .{})) |_| {
        return .{ .path = params_path, .name = "params.json", .format = .mistral_params_json, .value = try readJsonValue(a, io, params_path) };
    } else |_| {}
    return error.MissingConfig;
}

fn detectHfArchitecture(root: *const std.json.Value) ?[]const u8 {
    if (root.* != .object) return null;
    if (root.object.get("architectures")) |arches| {
        if (arches == .array and arches.array.items.len > 0) {
            if (valueString(arches.array.items[0])) |s| return s;
        }
    }
    if (root.object.get("model_type")) |mt| if (valueString(mt)) |s| return s;
    if (root.object.get("text_config")) |tc| {
        if (tc == .object) {
            if (tc.object.get("model_type")) |mt| if (valueString(mt)) |s| return s;
            if (tc.object.get("architectures")) |arches| {
                if (arches == .array and arches.array.items.len > 0) if (valueString(arches.array.items[0])) |s| return s;
            }
        }
    }
    return null;
}

fn detectMistralArchitecture(root: *const std.json.Value) ?[]const u8 {
    if (root.* != .object) return null;
    if (root.object.get("model_type")) |mt| if (valueString(mt)) |s| return s;
    if (root.object.get("architecture")) |arch| if (valueString(arch)) |s| return s;
    if (root.object.get("hybrid_layer_pattern") != null) return "nemochonk";
    if (root.object.get("n_layers") != null and root.object.get("dim") != null) return "mistral";
    return null;
}

fn findOptionalFile(a: Allocator, io: Io, dir: []const u8, names: []const []const u8) !?[]const u8 {
    for (names) |n| {
        const p = try pathJoin(a, dir, n);
        if (Io.Dir.cwd().access(io, p, .{})) |_| return p else |_| {}
    }
    return null;
}

fn detectTokenizer(a: Allocator, io: Io, dir: []const u8) !TokenizerInfo {
    // Qwen4 的 HF 目录把兼容 tokenizer.json 放在 tokenizer-compat/ 子目录。
    if (try findOptionalFile(a, io, dir, &.{ "tekken.json", "tokenizer.model.v3", "tokenizer.json", "tokenizer-compat/tokenizer.json" })) |p| {
        if (std.mem.indexOf(u8, p, "tokenizer-compat/") != null) return .{ .format = .hf_tokenizer_json, .path = p, .pre = "qwen4" };
        if (std.mem.endsWith(u8, p, "tekken.json")) {
            return .{ .format = .tekken_json, .path = p, .pre = "tekken-num3" };
        }
        if (std.mem.endsWith(u8, p, "tokenizer.model.v3")) {
            return .{ .format = .none, .path = p };
        }
        // HF tokenizer.json：读取 pre_tokenizer / normalizer 的字段只能做粗探测；
        // 具体预处理规则由 tokenizer 层按 JSON 内容选择。
        return .{ .format = .hf_tokenizer_json, .path = p };
    }
    return .{ .format = .none };
}

fn detectChatTemplate(a: Allocator, io: Io, dir: []const u8) !?[]const u8 {
    // Qwen4 的 HF 目录把兼容 tokenizer/模板放在 tokenizer-compat/ 子目录，
    // 先查根目录再查该兼容子目录，与 detectTokenizer 的探测顺序一致。
    if (try findOptionalFile(a, io, dir, &.{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" })) |p| {
        return Io.Dir.cwd().readFileAlloc(io, p, a, .limited(4 << 20)) catch null;
    }
    if (try findOptionalFile(a, io, dir, &.{ "chat_template.json", "tokenizer-compat/chat_template.json" })) |p| {
        if (readJsonValue(a, io, p)) |v| {
            if (v == .object) {
                const ct = v.object.get("chat_template") orelse return null;
                if (valueString(ct)) |s| return try a.dupe(u8, s);
            }
        } else |_| {}
    }
    if (try findOptionalFile(a, io, dir, &.{ "tokenizer_config.json", "tokenizer-compat/tokenizer_config.json" })) |p| {
        if (readJsonValue(a, io, p)) |v| {
            if (v == .object) {
                const ct = v.object.get("chat_template") orelse return null;
                if (valueString(ct)) |s| return try a.dupe(u8, s);
            }
        } else |_| {}
    }
    return null;
}

/// 从 tokenizer_config.json 的 `eos_token` 与 tokenizer.json 的 added_tokens /
/// vocab 解析 tokenizer 自身声明的 eos id（对应 GGUF 的
/// `tokenizer.ggml.eos_token_id`）。解析失败返回 null，不视为配置错误。
fn detectTokenizerEosId(a: Allocator, io: Io, dir: []const u8, tok: TokenizerInfo) !?u32 {
    // 词表 id 查找需要 tokenizer.json；优先用已探测到的那个文件（Qwen4 在
    // tokenizer-compat/ 子目录），根目录 tokenizer_config.json 与它可能不在同一层。
    const tok_path = tok.path orelse
        (try findOptionalFile(a, io, dir, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" })) orelse return null;
    const eos_cfg = (try findOptionalFile(a, io, dir, &.{ "tokenizer_config.json", "tokenizer-compat/tokenizer_config.json" })) orelse return null;
    const cfg_val = readJsonValue(a, io, eos_cfg) catch return null;
    if (cfg_val != .object) return null;
    const eos_v = cfg_val.object.get("eos_token") orelse return null;
    // eos_token 可能是纯字符串，也可能是 {"content": ..., "special": true}。
    const eos = if (valueString(eos_v)) |s| s else if (eos_v == .object) (valueString(eos_v.object.get("content") orelse .null) orelse return null) else return null;
    if (eos.len == 0) return null;
    const tok_val = readJsonValue(a, io, tok_path) catch return null;
    if (tok_val != .object) return null;
    // 1) added_tokens: [{id, content, ...}]
    if (tok_val.object.get("added_tokens")) |at| {
        if (at == .array) for (at.array.items) |item| {
            if (item != .object) continue;
            const content = valueString(item.object.get("content") orelse .null) orelse continue;
            if (std.mem.eql(u8, content, eos)) {
                if (valueUint(item.object.get("id") orelse .null)) |id| return @intCast(id);
            }
        };
    }
    // 2) model.vocab: { token: id }
    if (tok_val.object.get("model")) |model_v| {
        if (model_v == .object) if (model_v.object.get("vocab")) |vocab_v| {
            if (vocab_v == .object) if (valueUint(vocab_v.object.get(eos) orelse .null)) |id| return @intCast(id);
        };
    }
    return null;
}

/// 从 tokenizer_config.json 的 `bos_token` 取 bos 文本（字符串或 `{content}`）。
fn detectTokenizerBos(a: Allocator, io: Io, dir: []const u8) !?[]const u8 {
    const cfg = (try findOptionalFile(a, io, dir, &.{ "tokenizer_config.json", "tokenizer-compat/tokenizer_config.json" })) orelse return null;
    const cfg_val = readJsonValue(a, io, cfg) catch return null;
    if (cfg_val != .object) return null;
    const bv = cfg_val.object.get("bos_token") orelse return null;
    const bs = if (valueString(bv)) |s| s else if (bv == .object) (valueString(bv.object.get("content") orelse .null) orelse return null) else return null;
    if (bs.len == 0) return null;
    return try a.dupe(u8, bs);
}

fn detectModelName(a: Allocator, root: *const std.json.Value) ![]const u8 {
    if (root.* == .object) {
        if (root.object.get("_name_or_path")) |v| if (valueString(v)) |s| return try a.dupe(u8, s);
        if (root.object.get("name")) |v| if (valueString(v)) |s| return try a.dupe(u8, s);
    }
    return "";
}

/// 加载并探测模型源。`path` 可以是 GGUF 文件、safetensors 文件或模型目录。
///
/// 返回的对象借用 `arena` 持有配置/名字字符串，`ModelSource` 本体拥有 mmap；
/// 调用方必须在释放 arena 之前调用 `source.deinit(io)`。
pub fn load(arena: Allocator, io: Io, path: []const u8) !ModelSource.Loaded {
    if (path.len == 0) return error.EmptyPath;
    if (isDirectory(io, path)) {
        return loadDirectory(arena, io, path);
    }
    // 文件：按 magic 区分 GGUF。
    if (std.mem.endsWith(u8, path, ".gguf")) {
        return loadGguf(arena, io, path);
    }
    // 也允许没有 .gguf 后缀的文件：读取前 4 字节判断 magic。
    if (Io.Dir.cwd().openFile(io, path, .{})) |f| {
        defer f.close(io);
        var head: [4]u8 = undefined;
        var r = f.reader(io, &head);
        if (r.interface.take(4)) |bytes| {
            if (bytes.len == 4 and std.mem.eql(u8, bytes, "GGUF")) return loadGguf(arena, io, path);
        } else |_| {}
    } else |_| {}
    return error.UnsupportedModel;
}

fn mapGgufFile(io: Io, path: []const u8) !Io.File.MemoryMap {
    const f = try Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    return f.createMemoryMap(io, .{ .len = @intCast(st.size), .populate = false, .protection = .{ .read = true } });
}

fn loadGguf(arena: Allocator, io: Io, path: []const u8) !ModelSource.Loaded {
    // 先映射并解析第一片，取得分片数与分片文件名模板。
    var mm0 = try mapGgufFile(io, path);
    var first = gguf.parse(arena, mm0.memory) catch |e| {
        mm0.destroy(io);
        return e;
    };
    const info = ggufShardInfo(&first);
    if (info.no != 0) {
        first.deinit();
        mm0.destroy(io);
        return error.UnsupportedModel;
    }
    const count_u64 = info.count;
    if (count_u64 == 0 or count_u64 > 99999) {
        first.deinit();
        mm0.destroy(io);
        return error.UnsupportedModel;
    }
    const count: usize = @intCast(count_u64);
    if (count > 1) {
        const suffix = try std.fmt.allocPrint(arena, "-00001-of-{d:0>5}.gguf", .{count});
        if (!std.mem.endsWith(u8, path, suffix)) {
            first.deinit();
            mm0.destroy(io);
            return error.InvalidShardName;
        }
    }
    const maps = try arena.alloc(Io.File.MemoryMap, count);
    const files = try arena.alloc(gguf.File, count);
    for (files) |*f| f.* = undefined;
    var opened: usize = 0; // 已映射的片数（用于 errdefer 清理）
    var parsed: usize = 0; // 已解析并成功登记进 files 的片数
    errdefer {
        // 释放已解析的片，以及尚未解析的 mapped 片。
        var i: usize = 0;
        while (i < parsed) : (i += 1) files[i].deinit();
        i = 0;
        while (i < opened) : (i += 1) maps[i].destroy(io);
    }
    maps[0] = mm0;
    files[0] = first;
    opened = 1;
    parsed = 1;
    var total_tensors: usize = first.tensors.len;
    const suffix = if (count > 1) try std.fmt.allocPrint(arena, "-00001-of-{d:0>5}.gguf", .{count}) else null;
    for (1..count) |i| {
        const shard_path = try std.fmt.allocPrint(arena, "{s}-{d:0>5}-of-{d:0>5}.gguf", .{ path[0 .. path.len - suffix.?.len], i + 1, count });
        maps[i] = try mapGgufFile(io, shard_path);
        opened += 1;
        files[i] = try gguf.parse(arena, maps[i].memory);
        parsed += 1;
        if (files[i].getUint("split.no") != i or files[i].getUint("split.count") != count) return error.InvalidShard;
        total_tensors += files[i].tensors.len;
    }
    if (first.getUint("split.tensors.count")) |declared| {
        if (declared != total_tensors) return error.InvalidShard;
    }
    const g = &files[0];
    const arch = try ggufArchitecture(g);
    const template = if (g.getString("tokenizer.chat_template")) |t| try arena.dupe(u8, t) else null;
    const name = if (g.getString("general.name")) |n| try arena.dupe(u8, n) else try arena.dupe(u8, path);
    // mmap 由 ModelSource.GGUF 持有，直到 source.deinit 才销毁；files 借用它们的字节。
    return .{
        .source = .{ .gguf = .{
            .file = files[0],
            .map = maps[0],
            .files = files,
            .maps = maps,
            .path = try arena.dupe(u8, path),
            .shard_count = info.count,
            .first_shard = true,
        } },
        .config_format = .gguf_kv,
        .tokenizer = ggufTokenizer(g),
        .architecture = arch,
        .model_type = arch,
        .name = name,
        .path = try arena.dupe(u8, path),
        .chat_template = template,
        .tensor_count = total_tensors,
    };
}

fn loadDirectory(arena: Allocator, io: Io, dir: []const u8) !ModelSource.Loaded {
    const cfg = detectConfigPath(arena, io, dir) catch return error.MissingConfig;
    const arch = if (cfg.format == .mistral_params_json)
        detectMistralArchitecture(&cfg.value)
    else
        detectHfArchitecture(&cfg.value);
    if (arch == null) return error.UnsupportedModel;
    // 模型目录可能是 HF (`config.json`) 或 Mistral (`params.json`)。两者都要求
    // 存在 safetensors 权重；实际文件由 safetensors.loadDir 解析。
    var store = safetensors.loadDir(arena, io, dir) catch return error.UnsupportedModel;
    errdefer store.deinit(io);
    const tok = try detectTokenizer(arena, io, dir);
    const tok_eos = try detectTokenizerEosId(arena, io, dir, tok);
    const tok_bos = try detectTokenizerBos(arena, io, dir);
    const template = try detectChatTemplate(arena, io, dir);
    const name = try detectModelName(arena, &cfg.value);
    const model_type: ?[]const u8 = if (cfg.format == .mistral_params_json and cfg.value == .object)
        (if (cfg.value.object.get("model_type")) |v| valueString(v) else null)
    else if (cfg.format == .hf_config_json and cfg.value == .object) blk: {
        if (cfg.value.object.get("text_config")) |tc| {
            if (tc == .object) if (tc.object.get("model_type")) |v| if (valueString(v)) |s| break :blk s;
        }
        break :blk if (cfg.value.object.get("model_type")) |v| valueString(v) else null;
    } else null;
    return .{
        .source = .{ .safetensors_dir = .{
            .store = store,
            .directory = try arena.dupe(u8, dir),
            .config_name = cfg.name,
            .config_format = cfg.format,
            .config = cfg.value,
        } },
        .config_format = cfg.format,
        .tokenizer = tok,
        .architecture = arch.?,
        .model_type = model_type,
        .name = if (name.len != 0) name else try arena.dupe(u8, dir),
        .path = try arena.dupe(u8, dir),
        .chat_template = template,
        .tokenizer_eos_token_id = tok_eos,
        .tokenizer_bos_token = tok_bos,
        .tensor_count = store.tensors.len,
    };
}

test "model_source: GGUF 与 safetensors 目录探测及配置格式" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // 最小 GGUF 文件：只有 general.architecture 一个 KV。
    var w = std.Io.Writer.Allocating.init(a);
    defer w.deinit();
    try w.writer.writeAll("GGUF");
    try w.writer.writeInt(u32, 3, .little);
    try w.writer.writeInt(u64, 0, .little);
    try w.writer.writeInt(u64, 1, .little);
    const key = "general.architecture";
    try w.writer.writeInt(u64, key.len, .little);
    try w.writer.writeAll(key);
    try w.writer.writeInt(u32, 8, .little);
    const val = "qwen4exp";
    try w.writer.writeInt(u64, val.len, .little);
    try w.writer.writeAll(val);
    try w.writer.splatByteAll(0, std.mem.alignForward(usize, w.written().len, 32) - w.written().len);
    try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = w.written() });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &buf);
    const gguf_path = try std.fmt.allocPrint(a, "{s}/m.gguf", .{buf[0..n]});
    defer a.free(gguf_path);
    {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        var loaded = try load(arena.allocator(), io, gguf_path);
        defer loaded.source.deinit(io);
        try std.testing.expect(loaded.source == .gguf);
        try std.testing.expectEqual(ConfigFormat.gguf_kv, loaded.config_format);
        try std.testing.expectEqualStrings("qwen4exp", loaded.architecture);
        try std.testing.expectEqual(TokenizerFormat.none, loaded.tokenizer.format);
    }

    // safetensors 目录：config.json + model.safetensors + tokenizer.json
    const dir = try std.fmt.allocPrint(a, "{s}/st", .{buf[0..n]});
    defer a.free(dir);
    try tmp.dir.createDirPath(io, "st");
    try tmp.dir.writeFile(io, .{ .sub_path = "st/config.json", .data = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"qwen4_moe\"}}" });
    {
        var header_buf: [128]u8 = undefined;
        const header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        std.mem.writeInt(u64, header_buf[0..8], header.len, .little);
        @memcpy(header_buf[8 .. 8 + header.len], header);
        var st_data: [8 + 128 + 4]u8 = undefined;
        const hlen = 8 + header.len;
        @memcpy(st_data[0..hlen], header_buf[0..hlen]);
        @memcpy(st_data[hlen..][0..4], &[_]u8{ 0x00, 0x00, 0x80, 0x3f });
        try tmp.dir.writeFile(io, .{ .sub_path = "st/model.safetensors", .data = st_data[0 .. hlen + 4] });
        try tmp.dir.writeFile(io, .{ .sub_path = "st/tokenizer.json", .data = "{}" });
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        var l = try load(arena.allocator(), io, dir);
        defer l.source.deinit(io);
        try std.testing.expect(l.source == .safetensors_dir);
        try std.testing.expectEqual(ConfigFormat.hf_config_json, l.config_format);
        try std.testing.expectEqualStrings("Qwen4MoeForConditionalGeneration", l.architecture);
        try std.testing.expectEqual(TokenizerFormat.hf_tokenizer_json, l.tokenizer.format);
        try std.testing.expectEqual(@as(usize, 1), l.tensor_count);
        const t = findSafetensorsTensor(&l, "w") orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(safetensors.DType.f32, t.dtype);
    }

    // Qwen4 风格目录：tokenizer/template 都在 tokenizer-compat/ 子目录。
    try tmp.dir.createDirPath(io, "q4/tokenizer-compat");
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/config.json", .data = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"text_config\":{\"model_type\":\"qwen4_moe_text\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/tokenizer_config.json", .data = "{\"eos_token\":\"<|im_end|>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/tokenizer-compat/tokenizer.json", .data = "{\"added_tokens\":[{\"id\":7,\"content\":\"<|im_end|>\"}],\"model\":{\"vocab\":{\"<|im_end|>\":7}}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "q4/tokenizer-compat/chat_template.jinja", .data = "{{ messages }}" });
    {
        var header_buf: [128]u8 = undefined;
        const header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        std.mem.writeInt(u64, header_buf[0..8], header.len, .little);
        @memcpy(header_buf[8 .. 8 + header.len], header);
        var st_data: [8 + 128 + 4]u8 = undefined;
        const hlen = 8 + header.len;
        @memcpy(st_data[0..hlen], header_buf[0..hlen]);
        @memcpy(st_data[hlen..][0..4], &[_]u8{ 0x00, 0x00, 0x80, 0x3f });
        try tmp.dir.writeFile(io, .{ .sub_path = "q4/model.safetensors", .data = st_data[0 .. hlen + 4] });
        const q4dir = try std.fmt.allocPrint(a, "{s}/q4", .{buf[0..n]});
        defer a.free(q4dir);
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        var l = try load(arena.allocator(), io, q4dir);
        defer l.source.deinit(io);
        try std.testing.expectEqual(TokenizerFormat.hf_tokenizer_json, l.tokenizer.format);
        try std.testing.expectEqualStrings("qwen4", l.tokenizer.pre.?);
        try std.testing.expect(std.mem.endsWith(u8, l.tokenizer.path.?, "tokenizer-compat/tokenizer.json"));
        try std.testing.expectEqual(@as(u32, 7), l.tokenizer_eos_token_id.?);
        try std.testing.expectEqualStrings("{{ messages }}", l.chat_template.?);
    }

    // Mistral 原生目录：params.json + tekken.json + safetensors。
    try tmp.dir.createDirPath(io, "mistral");
    try tmp.dir.writeFile(io, .{ .sub_path = "mistral/params.json", .data = "{\"model_type\":\"mistral_large4\",\"dim\":16,\"n_layers\":2,\"moe\":{}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mistral/tekken.json", .data = "{\"config\":{\"pattern\":\"x\"},\"vocab\":[]}" });
    {
        var header_buf: [128]u8 = undefined;
        const header = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}";
        const hlen = 8 + header.len;
        std.mem.writeInt(u64, header_buf[0..8], header.len, .little);
        @memcpy(header_buf[8 .. 8 + header.len], header);
        var st_data: [8 + 128 + 2]u8 = undefined;
        @memcpy(st_data[0..hlen], header_buf[0..hlen]);
        @memcpy(st_data[hlen..][0..2], &[_]u8{ 0x00, 0x3f });
        try tmp.dir.writeFile(io, .{ .sub_path = "mistral/model.safetensors", .data = st_data[0 .. hlen + 2] });
        const mdir = try std.fmt.allocPrint(a, "{s}/mistral", .{buf[0..n]});
        defer a.free(mdir);
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        var l = try load(arena.allocator(), io, mdir);
        defer l.source.deinit(io);
        try std.testing.expectEqual(ConfigFormat.mistral_params_json, l.config_format);
        try std.testing.expectEqual(TokenizerFormat.tekken_json, l.tokenizer.format);
        try std.testing.expectEqualStrings("mistral_large4", l.architecture);
    }
}
