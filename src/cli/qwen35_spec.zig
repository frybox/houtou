const std = @import("std");
const Io = std.Io;
const houtou = @import("houtou");
const Engine = houtou.engines.qwen35.Engine;
const env = houtou.process_env;

pub fn check(e: *Engine, arena: std.mem.Allocator, prompt: []const u32, out: *Io.Writer, err_out: *Io.Writer) !void {
    if (env.get("WUKONG_SPEC_TAPS") != null) {
        const cfg = &e.cfg;
        // 自检在宿主读取隐藏行和 logits，只在 CPU 上运行。
        if (e.backendKind() != .cpu) {
            try err_out.print("SPEC-TAPS: host-readback check is CPU-only; skipping (backend != cpu)\n", .{});
        } else {
            const last: u32 = @intCast(cfg.n_layers - 1);
            // 用四个词元触发批量前向，并与相同前缀的逐步结果对拍。
            const toks = [_]u32{ 9707, 11, 220, 16 };

            // 逐步执行得到末行 logits 参照。
            e.reset();
            var ref_logits: []f32 = &.{};
            for (toks, 0..) |tk, ti| {
                _ = e.forwardTokenEmbedded(tk, @intCast(ti));
            }
            ref_logits = try arena.dupe(f32, e.logits.slice());

            // 先单独检查批量前向，以区分前向误差和隐藏行取址错误。
            e.reset();
            _ = e.forwardChunk(&toks, 0);
            const chunk_logits = try arena.dupe(f32, e.logits.slice());
            var csame: usize = 0;
            var cmax: f32 = 0;
            for (ref_logits, chunk_logits) |x, y| {
                if (x == y) csame += 1;
                const d = @abs(x - y);
                if (d > cmax) cmax = d;
            }

            // 用同一套输出归一化和词表投影处理最后一层的隐藏行。
            e.reset();
            try e.specTapEnable(&[_]u32{last});
            _ = e.forwardChunk(&toks, 0);
            const plane = try arena.dupe(f32, e.specTapPlane(0, toks.len).slice());
            const hrow = plane[(toks.len - 1) * cfg.hidden ..][0..cfg.hidden];
            const hbuf = try e.allocHiddenRow();
            e.copyHiddenRowIn(hbuf, hrow);
            e.logitsFromHidden(hbuf);
            const got_logits = try arena.dupe(f32, e.logits.slice());

            var same: usize = 0;
            var maxdiff: f32 = 0;
            for (ref_logits, got_logits) |x, y| {
                if (x == y) same += 1;
                const d = @abs(x - y);
                if (d > maxdiff) maxdiff = d;
            }
            var finite: usize = 0;
            var nonzero: usize = 0;
            for (hrow) |v| {
                if (std.math.isFinite(v)) finite += 1;
                if (v != 0) nonzero += 1;
            }

            try out.print("SPEC-TAPS last_layer={d} chunk={d}\n", .{ last, toks.len });
            // 此处比较的是相同算子顺序，逐位差异曾暴露 GDN 前处理错误。
            try out.print("SPEC-TAPS batched forwardChunk vs serial forwardLogits: {d}/{d} equal (maxdiff {e:.3})\n", .{
                csame, ref_logits.len, cmax,
            });
            try out.print("SPEC-TAPS tapped-row -> logits equal to SERIAL path: {d}/{d} (maxdiff {e:.3})\n", .{
                same, ref_logits.len, maxdiff,
            });
            // 相同批次中读出的末层残差应逐位相同，选错层或偏移会在此处暴露。
            var vsame: usize = 0;
            var vmax: f32 = 0;
            for (chunk_logits, got_logits) |x, y| {
                if (x == y) vsame += 1;
                const d = @abs(x - y);
                if (d > vmax) vmax = d;
            }
            try out.print("SPEC-TAPS tapped-row -> logits equal to BATCHED chunk logits: {d}/{d} (maxdiff {e:.3}) -> {s}\n", .{
                vsame, chunk_logits.len, vmax, if (vsame == chunk_logits.len) "PASS" else "FAIL",
            });
            try out.print("SPEC-TAPS last row finite {d} nonzero {d} of {d} -> {s}\n", .{
                finite,                                                                nonzero, hrow.len,
                if (finite == hrow.len and nonzero > hrow.len / 2) "PASS" else "FAIL",
            });
            e.reset();
            try out.flush();
        }
    }

    // 用目标的贪心序列校验 MTP 命中率。投影拼接或 KV 布局错误也可能产生有限 logits，故需核对预测。
    if (env.get("WUKONG_SPEC_NEXTN") != null) {
        if (e.nextn == null) {
            try out.print("SPEC-NEXTN: model has no nextn/MTP block -> SKIP\n", .{});
        } else if (e.backendKind() != .cpu) {
            try out.print("SPEC-NEXTN: host-readback check is CPU-only; skipping (backend != cpu)\n", .{});
        } else {
            const cfg = &e.cfg;
            const hidden: usize = cfg.hidden;
            const last: u32 = @intCast(cfg.n_layers - 1);
            // 保留 48 步样本以降低短提示命中率的波动。
            const nsteps: usize = 48;

            // 保存目标的逐步预测和对应隐藏行，作为草稿头的参照。
            e.reset();
            try e.specTapEnable(&[_]u32{last});
            const plen: usize = @min(prompt.len, 4);
            var seq: [4 + 48]u32 = undefined;
            @memcpy(seq[0..plen], prompt[0..plen]);
            var hiddens = try arena.alloc([]f32, 4 + 48);
            // 先填充提示的 KV 缓存，随后在真实前缀上生成参照序列。
            _ = if (plen == 1)
                e.forwardTokenEmbedded(seq[0], 0)
            else
                e.forwardChunk(seq[0..plen], 0);
            const pre_plane = try e.specTapNormedPlane(0, plen);
            for (0..plen) |hi| {
                hiddens[hi] = pre_plane[hi * hidden ..][0..hidden];
            }
            // hiddens[i] 对应目标读入 seq[i] 后的末层状态。
            var n: usize = plen;
            for (0..nsteps) |_| {
                const tk = seq[n - 1];
                // 单 token 不是块：`forwardChunk` 只处理 k > 1（它不预留单行
                // 路径，单行要走 `forwardLogits` 的逐 token 前向）。
                _ = e.forwardTokenEmbedded(tk, @intCast(n - 1));
                hiddens[n - 1] = try e.specTapNormedPlane(0, 1);
                var best: u32 = 0;
                var bestv: f32 = -std.math.inf(f32);
                for (e.logits.slice(), 0..) |v, vi| {
                    if (v > bestv) {
                        bestv = v;
                        best = @intCast(vi);
                    }
                }
                seq[n] = best;
                n += 1;
            }

            // 按真实提议顺序填充草稿头独立的 KV 缓存。
            e.reset();
            var hits: usize = 0;
            var tries: usize = 0;
            var chain_hits: [16]usize = @splat(0);
            var chain_tries: [16]usize = @splat(0);
            var accept_sum: usize = 0;
            var rounds: usize = 0;
            const hbuf = try e.allocHiddenRow();
            // 与 llama.cpp 的 MTP 输入对齐：位置 p 的隐藏行和 p+1 的嵌入共同预测 p+2。
            for (1..n - 2) |si| {
                // 单步草稿：`out` 只有一个槽位，`p_min` 0 关掉早停。
                // `Engine.draft` 要的是 `output_norm` 之后的锚点行，而
                // `hiddens[si]` 来自 `specTapNormedPlane` —— 已经是了。
                var one: [1]u32 = undefined;
                e.copyHiddenRowIn(hbuf, hiddens[si]);
                _ = e.draft(hbuf, seq[si + 1], @intCast(si), &one, 1, 0.0) catch continue;
                tries += 1;
                if (one[0] == seq[si + 2]) hits += 1;
            }

            // 对照 common/speculative.cpp 的非 chain_heads 路径，逐步反馈隐藏行，只累计连续命中的前缀。每轮重新填充草稿缓存。
            const n_draft: usize = 8;
            var rd: usize = 1;
            while (rd + n_draft + 2 < n) : (rd += 1) {
                e.reset();
                var chained: usize = 0;
                const carried = try arena.dupe(f32, hiddens[rd]);
                e.copyHiddenRowIn(hbuf, carried);
                var step: usize = 0;
                while (step < n_draft) : (step += 1) {
                    // RoPE 使用目标的绝对位置，对应 common/speculative.cpp:1830。
                    // 一步一个 `draft`（`max_draft` 1、`p_min` 0），带的是本步
                    // 的绝对位置；链的 ping-pong 在 `hbuf` 里完成。
                    var one: [1]u32 = undefined;
                    _ = e.draft(hbuf, seq[rd + 1 + step], @intCast(rd + 1 + step), &one, 1, 0.0) catch break;
                    const dbest = one[0];
                    chain_tries[step] += 1;
                    const want = seq[rd + 2 + step];
                    if (dbest == want) {
                        chain_hits[step] += 1;
                        chained += 1;
                        // 首次猜错后，后续草稿已失去正确的前缀。
                    } else break;
                }
                accept_sum += chained;
                rounds += 1;
            }
            try out.print("SPEC-NEXTN chain rounds={d} n_draft={d} mean_accepted={d:.2}\n", .{
                rounds,                                                                                       n_draft,
                if (rounds > 0) @as(f64, @floatFromInt(accept_sum)) / @as(f64, @floatFromInt(rounds)) else 0,
            });
            try out.print("SPEC-NEXTN chain per-step hit rate:", .{});
            for (0..n_draft) |st| {
                try out.print(" {d:.0}%", .{
                    if (chain_tries[st] > 0)
                        100.0 * @as(f64, @floatFromInt(chain_hits[st])) / @as(f64, @floatFromInt(chain_tries[st]))
                    else
                        0.0,
                });
            }
            try out.print("\n", .{});

            if (env.get("WUKONG_SPEC_NEXTN_SEQ") != null) {
                try out.print("SPEC-NEXTN seq:", .{});
                for (seq[0..n]) |t| try out.print(" {d}", .{t});
                try out.print("\n", .{});
            }
            try out.print("SPEC-NEXTN steps={d} attempts={d} hits={d} ({d:.1}%) top1_vocab={d}\n", .{
                nsteps,                                                                                       tries,     hits,
                if (tries > 0) 100.0 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(tries)) else 0, cfg.vocab,
            });
            // 27B IQ3_XXS 的短样本曾测得 7.7% 至 30.8% 的命中率。额外报告序列的不同词元数，以识别重复输出造成的低命中率。
            var distinct: usize = 0;
            for (seq[0..n], 0..) |t, qi| {
                var seen = false;
                for (seq[0..qi]) |prev| {
                    if (prev == t) seen = true;
                }
                if (!seen) distinct += 1;
            }
            try out.print("SPEC-NEXTN distinct={d}/{d} hit rate -> {s}\n", .{
                distinct,                                                                      n,
                if (tries > 0 and hits * 100 >= tries * 10) "PASS" else "CHECK (degenerate?)",
            });
            e.reset();
            try out.flush();
        }
    }
}
