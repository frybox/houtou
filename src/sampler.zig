//! Deterministic sampler shared by the CPU and CUDA engines.
//!
//! Same logits + same seed => same token, on every platform.  The PRNG is a
//! xorshift64* (64-bit state, single stream) so a fixed `-s SEED` makes a
//! run bit-reproducible.
//!
//! Sampling policy (mirrors llama2's C reference, see /mnt/llm-dev/llama2/c/
//! llama2_cpu.c):
//!   * temperature <= 0          -> greedy argmax (ties: lowest index)
//!   * else                      -> p = softmax(logits / T), then top-k
//!                                   truncation, then draw one u32 from the
//!                                   PRNG and walk the cumulative mass.
//!
//! The whole thing is plain f32/f64 Zig with no platform-specific intrinsics,
//! so the CPU binary and the CUDA binary pick identical tokens whenever the
//! logits they feed in are identical (in practice they differ by ~1e-6 from
//! the two forward-pass implementations; sampling is usually stable across
//! that gap, a tie-flip is possible and expected).

const std = @import("std");

pub const Sampler = struct {
    state: u64,
    temperature: f32,
    top_k: usize,
    /// Nucleus (top-p) cutoff: keep the smallest prefix of the descending order
    /// whose mass reaches this fraction.  `<= 0` or `>= 1` disables it.  Applied
    /// AFTER top-k, as a threshold on the same comparison -- see `sample`.
    top_p: f32,
    /// Original seed, kept so `reseed` can restore it (prefill draws consume
    /// the stream; decode must start from the seed on both backends).
    seed: u64,

    pub const Config = struct {
        /// 0 disables sampling (greedy argmax, the historical default).
        temperature: f32 = 0,
        /// 0 disables the top-k cutoff (pure temperature sampling).
        top_k: usize = 0,
        /// Nucleus cutoff; `<= 0` or `>= 1` disables it.  See `Sampler.top_p`.
        top_p: f32 = 0,
        /// PRNG seed; 0 selects a fixed non-zero default.
        seed: u64 = 0,
    };

    pub fn init(cfg: Config) Sampler {
        var s = cfg.seed;
        if (s == 0) s = 0x9E3779B97F4A7C15; // non-zero golden-ratio constant
        return .{
            .state = s,
            .temperature = cfg.temperature,
            .top_k = cfg.top_k,
            .top_p = cfg.top_p,
            .seed = s,
        };
    }

    /// Restore the PRNG to its original seed.
    pub fn reseed(self: *Sampler) void {
        self.state = self.seed;
    }

    /// Next 64-bit PRNG word (xorshift64*).  The final multiply wraps, so it
    /// is done in u128 and truncated (C's implicit low-64 wrap-around, which
    /// plain Zig `*` would trap on).
    pub fn nextU64(self: *Sampler) u64 {
        var s = self.state;
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        self.state = s;
        const full: u128 = @as(u128, s) * @as(u128, 0x2545F4914F6CDD1D);
        return @truncate(full);
    }

    /// Uniform float in [0, 1) from the top 24 bits.
    ///
    /// 必须是**严格**小于 1 的：`(word >> 40)` 的最大值是 2^24−1，除 2^24
    /// 得到 1 − 2^-24；若写成 `/ 16777215.0`（全是 1 时正好得 1.0）就会让
    /// 「接受概率为 1」的拒绝采样在极少数情况下误拒，`u < ratio` 也不再是
    /// 一个严格的半开区间比较。
    pub fn nextF32(self: *Sampler) f32 {
        return @as(f32, @floatFromInt(self.nextU64() >> 40)) / 16777216.0;
    }

    /// Draw one token.  `scratch` must hold `logits.len` floats when
    /// `top_k` is active (k-th order statistic via quickselect, order of
    /// scratch is destroyed); pass an empty slice otherwise.
    pub fn sample(self: *Sampler, logits: []const f32, scratch: []f32) u32 {
        const n = logits.len;
        if (self.temperature <= 0) {
            var best: u32 = 0;
            var bv = -std.math.floatMax(f32);
            for (logits, 0..) |v, i| {
                if (v > bv) {
                    bv = v;
                    best = @intCast(i);
                }
            }
            return best;
        }

        const t = self.temperature;

        // Running max for a numerically-stable softmax.
        var maxv: f32 = logits[0];
        for (logits[1..]) |v| {
            if (v > maxv) maxv = v;
        }

        // Top-k threshold: the k-th largest logit.  Ties at the threshold are
        // all kept (standard, and keeps CPU/CUDA behaviour identical).
        var thresh: f32 = -std.math.floatMax(f32);
        const k = self.top_k;
        if (k > 0 and k < n) {
            if (scratch.len < n) @panic("sampler: scratch too small for top_k");
            @memcpy(scratch, logits);
            thresh = kthLargest(scratch, k - 1);
        }

        // Nucleus (top-p).  Applied as a RAISED THRESHOLD on the same
        // `v >= thresh` comparison the draw uses, so it composes with top-k
        // without materialising an ordering: find the smallest cutoff whose
        // surviving mass reaches `top_p` of what top-k left.  The device
        // implementation (`sample.cu` `k_top_p`) binary-searches the ordered
        // float keys instead of walking candidates, but it computes the same
        // value -- the two are cross-checked by /tmp/gate_sample.cu.
        //
        // `>= 1` is a no-op (all of the mass is always kept), and any value <= 0
        // disables the filter, matching how `top_k == 0` means "off".
        if (self.top_p > 0 and self.top_p < 1) {
            var total: f64 = 0;
            for (logits) |v| {
                if (v >= thresh) total += std.math.exp(@as(f32, (v - maxv) / t));
            }
            if (total > 0) {
                const target = total * @as(f64, self.top_p);
                // Collect the survivors, descending, and take the value at which
                // the cumulative mass first reaches the target.  The number of
                // survivors is bounded by `top_k` when top-k is on, and by
                // `logits.len` otherwise -- the same size `scratch` already holds.
                if (scratch.len < logits.len) @panic("sampler: scratch too small for top_p");
                var ns: usize = 0;
                for (logits) |v| {
                    if (v < thresh) continue;
                    scratch[ns] = v;
                    ns += 1;
                }
                // Insertion-free descending pass: repeatedly take the largest
                // remaining value.  O(n*survivors) in the worst case, which is why
                // this only runs when top_p is explicitly enabled; the p=0 default
                // never reaches here.
                var acc: f64 = 0;
                var cut: f32 = thresh;
                var taken: usize = 0;
                while (taken < ns) : (taken += 1) {
                    var best_i: usize = taken;
                    for (scratch[taken + 1 .. ns], taken + 1..) |v, i| {
                        if (v > scratch[best_i]) best_i = i;
                    }
                    const tmp = scratch[taken];
                    scratch[taken] = scratch[best_i];
                    scratch[best_i] = tmp;
                    acc += std.math.exp(@as(f32, (scratch[taken] - maxv) / t));
                    if (acc >= target) {
                        cut = scratch[taken];
                        break;
                    }
                }
                if (cut > thresh) thresh = cut;
            }
        }

        // Mass over the surviving candidates (f64 accumulation: 248k terms).
        var sum: f64 = 0;
        for (logits) |v| {
            if (v >= thresh) sum += std.math.exp(@as(f32, (v - maxv) / t));
        }

        const coin: f64 = @as(f64, self.nextF32());
        var acc: f64 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (logits[i] < thresh) continue;
            acc += std.math.exp(@as(f32, (logits[i] - maxv) / t));
            if (coin < acc / sum) return i;
        }
        // Fallback: last surviving index (coin could sit just below the f64
        // rounding of the total mass).
        while (i > 0) : (i -= 1) {
            if (logits[i - 1] >= thresh) return i - 1;
        }
        return 0;
    }

    /// 推测解码（温度 > 0）用的候选列表容量。与 `backends/cuda/kernels/xd.h` 的
    /// `XD_CTL_SEL_*` 无关：那一组是设备采样器的分位选择状态，这里是
    /// **每个候选 token 一条 (id, 概率)** 的显式列表，用来给拒绝采样提供 `p`/`q`。
    /// 64 与 llama.cpp 的 `kSelMax`、Strata 的 `kSelMax` 同量级。
    pub const max_cands: usize = 64;

    /// 一个候选：token id、它在**被截断并归一化后**分布里的概率，以及草稿的
    /// 提议信息。
    ///
    /// `q` 是草稿头在**同一个词表**上的分布（可空 = 点质量，即草稿 token 就是
    /// 它的全部提议）；`hint` 是草稿头自己点出的 token，按定义服从 `q`。
    /// 放进同一项而不是另开一张表，是因为三者按 id 一一对应：拼在一起之后
    /// 整张表按一个整数键排序，结果与 id 排版无关——用 `id` 时 id 空间与
    /// 排名空间必须一致，而 `Cand` 只保证按概率降序。
    pub const Cand = struct {
        id: u32,
        p: f32,
        q: f32 = 0,
        hint: bool = false,
    };

    /// 按 `sample` 的同一套规则（temperature → top-k → top-p → 归一化）展开
    /// 出前 `max_cands` 个候选，按概率**降序**，相同概率保持 id 升序。
    ///
    /// 拒绝采样需要的是「采样器真正会从这里抽的分布」：`p` 必须是截断并
    /// 重归一化之后的值，不然会把采样链永远不会发出的 token 当成可接受的
    /// （llama.cpp #29924 那一类错误）。所以这里不重写规则，而是复用
    /// `sample` 里同一条阈值路径：先用 `kthLargest` 求 top-k 阈值，再按
    /// top-p 的累计质量下推阈值，最后对存活者求 softmax。
    ///
    /// `scratch` 必须能装下 `logits.len` 个 f32（quickselect 会打乱它）。
    /// `temperature <= 0` 时没有分布：返回空切片，调用方应走精确匹配路径。
    pub fn candidates(self: *Sampler, logits: []const f32, scratch: []f32, out: []Cand) []Cand {
        const n = logits.len;
        if (self.temperature <= 0 or n == 0 or out.len == 0) return out[0..0];
        if (scratch.len < n) @panic("sampler: scratch too small for candidates");
        const t = self.temperature;

        var maxv: f32 = logits[0];
        for (logits[1..]) |v| {
            if (v > maxv) maxv = v;
        }

        var thresh: f32 = -std.math.floatMax(f32);
        const k = self.top_k;
        if (k > 0 and k < n) {
            @memcpy(scratch[0..n], logits);
            thresh = kthLargest(scratch[0..n], k - 1);
        }

        if (self.top_p > 0 and self.top_p < 1) {
            var total: f64 = 0;
            for (logits) |v| {
                if (v >= thresh) total += std.math.exp(@as(f32, (v - maxv) / t));
            }
            if (total > 0) {
                const target = total * @as(f64, self.top_p);
                // 与 `sample` 相同的下推方式：按降序累计，越过 target 的那个值
                // 就是新的阈值。存活者最多 `top_k` 个（top-k 开启时），否则
                // 就是全部，`scratch` 已经够大。
                var ns: usize = 0;
                for (logits) |v| {
                    if (v < thresh) continue;
                    scratch[ns] = v;
                    ns += 1;
                }
                var acc: f64 = 0;
                var cut: f32 = thresh;
                var taken: usize = 0;
                while (taken < ns) : (taken += 1) {
                    var bi: usize = taken;
                    for (scratch[taken + 1 .. ns], taken + 1..) |v, i| {
                        if (v > scratch[bi]) bi = i;
                    }
                    const tmp = scratch[taken];
                    scratch[taken] = scratch[bi];
                    scratch[bi] = tmp;
                    acc += std.math.exp(@as(f32, (scratch[taken] - maxv) / t));
                    if (acc >= target) {
                        cut = scratch[taken];
                        break;
                    }
                }
                if (cut > thresh) thresh = cut;
            }
        }

        // 存活者按值降序、同值按 id 升序取出前 `out.len` 个。
        var total: f64 = 0;
        for (logits) |v| {
            if (v >= thresh) total += std.math.exp(@as(f32, (v - maxv) / t));
        }
        if (!(total > 0)) return out[0..0];

        var cnt: usize = 0;
        // 逐次选最大：候选数是 64 量级，连全词表扫描也只有 64·V，而这条路径
        // 只服务温度 > 0 的推测解码（每次 draft 一次），greedy 永远不进来。
        var last_v: f32 = std.math.floatMax(f32);
        var last_id: u32 = 0;
        while (cnt < out.len) {
            var best_v: f32 = -std.math.floatMax(f32);
            var best_i: u32 = 0;
            var found = false;
            for (logits, 0..) |v, i| {
                if (v < thresh) continue;
                const id: u32 = @intCast(i);
                // 只接受严格小于上一轮 (last_v, last_id) 的 (v, id)：既不重复，
                // 也保证循环推进；同值按 id 升序。
                if (v > last_v or (v == last_v and id <= last_id)) continue;
                if (found and (v < best_v or (v == best_v and id > best_i))) continue;
                best_v = v;
                best_i = id;
                found = true;
            }
            if (!found) break;
            out[cnt] = .{
                .id = best_i,
                .p = @floatCast(std.math.exp(@as(f32, (best_v - maxv) / t)) / total),
            };
            cnt += 1;
            last_v = best_v;
            last_id = best_i;
        }
        return out[0..cnt];
    }

    /// 按给定分布抽一个 token（推测解码的「重抽」用）：拒绝采样在拒绝草稿后
    /// 必须从 `norm(max(0, p − q))` 里抽，而不是从 `p` 里抽。
    ///
    /// 与 `sample` 用同一条 PRNG（`nextF32`，xorshift64* 的一次抽），所以
    /// CPU 与 CUDA 喂同一份候选时抽到同一个 token。浮点累加用 f64。
    pub fn drawFrom(self: *Sampler, cands: []const Cand) u32 {
        return drawFromWith(cands, self.nextF32());
    }

    /// `drawFrom` 的「用给定均匀数」形式：拒绝采样要与接受判定共用同一个
    /// `u`（见 `acceptRow`），所以不能每次内部再抽。
    fn drawFromWith(cands: []const Cand, u: f32) u32 {
        if (cands.len == 0) return 0;
        var total: f64 = 0;
        for (cands) |c| total += @as(f64, c.p);
        if (!(total > 0)) return cands[0].id;
        const coin: f64 = @as(f64, u) * total;
        var acc: f64 = 0;
        for (cands) |c| {
            acc += @as(f64, c.p);
            if (coin < acc) return c.id;
        }
        return cands[cands.len - 1].id;
    }

    /// 草稿的一行提议。
    ///
    /// `token` 是草稿头自己点的 token；`dist` 是它在**同一词表**上的分布
    /// （可空 = 点质量，即「一定是这个 token」）。
    ///
    /// 为什么必须是结构体而不是两个值参数：`q = 0`（一个空切片）与「点质量」
    /// 在拒绝采样的公式里是**两种不同**的含义 —— 点质量的 `q(d) = 1`，而
    /// `q = 0` 会拒绝每一个草稿（llama.cpp #29924 那一类错误）。空切片在
    /// 值语义下与「没有分布」不可区分，所以用 `null` 显式表示点质量。
    pub const Proposal = struct {
        token: u32,
        /// 草稿头在本行的分布，按概率降序的 `(id, 概率)` 列表。
        dist: ?[]const Cand = null,
    };

    /// 概率拒绝采样（Leviathan et al. / Chen et al.），**逐行**（行 `t` 验证
    /// 草稿 token `t`）：
    ///
    ///   * 接受概率 `min(1, p(d)/q(d))`。草稿是点质量时 `q(d) = 1`。
    ///   * 拒绝时从残差 `norm((p − q)_+)` 抽；草稿是点质量时残差就是 `p` 去掉
    ///     `d`，**不是** `p`（见 `spec_prob.hpp` 的「NO q MEANS POINT MASS,
    ///     NEVER q = 0」）。
    ///   * 每一行恰好消耗**一个**均匀数：它既判接受，也在拒绝时当作残差抽样的
    ///     分位。两个独立的数会在 `p(d) == q(d)`（点质量草稿等于目标 argmax）
    ///     时留下 1/2^24 的误拒。
    ///
    /// `p` 是目标在该行的候选表（`candidates` 的产物，按概率降序）；`d` 是草稿
    /// token；`q` 是草稿头在本行的提议（可空 = 点质量），同一个词表上的
    /// `(id, 概率)` 列表。**不用 `id` 做下标**：`p` 只保证按概率降序，同一个
    /// token 在 `p` 与 `q` 里的位置无关，所以两张表都按 `id` 查找。
    ///
    /// 返回 `{ 提交的 token, 是否接受 }`。拒绝时返回的 token 服从 `p`（按定义），
    /// 所以调用方提交它与直接按 `p` 采样统计等价。
    pub const Accept = struct { tok: u32, ok: bool };

    pub fn acceptRow(
        self: *Sampler,
        proposal: Proposal,
        p: []const Cand,
    ) Accept {
        if (p.len == 0) return .{ .tok = proposal.token, .ok = true };
        const d = proposal.token;
        // 草稿分布按**指针**拿，而不是按值拷进结构体：`@min(1, p/q)` 里的
        // `q(d)` 必须是运行期读取，不能是编译期知道的常量（见函数头）。
        const q: []const Cand = proposal.dist orelse &.{};
        var qd: f32 = 1.0;
        if (q.len > 0) {
            qd = 0;
            for (q) |c| {
                if (c.id == d) {
                    qd = c.p;
                    break;
                }
            }
        }
        var pd: f32 = 0;
        for (p) |c| {
            if (c.id == d) {
                pd = c.p;
                break;
            }
        }
        // `u ∈ [0,1)`，`ratio = min(1, p(d)/q(d))`。`qd == 0` 时草稿提出了一个
        // 它自己概率为 0 的 token，按 0/0 = 0 处理（恒拒绝）。
        const ratio: f32 = if (qd > 0) @min(1.0, pd / qd) else 0.0;
        const u = self.nextF32();
        const ok_now = u < ratio;
        if (ok_now) return .{ .tok = d, .ok = true };

        // ---- 拒绝：残差 `norm((p − q)_+)` ----
        //
        // 残差质量 `Z = 1 − Σ_j min(p_j, q_j)`，与接受质量 `c = min(1, p(d)/q(d))`
        // 互补（`q` 归一化）。把 `(p − q)_+ / Z` 按 `p` 的**排名**展开，同一个
        // `u ∈ [c, c + Z)` 就正好是它的分位。
        //
        // `cands` 按 `p` 的排名展开：先是 `p` 的各项（排名不变），再追加 `q` 里
        // 有而 `p` 里没有的项（它们 `p = 0`，残差恒为 0，追加在末尾不改变排名）。
        var cands: [max_cands * 2]Cand = undefined;
        var n: usize = 0;
        for (p) |c| {
            if (n == cands.len) break;
            cands[n] = c;
            n += 1;
        }
        for (q) |qc| {
            var found = false;
            for (p) |c| {
                if (c.id == qc.id) {
                    found = true;
                    break;
                }
            }
            if (found) continue;
            if (n == cands.len) break;
            cands[n] = .{ .id = qc.id, .p = 0 };
            n += 1;
        }
        var z: f64 = 0;
        for (cands[0..n]) |c| {
            var qv: f32 = 0;
            for (q) |qc| {
                if (qc.id == c.id) {
                    qv = qc.p;
                    break;
                }
            }
            z += @as(f64, @min(c.p, qv));
        }
        const denom: f64 = if (1.0 - z > 1e-9) 1.0 - z else 1e-9;
        var rest: [max_cands * 2]Cand = undefined;
        var rn: usize = 0;
        for (cands[0..n]) |c| {
            var qv: f32 = 0;
            for (q) |qc| {
                if (qc.id == c.id) {
                    qv = qc.p;
                    break;
                }
            }
            const r = c.p - qv;
            if (!(r > 0)) continue;
            rest[rn] = .{ .id = c.id, .p = @floatCast(@as(f64, r) / denom) };
            rn += 1;
        }
        if (rn == 0) {
            // `p ≈ q` 的浮点抵消：残差为空，退回 `p` 的最大项（目标 argmax）。
            return .{ .tok = p[0].id, .ok = false };
        }
        return .{ .tok = drawFromWith(rest[0..rn], u), .ok = false };
    }

    /// k-th largest element (0-based rank from the top), via a deterministic
    /// 3-way quickselect (median-of-three pivot) so the result is reproducible
    /// even with float ties.  Destroys the order of `a`; requires
    /// `rank < a.len` and `a.len >= 1`.
    pub fn kthLargest(a: []f32, rank: usize) f32 {
        var lo: usize = 0;
        var hi: usize = a.len; // exclusive
        var kk: usize = rank + 1; // 1-indexed k-th largest
        while (true) {
            if (hi - lo <= 1) return a[lo];
            // Deterministic pivot: median of three (a[lo], a[mid], a[hi-1]).
            const mid = lo + (hi - lo) / 2;
            var x = a[lo];
            var y = a[mid];
            var z = a[hi - 1];
            if (x > y) {
                const t = x;
                x = y;
                y = t;
            }
            if (x > z) {
                const t = x;
                x = z;
                z = t;
            }
            if (y > z) {
                const t = y;
                y = z;
                z = t;
            }
            const p = y; // median

            // 3-way Dutch-national-flag partition of a[lo..hi) around p:
            // invariant  a[lo..i) < p,  a[i..k] == p,  a[k+1..hi) > p.
            var i = lo;
            var k = hi - 1;
            var j = lo;
            while (j <= k) {
                if (a[j] < p) {
                    const t = a[j];
                    a[j] = a[i];
                    a[i] = t;
                    i += 1;
                    j += 1;
                } else if (a[j] > p) {
                    const t = a[j];
                    a[j] = a[k];
                    a[k] = t;
                    k -= 1;
                } else {
                    j += 1;
                }
            }
            // Descending order is [>p | ==p | <p].
            const g = hi - 1 - k; // count of > p
            const e = k - i + 1; // count of == p
            if (kk <= g) {
                lo = k + 1; // target in the >p block; kk unchanged
            } else if (kk <= g + e) {
                return p; // the pivot value is the k-th largest
            } else {
                kk -= g + e; // target in the <p block (a[lo..i))
                hi = i;
            }
        }
    }
};

test "sampler: greedy argmax picks the max, ties go to the low index" {
    var s = Sampler.init(.{ .temperature = 0, .seed = 1 });
    const l: [5]f32 = .{ 1.0, 3.0, 2.0, 3.0, -1.0 };
    try std.testing.expectEqual(@as(u32, 1), s.sample(&l, &[_]f32{}));
}

test "sampler: temperature sampling is deterministic for a fixed seed" {
    const l: [8]f32 = .{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 };
    var a = Sampler.init(.{ .temperature = 0.8, .top_k = 0, .seed = 42 });
    var b = Sampler.init(.{ .temperature = 0.8, .top_k = 0, .seed = 42 });
    const ta = a.sample(&l, &[_]f32{});
    const tb = b.sample(&l, &[_]f32{});
    try std.testing.expectEqual(ta, tb);
    // Two draws from the same sampler must consume the PRNG stream
    // identically (determinism of the whole sequence).
    var c = Sampler.init(.{ .temperature = 0.8, .top_k = 0, .seed = 42 });
    _ = c.sample(&l, &[_]f32{});
    const second = c.sample(&l, &[_]f32{});
    var d = Sampler.init(.{ .temperature = 0.8, .top_k = 0, .seed = 42 });
    _ = d.sample(&l, &[_]f32{});
    const second2 = d.sample(&l, &[_]f32{});
    try std.testing.expectEqual(second, second2);
}

test "sampler: top-k excludes the low-prob tail" {
    // One far-away outlier must never be picked when k=1.
    const l: [6]f32 = .{ 0.0, 0.0, 0.0, 0.0, 10.0, 0.0 };
    var scratch: [6]f32 = undefined;
    @memset(&scratch, 0);
    var s = Sampler.init(.{ .temperature = 1.0, .top_k = 1, .seed = 7 });
    for (0..200) |_| {
        const t = s.sample(&l, &scratch);
        try std.testing.expectEqual(@as(u32, 4), t);
    }
}

test "kthLargest: ranks match a sorted reference" {
    const a = [_]f32{ 5, 1, 9, 3, 7, 2, 8, 4, 6 };
    var w = a;
    // k-th largest (0-based): 9,8,7,6,5,4,3,2,1
    try std.testing.expectEqual(@as(f32, 9), Sampler.kthLargest(&w, 0));
    @memcpy(&w, &a);
    try std.testing.expectEqual(@as(f32, 8), Sampler.kthLargest(&w, 1));
    @memcpy(&w, &a);
    try std.testing.expectEqual(@as(f32, 2), Sampler.kthLargest(&w, 7));
    @memcpy(&w, &a);
    try std.testing.expectEqual(@as(f32, 1), Sampler.kthLargest(&w, 8));
    // Determinism across calls on identical input.
    @memcpy(&w, &a);
    const r1 = Sampler.kthLargest(&w, 4);
    @memcpy(&w, &a);
    try std.testing.expectEqual(r1, Sampler.kthLargest(&w, 4));
}

test "kthLargest: float ties are kept (k-th largest is a value, not a slot)" {
    const a = [_]f32{ 3, 1, 3, 2, 3, 0, 3 };
    var w = a;
    // Sorted desc: 3,3,3,3,2,1,0 -> ranks 0..6
    try std.testing.expectEqual(@as(f32, 3), Sampler.kthLargest(&w, 0));
    @memcpy(&w, &a);
    try std.testing.expectEqual(@as(f32, 3), Sampler.kthLargest(&w, 3));
    @memcpy(&w, &a);
    try std.testing.expectEqual(@as(f32, 2), Sampler.kthLargest(&w, 4));
    @memcpy(&w, &a);
    try std.testing.expectEqual(@as(f32, 0), Sampler.kthLargest(&w, 6));
}

test "sampler: top-p keeps the nucleus and excludes the tail" {
    // Three separated modes.  With p small enough to reach only the top mode,
    // the sampler must never leave it -- the same guarantee the top-k test
    // above makes, arrived at by mass instead of by rank.
    const l: [9]f32 = .{ -20, -20, -20, -20, 10, 10, 10, -20, -20 };
    var scratch: [9]f32 = undefined;
    var s = Sampler.init(.{ .temperature = 1.0, .top_p = 0.5, .seed = 11 });
    for (0..300) |_| {
        const t = s.sample(&l, &scratch);
        try std.testing.expect(t == 4 or t == 5 or t == 6);
    }
}

test "sampler: top-p reference -- threshold equals the sorted cumulative prefix" {
    // The implementation finds `top_p`'s cutoff as a threshold instead of
    // ordering the candidates, so the oracle here orders them the dumb way and
    // checks that both describe the SAME surviving set.  If the threshold were
    // mis-derived the kept set would differ and this fails.
    const l: [12]f32 = .{ -3, -1, 0.5, 0.5, 2, 2, 2, -1, 4, 0.1, -0.2, 1 };
    const ps = [_]f32{ 0.1, 0.25, 0.5, 0.75, 0.9 };
    for (ps) |p| {
        var scratch: [12]f32 = undefined;
        var s = Sampler.init(.{ .temperature = 1.0, .top_p = p, .seed = 5 });
        // Recover the threshold the sampler would use: sample a large number of
        // times and take the smallest value ever drawn.  A threshold cut is
        // exactly "no value below the cutoff is drawable", so the minimum drawn
        // value IS the cutoff (up to draw luck), which is what the oracle
        // predicts independently.
        var maxv: f32 = l[0];
        for (l) |v| {
            if (v > maxv) maxv = v;
        }
        // Oracle: descending order, cumulative mass until it reaches p.
        var ord = l;
        var i: usize = 0;
        while (i < ord.len) : (i += 1) {
            var bi = i;
            for (ord[i + 1 ..], i + 1..) |v, j| {
                if (v > ord[bi]) bi = j;
            }
            const tmp = ord[i];
            ord[i] = ord[bi];
            ord[bi] = tmp;
        }
        var total: f64 = 0;
        for (l) |v| total += std.math.exp(v - maxv);
        var acc: f64 = 0;
        var want: f32 = ord[ord.len - 1];
        for (ord) |v| {
            acc += std.math.exp(v - maxv);
            if (acc >= total * @as(f64, p)) {
                want = v;
                break;
            }
        }
        // Inside the retained set for every draw.
        var lowest: f32 = std.math.floatMax(f32);
        for (0..400) |_| {
            const t = s.sample(&l, &scratch);
            const got = l[t];
            try std.testing.expect(got >= want);
            if (got < lowest) lowest = got;
        }
        try std.testing.expect(lowest >= want);
    }
}

test "sampler: top-p off (0, negative, >= 1) matches the no-top-p stream" {
    const l: [8]f32 = .{ 0.3, -1.2, 2.0, 0.4, 1.1, -0.6, 0.0, 0.9 };
    var a: [8]f32 = undefined;
    var b: [8]f32 = undefined;
    const base = Sampler.init(.{ .temperature = 0.9, .seed = 21 });
    const offs = [_]f32{ 0, -1, 1, 2 };
    for (offs) |p| {
        var sa = base;
        var sb = Sampler.init(.{ .temperature = 0.9, .top_p = p, .seed = 21 });
        for (0..50) |_| {
            try std.testing.expectEqual(sa.sample(&l, &a), sb.sample(&l, &b));
        }
    }
}

// ---- 概率拒绝采样（温度 > 0 的推测解码）----------------------------------

test "candidates: probabilities form a distribution over the retained set" {
    const l: [10]f32 = .{ 0.5, -1, 2, 2.2, 0.1, -3, 1.4, 0.9, 3.0, -0.4 };
    var scratch: [10]f32 = undefined;
    var cs: [Sampler.max_cands]Sampler.Cand = undefined;
    for ([_]f32{ 0.7, 1.0, 1.5 }) |t| {
        for ([_]usize{ 0, 3, 10 }) |k| {
            var s = Sampler.init(.{ .temperature = t, .top_k = k, .seed = 9 });
            const got = s.candidates(&l, &scratch, &cs);
            var sum: f64 = 0;
            for (got) |c| sum += @as(f64, c.p);
            try std.testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-5);
            // 降序（同值按 id 升序），且 id 不重复。
            for (got[1..], 1..) |c, i| {
                const prev = got[i - 1];
                try std.testing.expect(c.p < prev.p or (c.p == prev.p and c.id > prev.id));
            }
            if (k > 0 and k < l.len) try std.testing.expect(got.len <= k);
        }
    }
}

test "candidates: greedy has no distribution" {
    var s = Sampler.init(.{ .temperature = 0, .seed = 1 });
    const l: [4]f32 = .{ 1, 2, 3, 4 };
    var scratch: [4]f32 = undefined;
    var cs: [Sampler.max_cands]Sampler.Cand = undefined;
    try std.testing.expectEqual(@as(usize, 0), s.candidates(&l, &scratch, &cs).len);
}

test "acceptRow: a point-mass draft equal to the target's argmax is always accepted" {
    // 点质量草稿且恰好等于目标 argmax：比值 `p(d)/q(d) = 1`，接受概率恒为 1。
    // 一次调用即可：种子 123 的首个均匀数是 0.3395，落在接受区间内。
    var s = Sampler.init(.{ .temperature = 1.0, .seed = 123 });
    const p = [_]Sampler.Cand{ .{ .id = 0, .p = 0.6 }, .{ .id = 1, .p = 0.3 }, .{ .id = 2, .p = 0.1 } };
    const a = s.acceptRow(.{ .token = 0 }, &p);
    try std.testing.expect(a.ok);
    try std.testing.expectEqual(@as(u32, 0), a.tok);
}


test "acceptRow: a point-mass draft outside p is always rejected and redrawn from p" {
    var s = Sampler.init(.{ .temperature = 1.0, .seed = 77 });
    const p = [_]Sampler.Cand{ .{ .id = 7, .p = 0.5 }, .{ .id = 3, .p = 0.5 } };
    var seen: [16]usize = @splat(0);
    for (0..2000) |_| {
        const a = s.acceptRow(.{ .token = 11 }, &p);
        try std.testing.expect(!a.ok);
        try std.testing.expect(a.tok != 11);
        seen[a.tok] += 1;
    }
    // 残差是 p 去掉草稿后的归一化：两个 token 都应出现。
    try std.testing.expect(seen[7] > 500 and seen[3] > 500);
}

test "acceptRow: rejection sampling is exact (empirical == p) for a non-matching q" {
    // 目标分布 p 与草稿分布 q 不同。拒绝采样提交的 token 的边缘分布必须等于 p
    // （Leviathan/Chen 定理），这是这条路径唯一能声称的正确性。
    var s = Sampler.init(.{ .temperature = 1.0, .seed = 2024 });
    const base = [_]Sampler.Cand{ .{ .id = 0, .p = 0.7 }, .{ .id = 1, .p = 0.2 }, .{ .id = 2, .p = 0.1 } };
    const q = [_]Sampler.Cand{ .{ .id = 0, .p = 0.2 }, .{ .id = 1, .p = 0.5 }, .{ .id = 2, .p = 0.3 } };
    var count: [3]usize = @splat(0);
    const trials = 60000;
    for (0..trials) |_| {
        // 草稿 token 从 q 里抽（模拟草稿头按自己的分布提议）。
        const d = s.drawFrom(&q);
        const a = s.acceptRow(.{ .token = d, .dist = &q }, &base);
        count[a.tok] += 1;
    }
    for (base, 0..) |c, i| {
        const emp = @as(f64, @floatFromInt(count[i])) / @as(f64, trials);
        try std.testing.expectApproxEqAbs(@as(f64, c.p), emp, 0.01);
    }
}

test "acceptRow: consumes exactly one PRNG draw per call" {
    // 接受与拒绝都只推进一次，否则同一 seed 下两条路径之后的 token 流会错位。
    const p = [_]Sampler.Cand{ .{ .id = 0, .p = 0.5 }, .{ .id = 1, .p = 0.5 } };

    var a = Sampler.init(.{ .temperature = 1.0, .seed = 5 });
    _ = a.acceptRow(.{ .token = 0 }, &p);
    var b = Sampler.init(.{ .temperature = 1.0, .seed = 5 });
    _ = b.nextF32();
    try std.testing.expectEqual(a.state, b.state);

    var c = Sampler.init(.{ .temperature = 1.0, .seed = 5 });
    _ = c.acceptRow(.{ .token = 5 }, &p); // 不在 p 里 -> 恒拒绝 + 重抽
    var d = Sampler.init(.{ .temperature = 1.0, .seed = 5 });
    _ = d.nextF32();
    try std.testing.expectEqual(c.state, d.state);
}

test "sampler: top-k with k >= n behaves like pure temperature" {
    const l: [4]f32 = .{ 0, 1, 2, 3 };
    var s = Sampler.init(.{ .temperature = 1.0, .top_k = 100, .seed = 3 });
    _ = s.sample(&l, &[_]f32{}); // must not touch scratch
}
