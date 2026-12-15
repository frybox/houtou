#include "k_group.cuh"
// 一个线程处理连续的 32 个权重。IQ3 查表与符号展开由同一批验证行复用。
template <int TYPE>
__device__ __forceinline__ WKW32 unpack_iq3_group(const unsigned char *weight, int slice) {
    WKW32 s;
    unsigned q0 = wk_ld_u32(weight + 2 + 8 * slice), q1 = wk_ld_u32(weight + 6 + 8 * slice);
    unsigned aux = wk_ld_u32(weight + (TYPE == WK_TT_IQ3_XXS ? 66 : 74) + 4 * slice);
    unsigned high = 0;
    if constexpr (TYPE == WK_TT_IQ3_XXS)
        s.ls = 2 * (aux >> 28) + 1;
    else {
        high = weight[66 + slice];
        s.ls = 2 * ((weight[106 + slice / 2] >> (4 * (slice % 2))) & 15) + 1;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned idx = ((j < 4 ? q0 : q1) >> (8 * (j % 4))) & 255;
        unsigned sg;
        int grid;
        if constexpr (TYPE == WK_TT_IQ3_XXS) {
            sg = wk_iq_signs8((aux >> (7 * (j / 2))) & 127);
            grid = iq3xxs_grid[idx];
        } else {
            sg = ((aux >> (8 * (j / 2))) & 255) * 0x01010101u;
            grid = iq3s_grid[idx | (((high >> j) & 1) << 8)];
        }
        int mask = __vcmpne4(sg & (j % 2 ? 0x80402010u : 0x08040201u), 0);
        s.v[j] = __vsub4(grid ^ mask, mask);
    }
    return s;
}
// 每个网格项包含八个权重。两个半组的比例和符号只解一次，供本块所有输入行使用。
struct SmallGrid32 {
    int words[8];
    int lo_scale, hi_scale, delta;
};

template <int TYPE>
__device__ __forceinline__ SmallGrid32 unpack_grid_group(const unsigned char *w, int group) {
    SmallGrid32 g;
    const unsigned aux = TYPE == WK_TT_IQ1_S ? wk_ld_u16(w + 34 + 2 * group) :
                         TYPE == WK_TT_IQ2_XXS ? wk_ld_u32(w + 6 + 8 * group) : 0;
    if constexpr (TYPE == WK_TT_IQ1_S || TYPE == WK_TT_IQ2_XXS) {
        g.lo_scale = g.hi_scale = 1 + 2 * (TYPE == WK_TT_IQ1_S ? ((aux >> 12) & 7) : (aux >> 28));
        g.delta = (aux & 0x8000) ? -1 : 1;
    } else {
        const unsigned sc = w[(TYPE == WK_TT_IQ2_XS ? 66 : 74) + group];
        g.lo_scale = 1 + 2 * (sc & 15);
        g.hi_scale = 1 + 2 * (sc >> 4);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned long long grid;
        unsigned signs = 0;
        if constexpr (TYPE == WK_TT_IQ1_S) {
            grid = iq1s_grid[w[2 + 4 * group + j] | (((aux >> (3 * j)) & 7) << 8)];
        } else if constexpr (TYPE == WK_TT_IQ2_XXS) {
            grid = iq2xxs_grid[w[2 + 8 * group + j]];
            signs = wk_iq_signs8((aux >> (7 * j)) & 127);
        } else if constexpr (TYPE == WK_TT_IQ2_XS) {
            const unsigned code = wk_ld_u16(w + 2 + 8 * group + 2 * j);
            grid = iq2xs_grid[code & 511];
            signs = wk_iq_signs8(code >> 9);
        } else {
            unsigned hi = (w[66 + group] >> (2 * j)) & 3;
            grid = iq2s_grid[w[2 + 4 * group + j] | (hi << 8)];
            signs = w[34 + 4 * group + j] * 0x01010101u;
        }
        int lo = (int)grid, hi = (int)(grid >> 32);
        if constexpr (TYPE != WK_TT_IQ1_S) {
            int m0 = __vcmpne4(signs & 0x08040201u, 0), m1 = __vcmpne4(signs & 0x80402010u, 0);
            lo = __vsub4(lo ^ m0, m0);
            hi = __vsub4(hi ^ m1, m1);
        }
        g.words[2 * j] = lo;
        g.words[2 * j + 1] = hi;
    }
    return g;
}

// IQ1_M 的单 slice（32 个权重）解码：56 B 块 = qs[32] | qh[16] | scales[8]，
// 每 slice 对应一个 ib32（qs+4*slice / qh+2*slice / scale 的低半 u16）。
// 与 vecdotq.cuh 的 wk_vec_dot_iq1_m_q8_k_acc 逐表达式对应，只是把 super scale
// 和激活 d 提到每 slice 的点积之外，让 8 个线程各自算一段再归约。
struct SmallIq1M32 {
    int g[8];
    int ones[4];
    int ls1, ls2;
    float d;
};
__device__ __forceinline__ SmallIq1M32 unpack_iq1m_group(const unsigned char *weight, int slice) {
    SmallIq1M32 m;
    const unsigned char *qs = weight + 4 * slice;
    const unsigned char *qh = weight + 32 + 2 * slice;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int idx = (unsigned int)qs[l] |
                (((unsigned int)qh[l / 2] << (8 - 4 * (l % 2))) & 0x700u);
        const unsigned long long g = iq1s_grid[idx];
        m.g[2 * l] = (int)(unsigned int)g;
        m.g[2 * l + 1] = (int)(g >> 32);
        const bool neg = (l % 2 == 0) ? ((qh[l / 2] & 0x08) != 0) : ((qh[l / 2] & 0x80) != 0);
        // dp4a 的字节按有符号 int8 解释：-1 的逐字节值必须是 0xFFFFFFFF，
        // 写成 -0x01010101 会得到 0xFEFEFEFF（字节 -2,-2,-2,-1）。
        m.ones[l] = neg ? -1 : 0x01010101;
    }
    const unsigned short sc = wk_ld_u16(weight + 48 + (slice / 2) * 2);
    const int sh = 6 * (slice % 2);
    m.ls1 = 2 * (int)((sc >> sh) & 7) + 1;
    m.ls2 = 2 * (int)((sc >> (sh + 3)) & 7) + 1;
    m.d = wk_iq1m_scale_f16(weight);
    return m;
}
__device__ __forceinline__ float small_iq1m_dot(const SmallIq1M32 &m, const unsigned char *a,
                                                const int *q) {
    int s10 = 0, s11 = 0, s20 = 0, s21 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        int l1 = wk_dp4a(m.g[2 * l], q[2 * l], 0);
        l1 = wk_dp4a(m.g[2 * l + 1], q[2 * l + 1], l1);
        int l2 = wk_dp4a(m.ones[l], q[2 * l], 0);
        l2 = wk_dp4a(m.ones[l], q[2 * l + 1], l2);
        if (l < 2) { s10 += l1; s20 += l2; }
        else { s11 += l1; s21 += l2; }
    }
    const float p0 = __fmul_rn(float(m.ls1), (float)s10 + __fmul_rn(0.125f, (float)s20));
    const float p1 = __fmul_rn(float(m.ls2), (float)s11 + __fmul_rn(0.125f, (float)s21));
    return __fmul_rn(__fmul_rn(m.d, *(const float *)a), p0 + p1);
}

template <int TYPE>
__device__ __forceinline__ float dot_k_group(const unsigned char *weight, const unsigned char *activation,
                                             int slice) {
    const int *q = (const int *)(activation + 4 + slice * 32);
    int dots = 0, mins = 0;
#pragma unroll
    for (int group = 0; group < 2; group++) {
        const int g = slice * 2 + group;
        int sum = 0;
#pragma unroll
        for (int word = 0; word < 4; word++) {
            const int off = 16 * group + 4 * word;
            const unsigned vals = wk_k_word<TYPE>(weight, slice, off);
            sum = wk_dp4a(vals, q[group * 4 + word], sum);
        }
        const int sc = wk_k_scale16<TYPE>(weight, g);
        if constexpr (TYPE == WK_TT_Q2_K)
            mins += int(weight[g] >> 4) * wk_q8k_bsum(activation, g);
        dots += sum * sc;
    }
    float dy = *(const float *)activation;
    constexpr int scale_off = TYPE == WK_TT_Q6_K ? 208 : (TYPE == WK_TT_Q3_K ? 108 : 80);
    float result = __fmul_rn(__fmul_rn(dy, wk_f16_at(weight, scale_off)), float(dots));
    if constexpr (TYPE == WK_TT_Q2_K)
        result -= __fmul_rn(__fmul_rn(dy, wk_f16_at(weight, 82)), float(mins));
    return result;
}
// IQ4_XS 每 16 字节对应连续 32 个值，Q4_K/Q5_K 每 32 字节交错存两组。
template <int TYPE>
__device__ __forceinline__ float dot_nibble_group(const unsigned char *weight,
                                                  const unsigned char *activation, int group) {
    const int *q = (const int *)(activation + 4 + group * 32);
    constexpr int off = TYPE == WK_TT_Q5_K ? 48 : (TYPE == WK_TT_Q4_K ? 16 : 8);
    const unsigned *words = (const unsigned *)(weight + off + 32 * (group / 2));
    int dot = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned vals;
        if constexpr (TYPE == WK_TT_IQ4_XS) {
            const unsigned packed = ((const unsigned *)(weight + 8 + 16 * group))[j % 4];
            int2 decoded = wk_iq4nl_lut16(packed, kvalues_iq4nl);
            vals = j >= 4 ? decoded.y : decoded.x;
        } else {
            vals = (words[j] >> (4 * (group % 2))) & 0x0f0f0f0f;
            if constexpr (TYPE == WK_TT_Q5_K)
                vals |= ((*(const unsigned *)(weight + 16 + 4 * j) >> group) & 0x01010101) << 4;
        }
        dot = wk_dp4a(vals, q[j], dot);
    }
    const float dy = *(const float *)activation;
    const float scale = __fmul_rn(dy, wk_f16_at(weight, 0));
    if constexpr (TYPE == WK_TT_IQ4_XS) {
        int high = (wk_ld_u16(weight + 2) >> (2 * group)) & 3;
        int low = (weight[4 + group / 2] >> (4 * (group % 2))) & 15;
        return __fmul_rn(__fmul_rn(scale, float((high * 16 + low) - 32)), float(dot));
    } else {
        unsigned char sc, min;
        wk_get_scale_min_k4(group, weight + 4, &sc, &min);
        int bias = wk_q8k_bsum(activation, group * 2) + wk_q8k_bsum(activation, group * 2 + 1);
        return __fmul_rn(scale, float(sc * dot)) -
               __fmul_rn(__fmul_rn(dy, wk_f16_at(weight, 2)), float(min * bias));
    }
}
// 八个线程分摊一个 256 元素块，每行用两或四个 warp 归约。末尾不足一行的线程仍须参加屏障。
template <int TYPE, int TOKENS, int WARPS_PER_ROW, int ROWS_PER_BLOCK>
__global__ void wk_small_matvec(const unsigned char *__restrict__ w, const unsigned char *__restrict__ x,
                                 float *__restrict__ out, int rows, int blocks_per_row) {
    const int tid = threadIdx.x % (WARPS_PER_ROW * 32), local_row = threadIdx.x / (WARPS_PER_ROW * 32),
              row = blockIdx.x * ROWS_PER_BLOCK + local_row;
    constexpr int split = 8;
    const int slice = tid % split;
    const auto info = wk_quant_info(TYPE);
    float acc[TOKENS] = {};
    for (int b = tid / split; b < blocks_per_row && row < rows; b += 32 * WARPS_PER_ROW / split) {
        const unsigned char *weight = w + ((size_t)row * blocks_per_row + b) * info.block_bytes;
        if constexpr (TYPE == WK_TT_IQ3_XXS || TYPE == WK_TT_IQ3_S) {
            const WKW32 s = unpack_iq3_group<TYPE>(weight, slice);
            const float dw = wk_f16_at(weight, 0);
#pragma unroll
            for (int t = 0; t < TOKENS; t++) {
                const unsigned char *activation = x + (t * blocks_per_row + b) * WK_BYTES_Q8_K;
                const int *q = (const int *)(activation + 4 + 32 * slice);
                int val = 0;
#pragma unroll
                for (int j = 0; j < 8; j++)
                    val = wk_dp4a(s.v[j], q[j], val);
                acc[t] += __fmul_rn(__fmul_rn(dw, *(const float *)activation), float(val * s.ls)) *
                          (TYPE == WK_TT_IQ3_XXS ? .25f : 1.f);
            }
        } else if constexpr (TYPE == WK_TT_IQ1_S || TYPE == WK_TT_IQ2_XXS ||
                             TYPE == WK_TT_IQ2_XS || TYPE == WK_TT_IQ2_S) {
            const SmallGrid32 grid = unpack_grid_group<TYPE>(weight, slice);
            const float dw = wk_f16_at(weight, 0);
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                const unsigned char *a = x + (t * blocks_per_row + b) * WK_BYTES_Q8_K;
                const int *q = (const int *)(a + 4 + 32 * slice);
                int lo = 0, hi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo = wk_dp4a(grid.words[j], q[j], lo);
                    hi = wk_dp4a(grid.words[j + 4], q[j + 4], hi);
                }
                float dot = float(lo * grid.lo_scale + hi * grid.hi_scale);
                if constexpr (TYPE == WK_TT_IQ1_S) {
                    int sum = wk_q8k_bsum(a, 2 * slice) + wk_q8k_bsum(a, 2 * slice + 1);
                    dot += WK_IQ1S_DELTA * float(grid.delta * grid.lo_scale * sum);
                } else {
                    dot *= .125f;
                }
                acc[t] += __fmul_rn(__fmul_rn(dw, *(const float *)a), dot);
            }
        } else if constexpr (TYPE == WK_TT_IQ1_M) {
            const SmallIq1M32 m = unpack_iq1m_group(weight, slice);
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                const unsigned char *a = x + (t * blocks_per_row + b) * WK_BYTES_Q8_K;
                const int *q = (const int *)(a + 4 + 32 * slice);
                acc[t] += small_iq1m_dot(m, a, q);
            }
        } else {
#pragma unroll
            for (int t = 0; t < TOKENS; t++) {
                const unsigned char *activation = x + (t * blocks_per_row + b) * WK_BYTES_Q8_K;
                if constexpr (TYPE == WK_TT_Q2_K || TYPE == WK_TT_Q3_K || TYPE == WK_TT_Q6_K)
                    acc[t] += dot_k_group<TYPE>(weight, activation, slice);
                else if constexpr (TYPE == WK_TT_Q4_K || TYPE == WK_TT_Q5_K || TYPE == WK_TT_IQ4_XS)
                    acc[t] += dot_nibble_group<TYPE>(weight, activation, slice);
                else
                    acc[t] += wk_dot_blk_part(TYPE, weight, activation, slice, split);
            }
        }
    }
    __shared__ float partials[ROWS_PER_BLOCK][WARPS_PER_ROW][TOKENS];
#pragma unroll
    for (int t = 0; t < TOKENS; t++) {
        for (int off = 16; off; off >>= 1)
            acc[t] += __shfl_down_sync(~0u, acc[t], off);
        if (tid % 32 == 0)
            partials[local_row][tid / 32][t] = acc[t];
    }
    __syncthreads();
    if (tid == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < TOKENS; t++) {
            float sum = 0;
#pragma unroll
            for (int i = 0; i < WARPS_PER_ROW; i++)
                sum += partials[local_row][i][t];
            out[t * rows + row] = sum;
        }
    }
}

// 一行一个 warp、一个 warp 同时处理 RPW 个连续行：激活按 slice 只加载一次
// （TOKENS x 8 个 int 常驻寄存器），在所有行之间复用。TOK>1 时激活在 L1TEX 上
// 是权重的约 10 倍流量（ncu：TOK1 dram 94.6% / l1 59%；TOK4 dram 64.6% / l1 80%），
// 复用后 IQ3_XXS/IQ3_S/IQ2_S/IQ1_S 的 k=4 从 635–714 GB/s 提到 850–880 GB/s。
// 归约只在 warp 内做（无共享内存、无 __syncthreads），所以减少一半 launch 槽位。
template <int TYPE, int TOKENS, int RPW>
__global__ void wk_small_matvec_rows(const unsigned char *__restrict__ w, const unsigned char *__restrict__ x,
                                     float *__restrict__ out, int rows, int blocks_per_row) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row_base = (blockIdx.x * 4 + warp) * RPW;
    constexpr int split = 8;
    const int slice = lane & 7;
    const int b0 = lane >> 3;
    const auto info = wk_quant_info(TYPE);
    float acc[RPW][TOKENS];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) acc[r][t] = 0.0f;

    const size_t act_stride = (size_t)blocks_per_row * WK_BYTES_Q8_K;
    for (int b = b0; b < blocks_per_row; b += 4) {
        const unsigned char *act0 = x + (size_t)b * WK_BYTES_Q8_K + 4 + 32 * slice;
        int qv[TOKENS][8];
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            const int *q = (const int *)(act0 + (size_t)t * act_stride);
#pragma unroll
            for (int j = 0; j < 8; ++j) qv[t][j] = q[j];
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = row_base + r;
            if (row >= rows) continue;
            const unsigned char *weight = w + ((size_t)row * blocks_per_row + b) * info.block_bytes;
            if constexpr (TYPE == WK_TT_IQ3_XXS || TYPE == WK_TT_IQ3_S) {
                const WKW32 s = unpack_iq3_group<TYPE>(weight, slice);
                const float dw = wk_f16_at(weight, 0);
#pragma unroll
                for (int t = 0; t < TOKENS; ++t) {
                    const unsigned char *a = act0 - 4 - 32 * slice + (size_t)t * act_stride;
                    int val = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) val = wk_dp4a(s.v[j], qv[t][j], val);
                    acc[r][t] += __fmul_rn(__fmul_rn(dw, *(const float *)a), float(val * s.ls)) *
                                 (TYPE == WK_TT_IQ3_XXS ? .25f : 1.f);
                }
            } else if constexpr (TYPE == WK_TT_IQ1_S || TYPE == WK_TT_IQ2_XXS ||
                                 TYPE == WK_TT_IQ2_XS || TYPE == WK_TT_IQ2_S) {
                const SmallGrid32 grid = unpack_grid_group<TYPE>(weight, slice);
                const float dw = wk_f16_at(weight, 0);
#pragma unroll
                for (int t = 0; t < TOKENS; ++t) {
                    const unsigned char *a = act0 - 4 - 32 * slice + (size_t)t * act_stride;
                    int lo = 0, hi = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        lo = wk_dp4a(grid.words[j], qv[t][j], lo);
                        hi = wk_dp4a(grid.words[j + 4], qv[t][j + 4], hi);
                    }
                    float dot = float(lo * grid.lo_scale + hi * grid.hi_scale);
                    if constexpr (TYPE == WK_TT_IQ1_S) {
                        int sum = wk_q8k_bsum(a, 2 * slice) + wk_q8k_bsum(a, 2 * slice + 1);
                        dot += WK_IQ1S_DELTA * float(grid.delta * grid.lo_scale * sum);
                    } else {
                        dot *= .125f;
                    }
                    acc[r][t] += __fmul_rn(__fmul_rn(dw, *(const float *)a), dot);
                }
            } else if constexpr (TYPE == WK_TT_IQ1_M) {
                const SmallIq1M32 m = unpack_iq1m_group(weight, slice);
#pragma unroll
                for (int t = 0; t < TOKENS; ++t) {
                    const unsigned char *a = act0 - 4 - 32 * slice + (size_t)t * act_stride;
                    acc[r][t] += small_iq1m_dot(m, a, qv[t]);
                }
            } else {
#pragma unroll
                for (int t = 0; t < TOKENS; ++t) {
                    const unsigned char *a = act0 - 4 - 32 * slice + (size_t)t * act_stride;
                    if constexpr (TYPE == WK_TT_Q2_K || TYPE == WK_TT_Q3_K || TYPE == WK_TT_Q6_K)
                        acc[r][t] += dot_k_group<TYPE>(weight, a, slice);
                    else if constexpr (TYPE == WK_TT_Q4_K || TYPE == WK_TT_Q5_K || TYPE == WK_TT_IQ4_XS)
                        acc[r][t] += dot_nibble_group<TYPE>(weight, a, slice);
                    else
                        acc[r][t] += wk_dot_blk_part(TYPE, weight, a, slice, split);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            for (int off = 16; off; off >>= 1) acc[r][t] += __shfl_down_sync(~0u, acc[r][t], off);
            const int row = row_base + r;
            if (lane == 0 && row < rows) out[t * rows + row] = acc[r][t];
        }
    }
}
template <int TYPE, int TOKENS, int RPW>
static int launch_rows(const unsigned char *w, const unsigned char *x, float *out, int rows, int cols,
                       cudaStream_t stream) {
    const int per_block = 4 * RPW;
    wk_small_matvec_rows<TYPE, TOKENS, RPW><<<(rows + per_block - 1) / per_block, 128, 0, stream>>>(
        w, x, out, rows, cols / 256);
    return (int)cudaGetLastError();
}

template <int TYPE, int TOKENS>
static void launch_small(const unsigned char *w, const unsigned char *x, float *out, int rows, int cols,
                         cudaStream_t stream) {
    if (cols <= 8192) {
        wk_small_matvec<TYPE, TOKENS, 2, 2><<<(rows + 1) / 2, 128, 0, stream>>>(w, x, out, rows, cols / 256);
    } else {
        wk_small_matvec<TYPE, TOKENS, 4, 1><<<rows, 128, 0, stream>>>(w, x, out, rows, cols / 256);
    }
}
// 多个同输入、同列宽的 Q6_K 矩阵共享一次激活量化，再逐个走原有小矩阵点积。
extern "C" int wk_graph_matvec_q6k_group(const uint8_t *const *ws, float *const *outs, const int *rows,
                                         int count, int cols, const float *x, uint8_t *q, cudaStream_t stream) {
    if (count < 1 || count > 6 || cols <= 0 || cols % 256 || cols > 8192) return cudaErrorInvalidValue;
    int rc = wk_launch_quantize_q8_K(x, q, cols / 256, stream);
    if (rc) return rc;
    for (int i = 0; i < count; i++) {
        rc = wk_launch_mul_mat_vec(ws[i], q, outs[i], rows[i], cols, 1, WK_TT_Q6_K, stream);
        if (rc) return rc;
    }
    return cudaGetLastError();
}

template <int TYPE>
static int launch_tokens(const unsigned char *w, const unsigned char *x, float *out, int rows, int cols,
                         int tokens, cudaStream_t stream) {
    // TOK>=2 的 grid 家族走行复用内核；K 家族（Q4_K/IQ4_XS/Q2_K…）本身已经是
    // 带宽受限（k=4 仍 912–934 GB/s），保持原内核反而略快。
    if constexpr (TYPE == WK_TT_IQ3_XXS || TYPE == WK_TT_IQ3_S) {
        if (tokens == 3) return launch_rows<TYPE, 3, 2>(w, x, out, rows, cols, stream);
        if (tokens == 4) return launch_rows<TYPE, 4, 2>(w, x, out, rows, cols, stream);
    } else if constexpr (TYPE == WK_TT_IQ2_S || TYPE == WK_TT_IQ2_XXS || TYPE == WK_TT_IQ2_XS) {
        if (tokens == 2) return launch_rows<TYPE, 2, 2>(w, x, out, rows, cols, stream);
        if (tokens == 3) return launch_rows<TYPE, 3, 4>(w, x, out, rows, cols, stream);
        if (tokens == 4) return launch_rows<TYPE, 4, 4>(w, x, out, rows, cols, stream);
    } else if constexpr (TYPE == WK_TT_IQ1_S || TYPE == WK_TT_IQ1_M) {
        if (tokens == 3) return launch_rows<TYPE, 3, 4>(w, x, out, rows, cols, stream);
        if (tokens == 4) return launch_rows<TYPE, 4, 4>(w, x, out, rows, cols, stream);
    }
    switch (tokens) {
    case 1:
        launch_small<TYPE, 1>(w, x, out, rows, cols, stream);
        break;
    case 2:
        launch_small<TYPE, 2>(w, x, out, rows, cols, stream);
        break;
    case 3:
        launch_small<TYPE, 3>(w, x, out, rows, cols, stream);
        break;
    case 4:
        launch_small<TYPE, 4>(w, x, out, rows, cols, stream);
        break;
    default:
        return -1;
    }
    return (int)cudaGetLastError();
}

// 返回 -1 表示当前权重格式或验证宽度由通用路径处理。
extern "C" int wk_launch_small_matvec(const unsigned char *w, const unsigned char *x, float *out, int rows,
                                       int cols, int tokens, int type, cudaStream_t stream) {
    switch (type) {
    case WK_TT_IQ3_XXS:
        return launch_tokens<WK_TT_IQ3_XXS>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_IQ3_S:
        return launch_tokens<WK_TT_IQ3_S>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_IQ2_S:
        return launch_tokens<WK_TT_IQ2_S>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_IQ2_XS:
        return launch_tokens<WK_TT_IQ2_XS>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_IQ2_XXS:
        return launch_tokens<WK_TT_IQ2_XXS>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_IQ1_S:
        return launch_tokens<WK_TT_IQ1_S>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_IQ4_XS:
        return launch_tokens<WK_TT_IQ4_XS>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_Q2_K:
        return launch_tokens<WK_TT_Q2_K>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_Q3_K:
        return launch_tokens<WK_TT_Q3_K>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_Q4_K:
        return launch_tokens<WK_TT_Q4_K>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_Q5_K:
        return launch_tokens<WK_TT_Q5_K>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_Q6_K:
        return launch_tokens<WK_TT_Q6_K>(w, x, out, rows, cols, tokens, stream);
    case WK_TT_IQ1_M:
        return launch_tokens<WK_TT_IQ1_M>(w, x, out, rows, cols, tokens, stream);
    default:
        return -1;
    }
}
