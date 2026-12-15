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
    default:
        return -1;
    }
}
