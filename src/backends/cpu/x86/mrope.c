#include <stddef.h>
#include <stdint.h>
#include <math.h>

// Qwen3.5 的 [11,11,10] 频段交错排列，顺序对应 ggml-cpu/ops.cpp 的 IMROPE。
void ht_mrope64(float *x, size_t heads, size_t hd, const uint32_t pos[3], float base) {
    for (int j = 0; j < 32; ++j) {
        float theta = pos[j % 3] * powf(base, -j / 32.0f);
        float c = cosf(theta), s = sinf(theta);
        for (size_t h = 0; h < heads; ++h) {
            float *p = x + h * hd + j;
            float a = p[0], b = p[32];
            p[0] = a*c - b*s;
            p[32] = a*s + b*c;
        }
    }
}
