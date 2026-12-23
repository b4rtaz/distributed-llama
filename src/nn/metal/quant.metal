#include "common.h"

// One SIMD group per block. Match the CPU's ARM rounding before narrowing.
inline void pack(device const float *src, device BlockQ80 &dst, uint lane) {
    float v = src[lane];
    float d = simd_max(abs(v)) / 127.0f;
    if (lane == 0) dst.d = half(d);
    float scaled = d == 0 ? 0 : v * (1.0f / d);
    dst.qs[lane] = char(scaled + copysign(0.5f, scaled));
}

kernel void quantize(PARAMS, INPUT(float), OUTPUT(BlockQ80), GRID) {
    ulong base = row(p.input, gid.y, gid.z % p.input.depth, p);
    pack(x + base + (gid.x / 32) * 32, y[(OUT_ROW + gid.x) / 32], gid.x % 32);
}

kernel void embedding_q80(PARAMS, INPUT(float), OUTPUT(BlockQ80), WEIGHT(float), GRID) {
    uint token = uint(x[IN_ROW]);
    if (token < p.firstWeightRow || token >= p.endWeightRow) return;
    ulong base = ulong(token - p.firstWeightRow) * p.output.width;
    pack(w + base + (gid.x / 32) * 32, y[(OUT_ROW + gid.x) / 32], gid.x % 32);
}

kernel void copy_q80(PARAMS, INPUT(BlockQ80), OUTPUT(BlockQ80), GRID) {
    y[OUT_ROW / 32 + gid.x] = x[IN_ROW / 32 + gid.x];
}

kernel void dequantize(PARAMS, INPUT(BlockQ80), OUTPUT(float), GRID) {
    y[OUT_ROW + gid.x] = unpack(x, IN_ROW + gid.x);
}

kernel void merge_add_q80(PARAMS, INPUT(BlockQ80), OUTPUT(float), GRID) {
    float sum = y[OUT_ROW + gid.x];
    for (uint i = gid.x; i < p.input.width; i += p.output.width)
        sum += unpack(x, IN_ROW + i);
    y[OUT_ROW + gid.x] = sum;
}
