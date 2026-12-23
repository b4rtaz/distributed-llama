#include "common.h"

// Each SIMD group computes contiguous output rows for one expert.
inline ulong weightRow(constant MetalParams &p, uint3 gid, device const float *indexes, uint rows = 1) {
    uint expert = p.activeExperts ? uint(indexes[(gid.y + p.first) * p.activeExperts + gid.z]) : 0;
    return ulong(expert) * p.output.width + gid.x / 32 * rows;
}

kernel void matmul(PARAMS, INPUT(float), OUTPUT(float), WEIGHT(float),
                   device const float *indexes [[buffer(4)]], GRID) {
    ulong r = weightRow(p, gid, indexes);
    if (r < p.firstWeightRow || r >= p.endWeightRow) return;
    ulong base = (r - p.firstWeightRow) * p.input.width;
    uint lane = gid.x % 32;
    float dot = 0;
    for (uint i = lane; i < p.input.width; i += 32)
        dot += x[IN_ROW + i] * w[base + i];
    dot = simd_sum(dot);
    if (!lane) y[OUT_ROW + gid.x / 32] = dot;
}

inline int dotQ40(device const BlockQ80 &a, device const BlockQ40 &b) {
    // Each component accumulates eight products of at most 128 * 8.
    short4 sum = 0;
    #pragma unroll
    for (uint j = 0; j < 16; j += 4) {
        uchar4 v = *(device const packed_uchar4 *)(b.qs + j);
        char4 lo = *(device const packed_char4 *)(a.qs + j);
        char4 hi = *(device const packed_char4 *)(a.qs + j + 16);
        sum += short4(lo) * (short4(v & 15) - 8) + short4(hi) * (short4(v >> 4) - 8);
    }
    return int(sum.x) + sum.y + sum.z + sum.w;
}

template<uint Rows>
inline void matmulQ40(constant MetalParams &p, device const BlockQ80 *x, device float *y,
                      device const BlockQ40 *w, device const float *indexes, uint3 gid) {
    ulong r = weightRow(p, gid, indexes, Rows);
    if (r < p.firstWeightRow || r >= p.endWeightRow) return;
    uint blocks = p.input.width / 32;
    ulong base = (r - p.firstWeightRow) * blocks;
    uint lane = gid.x % 32;
    float dot[Rows] = {};
    for (uint i = lane; i < blocks; i += 32) {
        device const BlockQ80 &a = x[IN_ROW / 32 + i];
        #pragma unroll
        for (uint j = 0; j < Rows; j++) {
            device const BlockQ40 &b = w[base + j * blocks + i];
            dot[j] += float(dotQ40(a, b)) * (float(a.d) * float(b.d));
        }
    }
    #pragma unroll
    for (uint j = 0; j < Rows; j++) {
        float value = simd_sum(dot[j]);
        if (!lane) y[OUT_ROW + gid.x / 32 * Rows + j] = value;
    }
}

kernel void matmul_q40(PARAMS, INPUT(BlockQ80), OUTPUT(float), WEIGHT(BlockQ40),
                       device const float *indexes [[buffer(4)]], GRID) {
    matmulQ40<1>(p, x, y, w, indexes, gid);
}

kernel void matmul_q40_4(PARAMS, INPUT(BlockQ80), OUTPUT(float), WEIGHT(BlockQ40),
                         device const float *indexes [[buffer(4)]], GRID) {
    matmulQ40<4>(p, x, y, w, indexes, gid);
}
