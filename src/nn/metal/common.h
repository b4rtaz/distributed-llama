#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <cstdint>
using uint = std::uint32_t;
#endif

// All dimensions and offsets count logical elements, including packed rows.
struct MetalView {
    uint width, stride, offset, depth;
};

struct MetalParams {
    MetalView input, output;
    uint capacity, batchSize, first;
    uint columns, rmsStride, zeroCentered;
    float epsilon;
    uint activeExperts, normalize, k;
    uint headDim, rotaryDim, cacheStride, shift;
    uint heads, kvMul, kvDim, seqLen, bidirectional;
    uint kernelSize, applySilu, keyHeads, valueHeads, valueDim;
    uint firstWeightRow, endWeightRow;
};

static_assert(sizeof(MetalParams) == 136, "Unexpected Metal parameter layout");

#ifdef __METAL_VERSION__
struct BlockQ80 { half d; char qs[32]; };
struct BlockQ40 { half d; uchar qs[16]; };
static_assert(sizeof(BlockQ80) == 34 && sizeof(BlockQ40) == 18, "Invalid block layout");

inline ulong row(MetalView v, uint y, uint z, constant MetalParams &p) {
    return v.offset + (ulong(z) * p.capacity + y + p.first) * v.stride;
}

inline float unpack(device const BlockQ80 *x, ulong i) {
    return float(x[i / 32].d) * float(x[i / 32].qs[i % 32]);
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

#define PARAMS constant MetalParams &p [[buffer(0)]]
#define INPUT(T) device const T *x [[buffer(1)]]
#define OUTPUT(T) device T *y [[buffer(2)]]
#define WEIGHT(T) device const T *w [[buffer(3)]]
#define GRID uint3 gid [[thread_position_in_grid]]
#define IN_ROW row(p.input, gid.y, gid.z, p)
#define OUT_ROW row(p.output, gid.y, gid.z, p)
#endif
