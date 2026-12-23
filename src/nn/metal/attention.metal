#include "common.h"

kernel void rope(PARAMS, INPUT(float), OUTPUT(float), device const float *pos [[buffer(4)]],
                 device const float *cache [[buffer(5)]], GRID) {
    ulong base = ulong(pos[gid.y]) * p.cacheStride + p.shift;
    uint i = gid.x, step = 1, index = i;
    if (p.rotaryDim) {
        uint j = i % p.headDim;
        if (j >= p.rotaryDim) {
            y[OUT_ROW + i] = x[IN_ROW + i];
            return;
        }
        step = p.rotaryDim / 2;
        if (j >= step) return;
        index = j;
    } else if (i % 2) {
        return;
    }
    float c = cache[base + index], s = cache[base + index + step];
    float a = x[IN_ROW + i], b = x[IN_ROW + i + step];
    y[OUT_ROW + i] = a * c - b * s;
    y[OUT_ROW + i + step] = b * c + a * s;
}

// One SIMD group per query head. The existing attention scratch buffer
// holds the scores, so long contexts do not consume threadgroup memory.
kernel void attention(PARAMS, OUTPUT(float), device const float *pos [[buffer(4)]],
                      device const float *query [[buffer(5)]], device const float *keys [[buffer(6)]],
                      device const float *values [[buffer(7)]], device float *scores [[buffer(8)]], GRID) {
    uint head = gid.x / 32, lane = gid.x % 32;
    uint length = p.bidirectional ? p.batchSize : uint(pos[gid.y]) + 1;
    ulong kv = (head / p.kvMul) * p.headDim;
    ulong q = (ulong(gid.y) * p.heads + head) * p.headDim;
    device float *att = scores + (ulong(gid.y) * p.heads + head) * p.seqLen;
    float peak = -INFINITY;
    for (uint t = lane; t < length; t += 32) {
        float score = 0;
        for (uint i = 0; i < p.headDim; i++)
            score += query[q + i] * keys[kv + ulong(t) * p.kvDim + i];
        score *= rsqrt(float(p.headDim));
        peak = max(peak, score);
        att[t] = score;
    }
    peak = simd_max(peak);
    float sum = 0;
    for (uint t = lane; t < length; t += 32) {
        float v = exp(att[t] - peak);
        att[t] = v;
        sum += v;
    }
    sum = simd_sum(sum);
    for (uint t = lane; t < length; t += 32) att[t] /= sum;
    simdgroup_barrier(mem_flags::mem_device);
    for (uint i = lane; i < p.headDim; i += 32) {
        float result = 0;
        for (uint t = 0; t < length; t++)
            result += att[t] * values[kv + ulong(t) * p.kvDim + i];
        y[OUT_ROW + head * p.headDim + i] = result;
    }
}
