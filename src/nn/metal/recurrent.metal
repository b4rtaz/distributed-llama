#include "common.h"

// Advance tokens sequentially. Channels and state columns are independent.
kernel void causal_conv(PARAMS, INPUT(float), OUTPUT(float), WEIGHT(float),
                        device const float *pos [[buffer(4)]], device float *state [[buffer(5)]], GRID) {
    uint base = gid.x * p.kernelSize;
    for (uint b = 0; b < p.batchSize; b++) {
        uint t = uint(pos[b]);
        if (!t)
            for (uint j = 0; j < p.kernelSize; j++) state[base + j] = 0;
        state[base + t % p.kernelSize] = x[row(p.input, b, 0, p) + gid.x];
        float v = 0;
        for (uint j = 0; j < p.kernelSize; j++)
            v += w[base + j] * state[base + (t + 1 + j) % p.kernelSize];
        y[row(p.output, b, 0, p) + gid.x] = p.applySilu ? v * sigmoid(v) : v;
    }
}

kernel void gated_delta(PARAMS, INPUT(float), OUTPUT(float), WEIGHT(float),
                        device const float *pos [[buffer(4)]], device float *state [[buffer(5)]],
                        device const float *key [[buffer(6)]], device const float *value [[buffer(7)]],
                        device const float *a [[buffer(8)]], device const float *b [[buffer(9)]], GRID) {
    uint h = gid.x / p.valueDim;
    uint keyOffset = (h / (p.valueHeads / p.keyHeads)) * p.headDim;
    device float *column = state + ulong(h) * p.headDim * p.valueDim + gid.x % p.valueDim;
    for (uint t = 0; t < p.batchSize; t++) {
        device const float *q = x + row(p.input, t, 0, p) + keyOffset;
        device const float *k = key + t * p.keyHeads * p.headDim + keyOffset;
        uint j = t * p.valueHeads + h;
        float z = a[j] + w[p.valueHeads + h];
        float decay = exp(-exp(w[h]) * (max(z, 0.0f) + log(1.0f + exp(-abs(z)))));
        float qq = 0, kk = 0, memory = 0;
        for (uint i = 0; i < p.headDim; i++) {
            qq += q[i] * q[i];
            kk += k[i] * k[i];
        }
        float qs = rsqrt(float(p.headDim)) * rsqrt(qq + 1e-6f);
        float ks = rsqrt(kk + 1e-6f);
        for (uint i = 0; i < p.headDim; i++) {
            uint r = i * p.valueDim;
            column[r] = pos[t] == 0 ? 0 : column[r] * decay;
            memory += column[r] * (k[i] * ks);
        }
        float delta = (value[t * p.output.width + gid.x] - memory) * sigmoid(b[j]);
        float result = 0;
        for (uint i = 0; i < p.headDim; i++) {
            uint r = i * p.valueDim;
            column[r] += (k[i] * ks) * delta;
            result += column[r] * (q[i] * qs);
        }
        y[row(p.output, t, 0, p) + gid.x] = result;
    }
}
