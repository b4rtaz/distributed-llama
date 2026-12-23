#include "common.h"

kernel void copy_f32(PARAMS, INPUT(float), OUTPUT(float), GRID) {
    y[OUT_ROW + gid.x] = x[IN_ROW + gid.x];
}

kernel void embedding(PARAMS, INPUT(float), OUTPUT(float), WEIGHT(float), GRID) {
    uint token = uint(x[IN_ROW]);
    if (token < p.firstWeightRow || token >= p.endWeightRow) return;
    y[OUT_ROW + gid.x] = w[ulong(token - p.firstWeightRow) * p.output.width + gid.x];
}

kernel void merge_add(PARAMS, INPUT(float), OUTPUT(float), GRID) {
    float sum = y[OUT_ROW + gid.x];
    for (uint i = gid.x; i < p.input.width; i += p.output.width)
        sum += x[IN_ROW + i];
    y[OUT_ROW + gid.x] = sum;
}

kernel void merge_sum(PARAMS, INPUT(float), OUTPUT(float), GRID) {
    float sum = 0;
    for (uint z = 0; z < p.input.depth; z++)
        sum += x[row(p.input, gid.y, z, p) + gid.x];
    y[OUT_ROW + gid.x] = sum;
}

kernel void silu(PARAMS, OUTPUT(float), GRID) {
    float v = y[OUT_ROW + gid.x];
    y[OUT_ROW + gid.x] = v * sigmoid(v);
}

kernel void gelu(PARAMS, OUTPUT(float), GRID) {
    float v = y[OUT_ROW + gid.x];
    y[OUT_ROW + gid.x] = 0.5f * v * (1 + tanh(0.79788456f * v * (1 + 0.044715f * v * v)));
}

kernel void multiply(PARAMS, INPUT(float), OUTPUT(float), device const float *m [[buffer(4)]], GRID) {
    uint i = (gid.z * p.capacity + gid.y) * p.input.width + gid.x;
    y[OUT_ROW + gid.x] = x[IN_ROW + gid.x] * m[i];
}

kernel void sigmoid_mul(PARAMS, INPUT(float), OUTPUT(float), device const float *m [[buffer(4)]], GRID) {
    uint i = (gid.z * p.capacity + gid.y) * p.input.width + gid.x;
    y[OUT_ROW + gid.x] = x[IN_ROW + gid.x] * sigmoid(m[i]);
}

kernel void scale(PARAMS, INPUT(float), OUTPUT(float), device const float *s [[buffer(4)]], GRID) {
    y[OUT_ROW + gid.x] = x[IN_ROW + gid.x] * s[gid.z * p.capacity + gid.y];
}

// Preserve batch order when multiple rows target the same cache slot.
kernel void shift(PARAMS, INPUT(float), OUTPUT(float), device const float *pos [[buffer(4)]], GRID) {
    for (uint b = 0; b < p.batchSize; b++)
        y[ulong(pos[b]) * p.input.width + gid.x] = x[row(p.input, b, 0, p) + gid.x];
}
