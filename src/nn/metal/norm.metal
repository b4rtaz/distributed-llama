#include "common.h"

kernel void inv_rms(PARAMS, INPUT(float), OUTPUT(float), GRID) {
    uint col = gid.x / 32, lane = gid.x % 32;
    uint width = p.input.width / p.columns;
    float sum = 0;
    for (uint i = lane; i < width; i += 32) {
        float v = x[IN_ROW + col * width + i];
        sum += v * v;
    }
    sum = simd_sum(sum);
    if (!lane) y[OUT_ROW + col] = rsqrt(sum / width + p.epsilon);
}

kernel void rms_norm(PARAMS, INPUT(float), OUTPUT(float), WEIGHT(float),
                     device const float *inv [[buffer(4)]], GRID) {
    uint width = p.input.width / p.columns;
    float r = inv[(gid.y + p.first) * p.rmsStride + gid.x / width];
    y[OUT_ROW + gid.x] = x[IN_ROW + gid.x] * r * (w[gid.x % width] + float(p.zeroCentered));
}

kernel void rms_norm_q80(PARAMS, INPUT(BlockQ80), OUTPUT(float), WEIGHT(float),
                         device const float *inv [[buffer(4)]], GRID) {
    y[OUT_ROW + gid.x] = unpack(x, IN_ROW + gid.x) * inv[gid.y + p.first] * w[gid.x];
}
