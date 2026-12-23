#include "common.h"

kernel void softmax(PARAMS, OUTPUT(float), GRID) {
    float peak = -INFINITY;
    for (uint i = gid.x; i < p.output.width; i += 32)
        peak = max(peak, y[OUT_ROW + i]);
    peak = simd_max(peak);
    float sum = 0;
    for (uint i = gid.x; i < p.output.width; i += 32) {
        float v = exp(y[OUT_ROW + i] - peak);
        y[OUT_ROW + i] = v;
        sum += v;
    }
    sum = simd_sum(sum);
    for (uint i = gid.x; i < p.output.width; i += 32)
        y[OUT_ROW + i] /= sum;
}

kernel void moe_gate(PARAMS, INPUT(float), OUTPUT(float), device float *indexes [[buffer(4)]], GRID) {
    // Select in descending order, using the lower expert index for ties.
    float previous = INFINITY, sum = 0;
    uint last = 0;
    for (uint k = 0; k < p.k; k++) {
        float best = -INFINITY;
        uint index = 0;
        for (uint i = 0; i < p.input.width; i++) {
            float v = x[IN_ROW + i];
            if (v > best && (!k || v < previous || (v == previous && i > last))) {
                best = v;
                index = i;
            }
        }
        indexes[gid.y * p.k + k] = float(index);
        y[row(p.output, gid.y, k, p)] = best;
        sum += best;
        previous = best;
        last = index;
    }
    if (p.normalize)
        for (uint k = 0; k < p.k; k++) y[row(p.output, gid.y, k, p)] /= sum;
}
