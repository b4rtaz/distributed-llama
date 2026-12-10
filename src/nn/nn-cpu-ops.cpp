#include <cmath>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <stdexcept>
#if defined(__ARM_NEON)
    #include <arm_neon.h>
#elif defined(__AVX2__) || defined(__AVX512F__)
    #include <immintrin.h>
#endif
#include "nn-cpu-ops.hpp"
#include "nn-quants.hpp"
#include "llamafile/sgemm.hpp"

#define DEBUG_OP_INPUT_OUTPUT false

#if DEBUG_OP_INPUT_OUTPUT
    #define DEBUG_VECTOR(context, suffix, v) \
        if (threadIndex == 0) { \
            printf("%20s.%6s: ", context->name, suffix); \
            for (int k = 0; k < 12; k++) printf("%f ", v[k]); \
            printf("\n"); \
        }

    #define DEBUG_SCALAR(context, suffix, scalar) \
        if (threadIndex == 0) \
            printf("%20s.%6s: %f\n", context->name, suffix, scalar);
#else
    #define DEBUG_VECTOR(context, suffix, vec)
    #define DEBUG_SCALAR(context, suffix, scalar)
#endif

#if defined(__ARM_NEON)
static inline float32x4_t expf_neon(float32x4_t x) {
    const float32x4_t minimum = vdupq_n_f32(-87.33654475f);
    const float32x4_t maximum = vdupq_n_f32(88.0f);
    const float32x4_t invLn2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2High = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2Low = vdupq_n_f32(-2.12194440e-4f);

    x = vmaxq_f32(minimum, vminq_f32(maximum, x));
    const float32x4_t z = vfmaq_f32(vdupq_n_f32(0.5f), x, invLn2);
    int32x4_t exponent = vcvtq_s32_f32(z);
    const float32x4_t truncated = vcvtq_f32_s32(exponent);
    exponent = vaddq_s32(exponent, vreinterpretq_s32_u32(vcltq_f32(z, truncated)));
    const float32x4_t exponentF32 = vcvtq_f32_s32(exponent);

    float32x4_t reduced = vfmsq_f32(x, exponentF32, ln2High);
    reduced = vfmsq_f32(reduced, exponentF32, ln2Low);

    float32x4_t polynomial = vdupq_n_f32(1.0f / 5040.0f);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(0.5f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f), polynomial, reduced);
    polynomial = vfmaq_f32(vdupq_n_f32(1.0f), polynomial, reduced);

    const int32x4_t scaleBits = vshlq_n_s32(
        vaddq_s32(exponent, vdupq_n_s32(127)), 23);
    return vmulq_f32(polynomial, vreinterpretq_f32_s32(scaleBits));
}

static inline float32x4_t tanh_neon(float32x4_t x) {
    const uint32x4_t negative = vcltq_f32(x, vdupq_n_f32(0.0f));
    const float32x4_t absolute = vabsq_f32(x);
    const float32x4_t exponential = expf_neon(vmulq_n_f32(absolute, -2.0f));
    const float32x4_t numerator = vsubq_f32(vdupq_n_f32(1.0f), exponential);
    const float32x4_t denominator = vaddq_f32(vdupq_n_f32(1.0f), exponential);
    float32x4_t reciprocal = vrecpeq_f32(denominator);
    reciprocal = vmulq_f32(reciprocal, vrecpsq_f32(denominator, reciprocal));
    reciprocal = vmulq_f32(reciprocal, vrecpsq_f32(denominator, reciprocal));
    const float32x4_t result = vmulq_f32(numerator, reciprocal);
    return vbslq_f32(negative, vnegq_f32(result), result);
}
#endif

#if defined(__AVX2__)
static inline float horizontalSum_avx2(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline int32_t horizontalSumI32_avx2(const __m256i values) {
    __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(values), _mm256_extracti128_si256(values, 1));
    sums = _mm_add_epi32(sums, _mm_shuffle_epi32(sums, _MM_SHUFFLE(1, 0, 3, 2)));
    sums = _mm_add_epi32(sums, _mm_shuffle_epi32(sums, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sums);
}

static inline float horizontalMax_avx2(__m256 v) {
    __m128 v_low = _mm256_castps256_ps128(v);
    __m128 v_high = _mm256_extractf128_ps(v, 1);
    __m128 max128 = _mm_max_ps(v_low, v_high);
    __m128 max64 = _mm_max_ps(max128, _mm_movehl_ps(max128, max128));
    __m128 max32 = _mm_max_ss(max64, _mm_shuffle_ps(max64, max64, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(max32);
}

static inline __m256 expf_avx2(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));

    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 c0 = _mm256_set1_ps(1.0f);
    const __m256 c1 = _mm256_set1_ps(0.6931471805599453f);
    const __m256 c2 = _mm256_set1_ps(0.2402265069591007f);
    const __m256 c3 = _mm256_set1_ps(0.05550410866482158f);
    const __m256 c4 = _mm256_set1_ps(0.009618129107628477f);
    __m256 y = _mm256_mul_ps(x, log2e);
    __m256i n = _mm256_cvtps_epi32(y);
    __m256 n_float = _mm256_cvtepi32_ps(n);
    __m256 f = _mm256_sub_ps(y, n_float);
    __m256 p = c4;
    p = _mm256_fmadd_ps(p, f, c3);
    p = _mm256_fmadd_ps(p, f, c2);
    p = _mm256_fmadd_ps(p, f, c1);
    p = _mm256_fmadd_ps(p, f, c0);
    __m256i exponent = _mm256_add_epi32(n, _mm256_set1_epi32(127));
    exponent = _mm256_slli_epi32(exponent, 23);
    __m256 two_n = _mm256_castsi256_ps(exponent);
    return _mm256_mul_ps(p, two_n);
}

static inline __m256 tanhExp_avx2(__m256 x) {
    const __m256 minimum = _mm256_set1_ps(-87.33654475f);
    const __m256 maximum = _mm256_set1_ps(88.0f);
    const __m256 invLn2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2High = _mm256_set1_ps(0.693359375f);
    const __m256 ln2Low = _mm256_set1_ps(-2.12194440e-4f);

    x = _mm256_max_ps(minimum, _mm256_min_ps(maximum, x));
    const __m256 z = _mm256_fmadd_ps(x, invLn2, _mm256_set1_ps(0.5f));
    __m256i exponent = _mm256_cvttps_epi32(z);
    const __m256 truncated = _mm256_cvtepi32_ps(exponent);
    exponent = _mm256_add_epi32(exponent,
        _mm256_castps_si256(_mm256_cmp_ps(z, truncated, _CMP_LT_OQ)));
    const __m256 exponentF32 = _mm256_cvtepi32_ps(exponent);

    __m256 reduced = _mm256_fnmadd_ps(exponentF32, ln2High, x);
    reduced = _mm256_fnmadd_ps(exponentF32, ln2Low, reduced);

    __m256 polynomial = _mm256_set1_ps(1.0f / 5040.0f);
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f / 720.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f / 120.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f / 24.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f / 6.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(0.5f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f));
    polynomial = _mm256_fmadd_ps(polynomial, reduced, _mm256_set1_ps(1.0f));

    const __m256i scaleBits = _mm256_slli_epi32(
        _mm256_add_epi32(exponent, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(polynomial, _mm256_castsi256_ps(scaleBits));
}

static inline __m256 tanh_avx2(__m256 x) {
    const __m256 negative = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    const __m256 absolute = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 exponential = tanhExp_avx2(
        _mm256_mul_ps(absolute, _mm256_set1_ps(-2.0f)));
    const __m256 numerator = _mm256_sub_ps(_mm256_set1_ps(1.0f), exponential);
    const __m256 denominator = _mm256_add_ps(_mm256_set1_ps(1.0f), exponential);
    __m256 reciprocal = _mm256_rcp_ps(denominator);
    reciprocal = _mm256_mul_ps(reciprocal,
        _mm256_fnmadd_ps(denominator, reciprocal, _mm256_set1_ps(2.0f)));
    reciprocal = _mm256_mul_ps(reciprocal,
        _mm256_fnmadd_ps(denominator, reciprocal, _mm256_set1_ps(2.0f)));
    const __m256 result = _mm256_mul_ps(numerator, reciprocal);
    return _mm256_blendv_ps(result, _mm256_sub_ps(_mm256_setzero_ps(), result), negative);
}
#endif

static float invRms_F32(const float *x, const unsigned int size, const float epsilon) {
    float sum;
#if defined(__ARM_NEON)
    assert(size % 4 == 0);
    float32x4_t fsq;
    float32x4_t fs = vmovq_n_f32(0);
    for (unsigned int j = 0; j < size; j += 4) {
        fsq = vld1q_f32(&x[j]);
        fs = vmlaq_f32(fs, fsq, fsq);
    }
    sum = vaddvq_f32(fs);
#elif defined(__AVX2__)
    assert(size % 8 == 0);
    __m256 a;
    __m256 u = _mm256_set1_ps(0.0f);
    for (unsigned int j = 0; j < size; j += 8) {
        a = _mm256_loadu_ps(&x[j]);
        u = _mm256_fmadd_ps(a, a, u);
    }
    sum = horizontalSum_avx2(u);
#else
    sum = 0;
    for (unsigned int j = 0; j < size; j++) {
        sum += x[j] * x[j];
    }
#endif
    sum /= size;
    sum += epsilon;
    return 1.0f / sqrtf(sum);
}

static void rmsNorm_F32(float *output, const float *x, const float invRms, const float *w, const NnUint size, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    unsigned int i = start;
#if defined(__ARM_NEON)
    const unsigned int count = end - start;
    const unsigned int neonEnd = end - (count % 4);
    float32x4_t fw;
    float32x4_t fx;
    float32x4_t fss = vmovq_n_f32(invRms);
    for (; i < neonEnd; i += 4) {
        fw = vld1q_f32(&w[i]);
        fx = vld1q_f32(&x[i]);
        fx = vmulq_f32(fx, fw);
        fx = vmulq_f32(fx, fss);
        vst1q_f32(&output[i], fx);
    }
#elif defined(__AVX2__)
    const unsigned int count = end - start;
    const unsigned int avxEnd = end - (count % 8);
    const __m256 invRmsVec = _mm256_set1_ps(invRms);
    for (; i < avxEnd; i += 8) {
        __m256 xVec = _mm256_loadu_ps(&x[i]);
        __m256 wVec = _mm256_loadu_ps(&w[i]);
        __m256 scaledX = _mm256_mul_ps(xVec, invRmsVec);
        __m256 result = _mm256_mul_ps(scaledX, wVec);
        _mm256_storeu_ps(output + i, result);
    }
#endif
    for (; i < end; i++)
        output[i] = w[i] * (invRms * x[i]);
}

static void rmsNormZeroCentered_F32(
    float *output, const float *x, const float invRms, const float *w,
    const NnUint size, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    for (NnUint i = start; i < end; i++)
        output[i] = (1.0f + w[i]) * (invRms * x[i]);
}

static inline float sigmoid_F32(float x) {
    if (x >= 0.0f)
        return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

static inline float softplus_F32(float x) {
    return std::max(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

static void sigmoidMul_F32(
    float *output, const float *input, const float *multiplier, NnUint size,
    NnUint nThreads, NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    for (NnUint i = start; i < end; i++)
        output[i] = input[i] * sigmoid_F32(multiplier[i]);
}

static void partialRope_F32(
    float *output, const float *input, const float *positionCache,
    NnUint nHeads, NnUint headDim, NnUint rotaryDim,
    NnUint nThreads, NnUint threadIndex) {
    assert(rotaryDim > 0u && rotaryDim <= headDim && rotaryDim % 2u == 0u);
    const NnUint rotaryHalf = rotaryDim / 2u;
    SPLIT_THREADS(headStart, headEnd, nHeads, nThreads, threadIndex);
    for (NnUint head = headStart; head < headEnd; head++) {
        const NnUint offset = head * headDim;
        for (NnUint i = 0u; i < rotaryHalf; i++) {
            const float x0 = input[offset + i];
            const float x1 = input[offset + rotaryHalf + i];
            const float cosine = positionCache[i];
            const float sine = positionCache[rotaryHalf + i];
            output[offset + i] = x0 * cosine - x1 * sine;
            output[offset + rotaryHalf + i] = x1 * cosine + x0 * sine;
        }
        if (output != input) {
            for (NnUint i = rotaryDim; i < headDim; i++)
                output[offset + i] = input[offset + i];
        }
    }
}

static void causalConv1d_F32(
    float *output, const float *input, float *state, const float *weight,
    NnUint nChannels, NnUint kernelSize, NnUint position, bool applySilu,
    NnUint nThreads, NnUint threadIndex) {
    assert(kernelSize > 0u);
    SPLIT_THREADS(channelStart, channelEnd, nChannels, nThreads, threadIndex);
    for (NnUint channel = channelStart; channel < channelEnd; channel++) {
        float *channelState = &state[channel * kernelSize];
        const float *channelWeight = &weight[channel * kernelSize];
        if (position == 0u)
            std::memset(channelState, 0, kernelSize * sizeof(float));
        channelState[position % kernelSize] = input[channel];

        float value = 0.0f;
        for (NnUint kernelIndex = 0u; kernelIndex < kernelSize; kernelIndex++) {
            const NnUint stateIndex = (position + 1u + kernelIndex) % kernelSize;
            value += channelWeight[kernelIndex] * channelState[stateIndex];
        }
        output[channel] = applySilu ? value * sigmoid_F32(value) : value;
    }
}

static void gatedDeltaNet_F32(
    float *output, const float *query, const float *key, const float *value,
    const float *a, const float *b, float *state,
    const float *aLog, const float *dtBias,
    NnUint nKeyHeads, NnUint nValueHeads, NnUint keyHeadDim, NnUint valueHeadDim,
    bool resetState, NnUint nThreads, NnUint threadIndex) {
    assert(nKeyHeads > 0u && nValueHeads >= nKeyHeads);
    assert(nValueHeads % nKeyHeads == 0u);
    const NnUint keyRepeat = nValueHeads / nKeyHeads;
    const float queryScale = 1.0f / sqrtf((float)keyHeadDim);
    SPLIT_THREADS(headStart, headEnd, nValueHeads, nThreads, threadIndex);

    for (NnUint valueHead = headStart; valueHead < headEnd; valueHead++) {
        const NnUint keyHead = valueHead / keyRepeat;
        const float *q = &query[keyHead * keyHeadDim];
        const float *k = &key[keyHead * keyHeadDim];
        const float *v = &value[valueHead * valueHeadDim];
        float *headState = &state[valueHead * keyHeadDim * valueHeadDim];
        float *headOutput = &output[valueHead * valueHeadDim];

        if (resetState)
            std::memset(headState, 0, keyHeadDim * valueHeadDim * sizeof(float));

        float qSquared = 0.0f;
        float kSquared = 0.0f;
        for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++) {
            qSquared += q[keyIndex] * q[keyIndex];
            kSquared += k[keyIndex] * k[keyIndex];
        }
        const float qScale = queryScale / sqrtf(qSquared + 1e-6f);
        const float kScale = 1.0f / sqrtf(kSquared + 1e-6f);
        const float beta = sigmoid_F32(b[valueHead]);
        const float g = -expf(aLog[valueHead]) * softplus_F32(a[valueHead] + dtBias[valueHead]);
        const float decay = expf(g);

        for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++) {
            float *stateRow = &headState[keyIndex * valueHeadDim];
            for (NnUint valueIndex = 0u; valueIndex < valueHeadDim; valueIndex++)
                stateRow[valueIndex] *= decay;
        }

        for (NnUint valueIndex = 0u; valueIndex < valueHeadDim; valueIndex++) {
            float memoryValue = 0.0f;
            for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++)
                memoryValue += headState[keyIndex * valueHeadDim + valueIndex] * (k[keyIndex] * kScale);
            const float delta = (v[valueIndex] - memoryValue) * beta;
            for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++)
                headState[keyIndex * valueHeadDim + valueIndex] += (k[keyIndex] * kScale) * delta;
        }

        for (NnUint valueIndex = 0u; valueIndex < valueHeadDim; valueIndex++) {
            float result = 0.0f;
            for (NnUint keyIndex = 0u; keyIndex < keyHeadDim; keyIndex++)
                result += headState[keyIndex * valueHeadDim + valueIndex] * (q[keyIndex] * qScale);
            headOutput[valueIndex] = result;
        }
    }
}

static void rmsNorm_Q80_F32_F32(float *output, const NnBlockQ80 *x, const float invRms, const float *w, const NnUint size, const NnUint nThreads, const NnUint threadIndex) {
    assert(size % Q80_BLOCK_SIZE == 0);
    const NnUint nBlocks = size / Q80_BLOCK_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

    for (NnUint i = start; i < end; i++) {
        float d = CONVERT_F16_TO_F32(x[i].d);
        for (NnUint j = 0; j < Q80_BLOCK_SIZE; j++) {
            NnUint k = i * Q80_BLOCK_SIZE + j;
            output[k] = w[k] * (invRms * d * x[i].qs[j]);
        }
    }
}

static void matmul_F32_F32_F32(float *output, const float *x, const float *w, const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, d, nThreads, threadIndex);
    unsigned int i, j;
#if defined(__ARM_NEON)
    assert(n % 4 == 0);
    float32x4_t q;
    float32x4_t p;
    float32x4_t z;
    for (i = start; i < end; i++) {
        z = vmovq_n_f32(0);
        for (j = 0; j < n; j += 4) {
            q = vld1q_f32(&x[j]);
            p = vld1q_f32(&w[i * n + j]);
            z = vfmaq_f32(z, q, p);
        }
        output[i] = vaddvq_f32(z);
    }
#elif defined(__AVX2__)
    assert(n % 8 == 0);
    __m256 a0, b0, u;
    for (i = start; i < end; i++) {
        u = _mm256_set1_ps(0.0f);
        for (j = 0; j < n; j += 8) {
            a0 = _mm256_loadu_ps(&x[j]);
            b0 = _mm256_loadu_ps(&w[i * n + j]);
            u = _mm256_fmadd_ps(a0, b0, u);
        }
        output[i] = horizontalSum_avx2(u);
    }
#else
    for (i = start; i < end; i++) {
        float val = 0.0f;
        for (j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        output[i] = val;
    }
#endif
}

static void matmul_Q80_Q40_F32(float *output, const NnBlockQ80 *x, const NnBlockQ40 *w, const NnUint n, const NnUint d, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, d, nThreads, threadIndex);
    assert(n % Q40_BLOCK_SIZE == 0);
    const unsigned int nBlocks = n / Q40_BLOCK_SIZE;

#if defined(__ARM_NEON)
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(0x8);

    for (unsigned int di = start; di < end; di++) {
        float32x4_t sumv0 = vmovq_n_f32(0.0f);
        float32x4_t sumv1 = vmovq_n_f32(0.0f);
        float32x4_t sumv2 = vmovq_n_f32(0.0f);
        float32x4_t sumv3 = vmovq_n_f32(0.0f);

        unsigned int j = 0;
        
#if defined(__ARM_FEATURE_DOTPROD)
        for (; j + 3 < nBlocks; j += 4) {
            __builtin_prefetch(&w[di * nBlocks + j + 4]);
            __builtin_prefetch(&x[j + 4]);

            const NnBlockQ40 *w0 = &w[di * nBlocks + j];
            const NnBlockQ40 *w1 = &w[di * nBlocks + j + 1];
            const NnBlockQ40 *w2 = &w[di * nBlocks + j + 2];
            const NnBlockQ40 *w3 = &w[di * nBlocks + j + 3];

            const NnBlockQ80 *x0 = &x[j];
            const NnBlockQ80 *x1 = &x[j + 1];
            const NnBlockQ80 *x2 = &x[j + 2];
            const NnBlockQ80 *x3 = &x[j + 3];

            int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(w0->qs), m4b)), s8b);
            int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(w0->qs), 4)), s8b);
            int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(w1->qs), m4b)), s8b);
            int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(w1->qs), 4)), s8b);
            int8x16_t w2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(w2->qs), m4b)), s8b);
            int8x16_t w2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(w2->qs), 4)), s8b);
            int8x16_t w3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vld1q_u8(w3->qs), m4b)), s8b);
            int8x16_t w3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vld1q_u8(w3->qs), 4)), s8b);

            const int8x16_t x0l = vld1q_s8(x0->qs);
            const int8x16_t x0h = vld1q_s8(x0->qs + 16);
            const int8x16_t x1l = vld1q_s8(x1->qs);
            const int8x16_t x1h = vld1q_s8(x1->qs + 16);
            const int8x16_t x2l = vld1q_s8(x2->qs);
            const int8x16_t x2h = vld1q_s8(x2->qs + 16);
            const int8x16_t x3l = vld1q_s8(x3->qs);
            const int8x16_t x3h = vld1q_s8(x3->qs + 16);

            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, x0l), w0h, x0h);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, x1l), w1h, x1h);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, x2l), w2h, x2h);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, x3l), w3h, x3h);

            sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p0), CONVERT_F16_TO_F32(w0->d) * CONVERT_F16_TO_F32(x0->d));
            sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(p1), CONVERT_F16_TO_F32(w1->d) * CONVERT_F16_TO_F32(x1->d));
            sumv2 = vmlaq_n_f32(sumv2, vcvtq_f32_s32(p2), CONVERT_F16_TO_F32(w2->d) * CONVERT_F16_TO_F32(x2->d));
            sumv3 = vmlaq_n_f32(sumv3, vcvtq_f32_s32(p3), CONVERT_F16_TO_F32(w3->d) * CONVERT_F16_TO_F32(x3->d));
        }
#else
        for (; j + 1 < nBlocks; j += 2) {
            const NnBlockQ40 *w0 = &w[di * nBlocks + j];
            const NnBlockQ40 *w1 = &w[di * nBlocks + j + 1];
            const NnBlockQ80 *x0 = &x[j];
            const NnBlockQ80 *x1 = &x[j + 1];

            const uint8x16_t w0qs = vld1q_u8(w0->qs);
            const uint8x16_t w1qs = vld1q_u8(w1->qs);
            
            int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(w0qs, m4b)), s8b);
            int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(w0qs, 4)), s8b);
            int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(w1qs, m4b)), s8b);
            int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(w1qs, 4)), s8b);

            const int8x16_t x0l = vld1q_s8(x0->qs);
            const int8x16_t x0h = vld1q_s8(x0->qs + 16);
            const int8x16_t x1l = vld1q_s8(x1->qs);
            const int8x16_t x1h = vld1q_s8(x1->qs + 16);

            const int16x8_t pl0l = vmull_s8(vget_low_s8(w0l), vget_low_s8(x0l));
            const int16x8_t pl0h = vmull_s8(vget_high_s8(w0l), vget_high_s8(x0l));
            const int16x8_t ph0l = vmull_s8(vget_low_s8(w0h), vget_low_s8(x0h));
            const int16x8_t ph0h = vmull_s8(vget_high_s8(w0h), vget_high_s8(x0h));
            
            const int16x8_t pl1l = vmull_s8(vget_low_s8(w1l), vget_low_s8(x1l));
            const int16x8_t pl1h = vmull_s8(vget_high_s8(w1l), vget_high_s8(x1l));
            const int16x8_t ph1l = vmull_s8(vget_low_s8(w1h), vget_low_s8(x1h));
            const int16x8_t ph1h = vmull_s8(vget_high_s8(w1h), vget_high_s8(x1h));

            const int32x4_t pl0 = vaddq_s32(vpaddlq_s16(pl0l), vpaddlq_s16(pl0h));
            const int32x4_t ph0 = vaddq_s32(vpaddlq_s16(ph0l), vpaddlq_s16(ph0h));
            const int32x4_t pl1 = vaddq_s32(vpaddlq_s16(pl1l), vpaddlq_s16(pl1h));
            const int32x4_t ph1 = vaddq_s32(vpaddlq_s16(ph1l), vpaddlq_s16(ph1h));

            sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(vaddq_s32(pl0, ph0)), CONVERT_F16_TO_F32(w0->d) * CONVERT_F16_TO_F32(x0->d));
            sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(vaddq_s32(pl1, ph1)), CONVERT_F16_TO_F32(w1->d) * CONVERT_F16_TO_F32(x1->d));
        }
#endif

        for (; j < nBlocks; j++) {
            const NnBlockQ40 *wb = &w[di * nBlocks + j];
            const NnBlockQ80 *xb = &x[j];

            const uint8x16_t wqs = vld1q_u8(wb->qs);
            const int8x16_t wl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(wqs, m4b)), s8b);
            const int8x16_t wh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(wqs, 4)), s8b);

            const int8x16_t xl = vld1q_s8(xb->qs);
            const int8x16_t xh = vld1q_s8(xb->qs + 16);

#if defined(__ARM_FEATURE_DOTPROD)
            const int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl, xl), wh, xh);
#else
            const int16x8_t pll = vmull_s8(vget_low_s8(wl), vget_low_s8(xl));
            const int16x8_t plh = vmull_s8(vget_high_s8(wl), vget_high_s8(xl));
            const int16x8_t phl = vmull_s8(vget_low_s8(wh), vget_low_s8(xh));
            const int16x8_t phh = vmull_s8(vget_high_s8(wh), vget_high_s8(xh));
            
            const int32x4_t pl = vaddq_s32(vpaddlq_s16(pll), vpaddlq_s16(plh));
            const int32x4_t ph = vaddq_s32(vpaddlq_s16(phl), vpaddlq_s16(phh));
            const int32x4_t p = vaddq_s32(pl, ph);
#endif
            const float s = CONVERT_F16_TO_F32(wb->d) * CONVERT_F16_TO_F32(xb->d);
            sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(p), s);
        }

        output[di] = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + vaddvq_f32(sumv2) + vaddvq_f32(sumv3);
    }
#elif defined(__AVX2__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
    constexpr NnUint tileRows = 4;
    const __m256i nibbleMask = _mm256_set1_epi8(0x0F);
    const __m256i weightZeroPoint = _mm256_set1_epi8(8);
    const __m256i zero = _mm256_setzero_si256();
    const auto computeTile = [&](NnUint firstRow, NnUint rows) {
        float sums[tileRows] = {};
        for (NnUint j = 0; j < nBlocks; ++j) {
            const __m256i activations = _mm256_loadu_si256((const __m256i *)x[j].qs);
            // Subtract the Q40 zero point once for all rows sharing these activations.
            const __m256i bias = _mm256_sub_epi32(zero, _mm256_dpbusd_epi32(zero, weightZeroPoint, activations));
            const float inputScale = CONVERT_F16_TO_F32(x[j].d);
            __m256i dots[tileRows];
            float scales[tileRows];
            for (NnUint row = 0; row < rows; ++row) {
                const NnBlockQ40 &weight = w[static_cast<NnSize>(firstRow + row) * nBlocks + j];
                const __m128i packed = _mm_loadu_si128((const __m128i *)weight.qs);
                const __m256i nibbles = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
                dots[row] = _mm256_dpbusd_epi32(bias, _mm256_and_si256(nibbles, nibbleMask), activations);
                scales[row] = CONVERT_F16_TO_F32(weight.d) * inputScale;
            }
            if (rows == tileRows) {
                // Each 128-bit half now reduces to one subtotal for each of the four rows.
                const __m256i pairs01 = _mm256_hadd_epi32(dots[0], dots[1]);
                const __m256i pairs23 = _mm256_hadd_epi32(dots[2], dots[3]);
                const __m256i halves = _mm256_hadd_epi32(pairs01, pairs23);
                const __m128i totals = _mm_add_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
                int32_t blockSums[tileRows];
                _mm_storeu_si128((__m128i *)blockSums, totals);
                for (NnUint row = 0; row < tileRows; ++row)
                    sums[row] += blockSums[row] * scales[row];
            } else {
                sums[0] += horizontalSumI32_avx2(dots[0]) * scales[0];
            }
        }
        for (NnUint row = 0; row < rows; ++row)
            output[firstRow + row] = sums[row];
    };

    NnUint row = start;
    for (; end - row >= tileRows; row += tileRows)
        computeTile(row, tileRows);
    for (; row < end; ++row)
        computeTile(row, 1);
#elif defined(__AVX2__)
    const __m128i nibbleMask = _mm_set1_epi8(0x0F);
    const __m128i weightZeroPoint = _mm_set1_epi8(8);
    for (NnUint i = start; i < end; i++) {
        float sum = 0.0f;
        for (NnUint j = 0; j < nBlocks; j++) {
            const NnBlockQ40 *wb = &w[static_cast<NnSize>(i) * nBlocks + j];
            const NnBlockQ80 *xb = &x[j];
            const float s = CONVERT_F16_TO_F32(wb->d) * CONVERT_F16_TO_F32(xb->d);

            const __m128i packed = _mm_loadu_si128((const __m128i *)wb->qs);
            const __m128i lo = _mm_sub_epi8(_mm_and_si128(packed, nibbleMask), weightZeroPoint);
            const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), nibbleMask), weightZeroPoint);
            const __m256i xLo = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)xb->qs));
            const __m256i xHi = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb->qs + Q80_BLOCK_SIZE / 2)));

            const __m256i pairsLo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(lo), xLo);
            const __m256i pairsHi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(hi), xHi);
            const int32_t blockSum = horizontalSumI32_avx2(_mm256_add_epi32(pairsLo, pairsHi));
            sum += blockSum * s;
        }
        output[i] = sum;
    }
#else
    for (NnUint i = start; i < end; i++) {
        float sum = 0.0;
        for (NnUint j = 0; j < nBlocks; j++) {
            const NnBlockQ40 *wb = &w[i * nBlocks + j];
            const NnBlockQ80 *xb = &x[j];
            const float s = CONVERT_F16_TO_F32(wb->d) * CONVERT_F16_TO_F32(xb->d);
            for (NnUint k = 0; k < Q40_BLOCK_SIZE / 2; k++) {
                const int w0 = (wb->qs[k] & 0x0F) - 8;
                const int w1 = (wb->qs[k] >> 4) - 8;
                const int i1 = xb->qs[k];
                const int i2 = xb->qs[k + Q80_BLOCK_SIZE / 2];
                sum += (w0 * i1 + w1 * i2) * s;
            }
        }
        output[i] = sum;
    }
#endif
}

#define SQRT_2_OVER_PI 0.79788456080286535587989211986876f
#define GELU_COEF_A 0.044715f

static void gelu_F32(float *output, const unsigned int n, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, n, nThreads, threadIndex);
    unsigned int i = start;
#if defined(__ARM_NEON)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4u <= end; i += 4u) {
        const float32x4_t x = vld1q_f32(output + i);
        const float32x4_t x2 = vmulq_f32(x, x);
        const float32x4_t inner = vfmaq_n_f32(one, x2, GELU_COEF_A);
        const float32x4_t argument = vmulq_n_f32(vmulq_f32(x, inner), SQRT_2_OVER_PI);
        const float32x4_t result = vmulq_n_f32(
            vmulq_f32(x, vaddq_f32(one, tanh_neon(argument))), 0.5f);
        vst1q_f32(output + i, result);
    }
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 8u <= end; i += 8u) {
        const __m256 x = _mm256_loadu_ps(output + i);
        const __m256 x2 = _mm256_mul_ps(x, x);
        const __m256 inner = _mm256_fmadd_ps(x2, _mm256_set1_ps(GELU_COEF_A), one);
        const __m256 argument = _mm256_mul_ps(
            _mm256_mul_ps(x, inner), _mm256_set1_ps(SQRT_2_OVER_PI));
        const __m256 result = _mm256_mul_ps(
            _mm256_mul_ps(x, _mm256_add_ps(one, tanh_avx2(argument))),
            _mm256_set1_ps(0.5f));
        _mm256_storeu_ps(output + i, result);
    }
#endif
    for (; i < end; i++) {
        float x = output[i];
        output[i] = 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
    }
}

static void silu_F32(float *output, const unsigned int n, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, n, nThreads, threadIndex);
    unsigned int i = start;
#if defined(__ARM_NEON)
    const unsigned int count = end - start;
    const unsigned int neonEnd = end - (count % 4);

    for (; i < neonEnd; i += 4) {
        float32x4_t x = vld1q_f32(&output[i]);
        float32x4_t neg_x = vnegq_f32(x);
        float32x4_t exp_negx = expf_neon(neg_x);
        float32x4_t denominator = vaddq_f32(exp_negx, vdupq_n_f32(1.0f));

        float32x4_t recip = vrecpeq_f32(denominator);
        recip = vmulq_f32(recip, vsubq_f32(vdupq_n_f32(2.0f), vmulq_f32(denominator, recip)));

        float32x4_t result = vmulq_f32(x, recip);
        vst1q_f32(output + i, result);
    }
#elif defined(__AVX2__)
    const unsigned int count = end - start;
    const unsigned int avxEnd = end - (count % 8);

    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i < avxEnd; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(output + i);
        __m256 neg_x = _mm256_sub_ps(zero, x_vec);
        __m256 exp_negx = expf_avx2(neg_x);
        __m256 denominator = _mm256_add_ps(ones, exp_negx);
        __m256 result = _mm256_div_ps(x_vec, denominator);
        _mm256_storeu_ps(output + i, result);
    }
#endif
    for (; i < end; i++) {
        float x = output[i];
        output[i] = x / (1.0f + expf(-x));
    }
}

static void add_F32(float *output, const float *x, const unsigned int n, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, n, nThreads, threadIndex);
    for (unsigned int i = start; i < end; i++) {
        output[i] += x[i];
    }
}

static void add_Q80_F32(float *y, const NnBlockQ80 *x, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    const NnUint nBlocks = n / Q80_BLOCK_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);

#if defined(__ARM_NEON)
    for (unsigned int i = start; i < end; i++) {
        const NnBlockQ80 *xi = &x[i];
        const float xid = CONVERT_F16_TO_F32(xi->d);
        float *y_base = y + i * Q80_BLOCK_SIZE;
        const int8_t *qs = xi->qs;

        for (unsigned int j = 0; j < Q80_BLOCK_SIZE; j += 16) {
            // Load 16x 8-bit quantized values
            const int8x16_t q8 = vld1q_s8(qs + j);
            
            // Split into 8-bit high/low components
            const int8x8_t q8_low = vget_low_s8(q8);
            const int8x8_t q8_high = vget_high_s8(q8);
            
            // Sign extend to 16-bit
            const int16x8_t q16_low = vmovl_s8(q8_low);
            const int16x8_t q16_high = vmovl_s8(q8_high);
            
            // Sign extend to 32-bit and convert to float
            const float32x4_t qf_ll = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_low)));
            const float32x4_t qf_lh = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_low)));
            const float32x4_t qf_hl = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_high)));
            const float32x4_t qf_hh = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_high)));
            
            // Multiply by scale factor
            const float32x4_t sf_ll = vmulq_n_f32(qf_ll, xid);
            const float32x4_t sf_lh = vmulq_n_f32(qf_lh, xid);
            const float32x4_t sf_hl = vmulq_n_f32(qf_hl, xid);
            const float32x4_t sf_hh = vmulq_n_f32(qf_hh, xid);
            
            // Load existing y values
            float32x4_t y_ll = vld1q_f32(y_base + j);
            float32x4_t y_lh = vld1q_f32(y_base + j + 4);
            float32x4_t y_hl = vld1q_f32(y_base + j + 8);
            float32x4_t y_hh = vld1q_f32(y_base + j + 12);
            
            // Accumulate results
            y_ll = vaddq_f32(y_ll, sf_ll);
            y_lh = vaddq_f32(y_lh, sf_lh);
            y_hl = vaddq_f32(y_hl, sf_hl);
            y_hh = vaddq_f32(y_hh, sf_hh);
            
            // Store results back
            vst1q_f32(y_base + j, y_ll);
            vst1q_f32(y_base + j + 4, y_lh);
            vst1q_f32(y_base + j + 8, y_hl);
            vst1q_f32(y_base + j + 12, y_hh);
        }
    }
#elif defined(__AVX2__)
    for (unsigned int i = start; i < end; i++) {
        const NnBlockQ80 *xi = &x[i];
        const float xid = CONVERT_F16_TO_F32(xi->d);

        for (unsigned int j = 0; j < Q80_BLOCK_SIZE; j += 8) {
            __m128i i8_vec = _mm_loadl_epi64((const __m128i*)(xi->qs + j));

            __m256i i32_vec = _mm256_cvtepi8_epi32(i8_vec);

            __m256 f_vec = _mm256_cvtepi32_ps(i32_vec);

            __m256 scale = _mm256_set1_ps(xid);
            __m256 scaled = _mm256_mul_ps(f_vec, scale);

            float* y_ptr = y + i * Q80_BLOCK_SIZE + j;
            __m256 y_vec = _mm256_loadu_ps(y_ptr);
            y_vec = _mm256_add_ps(y_vec, scaled);
            _mm256_storeu_ps(y_ptr, y_vec);
        }
    }
#else
    for (unsigned int i = start; i < end; i++) {
        const NnBlockQ80 *xi = &x[i];
        const float xid = CONVERT_F16_TO_F32(xi->d);
        for (unsigned int j = 0; j < Q80_BLOCK_SIZE; j++) {
            y[i * Q80_BLOCK_SIZE + j] += xid * xi->qs[j];
        }
    }
#endif
}

void softmax_F32(float *x, const NnUint size) {
    if (size == 0)
        return;

#if defined(__ARM_NEON)
    NnUint j;
    float maxVal;
    if (size >= 4) {
        float32x4_t fs;
        float32x4_t fmaxv = vld1q_f32(&x[0]);
        j = size - (size % 4);
        for (NnUint i = 4; i < j; i += 4) {
            fs = vld1q_f32(&x[i]);
            fmaxv = vmaxq_f32(fmaxv, fs);
        }
        maxVal = vmaxvq_f32(fmaxv);
    } else {
        maxVal = x[0];
        j = 1;
    }
    for (; j < size; j++)
        maxVal = fmaxf(maxVal, x[j]);

    const float32x4_t maxVal_vec = vdupq_n_f32(maxVal);
    float32x4_t sumv = vdupq_n_f32(0.0f);
    NnUint i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t val = vld1q_f32(x + i);
        val = vsubq_f32(val, maxVal_vec);
        val = expf_neon(val);
        vst1q_f32(x + i, val);
        sumv = vaddq_f32(sumv, val);
    }

    float32x2_t sum_lo = vadd_f32(vget_low_f32(sumv), vget_high_f32(sumv));
    float sum = vget_lane_f32(sum_lo, 0) + vget_lane_f32(sum_lo, 1);

    for (; i < size; i++) {
        x[i] = expf(x[i] - maxVal);
        sum += x[i];
    }

    if (sum == 0.0f)
        sum = 0.000001f;

    const float inv_sum = 1.0f / sum;
    const float32x4_t inv_sum_vec = vdupq_n_f32(inv_sum);

    i = 0;
    for (; i + 4 <= size; i += 4) {
        float32x4_t val = vld1q_f32(x + i);
        val = vmulq_f32(val, inv_sum_vec);
        vst1q_f32(x + i, val);
    }
    for (; i < size; ++i)
        x[i] /= sum;
#elif defined(__AVX2__)
    float maxVal;
    const unsigned avxEnd = size - (size % 8);
    NnUint i = 0;

    if (avxEnd >= 8) {
        __m256 max_vec = _mm256_loadu_ps(x);
        i = 8;
        for (; i < avxEnd; i += 8) {
            __m256 vec = _mm256_loadu_ps(&x[i]);
            max_vec = _mm256_max_ps(max_vec, vec);
        }
        maxVal = horizontalMax_avx2(max_vec);
    } else {
        maxVal = x[0];
        i = 1;
    }
    for (; i < size; ++i) {
        if (x[i] > maxVal)
            maxVal = x[i];
    }

    __m256 max_val_vec = _mm256_set1_ps(maxVal);
    __m256 sum_vec = _mm256_setzero_ps();
    float sum = 0.0f;
    i = 0;
    for (; i < avxEnd; i += 8) {
        __m256 vec = _mm256_loadu_ps(&x[i]);
        vec = _mm256_sub_ps(vec, max_val_vec);
        vec = expf_avx2(vec);
        _mm256_storeu_ps(&x[i], vec);
        sum_vec = _mm256_add_ps(sum_vec, vec);
    }
    sum = horizontalSum_avx2(sum_vec);
    for (; i < size; ++i) {
        x[i] = expf(x[i] - maxVal);
        sum += x[i];
    }

    if (sum == 0.0f)
        sum = 0.000001f;

    const float inv_sum = 1.0f / sum;
    const __m256 inv_sum_vec = _mm256_set1_ps(inv_sum);

    i = 0;
    for (; i < avxEnd; i += 8) {
        __m256 vec = _mm256_loadu_ps(x + i);
        vec = _mm256_mul_ps(vec, inv_sum_vec);
        _mm256_storeu_ps(x + i, vec);
    }
    for (; i < size; i++)
        x[i] *= inv_sum;
#else
    float maxVal = x[0];
    for (NnUint i = 1; i < size; i++) {
        if (x[i] > maxVal)
            maxVal = x[i];
    }
    float sum = 0.0f;
    for (NnUint i = 0; i < size; i++) {
        x[i] = expf(x[i] - maxVal);
        sum += x[i];
    }
    if (sum == 0.0)
        sum = 0.000001;
    for (NnUint i = 0; i < size; i++)
        x[i] /= sum;
#endif
}

static float dotProduct_F32(const float *a, const float *b, const unsigned int size) {
    float sum = 0.0f;
    unsigned int s = 0;
#if defined(__ARM_NEON)
    float32x4_t fa;
    float32x4_t fb;
    float32x4_t fs = vmovq_n_f32(0);
    s = size - (size % 4);
    for (unsigned int i = 0; i < s; i += 4) {
        fa = vld1q_f32(&a[i]);
        fb = vld1q_f32(&b[i]);
        fs = vmlaq_f32(fs, fa, fb);
    }
    sum = vaddvq_f32(fs);
#elif defined(__AVX2__)
    __m256 a0, b0;
    __m256 u = _mm256_set1_ps(0.0f);
    s = size - (size % 8);
    for (unsigned int i = 0; i < s; i += 8) {
        a0 = _mm256_loadu_ps(&a[i]);
        b0 = _mm256_loadu_ps(&b[i]);
        u = _mm256_fmadd_ps(a0, b0, u);
    }
    sum = horizontalSum_avx2(u);
#endif
    for (; s < size; s++)
        sum += a[s] * b[s];
    return sum;
}

static void multiheadAtt_F32(
    float *y, const float *q, float *att, float *keyCache, float *valueCache,
    const NnUint attentionLength, const NnUint nHeads, const NnUint nHeads0, const NnUint nKvHeads, const NnUint kvDim0, const NnUint headDim, const NnUint seqLen,
    const NnUint nThreads, const NnUint threadIndex) 
{
    SPLIT_THREADS(h0Start, h0End, nHeads0, nThreads, threadIndex);
    const NnUint kvMul = nHeads / nKvHeads;
    const float headDimRoot = sqrtf(headDim);

    for (NnUint h0 = h0Start; h0 < h0End; h0++) {
        const float *hQ = &q[h0 * headDim];
        const NnUint headIndex = h0 / kvMul;
        const float *hKc = &keyCache[headIndex * headDim];
        const float *hVc = &valueCache[headIndex * headDim];
        float *hAtt = &att[h0 * seqLen];

        for (NnUint t = 0; t < attentionLength; t++) {
            const float *posK = &hKc[t * kvDim0];
            const float score = dotProduct_F32(hQ, posK, headDim) / headDimRoot;
            hAtt[t] = score;
        }

        softmax_F32(hAtt, attentionLength);

        float *hY = &y[h0 * headDim];
        std::memset(hY, 0, headDim * sizeof(float));

        for (NnUint t = 0; t < attentionLength; t++) {
            const float *posV = &hVc[t * kvDim0];
            const float posA = hAtt[t];
            for (int i = 0; i < headDim; i++) {
                hY[i] += posA * posV[i];
            }
        }
    }
}

static void mul_F32(float *y, const float *x, const float *m, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, n, nThreads, threadIndex);
    unsigned int i = start;

#if defined(__ARM_NEON)
    const unsigned int count = end - start;
    const unsigned int neonEnd = end - (count % 4);
    for (; i < neonEnd; i += 4) {
        float32x4_t out_vec = vld1q_f32(&x[i]);
        float32x4_t x_vec = vld1q_f32(&m[i]);
        float32x4_t res_vec = vmulq_f32(out_vec, x_vec);
        vst1q_f32(&y[i], res_vec);
    }
#elif defined(__AVX2__)
    const unsigned int count = end - start;
    const unsigned int avxEnd = end - (count % 8);
    for (; i < avxEnd; i += 8) {
        __m256 out_vec = _mm256_loadu_ps(&x[i]);
        __m256 x_vec = _mm256_loadu_ps(&m[i]);
        __m256 res_vec = _mm256_mul_ps(out_vec, x_vec);
        _mm256_storeu_ps(&y[i], res_vec);
    }
#endif
    for (; i < end; i++)
        y[i] = x[i] * m[i];
}

static void scale_F32(const float *i, float *o, const float s, NnSize size, NnUint nThreads, NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    NnUint x = start;
#if defined(__ARM_NEON)
    const float32x4_t scale = vdupq_n_f32(s);
    for (; x + 4u <= end; x += 4u) {
        const float32x4_t input = vld1q_f32(i + x);
        vst1q_f32(o + x, vmulq_f32(input, scale));
    }
#elif defined(__AVX2__)
    const __m256 scale = _mm256_set1_ps(s);
    for (; x + 8u <= end; x += 8u) {
        const __m256 input = _mm256_loadu_ps(i + x);
        _mm256_storeu_ps(o + x, _mm256_mul_ps(input, scale));
    }
#endif
    for (; x < end; x++)
        o[x] = i[x] * s;
}

static void mul_Q80_F32(float *y, const float *x, const NnBlockQ80 *m, const NnUint n, const NnUint nThreads, const NnUint threadIndex) {
    const NnUint nBlocks = n / Q80_BLOCK_SIZE;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);
    for (NnUint i = start; i < end; i++) {
        const NnBlockQ80 *b = &m[i];
        float d = CONVERT_F16_TO_F32(b->d);
        for (NnUint j = 0; j < Q80_BLOCK_SIZE; j++) {
            NnUint k = i * Q80_BLOCK_SIZE + j;
            y[k] = x[k] * d * b->qs[j];
        }
    }
}

static void copy_UNK(NnByte *output, const NnByte *x, NnSize size, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);
    NnUint s = end - start;
    if (s != 0)
        std::memcpy(&output[start], &x[start], s);
}

static void copy_blocks(NnByte *output, const NnByte *x, const NnSize size, const NnSize blockSize, const NnUint nThreads, const NnUint threadIndex) {
    const NnUint nBlocks = size / blockSize;
    SPLIT_THREADS(start, end, nBlocks, nThreads, threadIndex);
    const NnSize offset = start * blockSize;
    const NnSize s = (end - start) * blockSize;
    if (s != 0u)
        std::memcpy(&output[offset], &x[offset], s);
}

static void ropeLlama_F32(float* x, const float *cache, bool isQ, const NnUint pos, const NnRopeSlice *slice, const NnUint nThreads, const NnUint threadIndex) {
    const NnUint dim0Half = (isQ ? slice->qDim0 : slice->kvDim0) / 2;
    const NnUint shift = isQ ? slice->qShift : 0;
    SPLIT_THREADS(s, e, dim0Half, nThreads, threadIndex);
    const NnUint iStart = s * 2;
    const NnUint iEnd = e * 2;

    const float *posCache = &cache[pos * slice->sliceDim + shift];

    for (NnUint i = iStart; i < iEnd; i += 2) {
        const float fcr = posCache[i];
        const float fci = posCache[i + 1];
        const float v0 = x[i];
        const float v1 = x[i + 1];

        float x0 = v0 * fcr - v1 * fci;
        float x1 = v0 * fci + v1 * fcr;
        x[i] = x0;
        x[i + 1] = x1;
    }
}

static void ropeFalcon_F32(float* x, const float *cache, bool isQ, const NnUint pos, const NnRopeSlice *slice, const NnUint nThreads, const NnUint threadIndex) {
    unsigned int dim0 =  isQ ? slice->qDim0 : slice->kvDim0;
    assert(dim0 % slice->headDim == 0);
    unsigned int nHeads0 = dim0 / slice->headDim;
    SPLIT_THREADS(h0s, h0e, nHeads0, nThreads, threadIndex);

    const float *posCache = &cache[pos * slice->headDim];

    for (unsigned int h = h0s; h < h0e; h++) {
        const unsigned int o = h * slice->headDim;
        for (unsigned int j = 0; j < slice->headDim / 2; j++) {
            const float fcr0 = posCache[j];
            const float fci0 = posCache[j + slice->headDim / 2];

            float q0 = x[o + j];
            float q1 = x[o + j + slice->headDim / 2];
            x[o + j] = q0 * fcr0 - q1 * fci0;
            x[o + j + slice->headDim / 2] = q0 * fci0 + q1 * fcr0;
        }
    }
}

static void mergeSum_F32(float **output, float **input, const NnSize size, const NnSize batchSize, const NnSize nBatches, const NnSize nZ, const NnUint nThreads, const NnUint threadIndex) {
    SPLIT_THREADS(start, end, size, nThreads, threadIndex);

    for (NnUint y = 0u; y < batchSize; y++) {
        for (NnUint x = start; x < end; x++) {
            float s = 0.0f;
            for (NnUint z = 0u; z < nZ; z++)
                s += input[y + z * nBatches][x];
            output[y][x] = s;
        }
    }
}

static void topk_F32(const float *x, NnUint *y, NnSize size, NnUint k) {
    assert(k <= size);
    assert(k > 0u);

    std::vector<NnUint> items(size);
    for (NnSize i = 0u; i < size; i++)
        items[i] = i;

    std::sort(items.begin(), items.end(),
        [&x](int a, int b) {
            return x[a] > x[b];
        }
    );

    for (NnUint i = 0u; i < k; i++)
        y[i] = items[i];
}

//

static void mergeAddForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMergeAddOpCodeConfig *config = (NnMergeAddOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    NnUint nSlices = context->inputSize.x / context->outputSize.x;

    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        float *output = (float *)context->output[batchIndex];
        float *input = (float *)context->input[batchIndex];
        for (NnUint sliceIndex = 0; sliceIndex < nSlices; sliceIndex++) {
            float *i = &input[sliceIndex * context->outputSize.x];
            DEBUG_VECTOR(context, "input", i);
            add_F32(
                output,
                i,
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void mergeAddForward_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    assert(context->inputSize.floatType == F_Q80);
    assert(context->outputSize.floatType == F_32);

    const NnMergeAddOpCodeConfig *config = (NnMergeAddOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    NnUint nSlices = context->inputSize.x / context->outputSize.x;
    NnUint xSize = context->outputSize.x / Q80_BLOCK_SIZE;
    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        float *output = (float *)context->output[batchIndex];
        NnBlockQ80 *input = (NnBlockQ80 *)context->input[batchIndex];
        for (NnUint sliceIndex = 0; sliceIndex < nSlices; sliceIndex++) {
            add_Q80_F32(
                output,
                &input[sliceIndex * xSize],
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void mergeSumForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.z, 1u);
    assert(context->inputSize.z >= 1u);

    mergeSum_F32(
        (float **)context->output,
        (float **)context->input,
        context->outputSize.x,
        batchSize,
        context->nBatches,
        context->inputSize.z,
        nThreads,
        threadIndex);
}

static void initEmbeddingForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.x, 1);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->weightSize.x, context->outputSize.x);
}

static NnUint floatToUintInRange(
    const float value,
    const NnUint begin,
    const NnUint end,
    const char *error)
{
    const double number = (double)value;
    if (!std::isfinite(value) || std::floor(value) != value ||
        number < (double)begin || number >= (double)end)
        throw std::runtime_error(error);
    return (NnUint)value;
}

static void embeddingForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    NnSize dimSize = getBytes(F_32, context->outputSize.x);

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        const NnUint token = floatToUintInRange(
            *((float *)context->input[batchIndex]), 0u, context->weightSize.y,
            "EMBEDDING token must be an integer inside the vocabulary");
        copy_UNK(
            context->output[batchIndex],
            &context->weight[token * dimSize],
            dimSize,
            nThreads,
            threadIndex);
    }
}

static void embeddingForward_F32_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    NnSize dimSize = getBytes(F_32, context->outputSize.x);

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        const NnUint token = floatToUintInRange(
            *((float *)context->input[batchIndex]), 0u, context->weightSize.y,
            "EMBEDDING token must be an integer inside the vocabulary");
        quantizeF32toQ80(
            (float *)&context->weight[token * dimSize],
            (NnBlockQ80 *)context->output[batchIndex],
            context->outputSize.x,
            nThreads,
            threadIndex);
    }
}

static void initInvRmsForward(NnCpuOpContext *context) {
    NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    assert(context->outputSize.x >= config->nColumns);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
}

static void invRmsForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnInvRmsOpConfig *config = (NnInvRmsOpConfig *)context->opConfig;
    const NnUint colSize = context->inputSize.x / config->nColumns;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint batchIndex = batchRange.begin + threadIndex; batchIndex < batchRange.end; batchIndex += nThreads) {
        float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        DEBUG_VECTOR(context, "input", input);
        for (NnUint colIndex = 0; colIndex < config->nColumns; colIndex++) {
            float rms = invRms_F32(
                &input[colIndex * colSize],
                colSize,
                config->epsilon);
            output[colIndex] = rms;
            DEBUG_SCALAR(context, "output", rms);
        }
    }
}

static void initRmsNormForward_ANY_F32_F32(NnCpuOpContext *context) {
    NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    NnBufferConfig *rmsBufferConfig = &context->bufferConfigs[config->invRmsBufferIndex];
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.x % config->nColumns, 0);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    ASSERT_EQ(context->weightSize.floatType, F_32);
    ASSERT_EQ(context->weightSize.y, 1);
    ASSERT_EQ(context->weightSize.x, context->inputSize.x / config->nColumns);
    ASSERT_EQ(rmsBufferConfig->size.floatType, F_32);
    assert(rmsBufferConfig->size.x >= config->nColumns);
    ASSERT_EQ(rmsBufferConfig->size.y, context->nBatches);
}

static void rmsNormForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);

    const NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    const float *weight = (float *)context->weight;
    const NnUint invRmsBatchSize = context->bufferConfigs[config->invRmsBufferIndex].size.x;
    const float *invRms = (float *)context->buffers[config->invRmsBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    const NnUint colSize = context->weightSize.x;
    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        DEBUG_VECTOR(context, "input", input);
        for (NnUint colIndex = 0; colIndex < config->nColumns; colIndex++) {
            rmsNorm_F32(
                &output[colIndex * colSize],
                &input[colIndex * colSize],
                invRms[batchIndex * invRmsBatchSize + colIndex],
                weight,
                colSize,
                nThreads,
                threadIndex);
        }
        DEBUG_VECTOR(context, "output", output);
    }
}

static void rmsNormForward_Q80_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_Q80);

    const NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    ASSERT_EQ(config->nColumns, 1); // TODO: add support multiple columns

    const float *weight = (float *)context->weight;
    const float *invRms = (float *)context->buffers[config->invRmsBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        NnBlockQ80 *input = (NnBlockQ80 *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        rmsNorm_Q80_F32_F32(
            output,
            input,
            invRms[batchIndex],
            weight,
            context->inputSize.x,
            nThreads,
            threadIndex);
        DEBUG_VECTOR(context, "output", output);
    }
}

static void rmsNormZeroCenteredForward_F32_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);

    const NnRmsNormOpConfig *config = (NnRmsNormOpConfig *)context->opConfig;
    const float *weight = (float *)context->weight;
    const NnUint invRmsBatchSize = context->bufferConfigs[config->invRmsBufferIndex].size.x;
    const float *invRms = (float *)context->buffers[config->invRmsBufferIndex];
    const NnUint colSize = context->weightSize.x;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint batchIndex = batchRange.begin; batchIndex < batchRange.end; batchIndex++) {
        const float *input = (float *)context->input[batchIndex];
        float *output = (float *)context->output[batchIndex];
        for (NnUint colIndex = 0; colIndex < config->nColumns; colIndex++) {
            rmsNormZeroCentered_F32(
                &output[colIndex * colSize],
                &input[colIndex * colSize],
                invRms[batchIndex * invRmsBatchSize + colIndex],
                weight, colSize, nThreads, threadIndex);
        }
    }
}

static void initMatmulForward(NnCpuOpContext *context) {
    const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    ASSERT_EQ(context->inputSize.x, context->weightSize.y);
    ASSERT_EQ(context->inputSize.z, std::max(config->nActiveExperts, 1u));
    ASSERT_EQ(context->outputSize.x, context->weightSize.x);
    ASSERT_EQ(context->outputSize.z, std::max(config->nActiveExperts, 1u));
    ASSERT_EQ(context->weightSize.z, std::max(config->nExperts, 1u));

    if (!context->hasInputContinuousMemory)
        printf("🚧 Op %s does not have contiguous memory for input\n", context->name);
    if (!context->hasOutputContinuousMemory)
        printf("🚧 Op %s does not have contiguous memory for output\n", context->name);

}

static bool matmulForward_llamafile(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMatmulOpConfig *config = (const NnMatmulOpConfig *)context->opConfig;
    if (config->batchMode != BATCH_MODE_ALL || config->nExperts != 0u || batchSize == 1u ||
        !context->hasInputContinuousMemory || !context->hasOutputContinuousMemory ||
        context->inputSize.z != 1u)
        return false;

    const NnUint n = context->weightSize.y / getBlockSize(context->inputSize.floatType);
    const NnUint d = context->weightSize.x;
    return llamafile_sgemm(
        d, batchSize, n,
        context->weight, n,
        context->input[0], n,
        context->output[0], d,
        threadIndex, nThreads, 0,
        context->weightSize.floatType,
        context->inputSize.floatType,
        F_32
    );
}

static void matmulForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    if (matmulForward_llamafile(nThreads, threadIndex, batchSize, context))
        return;

    const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
    const NnUint nActiveExpertsOr1 = std::max(config->nActiveExperts, 1u);
    const float *activeExpertIndexes = (const float *)context->buffers[config->activeExpertIndexesBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
        for (NnUint e = 0; e < nActiveExpertsOr1; e++) {
            const NnUint activeExpertIndex = config->nActiveExperts == 0u
                ? 0u
                : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];

            float *output = (float *)context->output[e * context->outputSize.y + y];
            matmul_F32_F32_F32(
                output,
                (float *)context->input[e * context->inputSize.y + y],
                (float *)&context->weight[activeExpertIndex * context->weightSize.nBytesXY],
                context->weightSize.y,
                context->weightSize.x,
                nThreads,
                threadIndex);
            DEBUG_VECTOR(context, "output", output);
        }
    }
}

static void matmulForward_Q80_Q40_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    if (matmulForward_llamafile(nThreads, threadIndex, batchSize, context))
        return;

    const NnMatmulOpConfig *config = (NnMatmulOpConfig *)context->opConfig;
    const NnUint nActiveExpertsOr1 = std::max(config->nActiveExperts, 1u);
    const float *activeExpertIndexes = (const float *)context->buffers[config->activeExpertIndexesBufferIndex];
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);

    for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
        for (NnUint e = 0; e < nActiveExpertsOr1; e++) {
            const NnUint activeExpertIndex = config->nActiveExperts == 0u
                ? 0u
                : (NnUint)activeExpertIndexes[y * config->nActiveExperts + e];

            float *output = (float *)context->output[e * context->outputSize.y + y];
            matmul_Q80_Q40_F32(
                output,
                (NnBlockQ80 *)context->input[e * context->inputSize.y + y],
                (NnBlockQ40 *)&context->weight[activeExpertIndex * context->weightSize.nBytesXY],
                context->weightSize.y,
                context->weightSize.x,
                nThreads,
                threadIndex);
            DEBUG_VECTOR(context, "output", output);
        }
    }
}

static void siluForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    assert(context->weightSize.nBytes == 0);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        for (NnUint y = 0u; y < batchSize; y++) {
            float *output = (float *)context->output[z * context->outputSize.y + y];
            silu_F32(output, context->outputSize.x, nThreads, threadIndex);
        }
    }
}

static void geluForward_F32_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    assert(context->weightSize.nBytes == 0);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);

    ASSERT_EQ(context->inputSize.z, context->outputSize.z);

    for (NnUint z = 0u; z < context->outputSize.z; z++) {
        for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
            float *output = (float *)context->output[z * context->outputSize.y + batchIndex];
            gelu_F32(output, context->outputSize.x, nThreads, threadIndex);
        }
    }
}

static void initRopeForward_F32(NnCpuOpContext *context) {
    const NnRopeOpConfig *config = (NnRopeOpConfig *)context->opConfig;
    if (context->bufferFlags[config->ropeCacheBufferIndex] == 1)
        return;
    context->bufferFlags[config->ropeCacheBufferIndex] = 1;

    float *cache = (float *)context->buffers[config->ropeCacheBufferIndex];
    fullfillRopeCache(config, cache);
}

static void ropeForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnRopeOpConfig *config = (NnRopeOpConfig *)context->opConfig;
    const NnRopeSlice *slice = &config->slice;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    const float *cache = (float *)context->buffers[config->ropeCacheBufferIndex];
    const bool isQ = config->isQ == 1;

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        float *x = (float *)context->input[batchIndex];
        const NnUint pos = (NnUint)positions[batchIndex];
        if (config->type == ROPE_LLAMA || config->type == ROPE_LLAMA3_1)
            ropeLlama_F32(x, cache, isQ, pos, slice, nThreads, threadIndex);
        else if (config->type == ROPE_FALCON)
            ropeFalcon_F32(x, cache, isQ, pos, slice, nThreads, threadIndex);
        else
            throw std::runtime_error("Unsupported rope type");
    }
}

static void initPartialRopeForward_F32(NnCpuOpContext *context) {
    const NnPartialRopeOpConfig *config = (NnPartialRopeOpConfig *)context->opConfig;
    const NnRopeSlice *slice = &config->slice;
    const NnUint expectedDim = config->isQ == 1u ? slice->qDim0 : slice->kvDim0;
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->inputSize.x, expectedDim);
    ASSERT_EQ(context->outputSize.x, expectedDim);
    ASSERT_EQ(context->inputSize.x % slice->headDim, 0u);
    assert(config->rotaryDim > 0u && config->rotaryDim <= slice->headDim);
    ASSERT_EQ(config->rotaryDim % 2u, 0u);

    NnBufferConfig *cacheConfig = &context->bufferConfigs[config->ropeCacheBufferIndex];
    ASSERT_EQ(cacheConfig->size.floatType, F_32);
    assert(cacheConfig->size.x >= config->rotaryDim);
    assert(cacheConfig->size.y >= slice->seqLen);

    if (context->bufferFlags[config->ropeCacheBufferIndex] == 1u)
        return;
    context->bufferFlags[config->ropeCacheBufferIndex] = 1u;

    float *cache = (float *)context->buffers[config->ropeCacheBufferIndex];
    std::memset(cache, 0, cacheConfig->size.nBytes);
    const NnUint rotaryHalf = config->rotaryDim / 2u;
    for (NnUint position = 0u; position < slice->seqLen; position++) {
        float *positionCache = &cache[position * cacheConfig->size.x];
        for (NnUint i = 0u; i < rotaryHalf; i++) {
            const float frequency = 1.0f / powf(
                slice->ropeTheta, 2.0f * (float)i / (float)config->rotaryDim);
            const float angle = (float)position * frequency;
            positionCache[i] = cosf(angle);
            positionCache[rotaryHalf + i] = sinf(angle);
        }
    }
}

static void partialRopeForward_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnPartialRopeOpConfig *config = (NnPartialRopeOpConfig *)context->opConfig;
    const NnBufferConfig *cacheConfig = &context->bufferConfigs[config->ropeCacheBufferIndex];
    const float *cache = (float *)context->buffers[config->ropeCacheBufferIndex];
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    const NnUint nHeads = context->inputSize.x / config->slice.headDim;

    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnUint position = floatToUintInRange(
            positions[batchIndex], 0u, config->slice.seqLen,
            "PARTIAL_ROPE position must be inside the context");
        partialRope_F32(
            (float *)context->output[batchIndex],
            (float *)context->input[batchIndex],
            &cache[position * cacheConfig->size.x],
            nHeads, config->slice.headDim, config->rotaryDim,
            nThreads, threadIndex);
    }
}

static void initMultiHeadAttForward(NnCpuOpContext *context) {
    const NnMultiHeadAttOpConfig *config = (NnMultiHeadAttOpConfig *)context->opConfig;

    assert(context->weightSize.nBytes == 0);
    ASSERT_EQ(context->outputSize.x, config->qSliceD0);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    NnSize3D *querySize = &context->bufferConfigs[config->queryBufferIndex].size;
    ASSERT_EQ(querySize->x, config->qSliceD0);
    NnSize3D *posSize = &context->pipeConfigs[config->positionPipeIndex].size;
    ASSERT_EQ(posSize->x, 1);
    ASSERT_EQ(posSize->y, context->nBatches);
    assert(config->attentionMask == ATTENTION_MASK_CAUSAL ||
        config->attentionMask == ATTENTION_MASK_BIDIRECTIONAL);
}

static void multiHeadAttForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMultiHeadAttOpConfig *config = (NnMultiHeadAttOpConfig *)context->opConfig;

    float *query = (float *)context->buffers[config->queryBufferIndex];
    float *keyCache = (float *)context->buffers[config->keyCacheBufferIndex];
    float *valueCache = (float *)context->buffers[config->valueCacheBufferIndex];
    float *att = (float *)context->buffers[config->attBufferIndex];
    const float *positions = (float *)context->pipes[config->positionPipeIndex];

    if (config->attentionMask == ATTENTION_MASK_BIDIRECTIONAL) {
        for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++)
            assert((NnUint)positions[batchIndex] == batchIndex);
    }

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        float *y = (float *)context->output[batchIndex];
        float *q = &query[batchIndex * config->qSliceD0];
        NnUint pos = (NnUint)positions[batchIndex];
        assert(pos < config->seqLen);
        const NnUint attentionLength = config->attentionMask == ATTENTION_MASK_BIDIRECTIONAL
            ? batchSize
            : pos + 1u;

        DEBUG_VECTOR(context, "input", y);
        DEBUG_VECTOR(context, "q", q);

        multiheadAtt_F32(y, q, 
            &att[batchIndex * config->nHeads0 * config->seqLen],
            keyCache, valueCache, attentionLength,
            config->nHeads, config->nHeads0,
            config->nKvHeads, config->kvDim0, config->headDim, config->seqLen, nThreads, threadIndex);

        DEBUG_VECTOR(context, "output", y);
    }
}

static void initMulForward(NnCpuOpContext *context) {
    assert(context->weightSize.nBytes == 0);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
}

static void mulForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMulOpCodeConfig *config = (NnMulOpCodeConfig *)context->opConfig;
    const float *multiplier = (float *)context->buffers[config->multiplierBufferIndex];

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint y = 0u; y < batchSize; y++) {
            mul_F32(
                (float *)context->output[zOffset + y],
                (float *)context->input[zOffset + y],
                &multiplier[context->outputSize.x * (zOffset + y)],
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void initSigmoidMulForward(NnCpuOpContext *context) {
    const NnSigmoidMulOpConfig *config = (NnSigmoidMulOpConfig *)context->opConfig;
    const NnBufferConfig *multiplierConfig = &context->bufferConfigs[config->multiplierBufferIndex];
    assert(context->weightSize.nBytes == 0u);
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
    ASSERT_EQ(multiplierConfig->size.floatType, F_32);
    ASSERT_EQ(multiplierConfig->size.x, context->inputSize.x);
    ASSERT_EQ(multiplierConfig->size.y, context->inputSize.y);
    ASSERT_EQ(multiplierConfig->size.z, context->inputSize.z);
}

static void sigmoidMulForward_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnSigmoidMulOpConfig *config = (NnSigmoidMulOpConfig *)context->opConfig;
    const float *multiplier = (float *)context->buffers[config->multiplierBufferIndex];
    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
            const NnUint index = zOffset + batchIndex;
            sigmoidMul_F32(
                (float *)context->output[index],
                (float *)context->input[index],
                &multiplier[index * context->inputSize.x],
                context->inputSize.x, nThreads, threadIndex);
        }
    }
}

static void scaleForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnScaleOpCodeConfig *config = (NnScaleOpCodeConfig *)context->opConfig;
    const float *scale = (float *)context->buffers[config->scaleBufferIndex];

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        for (NnUint y = 0u; y < batchSize; y++) {
            const NnUint index = z * context->inputSize.y + y;
            const float s = scale[index];
            const float *i = (float *)context->input[index];
            float *o = (float *)context->output[index];
            scale_F32(i, o, s, context->inputSize.x, nThreads, threadIndex);
        }
    }
}

static void initCastForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
}

static void castForward_ANY(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnCastOpCodeConfig *config = (NnCastOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    const NnUint rowBytes = getBytes(context->outputSize.floatType, context->outputSize.x);

    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            copy_UNK(
                context->output[zOffset + y],
                context->input[zOffset + y],
                rowBytes,
                nThreads,
                threadIndex);
        }
    }
}

static void castForward_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_Q80);

    const NnCastOpCodeConfig *config = (NnCastOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            quantizeF32toQ80(
                (float *)context->input[zOffset + y],
                (NnBlockQ80 *)context->output[zOffset + y],
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void castForward_Q80_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_Q80);
    ASSERT_EQ(context->outputSize.floatType, F_32);

    const NnCastOpCodeConfig *config = (NnCastOpCodeConfig *)context->opConfig;
    const NnBatchRange batchRange = getBatchRange(batchSize, config->batchMode);
    for (NnUint z = 0u; z < context->inputSize.z; z++) {
        const NnUint zOffset = z * context->inputSize.y;
        for (NnUint y = batchRange.begin; y < batchRange.end; y++) {
            dequantizeQ80toF32(
                (NnBlockQ80 *)context->input[zOffset + y],
                (float *)context->output[zOffset + y],
                context->outputSize.x,
                nThreads,
                threadIndex);
        }
    }
}

static void initRepeatZForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, 1u);
    assert(context->inputSize.z <= context->outputSize.z);
    assert(context->inputSize.z > 0u);
}

static void repeatZForward_F32_Q80(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_Q80);
    const NnSize dimSize = getBytes(F_Q80, context->outputSize.x);

    for (NnUint y = 0u; y < batchSize; y++) {
        NnByte *output0 = context->output[y];
        quantizeF32toQ80(
            (float *)context->input[y],
            (NnBlockQ80 *)output0,
            context->outputSize.x,
            nThreads,
            threadIndex);

        for (NnUint z = 1u; z < context->outputSize.z; z++) {
            NnByte *output = context->output[z * context->outputSize.y + y];
            copy_blocks(
                output,
                output0,
                dimSize,
                sizeof(NnBlockQ80),
                nThreads,
                threadIndex);
        }
    }
}

static void initShiftForward(NnCpuOpContext *context) {
    ASSERT_EQ(context->hasInputContinuousMemory, true);
    ASSERT_EQ(context->hasOutputContinuousMemory, true);
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->inputSize.z, 1u);
    ASSERT_EQ(context->outputSize.y, 1u);
    assert(context->inputSize.x > 0u);
    assert(context->outputSize.x % context->inputSize.x == 0u);
}

static void shiftForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    ASSERT_EQ(context->hasInputContinuousMemory, true);
    ASSERT_EQ(context->hasOutputContinuousMemory, true);
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.y, 1);

    const NnShiftOpCodeConfig *config = (NnShiftOpCodeConfig *)context->opConfig;
    const float *indexes = (float *)context->pipes[config->indexPipeIndex];
    const NnSize dimBytes = getBytes(F_32, context->inputSize.x);
    const NnUint nSlots = context->outputSize.x / context->inputSize.x;
    NnByte *output = context->output[0];

    for (NnUint batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        const NnSize index = floatToUintInRange(
            indexes[batchIndex], 0u, nSlots,
            "SHIFT position must be an integer inside the output");
        copy_UNK(
            &output[index * dimBytes],
            context->input[batchIndex],
            dimBytes,
            nThreads,
            threadIndex);
    }
}

static void initCausalConv1dForward(NnCpuOpContext *context) {
    const NnCausalConv1DOpConfig *config = (NnCausalConv1DOpConfig *)context->opConfig;
    const NnBufferConfig *stateConfig = &context->bufferConfigs[config->stateBufferIndex];
    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->weightSize.floatType, F_32);
    ASSERT_EQ(context->inputSize.x, context->outputSize.x);
    ASSERT_EQ(context->inputSize.y, context->outputSize.y);
    ASSERT_EQ(context->inputSize.z, context->outputSize.z);
    ASSERT_EQ(context->weightSize.x, config->kernelSize);
    ASSERT_EQ(context->weightSize.y, context->inputSize.x);
    ASSERT_EQ(context->weightSize.z, 1u);
    ASSERT_EQ(stateConfig->size.floatType, F_32);
    ASSERT_EQ(stateConfig->size.x, config->kernelSize);
    ASSERT_EQ(stateConfig->size.y, context->inputSize.x);
    ASSERT_EQ(stateConfig->size.z, 1u);
}

static void causalConv1dForward_F32_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnCausalConv1DOpConfig *config = (NnCausalConv1DOpConfig *)context->opConfig;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    float *state = (float *)context->buffers[config->stateBufferIndex];
    const float *weight = (float *)context->weight;

    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnUint position = floatToUintInRange(
            positions[batchIndex], 0u, UINT32_MAX,
            "CAUSAL_CONV1D position must be a non-negative integer");
        causalConv1d_F32(
            (float *)context->output[batchIndex],
            (float *)context->input[batchIndex],
            state, weight, context->inputSize.x, config->kernelSize, position,
            config->applySilu == 1u, nThreads, threadIndex);
    }
}

static void initGatedDeltaNetForward(NnCpuOpContext *context) {
    const NnGatedDeltaNetOpConfig *config = (NnGatedDeltaNetOpConfig *)context->opConfig;
    const NnBufferConfig *keyConfig = &context->bufferConfigs[config->keyBufferIndex];
    const NnBufferConfig *valueConfig = &context->bufferConfigs[config->valueBufferIndex];
    const NnBufferConfig *aConfig = &context->bufferConfigs[config->aBufferIndex];
    const NnBufferConfig *bConfig = &context->bufferConfigs[config->bBufferIndex];
    const NnBufferConfig *stateConfig = &context->bufferConfigs[config->recurrentStateBufferIndex];

    ASSERT_EQ(context->inputSize.floatType, F_32);
    ASSERT_EQ(context->outputSize.floatType, F_32);
    ASSERT_EQ(context->weightSize.floatType, F_32);
    assert(config->nKeyHeads > 0u && config->nValueHeads >= config->nKeyHeads);
    ASSERT_EQ(config->nValueHeads % config->nKeyHeads, 0u);
    ASSERT_EQ(context->inputSize.x, config->nKeyHeads * config->keyHeadDim);
    ASSERT_EQ(context->outputSize.x, config->nValueHeads * config->valueHeadDim);
    ASSERT_EQ(keyConfig->size.x, context->inputSize.x);
    ASSERT_EQ(valueConfig->size.x, context->outputSize.x);
    ASSERT_EQ(aConfig->size.x, config->nValueHeads);
    ASSERT_EQ(bConfig->size.x, config->nValueHeads);
    ASSERT_EQ(context->weightSize.x, config->nValueHeads);
    ASSERT_EQ(context->weightSize.y, 2u);
    ASSERT_EQ(stateConfig->size.floatType, F_32);
    ASSERT_EQ(stateConfig->size.x, config->valueHeadDim);
    ASSERT_EQ(stateConfig->size.y, config->keyHeadDim);
    ASSERT_EQ(stateConfig->size.z, config->nValueHeads);
}

static void gatedDeltaNetForward_F32_F32_F32(
    NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnGatedDeltaNetOpConfig *config = (NnGatedDeltaNetOpConfig *)context->opConfig;
    const float *positions = (float *)context->pipes[config->positionPipeIndex];
    const float *key = (float *)context->buffers[config->keyBufferIndex];
    const float *value = (float *)context->buffers[config->valueBufferIndex];
    const float *a = (float *)context->buffers[config->aBufferIndex];
    const float *b = (float *)context->buffers[config->bBufferIndex];
    float *state = (float *)context->buffers[config->recurrentStateBufferIndex];
    const float *aLog = (float *)context->weight;
    const float *dtBias = &aLog[config->nValueHeads];

    const NnUint keyBatchSize = config->nKeyHeads * config->keyHeadDim;
    const NnUint valueBatchSize = config->nValueHeads * config->valueHeadDim;
    for (NnUint batchIndex = 0u; batchIndex < batchSize; batchIndex++) {
        const NnUint position = floatToUintInRange(
            positions[batchIndex], 0u, UINT32_MAX,
            "GATED_DELTA_NET position must be a non-negative integer");
        gatedDeltaNet_F32(
            (float *)context->output[batchIndex],
            (float *)context->input[batchIndex],
            &key[batchIndex * keyBatchSize],
            &value[batchIndex * valueBatchSize],
            &a[batchIndex * config->nValueHeads],
            &b[batchIndex * config->nValueHeads],
            state, aLog, dtBias,
            config->nKeyHeads, config->nValueHeads,
            config->keyHeadDim, config->valueHeadDim,
            position == 0u, nThreads, threadIndex);
    }
}

static void softmaxForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    assert(*context->input == *context->output);

    for (NnUint y = threadIndex; y < batchSize; y += nThreads)
        softmax_F32(
            (float *)context->output[y],
            context->outputSize.x);
}

static void initMoeGateForward(NnCpuOpContext *context) {
    const NnMoeGateOpCodeConfig *config = (NnMoeGateOpCodeConfig *)context->opConfig;
    ASSERT_EQ(context->inputSize.z, 1u);
    ASSERT_EQ(context->inputSize.y, context->nBatches);
    assert(context->inputSize.x >= config->k);
    ASSERT_EQ(context->outputSize.z, config->k);
    ASSERT_EQ(context->outputSize.y, context->nBatches);
    ASSERT_EQ(context->outputSize.x, 1u);
}

static void moeGateForward_F32_F32(NnUint nThreads, NnUint threadIndex, NnUint batchSize, NnCpuOpContext *context) {
    const NnMoeGateOpCodeConfig *config = (NnMoeGateOpCodeConfig *)context->opConfig;
    float *indexes = (float *)context->buffers[config->indexesBufferIndex];

    std::vector<NnUint> pos(config->k);
    for (NnUint y = threadIndex; y < batchSize; y += nThreads) {
        float *input = (float *)context->input[y];

        topk_F32(input, pos.data(), context->inputSize.x, config->k);

        float sum;
        if (config->normTopk == 1u) {
            sum = 0.0f;
            for (NnUint i = 0u; i < config->k; i++)
                sum += input[pos[i]];
        } else {
            sum = 1.0f;
        }

        for (NnUint k = 0u; k < config->k; k++) {
            const NnUint p = pos[k];
            indexes[y * config->k + k] = (float)p;

            // (nActiveExperts, nBatches, 1)
            float *output = (float *)context->output[k * context->outputSize.y + y];
            *output = input[p] / sum;
        }

        DEBUG_VECTOR(context, "indexes", (&indexes[y * config->k]));
    }
}

// device

void printCpuInstructionSet() {
    printf("🧠 CPU:");
#if defined(__ARM_NEON)
    printf(" neon");
#if defined(__ARM_FEATURE_DOTPROD)
    printf(" dotprod");
#endif
#if defined(__ARM_FP16_FORMAT_IEEE)
    printf(" fp16");
#endif
#endif
#if defined(__AVX2__)
    printf(" avx2");
#endif
#if defined(__AVX512F__)
    printf(" avx512f");
#endif
    printf("\n");
}

NnCpuOpForwardInit getCpuOpForwardInit(NnOpCode code, NnOpQuantType quantType) {
    if (code == OP_EMBEDDING)
        return initEmbeddingForward;
    if (code == OP_INV_RMS)
        return initInvRmsForward;
    if (code == OP_RMS_NORM)
        return initRmsNormForward_ANY_F32_F32;
    if (code == OP_RMS_NORM_ZERO_CENTERED)
        return initRmsNormForward_ANY_F32_F32;
    if (code == OP_ROPE)
        return initRopeForward_F32;
    if (code == OP_PARTIAL_ROPE)
        return initPartialRopeForward_F32;
    if (code == OP_MULTIHEAD_ATT)
        return initMultiHeadAttForward;
    if (code == OP_MATMUL)
        return initMatmulForward;
    if (code == OP_MUL)
        return initMulForward;
    if (code == OP_SIGMOID_MUL)
        return initSigmoidMulForward;
    if (code == OP_CAST)
        return initCastForward;
    if (code == OP_REPEAT_Z)
        return initRepeatZForward;
    if (code == OP_SHIFT)
        return initShiftForward;
    if (code == OP_CAUSAL_CONV1D)
        return initCausalConv1dForward;
    if (code == OP_GATED_DELTA_NET)
        return initGatedDeltaNetForward;
    if (code == OP_MOE_GATE)
        return initMoeGateForward;
    return nullptr;
}

NnCpuOpForward getCpuOpForward(NnOpCode code, NnOpQuantType quantType) {
    if (code == OP_MERGE_ADD) {
        if (quantType == F32_F32_F32) return mergeAddForward_F32_F32;
        if (quantType == Q80_Q80_F32) return mergeAddForward_Q80_F32;
    }
    if (code == OP_MERGE_SUM) {
        if (quantType == F32_F32_F32) return mergeSumForward_F32_F32;
    }
    if (code == OP_EMBEDDING) {
        if (quantType == F32_F32_F32) return embeddingForward_F32_F32_F32;
        if (quantType == F32_F32_Q80) return embeddingForward_F32_F32_Q80;
    }
    if (code == OP_INV_RMS) {
        if (quantType == F32_F32_F32) return invRmsForward_F32_F32;
    }
    if (code == OP_RMS_NORM) {
        if (quantType == F32_F32_F32) return rmsNormForward_F32_F32_F32;
        if (quantType == Q80_F32_F32) return rmsNormForward_Q80_F32_F32;
    }
    if (code == OP_RMS_NORM_ZERO_CENTERED) {
        if (quantType == F32_F32_F32) return rmsNormZeroCenteredForward_F32_F32_F32;
    }
    if (code == OP_MATMUL) {
        if (quantType == F32_F32_F32) return matmulForward_F32_F32_F32;
        if (quantType == Q80_Q40_F32) return matmulForward_Q80_Q40_F32;
    }
    if (code == OP_ROPE) {
        if (quantType == F32_F32_F32) return ropeForward_F32_F32;
    }
    if (code == OP_PARTIAL_ROPE) {
        if (quantType == F32_F32_F32) return partialRopeForward_F32_F32;
    }
    if (code == OP_MULTIHEAD_ATT) {
        if (quantType == F32_F32_F32) return multiHeadAttForward_F32_F32;
    }
    if (code == OP_GELU) {
        if (quantType == F32_F32_F32) return geluForward_F32_F32_F32;
    }
    if (code == OP_SILU) {
        if (quantType == F32_F32_F32) return siluForward_F32_F32;
    }
    if (code == OP_MUL) {
        if (quantType == F32_F32_F32) return mulForward_F32_F32;
    }
    if (code == OP_SIGMOID_MUL) {
        if (quantType == F32_F32_F32) return sigmoidMulForward_F32_F32;
    }
    if (code == OP_SCALE) {
        if (quantType == F32_F32_F32) return scaleForward_F32_F32;
    }
    if (code == OP_CAST) {
        if (quantType == F32_F32_F32) return castForward_ANY;
        if (quantType == F32_F32_Q80) return castForward_F32_Q80;
        if (quantType == Q80_Q80_Q80) return castForward_ANY;
        if (quantType == Q80_Q80_F32) return castForward_Q80_F32;
    }
    if (code == OP_REPEAT_Z) {
        if (quantType == F32_F32_Q80) return repeatZForward_F32_Q80;
    }
    if (code == OP_SHIFT) {
        if (quantType == F32_F32_F32) return shiftForward_F32_F32;
    }
    if (code == OP_CAUSAL_CONV1D) {
        if (quantType == F32_F32_F32) return causalConv1dForward_F32_F32_F32;
    }
    if (code == OP_GATED_DELTA_NET) {
        if (quantType == F32_F32_F32) return gatedDeltaNetForward_F32_F32_F32;
    }
    if (code == OP_SOFTMAX) {
        if (quantType == F32_F32_F32) return softmaxForward_F32_F32;
    }
    if (code == OP_MOE_GATE) {
        if (quantType == F32_F32_F32) return moeGateForward_F32_F32;
    }
    return nullptr;
}
