#include "nn-metal.hpp"
#include "../graphs/llama-graph.hpp"
#include "../graphs/qwen35-graph.hpp"
#include "nn-cpu.hpp"
#include "nn-config-builder.hpp"
#include <cmath>
#include <cstdio>

static const NnUint batches = 4;
static const NnUint width = 64;

static void fill(NnByte *dst, NnSize3D size, NnUint seed) {
    std::vector<float> data(size.length);
    for (NnUint i = 0; i < size.length; i++)
        data[i] = sinf(float(i + seed) * 0.173f);
    if (size.floatType == F_32)
        std::memcpy(dst, data.data(), size.nBytes);
    else if (size.floatType == F_Q80)
        quantizeF32toQ80(data.data(), (NnBlockQ80 *)dst, size.length, 1, 0);
    else
        quantizeF32toQ40(data.data(), (NnBlockQ40 *)dst, size.length, 1, 0);
}

static void compare(const char *name, NnByte *actual, NnByte *expected, NnSize3D size, float tolerance) {
    if (size.floatType != F_32 || tolerance == 0) {
        if (std::memcmp(actual, expected, size.nBytes) != 0)
            throw std::runtime_error(std::string("Byte mismatch in ") + name);
        return;
    }
    for (NnUint i = 0; i < size.length; i++) {
        float a = ((float *)actual)[i], e = ((float *)expected)[i];
        if (!std::isfinite(a) || !std::isfinite(e) || fabsf(a - e) > tolerance * (1 + fabsf(e))) {
            printf("%s[%u] Metal %g CPU %g\n", name, i, a, e);
            throw std::runtime_error("Metal parity failure");
        }
    }
}

static void testOp(NnOpCode code, NnOpQuantType quant, bool alternate = false, bool wide = false) {
    NnNetConfigBuilder netBuilder(1, batches);
    NnNodeConfigBuilder nodeBuilder(0);
    NnSegmentConfigBuilder segment;
    NnFloatType inType = quant == F32_F32_F32 || quant == F32_F32_Q80 ? F_32 : F_Q80;
    NnFloatType outType = quant == F32_F32_Q80 || quant == Q80_Q80_Q80 ? F_Q80 : F_32;
    NnUint inWidth = code == OP_EMBEDDING ? 1 : code == OP_MERGE_ADD ? width * 2 : width;
    if (code == OP_MATMUL && !alternate) inWidth = 1056; // 33 packed blocks
    NnUint outWidth = code == OP_MOE_GATE ? 1 : code == OP_INV_RMS ? 4 :
        code == OP_MATMUL ? 17 : code == OP_GATED_DELTA_NET ? 132 : width;
    if (wide) {
        inWidth = 4096;
        outWidth = 36; // Four rows per SIMD group with a partial final threadgroup.
    }
    bool expert = code == OP_MATMUL && alternate;
    bool stacked = expert || code == OP_CAST || code == OP_SCALE || code == OP_MUL;
    NnUint inDepth = stacked || code == OP_MERGE_SUM ? 3 : 1;
    NnUint outDepth = stacked || code == OP_MOE_GATE || code == OP_REPEAT_Z ? 3 : 1;
    bool inPlace = code == OP_SILU || code == OP_GELU || code == OP_SOFTMAX || code == OP_ROPE ||
        (alternate && (code == OP_PARTIAL_ROPE || code == OP_CAUSAL_CONV1D || code == OP_SIGMOID_MUL));
    auto x = pointerBatchConfig(SRC_PIPE, netBuilder.addPipe("x", size3D(inType, inDepth, batches, inWidth)));
    auto y = inPlace ? x : pointerBatchConfig(SRC_PIPE,
        netBuilder.addPipe("y", size3D(outType, outDepth, code == OP_SHIFT ? 16 : batches, outWidth)));
    NnUint pos = netBuilder.addPipe("pos", size2D(F_32, batches, 1));
    NnUint cache = UINT32_MAX, indexes = UINT32_MAX;
    auto mode = alternate ? BATCH_MODE_LAST : BATCH_MODE_ALL;
    auto aux = [&](NnUint n) { return nodeBuilder.addBuffer("aux", size2D(F_32, batches, n)); };
    switch (code) {
    case OP_MERGE_ADD:
        segment.addOp(code, "op", 0, x, y, size0(), NnMergeAddOpCodeConfig{mode});
        break;
    case OP_EMBEDDING:
        segment.addOp(code, "op", 0, x, y, size2D(F_32, 8, width), NnEmbeddingOpConfig{});
        break;
    case OP_INV_RMS:
        segment.addOp(code, "op", 0, x, y, size0(), NnInvRmsOpConfig{1e-5f, 2, mode});
        break;
    case OP_RMS_NORM:
    case OP_RMS_NORM_ZERO_CENTERED: {
        NnUint cols = inType == F_Q80 ? 1 : 2;
        segment.addOp(code, "op", 0, x, y, size1D(F_32, width / cols), NnRmsNormOpConfig{aux(4), cols, mode});
        break;
    }
    case OP_MATMUL: {
        indexes = aux(3);
        auto weights = size3D(inType == F_Q80 ? F_Q40 : F_32, expert ? 5 : 1, inWidth, outWidth);
        segment.addOp(code, "op", 0, x, y, weights, NnMatmulOpConfig{expert ? 5u : 0u, expert ? 3u : 0u, indexes, mode});
        break;
    }
    case OP_ROPE:
    case OP_PARTIAL_ROPE: {
        auto type = alternate ? ROPE_FALCON : ROPE_LLAMA3_1;
        auto slice = sliceRope(type, width, 32, 1, 1, 16, 32, 10000, 0);
        cache = nodeBuilder.addBuffer("cache", slice.cacheSize);
        if (code == OP_ROPE)
            segment.addOp(code, "op", 0, x, y, size0(), NnRopeOpConfig{type, 1, pos, cache, 8, 1, 4, 8192, slice});
        else
            segment.addOp(code, "op", 0, x, y, size0(), NnPartialRopeOpConfig{1, pos, cache, 18, slice});
        break;
    }
    case OP_MULTIHEAD_ATT: {
        NnUint q = aux(width), k = aux(640), v = aux(640), att = aux(160);
        segment.addOp(code, "op", 0, x, y, size0(), NnMultiHeadAttOpConfig{
            2, 2, 1, 32, 80, width, 32, pos, q, k, v, att,
            alternate ? ATTENTION_MASK_BIDIRECTIONAL : ATTENTION_MASK_CAUSAL});
        break;
    }
    case OP_MUL:
        segment.addOp(code, "op", 0, x, y, size0(), NnMulOpCodeConfig{aux(inDepth * width)});
        break;
    case OP_SIGMOID_MUL:
        segment.addOp(code, "op", 0, x, y, size0(), NnSigmoidMulOpConfig{aux(width)});
        break;
    case OP_SCALE:
        segment.addOp(code, "op", 0, x, y, size0(), NnScaleOpCodeConfig{aux(inDepth)});
        break;
    case OP_CAST:
        segment.addOp(code, "op", 0, x, y, size0(), NnCastOpCodeConfig{mode});
        break;
    case OP_SHIFT:
        y.type = PNTR_RAW;
        segment.addOp(code, "op", 0, x, y, size0(), NnShiftOpCodeConfig{pos});
        break;
    case OP_MOE_GATE:
        indexes = aux(3);
        segment.addOp(code, "op", 0, x, y, size0(), NnMoeGateOpCodeConfig{3, alternate ? 0u : 1u, indexes});
        break;
    case OP_CAUSAL_CONV1D: {
        NnUint state = nodeBuilder.addBuffer("state", size2D(F_32, width, 3), true);
        segment.addOp(code, "op", 0, x, y, size2D(F_32, width, 3), NnCausalConv1DOpConfig{state, pos, 3, alternate ? 0u : 1u});
        break;
    }
    case OP_GATED_DELTA_NET: {
        NnUint state = nodeBuilder.addBuffer("state", size3D(F_32, 4, 32, 33), true);
        segment.addOp(code, "op", 0, x, y, size2D(F_32, 2, 4),
            NnGatedDeltaNetOpConfig{aux(width), aux(outWidth), aux(4), aux(4), state, pos, 2, 4, 32, 33});
        break;
    }
    case OP_SOFTMAX:
        segment.addOp(code, "op", 0, x, y, size0(), NnSoftmaxOpCodeConfig{});
        break;
    case OP_REPEAT_Z:
        segment.addOp(code, "op", 0, x, y, size0(), NnRepeatZOpCodeConfig{});
        break;
    case OP_MERGE_SUM:
        segment.addOp(code, "op", 0, x, y, size0(), NnMergeSumOpCodeConfig{});
        break;
    case OP_SILU: case OP_GELU:
        segment.addOp(code, "op", 0, x, y, size0(), NnSiluOpCodeConfig{});
        break;
    default: throw std::runtime_error("Missing Metal fixture");
    }
    nodeBuilder.addSegment(segment.build());
    auto net = netBuilder.build();
    auto node = nodeBuilder.build();
    std::unique_ptr<NnNetConfig, decltype(&releaseNetConfig)> netGuard(&net, releaseNetConfig);
    std::unique_ptr<NnNodeConfig, decltype(&releaseNodeConfig)> nodeGuard(&node, releaseNodeConfig);
    NnNetExecution cpuRun(1, &net), gpuRun(1, &net);
    auto *cpu = new NnCpuDevice(&net, &node, &cpuRun);
    // Force uneven weight chunks, including a split inside an expert matrix.
    NnSize limit = SIZE_MAX;
    if (code == OP_EMBEDDING) limit = 3 * getBytes(F_32, width);
    if (code == OP_MATMUL && !wide) limit = 7 * getBytes(inType == F_Q80 ? F_Q40 : F_32, inWidth);
    auto *gpu = new NnMetalDevice(0, &net, &node, &gpuRun, limit);
    std::vector<NnExecutorDevice> cpuDevices, gpuDevices;
    cpuDevices.emplace_back(cpu, -1, -1);
    gpuDevices.emplace_back(gpu, -1, -1);
    NnFakeNodeSynchronizer sync;
    NnExecutor reference(&net, &node, &cpuDevices, &cpuRun, &sync, false);
    NnExecutor metal(&net, &node, &gpuDevices, &gpuRun, &sync, false);
    auto weights = node.segments[0].ops[0].weightSize;
    assert(getOpQuantType(inType, weights.floatType, outType) == quant);
    if (weights.nBytes) {
        std::vector<NnByte> data(weights.nBytes);
        fill(data.data(), weights, 17);
        NnSize split = weights.nBytes / 2 + 1;
        for (auto *executor : {&reference, &metal}) {
            executor->loadWeight("op", 0, 0, split, data.data());
            executor->loadWeight("op", 0, split, data.size() - split, data.data() + split);
        }
    }
    for (NnUint i = 0; i < node.nBuffers; i++) {
        if (i == cache) continue;
        auto size = node.buffers[i].size;
        if (node.buffers[i].initZero) compare("initZero", gpu->buffers()[i], cpu->buffers[i], size, 0);
        fill(cpu->buffers[i], size, i + 2);
        if (i == indexes)
            for (NnUint j = 0; j < size.length; j++) ((float *)cpu->buffers[i])[j] = (j + 3) % 5;
        std::memcpy(gpu->buffers()[i], cpu->buffers[i], size.nBytes);
    }
    NnUint position = 0;
    for (NnUint count : {4, 2, 1, 4}) {
        if (count == 4 || (alternate && code == OP_MULTIHEAD_ATT)) position = 0;
        if (code == OP_MULTIHEAD_ATT && !alternate && count == 2) position = 65;
        cpuRun.setBatchSize(count);
        gpuRun.setBatchSize(count);
        fill(cpuRun.pipes[0], net.pipes[0].size, count);
        if (code == OP_CAST && quant == F32_F32_Q80) {
            float *data = (float *)cpuRun.pipes[0];
            std::memset(data, 0, 64 * sizeof(float));
            data[32] = 127; data[33] = -1.5f; data[34] = 2.5f;
        }
        for (NnUint b = 0; b < count; b++) {
            ((float *)cpuRun.pipes[pos])[b] = position++;
            if (code == OP_EMBEDDING) ((float *)cpuRun.pipes[0])[b] = b + 2;
        }
        if (!inPlace) fill(cpuRun.pipes[1], net.pipes[1].size, 23);
        for (NnUint i = 0; i < net.nPipes; i++)
            std::memcpy(gpuRun.pipes[i], cpuRun.pipes[i], net.pipes[i].size.nBytes);
        reference.forward();
        metal.forward();
        float tolerance = code == OP_MATMUL ? 1e-4f : 3e-5f;
        if (code == OP_SHIFT || (code == OP_CAST && inType == outType) || code == OP_EMBEDDING)
            tolerance = 0;
        compare("output", gpuRun.pipes[y.pointerIndex], cpuRun.pipes[y.pointerIndex], net.pipes[y.pointerIndex].size, tolerance);
        for (NnUint i = 0; i < node.nBuffers; i++)
            compare(node.buffers[i].name, gpu->buffers()[i], cpu->buffers[i], node.buffers[i].size, i == indexes ? 0 : tolerance);
    }
}

static void testPipeHandoff() {
    // The CPU produces and consumes a pipe modified in place on Metal.
    NnNetConfigBuilder netBuilder(2, batches);
    NnNodeConfigBuilder nodeBuilder(1);
    auto x = pointerBatchedSliceConfig(SRC_PIPE, netBuilder.addPipe("x", size2D(F_32, batches, 128)));
    auto y = pointerBatchedSliceConfig(SRC_PIPE, netBuilder.addPipe("y", size2D(F_32, batches, 128)));
    auto local = pointerBatchConfig(SRC_PIPE, netBuilder.addPipe("residual", size2D(F_32, batches, 64)));
    NnSegmentConfigBuilder before, add, save, after;
    before.addOp(OP_CAST, "load", 0, x, local, size0(), NnCastOpCodeConfig{});
    add.addOp(OP_MERGE_ADD, "add", 0, x, local, size0(), NnMergeAddOpCodeConfig{});
    add.addSync(local.pointerIndex, SYNC_WITH_ROOT);
    save.addOp(OP_CAST, "save", 0, local, y, size0(), NnCastOpCodeConfig{});
    after.addOp(OP_MERGE_ADD, "add2", 0, local, y, size0(), NnMergeAddOpCodeConfig{});
    nodeBuilder.addSegment(before.build());
    nodeBuilder.addSegment(add.build());
    nodeBuilder.addSegment(save.build());
    nodeBuilder.addSegment(after.build());
    auto net = netBuilder.build();
    auto node = nodeBuilder.build();
    std::unique_ptr<NnNetConfig, decltype(&releaseNetConfig)> netGuard(&net, releaseNetConfig);
    std::unique_ptr<NnNodeConfig, decltype(&releaseNodeConfig)> nodeGuard(&node, releaseNodeConfig);
    NnNetExecution run(1, &net);
    auto *gpu = new NnMetalDevice(0, &net, &node, &run);
    std::vector<NnExecutorDevice> devices;
    devices.emplace_back(gpu, 1, 2);
    devices.emplace_back(new NnCpuDevice(&net, &node, &run), -1, -1);
    // Simulate the root updating the pipe between two adjacent Metal segments.
    struct PipeSync : NnNodeSynchronizer {
        float *data;
        void sync(NnUint segment, NnUint, NnUint) override {
            assert(segment == 1);
            for (NnUint i = 0; i < 3 * 64; i++) data[i] += 1;
        }
    } sync;
    sync.data = (float *)run.pipes[local.pointerIndex];
    NnExecutor executor(&net, &node, &devices, &run, &sync, false);
    run.setBatchSize(3);
    for (NnUint i = 0; i < batches * 128; i++) {
        ((float *)run.pipes[0])[i] = i;
        ((float *)run.pipes[1])[i] = -1;
    }
    executor.forward();
    for (NnUint i = 0; i < batches * 128; i++)
        assert(((float *)run.pipes[1])[i] == (i / 128 < 3 && i % 128 >= 64 ? 4.0f * i + 2 : -1.0f));
}

// Exercise the real graph builders with small deterministic weights, without a model download.
static void testGraph(LlmGraph &graph, double rmsLimit, bool bidirectional = false) {
    auto *net = &graph.netConfig;
    auto *node = graph.nodeConfigs;
    NnNetExecution cpuRun(1, net), gpuRun(1, net);
    std::vector<NnExecutorDevice> cpuDevices, gpuDevices;
    cpuDevices.emplace_back(new NnCpuDevice(net, node, &cpuRun), -1, -1);
    gpuDevices.emplace_back(new NnMetalDevice(0, net, node, &gpuRun), -1, -1);
    NnFakeNodeSynchronizer sync;
    NnExecutor cpu(net, node, &cpuDevices, &cpuRun, &sync, false);
    NnExecutor gpu(net, node, &gpuDevices, &gpuRun, &sync, false);
    NnUint seed = 41;
    for (NnUint s = 0; s < node->nSegments; s++) {
        auto &segment = node->segments[s];
        for (NnUint i = 0; i < segment.nOps; i++) {
            auto &op = segment.ops[i];
            auto size = op.weightSize;
            if (!size.nBytes) continue;
            std::vector<float> data(size.length);
            for (float &v : data) {
                seed = 1664525u * seed + 1013904223u;
                v = float(seed >> 8) / 16777216.0f - 0.5f;
                if (op.code == OP_MATMUL) v *= 0.2f;
                if (op.code == OP_RMS_NORM) v += 1;
            }
            if (size.floatType == F_Q40) {
                std::vector<float> src(data);
                quantizeF32toQ40(src.data(), (NnBlockQ40 *)data.data(), size.length, 1, 0);
            }
            for (auto *executor : {&cpu, &gpu})
                executor->loadWeight(op.name, op.index, 0, size.nBytes, (NnByte *)data.data());
        }
    }
    NnUint pos = 0;
    for (NnUint count : {4, 1, 1, 1}) {
        for (auto *run : {&cpuRun, &gpuRun}) {
            run->setBatchSize(count);
            for (NnUint b = 0; b < count; b++) {
                ((float *)run->pipes[graph.positionPipeIndex])[b] = pos + b;
                ((float *)run->pipes[graph.tokenPipeIndex])[b] = pos + b + 5;
            }
        }
        cpu.forward();
        gpu.forward();
        NnUint out = graph.outputPipeIndex;
        double diff = 0, power = 0, peak = 0;
        for (NnUint i = 0; i < count * net->pipes[out].size.x; i++) {
            double e = ((float *)cpuRun.pipes[out])[i];
            double d = ((float *)gpuRun.pipes[out])[i] - e;
            diff += d * d;
            power += e * e;
            peak = std::max(peak, fabs(d));
        }
        double relative = sqrt(diff / power);
        printf("Logits relative RMS %g, maximum absolute error %g\n", relative, peak);
        if (!std::isfinite(relative) || relative > rmsLimit || peak > 3 * rmsLimit)
            throw std::runtime_error("Metal graph logits differ from CPU");
        if (!bidirectional) pos += count;
    }
}

static void testGraphs() {
    LlamaLlmHeader dense = {};
    dense.dim = dense.qDim = dense.hiddenDim = dense.vocabSize = 128;
    dense.nHeads = 4;
    dense.nLayers = dense.nKvHeads = 2;
    dense.headDim = 32;
    dense.kvDim = 64;
    dense.seqLen = 16;
    dense.normEpsilon = 1e-5f;
    dense.ropeTheta = 10000;
    dense.ropeScalingFactor = 1;
    dense.archType = LLAMA;
    dense.weightType = dense.syncType = F_32;
    testGraph(*getLlamaLlmModel().buildGraph(&dense, 1, batches), 1e-4);

    dense.archType = QWEN3_MOE;
    dense.ropeType = ROPE_FALCON;
    dense.nExperts = 4;
    dense.nActiveExperts = 2;
    dense.moeHiddenDim = 128;
    dense.weightType = F_Q40;
    dense.syncType = F_Q80;
    // Tiny SiLU differences can cross a Q80 rounding boundary between expert
    // projections. Bound accumulated drift separately from the packed-byte tests.
    testGraph(*getLlamaLlmModel().buildGraph(&dense, 1, batches), 0.02);

    Qwen35LlmHeader hybrid = {};
    hybrid.archType = QWEN35;
    hybrid.dim = hybrid.qDim = hybrid.hiddenDim = hybrid.vocabSize = 128;
    hybrid.nHeads = hybrid.linearNValueHeads = 4;
    hybrid.nLayers = hybrid.nKvHeads = hybrid.linearNKeyHeads = hybrid.fullAttentionInterval = 2;
    hybrid.linearConvKernelDim = 4;
    hybrid.headDim = hybrid.linearKeyHeadDim = hybrid.linearValueHeadDim = 32;
    hybrid.kvDim = 64;
    hybrid.seqLen = hybrid.rotaryDim = 16;
    hybrid.normEpsilon = 1e-6f;
    hybrid.ropeTheta = 10000;
    hybrid.weightType = F_Q40;
    hybrid.syncType = F_Q80;
    testGraph(*getQwen35LlmModel().buildGraph(&hybrid, 1, batches), 1e-4);
    hybrid.archType = QWEN35_STARTLUX_INSTANT;
    testGraph(*getQwen35LlmModel().buildGraph(&hybrid, 1, batches), 1e-4, true);
}

int main() {
    initQuants();
    NnUint count = 0;
    for (int i = 0; i < N_OP_CODES; i++) {
        for (int j = 0; j < N_OP_QUANTS; j++) {
            auto code = (NnOpCode)i;
            auto quant = (NnOpQuantType)j;
            bool cpu = getCpuOpForward(code, quant) != nullptr;
            assert(cpu == (getMetalKernel(code, quant) != nullptr));
            if (!cpu) continue;
            printf("Testing %s %s\n", opCodeToString(code), opQuantTypeToString(quant));
            fflush(stdout);
            testOp(code, quant);
            if (code == OP_MATMUL || code == OP_CAST || code == OP_ROPE || code == OP_PARTIAL_ROPE ||
                code == OP_CAUSAL_CONV1D || code == OP_SIGMOID_MUL || code == OP_MULTIHEAD_ATT ||
                code == OP_MOE_GATE || code == OP_RMS_NORM || code == OP_RMS_NORM_ZERO_CENTERED ||
                code == OP_INV_RMS || code == OP_MERGE_ADD)
                testOp(code, quant, true);
            count++;
        }
    }
    testOp(OP_MATMUL, Q80_Q40_F32, false, true);
    testOp(OP_MATMUL, Q80_Q40_F32, true, true);
    testPipeHandoff();
    testGraphs();
    printf("Passed %u CPU/Metal pairs, pipe handoff and full-device graph logits\n", count);
}
