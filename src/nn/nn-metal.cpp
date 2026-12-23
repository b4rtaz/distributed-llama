#import <Metal/Metal.h>
#include "nn-metal.hpp"
#include "nn-cpu-ops.hpp"
#include "metal/common.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace {
#include "../../nn-metal-lib.inc"
static_assert(sizeof(NnBlockQ80) == 34 && sizeof(NnBlockQ40) == 18, "Invalid block layout");
class MetalBatch;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;

std::runtime_error metalError(const char *action, NSError *error) {
    return std::runtime_error(std::string("Metal ") + action + ": " +
        (error ? error.localizedDescription.UTF8String : "unknown error"));
}
}

const char *getMetalKernel(NnOpCode code, NnOpQuantType quant) {
    if (quant == F32_F32_F32) {
        switch (code) {
        case OP_MERGE_ADD: return "merge_add";
        case OP_MERGE_SUM: return "merge_sum";
        case OP_EMBEDDING: return "embedding";
        case OP_INV_RMS: return "inv_rms";
        case OP_RMS_NORM:
        case OP_RMS_NORM_ZERO_CENTERED: return "rms_norm";
        case OP_MATMUL: return "matmul";
        case OP_ROPE:
        case OP_PARTIAL_ROPE: return "rope";
        case OP_MULTIHEAD_ATT: return "attention";
        case OP_GELU: return "gelu";
        case OP_SILU: return "silu";
        case OP_MUL: return "multiply";
        case OP_SIGMOID_MUL: return "sigmoid_mul";
        case OP_SCALE: return "scale";
        case OP_CAST: return "copy_f32";
        case OP_SHIFT: return "shift";
        case OP_SOFTMAX: return "softmax";
        case OP_MOE_GATE: return "moe_gate";
        case OP_CAUSAL_CONV1D: return "causal_conv";
        case OP_GATED_DELTA_NET: return "gated_delta";
        default: break;
        }
    } else if (quant == F32_F32_Q80) {
        if (code == OP_EMBEDDING) return "embedding_q80";
        if (code == OP_CAST || code == OP_REPEAT_Z) return "quantize";
    } else if (quant == Q80_Q80_F32) {
        if (code == OP_CAST) return "dequantize";
        if (code == OP_MERGE_ADD) return "merge_add_q80";
    } else if (quant == Q80_Q80_Q80 && code == OP_CAST) {
        return "copy_q80";
    } else if (quant == Q80_F32_F32 && code == OP_RMS_NORM) {
        return "rms_norm_q80";
    } else if (quant == Q80_Q40_F32 && code == OP_MATMUL) {
        return "matmul_q40";
    }
    return nullptr;
}

struct NnMetalContext {
    NnNetConfig *net;
    NnNodeConfig *node;
    NnNetExecution *execution;
    NnSize maxWeightBufferBytes;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    std::map<std::string, Pipeline> pipelines;
    std::vector<Buffer> buffers, pipes;
    std::vector<NnByte *> addresses;
    std::vector<NnByte> flags;
    std::weak_ptr<MetalBatch> lastBatch;
    uint nextSegment = 0;

    Buffer allocate(NnSize size, const char *name) {
        if (size > device.maxBufferLength)
            throw std::runtime_error(std::string("Metal buffer exceeds device limit: ") + name);
        Buffer buffer = [device newBufferWithLength:std::max<NnSize>(size, 4) options:MTLResourceStorageModeShared];
        if (!buffer)
            throw std::runtime_error(std::string("Metal allocation failed: ") + name);
        return buffer;
    }

    Pipeline pipeline(const char *name) {
        auto &result = pipelines[name];
        if (!result) {
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
            NSError *error = nil;
            result = [device newComputePipelineStateWithFunction:fn error:&error];
            if (!result) throw metalError(name, error);
            if (result.threadExecutionWidth != 32)
                throw std::runtime_error("Metal kernels require 32-lane SIMD groups");
        }
        return result;
    }

    NnMetalContext(uint index, NnNetConfig *net, NnNodeConfig *node, NnNetExecution *execution)
        : net(net), node(node), execution(execution), flags(node->nBuffers, 0) {
        @autoreleasepool {
            NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
            if (index >= devices.count) throw std::invalid_argument("Invalid Metal GPU index");
            device = devices[index];
            printf("Metal: %s\n", device.name.UTF8String);
            queue = [device newCommandQueue];
            if (!queue) throw std::runtime_error("Cannot create Metal command queue");
            dispatch_data_t data = dispatch_data_create(nn_metallib, nn_metallib_len, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            NSError *error = nil;
            library = [device newLibraryWithData:data error:&error];
            if (!library) throw metalError("library", error);
            for (uint i = 0; i < node->nBuffers; i++) {
                auto &config = node->buffers[i];
                Buffer buffer = allocate(config.size.nBytes, config.name);
                buffers.push_back(buffer);
                addresses.push_back((NnByte *)buffer.contents);
                if (config.initZero) std::memset(buffer.contents, 0, config.size.nBytes);
            }
            for (uint i = 0; i < net->nPipes; i++)
                pipes.push_back(allocate(net->pipes[i].size.nBytes, net->pipes[i].name));
        }
    }
};

namespace {
struct MetalWeight {
    Buffer buffer;
    uint firstRow, endRow;
};

struct MetalOp {
    const NnOpConfig *config;
    MetalParams params = {};
    Pipeline pipeline;
    Buffer input, output;
    std::vector<MetalWeight> weights;
    std::vector<Buffer> auxiliary;
    NnBatchMode mode = BATCH_MODE_ALL;
    NnSize threads, depth;
    bool sequential = false;
    uint positionPipe = UINT32_MAX;
    uint positionLimit = UINT32_MAX;
};

class MetalBatch {
    NnMetalContext &ctx;
    std::vector<MetalOp> ops;
    std::set<uint> uploads, rawPipes;

    void allocateWeights(MetalOp &op, const NnOpConfig &config) {
        const auto &size = config.weightSize;
        if (!size.nBytes) return;

        // Matrix storage is contiguous along K, embedding storage along the model dimension.
        NnSize rowBytes = size.nBytes;
        if (config.code == OP_MATMUL) rowBytes = getBytes(size.floatType, size.y);
        if (config.code == OP_EMBEDDING) rowBytes = getBytes(size.floatType, size.x);
        if (!rowBytes || rowBytes > ctx.maxWeightBufferBytes || size.nBytes % rowBytes)
            throw std::invalid_argument(std::string("Invalid Metal weight dimensions: ") + config.name);
        NnSize rows = size.nBytes / rowBytes;
        if (rows > UINT32_MAX) throw std::invalid_argument("Too many Metal weight rows");
        NnSize limit = ctx.maxWeightBufferBytes / rowBytes;
        for (NnSize first = 0; first < rows; first += limit) {
            NnSize end = std::min(first + limit, rows);
            Buffer buffer = ctx.allocate((end - first) * rowBytes, config.name);
            op.weights.push_back({buffer, uint(first), uint(end)});
        }
    }

    Buffer resolve(NnPointerConfig ptr, MetalView &view, NnSize3D &size) {
        uint index = ptr.pointerIndex;
        bool pipe = ptr.source == SRC_PIPE;
        size = pipe ? ctx.net->pipes[index].size : ctx.node->buffers[index].size;
        if (ptr.type == PNTR_RAW) {
            if (size.length > UINT32_MAX) throw std::invalid_argument("Metal raw view too large");
            if (pipe) rawPipes.insert(index);
            size = size1D(size.floatType, size.length);
        } else if (size.y != ctx.net->nBatches) {
            throw std::invalid_argument("Invalid Metal batch dimension");
        }
        view = {size.x, size.x, 0, size.z};
        if (ptr.type == PNTR_BATCHED_SLICE) {
            if (size.x % ctx.net->nNodes) throw std::invalid_argument("Invalid Metal slice");
            view.width /= ctx.net->nNodes;
            view.offset = view.width * ctx.node->nodeIndex;
            size = size3D(size.floatType, size.z, size.y, view.width);
        }
        if (view.width % getBlockSize(size.floatType))
            throw std::invalid_argument("Metal rows must contain whole quantization blocks");
        return pipe ? ctx.pipes.at(index) : ctx.buffers.at(index);
    }

    void prepare(MetalOp &op, NnOpConfig &config) {
        auto &p = op.params;
        op.config = &config;
        p.capacity = ctx.net->nBatches;
        NnCpuOpContext init = {};
        op.input = resolve(config.input, p.input, init.inputSize);
        op.output = resolve(config.output, p.output, init.outputSize);
        init.weightSize = config.weightSize;
        auto quant = getOpQuantType(init.inputSize.floatType, config.weightSize.floatType, init.outputSize.floatType);
        const char *kernel = getMetalKernel(config.code, quant);
        if (!kernel)
            throw std::invalid_argument(std::string("Unsupported Metal op ") + config.name + " " +
                opCodeToString(config.code) + "/" + opQuantTypeToString(quant));
        allocateWeights(op, config);

        // Reuse the CPU shape checks and one-time RoPE cache generation.
        if (auto setup = getCpuOpForwardInit(config.code, quant)) {
            init.name = config.name;
            init.opConfig = config.config;
            init.nBatches = p.capacity;
            init.bufferConfigs = ctx.node->buffers;
            init.pipeConfigs = ctx.net->pipes;
            init.buffers = ctx.addresses.data();
            init.bufferFlags = ctx.flags.data();
            init.pipes = ctx.execution->pipes;
            init.hasInputContinuousMemory = hasPointerContinuousMemory(&config.input);
            init.hasOutputContinuousMemory = hasPointerContinuousMemory(&config.output);
            setup(&init);
        }

        if (config.input.source == SRC_PIPE) uploads.insert(config.input.pointerIndex);
        if (config.output.source == SRC_PIPE && (config.code == OP_MERGE_ADD ||
            config.code == OP_SILU || config.code == OP_GELU || config.code == OP_SOFTMAX || config.code == OP_SHIFT))
            uploads.insert(config.output.pointerIndex);

        auto buffer = [&](uint index) { op.auxiliary.push_back(ctx.buffers.at(index)); };
        auto positions = [&](uint index, uint limit) {
            uploads.insert(index);
            op.positionPipe = index;
            op.positionLimit = limit;
            op.auxiliary.push_back(ctx.pipes.at(index));
        };
        op.threads = p.output.width;
        op.depth = p.output.depth;
        switch (config.code) {
        case OP_MERGE_ADD:
            op.mode = ((NnMergeAddOpCodeConfig *)config.config)->batchMode;
            break;
        case OP_CAST:
            op.mode = ((NnCastOpCodeConfig *)config.config)->batchMode;
            if (quant == Q80_Q80_Q80) op.threads /= 32;
            break;
        case OP_INV_RMS: {
            auto &c = *(NnInvRmsOpConfig *)config.config;
            op.mode = c.batchMode;
            p.epsilon = c.epsilon;
            p.columns = c.nColumns;
            op.threads = p.columns * 32;
            break;
        }
        case OP_RMS_NORM:
        case OP_RMS_NORM_ZERO_CENTERED: {
            auto &c = *(NnRmsNormOpConfig *)config.config;
            op.mode = c.batchMode;
            p.columns = c.nColumns;
            p.zeroCentered = config.code == OP_RMS_NORM_ZERO_CENTERED;
            p.rmsStride = ctx.node->buffers[c.invRmsBufferIndex].size.x;
            buffer(c.invRmsBufferIndex);
            break;
        }
        case OP_MATMUL: {
            auto &c = *(NnMatmulOpConfig *)config.config;
            op.mode = c.batchMode;
            p.activeExperts = c.nActiveExperts;
            if (p.activeExperts) buffer(c.activeExpertIndexesBufferIndex);
            else op.auxiliary.push_back(op.input); // unused binding for dense matrices
            // Reuse each activation across four rows without crossing a weight buffer boundary.
            uint rows = 1;
            if (quant == Q80_Q40_F32 && p.output.width % 4 == 0 && op.weights.size() == 1) {
                kernel = "matmul_q40_4";
                rows = 4;
            }
            op.threads = op.threads / rows * 32;
            break;
        }
        case OP_MUL: buffer(((NnMulOpCodeConfig *)config.config)->multiplierBufferIndex); break;
        case OP_SIGMOID_MUL: buffer(((NnSigmoidMulOpConfig *)config.config)->multiplierBufferIndex); break;
        case OP_SCALE: buffer(((NnScaleOpCodeConfig *)config.config)->scaleBufferIndex); break;
        case OP_SOFTMAX: op.threads = 32; break;
        case OP_MOE_GATE: {
            auto &c = *(NnMoeGateOpCodeConfig *)config.config;
            p.k = c.k;
            p.normalize = c.normTopk;
            buffer(c.indexesBufferIndex);
            op.depth = 1;
            break;
        }
        case OP_SHIFT:
            positions(((NnShiftOpCodeConfig *)config.config)->indexPipeIndex, p.output.width / p.input.width);
            op.threads = p.input.width;
            op.sequential = true;
            break;
        case OP_ROPE: {
            auto &c = *(NnRopeOpConfig *)config.config;
            positions(c.positionPipeIndex, c.slice.seqLen);
            buffer(c.ropeCacheBufferIndex);
            p.headDim = c.slice.headDim;
            if (c.type == ROPE_FALCON) {
                p.rotaryDim = p.headDim;
                p.cacheStride = p.headDim;
            } else {
                p.cacheStride = c.slice.sliceDim;
                p.shift = c.isQ ? c.slice.qShift : 0;
            }
            break;
        }
        case OP_PARTIAL_ROPE: {
            auto &c = *(NnPartialRopeOpConfig *)config.config;
            positions(c.positionPipeIndex, c.slice.seqLen);
            buffer(c.ropeCacheBufferIndex);
            p.headDim = c.slice.headDim;
            p.rotaryDim = c.rotaryDim;
            p.cacheStride = ctx.node->buffers[c.ropeCacheBufferIndex].size.x;
            break;
        }
        case OP_MULTIHEAD_ATT: {
            auto &c = *(NnMultiHeadAttOpConfig *)config.config;
            positions(c.positionPipeIndex, c.seqLen);
            buffer(c.queryBufferIndex);
            buffer(c.keyCacheBufferIndex);
            buffer(c.valueCacheBufferIndex);
            buffer(c.attBufferIndex);
            p.headDim = c.headDim;
            p.heads = c.nHeads0;
            p.kvMul = c.nHeads / c.nKvHeads;
            p.kvDim = c.kvDim0;
            p.seqLen = c.seqLen;
            p.bidirectional = c.attentionMask == ATTENTION_MASK_BIDIRECTIONAL;
            op.threads = p.heads * 32;
            break;
        }
        case OP_CAUSAL_CONV1D: {
            auto &c = *(NnCausalConv1DOpConfig *)config.config;
            positions(c.positionPipeIndex, UINT32_MAX);
            buffer(c.stateBufferIndex);
            p.kernelSize = c.kernelSize;
            p.applySilu = c.applySilu;
            op.sequential = true;
            break;
        }
        case OP_GATED_DELTA_NET: {
            auto &c = *(NnGatedDeltaNetOpConfig *)config.config;
            positions(c.positionPipeIndex, UINT32_MAX);
            buffer(c.recurrentStateBufferIndex);
            buffer(c.keyBufferIndex);
            buffer(c.valueBufferIndex);
            buffer(c.aBufferIndex);
            buffer(c.bBufferIndex);
            p.keyHeads = c.nKeyHeads;
            p.valueHeads = c.nValueHeads;
            p.headDim = c.keyHeadDim;
            p.valueDim = c.valueHeadDim;
            op.sequential = true;
            break;
        }
        default: break;
        }
        op.pipeline = ctx.pipeline(kernel);
    }

    void publish(const MetalOp &op, uint batchSize) {
        auto &ptr = op.config->output;
        if (ptr.source != SRC_PIPE) return;
        auto &v = op.params.output;
        auto type = ctx.net->pipes[ptr.pointerIndex].size.floatType;
        auto range = getBatchRange(ptr.type == PNTR_RAW ? 1 : batchSize, op.mode);
        NnSize bytes = getBytes(type, op.config->code == OP_INV_RMS ? op.params.columns : v.width);
        NnSize stride = getBytes(type, v.stride);
        for (uint z = 0; z < v.depth; z++) {
            for (uint b = range.begin; b < range.end; b++) {
                NnSize offset = (z * op.params.capacity + b) * stride + getBytes(type, v.offset);
                std::memcpy(ctx.execution->pipes[ptr.pointerIndex] + offset,
                    (NnByte *)op.output.contents + offset, bytes);
            }
        }
    }

    void validateIndices(uint batchSize) {
        for (const auto &op : ops) {
            auto &config = *op.config;
            if (op.positionPipe != UINT32_MAX) {
                auto pos = (float *)ctx.execution->pipes[op.positionPipe];
                for (uint b = 0; b < batchSize; b++) {
                    if (!(pos[b] >= 0 && double(pos[b]) < op.positionLimit && std::floor(pos[b]) == pos[b]) ||
                        (op.params.bidirectional && pos[b] != b))
                        throw std::runtime_error(std::string("Invalid Metal position: ") + config.name);
                }
            }
            if (config.code == OP_EMBEDDING) {
                auto tokens = (float *)op.input.contents;
                for (uint b = 0; b < batchSize; b++) {
                    float token = tokens[b * op.params.input.stride + op.params.input.offset];
                    if (!(token >= 0 && double(token) < config.weightSize.y && std::floor(token) == token))
                        throw std::runtime_error("Invalid Metal embedding token");
                }
            }
        }
    }

public:
    explicit MetalBatch(NnMetalContext &context) : ctx(context) {}

    uint append(NnSegmentConfig &segment) {
        uint first = ops.size();
        ops.resize(first + segment.nOps);
        @autoreleasepool {
            for (uint i = 0; i < segment.nOps; i++) prepare(ops[first + i], segment.ops[i]);
        }
        return first;
    }

    void loadWeight(uint index, NnSize offset, NnSize bytes, NnByte *src) {
        const auto &op = ops.at(index);
        const auto &weights = op.weights;
        NnSize length = op.config->weightSize.nBytes;
        if (weights.empty() || offset > length || bytes > length - offset)
            throw std::invalid_argument("Invalid Metal weight range");
        NnSize chunkBytes = weights.front().buffer.length;
        while (bytes) {
            Buffer buffer = weights.at(offset / chunkBytes).buffer;
            NnSize local = offset % chunkBytes;
            NnSize count = std::min(bytes, buffer.length - local);
            std::memcpy((NnByte *)buffer.contents + local, src, count);
            offset += count;
            src += count;
            bytes -= count;
        }
    }

    void forward(uint batchSize) {
        for (uint pipe : uploads) {
            auto &size = ctx.net->pipes[pipe].size;
            NnSize bytes = !rawPipes.count(pipe) && size.z == 1 && size.y == ctx.net->nBatches
                ? size.nBytes / size.y * batchSize : size.nBytes;
            std::memcpy(ctx.pipes[pipe].contents, ctx.execution->pipes[pipe], bytes);
        }
        validateIndices(batchSize);
        @autoreleasepool {
            id<MTLCommandBuffer> command = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!encoder) throw std::runtime_error("Cannot encode Metal commands");
            for (auto &op : ops) {
                auto &p = op.params;
                p.batchSize = batchSize;
                p.first = getBatchRange(batchSize, op.mode).begin;
                [encoder setComputePipelineState:op.pipeline];
                [encoder setBuffer:op.input offset:0 atIndex:1];
                [encoder setBuffer:op.output offset:0 atIndex:2];
                for (uint j = 0; j < op.auxiliary.size(); j++)
                    [encoder setBuffer:op.auxiliary[j] offset:0 atIndex:4 + j];
                MTLSize grid = MTLSizeMake(op.threads, op.sequential ? 1 : batchSize - p.first, op.depth);
                for (NnSize j = 0; j < std::max<NnSize>(1, op.weights.size()); j++) {
                    if (!op.weights.empty()) {
                        const auto &weight = op.weights[j];
                        p.firstWeightRow = weight.firstRow;
                        p.endWeightRow = weight.endRow;
                        [encoder setBuffer:weight.buffer offset:0 atIndex:3];
                    }
                    [encoder setBytes:&p length:sizeof(p) atIndex:0];
                    [encoder dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted)
                throw metalError("execution", command.error);
        }
        for (const auto &op : ops) publish(op, batchSize);
    }
};

class MetalSegment : public NnDeviceSegment {
    std::shared_ptr<MetalBatch> batch;
    uint first;
public:
    MetalSegment(std::shared_ptr<MetalBatch> batch, NnSegmentConfig &segment)
        : batch(batch), first(batch->append(segment)) {}

    void loadWeight(uint index, NnSize offset, NnSize bytes, NnByte *src) override {
        batch->loadWeight(first + index, offset, bytes, src);
    }

    void forward(uint index, uint nThreads, uint threadIndex, uint batchSize) override {
        // The executor visits each op in order. Only the first submits the batch.
        if (!first && !index && !threadIndex) batch->forward(batchSize);
    }
};
}

NnMetalDevice::NnMetalDevice(uint index, NnNetConfig *net, NnNodeConfig *node, NnNetExecution *execution,
    NnSize maxWeightBufferBytes)
    : context(new NnMetalContext(index, net, node, execution)) {
    context->maxWeightBufferBytes = std::min(maxWeightBufferBytes, context->device.maxBufferLength);
}

NnMetalDevice::~NnMetalDevice() = default;

NnByte **NnMetalDevice::buffers() {
    return context->addresses.data();
}

NnDeviceSegment *NnMetalDevice::createSegment(uint index) {
    // Only adjacent, single-node segments can skip the host synchronization boundary.
    auto batch = context->lastBatch.lock();
    if (!batch || context->net->nNodes != 1 || context->nextSegment != index)
        batch = std::make_shared<MetalBatch>(*context);
    context->lastBatch = batch;
    context->nextSegment = index + 1;
    return new MetalSegment(batch, context->node->segments[index]);
}
