#ifndef NN_METAL_H
#define NN_METAL_H

#include "nn-executor.hpp"

struct NnMetalContext;

class NnMetalDevice : public NnDevice {
    std::unique_ptr<NnMetalContext> context;
public:
    NnMetalDevice(NnUint gpuIndex, NnNetConfig *net, NnNodeConfig *node, NnNetExecution *execution,
        NnSize maxWeightBufferBytes = SIZE_MAX);
    ~NnMetalDevice() override;
    NnUint maxNThreads() override { return 1; }
    NnDeviceSegment *createSegment(NnUint segmentIndex) override;
    NnByte **buffers();
};

const char *getMetalKernel(NnOpCode code, NnOpQuantType quant);

#endif
