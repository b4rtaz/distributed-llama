CXX = g++
CXXFLAGS = -std=c++11 -Werror -Wformat -Werror=format-security 

ifndef TERMUX_VERSION
	CXXFLAGS += -march=native -mtune=native
endif

ifdef DEBUG
	CXXFLAGS += -g -fsanitize=address
else
	CXXFLAGS += -O3
endif

ifdef WVLA
	CXXFLAGS += -Wvla-extension
endif

ifeq ($(DLLAMA_METAL),1)
ifneq ($(shell uname -s),Darwin)
$(error DLLAMA_METAL requires macOS)
endif
ifdef DLLAMA_VULKAN
$(error Select only one of DLLAMA_METAL and DLLAMA_VULKAN)
endif
    CXXFLAGS += -DDLLAMA_METAL
    LIBS += -framework Metal -framework Foundation
    DEPS += nn-metal.o
    METAL_DIR = src/nn/metal
    METAL_AIR = $(patsubst %.metal,%.air,$(wildcard $(METAL_DIR)/*.metal))
endif

ifdef DLLAMA_VULKAN
	CGLSLC = glslc

ifeq ($(OS),Windows_NT)
	LIBS += -L$(VK_SDK_PATH)\lib -lvulkan-1
	CXXFLAGS += -DDLLAMA_VULKAN -I$(VK_SDK_PATH)\include
else
	LIBS += -lvulkan
	CXXFLAGS += -DDLLAMA_VULKAN
endif

	DEPS += nn-vulkan.o
endif

CLEAN_FILES = *.o dllama dllama-api systemone-api *-test *.exe src/nn/metal/*.air nn.metallib nn-metal-lib.inc
ifeq ($(OS),Windows_NT)
    LIBS += -lws2_32
    DELETE_CMD = del /f
    CLEAN_FILES := $(subst /,\,$(CLEAN_FILES))
else
    LIBS += -lpthread
    DELETE_CMD = rm -fv
endif

SOCKET_OBJ = nn-socket.o
ifeq ($(DLLAMA_RDMA),1)
ifeq ($(DLLAMA_RDMA_VERBS),1)
$(error Select only one of DLLAMA_RDMA and DLLAMA_RDMA_VERBS)
endif
    SOCKET_OBJ = nn-socket-rdma.o
    SOCKET_FLAGS = -DDLLAMA_RDMA
    LIBS += -lrdmacm
else ifeq ($(DLLAMA_RDMA_VERBS),1)
    SOCKET_OBJ = nn-socket-verbs.o
    SOCKET_FLAGS = -DDLLAMA_RDMA_VERBS
    LIBS += -lrdma -lz
endif

.PHONY: clean dllama dllama-api systemone-api

clean:
	$(DELETE_CMD) $(CLEAN_FILES)

# nn
nn-quants.o: src/nn/nn-quants.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
nn-core.o: src/nn/nn-core.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
nn-executor.o: src/nn/nn-executor.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
$(SOCKET_OBJ): src/nn/nn-socket.cpp
	$(CXX) $(CXXFLAGS) $(SOCKET_FLAGS) -c $^ -o $@
nn-network.o: src/nn/nn-network.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
llamafile-sgemm.o: src/nn/llamafile/sgemm.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
nn-cpu-ops.o: src/nn/nn-cpu-ops.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
nn-cpu.o: src/nn/nn-cpu.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
nn-cpu-test: src/nn/nn-cpu-test.cpp nn-quants.o nn-core.o nn-executor.o llamafile-sgemm.o nn-cpu-ops.o nn-cpu.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)
nn-cpu-ops-test: src/nn/nn-cpu-ops-test.cpp nn-quants.o nn-core.o nn-executor.o llamafile-sgemm.o nn-cpu.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)
nn-vulkan.o: src/nn/nn-vulkan.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@

ifdef DLLAMA_VULKAN
VULKAN_SHADER_SRCS := $(wildcard src/nn/vulkan/*.comp)
VULKAN_SHADER_BINS := $(VULKAN_SHADER_SRCS:.comp=.spv)
DEPS += $(VULKAN_SHADER_BINS)

%.spv: %.comp
	$(CGLSLC) -c $< -o $@ --target-env=vulkan1.2
nn-vulkan-test: src/nn/nn-vulkan-test.cpp nn-quants.o nn-core.o nn-executor.o nn-vulkan.o nn-cpu.o nn-cpu-ops.o llamafile-sgemm.o ${DEPS}
	$(CXX) $(CXXFLAGS) $(filter-out %.spv, $^) -o $@ $(LIBS)
endif

ifeq ($(DLLAMA_METAL),1)
$(METAL_DIR)/%.air: $(METAL_DIR)/%.metal $(METAL_DIR)/common.h
	xcrun -sdk macosx metal -fno-fast-math -c $< -o $@
nn.metallib: $(METAL_AIR)
	xcrun -sdk macosx metallib $^ -o $@
nn-metal-lib.inc: nn.metallib
	xxd -i $< > $@
nn-metal.o: src/nn/nn-metal.cpp src/nn/nn-metal.hpp $(METAL_DIR)/common.h nn-metal-lib.inc
	$(CXX) $(CXXFLAGS) -x objective-c++ -fobjc-arc -c $< -o $@
nn-metal-test: src/nn/nn-metal-test.cpp graph.o llama-graph.o qwen35-graph.o nn-network.o $(SOCKET_OBJ) nn-quants.o nn-core.o nn-executor.o nn-metal.o nn-cpu.o nn-cpu-ops.o llamafile-sgemm.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)
endif

# llm
tokenizer.o: src/tokenizer.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
graph.o: src/graphs/graph.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
llama-graph.o: src/graphs/llama-graph.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
qwen35-graph.o: src/graphs/qwen35-graph.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
app.o: src/app.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
http.o: src/http.cpp
	$(CXX) $(CXXFLAGS) -c $^ -o $@
tokenizer-test: src/tokenizer-test.cpp nn-quants.o nn-core.o llamafile-sgemm.o nn-cpu-ops.o tokenizer.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LIBS)
dllama: src/dllama.cpp nn-quants.o nn-core.o nn-executor.o nn-network.o $(SOCKET_OBJ) llamafile-sgemm.o nn-cpu-ops.o nn-cpu.o tokenizer.o graph.o llama-graph.o qwen35-graph.o app.o ${DEPS}
	$(CXX) $(CXXFLAGS) $(filter-out %.spv, $^) -o $@ $(LIBS)
dllama-api: src/dllama-api.cpp nn-quants.o nn-core.o nn-executor.o nn-network.o $(SOCKET_OBJ) llamafile-sgemm.o nn-cpu-ops.o nn-cpu.o tokenizer.o graph.o llama-graph.o qwen35-graph.o app.o http.o ${DEPS}
	$(CXX) $(CXXFLAGS) $(filter-out %.spv, $^) -o $@ $(LIBS)
systemone-api: src/systemone-api.cpp nn-quants.o nn-core.o nn-executor.o nn-network.o $(SOCKET_OBJ) llamafile-sgemm.o nn-cpu-ops.o nn-cpu.o tokenizer.o graph.o llama-graph.o qwen35-graph.o app.o http.o ${DEPS}
	$(CXX) $(CXXFLAGS) $(filter-out %.spv, $^) -o $@ $(LIBS)
