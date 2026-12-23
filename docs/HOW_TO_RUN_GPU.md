# How to Run Distributed Llama on 🧠 GPU

Build Distributed Llama with either Metal or Vulkan. It runs on CPU by default.

Before you start here, please check how to build and run Distributed Llama on CPU:
* [🍓 How to Run on Raspberry Pi](./HOW_TO_RUN_RASPBERRYPI.md)
* [💻 How to Run on Linux, MacOS or Windows](./HOW_TO_RUN_LINUX_MACOS_WIN.md)

## Metal on Apple Silicon

Install Xcode with the Metal toolchain, then build and test Metal support.

```bash
make DLLAMA_METAL=1 -j4 dllama dllama-api systemone-api nn-metal-test
./nn-metal-test
```

Avoid `--gpu-segments` with Metal for now. Splitting layers between CPU and GPU can produce incorrect results.

## Vulkan

1. Install Vulkan SDK for your platform.
  * Linux: please check [this article](https://vulkan.lunarg.com/doc/view/latest/linux/getting_started_ubuntu.html).
  * MacOS: download SDK [here](https://vulkan.lunarg.com/sdk/home#mac).
2. Build Distributed Llama with GPU support:

```bash
DLLAMA_VULKAN=1 make dllama
DLLAMA_VULKAN=1 make dllama-api
```

## Run on GPU

For either backend, add `--nthreads 1 --gpu-index 0` to use the first GPU. You can enable GPU support independently on each node.

```bash
./dllama inference ... --nthreads 1 --gpu-index 0
./dllama chat      ... --nthreads 1 --gpu-index 0
./dllama worker    ... --nthreads 1 --gpu-index 0
./dllama-api       ... --nthreads 1 --gpu-index 0
```
