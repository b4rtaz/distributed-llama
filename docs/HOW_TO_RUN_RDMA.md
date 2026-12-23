# How to Run Distributed Llama with RDMA

RDMA support is experimental.

Build the root and all workers with the same transport. TCP is the default.
HTTP clients always use TCP. The two RDMA flags are mutually exclusive.

| Peer transport | Build command |
| --- | --- |
| TCP | `make dllama dllama-api` |
| Linux rsockets | `make DLLAMA_RDMA=1 dllama dllama-api` |
| macOS Thunderbolt Verbs | `make DLLAMA_RDMA_VERBS=1 dllama dllama-api` |

For Linux, install `librdmacm-dev` and `rdma-core` on Debian or Ubuntu and configure an RDMA interface.

For two Macs, use Apple silicon with Thunderbolt 5, macOS 26.2 or newer, and an SDK containing `infiniband/verbs.h` and `librdma.tbd`. Connect the Macs directly. Follow [Apple TN3205](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt) to enable RDMA on both Macs. Check `ibv_devices` and `ibv_devinfo -v` for an active port and its IPv4 address.

The Verbs backend uses TCP for connection setup and disconnect detection. Send worker traffic to the Thunderbolt IPv4 address. The backend matches the local TCP address to an RDMA port. If a bridge obscures the match, set `export DLLAMA_RDMA_DEVICE=rdma_en2` on the affected Mac, substituting the name from `ibv_devices`. This override applies to every peer in that process.

Start the workers and root using the [usual worker and inference commands](./HOW_TO_RUN_LINUX_MACOS_WIN.md).

The Verbs backend checks sequence numbers and CRCs and waits for an acknowledgment per data frame. It fails the connection on transfer errors or a 60-second send or acknowledgment timeout. Performance on physical Thunderbolt hardware is unverified.
