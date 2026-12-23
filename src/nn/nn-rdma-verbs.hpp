#ifndef NN_RDMA_VERBS_H
#define NN_RDMA_VERBS_H

// Private implementation included only by nn-socket.cpp.
// Apple TN3205: RDMA over Thunderbolt uses UC queue pairs and two-sided I/O.
#include "nn-socket.hpp"
#include <arpa/inet.h>
#include <poll.h>
#include <unistd.h>
#include <infiniband/verbs.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <zlib.h>

class NnRdmaVerbsSocket final : public NnSocket {
    using Clock = std::chrono::steady_clock;
    // Each posted receive and matching send must span the same number of
    // Thunderbolt frames. Reserve one frame for TX and the rest for RX.
    enum : unsigned { frameSize = 4096, depth = 16, headerSize = 12 };
    std::unique_ptr<NnTcpSocket> control;
    ibv_context *context = nullptr;
    ibv_pd *pd = nullptr;
    ibv_mr *mr = nullptr;
    ibv_cq *tx = nullptr;
    ibv_cq *rx = nullptr;
    ibv_qp *qp = nullptr;
    NnByte *buffer = nullptr;
    bool nonBlocking = false;
    NnUint sendSeq = 0;
    NnUint recvSeq = 0;
    NnSize outstanding = 0;
    bool acknowledged = false;
    Clock::time_point deadline;
    Clock::time_point nextCheck;
    Clock::time_point idleSince;
    std::deque<std::vector<NnByte>> incoming;
    NnSize offset = 0;

    explicit NnRdmaVerbsSocket(std::unique_ptr<NnTcpSocket> socket)
        : control(std::move(socket)) {}

    // Select the controller paired with the local Thunderbolt IPv4 address.
    // A bridge can obscure the physical interface, so allow an explicit name.
    int selectDevice(ibv_gid &gid, uint16_t &lid) {
        sockaddr_in local = {};
        socklen_t len = sizeof(local);
        if (getsockname(control->fd, (sockaddr *)&local, &len) != 0)
            throw NnConnectionSocketException("Cannot determine local Thunderbolt address");
        const char *name = std::getenv("DLLAMA_RDMA_DEVICE");
        int count = 0;
        std::unique_ptr<ibv_device *, decltype(&ibv_free_device_list)> devices(
            ibv_get_device_list(&count), ibv_free_device_list);
        if (!devices || !count)
            throw NnConnectionSocketException("No RDMA devices found. Check ibv_devices");
        for (int i = 0; i < count; ++i) {
            ibv_device *device = devices.get()[i];
            if (name && strcmp(name, ibv_get_device_name(device)) != 0)
                continue;
            context = ibv_open_device(device);
            if (!context)
                continue;
            ibv_port_attr port = {};
            if (!ibv_query_port(context, 1, &port) && port.state == IBV_PORT_ACTIVE) {
                for (int index = 0; index < port.gid_tbl_len; ++index) {
                    if (ibv_query_gid(context, 1, index, &gid))
                        continue;
                    static const NnByte prefix[12] = {0,0,0,0,0,0,0,0,0,0,255,255};
                    if (memcmp(gid.raw, prefix, sizeof(prefix)) != 0)
                        continue;
                    if (!name && memcmp(gid.raw + 12, &local.sin_addr, 4) != 0)
                        continue;
                    lid = port.lid;
                    return index;
                }
            }
            ibv_close_device(context);
            context = nullptr;
        }
        throw NnConnectionSocketException("No active RDMA port matches the TCP route. Check DLLAMA_RDMA_DEVICE");
    }

    void allocateQueues() {
        const NnSize page = getpagesize();
        const NnSize bytes = ((depth + 1) * frameSize + page - 1) / page * page;
        void *memory = nullptr;
        if (posix_memalign(&memory, page, bytes))
            throw std::bad_alloc();
        buffer = static_cast<NnByte *>(memory);
        pd = ibv_alloc_pd(context);
        if (!pd || !(mr = ibv_reg_mr(pd, buffer, bytes, IBV_ACCESS_LOCAL_WRITE)))
            throw NnConnectionSocketException("Cannot register RDMA buffers");
        tx = ibv_create_cq(context, depth + 1, nullptr, nullptr, 0);
        rx = ibv_create_cq(context, depth + 1, nullptr, nullptr, 0);
        if (!tx || !rx)
            throw NnConnectionSocketException("Cannot create RDMA completion queues");
        ibv_qp_init_attr init = {};
        init.qp_type = IBV_QPT_UC;
        init.send_cq = tx;
        init.recv_cq = rx;
        init.cap.max_send_wr = init.cap.max_recv_wr = depth;
        init.cap.max_send_sge = init.cap.max_recv_sge = 1;
        qp = ibv_create_qp(pd, &init);
        ibv_qp_attr attr = {};
        if (!qp || ibv_query_qp(qp, &attr, IBV_QP_CAP, &init) || init.cap.max_recv_wr < depth)
            throw NnConnectionSocketException("Cannot allocate RDMA queue pair");
        attr = {};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = 1;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
            throw NnConnectionSocketException("Cannot initialize RDMA queue pair");
    }

    void setup() {
        ibv_gid gid = {};
        uint16_t lid = 0;
        int index = selectDevice(gid, lid);
        allocateQueues();

        // The TCP connection stays open for disconnect detection.
        NnUint psn = arc4random() & 0x00ffffff;
        NnUint local[] = {htonl(0x444c5601), htonl(qp->qp_num), htonl(psn), htonl(lid)};
        NnUint peer[4];
        ibv_gid remote = {};
        control->write(local, sizeof(local));
        control->write(gid.raw, sizeof(gid.raw));
        control->read(peer, sizeof(peer));
        if (peer[0] != local[0])
            throw NnConnectionSocketException("Incompatible RDMA peer");
        control->read(remote.raw, sizeof(remote.raw));

        ibv_qp_attr attr = {};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = IBV_MTU_4096;
        attr.rq_psn = ntohl(peer[2]);
        attr.dest_qp_num = ntohl(peer[1]);
        attr.ah_attr.dlid = ntohl(peer[3]);
        attr.ah_attr.port_num = 1;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.dgid = remote;
        attr.ah_attr.grh.sgid_index = index;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN))
            throw NnConnectionSocketException("Cannot enter RDMA receive state");
        attr = {};
        attr.qp_state = IBV_QPS_RTS;
        attr.sq_psn = psn;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_SQ_PSN))
            throw NnConnectionSocketException("Cannot enter RDMA send state");
        for (unsigned slot = 1; slot <= depth; ++slot)
            postReceive(slot);
        control->writeAck();
        control->readAck();
    }

    void postReceive(unsigned slot) {
        ibv_sge sge = {};
        sge.addr = reinterpret_cast<uintptr_t>(buffer + slot * frameSize);
        sge.length = frameSize;
        sge.lkey = mr->lkey;
        ibv_recv_wr wr = {};
        wr.wr_id = slot;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        ibv_recv_wr *bad = nullptr;
        if (ibv_post_recv(qp, &wr, &bad))
            throw NnTransferSocketException(0, "Cannot post RDMA receive");
    }

    static bool completed(ibv_cq *cq, ibv_wc &wc) {
        int count = ibv_poll_cq(cq, 1, &wc);
        if (count < 0 || (count && wc.status != IBV_WC_SUCCESS))
            throw NnTransferSocketException(0, "RDMA completion failed");
        return count != 0;
    }

    void checkControl() {
        auto now = Clock::now();
        if (now < nextCheck)
            return;
        nextCheck = now + std::chrono::milliseconds(10);
        pollfd event = {control->fd, POLLIN, 0};
        int result = poll(&event, 1, 0);
        if (result > 0 || (result < 0 && errno != EINTR))
            throw NnTransferSocketException(0, "RDMA peer disconnected");
    }

    // One sequence number per direction. A zero payload acknowledges a frame.
    // UC reports local completion only, so also verify the peer's CRC and ACK.
    void sendFrame(NnUint seq, const void *data, NnUint size) {
        NnUint header[] = {htonl(seq), htonl(size), 0};
        memcpy(buffer, header, headerSize);
        if (size)
            memcpy(buffer + headerSize, data, size);
        NnUint checksum = htonl(crc32(0, buffer, headerSize + size));
        memcpy(buffer + 8, &checksum, sizeof(checksum));

        ibv_sge sge = {};
        sge.addr = reinterpret_cast<uintptr_t>(buffer);
        sge.length = headerSize + size;
        sge.lkey = mr->lkey;
        ibv_send_wr wr = {};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED;
        ibv_send_wr *bad = nullptr;
        if (ibv_post_send(qp, &wr, &bad))
            throw NnTransferSocketException(0, "Cannot post RDMA send");
        ibv_wc wc = {};
        auto limit = Clock::now() + std::chrono::seconds(60);
        while (!completed(tx, wc)) {
            checkControl();
            if (Clock::now() >= limit)
                throw NnTransferSocketException(0, "RDMA send timed out");
        }
    }

    void progress() {
        ibv_wc wc = {};
        if (!completed(rx, wc)) {
            checkControl();
            if (!nonBlocking && !outstanding && Clock::now() - idleSince > std::chrono::milliseconds(1))
                usleep(50);
            return;
        }
        idleSince = Clock::now();
        if (!wc.wr_id || wc.wr_id > depth || wc.byte_len < headerSize || wc.byte_len > frameSize)
            throw NnTransferSocketException(0, "Invalid RDMA receive completion");
        NnByte *frame = buffer + wc.wr_id * frameSize;
        NnUint header[3];
        memcpy(header, frame, headerSize);
        NnUint seq = ntohl(header[0]);
        NnUint size = ntohl(header[1]);
        memset(frame + 8, 0, 4);
        if (size != wc.byte_len - headerSize || ntohl(header[2]) != crc32(0, frame, wc.byte_len))
            throw NnTransferSocketException(0, "Corrupt RDMA frame");
        if (size == 0) {
            if (!outstanding || seq != sendSeq || acknowledged)
                throw NnTransferSocketException(0, "Unexpected RDMA acknowledgment");
            acknowledged = true;
        } else {
            if (seq != recvSeq++)
                throw NnTransferSocketException(0, "Missing or out-of-order RDMA frame");
            incoming.emplace_back(frame + headerSize, frame + headerSize + size);
        }
        postReceive(wc.wr_id);
        if (size)
            sendFrame(seq, nullptr, 0);
    }

    NnSize writeSome(const void *data, NnSize size) override {
        if (!outstanding) {
            outstanding = std::min<NnSize>(size, frameSize - headerSize);
            sendFrame(sendSeq, data, outstanding);
            deadline = Clock::now() + std::chrono::seconds(60);
        }
        // Progress incoming data even when both peers start by writing.
        if (!acknowledged)
            progress();
        if (!acknowledged) {
            if (Clock::now() >= deadline)
                throw NnTransferSocketException(0, "RDMA acknowledgment timed out");
            return 0;
        }
        ++sendSeq;
        acknowledged = false;
        NnSize count = outstanding;
        outstanding = 0;
        return count;
    }

public:
    ~NnRdmaVerbsSocket() override {
        if (qp) ibv_destroy_qp(qp);
        if (tx) ibv_destroy_cq(tx);
        if (rx) ibv_destroy_cq(rx);
        if (mr) ibv_dereg_mr(mr);
        if (pd) ibv_dealloc_pd(pd);
        if (context) ibv_close_device(context);
        free(buffer);
    }

    static std::unique_ptr<NnRdmaVerbsSocket> serve(const char *host, int port) {
        return std::unique_ptr<NnRdmaVerbsSocket>(new NnRdmaVerbsSocket(NnTcpSocket::serve(host, port)));
    }

    static std::unique_ptr<NnRdmaVerbsSocket> connect(const char *host, int port) {
        std::unique_ptr<NnRdmaVerbsSocket> socket(new NnRdmaVerbsSocket(NnTcpSocket::connect(host, port)));
        socket->setup();
        return socket;
    }

    std::unique_ptr<NnSocket> accept() override {
        std::unique_ptr<NnRdmaVerbsSocket> socket(new NnRdmaVerbsSocket(control->accept(false)));
        socket->setup();
        return socket;
    }

    void sendWorkerIndex(NnUint index) override { write(&index, sizeof(index)); }
    NnUint readWorkerIndex(NnUint) override {
        NnUint index;
        read(&index, sizeof(index));
        return index;
    }

    void setNonBlocking(bool enabled) override { nonBlocking = enabled; }

    NnSize readSome(void *data, NnSize size) override {
        if (incoming.empty())
            progress();
        if (incoming.empty())
            return 0;
        const auto &frame = incoming.front();
        NnSize count = std::min(size, frame.size() - offset);
        memcpy(data, frame.data() + offset, count);
        offset += count;
        if (offset == frame.size()) {
            incoming.pop_front();
            offset = 0;
        }
        return count;
    }
};

#endif
