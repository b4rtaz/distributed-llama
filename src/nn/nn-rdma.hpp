#ifndef NN_RDMA_H
#define NN_RDMA_H

#include "nn-socket.hpp"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <rdma/rsocket.h>

class NnRdmaSocket final : public NnSocket {
    int fd;

    explicit NnRdmaSocket(int fd) : fd(fd) {
        if (fd < 0)
            throw NnConnectionSocketException("Cannot create RDMA socket: " + std::string(strerror(errno)));
    }

    static std::unique_ptr<NnRdmaSocket> open() {
        return std::unique_ptr<NnRdmaSocket>(new NnRdmaSocket(rsocket(AF_INET, SOCK_STREAM, 0)));
    }

    NnSize writeSome(const void *data, NnSize size) override {
        return transferResult(rsend(fd, data, size, 0));
    }

public:
    void sendWorkerIndex(NnUint index) override {
        write(&index, sizeof(index));
    }

    NnUint readWorkerIndex(NnUint) override {
        NnUint index;
        read(&index, sizeof(index));
        return index;
    }

    ~NnRdmaSocket() override {
        rclose(fd);
    }

    static std::unique_ptr<NnRdmaSocket> connect(const char *host, int port) {
        sockaddr_in addr = resolve(host, port);
        auto socket = open();
        if (rconnect(socket->fd, (sockaddr *)&addr, sizeof(addr)) < 0)
            throw NnConnectionSocketException("Cannot connect via RDMA: " + std::string(strerror(errno)));
        return socket;
    }

    static std::unique_ptr<NnRdmaSocket> serve(const char *host, int port) {
        sockaddr_in addr = bindAddress(host, port);
        auto server = open();
        if (rbind(server->fd, (sockaddr *)&addr, sizeof(addr)) < 0 || rlisten(server->fd, SOMAXCONN) < 0)
            throw NnConnectionSocketException("Cannot listen on RDMA port: " + std::string(strerror(errno)));
        printf("Listening on %s:%d (RDMA)...\n", host, port);
        return server;
    }

    std::unique_ptr<NnSocket> accept() override {
        int client = raccept(fd, nullptr, nullptr);
        if (client < 0)
            throw NnConnectionSocketException("Cannot accept RDMA connection: " + std::string(strerror(errno)));
        return std::unique_ptr<NnRdmaSocket>(new NnRdmaSocket(client));
    }

    void setNonBlocking(bool enabled) override {
        if (rfcntl(fd, F_SETFL, enabled ? O_NONBLOCK : 0) < 0)
            throw NnConnectionSocketException("Cannot set RDMA blocking mode");
    }

    NnSize readSome(void *data, NnSize size) override {
        return transferResult(rrecv(fd, data, size, 0));
    }
};

#endif
