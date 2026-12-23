#ifndef NN_SOCKET_H
#define NN_SOCKET_H

#include <atomic>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif
#include "nn-quants.hpp"

void initSockets();
void cleanupSockets();

class NnConnectionSocketException : public std::runtime_error {
public:
    NnConnectionSocketException(const std::string message);
};

class NnTransferSocketException : public std::runtime_error {
public:
    int code;
    NnTransferSocketException(int code, const std::string message);
};

struct sockaddr_in;

struct NnSocketIo {
    NnUint socketIndex;
    const void *data;
    NnSize size;
};

class NnSocket {
protected:
    NnSocket() = default;
    static sockaddr_in resolve(const char *host, int port);
    static sockaddr_in bindAddress(const char *host, int port);
    static NnSize transferResult(std::ptrdiff_t result);
    virtual NnSize writeSome(const void *data, NnSize size) = 0;

public:
    using List = std::vector<std::unique_ptr<NnSocket>>;

    NnSocket(const NnSocket &) = delete;
    NnSocket &operator=(const NnSocket &) = delete;
    virtual ~NnSocket() = default;

    // Factories for the peer transport selected at build time.
    static std::unique_ptr<NnSocket> serve(const char *host, int port);
    static std::unique_ptr<NnSocket> connect(const char *host, int port);
    virtual std::unique_ptr<NnSocket> accept() = 0;

    // TCP peers use connection order. Transports with explicit ranks override these.
    virtual void sendWorkerIndex(NnUint) {}
    virtual NnUint readWorkerIndex(NnUint expected) { return expected; }

    virtual void setNonBlocking(bool enabled) = 0;
    // Partial transfers return zero only when the socket would block.
    virtual NnSize readSome(void *data, NnSize size) = 0;
    bool tryRead(void *data, NnSize size, unsigned long maxAttempts);
    void read(void *data, NnSize size);
    void write(const void *data, NnSize size);
    void readAck();
    void writeAck();
    static void readMany(const List &sockets, NnUint n, NnSocketIo *ios);
    static void writeMany(const List &sockets, NnUint n, NnSocketIo *ios);

private:
    template<typename Transfer>
    static void transferMany(const List &sockets, NnUint n, NnSocketIo *ios, Transfer transfer);
};

class NnTcpSocket final : public NnSocket {
    friend class NnTcpAcceptor;
    friend class NnRdmaVerbsSocket;
    int fd;
    explicit NnTcpSocket(int fd);
    static std::unique_ptr<NnTcpSocket> open();
    void configure();
    std::unique_ptr<NnTcpSocket> accept(bool nonBlockingListener);
    NnSize writeSome(const void *data, NnSize size) override;

public:
    static std::unique_ptr<NnTcpSocket> serve(const char *host, int port);
    static std::unique_ptr<NnTcpSocket> connect(const char *host, int port);
    std::unique_ptr<NnSocket> accept() override { return accept(false); }
    ~NnTcpSocket() override;
    void setNonBlocking(bool enabled) override;
    NnSize readSome(void *data, NnSize size) override;
};

// HTTP needs to interrupt a blocking accept when a request fails.
class NnTcpAcceptor {
    NnTcpSocket &server;
    std::atomic<bool> interrupted;
#ifdef _WIN32
    HANDLE stopEvent;
    HANDLE acceptEvent;
#else
    int stopPipe[2];
    int listenerFlags;
#endif

public:
    explicit NnTcpAcceptor(NnTcpSocket &server);
    ~NnTcpAcceptor();
    std::unique_ptr<NnTcpSocket> accept();
    void interrupt();
};

#endif
