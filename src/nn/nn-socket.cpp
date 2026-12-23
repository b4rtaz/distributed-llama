#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h> // For inet_addr and other functions
#include <windows.h>  // For SSIZE_T
typedef SSIZE_T ssize_t;
#else
#include <sys/socket.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <poll.h>
#include <unistd.h>
#include <netdb.h>  // for getaddrinfo
#endif
#include <algorithm>
#include "nn-socket.hpp"
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <csignal>
#include <stdexcept>
#include <vector>
#include <fcntl.h>

#define ACK 23571114
#define MAX_CHUNK_SIZE 4096

void initSockets() {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
#ifdef _WIN32
    WSADATA wsaData;
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        throw std::runtime_error("WSAStartup failed: " + std::to_string(WSAGetLastError()));
    }
#endif
}

void cleanupSockets() {
#ifdef _WIN32
    WSACleanup();
#endif
}

NnConnectionSocketException::NnConnectionSocketException(const std::string message)
    : std::runtime_error(message)
{}

NnTransferSocketException::NnTransferSocketException(int code, const std::string message)
    : code(code), std::runtime_error(message)
{}

sockaddr_in NnSocket::resolve(const char *host, int port) {
    addrinfo hints = {};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *addr = nullptr;
    int error = getaddrinfo(host, std::to_string(port).c_str(), &hints, &addr);
    if (error != 0 || !addr)
        throw NnConnectionSocketException("Cannot resolve " + std::string(host) + ": " + gai_strerror(error));
    sockaddr_in result = *reinterpret_cast<sockaddr_in *>(addr->ai_addr);
    freeaddrinfo(addr);
    return result;
}

sockaddr_in NnSocket::bindAddress(const char *host, int port) {
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1)
        throw NnConnectionSocketException("Invalid bind host");
    return addr;
}

NnSize NnSocket::transferResult(std::ptrdiff_t result) {
    if (result > 0)
        return result;
    if (result == 0)
        throw NnTransferSocketException(0, "Socket closed");
#ifdef _WIN32
    int error = WSAGetLastError();
    if (error == WSAEWOULDBLOCK)
        return 0;
    throw NnTransferSocketException(error, "Socket transfer failed: " + std::to_string(error));
#else
    int error = errno;
    if (error == EAGAIN || error == EWOULDBLOCK || error == EINTR)
        return 0;
    throw NnTransferSocketException(error, strerror(error));
#endif
}

bool NnSocket::tryRead(void *data, NnSize size, unsigned long maxAttempts) {
    NnSize offset = 0;
    while (offset < size) {
        NnSize count = readSome((char *)data + offset, std::min<NnSize>(size - offset, MAX_CHUNK_SIZE));
        // Once a message starts, finish it even if the retry budget expires.
        if (!count && !offset && maxAttempts && --maxAttempts == 0)
            return false;
        offset += count;
    }
    return true;
}

void NnSocket::read(void *data, NnSize size) {
    tryRead(data, size, 0);
}

void NnSocket::write(const void *data, NnSize size) {
    NnSize offset = 0;
    while (offset < size)
        offset += writeSome((const char *)data + offset, std::min<NnSize>(size - offset, MAX_CHUNK_SIZE));
}

void NnSocket::sendWorkerIndex(NnUint index) {
    write(&index, sizeof(index));
}

NnUint NnSocket::readWorkerIndex() {
    NnUint index;
    read(&index, sizeof(index));
    return index;
}

void NnSocket::readAck() {
    NnUint packet;
    read(&packet, sizeof(packet));
    if (packet != ACK)
        throw std::runtime_error("Invalid ack packet");
}

void NnSocket::writeAck() {
    NnUint packet = ACK;
    write(&packet, sizeof(packet));
}

template<typename Transfer>
void NnSocket::transferMany(const List &sockets, NnUint n, NnSocketIo *ios, Transfer transfer) {
    bool pending;
    do {
        pending = false;
        for (NnUint i = 0; i < n; i++) {
            NnSocketIo &io = ios[i];
            if (!io.size)
                continue;
            NnSize count = transfer(*sockets[io.socketIndex], io);
            io.size -= count;
            io.data = (const char *)io.data + count;
            pending |= io.size > 0;
        }
    } while (pending);
}

void NnSocket::writeMany(const List &sockets, NnUint n, NnSocketIo *ios) {
    transferMany(sockets, n, ios, [](NnSocket &socket, const NnSocketIo &io) {
        return socket.writeSome(io.data, std::min<NnSize>(io.size, MAX_CHUNK_SIZE));
    });
}

void NnSocket::readMany(const List &sockets, NnUint n, NnSocketIo *ios) {
    transferMany(sockets, n, ios, [](NnSocket &socket, const NnSocketIo &io) {
        return socket.readSome(const_cast<void *>(io.data), io.size);
    });
}

NnTcpSocket::NnTcpSocket(int fd) : fd(fd) {
    if (fd < 0)
        throw NnConnectionSocketException("Cannot create TCP socket");
}

std::unique_ptr<NnTcpSocket> NnTcpSocket::open() {
    return std::unique_ptr<NnTcpSocket>(new NnTcpSocket(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)));
}

NnTcpSocket::~NnTcpSocket() {
    shutdown(fd, 2);
#ifdef _WIN32
    closesocket(fd);
#else
    ::close(fd);
#endif
}

void NnTcpSocket::configure() {
    int flag = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (char *)&flag, sizeof(flag)) < 0)
        throw NnConnectionSocketException("Cannot set TCP_NODELAY");
#ifdef TCP_QUICKACK
    if (setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, (char *)&flag, sizeof(flag)) < 0)
        throw NnConnectionSocketException("Cannot set TCP_QUICKACK");
#endif
}

void NnTcpSocket::setNonBlocking(bool enabled) {
#ifdef _WIN32
    u_long mode = enabled ? 1 : 0;
    if (ioctlsocket(fd, FIONBIO, &mode) != 0)
        throw NnConnectionSocketException("Cannot set TCP blocking mode");
#else
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, enabled ? flags | O_NONBLOCK : flags & ~O_NONBLOCK) < 0)
        throw NnConnectionSocketException("Cannot set TCP blocking mode");
#endif
}

std::unique_ptr<NnTcpSocket> NnTcpSocket::connect(const char *host, int port) {
    sockaddr_in addr = resolve(host, port);
    auto socket = open();
    if (::connect(socket->fd, (sockaddr *)&addr, sizeof(addr)) < 0)
        throw NnConnectionSocketException("Cannot connect to " + std::string(host) + ":" + std::to_string(port));
    socket->configure();
    return socket;
}

std::unique_ptr<NnTcpSocket> NnTcpSocket::serve(const char *host, int port) {
    sockaddr_in addr = bindAddress(host, port);
    auto server = open();
    int opt = 1;
    if (setsockopt(server->fd, SOL_SOCKET, SO_REUSEADDR, (char *)&opt, sizeof(opt)) < 0)
        throw NnConnectionSocketException("Cannot set SO_REUSEADDR");
    if (::bind(server->fd, (sockaddr *)&addr, sizeof(addr)) < 0 || ::listen(server->fd, SOMAXCONN) < 0)
        throw NnConnectionSocketException("Cannot listen on " + std::string(host) + ":" + std::to_string(port));
    printf("Listening on %s:%d...\n", host, port);
    return server;
}

std::unique_ptr<NnTcpSocket> NnTcpSocket::accept(bool nonBlockingListener) {
    int client = ::accept(fd, nullptr, nullptr);
    if (client < 0) {
#ifdef _WIN32
        int error = WSAGetLastError();
        if (nonBlockingListener && (error == WSAEWOULDBLOCK || error == WSAEINTR))
            return nullptr;
#else
        if (nonBlockingListener && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
            return nullptr;
#endif
        throw NnConnectionSocketException("Error accepting connection");
    }
    std::unique_ptr<NnTcpSocket> socket(new NnTcpSocket(client));
    if (nonBlockingListener) {
#ifdef _WIN32
        if (WSAEventSelect(client, nullptr, 0) == SOCKET_ERROR)
            throw NnConnectionSocketException("Error clearing client socket events");
#endif
        socket->setNonBlocking(false);
    }
    socket->configure();
    return socket;
}

NnSize NnTcpSocket::writeSome(const void *data, NnSize size) {
    return transferResult(::send(fd, (const char *)data, size, 0));
}

NnSize NnTcpSocket::readSome(void *data, NnSize size) {
    return transferResult(::recv(fd, (char *)data, size, 0));
}

NnTcpAcceptor::NnTcpAcceptor(NnTcpSocket &server) : server(server), interrupted(false) {
#ifdef _WIN32
    stopEvent = WSACreateEvent();
    acceptEvent = WSACreateEvent();
    if (stopEvent == WSA_INVALID_EVENT || acceptEvent == WSA_INVALID_EVENT ||
        WSAEventSelect(server.fd, acceptEvent, FD_ACCEPT) == SOCKET_ERROR) {
        if (stopEvent != WSA_INVALID_EVENT)
            WSACloseEvent(stopEvent);
        if (acceptEvent != WSA_INVALID_EVENT)
            WSACloseEvent(acceptEvent);
        throw NnConnectionSocketException("Error setting up accept events");
    }
#else
    listenerFlags = fcntl(server.fd, F_GETFL, 0);
    if (listenerFlags < 0 || pipe(stopPipe) < 0)
        throw NnConnectionSocketException("Error setting up interruptible accept");
    if (fcntl(server.fd, F_SETFL, listenerFlags | O_NONBLOCK) < 0) {
        close(stopPipe[0]);
        close(stopPipe[1]);
        throw NnConnectionSocketException("Error setting listener to non-blocking");
    }
#endif
}

NnTcpAcceptor::~NnTcpAcceptor() {
#ifdef _WIN32
    if (WSAEventSelect(server.fd, nullptr, 0) == 0) {
        u_long mode = 0;
        ioctlsocket(server.fd, FIONBIO, &mode);
    }
    WSACloseEvent(acceptEvent);
    WSACloseEvent(stopEvent);
#else
    fcntl(server.fd, F_SETFL, listenerFlags);
    close(stopPipe[0]);
    close(stopPipe[1]);
#endif
}

std::unique_ptr<NnTcpSocket> NnTcpAcceptor::accept() {
    while (!interrupted.load()) {
#ifdef _WIN32
        const WSAEVENT events[] = {stopEvent, acceptEvent};
        const DWORD ready = WSAWaitForMultipleEvents(2, events, FALSE, WSA_INFINITE, FALSE);
        if (ready == WSA_WAIT_EVENT_0 || interrupted.load())
            return nullptr;
        if (ready != WSA_WAIT_EVENT_0 + 1)
            throw NnConnectionSocketException("Error waiting for a connection");

        WSANETWORKEVENTS networkEvents;
        if (WSAEnumNetworkEvents(server.fd, acceptEvent, &networkEvents) == SOCKET_ERROR)
            throw NnConnectionSocketException("Error reading accept events");
        if (!(networkEvents.lNetworkEvents & FD_ACCEPT))
            continue;
        if (networkEvents.iErrorCode[FD_ACCEPT_BIT] != 0)
            throw NnConnectionSocketException("Error accepting connection");
#else
        pollfd events[] = {{stopPipe[0], POLLIN, 0}, {server.fd, POLLIN, 0}};
        if (poll(events, 2, -1) < 0) {
            if (errno == EINTR)
                continue;
            throw NnConnectionSocketException("Error waiting for a connection");
        }
        if ((events[0].revents & POLLIN) || interrupted.load())
            return nullptr;
        if (events[0].revents || (events[1].revents & (POLLERR | POLLHUP | POLLNVAL)))
            throw NnConnectionSocketException("Error waiting for a connection");
#endif

        auto client = server.accept(true);
        if (!client)
            continue;
        if (!interrupted.load())
            return client;
    }
    return nullptr;
}

void NnTcpAcceptor::interrupt() {
    if (interrupted.exchange(true))
        return;
#ifdef _WIN32
    if (!WSASetEvent(stopEvent))
        throw NnConnectionSocketException("Error signaling accept interruption");
#else
    const char signal = 0;
    ssize_t written;
    do {
        written = ::write(stopPipe[1], &signal, sizeof(signal));
    } while (written < 0 && errno == EINTR);
    if (written != sizeof(signal))
        throw NnConnectionSocketException("Error signaling accept interruption");
#endif
}

#if defined(DLLAMA_RDMA_VERBS) && defined(DLLAMA_RDMA)
#error "Select only one RDMA backend"
#elif defined(DLLAMA_RDMA_VERBS)
#include "nn-rdma-verbs.hpp"
using NnPeerSocket = NnRdmaVerbsSocket;
#elif defined(DLLAMA_RDMA)
#include "nn-rdma.hpp"
using NnPeerSocket = NnRdmaSocket;
#else
using NnPeerSocket = NnTcpSocket;
#endif

std::unique_ptr<NnSocket> NnSocket::serve(const char *host, int port) {
    return NnPeerSocket::serve(host, port);
}

std::unique_ptr<NnSocket> NnSocket::connect(const char *host, int port) {
    return NnPeerSocket::connect(host, port);
}
