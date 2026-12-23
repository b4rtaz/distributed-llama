#pragma once

#include <functional>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nn/pthread.h"
#include "nn/nn-socket.hpp"
#include "json.hpp"

class HttpRequestException : public std::runtime_error {
public:
    explicit HttpRequestException(const std::string &message);
};

nlohmann::json parseBodyJson(const std::string &text);

enum class HttpMethod {
    METHOD_GET = 0,
    METHOD_POST = 1,
    METHOD_PUT = 2,
    METHOD_DELETE = 3,
    METHOD_OPTIONS = 4,
    METHOD_UNKNOWN = 5
};

class HttpRequest {
private:
    NnTcpSocket &socket;

public:
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
    nlohmann::json parsedJson;
    HttpMethod method;

    explicit HttpRequest(NnTcpSocket &socket);

    std::string getMethod() const;
    void writeCors();
    void writeNotFound();
    void writeJson(const std::string &json, int status = 200);
    void writeStreamStartChunk();
    void writeStreamChunk(const std::string &data);
    void writeStreamEndChunk();
};

struct Route {
    std::string path;
    HttpMethod method;
    std::function<void(HttpRequest&)> handler;
};

class HttpServer;

class HttpWorker {
public:
    std::unique_ptr<NnTcpSocket> socket;
    NnTcpAcceptor *accept;
    PthreadHandler handler;
    HttpServer *server;
    std::atomic<bool> done;

    HttpWorker(std::unique_ptr<NnTcpSocket> socket, NnTcpAcceptor *accept, HttpServer *server)
        : socket(std::move(socket)), accept(accept), handler(), server(server), done(false) {}
};

class HttpServer {
public:
    char *host;
    int port;
    std::list<std::unique_ptr<HttpWorker>> workers;
    std::vector<Route> routes;
    std::mutex mutex;

    explicit HttpServer(const char *host, int port, const std::vector<Route> &routes)
        : host(const_cast<char *>(host)), port(port), routes(routes), workers(), mutex() {}
    void run();
    bool cleanup();
};
