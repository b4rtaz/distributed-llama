#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>
#include <thread>

#include "http.hpp"
#include "nn/nn-executor.hpp"

HttpRequestException::HttpRequestException(const std::string &message)
    : std::runtime_error(message) {}

nlohmann::json parseBodyJson(const std::string &text) {
    try {
        return nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception &e) {
        throw HttpRequestException(e.what());
    }
}

static HttpMethod parseMethod(const std::string &method) {
    if (method == "GET") return HttpMethod::METHOD_GET;
    if (method == "POST") return HttpMethod::METHOD_POST;
    if (method == "PUT") return HttpMethod::METHOD_PUT;
    if (method == "DELETE") return HttpMethod::METHOD_DELETE;
    if (method == "OPTIONS") return HttpMethod::METHOD_OPTIONS;
    return HttpMethod::METHOD_UNKNOWN;
}

static std::string toLowerCase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

static std::vector<char> readHttpRequest(NnTcpSocket &socket) {
    std::string httpRequest;
    char buffer[1024 * 64];

    // First, read all headers.
    std::string headerData;
    std::string extraReadPastHeader;
    for (;;) {
        NnSize bytesRead = socket.readSome(buffer, sizeof(buffer) - 1);
        if (bytesRead <= 0)
            throw HttpRequestException("Error while reading headers from socket");
        buffer[bytesRead] = '\0';
        headerData.append(buffer);

        const size_t endRnRn = headerData.find("\r\n\r\n");
        if (endRnRn != std::string::npos) {
            if (endRnRn < headerData.size() - 4)
                extraReadPastHeader = headerData.substr(endRnRn + 4);
            break;
        }
        const size_t endNN = headerData.find("\n\n");
        if (endNN != std::string::npos) {
            if (endNN < headerData.size() - 2)
                extraReadPastHeader = headerData.substr(endNN + 2);
            break;
        }
    }

    httpRequest.append(headerData);

    // Find the Content-Length header to determine the body length.
    std::istringstream headerStream(headerData);
    std::string line;
    int contentLength = 0;
    while (std::getline(headerStream, line) && !line.empty() && line != "\r") {
        size_t pos = line.find(':');
        if (pos == std::string::npos)
            continue;

        std::string key = line.substr(0, pos);
        std::string value = line.substr(pos + 1);
        // Header names are case-insensitive, some clients send them in lowercase.
        if (toLowerCase(key) == "content-length") {
            try {
                contentLength = std::stoi(value);
            } catch (const std::invalid_argument&) {
                throw HttpRequestException("Bad Content-Length header - not a number");
            } catch (const std::out_of_range&) {
                throw HttpRequestException("Bad Content-Length header - out of range");
            }
            break;
        }
    }

    // Read any body bytes which were not received with the headers.
    if (contentLength > 0) {
        if (extraReadPastHeader.size() > static_cast<size_t>(contentLength))
            throw HttpRequestException("Received more body data than Content-Length header said");
        contentLength -= extraReadPastHeader.size();

        std::vector<char> body(contentLength);
        socket.read(body.data(), body.size());
        if (!body.empty())
            httpRequest.append(body.data(), contentLength);
    }

    return std::vector<char>(httpRequest.begin(), httpRequest.end());
}

static HttpRequest parseRequest(NnTcpSocket &socket) {
    HttpRequest request(socket);
    std::vector<char> rawRequest = readHttpRequest(socket);
    std::string data(rawRequest.begin(), rawRequest.end());

    std::istringstream input(data);
    std::string line;
    std::getline(input, line);

    std::istringstream requestLine(line);
    std::string method;
    requestLine >> method >> request.path;
    request.method = parseMethod(method);

    while (std::getline(input, line) && !line.empty() && line != "\r") {
        size_t pos = line.find(':');
        if (pos == std::string::npos)
            continue;

        std::string key = line.substr(0, pos);
        std::string value = line.substr(pos + 1);
        value.erase(std::remove_if(value.begin(), value.end(), [](unsigned char c) {
            return std::isspace(c) || !std::isprint(c);
        }), value.end());
        request.headers[key] = value;
    }

    std::getline(input, request.body, '\0');
    if (!request.body.empty())
        request.parsedJson = parseBodyJson(request.body);
    return request;
}

static void resolveRoute(HttpRequest &request, const std::vector<Route> &routes) {
    if (request.method == HttpMethod::METHOD_OPTIONS) {
        request.writeCors();
        return;
    }
    for (const Route &route : routes) {
        if (request.method == route.method && request.path == route.path) {
            route.handler(request);
            return;
        }
    }
    request.writeNotFound();
}

HttpRequest::HttpRequest(NnTcpSocket &socket) : socket(socket), method(HttpMethod::METHOD_UNKNOWN) {}

std::string HttpRequest::getMethod() const {
    if (method == HttpMethod::METHOD_GET) return "GET";
    if (method == HttpMethod::METHOD_POST) return "POST";
    if (method == HttpMethod::METHOD_PUT) return "PUT";
    if (method == HttpMethod::METHOD_DELETE) return "DELETE";
    if (method == HttpMethod::METHOD_OPTIONS) return "OPTIONS";
    return "UNKNOWN";
}

void HttpRequest::writeCors() {
    std::ostringstream buffer;
    buffer << "HTTP/1.1 204 No Content\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, PUT, DELETE\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Connection: close\r\n"
        << "\r\n";
    std::string data = buffer.str();
    socket.write(data.c_str(), data.size());
}

void HttpRequest::writeNotFound() {
    std::ostringstream buffer;
    buffer << "HTTP/1.1 404 Not Found\r\n"
        << "Connection: close\r\n"
        << "Content-Length: 9\r\n"
        << "\r\n"
        << "Not Found";
    std::string data = buffer.str();
    socket.write(data.c_str(), data.size());
}

static const char *httpStatusText(int status) {
    if (status == 200) return "OK";
    if (status == 400) return "Bad Request";
    if (status == 404) return "Not Found";
    if (status == 405) return "Method Not Allowed";
    if (status == 422) return "Unprocessable Entity";
    if (status == 500) return "Internal Server Error";
    return "Error";
}

void HttpRequest::writeJson(const std::string &json, int status) {
    std::ostringstream buffer;
    buffer << "HTTP/1.1 " << status << " " << httpStatusText(status) << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Connection: close\r\n"
        << "Content-Length: " << json.length() << "\r\n\r\n" << json;
    std::string data = buffer.str();
    socket.write(data.c_str(), data.size());
}

void HttpRequest::writeStreamStartChunk() {
    std::ostringstream buffer;
    buffer << "HTTP/1.1 200 OK\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Type: text/event-stream; charset=utf-8\r\n"
        << "Connection: close\r\n"
        << "Transfer-Encoding: chunked\r\n\r\n";
    std::string data = buffer.str();
    socket.write(data.c_str(), data.size());
}

void HttpRequest::writeStreamChunk(const std::string &data) {
    std::ostringstream buffer;
    buffer << std::hex << data.size() << "\r\n" << data << "\r\n";
    std::string chunk = buffer.str();
    socket.write(chunk.c_str(), chunk.size());
}

void HttpRequest::writeStreamEndChunk() {
    const char *endChunk = "0000\r\n\r\n";
    socket.write(endChunk, strlen(endChunk));
}

static void writeBadRequest(NnTcpSocket &socket, const std::string &message) {
    try {
        const nlohmann::json error = {{"message", message}, {"type", "invalid_request_error"}};
        // The message may quote raw bytes of the request, so replace invalid UTF-8.
        const std::string body = nlohmann::json{{"error", error}}.dump(
            -1, ' ', false, nlohmann::json::error_handler_t::replace);
        HttpRequest(socket).writeJson(body, 400);
    } catch (const NnTransferSocketException &e) {
        printf("Socket error: %d %s\n", e.code, e.what());
    }
}

static inline PthreadResult PTHREAD_CALL handleHttpRequest(void *arg) {
    HttpWorker *worker = (HttpWorker *)arg;

    try {
        HttpRequest request = parseRequest(*worker->socket);
        printf("🔷 %s %s\n", request.getMethod().c_str(), request.path.c_str());
        resolveRoute(request, worker->server->routes);
    } catch (const NnTransferSocketException &e) {
        printf("Socket error: %d %s\n", e.code, e.what());
    } catch (const HttpRequestException &e) {
        printf("HTTP request error: %s\n", e.what());
        writeBadRequest(*worker->socket, e.what());
    } catch (const NnExecutorException &e) {
        printf("Executor error: %s\n", e.what());
        worker->accept->interrupt();
    } catch (const std::exception &e) {
        // A failed request must not take down the server.
        printf("🚨 Request error: %s\n", e.what());
    }

    worker->socket.reset();
    worker->done.store(true);
    return 0;
}

bool HttpServer::cleanup() {
    for (auto it = workers.begin(); it != workers.end();) {
        if ((*it)->done.load()) {
            it = workers.erase(it);
        } else {
            ++it;
        }
    }
    return workers.empty();
}

void HttpServer::run() {
    auto serverSocket = NnTcpSocket::serve(host, port);
    NnTcpAcceptor accept(*serverSocket);

    while (true) {
        cleanup();

        std::unique_ptr<NnTcpSocket> socket;
        try {
            socket = accept.accept();
        } catch (const std::runtime_error &e) {
            printf("Socket error: %s\n", e.what());
        }
        if (!socket) {
            while (!cleanup())
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            throw NnConnectionSocketException("Server failed");
        }
        HttpWorker *worker = new HttpWorker(std::move(socket), &accept, this);
        workers.push_back(std::unique_ptr<HttpWorker>(worker));

        int result = pthread_create(&worker->handler, nullptr, handleHttpRequest, (void *)worker);
        if (result != 0) {
            worker->done.store(true);
            continue;
        }

        pthread_detach(worker->handler);
    }
}
