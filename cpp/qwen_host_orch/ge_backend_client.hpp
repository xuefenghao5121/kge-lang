#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace kge::backend {

class GeWorkerClient {
 public:
  explicit GeWorkerClient(const std::string& socket_path) : path_(socket_path) {
    fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd_ < 0) throw std::runtime_error("ge worker socket() failed");
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path_.size() >= sizeof(addr.sun_path)) throw std::runtime_error("socket path too long");
    std::strncpy(addr.sun_path, path_.c_str(), sizeof(addr.sun_path) - 1);
    if (::connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd_); fd_ = -1;
      throw std::runtime_error("ge worker connect failed: " + path_);
    }
  }
  ~GeWorkerClient() { close(); }

  GeWorkerClient(const GeWorkerClient&) = delete;
  GeWorkerClient& operator=(const GeWorkerClient&) = delete;

  void close() {
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
  }

  std::vector<float> matmul(int m, int n, int k,
                            const std::vector<float>& x,
                            const std::vector<float>& w,
                            int* graph_cache_hit = nullptr) {
    if (static_cast<int>(x.size()) != m * k || static_cast<int>(w.size()) != k * n)
      throw std::runtime_error("matmul shape mismatch");
    std::string hdr = "{\"cmd\":\"matmul\",\"m\":" + std::to_string(m) +
                      ",\"n\":" + std::to_string(n) + ",\"k\":" + std::to_string(k) + "}";
    uint32_t hl = static_cast<uint32_t>(hdr.size());
    uint32_t pl = static_cast<uint32_t>((x.size() + w.size()) * sizeof(float));
    send_all(&hl, 4); send_all(&pl, 4); send_all(hdr.data(), hl);
    send_all(x.data(), static_cast<size_t>(m) * k * sizeof(float));
    send_all(w.data(), static_cast<size_t>(k) * n * sizeof(float));
    uint32_t rh = 0, rp = 0;
    recv_all(&rh, 4); recv_all(&rp, 4);
    std::string rhdr(rh, '\0'); recv_all(rhdr.data(), rh);
    if (rhdr.find("\"ok\": true") == std::string::npos &&
        rhdr.find("\"ok\":true") == std::string::npos)
      throw std::runtime_error("ge worker error: " + rhdr);
    if (graph_cache_hit) *graph_cache_hit = rhdr.find("\"graph_cache_hit\": 1") != std::string::npos ||
                                            rhdr.find("\"graph_cache_hit\":1") != std::string::npos;
    if (rp != static_cast<uint32_t>(m * n * sizeof(float)))
      throw std::runtime_error("ge worker payload size mismatch");
    std::vector<float> y(static_cast<size_t>(m) * n);
    recv_all(y.data(), rp);
    return y;
  }

  void send_close() {
    std::string hdr = "{\"cmd\":\"close\"}";
    uint32_t hl = static_cast<uint32_t>(hdr.size()), pl = 0;
    send_all(&hl, 4); send_all(&pl, 4); send_all(hdr.data(), hl);
    uint32_t rh = 0, rp = 0; recv_all(&rh, 4); recv_all(&rp, 4);
    std::string rhdr(rh, '\0'); recv_all(rhdr.data(), rh);
    if (rp) { std::vector<char> tmp(rp); recv_all(tmp.data(), rp); }
    close();
  }

 private:
  void send_all(const void* p, size_t n) {
    const char* b = static_cast<const char*>(p);
    while (n) {
      ssize_t w = ::send(fd_, b, n, 0);
      if (w <= 0) throw std::runtime_error("ge worker send failed");
      b += w; n -= static_cast<size_t>(w);
    }
  }
  void recv_all(void* p, size_t n) {
    char* b = static_cast<char*>(p);
    while (n) {
      ssize_t r = ::recv(fd_, b, n, 0);
      if (r <= 0) throw std::runtime_error("ge worker recv failed");
      b += r; n -= static_cast<size_t>(r);
    }
  }
  std::string path_;
  int fd_ = -1;
};

}  // namespace kge::backend
