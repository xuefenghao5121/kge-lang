#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include <acl/acl.h>
#include <pybind11/pybind11.h>

#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

torch::Tensor test_mm(torch::Tensor a, torch::Tensor b) {
  return torch::matmul(a, b);
}

torch::Tensor test_thread_simple(torch::Tensor a, torch::Tensor b) {
  pybind11::gil_scoped_release release;
  torch::Tensor out;
  std::thread t([&]() {
    std::cerr << "[worker] start" << std::endl;
    aclError e = aclrtSetDevice(0);
    std::cerr << "[worker] setDevice=" << e << std::endl;
    out = torch::matmul(a, b);
    std::cerr << "[worker] matmul returned" << std::endl;
    out = out.clone();
    std::cerr << "[worker] clone returned" << std::endl;
    aclrtSynchronizeDevice();
    std::cerr << "[worker] sync done" << std::endl;
  });
  t.join();
  return out;
}

std::vector<torch::Tensor> test_threads(torch::Tensor a, torch::Tensor b, int64_t w) {
  pybind11::gil_scoped_release release;
  std::vector<c10_npu::NPUStream> streams;
  for (int64_t i = 0; i < w; ++i) streams.push_back(c10_npu::getNPUStreamFromPool(0));
  std::vector<torch::Tensor> outs(w);
  std::vector<std::thread> ts;
  for (int64_t i = 0; i < w; ++i) {
    ts.emplace_back([&, i]() {
      std::cerr << "[worker " << i << "] start" << std::endl;
      aclrtSetDevice(0);
      c10_npu::NPUStreamGuard stream_guard(streams[i]);
      outs[i] = torch::matmul(a, b);
      std::cerr << "[worker " << i << "] queued" << std::endl;
      streams[i].synchronize();
      std::cerr << "[worker " << i << "] synced" << std::endl;
    });
  }
  for (auto& t : ts) t.join();
  return outs;
}

std::vector<int64_t> stream_info(int64_t w) {
  std::vector<int64_t> out;
  for (int64_t i = 0; i < w; ++i) {
    auto s = c10_npu::getNPUStreamFromPool(0);
    out.push_back(static_cast<int64_t>(s.id()));
    out.push_back(static_cast<int64_t>(reinterpret_cast<uintptr_t>(s.stream())));
  }
  return out;
}

std::vector<double> bench_threads(torch::Tensor a, torch::Tensor b, int64_t w, int64_t iters, bool use_stream) {
  pybind11::gil_scoped_release release;
  std::vector<c10_npu::NPUStream> streams;
  if (use_stream) for (int64_t i = 0; i < w; ++i) streams.push_back(c10_npu::getNPUStreamFromPool(0));
  std::vector<double> ms(w, 0.0);
  std::vector<std::thread> ts;
  auto t0 = std::chrono::steady_clock::now();
  for (int64_t i = 0; i < w; ++i) {
    ts.emplace_back([&, i]() {
      aclrtSetDevice(0);
      if (use_stream) {
        c10_npu::NPUStreamGuard guard(streams[i]);
        for (int64_t k = 0; k < iters; ++k) { auto c = torch::matmul(a, b); }
        streams[i].synchronize();
      } else {
        for (int64_t k = 0; k < iters; ++k) { auto c = torch::matmul(a, b); }
        aclrtSynchronizeDevice();
      }
    });
  }
  for (auto& t : ts) t.join();
  auto t1 = std::chrono::steady_clock::now();
  ms[0] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return ms;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_mm", &test_mm);
  m.def("test_thread_simple", &test_thread_simple);
  m.def("test_threads", &test_threads);
  m.def("stream_info", &stream_info);
  m.def("bench_threads", &bench_threads);
}
