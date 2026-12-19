#include <acl/acl.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct KernelArgs {
  void* x;
  void* y;
  void* z;
  uint32_t n;
};

int main() {
  const uint32_t N = 256;
  const size_t bytes = N * sizeof(float);

  aclError e = aclInit(nullptr);
  if (e != 0) {
    std::fprintf(stderr, "aclInit failed: %d\n", e);
    return 1;
  }
  e = aclrtSetDevice(0);
  if (e != 0) {
    std::fprintf(stderr, "aclrtSetDevice failed: %d\n", e);
    return 1;
  }
  aclrtStream stream = nullptr;
  e = aclrtCreateStream(&stream);
  if (e != 0) {
    std::fprintf(stderr, "aclrtCreateStream failed: %d\n", e);
    return 1;
  }

  void* d_x = nullptr;
  void* d_y = nullptr;
  void* d_z = nullptr;
  if (aclrtMalloc(&d_x, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0 ||
      aclrtMalloc(&d_y, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0 ||
      aclrtMalloc(&d_z, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0) {
    std::fprintf(stderr, "aclrtMalloc failed\n");
    return 1;
  }

  std::vector<float> h_x(N), h_y(N), h_z(N, 0.0f);
  for (uint32_t i = 0; i < N; ++i) {
    h_x[i] = static_cast<float>(i) * 0.5f;
    h_y[i] = static_cast<float>(i) + 1.0f;
  }
  if (aclrtMemcpy(d_x, bytes, h_x.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != 0 ||
      aclrtMemcpy(d_y, bytes, h_y.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != 0) {
    std::fprintf(stderr, "aclrtMemcpy H2D failed\n");
    return 1;
  }

  const char* kernel_path = std::getenv("VECTOR_ADD_KERNEL_PATH");
  if (!kernel_path) kernel_path = "cpp/minimal_npu_op/vector_add_kernel.o";
  aclrtBinHandle bin = nullptr;
  e = aclrtBinaryLoadFromFile(kernel_path, nullptr, &bin);
  if (e != 0) {
    std::fprintf(stderr, "aclrtBinaryLoadFromFile failed: %d\n", e);
    return 1;
  }
  aclrtFuncHandle func = nullptr;
  e = aclrtBinaryGetFunction(bin, "vector_add_kernel", &func);
  if (e != 0) {
    std::fprintf(stderr, "aclrtBinaryGetFunction failed: %d\n", e);
    return 1;
  }

  KernelArgs args{d_x, d_y, d_z, N};
  e = aclrtLaunchKernelWithHostArgs(func, 1, stream, nullptr, &args, sizeof(args), nullptr, 0);
  if (e != 0) {
    std::fprintf(stderr, "aclrtLaunchKernelWithHostArgs failed: %d\n", e);
    return 1;
  }
  e = aclrtSynchronizeStream(stream);
  if (e != 0) {
    std::fprintf(stderr, "aclrtSynchronizeStream failed: %d\n", e);
    return 1;
  }
  if (aclrtMemcpy(h_z.data(), bytes, d_z, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != 0) {
    std::fprintf(stderr, "aclrtMemcpy D2H failed\n");
    return 1;
  }

  int bad = 0;
  for (uint32_t i = 0; i < N; ++i) {
    const float expected = h_x[i] + h_y[i];
    if (std::fabs(h_z[i] - expected) > 1e-5f) {
      if (bad < 5) {
        std::printf("mismatch i=%u got=%f expected=%f\n", i, h_z[i], expected);
      }
      ++bad;
    }
  }
  std::printf("vector_add_kernel: N=%u bad=%d first=(%.3f,%.3f,%.3f) expected=(%.3f)\n",
              N, bad, h_z[0], h_z[1], h_z[2], h_x[0] + h_y[0]);
  std::fflush(stdout);
  std::fflush(stderr);

  if (bin) aclrtBinaryUnLoad(bin);
  aclrtFree(d_x);
  aclrtFree(d_y);
  aclrtFree(d_z);
  aclrtDestroyStream(stream);
  aclFinalize();
  std::_Exit(bad ? 2 : 0);
}
