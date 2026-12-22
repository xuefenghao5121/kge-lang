#include "ge_backend_client.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
int main(int argc, char** argv) {
  if (argc < 2) { std::cerr << "usage: test_ge_worker <socket>\n"; return 2; }
  kge::backend::GeWorkerClient c(argv[1]);
  std::vector<float> x{1,2,3,4}, w{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
  int hit0 = 0, hit1 = 0;
  auto y0 = c.matmul(1, 4, 4, x, w, &hit0);
  auto y1 = c.matmul(1, 4, 4, x, w, &hit1);
  for (int i = 0; i < 4; ++i) assert(std::fabs(y0[i] - x[i]) < 1e-5f && std::fabs(y1[i] - x[i]) < 1e-5f);
  std::cout << "PASS: ge worker C++ client hit0=" << hit0 << " hit1=" << hit1 << "\n";
  c.send_close();
}
