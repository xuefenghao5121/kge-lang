#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void vector_add_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t n) {
  if (GetBlockIdx() != 0) {
    return;
  }
  constexpr int32_t MAX_N = 256;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 3 * MAX_N * sizeof(float));
  LocalTensor<float> xLocal = buf.Get<float>();
  LocalTensor<float> yLocal = xLocal[MAX_N];
  LocalTensor<float> zLocal = xLocal[2 * MAX_N];

  GlobalTensor<float> xGlobal;
  GlobalTensor<float> yGlobal;
  GlobalTensor<float> zGlobal;
  xGlobal.SetGlobalBuffer((__gm__ float*)x, n);
  yGlobal.SetGlobalBuffer((__gm__ float*)y, n);
  zGlobal.SetGlobalBuffer((__gm__ float*)z, n);

  DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
  DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
  DataCopyPad(xLocal, xGlobal, copyParams, padParams);
  DataCopyPad(yLocal, yGlobal, copyParams, padParams);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Add(zLocal, xLocal, yLocal, n);
  PipeBarrier<PIPE_V>();
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  DataCopyPad(zGlobal, zLocal, copyParams);
}

struct VectorAddMetaKType {
  unsigned short head_type;
  unsigned short head_len;
  unsigned int ktype;
};
static const VectorAddMetaKType vector_add_kernel_meta
    __attribute__((used, section(".ascend.meta.vector_add_kernel"))) = {
        1, 4, 3};  // F_TYPE_KTYPE=1, len=4, K_TYPE_AIV=3
