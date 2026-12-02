// glue.cu — Hy4's own glue kernels (contract: glue.h).
#include "core/log.h"
#include "kernels/glue/glue.h"

namespace hy4 {
namespace {

__global__ void k_dfly_lists(const int* __restrict__ sel, int nsel, int layer, const int* __restrict__ slot,
                             const int* __restrict__ anchor, int* list, int ld) {
  const int b = blockIdx.x / kDflyBlock, j = blockIdx.x % kDflyBlock;
  const int* s = sel + (size_t(slot[b]) * nsel + layer) * kIdxTop;
  int* d = list + size_t(blockIdx.x) * ld;
  for (int i = threadIdx.x; i < ld; i += blockDim.x) {
    int v = -1;
    if (i < kIdxTop) v = s[i];
    else if (i - kIdxTop <= j) v = anchor[b] + (i - kIdxTop);
    d[i] = v;
  }
}

}  // namespace

void dfly_lists(const int* sel, int nsel, int layer, const int* slot, const int* anchor, int B, int* list, int ld,
                cudaStream_t s) {
  if (B <= 0) return;
  if (ld < kIdxTop + kDflyBlock) qlog::fail("misc", "dfly_lists: width %d", ld);
  k_dfly_lists<<<B * kDflyBlock, 256, 0, s>>>(sel, nsel, layer, slot, anchor, list, ld);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy4
