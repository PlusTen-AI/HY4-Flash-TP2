// weights_k.cu — tests/bind/weights.cpp's CUDA side: the memory kinds an Engram table slice could live in on GB10, and
// a gather kernel shaped like the Engram row fetch (98-byte rows = 49 fp16 words of the ring codec, random rows).
#include <cuda_runtime.h>

#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <vector>

namespace {
// one warp per row: lanes read the row's 49 u16 words (rows are 2-byte aligned) and write them out
__global__ void k_gather(const uint16_t* __restrict__ tab, const int64_t* __restrict__ rows, int n, uint16_t* out) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
  if (w >= n) return;
  const uint16_t* p = tab + rows[w] * 49;
  out[w * 49 + l] = p[l];
  if (l < 17) out[w * 49 + 32 + l] = p[32 + l];
}
__global__ void k_read(const uint4* __restrict__ p, size_t n, unsigned* sink) {
  unsigned acc = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
    acc += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678u) sink[0] = acc;
}
}  // namespace

// kind 0 cudaMalloc · 1 cudaMallocHost · 2 cudaMallocManaged + preferred location GPU + accessed-by GPU (prefetch
// after the CPU fills it)
void* wk_alloc(int kind, size_t bytes) {
  void* p = nullptr;
  cudaError_t e = kind == 0 ? cudaMalloc(&p, bytes) : kind == 1 ? cudaMallocHost(&p, bytes)
                                                                : cudaMallocManaged(&p, bytes);
  if (e != cudaSuccess) { std::printf("[weights] alloc kind %d %zu: %s\n", kind, bytes, cudaGetErrorString(e)); return nullptr; }
  if (kind == 2) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaMemLocation loc{cudaMemLocationTypeDevice, dev};
    cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, loc);
    cudaMemAdvise(p, bytes, cudaMemAdviseSetAccessedBy, loc);
  }
  return p;
}
void wk_free(int kind, void* p) {
  if (!p) return;
  if (kind == 1) cudaFreeHost(p);
  else cudaFree(p);
}
void wk_prefetch(void* p, size_t bytes) {
  int dev = 0;
  cudaGetDevice(&dev);
  cudaMemLocation loc{cudaMemLocationTypeDevice, dev};
  cudaMemPrefetchAsync(p, bytes, loc, 0, 0);
  cudaDeviceSynchronize();
}
void wk_fill(int kind, void* p, size_t bytes) {  // something non-zero (the gather does not look at values)
  if (kind == 0) cudaMemset(p, 0x5a, bytes);
  else for (size_t i = 0; i < bytes; i += 4096) static_cast<uint8_t*>(p)[i] = uint8_t(i >> 12);
  cudaDeviceSynchronize();
}
// ms of the gather of n rows (median over iters; a fresh set of device row ids each: rows [iters, n], so no L2 reuse)
// and of one streaming read of `bytes` (min of 2)
std::vector<float> wk_bench(const void* tab, size_t bytes, const int64_t* rows, int n, int iters, uint16_t* out) {
  cudaEvent_t a, b;
  cudaEventCreate(&a), cudaEventCreate(&b);
  float rd = 1e30f, t;
  std::vector<float> g;
  unsigned* sink;
  cudaMalloc(&sink, 4);
  for (int i = 0; i < iters; i++) {
    cudaEventRecord(a);
    k_gather<<<(n * 32 + 255) / 256, 256>>>(static_cast<const uint16_t*>(tab), rows + size_t(i) * n, n, out);
    cudaEventRecord(b), cudaEventSynchronize(b), cudaEventElapsedTime(&t, a, b);
    g.push_back(t);
  }
  for (int i = 0; i < 2; i++) {
    cudaEventRecord(a);
    k_read<<<48 * 8, 512>>>(static_cast<const uint4*>(tab), bytes / 16, sink);
    cudaEventRecord(b), cudaEventSynchronize(b), cudaEventElapsedTime(&t, a, b);
    rd = std::min(rd, t);
  }
  cudaFree(sink);
  cudaEventDestroy(a), cudaEventDestroy(b);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) std::printf("[weights] bench: %s\n", cudaGetErrorString(e));
  std::sort(g.begin(), g.end());
  return {g[g.size() / 2], rd};
}
std::vector<int> wk_attrs() {
  int dev = 0, v[5] = {};
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&v[0], cudaDevAttrPageableMemoryAccess, dev);
  cudaDeviceGetAttribute(&v[1], cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);
  cudaDeviceGetAttribute(&v[2], cudaDevAttrConcurrentManagedAccess, dev);
  cudaDeviceGetAttribute(&v[3], cudaDevAttrCanUseHostPointerForRegisteredMem, dev);
  cudaDeviceGetAttribute(&v[4], cudaDevAttrIntegrated, dev);
  return {v[0], v[1], v[2], v[3], v[4]};
}
