// p380_pdl.cuh — P380 dec_pdl (decode / verify, M ≤ kMaxM): the step's small kernels that were plain launches (the
// attention's prep / absorb / core / merge / W_UV / ring store, the IndexPool's, the head's row gathers) become
// programmatic dependents. Such a kernel takes a trailing template parameter `bool PDL = false`; its PDL instance starts
// with p380::enter() — griddepcontrol.launch_dependents (a programmatic dependent behind it may become resident and
// request its weights), then griddepcontrol.wait (nothing the predecessors write is read and nothing they read is
// written before they completed) — and is launched by p380::launch with the programmatic stream serialization
// attribute. The rest of the kernel is the base's code: the same bits.
#pragma once
#include <cuda_runtime.h>

#include "core/common.h"
#include "model/patches.h"

namespace hy4 {
namespace p380 {

constexpr int kMaxM = 64;
inline bool on(int M) { return M <= kMaxM && patch::on(patch::dec_pdl); }

__device__ __forceinline__ void enter() {
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

template <typename... P, typename... A>
inline void launch(void (*k)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{grid, block, smem, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<P>(args)...));
}

}  // namespace p380
}  // namespace hy4
