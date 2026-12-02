// glue.h — Hy4's own glue kernels beside the common kernels/misc (the DFly2 drafter's key lists).
#pragma once
#include <cuda_runtime.h>

#include "core/common.h"

namespace hy4 {

// DFly key lists of B blocks of 6 rows: row 6b + j = sel_b (2048 entries, the source row's selection of this draft
// layer: sel + (slot[b]·nsel + layer)·2048) then anchor[b] + k for k ≤ j, −1 up to ld (ld ≥ 2054). slot, anchor: device
void dfly_lists(const int* sel, int nsel, int layer, const int* slot, const int* anchor, int B, int* list, int ld,
                cudaStream_t s);

}  // namespace hy4
