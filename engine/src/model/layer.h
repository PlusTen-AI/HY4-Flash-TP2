// layer.h — one decoder layer's weights on this rank (model.cc loads the target's, dfly.cc the draft layers').
#pragma once
#include "model/model.h"

namespace hy4 {

// HY4_EXACT_P=1 (gate diagnostics only): attention P as bf16 hi + lo (model.cc)
bool exact_p();
// the DFly2 layer that reads target layer L's cache and IndexPool selection (−1: none)
inline int dfly_k(int L) {
  for (int k = 0; k < kDflyLayers; k++)
    if (kDflyTarget[k] == L) return k;
  return -1;
}

// MLA attention, both kinds (and the DFly layers, which are DSA-shaped). hq: heads this rank attends with (DSA 32 over
// its own positions, SWA its 32); ho: heads it keeps for W_UV · gate · o_proj (DSA 16 = heads 16r …, SWA 32).
struct Engine::AttnW {
  bool dsa = false;
  int hq = 32, ho = 32;
  Exl3Mat qa, kva, qb, gate, o;
  bf16 *qan = nullptr, *kvan = nullptr, *ppn = nullptr;  // q_a_layernorm, kv_a_layernorm, post_proj_norm
  float* sink = nullptr;                                 // [hq] (DSA: all 32; merge2 takes heads 16r …)
  AttnWkvb uk, uv;                                       // uk: hq heads (absorb); uv: ho heads (out)
  // DSA: IndexPool
  IdxW idx;
  Exl3Mat iq;  // query_projection
};

struct Engine::FfnW {
  bool dense = false;
  Exl3Mat gate, up, down;  // dense FFN (layer 0, 6912 a rank) or the shared expert (768 a rank)
  Exl3Mat ldown, lup;      // MoE latent routed_expert_down / up (replicated)
  MoeW moe;
  bf16* norm = nullptr;    // post_fc2_norm / combine_output_norm
};

struct Engine::Layer {
  IhcW ha, hf;
  AttnW a;
  FfnW f;
  int engram = -1;  // index 0 … 3 of an Engram layer
};

struct Engine::EngramL {
  EngramTable tab;
  half* head_norm = nullptr;
  EngramProj proj;
  EngramGate gate;
};

}  // namespace hy4
