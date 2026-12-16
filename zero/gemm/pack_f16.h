// The order vit_gemm_x (zero/kernels/vit_x.cl, VX_PACKED) reads an encoder's f16 weights in: from rows [N][K] to
// [N / lanes][K / 16][8 pairs][lanes][2], the same size. N a multiple of lanes, K of 16; at(i): value i of the rows.
// Used by Engine::f16_weight (zero/gemm/strategies/f16.h) and bench/pp_kit_vit.h
#pragma once
#include <cstddef>
#include <cstdint>

namespace gemm {

template <class At>
void pack_f16(uint16_t* out, int N, int K, int lanes, At&& at) {
  for (int n0 = 0; n0 < N; n0 += lanes)
    for (int k = 0; k < K; k += 2)
      for (int l = 0; l < lanes; ++l)
        for (int i = 0; i < 2; ++i) *out++ = at((size_t)(n0 + l) * K + k + i);
}

}  // namespace gemm
