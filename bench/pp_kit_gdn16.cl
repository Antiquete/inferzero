// pp_kit's third form of the DeltaNet: zero/kernels/gdn_ahead.cl's state step with 16 state rows a sub-group, two
// tiles of 8 (put behind that file; its records, scales and symbols). Each block's 48 KB of K and Q operands then feed
// two DPAS instead of one: a v-head reads them in 8 sub-groups, not 16. The state alone takes 128 of the 256 registers,
// so K and Q share a loop (the state's f16 halves made once a tile), and E, D and the outputs go last block first, each
// one's last use freeing it.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gdn_state16(__global const float* x, int C, int nk, int nv, int c00, int T, int nb,
                          __global const uint* kq, __global const uint* abt, __global float* S, __global float* o) {
  const int h = get_group_id(0), sg = get_local_id(0) / 16, ln = get_sub_group_local_id(), j0 = sg * 16, kh = h % nk;
  const int vo = 2 * nk * 128 + h * 128 + j0;
  float8 st[8][2];  // ([kb][tile]: component r = row j0 + 8 tile + r, lane = key dim 16 kb + lane)
  __global float* sp = S + ((size_t)h * 128 + j0) * 128;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb)
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      float v[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) v[r] = RDF(sp + (a * 8 + r) * 128 + kb * 16);
      st[kb][a] = vload8(0, v);
    }
  for (int b = 0; b < nb; ++b) {
    const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0);
    __global const uint* kr = kq + (size_t)(kh * nb + b) * KQ_REC;
    __global const uint* tr = abt + (size_t)(h * nb + b) * AB_REC;
    __global const uint* gr = tr + AB_G;
    float8 pq[2][2] = {{(float8)0.0f, (float8)0.0f}, {(float8)0.0f, (float8)0.0f}};
    float8 dt[2][2] = {{(float8)0.0f, (float8)0.0f}, {(float8)0.0f, (float8)0.0f}};  // ([ib][tile])
    {
      float8 pk[2][2] = {{(float8)0.0f, (float8)0.0f}, {(float8)0.0f, (float8)0.0f}};
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)  // S K^T, S Q^T
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          __global const uint* d = kr + kb * 1024 + t * 256;
          const short8 s0h = tile_hi8(st[kb][0]), s0l = tile_lo8(st[kb][0]);
          const short8 s1h = tile_hi8(st[kb][1]), s1l = tile_lo8(st[kb][1]);
#pragma unroll
          for (int ib = 0; ib < 2; ++ib) {
            const int8 bh = RD8(d + ib * 512), bl = RD8(d + ib * 512 + 128);
            if (t == 0) { GX_MAD3(pk[ib][0], s0h, s0l, bh, bl); GX_MAD3(pk[ib][1], s1h, s1l, bh, bl); }
            else { GX_MAD3(pq[ib][0], s0h, s0l, bh, bl); GX_MAD3(pq[ib][1], s1h, s1l, bh, bl); }
          }
        }
      short8 eh[2][2], el[2][2];
#pragma unroll
      for (int lb = 0; lb < 2; ++lb) {  // E^T = beta (v - G S K^T), scaled by GX_ES
        const int i = 16 * lb + ln;
        const float gk = RDF(gr + 16 * lb) * (1.0f / GX_KS), be = RDF(gr + 32 + 16 * lb);
#pragma unroll
        for (int a = 0; a < 2; ++a) {
          const float8 v = i < n ? vload8(0, x + (size_t)(c0 + i) * C + vo + a * 8) : (float8)0.0f;
          const float8 e = be * (v - gk * pk[lb][a]) * GX_ES;
          eh[lb][a] = tile_hi8(e), el[lb][a] = tile_lo8(e);
        }
      }
#pragma unroll
      for (int ib = 1; ib >= 0; --ib)  // D^T = E^T T^T, the second block first: each E's last use then frees it
#pragma unroll
        for (int lb = ib; lb >= 0; --lb) {  // (T and P are lower triangular: block (0, 1) is zero)
          const int8 th = RD8(tr + (ib * 2 + lb) * 256), tl = RD8(tr + (ib * 2 + lb) * 256 + 128);
#pragma unroll
          for (int a = 0; a < 2; ++a) GX_MAD3(dt[ib][a], eh[lb][a], el[lb][a], th, tl);
        }
    }
#pragma unroll
    for (int ib = 1; ib >= 0; --ib) {  // O^T = G S Q^T + D^T P^T
      const int i = 16 * ib + ln;
      float8 y[2] = {pq[ib][0], pq[ib][1]};
      const float gq = RDF(gr + 16 * ib) * (GX_ES * GX_PS / GX_QS);  // (onto D^T P^T's scale)
#pragma unroll
      for (int a = 0; a < 2; ++a) y[a] *= gq;
#pragma unroll
      for (int lb = 0; lb <= ib; ++lb) {
        const int8 ph = RD8(tr + AB_P + (ib * 2 + lb) * 256), pl = RD8(tr + AB_P + (ib * 2 + lb) * 256 + 128);
#pragma unroll
        for (int a = 0; a < 2; ++a) {
          const short8 dh = tile_hi8(dt[lb][a]), dl = tile_lo8(dt[lb][a]);
          GX_MAD3(y[a], dh, dl, ph, pl);
        }
      }
      if (i < n) {
        __global float* op = o + (size_t)(c0 + i) * nv * 128 + h * 128 + j0;
        vstore8(y[0] * (1.0f / (GX_ES * GX_PS)), 0, op);
        vstore8(y[1] * (1.0f / (GX_ES * GX_PS)), 1, op);
      }
    }
    short8 wh[2][2], wl[2][2];
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {  // the deltas weighted for the state
      const float w = RDF(gr + 64 + 16 * ib);
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        const float8 d = dt[ib][a] * w;
        wh[ib][a] = tile_hi8(d), wl[ib][a] = tile_lo8(d);
      }
    }
    const float gn = RDF(gr + 96);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {  // S = G_n S + D_w^T K
      float8 up[2] = {(float8)0.0f, (float8)0.0f};
#pragma unroll
      for (int lb = 0; lb < 2; ++lb) {
        __global const uint* d = kr + KQ_KT + (kb * 2 + lb) * 256;
        const int8 bh = RD8(d), bl = RD8(d + 128);
#pragma unroll
        for (int a = 0; a < 2; ++a) GX_MAD3(up[a], wh[lb][a], wl[lb][a], bh, bl);
      }
#pragma unroll
      for (int a = 0; a < 2; ++a) st[kb][a] = gn * st[kb][a] + up[a] * (1.0f / (GX_ES * GX_KS));
    }
  }
#pragma unroll
  for (int kb = 0; kb < 8; ++kb)
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      float v[8];
      vstore8(st[kb][a], 0, v);
#pragma unroll
      for (int r = 0; r < 8; ++r)
        intel_sub_group_block_write((__global uint*)(sp + (a * 8 + r) * 128 + kb * 16), as_uint(v[r]));
    }
}
