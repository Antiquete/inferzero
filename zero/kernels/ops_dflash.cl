// Part of the non-GEMM kernels (zero/kernels/ops*.cl, KernelParts in zero/clrt.h): built after the parts before
// it, whose definitions it uses. The DFlash2 block drafter (and dfl_add, which the multi-GPU path uses too).

// ---- DFlash2 block drafter (z-lab/dflash model.py; zero/dflash.h). Rows of a block of DB positions.
// Grouped dynamic causal conv over the block rows: out[t][c] = sum_k (base[k][c] + dyn[t][half][k][g(c)]) x[t-k][c]
// (x rows before 0 are zero), dyn rows [2][K][E/G] of ldd floats. grid (E, rows).
__kernel void dfl_conv(__global const float* x, __global const float* dyn, int ldd, int half_, __global const float* base,
                       int E, int G, int K, __global float* out) {
  const int c = get_global_id(0), t = get_global_id(1), N = E / G, g = c / G;
  float acc = 0.0f;
  for (int k = 0; k < K && k <= t; ++k)
    acc += (base[k * E + c] + dyn[(size_t)t * ldd + (half_ * K + k) * N + g]) * x[(size_t)(t - k) * E + c];
  out[(size_t)t * E + c] = acc;
}
// RMS norm (w) + RoPE over all QD dims of each head, in place: rows [rows][ld], heads at h * QD. grid (16 * nh, rows).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dfl_norm_rope(__global float* x, int ld, __global const float* w, float eps, int pos0, float theta_scale) {
  const int m = get_global_id(1), hh = get_group_id(0), lane = get_sub_group_local_id();
  __global float* r = x + (size_t)m * ld + hh * QD;
  float v[QJ];
#pragma unroll
  for (int j = 0; j < QJ; ++j) v[j] = r[lane + 16 * j];
  // (1-D positions: no sections, every pair at t)
  qsa_norm_rope(v, w, eps, (int3)(pos0 + m, pos0 + m, pos0 + m), theta_scale, QD, (int4)(0, 0, 0, 0));
#pragma unroll
  for (int j = 0; j < QJ; ++j) r[lane + 16 * j] = v[j];
}
// k, v rows [rows][KVW] (k normed and rotated) into the context rings [R][KVW] at positions pos0 + row. grid (KVW, rows).
__kernel void dfl_kv_store(__global const float* k, __global const float* v, int KVW, int pos0, int R,
                           __global float* rk, __global float* rv) {
  const int i = get_global_id(0), m = get_global_id(1);
  const size_t dst = (size_t)((pos0 + m) % R) * KVW + i;
  rk[dst] = k[(size_t)m * KVW + i];
  rv[dst] = v[(size_t)m * KVW + i];
}
// Block attention: query row i (position start + i) of head h over the context keys at positions > start + i - win
// (ring of R positions) and every block key, or with causal the block's keys 0 .. i (the drafter's is_causal).
// q [rows][NH * QD], kb / vb [rows][NKV * QD] (k normed + rotated), out [rows][NH * QD]. grid (QD, rows * NH), local
// (QD, 1).
__kernel void dfl_attn(__global const float* q, __global const float* kb, __global const float* vb,
                       __global const float* rk, __global const float* rv, int R, int start, int rows, int win, int NH,
                       int NKV, __global float* out, int causal) {
  const int d = get_local_id(0), i = get_group_id(1) / NH, h = get_group_id(1) % NH, g = h / (NH / NKV);
  const int KVW = NKV * QD, lo = max(0, start + i - win + 1), nc = start - lo;
  const int nk = nc + (causal ? i + 1 : rows);
  __local float qv[QD];
  __local float sc[4096 + 64];
  __local float red[QD];
  qv[d] = q[((size_t)i * NH + h) * QD + d] * rsqrt((float)QD);
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY;
  for (int k = d; k < nk; k += QD) {
    __global const float* kr = k < nc ? rk + (size_t)((lo + k) % R) * KVW + g * QD : kb + (size_t)(k - nc) * KVW + g * QD;
    float s = 0.0f;
    for (int e = 0; e < QD; ++e) s += qv[e] * kr[e];
    sc[k] = s;
    mx = fmax(mx, s);
  }
  mx = work_group_reduce_max(mx);
  float z = 0.0f;
  for (int k = d; k < nk; k += QD) {
    const float p = exp(sc[k] - mx);
    sc[k] = p;
    z += p;
  }
  z = work_group_reduce_add(z);
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc = 0.0f;
  for (int k = 0; k < nk; ++k) {
    __global const float* vr = k < nc ? rv + (size_t)((lo + k) % R) * KVW + g * QD : vb + (size_t)(k - nc) * KVW + g * QD;
    acc += sc[k] * vr[d];
  }
  out[((size_t)i * NH + h) * QD + d] = acc / z;
}
// dfl_attn split over the keys (2026-12-21, ARC_DFL_ATTN): a work-group per (block row i, KV head g), its 8
// sub-groups taking every 8th key; a lane holds 8 of a head's QD = 128 dims (lane + 16 j), the G = NH / NKV query
// heads that read KV head g in registers, an online softmax a head and sub-group, the 8 merged at the end. The same
// keys and masks as dfl_attn (the window a row: context positions > start + i - win; the block's keys, all or
// 0 .. i with causal); not bit for bit with it (the drafts only). dfl_attn (a (row, head) a group, a lane a key row,
// then every key in turn for the values): 37 ms a layer on the laptop's Muse Glimmer at 1,650 tokens. grid
// (128, rows * NKV), local (128, 1); DFT_G = NH / NKV, at most 8
#ifndef DFT_G
#define DFT_G 4
#endif
__kernel __attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void dfl_attn_t(__global const float* q, __global const float* kb, __global const float* vb, __global const float* rk,
                __global const float* rv, int R, int start, int rows, int win, int NH, int NKV, __global float* out,
                int causal) {
  const int lid = get_local_id(0), sg = lid / 16, ln = lid % 16;
  const int i = get_group_id(1) / NKV, g = get_group_id(1) % NKV, KVW = NKV * QD;
  const int lo = max(0, start + i - win + 1), nc = start - lo, nk = nc + (causal ? i + 1 : rows);
  const float qs = rsqrt((float)QD);
  float qv[DFT_G][8], acc[DFT_G][8], m[DFT_G], l[DFT_G];
  for (int h = 0; h < DFT_G; ++h) {
    for (int j = 0; j < 8; ++j) {
      qv[h][j] = q[((size_t)i * NH + g * DFT_G + h) * QD + ln + 16 * j] * qs;
      acc[h][j] = 0.0f;
    }
    m[h] = -INFINITY, l[h] = 0.0f;
  }
  for (int k = sg; k < nk; k += 8) {
    const size_t o = (k < nc ? (size_t)((lo + k) % R) : (size_t)(k - nc)) * KVW + g * QD + ln;
    __global const float* kr = (k < nc ? rk : kb) + o;
    __global const float* vr = (k < nc ? rv : vb) + o;
    float kx[8], vx[8];
    for (int j = 0; j < 8; ++j) kx[j] = kr[16 * j], vx[j] = vr[16 * j];
    for (int h = 0; h < DFT_G; ++h) {
      float sc = 0.0f;
      for (int j = 0; j < 8; ++j) sc += qv[h][j] * kx[j];
      sc = sub_group_reduce_add(sc);
      const float mn = fmax(m[h], sc), al = exp(m[h] - mn), p = exp(sc - mn);
      l[h] = l[h] * al + p, m[h] = mn;
      for (int j = 0; j < 8; ++j) acc[h][j] = acc[h][j] * al + p * vx[j];
    }
  }
  __local float lm[8][DFT_G], ll[8][DFT_G], la[8][DFT_G][QD];
  for (int h = 0; h < DFT_G; ++h) {
    if (ln == 0) lm[sg][h] = m[h], ll[sg][h] = l[h];
    for (int j = 0; j < 8; ++j) la[sg][h][ln + 16 * j] = acc[h][j];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int h = 0; h < DFT_G; ++h) {
    float M = -INFINITY, L = 0.0f, A = 0.0f;
    for (int t = 0; t < 8; ++t) M = fmax(M, lm[t][h]);
    for (int t = 0; t < 8; ++t) {
      if (lm[t][h] == -INFINITY) continue;  // (a sub-group with no keys)
      const float w = exp(lm[t][h] - M);
      L += ll[t][h] * w, A += la[t][h][lid] * w;
    }
    out[((size_t)i * NH + g * DFT_G + h) * QD + lid] = L > 0.0f ? A / L : 0.0f;
  }
}
// x += y over rows [rows][E]. grid (E, rows).
__kernel void dfl_add(__global float* x, __global const float* y, int E) {
  const size_t j = (size_t)get_global_id(1) * E + get_global_id(0);
  x[j] += y[j];
}
