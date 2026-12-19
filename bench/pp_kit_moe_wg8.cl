// pp_kit_moe_wg.cl's work-group tile on 8-lane XMX (Alchemist, the Arc 140T; bench/pp_kit_moe.h, not used by the
// engine): WM x WN sub-groups of 8 lanes share one tile of 16 WM slots and 16 CS WN columns of an expert through local
// memory. gemm_x8.cl's -DMOE_TILES tile (W8 layouts 100 / 101, -DACT32) with each output's sums in the same order:
// the same results bit for bit. A sub-group takes 16 slots (lane l slots l and l + 8 for the activation scales) and
// CS column groups of 16 as 2 CS halves of 8. The DPAS: a, 8 rows x 32 values, lane l the row's word l; b, 32 values
// x 8 columns, lane l column l's 8 words. -DX8_EMU: the DPAS as gemm_x8.cl emulates it. -DWG_NOLOAD / -DWG_NOPOST: the
// 16-lane file's two measures.
//
// -DWG_STAGE (2026-12-19, P2): as pp_kit_moe_wg.cl's, the next chunk's loads into registers before this chunk's DPAS,
// stored after them. The same values in the same buffers.
//
// Local memory, two buffers used by turns: activations 2 x 16 WM x 64 bytes as the 16-lane form lays them (8 slots'
// 32-byte rows one after another: a block read of 8 words is the a operand); weights 2 x WN CS KB, each column half's
// 8 words of a lane in a row ([group][half][lo / hi][word][lane]), so that one block read is the b operand.
//   A8: WM 4, WN 4, CS 1: 64 slots x 64 columns, 16 sub-groups (128 lanes); 8 + 8 KB
#ifndef WM
#define WM 4
#endif
#ifndef WN
#define WN 4
#endif
#ifndef CS
#define CS 1
#endif
#define SG 8
#define TS (16 * WM)
#define NG (WN * CS)
#define NL (WM * WN * SG)
#define SC32 (QTYPE & 1)
#define HDR 10
#define SBYTE(x, i) ((int)(char)(((x) >> (8 * (i))) & 0xFF))
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))
#define MULS(x, sc) ((x) * (short)(sc))
#ifdef X8_EMU
inline int x8_row(uint a, int8 b, int acc) {
  acc += dot_4x8packed_ss_int(BCAST(a, 0), (uint)b.s0);
  acc += dot_4x8packed_ss_int(BCAST(a, 1), (uint)b.s1);
  acc += dot_4x8packed_ss_int(BCAST(a, 2), (uint)b.s2);
  acc += dot_4x8packed_ss_int(BCAST(a, 3), (uint)b.s3);
  acc += dot_4x8packed_ss_int(BCAST(a, 4), (uint)b.s4);
  acc += dot_4x8packed_ss_int(BCAST(a, 5), (uint)b.s5);
  acc += dot_4x8packed_ss_int(BCAST(a, 6), (uint)b.s6);
  acc += dot_4x8packed_ss_int(BCAST(a, 7), (uint)b.s7);
  return acc;
}
inline int8 x8_mad(int8 a, int8 b) {
  return (int8)(x8_row((uint)a.s0, b, 0), x8_row((uint)a.s1, b, 0), x8_row((uint)a.s2, b, 0), x8_row((uint)a.s3, b, 0),
                x8_row((uint)a.s4, b, 0), x8_row((uint)a.s5, b, 0), x8_row((uint)a.s6, b, 0), x8_row((uint)a.s7, b, 0));
}
#else
#define x8_mad(a, b) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (int8)(0))
#endif
#if defined(cl_intel_subgroup_local_block_io) && !defined(X8_EMU)
#define LRD8(p) as_int8(intel_sub_group_block_read8(p))
#else
inline int8 lrd8(__local const uint* p) {
  const int l = get_sub_group_local_id();
  return as_int8((uint8)(p[l], p[8 + l], p[16 + l], p[24 + l], p[32 + l], p[40 + l], p[48 + l], p[56 + l]));
}
#define LRD8(p) lrd8(p)
#endif
#ifdef WG_NOLOAD
#define WG_SKIP 1
#else
#define WG_SKIP 0
#endif

// The arguments are pp_kit_moe_wg.cl's. grid (N / (16 NG) x NL, ny), local (NL, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_wg8(__global const uint* restrict wq, __global const uint* restrict wh,
                      __global const char* restrict aq, __global const float* restrict asc,
                      __global float* restrict C, int M, int N, int K, int ldc, int accumulate,
                      __global const int* restrict tiles, __global const int* restrict tstart, int e0, int e1,
                      __global const int* restrict rowmap, int use_map, __global const float* restrict rowscale,
                      int use_scale) {
  __local uint sa[2][TS * 16] __attribute__((aligned(64)));
  __local uint sw[2][NG * 256] __attribute__((aligned(64)));  // [buf][group][half][lo / hi][word 0..7][lane 0..7]
  __local int stok[TS];
  const int nsb = K / 256, lane = get_sub_group_local_id(), sg = get_sub_group_id(), lid = get_local_id(0);
  const int sm = sg % WM, sn = sg / WM;
  const int gb = (int)get_group_id(0) * NG;
  const int t_end = tstart[e1];
  for (int t = tstart[e0] + get_group_id(1); t < t_end; t += get_num_groups(1)) {
    const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lid; i < TS; i += NL) {
      const int r = r0 + min(i, nr - 1);
      stok[i] = use_map ? rowmap[r] : r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const size_t g0 = (size_t)(e - e0) * (N / 16) + gb;
#define WG8_LOAD(q, b)                                                                                                \
    if (!WG_SKIP) {                                                                                                   \
      for (int i = lid; i < TS * 16; i += NL) {                                                                       \
        const int sl = i / 16, w = i % 16;                                                                            \
        const uint v = *(__global const uint*)(aq + (size_t)stok[sl] * K + (q) * 64 + 4 * w);                         \
        sa[b][(((sl / 8) * 2 + w / 8) * 8 + sl % 8) * 8 + w % 8] = v;                                                 \
      }                                                                                                               \
      for (int i = lid; i < NG * 256; i += NL) {                                                                      \
        const int gl = i / 256, k = (i % 256) / 16, col = i % 16;                                                     \
        sw[b][((gl * 2 + col / 8) * 2 + k / 8) * 64 + (k % 8) * 8 + col % 8] =                                        \
            wq[((g0 + gl) * nsb * 4 + (q)) * 256 + i % 256];                                                          \
      }                                                                                                               \
    }
#ifdef WG_STAGE
#if (TS * 16) % NL || (NG * 256) % NL
#error "WG_STAGE: the chunk's words not a whole number a work-item"
#endif
#define WG_NA (TS * 16 / NL)
#define WG_NW (NG * 256 / NL)
    uint ra[WG_NA], rw[WG_NW];  // (the next chunk's words, this work-item's)
#define WG_FETCH(q)                                                                                                   \
    if (!WG_SKIP) {                                                                                                   \
      _Pragma("unroll") for (int k = 0; k < WG_NA; ++k) {                                                             \
        const int i = lid + k * NL;                                                                                   \
        ra[k] = *(__global const uint*)(aq + (size_t)stok[i / 16] * K + (q) * 64 + 4 * (i % 16));                    \
      }                                                                                                               \
      _Pragma("unroll") for (int k = 0; k < WG_NW; ++k) {                                                             \
        const int i = lid + k * NL;                                                                                   \
        rw[k] = wq[((g0 + i / 256) * nsb * 4 + (q)) * 256 + i % 256];                                                 \
      }                                                                                                               \
    }
#define WG_PUT(b)                                                                                                     \
    if (!WG_SKIP) {                                                                                                   \
      _Pragma("unroll") for (int k = 0; k < WG_NA; ++k) {                                                             \
        const int i = lid + k * NL, sl = i / 16, w = i % 16;                                                          \
        sa[b][(((sl / 8) * 2 + w / 8) * 8 + sl % 8) * 8 + w % 8] = ra[k];                                             \
      }                                                                                                               \
      _Pragma("unroll") for (int k = 0; k < WG_NW; ++k) {                                                             \
        const int i = lid + k * NL, gl = i / 256, kk = (i % 256) / 16, col = i % 16;                                  \
        sw[b][((gl * 2 + col / 8) * 2 + kk / 8) * 64 + (kk % 8) * 8 + col % 8] = rw[k];                               \
      }                                                                                                               \
    }
#endif
    float res[2 * CS][16];
#pragma unroll
    for (int h = 0; h < 2 * CS; ++h)
#pragma unroll
      for (int m = 0; m < 16; ++m) res[h][m] = 0.0f;
    const int tok0 = stok[16 * sm + lane], tok1 = stok[16 * sm + 8 + lane];
#ifdef WG_STAGE
    WG_FETCH(0)
    WG_PUT(0)
#else
    WG8_LOAD(0, 0)
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 0; s < nsb; ++s) {
      float d[2 * CS];
      uint hsc[2 * CS][4];
#pragma unroll
      for (int h = 0; h < 2 * CS; ++h) {
        __global const uint* hp = wh + ((g0 + sn * CS + h / 2) * nsb + s) * HDR * 16 + (h & 1) * SG;
        d[h] = as_float(intel_sub_group_block_read(hp));
#pragma unroll
        for (int k = 0; k < 4; ++k) hsc[h][k] = intel_sub_group_block_read(hp + (2 + k) * 16);
      }
      float tq[2 * CS][16];
#pragma unroll
      for (int h = 0; h < 2 * CS; ++h)
#pragma unroll
        for (int m = 0; m < 16; ++m) tq[h][m] = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int q = s * 4 + j, b = q & 1;
#ifdef WG_STAGE
        if (q + 1 < nsb * 4) WG_FETCH(q + 1)
#else
        if (q + 1 < nsb * 4) WG8_LOAD(q + 1, b ^ 1)
#endif
        const float avl[2] = {asc[((size_t)s * 8 + 2 * j) * M + tok0], asc[((size_t)s * 8 + 2 * j) * M + tok1]};
        const float avh[2] = {asc[((size_t)s * 8 + 2 * j + 1) * M + tok0], asc[((size_t)s * 8 + 2 * j + 1) * M + tok1]};
        int8 al[2], ah[2];
#pragma unroll
        for (int v = 0; v < 2; ++v) {
          __local const uint* ap = &sa[b][((2 * sm + v) * 2) * 64];
          al[v] = LRD8(ap), ah[v] = LRD8(ap + 64);
        }
#pragma unroll
        for (int h = 0; h < 2 * CS; ++h) {
          __local const uint* wp = &sw[b][((sn * CS + h / 2) * 2 + (h & 1)) * 128];
          const int8 lo = LRD8(wp), hi = LRD8(wp + 64);
          const int sc0 = SBYTE(hsc[h][j], 0), sc1 = SBYTE(hsc[h][j], 1), sc2 = SBYTE(hsc[h][j], 2),
                    sc3 = SBYTE(hsc[h][j], 3);
#pragma unroll
          for (int v = 0; v < 2; ++v) {
            int c0[8], c1[8];
#if SC32
            vstore8(x8_mad(al[v], lo), 0, c0);
            vstore8(x8_mad(ah[v], hi), 0, c1);
#else
            int c2[8], c3[8];
            vstore8(x8_mad(al[v], (int8)(lo.s0, lo.s1, lo.s2, lo.s3, 0, 0, 0, 0)), 0, c0);
            vstore8(x8_mad(al[v], (int8)(0, 0, 0, 0, lo.s4, lo.s5, lo.s6, lo.s7)), 0, c1);
            vstore8(x8_mad(ah[v], (int8)(hi.s0, hi.s1, hi.s2, hi.s3, 0, 0, 0, 0)), 0, c2);
            vstore8(x8_mad(ah[v], (int8)(0, 0, 0, 0, hi.s4, hi.s5, hi.s6, hi.s7)), 0, c3);
#endif
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              const int m = 8 * v + p;
#if SC32
              const int plo = MULS(c0[p], sc0), phi = MULS(c1[p], sc2);
#else
              const int plo = MULS(c0[p], sc0) + MULS(c1[p], sc1), phi = MULS(c2[p], sc2) + MULS(c3[p], sc3);
#endif
#ifdef WG_NOPOST
              tq[h][m] += as_float(plo + phi);
#else
              tq[h][m] = fma(BCAST(avl[v], p), (float)plo, fma(BCAST(avh[v], p), (float)phi, tq[h][m]));
#endif
            }
          }
        }
#ifdef WG_STAGE
        if (q + 1 < nsb * 4) WG_PUT(b ^ 1)
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
      }
#pragma unroll
      for (int h = 0; h < 2 * CS; ++h)
#pragma unroll
        for (int m = 0; m < 16; ++m) res[h][m] = fma(d[h], tq[h][m], res[h][m]);
    }
    const float rsc[2] = {use_scale ? rowscale[r0 + min(16 * sm + lane, nr - 1)] : 1.0f,
                          use_scale ? rowscale[r0 + min(16 * sm + 8 + lane, nr - 1)] : 1.0f};
#pragma unroll
    for (int h = 0; h < 2 * CS; ++h)
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (16 * sm + m >= nr) break;
        __global uint* cp =
            (__global uint*)(C + (size_t)(r0 + 16 * sm + m) * ldc + (gb + sn * CS + h / 2) * 16 + (h & 1) * SG);
        float v = res[h][m] * BCAST(rsc[m / 8], m % 8);
        if (accumulate == 1) {
          v += as_float(intel_sub_group_block_read(cp));
        } else if (accumulate == 2) {
          const float gate = as_float(intel_sub_group_block_read(cp));
          v *= gate / (1.0f + exp(-gate));
        }
        intel_sub_group_block_write(cp, as_uint(v));
      }
  }
}
