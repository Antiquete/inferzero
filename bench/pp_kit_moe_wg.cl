// The expert tiles as work-group tiles on 16-lane XMX (bench/pp_kit_moe.h; not used by the engine): WM x WN
// sub-groups share one tile of 16 WM slots of an expert and 16 CS WN of its columns, so an activation row is fetched
// once for the work-group's columns and a weight column once for its slots. gemm.cl's -DMOE_TILES tile (W8 layouts
// 100 / 101, -DACT32) with each output's sums in the same order, the weight scale in f32 as -DTILE_FSC: the same
// results bit for bit. tile.h.cl goes in front (tile_i8_r8: the DPAS, emulated with -DTILE_EMU).
//
// Why not more slots a sub-group (the kit's 32 / 64-slot tiles, 2026-12-15): one sub-group with TM slots read the
// weights once per TM slots, yet a Pro B60 took 2x / 4x the time at 32 / 64 (#121), without spills. Its time followed
// the work around each DPAS, which grows with the slots: per DPAS (8 slots x 16 columns x 32 values) 16 two-byte
// gathers of activation rows, 2 scale shuffles a slot and the per-32 epilogue (~20 SIMD16 instructions against a
// DPAS of ~16 XMX cycles on a B70). Here a sub-group keeps 16 slots, and its operands come from local memory in the
// DPAS's own layout: one block read an operand, each feeding CS (A) or 2 (the slot halves) DPAS.
//
//   A: WM 4, WN 2, CS 2: 64 slots x 64 columns a work-group, the weights through local memory too (WM > 1)
//   B: WM 1, WN 8, CS 1: 16 slots x 128 columns, for the experts with few slots; weights straight from memory
//
// Two measures, not forms (wrong results, not checked): -DWG_NOLOAD, no chunk loaded (local memory read as it is),
// so the time of the DPAS, the epilogue and the local reads; -DWG_NOPOST also without the epilogue, the DPAS alone.
//
// -DWG_STAGE (2026-12-19, P2): the next chunk's global loads into registers at the top of this chunk, stored into the
// other buffer after this chunk's DPAS. Without it each load is waited on before its store (ocloc 26.40 bmg-g21:
// sync on the load's token, then the store), so every chunk waits out its loads before the DPAS. The same values in
// the same buffers: the same results.
//
// Local memory, two buffers used by turns (one barrier a 64-value chunk): activations 2 x 16 WM x 64 bytes, weights
// 2 x WN CS KB with WM > 1, the slots' activation rows 16 WM ints. A: 8 + 8 KB; B: 2 KB.
#ifndef WM
#define WM 4
#endif
#ifndef WN
#define WN 2
#endif
#ifndef CS
#define CS 2
#endif
#define SG 16
#define TS (16 * WM)   // (slots a tile)
#define NG (WN * CS)   // (column groups of 16 a work-group)
#define NL (WM * WN * SG)
#define WSLM (WM > 1)  // (the weights shared through local memory)
#define SC32 (QTYPE & 1)
#define HDR 10         // (W8's header words a lane a superblock: d, dmin, 4 scale words, 4 min words)
#define SBYTE(x, i) ((int)(char)(((x) >> (8 * (i))) & 0xFF))
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))
#if defined(cl_intel_subgroup_local_block_io) && !defined(TILE_EMU)
#define LRD_US8(p) intel_sub_group_block_read_us8(p)
#define LRD8(p) intel_sub_group_block_read8(p)
#else
inline ushort8 lrd_us8(__local const ushort* p) {
  const int l = get_sub_group_local_id();
  return (ushort8)(p[l], p[16 + l], p[32 + l], p[48 + l], p[64 + l], p[80 + l], p[96 + l], p[112 + l]);
}
inline uint8 lrd8(__local const uint* p) {
  const int l = get_sub_group_local_id();
  return (uint8)(p[l], p[16 + l], p[32 + l], p[48 + l], p[64 + l], p[80 + l], p[96 + l], p[112 + l]);
}
#define LRD_US8(p) lrd_us8(p)
#define LRD8(p) lrd8(p)
#endif

// The arguments are gemm.cl's MOE_TILES ones (no absum, no situ); tiles: (expert, first slot, rows) of TS slots.
// grid (N / (16 NG) x NL, ny), local (NL, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_wg(__global const uint* restrict wq, __global const uint* restrict wh,
                     __global const char* restrict aq, __global const float* restrict asc,
                     __global float* restrict C, int M, int N, int K, int ldc, int accumulate,
                     __global const int* restrict tiles, __global const int* restrict tstart, int e0, int e1,
                     __global const int* restrict rowmap, int use_map, __global const float* restrict rowscale,
                     int use_scale) {
  __local uint sa[2][TS * 16] __attribute__((aligned(64)));  // [buf][slot / 8][half][slot % 8][16 words of 2 bytes]
#if WSLM
  __local uint sw[2][NG * 256] __attribute__((aligned(64)));  // [buf][column group][256 words], as wq lays a chunk
#endif
  __local int stok[TS];
  const int nsb = K / 256, lane = get_sub_group_local_id(), sg = get_sub_group_id(), lid = get_local_id(0);
  const int sm = sg % WM, sn = sg / WM;  // (this sub-group's slots 16 sm.., its column groups CS sn..)
  const int gb = (int)get_group_id(0) * NG;  // (the work-group's first column group of an expert)
  const int t_end = tstart[e1];
  for (int t = tstart[e0] + get_group_id(1); t < t_end; t += get_num_groups(1)) {
    const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
    barrier(CLK_LOCAL_MEM_FENCE);  // (the last tile's reads of stok and the buffers are done)
    for (int i = lid; i < TS; i += NL) {
      const int r = r0 + min(i, nr - 1);
      stok[i] = use_map ? rowmap[r] : r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const size_t g0 = (size_t)(e - e0) * (N / SG) + gb;  // (the stacked decoded experts' column group)
    // a 64-value chunk q (superblock q / 4, part q % 4) into buffer b
#define WG_LOAD(q, b)                                                                                                 \
    if (!WG_SKIP) {                                                                                                   \
      for (int i = lid; i < TS * 16; i += NL) {                                                                       \
        const int sl = i / 16, w = i % 16;                                                                            \
        const uint v = *(__global const uint*)(aq + (size_t)stok[sl] * K + (q) * 64 + 4 * w);                         \
        sa[b][(((sl / 8) * 2 + w / 8) * 8 + sl % 8) * 8 + w % 8] = v;                                                 \
      }                                                                                                               \
      if (WSLM)                                                                                                       \
        for (int i = lid; i < NG * 256; i += NL)                                                                      \
          WSW(b, i, wq[((g0 + i / 256) * nsb * 4 + (q)) * 256 + i % 256]);                                            \
    }
#ifdef WG_NOLOAD
#define WG_SKIP 1
#else
#define WG_SKIP 0
#endif
#if WSLM
#define WSW(b, i, v) (sw[b][i] = (v))
#else
#define WSW(b, i, v) ((void)0)
#endif
#ifdef WG_STAGE
#if (TS * 16) % NL || (WSLM && (NG * 256) % NL)
#error "WG_STAGE: the chunk's words not a whole number a work-item"
#endif
#define WG_NA (TS * 16 / NL)
#define WG_NW (WSLM ? NG * 256 / NL : 1)
    uint ra[WG_NA], rw[WG_NW];  // (the next chunk's words, this work-item's)
#define WG_FETCH(q)                                                                                                   \
    if (!WG_SKIP) {                                                                                                   \
      _Pragma("unroll") for (int k = 0; k < WG_NA; ++k) {                                                             \
        const int i = lid + k * NL;                                                                                   \
        ra[k] = *(__global const uint*)(aq + (size_t)stok[i / 16] * K + (q) * 64 + 4 * (i % 16));                    \
      }                                                                                                               \
      if (WSLM) _Pragma("unroll") for (int k = 0; k < WG_NW; ++k) {                                                   \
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
      if (WSLM) _Pragma("unroll") for (int k = 0; k < WG_NW; ++k) WSW(b, lid + k * NL, rw[k]);                        \
    }
#endif
    float res[CS][16];
#pragma unroll
    for (int c = 0; c < CS; ++c)
#pragma unroll
      for (int m = 0; m < 16; ++m) res[c][m] = 0.0f;
    const int tokl = stok[16 * sm + lane];  // (this lane's slot, for its activation scales)
#ifdef WG_STAGE
    WG_FETCH(0)
    WG_PUT(0)
#else
    WG_LOAD(0, 0)
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 0; s < nsb; ++s) {
      float d[CS];
      uint hsc[CS][4];
#pragma unroll
      for (int c = 0; c < CS; ++c) {
        __global const uint* hp = wh + ((g0 + sn * CS + c) * nsb + s) * HDR * SG;
        d[c] = as_float(intel_sub_group_block_read(hp));
        const uint4 h4 = intel_sub_group_block_read4(hp + 2 * SG);
        hsc[c][0] = h4.s0, hsc[c][1] = h4.s1, hsc[c][2] = h4.s2, hsc[c][3] = h4.s3;
      }
      float tq[CS][16];
#pragma unroll
      for (int c = 0; c < CS; ++c)
#pragma unroll
        for (int m = 0; m < 16; ++m) tq[c][m] = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int q = s * 4 + j, b = q & 1;
#ifdef WG_STAGE
        if (q + 1 < nsb * 4) WG_FETCH(q + 1)
#else
        if (q + 1 < nsb * 4) WG_LOAD(q + 1, b ^ 1)
#endif
        const float avl = asc[((size_t)s * 8 + 2 * j) * M + tokl], avh = asc[((size_t)s * 8 + 2 * j + 1) * M + tokl];
        short8 al[2], ah[2];
#pragma unroll
        for (int v = 0; v < 2; ++v) {
          __local const ushort* ap = (__local const ushort*)&sa[b][((2 * sm + v) * 2) * 64];
          al[v] = as_short8(LRD_US8(ap)), ah[v] = as_short8(LRD_US8(ap + 128));
        }
#pragma unroll
        for (int c = 0; c < CS; ++c) {
          const int gl = sn * CS + c;
#if WSLM
          const uint8 lo = LRD8(&sw[b][gl * 256]), hi = LRD8(&sw[b][gl * 256 + 128]);
#else
          __global const uint* dp = wq + ((g0 + gl) * nsb * 4 + q) * 256;
          const uint8 lo = intel_sub_group_block_read8(dp), hi = intel_sub_group_block_read8(dp + 128);
#endif
          const int sc0 = SBYTE(hsc[c][j], 0), sc1 = SBYTE(hsc[c][j], 1), sc2 = SBYTE(hsc[c][j], 2),
                    sc3 = SBYTE(hsc[c][j], 3);
#pragma unroll
          for (int v = 0; v < 2; ++v) {
#if SC32
            const int8 x0 = tile_i8_r8(al[v], as_int8(lo), (int8)(0)), x1 = tile_i8_r8(ah[v], as_int8(hi), (int8)(0));
            const int c0[8] = {x0.s0, x0.s1, x0.s2, x0.s3, x0.s4, x0.s5, x0.s6, x0.s7};
            const int c1[8] = {x1.s0, x1.s1, x1.s2, x1.s3, x1.s4, x1.s5, x1.s6, x1.s7};
#else
            const int8 x0 = tile_i8_r8(al[v], as_int8((uint8)(lo.s0, lo.s1, lo.s2, lo.s3, 0u, 0u, 0u, 0u)), (int8)(0));
            const int8 x1 = tile_i8_r8(al[v], as_int8((uint8)(0u, 0u, 0u, 0u, lo.s4, lo.s5, lo.s6, lo.s7)), (int8)(0));
            const int8 x2 = tile_i8_r8(ah[v], as_int8((uint8)(hi.s0, hi.s1, hi.s2, hi.s3, 0u, 0u, 0u, 0u)), (int8)(0));
            const int8 x3 = tile_i8_r8(ah[v], as_int8((uint8)(0u, 0u, 0u, 0u, hi.s4, hi.s5, hi.s6, hi.s7)), (int8)(0));
            const int c0[8] = {x0.s0, x0.s1, x0.s2, x0.s3, x0.s4, x0.s5, x0.s6, x0.s7};
            const int c1[8] = {x1.s0, x1.s1, x1.s2, x1.s3, x1.s4, x1.s5, x1.s6, x1.s7};
            const int c2[8] = {x2.s0, x2.s1, x2.s2, x2.s3, x2.s4, x2.s5, x2.s6, x2.s7};
            const int c3[8] = {x3.s0, x3.s1, x3.s2, x3.s3, x3.s4, x3.s5, x3.s6, x3.s7};
#endif
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              const int m = 8 * v + p;
#if SC32
              const float plo = (float)c0[p] * (float)sc0, phi = (float)c1[p] * (float)sc2;
#else
              const float plo = fma((float)c1[p], (float)sc1, (float)c0[p] * (float)sc0);
              const float phi = fma((float)c3[p], (float)sc3, (float)c2[p] * (float)sc2);
#endif
#ifdef WG_NOPOST
              tq[c][m] += as_float(c0[p] + c1[p]);
#else
              tq[c][m] = fma(BCAST(avl, m), plo, fma(BCAST(avh, m), phi, tq[c][m]));
#endif
            }
          }
        }
#ifdef WG_STAGE
        if (q + 1 < nsb * 4) WG_PUT(b ^ 1)
#endif
        barrier(CLK_LOCAL_MEM_FENCE);  // (buffer b is read; the next chunk's load may write it)
      }
#pragma unroll
      for (int c = 0; c < CS; ++c)
#pragma unroll
        for (int m = 0; m < 16; ++m) res[c][m] = fma(d[c], tq[c][m], res[c][m]);
    }
    const int rl = r0 + min(16 * sm + lane, nr - 1);
    const float rsc = use_scale ? rowscale[rl] : 1.0f;
#pragma unroll
    for (int c = 0; c < CS; ++c)
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (16 * sm + m >= nr) break;
        __global uint* cp = (__global uint*)(C + (size_t)(r0 + 16 * sm + m) * ldc + (gb + sn * CS + c) * SG);
        float v = res[c][m] * BCAST(rsc, m);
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
