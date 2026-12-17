// A group of experts' activation rows copied into slot order, so that gemm.cl's expert tile can read 8 slots at once
// (-DTILE_2D, bench/pp_kit_moe.h; not used by the engine). Slots past the last one repeat it.
#define SG 16

// the int8 rows: one sub-group a slot; K a multiple of 256. grid (16 * slots), local 16
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_rows(__global const uint* restrict aq, __global uint* restrict out,
                       __global const int* restrict rowmap, int K, int ns) {
  const int s = get_group_id(0);
  __global const uint* a = aq + (size_t)rowmap[min(s, ns - 1)] * (K / 4);
  __global uint* o = out + (size_t)s * (K / 4);
  for (int k = 0; k < K / 4; k += 64) intel_sub_group_block_write4(o + k, intel_sub_group_block_read4(a + k));
}

// their scales, [K / 32][M] to [K / 32][MS]: one sub-group 16 slots of one 32-block. grid (MS, K / 32), local (16, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_rows_sc(__global const uint* restrict asc, __global uint* restrict out,
                          __global const int* restrict rowmap, int M, int MS, int ns) {
  const int s = get_global_id(0), b = get_global_id(1);
  const uint v = asc[(size_t)b * M + rowmap[min(s, ns - 1)]];
  intel_sub_group_block_write(out + (size_t)b * MS + s - get_sub_group_local_id(), v);
}
