// Whether a remembered --ctx auto row (ctx-auto.txt) still holds for the GPU memory its plan would count now.
#pragma once
#include <cstdint>

// row: the bytes the row's plan counted; now: what a plan counts now; moves: that figure is Windows' budget of a
// discrete card, which follows what other programs take, so it is hardly ever the same twice. Then the row holds while
// its plan still fits (up to 64 MiB less: the plans keep more than that free) and no more than 512 MiB came free since
// (more would give a larger context). Otherwise the two are one figure, to 1 MiB
inline bool ctx_row_holds(double row, double now, bool moves) {
  const double MiB = 1048576.0, d = now - row;
  return moves ? d >= -64 * MiB && d <= 512 * MiB : d >= -MiB && d <= MiB;
}
