// Whether an image / audio encoder still fits the GPU before it is uploaded (docs/gpu-failsafe.md section 2). A load
// keeps room for it (zero/encoder_bytes.h), but that is a plan: another program can take the room later, and an
// upload past the card's memory can slow the whole computer down (a B580 on Linux froze with 11.78 of its
// 11.93 GB in use, 2026-12-16; that this was the cause is likely, not proved).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

// "" when `need` bytes fit the `have` free ones, else what to tell the user
inline std::string encoder_room_error(uint64_t need, uint64_t have, const char* what) {
  if (need <= have) return "";
  char b[320];
  snprintf(b, sizeof b,
           "not enough GPU memory for the %s encoder: it needs %.2f GiB more, %.2f GiB are free. Close other programs "
           "that use the GPU, or load the model with a smaller --ctx",
           what, need / 1073741824.0, have / 1073741824.0);
  return b;
}
