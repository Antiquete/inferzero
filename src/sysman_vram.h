#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace sysman_vram {

inline bool enabled() {
  static const bool on = (!std::getenv("ARC_TP_SIM") || std::atoi(std::getenv("ARC_TP_SIM")) == 0) &&
                         (!std::getenv("ARC_SYSMAN_VRAM") || std::atoi(std::getenv("ARC_SYSMAN_VRAM")) != 0);
  return on;
}

inline constexpr uint64_t kCtxCacheMargin = 256ull * 1024 * 1024;
inline constexpr uint64_t kCtxCacheAboveTolerance = 1024ull * 1024;
inline bool cached_mem_matches(uint64_t cached, uint64_t reported) {
  return cached <= reported ? reported - cached <= kCtxCacheMargin : cached - reported <= kCtxCacheAboveTolerance;
}

struct Sample {
  int gpu = 0;
  std::string pci;
  bool ok = false;
  uint64_t free_bytes = 0;
  uint64_t total_bytes = 0;
  uint64_t self_bytes = 0;
};

struct PlanCap {
  bool available = false;
  uint64_t cap_bytes = UINT64_MAX;
  int tight_gpu = -1;
  std::string tight_pci;
  uint64_t tight_free = 0;
  uint64_t tight_total = 0;
  int failed_gpu = -1;
};

// Choose the single cross-process VRAM ceiling for a one-GPU or tensor-split plan.
// Any GPU failing its query marks the snapshot unavailable so plans keep the driver's reported memory.
inline PlanCap pick(const std::vector<Sample>& xs) {
  PlanCap out;
  if (xs.empty()) return out;
  for (const Sample& s : xs) {
    if (!s.ok || s.total_bytes == 0 || (s.free_bytes == 0 && s.self_bytes == 0)) {
      out.available = false;
      out.cap_bytes = UINT64_MAX;
      out.failed_gpu = s.gpu;
      return out;
    }
    const uint64_t self = std::min(s.self_bytes, s.total_bytes);
    const uint64_t head = s.total_bytes - self;
    const uint64_t avail = s.free_bytes < head ? s.free_bytes + self : s.total_bytes;
    if (!out.available || avail < out.cap_bytes) {
      out.available = true;
      out.cap_bytes = avail;
      out.tight_gpu = s.gpu;
      out.tight_pci = s.pci;
      out.tight_free = s.free_bytes;
      out.tight_total = s.total_bytes;
    }
  }
  return out;
}

inline uint64_t effective_mem(uint64_t reported_mem, const PlanCap& c) {
  return c.available ? std::min(reported_mem, c.cap_bytes) : reported_mem;
}

}  // namespace sysman_vram
