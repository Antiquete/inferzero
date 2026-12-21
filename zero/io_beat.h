// Process-wide signs of life for a split model's waits (zero/mgpu/engine_tp.h): a shard waiting at a sum takes a
// change of either as progress, so a shard that is slow for a known reason is not taken for one that hangs.
// - g_expert_reads_done: the expert reads from the SSD that finished (ExpertStore::read_ssd). A cold first prompt of
//   DeepSeek-V4.1 over 4 B60s, every shard reading its experts at once, passed the 120-s limit while GPU 1 was still
//   reading (issue #4, 2026-11-15).
// - g_kernel_builds: a program build's start and its end (ClRt::build, zero/clrt.h), from the cache or compiled. The
//   first runz after an update, 4 Pro B60s, gave up at the first prompt chunk ("no sum completed for 120 s", every GPU
//   "does not answer") while the shards compiled their kernels (manoreken2, PR #100, release 2026.11.28.01).
// - g_kernel_builds_live: the builds running now. One build longer than the limit changes no count while it runs.
// The GPU waits of a split model's shard (zrt::sync, zrt::wait_guarded, zero/clrt.h) take them too (2026-12-21): a
// shard's list waits on another shard's events, so its GPU idles while that shard's host compiles, and 4 Pro B50s'
// first --bench-pp 4096 stopped at "GPU 0: its work did not finish within 120 s" (catduckgnaf, #131).
#pragma once
#include <atomic>

inline std::atomic<unsigned long long> g_expert_reads_done{0};
inline std::atomic<unsigned long long> g_kernel_builds{0};
inline std::atomic<int> g_kernel_builds_live{0};
// (both together: what the waits compare)
inline unsigned long long io_beat() {
  return g_expert_reads_done.load(std::memory_order_relaxed) + g_kernel_builds.load(std::memory_order_relaxed);
}
// (a wait's clock restarts when this is true: a read or build finished since beat (which it updates), or a build
//  still runs)
inline bool io_alive(unsigned long long& beat) {
  const unsigned long long b = io_beat();
  const bool moved = b != beat;
  beat = b;
  return moved || g_kernel_builds_live.load(std::memory_order_relaxed) > 0;
}
