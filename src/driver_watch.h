// A driver call that never returns (docs/gpu-failsafe.md section 2, 2026-12-16). Every time limit on a GPU wait is
// ours, so none fires when the driver itself stands still: two launches, the driver's own thread and its memory-trim
// callback waited for each other's locks inside Intel's Level Zero driver for good, at 0 % CPU and without a word (two
// simulated GPUs over Windows' memory budget). A thread notes that it is inside a call (two stores, no clock); one
// watcher thread looks every few seconds: the same call still open for the whole limit ends the process as a hang
// (gpufail::gpu_fatal, code 3, the marker), as the thread can never be brought back.
// The limit: ARC_GPU_WAIT_S when set, 0 for none (no watcher then), else 180 s. It is counted in the watcher's own
// rounds, so a computer that slept is not taken for a hang. Not watched: a split model's worker
// threads, which TpEngine gives up on by itself.
#pragma once
#include "gpu_fail.h"
#include <algorithm>

namespace gpufail {
struct CallSlot {
  std::atomic<bool> taken{false};
  std::atomic<uint32_t> seq{0};  // (odd: inside a call; each call has numbers of its own)
};
inline constexpr int kCallSlots = 64;  // (threads that call the driver; one past it is not watched)
inline CallSlot call_slots[kCallSlots];
inline thread_local bool call_watched = true;

inline double call_limit_s() {
  static const char* const e = getenv("ARC_GPU_WAIT_S");
  char* end = nullptr;
  const double s = e ? strtod(e, &end) : 0.0;
  if (e && end != e && s <= 0) return 0.0;  // (0 by hand: no limit, as on our own waits)
  return s > 0 ? std::max(5.0, s) : 180.0;
}
inline void call_watcher() {
  const double limit = call_limit_s();
  const int round_s = std::clamp((int)(limit / 10), 1, 5);
  uint32_t last[kCallSlots] = {};
  double open_s[kCallSlots] = {};
  for (;;) {
    std::this_thread::sleep_for(std::chrono::seconds(round_s));
    for (int i = 0; i < kCallSlots; ++i) {
      const uint32_t q = call_slots[i].seq.load(std::memory_order_relaxed);
      open_s[i] = (q & 1) && q == last[i] ? open_s[i] + round_s : 0.0;
      last[i] = q;
      if (open_s[i] >= limit)
        gpu_fatal(Hang, "the GPU driver did not return from a call for " + std::to_string((int)limit) +
                            " s (the driver stands still, or the GPU hangs)");
    }
  }
}
// this thread's slot, taken at its first call and given back when it ends; nullptr: none free
struct CallThread {
  CallSlot* s = nullptr;
  CallThread() {
    for (CallSlot& c : call_slots)
      if (!c.taken.exchange(true)) {
        s = &c;
        break;
      }
    static const bool started = call_limit_s() > 0 && (std::thread(call_watcher).detach(), true);
    (void)started;
  }
  ~CallThread() {
    if (s) s->taken = false;
  }
};
// in scope around a call into the driver (never around one that waits for the GPU's work: those have their own limit)
struct DriverCall {
  CallSlot* s = nullptr;
  DriverCall() {
    if (!call_watched) return;
    static thread_local CallThread t;
    if (t.s && !(t.s->seq.load(std::memory_order_relaxed) & 1)) s = t.s, step();  // (inside a call: the outer one's)
  }
  ~DriverCall() {
    if (s) step();
  }
  void step() { s->seq.store(s->seq.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); }
  DriverCall(const DriverCall&) = delete;
  DriverCall& operator=(const DriverCall&) = delete;
};
// ARC_GPU_FAULT_TEST=stuck (a test): the first launch stands still in its call, as that driver did
inline void stuck_test() {
  static const bool on = getenv("ARC_GPU_FAULT_TEST") && std::string(getenv("ARC_GPU_FAULT_TEST")) == "stuck";
  while (on) std::this_thread::sleep_for(std::chrono::seconds(1));
}
}  // namespace gpufail
