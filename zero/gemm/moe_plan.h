// The one-token MoE layer's plan keys (docs/plan-b60-generation.md, step 2, 2026-12-11): what a token's MoE layer folds
// into its expert kernels, from the GPU kind's entry (zero/gemm/kind_defaults.h KindMoe) and the switches. The expert
// strategy (zero/gemm/strategies/expert.h plan_experts) reads it and applies each key where the layer's form allows,
// saying once when a key asked for is not applied on a form. A plain header without the runtime, so
// tests/test_moe_plan.cpp checks it on any PC.
//
// ARC_MOE_PLAN="key=value,...": the keys by hand, for sweeps (bench/gpu_sweep -MoeDec) and owners' tests; a key set
// here wins over the older switch below. Keys:
//   qin  (0 / 1, step 2a) one token's down kernel (decode_moe.cl moe_down_q -DDN_QIN) quantizes the slots' f32 h
//        itself, both passes in precise mode, so the moe_quant launch goes; bit for bit. Only on moe_down_q's one-token
//        vector path: the down types with a vector decoder, unpadded expert rows, not the prompt's two-pass GEMM with mins
//   wave (0 / 1, step 2d) one token's gate / up and down take the row groups a sub-group runs in turn (GU_RL / DN_RL:
//        1, 2 or 4) whose launch fills the GPU's threads in the fullest last wave (wave_rl below), instead of the
//        kind's. Bit for bit: each row's sum is its own whatever the grouping. Not where ARC_MOE_RL_GU / _DN is set,
//        nor the NVFP4 down rows (their R stays 1)
// A value the plan cannot take is left out with a note. The older switch is its alias and keeps working:
// ARC_MOE_DN_QIN=0 / 1 (qin).
#pragma once
#include "kind_defaults.h"
#include <cmath>
#include <cstdlib>
#include <string>

namespace gemm {

struct MoeEnv {
  std::string plan;  // ARC_MOE_PLAN
  int dn_qin = -1;   // ARC_MOE_DN_QIN (-1 unset)
};

inline MoeEnv moe_env_read() {
  MoeEnv e;
  if (const char* v = getenv("ARC_MOE_PLAN")) e.plan = v;
  if (const char* v = getenv("ARC_MOE_DN_QIN")) e.dn_qin = atoi(v) != 0 ? 1 : 0;
  return e;
}

struct MoePlan {
  bool qin = false;   // step 2a, above
  bool wave = false;  // step 2d, above
};

// Step 2d's R: of 1, 2 and 4 row groups a sub-group, the one whose launch leaves the least of its last wave idle.
// units: a tile's row groups (rows / the rows a group); tiles: the launch's tiles; threads: the sub-groups the GPU
// holds at once (its hardware threads; half of them at 256 registers). A launch's sub-groups come in work-groups of
// 16 a tile (256 lanes). An R whose launch is under one wave is not taken (the GPU not filled), but R 1. Ties: the
// smaller R. threads 0 (not known): cur
inline int wave_rl(int units, int tiles, int threads, int cur) {
  if (threads <= 0 || units <= 0 || tiles <= 0) return cur;
  int best = cur;
  double fill = -1;
  for (int r : {1, 2, 4}) {
    const long per = ((long)(units + r - 1) / r + 15) / 16 * 16, sg = per * tiles;
    if (r > 1 && sg < threads) continue;
    const double w = (double)sg / threads, f = w / std::ceil(w);
    if (f > fill + 1e-9) fill = f, best = r;
  }
  return best;
}

// The plan for one process (it depends on the GPU kind and the switches only). notes: what was set by hand and what
// was left out (said once by the engine)
inline MoePlan plan_moe(Kind kind, const MoeEnv& env, std::string* notes = nullptr) {
  const KindMoe& k = kind_entry(kind).moe;
  MoePlan p;
  auto note = [&](const std::string& s) {
    if (notes) *notes += (notes->empty() ? "" : "; ") + s;
  };
  p.qin = k.qin;
  p.wave = k.wave;
  if (env.dn_qin >= 0) p.qin = env.dn_qin != 0;
  size_t i = 0;
  const std::string& s = env.plan;
  while (i <= s.size() && !s.empty()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    std::string t = s.substr(i, j - i);
    while (!t.empty() && t.front() == ' ') t.erase(t.begin());
    while (!t.empty() && t.back() == ' ') t.pop_back();
    i = j + 1;
    if (t.empty()) continue;
    const size_t eq = t.find('=');
    const std::string key = t.substr(0, eq), val = eq == std::string::npos ? "" : t.substr(eq + 1);
    if (key != "qin" && key != "wave") {
      note("key '" + key + "' not known (qin, wave)");
      continue;
    }
    char* end = nullptr;
    const long v = strtol(val.c_str(), &end, 10);
    if (val.empty() || !end || *end || (v != 0 && v != 1)) note(key + "=" + val + " left out: 0 or 1");
    else (key == "qin" ? p.qin : p.wave) = v != 0;
  }
  return p;
}

// The plan's line (ARC_GEMM_PLAN=1)
inline std::string moe_plan_text(const MoePlan& p) {
  return std::string("qin ") + (p.qin ? "1" : "0") + " wave " + (p.wave ? "1" : "0");
}

}  // namespace gemm
