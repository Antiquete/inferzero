// The one-token MoE layer's plan keys (zero/gemm/moe_plan.h, plan-b60-generation step 2): every GPU kind's default
// (off everywhere until a kind's sweep measures a key faster), ARC_MOE_PLAN's keys and their values, the older switch
// it aliases (ARC_MOE_DN_QIN) and which of the two wins, the values the plan cannot take (left out with a note), and
// step 2d's R by the thread count (gemm::wave_rl) on a B70's, a B60's and the laptop's. No GPU needed.
//   .\build.ps1 tests\test_moe_plan.cpp; .\bin\test_moe_plan.exe   (ALL OK)
#include "../zero/gemm/moe_plan.h"
#include <cstdio>
#include <string>

static int fails = 0, cases = 0;

static void check(bool ok, const std::string& what) {
  ++cases;
  if (!ok) {
    ++fails;
    printf("FAIL %s\n", what.c_str());
  }
}

static gemm::MoeEnv env_of(const char* plan, int dn_qin = -1) {
  gemm::MoeEnv e;
  if (plan) e.plan = plan;
  e.dn_qin = dn_qin;
  return e;
}

int main() {
  for (int ki = 0; ki < (int)gemm::Kind::Count; ++ki) {
    const gemm::Kind kind = (gemm::Kind)ki;
    const std::string kn = "kind " + std::to_string(ki);
    std::string notes;
    // (the defaults: the kind's entry; qin on Xe-LPG only since 2026-12-11, off on every other kind)
    const gemm::MoePlan d = gemm::plan_moe(kind, env_of(nullptr), &notes);
    const bool q0 = kind == gemm::Kind::XeLPG;
    check(d.qin == gemm::kind_entry(kind).moe.qin && d.qin == q0 && notes.empty(), kn + ": qin's default");
    check(gemm::moe_plan_text(d) == (q0 ? "qin 1 wave 0" : "qin 0 wave 0"), kn + ": the plan's line");
    check(!d.wave && !gemm::kind_entry(kind).moe.wave, kn + ": wave's default (off everywhere)");
    for (int v : {0, 1}) {
      notes.clear();
      const std::string pl = "wave=" + std::to_string(v);
      const gemm::MoePlan p = gemm::plan_moe(kind, env_of(pl.c_str()), &notes);
      check(p.wave == (v == 1) && p.qin == d.qin && notes.empty(), kn + ": " + pl);
    }
    notes.clear();
    const gemm::MoePlan both = gemm::plan_moe(kind, env_of("qin=1,wave=1"), &notes);
    check(both.qin && both.wave && notes.empty() && gemm::moe_plan_text(both) == "qin 1 wave 1", kn + ": both keys");
    notes.clear();
    check(gemm::plan_moe(kind, env_of("wave=2"), &notes).wave == d.wave && notes.find("left out") != std::string::npos,
          kn + ": wave=2 left out");
    // (the key by hand, both values)
    for (int v : {0, 1}) {
      notes.clear();
      const std::string pl = "qin=" + std::to_string(v);
      const gemm::MoePlan p = gemm::plan_moe(kind, env_of(pl.c_str()), &notes);
      check(p.qin == (v == 1) && notes.empty(), kn + ": " + pl);
    }
    // (the alias alone, and the key winning over it in both directions)
    for (int a : {0, 1}) {
      notes.clear();
      check(gemm::plan_moe(kind, env_of(nullptr, a), &notes).qin == (a == 1) && notes.empty(),
            kn + ": ARC_MOE_DN_QIN=" + std::to_string(a));
      const std::string pl = "qin=" + std::to_string(1 - a);
      check(gemm::plan_moe(kind, env_of(pl.c_str(), a), &notes).qin == (a == 0), kn + ": " + pl + " over the alias");
    }
    // (values and keys left out, each with its note; the rest of the string still read)
    for (const char* bad : {"qin=2", "qin=", "qin", "qin=x"}) {
      notes.clear();
      const gemm::MoePlan p = gemm::plan_moe(kind, env_of(bad), &notes);
      check(p.qin == d.qin && notes.find("left out") != std::string::npos, kn + ": " + bad + " left out");
    }
    notes.clear();
    const gemm::MoePlan u = gemm::plan_moe(kind, env_of(" comb=1 , qin=1 "), &notes);
    check(u.qin && notes.find("key 'comb' not known") != std::string::npos, kn + ": an unknown key, the next one read");
  }
  // (step 2d's R: rows / rows a group, tiles, threads, the kind's R -> the R taken)
  struct W { int units, tiles, threads, cur, want; const char* what; };
  const W ws[] = {
      {512, 8, 2048, 1, 1, "Qwen4's gate / up on a B70: 4,096 sub-groups, two whole waves at R 1"},
      {512, 8, 1280, 2, 1, "a B60: R 1 and R 2 both leave 20 % of the last wave (a tie: the smaller)"},
      {512, 8, 896, 1, 1, "the laptop's 125H: R 1 fills 91 % of its fifth wave, R 2 76 %, R 4 57 %"},
      {300, 8, 1280, 1, 2, "300 rows on a B60: R 2's 1,280 sub-groups one whole wave (R 1: 95 % of two)"},
      {100, 8, 2048, 2, 1, "a launch under one wave at any R: R 1, the most sub-groups"},
      {512, 8, 0, 4, 4, "the thread count not known: the kind's R"},
      {512, 8, 640, 1, 1, "256 registers on a B60 (640): 4,096 sub-groups, 6.4 waves at R 1, 3.2 at R 2: R 1"},
  };
  for (const W& w : ws)
    check(gemm::wave_rl(w.units, w.tiles, w.threads, w.cur) == w.want, std::string("wave_rl: ") + w.what);
  printf("%d cases, %d failed\n", cases, fails);
  if (fails == 0) printf("ALL OK\n");
  return fails ? 1 : 0;
}
