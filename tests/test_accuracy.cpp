// The accuracy classes (zero/gemm/accuracy.h): no switch gives a two-pass model a one-pass route. Every model of the
// table against every combination of the switches, with the tile / GEMV routes and H8 at the passes they would run
// with; then the passes against the rule they replaced (q2_init, main 9751a120, copied below as it was), which differ
// only where a switch asked for less than the class. No GPU needed.
//   ./build.sh test_accuracy && bin/test_accuracy   (ALL OK)
#include "../zero/gemm/accuracy.h"
#include <cstdio>

using namespace gemm;
static int fails = 0, cases = 0;
static void check(bool ok, const char* what, const char* model, const AccuracyEnv& e) {
  ++cases;
  if (ok) return;
  ++fails;
  printf("FAIL %s: %s (ARC_G4_ONE %d, ARC_G4_Q2MM %d, ARC_Q3_Q2 %d)\n", model, what, e.g4_one, e.g4_q2mm, e.q3_q2);
}

// Before: q2_init's q2mm_ (without Flash Next's own switch)
static bool two_before(const AccuracyModel& m, const AccuracyEnv& e) {
  const bool g4_one = m.gemma && ((m.gemma_ple && !(e.g4_q2mm > 0)) || e.g4_one > 0);
  const bool q3_one = e.q3_q2 == 0;
  return (m.gemma && !g4_one) || (m.qwen3 && !q3_one);
}

int main() {
  const struct { const char* name; AccuracyModel m; Accuracy need; bool h8; } models[] = {
      {"Gemma 4 12B / 26B / 31B", {true, false, false}, Accuracy::TwoPass, false},
      {"Gemma 4 E2B / E4B", {true, true, false}, Accuracy::OnePass, false},
      {"Qwen3 dense", {false, false, true}, Accuracy::TwoPass, false},
      {"the other models", {false, false, false}, Accuracy::OnePass, true},
  };
  for (const auto& t : models)
    for (int one = -1; one <= 1; ++one)
      for (int q2 = -1; q2 <= 1; ++q2)
        for (int q3 = -1; q3 <= 1; ++q3) {
          const AccuracyEnv e{one, q2, q3};
          const char* no = nullptr;
          const Accuracy run = accuracy_run(t.m, e, &no);
          check(accuracy_of(t.m) == t.need, "its class", t.name, e);
          check(h8_default_ok(t.m) == t.h8, "H8 by default", t.name, e);
          check((int)run >= (int)t.need, "runs with fewer passes than its class", t.name, e);
          // (the switch that asked for less is named, and only then is the answer another than before)
          const bool changed = (run == Accuracy::TwoPass) != two_before(t.m, e);
          check((no != nullptr) == changed, "differs from before", t.name, e);
          const bool one_ok = t.need == Accuracy::OnePass;
          check(accuracy_ok(t.need, false, (int)run), "its own tile or GEMV refused", t.name, e);
          check(accuracy_ok(t.need, false, 1) == one_ok, "a tile or GEMV run once", t.name, e);
          check(accuracy_ok(t.need, true, 1) == one_ok && accuracy_ok(t.need, true, 2) == one_ok, "H8", t.name, e);
        }
  printf("test_accuracy: %d cases, %d failed\n%s\n", cases, fails, fails ? "FAILED" : "ALL OK");
  return fails != 0;
}
