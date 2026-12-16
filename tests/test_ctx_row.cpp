// When a remembered --ctx auto row is used again (src/ctx_row.h). No GPU.
#include "../src/ctx_row.h"
#include <cstdio>

int main() {
  const double MiB = 1048576.0, card = 15.9 * 1024 * MiB, budget = 14.8 * 1024 * MiB;
  struct Case { double row, now; bool moves, want; const char* what; };
  const Case cases[] = {
      {card, card, false, true, "a fixed figure, the same"},
      {card, card - 2 * MiB, false, false, "a fixed figure, another one"},
      {budget, card, false, false, "a budget's row against the whole card (the bug: every row computed again)"},
      {budget, budget, true, true, "a budget, the same"},
      {budget, budget - 40 * MiB, true, true, "a budget, a little less"},
      {budget, budget - 100 * MiB, true, false, "a budget, less than the plan's margin holds"},
      {budget, budget + 300 * MiB, true, true, "a budget, a little more"},
      {budget, budget + 800 * MiB, true, false, "a budget, room for a larger context"},
  };
  int bad = 0;
  for (const Case& c : cases)
    if (ctx_row_holds(c.row, c.now, c.moves) != c.want) printf("FAIL %s\n", c.what), ++bad;
  printf("test_ctx_row: %s\n", bad ? "FAILED" : "ALL OK");
  return bad != 0;
}
