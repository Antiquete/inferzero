// Replays an expert-route trace (ARC_XTRACE=file, zero/xcache.h) through cache policies, with the cache's own pools
// and slots, and counts the records each would read from the SSD: generation misses and prompt reads apart.
// usage: xtrace_sim trace
//   lru     the engine's policy (generation hits and misses to the front, a prompt's misses to the back)
//   slru:p  segmented LRU: experts used again in generation move to a protected part (p of the slots); victims come
//           from the other part first. A prompt's hits do not promote (a chunk touches nearly every expert)
//   lfu:w   victims among the w least recent slots: the one with the fewest uses (counts halved every 64 tokens)
//   opt     Belady (the expert used farthest in the future goes): the most any policy could save, not buildable
// The C++ port of the former bench/xtrace_sim.py (2026-11-21, no Python in the repository): the same policies, the
// same tie-breaks and the same report.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../zero/xtrace_replay.h"

using namespace xtrace;

struct Slru : Lru {
  Od prot;
  int cap;
  Slru(int n_, const std::vector<int>& keys, double p) : Lru(n_, keys), cap((int)(n_ * p)) {}
  int access(const std::vector<int>& keys, bool prompt, const KeySet& cur) override {
    int miss = 0;
    for (int k : keys) {
      if (prot.has(k)) {
        prot.to_end(k);
      } else if (od.has(k)) {
        if (prompt) {
          od.to_end(k);
        } else {
          od.del(k);
          prot.add(k);
          while ((int)prot.size() > cap) od.add(prot.pop_front());
        }
      }
    }
    for (int k : keys) {
      if (od.has(k) || prot.has(k)) continue;
      ++miss;
      if ((int)(od.size() + prot.size()) >= n) {
        bool done = false;
        for (Od* d : {&od, &prot}) {
          for (int x : d->order)
            if (!cur.count(x)) { d->del(x); done = true; break; }
          if (done) break;
        }
        if (!done) throw std::runtime_error("no victim");
      }
      od.add(k);
      if (prompt) od.to_front(k);
    }
    return miss;
  }
};

struct Lfu : Lru {
  int w;
  Cnt* cnt;
  Lfu(int n_, const std::vector<int>& keys, double w_, Cnt* c) : Lru(n_, keys), w(std::max(1, (int)(n_ * w_))), cnt(c) {}
  int victim(const KeySet& cur) override {
    bool have = false;
    int best = 0, j = 0;
    int64_t bc = 0;
    for (int k : od.order) {
      if (cur.count(k)) continue;
      auto it = cnt->find(k);
      const int64_t c = it == cnt->end() ? 0 : it->second;
      if (!have || c < bc) { best = k; bc = c; have = true; }
      ++j;
      if (j >= w || bc == 0) break;
    }
    if (!have) throw std::runtime_error("no victim");
    return best;
  }
};

static void opt(const Hdr& h, const std::vector<Call>& calls, int64_t& gen_miss, int64_t& prompt_read) {
  const int64_t INF = (int64_t)1 << 60;
  std::vector<int> seq;
  for (auto& c : calls)
    if (!c.run_start)
      for (int e : c.ids) seq.push_back(c.l * h.NE + e);
  std::vector<int64_t> nxt(seq.size(), INF);
  std::unordered_map<int, int64_t> last, first;
  for (size_t i = seq.size(); i-- > 0;) {
    auto it = last.find(seq[i]);
    nxt[i] = it == last.end() ? INF : it->second;
    last[seq[i]] = (int64_t)i;
  }
  for (size_t i = 0; i < seq.size(); ++i) first.emplace(seq[i], (int64_t)i);
  // a heap per pool of (-next use, key), the smallest first: the farthest next use, then the smallest key
  typedef std::pair<int64_t, int> E;
  typedef std::priority_queue<E, std::vector<E>, std::greater<E>> Heap;
  std::vector<KeySet> cache;
  std::vector<Heap> heaps(h.pools.size());
  std::unordered_map<int, int64_t> nu;  // key -> its next use (current)
  for (size_t g = 0; g < h.pools.size(); ++g) {
    KeySet s;
    const auto& p = h.pools[g];
    for (int j = 0; j < std::min<int>(p.n, (int)p.keys.size()); ++j)
      if (p.keys[j] >= 0) s.insert(p.keys[j]);
    for (int k : s) {
      auto it = first.find(k);
      nu[k] = it == first.end() ? INF : it->second;
      heaps[g].push({-nu[k], k});
    }
    cache.push_back(std::move(s));
  }
  gen_miss = prompt_read = 0;
  size_t i = 0;
  for (auto& c : calls) {
    if (c.run_start) continue;
    const size_t g = pool_index(h, c.l);
    KeySet& S = cache[g];
    Heap& H = heaps[g];
    const int n = h.pools[g].n;
    KeySet cur;
    for (int e : c.ids) cur.insert(c.l * h.NE + e);
    for (int e : c.ids) {
      const int k = c.l * h.NE + e;
      if (!S.count(k)) {
        (c.prompt ? prompt_read : gen_miss) += 1;
        if ((int)S.size() >= n) {
          std::vector<E> keep;
          while (true) {
            if (H.empty()) throw std::runtime_error("no victim");
            const E x = H.top();
            H.pop();
            auto it = nu.find(x.second);
            if (!S.count(x.second) || it == nu.end() || -x.first != it->second) continue;  // (stale)
            if (cur.count(x.second)) { keep.push_back(x); continue; }
            S.erase(x.second);
            break;
          }
          for (auto& x : keep) H.push(x);
        }
        S.insert(k);
      }
      nu[k] = nxt[i];
      H.push({-nu[k], k});
      ++i;
    }
  }
}

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    printf("usage: xtrace_sim trace [--tier f1,f2,...] (recorded with ARC_XTRACE=trace)\n"
           "  --tier: a RAM tier of f x every expert beside the trace's cache, its SSD reads under the old policy and\n"
           "          ARC_XTIER_COMP's complement (issue #133)\n"
           "  --cache f: each pool's slots set to f x its layers' experts instead of the trace's (the trace's keys\n"
           "          first, the rest empty)\n"
           "  --repeat N: the trace's requests N times in one process; --relabel: each repeat with every layer's\n"
           "          experts permuted (a different prompt with the same statistics)\n");
    return argc < 2 ? 2 : 0;
  }
  const char* path = argv[1];
  std::vector<double> tiers;
  double cache_f = 0;
  int repeat = 1;
  bool relabel = false;
  for (int a = 2; a < argc; ++a)
    if (!strcmp(argv[a], "--relabel")) relabel = true;
  for (int a = 2; a + 1 < argc; ++a)
    if (!strcmp(argv[a], "--cache")) cache_f = atof(argv[a + 1]);
    else if (!strcmp(argv[a], "--repeat")) repeat = std::max(1, atoi(argv[a + 1]));
    else if (!strcmp(argv[a], "--tier")) {
      std::string s = argv[a + 1];
      for (size_t p = 0; p <= s.size();) {
        const size_t q = s.find(',', p);
        tiers.push_back(atof(s.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    }
  Hdr h;
  std::vector<Call> calls;
  try {
    if (!read_trace(path, h, calls)) { fprintf(stderr, "xtrace_sim: cannot read %s (or no header)\n", path); return 1; }
  } catch (const std::exception& e) {
    fprintf(stderr, "xtrace_sim: %s: %s\n", path, e.what());
    return 1;
  }
  // (--repeat N: the trace's requests N times in one process, as a server meets them; --relabel: each repeat after the
  //  first with every layer's experts permuted (fixed seed), a different prompt with the same statistics. The tier
  //  rules on repeated or changing prompts, 2026-12-09)
  if (repeat > 1) {
    std::vector<Call> one;
    for (auto& c : calls)
      if (!c.run_start) one.push_back(c);
    std::mt19937 rng(12345);
    for (int r = 1; r < repeat; ++r) {
      std::vector<std::vector<int>> perm(h.NL, std::vector<int>(h.NE));
      for (auto& p : perm) {
        for (int e = 0; e < h.NE; ++e) p[e] = e;
        if (relabel) std::shuffle(p.begin(), p.end(), rng);
      }
      for (Call c : one) {
        for (int& e : c.ids) e = perm[c.l][e];
        calls.push_back(std::move(c));
      }
    }
  }
  if (cache_f > 0) {
    std::vector<int> nl(h.pools.size(), 0);
    for (int l = 0; l < h.NL; ++l) ++nl[pool_index(h, l)];
    for (size_t g = 0; g < h.pools.size(); ++g) h.pools[g].n = std::max(h.NE, (int)(cache_f * nl[g] * h.NE));
  }
  int64_t ng = 0, gen_routes = 0, runs = 0;
  for (auto& c : calls) {
    if (c.run_start) { ++runs; continue; }
    if (!c.prompt) { ++ng; gen_routes += (int64_t)c.ids.size(); }
  }
  int64_t used = 0;
  for (int x : h.pool_of) used += x >= 0;
  std::string slots;
  for (size_t g = 0; g < h.pools.size(); ++g) slots += (g ? "/" : "") + std::to_string(h.pools[g].n);
  printf("%s: %d layers x %d experts, %zu pools (%s slots), %lld runs, %lld generation calls (%lld tokens), %lld routes\n",
         path, h.NL, h.NE, h.pools.size(), slots.c_str(), (long long)runs, (long long)ng,
         (long long)(ng / std::max<int64_t>(1, used)), (long long)gen_routes);
  struct Row { std::string name; Make make; std::shared_ptr<Cnt> cnt; };
  std::vector<Row> rows;
  rows.push_back({"lru (engine)", [](int n, const std::vector<int>& k) -> Policy* { return new Lru(n, k); }, nullptr});
  char nm[32];
  for (double p : {0.3, 0.5, 0.7, 0.8}) {
    snprintf(nm, sizeof nm, "slru:%.1f", p);
    rows.push_back({nm, [p](int n, const std::vector<int>& k) -> Policy* { return new Slru(n, k, p); }, nullptr});
  }
  for (double w : {0.05, 0.25, 0.5, 1.0}) {
    auto cnt = std::make_shared<Cnt>();
    snprintf(nm, sizeof nm, "lfu:%.2f", w);
    Cnt* cp = cnt.get();
    rows.push_back({nm, [w, cp](int n, const std::vector<int>& k) -> Policy* { return new Lfu(n, k, w, cp); }, cnt});
  }
  int64_t base = -1;
  auto line = [&](const std::string& name, int64_t gm, int64_t pr) {
    printf("  %-14s generation misses %7lld (%5.1f %% of routes, %+6.1f %% vs lru) | prompt reads %7lld\n", name.c_str(),
           (long long)gm, 100.0 * gm / std::max<int64_t>(1, gen_routes),
           100.0 * (gm - base) / std::max<int64_t>(1, base), (long long)pr);
  };
  if (!tiers.empty()) {
    int64_t cached = 0;
    for (auto& p : h.pools) cached += p.n;
    printf("  RAM tier beside the cache (%lld slots of %lld experts), records read from the SSD:\n", (long long)cached,
           (long long)h.NL * h.NE);
    printf("  SSD reads in all / in the second half of the generation (after warm-up) / of experts read or cached before "
           "(re-reads); tier: records served from it\n");
    for (double f : tiers) {
      printf("  tier %.2f (%lld records), cache + tier %.0f %% of the experts:\n", f, (long long)(f * h.NL * h.NE),
             100.0 * (cached + f * h.NL * h.NE) / ((double)h.NL * h.NE));
      const char* names[6] = {"old", "complement", "complement+evict", "+evict, scan", "+evict, mru", "+evict, epoch"};
      for (int m = 0; m < 6; ++m) {
        Tier t;
        t.comp = m >= 1, t.evict = m >= 2, t.scan = m == 3, t.mru = m == 4, t.epoch = m == 5;
        g_tier = &t;
        t.cap = (size_t)(f * h.NL * h.NE);
        t.late = &g_late;
        int64_t gm, pr;
        run(h, calls, [&t](int n, const std::vector<int>& k) -> Policy* { return new LruT(n, k, &t); }, nullptr, gm, pr);
        printf("    %-17s SSD %8lld (prompt %8lld), second half %7lld, re-reads %7lld | tier %8lld | %s %lld\n",
               names[m], (long long)t.ssd, (long long)t.ssd_prompt, (long long)t.ssd_late, (long long)t.reread,
               (long long)t.hits, m >= 2 ? "evicted / dropped" : "dropped (full)", (long long)t.lost);
      }
    }
    return 0;
  }
  try {
    for (auto& r : rows) {
      int64_t gm, pr;
      run(h, calls, r.make, r.cnt.get(), gm, pr);
      if (base < 0) base = gm;
      line(r.name, gm, pr);
    }
    int64_t gm, pr;
    opt(h, calls, gm, pr);
    line("opt (bound)", gm, pr);
  } catch (const std::exception& e) {
    fprintf(stderr, "xtrace_sim: %s\n", e.what());
    return 1;
  }
  return 0;
}
