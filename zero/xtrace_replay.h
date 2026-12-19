// The expert cache's replay of a route trace (ARC_XTRACE=file, xcache.h): the trace's reader, the engine's LRU and the
// RAM tier beside it, per pool. bench/xtrace_sim.cpp replays a trace through these and its own study policies; the
// plan calculator replays one through each memory size's pools. (Moved from bench/xtrace_sim.cpp as it was, 2026-12-19:
// its functions inline, the names in namespace xtrace.)
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xtrace {

static const int32_t kMagic = 0x58545231;

struct Pool { int n; std::vector<int> keys; };
struct Hdr { int NL = 0, NE = 0; std::vector<Pool> pools; std::vector<int> pool_of; };
struct Call { bool run_start; int l; bool prompt; std::vector<int> ids; };

inline bool read_trace(const char* path, Hdr& hdr, std::vector<Call>& calls) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  std::vector<int32_t> v;
  int32_t buf[1 << 14];
  size_t n;
  while ((n = fread(buf, 4, sizeof buf / 4, f)) > 0) v.insert(v.end(), buf, buf + n);
  fclose(f);
  bool have = false;
  size_t i = 0;
  auto at = [&](size_t j) { if (j >= v.size()) throw std::runtime_error("trace cut short"); return v[j]; };
  while (i < v.size()) {
    if (v[i] == kMagic) {
      const int NL = at(i + 1), NE = at(i + 2), G = at(i + 3);
      i += 4;
      std::vector<Pool> pools;
      for (int g = 0; g < G; ++g) {
        Pool p;
        p.n = at(i);
        const int k = at(i + 1);
        for (int j = 0; j < k; ++j) p.keys.push_back(at(i + 2 + j));
        i += 2 + k;
        pools.push_back(p);
      }
      std::vector<int> po;
      for (int j = 0; j < NL; ++j) po.push_back(at(i + j));
      i += NL;
      if (!have) { hdr.NL = NL; hdr.NE = NE; hdr.pools = pools; hdr.pool_of = po; have = true; }
      calls.push_back({true, 0, false, {}});  // (a new process: the run boundary)
      continue;
    }
    if (!have) throw std::runtime_error("no header before the first record");
    const int l = at(i), prompt = at(i + 1), cnt = at(i + 2);
    Call c{false, l, prompt != 0, {}};
    std::unordered_set<int> seen;
    for (int j = 0; j < cnt; ++j) {
      const int e = at(i + 3 + j);
      if (0 <= e && e < hdr.NE && seen.insert(e).second) c.ids.push_back(e);
    }
    i += 3 + cnt;
    calls.push_back(std::move(c));
  }
  return have;
}

typedef std::unordered_set<int> KeySet;

// an ordered set: front the least recent
struct Od {
  std::list<int> order;
  std::unordered_map<int, std::list<int>::iterator> at;
  bool has(int k) const { return at.count(k) != 0; }
  size_t size() const { return order.size(); }
  void to_end(int k) { order.splice(order.end(), order, at[k]); }
  void to_front(int k) { order.splice(order.begin(), order, at[k]); }
  void add(int k) { order.push_back(k); at[k] = std::prev(order.end()); }
  void del(int k) { auto it = at.find(k); order.erase(it->second); at.erase(it); }
  int pop_front() { const int k = order.front(); del(k); return k; }
};

struct Policy {
  virtual ~Policy() {}
  virtual int access(const std::vector<int>& keys, bool prompt, const KeySet& cur) = 0;
};

struct Lru : Policy {
  int n;
  Od od;
  Lru(int n_, const std::vector<int>& keys) : n(n_) {
    // (keys: most recent first)
    const int m = std::min<int>(n, (int)keys.size());
    for (int j = m - 1; j >= 0; --j)
      if (keys[j] >= 0 && !od.has(keys[j])) od.add(keys[j]);  // (a key twice keeps its first place, as before)
  }
  virtual int victim(const KeySet& cur) {
    for (int k : od.order)
      if (!cur.count(k)) return k;
    throw std::runtime_error("no victim");
  }
  int access(const std::vector<int>& keys, bool prompt, const KeySet& cur) override {
    int miss = 0;
    for (int k : keys)
      if (od.has(k)) od.to_end(k);
    for (int k : keys) {
      if (od.has(k)) continue;
      ++miss;
      if ((int)od.size() >= n) od.del(victim(cur));
      od.add(k);
      if (prompt) od.to_front(k);
    }
    return miss;
  }
};

// The RAM tier beside the engine's LRU (--tier, issue #133), one tier of `cap` records for every pool. A miss the
// tier holds is no SSD read. old: what the SSD reads goes into the tier while it has room, and stays (the engine before
// ARC_XTIER_COMP). comp: ARC_XTIER_COMP's complement: the SSD's reads stay out; an expert the cache drops goes in if it
// is not there and there is room; one the cache takes from the tier leaves it. evict: the complement whose full tier
// drops its least recently demoted expert for the new one (an exclusive two-level LRU). Prompt chunks (#123, 2026-12-09:
// a chunk sweeps the layers in order and touches nearly every expert, so oldest-first evicts exactly what the next
// chunk needs): scan keeps a full tier as it is (the demotion dropped), mru evicts the newest record instead
// epoch (2026-12-09): scan's rule per prompt pass. Each record carries the pass that demoted it; a full tier on a
// prompt chunk evicts its oldest record of an earlier pass, and drops the demotion only when every record is of this
// pass (a repeated or new prompt refreshes the tier; a pass does not evict what it demoted itself)
struct Tier {
  bool comp = false, evict = false, scan = false, mru = false, epoch = false;
  int ep = 0;                              // (the pass: +1 at each prompt call after a generation call or a run start)
  std::unordered_map<int, int> ep_of;      // (the pass that demoted each record)
  size_t cap = 0;
  Od in;  // (front: the least recently demoted)
  int64_t ssd = 0, hits = 0, lost = 0, ssd_late = 0, reread = 0, ssd_prompt = 0;
  KeySet seen;  // (experts read or held before: an SSD read of one is a re-read, not a first touch)
  const bool* late = nullptr;  // (the second half of the trace's generation calls)
};
struct LruT : Lru {
  Tier* t;
  LruT(int n_, const std::vector<int>& keys, Tier* t_) : Lru(n_, keys), t(t_) {
    for (int k : od.order) t->seen.insert(k);  // (the cache's experts at the trace's start were read at load)
  }
  int access(const std::vector<int>& keys, bool prompt, const KeySet& cur) override {
    int miss = 0;
    for (int k : keys)
      if (od.has(k)) od.to_end(k);
    for (int k : keys) {
      if (od.has(k)) continue;
      ++miss;
      if (t->in.has(k)) {
        ++t->hits;
        if (t->comp) t->in.del(k);
      } else {
        ++t->ssd;
        if (prompt) ++t->ssd_prompt;
        if (t->late && *t->late) ++t->ssd_late;
        if (!t->seen.insert(k).second) ++t->reread;
        if (!t->comp && t->in.size() < t->cap) t->in.add(k);
      }
      if ((int)od.size() >= n) {
        const int v = victim(cur);
        od.del(v);
        if (t->comp && !t->in.has(v)) {
          const bool older = t->epoch && t->in.size() > 0 && t->ep_of[t->in.order.front()] < t->ep;
          if (t->in.size() >= t->cap && t->evict && t->cap > 0 && !(prompt && (t->scan || (t->epoch && !older)))) {
            if (prompt && t->mru) t->in.del(t->in.order.back());
            else t->in.pop_front();
            ++t->lost;
          }
          if (t->in.size() < t->cap) t->in.add(v), t->ep_of[v] = t->ep; else ++t->lost;
        }
      }
      od.add(k);
      if (prompt) od.to_front(k);
    }
    return miss;
  }
};

typedef std::unordered_map<int, int64_t> Cnt;

typedef std::function<Policy*(int, const std::vector<int>&)> Make;

// a layer's pool (-1, a layer without one, counted in the last pool as the .py's list index did)
inline size_t pool_index(const Hdr& h, int l) {
  const int g = h.pool_of[l];
  return g >= 0 ? (size_t)g : h.pools.size() - (size_t)(-g);
}

// (set by run(): in the second half of the generation calls; --tier counts SSD reads there)
inline bool g_late = false;
inline Tier* g_tier = nullptr;  // (the tier run() advances the pass of, --tier)
inline void run(const Hdr& h, const std::vector<Call>& calls, const Make& make, Cnt* counts, int64_t& gen_miss,
                int64_t& prompt_read) {
  std::vector<std::unique_ptr<Policy>> P;
  for (auto& p : h.pools) P.emplace_back(make(p.n, p.keys));
  gen_miss = prompt_read = 0;
  int64_t gen_calls = 0, gen_all = 0, gen_seen = 0;
  for (auto& c : calls) gen_all += !c.run_start && !c.prompt;
  g_late = false;
  bool was_prompt = false;
  for (auto& c : calls) {
    if (c.run_start) { was_prompt = false; continue; }
    if (c.prompt && !was_prompt && g_tier) ++g_tier->ep;  // (a new prompt pass: epoch's rule)
    was_prompt = c.prompt;
    if (!c.prompt) g_late = ++gen_seen > gen_all / 2;
    std::vector<int> keys;
    for (int e : c.ids) keys.push_back(c.l * h.NE + e);
    const KeySet cur(keys.begin(), keys.end());
    if (counts && !c.prompt) {
      ++gen_calls;
      for (int k : keys) ++(*counts)[k];
      if (gen_calls % (64 * (int64_t)h.NL) == 0)
        for (auto& kv : *counts) kv.second >>= 1;
    }
    const int m = P[pool_index(h, c.l)]->access(keys, c.prompt, cur);
    (c.prompt ? prompt_read : gen_miss) += m;
  }
}

}  // namespace xtrace
