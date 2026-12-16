// How many steps of a token have to run one after another (QUEUE G1): the longest chain of launches in which each one
// reads or writes a buffer that an earlier one wrote, or writes one that an earlier one read. Launches that are not in
// such a chain could run side by side. ARC_LAUNCH_STATS=2 prints it beside the launch count (runz); nothing else
// changes.
// - Which arguments a kernel writes comes from its compiled binary (.ze_info's access_type), so a build's own
//   arguments and their numbers are right whatever its options. An argument without that note counts as written, and a
//   kernel without any as a step of its own.
// - One thread's launches, so one GPU's: runz prints nothing for a split model.
// - By whole buffers: two launches that touch different parts of one count as dependent, so the figure is the steps
//   needed at that grain, never fewer than a finer look would find. Addresses a kernel takes from a table (the cached
//   experts' weights, only read) are not seen.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace dep {
struct Args { uint64_t global = 0, written = 0; };  // (bit i: argument i is a global buffer; the kernel may write it)

// every kernel's arguments, from a program's native binary
inline std::map<std::string, Args> read_args(std::string_view bin) {
  std::map<std::string, Args> out;
  const size_t at = bin.find("kernels:");
  if (at == std::string_view::npos) return out;
  std::string_view s = bin.substr(at);
  s = s.substr(0, s.find('\0'));
  const auto value = [](std::string_view line, std::string_view key) -> std::string_view {
    const size_t p = line.find(key);
    if (p == std::string_view::npos) return {};
    line.remove_prefix(p + key.size());
    const size_t a = line.find_first_not_of(" '\"");
    if (a == std::string_view::npos) return {};
    line.remove_prefix(a);
    return line.substr(0, line.find_first_of(" '\"\r"));
  };
  Args* k = nullptr;
  bool payload = false, pointer = false, global = false, reads = false;
  int index = -1;
  const auto end_arg = [&] {
    if (k && pointer && global && index >= 0 && index < 64) {
      k->global |= 1ull << index;
      if (!reads) k->written |= 1ull << index;
    }
    pointer = global = reads = false, index = -1;
  };
  while (!s.empty()) {
    const size_t e = s.find('\n');
    const std::string_view line = s.substr(0, e);
    s = e == std::string_view::npos ? std::string_view() : s.substr(e + 1);
    if (const size_t ind = line.find_first_not_of(' '); ind == std::string_view::npos) continue;
    else if (ind <= 4 && line.substr(ind).starts_with("- name:")) {
      if (ind != 2) continue;
      end_arg();
      k = &out[std::string(value(line, "name:"))];
      payload = false;
      continue;
    } else if (ind <= 4) {  // (a kernel's next section)
      end_arg();
      payload = line.substr(ind).starts_with("payload_arguments:");
      continue;
    }
    if (!payload) continue;
    if (line.find("- arg_type:") != std::string_view::npos) {
      end_arg();
      pointer = value(line, "arg_type:") == "arg_bypointer";
    } else if (const auto v = value(line, "arg_index:"); !v.empty()) {
      index = 0;
      for (char c : v) index = c >= '0' && c <= '9' && index < 1000 ? index * 10 + (c - '0') : 1000;
    } else if (const auto a = value(line, "addrspace:"); !a.empty()) {
      global = a == "global" || a == "constant";
    } else if (const auto t = value(line, "access_type:"); !t.empty()) {
      reads = t == "readonly";
    }
  }
  end_arg();
  return out;
}

struct Use { uint64_t at = 0, size = 0; bool written = false; };  // (a launch's buffer: its address and bytes)

// the chain as the launches come. wait(): the host waited for everything; command(): one that is not a kernel (a
// copy, a fill, a barrier), taken as a step of its own after all before it
class Steps {
 public:
  void launch(const std::vector<Use>& uses) {
    uint64_t level = base_;
    for (const Use& u : uses)
      for (const Seen& b : seen_)
        if (u.at < b.at + b.size && b.at < u.at + u.size)
          level = std::max(level, u.written ? std::max(b.read, b.wrote) : b.wrote);
    ++level;
    for (const Use& u : uses) {
      auto it = std::find_if(seen_.begin(), seen_.end(), [&](const Seen& b) {
        return b.at == u.at && b.size == u.size;
      });
      if (it == seen_.end()) it = seen_.insert(seen_.end(), Seen{u.at, u.size, 0, 0});
      uint64_t& l = u.written ? it->wrote : it->read;
      l = std::max(l, level);
    }
    top_ = std::max(top_, level);
  }
  void wait() { base_ = top_, seen_.clear(); }
  void command() { base_ = ++top_, seen_.clear(); }
  uint64_t count() const { return top_; }

 private:
  struct Seen { uint64_t at, size, read, wrote; };
  std::vector<Seen> seen_;
  uint64_t base_ = 0, top_ = 0;
};
}  // namespace dep
