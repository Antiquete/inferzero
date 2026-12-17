// The steps of a token that depend on each other (src/dep_steps.h): the chain's rules, and the arguments read from a
// program's binary. No GPU. test_dep_steps DIR also reads every cached kernel binary in DIR and prints what it found.
#include "../src/dep_steps.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>

static int bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) printf("FAIL %s\n", what), ++bad;
}

int main(int argc, char** argv) {
  using dep::Use;
  const Use a{1000, 100}, b{2000, 100}, c{3000, 100}, d{4000, 100};
  const auto w = [](Use u) { return u.written = true, u; };
  {
    dep::Steps s;
    s.launch({a, w(b)});
    s.launch({a, w(c)});
    check(s.count() == 1, "two readers of one input run side by side");
    s.launch({b, c, w(d)});
    check(s.count() == 2, "a reader of both comes after them");
    s.launch({w(a)});
    check(s.count() == 2, "writing what only the first step read: after that step");
    s.launch({w(d)});
    check(s.count() == 3, "writing what the second step wrote");
  }
  {
    dep::Steps s;
    s.launch({w(b)});
    s.launch({Use{2050, 10}, w(c)});
    check(s.count() == 2, "a part of a written buffer");
    s.launch({Use{2100, 10}, w(d)});
    check(s.count() == 2, "the buffer right behind it");
    s.wait();
    s.launch({b, w(a)});
    check(s.count() == 3, "after a host wait everything starts again behind it");
    s.command();
    s.launch({Use{9000, 8}});
    check(s.count() == 5, "a copy is a step of its own");
  }
  const std::string info = std::string("\x7f" "ELF\0..", 7) +
      "version: '1.50'\nkernels:\n  - name: one\n    execution_env:\n      grf_count: 128\n"
      "    payload_arguments:\n"
      "      - arg_type: global_id_offset\n        offset: 0\n      - arg_type: arg_bypointer\n        arg_index: 0\n"
      "        addrspace: global\n        access_type: readonly\n      - arg_type: arg_byvalue\n"
      "        arg_index: 1\n"
      "      - arg_type: arg_bypointer\n"
      "        arg_index: 2\n        addrspace: global\n        access_type: readwrite\n"
      "      - arg_type: arg_bypointer\n"
      "        arg_index: 3\n        addrspace: local\n        access_type: readwrite\n"
      "    binding_table_indices:\n      - bti_value: 0\n"
      "        arg_index: 0\n  - name: 'two'\n    payload_arguments:\n"
      "      - arg_type: arg_bypointer\n        arg_index: 12\n        addrspace: global\n" + std::string(1, '\0') +
      "kernels:\n  - name: not_this\n";
  const auto m = dep::read_args(info);
  check(m.size() == 2 && m.count("one") && m.count("two"), "the kernels of a binary");
  if (m.size() == 2) {
    check(m.at("one").global == 5 && m.at("one").written == 4, "its buffers, and the one it writes");
    check(m.at("two").global == 1 << 12 && m.at("two").written == 1 << 12, "a buffer without a note counts as written");
  }
  check(dep::read_args("nothing here").empty(), "a binary without the notes");
  if (argc > 1) {
    size_t files = 0, kernels = 0, buffers = 0, written = 0, none = 0;
    for (const auto& f : std::filesystem::directory_iterator(argv[1])) {
      std::ifstream in(f.path(), std::ios::binary);
      const std::string s{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
      ++files;
      const auto r = dep::read_args(s);
      none += r.empty();
      for (const auto& [n, x] : r) {
        ++kernels;
        for (int i = 0; i < 64; ++i) buffers += x.global >> i & 1, written += x.written >> i & 1;
        if (x.global && !x.written) printf("writes nothing: %s (%s)\n",
                                             n.c_str(), f.path().filename().string().c_str());
      }
    }
    printf("%zu binaries (%zu without notes), %zu kernels, %zu buffers, %zu written\n", files, none, kernels, buffers,
           written);
  }
  printf("test_dep_steps: %s\n", bad ? "FAILED" : "ALL OK");
  return bad != 0;
}
