// In which form the HC mixers' rows (Flash Next, Qwen4) are stored on the GPU, and the forms the CPU makes. The values
// decide it, so a load on paper (--ctx auto, the model list) has to know it too, for its bytes. Every form but Q8S is
// settled by the first rows that differ, so no matrix is converted only to choose (issue #217: a Qwen4 file's mixers
// hold 355 million values, converted up to three times at each load on paper). No GPU here: tests/test_hc_rows.cpp.
#pragma once
#include "../src/gguf.h"
#include "../src/quants.h"
#include <atomic>
#include <cstring>
#include <vector>

namespace hcrows {
// Q8: Q8_0 rows that hold the values exactly. Q8S: Q6_K's own steps with its scales as f32 (320 bytes a superblock),
// exact too. (The numbers index Engine::hc_rows_n_)
enum class Form { Q8 = 0, Q8S = 1, BF16 = 2, F32 = 3 };
constexpr int kQ8sBytes = 320;
using Src = std::vector<const GgufTensor*>;  // (the tensors whose rows stand one below the other; null: none)

inline bool bf16_exact(const float* v, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t bits;
    memcpy(&bits, &v[i], sizeof bits);
    if (bits & 0xffffu) return false;
  }
  return true;
}
// f(rows, their row length, how many) over the tensor's values, 8 rows at a time, until it says no: whether none did
// (8 rows of whole 32-value blocks are whole superblocks, which dequant_row reads)
template <class F> bool every_rows(const GgufTensor& t, F f) {
  const int64_t K = (int64_t)t.dims[0], N = t.dims.size() > 1 ? (int64_t)t.dims[1] : 1;
  const size_t rb = N ? (size_t)(t.nbytes / (uint64_t)N) : 0;
  std::vector<float> v;
  for (int64_t n0 = 0; n0 < N; n0 += 8) {
    const int n = (int)std::min<int64_t>(8, N - n0);
    v.assign((size_t)n * K, 0.0f);
    dequant_row(t.type, t.data + (size_t)n0 * rb, (int)(n * K), v.data());
    if (!f(v, (int)K, n)) return false;
  }
  return true;
}
inline bool bf16_exact(const GgufTensor& t) {
  if (t.type == GGML_BF16) return true;
  return every_rows(t, [](const std::vector<float>& v, int, int) { return bf16_exact(v.data(), v.size()); });
}
// one Q6_K superblock as Q8S: 16 scales d x sc (f32), then the 256 values q - 32. False if a product is not the value
// dequant_row gives
inline bool q8s_sb(const uint8_t* sb, uint8_t* d) {
  DecodedSB o;
  decode_sb(GGML_Q6_K, sb, o);
  for (int g = 0; g < 16; ++g) {
    const float sc = o.d * o.sc6[g];
    memcpy(d + 4 * g, &sc, 4);
    for (int i = 0; i < 16; ++i) {
      const int e = 16 * g + i, q = o.q[e] - 32;
      const float back = sc * (float)q;
      const float ref = dequant_value(GGML_Q6_K, o, e);  // (the value dequant_row gives)
      if (memcmp(&back, &ref, 4) != 0) return false;
      d[64 + e] = (uint8_t)(int8_t)q;
    }
  }
  return true;
}
// a whole Q6_K matrix as Q8S (out null: only whether every value comes back)
inline bool q8s_rows(const GgufTensor& t, std::vector<uint8_t>* out) {
  const int sbb = gguf_sb_bytes(GGML_Q6_K);
  const int64_t nsb = (int64_t)(t.nelements() / 256);
  if (out) out->assign((size_t)nsb * kQ8sBytes, 0);
  std::atomic<bool> ok{true};
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t s = 0; s < nsb; ++s) {
    uint8_t tmp[kQ8sBytes];
    if (!ok.load(std::memory_order_relaxed)) continue;
    if (!q8s_sb(t.data + (size_t)s * sbb, out ? out->data() + (size_t)s * kQ8sBytes : tmp)) ok = false;
  }
  return ok;
}
// whether the file's own Q8_0 blocks can be taken as they are: every tensor Q8_0, its rows inside the [N][K] matrix
inline bool own_q8_blocks(const Src& src, int N, int K) {
  int64_t n = 0;
  for (const GgufTensor* t : src) {
    if (!t) continue;
    if (t->type != GGML_Q8_0 || t->dims[0] > (uint64_t)K) return false;
    n += (int64_t)t->dims[1];
  }
  return n <= N;
}
// the form of the matrix [N][K] made of src's rows, each padded with zeros to K, zero rows below them. q8: the exact
// Q8 forms are allowed (ARC_HC_Q8EXACT)
inline Form form(const Src& src, int N, int K, bool q8) {
  bool exact = true;
  for (const GgufTensor* t : src) exact = exact && (!t || bf16_exact(*t));
  if (exact) return Form::BF16;
  if (!q8) return Form::F32;
  if (own_q8_blocks(src, N, K)) return Form::Q8;
  bool back = true;  // (requantized to Q8_0, does every value come back?)
  for (const GgufTensor* t : src)
    back = back && (!t || every_rows(*t, [&](const std::vector<float>& v, int kt, int n) {
             std::vector<float> p((size_t)n * K, 0.0f), r(p.size());
             for (int i = 0; i < n; ++i) memcpy(&p[(size_t)i * K], &v[(size_t)i * kt], (size_t)kt * 4);
             const std::vector<uint8_t> q = quantize_rows_q8_0(p.data(), n, K);
             dequant_row(GGML_Q8_0, q.data(), n * K, r.data());
             return memcmp(p.data(), r.data(), p.size() * sizeof(float)) == 0;
           }));
  if (back) return Form::Q8;
  if (src.size() == 1 && src[0]->type == GGML_Q6_K && src[0]->dims[0] == (uint64_t)K && K % 256 == 0 &&
      src[0]->dims[1] == (uint64_t)N && q8s_rows(*src[0], nullptr))
    return Form::Q8S;
  return Form::F32;
}
}  // namespace hcrows
