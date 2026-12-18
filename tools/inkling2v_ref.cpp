// f32 CPU reference of Inkling 2's image encoder (mmproj inkling2v), written from the mmproj and what llama.cpp's
// tools/mtmd does with it (models/inkling2v.cpp):
//   - the picture is not stretched: padded to the right and at the bottom to a multiple of 40 pixels, with the pixel
//     value -1 (of 0..255) as the model's own code does, then (p - 127.5) / 127.5; patches of 20 x 20;
//   - x = patches . W + the 32 x 32 position table resized bilinearly (half-pixel centres); a class token in front
//     (its embedding plus its own position); LayerNorm;
//   - per layer: x += ls1 * attention(ln1(x)), x += ls2 * (gelu_erf(ln2(x) . up + b) . down + b). The heads of 64 dims
//     turn by 2-D rotary positions, theta 10,000: the first 32 dims by the column, the rest by the row, neighbouring
//     dims a pair; patches count from 1, the class token is at 0;
//   - the class token dropped, 2 x 2 patches side by side (4,096 values), then gelu_erf(x . mm1) . mm2.
// Compares with what bin/vision_testz.exe writes (<image>.g4v.bin, and the picture before its padding <image>.g4v.rgb).
// REF_VOUT=file writes the embeddings as vision_testz does, for its ARC_VIS_EMB (the model's KL on them).
// usage: inkling2v_ref mmproj.gguf image.png   (after: vision_testz model.gguf mmproj.gguf image.png)
#include "ref_vit.h"

namespace {

float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678f)); }

void layer_norm(const Vec& x, int E, const std::string& name, float eps, Vec& y) {
  const Vec w = tensor(name + ".weight"), b = tensor(name + ".bias");
  y.resize(x.size());
#pragma omp parallel for schedule(static)
  for (long long r = 0; r < (long long)(x.size() / E); ++r) {
    const float* a = &x[r * E];
    double m = 0, v = 0;
    for (int i = 0; i < E; ++i) m += a[i];
    m /= E;
    for (int i = 0; i < E; ++i) v += (a[i] - m) * (a[i] - m);
    const double s = 1.0 / std::sqrt(v / E + eps);
    for (int i = 0; i < E; ++i) y[r * E + i] = (float)((a[i] - m) * s) * w[i] + b[i];
  }
}

// a [M][K] . W^T, plus the bias where the file has one
Vec linear(const std::string& name, const Vec& a, int M, int& N) {
  const Lin l = load_lin(name);
  N = l.out;
  Vec y = apply(l, a, M);
  if (has(name + ".bias")) {
    const Vec b = tensor(name + ".bias");
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)y.size(); ++i) y[i] += b[i % N];
  }
  return y;
}

void add_scaled(Vec& x, const Vec& y, const std::string& scale, int E) {
  const Vec s = tensor(scale);
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)x.size(); ++i) x[i] += s[i % E] * y[i];
}

int run(const char* mmproj, const std::string& img) {
  const auto t0 = Clk::now();
  GgufFile f(mmproj);
  G = &f;
  if (f.get_str("clip.vision.projector_type") != "inkling2v") throw std::runtime_error("not an inkling2v mmproj");
  int w, h;
  const std::vector<uint8_t> px = read_rgb(img, w, h);
  const int E = (int)f.get_int("clip.vision.embedding_length", 0);
  const int nh = (int)f.get_int("clip.vision.attention.head_count", 0);
  const int P = (int)f.get_int("clip.vision.patch_size", 0), L = (int)f.get_int("clip.vision.block_count", 0);
  const int F = (int)f.get_int("clip.vision.spatial_merge_size", 2), hd = E / nh, K0 = 3 * P * P;
  const float eps = (float)f.get_float("clip.vision.attention.layer_norm_epsilon", 1e-5);
  const int unit = P * F, nx = (w + unit - 1) / unit * F, ny = (h + unit - 1) / unit * F, N = nx * ny + 1;
  // patches, each (channel, row, column)
  Vec pt((size_t)nx * ny * K0);
  for (int n = 0; n < nx * ny; ++n)
    for (int c = 0; c < 3; ++c)
      for (int r = 0; r < P; ++r)
        for (int q = 0; q < P; ++q) {
          const int y = n / nx * P + r, x = n % nx * P + q;
          const float v = y < h && x < w ? (float)px[((size_t)y * w + x) * 3 + c] : -1.0f;
          pt[(size_t)n * K0 + (c * P + r) * P + q] = (v - 127.5f) / 127.5f;
        }
  // the rows: the class token, then the patches with their resized positions
  Vec x((size_t)N * E);
  {
    const Vec cls = tensor("v.class_embd"), cp = tensor("v.class_position_embd.weight");
    for (int e = 0; e < E; ++e) x[e] = cls[e] + cp[e];
    gemm(pt.data(), N - 1, K0, tensor("v.patch_embd.weight").data(), E, &x[E]);
    const Vec tab = tensor("v.position_embd.weight");
    const int side = (int)std::lround(std::sqrt((double)(tab.size() / E)));
    auto axis = [side](int i, int n, int& a, int& b) {  // (the two table rows around position i of n, and b's share)
      const double p = (i + 0.5) * side / n - 0.5, fl = std::floor(p);
      a = std::clamp((int)fl, 0, side - 1);
      b = std::clamp((int)fl + 1, 0, side - 1);
      return (float)(p - fl);
    };
#pragma omp parallel for schedule(static)
    for (int n = 0; n < nx * ny; ++n) {
      int x0, x1, y0, y1;
      const float fx = axis(n % nx, nx, x0, x1), fy = axis(n / nx, ny, y0, y1);
      const float *a = &tab[((size_t)y0 * side + x0) * E], *b = &tab[((size_t)y0 * side + x1) * E];
      const float *c = &tab[((size_t)y1 * side + x0) * E], *d = &tab[((size_t)y1 * side + x1) * E];
      for (int e = 0; e < E; ++e)
        x[(size_t)(n + 1) * E + e] += (a[e] * (1 - fx) + b[e] * fx) * (1 - fy) + (c[e] * (1 - fx) + d[e] * fx) * fy;
    }
  }
  Vec t;
  layer_norm(x, E, "v.pre_ln", eps, t);
  x = t;
  auto rope = [&](float* r, int col, int row) {
    for (int i = 0; i < hd / 2; ++i) {  // (pair i: dims 2 i, 2 i + 1)
      const int q = hd / 4;
      const double a = (i < q ? col : row) * std::pow(10000.0, -(double)(i % q) / q);
      const float c = (float)std::cos(a), s = (float)std::sin(a), u = r[2 * i], v = r[2 * i + 1];
      r[2 * i] = u * c - v * s;
      r[2 * i + 1] = u * s + v * c;
    }
  };
  int no = 0;
  for (int il = 0; il < L; ++il) {
    const std::string b = "v.blk." + std::to_string(il) + ".";
    layer_norm(x, E, b + "ln1", eps, t);
    const Vec q = linear(b + "attn_q", t, N, no), k = linear(b + "attn_k", t, N, no);
    const Vec v = linear(b + "attn_v", t, N, no);
    Vec o((size_t)N * E);
    for (int hh = 0; hh < nh; ++hh) {
      Vec qh((size_t)N * hd), kh(qh.size()), vh(qh.size()), oh(qh.size());
#pragma omp parallel for schedule(static)
      for (int n = 0; n < N; ++n) {
        const size_t src = (size_t)n * E + hh * hd, dst = (size_t)n * hd;
        const int col = n ? (n - 1) % nx + 1 : 0, row = n ? (n - 1) / nx + 1 : 0;
        memcpy(&qh[dst], &q[src], hd * 4), memcpy(&kh[dst], &k[src], hd * 4), memcpy(&vh[dst], &v[src], hd * 4);
        rope(&qh[dst], col, row), rope(&kh[dst], col, row);
        for (int d = 0; d < hd; ++d) qh[dst + d] /= std::sqrt((float)hd);  // (attention() does not scale)
      }
      attention(qh.data(), kh.data(), vh.data(), N, hd, oh.data(), false);
      for (int n = 0; n < N; ++n) memcpy(&o[(size_t)n * E + hh * hd], &oh[(size_t)n * hd], hd * 4);
    }
    add_scaled(x, linear(b + "attn_out", o, N, no), b + "ls1.weight", E);
    layer_norm(x, E, b + "ln2", eps, t);
    Vec u = linear(b + "ffn_up", t, N, no);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)u.size(); ++i) u[i] = gelu_erf(u[i]);
    add_scaled(x, linear(b + "ffn_down", u, N, no), b + "ls2.weight", E);
    zlog::eprintf("\rlayer %d / %d", il + 1, L);
  }
  const int mx = nx / F, M = mx * (ny / F);
  Vec g((size_t)M * F * F * E);
  for (int m = 0; m < M; ++m)
    for (int j = 0; j < F * F; ++j) {
      const size_t n = (size_t)(m / mx * F + j / F) * nx + m % mx * F + j % F + 1;
      memcpy(&g[((size_t)m * F * F + j) * E], &x[n * E], E * 4);
    }
  Vec y = linear("mm.1", g, M, no);
  for (float& v : y) v = gelu_erf(v);
  const Vec ref = linear("mm.2", y, M, no);
  zlog::eprintf("\rf32 reference in %.1f s (%d x %d patches; matrix products %.1f s, attention %.1f s)\n",
                std::chrono::duration<double>(Clk::now() - t0).count(), nx, ny, t_gemm, t_att);
  compare(img, ref, M, no);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    zlog::eprintf("usage: inkling2v_ref mmproj.gguf image.png\n");
    return 1;
  }
  try {
    return run(argv[1], argv[2]);
  } catch (const std::exception& e) {
    zlog::eprintf("inkling2v_ref: %s\n", e.what());
    return 1;
  }
}
