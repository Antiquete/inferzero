// f32 CPU reference of Muse Glimmer's image encoder (mmproj muse-glimmer-1.5), written from the mmproj and what
// llama.cpp's tools/mtmd does with it (models/muse-glimmer.cpp, mtmd-subcontext.cpp's inputs):
//   - patches of 14 x 14, (p / 255 - 0.5) / 0.5; a picture is the two frames of a still: x = patch . (W0 + W1);
//   - plus the 32 x 32 position table resized bilinearly (half-pixel centres) to npy columns x npx rows (the axes
//     swapped, as llama.cpp's graph does), read in raster order: token t takes the table at (t % npy, t / npy);
//   - LayerNorm (pre_ln); 50 layers: x += attention(ln1(x)) . out + b, x += gelu_erf(ln2(x) . up + b) . down + b;
//     q, k and v with their biases; heads of 96 dims turned by 2-D rotary positions, theta 10,000: the first 48 dims
//     by the column, the rest by the row, neighbouring dims a pair, patches counted from 1. Layers 4, 8, ..., 48 and
//     the last see every patch; the others only the patches of their 32 x 32 window (windows from the top left,
//     the last ones at the right and bottom smaller);
//   - LayerNorm (post_ln); each 2 x 2 group of patches one token, its 6,144 values channel first (value c of patch s
//     at c * 4 + s); then gelu_erf(gelu_erf(x . mm0) . mm1) . mm2, no biases.
// Compares with what bin/vision_testz.exe writes (<image>.g4v.bin, and the resized picture <image>.g4v.rgb).
// REF_VOUT=file writes the embeddings as vision_testz does, for its ARC_VIS_EMB (the model's KL on them).
// What the f16 GPU encoder rounds, one at a time: REF_VW=f16 the matrices' weights, REF_QKV=f16 q / K / V.
// usage: glimmer_vit_ref mmproj.gguf image.png   (after: vision_testz model.gguf mmproj.gguf image.png)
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

int run(const char* mmproj, const std::string& img) {
  const auto t0 = Clk::now();
  GgufFile f(mmproj);
  G = &f;
  const std::string pt = f.get_str("clip.vision.projector_type");
  if (pt != "muse-glimmer-1.5" && pt != "muse-glimmer") throw std::runtime_error("not a muse-glimmer mmproj");
  int w, h;
  const std::vector<uint8_t> px = read_rgb(img, w, h);
  const int E = (int)f.get_int("clip.vision.embedding_length", 0);
  const int nh = (int)f.get_int("clip.vision.attention.head_count", 0);
  const int P = (int)f.get_int("clip.vision.patch_size", 0), L = (int)f.get_int("clip.vision.block_count", 0);
  const int F = (int)f.get_int("clip.vision.spatial_merge_size", 2), hd = E / nh, K0 = 3 * P * P;
  const float eps = (float)f.get_float("clip.vision.attention.layer_norm_epsilon", 1e-5);
  if (w % (P * F) || h % (P * F)) throw std::runtime_error("the picture is not whole 2 x 2 groups of patches");
  const int nx = w / P, ny = h / P, N = nx * ny;
  // patches, each (channel, row, column)
  Vec pp((size_t)N * K0);
  for (int n = 0; n < N; ++n)
    for (int c = 0; c < 3; ++c)
      for (int r = 0; r < P; ++r)
        for (int q = 0; q < P; ++q) {
          const int y = n / nx * P + r, x = n % nx * P + q;
          pp[(size_t)n * K0 + (c * P + r) * P + q] = ((float)px[((size_t)y * w + x) * 3 + c] / 255.0f - 0.5f) / 0.5f;
        }
  // the rows: the patches through both frames' weights, plus the resized position table
  Vec x((size_t)N * E);
  int side = 0;
  {
    Vec pw = tensor("v.patch_embd.weight");
    const Vec pw1 = tensor("v.patch_embd.weight.1");
    for (size_t i = 0; i < pw.size(); ++i) pw[i] = env_s("REF_VW") == "f16" ? f16r(pw[i] + pw1[i]) : pw[i] + pw1[i];
    gemm(pp.data(), N, K0, pw.data(), E, x.data());
    const Vec tab = tensor("v.position_embd.weight");
    side = (int)std::lround(std::sqrt((double)(tab.size() / E)));
    auto axis = [side](int i, int n, int& a, int& b) {  // (the two table rows around position i of n, and b's share)
      const double p = (i + 0.5) * side / n - 0.5, fl = std::floor(p);
      a = std::clamp((int)fl, 0, side - 1);
      b = std::clamp((int)fl + 1, 0, side - 1);
      return (float)(p - fl);
    };
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
      int x0, x1, y0, y1;
      const float fx = axis(n % ny, ny, x0, x1), fy = axis(n / ny, nx, y0, y1);  // (npy columns, npx rows)
      const float *a = &tab[((size_t)y0 * side + x0) * E], *b = &tab[((size_t)y0 * side + x1) * E];
      const float *c = &tab[((size_t)y1 * side + x0) * E], *d = &tab[((size_t)y1 * side + x1) * E];
      for (int e = 0; e < E; ++e)
        x[(size_t)n * E + e] += (a[e] * (1 - fx) + b[e] * fx) * (1 - fy) + (c[e] * (1 - fx) + d[e] * fx) * fy;
    }
  }
  // the windows: side x side patches from the top left, each a list of patches in raster order
  std::vector<std::vector<int>> wins;
  for (int wy = 0; wy < ny; wy += side)
    for (int wx = 0; wx < nx; wx += side) {
      std::vector<int> v;
      for (int y = wy; y < std::min(ny, wy + side); ++y)
        for (int xx = wx; xx < std::min(nx, wx + side); ++xx) v.push_back(y * nx + xx);
      wins.push_back(v);
    }
  std::vector<int> all(N);
  for (int n = 0; n < N; ++n) all[n] = n;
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
  const int sf = 4;
  const bool qkv16 = env_s("REF_QKV") == "f16";
  for (int il = 0; il < L; ++il) {
    const bool global = il == L - 1 || (il + 1) % sf == 0;
    const std::string b = "v.blk." + std::to_string(il) + ".";
    layer_norm(x, E, b + "ln1", eps, t);
    const Vec q = linear(b + "attn_q", t, N, no), k = linear(b + "attn_k", t, N, no);
    const Vec v = linear(b + "attn_v", t, N, no);
    Vec o((size_t)N * E);
    for (const std::vector<int>& s : global ? std::vector<std::vector<int>>{all} : wins) {
      const int n = (int)s.size();
      for (int hh = 0; hh < nh; ++hh) {
        Vec qh((size_t)n * hd), kh(qh.size()), vh(qh.size()), oh(qh.size());
#pragma omp parallel for schedule(static)
        for (int j = 0; j < n; ++j) {
          const int p = s[j];
          const size_t src = (size_t)p * E + hh * hd, dst = (size_t)j * hd;
          memcpy(&qh[dst], &q[src], hd * 4), memcpy(&kh[dst], &k[src], hd * 4), memcpy(&vh[dst], &v[src], hd * 4);
          rope(&qh[dst], p % nx + 1, p / nx + 1), rope(&kh[dst], p % nx + 1, p / nx + 1);
          for (int d = 0; d < hd; ++d) qh[dst + d] /= std::sqrt((float)hd);  // (attention() does not scale)
          if (qkv16)  // (REF_QKV=f16: q / K / V as the GPU keeps them)
            for (int d = 0; d < hd; ++d)
              qh[dst + d] = f16r(qh[dst + d]), kh[dst + d] = f16r(kh[dst + d]), vh[dst + d] = f16r(vh[dst + d]);
        }
        attention(qh.data(), kh.data(), vh.data(), n, hd, oh.data(), false);
        for (int j = 0; j < n; ++j) memcpy(&o[(size_t)s[j] * E + hh * hd], &oh[(size_t)j * hd], hd * 4);
      }
    }
    Vec a = linear(b + "attn_out", o, N, no);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)x.size(); ++i) x[i] += a[i];
    layer_norm(x, E, b + "ln2", eps, t);
    Vec u = linear(b + "ffn_up", t, N, no);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)u.size(); ++i) u[i] = gelu_erf(u[i]);
    a = linear(b + "ffn_down", u, N, no);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)x.size(); ++i) x[i] += a[i];
    zlog::eprintf("\rlayer %d / %d", il + 1, L);
  }
  layer_norm(x, E, "v.post_ln", eps, t);
  // 2 x 2 groups in raster order of groups, channel first
  const int mx = nx / F, M = mx * (ny / F), S = F * F;
  Vec g((size_t)M * S * E);
  for (int m = 0; m < M; ++m)
    for (int s = 0; s < S; ++s) {
      const size_t n = (size_t)(m / mx * F + s / F) * nx + m % mx * F + s % F;
      for (int c = 0; c < E; ++c) g[(size_t)m * S * E + (size_t)c * S + s] = t[n * E + c];
    }
  Vec y = linear("mm.0", g, M, no);
  for (float& vv : y) vv = gelu_erf(vv);
  y = linear("mm.1", y, M, no);
  for (float& vv : y) vv = gelu_erf(vv);
  const Vec ref = linear("mm.2", y, M, no);
  zlog::eprintf("\rf32 reference in %.1f s (%d x %d patches, %d windows; matrix products %.1f s, attention %.1f s)\n",
                std::chrono::duration<double>(Clk::now() - t0).count(), nx, ny, (int)wins.size(), t_gemm, t_att);
  compare(img, ref, M, no);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    zlog::eprintf("usage: glimmer_vit_ref mmproj.gguf image.png\n");
    return 1;
  }
  try {
    return run(argv[1], argv[2]);
  } catch (const std::exception& e) {
    zlog::eprintf("glimmer_vit_ref: %s\n", e.what());
    return 1;
  }
}
