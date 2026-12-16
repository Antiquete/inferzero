// f32 CPU reference of the Gemma 4 vision encoder (mmproj gemma4v: E2B / E4B, 26B-A4B), the C++ (AVX2 + OpenMP)
// version of the former tools/gemma4v_ref.py (removed 2026-11-21: this does all it did), written from the mmproj
// and llama.cpp's tools/mtmd/models/gemma4v.cpp: patches in [-1, 1], 2D positions (table per axis), per layer RMS norm, clamped q / k / v projections, q / k RMS norms, V RMS
// normed without weight, NEOX RoPE (theta 100: columns on the first half of a head, rows on the second), unscaled
// softmax attention, clamped output projection, post norm; a GELU-tanh gated FFN the same way; then 3x3 average
// pooling, times sqrt(E), std bias / scale (26B), RMS norm and the projection. Compares with the GPU encoder's output
// that bin/vision_testz.exe writes (<image>.g4v.bin, and the resized pixels <image>.g4v.rgb).
// Lower-precision simulations (environment): REF_VW=q8 weights as Q8_0 (int8 per 32 values); REF_VA=1 / 2 activations
// int8 per 32 values on one / two passes (the value, then its rounding residual); REF_VATT=f16 / i8 attention q / K / V
// in f16, or int8 per row with P in 8 bits, or (qk8) q / K int8 per row with V f16 and P float; REF_VOUT=file writes the embeddings as vision_testz does (header n_tok,
// n_out, 0; f32), for vision_testz ARC_VIS_EMB (the model's KL on them).
// usage: gemma4v_ref mmproj.gguf image.png   (after: vision_testz model.gguf mmproj.gguf image.png)
#include "ref_vit.h"

int main(int argc, char** argv) {
  if (argc < 3) { zlog::eprintf("usage: gemma4v_ref mmproj.gguf image.png\n"); return 1; }
  const auto t0 = std::chrono::steady_clock::now();
  GgufFile f(argv[1]);
  G = &f;
  const std::string img = argv[2];
  int W, H;
  const std::vector<uint8_t> rgb = read_rgb(img, W, H);
  const uint8_t* px = rgb.data();
  const int E = (int)f.get_int("clip.vision.embedding_length", 0), nh = (int)f.get_int("clip.vision.attention.head_count", 0);
  const int P = (int)f.get_int("clip.vision.patch_size", 0), L = (int)f.get_int("clip.vision.block_count", 0);
  const float eps = (float)f.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
  const int pool = 3, nx = W / P, ny = H / P, N = nx * ny, hd = E / nh, K0 = 3 * P * P;
  const std::string vatt = env_s("REF_VATT");
  // patches (row-major), each (channel, row, column), pixels mapped to [-1, 1]; patch embedding, 2D positions
  Vec pt((size_t)N * K0);
  for (int n = 0; n < N; ++n) {
    const int py = n / nx, pxx = n % nx;
    for (int c = 0; c < 3; ++c)
      for (int r = 0; r < P; ++r)
        for (int cc = 0; cc < P; ++cc)
          pt[(size_t)n * K0 + (c * P + r) * P + cc] = 2.0f * px[((size_t)(py * P + r) * W + pxx * P + cc) * 3 + c] / 255.0f - 1.0f;
  }
  Vec x((size_t)N * E);
  {
    const Vec wpe = tensor("v.patch_embd.weight");
    gemm(pt.data(), N, K0, wpe.data(), E, x.data());
    const GgufTensor& tt = f.get("v.position_embd.weight");
    const int psz = (int)tt.dims[1];
    const Vec tab = tensor("v.position_embd.weight");  // [2][pos_size][E]
    for (int n = 0; n < N; ++n)
      for (int e = 0; e < E; ++e)
        x[(size_t)n * E + e] += tab[((size_t)0 * psz + n % nx) * E + e] + tab[((size_t)1 * psz + n / nx) * E + e];
  }
  // RoPE tables: dims i < hd/2 rotate by the column, the rest by the row; NEOX pairs (i, i + hd/4) in each half
  const int h2 = hd / 2, h4 = hd / 4;
  std::vector<double> inv(h4);
  for (int i = 0; i < h4; ++i) inv[i] = std::pow(100.0, -2.0 * i / h2);
  auto rope = [&](float* r, int col, int row) {
    for (int half = 0; half < 2; ++half) {
      float* v = r + half * h2;
      const int pos = half ? row : col;
      for (int i = 0; i < h4; ++i) {
        const double a = pos * inv[i];
        const float c = (float)std::cos(a), s = (float)std::sin(a), x0 = v[i], x1 = v[i + h4];
        v[i] = x0 * c - x1 * s;
        v[i + h4] = x0 * s + x1 * c;
      }
    }
  };
  for (int il = 0; il < L; ++il) {
    const std::string b = "v.blk." + std::to_string(il) + ".";
    Vec h = x;
    rms(h.data(), N, E, tensor(b + "ln1.weight").data(), eps);
    Vec q = apply(load_lin(b + "attn_q"), h, N), k = apply(load_lin(b + "attn_k"), h, N), v = apply(load_lin(b + "attn_v"), h, N);
    rms(q.data(), (size_t)N * nh, hd, tensor(b + "attn_q_norm.weight").data(), eps);
    rms(k.data(), (size_t)N * nh, hd, tensor(b + "attn_k_norm.weight").data(), eps);
    rms(v.data(), (size_t)N * nh, hd, nullptr, eps);
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n)
      for (int hh = 0; hh < nh; ++hh) {
        rope(&q[((size_t)n * nh + hh) * hd], n % nx, n / nx);
        rope(&k[((size_t)n * nh + hh) * hd], n % nx, n / nx);
      }
    // per head [N][hd] (the simulations of the attention's storage applied here)
    Vec o((size_t)N * E);
    for (int hh = 0; hh < nh; ++hh) {
      Vec qh((size_t)N * hd), kh((size_t)N * hd), vh((size_t)N * hd), oh((size_t)N * hd);
#pragma omp parallel for schedule(static)
      for (int n = 0; n < N; ++n)
        for (int d = 0; d < hd; ++d) {
          const size_t src = ((size_t)n * nh + hh) * hd + d, dst = (size_t)n * hd + d;
          qh[dst] = q[src];
          kh[dst] = k[src];
          vh[dst] = v[src];
        }
      if (vatt == "f16") {
        for (Vec* t : {&qh, &kh, &vh})
          for (float& e : *t) e = f16_round(e);
      } else if (vatt == "i8" || vatt == "qk8") {  // (qk8: q / K int8 per row, V f16 as the GPU keeps it, P float)
        for (Vec* t : {&qh, &kh, &vh}) {
          if (t == &vh && vatt == "qk8") {
            for (float& e : vh) e = f16_round(e);
            continue;
          }
          for (int n = 0; n < N; ++n) {
            float* r = t->data() + (size_t)n * hd, mx = 0;
            for (int d = 0; d < hd; ++d) mx = std::max(mx, std::fabs(r[d]));
            const float dd = mx / 127.0f;
            for (int d = 0; d < hd; ++d) r[d] = dd > 0 ? std::nearbyint(r[d] / dd) * dd : 0.0f;
          }
        }
      }
      attention(qh.data(), kh.data(), vh.data(), N, hd, oh.data(), vatt == "i8");
#pragma omp parallel for schedule(static)
      for (int n = 0; n < N; ++n) memcpy(&o[(size_t)n * E + hh * hd], &oh[(size_t)n * hd], hd * 4);
    }
    Vec t = apply(load_lin(b + "attn_out"), o, N);
    rms(t.data(), N, E, tensor(b + "attn_post_norm.weight").data(), eps);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)x.size(); ++i) x[i] += t[i];
    h = x;
    rms(h.data(), N, E, tensor(b + "ln2.weight").data(), eps);
    Vec g = apply(load_lin(b + "ffn_gate"), h, N);
    {
      const Vec u = apply(load_lin(b + "ffn_up"), h, N);
#pragma omp parallel for schedule(static)
      for (long long i = 0; i < (long long)g.size(); ++i) g[i] = gelu_tanh(g[i]) * u[i];
    }
    Vec d = apply(load_lin(b + "ffn_down"), g, N);
    rms(d.data(), N, E, tensor(b + "ffn_post_norm.weight").data(), eps);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)x.size(); ++i) x[i] += d[i];
    zlog::eprintf("\rlayer %d / %d", il + 1, L);
  }
  // 3x3 average pooling, times sqrt(E), std bias / scale, RMS norm, projection
  const int px3 = nx / pool, py3 = ny / pool, M = px3 * py3;
  Vec gp((size_t)M * E, 0.0f);
  for (int ty = 0; ty < py3; ++ty)
    for (int tx = 0; tx < px3; ++tx)
      for (int dy = 0; dy < pool; ++dy)
        for (int dx = 0; dx < pool; ++dx) {
          const float* src = &x[((size_t)(ty * pool + dy) * nx + tx * pool + dx) * E];
          float* dst = &gp[((size_t)ty * px3 + tx) * E];
          for (int e = 0; e < E; ++e) dst[e] += src[e] / (pool * pool);
        }
  const float se = std::sqrt((float)E);
  for (float& e : gp) e *= se;
  if (has("v.std_bias")) {
    const Vec sb = tensor("v.std_bias"), ss = tensor("v.std_scale");
    for (int m = 0; m < M; ++m)
      for (int e = 0; e < E; ++e) gp[(size_t)m * E + e] = (gp[(size_t)m * E + e] - sb[e]) * ss[e];
  }
  rms(gp.data(), M, E, nullptr, eps);
  const Vec proj = tensor("mm.input_projection.weight");
  const int n_out = (int)(proj.size() / E);
  Vec ref((size_t)M * n_out);
  gemm(gp.data(), M, E, proj.data(), n_out, ref.data());
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  zlog::eprintf("\rf32 reference in %.1f s (%d threads; matrix products %.1f s, attention %.1f s)\n", secs,
          omp_get_max_threads(), t_gemm, t_att);
  compare(img, ref, M, n_out);
  return 0;
}
