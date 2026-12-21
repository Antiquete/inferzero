// Muse Glimmer 1.5 (GGUF architecture muse-glimmer) for tools/ref_forward.cpp: the f32 reference forward pass of one
// sequence from position 0 (dequantized weights, f32 activations, double sums), mirroring llama.cpp's graph operation
// by operation (src/models/muse-glimmer.cpp, master as of 2026-12-19). Included by ref_forward.cpp after its helpers
// (F, A, hp, matmul, vecf, rmsnorm). In: x the token embeddings (T x E); out: x the output norm's result (T x E), the
// output head's input (its logit scale and softcap are applied by ref_forward's head).
//
// The model, a dense transformer:
//  - the embeddings RMS-normed without weights before the first layer;
//  - per layer: RMS norm, then q / k / v and an output gate from the same normed rows; q and k RMS-normed per head
//    (q_norm's weights hold the model's qk_scale_factor, k_norm's are ones); RoPE only on the sliding-window layers
//    (rope_pattern = is_swa: the full-attention layers have no positions at all), LLAMA_ROPE_TYPE_NORM: consecutive
//    pairs (2i, 2i + 1) of a head at theta_i = base^(-2i / head); attention scaled by 1 / sqrt(head),
//    causal, the sliding layers over the last attention.sliding_window positions (the query's own included);
//    the output times sigmoid(gate), attn_output, an RMS norm at eps 1e-8 with post_attention_norm, the residual;
//  - the FFN: RMS norm, SwiGLU, an RMS norm at eps 1e-8 with post_ffw_norm, the residual;
//  - the head: output_norm, the output matrix, times logit_scale, a tanh softcap.
// REF_GLIM_ROPE=neox: RoPE on the two halves of a head (i, i + head / 2) instead, a check that the file's q / k rows
// were written for NORM (llama.cpp's llama_model_rope_type; the wrong form gives a far higher perplexity).
#pragma once
#include <cmath>
#include <string>
#include <vector>

static void glimmer_layers(const std::vector<int>& toks, std::vector<float>& x) {
  const int T = (int)toks.size(), nl = hp("block_count"), E = hp("embedding_length");
  const int nh = hp("attention.head_count"), nkv = hp("attention.head_count_kv"), hd = hp("attention.key_length");
  const int swa = hp("attention.sliding_window"), gq = nh / nkv;
  const float eps = (float)F->get_float(A + ".attention.layer_norm_rms_epsilon", 1e-5), post_eps = 1e-8f;
  const double base = F->get_float(A + ".rope.freq_base", 500000.0);
  const double base_swa = F->get_float(A + ".rope.freq_base_swa", base);
  const auto* pat = F->get_ints(A + ".attention.sliding_window_pattern");
  if (!pat || (int)pat->size() != nl || hp("attention.value_length", hd) != hd || nh % nkv) {
    zlog::eprintf("muse-glimmer: the sliding-window pattern or the head shapes are not as expected\n");
    exit(1);
  }
  static const bool rope_norm = !(getenv("REF_GLIM_ROPE") && std::string(getenv("REF_GLIM_ROPE")) == "neox");
  auto rope = [&](float* v, int pos) {
    const int hr = hd / 2;
    for (int i = 0; i < hr; ++i) {
      const double th = pos * std::pow(base_swa, -2.0 * i / hd);
      const double cs = std::cos(th), sn = std::sin(th);
      float& a = rope_norm ? v[2 * i] : v[i];
      float& b = rope_norm ? v[2 * i + 1] : v[i + hr];
      const double a0 = a, b0 = b;
      a = (float)(a0 * cs - b0 * sn);
      b = (float)(a0 * sn + b0 * cs);
    }
  };
  for (int t = 0; t < T; ++t) rmsnorm(&x[(size_t)t * E], E, nullptr, eps);  // (embd_norm: no weights)
  std::vector<float> h, q, k, v, g, att((size_t)T * nh * hd), out, fg, fu, fd;
  for (int il = 0; il < nl; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const bool sliding = (*pat)[il] != 0;
    const auto an = vecf(p + "attn_norm.weight");
    h = x;
    for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, an.data(), eps);
    matmul(p + "attn_q.weight", h, T, q);
    matmul(p + "attn_k.weight", h, T, k);
    matmul(p + "attn_v.weight", h, T, v);
    matmul(p + "attn_gate.weight", h, T, g);
    const auto qn = vecf(p + "attn_q_norm.weight"), kn = vecf(p + "attn_k_norm.weight");
    for (int t = 0; t < T; ++t) {
      for (int hh = 0; hh < nh; ++hh) {
        float* d = &q[((size_t)t * nh + hh) * hd];
        rmsnorm(d, hd, qn.data(), eps);
        if (sliding) rope(d, t);
        fq_row(d, hd);  // (REF_ATTQ: the head's row in int8, as the engine's prompt attention stores it)
      }
      for (int hh = 0; hh < nkv; ++hh) {
        float* d = &k[((size_t)t * nkv + hh) * hd];
        rmsnorm(d, hd, kn.data(), eps);
        if (sliding) rope(d, t);
        fq_row(d, hd);
        fq_row(&v[((size_t)t * nkv + hh) * hd], hd, true);
      }
    }
    // (causal; a sliding layer's key u is seen by query t while t - u < swa, llama's LLAMA_SWA_TYPE_STANDARD)
#pragma omp parallel for schedule(dynamic, 4)
    for (int th = 0; th < T * nh; ++th) {  // (MSVC's OpenMP 2.0: one loop over query rows x heads)
      const int t = th / nh, hh = th % nh, kv = hh / gq, u0 = sliding ? std::max(0, t - swa + 1) : 0;
      const float* qt = &q[((size_t)t * nh + hh) * hd];
      std::vector<double> sc(t + 1 - u0);
      double mx = -1e300;
      for (int u = u0; u <= t; ++u) {
        const float* ku = &k[((size_t)u * nkv + kv) * hd];
        double s = 0;
        for (int i = 0; i < hd; ++i) s += (double)qt[i] * ku[i];
        sc[u - u0] = s / std::sqrt((double)hd);
        mx = std::max(mx, sc[u - u0]);
      }
      double z = 0;
      for (double& s : sc) { s = std::exp(s - mx); z += s; }
      for (int i = 0; i < hd; ++i) {
        double acc = 0;
        for (int u = u0; u <= t; ++u) acc += sc[u - u0] * v[((size_t)u * nkv + kv) * hd + i];
        const double gate = g[(size_t)t * nh * hd + hh * hd + i];
        att[((size_t)t * nh + hh) * hd + i] = (float)(acc / z / (1.0 + std::exp(-gate)));
      }
    }
    matmul(p + "attn_output.weight", att, T, out);
    const auto pn = vecf(p + "post_attention_norm.weight");
    for (int t = 0; t < T; ++t) {
      rmsnorm(&out[(size_t)t * E], E, pn.data(), post_eps);
      for (int i = 0; i < E; ++i) x[(size_t)t * E + i] += out[(size_t)t * E + i];
    }
    const auto fn = vecf(p + "ffn_norm.weight"), fpn = vecf(p + "post_ffw_norm.weight");
    h = x;
    for (int t = 0; t < T; ++t) rmsnorm(&h[(size_t)t * E], E, fn.data(), eps);
    matmul(p + "ffn_gate.weight", h, T, fg);
    matmul(p + "ffn_up.weight", h, T, fu);
    for (size_t i = 0; i < fg.size(); ++i) fg[i] = silu(fg[i]) * fu[i];
    matmul(p + "ffn_down.weight", fg, T, fd);
    for (int t = 0; t < T; ++t) {
      rmsnorm(&fd[(size_t)t * E], E, fpn.data(), post_eps);
      for (int i = 0; i < E; ++i) x[(size_t)t * E + i] += fd[(size_t)t * E + i];
    }
    zlog::eprintf("\rlayer %d/%d", il + 1, nl);
  }
  const auto on = vecf("output_norm.weight");
  for (int t = 0; t < T; ++t) rmsnorm(&x[(size_t)t * E], E, on.data(), eps);
}
