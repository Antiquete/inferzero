// Gemma 4 layers: attention (the shared float attention, zero/gemm/strategies/attn_float.h) and the dense / MoE FFN.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  // ---------------------------------------------------------------- Gemma 4 layers
  void layer_gemma_attn(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, nh = hp.n_head, nkv = L.nkv, hd = L.hd;
    const int ldq = (nh + 2 * nkv) * hd;
    const int a_in = act32_for(false);
    if (!attn_in_ready_) rmsnorm_quant(x_, 0, L.attn_norm, E, Mp, T, a_in);
    attn_in_ready_ = false;
    const bool own_kv = L.kv_src < 0;
    linear("gemm_q", L.wq, Mp, big_, ldq, 0, 0, a_in);
    if (own_kv) {
      linear("gemm_k", L.wk, Mp, big_, ldq, nh * hd, 0, a_in);
      if (L.has_v) linear("gemm_v", L.wv, Mp, big_, ldq, (nh + nkv) * hd, 0, a_in);
    }
    // (the sliding layers: a window over a ring, a RoPE base and table of their own, an image's rows see each other;
    //  the global ones: frequency factors, and E2B / E4B's prompt chunks on the int8 copy, g4_att8_)
    FloatAttnLayer d;
    d.a = {nh, nkv, hd, L.cap, L.swa ? hp.n_swa : 0, kf16_};
    d.prof = L.swa ? "attn_swa" : "attn_global";
    d.v_mode = L.has_v ? 1 : 0;
    d.rope_base = L.swa ? hp.rope_base_swa : hp.rope_base;
    d.rope_tab = L.swa ? 0 : 1;
    d.rope_ff = L.rope_ff;
    d.writes_kv = own_kv;
    d.i8 = L.i8;
    d.i8_prompt = g4_att8_ && !L.swa && hd == 512;
    float_attention(L, d, T);  // (zero/gemm/strategies/attn_float.h)
    const int a_out = act32_for(true);
    {
      int K = nh * hd, MM = Mp, TT = T, fused = 1, gelu = 0;  // quantize the attention output for wo
      set_args(k_swiglu_, 0, o_, K, MM, TT, aq_, asc_, absum_, a_out, fused, gelu);
      run_rows_quant("attn_gate_quant", K, T, Mp);
    }
    linear("gemm_o", L.wo, Mp, big_, E, 0, 0, a_out);
    if (T <= 8) {  // + the FFN input norm (layer_gemma_ffn skips its own)
      add_norm_quant(L.post_attn, T, Mp, 1.0f, L.ffn_norm, true, act32_for(false));
      ffn_in_ready_ = true;
    } else {
      add_rmsnorm(L.post_attn, T, 1.0f);
    }
  }

  void layer_gemma_ffn(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, F = hp.n_ff;
    const int a_in = act32_for(false);
    if (!ffn_in_ready_) rmsnorm_quant(x_, 0, L.ffn_norm, E, Mp, T, a_in);
    ffn_in_ready_ = false;
    if (!npu_gemma_ffn(L, T, Mp, a_in)) {  // (--npu: the NPU's shares of the matmuls, zero/npu/engine_npu.h)
      linear("gemm_gate", L.gate, Mp, big_, 2 * F, 0, 0, a_in);
      linear("gemm_up", L.up, Mp, big_, 2 * F, F, 0, a_in);
      const int a_dn = act32_for(false);
      {
        int gelu = 1, FF = F, MM = Mp, TT = T, fused = 0;  // (gelu(gate) * up, quantized for the down projection)
        set_args(k_swiglu_, 0, big_, FF, MM, TT, aq_, asc_, absum_, a_dn, fused, gelu);
        run_rows_quant("swiglu_quant", F, T, Mp);
      }
      linear("gemm_down", L.down, Mp, big_, E, 0, 0, a_dn);
    }
    if (hp.moe) {
      // Gemma 4 26B-A4B (llama.cpp gemma4): ffn = rmsnorm(mlp) * post_ffw_norm_1 + rmsnorm(experts(rmsnorm(x) *
      // pre_ffw_norm_2)) * post_ffw_norm_2, the router on rmsnorm(x) * scale / sqrt(E); then the usual post_ffw norm
      float eps = hp.eps;
      int EE = E, MM = Mp, TT = T, r0 = 0, wh = 1, a32 = 1;
      size_t rgws[2] = {256, (size_t)Mp}, rlws[2] = {256, 1};
      set_args(k_rmsnorm_, 0, big_, r0, L.post_ffw1, EE, MM, TT, eps, aq_, asc_, absum_, gmlp_, wh, a32);
      run("rmsnorm_quant", k_rmsnorm_, 2, rgws, rlws);
      layer_moe(L, T, Mp);  // (the experts' sum into gmoe_)
      set_args(k_rmsnorm_, 0, gmoe_, r0, L.post_ffw2, EE, MM, TT, eps, aq_, asc_, absum_, big_, wh, a32);
      run("rmsnorm_quant", k_rmsnorm_, 2, rgws, rlws);
      cl_kernel k = kernel("ops", "", "dfl_add");
      set_args(k, 0, big_, gmlp_, EE);
      size_t gws[2] = {(size_t)E, (size_t)T};
      run("ffn_add", k, 2, gws, nullptr);
    }
    // single-token passes: the residual add + norm also prepares the next input (the next layer's attention norm,
    // or the per-layer-embedding gate's plain quantization)
    const Layer* next = L.il + 1 < (int)layers_.size() ? &layers_[L.il + 1] : nullptr;
    if (!hp.n_ple) {
      if (T <= 8 && next) {
        add_norm_quant(L.post_ffw, T, Mp, L.out_scale, next->attn_norm, true, act32_for(false));
        attn_in_ready_ = true;
      } else {
        add_rmsnorm(L.post_ffw, T, L.out_scale);
      }
      return;
    }
    // per-layer embedding block: x += rmsnorm(proj(gelu(inp_gate(x)) * ple[il])) * w, then the output scale
    const int a_p = act32_for(false);
    if (T <= 8) {
      add_norm_quant(L.post_ffw, T, Mp, 1.0f, L.post_ffw, false, a_p);
    } else {
      add_rmsnorm(L.post_ffw, T, 1.0f);
      quant_rows(x_, E, Mp, T, a_p);
    }
    linear("gemm_ple_gate", L.ple_gate, Mp, ple_g_, hp.n_ple, 0, 0, a_p);
    {
      if (!k_ple_gate_) k_ple_gate_ = kernel("ops", "", "ple_gate_quant");
      int il = L.il, nl = hp.n_layer, MM = Mp, TT = T, a32 = a_p;
      set_args(k_ple_gate_, 0, ple_g_, ple_, il, nl, MM, TT, aq_, asc_, absum_, a32);
      size_t gws[2] = {16, (size_t)Mp}, lws[2] = {16, 1};
      run("ple", k_ple_gate_, 2, gws, lws);
    }
    linear("gemm_ple_proj", L.ple_proj, Mp, big_, E, 0, 0, a_p);
    if (T <= 8 && next) {
      add_norm_quant(L.ple_post, T, Mp, L.out_scale, next->attn_norm, true, act32_for(false));
      attn_in_ready_ = true;
    } else {
      add_rmsnorm(L.ple_post, T, L.out_scale);
    }
  }
