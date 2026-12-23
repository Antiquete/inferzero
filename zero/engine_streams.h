// Residual streams read and written through small matrices (Hparams::hc_lin, NemoChonk), part of the Engine class. x_
// holds hc_n rows of n_embd a token, as Flash Next's. A layer part's input: the streams' sum with a weight each, RMS-
// normed, f32 in hco_ (or another buffer) and quantized in aq_ / asc_ / absum_; its output, left in hco_ as Flash
// Next's blocks leave theirs, goes back as streams = mix x streams + write x r. The parts themselves are the shared
// layers (layer_gdn, layer_attn, the experts), which take a prepared input wherever Hparams::streams() holds.

  std::array<float, 3> out_hcl_ = {};  // (the head's read)
  cl_mem hcm_ = nullptr;  // (the experts' input rows, f32: read before the layer's first part writes, used after it)
  cl_mem lat_ = nullptr;  // (the experts' input and then their sum, in their latent space)
  std::vector<float> small_f32(const std::string& name, size_t n) {
    const GgufTensor& t = f_.get(name);
    if (t.nelements() != n) throw std::runtime_error("unexpected tensor shape: " + name);
    std::vector<float> v(n);
    dequant_row(t.type, t.data, (int)n, v.data());
    return v;
  }
  std::array<float, 3> load_stream_read(const std::string& name) {
    const auto v = small_f32(name, 3);
    return {v[0], v[1], v[2]};
  }
  void load_streams(Layer& L, const std::string& p) {
    const char* part[2] = {"hc_attn", "hc_ffn"};
    for (int b = 0; b < (L.ffn ? 2 : 1); ++b) {
      L.hcl_read[b] = load_stream_read(p + part[b] + "_read.weight");
      const auto m = small_f32(p + part[b] + "_mix.weight", 9), w = small_f32(p + part[b] + "_write.weight", 3);
      std::copy(m.begin(), m.end(), L.hcl_write[b].begin());
      std::copy(w.begin(), w.end(), L.hcl_write[b].begin() + 9);
    }
    L.attn_norm = load_vec(p + "attn_norm.weight", hp.n_embd);
    if (L.ffn) L.post_norm = load_vec(p + "ffn_norm.weight", hp.n_embd);
    if (L.ffn == 2) {
      L.hcl_read[2] = load_stream_read(p + "hc_moe_read.weight");
      L.moe_norm = load_vec(p + "ffn_pre_exp_norm.weight", hp.n_embd);
    }
  }
  // rows r0 .. r0 + T - 1 of the streams read with r and normed with w: f32 into dst, quantized into aq_ (act32: -1 the
  // f32 rows alone)
  void stream_read(const std::array<float, 3>& r, cl_mem w, int r0, int T, int Mp, int act32, cl_mem dst) {
    static const char* defs[2] = {"", "-DSTREAM_F32"};
    cl_kernel k = kernel("ops", defs[act32 < 0], "stream_read");
    struct alignas(16) F4 { float v[4]; } rd = {{r[0], r[1], r[2], 0.0f}};
    int E = hp.n_embd, a32 = std::max(act32, 0);
    float eps = hp.eps;
    set_args(k, 0, x_, r0, rd, w, E, Mp, T, eps, dst, aq_, asc_, absum_, a32);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    if (wide_rows(T)) run_rows_wide("stream_read", k, E, T);
    else run("stream_read", k, 2, gws, lws);
    h8_last_K_ = -1;
  }
  // the streams after a layer part, whose output rows are in hco_
  void stream_write(const std::array<float, 12>& mw, int T) {
    cl_kernel k = kernel("ops", "", "stream_write");
    struct alignas(64) F16 { float v[16]; } a = {};
    std::copy(mw.begin(), mw.end(), a.v);
    int E = hp.n_embd;
    set_args(k, 0, x_, hco_, a, E);
    size_t gws[2] = {(size_t)E / 8, (size_t)T}, lws[2] = {256, 1};
    while (gws[0] % lws[0]) lws[0] /= 2;  // (the group must divide the row: 128 at a width of 3,072)
    run("stream_write", k, 2, gws, lws);
  }
  void layer_streams(Layer& L, int T, int Mp) {
    if (L.ffn == 2) stream_read(L.hcl_read[2], L.moe_norm, 0, T, Mp, -1, hcm_);  // (before the first part writes)
    stream_read(L.hcl_read[0], L.attn_norm, 0, T, Mp, act32_for(false), hco_);
    if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
    else layer_attn(L, T, Mp);
    stream_write(L.hcl_write[0], T);
    if (dbg_rows) dbg_row(T - 1);
    if (L.ffn) {
      stream_read(L.hcl_read[1], L.post_norm, 0, T, Mp, 1, hco_);
      if (L.ffn == 2) layer_moe_latent(L, T, Mp);
      else ffn_relu2(L.up, L.down, T, Mp, "gemm_up", "gemm_down");
      stream_write(L.hcl_write[1], T);
    }
    if (dbg_rows) dbg_row(T - 1);
  }
  // hco_ = relu2(aq_ * up^T) * down^T (Hparams::ffn_relu2): the dense FFN, and the shared expert
  void ffn_relu2(const GpuWeight& up, const GpuWeight& down, int T, int Mp, const char* nu, const char* nd) {
    const int F = up.N;
    linear(nu, up, Mp, big_, F, 0, 0, 1);
    if (!k_relu2_) k_relu2_ = kernel("ops", hp.relu2_plain ? "-DSWI_RELU2=2" : "-DSWI_RELU2", "swiglu_quant");
    int fused = 1, gelu = 0, a32 = 1;
    set_args(k_relu2_, 0, big_, F, Mp, T, aq_, asc_, absum_, a32, fused, gelu);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    if (wide_rows(T)) run_rows_wide("swiglu_quant", k_relu2_, F, T);
    else run("swiglu_quant", k_relu2_, 2, gws, lws);
    h8_last_K_ = -1;
    if (hp.one_mixer) tp_out(nd, down, Mp, 1);  // (into the residual)
    else tp_out_hc(nd, down, Mp, 1);
  }
  cl_kernel k_relu2_ = nullptr;
  // their weights: the router's f32 rows (fast mode: BF16) and its bias, the shared expert, the latent matrices
  void load_router_f32(Layer& L, const std::string& p) {
    const int E = hp.n_embd, Ef = hp.n_embd_file ? hp.n_embd_file : E, NE = hp.n_expert;
    const GgufTensor& r = f_.get(p + "ffn_gate_inp.weight");
    if (r.nelements() != (uint64_t)NE * Ef) throw std::runtime_error("unexpected MoE router shape");
    std::vector<float> v(opt.dry ? 0 : (size_t)NE * E);
    if (!opt.dry)
      for (int e = 0; e < NE; ++e) dequant_row(r.type, r.data + (size_t)e * (r.nbytes / NE), Ef, &v[(size_t)e * E]);
    L.router_w32 = fn_precise();
    if (L.router_w32) {
      L.router_bf16 = buf((size_t)NE * E * 4, v.data());
    } else {
      std::vector<uint16_t> bf(v.size());
      for (size_t i = 0; i < v.size(); ++i) bf[i] = bf16_round(v[i]);
      L.router_bf16 = buf((size_t)NE * E * 2, bf.data());
    }
    L.ebias = load_vec(p + "exp_probs_b.bias", NE);
  }
  void load_moe_latent(Layer& L, const std::string& p) {
    const int E = hp.n_embd, EL = hp.n_embd_exp, Fs = hp.n_ff_shexp;
    load_router_f32(L, p);
    L.up_sh = load_w(p + "ffn_up_shexp.weight");
    L.down_sh = load_w(p + "ffn_down_shexp.weight");
    L.lat_dn = load_w(p + "ffn_latent_down.weight");
    L.lat_up = load_w(p + "ffn_latent_up.weight");
    L.routed_norm = load_vec(p + "ffn_routed_norm.weight", EL);
    expect(L.up_sh, Fs, E, p + "ffn_up_shexp.weight");
    expect(L.down_sh, E, Fs, p + "ffn_down_shexp.weight");
    expect(L.lat_dn, EL, E, p + "ffn_latent_down.weight");
    expect(L.lat_up, E, EL, p + "ffn_latent_up.weight");
    load_experts(L, p);
  }
  static uint16_t bf16_round(float x) {  // (to the nearest, ties to even)
    uint32_t u;
    memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
  }
  // the router's logits of the rows in hcm_, f32, into rl_
  void router_f32(const Layer& L, int T, int Mp) {
    const int E = hp.n_embd, NE = hp.n_expert;
    gemm::F32In a;
    a.in = hcm_, a.ld_in = E, a.K = E, a.w = L.router_bf16, a.wtype = L.router_w32 ? (int)GGML_F32 : (int)GGML_BF16;
    a.N = NE, a.C = rl_, a.ldc = NE, a.T = T, a.Mp = Mp, a.tiles_from = INT_MAX;
    linear_f32("gemm_router", a);
  }
  // The experts in their latent space beside the shared expert: hco_ = shared(h) + up(rmsnorm(sum)). In: h quantized in
  // aq_, the experts' input rows in hcm_. layer_moe runs the experts on the latent rows, as it does Inkling 2's: their
  // input in aq_, the router's logits in rl_, the sum into lat_
  void layer_moe_latent(Layer& L, int T, int Mp) {
    ffn_relu2(L.up_sh, L.down_sh, T, Mp, "gemm_up_sh", "gemm_down_sh");
    const int E = hp.n_embd, EL = hp.n_embd_exp;
    router_f32(L, T, Mp);
    quant_rows(hcm_, E, Mp, T, 1);
    linear("gemm_lat_down", L.lat_dn, Mp, lat_, EL, 0, 0, 1);
    quant_rows(lat_, EL, Mp, T, 1);
    layer_moe(L, T, Mp);
    rmsnorm_quant(lat_, 0, L.routed_norm, EL, Mp, T, 1);
    tp_out_to("gemm_lat_up", L.lat_up, Mp, 1, hco_, true);
  }
