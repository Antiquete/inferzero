// Inkling 2's prompt attention as flash attention on 16-lane XMX (zero/kernels/ink_attn_x.cl), the attention plan's
// tile=3 (zero/gemm/attn_plan.h), in place of ink_attn_pt for prompt chunks of more than 8 rows. A part of class Engine
// (zero/engine.h), included inside the class body like zero/xe2/engine_xe2.h: not a header of its own.
//
// The B-series' default since 2026-12-18 (a Pro B60 and a B580 timed it, zero/gemm/kind_defaults.h); tile=2 is the form
// before, and other GPUs with 16-lane XMX take it by hand, ARC_ATTN_PLAN=tile=3. K and V are read from the cache's
// plain rows by 2D block reads; the only extra memory is each layer's relative bias as the products take it (34 KB a
// layer). q, r, the bias and P are rounded to f16: KL-checked, not bit for bit. ARC_ATTN_XEMU=1: the DPAS emulated,
// on any GPU (tests). For each kind of layer (a window of keys, every key) the first chunk's first rows are computed
// by both forms; where they differ, or the kernel does not build, that kind keeps ink_attn_pt, with a line.

  static constexpr int kInkXGroups = 4;  // (groups of 8 rows a work-group, the kernel's IAX_NT)
  int ink_x_state_[2] = {0, 0};          // (layers with a window, with every key: 0 not checked, 1 passed, -1 off)

  bool ink_x_planned() const {
    return attn_plan().ink_tile == 3 && hp.head_dim == 128 && ink_.nrel == 16 &&
           hp.n_head / hp.n_head_kv * kInkXGroups <= 32;
  }
  static int ink_x_ldb(int ext) { return ext + 48; }  // (words a row of the bias operand)
  // A layer's relative bias as B operands: word x of row p the terms 2 p, 2 p + 1 of distance ext + 15 - x, else zeros
  cl_mem ink_x_bias(const std::string& name, int ext) {
    const int nrel = ink_.nrel, ldb = ink_x_ldb(ext);
    std::vector<uint32_t> w((size_t)(nrel / 2) * ldb, 0);
    if (!opt.dry) {
      const GgufTensor& t = T(name);
      std::vector<float> b((size_t)ext * nrel);
      dequant_row(t.type, t.data, (int)b.size(), b.data());
      for (int p = 0; p < nrel / 2; ++p)
        for (int d = 0; d < ext; ++d)
          w[(size_t)p * ldb + ext + 15 - d] = (uint32_t)f32_to_fp16(b[(size_t)d * nrel + 2 * p]) |
                                              (uint32_t)f32_to_fp16(b[(size_t)d * nrel + 2 * p + 1]) << 16;
    }
    return buf(w.size() * 4, w.data());
  }
  cl_kernel ink_x_kernel() {
    return kernel("inkx", "-cl-intel-256-GRF-per-thread -DIAX_PF -DIAX_NT=" + std::to_string(kInkXGroups) +
                              (attn_xemu() ? " -DTILE_EMU" : ""), "ink_attn_x");
  }
  void ink_x_run(const char* name, const InkLayer& L, const InkSlot& S, int T, int p0, int win, int cap) {
    cl_kernel k = ink_x_kernel();
    int H = hp.n_head, HKV = hp.n_head_kv, ext = L.ext, ldb = ink_x_ldb(L.ext);
    set_args(k, 0, ink_q_, ink_r_, ink_s_, ink_g_, S.kc, S.vc, L.bias_x, ext, ldb, ink_att_, H, HKV, p0, win, cap, T);
    const int rows = 8 * kInkXGroups;
    ink_rung(name, k, (size_t)HKV * ((T + rows - 1) / rows), (size_t)16 * (H / HKV) * kInkXGroups);
  }
  // Whether this chunk takes the form. old(name, rows) launches the plan's other form on the chunk's first rows: the
  // engine's first chunk compares the two in each kind's first layer, and the chunk's own launch then
  // writes every row again
  template <class Old>
  bool ink_x_takes(const InkLayer& L, const InkSlot& S, int T, int p0, int win, int cap, const Old& old) {
    int& state = ink_x_state_[win > 0 ? 0 : 1];
    const char* kind = win > 0 ? "the layers with a window" : "the layers that see every key";
    if (!L.bias_x || state < 0 || cap % 16) return false;
    if (state > 0 || zrt::launch_dry.load(std::memory_order_relaxed)) return true;  // (dry: nothing to compare)
    struct Soft { bool& f; bool was; ~Soft() { f = was; } } soft{cl_.soft_fail, cl_.soft_fail};
    cl_.soft_fail = true;
    const int n = std::min(T, 64);
    const double tol = 5e-2;
    try {
      std::vector<float> o[2];
      for (int x = 0; x < 2; ++x) {
        if (x) ink_x_run("ink_attn_check", L, S, n, p0, win, cap);
        else old("ink_attn_check", n);
        o[x].resize((size_t)n * hp.n_head * hp.head_dim);
        const size_t bytes = o[x].size() * 4;
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, ink_att_, CL_TRUE, 0, bytes, o[x].data(), 0, nullptr, nullptr));
      }
      double top = 0, worst = 0;
      for (size_t i = 0; i < o[0].size(); ++i) {
        top = std::max(top, (double)std::fabs(o[0][i]));
        const double d = std::fabs((double)o[0][i] - o[1][i]);
        worst = std::isfinite(d) ? std::max(worst, d) : 1e30;
      }
      const double rel = top > 0 ? worst / top : 1e30;
      state = rel <= tol ? 1 : -1;
      if (state > 0)
        zlog::eprintf("inferzero: Inkling 2: the prompt attention of %s on XMX%s (ink_attn_x, %d x 8 rows a "
                      "work-group; against ink_attn_pt: max difference %.1e of the output range)\n",
                      kind, attn_xemu() ? " (DPAS emulated: tests)" : "", kInkXGroups, rel);
      else
        zlog::eprintf("inferzero: ink_attn_x differs from ink_attn_pt by %.2e of the output range (more than %.0e) in "
                      "%s: ink_attn_pt there (please report)\n", rel, tol, kind);
    } catch (const zrt::GpuWaitError&) {
      throw;
    } catch (const std::exception& e) {
      zlog::eprintf("inferzero: ink_attn_x does not run in %s here (%s): ink_attn_pt\n", kind, e.what());
      state = -1;
    }
    return state > 0;
  }
