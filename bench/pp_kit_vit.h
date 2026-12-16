// bench/pp_kit.cpp's fifth part: the image encoders' two costly kernels, one launch of each on made-up rows. The f16
// product of a layer (vit_gemm_f16 against vit_gemm_x) and its attention (vit_attn_rows against vit_attn_x), the XMX
// kernels with plain and with packed operands, 128 and 256 registers. On 16 and on 8 lanes. A part of that file.
#pragma once
#include "../src/quants.h"
#include "../zero/gemm/pack_f16.h"

static bool vit_part(ClRt& cl, bool emu, bool sg8) {
  const int L = sg8 ? 8 : 16, iters = emu ? 1 : env("PK_ITERS", 12);
  const auto part = [](const char* f) { return read_file(std::string("zero/kernels/") + f) + "\n"; };
  const std::string ops = part("ops.cl") + part("gemm/tile.h.cl") + part("ops_attn.cl") + part("ops_attn_g.cl") +
                          part("ops_vit.cl");
  const std::string vitx = part("gemm/tile.h.cl") + part("vit_x.cl");
  struct Form { const char* name; bool x, packed, g256; };
  const Form forms[] = {{"the engine's, no XMX", false, false, true}, {"XMX, plain", true, false, false},
                        {"XMX, plain", true, false, true}, {"XMX, packed", true, true, false},
                        {"XMX, packed", true, true, true}};
  const auto build = [&](const Form& f, const std::string& defs, const char* k) {
    const std::string o = std::string(f.g256 || emu ? kBase : "-cl-std=CL3.0 -cl-mad-enable") + defs;
    if (!f.x) return cl.kernel(cl.build(ops, o + " -DVIT" + sg_defs(cl)), k);
    const std::string x = " -DVX_TM=64 -DVX_LANES=" + std::to_string(L) + (f.packed ? " -DVX_PACKED" : "");
    return cl.kernel(cl.build(vitx, o + x + (emu ? " -DTILE_EMU" : "")), k);
  };
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const auto halves = [&](size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_fp16(nd(rng) * scale);
    return v;
  };
  const auto buffer = [&](const auto& v) { return cl.buffer(CL_MEM_READ_WRITE, v.size() * sizeof(v[0]), v.data()); };
  const auto read = [&](cl_mem m, size_t n) {
    std::vector<float> v(n);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, m, CL_TRUE, 0, n * 4, v.data(), 0, nullptr, nullptr));
    return v;
  };
  // a form's launches, the sum of their GPU times
  const auto timed = [&](const std::vector<Launch>& ls) {
    std::vector<cl_event> ev;
    for (const Launch& l : ls) ev.push_back(enqueue(cl, l));
    CL_CHECK(clFinish(cl.queue));
    double ms = 0;
    for (cl_event e : ev) ms += ClRt::event_ms(e), clReleaseEvent(e);
    return ms;
  };
  bool ok = true;
  // (the plain XMX form against the engine's: close, the packed one against the plain: the same bits)
  const auto verdict = [&](const Form& f, const std::vector<float>& out, std::vector<double>& ref,
                           std::vector<float>& plain) {
    if (!f.x) {
      ref.assign(out.begin(), out.end());
      return std::string("the reference");
    }
    if (plain.empty()) plain = out;
    const double e = rel_err(out, ref);
    const bool same = memcmp(out.data(), plain.data(), out.size() * 4) == 0, fine = same && e < 2e-2;
    ok = ok && fine;
    char s[96];
    snprintf(s, sizeof s, "%.1e of their size off%s%s", e, same ? "" : ", NOT the plain form's bits",
             fine ? "" : "  WRONG");
    return std::string(s);
  };
  const auto line = [&](const Form& f, std::vector<double> ms, double ops_n, size_t spill, const std::string& v) {
    printf("  %-22s %3d registers %9.3f ms  (best %.3f)  %5.2f TFLOPS  spill %zu B  %s\n", f.name,
           f.g256 || emu ? 256 : 128, median(ms), *std::min_element(ms.begin(), ms.end()), ops_n / median(ms) / 1e9,
           spill, v.c_str());
  };

  {  // ---- the product: 1,024 patches, the widest matrix of a 1,152-wide encoder's layer
    const int M = emu ? 128 : 1024, K = 1152, N = emu ? 64 : 4304, rows = 64;
    std::vector<float> A((size_t)M * K);
    for (auto& x : A) x = nd(rng);
    const std::vector<uint16_t> W = halves((size_t)N * K, 0.03f);
    std::vector<uint16_t> Wp(W.size());
    gemm::pack_f16(Wp.data(), N, K, L, [&](size_t i) { return W[i]; });
    cl_mem a = buffer(A), w[2] = {buffer(W), buffer(Wp)};
    cl_mem p = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * K * 2), rs = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * 4);
    cl_mem c = cl.buffer(CL_MEM_READ_WRITE, (size_t)M * N * 4);
    printf("\n== an image encoder's product, %d rows x %d x %d (the rows' rounding to f16 counted):\n", M, K, N);
    std::vector<double> ref;
    std::vector<float> plain;
    for (const Form& f : forms) {
      cl_kernel k = build(f, "", f.x ? "vit_gemm_x" : "vit_gemm_f16");
      std::vector<Launch> ls;
      if (f.x) {
        cl_kernel kp = build(f, "", "vit_pack_x");
        set_args(kp, 0, a, K, K, M, p, rs);
        ls.push_back({"pack", kp, 2, {128, (size_t)M / 8}, {128, 1}});
        set_args(k, 0, p, rs, w[f.packed], K, c, N, 0, 0, M);
        ls.push_back({"gemm", k, 2, {(size_t)N, (size_t)M / rows}, {16, (size_t)std::min(8, M / rows)}});
      } else {
        set_args(k, 0, a, K, w[0], K, c, N, 0, 0, M);
        ls.push_back({"gemm", k, 2, {(size_t)N, (size_t)M / 16}, {16, 8}});
      }
      timed(ls);
      const std::string v = verdict(f, read(c, (size_t)M * N), ref, plain);
      std::vector<double> ms;
      for (int i = 0; i < iters; ++i) ms.push_back(timed(ls));
      line(f, ms, 2.0 * M * K * N, cl.spill_bytes(k), v);
    }
    for (cl_mem m : {a, w[0], w[1], p, rs, c}) clReleaseMemObject(m);
  }

  // ---- the attention: 16 heads, every patch sees every patch
  for (const int hd : {64, 72}) {
    const int nh = emu ? 2 : 16;
    const std::string d = " -DHD=" + std::to_string(hd);
    std::vector<cl_kernel> ks, kp;
    for (const Form& f : forms) {
      ks.push_back(build(f, d + (hd == 72 && !f.x ? " -DFT=8" : ""), f.x ? "vit_attn_x" : "vit_attn_rows"));
      kp.push_back(f.packed ? build(f, d, "vit_attn_pack") : nullptr);
    }
    // (the first size for the check: a count of patches that fills neither its last group nor its last span of keys)
    for (const int n : emu ? std::vector<int>{85, 1024} : std::vector<int>{85, 1024, 4096, 8192}) {
      const int Mp = (n + 31) / 32 * 32;
      const size_t vals = (size_t)nh * Mp * hd;
      const std::vector<uint16_t> q = halves(vals + 32, 0.5f), k = halves(vals + 32, 1.0f), v = halves(vals + 32, 1.0f);
      const std::vector<float> zero(vals, 0.0f);
      cl_mem bq = buffer(q), out = buffer(zero);
      const bool check = n == 85;
      if (check) printf("\n== an image encoder's attention, %d heads of %d dims (the packing counted):\n", nh, hd);
      else printf("  %d patches:\n", n);
      std::vector<double> ref;
      std::vector<float> plain;
      for (size_t i = 0; i < ks.size(); ++i) {
        const Form& f = forms[i];
        cl_mem bk = buffer(k), bv = buffer(v);  // (the packing rewrites them: fresh ones a form)
        std::vector<Launch> ls;
        if (f.packed) {
          set_args(kp[i], 0, bk, bv, n, Mp);
          ls.push_back({"pack", kp[i], 2, {(size_t)(n + 15) / 16 * L, (size_t)nh}, {(size_t)L, 1}});
        }
        set_args(ks[i], 0, bq, bk, bv, n, Mp, nh, out);
        const size_t lw = f.x ? (size_t)4 * L : 32;
        ls.push_back({"attn", ks[i], 2, {(size_t)(n + 31) / 32 * lw, (size_t)nh}, {lw, 1}});
        std::vector<double> ms;
        for (int it = 0; it <= (check ? 0 : iters); ++it) {
          const double x = timed(ls);
          if (check) {
            printf("  check: %-22s %3d registers  %s\n", f.name, f.g256 || emu ? 256 : 128,
                   verdict(f, read(out, vals), ref, plain).c_str());
          } else if (it) {
            ms.push_back(x);  // (packed again and again: other values, the same work)
          }
        }
        if (!check) line(f, ms, 4.0 * n * n * nh * hd, cl.spill_bytes(ks[i]), "");
        for (cl_mem m : {bk, bv}) clReleaseMemObject(m);
      }
      for (cl_mem m : {bq, out}) clReleaseMemObject(m);
      if (!ok) break;
    }
  }
  if (!ok) printf("a form's results are wrong here: please report this\n");
  return ok;
}
