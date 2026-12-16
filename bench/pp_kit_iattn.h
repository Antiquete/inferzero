// bench/pp_kit.cpp's sixth part: Inkling 2's prompt attention. ink_attn_pt, the engine's (ops_inkling.cl), against
// ink_attn_x (zero/kernels/ink_attn_x.cl), flash attention on f16 DPAS, with its three ways to read K and V: the
// cache's rows by 2D block reads, packed spans (the packing timed too), and packed spans that are always in L1 (the
// arithmetic alone, a ceiling no engine form reaches). 128 and 256 registers. A part of that file.
#pragma once
#include "../src/quants.h"

struct InkAttn {  // one layer's inputs: T rows at positions p0 .., 24 query heads over 8 KV heads, 128 dims
  static constexpr int H = 24, HKV = 8, G = H / HKV, D = 128, NREL = 16, ext = 1024, ldb = ext + 48;
  int T, p0, win, cap;
  std::vector<float> q, r, sink, gate, bias;
  std::vector<uint16_t> k, v;
  // same: every 16 keys hold the same K and V (the ceiling form's check)
  InkAttn(int T_, int p0_, int win_, int cap_, bool same) : T(T_), p0(p0_), win(win_), cap(cap_) {
    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const auto fill = [&](std::vector<float>& a, size_t n, float scale) {
      a.resize(n);
      for (auto& x : a) x = nd(rng) * scale;
    };
    fill(q, (size_t)T * H * D, 1.0f);
    fill(r, (size_t)T * H * NREL, 0.5f);
    fill(sink, (size_t)T * H, 0.5f);
    fill(gate, (size_t)T * H * D, 1.0f);
    fill(bias, (size_t)ext * NREL, 0.5f);
    for (auto* a : {&k, &v}) {
      a->resize((size_t)HKV * cap * D);
      for (size_t i = 0; i < a->size(); ++i) {
        const size_t key = i / D % cap;
        (*a)[i] = same && key >= 16 ? (*a)[i - 16 * D] : f32_to_fp16(nd(rng));
      }
    }
  }
  int first(int pos) const { return win ? std::max(0, pos - win + 1) : 0; }
  double pairs() const {  // ((row, key, query head)s)
    double n = 0;
    for (int t = 0; t < T; ++t) n += p0 + t - first(p0 + t) + 1;
    return n * H;
  }
  // the bias as ink_attn_x's B operands: word x of row p the terms 2 p, 2 p + 1 of distance ext + 15 - x
  std::vector<uint32_t> bias_words() const {
    std::vector<uint32_t> b((size_t)(NREL / 2) * ldb, 0);
    for (int p = 0; p < NREL / 2; ++p)
      for (int d = 0; d < ext; ++d)
        b[(size_t)p * ldb + ext + 15 - d] = (uint32_t)f32_to_fp16(bias[(size_t)d * NREL + 2 * p]) |
                                            (uint32_t)f32_to_fp16(bias[(size_t)d * NREL + 2 * p + 1]) << 16;
    return b;
  }
  // the rule in double
  std::vector<double> rule() const {
    std::vector<double> o((size_t)T * H * D, 0.0);
#pragma omp parallel for
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < H; ++h) {
        const int pos = p0 + t;
        const float *qr = &q[((size_t)t * H + h) * D], *rr = &r[((size_t)t * H + h) * NREL];
        double* d = &o[((size_t)t * H + h) * D];
        std::vector<double> s;
        double mx = 0.0, sum = 0.0;  // (the zero sink logit)
        for (int u = first(pos); u <= pos; ++u) {
          const uint16_t* kr = &k[((size_t)(h / G) * cap + u % cap) * D];
          double x = 0.0, b = 0.0;
          for (int i = 0; i < D; ++i) x += (double)qr[i] * fp16_to_f32(kr[i]);
          if (pos - u < ext)
            for (int i = 0; i < NREL; ++i) b += (double)rr[i] * bias[(size_t)(pos - u) * NREL + i];
          s.push_back(x / std::sqrt((double)D) + b - sink[(size_t)t * H + h]);
          mx = std::max(mx, s.back());
        }
        sum = std::exp(-mx);
        for (int u = first(pos); u <= pos; ++u) {
          const double w = std::exp(s[u - first(pos)] - mx);
          const uint16_t* vr = &v[((size_t)(h / G) * cap + u % cap) * D];
          sum += w;
          for (int i = 0; i < D; ++i) d[i] += w * fp16_to_f32(vr[i]);
        }
        for (int i = 0; i < D; ++i) d[i] /= sum * (1.0 + std::exp(-(double)gate[((size_t)t * H + h) * D + i]));
      }
    return o;
  }
};

static bool iattn_part(ClRt& cl, bool emu) {
  const auto part = [](const char* f) { return read_file(std::string("zero/kernels/") + f) + "\n"; };
  // (the ops parts in the engine's order, zero/clrt.h KernelParts::kOps)
  std::string ops;
  for (const char* f : {"ops.cl", "gemm/tile.h.cl", "ops_attn.cl", "ops_attn_g.cl", "ops_vit.cl", "ops_flashnext.cl",
                        "ops_dflash.cl", "ops_gdn.cl", "ops_ds41.cl", "ink_conv.h.cl", "ops_inkling.cl"})
    ops += part(f);
  const std::string tile = part("gemm/tile.h.cl"), xs = tile + part("ink_attn_x.cl"), vit = tile + part("vit_x.cl");
  enum Kind { Pt, Rows, Packed, Ceiling };
  struct Form { const char* name; Kind kind; bool pf, g256; cl_kernel k; };
  const int nt = 4;  // (groups of rows a work-group: 4 rows ink_attn_pt's, 4 x 8 ink_attn_x's)
  const auto build = [&](Form& f) {
    const std::string base = f.g256 ? kBase : "-cl-std=CL3.0 -cl-mad-enable";
    if (f.kind == Pt) {  // (as Engine::ink_layer builds it on the B-series: 3 heads a sub-group, V fetched ahead)
      f.k = cl.kernel(cl.build(ops, base + sg_defs(cl) + " -DINK_LS=256 -DINK_D=128 -DINK_EXT=1024 -DIAP_NH=3" +
                                        (f.pf ? " -DIAT_PF" : "")), "ink_attn_pt");
      return;
    }
    f.k = cl.kernel(cl.build(xs, base + " -DIAX_NT=" + std::to_string(nt) + (f.pf ? " -DIAX_PF" : "") +
                                     (f.kind == Packed ? " -DIAX_PACKED" : f.kind == Ceiling ? " -DIAX_ONE" : "") +
                                     (emu ? " -DTILE_EMU" : "")), "ink_attn_x");
  };
  std::vector<Form> forms;
  const auto both = [&](const char* name, Kind kind, bool pf) {
    for (bool g : {false, true}) forms.push_back({name, kind, pf, g, nullptr});
  };
  both("ink_attn_pt (the engine)", Pt, true);
  both("XMX, 2D reads", Rows, true);
  both("  without fetching ahead", Rows, false);
  both("XMX, packed", Packed, true);
  both("  without fetching ahead", Packed, false);
  both("XMX, always in L1", Ceiling, false);
  for (Form& f : forms) build(f);
  const std::string po = "-cl-std=CL3.0 -cl-mad-enable -DVX_TM=64 -DVX_LANES=16 -DHD=128";
  cl_kernel pack = cl.kernel(cl.build(vit, po + (emu ? " -DTILE_EMU" : "")), "vit_attn_pack");

  struct Bufs { cl_mem q, r, s, g, k, v, kp, vp, b, bw, o; };
  const auto make = [&](const InkAttn& d) {
    const auto in = [&](const auto& a) { return cl.buffer(CL_MEM_READ_WRITE, a.size() * sizeof(a[0]), a.data()); };
    return Bufs{in(d.q), in(d.r), in(d.sink), in(d.gate), in(d.k), in(d.v), in(d.k), in(d.v), in(d.bias),
                in(d.bias_words()), cl.buffer(CL_MEM_READ_WRITE, d.q.size() * 4)};
  };
  const auto drop = [](Bufs& b) {
    for (cl_mem m : {b.q, b.r, b.s, b.g, b.k, b.v, b.kp, b.vp, b.b, b.bw, b.o})
      clReleaseMemObject(m);
  };
  const auto timed = [&](const Launch& x) {
    cl_event e = enqueue(cl, x);
    CL_CHECK(clFinish(cl.queue));
    const double ms = ClRt::event_ms(e);
    clReleaseEvent(e);
    return ms;
  };
  // (kp, vp, copies of the cache: their first n keys a head packed in place. An engine packs a chunk's new keys)
  const auto packing = [&](const InkAttn& d, const Bufs& b, int n) {
    set_args(pack, 0, b.kp, b.vp, d.cap);
    return timed({"pack", pack, 2, {(size_t)n / 16 * 16, (size_t)InkAttn::HKV}, {16, 1}});
  };
  const auto run = [&](const Form& f, const InkAttn& d, const Bufs& b) {
    int H = InkAttn::H, HKV = InkAttn::HKV, ext = InkAttn::ext, nrel = InkAttn::NREL, ldb = InkAttn::ldb, rw = nt;
    const bool pk = f.kind == Packed || f.kind == Ceiling;
    if (f.kind == Pt)
      set_args(f.k, 0, b.q, b.r, b.s, b.g, b.k, b.v, b.b, ext, nrel, b.o, H, HKV, d.p0, d.win, d.cap, d.T, rw);
    else
      set_args(f.k, 0, b.q, b.r, b.s, b.g, pk ? b.kp : b.k, pk ? b.vp : b.v, b.bw, ext, ldb, b.o, H, HKV, d.p0, d.win,
               d.cap, d.T);
    const int rows = f.kind == Pt ? nt : 8 * nt;
    const size_t ls = f.kind == Pt ? 16 * nt : 16 * InkAttn::G * nt;
    return timed({f.name, f.k, 1, {(size_t)HKV * ((d.T + rows - 1) / rows) * ls, 1}, {ls, 1}});
  };
  const auto read = [&](const InkAttn& d, const Bufs& b) {
    std::vector<float> o(d.q.size());
    CL_CHECK(clEnqueueReadBuffer(cl.queue, b.o, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr));
    return o;
  };

  printf("\n== Inkling 2's prompt attention: 24 query heads over 8 KV heads, 128 dims, every form with the relative "
         "bias\n");
  // the checks, against the rule in double: the first keys of a prompt, a window whose slots wrap at an odd position,
  // every key with more of them than the bias has distances, and a chunk of less than 8 rows
  struct Case { int T, p0, win, cap; };
  const Case cases[] = {{45, 0, 1024, 1088}, {45, 2221, 1024, 1088}, {37, 1203, 0, 1280}, {5, 333, 64, 128}};
  std::vector<double> worst(forms.size(), 0.0);
  for (const Case& c : cases)
    for (const bool same : {false, true}) {
      const InkAttn d(c.T, c.p0, c.win, c.cap, same);
      const std::vector<double> ref = d.rule();
      Bufs b = make(d);
      packing(d, b, c.cap);
      for (size_t i = 0; i < forms.size(); ++i) {
        if (same != (forms[i].kind == Ceiling)) continue;
        const float bad = NAN;  // (what a form leaves unwritten fails)
        CL_CHECK(clEnqueueFillBuffer(cl.queue, b.o, &bad, 4, 0, d.q.size() * 4, 0, nullptr, nullptr));
        run(forms[i], d, b);
        worst[i] = std::max(worst[i], rel_err(read(d, b), ref));
      }
      drop(b);
    }
  bool ok = true;
  const auto name = [](const Form& f) {
    char s[64];
    snprintf(s, sizeof s, "%-26s %3d registers", f.name, f.g256 ? 256 : 128);
    return std::string(s);
  };
  printf("check: the largest error of an output against the exact rule, in parts of the outputs' size\n");
  for (size_t i = 0; i < forms.size(); ++i) {
    const bool fine = worst[i] < (forms[i].kind == Pt ? 1e-3 : 1e-2);
    ok = ok && fine;
    printf("  %s  %.1e  spill %5zu B  %s\n", name(forms[i]).c_str(), worst[i], cl.spill_bytes(forms[i].k),
           fine ? "ok" : "WRONG");
  }
  if (!ok) {
    printf("a form's results are wrong here: not timed. Please report this\n");
    return false;
  }

  // the times: a 4,096-token chunk in a layer with the 1,024-key window, then the last one of a 16K prompt in a layer
  // that sees every key
  const int iters = emu ? 1 : env("PK_ITERS", 12);
  const Case sizes[] = {{4096, 4096, 1024, 5120}, {4096, 12288, 0, 16384}};
  for (const Case& c : sizes) {
    const int T = emu ? 64 : c.T;
    const InkAttn d(T, c.p0 + c.T - T, c.win, c.cap, false);
    Bufs b = make(d);
    const double pairs = d.pairs();
    printf("\n%s: %d rows%s, %.0f keys a row. GPU time, median of %d:\n",
           c.win ? "a layer with a 1,024-key window" : "a layer that sees every key, at 16K", T,
           emu ? " only (emulated)" : "", pairs / T / InkAttn::H, iters);
    std::vector<double> pk;
    const int np = std::max(16, T / 16 * 16);
    for (int it = 0; it <= iters; ++it) {  // (each packs the rows the last one left: the same work on any bytes)
      const double x = packing(d, b, np);
      if (it || emu) pk.push_back(x);
    }
    const double pack_ms = median(pk);
    for (size_t i = 0; i <= forms.size(); ++i) {  // (the engine's again at the end: the card's drift)
      const Form& f = forms[i % forms.size()];
      std::vector<double> ms;
      for (int it = 0; it <= iters; ++it) {
        const double x = run(f, d, b);
        if (it || emu) ms.push_back(x);
      }
      const double md = median(ms) + (f.kind == Packed ? pack_ms : 0.0);
      char extra[48] = "";
      if (f.kind == Packed) snprintf(extra, sizeof extra, "  (%.3f of it the packing)", pack_ms);
      printf("  %s %9.3f ms  (best %.3f)  %7.1f G pairs/s%s\n", name(f).c_str(), md,
             *std::min_element(ms.begin(), ms.end()) + md - median(ms), pairs / md / 1e6, extra);
    }
    drop(b);
  }
  return ok;
}
