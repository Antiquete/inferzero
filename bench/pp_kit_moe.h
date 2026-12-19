// bench/pp_kit.cpp's second part: a prompt chunk's experts on 16-lane XMX, gemm.cl's
// tile (the engine's) against the same tile with fewer instructions around its DPAS, and against work-group tiles
// whose sub-groups share their operands through local memory (bench/pp_kit_moe_wg.cl, 2026-12-18). A part of that
// file. Each line has its share of the XMX peak (EUs x clock x 512 int8 operations, 256 on 8-lane XMX, or
// PK_PEAK=TOPS) and the operand bytes the form's tiles fetch, by a model (each tile's activation rows and weight
// columns once). On 8-lane XMX (Alchemist, the Arc 140T; or PK_EMU=1 PK_SG8=1): the DP4a tile (the engine's there),
// gemm_x8.cl's tile (ARC_MOE_X8) and the work-group tile A8 (bench/pp_kit_moe_wg8.cl), gate and down.
#pragma once

// the slots of each expert in one layer of an 8,192-token chunk of Qwen4 35B-A3B (layer 25, the middle one of its 40 by
// its largest expert; 248 of 256 experts chosen), largest first
static const int kSlots[] = {
    2998, 2471, 2051, 1952, 1753, 1681, 1642, 1629, 1351, 1070, 1043, 990, 977, 907, 874, 849, 844, 838, 802, 799,
    795, 765, 758, 756, 734, 719, 675, 658, 650, 604, 593, 590, 576, 558, 547, 520, 517, 498, 493, 490, 483, 462,
    449, 433, 426, 412, 411, 411, 405, 392, 390, 378, 378, 376, 372, 343, 338, 332, 327, 313, 312, 311, 311, 309,
    307, 300, 299, 296, 287, 284, 279, 273, 262, 258, 256, 243, 240, 236, 234, 230, 230, 228, 222, 218, 214, 212,
    210, 210, 201, 200, 197, 196, 188, 187, 183, 174, 170, 169, 169, 161, 160, 158, 157, 153, 151, 151, 150, 149,
    146, 144, 140, 140, 140, 137, 136, 135, 133, 131, 131, 129, 119, 118, 115, 114, 113, 110, 110, 109, 107, 106,
    104, 103, 100, 99, 97, 95, 95, 95, 90, 89, 89, 86, 83, 82, 79, 78, 78, 77, 77, 76, 71, 70, 68, 66, 61, 61, 60,
    59, 56, 55, 53, 51, 49, 49, 48, 46, 45, 45, 45, 45, 45, 43, 41, 40, 40, 40, 40, 39, 37, 36, 36, 36, 35, 34, 34,
    34, 33, 32, 30, 29, 28, 26, 26, 25, 24, 24, 24, 23, 21, 21, 21, 19, 18, 18, 18, 17, 16, 16, 16, 14, 13, 12, 12,
    12, 12, 11, 8, 8, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1
};

// (Wider tiles, 32 / 64 slots a weight read, were timed here until 2026-12-18: 2x / 4x the time on a Pro B60, #121)
static bool moe_part(ClRt& cl, bool emu, bool sg8) {
  // one of the engine's groups of 64 experts: every 4th of the list, in a mixed order
  const int G = 64, F = 512, E = 2048, M = 8192;  // (gate / up 2,048 -> 512, down 512 -> 2,048)
  std::mt19937 rng(11);
  std::vector<int> cnt(G, 0), off(G + 1, 0), tiles, tstart(G + 1, 0);
  for (size_t i = 0; i < sizeof(kSlots) / sizeof(int); i += 4) cnt[i / 4] = kSlots[i];
  std::shuffle(cnt.begin(), cnt.end(), rng);
  for (int e = 0; e < G; ++e) {
    off[e + 1] = off[e] + cnt[e];
    tstart[e] = (int)(tiles.size() / 3);
    for (int i = 0; i < cnt[e]; i += 16) tiles.insert(tiles.end(), {e, off[e] + i, std::min(16, cnt[e] - i)});
  }
  const int slots = off[G], nt = (int)(tiles.size() / 3);
  // (a tile may start at the last slot: 16 rows more, so that no read passes the end)
  const int MS = (slots + 15) / 16 * 16 + 16;
  tstart[G] = nt;
  tiles.insert(tiles.begin(), nt);  // (moe_scan's list: the count, then the tiles)
  // (the work-group form A's tiles: 64 slots)
  std::vector<int> tiles64, tstart64(G + 1, 0);
  for (int e = 0; e < G; ++e) {
    tstart64[e] = (int)(tiles64.size() / 3);
    for (int i = 0; i < cnt[e]; i += 64) tiles64.insert(tiles64.end(), {e, off[e] + i, std::min(64, cnt[e] - i)});
  }
  const int nt64 = (int)(tiles64.size() / 3);
  tstart64[G] = nt64;
  tiles64.insert(tiles64.begin(), nt64);
  std::vector<int> rowmap(slots);
  for (int e = 0; e < G; ++e) {  // (an expert's tokens in order, spread over the chunk)
    std::vector<int> t(M);
    for (int i = 0; i < M; ++i) t[i] = i;
    std::shuffle(t.begin(), t.end(), rng);
    std::sort(t.begin(), t.begin() + cnt[e]);
    std::copy(t.begin(), t.begin() + cnt[e], rowmap.begin() + off[e]);
  }
  // the weights and rows of three checks; the first is the one timed. A matrix has as many values in either shape
  enum Data { Plain, BigScales, Worst };  // (scales to 63; to 127 and -127; to 127 over values of 64 to 127)
  const size_t nw = (size_t)G * F * E, na = std::max((size_t)M * E, (size_t)MS * F);
  std::vector<float> asc(na / 32), rs(slots), esc(G);
  for (auto& v : asc) v = 0.01f + (float)(rng() % 1000) * 4e-5f;
  for (auto& v : rs) v = 0.01f + (float)(rng() % 1000) * 4e-4f;
  for (auto& v : esc) v = 0.005f + (float)(rng() % 1000) * 2e-5f;
  cl_mem bwq[3], bwh[3], baq[3];
  for (int d : {Plain, BigScales, Worst}) {
    std::vector<uint32_t> wq(nw / 4), wh(nw / 256 * 10, 0);
    std::vector<int8_t> aq(na);
    for (auto& v : wq) v = d == Worst ? (rng() & 0x3F3F3F3Fu) + 0x40404040u : rng();
    for (auto& v : aq) v = (int8_t)(d == Worst ? 64 + (int)(rng() % 64) : (int)(rng() % 255) - 127);
    std::uniform_real_distribution<float> ud(0.0005f, 0.002f);
    for (size_t b = 0; b < wh.size(); b += 160)
      for (int l = 0; l < 16; ++l) {
        const float dsb = ud(rng);
        memcpy(&wh[b + l], &dsb, 4);
        for (int f = 2; f < 6; ++f)
          for (int h = 0; h < 4; ++h) {
            const int sc = d == Plain ? (int)(rng() % 64) : (int)(rng() % 255) - 127;
            wh[b + f * 16 + l] |= (uint32_t)(uint8_t)(int8_t)sc << (8 * h);
          }
      }
    bwq[d] = cl.buffer(CL_MEM_READ_ONLY, wq.size() * 4, wq.data());
    bwh[d] = cl.buffer(CL_MEM_READ_ONLY, wh.size() * 4, wh.data());
    baq[d] = cl.buffer(CL_MEM_READ_ONLY, aq.size(), aq.data());
  }
  cl_mem basc = cl.buffer(CL_MEM_READ_ONLY, asc.size() * 4, asc.data());
  cl_mem brow = cl.buffer(CL_MEM_READ_ONLY, rowmap.size() * 4, rowmap.data());
  cl_mem brs = cl.buffer(CL_MEM_READ_ONLY, rs.size() * 4, rs.data());
  cl_mem besc = cl.buffer(CL_MEM_READ_ONLY, esc.size() * 4, esc.data());
  cl_mem bt = cl.buffer(CL_MEM_READ_ONLY, tiles.size() * 4, tiles.data());
  cl_mem bts = cl.buffer(CL_MEM_READ_ONLY, tstart.size() * 4, tstart.data());
  cl_mem bt64 = cl.buffer(CL_MEM_READ_ONLY, tiles64.size() * 4, tiles64.data());
  cl_mem bts64 = cl.buffer(CL_MEM_READ_ONLY, tstart64.size() * 4, tstart64.data());
  cl_mem bnone = cl.buffer(CL_MEM_READ_WRITE, 64);
  cl_mem bsq = cl.buffer(CL_MEM_READ_WRITE, (size_t)MS * E), bss = cl.buffer(CL_MEM_READ_WRITE, (size_t)MS * E / 8);
  cl_mem bc = cl.buffer(CL_MEM_READ_WRITE, (size_t)slots * E * 4);

  enum Pass { Gate, UpSitu, Down };
  enum Form { Today, Fewer, Rows2D, Ahead };
  const char* pass_name[] = {"gate", "up, situ", "down"};
  const char* form_name[] = {"today's tile", "a + b", "b + c", "a + b ahead"};
  char ext[16384] = {};
  clGetDeviceInfo(cl.device, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, nullptr);
  const bool has2d = emu || strstr(ext, "cl_intel_subgroup_2d_block_io");
  auto build = [&](int qt, Pass p, Form f, bool grf256, bool dp4a = false) {
    const std::string o = std::string(grf256 ? kBase : "-cl-std=CL3.0 -cl-mad-enable") + " -DACT32 -DMOE_TILES" +
                          (dp4a ? "" : " -DXMX -DTP=8") + " -DNO_SG8 -DQTYPE=" + std::to_string(qt) +
                          (p == UpSitu ? " -DMOE_SITU -DSITU_B=4.0f -DSITU_LB=25.0f" : "") +
                          (f == Fewer   ? " -DTILE_RD64 -DTILE_FSC"
                           : f == Ahead ? " -DTILE_RD64 -DTILE_FSC -DTILE_AHEAD"
                           : f == Rows2D ? " -DTILE_2D -DTILE_FSC"
                                         : "") +
                          (emu && !dp4a ? " -DTILE_EMU" : "");
    const std::string front = emu ? read_file("zero/kernels/gemm/tile.h.cl") : std::string();
    return cl.kernel(cl.build(front + read_file("zero/kernels/gemm.cl"), o), "gemm");
  };
  // (the work-group forms, bench/pp_kit_moe_wg.cl: A 4 x 2 sub-groups, 64 slots x 64 columns; B 1 x 8, 16 x 128;
  //  and A's two measures, without loads and the DPAS alone)
  struct Wg { const char* name; int wm, wn, cs; const char* extra; bool measure; };
  // (and P2, 2026-12-19: A and B with the next chunk's loads in registers during this chunk's DPAS, -DWG_STAGE)
  const Wg wgs[] = {{"A: 64 x 64", 4, 2, 2, "", false}, {"B: 16 x 128", 1, 8, 1, "", false},
                    {"A staged", 4, 2, 2, " -DWG_STAGE", false}, {"B staged", 1, 8, 1, " -DWG_STAGE", false},
                    {"A, no loads", 4, 2, 2, " -DWG_NOLOAD", true},
                    {"A, DPAS only", 4, 2, 2, " -DWG_NOLOAD -DWG_NOPOST", true}};
  // (8 lanes: A8, 4 x 4 sub-groups of 8 lanes, 64 slots x 64 columns, and its measures)
  const Wg wgs8[] = {{"A8: 64 x 64", 4, 4, 1, "", false}, {"A8 staged", 4, 4, 1, " -DWG_STAGE", false},
                     {"A8, no loads", 4, 4, 1, " -DWG_NOLOAD", true},
                     {"A8, DPAS only", 4, 4, 1, " -DWG_NOLOAD -DWG_NOPOST", true}};
  const std::string wg_src = sg8 ? read_file("bench/pp_kit_moe_wg8.cl")
                                 : read_file("zero/kernels/gemm/tile.h.cl") + read_file("bench/pp_kit_moe_wg.cl");
  auto wg_build = [&](int qt, const Wg& w, bool grf256) {
    const std::string o = std::string(grf256 ? kBase : "-cl-std=CL3.0 -cl-mad-enable") + " -DQTYPE=" +
                          std::to_string(qt) + " -DWM=" + std::to_string(w.wm) + " -DWN=" + std::to_string(w.wn) +
                          " -DCS=" + std::to_string(w.cs) + w.extra + (emu ? (sg8 ? " -DX8_EMU" : " -DTILE_EMU") : "");
    return cl.kernel(cl.build(wg_src, o), sg8 ? "moe_wg8" : "moe_wg");
  };
  auto wg_launch = [&](cl_kernel k, const Wg& w, Pass p, int d) {
    const bool dn = p == Down, big = w.wm > 1;
    const int N = dn ? E : F, K = dn ? F : E, nl = (sg8 ? 8 : 16) * w.wm * w.wn;
    set_args(k, 0, bwq[d], bwh[d], baq[d], basc, bc, dn ? MS : M, N, K, N, 0, big ? bt64 : bt, big ? bts64 : bts, 0, G,
             brow, dn ? 0 : 1, brs, dn ? 1 : 0);
    const size_t gx = (size_t)N / (16 * w.wn * w.cs) * nl, gy = big ? nt64 : nt;
    return Launch{"moe_wg", k, 2, {gx, gy}, {(size_t)nl, 1}};
  };
  // (the peak: EUs x clock x 512 int8 operations a clock, the B-series' XMX; PK_PEAK=TOPS for a measured one)
  cl_uint eus = 0, mhz = 0;
  clGetDeviceInfo(cl.device, 0x1002 /* CL_DEVICE_MAX_COMPUTE_UNITS */, sizeof eus, &eus, nullptr);
  clGetDeviceInfo(cl.device, 0x100C /* CL_DEVICE_MAX_CLOCK_FREQUENCY */, sizeof mhz, &mhz, nullptr);
  const int per_clk = sg8 ? 256 : 512;
  const double peak = env("PK_PEAK", 0) > 0 ? (double)env("PK_PEAK", 0) : (double)eus * mhz * 1e6 * per_clk / 1e12;
  // (the operand bytes a form's tiles fetch, by the model: per tile of ts slots and nc columns, ts K + nc K bytes)
  auto bytes = [&](int ntiles, int ts, int nc, int N, int K) {
    return (double)ntiles * (N / nc) * ((double)ts + nc) * K;
  };
  printf("\n  peak %s%.0f TOPS (%u EUs x %u MHz x %d%s); tiles of 16 slots %d, of 64 slots %d\n",
         env("PK_PEAK", 0) > 0 ? "(PK_PEAK) " : "", peak, eus, mhz, per_clk, env("PK_PEAK", 0) > 0 ? ", not used" : "",
         nt, nt64);
  // (8 lanes: gemm_x8.cl's tile, ARC_MOE_X8's; the engine's default there is the DP4a tile)
  auto x8_build = [&](int qt, bool grf256, bool ahead = false) {
    const std::string o = std::string(grf256 ? kBase : "-cl-std=CL3.0 -cl-mad-enable") +
                          " -DACT32 -DMOE_TILES -DQTYPE=" + std::to_string(qt) + (emu ? " -DX8_EMU" : "") +
                          (ahead ? " -DX8_AHEAD" : "");
    return cl.kernel(cl.build(read_file("zero/kernels/gemm_x8.cl"), o), "gemm_x8");
  };
  cl_program pc = cl.build(read_file("bench/pp_kit_moe.cl"), "-cl-std=CL3.0");
  cl_kernel krow = cl.kernel(pc, "moe_rows"), ksc = cl.kernel(pc, "moe_rows_sc");
  // (the copy into slot order, gate / up's rows only: the down's lie so already)
  auto copy = [&](int d) {
    set_args(krow, 0, baq[d], bsq, brow, E, slots);
    set_args(ksc, 0, basc, bss, brow, M, MS, slots);
    return std::vector<Launch>{{"rows", krow, 1, {(size_t)MS * 16, 1}, {16, 1}},
                               {"scales", ksc, 2, {(size_t)MS, (size_t)E / 32}, {16, 1}}};
  };
  auto launch = [&](cl_kernel k, Pass p, Form f, int d) {
    const bool dn = p == Down, sorted = !dn && f == Rows2D;
    const int N = dn ? E : F, K = dn ? F : E;
    set_args(k, 0, bwq[d], bwh[d], sorted ? bsq : baq[d], sorted ? bss : basc, bnone, bc, dn || sorted ? MS : M, N, K,
             N, p == UpSitu ? 2 : 0, bt, bts, 0, G, brow, dn || sorted ? 0 : 1, brs, dn ? 1 : 0);
    if (p == UpSitu) set_args(k, 19, besc);
    const size_t ny = std::max<size_t>(64, (size_t)M * 8 / 16 / 4 + G);  // (expert.h moe_gemm's)
    return Launch{"moe", k, 2, {(size_t)N, ny}, {16, 1}};
  };
  auto output = [&](cl_kernel k, Pass p, Form f, int d) {
    const size_t cb = (size_t)slots * (p == Down ? E : F) * 4;
    const float fill = p == UpSitu ? 0.75f : NAN;  // (the up pass reads the gate there)
    CL_CHECK(clEnqueueFillBuffer(cl.queue, bc, &fill, 4, 0, cb, 0, nullptr, nullptr));
    if (f == Rows2D && p != Down)
      for (const Launch& x : copy(d)) clReleaseEvent(enqueue(cl, x));
    clReleaseEvent(enqueue(cl, launch(k, p, f, d)));
    std::vector<float> out(cb / 4);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bc, CL_TRUE, 0, cb, out.data(), 0, nullptr, nullptr));
    return out;
  };
  // (values that differ, as bits)
  auto differ = [](const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += memcmp(&a[i], &b[i], 4) != 0;
    return n;
  };
  const int iters = emu ? 1 : env("PK_ITERS", 12), reps = emu ? 1 : 8;
  auto timed = [&](const std::vector<Launch>& xs) {  // (median and best GPU ms of the launches together)
    std::vector<double> ms;
    for (int it = 0; it < iters; ++it) {
      std::vector<cl_event> ev;
      for (int r = 0; r < reps; ++r)  // (in a row, as a prompt keeps the GPU busy)
        for (const Launch& x : xs) ev.push_back(enqueue(cl, x));
      CL_CHECK(clFinish(cl.queue));
      double t = 0;
      for (cl_event e : ev) {
        t += ClRt::event_ms(e);
        clReleaseEvent(e);
      }
      ms.push_back(t / reps);
    }
    return std::make_pair(median(ms), *std::min_element(ms.begin(), ms.end()));
  };

  printf("\n== expert tiles: 64 experts, %d slots of an 8,192-token chunk; each form against DP4a's results\n"
         "  a: a slot's 64 bytes in one read, not two; b: the weight scale multiplied in f32; c: 8 slots in one 2D\n"
         "  read; ahead: a + b with the next step's rows read before this step's DPAS (P1); staged: the work-group\n"
         "  forms' next chunk loaded into registers during this chunk's DPAS (P2).\n"
         "  c needs the gate's and up's rows in slot order: the time of that copy is in the line, and one copy would\n"
         "  serve both\n", slots);
  if (!has2d) printf("  (no 2D block reads on this GPU: c left out)\n");
  bool ok = true;
  for (int qt : {101, 100})
    for (Pass p : {Gate, UpSitu, Down}) {
      if (p == UpSitu && qt == 101) continue;  // (the slowest pass, in the slower layout alone)
      printf("%s, int8 with a scale per %d (%s):\n", pass_name[p], qt == 101 ? 32 : 16,
             qt == 101 ? "IQ3_S, IQ4_XS" : "IQ2_S, IQ2_XS, IQ1_S, Q6_K, Q3_K, Q2_K");
      if (sg8 && p == UpSitu) continue;
      const std::vector<float> ref = output(build(qt, p, Today, true, true), p, Today, Plain);  // (on DP4a)
      if (sg8) {  // (8 lanes: the DP4a tile, gemm_x8's, then the work-group forms below)
        const int N = p == Down ? E : F, K = p == Down ? F : E;
        const double gb = bytes(nt, 16, 16, N, K) / 1e9;
        for (int x8 : {0, 1, 2, 0})  // (2: gemm_x8 with the rows a step ahead; the DP4a tile again: the drift)
          for (bool g256 : {false, true}) {
            cl_kernel k = x8 ? x8_build(qt, g256, x8 == 2) : build(qt, p, Today, g256, true);
            const size_t bad = differ(output(k, p, Today, Plain), ref);
            ok = ok && !bad;
            const auto t = timed({launch(k, p, Today, Plain)});
            const double tops = 2.0 * slots * F * E / t.first / 1e9;
            printf("  %-12s %3d registers %7.3f ms  (best %.3f)  %5.1f TOPS %4.1f %%  %5.2f GB  spill %zu B  %s\n",
                   x8 == 2 ? "x8 ahead" : x8 ? "gemm_x8" : "DP4a tile", g256 ? 256 : 128, t.first, t.second, tops,
                   100 * tops / peak, gb, cl.spill_bytes(k), bad ? "DIFFERENT" : "same bits");
          }
      }
      cl_kernel k0 = sg8 ? nullptr : build(qt, p, Today, true);
      struct Row { Form f; bool g256; };
      std::vector<Row> rows = {{Today, true}, {Today, false}, {Fewer, true}, {Fewer, false}, {Ahead, true},
                               {Ahead, false}};
      if (sg8) rows.clear();
      if (!sg8 && has2d && p != UpSitu) rows.insert(rows.end(), {{Rows2D, true}, {Rows2D, false}});
      if (!sg8) rows.push_back({Today, false});  // (again: the card's drift)
      for (const Row& r : rows) {
        cl_kernel k = build(qt, p, r.f, r.g256);
        const size_t bad = differ(output(k, p, r.f, Plain), ref);
        ok = ok && !bad;
        std::vector<Launch> xs{launch(k, p, r.f, Plain)};
        double copy_ms = 0.0;
        if (r.f == Rows2D && p != Down) {
          copy_ms = timed(copy(Plain)).first;
          const std::vector<Launch> c = copy(Plain);
          xs.insert(xs.begin(), c.begin(), c.end());
        }
        const auto t = timed(xs);
        const double tops = 2.0 * slots * F * E / t.first / 1e9;
        const double gb = bytes(nt, 16, 16, p == Down ? E : F, p == Down ? F : E) / 1e9;
        printf("  %-12s %3d registers %7.3f ms  (best %.3f)  %5.1f TOPS %4.1f %%  %5.2f GB  spill %zu B  %s",
               form_name[r.f], r.g256 ? 256 : 128, t.first, t.second, tops, 100 * tops / peak, gb, cl.spill_bytes(k),
               bad ? "DIFFERENT" : "same bits");
        if (copy_ms > 0.0) printf("  (the copy alone %.3f ms)", copy_ms);
        printf("\n");
      }
      // the work-group forms (gate and down: the up pass's situ is not in them)
      const std::vector<Wg> wl = sg8 ? std::vector<Wg>(std::begin(wgs8), std::end(wgs8))
                                     : std::vector<Wg>(std::begin(wgs), std::end(wgs));
      for (const Wg& w : wl) {
        if (p == UpSitu) break;
        for (bool g256 : {false, true}) {
          cl_kernel k = wg_build(qt, w, g256);
          const size_t cb = (size_t)slots * (p == Down ? E : F) * 4;
          const float nan = NAN;
          CL_CHECK(clEnqueueFillBuffer(cl.queue, bc, &nan, 4, 0, cb, 0, nullptr, nullptr));
          clReleaseEvent(enqueue(cl, wg_launch(k, w, p, Plain)));
          std::vector<float> out(cb / 4);
          CL_CHECK(clEnqueueReadBuffer(cl.queue, bc, CL_TRUE, 0, cb, out.data(), 0, nullptr, nullptr));
          const size_t bad = differ(out, ref);
          ok = ok && (w.measure || !bad);
          const auto t = timed({wg_launch(k, w, p, Plain)});
          const double tops = 2.0 * slots * F * E / t.first / 1e9;
          const int N = p == Down ? E : F, K = p == Down ? F : E;
          const double gb = bytes(w.wm > 1 ? nt64 : nt, 16 * w.wm, 16 * w.wn * w.cs, N, K) / 1e9;
          printf("  %-12s %3d registers %7.3f ms  (best %.3f)  %5.1f TOPS %4.1f %%  %5.2f GB  spill %zu B  %s\n",
                 w.name, g256 ? 256 : 128, t.first, t.second, tops, 100 * tops / peak, gb, cl.spill_bytes(k),
                 w.measure ? "(a measure)" : bad ? "DIFFERENT" : "same bits");
        }
      }
      // b's equality: layout 101 always; layout 100 while |16 values' sum x scale| <= 2^24 (gemm.cl, TILE_FSC)
      if (sg8) continue;  // (the lean tile's own checks: 16 lanes)
      cl_kernel kb = build(qt, p, Fewer, true);
      for (int d : {BigScales, Worst}) {
        const std::vector<float> a = output(k0, p, Today, d), b = output(kb, p, Fewer, d);
        const size_t bad = differ(a, b);
        const bool may = qt == 100 && d == Worst;
        ok = ok && (!bad || may);
        printf("  a + b, scales to 127%s: %zu of %zu values differ%s\n",
               d == Worst ? ", every value 64 to 127" : "", bad, a.size(),
               !bad ? "" : may ? " (expected: past f32's exact integers; only Q2_K could get there)" : "  WRONG");
      }
    }
  if (!ok) printf("a form's results differ from the DP4a tile's: please report this\n");
  for (int d : {Plain, BigScales, Worst})
    for (cl_mem m : {bwq[d], bwh[d], baq[d]}) clReleaseMemObject(m);
  for (cl_mem m : {basc, brow, brs, besc, bt, bts, bt64, bts64, bnone, bsq, bss, bc}) clReleaseMemObject(m);
  return ok;
}
