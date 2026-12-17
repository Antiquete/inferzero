// bench/order_probe.cpp's second part: the same question inside recorded lists (ARC_BATCH: kernels recorded in lists of
// up to 64 and appended to the in-order immediate list). Does a list made without the in-order flag, with barriers of
// our own only where a step needs one, keep the order, and is it faster? The last lines say which, for a card's owner.
// A part of that file.
#pragma once

struct ListApi {  // (the engine's own calls: zero/clrt.h BatchFns)
  struct Desc { ze_structure_type_t stype; const void* pNext; uint32_t ordinal, flags; };
  ze_result_t(__stdcall* create)(ze_context_handle_t, ze_device_handle_t, const Desc*, ze_command_list_handle_t*);
  ze_result_t(__stdcall* close)(ze_command_list_handle_t);
  ze_result_t(__stdcall* reset)(ze_command_list_handle_t);
  ze_result_t(__stdcall* append)(ze_command_list_handle_t, uint32_t, ze_command_list_handle_t*, ze_event_handle_t,
                                 uint32_t, ze_event_handle_t*);
  bool load(ze_driver_handle_t drv) {
    void* zl = plat::dl_loaded("ze_loader.dll", "libze_loader.so.1");
    if (!zl) return false;
    create = (decltype(create))plat::dl_sym(zl, "zeCommandListCreate");
    close = (decltype(close))plat::dl_sym(zl, "zeCommandListClose");
    reset = (decltype(reset))plat::dl_sym(zl, "zeCommandListReset");
    append = (decltype(append))plat::dl_sym(zl, "zeCommandListImmediateAppendCommandListsExp");
    if (!append) {
      typedef ze_result_t(__stdcall * Ext)(ze_driver_handle_t, const char*, void**);
      auto ext = (Ext)plat::dl_sym(zl, "zeDriverGetExtensionFunctionAddress");
      void* p = nullptr;
      if (ext && ext(drv, "zeCommandListImmediateAppendCommandListsExp", &p) == 0) append = (decltype(append))p;
    }
    return create && close && reset && append;
  }
};

struct Step {
  ze_kernel_handle_t k;
  std::vector<std::pair<size_t, const void*>> args;  // (size, value)
  uint32_t groups;
  bool waits;  // (reads what an earlier launch wrote: a barrier in front, in a list without the in-order flag)
};

static void finish(ze_command_list_handle_t l) {
  const ze_result_t r = zeCommandListHostSynchronize(l, 60000000000ull);
  if (r == ZE_RESULT_SUCCESS) return;
  printf("order_probe: the GPU did not finish within 60 s, or failed (0x%x): restart the computer before "
         "more GPU work\n",
         (unsigned)r);
  fflush(stdout);
  _Exit(3);
}

struct Lists {
  ListApi api{};
  ze_context_handle_t ctx;
  ze_device_handle_t dev;
  struct Set { uint32_t flags; std::vector<ze_command_list_handle_t> l; size_t used = 0; } sets[2] = {{8, {}}, {0, {}}};

  ze_command_list_handle_t immediate(uint32_t flags) const {
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0, flags, 2, 0};
    ze_command_list_handle_t l;
    ZE_CHECK(zeCommandListCreateImmediate(ctx, dev, &qd, &l));
    return l;
  }
  ze_command_list_handle_t next(bool in_order) {
    Set& s = sets[in_order ? 0 : 1];
    if (s.used == s.l.size()) {
      ListApi::Desc d{0xfu /* ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC */, nullptr, 0, s.flags /* 8: in order */};
      ze_command_list_handle_t l;
      ZE_CHECK(api.create(ctx, dev, &d, &l));
      s.l.push_back(l);
    }
    return s.l[s.used++];
  }
  void reuse() {  // (once everything appended has run)
    for (Set& s : sets) {
      for (size_t i = 0; i < s.used; ++i) ZE_CHECK(api.reset(s.l[i]));
      s.used = 0;
    }
  }
  static void launch(ze_command_list_handle_t l, const Step& s) {
    for (size_t i = 0; i < s.args.size(); ++i)
      ZE_CHECK(zeKernelSetArgumentValue(s.k, (uint32_t)i, s.args[i].first, s.args[i].second));
    ze_group_count_t gc{s.groups, 1, 1};
    ZE_CHECK(zeCommandListAppendLaunchKernel(l, s.k, &gc, nullptr, 0, nullptr));
  }
  void send(ze_command_list_handle_t imm, ze_command_list_handle_t l) const {
    ZE_CHECK(api.close(l));
    ZE_CHECK(api.append(imm, 1, &l, nullptr, 0, nullptr));
  }
  // steps recorded in lists of 64 (a group is never cut) and run: the time from the first call to the GPU's end, us
  double run(ze_command_list_handle_t imm, const std::vector<Step>& steps, bool in_order) {
    const auto t0 = std::chrono::steady_clock::now();
    ze_command_list_handle_t l = nullptr;
    int n = 0;
    const auto flush = [&] {
      if (!l) return;
      if (!in_order) ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
      send(imm, l);
      l = nullptr, n = 0;
    };
    for (const Step& s : steps) {
      if (n >= 64 && s.waits) flush();
      if (!l) l = next(in_order);
      else if (!in_order && s.waits) ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
      launch(l, s), ++n;
    }
    flush();
    finish(imm);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    reuse();
    return us;
  }
};

// The order across lists: 60 lists of 3 launches, each launch dst = f(src) on 262,144 numbers with a constant of its
// own, so only the one right order gives the right values. Each list ends with a long launch whose result the next
// list's first launch reads, every second time through a copy on the immediate list. How many numbers are wrong.
enum class Order { InOrder, Barriers, NoClosing, None };
static size_t order_errors(Lists& L, ze_kernel_handle_t k, Order o) {
  const int kN = 262144, kLists = 60, kLong = 200;
  const bool in_order = o == Order::InOrder, bars = o == Order::Barriers || o == Order::NoClosing;
  ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
  ze_host_mem_alloc_desc_t hd{ZE_STYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
  void *a = nullptr, *b = nullptr, *h = nullptr;
  const size_t bytes = (size_t)kN * 4;
  ZE_CHECK(zeMemAllocDevice(L.ctx, &dd, bytes, 4096, L.dev, &a));
  ZE_CHECK(zeMemAllocDevice(L.ctx, &dd, bytes, 4096, L.dev, &b));
  ZE_CHECK(zeMemAllocHost(L.ctx, &hd, bytes, 4096, &h));
  uint32_t* host = (uint32_t*)h;
  for (int i = 0; i < kN; ++i) host[i] = (uint32_t)i;
  // (None: the immediate list without the flag either, and no barrier anywhere: a check that can fail must fail here)
  ze_command_list_handle_t imm = L.immediate(o == Order::None ? 0 : 2);
  ZE_CHECK(zeCommandListAppendMemoryCopy(imm, a, h, bytes, nullptr, 0, nullptr));
  finish(imm);
  ZE_CHECK(zeCommandListAppendMemoryCopy(imm, b, h, bytes, nullptr, 0, nullptr));
  finish(imm);
  uint32_t mul = 1, sum = 0;  // (the right value of number i: i * mul + sum)
  void* cur = a;
  void* other = b;
  for (int j = 0; j < kLists; ++j) {
    ze_command_list_handle_t l = L.next(in_order);
    for (int s = 0; s < 3; ++s) {
      const int reps = s == 2 ? kLong : 1;
      const uint32_t add = (uint32_t)(3 * j + s) * 2 + 1;
      if (s && bars) ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
      const Step st{k, {{sizeof(void*), &cur}, {sizeof(void*), &other}, {4, &add}, {4, &reps}}, kN / 256, true};
      Lists::launch(l, st);
      for (int r = 0; r < reps; ++r) mul *= 3, sum = sum * 3 + add;
      std::swap(cur, other);
    }
    if (o == Order::Barriers) ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
    L.send(imm, l);
    if (j % 2) {
      ZE_CHECK(zeCommandListAppendMemoryCopy(imm, other, cur, bytes, nullptr, 0, nullptr));
      std::swap(cur, other);
    }
  }
  finish(imm);
  ZE_CHECK(zeCommandListAppendMemoryCopy(imm, h, cur, bytes, nullptr, 0, nullptr));
  finish(imm);
  size_t wrong = 0;
  for (int i = 0; i < kN; ++i) wrong += host[i] != (uint32_t)i * mul + sum;
  L.reuse();
  zeCommandListDestroy(imm);
  for (void* p : {a, b, h}) zeMemFree(L.ctx, p);
  return wrong;
}

// norm: order_probe.cpp's normk, mix: its mixk. Returns false when the order check failed
static bool lists_part(ze_driver_handle_t drv, ze_context_handle_t ctx, ze_device_handle_t dev, ze_kernel_handle_t norm,
                       ze_kernel_handle_t mix, int E) {
  printf("\n== recorded lists of 64 launches (ARC_BATCH), appended to the in-order immediate list\n");
  Lists L;
  L.ctx = ctx, L.dev = dev;
  if (!L.api.load(drv)) {
    printf("this driver cannot append recorded lists: ARC_BATCH does nothing here, so neither would groups in them\n");
    return true;
  }
  // ---- the order
  const struct { const char* name; Order o; } orders[] = {
      {"lists in order (today)", Order::InOrder},
      {"no flag, barriers, one at each list's end", Order::Barriers},
      {"the same without the one at the end", Order::NoClosing},
      {"no flag, no barrier at all (must go wrong)", Order::None}};
  size_t bad[4] = {};
  for (int i = 0; i < 4; ++i) {
    for (int rep = 0; rep < 5; ++rep) bad[i] += order_errors(L, mix, orders[i].o) != 0;
    printf("order, %-43s %d of 5 runs wrong\n", orders[i].name, (int)bad[i]);
  }
  // ---- the times
  const int kSlots = 16, kMost = 2048;
  ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
  const size_t row = (size_t)E * 4, slot = row * kMost;
  void *x = nullptr, *o = nullptr;
  ZE_CHECK(zeMemAllocDevice(ctx, &dd, slot, 4096, dev, &x));
  ZE_CHECK(zeMemAllocDevice(ctx, &dd, slot * kSlots, 4096, dev, &o));
  std::vector<void*> outs;
  for (int i = 0; i < kSlots; ++i) outs.push_back((char*)o + i * slot);
  ze_command_list_handle_t imm = L.immediate(2);
  const auto step = [&](int i, uint32_t groups, bool waits) {
    return Step{norm, {{sizeof(void*), &x}, {sizeof(void*), &outs[i % kSlots]}, {4, &E}}, groups, waits};
  };
  // every: a barrier every so many launches (1: every launch waits)
  const auto same = [&](int n, uint32_t groups, int every) {
    std::vector<Step> v;
    for (int i = 0; i < n; ++i) v.push_back(step(i, groups, i % every == 0));
    return v;
  };
  struct Way { std::string name; std::vector<Step> steps; bool in_order; double best = 1e30; };
  const auto measure = [&](std::vector<Way>& ways, int reps) {  // (in turns, the first round not counted)
    for (int r = 0; r <= reps; ++r)
      for (Way& w : ways) {
        const double us = L.run(imm, w.steps, w.in_order);
        if (r) w.best = std::min(w.best, us);
      }
  };
  const auto table = [&](const char* what, int n, uint32_t groups) {
    std::vector<Way> ways;
    ways.push_back({"in order", same(n, groups, 1), true});
    for (int e : {1, 2, 4, 8})
      ways.push_back({e == 1 ? "a barrier before each" : "a barrier every " + std::to_string(e), same(n, groups, e),
                      false});
    measure(ways, 5);
    for (const Way& w : ways) printf("%s, %-24s %7.2f us a launch\n", what, w.name.c_str(), w.best / n);
  };
  table("small launches", 2048, 1);
  uint32_t big = 32;
  double big_us = 0;
  for (;; big *= 2) {  // (a launch of 25 us or more, up to the buffer)
    L.run(imm, same(128, big, 1), true);
    big_us = L.run(imm, same(128, big, 1), true) / 128;
    if (big_us >= 25.0 || big * 2 > (uint32_t)kMost) break;
  }
  printf("(the long launches: %u work-groups, %.1f us each in order)\n", big, big_us);
  table("long launches", 256, big);
  // a layer as a model's token has it: 3 long launches and 21 small ones, 6 of these a group that could run side
  // by side
  const int layers = 80, per = 24, grp = 6;
  const auto layer = [&](bool groups) {
    std::vector<Step> v;
    for (int l = 0; l < layers; ++l)
      for (int i = 0; i < per; ++i)
        v.push_back(step(i, i >= grp && i % 5 == 0 ? big : 1, !groups || i == 0 || i >= grp));
    return v;
  };
  int longs = 0;
  for (int i = grp; i < per; ++i) longs += i % 5 == 0;
  std::vector<Way> ways;
  ways.push_back({"in order (today)", layer(false), true});
  ways.push_back({"a barrier before each", layer(false), false});
  ways.push_back({"the same, none inside the group", layer(true), false});
  measure(ways, 7);
  printf("a layer of %d launches (%d long, a group of %d small ones):\n", per, longs, grp);
  for (const Way& w : ways) printf("  %-32s %8.1f us a layer\n", w.name.c_str(), w.best / layers);
  for (void* p : {x, o}) zeMemFree(ctx, p);
  zeCommandListDestroy(imm);
  for (auto& s : L.sets)
    for (auto l : s.l) zeCommandListDestroy(l);

  // ---- what it means
  const double in = ways[0].best, cost = (ways[1].best / in - 1) * 100, gain = (in / ways[2].best - 1) * 100;
  const double barriers = (ways[1].best - in) / layers, saved = (ways[1].best - ways[2].best) / layers;
  printf("\nour barriers against the in-order flag: %+.1f us a layer (%+.1f %%); the group saves %.1f us of it\n",
         barriers, cost, saved);
  const bool ok = !bad[0] && !bad[1];
  if (!ok)
    printf("RESULT: STOP, the order is not kept (the first two order lines must say 0 of 5)\n");
  else if (gain >= 1.0)
    printf("RESULT: GO, groups inside recorded lists are %.1f %% faster a layer than today's lists\n", gain);
  else
    printf("RESULT: STOP, groups inside recorded lists bring %+.1f %% a layer: not worth it on this card\n", gain);
  if (!bad[3]) printf("(the order check never went wrong without barriers either: it proves little on this card)\n");
  return ok;
}
