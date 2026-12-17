// Do independent small launches overlap? (2026-12-14, skipzx-lab) N launches of a one-work-group norm-like kernel,
// each on a row of its own, nothing shared, appended to the in-order immediate list (as the engine does), to a list
// without the in-order flag, each launch waiting on the previous one's event (both lists), to that list with a
// barrier every 1, 2, 3 or 8 launches, and as one launch of N
// work-groups (the ceiling). The same work each way; the best of 5. Then the same inside recorded lists, with a check
// of the order and a last line that says what it means for this card (order_probe_lists.h).
//   Windows:  .\bin\order_probe.exe [N=2000] [work-groups a launch=1]
//   Linux:    bin/order_probe [N=2000] [work-groups a launch=1]
// (ZE_AFFINITY_MASK=N picks the GPU; a 2,000-launch run needs no model and no file)
#include "../src/clrt.h"
#include "../zero/ze_min.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include "order_probe_lists.h"

static const char* kSrc = R"CLC(
__kernel void normk(__global const float* x, __global float* out, int E) {
  __local float red[256];
  const int t = get_group_id(0), l = get_local_id(0);
  __global const float* a = x + (size_t)t * E;
  float ss = 0.0f;
  for (int i = l; i < E; i += 256) ss += a[i] * a[i];
  red[l] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1) { if (l < s) red[l] += red[l + s]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = rsqrt(red[0] / E + 1e-6f);
  for (int i = l; i < E; i += 256) out[(size_t)t * E + i] = a[i] * r;
  barrier(CLK_GLOBAL_MEM_FENCE);
  float q = 0.0f;
  for (int i = l; i < E; i += 256) q += fabs(out[(size_t)t * E + i]);
  red[l] = q;
}
__kernel void mixk(__global const uint* src, __global uint* dst, uint add, int reps) {
  const int i = get_global_id(0);
  uint v = src[i];
  for (int r = 0; r < reps; ++r) v = v * 3 + add;
  dst[i] = v;
}
)CLC";

int main(int argc, char** argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 2000, W = argc > 2 ? atoi(argv[2]) : 1, E = 2304;
  if (N < 1 || W < 1) {  // (--help, or a word where a number goes)
    const bool help = argc > 1 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"));
    fprintf(help ? stdout : stderr, "usage: order_probe [launches=2000] [work-groups a launch=1]\n"
            "Tests whether small launches may run side by side on the GPU, and whether that is faster.\n"
            "No model needed.\n"
            "It takes the first Intel GPU; ZE_AFFINITY_MASK=N takes another.\n");
    return help ? 0 : 1;
  }
  ClRt cl;
  if (!cl.init(false)) return 1;
  cl_program prog = cl.build(kSrc, "-cl-std=CL3.0");
  size_t bn = 0;
  clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof(bn), &bn, nullptr);
  std::vector<uint8_t> bin(bn);
  uint8_t* bp = bin.data();
  clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(bp), &bp, nullptr);
  if (!ze_load()) return 1;
  ZE_CHECK(zeInit(1));
  // (the GPU the kernels were compiled for: OpenCL and Level Zero can list an iGPU and a card in another order)
  cl_uint want = 0;
  clGetDeviceInfo(cl.device, 0x4251 /* CL_DEVICE_ID_INTEL */, sizeof want, &want, nullptr);
  uint32_t nd = 8;
  ze_driver_handle_t drvs[8], drv = nullptr;
  ZE_CHECK(zeDriverGet(&nd, drvs));
  ze_device_handle_t dev = nullptr;
  ze_device_properties_t dp{};
  for (uint32_t d = 0; d < nd && !dev; ++d) {
    uint32_t ndev = 16;
    ze_device_handle_t devs[16];
    if (zeDeviceGet(drvs[d], &ndev, devs) != ZE_RESULT_SUCCESS) continue;
    for (uint32_t i = 0; i < ndev && !dev; ++i) {
      dp = {};
      dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
      ZE_CHECK(zeDeviceGetProperties(devs[i], &dp));
      if (dp.deviceId == want) drv = drvs[d], dev = devs[i];
    }
  }
  if (!dev) {
    printf("order_probe: Level Zero does not show the GPU that OpenCL uses (%s)\n", cl.device_id.c_str());
    return 1;
  }
  printf("%s, N %d launches of %d work-group(s), E %d\n", dp.name, N, W, E);
  ze_context_handle_t ctx;
  ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
  ZE_CHECK(zeContextCreate(drv, &cd, &ctx));
  ze_module_desc_t md{ZE_STYPE_MODULE_DESC, nullptr, 1, bn, bin.data(), "", nullptr};
  ze_module_handle_t mod;
  ZE_CHECK(zeModuleCreate(ctx, dev, &md, &mod, nullptr));
  ze_kernel_desc_t kd{ZE_STYPE_KERNEL_DESC, nullptr, 0, "normk"};
  ze_kernel_handle_t k;
  ZE_CHECK(zeKernelCreate(mod, &kd, &k));
  ZE_CHECK(zeKernelSetGroupSize(k, 256, 1, 1));
  ze_kernel_desc_t kd2{ZE_STYPE_KERNEL_DESC, nullptr, 0, "mixk"};
  ze_kernel_handle_t k2;
  ZE_CHECK(zeKernelCreate(mod, &kd2, &k2));
  ZE_CHECK(zeKernelSetGroupSize(k2, 256, 1, 1));
  ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
  const size_t rows = (size_t)N * W, bytes = rows * E * 4;
  void *x = nullptr, *o = nullptr;
  ZE_CHECK(zeMemAllocDevice(ctx, &dd, bytes, 4096, dev, &x));
  ZE_CHECK(zeMemAllocDevice(ctx, &dd, bytes, 4096, dev, &o));
  auto run = [&](uint32_t flags, bool one, int bar = 0) {
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0, flags, 2, 0};
    ze_command_list_handle_t l;
    ZE_CHECK(zeCommandListCreateImmediate(ctx, dev, &qd, &l));
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      if (one) {
        ZE_CHECK(zeKernelSetArgumentValue(k, 0, sizeof(void*), &x));
        ZE_CHECK(zeKernelSetArgumentValue(k, 1, sizeof(void*), &o));
        ZE_CHECK(zeKernelSetArgumentValue(k, 2, sizeof(int), &E));
        ze_group_count_t gc{(uint32_t)rows, 1, 1};
        ZE_CHECK(zeCommandListAppendLaunchKernel(l, k, &gc, nullptr, 0, nullptr));
      } else {
        for (int i = 0; i < N; ++i) {
          void* xi = (char*)x + (size_t)i * W * E * 4;
          void* oi = (char*)o + (size_t)i * W * E * 4;
          ZE_CHECK(zeKernelSetArgumentValue(k, 0, sizeof(void*), &xi));
          ZE_CHECK(zeKernelSetArgumentValue(k, 1, sizeof(void*), &oi));
          ZE_CHECK(zeKernelSetArgumentValue(k, 2, sizeof(int), &E));
          ze_group_count_t gc{(uint32_t)W, 1, 1};
          ZE_CHECK(zeCommandListAppendLaunchKernel(l, k, &gc, nullptr, 0, nullptr));
          if (bar && (i + 1) % bar == 0) ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
        }
      }
      ZE_CHECK(zeCommandListHostSynchronize(l, UINT64_MAX));
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    zeCommandListDestroy(l);
    return best * 1e6;
  };
  const double a = run(2, false), b = run(0, false), c = run(2, true);
  printf("in-order list:       %9.0f us  %6.2f us a launch\n", a, a / N);
  printf("no in-order flag:    %9.0f us  %6.2f us a launch\n", b, b / N);
  printf("one launch (ceiling): %8.0f us\n", c);
  {  // each launch waits on the previous launch's event only (a dependency without a barrier), in both kinds of list
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0, (uint32_t)N};
    ze_event_pool_handle_t pool;
    ZE_CHECK(zeEventPoolCreate(ctx, &pd, 1, &dev, &pool));
    std::vector<ze_event_handle_t> ev(N);
    for (int i = 0; i < N; ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, (uint32_t)i, 0, 0};
      ZE_CHECK(zeEventCreate(pool, &ed, &ev[i]));
    }
    for (uint32_t flags : {0u, 2u}) {
      ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0, flags, 2, 0};
      ze_command_list_handle_t l;
      ZE_CHECK(zeCommandListCreateImmediate(ctx, dev, &qd, &l));
      double best = 1e30;
      for (int rep = 0; rep < 5; ++rep) {
        for (int i = 0; i < N; ++i) ZE_CHECK(zeEventHostReset(ev[i]));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) {
          void* xi = (char*)x + (size_t)i * W * E * 4;
          void* oi = (char*)o + (size_t)i * W * E * 4;
          ZE_CHECK(zeKernelSetArgumentValue(k, 0, sizeof(void*), &xi));
          ZE_CHECK(zeKernelSetArgumentValue(k, 1, sizeof(void*), &oi));
          ZE_CHECK(zeKernelSetArgumentValue(k, 2, sizeof(int), &E));
          ze_group_count_t gc{(uint32_t)W, 1, 1};
          ze_event_handle_t w = i ? ev[i - 1] : nullptr;
          ZE_CHECK(zeCommandListAppendLaunchKernel(l, k, &gc, ev[i], i ? 1 : 0, i ? &w : nullptr));
        }
        ZE_CHECK(zeCommandListHostSynchronize(l, UINT64_MAX));
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      zeCommandListDestroy(l);
      printf("%s, each waits on the last one's event: %9.0f us  %6.2f us a launch\n",
             flags ? "in-order list" : "no in-order flag", best * 1e6, best * 1e6 / N);
    }
  }
  for (int bar : {1, 2, 3, 8}) {
    const double d = run(0, false, bar);
    printf("no in-order flag, a barrier every %d: %9.0f us  %6.2f us a launch\n", bar, d, d / N);
  }
  return lists_part(drv, ctx, dev, k, k2, E) ? 0 : 1;
}
