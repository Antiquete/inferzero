  static void log_sysman_vram_cap(const sysman_vram::PlanCap& c, uint64_t reported, bool split) {
    const double GiB = 1073741824.0;
    const char* pci = c.tight_pci.empty() ? "?" : c.tight_pci.c_str();
    if (!c.available) {
      zlog::eprintf("inferzero: GPU %d free VRAM query (Sysman) unavailable: %s plans use full reported memory\n",
                    c.failed_gpu, split ? "tensor-split memory" : "card memory");
    } else if (split) {
      const uint64_t effective = sysman_vram::effective_mem(reported, c);
      if (c.cap_bytes < reported) {
        zlog::eprintf("inferzero: tensor split free VRAM: GPU %d (%s) has least free, "
                      "%.2f GiB of %.2f GiB (Sysman); plans cap to %.2f GiB "
                      "(ARC_SYSMAN_VRAM=0: off)\n",
                      c.tight_gpu, pci, c.tight_free / GiB, c.tight_total / GiB, effective / GiB);
      }
      else
        zlog::eprintf("inferzero: tensor split free VRAM: GPU %d (%s) has least free, "
                      "%.2f GiB of %.2f GiB (Sysman): memory plans count %.2f GiB\n",
                      c.tight_gpu, pci, c.tight_free / GiB, c.tight_total / GiB, effective / GiB);
    } else if (c.cap_bytes < reported) {
      zlog::eprintf("inferzero: GPU 0 (%s) has %.2f GiB free of %.2f GiB VRAM (Sysman), "
                    "less than the card's %.2f GiB: memory plans count %.2f GiB "
                    "(ARC_SYSMAN_VRAM=0: the card's)\n",
                    pci, c.tight_free / GiB, c.tight_total / GiB, reported / GiB, c.cap_bytes / GiB);
    } else {
      zlog::eprintf("inferzero: GPU 0 (%s) has %.2f GiB free of %.2f GiB VRAM (Sysman): "
                    "memory plans count %.2f GiB\n",
                    pci, c.tight_free / GiB, c.tight_total / GiB, reported / GiB);
    }
  }
  static uint64_t snapshot_tp_sysman_cap(int n, bool log) {
#ifdef _WIN32
    (void)n;
    (void)log;
    return UINT64_MAX;
#else
    if (zrt::integrated() || !sysman_vram::enabled() || n < 2 || (int)zrt::devs.size() < n || zrt::plan_as.on)
      return UINT64_MAX;  // (a plan: the planned cards' memory, zrt::PlanAs)
    std::vector<sysman_vram::Sample> xs((size_t)n);
    for (int r = 0; r < n; ++r) {
      xs[(size_t)r].gpu = r;
      xs[(size_t)r].pci = zrt::devs[(size_t)r]->pci;
      xs[(size_t)r].self_bytes = zrt::devs[(size_t)r]->device_bytes.load();
      xs[(size_t)r].ok = ze_sysman_mem(zrt::devs[(size_t)r]->dev, xs[(size_t)r].free_bytes, xs[(size_t)r].total_bytes);
    }
    const sysman_vram::PlanCap c = sysman_vram::pick(xs);
    if (log) {
      uint64_t v = zrt::devs[0]->global_mem;
      static const double cap = getenv("ARC_GPU_MEM_GB") ? atof(getenv("ARC_GPU_MEM_GB")) : 0;
      if (cap > 0) v = std::min<uint64_t>(v, (uint64_t)(cap * 1073741824.0));
      log_sysman_vram_cap(c, v, true);
    }
    return c.available ? c.cap_bytes : UINT64_MAX;
#endif
  }
