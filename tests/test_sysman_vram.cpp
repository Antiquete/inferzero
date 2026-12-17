// Pure unit tests for src/sysman_vram.h (cross-process free-VRAM ceiling selection; CPU-only, no GPU).
#include "../src/sysman_vram.h"
#include <cstdio>

static int check(bool cond, const char* msg) {
  if (!cond) {
    std::printf("FAIL: %s\n", msg);
    return 1;
  }
  return 0;
}

int main() {
  const uint64_t GiB = 1073741824ull;
  int err = 0;

  err += check(sysman_vram::cached_mem_matches(16 * GiB - 100 * 1024 * 1024, 16 * GiB),
               "cached context accepts 100 MiB cap below reported memory");
  err += check(!sysman_vram::cached_mem_matches(16 * GiB - 257 * 1024 * 1024, 16 * GiB),
               "cached context rejects cap beyond margin");

  // 1. Single GPU: cap applies when free < reported, and does not raise above reported.
  {
    std::vector<sysman_vram::Sample> xs{{0, "0000:07:00.0", true, 12 * GiB, 16 * GiB, 0}};
    const auto c = sysman_vram::pick(xs);
    err += check(c.available, "1a available");
    err += check(c.cap_bytes == 12 * GiB, "1a cap == 12 GiB");
    err += check(c.tight_gpu == 0 && c.tight_pci == "0000:07:00.0", "1a gpu/pci");
    err += check(sysman_vram::effective_mem(15 * GiB, c) == 12 * GiB, "1a capped");
    err += check(sysman_vram::effective_mem(10 * GiB, c) == 10 * GiB, "1a not raised");
  }

  // 2. Single GPU unavailable (ok == false or total == 0): plan stays at reported memory.
  {
    std::vector<sysman_vram::Sample> xs{{0, "0000:0b:00.0", false, 0, 0, 0}};
    const auto c = sysman_vram::pick(xs);
    err += check(!c.available && c.cap_bytes == UINT64_MAX && c.failed_gpu == 0, "2a unavailable");
    err += check(sysman_vram::effective_mem(15 * GiB, c) == 15 * GiB, "2a fallback");

    std::vector<sysman_vram::Sample> zero_tot{{0, "0000:0b:00.0", true, 4 * GiB, 0, 0}};
    const auto cz = sysman_vram::pick(zero_tot);
    err += check(!cz.available && cz.cap_bytes == UINT64_MAX, "2b zero total");

    std::vector<sysman_vram::Sample> zero_free{{0, "0000:0b:00.0", true, 0, 16 * GiB, 0}};
    const auto cf = sysman_vram::pick(zero_free);
    err += check(!cf.available && cf.cap_bytes == UINT64_MAX && cf.failed_gpu == 0,
                 "2c zero free without self allocation");
    err += check(sysman_vram::effective_mem(15 * GiB, cf) == 15 * GiB, "2c zero-free fallback");
  }

  // 3. 4-GPU tensor split picks the tightest card (non-zero GPU index) and names its GPU/PCI/free.
  {
    std::vector<sysman_vram::Sample> xs{
        {0, "0000:07:00.0", true, 15 * GiB, 16 * GiB, 0},
        {1, "0000:0b:00.0", true, 15 * GiB, 16 * GiB, 0},
        {2, "0000:10:00.0", true, 11 * GiB, 16 * GiB, 0},
        {3, "0000:03:00.0", true, 14 * GiB, 16 * GiB, 0},
    };
    const auto c = sysman_vram::pick(xs);
    err += check(c.available && c.cap_bytes == 11 * GiB, "3 cap == 11 GiB");
    err += check(c.tight_gpu == 2 && c.tight_pci == "0000:10:00.0", "3 tight gpu 2");
    err += check(c.tight_free == 11 * GiB && c.tight_total == 16 * GiB, "3 tight bytes");
    err += check(sysman_vram::effective_mem(15 * GiB, c) == 11 * GiB, "3 effective 11 GiB");
  }

  // 4. 4-GPU tensor split fails cleanly when any single GPU fails Sysman.
  {
    std::vector<sysman_vram::Sample> xs{
        {0, "0000:07:00.0", true, 15 * GiB, 16 * GiB, 0},
        {1, "0000:0b:00.0", true, 15 * GiB, 16 * GiB, 0},
        {2, "0000:10:00.0", false, 0, 0, 0},
        {3, "0000:03:00.0", true, 14 * GiB, 16 * GiB, 0},
    };
    const auto c = sysman_vram::pick(xs);
    err += check(!c.available && c.cap_bytes == UINT64_MAX && c.failed_gpu == 2, "4 one gpu fail");
    err += check(sysman_vram::effective_mem(15 * GiB, c) == 15 * GiB, "4 fallback");
  }

  // 5. Self-allocation credit (no double-counting) and overflow clamping at total_bytes.
  {
    std::vector<sysman_vram::Sample> xs{
        {0, "0000:07:00.0", true, 11 * GiB, 16 * GiB, 3 * GiB},
        {1, "0000:0b:00.0", true, 15 * GiB, 16 * GiB, 2 * GiB},
    };
    const auto c = sysman_vram::pick(xs);
    err += check(c.available && c.cap_bytes == 14 * GiB && c.tight_gpu == 0, "5 self credit");

    std::vector<sysman_vram::Sample> over{
        {0, "0000:07:00.0", true, UINT64_MAX - 1024, 16 * GiB, 8 * GiB},
    };
    const auto co = sysman_vram::pick(over);
    err += check(co.available && co.cap_bytes == 16 * GiB, "5 overflow clamp");
  }

  if (err != 0) return 1;
  std::puts("test_sysman_vram: all passed");
  return 0;
}
