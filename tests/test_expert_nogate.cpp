// The expert file of a model whose experts have no gate matrix (NemoChonk: ffn_up_exps and ffn_down_exps only), host
// only: the file's layers are the blocks with experts and no others, a record is the up rows and then the down rows in
// the GPU raw form, the gate has zero bytes, and a second open reads the same file instead of writing it again.
// Build: .\build.ps1 tests\test_expert_nogate.cpp tools\make_tiny_nemochonk.cpp
// Run:   .\bin\make_tiny_nemochonk.exe TMP\tiny.gguf ; .\bin\test_expert_nogate.exe TMP\tiny.gguf   (prints ALL OK)
#include "../zero/expert_store.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

// matrix t's rows of expert e as the record holds them
static std::vector<uint8_t> want_part(const GgufTensor& t, int e, uint64_t part) {
  const int K = (int)t.dims[0], rows = (int)t.dims[1];
  const size_t sbb = gguf_sb_bytes(t.type), bp = raw_padded_sb_bytes(t.type), nsb = (size_t)rows * (padded_k(K) / 256);
  std::vector<uint8_t> out(nsb * bp), pad;
  const uint8_t* src = t.data + t.nbytes / t.dims[2] * e;
  if (K % 256) {
    pad.resize(nsb * sbb);
    pad_small_block_rows(t.type, src, rows, K, pad.data());
    src = pad.data();
  }
  for (size_t s = 0; s < nsb; ++s) gpu_raw_sb(t.type, src + s * sbb, out.data() + s * bp);
  if (out.size() != part) out.clear();
  return out;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage: test_expert_nogate TINY.gguf (tools/make_tiny_nemochonk.cpp)\n");
    return 2;
  }
  GgufFile f(argv[1]);
  const std::string arch = f.get_str("general.architecture"), path = std::string(argv[1]) + ".test.experts";
  const int nl = (int)f.get_int(arch + ".block_count", 0), ne = (int)f.get_int(arch + ".expert_count", 0);
  std::vector<std::string> pre(nl + 1);
  int moe = 0;
  for (int il = 0; il < nl; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    CHECK(ExpertStore::has_experts(f, p) == (f.find(p + "ffn_down_exps.weight") != nullptr));
    if (ExpertStore::has_experts(f, p)) pre[il] = p, ++moe;
  }
  CHECK(moe > 0 && ne > 0);
  std::remove(path.c_str());
  {
    ExpertStore st;
    st.open_or_build(f, argv[1], pre, ne, path);
    CHECK(st.built);
    std::ifstream in(path, std::ios::binary);
    for (int il = 0; il < nl; ++il) {
      const ExpertStore::LayerInfo& L = st.layers[il];
      CHECK((L.rec > 0) == !pre[il].empty());
      if (!L.rec) continue;
      const GgufTensor &up = f.get(pre[il] + "ffn_up_exps.weight"), &dn = f.get(pre[il] + "ffn_down_exps.weight");
      CHECK(L.part[0] == 0 && L.type[0] == up.type && L.type[1] == up.type && L.type[2] == dn.type);
      CHECK(L.rec % ExpertStore::kAlign == 0 && L.rec >= L.part[1] + L.part[2]);
      std::vector<uint8_t> rec(L.rec);
      for (int e = 0; e < ne; ++e) {
        in.seekg((std::streamoff)(L.off + e * L.rec));
        in.read((char*)rec.data(), (std::streamsize)rec.size());
        const auto u = want_part(up, e, L.part[1]), d = want_part(dn, e, L.part[2]);
        const bool same = in && !u.empty() && !d.empty() && !memcmp(rec.data(), u.data(), u.size()) &&
                          !memcmp(rec.data() + u.size(), d.data(), d.size());
        if (!same) printf("FAIL layer %d expert %d: the record is not its up and down rows\n", il, e), ++fails;
      }
    }
  }
  {
    ExpertStore st;
    st.open_or_build(f, argv[1], pre, ne, path);
    CHECK(!st.built);
  }
  std::remove(path.c_str());
  if (!fails) printf("ALL OK (%d layers with experts, %d experts each)\n", moe, ne);
  return fails ? 1 : 0;
}
