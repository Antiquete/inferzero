// A small Inkling 2 (`inkling2_loop`) GGUF with the real layout and random weights, for building and checking the
// engine's path against tools/ref_forward without the 23 GB model (docs/inkling2.md, step I1.4). After
// tools/make_tiny_deepseek41.cpp: its random numbers, encoders and writer.
//
// The keys and tensor names of unsloth/Inkling-2-Mini-GGUF's mainline Q8_K_XL, smaller sizes, chosen so that a
// prompt of ~40 tokens reaches every case:
//  - 8 layers, attention-residual blocks of 2, the loop core [2, 6) run 3 times (a fixed loop, as the real file's);
//    sliding-window layers and global ones (1, 5 and 7: 5 inside the loop, so a global layer gets messages too);
//  - head size 128 as the real model's (kernels may be written for it), 6 query heads over 2 KV heads (GQA 3, as 24 /
//    8), 16 relative buckets;
//  - a sliding window of 16 and a relative extent of 32, so that distances pass both tables' ends; a log-scale floor of
//    8, so that the global layers' factor moves from position 8;
//  - 8 experts with 2 active, FFN 128; NVFP4 experts with their f32 .scale tensors in layers 0-5 and BF16 ones in 6-7
//    (Unsloth's file: NVFP4 in 0-19, BF16 in 20-23); every other matrix BF16, norms and small tensors F32, the router F32;
//  - a vocabulary of 500 padded to 512 rows (the real 200,058 / 201,024), tokenizer pre "inkling2".
// --no-loop: architecture inkling2 (the same layers once, no loop keys or controllers).
// --ggml-org: the types of ggml-org's Inkling-2-Mini-IQ4_NL.gguf: IQ4_NL experts in layers 0-5, Q8_0 ones in 6-7 (no
// expert scales), the other matrices Q8_0, the loop controller F32.
// --nvfp4-equal: every NVFP4 block's four scales equal (the per-32 fold then exact: zero/kernels/decode.cl QT 40).
// --scale S: every matrix drawn S times its default size (S < 1: the router's sigmoids and the controllers' tanh in range,
//   as a trained model's mostly are; the default saturates them, and int8 rounding is then amplified).
// --all-experts: every expert active (expert_used_count = expert_count), so no top-k choice: the random router's near
//   ties (its sigmoids near 1, the bias at 0.1) flip under int8 rounding and part a check from the reference for that
//   reason alone (2026-11-23, the first engine runs); with all experts the comparison measures the arithmetic.
//
// usage: make_tiny_inkling2 OUT.gguf [--seed N] [--no-loop] [--nvfp4-equal] [--ggml-org] [--dspark DRAFT.gguf] [--all-experts] [--passes N] [--scale S] [--byte-vocab] [--exps-type T] [--mats-type T]
#include "tiny_gguf.h"  // (Rng, the encoders, Model: the GGUF writer)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tiny_gguf;

int E = 256, NL = 8, H = 6, HKV = 2, D = 128, NREL = 16, SWA = 16, EXT = 32, NC = 4, BLOCK = 2;
double g_init = 1.0;  // (--scale S)
bool g_byte_vocab = false;  // (--byte-vocab: tokens 0..255 are GPT-2's byte characters, so text encodes: serverz tests)
uint32_t g_exps_type = kNoType;  // (--exps-type q4_k / q6_k / iq4_xs: every expert tensor of that type, the FFN 256 wide)
uint32_t g_mats_type = kNoType;  // (--mats-type T: the BF16 2D matrices of type T where their rows are whole blocks)
int NE = 8, NU = 2, FF = 128, RANK = 16, LSTART = 2, LEND = 6, PASSES = 3, NV = 500, NVP = 512;
const std::vector<int> GLOBAL = {1, 5, 7};
const int NVFP4_LAYERS = 6;  // (experts of layers 0..5 NVFP4, the rest BF16)

int g_ggml_org = 0;  // (--ggml-org: the types of ggml-org's Inkling-2-Mini-IQ4_NL.gguf; 1 its 2D matrices, 2 its experts)

// (the maker's type rules on Model::tensor: --ggml-org's IQ4_NL file's types, every BF16 matrix Q8_0 where its rows are
//  whole 32-blocks, the loop controller F32; --mats-type T, every BF16 2D matrix of type T where its rows are whole
//  blocks of it, the rest BF16)
uint32_t inkling_type(const std::string& name, uint32_t type, const std::vector<uint64_t>& shape) {
  if ((g_ggml_org & 1) && type == GGML_BF16 && name.find("_exps.") == std::string::npos)
    type = name.find("loop_") != std::string::npos ? (uint32_t)GGML_F32 : shape.back() % 32 == 0 ? (uint32_t)GGML_Q8_0 : type;
  if (g_mats_type != kNoType && type == GGML_BF16 && name.find("_exps.") == std::string::npos && shape.size() == 2) {
    int blk = 0, bytes = 0;
    ggml_block_info(g_mats_type, blk, bytes);
    if (blk > 0 && shape.back() % (uint64_t)blk == 0) type = g_mats_type;
  }
  return type;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
    printf("usage: make_tiny_inkling2 OUT.gguf [--seed N] [--no-loop] [--nvfp4-equal] [--ggml-org] [--dspark DRAFT.gguf] [--all-experts] [--passes N] [--scale S] [--byte-vocab] [--exps-type T] [--mats-type T]\n");
    return argc < 2 ? 1 : 0;
  }
  const std::string out = argv[1];
  std::string dspark_out;  // (--dspark FILE: a tiny DSpark drafter for it, the real one's names and keys)
  uint64_t seed = 2;
  bool loop = true;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    else if (a == "--no-loop") loop = false;
    else if (a == "--nvfp4-equal") g_nvfp4_equal = true;
    else if (a == "--ggml-org") g_ggml_org = 3;
    else if (a == "--ggml-org-mats") g_ggml_org = 1;  // (tests: only its 2D matrices' types)
    else if (a == "--ggml-org-exps") g_ggml_org = 2;  // (only its experts' types)
    else if (a == "--all-experts") NU = NE;
    else if (a == "--scale" && i + 1 < argc) g_init = std::max(0.01, atof(argv[++i]));
    else if (a == "--dspark" && i + 1 < argc) dspark_out = argv[++i];
    else if (a == "--byte-vocab") g_byte_vocab = true;
    else if (a == "--mats-type" && i + 1 < argc) {
      g_mats_type = type_by_name(argv[++i]);
      if (g_mats_type == kNoType) { fprintf(stderr, "--mats-type: a GGUF type name\n"); return 2; }
    }
    else if (a == "--exps-type" && i + 1 < argc) {
      const std::string t = argv[++i];
      g_exps_type = type_by_name(t);
      if (g_exps_type == kNoType) { fprintf(stderr, "--exps-type: a GGUF type name (q4_k, iq2_xxs, mxfp4, f16, ...)\n"); return 2; }
      FF = 256;  // (superblocks of 256 along the down rows too)
    }
    else if (a == "--passes" && i + 1 < argc) PASSES = std::max(1, atoi(argv[++i]));  // (the loop's count)
    else { fprintf(stderr, "make_tiny_inkling2: unknown option %s\n", a.c_str()); return 2; }
  }
  try {
    Rng rng(seed);
    Model w;
    w.retype = inkling_type;
    const std::string ARCH = loop ? "inkling2_loop" : "inkling2", p = ARCH + ".";
    auto mat = [&](int n_out, int n_in, double scale = 1.0) {  // [n_out][n_in], outputs of about unit size
      F v((size_t)n_out * n_in);
      const double s = scale * g_init / std::sqrt((double)n_in);  // (--scale: every matrix's size times S)
      for (auto& x : v) x = (float)(rng.normal() * s);
      return v;
    };
    auto normw = [&](size_t n, double c = 1.0, double sd = 0.1) {
      F v(n);
      for (auto& x : v) x = (float)(c + sd * rng.normal());
      return v;
    };
    auto randn = [&](size_t n, double scale = 1.0) {
      F v(n);
      for (auto& x : v) x = (float)(scale * rng.normal());
      return v;
    };
    typedef std::vector<uint64_t> S;
    auto is_global = [](int il) { return std::find(GLOBAL.begin(), GLOBAL.end(), il) != GLOBAL.end(); };

    w.str("general.architecture", ARCH);
    w.str("general.name", "Inkling 2 tiny (random weights, inferzero test)");
    w.u32("general.alignment", 32);
    w.u32(p + "block_count", NL);
    w.u32(p + "context_length", 4096);
    w.u32(p + "embedding_length", E);
    w.u32(p + "feed_forward_length", FF);
    w.arr(p + "attention.head_count", 5, std::vector<int64_t>(NL, H));
    w.arr(p + "attention.head_count_kv", 5, std::vector<int64_t>(NL, HKV));
    w.f32(p + "attention.layer_norm_rms_epsilon", 1e-6);
    w.u32(p + "expert_count", NE);
    w.u32(p + "expert_used_count", NU);
    w.u32(p + "attention.key_length", D);
    w.u32(p + "attention.value_length", D);
    if (loop) {
      w.u32(p + "loop.count", PASSES);
      w.u32(p + "loop.start", LSTART);
      w.u32(p + "loop.end", LEND);
      w.u32(p + "loop.gate_rank", RANK);
      w.b(p + "loop.varying", false);
    }
    w.u32(p + "vocab_size", NVP);
    w.u32(p + "vocab_size_unpadded", NV);
    w.u32(p + "expert_feed_forward_length", FF);
    w.u32(p + "attention.key_length_swa", D);
    w.u32(p + "attention.value_length_swa", D);
    w.u32(p + "rope.dimension_count", 0);
    w.u32(p + "attention.sliding_window", SWA);
    std::vector<int64_t> pattern(NL);
    for (int il = 0; il < NL; ++il) pattern[il] = is_global(il) ? 0 : 1;
    w.arr(p + "attention.sliding_window_pattern", 7, pattern);
    w.u32(p + "shortconv.l_cache", NC);
    w.f32(p + "expert_weights_scale", 8.0);
    w.f32(p + "activation.situ_beta", 4.0);
    w.f32(p + "activation.situ_linear_beta", 25.0);
    w.u32(p + "attn_res.block_size", BLOCK);
    w.f32(p + "final_logit_softcapping", 30.0);
    w.u32(p + "attention.relative_length", NREL);
    w.u32(p + "attention.relative_extent", EXT);
    w.f32(p + "attention.qk_clip", 22.62742);
    w.f32(p + "attention.relative_clip", 8.0);
    w.u32(p + "attention.log_scale_floor", 8);
    w.f32(p + "attention.log_scale_alpha", 0.1);

    // a token list so that the tokenizer loads (prompts are fed as ids): the real file's kind of specials at the end
    std::vector<std::string> toks;
    std::vector<int64_t> ttype;
    const std::vector<std::string> specials = {"<|endoftext|>", "<|message_user|>", "<|message_model|>",
                                               "<|message_system|>", "<|message_tool|>", "<|content_text|>",
                                               "<|content_model_end_sampling|>", "<|content_thinking|>",
                                               "<|end_message|>", "<|content_invoke_tool_json|>"};
    const int nsp = (int)specials.size();
    vocab_tokens(NV, specials, g_byte_vocab, toks, ttype);  // (--byte-vocab: text encodes byte by byte)
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", "inkling2");
    w.arr("tokenizer.ggml.tokens", 8, toks);
    w.arr("tokenizer.ggml.token_type", 5, ttype);
    w.arr("tokenizer.ggml.merges", 8, std::vector<std::string>{});
    w.u32("tokenizer.ggml.eos_token_id", NV - nsp + 6);  // (<|content_model_end_sampling|>, as 200006)
    w.u32("tokenizer.ggml.padding_token_id", NV - nsp);
    w.b("tokenizer.ggml.add_bos_token", false);

    const uint32_t F32 = GGML_F32, BF16 = GGML_BF16, NVFP4 = GGML_NVFP4;
    const uint64_t uE = E;
    w.tensor("output_res_query.weight", randn(E, 0.5), F32, S{uE});
    w.tensor("token_embd.weight", randn((size_t)NVP * E), BF16, S{(uint64_t)NVP, uE});
    w.tensor("token_embd_norm.weight", normw(E), F32, S{uE});
    w.tensor("output_norm.weight", normw(E), F32, S{uE});
    w.tensor("output.weight", mat(NVP, E, 1.5), BF16, S{(uint64_t)NVP, uE});
    for (int il = 0; il < NL; ++il) {
      const std::string b = "blk." + std::to_string(il) + ".";
      const bool glob = is_global(il), swa = !glob;
      const int ext = swa ? SWA : EXT, KG = HKV * D;
      if (il > 0) {
        const int nq = glob ? 3 : 1;
        w.tensor(b + "attn_res_query.weight", randn((size_t)nq * E, 0.5), F32, nq == 1 ? S{uE} : S{(uint64_t)nq, uE});
      }
      w.tensor(b + "ffn_res_query.weight", randn(E, 0.5), F32, S{uE});
      w.tensor(b + "attn_sink_proj.weight", mat(H, E, 0.5), BF16, S{(uint64_t)H, uE});
      w.tensor(b + "attn_gate.weight", mat(H * D, E), BF16, S{(uint64_t)H * D, uE});
      w.tensor(b + "attn_k_conv.weight", randn((size_t)KG * NC, 0.3), F32, S{(uint64_t)KG, (uint64_t)NC});
      w.tensor(b + "attn_q_clip.weight", normw((size_t)H * D), F32, S{(uint64_t)H, (uint64_t)D});
      w.tensor(b + "attn_rel_clip.weight", normw((size_t)H * NREL), F32, S{(uint64_t)H, (uint64_t)NREL});
      w.tensor(b + "attn_rel_bias.weight", randn((size_t)ext * NREL, 0.5), F32, S{(uint64_t)ext, (uint64_t)NREL});
      w.tensor(b + "attn_v_conv.weight", randn((size_t)KG * NC, 0.3), F32, S{(uint64_t)KG, (uint64_t)NC});
      if (glob) {
        w.tensor(b + "attn_k_conv_proj.weight", mat(NC * HKV, E, 0.3), BF16, S{(uint64_t)NC * HKV, uE});
        w.tensor(b + "attn_v_conv_proj.weight", mat(NC * HKV, E, 0.3), BF16, S{(uint64_t)NC * HKV, uE});
      }
      // (q scaled up so that the L2 clip of 22.6 bites on some rows)
      w.tensor(b + "attn_k.weight", mat(KG, E, 2.0), BF16, S{(uint64_t)KG, uE});
      w.tensor(b + "attn_output.weight", mat(E, H * D), BF16, S{uE, (uint64_t)H * D});
      w.tensor(b + "attn_q.weight", mat(H * D, E, 2.5), BF16, S{(uint64_t)H * D, uE});
      w.tensor(b + "attn_rel.weight", mat(NREL * H, E, 3.0), BF16, S{(uint64_t)NREL * H, uE});
      w.tensor(b + "attn_v.weight", mat(KG, E), BF16, S{(uint64_t)KG, uE});
      if (swa) {
        w.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
      } else {
        w.tensor(b + "attn_q_inp_norm.weight", normw(E), F32, S{uE});
        w.tensor(b + "attn_k_inp_norm.weight", normw(E), F32, S{uE});
        w.tensor(b + "attn_v_inp_norm.weight", normw(E), F32, S{uE});
      }
      w.tensor(b + "attn_post_conv.weight", randn((size_t)E * NC, 0.3), F32, S{uE, (uint64_t)NC});
      // (--ggml-org: IQ4_NL where the original has NVFP4, Q8_0 where it has MXFP8, no expert scales)
      const uint32_t XT = (g_ggml_org & 2) ? (il < NVFP4_LAYERS ? (uint32_t)GGML_IQ4_NL : (uint32_t)GGML_Q8_0)
                                     : g_exps_type != kNoType ? g_exps_type : il < NVFP4_LAYERS ? NVFP4 : BF16;
      const uint64_t nE = NE;
      w.tensor(b + "ffn_gate_up_exps.weight", randn((size_t)NE * 2 * FF * E, 3 / std::sqrt((double)E)), XT,
               S{nE, (uint64_t)2 * FF, uE});
      if (XT == NVFP4) w.tensor(b + "ffn_gate_up_exps.scale", normw(NE, 1.0, 0.2), F32, S{nE});
      w.tensor(b + "ffn_down_exps.weight", randn((size_t)NE * E * FF, 1 / std::sqrt((double)FF)), XT,
               S{nE, uE, (uint64_t)FF});
      if (XT == NVFP4) w.tensor(b + "ffn_down_exps.scale", normw(NE, 1.0, 0.2), F32, S{nE});
      w.tensor(b + "exp_probs_b.bias", randn(NE, 0.1), F32, S{nE});
      w.tensor(b + "ffn_gate_inp.weight", mat(NE, E, 4.0), F32, S{nE, uE});
      w.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
      w.tensor(b + "ffn_post_conv.weight", randn((size_t)E * NC, 0.3), F32, S{uE, (uint64_t)NC});
      if (loop && il >= LSTART && il < LEND) {
        w.tensor(b + "loop_msg_query.weight", randn((size_t)4 * E, 0.5), F32, S{4, uE});
        for (const char* c : {"q", "k", "v", "ffn"}) {
          const std::string lp = b + "loop_" + c + "_ctrl_";
          w.tensor(lp + "down.weight", mat(RANK, 2 * E), BF16, S{(uint64_t)RANK, (uint64_t)2 * E});
          w.tensor(lp + "forget.weight", mat(E, RANK, 0.5), BF16, S{uE, (uint64_t)RANK});
          w.tensor(lp + "gain.weight", mat(E, RANK, 0.5), BF16, S{uE, (uint64_t)RANK});
        }
      }
    }
    w.write(out);
    printf("%s: %s, %zu tensors, %zu keys\n", out.c_str(), ARCH.c_str(), w.ts.size(), w.kv.size());
    if (!dspark_out.empty()) {
      // A tiny DSpark drafter for this model (I2 step 6, 2026-11-24), as unsloth's dspark-Inkling-2-Mini-Q8_0.gguf lays
      // its drafter out: arch dflash, 3 layers (sliding, global, sliding), a block of 8, the Markov head of rank DR;
      // no token embedding and no head (it borrows the target's). Taps: 4 of the target's layer visits, the last one
      // their count (the head's input). Random weights: its drafts are tests of the machinery, not good guesses
      const int DL = 3, DH = 2, DHKV = 1, DF = 512, DR = 16, DB = 8, DW = 16, KG = DHKV * D, NVIS = loop ? LSTART + (LEND - LSTART) * PASSES + (NL - LEND) : NL;
      Model d;
      d.retype = inkling_type;
      const std::string q = "dflash.";
      d.str("general.architecture", "dflash");
      d.str("general.name", "Inkling 2 tiny DSpark drafter (random weights, inferzero test)");
      d.u32("general.alignment", 32);
      d.u32(q + "block_count", DL);
      d.u32(q + "context_length", 4096);
      d.u32(q + "embedding_length", E);
      d.u32(q + "feed_forward_length", DF);
      d.u32(q + "attention.head_count", DH);
      d.u32(q + "attention.head_count_kv", DHKV);
      d.f32(q + "rope.freq_base", 1e6);
      d.f32(q + "attention.layer_norm_rms_epsilon", 1e-6);
      d.u32(q + "attention.key_length", D);
      d.u32(q + "attention.value_length", D);
      d.u32(q + "vocab_size", NVP);
      d.u32(q + "vocab_size_unpadded", NV);
      d.u32(q + "block_size", DB);
      d.arr(q + "target_layers", 5, std::vector<int64_t>{1, NVIS * 3 / 8, NVIS * 11 / 16, NVIS});
      d.u32(q + "dspark.markov_rank", DR);
      d.b(q + "sample_from_anchor", false);
      d.b(q + "has_confidence_head", false);
      d.b(q + "attention.causal", false);
      d.u32(q + "attention.sliding_window", DW);
      d.arr(q + "attention.sliding_window_pattern", 5, std::vector<int64_t>{1, 0, 1});
      d.u32(q + "rope.dimension_count", D);
      d.f32(q + "final_logit_softcapping", 30.0);
      const uint32_t Q8 = GGML_Q8_0;
      d.tensor("dspark_fuse.weight", randn((size_t)(DL + 1) * 4, 1.0), F32, S{(uint64_t)DL + 1, 4});
      d.tensor("dspark_hidden_out.bias", randn(E, 0.1), F32, S{uE});
      d.tensor("dspark_hidden_out.weight", mat(E, DR), BF16, S{uE, (uint64_t)DR});
      d.tensor("dspark_norm.weight", normw(E), F32, S{uE});
      d.tensor("joint_proj.bias", randn((size_t)3 * DR, 0.1), F32, S{(uint64_t)3 * DR});
      d.tensor("joint_proj.weight", mat(3 * DR, 2 * (DR + E)), BF16, S{(uint64_t)3 * DR, (uint64_t)2 * (DR + E)});
      d.tensor("markov_w1.weight", randn((size_t)NVP * DR, 1.0), BF16, S{(uint64_t)NVP, (uint64_t)DR});
      d.tensor("mask_embd.weight", randn(E, 1.0), F32, S{uE});
      d.tensor("output_norm.weight", normw(E), F32, S{uE});
      for (int il = 0; il < DL; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        d.tensor(b + "attn_k.weight", mat(KG, E), Q8, S{(uint64_t)KG, uE});
        d.tensor(b + "attn_k_ctx.weight", mat(KG, E), Q8, S{(uint64_t)KG, uE});
        d.tensor(b + "attn_k_ctx_norm.weight", normw(D), F32, S{(uint64_t)D});
        d.tensor(b + "attn_k_norm.weight", normw(D), F32, S{(uint64_t)D});
        d.tensor(b + "attn_norm.weight", normw(E), F32, S{uE});
        d.tensor(b + "attn_output.weight", mat(E, DH * D), Q8, S{uE, (uint64_t)DH * D});
        d.tensor(b + "attn_q.weight", mat(DH * D, E), Q8, S{(uint64_t)DH * D, uE});
        d.tensor(b + "attn_q_norm.weight", normw(D), F32, S{(uint64_t)D});
        d.tensor(b + "attn_v.weight", mat(KG, E), Q8, S{(uint64_t)KG, uE});
        d.tensor(b + "attn_v_ctx.weight", mat(KG, E), Q8, S{(uint64_t)KG, uE});
        d.tensor(b + "dflare_norm.weight", normw(E), F32, S{uE});
        d.tensor(b + "ffn_down.weight", mat(E, DF), Q8, S{uE, (uint64_t)DF});
        d.tensor(b + "ffn_gate.weight", mat(DF, E), Q8, S{(uint64_t)DF, uE});
        d.tensor(b + "ffn_norm.weight", normw(E), F32, S{uE});
        d.tensor(b + "ffn_up.weight", mat(DF, E), Q8, S{(uint64_t)DF, uE});
      }
      d.write(dspark_out);
      printf("%s: dflash (DSpark), %zu tensors, %zu keys\n", dspark_out.c_str(), d.ts.size(), d.kv.size());
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "make_tiny_inkling2: %s\n", e.what());
    return 1;
  }
  return 0;
}
