# Design: Qwen4-35B-A3B, on the shared layer, before the 27B pilot

Written 2026-12-04, the day the model came out, before any code. The user, the same day: "qwen4 is here! the 35B: do
research on it, prepare for implementation; make it before 27B; make sure to implement on shared design".

Sources (read 2026-12-04):
- the official card [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and its `config.json`;
- Hugging Face's launch post (huggingface.co/blog/qwen4);
- the metadata and tensor list of ggml-org's `Qwen4-35B-A3B-Q4_K_M.gguf` (Hugging Face's file viewer);
- unsloth's file list;
- llama.cpp master, `src/models/qwen4exp.cpp` (its first ~40K of 72K characters), `conversion/qwen4exp.py` and
  `src/llama-vocab.cpp`, after commit 74e7f446 "model: qwen4 (#33626)" (2026-12-03).

The tail of `qwen4exp.cpp` (its attention, DeltaNet, PLE, MoE and QSA builders) was not read yet; step 0 reads it
before the loader is written.

## 1. What it is: Flash Next's architecture at the 35B's size

Qwen3.8 Flash Next was Qwen's preview of this design. Its GGUF architecture is `qwen4exp`, and Qwen4's is too: the
same blocks, the same hyper-connections, PLE, QSA and MTP. inferzero runs Flash Next since 2026-10-24
([flash-next-spec.md](flash-next-spec.md)), so every block kind Qwen4 needs exists in the engine. The model's shapes
are those of the Qwen3.6 35B-A3B, which inferzero also runs.

| | Qwen4-35B-A3B (GGUF metadata) | Flash Next | Qwen3.6 35B-A3B |
|---|---|---|---|
| layers | 40: 3 DeltaNet then 1 attention, 10 times | 48, the same pattern | 40, the same pattern |
| n_embd | 2048; 4 hyper-connection streams (8192), low rank 256 | 2560; 4 streams, rank 320 | 2048, one residual |
| attention | 16 q heads, 2 kv heads, head 256, q + gate per head in `attn_q` [2048, 8192], IMRoPE [11, 11, 10, 0] on 64 dims, base 1e7 | 24 q heads, otherwise the same | 16 / 2 / 256 |
| QSA | every attention layer: indexer 4 heads x 128, top_k 2048, blocks of 4 | the same | none |
| DeltaNet | 16 k heads, 32 v heads, head 128, inner 4096, conv 4, **sigmoid** output gate | 48 v heads, sigmoid | 32 v heads, silu gate |
| MoE | 256 experts, 8 used, expert FFN 512, shared expert 512 with a sigmoid gate | 512, 10 used, 640 | 256, 8 used, 512 |
| PLE | layer 1; 2- and 3-grams, 8 heads each = 16 heads x **128** = 2048; table [128, 160,003,584] | layer 1, 16 x 160 | none |
| MTP | one layer (full attention), a separate `mtp-*.gguf` | the same | built in (nextn) |
| vision | Qwen3-VL encoder: 27 layers of 1152, output 2048, in `mmproj-*.gguf` (BF16 / F16 / F32) | output 2560 | output 2048 |
| context | 1,048,576 | | 262,144 |
| tokenizer | vocab 248,320, pre `qwen4`, eos 248046, pad 248044 | pre `qwen35` | pre `qwen35` |

Parameters: 35B in the model plus a 20B PLE table and the 2B MTP layer; about 3B active a token. The PLE table is
read 16 rows a token, as Flash Next's is: from the SSD, on the CPU.

Those rows are random places in 11.5 GB, so new text reads them cold from the SSD unless the whole table sits in the
system's file cache. Since 2026-12-19 a background thread reads the table once, in order, after the load
(`ARC_PLE_WARM`): about 5 s on the laptop, at background I/O priority, into standby memory the system takes back when
it needs it. By default it runs only where the RAM free after the load, less what the RAM tier and the prompt
checkpoints may still take, holds the table and 4 GB more; on iGPUs it usually skips, because their weights take the
same RAM. `ARC_PLE_WARM=1` warms it anyway, `=0` never. The benchmark scripts set `=0` unless you set it.

### What differs from Flash Next in the file (the loader's work)

1. **Fused tensors.** llama.cpp's converter now writes:
   - `attn_qkv_gate` [2048, 12288] = q | k | v | z, rows concatenated (not interleaved per head);
   - `ssm_beta_alpha` [2048, 64] = beta | alpha, 32 rows each;
   - `hc_attn_down_inject` / `hc_ffn_down_inject` [8192, 260] = the 256 low-rank rows, then the 4 inject rows.

   llama.cpp loads either form (`create_merged`: the fused name, else the pair). Our loader already stacks q | k | v | z
   and down | inject into one buffer, so the fused tensors are the same rows already in place. Our alpha / beta stack
   is alpha first: the fused one is beta first, so its two halves swap. The V rows are in the converter's tiled order
   (`_LinearAttentionVReorderBase`), as in the Qwen3.5 / 3.6 files.
2. **The PLE table's head size** comes from `embedding_length_per_layer_input` (128 here, 160 for Flash Next), and its
   type varies:
   - ggml-org: Q5_0;
   - unsloth: IQ4_NL, in the file's second part, with BF16, Q5_1 and Q8_0 versions of that part in its `engram/` folder.

   `ple_key` / `ple_value` are Q4_K (Flash Next: BF16), `ple_conv1d` is BF16 (Flash Next: F16), and the router
   `ffn_gate_inp` is F32 (Flash Next: BF16).
3. **The pre-tokenizer** `qwen4` = Qwen3.5's regex with `ignore_merges` (a word that is a token as a whole is that
   token). `src/tokenizer.h` has `ignore_merges_` already, for Inkling.
4. **The chat template:**
   - the system turn always opens with "Reasoning effort is set to {xhigh | high | low | off}." (default high);
   - `<think>` always opens the assistant turn (closed at once when the effort is off);
   - `preserve_thinking` is on by default, so earlier turns keep their reasoning;
   - tool calls use the XML form (`<tool_call><function=...><parameter=...>`).
5. **Its identity.** Today every `qwen4exp` file is taken for Flash Next (`server_catalog.h` `flashnext`, its
   `--fast` / precise modes, its context and chunk defaults, `runz`'s label). Qwen4 needs its own flag, set from the
   shapes (40 layers of 2048; fine-tunes keep them), not from a name a fine-tune may change.

### What llama.cpp's graph says about the blocks (read so far)

- The DeltaNet output gate is sigmoid, as Flash Next's.
- The hyper-connection mix: one product of `down_inject`, scaled by 1/4, then split. silu(lo), then `up`; inject
  through 2 · sigmoid in the combine. These are Flash Next's formulas.
- PLE is allowed on one linear-attention layer only; its head size and head count come from the hyperparameters.
- QSA: one compress ratio for every QSA layer, top_k a multiple of the pool, the incomplete tail always kept.
- MTP: `eh_proj` takes [embedding norm | hidden norm], as Flash Next's head.

### The rest of `qwen4exp.cpp`, read 2026-12-04 (step 0): every difference from flash-next-spec.md

The whole file (72,477 characters at master after 74e7f446) and the QSA mask rules in `llama-memory-hybrid-idx.cpp`
`set_input_kpool`. The graph is Flash Next's: no block computes differently. What differs is in the numbers the
metadata gives, which inferzero already reads from the file:

- **PLE** (`build_ple`, `llm_graph_input_qwen4exp_ple::set_input`):
  - the conv's dilation is `ple.ngram_size` (3) and its taps `ple.conv_kernel` (4), so the history is 9 tokens, as
    Flash Next's; `out[c, t] = sum_k w[k, c] x[c, t - (K - 1 - k) * dil]`, then silu;
  - the gate's scale is 1 / sqrt(n_embd): 2048 here, not 2560;
  - the n-gram window: a missing predecessor (before the sequence) and everything at or before an EOS read as EOS;
    the token's own EOS does not cut. The EOS is `ple.eos_token_id` = **248044** (`<|endoftext|>`, the pad token), not
    the chat EOS 248046;
  - image rows hash `ple.image_token_id` (248056); a file without that key falls back to the EOS;
  - an FP8 table may carry `per_layer_token_embd.scale` (F32), applied after the gather. Not in Qwen4's files.
- **MoE** (`build_layer_ffn`): softmax over all 256 router logits, the top 8, their weights renormalized to sum 1
  (`norm_w`); `expert_weights_scale` is absent from the file, so nothing more. The shared expert is scaled by
  sigmoid(`ffn_gate_inp_shexp` · x). As Flash Next.
- **QSA's own-block rule** (`set_input_kpool`, in order mode): a token at rank r in its sequence sees the
  floor((r + 1) / 4) complete blocks, its own block among them when it completes it (that block then competes by score
  like the others; it is not forced in), and the tail: the last (r + 1) % 4 cells, its own cell included, always kept.
  The top min(n_blocks, 2048 / 4 = 512) blocks by score. inferzero's `qsa_score` (nv = (pos + 1) / QR) and the
  selection without `QSA_OWN` do the same; `QSA_OWN` is the QSA 27B's rule only.
- **The attention's q / gate split** (`build_layer_attn`): `attn_q` [2048, 8192] holds, per head, 256 query values then
  256 gate values (interleaved per head, not two halves); q / k RMS-normed per head, IMRoPE on 64 dims, scale
  1 / sqrt(256) (no `attention.scale` key), the output times sigmoid(gate). As Flash Next.
- **Hyper-connections:** the fused `down_inject` product is scaled by 1 / hc before the split, as the separate pair is;
  the final mixer has no inject rows. As Flash Next.
- **MTP:** one full-attention QSA layer; `eh_proj` on [enorm(e) | hnorm(h)] per stream, `hnorm` one row per stream;
  its own head mixer (`nextn.hc_head_*`), the model's output matrix. unsloth's files hold it in the model file
  (`blk.40`, `nextn_predict_layers` 1); a separate `mtp-*.gguf` is the same block.
- **Loader only:** the fused tensors (`create_merged`: the fused name, else the pair); `create_tensor_qkv` for the
  attention layers would also take a fused `attn_qkv`, which no Qwen4 file has.

### unsloth's UD-IQ4_XS, part 1's header (read 2026-12-04, during the download)

41 blocks (40 + the MTP block), 911 tensors in part 1, 912 in all (part 2: the PLE table). Types: experts' gate / up
IQ4_XS, down Q4_K; `attn_qkv_gate` Q5_K, `ssm_beta_alpha` Q8_0, `ssm_out` Q8_0; `hc_*_down_inject` Q8_0 [8192, 260],
`hc_*_up` Q6_K; the router F32, `ffn_gate_inp_shexp` F32; `ple_key` / `ple_value` **BF16** (not Q4_K: that is
ggml-org's file), `ple_conv1d` F16; the indexer BF16; the MTP block Q5_K. The chat template is the one described in
point 4 above; `general.sampling` temp 1, top_p 0.95, top_k 20.

### What step 0 changed for this

- `src/gguf.h` `split_fused`: a fused tensor is added as the two tensors it holds, views of its rows under the names the
  loaders read (`attn_qkv` | `attn_gate`, `ssm_beta` | `ssm_alpha`, `hc_*_down` | `hc_*_inject`), kept out of the
  file's own list so the packer and byte counts see each fused tensor once. Beta-first in the file becomes our
  alpha / beta stack by name, with no swap of halves to get wrong. `tools/ref_forward.cpp` reads them the same way.
- `hp.qwen4` (40 layers of 2048), for the names and defaults; everything else was read from the metadata already
  (PLE head size, conv taps, EOS, QSA).
- The F32 router kept as f32 rows in precise mode (`gemv_bf16 -DW_F32`), not cut to BF16.
- The tokenizer's `qwen4` pre: Qwen3.5's split with `ignore_merges`.
- The chat template (`src/chat.h` `render_qwen4`) and the server's effort words, preserve_thinking and forced
  `</think>`.
- The HC shape check takes 4 × 2048 (any HC × E up to 10,240 in eight slices of whole superblocks), and `hc_up1` writes
  the inject logits past the padded low rank (N 272 against KP 256; Flash Next's N 336 stays under its KP 512).
- The server's scan lists a Qwen4 file as unsupported (section 5): `-m <file>` and runz still load it, for the tests.
  Since 2026-12-04 evening (the user) it is offered as experimental on this path instead, for users to test. The
  catalog's note and a warning at load say so. The shared-layer version replaces it.

## 2. How it is built: the shared layer's pilot, with its own bit-for-bit baseline

The plan of 2026-11-30 made the 27B the pilot of Phase 2, because the 27B could be proven bit for bit on the simplest
chain before a new model, checked by KL only, used the layer. The user's order now puts Qwen4 first, on the shared
design. The same safety is kept this way:

- **Step 0 runs Qwen4 on today's code** through Flash Next's path. This is mostly code the shared design needs anyway:
  the loader, the tokenizer, the template, the catalog and the f32 reference. Its logits are checked against the f32
  reference (KL ≤ 0.015 over hundreds of positions) and its greedy text against llama.cpp. The golden hashes it
  records are the **bit-for-bit baseline** for every later step. **Step 0 is a reference only** (the user,
  2026-12-04): it is never released for Qwen4. Users get the model once every part runs on the shared layer.
- **Phase 2 is then built with Qwen4 as the pilot.** Each part moves Qwen4 onto the shared layer and must give step
  0's logits bit for bit, so a new model gets the same proof the 27B would have given.
- **The 27B follows as the second model on the parts**, bit for bit against its own golden, and the plan continues as
  written: item 7, Spark-X, Flash Next and the rest. Flash Next's turn becomes small, since Qwen4 brings its blocks.

What the pilot brings into the shared layer, in Phase 2's order (design-shared-gemm.md; design-model-parity.md
section 2):

1. **The catalog, the planner, the budgets and the route table**: every Qwen4 product as a `GemmOp`.
   - First slice (`phase2/plan`, 2026-12-04):
     - `plan_dense` picks a dense matrix's route with today's tests, and `matmul1` runs it through one function per
       route.
     - The catalog entries carry selectors: product kinds and shape classes.
     - With `ARC_GEMM_SHARED=1` and `ARC_GEMM_PLAN=1` (the check mode), the layer reports a plan with no catalog
       entry, and a product kernel launched outside the layer. Qwen4 shows neither, both prompt and generation.
       Without the plan log the layer runs no checks, so an off / on A/B measures the layer.
     - Bit for bit against step 0's golden, off and on.
   - Second slice (`phase2/params`, 2026-12-04):
     - `gemm::Plan` carries the route's parameters (`GemvParams`, `GemvMtParams`, `TileParams`): rows per
       sub-group, split-K, the reads ahead, the register file, the tile's tokens, column groups, pieces, token tiles
       and row sweep. `plan_dense` computes them with today's rules; the route functions only read them.
     - The CPU's share (`ARC_HOST_CPU`) is a route of the plan, picked before any GEMV value is chosen.
     - Bit for bit against step 0's golden, off and on.
   - Third slice (`phase2/kinds`, 2026-12-05):
     - Each GPU kind has an entry of defaults (`zero/gemm/kind_defaults.h`): the 16-lane cards' GEMV rules, the
       one-token rows by type (a B60 / B65's 1,280 threads, a Max), the register file and the W8 tile's values. The
       facts that vary inside a kind are inputs: DPAS offered, the thread count, MoE.
     - `zero/xe2/engine_xe2.h`'s helpers read the entry in place of the trait expressions; a switch set by hand
       still wins.
     - `tests/test_gemm_params.cpp` checks the entries against the expressions they replaced: every kind, DPAS on
       and off, 29 switch settings, 8,352 cases, all equal.
     - Bit for bit against step 0's golden, off and on.
   - Last slice (`phase2/budgets`, 2026-12-05): the budgets' activation-bytes and host-µs columns.
     - Each dense product's activation bytes come from its plan (`gemm::act_bytes`, `zero/gemm/gemm_op.h`): the int8
       rows with their scales it reads and the f32 output it writes, the rows being the route's (one or two for the
       GEMV, T or 2T for 2-8 rows, the padded rows for the tile, plus a read and write of the output per split-K piece
       after the first).
     - `ARC_LAUNCH_STATS=1` sums them; runz prints them a token and a prompt chunk, next to the host's µs a token.
     - `tests/launch_budget.txt` has three optional columns (activation bytes a token, a 512 chunk, host µs a token);
       `tests/test_launch_budget.ps1` checks the bytes exactly and the host time against 1.5 times its row.
     - Bit for bit against step 0's golden, off and on.
2. **The dense tile and GEMV strategies**:
   - the attention and DeltaNet projections;
   - the hyper-connection products (f32 / BF16 today, `hc_gemm_f32`);
   - the PLE key and value;
   - the head.

   Done in `phase2/dense` (2026-12-05), bit for bit against step 0's golden, off and on:
   - **The strategy files** (`zero/gemm/strategies/`, parts of the Engine class included by `layer.h`):
     - `gemv.h`: one token, 2-8 rows, and gate + up in one launch. It holds the rows rules, split-K, the plans
       (`plan_gemv`, `plan_gemv_mt`) and the route functions (`mm_gemv`, `mm_gemv_mt`, `gemv_gu`).
     - `tile.h`: the prompt chunk's W8 tile (`plan_tile`, `mm_tile`).
     - `f32.h`: the f32 / BF16 products.
   - **Moved out of `zero/xe2/engine_xe2.h`** with their switch reads, without the `xe2_` prefix, since they serve
     every GPU kind:
     - into `gemv.h`: the reads ahead (`gemv_pf_kind`), rows by thread count (`gemv_threads`,
       `gemv_rows_by_threads`, `gemv_mt_rows_by_threads`), the register file switches, the small work-groups and the
       sign table;
     - into `tile.h`: the column groups (`tile_cg_for`);
     - into `layer.h`: the 128-register rule (`gemm_grf128`).
   - **The attention and DeltaNet projections** already went through `linear` and `plan_dense`. They now run on these
     files' plans and route functions.
   - **The f32 / BF16 products** (the HC mixers' `hc_gemm_f32`, the PLE key and value, the f32 router, DeltaNet's
     f32 alpha / beta) were Phase 1 bodies. Each is now a planned product (`gemm::F32In`):
     - `plan_f32` picks gemv_bf16 (1 x 1 up to 8 rows, 4 x 4 beyond) or hc_gemm_f32's tiles from the caller's
       `tiles_from`;
     - `mm_f32` runs the same kernels, options and grids as before.
   - **The head is a fact of the plan** (`GemvParams::head`, `GemvMtParams::head`). Its softcap, argmax and the
     split-K / probe exclusions are read from the plan, not from the weight's address in the route functions.
   - Gemma 4's router, Inkling's controllers and DSpark's f32 products stay bodies until their models' turns.
3. **ExpertTiles for its MoE** (256 x 512, Q4_K / Q6_K / IQ types). This part was item 7's (Inkling + the 35B's
   experts); it moves forward because the pilot is a mixture-of-experts model. The 35B shares the expert shape, so it
   is the second model through it.

   Done in `phase2/experts` (2026-12-05), bit for bit against step 0's golden, off and on:
   - **The strategy file** `zero/gemm/strategies/expert.h`:
     - `plan_experts` plans a MoE layer's experts once per chunk with layer_moe's rules, unchanged and in the same
       order. The plan (`gemm::ExpertParams`) holds the routes of gate / up and of the down projection, the tile
       (`tm`), the rows a sub-group, the per-tile options (ASCT, GU2, Q2F, register files), moe_rg's work-groups and
       moe_gemm's work-group shape.
     - The route functions only read the plan:
       - `mm_expert_small_gu` / `_dn`: the per-tile kernels (the `gateup_q` / `down_q` lambdas before);
       - `mm_expert_tile_gu` / `_dn`: the GSQ experts' per-tile kernels;
       - `moe_rg`, `moe_gemm` and `moe_gemm_kernel`, moved from `engine_moe.h` and `engine_setup.h`.
     - `layer_moe` keeps the routing, the expert cache's split token, the CPU's share and the combine. It goes from
       921 to about 450 lines.
   - **Each GPU kind's expert defaults** are columns of its entry in `zero/gemm/kind_defaults.h`:
     - the per-tile rows: gate / up 1 and down 4, or 4 and 8 on a Max;
     - moe_gemm's column groups: 1, or 4 on a Max;
     - moe_gemm's 128-register tiles: B-series with DPAS offered.

     They were `xehpc_on()` expressions in `engine_moe.h` and `xe2_moe_grf` in `zero/xe2/engine_xe2.h`. The register
     file's switch read moved with it (`moe_gemm_grf`). `tests/test_gemm_params.cpp` checks every kind against the old
     expressions, the MoE switches included.
   - **Not moved:** `zero/xe2/engine_moe_xw.h` holds moe_rg's XMX form (opt-in `ARC_MOE_RG_XMX`, its first-use check).
     It is XMX code, not a per-kind default. The Inkling kind tests (`ink_alch`, `ink_bseries`) stay in `engine_xe2.h`:
     attention reads them too. The experts' plan reads them.
   - **The check mode** prints each expert plan with its values; the experts' route still comes from the plan, not
     from a catalog search, as before.
4. **The submission layer with replay** for every model, as the plan requires. Qwen4's done condition: 0 fallbacks
   on the B-series. **Replay part: removed 2026-12-05 (the user)**: slower than the immediate list on Qwen4 on two
   Pro B60s and a Pro B50 (-0.6 to -5 %), so there is nothing left to fall back from.
5. **The DeltaNet chain and the attention on the shared tile functions**, QSA's indexer included. Then, as its own
   KL-checked step, **the rotated k8v4 KV cache** (int8 K, V rotated per head and stored in 4 bits; plan section 5g
   lever 12, moved here by the user on 2026-12-04). It is opt-in first, checked on QSA's own cache, with KL token by
   token after 2K, 32K and 128K prompts.
6. **The hyper-connection mixer and PLE as blocks** with the parity contract:
   - the state description: the KV of 10 layers, QSA's pooled keys, DeltaNet's state and conv tails, PLE's conv state;
   - the split rules: tensor parallel as Flash Next's, and the layer split, new for this family;
   - drafting: MTP and copy drafting;
   - sessions.

Every step: bit for bit against step 0, the launch budget (a Qwen4 row added at step 0), gemm_check, no new spills
(the fixed `kernel_isa`, with `-DriverIgc` for Windows), and the iGPU path unchanged.

## 3. Step 0 in detail (one Developer branch: `feat/qwen4`)

1. **Read the rest of llama.cpp's `qwen4exp.cpp`**: build_layer_attn, build_layer_attn_linear, build_ple (the conv's
   dilation and the n-gram EOS reset), the MoE call (softmax, top-k renorm), QSA's own-block rule. Note each
   difference from flash-next-spec.md in this file.
2. **Loader** (`engine_load.h`, `engine_flashnext.h`):
   - the fused names with the pair as fallback; beta | alpha swapped into our order;
   - PLE head size from the metadata; CPU row decode for Q5_0, Q5_1, IQ4_NL, Q8_0 and BF16 tables;
   - Q4_K PLE projections, the F32 router, the BF16 conv;
   - split GGUF (unsloth's two parts; Flash Next's path has it).
3. **`hp.qwen4`** from the shapes, and each Flash Next-only default checked: `--fast` / precise, `fn_ab32`, the HC
   F32 modes, chunk, context and the catalog's applies words. Qwen4's default must hold KL ≤ 0.015.
4. **Tokenizer:** pre `qwen4` → Qwen3.5's regex + `ignore_merges`, checked token for token against llama.cpp on a
   mixed text (code, CJK, combining marks).
5. **Server:** the Qwen4 template with the reasoning effort mapped from `reasoning_effort` / `--think-budget`, and
   `preserve_thinking`; the tool-call parser (XML form); a catalog entry for Windows and Linux, hidden until the
   shared-layer version is done (step 0 is not released).
6. **Vision:** the Qwen3-VL encoder from a BF16 / F16 / F32 mmproj with output 2048; image rows take the PLE token
   248056 as Flash Next's do.
   - Done in part 2 (`feat/qwen4-p2`). unsloth's mmproj-BF16 runs on the encoder's f16 path as it is (no BF16
     value outside f16's range). The f32 reference now takes image rows: `REF_EMB` plus `REF_POS`, each position's
     (t, h, w), rotated as llama.cpp's IMROPE, the QSA indexer's pooled keys at their block's first member. A
     640x400 picture, 32 greedy steps: KL 0.00091 mean, 0.0086 max, the same top token 32 / 32.
   - llama.cpp b12973's mtmd answers differently from the third token ("displays" where the reference gives
     "is" 0.825 and "displays" 0.028). Its prompt, image markers, M-RoPE positions, PLE image id and stream copies
     equal ours by reading its source. The cause is on its side and was not found. The same check with Qwen3.6-35B
     (the same encoder shape) and Qwen3.5-4B agrees with llama.cpp.
   - Found on the way: the GPU's QSA indexer (`qsa_pool` / `qsa_q`) rotates with 1-D cache positions, not the image
     rows' M-RoPE ones. It matters for image prompts past QSA's dense range only (Qwen4 and Flash Next); text is
     unaffected. Fixed on its own branch, `fix/qsa-mrope`.
     - The indexer now takes the same (t, h, w) sections as the main attention.
     - A tail block keeps its first member's offsets in 16 bytes after its keys.
     - With top-64 forced, the KL against the reference with image rows falls from 0.0128 to 0.0073 (max 0.079 to
       0.051), and the same top token goes from 31 / 32 to 32 / 32.
     - The shared-layer version must keep this: the indexer's positions come from the same per-row table as the
       attention's.
7. **MTP:** the `mtp-*.gguf` sidecar through Flash Next's path (`engine.h` ~592).
   - Done in part 2: `--mtp-model mtp-Qwen4-35B-A3B-Q8_0.gguf` replaces the file's own blk.40 (Q5_K) with the
     sidecar's (Q8_0). Its experts are pinned on the GPU (0.80 GiB), and it gets an expert file of its own
     (`ExpertStore::fp_extra`), so the default run's 18 GB file is left as it is. Acceptance: 47.7 / 61.3 % (chat /
     code), against the in-file block's 47.6 / 59.5 %, at 0.73 GiB more. No gain, so it is not offered to users. The
     shared layer's drafting design decides whether it stays.
   - Without `--mtp-model` nothing changes: Qwen4's golden hashes equal part 1's.
8. **f32 reference** (`tools/ref_forward.cpp` qwen4exp_layers): Qwen4's shapes and names. Then KL ≤ 0.015 and the
   same top token ≥ 98 % (reference near-ties apart) token by token over hundreds of positions, reporting the max.
   Greedy text equal to a llama.cpp build at or after 74e7f446 (the local builds in `C:\Users\rizag\llama-builds` are
   older: a new one is needed).
9. **Golden hashes, the launch budget row, gemm_check's shapes;** `--slots-check`, `--snap-test`; the kit's model
   list.
   - The launch budget row went in with part 2: 892 launches a token (floor 403), 1,688 a 512-row chunk. gemm_check's
     shapes and the kit's list come with Phase 2.
10. **Docs:** the CHANGELOG and a before-after row with the KL. models.md, USAGE.md and CONTRIBUTING 3.2's table
    row wait for the shared-layer version, the one users get.

Not in step 0: the layer split for this family (Phase 2's contract), and speed work. Generation speed should land
near the 35B's, less the hyper-connection mixers' cost, plus 16 SSD row reads a token for PLE.

## 4. What the laptop needs

The model must run from C: (D: hangs under random access). The files in use (the user, 2026-12-04): unsloth
UD-IQ4_XS with the MTP Q8_0 and the mmproj BF16, downloaded with `scripts\hf-get.ps1` after the Flash Next package and
three expert files were deleted to make room. ggml-org's Q4_K_M can follow, with the user's OK. The sizes:

| File set | Model | PLE table | All |
|---|---|---|---|
| unsloth UD-IQ3_XXS | 17.2 GB | 11.5 GB (IQ4_NL) | 28.7 GB |
| unsloth UD-IQ4_XS | 20.5 GB | 11.5 GB | 32.0 GB |
| unsloth UD-Q4_K_M | 23.7 GB | 11.5 GB | 35.2 GB |
| ggml-org Q4_K_M | 36.0 GB in one file (PLE Q5_0 14.1 GB) | | 36.0 GB |

Plus the MTP sidecar (Q4_K_M 1.3 GB, Q8_0 2.0 GB) and the mmproj (BF16 0.9 GB). Two file sets are worth having: one
of unsloth's (the split form, IQ4_NL PLE) and ggml-org's (the single file, Q5_0 PLE), so both loader forms are tested.

## 5. Decided (the user, 2026-12-04)

- Qwen4 is Phase 2's pilot, before the 27B, on the shared design.
- Step 0 runs it through Flash Next's path as the **reference only**: the bit-for-bit baseline for the parts that
  follow. Every part then moves onto the shared layer, and the old path is never released for Qwen4.
- The files: section 4. Progress is posted on GitHub #135.
