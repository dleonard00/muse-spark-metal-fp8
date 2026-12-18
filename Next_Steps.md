# `Next_Steps.md` — Post-Phase 13 Headroom & Next-Horizon Roadmap (`muse-spark-metal`)

**Current Locked Engine:** Phase 13 Production Engine (`966eff8`, `.metallib` SHA-256 `990c09662614e980ea88290b3ba493cc7990533264c73fd95ac80c3d8f300f28`, `--mode exact --kv bf16` default)  
**Cluster:** 2× 512 GiB Apple M5 Ultra Mac Studios (`bottom` + `mac-rank1`) over dual-rail Thunderbolt 5 RDMA (`rdma_en13` + `rdma_en4`)

---

## Executive Summary: Is There Still Progress We Can Make?

**Yes — selectively, in four concrete, untested lossless engine areas**, though the gains are now smaller and more targeted than Phases 11–13 (`+4%` to `+15%` per lever rather than `+25–30%` leaps).

Why? Because Phases 11–13 already saturated the single biggest bottleneck: `moe_gpu` (`58.13 ms` at `B=8`) now runs at **`99–100%` of M5 Ultra's `985 GB/s` physical DRAM ceiling** (`971–1,010 GB/s` measured on cold slabs), `router_gemv_f32` is down to `1.13 ms`, and `flash_decode_nax_splitk` is down to `5.45 ms` at `4K` (`7.05 ms` at `32K`). Any further lossless progress must target **draft overhead**, **MoE-aware tree sizing at `T=0.6`**, the **remaining dense BF16 bandwidth gap (`625–758` vs. `985 GB/s`)**, and **prefill RDMA/memcpy serialization**.

### Current Position vs. Remaining Headroom (`--mode exact --kv bf16`)

| Workload (`--mode exact --kv bf16`) | Phase 10 (`cb34eaa`) | **Phase 13 Final (`966eff8`)** | Remaining Lossless Target | Primary Untapped Bottleneck |
|---|---:|---:|---:|---|
| **`c1` Greedy Decode (`4K`, `T=0.0`, `K=7`)** | `44.21 tok/s` | **`57.61 tok/s`** *(peak `58.37`)* | **`~62–66 tok/s`** *(`+8–15%`)* | `11.58 ms` TP=2 FP8 draft (`11` CBs + `11` RDMA) & dense BF16 (`758` vs `985 GB/s`) |
| **`c1` Open-Ended Decode (`T=0.6`, 6-rep med)** | `20.35–21.86 tok/s` | **`27.79 tok/s`** *(peak `40.82`)* | **`~31–35 tok/s`** *(`+12–25%`)* | Fixed `B=16` tree pays `E_union(16)=102` experts (`+44 ms`) even on high/low-conf steps |
| **`c1` 4-Domain Spec Mean / Med (`T=0.6`)** | `28.11` / `29.13 tok/s` | **`33.24` / `33.19 tok/s`** | **`~37–41 tok/s`** *(`+12–23%`)* | Same fixed `B=16` MoE tax + dense BF16 at `B=16` (`629 GB/s` vs `985 GB/s`) |
| **`c4` Concurrent Aggregate (`T=0.6`, 4 streams)** | `47.06–49.95 tok/s` | **`57.03–59.56 tok/s`** | **`~64–70 tok/s`** *(`+12–20%`)* | `~15–17 ms` TP=2 draft + uncalibrated per-stream `K=5` + dense BF16 (`622 GB/s`) |
| **Cold Prefill (`4K` raw / `32K` HTTP)** | `835.87` / `738.6 tok/s` | **`929.21` / `810.1 tok/s`** | **`~1,050–1,130` / `~900–960 tok/s`** *(`+12–22%`)* | Serial `memcpy → RDMA → neon_add` in `rdma_allreduce_sum_bf16` on `134 MiB` `moe_down` |
| **HTTP Short-Prompt Prefill (`~3K` / `4K`)** | `629.5 tok/s` | **`668.4 tok/s`** | **`~740–780 tok/s`** *(`+11–17%`)* | Synchronous `DFlash2` `ingestContext` (`~350 ms`) runs before emitting Token #1 |

---

## Ranked Untested Lossless Levers (Highest ROI First)

### Priority 1: Double-Buffered / Zero-Copy Pipelined `rdma_allreduce_sum_bf16` + Post-Token-1 `DFlash2` Ingest — **Est. `+12%` to `+22%` Cold Prefill (`4K`: `929 → ~1,050–1,130 tok/s`, `32K`: `810 → ~920+ tok/s`, 100% Bit-Exact)**

**Concrete evidence from [`native/rdma_transport.c`](native/rdma_transport.c#L899-L916) & `p13-audit`:**
- `p13-audit` measured total 4K GPU kernel time at **`2,632.6 ms`**, whereas real 4K wall time is **`4,408 ms`** — a **`1,775 ms` gap**.
- Inspecting [`rdma_allreduce_sum_bf16`](native/rdma_transport.c#L899-L916) reveals why `134.2 MiB` `moe_down` AllReduces (`17 × 8 MiB` chunks × `124` halves = `2,108` chunks) take `~16 ms` instead of `~10 ms`: every single `8 MiB` chunk executes **strictly sequentially**:
  1. Single-threaded `memcpy(ctx->send_buf, in_ptr + off, 8 MiB)` (TB5 wire idle!)
  2. `exchange_slot(ctx, 8 MiB)` (CPU idle!)
  3. `neon_add_bf16(send_buf, recv_buf, out_ptr + off, 4M)` (TB5 wire idle!)
- **Concrete fixes:**
  1. **Zero-copy RDMA registration of `scratch.moe_down` / `scratch.branch_buf` (or ping-pong `send_buf[2]`/`recv_buf[2]` pipelining):** Eliminates `20.8 GiB` of serial CPU `memcpy` per 4K prefill and overlaps `neon_add_bf16(chunk i-1)` concurrently with `exchange_slot(chunk i)`. Cutting `moe_down` AllReduce from `~16 ms` to `~10–11 ms` lets `--prefill-v4` once again hide **100% of RDMA** behind GPU compute.
  2. **Defer `DFlash2` `ingestContext` until *after* emitting Token #1 (on HTTP streaming requests):** Right now `ingestContext` (`~350 ms` on a 2K–4K prompt) blocks TTFT even though Token #1 is already sampled from the target prefill logits. Streaming Token #1 immediately and running `ingestContext` before Draft Cycle #1 cuts HTTP `~3K–4K` TTFT by `~350 ms` (`668 → ~740+ tok/s`) with zero impact on total decode time.
  3. **Software-pipelined `moe_prefill_gate_up_swiglu_nvfp4_bm64_fused` (`1,227 ms` = `46.6%` of GPU prefill):** Adding active-expert tile striping (`stripe_tile_id`) and testing `K=128` unrolled nibble/scale loads can trim another `~100–150 ms` on 4K prefill.

- **Effort:** Low–Medium (1–2 days, pure C in `native/rdma_transport.c` + small scheduler reorder in `src/engine.zig`).
- **Risk:** Near zero (100% bit-exact BF16 output).

---

### Priority 2: TP=1 Replicated NVFP4 `DFlash2` Draft on Rank 0 — **Est. `-5 to -6 ms/cyc` on `c1`, `-8 to -10 ms/cyc` on `c4` (`+4%` to `+8%` Decode, `~0 GiB` Net Extra RAM, 100% Lossless Target)**

**Concrete evidence from `p13-audit` & [`src/speculative.zig`](src/speculative.zig#L2943-L3074):**
- `DFlash2` currently runs sharded TP=2 in FP8 (`3.94 GiB/Mac`) at **`11.58 ms/cycle`** (`c1`) and **`~15–17 ms/cycle`** (`c4`), yet actual GPU matrix + attention math is only **`6.03 ms`** (`3.61` linears + `1.50` `lm_head` + `0.92` attn).
- The remaining **`5.55 ms` (`48%` of draft time!)** is pure inter-rank orchestration overhead: **11 separate Metal 4 CB submissions (`~2.8 ms`) + 10 RDMA AllReduces + 1 TopK RDMA exchange (`~1.2 ms`) + 20 `bf16_to_fp16` cast barriers (`~0.5 ms`)**.
- **Concrete fix:** Because `DFlash2` is only a **proposal model** (target verification mathematically guarantees 100% lossless output regardless of draft weight format), quantize `DFlash2` linears + draft `lm_head` to **NVFP4** and replicate it **TP=1 on Rank 0 only**:
  - Rank 0 reads **`~3.0 GiB` total** (same DRAM bytes as TP=2 FP8!), while Rank 1 frees `3.94 GiB`.
  - Collapses `11` Metal 4 CBs → **`1` single CB** (`-2.5 ms`), `11` RDMA syncs → **`0` RDMA syncs** (`-1.2 ms`), and `20` FP16 cast barriers → **`0`** (`-0.5 ms`).
  - Target `draft_ms_cyc`: **`11.58 ms → ~5.5–6.5 ms`** (`~2×` faster drafting!).
  - **Kill-switch gate:** Verify NVFP4 `DFlash2` retains `>= 98%` of FP8 `DFlash2`'s `acc_len` (`7.47` at `T=0.0` and `T=0.6` 4-domain mean) before accepting.

- **Effort:** Medium (1–2 days in `src/speculative.zig` + `metal/kernels_gemv.metal`).
- **Risk:** Low (100% lossless target output; keep `--draft-mode fp8` fallback).

---

### Priority 3: MoE-Aware Entropy-Adaptive Tree Budget (`N ∈ {6, 8, 12, 16}`) & Calibrated `c4` Adaptive-K — **Est. `+5%` to `+12%` on `T=0.6` `c1` & `c4` (`+0.0 GiB` RAM, 100% Lossless)**

**Concrete evidence from MoE routing physics & [`src/spec_tree.zig`](src/spec_tree.zig):**
- Unlike dense models where verification latency is nearly flat from `B = 8 → 16`, Muse Spark's 256-expert top-8 MoE scales its unique expert reads sharply with `B`:
  - `E_union(8) = 57.4` unique experts → `verify ≈ 118 ms`
  - `E_union(12) = 81.0` unique experts → `verify ≈ 140 ms` (`+19%`)
  - `E_union(16) = 101.9` unique experts → `verify ≈ 162 ms` (`+37%`)
- Right now, `--spec-tree-16` **always** verifies a full 16-node tree (`~162 ms`) on every `T=0.6` step — even when:
  1. **High confidence** (e.g., `DFlash2` top-1 prob `p_0 > 0.85` and `p_1 > 0.80`): an 8-node linear chain already achieves high acceptance in `118 ms` instead of `162 ms` (**`-44 ms` saved per cycle**!).
  2. **Very high entropy** (`p_0 < 0.25`): deep branches beyond depth 2–3 have `< 2%` survival probability yet force `+40` extra MoE experts to be loaded from DRAM.
- **Concrete fix:** Keep the proven SpecInfer without-replacement proposal distribution (which beat EAGLE-2 Dirac top-C in Phase 11 Wave 2!), and dynamically pick the tree budget `N ∈ {6, 8, 12, 16}` maximizing expected throughput `E[accepted(N)] / T_verify(N)` using our exact measured `T_verify(N)` curve (`< 0.02 ms` on CPU). Similarly, calibrate `--adaptive-k` in `c4` so low-confidence streams trim `K` from `5 → 2..3`, reducing batch-wide `E_union(B_total)`.

- **Effort:** Low (1 day, pure CPU in `src/spec_tree.zig` & `src/speculative.zig`).
- **Risk:** Zero (`verifyTree` mathematically guarantees exact target distribution).

---

### Priority 4: Close the Remaining Dense BF16 Decode Bandwidth Gap (`625–758` → `~900 GB/s`) — **Est. `-5 to -10 ms/cyc` (`+4%` to `+7%` `c1`/`c4`, 100% Bit-Exact)**

**Concrete evidence from `p13-audit` (16 × 256 MiB GPU-first-touched cold slabs):**
- `moe_verify_v3` sustains **`971–1,010 GB/s`** (`99–100%` of M5 Ultra's `985 GB/s` ceiling).
- The 4 dense BF16 projections (`21.84 GiB/62L`, physical floor `22.17 ms`) currently take **`28.82 ms` at `B=8`** (`758 GB/s`) and **`34.71–35.13 ms` at `B=16..24`** (`622–629 GB/s`) — especially `pre_expert_proj` (`N=4096`, `556 GB/s` at `B=16`) — leaving **`6.6–13.0 ms/cycle`** of pure DRAM headroom.
- **Concrete fix:**
  - Replace Apple's generic `tensor<device bfloat>` K-loop inside `gemm_bf16_nax_16x32` / `32x32` with an explicit **software-pipelined TG-buffered `smW` + `smX` NAX kernel** (or high-occupancy **2-row/SG `gemv_bf16_mb_2r`** with `ulong4` / K-split for `M=2..8` and `N=4096`), plus a fused scalar-hoisted `lm_head_sharded_bf16_mb` (`2.45 → 1.90 ms` at `M=8`).
  - **Kill-switch gate:** Must beat `28.82 / 34.71 / 35.13 ms` by `>= 5 ms/62L` on 16 cold slabs before touching `engine.zig`.

- **Effort:** Medium (1–2 days in `metal/kernels_gemv.metal` & `metal/kernels_prefill.metal`).
- **Risk:** Low (easy cold-slab A/B + FP64 KLD check).

---

## Step-Change Horizon (Beyond Lossless Single-Model Engine Tuning)

To go meaningfully beyond `~65 tok/s` (`T=0.0`) / `~35 tok/s` (`T=0.6`) / `~1,130 tok/s` prefill on this model, the lever is outside lossless kernel engineering:
1. **Stronger / `T=0.6`-Calibrated Draft Checkpoint (e.g., future DFlash3 or Target-Distilled Drafter):** Closes the `2.07×` gap between `T=0.0` (`57.6 tok/s`) and `T=0.6` open-ended (`27.8 tok/s`) with zero engine changes.
2. **Opt-In Quantization Already Built & Ready:**
   - **Faster decode (`--mode nvfp4`):** Already live in [`cluster.toml`](cluster.toml) as `muse-spark-metal-nvfp4` (`--ctx 262144`): **`65.44–66.14 tok/s`** (`3.15×` vs. `mlx-vlm`), **`933.6 tok/s`** 4K prefill, `95.3%` Top-1 / `100%` Top-5.
   - **512K+ ultra-long context (`--kv fp8`):** Already implemented (`KLD = 0.0178`, `100%` Top-5), halving KV RAM & bandwidth so `--ctx 524288` fits cleanly under macOS's `~285 GiB` wired-eviction ceiling.
3. **4× M5 Ultra Mac Studio Cluster (`TP=4`):** Halves per-node MoE DRAM footprint and doubles aggregate DRAM bandwidth to `~4 TB/s` (`~95–115 tok/s` greedy decode, `>1,500 tok/s` prefill).

---

## Proven Dead Ends (Do Not Repeat)

Empirically tested and rejected on dual 512 GiB M5 Ultra Mac Studios across Phases 6–13:
1. **Metal 4 `[queue waitForEvent:]` Lookahead Graphs & `MTLSharedEvent` CPU Spin-Wait (`P10-L1`, `P10-L6`, `P13-spin`):** Triggers GPU power/bandwidth throttling at `255 GiB` (`c1: -20%` to `-30%`), and hybrid CPU spin-polling matched `waitUntilSignaledValue` (`257 µs` vs. `254 µs/CB` over 124 tiny CBs — the floor is Metal 4 firmware scheduling, not kernel wake jitter).
2. **EAGLE-2 Dirac Top-C Tree, Sharpened `T_draft < T_target`, & Standalone/In-Tree 5-Gram Suffix (`P10-L7b`, `P11-L1`, `P11-L5b`):** Tested 2 variants; Dirac top-C loses to SpecInfer without-replacement on flat `T=0.6` distributions, and `T_draft < T_target` increases `TV(p, q)` — neither beat `--spec-tree-16`.
3. **1,152 B NVFP4 Super-Blocks (`P11-L3`):** Only `+0.3%` to `+1.4%` because GPU-first-touched striped `moe_verify_v3` already sustains `971–1,010 GB/s` (`99–100%` of M5 Ultra's `985 GB/s` DRAM ceiling).
4. **Hardware `metal_fp4_e2m1_format` NAX MoE Prefill (`P11-L4`):** Enforces `K % 32 == 0` (incompatible with NVFP4 `group_size=16`) and ran `-145%` slower even at `K=32` due to per-group cooperative-tensor scale-accumulate overhead.
5. **EP=2 on 2 Nodes / `2×12` `c4` Micro-Batching / TP=2 Pooled `pre/post_expert_proj` (`P10-L2`):** `2×12` increases `E_union` by `+19%` (`+14 ms`), TP=2 pooled projections add 124 AllGathers (`+14.5 ms`), and 2-node EP adds binomial expert skew + 2 AllToAlls per layer.
6. **`16×16` / `32×16` BF16 NAX (`P13`), Split-K Dense NAX w/ Separate Reduce (`P10-L4a`), Low-Occupancy `tg=64` GEMVs (`P6-L1`, `P10-L4b`), & Legacy `flash_decode_shared_kv_v2`:** `16×16`/`32×16` tied `16×32`/`32×32`; `flash_decode_shared_kv_v2` spilled 72 floats/thread (`77.6 ms` at `32K`, replaced by `11×` faster NAX `flash_decode_nax_splitk`).
