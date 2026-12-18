# Optimization Plan & Status — `muse-spark-metal-fp8`

## Active Champion Configuration (`best-config.json`)
- **Precision:** 100% BF16 dense/attention/`L0`/`L61`/Vision/Audio + 60 routed MoE layers (`L1–L60`) in custom `FP8-g32-MSE` (zero 4-bit weights anywhere).
- **Current Champion Launch (`best-config.json`):** `./ms start --ctx 131072` (locking `--spec-tree-nodes 12 --batched-draft-k 4 --adaptive-k-batched --moe-prefill-flat-sw --chunk 4096 --moe-prefill-min 161` on top of `./ms start` defaults: `--mode exact --kv bf16 --paged-kv --max-batch 4 --prefix-cache --radix-draft-cache --spec dflash2 --draft-mode fp8 --spec-tree auto --batched-spec --batched-draft --fused-weights --moe-verify-v3 --moe-decode-v2 --nax-v2 --flash-prefill-v2 --prefill-v3 --prefill-v4 --lm-head-nax --flash-decode-v2 --flash-decode-shared --mm-fast --warmup-on-start`).
- **Gateway Registration:** `[backends.muse-metal-fp8]` (`port 8091`, RDMA `52668`), model `muse-spark-metal-fp8`, aliases `muse-spark-fp8`, `muse-spark-precise`.

## Phase 1 Hill-Climb Ledger (`ledger.jsonl`, `T=0.6`, `--ctx 131072`)

| Run | Change | `c1_decode` | `spec_4dom` | `c4_agg` | `prefill_4K` | `prefill_32K` | `ttft_short` | `mem_peak` | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fp8-baseline` | Initial FP8-g32 port (`N=16`, `k=5`) | `19.03` | `24.96` | `36.21` | `628.9` | `654.5` | `609.7 ms` | `460.05 GiB` | Baseline |
| `fp8-l1-tree12-k7` | `--no-spec-tree-16 --batched-draft-k 7` | `18.54` | `27.59` | `23.14` | `627.6` | `741.8` | `582.0 ms` | `458.99 GiB` | Split (`k=7` hurt `c4`) |
| `fp8-l1b-tree12-k5` | `--no-spec-tree-16` (`N=12`, `k=5`) | `19.50` | `24.34` | `36.25` | `627.7` | `742.8` | `584.4 ms` | `458.70 GiB` | **ACCEPT** |
| `fp8-l2-hoist-4t` | Vectorized `fp8_unpack4_f4` + hoisted dequant + `4T` down | **`25.57`** | **`31.21`** | `45.26` | **`640.3`** | **`768.6`** | **`454.3 ms`** | **`458.59 GiB`** | **ACCEPT (Phase 1 Champion)** |
| `fp8-l3-draft-lm-fp8` | `--draft-lm-fp8` | `23.70` | `29.17` | `50.02` | `639.1` | `768.9` | `451.2 ms` | `459.37 GiB` | Reject (`c1`/`4dom` regressed) |
| `fp8-l4-half4-hoist` | 4-row simultaneous `half4` hoist | `21.39` | `28.45` | `37.50` | `634.5` | `754.2` | `482.9 ms` | `458.28 GiB` | Reject (register occupancy drop) |

## Step 2 Interleaved `Control → Candidate → Control` Speculative Sweep (`ledger.jsonl`, 20 runs, `flags=[]`, `mem_peak < 460 GiB`, `swap <= 0.101 GiB`)

All brackets ran on an idle dual-Mac cluster (`~/apps/ai/gateway/gw unload && ./ms stop` verified) with `<= 3%` non-regression guard across all metrics (`c1_decode`, `spec_4dom_mean`, `c4_aggregate`, `prefill_4096`, `prefill_32768`, `ttft_short_ms`, `warm_prefix_ttft_ms`).

| Sub-sweep / Candidate | Lever Tested | Candidate (`c1` / `4dom` / `c4` / `p4K` / `p32K`) | Neighbouring Controls Avg (`pre`, `post`) | Delta vs Controls | Decision |
|---|---|---|---|---|---|
| **S2-A1** `fp8-s2-tree10` | `--spec-tree-nodes 10` (vs `N=12`) | `17.81` / `28.39` / `43.02` / `641.6` / `767.5` | `c1 24.10` (`24.07, 24.13`), `4dom 27.47` (`26.39, 28.55`) | **`c1 -26.10%`**, `4dom +3.35%` | **REJECT** (`c1` regression) |
| **S2-A2** `fp8-s2-tree8` | `--spec-tree-nodes 8` (vs `N=12`) | `21.94` / `26.38` / `28.98` / `641.0` / `767.2` | `c1 22.68` (`24.13, 21.24`), `4dom 28.73` (`28.55, 28.92`) | `c1 -3.28%`, **`4dom -8.20%`** | **REJECT** (`c1`/`4dom` regressed) |
| **S2-A3** `fp8-s2-tree-off` | `--spec-tree off` (linear `K=7` vs `N=12`) | `24.48` / `27.58` / `45.38` / `640.9` / `767.2` | `c1 22.59` (`21.24, 23.93`), `4dom 30.28` (`28.92, 31.64`) | `c1 +8.39%`, **`4dom -8.92%`** | **REJECT** (fails `<= 3%` guard on `4dom`; tree plateau hit) |
| **S2-B1** `fp8-s2-c4-k4` | **`--batched-draft-k 4`** (`B=20` vs `k=5` `B=24`) | **`22.95` / `31.02` / `48.28` / `638.2` / `769.7`** | `c4 44.97` (`45.52, 44.41`), `4dom 28.77`, `c1 23.21` | **`c4 +7.37%`**, `4dom +7.82%`, `c1 -1.14%` | **ACCEPT (NEW CHAMPION; 6-run `c4` med `45.67` vs 7-run `k=5` `42.75`, `+6.8%`, `82.6–87.3%` of `55.3` ceiling)** |
| **S2-B2** `fp8-s2-c4-k3` | `--batched-draft-k 3` (`B=16` vs `k=5`) | `23.89` / `30.05` / `45.70` / `638.0` / `765.1` | `c4 45.45` (`44.41, 46.49`), `c1 24.68` (`23.34, 26.02`) | `c4 +0.55%`, `c1 -3.20%` | **REJECT** (noise on `c4`, `k=4` superior) |
| **S2-C1** `fp8-s2c-adaptive-k` | `--adaptive-k` on top of `k=4` (bracket 1) | `23.33` / `30.75` / `48.39` / `640.6` / `766.8` | `c4 46.29` (`46.90, 45.68`), `c1 24.12` (`23.08, 25.16`) | `c4 +4.54%`, `4dom +3.45%`, **`c1 -3.28%`** | Retested in S2-D |
| **S2-D1** `fp8-s2d-adaptive-k` | `--adaptive-k` on top of `k=4` (bracket 2 confirm) | `20.39` / `26.90` / `47.51` / `639.5` / `767.7` | `c4 40.29` (`36.52, 44.06`), `c1 22.52` (`23.62, 21.43`) | `c4 +17.92%`, `4dom -0.15%`, **`c1 -9.48%`** | **REJECT** (tree early-stop consistently hurts `c1` `-3.3% / -9.5%`, failing `<= 3%` guard; note batched-only `adaptive_k` is a clean future `c4` lever: `48.39` & `47.51`) |
| **S2-C2** `fp8-s2c-pld` | `--spec-pld` on top of `k=4` | `22.29` / `28.64` / `42.64` / `640.1` / `768.2` | `c1 23.71`, `4dom 30.80`, `c4 45.67` (`45.68, 45.66`) | **`c1 -6.01%`**, **`4dom -7.01%`**, **`c4 -6.63%`** | **REJECT** (regressed all decode regimes) |

### Step 2 Key Takeaways
1. **`--spec-tree-nodes 12` + `--batched-draft-k 4`** is the verified lossless speculative optimum for `FP8-g32-MSE`: reducing `c4` `B_total` from `24 -> 20` (`-10.8%` MoE expert DRAM reads) boosted `c4_aggregate` to **`48.28 tok/s`** (`+7.37%` in direct bracket; `45.67` pooled median across 6 runs vs `42.75` across 7 `k=5` runs, `+6.8%`, reaching **`82.6–87.3%`** of `k=4`'s `55.3 tok/s` physical ceiling) with zero regressions.

## Step 4 Interleaved `Control → Candidate → Control` Prefill Brackets (`ledger.jsonl`, 9 runs, `flags=[]`, `mem_peak < 460 GiB`, `swap <= 0.069 GiB`)

All 3 brackets ran on top of the Step 2 champion (`best-config.json`: `--ctx 131072 --spec-tree-nodes 12 --batched-draft-k 4`, `--chunk 4096`, `--prefill-v4-min 512`, `--no-moe-prefill-nax`). `% of Ceiling` references [THEORY.md](THEORY.md) (`FP8 NAX MFU=0.5`: `4K = 1,445 tok/s`, `32K = 1,332 tok/s`).

| Bracket / Candidate | Lever Tested | Candidate (`p4K` / `p32K` / `ttft` / `wTTFT` / `cTTFT`) | Neighbouring Controls Avg (`pre`, `post`) | Delta vs Controls | `% of Ceiling` (`4K` / `32K`) | Decision |
|---|---|---|---|---|---|---|
| **S4-A** `fp8-s4a-nax-min128` | `--moe-prefill-nax --moe-prefill-min 128` (vs `--no-moe-prefill-nax`) | `621.8` / `739.1` / `454.5 ms` / `550.4 ms` / `2531.1 ms` | `p4K 637.95` (`637.5, 638.4`), `p32K 765.50` (`764.6, 766.4`) | **`p4K -2.53%`**, **`p32K -3.45%`** (`cTTFT -26 ms` vs `ctl1`) | `43.0%` / `55.5%` *(vs ctl `44.1%` / `57.5%`)* | **REJECT** (2-pass `sg4` `BM=64` `gate_up` `mid` round-trip regresses skewed Zipfian 816B prefill despite beating uniform Poisson `hw-bench`) |
| **S4-B** `fp8-s4b-v4min128` | `--prefill-v4-min 128` (vs `512`) | `637.5` / `766.0` / `476.5 ms` / `554.5 ms` / `2545.1 ms` | `p4K 639.55` (`640.5, 638.6`), `p32K 767.20` (`766.9, 767.5`), `ttft 455.85 ms` | `p4K -0.32%`, `p32K -0.16%`, **`ttft -4.53%`** | `44.1%` / `57.5%` | **REJECT** (no prefill win; splitting small `128..510`-tok prompts regressed `ttft_short_ms`) |
| **S4-C** `fp8-s4c-chunk2048` | `--chunk 2048` (vs `--chunk 4096`) | `221.7` / `457.6` / `458.1 ms` / `556.1 ms` / `6654.0 ms` | `p4K 639.05` (`643.3, 634.8`), `p32K 766.45` (`767.9, 765.0`), `cTTFT 2543.9 ms` | **`p4K -65.31%`**, **`p32K -40.30%`**, **`cTTFT -161.57%`** | `15.3%` / `34.4%` *(vs ctl `44.2%` / `57.5%`)* | **REJECT** (`--chunk 4096` amortizes `382.50 GiB/Mac` expert reads `1.68×–2.88×` better than `2048`) |

### Step 4 Key Takeaways
1. **Champion unchanged (`best-config.json` = `fp8-s2-c4-k4`):** `--ctx 131072 --spec-tree-nodes 12 --batched-draft-k 4` (`--chunk 4096`, `--prefill-v4-min 512`, `--no-moe-prefill-nax`) holds at **`638–643 tok/s` (`44.2–44.5%` of `1,445` ceiling)** on `4K` HTTP prefill and **`765–768 tok/s` (`57.5–57.7%` of `1,332` ceiling)** on `32K` HTTP prefill.
2. **Why Track 2 (`--moe-prefill-nax`) regressed on real 816B text (`-2.53%` 4K, `-3.45%` 32K) while winning on `hw-bench` (`+13%`):** `hw-bench` uses uniform Poisson routing (~64 routes/expert = 1 tile), whereas real text has skewed Zipfian expert buckets (`150–400` routes/expert), where 2-pass `sg4` `BM=64` `gate_up` re-reads `X` and round-trips `mid` through DRAM per tile (`BM=32` 1-pass did slightly improve `warm_prefix_cold_ttft_ms` `2557 -> 2531 ms`, `-1.0%`). Because `--moe-prefill-nax` is cleanly flag-gated (off by default), zero production regression occurred.
3. **Next Steps:** Move to **Step 5 (`/boost` Track 3: Streaming Decode & Verify Kernels)** and **Step 6 (`/boost` Track 1.3: Lossless Pruned BF16 Draft `lm_head`)**.

## Step 7 Interleaved `Control → Candidate → Control` Final Brackets (`ledger.jsonl`, 8 runs, `flags=[]`, `mem_peak <= 459.98 GiB`, `swap = 0.061 GiB`)

| Bracket / Candidate | Lever Tested | Candidate (`c1` / `4dom` / `c4` / `p4K` / `p32K` / `ttft`) | Neighbouring Controls (`pre`, `post`) | Delta vs Controls | Decision |
|---|---|---|---|---|---|
| **S7-A** `fp8-s7a-decv4` | `--moe-decode-v4` (`B=1` `sm_fp8_lut[256]`) | `21.55` / `30.87` / `45.16` / `641.0` / `767.9` / `646.7 ms` | `ctl1` (warm): `c1 23.81`, `4dom 30.51`, **`c4 48.74`**, `ttft 454.4 ms` (`ctl0` cold-start glitch `13.33`) | `ttft -35.0%` vs avg; no win vs warm `ctl1` on `c1`/`c4` (`B>=2` stays on `v3`) | **KEEP OPT-IN (OFF by default)** *(verified `+4.2%`/`+9.4%` cold-slab `B=1` win; `0` bit diffs)* |
| **S7-B1** `fp8-s7b-vocab32k` | `--draft-vocab-top 32768` (lossless pruned BF16 draft head) | `18.11` / `25.32` / `25.77` / `637.2` / `764.2` / `454.0 ms` | `c1 21.30` (`23.85, 18.76`), `4dom 30.26`, `c4 43.53` (`44.46, 42.61`) | **`c1 -15.00%`**, **`4dom -16.31%`**, **`c4 -40.81%`** | **REJECT** (draft acceptance loss outweighs `2.4 ms` head savings) |
| **S7-B2** `fp8-s7b-vocab64k` | `--draft-vocab-top 65536` (lossless pruned BF16 draft head) | `21.84` / `26.04` / `40.81` / `638.0` / `767.8` / `456.3 ms` | `c1 20.36` (`18.76, 21.96`), `4dom 29.29`, `c4 43.41` (`42.61, 44.21`) | `c1 +7.27%` (`< ctl2`), **`4dom -11.10%`**, **`c4 -5.99%`** | **REJECT** (fails `<= 3%` guard on `4dom` & `c4`) |

### Final Locked Production Defaults (`./ms start --ctx 131072` & `best-config.json`, Commit `be07f4e`)
- Locked **`--batched-draft-k 4`** (alongside `--spec-tree-nodes 12`, `--chunk 4096`, `--prefill-v4-min 512`, `--moe-prefill-min 161`, `--no-moe-prefill-nax`, `--no-moe-decode-v4`, `--no-draft-vocab-top`) directly into `./ms start` and `best-config.json` (`launch: ["./ms", "start", "--ctx", "131072"]`).
- **Clean-Checkout Qualification (Step 7.3 on Commit `be07f4e` — ALL PASSED):**
  - [x] **101/101 Unit & GPU Tests PASS** (`K_GU=4096/N_GU=2048` 0-bit-diff parity, all 254 FP8 E4M3FN codes + extreme BF16 range `0.0..2e35`, two 250k-trial SpecInfer Monte Carlo proofs, `zig fmt` clean).
  - [x] **128K BF16 KV Passkey Needle (`--ctx 131072 --prompt-len 128000`):** **PASS** (`MUSE-7492-ALPHA`, **`566.0 tok/s`** prefill = `54.0%` of ceiling, `10.45 tok/s` unspeculated decode, `KV = 4.54 GiB`, loaded `435.77 GiB` in `38.72s`).
  - [x] **`c4` Concurrent Stability Soak (`3` waves × `4` concurrent × `512` tokens):** **PASS 12/12 requests (`6,144` tokens)**, mean **`46.01 tok/s`** aggregate (`45.82`, `45.02`, **`47.19 tok/s`**, overlap `3.74×–3.83×`, **`83.2%`** of `55.3` ceiling), flat **`458.93 GiB`** peak RSS.
  - [x] **True 816B BF16 KLD (`9,671` tokens / `64` pos):** **`mean_kld = 0.007469 <= 0.0075`**, `pre2k = 0.001828`, `post2k = 0.009048`, `p95 = 0.018403`, **`top1 = 100.00%` (64/64)**, **`top5 = 100.00%`**.
  - [x] **DFlash2 Greedy `--spec-verify` (`1024` prompt, `128` decode):** **PASS `128/128` (`100.00%` bitwise identical)** at **`51.37 tok/s`** (`79.5%` of `64.6` ceiling, `acc_len=7.94`, `accept=100.0%`, `draft=12.00 ms`, `verify=142.50 ms`).
  - [x] **Gateway Cold-Start (`muse-spark-precise` on `:8090`, `58.4s`) + `15/15` `tools/test_modalities.py` PASS + `~/apps/ai/gateway/gw unload` (`3.7s`):** **15/15 PASS, 0 failed**, **`0` stray processes** on both `bottom` and `mac-rank1`.

## Historical Baseline Qualification Gates (All Preserved & Re-Verified Above)
- [x] **92/92 Unit & GPU Tests PASS** (0-bit-diff decode/verify parity, NAX BM32/BM64 accuracy, exact 32-slab budget, `N=8/10` & tree `adaptive_k` 100k-trial SpecInfer Monte Carlo).
- [x] **True 816B BF16 KLD (`9,671` tokens / 64 pos):** `mean_kld = 0.007469` (vs NVFP4 `0.010322`), `pre2k = 0.001828` (`2.22×` lower), `p95 = 0.018403` (`2.76×` lower), **`top1 = 100.00%` (64/64)**, `top5 = 100.00%`.
- [x] **DFlash2 `--spec-verify`:** **128/128 (100.00% bitwise identical)** at `46.47 tok/s` greedy decode.
- [x] **Long-Context Needles:** `128K` BF16 KV **PASS** (`565.5 tok/s` prefill) & `256K` FP8 KV **PASS** (`344.7 tok/s` prefill).
- [x] **Gateway + 15/15 E2E Multimodal & API Suite:** **15/15 PASS**, gateway auto-start via `muse-spark-precise`, clean `./gw unload` with `0` stray processes on both Macs.

---

## Phase 2 Move-37 Hybrid Campaign (`ledger.jsonl`, 26 Runs across Brackets P2-A..D + Clean Qualification, Commit `3a54aef`)

Pure-FP8, zero-4-bit, mathematically lossless optimization combining **Move 2 (upstream lossless dynamic speculation)** and **Move 1 (flattened `(expert, m_tile)` Zipfian work-stealing & 1-pass `sg8` NAX MoE prefill)** with strict `<= 3%` non-regression:

| Bracket / Candidate | Lever Tested | Key Candidate Metrics (`c1` / `4dom` / `c4` / `p4K` / `p32K`) | Neighbouring Warm Controls | Delta vs Controls | Decision |
|---|---|---|---|---|---|
| **P2-A1** `fp8-p2a-adapt-batched` | `--adaptive-k-batched` (batched-only `c4` early-stop) | `17.98` / `30.94` / **`45.25`** (`ovlp 3.64`) / `637.9` / `766.9` | warm ctls `c4 43.03`, `4dom 27.95` | **`c4 +5.16%`**, `4dom +10.70%` | Confirmed warm in P2-B1 |
| **P2-A2** `fp8-p2a-budget20` | `--c4-global-budget 20` | `18.01` / `26.99` / `37.49` / `642.8` / `768.1` | `c4 42.64` (`43.11, 42.17`) | **`c4 -12.08%`** | **REJECT** (`K=7` draft cost before pruning) |
| **P2-A3** `fp8-p2a-budget24` | `--c4-global-budget 24` | `23.54` / `31.06` / `40.86` / `638.3` / `769.4` | `c4 42.99` (`42.17, 43.81`) | **`c4 -4.95%`** | **REJECT** |
| **P2-B1a** `fp8-p2b-adapt-batched` | **`--adaptive-k-batched`** (warm confirmation) | `24.27` / `29.55` / **`48.18`** (`ovlp 3.57`) / `634.2` / `766.8` | `c1 24.50`, `c4 42.06` (`43.59, 40.54`) | **`c4 +14.54%`**, `c1 -0.96%` (6-run warm mean **`46.63`** vs `43.37`, **`+7.52%`**) | **ACCEPT & LOCKED** (4/4 wins across P1 & P2; `c1` code untouched) |
| **P2-B1b** `fp8-p2b-sequoia` | `--spec-tree-sequoia` (priority-queue lossless tree) | `21.71` / `31.19` / `46.17` / `642.0` / `769.1` | `c1 23.40` (`23.24, 23.56`), `4dom 31.65` | **`c1 -7.22%`**, `4dom -1.47%` | **REJECT** (steals depth-5..7 spine nodes for 3rd branches) |
| **P2-B2a** `fp8-p2b2-temp080` | `--draft-temp-scale 0.80` (on `adapt-batched`) | `22.84` / `30.30` / `46.61` (`ovlp 3.73`) / `643.7` / `769.5` | warm `ctl1/2`: `c1 23.60`, `4dom 29.34`, `c4 45.23` | `c1 -3.2%`, `4dom +3.3%`, `c4 +3.1%` | **REJECT** (within noise) |
| **P2-B2b** `fp8-p2b2-temp115` | `--draft-temp-scale 1.15` (on `adapt-batched`) | `24.59` / `26.87` / `46.11` / `640.2` / `767.2` | `4dom 29.34` (`30.41, 28.26`) | **`4dom -8.40%`** | **REJECT** (Move 2 early-stopped after 3 non-winners) |
| **P2-C1** `fp8-p2c-flat-nax` | `--moe-prefill-flat-nax` (flat-tile 2-pass `sg4` NAX) | `23.98` / `30.89` / **`49.47`** / `620.1` / `736.4` | `p4K 641.8`, `p32K 768.2` | **`p4K -3.38%`**, **`p32K -4.13%`** | **REJECT** (2-pass `128 MiB` `mid` DRAM round-trip collides with RDMA) |
| **P2-C2** `fp8-p2c-flat-sw` | **`--moe-prefill-flat-sw`** (flat-tile `sw_bm64`, 0-bit-diff) | `22.92` / `32.14` / `42.76` / **`644.4`** / **`772.4`** (`cTTFT 2515.8ms`) | `p4K 640.0`, `p32K 768.0`, `cTTFT 2528.7ms` | **`p4K +0.70%`**, **`p32K +0.57%` (`>10σ`)**, **`cTTFT -0.51%`** | **ACCEPT & LOCKED** (100% bitwise exact to `sw_bm64`; new #1 prefill) |
| **P2-D1** `fp8-p2d-flat-8g4d` | `--moe-prefill-flat-nax-sg8` (1-pass `sg8` `gate_up` + `sg4` `down`) | — / — / — / `644.3` / **`779.1`** | `flat-sw` `p32K 770.3` (`770.8, 769.7`) | `p32K +1.15%`, but qual failed `1K` (`-3.4%`), `128K` (`562.3`), `acc_len` (`7.47`) | **KEEP OPT-IN (OFF by default)** *(caught by clean-checkout qualification!)* |

### Phase 2 Clean-Checkout Qualification (Commit `3a54aef` — ALL PASSED)
- [x] **104/104 Unit & GPU Tests PASS** (`Move 2B` cross-stream budget, `Move 2C` 250k-trial Sequoia lossless MC, `Move 1` Zipfian `>320`-route flat-tile bitwise parity + 1-pass `sg8` NAX parity, `zig fmt` clean).
- [x] **True 816B BF16 KLD (`9,671` tokens / `64` pos):** **`mean_kld = 0.007469`** (`pre2k = 0.001828`, `post2k = 0.009048`, `p95 = 0.018403`, **`top1 = 100.00%` (64/64)**, **`top5 = 100.00%`**) — bit-exact preservation.
- [x] **DFlash2 Greedy `--spec-verify` (`1024` prompt, `128` decode):** **PASS `128/128` (`100.00%` bitwise identical)**, full **`acc_len = 7.94`, `accept = 100.0%`, `cycles = 16`**.
- [x] **128K BF16 KV Passkey Needle (`--ctx 131072 --prompt-len 128000`):** **PASS** (`MUSE-7492-ALPHA`, `553.5 tok/s` prefill, `9.24 tok/s` decode, `KV = 4.54 GiB`).
- [x] **Clean `fp8-p2-final` (`best-config.json`):** `flags: []`, `prefill_4096 = 644.3 tok/s`, `mem_peak_gib = 460.36 GiB`.
- [x] **Gateway Cold-Start (`muse-spark-precise` on `:8090`) + `15/15` `tools/test_modalities.py` PASS + 3-Wave `c4` Soak (`43.16 tok/s` under Rank 1 lock-screen Aerial) + `./gw unload`:** **`0` stray processes** on both `bottom` and `mac-rank1`.
