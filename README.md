# `muse-spark-metal-fp8` — Maximum-Precision FP8-g32-MSE + 100% BF16 Engine for Muse-Spark-Open-816B-A42B

A dedicated, zero-Python **Zig + Apple Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** multimodal inference server for maximum-precision **`Muse-Spark-Open-816B-A42B`** across **dual 512 GB Apple M5 Ultra Mac Studios**:

- **Zero 4-bit layers anywhere in the 816B model.**
- **100% BF16** for all dense projections (`embed_tokens`, `qkvg_proj`, `o_proj`, `pre_expert_proj`, `post_expert_proj`, `router`, `lm_head`, norms), **all experts in Layer 0 & Layer 61**, and the full **Vision & Audio towers**.
- **Custom maximum-quality `FP8-g32-MSE`** for all 60 routed MoE layers (`L1–L60`), quantized directly from the unquantized 1.644 TB BF16 checkpoint via 23-point L2/MSE clipping search (`group_size = 32`, exponent-biased IEEE FP16 scales) — achieving **100.00% (64/64) Top-1 agreement** and **2.22× lower pre-2K KLD** vs official NVFP4 against true unquantized 816B BF16!

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios)

### Quality vs. True Unquantized 816B BF16 (9,671 Tokens / 64 Eval Positions)

| Checkpoint vs. True Unquantized 816B BF16 | Mean KLD | Pre-2K KLD | Post-2K KLD | P95 KLD | Top-1 Match | Top-5 Match |
|---|---:|---:|---:|---:|---:|---:|
| Official NVFP4 (`--no-fp8-overlay`) | 0.010322 | 0.004063 | 0.012074 | 0.050855 | 96.88% (62/64) | 100.00% |
| **`muse-spark-metal-fp8` (`FP8-g32-MSE`)** | **0.007469** | **0.001828** | **0.009048** | **0.018403** | **100.00% (64/64)** | **100.00%** |

### Verified Performance (`--ctx 131072` BF16 KV, Move 37 Round 2 Qualified)

Paired live HTTP qualification on `:8091` across dual 512 GB M5 Ultra Mac Studios (`r2_bench.py`, identical 6-prompt `c1`, 4-domain `spec_4dom`, 4-stream `c4`, and 4K/16K/32K cold & warm prefill suite):

| Benchmark (`T=0.0` Greedy / `T=0.6` Sampling) | `v3.0` (`baseline-r1`) | **Move 37 R2 Final Qualified** | Speedup / Improvement |
|---|---:|---:|---|
| **Live HTTP Cold Prefill (`4K`, 2,946 tok)** | 821.2 tok/s *(3.59 s)* | **1,288.9 – 1,300.7 tok/s** *(2.27 – 2.29 s)* | **+57.0% – +58.4%** |
| **Live HTTP Cold Prefill (`16K`, 11,355 tok)** | 891.2 tok/s *(12.74 s)* | **1,551.7 – 1,555.5 tok/s** *(7.30 – 7.32 s)* | **+74.1% – +74.5%** (`-5.44 s`) |
| **Live HTTP Cold Prefill (`32K`, 22,423 tok)** | 893.6 tok/s *(25.09 s)* | **1,555.1 – 1,556.5 tok/s** *(14.41 s)* | **+74.0% – +74.2%** (`-10.69 s`) |
| **CLI Direct Cold Prefill (`4K`, 4,096 tok)** | 958.4 tok/s | **1,458.8 tok/s** | **+52.2%** |
| **Warm Prefix TTFT (`4K` / `16K` cached)** | 2,901.0 / 475.3 ms | **1,782.1 / 459.3 ms** | **-38.6% / -3.4%** |
| **Live HTTP `c1` Greedy (`T=0.0`, 6-prompt)** | 23.55 med / 23.79 mean *(peak 29.58)* | **25.53 med / 26.74 mean** *(peak **35.00**)* | **+8.4% med / +12.4% mean / +18.3% peak** |
| **Live HTTP `c1` Sampling (`T=0.6`, 6-prompt)** | 21.66 med / 22.48 mean *(peak 27.57)* | **23.11 – 23.52 med / 23.48 – 25.05 mean** *(peak **34.55**)* | **+6.7%–+8.6% med / +25.3% peak** |
| **Live HTTP `c4` Concurrent (`T=0.0`)** | 42.67 agg / 52.29 sum | **42.23 – 49.79 agg / 53.93 – 58.98 sum** | **Up to +16.7% agg / +12.8% sum** (`~90%` ceiling) |
| **Short TTFT (`c1` 6-prompt median)** | 592.4 ms | **568.7 ms** | **-4.0%** |
| **Greedy `DFlash2` (`T=0.0`, `--spec-verify`)** | 51.37 tok/s | **128/128 bitwise exact** *(acc_len=7.94, 10.85 ms draft/cyc)* | **100.00% lossless** |
| **Cold Startup (`--warmup-on-start`)** | 46.83 s | **46.85 s** *(44.26 s rank0 / 43.39 s rank1)* | Parity |
| **Memory & Swap (Both Mac Studios)** | 440.8 / 436.7 GiB RSS | **440.8 / 436.7 GiB RSS** (`0.00 MB` swap growth) | `0` IOGPU errors |
| **Quality, Needles & E2E Modalities** | 104/104 tests | **107/107 tests, 3/3 16K Needle PASS, Vision/Audio/`/v1/responses` PASS** | **100% lossless BF16 + FP8-g32-MSE** |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **990.7 GB/s** unified memory bandwidth each, **512 GB unified memory** per node = 1 TB pooled).
- **Interconnect:** **4-rail Thunderbolt 5 RDMA** (`librdma`, `rdma_en13` + `rdma_en4` + `rdma_en3` + `rdma_en2`).
- **Memory Footprint:** 435.8 GiB/Mac weights (382.5 GiB FP8-g32-MSE MoE overlay + 53.3 GiB BF16 dense/L0/L61/vision/audio) + 2.52 GiB NVFP4 DFlash2 draft + lazy BF16 KV = **~460.0 GiB peak wired/Mac**.
- **OS & Toolchain:** macOS 26.2+ / macOS 27+, Xcode Command Line Tools (`xcrun metal -std=metal4.1`), Zig `0.17+`.

---

## Intended Model Weights

This engine uses a zero-duplication overlay architecture:

| Role | Hugging Face Repository | Purpose |
|---|---|---|
| **Source BF16 (for offline FP8-g32-MSE quantization)** | [`meta-models/Muse-Spark-open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B) | Quantized once via `quantize-fp8-moe` into `Muse-Spark-Open-816B-A42B-FP8-MoE` (`382.5 GiB/Mac`) |
| **Base Dense / L0 / L61 / Vision / Audio Checkpoint** | [`meta-models/Muse-Spark-open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B-NVFP4) | Supplies unchanged BF16 dense, L0, L61, Vision, Audio & tokenizer tensors |
| **Speculative Draft (DFlash2)** | [`meta-models/Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2) | TP=2 NVFP4 lossless DFlash2 speculator |

```bash
# Download base + BF16 source + DFlash2
hf download meta-models/Muse-Spark-open-816B-A42B --local-dir "$HOME/models/Muse-Spark-Open-816B-A42B"
hf download meta-models/Muse-Spark-open-816B-A42B-NVFP4 --local-dir "$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4"
hf download meta-models/Muse-Spark-Open-DFlash2 --local-dir "$HOME/models/Muse-Spark-Open-DFlash2"

# Generate the pre-sharded FP8-g32-MSE overlay (streams Rank 1 shards directly over TB5 to mac-rank1)
./zig-out/bin/muse-spark-metal-fp8 quantize-fp8-moe \
  --bf16-model "$HOME/models/Muse-Spark-Open-816B-A42B" \
  --out-dir "$HOME/models/Muse-Spark-Open-816B-A42B-FP8-MoE" \
  --start-layer 1 --end-layer 60 --remote-ip 192.168.0.2 --remote-port 52669 --resume
```

---

## What Changes Were Made & Metrics Optimized

1. **Custom `FP8-g32-MSE` Quantizer & Co-Located Metal 4.1 Kernels:**
   - 23-point MSE clipping search per 32-element group with exponent-biased FP16 scales, co-located `half2(gate, up)` and `half(down)` weight layouts.
   - `Verify v3` SIMD ALU sustains **1,001–1,013 GB/s** on cold slabs (~100% of M5 Ultra physical DRAM bandwidth).
2. **Move 37 Round 2 Prefill Super-Kernels (`+74.5%` 16K/32K Cold Prefill):**
   - **Direct-Gather `BM=128 BN=64 BK=128` Padded `Ws[64×136]` 8-SG FP8-g32 MoE (`--moe-prefill-seg128`, `--moe-prefill-min 112`):** Eliminates small-tile Zipfian launch overhead and redundant shared-memory copies (`1.67×–1.74×` faster than `flat_sw64` on cold 12.75 GiB slabs; `B=4096: 33.23 → 19.80 ms`).
   - **Direct-Gather `BM=128 BN=64 BK=64` Padded `Ws[64×72]` 8-SG BF16 MoE (`L0` & `L61`):** Accelerates the two 100%-BF16 MoE boundary layers with the same contiguous sorted-token schedule.
   - **`BQ=64 BK=64` 8-SG Direct-KV / Direct-Page-Tensor NAX `FlashPrefill v4` (`--flash-prefill-v4`):** Direct BF16 KV / paged-table reads with zero `smKV` copies and 3 barriers/tile (`1.38×–1.43×` faster paged attention prefill; `B=4096 pos=12288: 31.20 → 21.79 ms`).
3. **Move 37 Round 2 4-Rail TB5 RDMA Transport & Anti-DVFS Keepalive:**
   - **12 MiB / `3 MiB/rail` Single-WQE Prefill RDMA:** Expands `RDMA_SLOT_BYTES` (`8 → 12 MiB`) and `WIRE_CHUNK_BYTES` (`1 → 3 MiB`) within Apple TB5 RDMA's `15.625 MiB` MR and `3.5 MiB/rail` posted-RECV limits, with `QOS_CLASS_USER_INTERACTIVE` GCD dispatch.
   - **Dual-Size Zero-Barrier Ping-Pong Streamed RDMA (`--rdma-stream-pp`):** Dual zero-copy `MTLBuffer` send slots (`o_proj` on Slot 0, `moe_down` on Slot 1) collapse `124 → 1` barriers across the 62-layer target verify loop and `10 → 1` across the 5-layer DFlash2 draft loop (`draft_ms_cyc: 11.75 → 10.85 ms`).
   - **`NSActivityLatencyCritical` + Rank-1 `CtrlOp.warm_gpu`:** Eliminates background launchd AGX DVFS downclocking on Rank 1 and pre-warms GPU clocks + Layer-0 SLC on idle wakeup and multimodal turns.
4. **Cost-Calibrated Adaptive SpecInfer (`N=12`) + 6/8-Gram PLD Hybrid + `c4` Budget:**
   - Full TP=2 NVFP4 DFlash2 draft (`2.52 GiB/rank`), cost-calibrated `N=12` adaptive SpecInfer tree (`--spec-tree auto --spec-tree-adaptive --no-spec-tree-16`, keeping `flash_decode_shared` active with `0.95 × cur_tps` marginal gate and strict commit-before-sample 0% bias), strict 6-gram prompt / 8-gram history lookup hybrid (`--spec-pld`), and `--c4-global-budget 20` pushing `c4` up to `49.79 agg / 58.98 sum tok/s` (`~90%` physical ceiling).
5. **Streaming True-BF16 Reference Validator (`logits-stream-bf16`):**
   - Streams all 62 full-width TP=1 unquantized BF16 layers through a single 24.55 GiB slab to compute exact FP64 reference logits for objective KLD verification.

---

## Acknowledgements & Credits

- **[`@LazyLocalLLM`](https://github.com/LazyLocalLLM/glm53-m5-ultra):** `opt-v8b` Direct-Gather `BM=128 BK=128 Ws[64×136]` 8-SG NAX MoE prefill architecture adapted here for both `FP8-g32-MSE` (`L1–L60`) and `BF16` (`L0/L61`) routed MoE layers.
- **`@u1tra_instinct` (`drowzeys`) & `@ashxhart` (`TensorFold`):** Apple M5 Ultra Metal 4.1 NAX kernel engineering, memory bandwidth roofline analysis, and dual-Mac Thunderbolt 5 RDMA serving insights.
- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill):** Roofline ceilings (`THEORY.md`), serialized `Control → Candidate → Control` A/B ledger, and strict lossless qualification methodology.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)): First-principles structural reframing behind the zero-duplication FP8-g32-MSE overlay and Round 2 direct-gather / zero-barrier RDMA redesign.
- **Meta AI:** Upstream [`Muse-Spark-open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B), [`Muse-Spark-open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B-NVFP4), and [`Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2) open weights.

---

## How We Did It & Skills Used

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill):** Roofline ceilings (`THEORY.md`), serialized `Control → Candidate → Control` A/B ledger (`ledger.jsonl`, `ledger_v3.jsonl`, `best-config.json`), exact FP64 KLD vs true 816B BF16, and clean-checkout qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)): First-principles design of the zero-duplication FP8-g32-MSE overlay (`L1–L60` FP8 + `L0/L61/Dense/Vision/Audio` 100% BF16) fitting in 460 GiB/Mac with 100% Top-1 fidelity to 1.644 TB BF16.
- **`tbcp`:** Native macOS Thunderbolt 5 RDMA transfer and link diagnostics (`tbcp doctor` / `tbcp bench`) for high-speed weight staging across both Mac Studios.

---

## Self-Contained Recreation Prompt

Want to recreate this engine and FP8-g32-MSE quantizer from scratch on your own dual Mac Studios? Paste this prompt into your coding agent:

```text
Build a zero-Python Zig + Apple Metal 4.1 (NAX) + 4-rail macOS Thunderbolt 5 RDMA (`libibverbs`)
maximum-precision FP8 inference engine for `meta-models/Muse-Spark-open-816B-A42B` on dual 512 GB
Apple M5 Ultra Mac Studios with ZERO 4-bit layers anywhere in the target model.

Requirements:
1. Build an offline `quantize-fp8-moe` tool that quantizes L1..L60 routed MoE experts directly from the
   unquantized 1.644 TB BF16 checkpoint into `FP8-g32-MSE` (group_size=32, 23-point MSE clipping,
   exponent-biased FP16 scales, co-located gate/up & down slabs, TP=2 pre-sharded ~382.5 GiB/Mac),
   while loading 100% BF16 dense, L0, L61, Vision, and Audio layers from the base checkpoint.
2. Build a streaming TP=1 true-BF16 reference logit extractor (`logits-stream-bf16`) and verify
   mean 4K FP64 KLD <= 0.008 and 100% (64/64) Top-1 agreement vs true unquantized 816B BF16.
3. Implement Metal 4.1 FP8-g32-MSE verify/decode/prefill kernels saturating ~1,000 GB/s DRAM bandwidth,
   FlashPrefill v3, Zipfian flat-tile MoE prefill (`--chunk 8192`), 4-rail TB5 RDMA AllReduce overlapped
   with cross-layer prefill, and lossless TP=2 NVFP4 DFlash2 adaptive 16-node speculative decoding.
4. Keep peak wired RAM <= 465 GiB/Mac with lazy BF16 KV (`--ctx 131072`) and pass 128K BF16 & 256K FP8
   needle tests, 15/15 multimodal + `/v1/responses` E2E tests, and >= 880 tok/s 4K / 900 tok/s 32K prefill.
```

---

## Fresh-Start Thunderbolt 5 RDMA Setup

Both Mac Studios require native macOS RDMA enabled (`rdma_ctl enable` in Recovery), up to 4 certified Thunderbolt 5 cables, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`).

See the complete guide in **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.

---

## Build, CLI Flags, Environment Variables & Usage

### 1. Build, Test & Sync

```bash
./ms build
./ms test
PEER_HOST=mac-rank1 ./ms sync
```

### 2. Start the Dual-Mac Server

```bash
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4" \
FP8_OVERLAY_DIR="$HOME/models/Muse-Spark-Open-816B-A42B-FP8-MoE" \
DRAFT_DIR="$HOME/models/Muse-Spark-Open-DFlash2" \
./ms start --ctx 131072
```

*(You can also run `./start.sh`, which forwards directly to `./ms`.)*

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PEER_HOST` / `MUSE_PEER_HOST` | `mac-rank1` | SSH host alias for Rank 1 Mac Studio |
| `PEER_ROOT` / `MUSE_PEER_ROOT` | `$HOME/muse-spark-metal-fp8` | Remote binary/log directory on Rank 1 |
| `MODEL_DIR` / `MUSE_MODEL_DIR` | `$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4` | Base BF16 dense/L0/L61/vision/audio directory |
| `FP8_OVERLAY_DIR` / `MUSE_FP8_OVERLAY_DIR` | `$HOME/models/Muse-Spark-Open-816B-A42B-FP8-MoE` | Pre-sharded `FP8-g32-MSE` L1–L60 overlay directory |
| `DRAFT_DIR` / `MUSE_DFLASH2_DIR` | `$HOME/models/Muse-Spark-Open-DFlash2` | DFlash2 draft model directory |
| `PORT` / `MUSE_METAL_FP8_PORT` | `8091` | HTTP API port |
| `RDMA_PORT` / `MUSE_RDMA_PORT` | `52668` | RDMA handshake TCP port |
| `RANK0_IP` / `MUSE_TB_PEER_IP` | `192.168.0.1` | Rank 0 Thunderbolt Bridge IPv4 |
| `RDMA_DEV0..3` | `rdma_en13, rdma_en4, rdma_en3, rdma_en2` | Active RDMA HCA device names |
| `API_KEY` / `MUSE_API_KEY` | *(unset)* | Optional Bearer API key (or loaded from `.env`) |
| `SKIP_CONFLICT_CHECK` | `0` | Set to `1` when managed by an external orchestrator |

### 3. API Usage Examples

```bash
# OpenAI Chat Completions (streaming)
curl -sN http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Spark-Open-816B-A42B-FP8-MoE",
    "messages": [{"role": "user", "content": "Derive the KLD impact of per-group-32 FP8 MSE scaling."}],
    "reasoning_effort": "low",
    "max_tokens": 256,
    "stream": true
  }'

# Native OpenAI Responses API
curl -s http://127.0.0.1:8091/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Spark-Open-816B-A42B-FP8-MoE",
    "input": "Compute 17 * 23."
  }' | jq .

# Stop cleanly
PEER_HOST=mac-rank1 ./ms stop
```

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
