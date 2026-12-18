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

### Verified Performance (`--ctx 131072` BF16 KV, v3.0 Qualified)

| Benchmark (`T=0.6` HTTP / `T=0.0` Greedy) | Initial `fp8-baseline` | **v3.0 Final Qualified** | Speedup / Improvement |
|---|---:|---:|---|
| **Greedy `DFlash2` (`T=0.0`, `--spec-verify`)** | 46.47 tok/s | **51.37 tok/s** *(128/128 bitwise exact)* | **+10.5%** (`79.5%` ceiling) |
| **Live HTTP `c1` Decode (6-prompt median)** | 19.03 tok/s | **25.43 tok/s** *(peak **41.60**)* | **+33.6%** |
| **Live HTTP `spec_4dom` Mean (`chat/code/math/rag`)** | 24.96 tok/s | **32.05–33.47 tok/s** *(code **42.84**)* | **+28.4% – +34.1%** |
| **Live HTTP `c4` Concurrent Aggregate** | 36.21 tok/s | **46.99 tok/s** *(peak **49.39**)* | **+29.8% – +36.4%** |
| **Live HTTP Cold Prefill (`4K`)** | 628.9 tok/s | **885.1 tok/s** *(peak **888.1**)* | **+40.7%** |
| **Live HTTP Cold Prefill (`32K`)** | 654.5 tok/s | **902.9 tok/s** *(peak **905.6**)* | **+37.9%** |
| **Short TTFT / Warm Prefix TTFT (96.3% hit)** | 609.7 / 764.6 ms | **435.5 ms / 534.7 ms** | **-28.6% / -30.1%** |
| **Cold Startup (`--warmup-on-start`)** | 55.9 s | **46.8 s** | **-16.3%** |
| **Peak Wired RAM / Mac** | 460.05 GiB | **460.0 GiB** (`0.03 GiB` swap) | Stable within 480 GiB GPU set |
| **Long Context & E2E Modalities** | — | **128K BF16 & 256K FP8 Needles PASS, 15/15 E2E** | 104/104 unit + GPU tests PASS |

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
2. **v3.0 Prefill & Decode Stack:**
   - 4-rail TB5 RDMA AllReduce overlapped behind odd-B cross-layer causal `--prefill-v4` (`--chunk 8192`), `FlashPrefill v3`, Zipfian 0-bit-diff flat-tile MoE prefill (`--moe-prefill-flat-sw`), and targeted Split-K BF16 NAX (`--bf16-sk2`).
   - Lifted 4K prefill from `628.9 → 885.1 tok/s` (+40.7%) and 32K prefill from `654.5 → 902.9 tok/s` (+37.9%).
3. **Adaptive 16-Node Tree + Batched Adaptive-K NVFP4 DFlash2:**
   - Full TP=2 NVFP4 DFlash2 draft (`2.52 GiB/rank`), adaptive 16-node speculative tree (`--spec-tree auto --spec-tree-adaptive --spec-tree-16`), and batched adaptive-K (`--batched-draft-k 4 --adaptive-k-batched`), pushing `c4` from `36.2 → 47.0–49.4 tok/s` and `c1` greedy to `51.37 tok/s` (`128/128` exact).
4. **Streaming True-BF16 Reference Validator (`logits-stream-bf16`):**
   - Streams all 62 full-width TP=1 unquantized BF16 layers through a single 24.55 GiB slab to compute exact FP64 reference logits for objective KLD verification.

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
