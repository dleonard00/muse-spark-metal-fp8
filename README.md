# muse-spark-metal-fp8

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A zero-Python Zig and Apple Metal 4.1 multimodal inference server for **`Muse-Spark-Open-816B-A42B`** built for maximum precision with **zero 4-bit layers anywhere in the target model**. It keeps all dense projections, first and final expert layers, vision, and audio towers in full 16-bit (`BF16`), while quantizing the 60 middle Mixture-of-Experts layers into a custom high-accuracy 8-bit floating-point (`FP8`) format—specifically optimized for **two Apple M5 Ultra Mac Studios (512 GB unified memory each, 1 TB pooled) connected directly via four Thunderbolt 5 cables using direct memory-to-memory transfers (RDMA)**.

## Performance at a Glance

![Muse-Spark-Open-816B-A42B FP8 Performance Comparison](docs/performance.svg)

| Metric | Prior Engine Baseline | `muse-spark-metal-fp8` | Improvement / Notes |
|---|---:|---:|---|
| **Single-User Generation (Deterministic)** | 22.97 mean / 28.21 peak | **24.24 – 24.89 mean / 31.05 peak tokens/s** | **+5.5% – +8.4% mean / +10.1% peak** |
| **Single-User Generation (Sampling, T=0.6)** | 23.52 – 24.53 median | **29.17 mean tokens/s** (code 33.2, math 32.1) | Lossless 4-domain performance |
| **Code & File Editing (Verbatim Lookup)** | 36.0 tokens/s | **47.39 – 58.39 tokens/s** | **+32% – +62% faster** (100% exact) |
| **Multi-User (8 Simultaneous Users)** | 46.36 aggregate (serial waves) | **69.06 – 72.85 aggregate** (**85.99** combined decode) | **+49% – +57% faster**, **3.2x** faster first token |
| **Multi-User (4 Simultaneous Users)** | 43.34 / 47.28 aggregate | **42.75 – 46.44** (T=0) / **43.90 – 49.83** (T=0.6) | **3.15x** faster first-token latency (0.84 s) |
| **16K Cold Prompt Reading (11.4K tokens)** | 1,554.7 tokens/s (7.30 s) | **1,600.3 tokens/s** (7.10 s) | **+2.9%** (+79.6% vs early release) |
| **4K Repeat Prompt Latency (2,880 cached)** | 1,959.8 ms | **669.9 – 674.6 ms** (16K repeat: **465.4 ms**) | **2.9x faster** (15.2x faster than cold 16K) |
| **Cold Start Time & Peak Memory** | 46.65 s / 440.8 GiB | **46.83 s** / **444.7 GiB** (Rank 0), **440.6 GiB** (Rank 1) | 2x concurrent user slots, 0 MB swap, 0 GPU errors |
| **Accuracy vs Unquantized 816B BF16** | Official 4-bit: 96.88% Top-1 | **100.00% Top-1 (64/64) / 100.00% Top-5** | **2.22x** lower probability divergence on early tokens |

## What This Engine Accomplishes

- **Near-unquantized quality that fits entirely in unified RAM:** Custom 8-bit floating-point (`FP8`) expert quantization with 32-element group scaling achieves **100% Top-1 agreement (64/64)** against the full 1.644 TB unquantized model while running completely in memory (~435.8 GiB of weights per Mac Studio, zero SSD streaming during generation).
- **Zero-duplication overlay design:** Loads unchanged 16-bit dense, vision, audio, and boundary layers directly from the base checkpoint while overlaying only the pre-sharded 8-bit expert weights across the two Macs.
- **Fast 8-user continuous batching and multimodal serving:** Handles up to 8 concurrent users with batched prompt reading, full vision/audio/video/tool-calling support, and OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) plus Anthropic (`/v1/messages`) streaming and non-streaming APIs.
- **Zero-Xcode portability:** Compiles all 8 Metal 4.1 shader libraries directly on-device at runtime when only macOS Command Line Tools are installed.

## Quality & Accuracy (`gBench`)

Evaluated live against the dual-Mac HTTP server with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) suite (`--eval-limit 10`, multimodal text + vision):

- **Golden Set:** **PASS 16/16** — 100% pass across streaming & non-streaming OpenAI `tool_calls`, `role: "tool"` / chat-template handling, multimodal vision, math, code, safety, and structured output.
- **Tier 2 Overall (15/15 Text + Vision Suites):** **`70.9%` raw** (`66.1%` Text-8 / `76.5%` Vision-7) → **`78.5%` nuanced** (**#4 overall**, `68.9%` Text-8 / **`89.5%` Vision-7** after spirit-of-the-test formatting audit).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `MMMU-Pro` **100.0%**, `ScreenSpot-Pointing` **100.0%**, `SEAL-Tools` **93.5%**, `Multilingual MMLU` **90.0%**, `ScreenSpot` **90.0%**, `DocVQA` **82.5%**.

## How We Achieved These Improvements

- **Precision-First 8-Bit Quantization & Bandwidth-Saturated Kernels:** An offline quantizer (`quantize-fp8-moe`) searches 23 clipping thresholds per 32-weight group directly from the unquantized `BF16` weights to minimize numerical error. Custom Metal 4.1 (`Metal 4.1` is Apple's GPU compute framework) kernels pack weights in memory-friendly layouts that sustain **1,001–1,013 GB/s**—virtually 100% of Apple M5 Ultra's physical memory bandwidth.
- **High-Throughput Prompt Reading & Direct-Memory Attention:** Direct-gather Mixture-of-Experts kernels and direct-read attention kernels eliminate redundant shared-memory copies, while single-chunk prompt sizing (`--chunk 12288`) processes 16K prompts in one pass to reach **1,600.3 tokens/s**.
- **Batched Multi-User Prompt Reading:** When multiple users arrive together, the server packs 2 to 8 short text prompts into a single forward pass—reading the 406.5 GiB of expert weights once instead of up to eight times—cutting worst-case waiting time by **3.2x** and lifting 8-user throughput by up to **+57%**.
- **Lossless Speculative Decoding (`DFlash2` + Escalating Prompt Lookup):** Runs Meta's `DFlash2` parallel draft model (a compact 5-layer predictor) with a cost-calibrated 12-node speculative tree verified with 100% lossless accuracy against the target model (128/128 bitwise exact). On repetitive code and file edits, an escalating prompt-lookup matcher scans verbatim prompt suffixes to reach **58.4 tokens/s**.
- **Zero-Barrier Four-Cable Thunderbolt 5 Sync & Page-Aligned Prefix Cache:** Dual ping-pong memory buffers collapse 124 per-layer inter-Mac synchronization barriers into a single barrier, a keepalive signal prevents macOS from downclocking the secondary Mac Studio's GPU between requests, and page-aligned prefix caching triples 4K repeat-prompt speed.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills**—reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Drives hardware roofline modeling, controlled A/B benchmarking, strict memory limits, and 64-bit precision accuracy verification against the true unquantized `BF16` model.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges default assumptions once incremental tuning flattens out—leading to the zero-duplication `FP8` overlay, zero-barrier Thunderbolt synchronization, and batched multi-user prompt reading.
- **[`tbcp`](https://github.com/dleonard00/tbcp):** A native macOS utility for copying large model checkpoints directly between two Macs over Thunderbolt at 9+ GB/s and checking link health.

## Getting Started

### Hardware Requirements

- **Two Apple Mac Studios with Apple M5 Ultra** (512 GB unified memory each, 1 TB pooled; 80-core GPU with 990.7 GB/s memory bandwidth per Mac).
- **Four Thunderbolt 5 cables** connected directly between the two Mac Studios with macOS direct memory-to-memory transfers (RDMA) enabled, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`). See **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.
- **OS & Tools:** macOS 26.2+ (or macOS 27+), Xcode Command Line Tools, and Zig 0.17+.

### Download Weights & Generate the FP8 Overlay

Download the source unquantized `BF16` model ([`meta-models/Muse-Spark-open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B)), the base dense/vision/audio checkpoint ([`meta-models/Muse-Spark-open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B-NVFP4)), and `DFlash2` ([`meta-models/Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2)), then quantize layers 1–60 once (streaming the second Mac's shards directly over Thunderbolt):

```bash
hf download meta-models/Muse-Spark-open-816B-A42B --local-dir "$HOME/models/Muse-Spark-Open-816B-A42B"
hf download meta-models/Muse-Spark-open-816B-A42B-NVFP4 --local-dir "$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4"
hf download meta-models/Muse-Spark-Open-DFlash2 --local-dir "$HOME/models/Muse-Spark-Open-DFlash2"

./zig-out/bin/muse-spark-metal-fp8 quantize-fp8-moe \
  --bf16-model "$HOME/models/Muse-Spark-Open-816B-A42B" \
  --out-dir "$HOME/models/Muse-Spark-Open-816B-A42B-FP8-MoE" \
  --start-layer 1 --end-layer 60 --remote-ip 192.168.0.2 --remote-port 52669 --resume
```

### Build & Run

```bash
# Build, run unit tests, and sync to the second Mac Studio
./ms build
./ms test
PEER_HOST=mac-rank1 ./ms sync

# Start the dual-Mac server (./start.sh also forwards to ./ms)
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4" \
FP8_OVERLAY_DIR="$HOME/models/Muse-Spark-Open-816B-A42B-FP8-MoE" \
DRAFT_DIR="$HOME/models/Muse-Spark-Open-DFlash2" \
./ms start --ctx 131072

# Stop cleanly
PEER_HOST=mac-rank1 ./ms stop
```

### Quick API Test

```bash
# OpenAI Chat Completions (streaming)
curl -sN http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Spark-Open-816B-A42B-FP8-MoE","messages":[{"role":"user","content":"Explain why per-group 8-bit quantization preserves accuracy."}],"reasoning_effort":"low","max_tokens":256,"stream":true}'

# OpenAI Completions & Responses APIs
curl -s http://127.0.0.1:8091/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"Muse-Spark-Open-816B-A42B-FP8-MoE","prompt":"The capital of France is","max_tokens":16,"temperature":0.0}' | jq .
curl -s http://127.0.0.1:8091/v1/responses -H "Content-Type: application/json" \
  -d '{"model":"Muse-Spark-Open-816B-A42B-FP8-MoE","input":"Compute 17 * 23."}' | jq .

# Anthropic Messages API
curl -s http://127.0.0.1:8091/v1/messages \
  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"Muse-Spark-Open-816B-A42B-FP8-MoE","max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23?"}]}' | jq .
```

## Credits & Acknowledgements

- **[@LazyLocalLLM](https://x.com/LazyLocalLLM)** ([`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra)): Direct-gather Mixture-of-Experts prompt-reading architecture and Apple Silicon Metal 4 / dual-Mac Thunderbolt insights.
- **[@u1tra_instinct](https://x.com/u1tra_instinct) (`drowzeys`)** & **[@ashxhart](https://x.com/ashxhart) ([`TensorFold`](https://github.com/TensorFold)):** Apple M5 Ultra Metal 4.1 GPU kernel engineering, zero-Xcode runtime compilation patterns, and memory bandwidth analysis.
- **Apoorv Saxena ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)):** Zero-parameter n-gram prompt matching extended into our escalating verbatim lookup hybrid.
- **Gyeong-In Yu et al. ([USENIX OSDI '22 — Orca](https://www.usenix.org/conference/osdi22/presentation/yu)) & Miao et al. ([arXiv:2305.09781 — SpecInfer](https://arxiv.org/abs/2305.09781)):** Iteration-level continuous batching and lossless tree-based speculative verification.
- **Meta AI:** Open weights for [`Muse-Spark-open-816B-A42B`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B), [`Muse-Spark-open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B-NVFP4), and [`Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2).
- **Evaluation & Optimization Methodology:** Google DeepMind [`gBench`](https://github.com/google-deepmind/gbench); [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`DannyMac180/skills/move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
