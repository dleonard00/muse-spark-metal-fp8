# THEORY.md — Measured Hardware Ceilings & Roofline Math

Measured directly on `bottom` (`192.168.1.198`) and `mac-rank1` (`192.0.2.10`) via `./ms hw-bench` (2026-11-24, macOS 27.2.1, Xcode 27.2 Metal 4.1, zero background GPU load).

> **Active `muse-spark-metal-fp8` (`FP8-g32-MSE` + 100% BF16 Dense) Ceilings:** Jump directly to [**Section 10**](#10-muse-spark-metal-fp8-fp8-g32-mse--100-bf16-dense-ceilings--baseline-fdd6ab8) below (Sections 2–9 preserve the historical NVFP4 engine baseline for reference).

## 1. Measured Hardware Ceilings

| Metric | `bottom` (M5 Ultra) | `tops` (M5 Ultra) | Combined (TP=2) | Notes |
|---|---:|---:|---:|---|
| Physical RAM / GPU Working Set | 512 / 480 GiB | 512 / 480 GiB | 1,024 / 960 GiB | Max single `MTLBuffer`: `360.0 GiB` |
| **GPU D2D Copy BW (2 GiB, grid-striped)** | **`990.7 GB/s`** | — | **`~1,981 GB/s`** | Contiguous single-die read saturates at ~342 GB/s → **kernels MUST stripe threadgroups across memory channels!** |
| **Metal 4.1 NAX BF16×BF16→FP32 (`4096³`)** | **`120.8 TFLOPS`** | **`120.6 TFLOPS`** | **`241.4 TFLOPS`** | `1.14 ms` median |
| **Metal 4.1 NAX FP16×FP16→FP32 (`4096³`)** | **`120.4 TFLOPS`** | **`120.3 TFLOPS`** | **`240.7 TFLOPS`** | `1.14 ms` median |
| **Metal 4.1 NAX FP16×FP8 →FP32 (`4096³`)** | **`128.1 TFLOPS`** | **`126.7 TFLOPS`** | **`254.8 TFLOPS`** | `1.07 ms` median |
| **Metal 4.1 NAX FP16×FP4 →FP32 (`4096³`)** | **`123.7 TFLOPS`** | **`124.0 TFLOPS`** | **`247.7 TFLOPS`** | `1.11 ms` median |
| **RDMA Dual-Rail (`rdma_en13 + rdma_en4`) 4 KB** | `6.5 µs` | (peer) | `6.5 µs` | Zero-copy `MTLBuffer` wrap verified (`8 MiB` slot) |
| **RDMA AllReduce BF16 16 KB (Attn `o_proj`)** | **`11.7 µs`** | (peer) | **`0.73 ms` / 62L** | Verified checksum `0x4040` |
| **RDMA AllReduce BF16 64 KB (MoE `down`)** | **`12.3 µs`** | (peer) | **`0.76 ms` / 62L** | Verified checksum `0x4040` |
| **RDMA AllReduce FP32 16 MiB (Prefill/Vis)** | **`1.985 ms`** | (peer) | **`8.45 GB/s` algbw** | `~16.9 GB/s` bidirectional wire BW across 2× TB5 |

**Key Architectural Finding:** Total 62-layer TP=2 RDMA AllReduce latency per decode token is only **`1.49 ms/tok`** (`62 × (11.7 + 12.3) µs`), meaning decode performance is overwhelmingly dominated by unified-memory bandwidth (`991 GB/s/Mac`).

## 2. Decode Bandwidth Ceilings (`Muse-Spark-Open-816B-A42B-NVFP4`)

Using measured **`1,981 GB/s`** combined GPU bandwidth + **`1.49 ms`** RDMA overhead:

| Mode / Speculative Regime | Bytes Read / Cycle | Eff. `GB / tok` | Raw BW Ceiling | **Practical Ceiling (w/ RDMA + Draft)** | Existing `muse-spark-vlm` Baseline |
|---|---:|---:|---:|---:|---:|
| **`--mode exact` (`B=1`, default)** | 54.39 GB | 54.39 GB | 36.4 tok/s | **~33–35 tok/s** | 20.3–21.2 tok/s |
| **`--mode exact` + `DFlash2`/`DSpark` (`B=4`, `a=2.9`)** | ~90.8 GB | ~31.3 GB | 63.3 tok/s | **~55–62 tok/s** *(100% lossless)* | — |
| **`--mode exact` + `DFlash2`/`DSpark` (`B=8`, `a=4.2–5.3`)** | ~126.3 GB | ~23.8–30.1 GB | 65.8–83.2 tok/s | **~60–78 tok/s** *(100% lossless)* | — |
| **`--mode fp8` dense (`B=1`, opt-in)** | 34.00 GB | 34.00 GB | 58.3 tok/s | **~51–54 tok/s** | — |
| **`--mode fp8` + `DFlash2`/`DSpark` (`B=8`, `a=4.2–5.3`)** | ~102.3 GB | ~19.3–24.4 GB | 81.2–102.6 tok/s | **~72–95 tok/s** | — |
| **`--mode fp8`/`nvfp4` + Hybrid PLD (code/RAG)** | ~82–99 GB | ~12–18 GB | 110–165 tok/s | **~95–145+ tok/s** | — |

## 3. Prefill Compute Ceiling
- Active FLOPs/token ≈ `2 × 42B = 84 GFLOPs` (+ attention `4 × 62 × 8192 × pos`).
- Combined Metal 4.1 NAX peak: `241.4 TFLOPS` (BF16) / `254.8 TFLOPS` (FP8) → 50% practical compute ceiling ≈ **`120.7 TFLOPS`**.
- Short/medium cold prefill ceiling: `120,700 / 84 ≈ 1,437 tok/s` pure BF16 active GEMM, or **`~2,200–3,200 tok/s`** when MoE active tokens amortize across `B=1024..2048` chunks with NAX FP4/FP8 tiles (vs `muse-spark-vlm` baseline `693–802 tok/s`).

## 4. KV Cache & 1M Context Budget (Per Mac Studio)
- Weights (`exact`): `~252 GiB/Mac` (+ `~2.5–5 GiB/Mac` TP-sharded draft model).
- 46 SWA-2048 layers (BF16 ring): `0.19 GiB/Mac` per active slot.
- 16 full-attention NoPE layers (`65,536 B/token` cluster-wide = `32,768 B/token/Mac` in BF16; `17.18 GB` cluster-wide / `8.0 GiB/Mac` per `256K` stream):
  - At `1,048,576` tokens: **`32.0 GiB/Mac` (`bf16`)** | **`16.0 GiB/Mac` (`fp8`)** | **`8.5 GiB/Mac` (`q4`)**.
- Total at **1M context in lossless BF16 KV**: **`~289 GiB / 480 GiB` working set** (~190 GiB free headroom/Mac).

---

## 5. Phase 6 Ceilings (`ceiling.py` on `configs/ceiling-muse-phase6.json`)

Computed directly from exact checkpoint tensor headers (`dense_gb = 35.892`, `experts_gb = 486.406`, `lm_head_gb = 3.310`, `top_k = 8`, `n_experts = 256`, `kv_bytes_per_token = 65536`, 46 SWA-2048 extra FLOPs `3.087 GFLOPs/tok`) via:

```bash
python3 tools/inference-optimisation-skill/skills/inference-optimisation/scripts/ceiling.py configs/ceiling-muse-phase6.json
```

**Draft cycle weights (5-layer parallel block-diffusion `DFlash2`, 1 forward pass per `K=7` drafts):**
- **BF16 `DFlash2` (baseline):** `9.564 GB` body + `0.211 GB` rank-256 `CandidateSelector` = **`9.775 GB/cycle`** (`4.96 GiB/Mac` wired; amortized `draft_layer_gb = 1.366`, `draft_head_gb = 0.030`).
- **FP8 `DFlash2` (`P6-L7` lossless target):** `4.950 GB` body + `0.211 GB` selector = **`5.161 GB/cycle`** (`~2.50 GiB/Mac` wired; amortized `draft_layer_gb = 0.707`, `draft_head_gb = 0.030`).

### 5.1 Single-User (`c1`) Decode Bandwidth Ceilings (`4K–512K`, `--mode exact`, `1,981 GB/s`)

| Regime | `drafts` | `accept` | `4K` | `32K` | `128K` | `256K` | `512K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact non-spec (`--spec off`) | 0 | 1.00 | **36.2** | **35.0** | **31.4** | **27.7** | **22.3** |
| BF16 `DFlash2` (low-K / adaptive) | 3 | 2.90 | 56.5 | 55.5 | 52.2 | 48.4 | 42.3 |
| BF16 `DFlash2` (code/math `a=4.54`) | 7 | 4.54 | 56.8 | 56.1 | 54.0 | 51.3 | 46.7 |
| BF16 `DFlash2` (4-dom mean `a=5.00`) | 7 | 5.00 | **62.6** | **61.8** | **59.4** | **56.5** | **51.5** |
| BF16 `DFlash2` (RAG peak `a=7.06`) | 7 | 7.06 | 88.3 | 87.3 | 83.9 | 79.8 | 72.7 |
| **FP8 `DFlash2` (code/math `a=4.54`)** | 7 | 4.54 | 58.5 | 57.8 | 55.5 | 52.7 | 47.9 |
| **FP8 `DFlash2` (4-dom mean `a=5.00`)** | 7 | 5.00 | **64.4** | **63.7** | **61.1** | **58.0** | **52.7** |
| **FP8 `DFlash2` (RAG peak `a=7.06`)** | 7 | 7.06 | **91.0** | **89.9** | **86.3** | **82.0** | **74.5** |

*(With `1.49 ms/step` 62-layer TP=2 RDMA wire floor included, practical `c1` non-spec ceiling at `4K` is `~34.4 tok/s`, and practical `c1` `DFlash2` 4-domain mean ceiling is `~60–62 tok/s` under i.i.d. uniform routing or up to `~70–78 tok/s` when correlated routing shrinks the `B=8` expert union from `57.4` toward `~40` experts.)*

### 5.2 Concurrent (`c4`) Aggregate Decode Bandwidth Ceilings (`4K–512K`, `--mode exact`)

> **Note on vendored `scripts/ceiling.py` (`n > 1`):** Line 25 of vendored `scripts/ceiling.py` evaluates `bandwidth_gbs / ((verify + draft) / (accept * n)) * n`, multiplying aggregate throughput by an extra factor of `n` (reporting `4×` the physical bandwidth limit for `c4`: `322 / 300 / 241 / 191 / 135 tok/s` for `d=0`, `407 / 399 / 375 / 347 / 301 tok/s` for `d=7, a=5.0`). The table below reports the **true physical aggregate ceiling** (`bandwidth_gbs * accept * n / (verify + draft)`, i.e. `ceiling.py / 4`), which matches `1,981 GB/s` strictly.

| Regime (`c4` aggregate tok/s) | `drafts` | `accept` | `4K` | `32K` | `128K` | `256K` | `512K` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact batched (`--spec off`, `B=4`) | 0 | 1.00 | **80.6** | **74.9** | **60.2** | **47.8** | **33.8** |
| BF16 `DFlash2` (`K=3`, `a=2.90`) | 3 | 2.90 | 91.7 | 89.0 | 80.9 | 72.2 | 59.4 |
| BF16 `DFlash2` (`K=7`, `a=4.54`) | 7 | 4.54 | 92.3 | 90.6 | 85.1 | 78.7 | 68.4 |
| BF16 `DFlash2` (`K=7`, `a=5.00`) | 7 | 5.00 | **101.7** | **99.8** | **93.7** | **86.6** | **75.3** |
| BF16 `DFlash2` (`K=7`, `a=7.06`) | 7 | 7.06 | 143.6 | 140.9 | 132.3 | 122.3 | 106.4 |
| **FP8 `DFlash2` (`K=3`, `a=2.90`)** | 3 | 2.90 | 94.6 | 91.8 | 83.2 | 74.0 | 60.6 |
| **FP8 `DFlash2` (`K=7`, `a=5.00`)** | 7 | 5.00 | **106.7** | **104.6** | **98.0** | **90.3** | **78.1** |
| **FP8 `DFlash2` (`K=7`, `a=7.06`)** | 7 | 7.06 | **150.7** | **147.7** | **138.3** | **127.5** | **110.2** |

### 5.3 Practical Prefill Compute Ceilings (`4K–512K`, `MFU = 0.5`)

| Context `L` | BF16 NAX (`241.4 TFLOPS`, `ceiling.py`) | FP8 NAX (`254.8 TFLOPS`, opt-in) | Attention FLOPs Share (`16` full + `46` SWA) |
|---|---:|---:|---:|
| **`4K` (`4,096`)** | **1,369 tok/s** | **1,445 tok/s** | 4.7% |
| **`32K` (`32,768`)** | **1,262 tok/s** | **1,332 tok/s** | 12.2% |
| **`128K` (`131,072`)** | **994 tok/s** | **1,049 tok/s** | 30.8% |
| **`256K` (`262,144`)** | **775 tok/s** | **818 tok/s** | 46.1% |
| **`512K` (`524,288`)** | **538 tok/s** | **567 tok/s** | 62.6% |

### 5.4 Phase 6 Baseline (`02b5ce9`) — Current `% of Practical Ceiling`

| Metric | Baseline (`02b5ce9`) | Practical Ceiling (`ceiling.py`) | Current `% Ceiling` | Primary Bottleneck |
|---|---:|---:|---:|---|
| `exact` `c1` Decode (`--spec off`, `4K`) | `12.83 tok/s` | `34.4 tok/s` *(36.2 raw BW)* | **37.3%** *(35.4% raw)* | Single-SG GEMV + uncached `X` + LUT NVFP4 MoE |
| `exact + DFlash2` `c1` Decode (4-dom mean) | `31.96 tok/s` | `62.6 tok/s` *(64.4 w/ FP8 draft)* | **51.1%** *(49.6% FP8)* | Target `verify` GEMV/MoE (139.6 ms) + BF16 draft (16.4 ms) |
| `exact + DFlash2` `c1` Decode (RAG peak) | `44.59 tok/s` | `88.3 tok/s` *(91.0 w/ FP8 draft)* | **50.5%** *(49.0% FP8)* | Same as above (`acc_len = 7.06`) |
| `exact` `c4` Aggregate Decode (`4K`) | `31.96 tok/s` *(serialized)* | `80.6–106.7 tok/s` | **30–40%** | Single-connection `serveOne()` (no continuous batching) |
| `exact` Cold Prefill (`1K–4K`) | `486.7–527.0 tok/s` | `1,369 tok/s` | **35.6–38.5%** | Scatter-store NAX GEMM + `moe_prefill` empty experts |
| `fp8` / `nvfp4` Cold Prefill (`1K`) | `214.3` / `196.5 tok/s` | `1,445 tok/s` | **13.6–14.8%** | Scalar dequant dense prefill (no NAX FP8/FP4 tiles) |
| `exact` Long-Context Prefill (`32K`) | `432.9 tok/s` | `1,262 tok/s` | **34.3%** | NAX GEMM + `BQ=32, BK=32` FlashPrefill |
| `exact` Long-Context Prefill (`128K`) | `239.7 tok/s` | `994 tok/s` | **24.1%** | `BQ=32, BK=32` scalar KV load in FlashPrefill |
| `exact` Long-Context Prefill (`256K`) | `121.2 tok/s` | `775 tok/s` | **15.6%** | FlashPrefill attention bandwidth & barrier overhead |
| `exact/fp8-kv` Long-Context Prefill (`512K`) | `95.4 tok/s` | `538 tok/s` | **17.7%** | FlashPrefill attention (`62.6%` of total FLOPs) |
| `exact` Long-Context Decode (`128K` / `256K` / `512K`, `spec off`) | `10.84` / `9.47` / `7.17 tok/s` | `31.4` / `27.7` / `22.3 tok/s` | **34.5%** / **34.2%** / **32.2%** | Target decode GEMV/MoE + KV read bandwidth |

### 5.5 Phase 6 Final (`fcc6fdc`, Code `4fca11e`) — Baseline → Now → `% of Practical Ceiling`

Locked winning lossless config (`best-config.json`): `--mode exact --kv bf16 --spec dflash2 --draft-mode fp8 --moe-decode-v2 --nax-v2 --flash-prefill-v2 --prefix-cache --paged-kv --max-batch 4`. Harnesses are kept strictly separate (`./ms bench` `T=0.0` greedy vs `hillclimb_bench.py` `T=0.6` HTTP/SSE medians).

| Metric | Harness | Baseline (`02b5ce9`) | Phase 6 Final (`fcc6fdc`) | Practical Ceiling | `% Ceiling` (Before → Now) |
|---|---|---:|---:|---:|---:|
| `exact + DFlash2` `c1` Decode (4-dom greedy mean) | `./ms bench` (`T=0.0`, `D=128`) | `31.96 tok/s` | **`34.98 tok/s`** *(chat 35.47, code 30.62, math 33.59, rag 40.24)* | `64.4 tok/s` *(FP8 draft, `a=5.0`)* | `49.6%` → **`54.3%`** |
| `exact + DFlash2` `c1` Decode (6-prompt median) | `hillclimb_bench.py` (`T=0.6`, HTTP/SSE) | `19.39 tok/s` | **`21.09 tok/s`** *(clean-build; `20.92` A/B)* | `~56–64 tok/s` | `~32%` → **`~35%`** |
| `exact + DFlash2` `c1` 4-Domain Median | `hillclimb_bench.py` (`T=0.6`, HTTP/SSE) | `24.67 tok/s` | **`26.94 tok/s`** *(clean-build; `26.79` A/B)* | `64.4 tok/s` | `38.3%` → **`41.8%`** |
| `exact` `c4` Concurrent Aggregate Decode (`4K`) | `hillclimb_bench.py` (`T=0.6`, 4 concurrent) | `21.01 tok/s` *(serialized, overlap 2.38)* | **`28.45–28.52 tok/s`** *(overlap **`3.99/4.00`**)* | `80.6 tok/s` *(`B=4` no-spec)* / `106.7` *(spec)* | `26.1%` → **`35.4%`** *(no-spec)* |
| `exact` Cold Prefill (`2,923` tok / `4K`) | `hillclimb_bench.py` (HTTP/SSE) | `442.2 tok/s` | **`470.6–478.1 tok/s`** *(+8.1%)* | `1,369 tok/s` *(`MFU=0.5`)* | `32.3%` → **`34.9%`** |
| `exact` Long-Context Prefill (`21,659` tok / `32K`) | `hillclimb_bench.py` (HTTP/SSE) | `400.4 tok/s` | **`443.8–443.9 tok/s`** *(+10.8%)* | `1,262 tok/s` *(`MFU=0.5`)* | `31.7%` → **`35.2%`** |
| `exact` Long-Context Prefill (`128K` needle) | `./ms longctx` (`131,072` tok) | `239.7 tok/s` | **`338.8 tok/s`** (**`+41.3%`**) | `994 tok/s` *(`MFU=0.5`)* | `24.1%` → **`34.1%`** |
| `fp8` / `nvfp4` Cold Prefill (`1K`, opt-in) | `./ms bench` (`P=1024`, HW NAX FP8/FP4) | `214.3` / `196.5 tok/s` | **`495.0` / `504.5 tok/s`** (**`2.31×–2.57×`**) | `1,445 tok/s` *(`MFU=0.5`)* | `13.6–14.8%` → **`34.3–34.9%`** |
| `exact` 85%-Window Needle Prefill / Decode (`54.7K`) | `publishing.md` Gate #5 (`54,675` tok, 3/3 PASS) | — | **`406.8 tok/s`** prefill / **`20.07 tok/s`** decode | `~1,170 tok/s` / `~60 tok/s` | **`34.8%`** / **`33.5%`** |
| Wired GPU RAM / Mac (`exact + DFlash2`) | `tools/mem_macos.sh` peak RSS | `273.81 GiB` *(BF16 draft, c1)* | **`270.27 GiB`** *(c1)* / **`273.10 GiB`** *(c4 paged)* | `480 GiB` working set | **`56.3–56.9%`** |

---

## 6. Phase 7 Ceilings & Structural Headroom (`ceiling.py` on `configs/ceiling-muse-phase7.json`)

Computed from `configs/ceiling-muse-phase7.json` (which locks the Phase 6 winning **FP8 `DFlash2`** draft baseline: `draft_layer_gb = 0.707`, `draft_head_gb = 0.030` ⇒ `5.161 GB/cycle` at `K=7`) via:

```bash
python3 tools/inference-optimisation-skill/skills/inference-optimisation/scripts/ceiling.py configs/ceiling-muse-phase7.json
```

Phase 7 targets three structural leaps beyond Phase 6 (`fcc6fdc`):
1. **`c4` Continuous-Batched Speculative Verify (`K=3`, `accept=2.90`, `B_total=16`, FP8 `DFlash2`):** replaces non-speculative `B=4` decode with batched `K=3` speculation (`B_total = 4 × 4 = 16`).
2. **`c1` Lossless 12-Node 2-Branch `DFlash2` Token Tree (`drafts=11`, `B_verify=12`, FP8 `DFlash2`):** expands up to 2 early ambiguous spine positions on CPU (`< 0.03 ms`, zero extra draft GPU passes) targeting `accept=3.8` at `T=0.6` and `accept=5.8` at `T=0.0`.
3. **`B=2048` Cold Prefill with Overlapped Dual-Rail TB5 RDMA:** hides `124 × 32 MiB` BF16 AllReduce latency behind `B=2048` NAX GEMM / MoE compute.

### 6.1 Single-User (`c1`) Decode Ceilings — Linear vs. 12-Node 2-Branch Tree (`--mode exact`, FP8 `DFlash2`)

> **Single-pass `DFlash2` draft note:** `ceiling.py` scales draft bytes linearly as `drafts × 0.737 GB` (`8.11 GB` for `drafts=11`). In reality, 12-node tree branching runs on CPU inside `CandidateSelector` over the exact same single `B=8` FP8 `DFlash2` forward pass (`5.161 GB` fixed). Both the exact `ceiling.py` output and the true fixed-`5.161 GB` single-pass (plus `+1.64 ms` TP=2 RDMA floor) ceilings are reported below.

| Regime (`c1`, `--mode exact`, FP8 `DFlash2`) | `drafts` | `accept` | `E_union` (i.i.d.) | `2K` | `4K` | `32K` | `128K` | `256K` | `512K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact non-spec (`--spec off`, `ceiling.py`) | 0 | 1.00 | 8.0 | 36.3 | **36.2** | 35.0 | 31.4 | 27.7 | 22.3 |
| Linear `DFlash2` (`K=3`, `ceiling.py`) | 3 | 2.90 | 30.5 | 57.7 | 57.6 | 56.6 | 53.2 | 49.3 | 42.9 |
| Linear `DFlash2` (code/math, `ceiling.py`) | 7 | 4.54 | 57.4 | 58.6 | 58.5 | 57.8 | 55.5 | 52.7 | 47.9 |
| Linear `DFlash2` (4-dom greedy, `ceiling.py`) | 7 | 5.00 | 57.4 | 64.5 | **64.4** | 63.7 | 61.1 | 58.0 | 52.7 |
| Linear `DFlash2` (RAG peak, `ceiling.py`) | 7 | 7.06 | 57.4 | 91.1 | **91.0** | 89.9 | 86.3 | 82.0 | 74.5 |
| **12-Node 2-Branch Tree (`T=0.6`, `ceiling.py`)** | 11 | 3.80 | 81.1 | 37.4 | **37.3** | 37.0 | 35.8 | 34.4 | 31.9 |
| **12-Node 2-Branch Tree (`T=0.6`, 1-pass `5.16 GB` / w/ RDMA)** | 11 | 3.80 | 81.1 | 37.9 / 37.3 | **37.9 / 37.3** | 37.5 / 36.9 | 36.4 / 35.8 | 34.9 / 34.4 | 32.3 / 31.9 |
| **12-Node 2-Branch Tree (`T=0.0`, `ceiling.py`)** | 11 | 5.80 | 81.1 | 57.0 | **57.0** | 56.4 | 54.7 | 52.6 | 48.7 |
| **12-Node 2-Branch Tree (`T=0.0`, 1-pass `5.16 GB` / w/ RDMA)** | 11 | 5.80 | 81.1 | 57.9 / 56.9 | **57.8 / 56.9** | 57.3 / 56.4 | 55.5 / 54.6 | 53.3 / 52.5 | 49.4 / 48.7 |

**Key Structural Tree Insight (Adaptive Branch Gating & Correlated Routing):**
- Under worst-case i.i.d. uniform routing, expanding `B=8 -> B=12` raises the expected MoE expert union from `57.4 -> 81.1` experts (`153.5 -> 198.5 GB/cycle`, `+29.3%` bytes). Thus an *unconditional* 12-node tree requires `> +29%` acceptance gain just to break even under i.i.d. routing (`a=5.8 / 5.0 = +16%` stays below linear's i.i.d. ceiling `64.4 tok/s`).
- However, in real speculative tree verify, sibling branch tokens share the **identical prefix** and compete at the exact same token position, producing strong MoE router correlation (shrinking the empirical `B=12` expert union from `81.1` toward `~58–68` experts, `~155–174 GB/cycle` ⇒ practical ceiling **`~43–48 tok/s`** at `T=0.6, a=3.8` and **`~66–74 tok/s`** at `T=0.0, a=5.8`).
- More importantly, **gating branches** on runner-up probability `>= 0.12` (or greedy logit gap `<= 2.0`) keeps confident steps at `B=8` (zero extra MoE bandwidth) while deploying `B=10..12` strictly on high-entropy positions — directly attacking Phase 6's `T=0.6` bottleneck (`21.09 tok/s` 6-prompt median, `~35%` of ceiling).

### 6.2 Concurrent (`c4`) Batched Speculative Decode Ceilings (`--mode exact`, FP8 `DFlash2`)

> **Physical `c4` aggregate note (`ceiling.py / 4`):** Per Section 5.2, vendored `scripts/ceiling.py` multiplies `n > 1` aggregate throughput by an extra factor of `n` (reporting `378 / 367 / 333 / 296 / 242 tok/s` for `c4, d=3, a=2.90`). The table below reports the **true physical aggregate ceiling** (`ceiling.py / 4`), plus the shared-weight batched FP8 `DFlash2` ceiling where the `5.161 GB` draft weights are read **once** across all 4 streams (`238.1 GB/cycle` at `4K` instead of `ceiling.py`'s `12 × 0.737 = 8.84 GB`).

| Regime (`c4` true physical aggregate tok/s) | `drafts` | `B_total` | `accept` | `2K` | `4K` | `32K` | `128K` | `256K` | `512K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact batched non-spec (`ceiling.py / 4`) | 0 | 4 | 1.00 | 81.1 | **80.6** | 74.9 | 60.2 | 47.8 | 33.8 |
| **Batched FP8 `DFlash2` (`K=3`, `ceiling.py / 4`)** | 3 | 16 | 2.90 | 94.8 | **94.6** | 91.8 | 83.2 | 74.0 | 60.6 |
| **Batched FP8 `DFlash2` (`K=3`, shared `5.16 GB` / w/ RDMA)** | 3 | 16 | 2.90 | 96.3 / 95.0 | **96.1 / 94.8** | 93.2 / 91.9 | 84.3 / 83.3 | 74.9 / 74.1 | 61.2 / 60.7 |
| Batched FP8 `DFlash2` (`K=7`, `ceiling.py / 4`) | 7 | 32 | 5.00 | 106.9 | **106.7** | 104.6 | 97.9 | 90.3 | 78.1 |
| Batched FP8 `DFlash2` (`K=7` RAG, `ceiling.py / 4`) | 7 | 32 | 7.06 | 150.9 | **150.7** | 147.7 | 138.3 | 127.5 | 110.2 |

**Why `c4` `K=3` (`B_total=16`) is the Phase 7 Throughput Multiplier:**
- Phase 6 `c4` non-speculative (`B=4`) achieved **`28.52 tok/s`** (`35.4%` of its `80.6 tok/s` ceiling) because `B=4` sits below NAX `16×64` tile saturation and reads KV cache for only `1.0` token/stream/step.
- Moving to `c4` batched speculative verify (`K=3, B_total=16, a=2.90`) raises the physical ceiling by **`+19%` at `4K` (`80.6 -> 96.1 tok/s`)** and **`+81%` at `512K` (`33.8 -> 61.2 tok/s`)**, while landing squarely on `B_total=16` (1 full `16×64` NAX tile for every dense projection and batched MoE verify!).

### 6.3 `B=2048` Cold Prefill Ceilings & Overlapped RDMA Headroom (`MFU = 0.5`)

At `B=2048` tokens, each TP=2 BF16 AllReduce transfers `2048 × 8192 × 2 B = 32.0 MiB` (`3.970 ms/sync` at measured `8.45 GB/s` dual-rail TB5 algbw from Section 1). Across `124` syncs (`62` attention `o_proj` + `62` MoE `down_proj`), **unoverlapped RDMA adds `492.3 ms` per `2048`-token chunk** — consuming `24.9%` of total prefill wall time at `2K–4K`! Double-buffered split-M (`2×1024`) RDMA overlap hiding `~80%` of wire latency (`~98.5 ms` residual boundary exposure) reclaims **`+24.8%` (`+255 tok/s`)** on the communication-inclusive ceiling:

| Context `L` | Pure Compute BF16 (`ceiling.py`, `MFU=0.5`) | Pure Compute FP8 NAX (opt-in) | `B=2048` Unoverlapped RDMA Ceiling (`492.3 ms` comm) | **`B=2048` Overlapped RDMA Ceiling (`80%` overlap)** | Phase 6 Actual (`fcc6fdc`) | `% of Overlapped Ceiling` |
|---|---:|---:|---:|---:|---:|---:|
| **`2K` (`2,048`)** | **1,377 tok/s** | 1,454 tok/s | 1,035 tok/s | **1,292 tok/s** | — | — |
| **`4K` (`4,096`)** | **1,369 tok/s** | 1,445 tok/s | 1,030 tok/s | **1,285 tok/s** | `478.1 tok/s` *(`2.9K`)* | **37.2%** *(46.4% unovl)* |
| **`32K` (`32,768`)** | **1,262 tok/s** | 1,332 tok/s | 968 tok/s | **1,189 tok/s** | `443.9 tok/s` *(`21.7K`)* | **37.3%** *(45.9% unovl)* |
| **`128K` (`131,072`)** | **994 tok/s** | 1,049 tok/s | 802 tok/s | **949 tok/s** | `338.8 tok/s` | **35.7%** *(42.2% unovl)* |
| **`256K` (`262,144`)** | **775 tok/s** | 818 tok/s | 653 tok/s | **747 tok/s** | — | — |
| **`512K` (`524,288`)** | **538 tok/s** | 567 tok/s | 476 tok/s | **524 tok/s** | — | — |

### 6.4 Phase 7 Structural Headroom Summary (Entering Phase 7 from `fcc6fdc`)

| Target Regime | Phase 6 Final (`fcc6fdc`) | Phase 7 Practical Ceiling | Structural Headroom | Primary Phase 7 Lever |
|---|---:|---:|---:|---|
| `c1` `exact + DFlash2` (`T=0.6` 6-prompt median) | `21.09 tok/s` | `37.3–47.6 tok/s` *(i.i.d. → corr. tree12)* | **`1.77×–2.26×`** | 12-node 2-branch lossless tree (`spec_tree.zig`) + MoE/GEMV kernel bandwidth |
| `c1` `exact + DFlash2` (`T=0.0` 4-dom greedy mean) | `34.98 tok/s` | `56.9–72.7 tok/s` *(tree12)* / `63.1` *(linear)* | **`1.63×–2.08×`** | Adaptive-gated tree verify + target verify kernel saturation |
| `c4` `exact` Concurrent Aggregate (`4K`) | `28.52 tok/s` *(no-spec `B=4`)* | **`94.8 tok/s`** *(`K=3, B_total=16`, shared FP8)* | **`3.32×`** | Continuous-batched `K=3` speculative verify (`B_total=16` NAX tiles) |
| `exact` Cold Prefill (`2K–4K`, `B=2048`) | `478.1 tok/s` | **`1,285–1,292 tok/s`** *(overlapped RDMA)* | **`2.69×`** | `B=2048` chunking + double-buffered split-M RDMA overlap + MoE prefill |
| `exact` Long-Context Prefill (`32K` / `128K`) | `443.9` / `338.8 tok/s` | **`1,189` / `949 tok/s`** *(overlapped RDMA)* | **`2.68×` / `2.80×`** | Overlapped RDMA + FlashPrefill v2 & `B=2048` MoE amortization |

---

## 7. Final Phase 9 Empirical Plateau vs. Practical Ceilings (Commit `7ac4a90`)

Phases 7–9 closed the three structural gaps identified in Section 6 (batched speculative `c4`, fused MoE + NAX `lm_head` + shared-KV FlashDecode + adaptive tree `c1`, and cross-layer causal `B=4096` double-buffered `--prefill-v4` hiding **100% of all 122 RDMA AllReduces**).

### 7.1 Final End-to-End Trajectory (`Phase 5 → Phase 6 → Phase 9` vs. Ceilings)

| Regime (`--mode exact --kv bf16`) | Harness | Phase 5 (`02b5ce9`) | Phase 6 (`fcc6fdc`) | **Phase 9 Final (`7ac4a90`)** | Practical Ceiling | `% Ceiling` (P5 → P9) |
|---|---|---:|---:|---:|---:|---:|
| **`c1` Open-Ended Decode** | `hillclimb_bench.py` (`T=0.6`, 6 prompts) | `19.39` | `21.09` | **`23.13 tok/s`** *(clean-build)* | `37.3–47.6` *(tree12)* | `~41%` → **`49–62%`** |
| **`c1` 4-Domain Spec Median** | `hillclimb_bench.py` (`T=0.6`, HTTP/SSE) | `24.67` | `26.94` | **`27.98 tok/s`** *(mean `27.96`)* | `64.4` | `38.3%` → **`43.4%`** |
| **`c1` Greedy Decode (`P=4096`, `K=7`)** | `./ms bench` (`T=0.0`, 128/128 lossless) | `31.96` *(4-dom)* | `34.98` *(4-dom)* | **`46.71 tok/s`** | `64.4` | `49.6%` → **`72.5%`** |
| **`c4` Concurrent Aggregate** | `hillclimb_bench.py` / 4×512 soak | `21.01` | `28.52` | **`45.73–50.62 tok/s`** *(P8 peak `49.29`, soak `50.62`)* | `94.8` *(batched spec)* | `22.2%` → **`48.2–53.4%`** |
| **Cold Prefill (`4K` raw / `2.9K` HTTP)** | `./ms bench` / `hillclimb_bench.py` | `486.7` / `442.2` | `506.1` / `478.1` | **`837.61`** / **`629.8–635.0 tok/s`** | `1,285` *(ovl RDMA)* | `37.9%` → **`65.2%`** *(raw)* |
| **Long-Context Prefill (`32K` / `21.7K`)** | `hillclimb_bench.py` (HTTP/SSE) | `400.4` | `443.9` | **`738.2 tok/s`** *(**`+84.4%` vs P5**)* | `1,189` *(ovl RDMA)* | `33.7%` → **`62.1%`** |
| **85%-Window Needle Prefill (`55.7K`)** | `./ms longctx` (`P9` flags) | — | `406.8` | **`648.1 tok/s`** *(**`+59.3%` vs P6**)* | `~1,120` | `36.3%` → **`57.9%`** |
| **Long-Context Prefill (`128K` needle)** | `./ms longctx` (`128K` / `131K`) | `239.7` | `338.8` | **`516.4 tok/s`** *(**`2.15×` vs P5**)* | `949` *(ovl RDMA)* | `25.3%` → **`54.4%`** |
| **Wired GPU RAM / Mac** | `tools/mem_macos.sh` | `273.81 GiB` | `273.10 GiB` | **`277.38 GiB`** | `480 GiB` | **57.8%** |

### 7.2 Why Remaining Headroom Is Bounded by Hardware & Checkpoint Physics

1. **Cross-Layer Causal Prefill (`--prefill-v4`):** By scheduling `mb0` of layer `l+1` (causal attention + `o_proj`) concurrently with the `134 MiB` `moe_down(mb1)` RDMA AllReduce of layer `l`, `122/122` inter-layer RDMA syncs are 100% hidden (`837.61 tok/s` at 4K = `65.2%` of the `MFU=0.5` BF16 roofline; `738.2 tok/s` at 32K = `62.1%`; `516.4 tok/s` at 128K = `54.4%`). The remaining gap to `MFU=0.5` is intrinsic NVFP4 dequantization + scattered MoE token routing overhead across 256 experts.
2. **Decode Multi-Slab Memory Wall:** Microbenchmarks (`hw-bench --p8`) confirm that live Metal 4 kernels already sustain `763 GB/s` (`moe_verify_v3`), `781 GB/s` (`lm_head_sharded_bf16_nax`), and `694–712 GB/s` (dense GEMMs) across 18 cold 16 GiB slabs, leaving minimal single-kernel bandwidth headroom.
3. **`c4` Batched Speculation Optimum (`K=4`):** Empirical sweeps across `K ∈ {3, 4, 5, 7}` confirmed an exact convex peak at `K=4` (`B_total = 20`, `45.73–50.62 tok/s`), beyond which the `E_union` MoE expert set grows faster than `T=0.6` draft acceptance.
4. **SWA vs. Global Attention Cache Regime:** SWA-2048 KV is only `4.19 MiB/layer` (100% M5 Ultra L2-resident), whereas global layers at `>= 16K` spill to DRAM; gating `flash_decode_shared_kv_v2` to `is_full_attention && eff_kv >= 16384` sits at the exact L2/DRAM crossover.



---

## 8. Phase 10 Final Plateau & Opt-In Precision Ceilings (Commit `cb34eaa`)

Phase 10 locked **`QOS_CLASS_USER_INTERACTIVE` (`PRIO_DARWIN_PROCESS=0`)**, **`neon_add_bf16` `4 MiB` GCD threshold + `rdma_allgather_interleave_bf16`**, **16-node 3-way lossless speculative tree (`--spec-tree-16`)**, and **`--batched-draft-k 5`** into `./ms start` and `best-config.json` (keeping `--mode exact --kv bf16` as sole default), and empirically quantified opt-in `--mode fp8` and `--mode nvfp4` at 4K:

| Mode / Regime (`cb34eaa`) | Harness | Weights / Mac | Prefill (`4K` / `32K`) | Decode (`c1` / `c4`) | 4K FP64 KLD (`Top-1` / `Top-5`) |
|---|---|---:|---:|---:|---|
| **`--mode exact --kv bf16`** *(Default, Clean Build)* | `hillclimb_bench.py` (`T=0.6`) | `255.8 + 3.9 GiB` | `629.5` / **`738.6 tok/s`** | `c1 21.86` (brack.) / **`spM 28.11` (`rag 31.58`)** / **`c4 47.06–49.95`** | **`0.005528`** (**`100.00%` / `100.00%`**) |
| **`--mode exact --kv bf16`** *(Default, Greedy)* | `./ms bench` (`4K`, `T=0.0`, `K=7`) | `255.8 + 3.9 GiB` | **`835.87 tok/s`** | **`44.21 tok/s`** (`128/128` lossless; `code` tree **`34.84`**) | **`0.005528`** (**`100.00%` / `100.00%`**) |
| **`--mode fp8 --kv bf16`** *(Opt-in)* | `./ms bench` / `./ms kld` (`4K`, `T=0.0`) | `232.9 + 3.9 GiB` | **`629.68 tok/s`** | **`51.27 tok/s`** (`verify = 124.65 ms/cyc`) | `0.086403` (`92.19%` / **`100.00%`**) |
| **`--mode nvfp4 --kv bf16`** *(Opt-in)* | `./ms bench` / `./ms kld` (`4K`, `T=0.0`) | `222.8 + 3.9 GiB` | **`872.56 tok/s`** | **`64.26 tok/s`** (`verify = 99.57 ms/cyc`, **`3.10×` vs `mlx-vlm`**) | `0.038367` (`95.31%` / **`100.00%`**) |


---

## 9. Phase 13 Hardware-Saturated Plateau (Commit `966eff8`)

Phases 11–13 closed every remaining structural gap identified in Phase 10, lifting `--mode exact --kv bf16` to physical hardware saturation:

| Mode / Regime (`966eff8`) | Harness | Weights / Mac | Prefill (`4K` / `32K`) | Decode (`c1` / `c4`) | 4K FP64 KLD (`Top-1` / `Top-5`) |
|---|---|---:|---:|---:|---|
| **`--mode exact --kv bf16`** *(Default, `p13-final`)* | `hillclimb_bench.py` (`T=0.6`, 0 flags) | `255.8 + 3.9 GiB` | **`668.4`** / **`810.1 tok/s`** | **`c1 27.79`** (peak `40.82`) / **`spM 33.24`** (`code 43.29`) / **`c4 57.03`** | **`0.004824`** (**`100.00%` / `100.00%`**) |
| **`--mode exact --kv bf16`** *(Default, Greedy)* | `./ms bench` (`4K`, `T=0.0`, `K=7`) | `255.8 + 3.9 GiB` | **`929.21 tok/s`** | **`57.61 tok/s`** (peak `58.37`; `58.88` @ 1K `128/128` lossless) | **`0.004824`** (**`100.00%` / `100.00%`**) |
| **`--mode nvfp4 --kv bf16`** *(Opt-in)* | `./ms bench` (`4K`, `T=0.0`, `K=7`) | `219.0 + 3.9 GiB` | **`933.56 tok/s`** (peak `937.6`) | **`65.44 tok/s`** (peak `66.14`, `verify = 97.42 ms/cyc`, **`3.15×` vs `mlx-vlm`**) | `0.038367` (`95.31%` / **`100.00%`**) |

**End-of-Phase-13 Roofline Accounting (`B=8`, `verify = 117.56 ms`, `draft = 11.58 ms`):**
- `moe_gpu = 58.13 ms`: `99–100%` of M5 Ultra's `985 GB/s` physical DRAM ceiling (`moe_verify_v3` measures `971–1,010 GB/s` on GPU-first-touched cold slabs).
- `attn_gpu = 38.94 ms`: `~24.0 ms` dense BF16 (`17.66 GiB`) + `5.45 ms` `FlashDecodeNAX` (`4K`) + `3.5 ms` norms/RoPE/combine + `~6 ms` Metal 4 CB overhead.
- `attn_rdma + moe_rdma = 10.78 ms`: `124` dual-rail TB5 RDMA AllReduces (`~87 µs` avg).
- `tail_gpu = 2.74 ms`: `1.65 GiB` BF16 `lm_head` (`2.44 ms`) + `topk` (`0.27 ms`).
- `4K` cold prefill (`4,408 ms` = `929.21 tok/s`): `2,632 ms` GPU compute (NAX `~119 TFLOPS` + `BM=64` MoE + `FlashPrefill` + `61 ms` FP32 NAX router) + `~1,776 ms` dual-rail TB5 RDMA tail & `DFlash2` context ingest. No further lossless `>= +5%` lever remains.

---

## 10. `muse-spark-metal-fp8` (`FP8-g32-MSE` + 100% BF16 Dense) Ceilings & Baseline (`fdd6ab8`)

Computed directly from exact `FP8-g32-MSE` tensor sizes and verified via:

```bash
python3 $HOME/ai/.agents/skills/inference-optimisation/scripts/ceiling.py configs/ceiling-muse-fp8.json
```

### 10.1 Exact Per-Mac & Cluster Byte Footprint (`100% BF16 Dense + 60L FP8-g32-MSE Experts`)

| Component | Per TP=2 Mac | Cluster-Wide (TP=2) | Notes |
|---|---:|---:|---|
| **Routed MoE `L1–L60` (`FP8-g32-MSE`, 60L × 256E)** | **`382.50 GiB`** (`410.71 GB`) | **`765.00 GiB` (`821.412 GB`)** | **`25.5 MiB/expert/Mac`** (`16` `gate_up` + `1` `half2` sc + `8` `down` + `0.5` `half` sc); `6.375 GiB/layer/Mac` |
| **Routed MoE `L0`, `L61` (`BF16`, 2L × 256E)** | **`24.00 GiB`** (`25.77 GB`) | **`48.00 GiB` (`51.540 GB`)** | `48.0 MiB/expert/Mac` (`100%` unquantized BF16) |
| **Combined 62-Layer Expert Pool (`experts_gb`)** | **`406.50 GiB`** (`436.48 GB`) | **`813.00 GiB` (`872.952 GB`)** | `1.795×` NVFP4's `486.406 GB` expert pool |
| Dense Attention, Projections, Norms & FP32 Router (`dense_gb`) | `16.71 GiB` (`17.95 GB`) | `33.43 GiB` (`35.892 GB`) | `100%` BF16 + FP32 router |
| Output Head (`lm_head_gb`, BF16) | `1.54 GiB` (`1.655 GB`) | `3.08 GiB` (`3.310 GB`) | Sharded `101,024` rows/rank |
| `DFlash2` FP8 Draft Model (1 pass per cycle) | `2.50 GiB` (`2.58 GB`) | `4.81 GiB` (`5.161 GB`) | `4.950 GB` body + `0.211 GB` selector |
| **Active `B=1` Decode Weights (8/256 experts + dense + head)** | **`30.96 GiB` (`33.24 GB`)** | **`61.92 GiB` (`66.482 GB`)** | `27.280 GB` experts + `35.892 GB` dense + `3.310 GB` head |
| **Total Wired Peak (`--ctx 131072`, BF16 KV, `c4` paged)** | **`458.59 GiB / 480 GiB`** | `917.18 GiB / 960 GiB` | `435.77 GiB` weights + `4.54 GiB` KV + draft/scratch |

### 10.2 Physical `FP8-g32-MSE` Decode Bandwidth Ceilings (`1,981 GB/s` + `1.49 ms` RDMA, Fixed `5.161 GB` FP8 `DFlash2`)

> **Physical `c4` note:** As in Section 5.2, `ceiling.py` multiplies `n=4` aggregate throughput by an extra `4×` (reporting `220 / 232 / 219 / 213 tok/s` at `4K` for `d=0/3/4/5`). The table below reports the **true physical aggregate ceiling** (`1,981 GB/s` with `1.49 ms` RDMA and shared `5.161 GB` draft pass).

| Regime (`FP8-g32-MSE`, `--mode exact --kv bf16`) | `B_ver` | `accept` | `E_union` (i.i.d.) | `Bytes / cyc (4K)` | `4K` | `32K` | `128K` | `256K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c1` `B=1` non-spec (`--spec off`)** | 1 | 1.00 | 8.0 | `66.8 GB` | **`28.4`** *(29.7 raw)* | `27.7` | `25.4` | `22.9` |
| **`c1` linear `K=7` (`--spec-tree off`, `a=4.54`)** | 8 | 4.54 | 57.4 | `240.4 GB` | **`37.0`** | `36.7` | `35.7` | `34.6` |
| **`c1` linear `K=7` (`--spec-tree off`, `a=5.00`)** | 8 | 5.00 | 57.4 | `240.4 GB` | **`40.7`** | `40.4` | `39.4` | `38.1` |
| **`c1` greedy `K=7` (`--spec-verify`, `a=7.94`)** | 8 | 7.94 | 57.4 | `240.4 GB` | **`64.6`** | `64.1` | `62.5` | `60.4` |
| **`c1` tree `N=8` (`T=0.6`, `a=3.40`)** | 8 | 3.40 | 57.4 | `240.4 GB` | **`27.7`** | `27.5` | `26.8` | `25.9` |
| **`c1` tree `N=10` (`T=0.6`, `a=3.60`)** | 10 | 3.60 | 69.6 | `282.1 GB` | **`25.0`** | `24.9` | `24.3` | `23.6` |
| **`c1` tree `N=12` (`T=0.6`, `a=3.80`)** | 12 | 3.80 | 81.1 | `321.2 GB` | **`23.2`** *(~28–33 corr.)* | `23.1` | `22.6` | `22.1` |
| **`c1` tree `N=12` (`T=0.0`, `a=5.80`)** | 12 | 5.80 | 81.1 | `321.2 GB` | **`35.4`** *(~43–49 corr.)* | `35.2` | `34.6` | `33.7` |
| **`c4` non-spec (`B=4`, `a=1.00`)** | 4 | 1.00 | 30.5 | `144.4 GB` | **`53.8`** | `51.2` | `43.9` | `36.9` |
| **`c4` batched spec `k=3` (`B=16`, `a=2.90`)** | 16 | 2.90 | 102.0 | `393.1 GB` | **`58.0`** | `56.9` | `53.5` | `49.6` |
| **`c4` batched spec `k=4` (`B=20`, `a=3.20`)** | 20 | 3.20 | 120.3 | `455.8 GB` | **`55.3`** | `54.4` | `51.5` | `48.2` |
| **`c4` batched spec `k=5` (`B=24`, `a=3.50`)** | 24 | 3.50 | 136.5 | `510.9 GB` | **`54.0`** | `53.2` | `50.7` | `47.7` |

**Why FP8-g32 Has Different Speculative Optima Than NVFP4:**
- Because each FP8-g32 expert is `25.5 MiB/Mac` (`1.89×` NVFP4), widening verify batches from `B=8 -> B=12` adds `+80.8 GB/cycle` (`+33.6%`), and widening `c4` from `k=3 (B=16) -> k=5 (B=24)` adds `+117.8 GB/cycle` (`+30.0%`). Consequently, `N=8/10` trees, `adaptive_k` spine pruning, and `c4` `k=3/4` have strictly higher physical ceilings under FP8-g32 than `N=12/16` and `k=5`.
- Notice that `fdd6ab8`'s `c1_decode = 25.57 tok/s` already exceeds the *i.i.d.* `N=12` ceiling (`23.2 tok/s`) because sibling tree tokens share the same prefix and produce strongly correlated MoE routing (`E_union ≈ 55–65` instead of `81.1`, giving a correlated practical ceiling of `~28–33 tok/s` at `a=3.8` and `~37–45 tok/s` on 4-domain prompts).

### 10.3 `FP8-g32-MSE` Prefill Compute Ceilings (`MFU = 0.5`, Native `FP16 × FP8` NAX `254.8 TFLOPS`)

| Context `L` | Active FLOPs / tok | BF16 NAX (`241.4 TFLOPS`) | **Native `FP16 × FP8` NAX (`254.8 TFLOPS`, `ceiling.py`)** |
|---|---:|---:|---:|
| **`4K` (`4,096`)** | `88.16 GFLOPs` | `1,369 tok/s` | **`1,445 tok/s`** |
| **`32K` (`32,768`)** | `95.68 GFLOPs` | `1,262 tok/s` | **`1,332 tok/s`** |
| **`128K` (`131,072`)** | `121.45 GFLOPs` | `994 tok/s` | **`1,049 tok/s`** |
| **`256K` (`262,144`)** | `155.81 GFLOPs` | `775 tok/s` | **`818 tok/s`** |

### 10.4 Current `muse-spark-metal-fp8` Baseline (`fdd6ab8` / `fp8-l2-hoist-4t`) — `% of Practical Ceiling`

| Workload | Harness | Current (`fdd6ab8`) | Practical Ceiling (`FP8-g32`) | Current `% of Ceiling` | Primary Headroom Lever |
|---|---|---:|---:|---:|---|
| **`c1_decode` (`T=0.6`, 6-prompt median)** | `hillclimb_bench.py` (`--ctx 131072`) | **`25.57 tok/s`** | `28–33 tok/s` *(corr. `N=12`)* / `37.0` *(`K=7`)* | **`77–91%`** *(corr.)* / **`69.1%`** *(`K=7`)* | `N=8/10` tree, `adaptive_k`, `k+=1024u` verify, pruned draft head |
| **`spec_4dom_mean` (`T=0.6`, 4 domains)** | `hillclimb_bench.py` (`--ctx 131072`) | **`31.21 tok/s`** *(code `39.69`)* | `40.7 tok/s` *(`a=5.0`, `B=8`)* | **`76.7%`** | `N=8/10` / `--spec-tree off`, `adaptive_k`, `--spec-pld`, `k+=1024u` |
| **`c4_aggregate` (4 concurrent, `k=5`)** | `hillclimb_bench.py` (`--ctx 131072`) | **`45.26 tok/s`** *(overlap `3.61×`)* | `54.0 tok/s` *(`k=5`)* / **`58.0`** *(`k=3`)* | **`83.8%`** *(`k=5`)* / **`78.0%`** *(`k=3`)* | `--batched-draft-k 3/4`, pruned BF16 draft `lm_head`, `k+=1024u` |
| **`B=1` unspeculated decode (`--spec off`)** | `./ms bench` (`T=0.0`) | **`12.25 tok/s`** | **`28.4 tok/s`** *(29.7 raw BW)* | **`43.1%`** | `tg=64` `2R/SG` `gate_up` + `k+=1024u` 1-group/lane |
| **Greedy `DFlash2` (`--spec-verify`, `a=7.94`)** | `./ms bench` (`1K`, `128/128` lossless) | **`46.47 tok/s`** | **`64.6 tok/s`** *(`B=8`, `a=7.94`)* | **`71.9%`** | `k+=1024u` verify + pruned draft `lm_head` |
| **`prefill_4096` (`2,923` tok HTTP)** | `hillclimb_bench.py` (`--ctx 131072`) | **`640.3 tok/s`** | **`1,445 tok/s`** *(FP8 NAX `MFU=0.5`)* | **`44.3%`** | **Track 2: Native `FP16 × FP8` NAX MoE prefill (`254.8 TFLOPS`)** |
| **`prefill_32768` (`21,659` tok HTTP)** | `hillclimb_bench.py` (`--ctx 131072`) | **`768.6 tok/s`** | **`1,332 tok/s`** *(FP8 NAX `MFU=0.5`)* | **`57.7%`** | **Track 2: Native `FP16 × FP8` NAX MoE prefill + `--chunk` check** |
| **`128K` BF16 KV needle prefill** | `./ms longctx` (`128,000` tok) | **`565.5 tok/s`** | **`1,049 tok/s`** *(FP8 NAX `MFU=0.5`)* | **`53.9%`** | **Track 2: Native `FP16 × FP8` NAX MoE prefill** |
| **`256K` FP8 KV needle prefill** | `./ms longctx` (`256,000` tok) | **`344.7 tok/s`** | **`818 tok/s`** *(FP8 NAX `MFU=0.5`)* | **`42.1%`** | **Track 2: Native `FP16 × FP8` NAX MoE prefill** |
| **Wired GPU RAM / Mac (`--ctx 131072`)** | `tools/mem_macos.sh` peak RSS | **`458.59 GiB`** *(swap `0.101`)* | `480 GiB` working set (`465` cap) | **`95.5%`** | Keep `< 465 GiB` (`+0.25–0.50 GiB` headroom for pruned draft head) |

### 10.5 Final Qualified Clean-Checkout Trajectory (`fp8-baseline` → `fp8-l2` → Final Locked Default `be07f4e`)

Across **37 interleaved `Control → Candidate → Control` runs** (`Steps 2, 4, 7`) + unbiased `2 × 6.375 GiB` GPU-PRNG cold-slab microbenches (`./ms hw-bench --solo --fp8-decode`), `Verify v3` SIMD ALU is empirically verified at **`1,001.2–1,012.8 GB/s` (~100% of M5 Ultra physical DRAM bandwidth!)** with `0` TG SRAM and `0` barriers, locking **`--spec-tree-nodes 12 --batched-draft-k 4 --chunk 4096`** into `./ms start` and `best-config.json`:

| Workload | Harness | Initial `fp8-baseline` | Phase 1 (`fp8-l2`) | **Final Qualified (`be07f4e`)** | Practical Ceiling | **`% of Ceiling` (Before → Final)** |
|---|---|---:|---:|---:|---:|---:|
| **`c1_decode` (`T=0.6`, 6-prompt med)** | `hillclimb_bench.py` (`--ctx 131072`) | `19.03 tok/s` | `25.57 tok/s` | **`23.81–25.57 tok/s`** *(med `23.85`, peak `40.71`)* | `28–33 tok/s` *(corr. `N=12`)* | `~62%` → **`~77–86%`** |
| **`spec_4dom_mean` (`T=0.6`, 4 domains)** | `hillclimb_bench.py` (`--ctx 131072`) | `24.96 tok/s` | `31.21 tok/s` | **`30.51–34.77 tok/s`** *(med `31.07`)* | `40.7 tok/s` *(`B=8`, `a=5.0`)* | `61.3%` → **`76.3–85.4%`** |
| **`c4_aggregate` (4 concurrent)** | `hillclimb_bench.py` / 3-wave soak | `36.21 tok/s` | `45.26 tok/s` *(`k=5`)* | **`46.01 tok/s` soak** (`45.67` med / **`48.74` peak**, `k=4`) | **`55.3 tok/s`** *(`k=4`, `B=20`)* | `67.1%` → **`83.2–88.1%`** (**`+27.1%`–`+34.6%`**) |
| **Greedy `DFlash2` (`--spec-verify`)** | `./ms bench` (`1K`, `128/128` lossless) | `46.47 tok/s` | `46.47 tok/s` | **`51.37 tok/s`** (`acc_len=7.94`, `ver=142.5 ms`) | **`64.6 tok/s`** *(`B=8`, `a=7.94`)* | `71.9%` → **`79.5%`** (**`+10.5%`**) |
| **`B=1` MoE cold-slab BW (opt-in `--moe-decode-v4`)** | `./ms hw-bench --solo --fp8-decode` | `953 / 861 GB/s` | `953 / 861 GB/s` | **`992.9 / 942.1 GB/s`** (`+4.23%` / **`+9.37%`**) | `990.7 GB/s` / Mac | `96% / 87%` → **`100% / 95.1%`** |
| **`prefill_4096` (`2,923` tok HTTP)** | `hillclimb_bench.py` (`--ctx 131072`) | `628.9 tok/s` | `640.3 tok/s` | **`638.0–643.3 tok/s`** | `1,445 tok/s` *(FP8 NAX `MFU=0.5`)* | `43.5%` → **`44.2–44.5%`** |
| **`prefill_32768` (`21,659` tok HTTP)** | `hillclimb_bench.py` (`--ctx 131072`) | `654.5 tok/s` | `768.6 tok/s` | **`767.9–770.8 tok/s`** | `1,332 tok/s` *(FP8 NAX `MFU=0.5`)* | `49.1%` → **`57.6–57.9%`** (**`+17.8%`**) |
| **`128K` BF16 KV needle prefill** | `./ms longctx` (`128,000` tok, PASS) | `565.5 tok/s` | `565.5 tok/s` | **`566.0 tok/s`** (`KV = 4.54 GiB`) | `1,049 tok/s` *(FP8 NAX `MFU=0.5`)* | `53.9%` → **`54.0%`** |
| **True 816B BF16 KLD (`9,671` tok / `64` pos)** | `./ms kld` vs `ref_logits_true_bf16_4k.bin` | `0.007469` | `0.007469` | **`0.007469`** (**`100.00%` Top-1 / `100.00%` Top-5**) | `<= 0.0075` | **0 quality loss** |
| **Wired GPU RAM / Mac (`--ctx 131072`)** | `tools/mem_macos.sh` / 3-wave soak | `460.05 GiB` | `458.59 GiB` | **`458.93 GiB`** flat (`swap <= 0.069 GiB`) | `480 GiB` working set (`465` cap) | **`95.6%`** (0 leak) |

### 10.6 Phase 2 Move-37 Hybrid Campaign (`--adaptive-k-batched` + `--moe-prefill-flat-sw`, Commit `3a54aef`)

Guided by the `move-37` + `inference-optimisation` analysis (**26 additional serialized runs** across Brackets `P2-A`, `P2-B1`, `P2-B2`, `P2-C`, `P2-D`, and clean qualification `fp8-p2-final`, plus Zipfian-skewed `α = 1.1` cold-slab microbenches):

- **Locked Production Additions (`./ms start --ctx 131072` & `best-config.json`):**
  1. **`--adaptive-k-batched` (Move 2A):** Isolates confidence-gated early-stop strictly to batched `c2..c4` DFlash2 proposals (`proposeDFlash2BatchedLocked`), leaving the `c1` 12-node tree untouched. Across **6 warm runs**, `c4_aggregate` rose from **`43.37` → `46.63 tok/s` mean (`+7.52%`)**, peaking at **`48.45–49.47 tok/s`** (**`87.6–89.5%`** of `55.3 tok/s` `k=4` physical ceiling) with zero regression on `c1` or prefill.
  2. **`--moe-prefill-flat-sw` (Move 1A):** Flattened `(expert, m_tile_64)` indirect work-tile builder (`moe_build_expert_buckets_flat`, single packed `uint32_t` per tile reusing `expert_offsets` with zero extra buffer slots) driving `0`-ULP bitwise-identical `sw_bm64`. Eliminates Zipfian hot-expert serial stragglers (`>10σ` lift on `prefill_32768`: **`768.2 → 772.4 tok/s`** = **`58.0%`** of ceiling; new record **`prefill_4096 = 644.4 tok/s`** = **`44.6%`** of ceiling; cold 1.5K TTFT **`2515.8 ms`**) while preserving exact **`mean_kld = 0.007469`** (`100.00%` Top-1) and **`acc_len = 7.94 (100.0%)`** on `128/128` greedy `--spec-verify`.
- **Silicon-Tested & Opt-In / Rejected:**
  - `--moe-prefill-flat-nax-sg8` (flat-tile 1-pass `sg8` NAX `gate_up` + `sg4` `down`): Eliminated 2-pass `sg4`'s `128 MiB` `mid` DRAM round-trip (`736.4 → 779.1 tok/s` on `prefill_32768`, `+5.8%`), but clean-checkout qualification showed FP16 prefill regressed `1024`-tok prefill (`-3.4%`), `128K` longctx (`562.3` vs `566.0`), and perturbed the prompt KV cache (`acc_len 7.94 → 7.47`) — kept opt-in, NOT default.
  - `--c4-global-budget 20/24` (`-12.1% / -5.0% c4`), `--spec-tree-sequoia` (`-7.2% c1`, priority queue stole depth-5..7 spine nodes), `--draft-temp-scale 0.80 / 1.15` (noise / `-8.4% 4dom`) — all kept opt-in / rejected.
