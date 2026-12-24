# LEARNINGS — muse-spark-metal-fp8

Hard-won Apple Silicon M5 Ultra (`applegpu_g17d`) + macOS 27.2.1 + Metal 4.1 + dual-rail TB5 RDMA systems engineering findings from scaling an 816B MoE model to **435.8 GiB/Mac wired weights** (~458.6 GiB total wired per 512 GiB Mac Studio) with zero 4-bit layers.

---

## 1. Three Landmark macOS 27 / Metal 4.1 / APFS Systems Discoveries at >430 GiB Wired

### A. Incremental Slab-by-Slab `MTLResidencySet` Wiring + `host_statistics64` Guard
- **Failure Mode:** Calling a single monolithic `[residency commit]; [residency requestResidency];` on `32 × 16 GiB` (`435.78 GiB`) slabs when `~246 GiB` of clean file-backed pages sit in XNU's UBC cache causes IOGPU to silently decline wiring the set (`wired` stays at `~6.8 GiB` while `436 GiB` of anonymous slab pages remain unwired). Subsequent GPU first-touch + `pread` faults force XNU `vm_pageout` to compress `436 GiB` of unwired pages instead of evicting clean file cache, exhausting free RAM and starving `watchdogd` for 90s (simultaneous kernel panic).
- **Root Fix (`src/arena.zig`, `src/weights.zig`, `src/engine.zig`, `native/metal_bridge.mm`):**
  1. Call `ctx.commitResidency()` **after every single 16 GiB slab** inside `GpuArena.initFromPlan` so XNU smoothly evicts clean file cache in `+16 GiB` increments.
  2. Split `firstTouchArena` into **one command buffer per slab** instead of faulting 28.5M pages in a single CB.
  3. Query `host_statistics64(HOST_VM_INFO64)` via `mm_get_vm_stats()` right after wiring and **fail fast with `error.InsufficientWiredMemory`** if `wired < 80%` of arena or `comp > 16 GiB` before touching a single page.

### B. Darwin XNU `F_NOCACHE` Requires 16 KiB Page-Aligned Offset, Length, and Buffer
- **Failure Mode:** Setting `fcntl(fd, F_NOCACHE, 1)` on `.safetensors` files whose data section begins at an unaligned offset (e.g., `512` bytes) causes Darwin XNU `cluster_read_ext` to fall back to cached UBC I/O on `4 MiB` `pread`s — leaking **75% (`192 MiB` per `256 MiB` read)** into `File-backed pages` (`+200 GiB` during a 382.5 GiB load, triggering macOS jetsam `Killed: 9` at 60% progress).
- **Proof on cold `layer-57.safetensors`:**
  - Unaligned offset `512`, `4 MiB` `pread`, `F_NOCACHE=1`: **`+192.0 MiB` UBC growth** (75% leak).
  - 16 KiB page-aligned window + `16 KiB`-aligned bounce buffer + `F_NOCACHE=1` + `F_RDAHEAD=0`: **`+0.0 MiB` UBC growth** (100% bypass).
- **Root Fix (`src/safetensors.zig: preadAll`):** Round every bounce-buffer `pread` offset down and length up to `16 KiB` (`IO_PAGE_ALIGN = 16384`), set `F_RDAHEAD = 0` alongside `F_NOCACHE = 1`, and slice out the exact `[skip .. skip + want]` bytes. Across a full `435.77 GiB` load (`37.9s`, `11.5 GiB/s`), `File-backed` stays completely flat (`0.00 GiB` growth).

### C. Eliminating macOS 27's 2.5s GPU MMU Idle-Unwire TP=2 Ping-Pong Resonance (`2,988 ms → 0.3 ms`)
- **Failure Mode:** On macOS 27 with default `iogpu.disable_wired_collector=0`, if a `MTL4CommandQueue` runs **no real GPU compute dispatch** for `> ~2.5s`, IOGPU evicts the GPU MMU page tables for the `436 GiB` residency set. Re-populating those tables on the next CB takes `2.7–4.4 seconds`. Across a TP=2 RDMA cluster, a single `>2.5s` stagger on Rank 1 leaves Rank 0 idle in `rdma_barrier` past the `2.5s` cliff, unwiring Rank 0; when Rank 0 then pays `3.4s` to re-wire, Rank 1 sits idle in the next `rdma_barrier` past `2.5s`, locking both Macs into a **permanent self-sustaining ping-pong oscillation** (`wait=3,425 ms, gpu=14 ms` on alternating segments!).
- **Key Discovery (`probe_ka` benchmark on 432 GiB dirty arena after 5s idle):**
  - No keepalive: **`2,988.8 ms`**
  - Empty compute encoder every 500 ms: **`2,800.5 ms`** (optimized away by Metal!)
  - Real 1-thread compute dispatch (`mm_ka_noop`) every 500 ms: **`0.3 ms`** (**10,000× faster!**)
- **Root Fix (`native/metal_bridge.mm`):** A lightweight keepalive thread polls every 250 ms; only if `now - last_submit_ns > 700 ms` does it `pthread_mutex_trylock(&queue_lock)` and dispatch a 1-thread `mm_ka_noop` compute kernel on its own allocator/CB/event. Zero overhead during active inference (`0.000%` contention), keeps all `436 GiB` hot across weight loading, RDMA stalls, and idle HTTP server gaps.

---

## 2. FP8-g32-MSE Quantization & Kernel Optimization Findings

- **Why `FP8-g32-MSE` beats Official `NVFP4` decisively on True 100% Unquantized 816B BF16:**
  - Using `group_size = 32` with 23-point MSE clipping ($\alpha \in [0.78, 1.00]$) and exponent-biased IEEE `FP16` scales (`scale * 65536.0`, preventing subnormal underflow on tiny expert weights) lifted Top-1 exact agreement against true 816B BF16 from **`96.88%` (62/64) → `100.00%` (64/64)** while cutting pre-2K KLD `2.22×` (`0.004063 → 0.001828`) and P95 KLD `2.76×` (`0.050855 → 0.018403`).
- **FP8-Specific Hill-Climb Lessons (`ledger.jsonl`):**
  1. **`FP8-L1b` (`--no-spec-tree-16`, `N=12` tree, `k=5` — ACCEPTED):** At `12.75 MiB/expert` (`1.89×` NVFP4's `6.75 MiB/expert`), `N=16` tree activates ~102 unique experts/layer (`78 GiB/verify`) and disables `flash_decode_shared` (`B ≤ 12`). Trimming to `N=12` (`~81` experts, `-21%` DRAM bytes) beat `fp8-baseline` on 6/6 `c1` prompts (`19.03 → 19.50` med, `+7.7%` mean) and boosted `32K` prefill (`654.5 → 742.8 tok/s`). Conversely, `--batched-draft-k 7` (`B=32`) regressed `c4` by `-36%` (`36.21 → 23.14 tok/s`).
  2. **`FP8-L2` (Branchless SIMD `fp8_unpack4_f4` + Hoisted Dequant + `4T` `down_proj` Reuse — ACCEPTED, MASSIVE WIN):** Replacing scalar `itof` subnormal conversion inside `fp8_e4m3_to_float` with vectorized branchless FP32 exponent arithmetic, hoisting FP8→`float4` dequantization once per 2-row pair outside the `cnt=2..4` token loop, and upgrading `moe_verify_down_fp8_g32_v3` from `2T → 4T` delivered **`+34.4%` `c1` (`19.03 → 25.57 tok/s`), `+25.0%` `4dom` (`24.96 → 31.21 tok/s`), `+25.0%` `c4` (`36.21 → 45.26 tok/s`), and `-25.5%` TTFT (`609.7 → 454.3 ms`)** with **0 bit diffs** vs `B=1`!
  3. **`FP8-L3` (`--draft-lm-fp8` — REJECTED):** Boosted `c4` to `50.02 tok/s` (`+10.5%`), but regressed `c1` (`25.57 → 23.70 tok/s`) and `4dom` (`31.21 → 29.17 tok/s`) due to draft probability calibration drift at `T=0.6`.
  4. **`FP8-L4` (Simultaneous 4-row `half4` hoist — REJECTED):** Holding 4 rows (`16 × half4`) live simultaneously dropped Apple M5 Ultra SIMD wave occupancy (`c1` `25.57 → 21.39 tok/s`, `c4` `45.26 → 37.50 tok/s`). Keeping the 2-row-at-a-time split from `FP8-L2` is strictly optimal for M5 Ultra register file occupancy.

---

## 3. Zero-Quality-Loss Speed Campaign Findings (37 Interleaved `Control → Candidate → Control` Runs)

Following [`inference-optimisation`](file://$HOME/ai/.agents/skills/inference-optimisation/SKILL.md) across Steps 1–7 exposed five non-obvious Apple M5 Ultra / FP8-g32 truths:

1. **`--batched-draft-k 4` (`B=20`) Is the Exact FP8-g32 `c4` Convex Optimum (ACCEPTED):**
   - At `25.5 MiB/expert/Mac`, shrinking `c4` from `k=5` (`B=24`, `510.9 GB/cycle` i.i.d.) to **`k=4`** (`B=20`, `455.8 GB/cycle`, `-10.8%` DRAM traffic) lifted `c4_aggregate` from `42.75` (7-run `k=5` median) → **`45.67 tok/s`** (6-run `k=4` median, **`+6.8%`**; direct bracket **`48.28 tok/s`, `+7.37%`**; peak **`48.74 tok/s`**; 3-wave clean-checkout soak **`46.01 tok/s`**, **`83.2–88.1%`** of `55.3 tok/s` physical ceiling) with zero low-tail collapses and zero regressions. Shrinking further to `k=3` (`B=16`) gave no gain (`+0.55%`), and shrinking `c1` trees below `N=12` (`N=10`, `N=8`, or `--spec-tree off`) all regressed `c1` or `spec_4dom_mean` (`-8.2%` to `-26.1%`).
2. **Uniform Poisson Microbenches Hide Zipfian Routing Skew in `BM=64` 2-Pass NAX Prefill (`--moe-prefill-nax` REJECTED):**
   - Native Metal 4.1 `FP16 × FP8 → FP32` `matmul2d` (`< 5 KiB` TG SRAM, bidirectional `[-126, 126]` 0-ULP power-of-2 row scaling) beat software `BM=64` by `+11–15%` on uniform Poisson `hw-bench` (~64 routes/expert = 1 tile). On real 816B text (`2.9K` & `21.7K` prompts), however, Zipfian routing sends `150–400` tokens to popular experts, exposing the 2-pass `sg4` `gate_up` `mid` DRAM round-trip (`-2.53%` on `4K`, `-3.45%` on `32K`). Keeping `--moe-prefill-nax` off by default avoided any production prefill regression.
3. **Why Uniform-Constant Cold-Slab Microbenches Lie About `sm_fp8_lut[256]` (Track 3):**
   - Filling cold slabs with identical constant bytes turns 32-lane `sm_fp8_lut[idx]` lookups into 1-cycle uniform broadcasts with **zero TG SRAM bank conflicts**. Switching `hw-bench` to GPU SplitMix64 high-entropy FP8 weights + paired `(Slab 0 + Slab 1)/2` timing revealed that:
     - **`Verify v3` SIMD ALU already saturates M5 Ultra DRAM at `1,001.2–1,012.8 GB/s`** with `0` TG SRAM and `0` barriers; adding `sm_fp8_lut[256]` to `Verify` actually *regressed* `-0.3%` to `-7.1%` due to 32-way random bank conflicts across `40k–60k` TGs (confirming `levers.md`'s LUT warning!), and `k += 1024u` regressed `-8.7%` to `-17.0%`.
     - Conversely, on **`B=1` unspeculated decode** (`4,096` TGs), `tg=128` + `sm_fp8_lut[256]` (`--moe-decode-v4`, opt-in) genuinely won **`+4.23%` (`992.9 GB/s`)** on `gate_up` and **`+9.37%` (`942.1 GB/s`)** on `down` with `0` bit diffs.
4. **Why Lossless Pruned Draft `lm_head` (`32K`/`64K`) Loses Net Throughput on FP8-g32 (`--draft-vocab-top` REJECTED):**
   - Although Rank 0 zero-copy + one-time Rank 1 RDMA redistribution (`27–55 ms`) cut `DFlash2` draft latency by `1.65–2.4 ms/cyc` (`12.07 → 10.42 / 9.68 ms`) with 100% lossless SpecInfer verification (`0` distribution error, `128/128` greedy), draft `lm_head` is only `~1.0–1.5%` of a `150–250 ms` FP8-g32 cycle. Losing `6–16%` draft acceptance on code/math tokens with BPE IDs `>= 65,536` caused net `-6.0%` (`c4`) to `-11.1%` (`4-dom`) slowdowns at `64K` and `-15%` to `-41%` at `32K`.
5. **Chunk Size & RDMA Overlap (`--chunk 4096` & `--prefill-v4-min 512` Strictly Optimal):**
   - Lowering `--chunk 4096 → 2048` regressed `4K` prefill by **`-65.3%`** and `32K` prefill by **`-40.3%`** because each chunk streams `382.50 GiB/Mac` of FP8-g32 experts; lowering `--prefill-v4-min 512 → 128` regressed `ttft_short_ms` by `-4.5%`. Meanwhile, tree-aware `--adaptive-k` boosted `c4` (`48.39 / 47.51 tok/s`) but consistently regressed `c1` (`-3.3% / -9.5%`), making batched-only `adaptive_k` (excluding `c1` tree) the cleanest future `c4` micro-lever.

## Phase 2 Move-37 Hybrid Campaign Learnings (Commit `3a54aef`)

1. **Isolating `--adaptive-k-batched` to `c2..c4` Unlocked `+7.5%` Sustained `c4` With Zero `c1` Risk:**
   - Splitting Phase 1's rejected combined `--adaptive-k` so confidence early-exit applies *only* inside `proposeDFlash2BatchedLocked` (`c2..c4`) while leaving `c1`'s 12-node tree untouched won **4/4 direct brackets** (`48.39`, `47.51`, `45.25`, `48.18`) and lifted the 6-run warm `c4_aggregate` mean from **`43.37` → `46.63 tok/s` (`+7.52%`, peak `48.45–49.47 tok/s` = `87.6–89.5%` of ceiling)**.
2. **SpecInfer Priority-Queue Trees Require Strictly Commit-Before-Sample Ordering (Zero Selection Bias):**
   - In `buildDFlash2TreeSequoia`, prioritizing frontier nodes by the *already-sampled* token's probability (`q_0(tok_k)`) biased tree inclusion toward high-probability draws and failed our `200,000`-trial SpecInfer Monte Carlo test. Switching to deterministic priority (`top1_prob` / `maxOrigProbInDist`) and sampling `tok_k ~ q_k` **only after** popping/committing the node proved 0% selection bias (`250,000`-trial MC PASS across `gamma ∈ {0.75, 1.25}`). Empirically, however, DFlash2's fixed spine-first 12-node tree beat Sequoia (`c1 -7.22%` on Sequoia) because stealing depth-5..7 spine slots for low-hit 3rd branches cuts long multi-token chains.
3. **Zipfian Cold-Slab Microbench vs. Real Dual-Mac `--prefill-v4` Overlap:**
   - Adding a Zipfian-skewed (`α = 1.1`, `2,282`-route hot expert at `B=4096`) cold-slab bench in `./ms hw-bench --solo` reproduced Track 2's regression (`nax4 36.05 ms` vs `sw64 35.84 ms`) and showed flat-tile `(expert, m_tile_64)` work-stealing cut `nax4` to `27.69 ms` (`1.29x` solo!).
   - On the live dual-Mac `--prefill-v4` cluster, however, **2-pass `sg4` `flat-nax` STILL regressed (`736.4 tok/s`, `-4.1%`)** because its `128 MiB` `mid` DRAM round-trip collides with concurrent RDMA DMA and real activations; **1-pass `sg8` `gate_up` + `sg4` `down` (`--moe-prefill-flat-nax-sg8`)** immediately recovered **`+42.7 tok/s` (`736.4 → 779.1 tok/s`)**, proving the `mid` round-trip hypothesis!
   - Yet clean-checkout qualification revealed FP16 prefill still perturbed the prompt KV cache slightly (`acc_len 7.94 → 7.47` on `prompt=1024`) and regressed `128K` (`562.3` vs `566.0`). Locking **flat-tile `sw_bm64` (`--moe-prefill-flat-sw`)** captured a **`>10σ` real-text prefill win (`768.2 → 772.4 tok/s`, `644.4 tok/s` 4K)** with **0-ULP bitwise identity**, preserving exact **`mean_kld = 0.007469`** and **`acc_len = 7.94 (100.0%)`**.
4. **macOS Lock-Screen Aerial Screensaver Preemption on Remote Mac Studio:**
   - `WallpaperAerialsExtension` + `VTDecoderXPCService` playing 4K video on a locked Mac Studio injects periodic `~5–15 ms` Metal preemption bubbles into tiny `1 ms` decode CBs (lowering decode `~10–15%`) while leaving 10-second prefill chunks unaffected. Always wake displays / disable Aerial screensavers on both Mac Studios before latency-critical decode brackets.
