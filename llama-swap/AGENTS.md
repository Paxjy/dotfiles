# Local LLM Optimization & `llama-swap` Tuning Guide (`agents.md`)

This document defines hardware invariants, memory partitioning equations, `llama.cpp` (`llama-server`) tuning rules, agentic prefix-caching constraints, and reusable `llama-swap` templates for this workstation. Follow these rules whenever adding, quantizing, or reconfiguring models.

---

## 1. Hardware & Backend Invariants

| Component | Specification | Operational Constraint |
| :--- | :--- | :--- |
| **GPU (`ROCm0`)** | AMD Radeon RX 7900 XTX (`gfx1100`), `24,560 MiB` VRAM (`~24,364–24,522 MiB` free idle), `960 GB/s` bandwidth | `VMM: no` (`NO_VMM = 1`), Wave Size `32`. Keep total `ROCm0` self allocation `<= 23,352 MiB` (`~1,024 MiB` safety margin). |
| **ROCm Flash Attention** | Supported symmetric pairs: `q4_0-q4_0`, `q8_0-q8_0`, `f16-f16`, `bf16-bf16` | Asymmetric KV quants (`q8_0` K + `q4_0` V) or asymmetric head dims (`K != V`) disable fused Flash Attention on ROCm. |
| **CPU & Host RAM** | AMD Ryzen 9 7900 (`12` physical cores / `24` threads, AVX-512 VNNI/BF16), `31,657 MiB` (`30.91 GiB`) DDR5 (`~28,610 MiB` / `27.94 GiB` idle available, `~45–55 GB/s` effective matmul bandwidth) | Pin `--threads 12 --threads-batch 12` (physical cores only; SMT `13–24` degrades L3/DDR5 throughput). Keep total Host RAM `<= 26,500 MiB` (`~25.9 GiB`, including `--cache-ram`) for zero-swap headroom. |
| **Orchestrator** | `llama-swap` + `llama-server` (profile with `-lv 4`) | `llama-swap` unloads idle models (`ttl`), evicting GGUFs from the Linux page cache and clearing process-resident `--cache-ram` between swaps. |

---

## 2. Memory Equations & System Ceilings

### A. Three-Pool VRAM Equation
Verify before launching any model:
$$\text{VRAM}_{\text{free}} \ge \text{Model}_{\text{GPU}} + \text{Context}_{\text{KV + Indexer + RS}} + \text{MoE Cache}_{\text{base}} + \text{Compute}_{\text{ubatch}} + 1024\text{ MiB}$$

1. **Compute Buffer Borrowing (`borrow_create`):** During low-batch decode (`ubatch <= 8` or `<= 31`), `llama-server` needs only `~350–400 MiB` of compute scratchpad and automatically lends the remainder ($\text{Compute}_{\text{total}} - (\text{Small\_ubatch} + \text{Margin})$) to the GPU MoE cache:
   $$\text{Effective Decode MoE Cache} = \text{MoE Cache}_{\text{base}} + \text{Borrowed Compute Buffer}$$
2. **KV Cache Quantization Ratios:**
   - `q8_0`: `34 bytes / 32 elements` (`1.0625 B/elem`) — baseline precision.
   - `q4_0`: `18 bytes / 32 elements` (`0.5625 B/elem`) — **`52.94%` of `q8_0` size** (`~47.1%` VRAM reduction).
3. **Hybrid SSM / Recurrent State (`ROCm0 RS buffer`):** For hybrid attention + SSM/Mamba/DeltaNet architectures, KV cache only allocates on the attention subset (`~20–25%` of layers), while recurrent state and context checkpoints (`~50–100 MiB` fixed) scale with concurrent slots (`-np`), **not** `--ctx-size`.

### B. Combined `24 GB VRAM + 32 GB RAM` Ceilings & `1.2x` Direct I/O Rule
- **Zero-Swap Hybrid Ceiling (`256K` `q8_0` KV + `4096 MiB` MoE Cache):** **`~38.5–39.5 GiB` (`~41.5 GB`) GGUF** (`~24.0 GiB` Host RAM with `--load-mode none`, leaving `~3.9 GiB` OS margin before `--cache-ram`).
  - Stepping up to a `~42.5 GiB` (`~45.5 GB`) quant requires shrinking context to `64K` and `--moe-cache-mib` to `1024` to stay swap-free.
  - Quants above `~46 GiB` (`~49+ GB`) exceed physical RAM (`30.91 GiB`) and degrade severely into NVMe swap.
- **`1.2x` NVMe Direct I/O Cliff:** When unpinned `mmap`'d host experts exceed **`1.2 x available RAM`** (`~33.5 GiB` at idle), `llama_moe_cache` switches from Linux page cache to NVMe `direct I/O` streaming (`LLAMA_MOE_CACHE_DIRECT_IO`), capping decode speed at `~10–20 tok/s`.

---

## 3. `--load-mode` (`-lm`) Decision Matrix

In `llama.cpp`, `--load-mode` (`-lm`) controls page-cache behavior and whether `llama_moe_cache` can allocate host-pinned (`ROCm_Host`) memory for full-speed PCIe DMA transfers:

| Model Footprint Case | Best `--load-mode` | Why |
| :--- | :--- | :--- |
| **100% fits in VRAM** (`0` layers on CPU) | `auto` *(default `mmap`)* | Fastest load time; no CPU tensors exist to pin or page-fault. |
| **Hybrid GPU + CPU, and non-GPU weights fit in RAM** (Host RAM `<= ~28 GiB`) | **`none`** | Places host experts in pinned memory for full-speed PCIe DMA and pre-faults CPU tensors into RAM at startup (`~5s`), eliminating `llama-swap` cold-start page faults. *(Tensors `> 4 GiB` remain lazy-mapped unless `--lazy-mode off` is set.)* |
| **Hybrid GPU + CPU, and non-GPU weights exceed RAM** (Host RAM `> ~28 GiB`) | **`auto`** *(default `mmap`)* | Using `none` above physical RAM risks Linux OOM-killing `llama-server`; `mmap` lets the OS page cold experts to swap/zram safely. |

---

## 4. MoE Placement, Cache & Batching Playbooks

### A. `--fit on --moe-cache-mib <N>` vs. `--fit off -cmoe --moe-cache-fit`
`--fit on` does **not** select hot experts—it strips sparse routed experts (`LAYER_FRACTION_MOE`) while keeping dense, attention, SSM, router, and shared-expert layers in VRAM, then packs full layers **front-to-back (`Layer 0..N`)**. **Critical:** `--fit on` alone leaves `--moe-cache-mib` at **`0` (disabled)** unless explicitly set (`~30%` slower decode).

| Architecture Size | Strategy | Why It Wins |
| :--- | :--- | :--- |
| **Huge MoEs (`90B+`, `35+ GiB` experts)** | **`--fit on --moe-cache-mib 4096`** *(no `-cmoe`)* | Locks early layers (`0..13`) statically in VRAM (eliminating PCIe traffic on `~35%` of experts) while `4,096 MiB` base (`~5,700 MiB` effective) LRU cache covers `~24–28%` of remaining host layers (`91–95%` hit rate). |
| **Medium MoEs (`30B–40B`, `15–20 GiB` experts)** | **`--fit off -cmoe --moe-cache-fit`** + `-ot "<large_table>=CPU"` | Zero static routed experts gives 100% of spare VRAM (`~12.7 GiB`) to the dynamic LRU cache across **all** layers (`75%+` coverage, `99%+` hit rate). |

### B. Tuning Rules & Guardrails
1. **MoE Cache Sizing (`4096` vs `3072` vs `2048`):**
   - Aim for **`--moe-cache-mib 4096`** (`~5,700 MiB` effective, `~24–28%` host expert coverage—right on the Zipf diminishing-returns knee).
   - Dropping to `2048` lets `--fit on` pull `~2` more MoE layers onto VRAM (`-2.4 GiB` Host RAM) but drops dynamic cache coverage below `18%`, doubling PCIe cache misses and losing `~4–5 tok/s`. If desktop RAM ever gets tight, step down to **`--moe-cache-mib 3072`** (`~21%` coverage, `~1–2 tok/s` cost) rather than `2048`.
   - Only cap `--moe-cache-mib 2048 --moe-cache-cpu-share 0.5` when squeezing an oversized `50+ GB` quant under the `1.2x` `direct I/O` limit.
2. **Microbatch (`-ub`), Logical Batch (`-b`) & Compute Buffer Sizing:**
   - **Default to `-ub 1024 -b 4096` on large MoEs:** `-ub 1024` keeps the `ROCm0 compute buffer` around `~2,000 MiB`, lending `~1,650 MiB` to the decode MoE cache (`borrow_create`). Raising `-b` to `4096` reduces host batch overhead at zero VRAM cost, whereas raising `-ub` to `4096` bloats the compute buffer to `~6,480 MiB` and evicts `4+` MoE layers into RAM. Lowering `-ub` to `512` shrinks the borrowed decode cache and slows prefill.
   - **Watch Non-Fused Attention Bloat (`K != V`):** When head dimensions differ (`K=256, V=64`), ROCm disables Flash Attention and `ROCm0 compute buffer` scales linearly with `--ctx-size` (`3,103 MiB` at `512K` -> `6,057 MiB` at `1M` at `ubatch=1024`). If `ROCm0 compute buffer` exceeds `3,500 MiB`, set **`--ubatch-size 512`** to halve the scratchpad and return `~1.5–2.0 GiB` to the MoE cache.
3. **Why Prefill (`pp`) Plateaus on CPU-Offloaded MoEs (`~550–600 tok/s`):**
   - During decode (`1` token), only top-$k$ experts (`~2%` of a 512-expert layer) activate and hit the VRAM cache `91–99%` of the time. During a `1,024`-token prefill ubatch, nearly `100%` of experts in every host layer activate, forcing the CPU to stream and dequantize the entire host expert pool (`20–24 GiB`) from dual-channel DDR5 (`~45–55 GB/s`) with `~40` CPU↔GPU graph splits per ubatch.
4. **Concurrency (`-np N`) & RAM Prompt Cache (`--cache-ram`):**
   - Pair `-np N` (`N > 1`) with `--kv-unified` on medium MoEs (`30B–40B`) so streams share one dynamic KV pool.
   - Keep **`-np 1 --cache-ram 2048`** on `90B+` models so SSM state, checkpoints, and the MoE cache are not diluted. `--cache-ram 2048` stores serialized KV + SSM slot snapshots in process RAM (holding `~250K–380K` tokens of hybrid context) for `<0.5s` PCIe restoration when a second prompt temporarily evicts the single VRAM slot.
5. **Avoid Speculative Decoding / MTP on PCIe-Offloaded MoEs:**
   - Multi-token draft verification multiplies distinct routed experts activated per step (`2–5x` more PCIe cache misses) and steals VRAM from the MoE cache, breaking even or hurting steady-state decode while risking RAM overflow.

---

## 5. Agentic Workflow & Prefix-Caching Rules (Claude Code)

1. **Run single-agent (`-np 1`) on large models:** Within a single agent loop, tool calls and interleaved thinking blocks are strictly append-only (`f_sim_best = 1.000`). `llama-server` reuses the entire cached KV + SSM state and only prefills newly appended `tool_result` tokens (`~0.2–2s` per step instead of re-reading the full prompt).
2. **Isolate parallel subagents:** With `-np 1`, a subagent sending a different prefix evicts the main session from VRAM into `--cache-ram 2048` (restores in `<0.5s` while the model stays loaded in `llama-swap`, but is lost if `llama-swap` stops the server). Route subagents/lightweight tasks to a separate small model in `llama-swap`.
3. **Never strip thinking blocks or mutate earlier history:** Hybrid SSM/Mamba/DeltaNet contexts do not support partial sequence removal—removing `<think>`/`reasoning_content` blocks or editing earlier messages invalidates the rolling recurrent state and forces a full re-prefill from the point of divergence. Keep default reasoning preservation enabled (never pass `--no-reasoning-preserve`).
4. **Respect model-specific sampling parameters:** Do not override reasoning/MoE models with greedy `temp=0` or `repeat_penalty > 1.0` when their model card specifies `temp=1.0, repeat_penalty=1.0`.

---

## 6. Mandatory `-lv 4` Log Audit Checklist

| Log Signature | Healthy Target | Action if Unhealthy |
| :--- | :--- | :--- |
| `ROCm0 (RX 7900 XTX) \| 24560 = <free> + (...)` | `<free> >= 500 MiB`; `self <= 23,352 MiB` | Lower `--ctx-size`, quantize KV (`-ctk q4_0 -ctv q4_0`), or set `--ubatch-size 512`. |
| `Host \| <used> = <model> + 0 + <compute>` | `<= 26,500 MiB` (huge MoE) / `<= 28,600 MiB` (`-cmoe`) | Switch to `--load-mode auto` if `> 28,000 MiB`, or step down one quant tier. |
| `direct I/O off` | Must read `off` | `direct I/O on` means host experts exceeded `1.2x` available RAM—reduce host footprint immediately. |
| `ROCm0 MoE cache size = <X> MiB ... 0% of the misses on the CPU` | `0%` CPU execution; effective cache `>= 24%` of host experts | Ensure `--moe-cache-mib 4096` (or `--moe-cache-fit`) is set; free VRAM via KV quant or `--ubatch-size 512`. |
| `ubatch <= 8: hits = ..., hit rate = <pct>%` (at exit) | `>= 91%` (`53–72 tok/s`), `>= 85%` (`50+ tok/s`) | Below `80%` indicates PCIe saturation; expand GPU MoE cache. |
| `tensor overrides to CPU are used with mmap enabled` | Absent when Host RAM `<= 28 GiB` | Add `--load-mode none` so host experts are pinned and pre-loaded. |
| `DEPRECATED: argument '...' specified multiple times` | Zero warnings | Keep `--fit`, `--moe-cache-mib`, and `-np` out of `${base_args}`; specify once per model block. |

*(Benign hybrid-architecture notices: `the context does not support partial sequence removal`, `prompt sharing between slots is disabled`, and `erased invalidated context checkpoint` on non-matching prompts are normal for SSM/DeltaNet models.)*

---

## 7. Reference `llama-swap` Templates

### Template A: Large Hybrid MoE (`90B+`, `256K` Single-Stream Reasoning)
```yaml
  "Large-Hybrid-MoE-95B":
    ttl: 900
    cmd: |
      ${bin}
      -lv 4 -fa on --port ${PORT} --host 0.0.0.0 -np 1
      -ctk q8_0 -ctv q8_0
      --threads 12 --threads-batch 12
      --jinja --cache-ram 2048
      --fit on --moe-cache-mib 4096
      -ub 1024 -b 4096
      --model ${model_dir}/<Model-Dir>/<Model-UD-IQ3_XXS-or-UD-Q2_K_XL>.gguf
      --load-mode none
      --ctx-size 256000
      --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0 --repeat-penalty 1.0
```
- **Sanity Baseline (`~38.5 GiB` `UD-IQ3_XXS` at `256K` `q8_0`):** `22,883 MiB` `ROCm0` (`1,039 MiB` free) | `24.04 GiB` Host RAM (`direct I/O off`) | `5,742 MiB` effective MoE cache (`91.6%` hit rate) -> **`53.2 tok/s` decode**, **`556 tok/s` prefill**.

### Template B: Medium Hybrid MoE (`30B–40B`, Multi-Stream Agentic Concurrency)
```yaml
  "Medium-Hybrid-MoE-35B":
    ttl: 900
    cmd: |
      ${bin}
      -lv 4 -fa on --port ${PORT} --host 0.0.0.0
      -np 4 --kv-unified --fit off
      -ctk q8_0 -ctv q8_0
      --threads 12 --threads-batch 12
      --jinja
      -cmoe --moe-cache-fit
      -ot "per_layer_token_embd=CPU"
      --model ${model_dir}/<Model-Dir>/<Model-UD-IQ4_XS>.gguf
      --load-mode none
      --ctx-size 524288
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```
- **Sanity Baseline (`~19 GiB` `UD-IQ4_XS` at `512K` `q8_0`):** `23,303 MiB` `ROCm0` (`12,735 MiB` effective MoE cache = `76.5%` coverage) | `28,263 MiB` Host RAM -> **`99.65%` hit rate**, **`72.3 tok/s` solo**, **`1,059 tok/s` prefill** (at `1M` ctx: `50.5–54.2 tok/s` solo, `~144 tok/s` aggregate across 4 streams).