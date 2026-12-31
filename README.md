# Syclonith

**SYCL-powered LLM inference for Intel GPUs.**

Syclonith is an experimental inference-engine project derived from [Avalon](https://github.com/freriadoc/Avalon), itself based on [llama.cpp](https://github.com/ggml-org/llama.cpp).

The project explores heterogeneous LLM inference optimisations on Intel GPU hardware using **Intel oneAPI, SYCL and oneDNN**, with current active tuning focused on the **Intel Arc 140T** integrated GPU (`arl-h`, Arrow Lake-H, Xe-LPG+ / Gen12.74).

See [docs/backend/SYCL-plan.md](docs/backend/SYCL-plan.md) for the full source-anchored technical audit, roofline analysis, and optimisation checklist.

## Project goals

Syclonith aims to explore and develop:

- **Intel SYCL backend:** GPU computation using Intel's SYCL implementation and oneAPI ecosystem.
- **Decode & speculative verification (`N=1..8`):** Prioritising `IQ2` (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`) and `IQ3` (`IQ3_XXS`, `IQ3_S`, `IQ3_M`, `IQ3_KS`, `IQ3_K`) alongside companion quantisations (`IQ4_XS`, `IQ4_NL`, `IQ1_S`, `IQ1_M`, `Q2_K`-`Q6_K`, `Q8_0`).
- **Quantised KV-cache efficiency:** Supporting `Q8_0`, `Q4_0`, `IQ4_NL`, and `BF16` alongside `F16` to improve long-context (`16k..248k`) capacity and bandwidth on shared system memory.
- **Prompt/prefill throughput (`N > 8`):** Scaling across dense, fine-grained MoE (128-512 experts), and hybrid recurrent/attention architectures (Qwen3.5 Gated DeltaNet + MoE, NemoChonk/Contour `ReLU^2` + lightning indexer, MLA `576/512`) while avoiding `to_fp16_sycl` DDR traffic amplification and per-op host waits.
- **Speculative decoding (`draft-syclonith`):** Independent speculative-decoding support kept separate from llama.cpp's built-in `draft-mtp`.
- **Correctness and stability:** >4 GiB AOT addressing, SoA tied-embedding and alignment safety, SYCL command-graph compatibility/replay stability, and safe fallbacks.
- **Heterogeneous inference:** Efficient cooperation between CPU and Intel GPU resources.

The project builds upon the architectural work and optimisations introduced by Avalon and the broader llama.cpp ecosystem.

## Hardware and software

The primary development target is an Intel Arrow Lake-H system with Arc 140T integrated graphics (`intel_gpu_arl_h` / `GPU_FAMILY_IGPU_XE`). Runtime SYCL device queries remain authoritative.

| Component | Target |
|---|---|
| CPU | Intel x86-64 processors (primary dev: Arrow Lake-H) |
| GPU | Intel Arc 140T (`arl-h`, Xe-LPG+ / Gen12.74); broader Intel integrated and discrete GPUs |
| Compute topology (`arl-h`) | 8 Xe-cores, 128 XVEs, 128 subgroup-8 XMX engines (`8x8x16` F16/BF16, `8x8x32` INT8) |
| Memory hierarchy (`arl-h`) | 64 KiB SLM / Xe-core, 8 MiB shared GPU L2, unified system RAM (LPDDR5X/DDR5) |
| GPU programming | SYCL (`GGML_SYCL_WARP_SIZE=16`, `GGML_SYCL_XMX_AOT_SG=8` on `arl-h`) |
| Compute ecosystem | Intel oneAPI (`icx` / `icpx`) |
| Math libraries | oneDNN (and oneMKL where applicable) |
| Operating system | Linux |
| Build system | CMake |

Actual hardware compatibility and performance depend on the GPU architecture, kernel driver (`xe` vs `i915`), Level Zero / oneAPI / oneDNN versions, memory configuration, and supported SYCL operations.

## Current development status

Syclonith is under active development. The backend status below reflects [docs/backend/SYCL-plan.md](docs/backend/SYCL-plan.md) (baseline audit `571d4eb27`, updated through `7559f24e5`).

Status tags: **Done** = landed in tree (Arc 140T validation still pending unless marked *HW-checked*); **Partial** = some sub-items landed; **Re-implement** = earlier attempt reverted; **Not started** = open work.

| Area | Status | Notes |
|---|---|---|
| P0 correctness & safety fixes | Done (validation pending) | AOT >4 GiB addressing (`GGML_SYCL_AOT_4GB_BUFFERS`), MMVQ multi-col fixes, `GET_ROWS` SoA for IQ2/IQ3, 2-byte `IQ2_XXS` slice alignment, non-mutating FA `K`/`V` views, command-graph checks, and per-expert MoE reorder isolation. `arl-h` AOT build confirmed; full `test-backend-ops` run pending. |
| `IQ3_XXS` / `IQ3_S` MoE SoA reorder | Done (*HW-checked*) | Output verified on a real model; `test-backend-ops -o MUL_MAT_ID` still pending. |
| Device-scheduled grouped ESIMD MoE prefill | Partial | Enabled for non-sum `ne12 >= 64` across grouped-GEMM formats; `UNBOUNDED` row mode is off by default, and `is_sum`/GLU/`ReLU^2` epilogues plus fused zeroing remain open. |
| Duplicate `joint_matrix` cleanup & `fg_esimd_remap` | Done (validation pending) | Dead `fused-gemm-device.cpp` duplicates removed; host-sorted grouped GEMM now remaps to ESIMD. |
| `Q8_1` activation quantisation | Partial | 8-subgroup (`128`-thread) work-groups, hoisted `inv_d` multiply, and per-device cached `has_fp16` check (`554bb44c4`) landed. Graph-level sibling memoisation remains open. |
| Coalesced `IQ2`/`IQ3` `to_fp16` dequantisation | Done | Contiguous vector stores, `popcount` signs, 128-thread work-groups, and per-device `has_fp16` check landed. |
| oneDNN GEMM primitive cache | Done | Context-owned `dnnl::matmul` cache (512-entry cap, cleared when full). |
| oneDNN SDPA execute-failure cache | Done (root cause open) | `554bb44c4` checks cache before `Q`/`K`/`V` staging, caches `E.ok = false` on execute failure, and logs once before falling back to `TILE`. Bounding/bucketing the cache and root-causing the `arl-h` failure remain open. |
| Device-sched decline `GGML_ABORT` guard | Done | `554bb44c4` fails loudly if `ggml_sycl_grouped_dequant_gemm_device()` declines an admitted node. |
| Native packed DP4A (`GGML_SYCL_NATIVE_DP4A`) | Partial | Default `ON` for `arl-h` AOT (`SPV_KHR_integer_dot_product`); builds on `arl-h`. IGC ISA verification and `ON`/`OFF` A/B runs remain open. |
| IQ dot micro-kernels | Partial | 4-accumulator `IQ2_XXS`/`IQ3_XXS` dots, `IQ2_XS`/`IQ2_S` partials, and `IQ2_S` sign mask landed. `IQ2_S` carry-free negation and non-reordered `IQ2_XXS` `iq_sign_bits()` were **reverted** (`7559f24e5`) after regressing TG/PP on `IQ2_XXS`/`IQ2_XS` models (`Q5_K` unaffected). |
| `IQ2`/`IQ3` multi-col `shared_weights` (`N=2..8`) | Done (validation pending) | Specialised `reorder_vec_dot_shared_weights` (`load()` + `dot()`) for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` so speculative verification unpacks weights/codebooks once across columns (`N=1` paths untouched). |
| Upstream SYCL fixes synced | Done | Synced `PR #35865` (same-device memcpy), `PR #35355` (FA mask scan), `PR #35708` (`SOFT_MAX` local memory), and `PR #35253` (contiguous `CONCAT`). |
| `GGML_TYPE_IQ3_K` / `GGML_TYPE_IQ3_KS` | Not started | Not yet supported in `ggml-sycl`. |
| Quantised KV caches & FA tuning | Not started | `Q8_0`/`Q4_0` GQA `VEC` vs `TILE` evaluation on `arl-h`, `IQ4_NL`/`BF16` FA support, fused `ROPE+VIEW+SET_ROWS` for quantised/BF16 KV, and SG=8 `fattn-dpas`. |
| Long-context DSA & oneDNN SDPA | Not started | Bounded/bucketed SDPA cache, SDPA execute root cause, NemoChonk `n_kv_max` hint for sparse FA, and indexer/selection fusion (SDPA execute-failure caching landed in `554bb44c4`). |
| `pack_b` tile-transpose rewrite | Re-implement | Earlier rewrite reverted (`ba1e7ec69`) as slower on Arc 140T; profile `pack_b` share first. |
| Per-TU GRF splitting (`128` vs `256` GRF) | Re-implement | Earlier per-kernel `grf_size` attempt reverted (`915eaf820`); CMake `OBJECT`-library split not started. |
| Inkling 2 Mini support | In progress | Active branch work. |

### Optimisation roadmap

| Priority | Status | Focus |
|---|---|---|
| **P0** | Done (HW validation pending) | Correctness, >4 GiB AOT, SoA safety, graph-compatibility checks, and post-landing test gaps |
| **P1a** | Partial | `IQ2`/`IQ3` (+ companion & `IQ3_K`/`IQ3_KS`) decode, `Q8_1`, DP4A verification, MoE SoA, coalesced small-batch MoE |
| **P1b** | Not started | Quantised KV cache on `arl-h` (`Q8_0`, `Q4_0`, `IQ4_NL`, `BF16`) and fused `ROPE+VIEW+SET_ROWS` |
| **P1c** | Partial | Unified ESIMD prefill for `IQ2`/`IQ3`/companion formats, `UNBOUNDED` device scheduling, fused MoE epilogues, dense `N > 64` |
| **P1d** | Not started | Long-context sparse attention (DSA / lightning indexer) and oneDNN SDPA failure/cache hardening |
| **P2a** | Not started | Per-TU GRF split (`128` vs `256`), ESIMD LSC L2 cache hints, load-time SoA reorder, graph threshold & scratch bounds |
| **P2b** | Not started | Additional iGPU fusions, hybrid ops (GDN chunked prefill, `ssm_conv`, `topk-moe`), large-vocab sampling, `draft-syclonith` device handoff |
| **P3** | Not started | Native Xe-HPG INT8 DPAS (`8x8x32`), subgroup-8 `fattn-dpas`, SG=8 multi-col XMX decode, SYCL `MMQ` |

## Building

### Requirements

- Linux
- CMake
- Intel oneAPI Base Toolkit (`icx`, `icpx`, SYCL runtime, oneDNN)
- Supported Intel GPU and drivers

### Build AOT for Intel Arc 140T (`arl-h`)

`GGML_SYCL_NATIVE_DP4A` and `GGML_SYCL_AOT_4GB_BUFFERS` both default to `ON` for `arl-h` AOT builds:

```bash
cmake -S . -B build-sycl \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SYCL=ON \
    -DGGML_SYCL_F16=ON \
    -DGGML_SYCL_DEVICE_ARCH=arl-h \
    -DCMAKE_C_COMPILER=icx \
    -DCMAKE_CXX_COMPILER=icpx

cmake --build build-sycl \
    --target ggml-sycl test-backend-ops llama-bench llama-server \
    -j
```

If your `llvm-spirv` or IGC toolchain lacks `SPV_KHR_integer_dot_product`, configure with `-DGGML_SYCL_NATIVE_DP4A=OFF`.

### Generic Intel SYCL build

```bash
cmake -S . -B build-sycl \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_SYCL=ON

cmake --build build-sycl \
    --parallel \
    --target llama-server
```

Refer to [docs/backend/SYCL.md](docs/backend/SYCL.md) for additional build and hardware-specific configuration options.

## Validation and runtime flags

### Operator correctness checks

```bash
./build-sycl/bin/test-backend-ops -o MUL_MAT
./build-sycl/bin/test-backend-ops -o MUL_MAT_ID
./build-sycl/bin/test-backend-ops -o GET_ROWS
./build-sycl/bin/test-backend-ops -o SET_ROWS
./build-sycl/bin/test-backend-ops -o FLASH_ATTN_EXT
./build-sycl/bin/test-backend-ops -o RMS_NORM
./build-sycl/bin/test-backend-ops -o ROPE
./build-sycl/bin/test-backend-ops -o GATED_DELTA_NET
./build-sycl/bin/test-backend-ops -o SSM_CONV

# Long-context DSA ops (TOP_K_MASK test is still pending)
./build-sycl/bin/test-backend-ops -o LIGHTNING_INDEXER
./build-sycl/bin/test-backend-ops -o TOP_K
GGML_SYCL_SPARSE_FA=1 ./build-sycl/bin/test-backend-ops -o FLASH_ATTN_EXT

# MoE prefill variants: unbounded device scheduler (DEVICE | UNBOUNDED = 3) and graphs off
GGML_SYCL_MMID_SCHED=3 ./build-sycl/bin/test-backend-ops -o MUL_MAT_ID
GGML_SYCL_ENABLE_GRAPH=0 ./build-sycl/bin/test-backend-ops -o MUL_MAT_ID
```

### Notable SYCL build/runtime switches

- `GGML_SYCL_AOT_4GB_BUFFERS`: CMake option (`ON` by default for `arl-h` AOT) enabling >4 GiB buffer addressing in `ocloc`.
- `GGML_SYCL_NATIVE_DP4A`: CMake option (`ON` by default for `arl-h` AOT) mapping 32-bit integer `dpct::dp4a` calls to SPIR-V packed dot builtins.
- `GGML_SYCL_MMID_SCHED`: Bitmask controlling MoE scheduling (bit `1` = `UNBOUNDED` device-sched rows; `3` enables `DEVICE | UNBOUNDED`).
- `GGML_SYCL_MOE_XMXG_IQ3_XXS=1`: Opt-in grouped XMX MoE path for `IQ3_XXS`.
- `GGML_SYCL_SPARSE_FA=1`: Opt-in sparse Flash Attention gather path (decode-only; requires `n_kv_max` hint).
- `GGML_SYCL_ENABLE_GRAPH=1` / `0`: Enable or disable SYCL command-graph recording and replay.
- `GGML_SYCL_MMID_SMALL_BATCH`: Small-batch MoE fused MMVQ limit (note: current source defaults to `2` when unset, whereas `AGENTS.md` describes it as opt-in; align before formal benchmarking).

## Performance

Controlled, reproducible benchmark results on Arc 140T (`arl-h`) have not yet been published. Individual landed commits are tracked as hypotheses until verified by controlled A/B runs.

Benchmark protocol (see [docs/backend/SYCL-plan.md](docs/backend/SYCL-plan.md#8-validation-and-benchmark-protocol-on-arc-140t)):

- Use the same model GGUF, prompt, generation length, context size, KV-cache type (`F16` and `Q8_0`/`IQ4_NL`), CPU `taskset` affinity, and compiler build across comparisons.
- Alternate baseline and candidate builds/settings for at least 3 runs each, with `GGML_SYCL_DEBUG` and `FA_DIAG` flags disabled.
- Record GPU architecture, kernel driver (`xe` vs `i915`), Level Zero / oneAPI / oneDNN / oneMKL versions, memory speed, and tensor-type breakdown.
- Cover prompt processing, token generation (`N=1`), speculative verification (`N=2..8`), `GGML_SYCL_NATIVE_DP4A=ON` vs `OFF`, graph on/off parity, and long-context DSA/attention scaling.

## Project background and acknowledgements

Syclonith is an independent derivative project.

It builds upon work from several open-source projects and contributors:

- [Avalon](https://github.com/freriadoc/Avalon) - upstream project and inference optimisations.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) - foundational inference engine.
- [GGML](https://github.com/ggml-org/llama.cpp/tree/master/ggml) - tensor computation infrastructure.
- [Intel oneAPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/overview.html) - SYCL development ecosystem.
- [oneDNN](https://github.com/uxlfoundation/oneDNN) - performance-optimised deep learning primitives.

We acknowledge the original authors and contributors whose work makes this project possible.

## Licensing

Syclonith's source code is distributed under the MIT License, retaining applicable original copyright and licence notices.

The project incorporates work originating from Avalon and llama.cpp. Please refer to the relevant upstream repositories and third-party notices for additional attribution.

Model weights and other externally distributed assets are subject to their own licences. They are not automatically covered by the project's MIT licence.

## Contributing

Contributions, experiments, performance measurements and Intel GPU compatibility reports are welcome.

---

**Syclonith - exploring efficient local LLM inference on Intel hardware.**
