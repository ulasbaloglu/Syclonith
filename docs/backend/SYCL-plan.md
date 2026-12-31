# SYCL backend optimization plan - Intel Arc 140T (`arl-h`)

## 1. Problem statement and engineering approach

Assess and optimize the SYCL backend (`ggml/src/ggml-sycl/`) for the **Intel Arc 140T** integrated GPU (`arl-h`, Arrow Lake-H, Xe-LPG+ / Gen12.74) with emphasis on:

- **Single-token decode (`N=1`) and speculative verification (`N=2..8`) throughput**, prioritizing `IQ2` (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`) and `IQ3` (`IQ3_XXS`, `IQ3_S`, `IQ3_M`, `IQ3_KS`, `IQ3_K`) alongside their real-world companion quantizations (`IQ4_XS`, `IQ4_NL`, `IQ1_S`, `IQ1_M`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`);
- **Quantized KV-cache throughput and memory efficiency (`Q8_0`, `Q4_0`, `IQ4_NL`, `BF16` alongside `F16`)**, which directly bounds long-context (`16k..248k`) capacity and attention bandwidth on shared system RAM;
- **Prompt/prefill throughput (`N > 8`)** across dense, fine-grained MoE (128-512 experts), and hybrid recurrent/attention architectures (Qwen3.5 Gated DeltaNet + MoE, Mistral NemoChonk / Cascade `ReLU^2` + Mamba/SSM, MLA `576/512`) without `to_fp16_sycl` 10x-16.5x DDR traffic amplification or per-op host synchronizations;
- **Correctness, >4 GiB AOT addressing, SoA tied-embedding/alignment safety, SYCL command-graph compatibility and replay stability, and safe fallbacks.**

### Architectural guardrails (`AGENTS.md`)

- Source-anchored first, then hardware-validated on Arc 140T (`arl-h`): static inspection guides hypotheses, never performance claims.
- Keep generic GGML/SYCL backend work strictly separated from the `draft-syclonith` controller and model adapters (`qwen35moe_mtp`), and do **not** modify built-in `draft-mtp`.
- Never allow SYCL command-graph recording to capture an operation that performs a blocking host wait or host-side routing loop.
- Land changes as small, reviewable patches (one bug fix, one host-wait removal, or one kernel/dispatch change per measured commit), verified with `test-backend-ops` parity and controlled `>= 3`-sample alternating benchmarks.

### Status legend and implementation dashboard (re-audited at `571d4eb27`)

Status tags used in sections 4-7:

| Tag | Meaning |
|---|---|
| `[DONE]` | Landed in the tree. Arc 140T validation is still pending unless the row also says `HW-checked`. |
| `[PARTIAL]` | Some sub-items landed. The remaining work is listed next to the tag. |
| `[RE-IMPLEMENT]` | Attempted and reverted, or landed in a form that needs a different approach. |
| `[NOT STARTED]` | No implementation in the tree. |
| `[RE-SCOPED]` | The earlier plan statement was stale or wrong. The item is corrected in place. |

`HW-checked` means the repository owner confirmed the behavior on Arc 140T. It is not a performance claim. No row claims a speed-up: throughput effects stay hypotheses until controlled `>= 3`-sample A/B runs exist.

| Item | Status | Evidence | Remaining work |
|---|---|---|---|
| P0-1 AOT >4 GiB buffers (`GGML_SYCL_AOT_4GB_BUFFERS`) | `[DONE]` | `86cf209f8`; `ggml/src/ggml-sycl/CMakeLists.txt:263-268` | `arl-h` AOT builds with the default option set complete (owner-confirmed). Run a >4 GiB single-buffer allocation/offset test. |
| P0-2 MMVQ multi-col column skip + plain IQ2/IQ3_XXS multi-col | `[DONE]` | `86cf209f8`; `mmvq.cpp` | `test-backend-ops -o MUL_MAT` (`N=3`, `N=9` IQ cases) on `arl-h`. |
| P0-3 `GET_ROWS` SoA for IQ2/IQ3 | `[DONE]` | `86cf209f8`; `getrows.cpp` | `test_get_rows_after_mul_mat` on `arl-h`. |
| P0-4 IQ2_XXS 2-byte slice alignment | `[DONE]` | `86cf209f8`; same guard extended to IQ3 MoE SoA in `fe63337b6` | Odd-row `GET_ROWS` and MoE cases on `arl-h`. |
| P0-5 FA non-mutating `K`/`V` view | `[DONE]` | `86cf209f8`; `fattn.cpp` (`ggml_sycl_fattn_normalized_view`) | `test-backend-ops -o FLASH_ATTN_EXT` on `arl-h`. |
| P0-6 Graph-compatibility checks | `[DONE]` | `86cf209f8`; scope widened by `3cfe36bfb` | Device-sched admission now covers every grouped-GEMM format. Re-run graph on/off parity with IQ MoE prefill. |
| P0-7 Per-expert reorder isolation (`GGML_ASSERT(needs_sync)` crash) | `[DONE]` | `7a3b19c81`; `test_mul_mat_id_prefill_decode` | Re-run the Contour 42,942-token reproduction on `arl-h`. |
| IQ3_XXS / IQ3_S MoE SoA reorder | `[DONE]` `HW-checked` | `fe63337b6`; `ggml-sycl.cpp:5229-5236, 5327-5358` | Output checked on a real model by the owner. Run `test-backend-ops -o MUL_MAT_ID`. |
| Device-scheduled grouped ESIMD MoE prefill for all grouped formats | `[PARTIAL]` | `3cfe36bfb`; `ggml-sycl.cpp:5418-5462, 6797-6833` | `ne12 >= 64` only; row bound unless `GGML_SYCL_MMID_SCHED` includes `UNBOUNDED` (value `2`, e.g. `GGML_SYCL_MMID_SCHED=3`); no `is_sum` / GLU / `ReLU^2` epilogues; separate zeroing kernel (section 5.7). |
| Remove dead `fused-gemm-device.cpp` duplicates; `fg_esimd_remap` in host-sorted grouped GEMM | `[DONE]` | `0c5dacdd0` | Test parity only. |
| `pack_b` SLM tile-transpose rewrite | `[RE-IMPLEMENT]` | `f8c787456`, `3b5177f0c`; reverted in `ba1e7ec69` | Reverted because it was slower on Arc 140T (owner report, no numbers). Profile the `pack_b` share first (section 5.7). |
| `Q8_1` activation quantization | `[PARTIAL]` | `d8aabaef3`, `554bb44c4`; `quantize.hpp:27-52, 126-150`, `common.hpp` | 8-subgroup work-groups, `inv_d`, and per-device cached `has_fp16` check landed. Remaining: sibling memoization (section 5.3; keeping `sycl::round`). |
| Coalesced IQ2/IQ3 `to_fp16` dequantization | `[DONE]` | `6c3522044`, `554bb44c4`; `dequantize.hpp:1398-1421`, `convert.cpp:349-370` | Per-device `has_fp16` check landed. The `to_fp16` + GEMM DDR amplification itself remains (section 5.7). |
| oneDNN GEMM primitive cache | `[DONE]` | `6c3522044`; `gemm.hpp:46-116`, `common.hpp:568-632` | 512-entry cap, cleared wholesale when full. |
| oneDNN SDPA execute-failure cache & skip staging | `[DONE]` | `554bb44c4`; `fattn-onednn.cpp:281-330, 451-465` | Looks up cache before `Q`/`K`/`V` staging and caches `E.ok = false` on execute failure (logs once). Root-causing `arl-h` execute failure and bounding/bucketing cache remain open (section 5.11). |
| Device-sched decline `GGML_ABORT` guard | `[DONE]` | `554bb44c4`; `ggml-sycl.cpp:6835-6836` | Fails loudly if `ggml_sycl_grouped_dequant_gemm_device()` declines an admitted node (section 5.12). |
| Native packed DP4A (`GGML_SYCL_NATIVE_DP4A`) | `[PARTIAL]` | `b111ced48`, `fe63337b6`, `09579b66b` | Builds on `arl-h` (owner-confirmed). Check IGC ISA and run an ON/OFF A/B (section 5.2). |
| IQ dot micro-kernels (4 accumulators, IQ2_XS/IQ2_S partials, IQ2_S sign mask) | `[PARTIAL]` | `b111ced48`; `554bb44c4` reverted in `7559f24e5` | `IQ2_S` carry-free negation and non-reordered `IQ2_XXS` `iq_sign_bits()` were **reverted** (`7559f24e5`): regressed TG and PP on `IQ2_XXS`/`IQ2_XS` models (`Q5_K` unaffected; owner-confirmed fixed after revert). Byte-wise SoA loads remain open (section 5.4). |
| `reorder_vec_dot_shared_weights` for IQ2/IQ3 (`N=2..8`) | `[DONE]` | `vecdotq.hpp` (pending commit & HW validation) | Unpacks weights/codebooks once per K step across `ncols_dst = 2..8`; `N=1` `operator()` unchanged. Validate `MUL_MAT` parity and `draft-syclonith` `N=2..8` verify speed on `arl-h`. |
| Per-kernel GRF selection | `[RE-IMPLEMENT]` | `1f7c4587f`; reverted in `915eaf820` | Per-TU CMake split not started (section 5.9). |
| Narrow-row `norm.cpp` work-groups | `[RE-SCOPED]` | `norm.cpp:256-268` | Earlier claim was wrong (section 5.8). |
| Upstream SYCL fixes synced | `[DONE]` | `c2111bc44`, `1e93d7d2b`, `8e0e0e2ca`, `74b56480b` | Section 5.13. |
| All other items in sections 5.2-5.12 | `[NOT STARTED]` | - | Section 6 roadmap. |

---

## 2. Target hardware profile and memory roofline: Intel Arc 140T (`arl-h`)

Runtime queries (`sycl::ext::oneapi::experimental::info::device::architecture`, `device_id`, `max_compute_units`, `local_mem_size`, `matrix_combinations`) remain authoritative, with the following confirmed `arl-h` microarchitectural envelope:

| Resource / capability | Arc 140T (`intel_gpu_arl_h` / `GPU_FAMILY_IGPU_XE`) | Backend / compiler implication |
|---|---|---|
| Microarchitecture | Xe-LPG+ (Alchemist+ / Gen12.74) | `ggml_sycl_xmx::xehpg` (`arch<8, false>`) in `xmx-compat.hpp:42` |
| Compute topology | 8 Xe-cores, 128 XVEs (16 XVEs/Xe-core) | Small grids (`< 64` subgroups) underfill the 8 Xe-cores |
| Hardware thread slots | 8 threads/XVE @ 128-GRF = **1,024 threads**; 4 threads/XVE @ 256-GRF = **512 threads** | Global `-options '-doubleGRF'` cuts max resident threads in half across bandwidth-bound decode kernels |
| Native XMX systolic engines | 128 XMX engines, **subgroup-8** DPAS (`8x8x16` F16 combo 4, `8x8x16` BF16 combo 7, `8x8x32` INT8 `s8/u8 -> s32`) | Subgroup-16 XMX shapes (`8x16x16`, `16x16x16`, `32x64x16`, `32x64x32`) and TF32 XMX are absent; INT8 DPAS is currently unused |
| Hardware 2D block loads | **Not supported** (`block_2d = false`) | `grouped_gemm_xehpg` uses `NW=8`, `MR=16` (`grouped-gemm-core.hpp:35`) with 1D block/dword LSC loads instead of Xe2 2D loads |
| Cache & SLM hierarchy | **64 KiB SLM / Xe-core**; per-Xe-core L1/LSC; **8 MiB shared GPU L2** + SoC fabric | All IQ codebooks (`16 B..8 KiB`) fit comfortably in SLM; activations (`4..32 KiB`) and GDN states fit in the 8 MiB L2 if streaming weights do not thrash it |
| Unified system memory | Shared dual-channel LPDDR5X-8400 (~134.4 GB/s peak, ~100-115 GB/s effective) or DDR5-5600/6400 (~90-102 GB/s peak, ~70-85 GB/s effective) | Shared with CPU cores, OS, and display; ridge point is **~650-700 FP16 FLOPs/byte** |
| Current AOT build flags | `GGML_SYCL_WARP_SIZE=16`, `GGML_SYCL_XMX_AOT_SG=8`, `-options '-doubleGRF -cl-intel-greater-than-4GB-buffer-required'`; `GGML_SYCL_NATIVE_DP4A=ON` by default for `arl-h` (`ggml/CMakeLists.txt:264-274`) with `-Xspirv-translator -spirv-ext=+SPV_KHR_integer_dot_product` on the device link (`ggml/src/ggml-sycl/CMakeLists.txt:209-217, 269-278`) | General SYCL kernels run at subgroup 16 while XMX kernels run at subgroup 8; `dpct::dp4a` maps to SPIR-V packed integer dot builtins in device code |

### Shared-memory bandwidth roofline for IQ2 and IQ3 weights

Because `to_fp16_sycl` + library GEMM **reads** quantized weights (`B_q` bytes/weight), **writes** FP16 scratch (`2.0` bytes/weight) to shared DDR, and then **reads** FP16 scratch (`2.0` bytes/weight) inside oneDNN/oneMKL, total weight-related DDR traffic becomes `B_q + 4.0` bytes/weight (assuming large matrices exceed the 8 MiB L2):

| Format | Block size / `qk` | Bits / weight | Native `B_q` (B/w) | `to_fp16` + GEMM DDR traffic (B/w) | Total DDR traffic amplification | Ridge batch `N` (in-register decode @ 700 FLOPs/B) |
|---|---:|---:|---:|---:|---:|---:|
| `IQ1_S` / `IQ1_M` | 50 / 56 B per 256 | 1.56 / 1.75 | 0.195 / 0.219 | 4.195 / 4.219 | **21.5x / 19.3x** | ~68-77 |
| `IQ2_XXS` | 66 B per 256 | 2.0625 | 0.258 | 4.258 | **16.5x** | ~90 |
| `IQ2_XS` | 74 B per 256 | 2.3125 | 0.289 | 4.289 | **14.8x** | ~101 |
| `IQ2_S` | 82 B per 256 | 2.5625 | 0.320 | 4.320 | **13.5x** | ~112 |
| `IQ3_XXS` | 98 B per 256 | 3.0625 | 0.383 | 4.383 | **11.4x** | ~134 |
| `IQ3_KS` | 104 B per 256 | 3.2500 | 0.406 | 4.406 | **10.8x** | ~142 |
| `IQ3_S` / `IQ3_K` | 110 B per 256 | 3.4375 | 0.430 | 4.430 | **10.3x** | ~150 |
| `IQ4_XS` / `IQ4_NL` | 136 B/256, 18 B/32 | 4.25 / 4.50 | 0.531 / 0.563 | 4.531 / 4.563 | **8.5x / 8.1x** | ~186-197 |
| `Q4_K` / `Q5_K` | 144 / 176 B per 256 | 4.50 / 5.50 | 0.563 / 0.688 | 4.563 / 4.688 | **8.1x / 6.8x** | ~197-241 |

Key consequence: on Arc 140T, `IQ2` and `IQ3` GEMMs remain **memory-bandwidth-bound all the way up to `N ~= 90..150` rows per expert/matrix**. Dequantizing in registers/SLM directly into XMX DPAS (or INT8 DPAS) is mandatory not only at `N <= 64`, but across chunked prefill and MoE prefill.

---

## 3. Real-world GGUF quantization mix for IQ2 and IQ3 models

Real `IQ2` and `IQ3` GGUF files are **heterogeneous**, not single-type models. Optimizing only `IQ2_XXS/XS/S` and `IQ3_XXS/S` in isolation leaves 20-45% of per-token weight traffic (and sometimes MoE graph compatibility) on unoptimized paths.

### 3.1 `llama-quantize` (`src/llama-quant.cpp:540-946`) and community recipes

| GGUF `ftype` / recipe | Default weight type | `token_embd` default | `attn_v` promotion | `ffn_down` / `ffn_down_exps` promotion | `attn_output` / `attn_qkv` / other |
|---|---|---|---|---|---|
| `IQ2_XXS` / `IQ2_XS` | `IQ2_XXS` / `IQ2_XS` | `Q2_K` | `Q4_K` (`GQA>=4` or `n_expert>=4`), `Q8_0` (`n_expert==8`), else `Q2_K` | First 1/8 layers -> `Q2_K` | `attn_k` -> `Q4_K`, `attn_output` -> `Q5_K` (`n_expert==8`) |
| `IQ2_S` / `IQ2_M` | `IQ2_XS` (`IQ2_S` ftype) / `IQ2_S` (`IQ2_M` ftype) | `IQ3_S` | `Q4_K` (`GQA>=4` or `n_expert>=4`), `Q8_0` (`n_expert==8`), else `IQ3_S` | First 1/8 layers -> `IQ3_S` | `attn_output` -> `IQ3_S` (or `Q5_K` on 8-expert MoE) |
| `IQ3_XXS` | `IQ3_XXS` | `IQ3_S` | `Q4_K` (`GQA>=4`), `Q8_0` (`n_expert==8`), else `IQ3_S` (no imatrix) / `IQ3_XXS` | Without imatrix: `Q4_K` (first 1/8) / `Q3_K` (rest) | `attn_q`, `attn_k` -> `IQ2_S`; `attn_output` -> `IQ3_S` / `Q5_K` |
| `IQ3_S` / `IQ3_M` | `IQ3_S` | `IQ3_S` (or default) | `Q4_K` (`GQA>=4` or `IQ3_M`), `Q8_0` (`n_expert==8`) | `IQ3_M`: `Q4_K` on first 1/8 or `use_more_bits` MoE layers | `IQ3_M`: `attn_output` / `attn_qkv` -> `Q4_K` / `Q5_K` |
| `IQ3_K` / `IQ3_KS` (`ggml.h:433-434`) | `IQ3_K` / `IQ3_KS` | Mixed `IQ3_K` / `Q4_K` / `Q6_K` | Mixed `Q4_K` / `IQ4_XS` | Mixed `IQ3_K` / `Q4_K` | **0% supported in `ggml-sycl` today** (forces CPU fallback!) |
| Unsloth UD / Bartowski imatrix | `IQ2_*` / `IQ3_*` | `Q4_K` / `Q6_K` / `IQ4_XS` | `Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS` | Frequently `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q3_K`, `Q4_K`, `Q6_K` | Untied `output.weight` (`lm_head`) often `Q6_K`, `Q5_K`, `IQ4_XS`, or `IQ3_S`; asymmetric Gate vs Up types; occasional `IQ1_M` cold experts |

Untied `output.weight` (`OUTPUT` category in `src/llama-quant.cpp:748-750, 909-946`) defaults to the file's base `IQ2_*`/`IQ3_*` type unless overridden via `--output-tensor-type` (commonly `Q6_K`, `Q5_K`, or `IQ4_XS`). On large-vocabulary models such as Qwen3.5 (`vocab = 248,320`, `K = 2,048` -> `508.5M` weights), `output.weight` is executed **twice per speculative cycle** (once in target verification at `N=2`, once in the MTP draft head at `N=1`) and accounts for 12-18% of active MoE bytes per token.

---

## 4. Current coverage matrix on Arc 140T (`arl-h`)

| Workload / path | `IQ2_XXS` / `IQ2_XS` / `IQ2_S` | `IQ3_XXS` | `IQ3_S` | `IQ3_K` / `IQ3_KS` | Companion (`Q2_K`, `Q3_K`, `IQ4_NL`, `IQ4_XS`) | Key source location |
|---|---|---|---|---|---|---|
| `Q8_1` Activation Quantization | `[PARTIAL]` `WG=128` (8 SG) and `inv_d` multiply landed (`d8aabaef3`); still `sycl::round`, per-call `has_capability_or_fail`, no sibling `src1` cache | Same | Same | N/A | Same | `quantize.hpp:27-150`, `ggml-sycl.cpp:3955` |
| Dense SoA `reorder_qw()` | Supported (`% 2` aligned after P0 fix) | Supported | Supported | Unsupported | `Q2_K`/`Q3_K` supported; `[NOT STARTED]` **`IQ4_NL`/`IQ4_XS` NOT wired** (layouts exist in `layout.hpp:231-262`) | `ggml-sycl.cpp:5204-5308`, `layout.hpp` |
| Dense MMVQ (`N=1..8`) | Reordered SoA + plain multi-col (`2..8`, P0 `[DONE]`); `shared_weights=false`, `rows_per_sg=1`, global grids; native DP4A builtins `[PARTIAL]` (ISA unverified) | Reordered SoA + plain multi-col (`2..8`, P0 `[DONE]`); `shared_weights=false`, global grids | Reordered SoA + plain multi-col; `shared_weights=false`, global grids | Unsupported | `Q2_K`/`Q3_K` reordered; `IQ4_NL`/`IQ4_XS` plain only (`no reorder`) | `mmvq.cpp:122-240, 2495-2725`, `vecdotq.hpp`, `dpct/helper.hpp:1871-1913` |
| Dense `MUL_MAT + GLU` Fusion | **Not supported** (plain or reorder) | **Not supported** | **Not supported** | Unsupported | `IQ4_XS` plain (+ `Q5_K` mix) & `Q2_K`/`Q3_K` 1-col ESIMD only | `fusion.cpp:9-79`, `mmvq.cpp:3649-3695` |
| Dense Fused GEMM (`N=9..64`) | `joint_matrix` (`fg_soa` + `fg_stage_a`, `FG_KSPLIT=4`, global grids, SLM `tile_a` + `tile_c`) | Same | Same | Unsupported | `IQ4_NL`/`IQ4_XS` plain `fg_stage_a`; `Q2_K`/`Q3_K` **excluded** (`fg_plain_ok=false`) | `fused-gemm.cpp:989-1215, 1363-1400` |
| Dense Prefill (`N > 64`) | `to_fp16_sycl` (**13.5x-16.5x** DDR traffic; stores coalesced since `6c3522044`) + oneDNN/oneMKL (primitive cache since `6c3522044`); `MMQ` off | `to_fp16_sycl` (**11.4x** DDR traffic) + oneDNN/oneMKL | `to_fp16_sycl` (**10.3x** DDR traffic) + oneDNN/oneMKL | Unsupported | `to_fp16_sycl` (**8.1x-11.9x** DDR traffic) + oneDNN/oneMKL | `ggml-sycl.cpp:3448-3490, 4503`, `dequantize.hpp:1398-1760`, `gemm.hpp:46-116` |
| MoE Decode (`ne12=1`) | Reordered SoA MMVQ (`% 2` aligned after P0 fix) | `[DONE]` `HW-checked` Reordered SoA MMVQ-id (`fe63337b6`) | `[DONE]` Reordered SoA MMVQ-id (`fe63337b6`) | Unsupported | Plain MMVQ only (`[NOT STARTED]` **`Q2_K`, `Q3_K`, `IQ4_NL`, `IQ4_XS` NOT wired to MoE SoA**) | `ggml-sycl.cpp:5229-5236, 5327-5358`, `mmvq.cpp:3394-3463` |
| MoE Small-Batch Verify (`ne12=2..8`) | Per-token loop (`ne12` separate quantize + GEMV launches, zero cross-token weight reuse); `is_sum` excluded | Same | Same | Unsupported | Same | `ggml-sycl.cpp:5989-6050, 6750-6772` |
| MoE Low-Row / `SwiGLU` / `is_sum` (`ne12=1..8`) | No ESIMD DPAS low-row GLU (`Q4_K`/`Q5_K` only); `is_sum` forces GPU-sort + host offset `q.wait()` | Same | Same | Unsupported | Same | `dmmv.cpp:2590-2735`, `ggml-sycl.cpp:6003, 6454, 7253` |
| MoE Prefill `fg_xmxg` (`64x128`/`128x128`) | **Not supported** | Opt-in (`GGML_SYCL_MOE_XMXG_IQ3_XXS=0`); `SwiGLU`/`ReLU^2`/`sum`; SoA decode supported (`decode8<..., REORDERED, ..., IQ3XXS>`); non-GLU requires `valid_rows > n_active*64`; device-sched now runs first for non-sum `ne12 >= 64` | **Not supported** | Unsupported | **Not supported** (`Q4_K`/`Q5_K` only) | `fused-gemm.cpp:1533-1560, 3244-3580`, `CMakeLists.txt:298-313` |
| MoE Device-Sched ESIMD (`NW=8`, `MR=16`, SLM grids) | `[PARTIAL]` Default path for non-sum `ne12 >= 64` when `total_rows <= min(n_as, total_rows) * 64` (`3cfe36bfb`, AoS+SoA); `UNBOUNDED` off by default; separate route-zeroing kernel; no `is_sum`/GLU/`ReLU^2` epilogue; `pack_b` rewrite reverted (slower) | Same | Same | Unsupported | Same for `IQ4_NL`/`IQ4_XS`/`IQ1_*`/`Q8_0`/`Q4_K..Q6_K`; `Q2_K`/`Q3_K` excluded by `ggml_sycl_xmx_gather_type_enabled()` | `fused-gemm-device.cpp:953-1167`, `fused-gemm-esimd.cpp`, `ggml-sycl.cpp:5418-5462, 6797-6833` |
| MoE Prefill Fallback (`is_sum`, `ne12` between small-batch limit and 64, or device-sched declined) | `GGML_SYCL_MMID_GPU_SORT` host offset `q.wait()` -> grouped GEMM (`total_rows <= n_active*64`) or per-expert `to_fp16_sycl` + GEMM (slice `extra` isolated by P0-7); graphs disabled | Same unless `GGML_SYCL_MOE_XMXG_IQ3_XXS=1` | Same | Unsupported | Same | `ggml-sycl.cpp:6837-7160` |
| Flash Attention & Quantized KV | `[NOT STARTED]` **GQA cliff**: `arl-h` `Q8_0`/`Q4_0` KV at `N=1..2` uses `VEC` (up to `n_gqa`x KV reads) while `BMG` uses `TILE`; **`IQ4_NL` KV missing**; `BF16` VEC/oneDNN missing; `fattn-dpas` compiled out at `SG=8`; `ROPE+VIEW+SET_ROWS` limited to `F32`/`F16` KV; oneDNN SDPA is tried first and its `arl-h` execute failure is retried on every call (section 5.11) | Same | Same | Same | Same | `fattn.cpp:284-319`, `fattn-dpas.cpp:8-31`, `fattn-onednn.cpp:403-474`, `fusion.cpp:99-193` |
| Long-context DSA attention (NemoChonk/Contour, DeepSeek-V3.2-style indexer) | `[NOT STARTED]` Type-independent: FP32-FMA lightning indexer writes full `[n_kv x n_tokens]` F32 scores; `TOP_K` + full F16 `TOP_K_MASK`; FA runs dense over the full KV (mask scan trims only the tail); sparse FA is opt-in, decode-only, and needs an `n_kv_max` hint that NemoChonk does not set | Same | Same | Same | Same | `lightning-indexer.cpp:49-216`, `fattn-common.hpp:619-674`, `fattn-sparse.cpp:127-170`, `src/models/nemochonk.cpp:336-391` |

---

## 5. Source-verified bottlenecks and missing optimization opportunities

### 5.1 Completed P0 correctness, >4 GiB AOT, SoA safety, and graph-check fixes `[DONE]` (Arc 140T validation pending)

Seven P0 defects identified during source audit and live Arc 140T testing (`Contour-C2-Lite-95B-A7B-MTP.gguf` 42,942-token prompt run) have been patched in the tree (`86cf209f8`, `7a3b19c81`) and must be validated first on Arc 140T hardware:

1. `[DONE]` **`spir64_gen` AOT >4 GiB buffer addressing (`ggml/CMakeLists.txt`, `ggml/src/ggml-sycl/CMakeLists.txt:263-268`)**: Non-AOT builds passed `-Xs -ze-intel-greater-than-4GB-buffer-required`, while `spir64_gen` AOT skipped it because top-level `-Xs` conflicts with `ocloc` CLI parsing. Added `GGML_SYCL_AOT_4GB_BUFFERS=ON` appending `-cl-intel-greater-than-4GB-buffer-required` inside `ocloc -options '-doubleGRF ...'` so >4 GiB weight/KV buffers do not suffer 32-bit stateless offset truncation. `arl-h` AOT builds with the default option set complete (owner-confirmed); a >4 GiB single-buffer runtime test is still pending.
2. `[DONE]` **Non-reordered multi-column `MMVQ` column-skipping bug & missing `IQ2_*`/`IQ3_XXS` multi-col kernels (`mmvq.cpp:2495-2725`)**: `else if (i == 0 || src1_ncols == 1)` silently left columns `1..src1_ncols-1` unwritten whenever `reordered == false` and `src1_ncols > 1` on `IQ2_*` (and whenever `src1_ncols > 8` across `Q4_0..NVFP4`). Removed the broken `else if` guard across all types and wired `launch_mul_mat_vec_q` (`ncols_dst = 2..8`) for non-reordered `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, and `IQ3_XXS`.
3. `[DONE]` **Tied-embedding `GET_ROWS` corruption after SoA reorder (`getrows.cpp:512-580`, `dequantize.hpp`, `convert.cpp`)**: Wired `src0_reordered` branches in `ggml_sycl_op_get_rows()` for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` via `get_rows_sycl_reorder_k<3, 32, 1>`.
4. `[DONE]` **Odd-block `IQ2_XXS` 2-byte slice alignment (`vecdotq.hpp:1961`, `dequantize.hpp:1527`, `ggml-sycl.cpp:5283, 5332, 5384`)**: Replaced unaligned 32-bit `aux` loads in reordered `IQ2_XXS` readers with `uint16_t` pair loads (matching `fg_soa_u32` in `fused-gemm.cpp:773` and `fg_u32` in `fused-gemm-device.cpp:149`) and relaxed `% 4` guards to `% 2` (`sizeof(ggml_half)`). The same guard now also covers IQ3 MoE SoA (`fe63337b6`, `opt_for_reorder_id()`).
5. `[DONE]` **In-place `K->ne` / `V->ne` graph-tensor mutation in Flash Attention (`fattn.cpp:321-525`)**: Replaced in-place `K->ne[0]`, `K->ne[2]`, `V->ne[0]`, `V->ne[2]` mutation with stack-local `ggml_sycl_fattn_normalized_view` descriptors (preserving `V->view_src == K` aliasing) across `ggml_sycl_flash_attn_ext`, `supported`, `needs_sync`, `uses_onednn`, and `fattn_get_extra`.
6. `[DONE]` **Command-graph compatibility gaps (`ggml-sycl.cpp:9701-9885`, `fused-gemm.cpp`, `set_rows.cpp`)**: Excluded `ggml_sycl_fused_dequant_gemm_supported()` shapes from `mul_mat_uses_onednn()` (preventing false graph rejection on oneDNN `< 3.12.3`), admitted side-effect-free `ggml_sycl_mul_mat_id_device_sched_supported()` nodes in `check_graph_compatibility()`, and rejected host-blocking `GGML_OP_SET_ROWS` destination types (`Q2_K..Q6_K`, `IQ1_S/M`, `IQ2_*`, `IQ3_*`, `IQ4_XS`) while keeping device-kernel KV types (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0..Q5_1`, `IQ4_NL`, `Q1_0`, `Q2_0`, `MXFP4`, `NVFP4`) graph-compatible. `3cfe36bfb` later removed the `Q4_K`/`Q5_K` gate from `ggml_sycl_mul_mat_id_device_sched_supported()`, so this graph admission now covers every grouped-GEMM format; re-validate graph on/off parity (section 5.12).
7. `[DONE]` **MoE per-expert fallback partial-reorder corruption & `GGML_ASSERT(ggml_sycl_mul_mat_id_needs_sync(dst))` crash (`ggml-sycl.cpp:5275, 5360, 6846, 7105`, `mmvq.cpp:3435`)**: When a wide MoE prefill batch exceeded `total_rows <= n_active * 64` (e.g., `-ub 2848` on 512-expert `Contour-C2-Lite-95B-A7B-MTP.gguf`), `ggml_sycl_mul_mat_id` fell back to per-expert `ggml_sycl_mul_mat(ctx, &src0_row, ...)` with `src0_row.ne[2] = 1` aliasing `src0->extra`. Any `IQ2_*`/`IQ3_*` expert receiving `9..64` tokens triggered `opt_for_fused_gemm_iq_soa()` on that single expert slice, corrupting the remaining 511 experts and setting `src0->extra->optimized_feature.reorder = true`, which then crashed on the first `ne12 == 1` decode step when `ggml_sycl_mul_mat_vec_q_id_reorder()` rejected `IQ3_XXS`/`IQ3_S`. Restricted `opt_for_fused_gemm_iq_soa()` and `opt_for_reorder()` to top-level `GGML_OP_MUL_MAT` nodes (`dst->src[0] == src0`), isolated `src0_row.extra` in `ggml_sycl_mul_mat_id`, and added `IQ3_XXS`/`IQ3_S` cases to `ggml_sycl_mul_mat_vec_q_id_reorder()`. Per-expert `dst_row` keeps `op == GGML_OP_MUL_MAT_ID`, so `should_reorder_tensor()` (`ggml-sycl.cpp:5280-5286`) still blocks in-place slice reorders. Regression: `test_mul_mat_id_prefill_decode` (`7a3b19c81`). Follow-ups: `fe63337b6` made IQ3 MoE SoA an intended per-expert layout (`reorder_qw_each_expert`), and `3cfe36bfb` routes non-sum MoE prefill with `ne12 >= 64` to device-sched before this fallback. The fallback is still reachable for `is_sum`, mid-size batches, and bounded-row overflow.

### 5.2 `dpct::dp4a` lowering and native packed DP4A `[PARTIAL]`

- Original problem: `dpct::dp4a()` unpacks via `extract_and_sign_or_zero_extend4()` into four scalar byte multiplies and four additions (`ggml_sycl_dp4a()` in `common.hpp` forwards directly to `dpct::dp4a()`). Every `IQ1_*`, `IQ2_*`, `IQ3_*`, `IQ4_*`, and `K`-quant MMVQ kernel in `vecdotq.hpp` and quantized-KV dot in `fattn-common.hpp:98-140` executes this helper.
- `[DONE]` `b111ced48`, `fe63337b6`, `09579b66b`: with `GGML_SYCL_NATIVE_DP4A` (default `ON` for `arl-h` AOT, `ggml/CMakeLists.txt:264-274`), device code maps 32-bit integral `dpct::dp4a()` calls to `__spirv_SDotKHR` / `__spirv_UDotKHR` / `__spirv_SUDotKHR` with a wraparound 32-bit accumulate (`dpct/helper.hpp:25-35, 1871-1913`). The device link enables `SPV_KHR_integer_dot_product` (`ggml/src/ggml-sycl/CMakeLists.txt:269-278`); the option needs an explicit `GGML_SYCL_DEVICE_ARCH` (`:209-217`). The `arl-h` AOT build works (owner-confirmed).
- `[NOT STARTED]` Remaining:
  - Check in the IGC ISA dump that the builtins lower to hardware `dp4a` on `arl-h`, not to a scalar sequence. The CMake status message already asks for this check.
  - Run a `GGML_SYCL_NATIVE_DP4A=ON` vs `OFF` A/B (same build flags otherwise) on IQ2/IQ3 decode, and record GRF/spill counts for the 4-accumulator kernels (`b111ced48` trades some DP4A ILP for fewer live partials).
  - Document `-DGGML_SYCL_NATIVE_DP4A=OFF` as the fallback for toolchains whose `llvm-spirv` or IGC lack `SPV_KHR_integer_dot_product`.

### 5.3 `Q8_1` activation quantization overhead and redundant sibling re-quantization `[PARTIAL]`

- `[DONE]` `d8aabaef3`: `quantize_row_q8_1_sycl()` (`quantize.hpp:126-150`) now packs up to 8 subgroups (128 work-items) per work-group with a subgroup-uniform early exit, instead of one 16-lane subgroup per work-group.
- `[DONE]` `554bb44c4`: `sycl_device_info::has_fp16` is queried once at device init (`ggml-sycl.cpp:314`) and checked via `ggml_sycl_require_fp16(stream)` (`common.hpp`) in `quantize_row_q8_1_sycl()` (`quantize.hpp:144`), `dequantize_row_iq_sycl()` (`convert.cpp:353`), and `convert_unary_nc_sycl()` (`convert.cpp:623`).
- `[DONE]` `d8aabaef3`: `quantize_q8_1_impl()` (`quantize.hpp:27-52`) multiplies by `inv_d = amax == 0.0f ? 0.0f : 127.0f / amax` instead of dividing in the element loop.
- `[RE-SCOPED]` The earlier advice to switch `sycl::round()` to `sycl::rint()` "to match CUDA" was wrong: `ggml-cuda/quantize.cu:94, 518-521` also uses `roundf()` (half away from zero). Keep `sycl::round()` for reference parity; revisit only if the ISA dump shows a costly lowering and NMSE stays within `test-backend-ops` limits.
- `[NOT STARTED]` **Missing graph-level `Q8_1` memoization**: `ggml_sycl_op_mul_mat()` (`ggml-sycl.cpp:3825-3960`, quantize call at `:3955`) allocates and quantizes `src1` fresh for every `MUL_MAT` node. Sibling projections sharing an identical normalized activation tensor - `Q + K + V` (3x), unfused `Gate + Up` (2x), Qwen3.5 Gated DeltaNet `Q/K/V/Z/B/A` projections (2-6x), and MoE router + shared-expert `gate/up` (2-3x) - redundantly read F32 from DDR and write `Q8_1` back 2-6 times per layer.

### 5.4 IQ2/IQ3 micro-kernels, SLM codebook caching, `IQ3_K`/`IQ3_KS` gap, and `dequantize.hpp`

- `[NOT STARTED]` **Global codebook gathers vs SLM caching**: All IQ2/IQ3 MMVQ kernels (`vecdotq.hpp:1562-2265`, `mmvq.cpp`) gather randomly from global-memory tables (`iq3xxs_grid` = 1 KiB, `iq3s_grid` = 2 KiB, `iq2xxs_grid` = 2 KiB, `iq2xs_grid` = 4 KiB, `iq2s_grid` = 8 KiB) on every 32-weight K step. On Arc 140T (64 KiB SLM/Xe-core), cooperatively loading the codebook into SLM once per workgroup (as `fused-gemm-esimd.cpp` already does via `grid64_to_slm`) may reduce L1 contention with streaming weight reads; measure before adopting.
- `[PARTIAL]` **`vecdotq.hpp` micro-inefficiencies** (`b111ced48` landed the independent `IQ2_XS`/`IQ2_S` partials, `iq_sign_mask()` sign generation for `IQ2_S`, and 4-accumulator `IQ2_XXS`/`IQ3_XXS` dots):
  - `[RE-IMPLEMENT]` `vec_dot_iq2_s_q8_1` (`:1731-1747`) and `reorder_vec_dot_q_sycl<GGML_TYPE_IQ2_S>` (`:2091-2098`): replacing `dpct::vectorized_binary<sycl::uchar4>(..., std::minus<>())` with `(grid ^ mask) + (mask & 0x01010101)` landed in `554bb44c4` and was **reverted** in `7559f24e5` alongside the `IQ2_XXS` `iq_sign_bits()` change below after TG and PP regressed on `IQ2_XXS`/`IQ2_XS` models (`Q5_K` unaffected; owner confirmed revert fixed the regression). Do not retry without an IGC ISA dump.
  - `[RE-IMPLEMENT]` Non-reordered `vec_dot_iq2_xxs_q8_1` (`:1580-1583`): replacing global `ksigns_iq2xs` with `iq_sign_bits()` landed in `554bb44c4` and was **reverted** in `7559f24e5` (see above; compare `popcount` ALU/GRF vs L1-cached 128-byte `ksigns_iq2xs` in IGC ISA first).
  - `[NOT STARTED]` Reordered `IQ2_S` and `IQ3_*` still load `qs`/`signs` byte-by-byte instead of 32/64-bit aligned words.
- `[NOT STARTED]` **Missing `GGML_TYPE_IQ3_K` and `GGML_TYPE_IQ3_KS` backend support (`ggml.h:433-434`, `ggml-common.h:462-486`)**: Both types are implemented in `ggml-cpu` and `ggml-cuda` (`110 B/256 = 3.4375 bpw` and `104 B/256 = 3.25 bpw`, used in recent MoE suites such as `test-backend-ops.cpp:13101`), yet have **zero support in `ggml-sycl`**. Crucially, `IQ3_K` and `IQ3_KS` use a 16-byte non-linear grid (`2 x 8` values in `iq3nl_values`) that **fits in a single 16-lane subgroup register**, enabling subgroup-shuffle / ESIMD register-LUT decoding with **zero global gathers and zero SLM traffic** on Arc 140T (`WARP_SIZE=16`).
- `[DONE]` **Coalesced `dequantize_block_iq2_*` / `dequantize_block_iq3_*`** (`6c3522044`, `554bb44c4`; `dequantize.hpp:1398-1760`, `convert.cpp:349-370`): lanes now map as `ib = tid / 4`, `il = tid % 4`, so adjacent lanes write contiguous 8-element vectors (`dequantize_iq_store8()`), signs use `popcount` parity, the launcher packs 4 blocks per 128-thread work-group with `reqd_sub_group_size`, and `has_fp16` is cached per device. Remaining: global grid gathers; the larger cost is the `to_fp16` + GEMM path itself (section 5.7).

### 5.5 Missing SoA reorder coverage, multi-col `shared_weights`, and small-batch MoE coalescing

- `[PARTIAL]` **Dense & MoE SoA reorder matrix (`ggml-sycl.cpp:5204-5260, 5327-5358`, `mmvq.cpp:3394-3463`)**:
  - `[DONE]` `HW-checked` `IQ3_XXS` and `IQ3_S` MoE SoA (`fe63337b6`): per-expert `reorder_qw_iq3_xxs()` / `reorder_qw_iq3_s()` via `reorder_qw_each_expert()`, `opt_for_reorder_id()` admission with the 2-byte guard, and MoE MMVQ-id cases. Audited consumers of the reordered expert tensor: MMVQ-id decode, small-batch loop, device-sched (`fg_reorder_layout`, `fused-gemm-device.cpp:679-685`), host grouped GEMM (`fg_soa`), `fg_xmxg` IQ3 decode (`fused-gemm.cpp:1534-1567`, same `[qs 96 B][d]` layout as `layout.hpp:262-270`), and the per-expert dense path (MMVQ reorder, fused GEMM SoA, reorder `to_fp16`).
  - `[NOT STARTED]` Companion types `Q2_K` and `Q3_K` have dense reorder, but are **omitted from MoE reorder**.
  - `[NOT STARTED]` Companion types `IQ4_NL`, `IQ4_XS`, `IQ1_S`, and `IQ1_M` already have full SoA stream definitions in `layout.hpp:231-330` and SoA decoders in `fused-gemm-esimd.cpp`, yet are **omitted from both dense and MoE `reorder_qw()`**.
- `[PARTIAL]` **`shared_weights` and `shared_activations` (`rows_per_sg=2`) for IQ2/IQ3 (`vecdotq.hpp:379-426`, `mmvq.cpp:122-240`)**: `[DONE]` `reorder_vec_dot_shared_weights` (`load()` + `dot()`) is now implemented for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` so `mul_mat_vec_q_reorder_ncols` (`ncols_dst = 2..8`) unpacks weights and codebook gathers once per K step (preserving `N=1` `operator()` and `IQ2_S` `uchar4` negation unchanged; Arc 140T parity & A/B pending). `[NOT STARTED]` `shared_activations` (`rows_per_sg=2`) for IQ2/IQ3 and `IQ4_XS` remain open.
- `[NOT STARTED]` **Un-coalesced small-batch MoE loop (`ggml-sycl.cpp:6011-6060, 6766-6795`)**:
  - Unresolved configuration discrepancy: `ggml_sycl_mmid_small_batch_limit()` defaults to `2` when `GGML_SYCL_MMID_SMALL_BATCH` is unset (`:6011-6018`), whereas `AGENTS.md` states it is disabled unless set. Decide which one is correct and align code or docs before benchmarking.
  - For `ne12 = 2..limit`, `ggml_sycl_mul_mat_id` loops token-by-token calling `ggml_sycl_mul_mat_id_mmvq_fused()` `ne12` times (`ne12` separate `quantize_row_q8_1_sycl` + MMVQ launches, zero weight reuse when verification tokens share experts), and `ggml_sycl_mul_mat_id_needs_sync()` unconditionally rejects `is_sum` (`:6022`), forcing MoE down-sum nodes onto the GPU-sort + host-wait path.

### 5.6 [P1 Priority] Quantized KV-cache cliffs on Arc 140T (`Q8_0`, `Q4_0`, `IQ4_NL`, `BF16`) `[NOT STARTED]`

On unified-memory iGPUs, quantized KV caches (`-ctk q8_0 -ctv q8_0` or `-ctk iq4_nl -ctv iq4_nl`) halve or quarter KV RAM and long-context attention bandwidth, but currently hit four severe SYCL backend gaps:

1. `[NOT STARTED]` **GQA `VEC` vs `TILE` KV-read amplification on `arl-h` (`fattn.cpp:300-319`)**: For `N=1..2`, `fattn.cpp` routes quantized KV caches (`Q8_0`, `Q4_0`) to `VEC` on every GPU **except `BMG` Xe2, which selects `TILE`**. Because `VEC` processes one query head per workgroup without GQA head folding, a `GQA=8` model (e.g., Qwen3 / Qwen3.5 / Llama-3) on `arl-h` can read the `Q8_0` KV cache up to **8 times per token** unless the 8 MiB L2 serves the reuse across concurrently scheduled heads. That could exceed the DDR traffic of a GQA-folded `F16` `TILE` path. This is an analytic hypothesis: measure DDR bytes and latency for `F16` vs `Q8_0` KV with `VEC` and `TILE` before changing the selector.
2. `[NOT STARTED]` **Missing `IQ4_NL` KV cache in Flash Attention (`fattn.cpp:257-290`, `template-instances/fattn-vec-instance-*`)**: `set_rows.cpp:399`, `cpy.cpp:1360`, and `lightning-indexer.cpp:423` already implement device-side `IQ4_NL`, yet `fattn` rejects `GGML_TYPE_IQ4_NL` KV caches entirely (`IQ4_NL` uses a tiny 16-byte register LUT `kvalues_iq4nl` with dramatically better perplexity than `Q4_0` at 4.5 bpw).
3. `[NOT STARTED]` **Missing `BF16` KV decode/oneDNN paths (`fattn.cpp:257-290`, `fattn-onednn.cpp:52-68`)** and **128-thread cap in `fattn-vec.hpp:16-24`** (`arl-h` left at 128 threads vs 256 on `BMG`/`LNL`).
4. `[NOT STARTED]` **Fused `ROPE + VIEW + SET_ROWS` rejects quantized and `BF16` KV caches (`fusion.cpp:99-193`, `rope.cpp:485-500`)**: Enabling `-ctk q8_0`, `q4_0`, `iq4_nl`, or `bf16` silently disables RoPE+KV-write fusion on every layer, reverting to 3 separate launches (`ROPE`, `VIEW`, `SET_ROWS`) and extra DDR roundtrips.
5. `[NOT STARTED]` **`fattn-dpas.cpp` compiled out at `SG=8` (`fattn-dpas.cpp:8-31`)**: Quantized-KV XMX attention (`Q4_0`/`Q8_0`, `Q <= 31`, `GQA <= 32`) is restricted to `SG == 16`, leaving `arl-h`'s subgroup-8 XMX units unused during GQA decode/verification.

### 5.7 Prefill fragmentation: `pack_b`, fine-grained MoE cliffs, and dense `N > 64`

1. `[RE-IMPLEMENT]` **`grouped_gemm_pack_b` / `fused_gemm_pack_b` access patterns (`fused-gemm-device.cpp`, `fused-gemm.cpp`)**:
   - Analysis (analytic only): `grouped_gemm_pack_b` indexes `n = idx % Npad`, `kq = idx / Npad`, so adjacent lanes read different token rows (8-byte `float2` per lane), run a 64-bit division per element, and repeat the `tiles[n / BN]` / `src1.map[row]` lookups. Dense `fused_gemm_pack_b` reads contiguously but scatter-writes `packed_b` with an `Npad * V * sizeof(half)` stride.
   - Attempt: `f8c787456` + `3b5177f0c` replaced both pack kernels; `ba1e7ec69` reverted them because the result was **slower on Arc 140T** (owner report, no numbers recorded). The "8x DDR read amplification" figure came from the access pattern and was never confirmed as a prefill bottleneck; the `src1` rows may already be served by L1/L2.
   - Next step: measure the `pack_b` kernel time share at representative shapes (`-ub 512/2048/2848`, 128-512 experts) before any retry. If it is material, prefer removing the pack pass (gather `src1` rows inside the ESIMD GEMM B-load through the row map) over a separate transpose kernel. Keep the current kernels as the baseline in every A/B.
2. `[DONE]` **Dead duplicate `joint_matrix` instantiations** (`0c5dacdd0`): the `#define ggml_sycl_upstream_*` duplicates in `fused-gemm-device.cpp` are gone (shared declarations moved to `fused-gemm.hpp`), and the live host-sorted `ggml_sycl_grouped_dequant_gemm` now calls `fg_esimd_remap()`, so the ESIMD grouped kernel also serves that path.
3. `[PARTIAL]` **Opposing MoE shape cliffs and host `q.wait()`**:
   - `[DONE]` `3cfe36bfb`: `ggml_sycl_mul_mat_id_device_sched_supported()` (`ggml-sycl.cpp:5418-5462`) no longer restricts to `Q4_K`/`Q5_K`. Every format accepted by `ggml_sycl_xmx_gather_type_enabled()` and `fg_visit_type()` (IQ1/IQ2/IQ3/IQ4, `Q8_0`, `Q4_K..Q6_K`, AoS and SoA) now takes the device scheduler for non-sum `ne12 >= 64`, with wide MoE prefill tests for 13 formats (`test-backend-ops.cpp:13157-13162`).
   - `[NOT STARTED]` Bounded row count: the `UNBOUNDED` flag (value `2` in `GGML_SYCL_MMID_SCHED`) is off by default (`common.hpp:85, 92`), so the device path still requires `total_rows <= min(n_as, total_rows) * 64` (`fused-gemm-device.cpp:1117-1131`, `fused-gemm.hpp:41-46`). Example: 256 experts allow 16,384 routed rows, so top-8 ubatches above 2,048 tokens fall back; 512 experts allow 32,768 rows. Evaluate `UNBOUNDED` on `arl-h` (tile count, scratch size, accuracy) before making it the default.
   - `[NOT STARTED]` `is_sum` down-projections, batches between the small-batch limit and 64 tokens, and declined shapes still use `GGML_SYCL_MMID_GPU_SORT`, which **copies `expert_row_offsets` to host and blocks on `q.wait()`** (`ggml-sycl.cpp:6837-7160`). `fg_xmxg` still rejects non-GLU ops when `valid_rows <= n_active * 64` (`fused-gemm.cpp:3384`).
   - `[NOT STARTED]` The device path launches a separate route-zeroing kernel (`ggml-sycl.cpp:6810-6828`) and has no `SwiGLU`, `ReLU^2`, or `is_sum` epilogue. For NemoChonk `IQ3_XXS`, device-sched now runs before the `fg_xmxg` `ReLU^2` epilogue, so the separate `ggml_sycl_moe_relu_sqr_fused()` pass runs instead (`ggml-sycl.cpp:9146-9170`). Results stay correct; the fused epilogue is lost.
4. **Dense `N=64` cliff, disabled `MMQ`, and oneDNN primitives**:
   - `[NOT STARTED]` Exposing a dense `MUL_MAT` wrapper over `fused-gemm-esimd.cpp` (tiling `N` in `BN=32` chunks across workgroups) lifts `GGML_SYCL_FG_MAX_N = 64` (`fused-gemm.hpp:8`) for all `IQ1..IQ4` and `K`-quant formats without the 64-wide register spills documented in `fused-gemm.cpp:106-117`.
   - `[DONE]` `6c3522044`: `DnnlGemmWrapper::gemm()` (`gemm.hpp:46-116`) caches `matmul` primitives per `(engine, M, N, K, types, strides, batches)` in `ggml_backend_sycl_context::dnnl_gemm_cache` (`common.hpp:568-632`; 512 entries, cleared wholesale when full). Varying prefill `N` still creates new entries; check the hit rate in long-running servers.
   - `[NOT STARTED]` `ggml_sycl_supports_mmq()` (`ggml-sycl.cpp:4503`) returns `false` globally ("TODO: accuracy issues in MMQ") and `mmq.cpp` lacks `IQ2_*`/`IQ3_*` loaders (unlike `ggml-cuda/mmq.cuh:657-683`).

### 5.8 Missing iGPU bandwidth-saving fusions and micro-kernel sizing (`norm`, `fusion`, `lm_head`, hybrid ops)

1. `[RE-SCOPED]` **Narrow-row norms (`norm.cpp`)**: The earlier claim (512-1,024-thread work-groups with SLM reduction for `ncols == 128/256`) was wrong. For `ncols < 1024`, the norm, RMS-norm, and L2-norm launchers already use one 16-lane subgroup per row with no SLM and no work-group barrier (`norm.cpp:256-268, 349, 394, 442, 487`). Remaining low-priority opportunity: pack several rows per work-group for 16-32-head QK-norm / GDN L2-norm launches, use vector loads, and fuse the norm with the following `MUL`/`ROPE` (item 2). Measure dispatch cost first.
2. `[NOT STARTED]` **Missing operator fusions in `fusion.cpp` and `ggml-sycl.cpp`**:
   - Dense `MUL_MAT + GLU` (`fusion.cpp:9-79`, `mmvq.cpp:3649-3695`) and 1-token MoE DPAS `esimd_lowrow` SwiGLU (`dmmv.cpp:2590-2735`) exclude `IQ2_*` and `IQ3_*` (both homogeneous and mixed-type Gate/Up pairs such as `IQ2_S + IQ3_S` or `IQ3_XXS + Q4_K` in UD GGUFs).
   - `ggml_sycl_match_iq3xxs_moe_relu_sqr()` (`ggml-sycl.cpp:9000-9094`) is hardcoded to `IQ3_XXS`, excluding `IQ2_*`, `IQ3_S`, `IQ3_K/KS`, and `Q4_K` NemoChonk/Cascade models.
   - Missing residual/quantize chains: `ADD + RMS_NORM + MUL` (pre-norm residual, 2x per layer), `RMS_NORM (+ MUL) -> Q8_1` and `GLU -> Q8_1` (fusing activation quantization into the producer), `RMS_NORM + MUL + ROPE [+ VIEW + SET_ROWS]` (cf. `ggml-cuda.cu:6485-6561` for QK-norm models), `MUL_MAT_ID + ADD_ID` (expert biases), and horizontal **sibling `MUL_MAT` fusion** (`Q + K + V` or narrow GQA `K + V` projections with `512-1,024` rows that underfill 128 XVEs at `N=1..2`).
3. `[NOT STARTED]` **Hybrid/recurrent & MoE routing ops (`gated_delta_net.cpp`, `ssm_conv.cpp`, `topk-moe.cpp`)**:
   - `gated_delta_net.cpp`: SG16 prefill (`:281-375, 426-445`) is restricted to `S_v == 128` with serial per-token recurrence and SLM barriers; generic fallback (`:456-519`) has an explicit `TODO` for chunked prefill (WY / UT matrix chunking), and `N=2..8` speculative verification latency is unprofiled on `arl-h`.
   - `ssm_conv.cpp`: Tiled path (`:148-208`) uses fixed `TT=TC=32`, `WG=256`, 4.1 KiB SLM + barrier (underfilled at `N=2..8`).
   - `topk-moe.cpp`: Rejects routing-bias fusion (`:571-572`), supports only power-of-two expert counts up to `512` (`:257-306`), and uses fixed `WARP_SIZE` subgroups.
4. `[NOT STARTED]` **Large-vocabulary (`152k-248k`) `lm_head`, `softmax.cpp`, and `draft-syclonith` confidence handoff** (the upstream `SOFT_MAX` local-memory fix `8e0e0e2ca` is a correctness fix, not this multi-work-group change):
   - `softmax.cpp:52, 264` scans an entire `248,320`-element vocabulary row inside a single workgroup (3 passes = ~3 MiB global traffic per token) instead of a two-stage multi-workgroup online `logsumexp` / `top-k` reduction.
   - `common_speculative_impl_draft_syclonith` (`common/speculative.cpp:2390-2559`) keeps `pending_h` and verification hidden rows in host `std::vector<float>` (`LLAMA_MTP_H_DEVICE` / `LLAMA_MTP_ROWS_CB` are currently unused placeholders at `:2499-2506`) and falls back to CPU sampling if backend sampler attachment fails (`:2474-2486`), risking ~1 MiB full-vocab logit D2H copies per step instead of a 16-byte device-side `(top1_id, top1_prob, top2_margin)` scalar reduction.

### 5.9 Compiler GRF occupancy, Level Zero / LSC cache hints, iGPU unified memory, and command graphs

1. `[RE-IMPLEMENT]` **Why `1f7c4587f` did not solve `-doubleGRF` occupancy (and how to fix it cleanly)** (the per-kernel approach was reverted; the per-TU CMake split below is `[NOT STARTED]`):
   - Commit `1f7c4587f` (reverted in `915eaf820`) kept `-options '-doubleGRF'` globally on `spir64_gen` and only attached `grf_size<128>` to `fattn` (`Q <= 2`) and `fused-gemm.cpp` (`N <= 2`) - leaving `mmvq.cpp`, `quantize.hpp`, `norm.cpp`, `rope.cpp`, `softmax.cpp`, and `gated_delta_net.cpp` at 256-GRF (50% EU thread occupancy: 512 vs 1,024 threads), while global `ocloc -doubleGRF` overrides per-kernel GRF properties in AOT builds.
   - **Clean CMake solution**: Split `ggml-sycl` sources into two CMake `OBJECT` libraries linked with distinct `-Xsycl-target-backend=spir64_gen` flags:
     - `ggml-sycl-grf256` (`-options '-doubleGRF -cl-intel-greater-than-4GB-buffer-required'`): `fused-gemm-esimd.cpp`, `fused-gemm.cpp`, `fused-gemm-device.cpp`, `fattn-tile-instance-*.cpp`, `fattn-dpas.cpp`, `dmmv.cpp`.
     - `ggml-sycl-grf128` (`-options '-cl-intel-greater-than-4GB-buffer-required'` or `-autoGRF`): `mmvq.cpp`, `quantize`, `norm.cpp`, `rope.cpp`, `softmax.cpp`, `element_wise.cpp`, `gated_delta_net.cpp`, `ssm_conv.cpp`, `topk-moe.cpp`, `fattn-vec-instance-*.cpp`, `getrows.cpp`, `set_rows.cpp`, `cpy.cpp`.
2. `[NOT STARTED]` **8 MiB L2 cache protection (ESIMD LSC hints) and eventless Level Zero submissions** (no `cache_hint` use exists in `ggml-sycl` today):
   - Streaming multi-megabyte weight slices with default cache policy evicts `4-32 KiB` activations (`Q8_1`, `packed_b`) and GDN recurrent states from Arc 140T's 8 MiB L2. Applying ESIMD LSC `cache_hint::streaming` on weight loads (`grouped-gemm-core.hpp`, `esimd.hpp`, `dmmv.cpp`) and `cache_hint::cached` on activations preserves L2 hit rate across rows and experts.
   - Audit `dpct::default_queue()` (`ggml-sycl.cpp:1436`) for Level Zero immediate command lists and avoid capturing unused `sycl::event` return values on hot in-order submissions.
3. `[NOT STARTED]` **iGPU shared-DRAM copies, load-time SoA reorder, and SYCL command-graph lifecycle**:
   - `ggml-sycl.cpp:10100-10158` reports `GGML_BACKEND_DEVICE_TYPE_IGPU` and `caps.mmap = true`, yet `buffer_from_host_ptr` returns `nullptr` (`caps.buffer_from_host_ptr = false`), `set_tensor` bounces through 8 MiB pinned staging slots (`:935-1000`), and `cpy_tensor_async` / `set_tensor_2d_async` are `NULL` (`:10051-10053`).
   - Lazy first-inference SoA reordering (`reorder_qw_planar` at `ggml-sycl.cpp:4729-4788`) allocates `tail_tmp` + up to 32 MiB `tmp` device buffers during the first forward pass, spiking TTFT and risking shared-RAM OOM / `HOST_MEM_FALLBACK` under tight `--fit` budgets. Since `3cfe36bfb` and `fe63337b6`, the first wide MoE prefill also reorders every IQ2/IQ3 expert tensor inside `ggml_sycl_mul_mat_id_device_sched_supported(..., allow_reorder = true)`. Performing SoA reorder during `set_tensor` upload eliminates both runtime reorder stalls and device temp buffers.
   - Command-graph nuances (`ggml-sycl.cpp:518-519, 9383-10020`): `ggml_sycl_graph_get_key()` keys on `cgraph->uid` (or `(uintptr_t) cgraph` when `uid == 0`); on call 1 `properties_changed` is `true` (eager warmup), so `GGML_SYCL_GRAPH_RECORD_THRESHOLD=1` (still the default) records on **call 2** (which still records multi-chunk `ubatch` prefills that run >= 2 chunks!). Raising the default threshold to `2..3` (or skipping graph capture on large `N >= 64` prefill graphs) and tightening per-graph `moe_scratch` (`1 GiB` cap at `:9605`) protects shared RAM.
   - **oneDNN SDPA runtime fallback**: moved to section 5.11, which adds two new findings (execute failures retried per call; unbounded, shape-exact partition cache). Single-GPU execution does not call `wait()` (`wait_and_throw()` is multi-device only, and the `fattn-sparse.cpp` `wait()` is debug-only).

### 5.10 Architectural synergy: Native Xe-HPG INT8 DPAS (`8x8x32` `s8 x s8 -> s32`) for `IQ2` and `IQ3` `[NOT STARTED]`

Current SYCL XMX paths dequantize `IQ2_*`/`IQ3_*` weights to `F16`/`BF16` (`64` bytes/row per 32 K) and issue **two** `8x8x16` FP16 DPAS instructions per 32-element sub-block. However, `IQ2_*`, `IQ3_XXS`, `IQ3_S`, `IQ3_KS`, and `IQ3_K` share an exact structural match with Xe-HPG INT8 DPAS (`8x8x32` `s8 x s8 -> s32`):

- Every 32-weight sub-block (`ib32 = 0..7`) decodes directly into **32 signed `int8_t` codebook*sign integers** multiplied by **one scalar F32 sub-block scale `s_w[row, ib32]`** with **zero affine `min` offset** (unlike `Q4_K`/`Q5_K`).
- Quantizing `B` (`src1`) into `Q8_0` (`32` `int8_t` values + one scale `d_b[col, ib32]`) matches the **exact 32-element sub-block boundary** and the **exact `K=32` depth of one `8x8x32` `s8 x s8 -> s32` DPAS instruction**:
  - **2.0x XMX instruction throughput** on Arc 140T (512 INT8 ops/cycle/XMX vs 256 FP16 ops/cycle/XMX);
  - **0.5x A-operand register footprint** (`32 B/row` `int8` vs `64 B/row` `half`, eliminating int->float->half pre-conversion);
  - **0.5x `packed_b` DDR write/read bandwidth** (`1.06 B/elem` `Q8_0` vs `2.0 B/elem` `FP16`);
  - **Exact integer inner product** (`float(dpas_s32) * (s_w * d_b)`), matching `MMVQ` / `MMQ` numerical semantics without FP16 mantissa rounding on weights or activations.

### 5.11 [New] Long-context sparse attention (DSA) and oneDNN SDPA on Arc 140T `[NOT STARTED]`

Context: the owner's Contour run (NemoChonk-style hybrid with a lightning indexer, 512 experts, `-ub 2848`, F16 KV, `-c 388064`) reported prompt throughput falling from 139.65 tokens/s after 2,674 tokens to 124.44 tokens/s after 42,942 tokens. This is one diagnostic run, not a benchmark. Hypothesis: attention-side work that grows with `n_kv`. The source facts below are the candidates to profile.

1. `[PARTIAL]` **oneDNN SDPA execute failures cached and logged once (`fattn-onednn.cpp:281-330, 451-465`)**: `[DONE]` `554bb44c4` moved the cache lookup before `Q`/`K`/`V` staging (checking `E_ptr->ok` under `cache_mutex`) and wrapped `E.cp.execute()` in `try/catch` to mark `E.ok = false` and log once per failing key before falling back to `TILE`. `[NOT STARTED]` Root-cause the `arl-h` execute failure separately (head size, GQA ratio, mask type, scratchpad, strides, oneDNN version).
2. `[NOT STARTED]` **Unbounded, shape-exact SDPA partition cache (`fattn-onednn.cpp:403-430`)**: the process-global `std::unordered_map<std::string, sdpa_partition>` has no eviction and keys on exact `q` and `seq` (KV length). Each new ubatch shape and each KV padding step compiles a new partition and keeps it for the process lifetime. Bucket `seq` (masked padding) and bound the cache (LRU) before SDPA is used in long-running servers.
3. `[NOT STARTED]` **Dense attention under a top-k mask (`src/models/nemochonk.cpp:336-391`)**: NemoChonk builds `LIGHTNING_INDEXER` scores (`[n_kv x n_tokens]` F32), `TOP_K` (`indexer_top_k`), and a full-size F16 `TOP_K_MASK`, then runs FA over the whole KV. The FA mask scan only finds the last unmasked KV block (`flash_attn_mask_to_KV_max`, `fattn-common.hpp:619-674`), so masked interior tiles are still computed. At about 43k KV and a ~2.8k-token ubatch, each indexer layer writes and later reads about 0.49 GB of F32 scores and about 0.24 GB of F16 mask per ubatch (`n_kv * n_tokens * bytes`).
4. `[NOT STARTED]` **Sparse FA never triggers for NemoChonk**: `fattn-sparse.cpp` gathers only the selected KV rows, but it is opt-in (`GGML_SYCL_SPARSE_FA=0` by default, `ggml-sycl.cpp:164, 561`), decode-only (`Q->ne[1] == 1`, `fattn-sparse.cpp:140-141`), and needs the `n_kv_max` hint set by `ggml_flash_attn_ext_set_n_kv_max()` (`llama-graph.cpp:3093-3094`). Only `src/models/deepseek4.cpp:759-760` passes that hint. Passing `n_kv_max = indexer_top_k` (plus the always-attended slack) from the NemoChonk graph is a small model-side change that makes sparse decode reachable; validate with the existing sparse `FLASH_ATTN_EXT` cases and long-generation parity.
5. `[NOT STARTED]` **Indexer and selection kernels**: `lightning_indexer_f32_sycl_tiled()` (`lightning-indexer.cpp:49-216`) is FP32 FMA over SLM tiles (8 queries x 64 keys per work-group, fixed `N_HEAD = 4`, `N_EMBD = 128`). Candidates, highest expected value first: (a) fuse indexer + per-query top-k (streaming selection in SLM/registers) so the score matrix is never written; (b) pass selected indices straight to a sparse FA gather instead of a dense F16 mask; (c) block-sparse prefill FA from a per-`(query tile, KV tile)` occupancy bitmap; (d) subgroup-8 XMX F16/BF16 `Q.K^T` for the indexer; (e) sparse FA for `N=2..8` speculative verification.
6. **Profile before choosing**: capture per-op device time at about 0k, 20k, and 40k KV (FA, `LIGHTNING_INDEXER`, `TOP_K`, `TOP_K_MASK`, MoE) on the Contour model, graphs on and off.

### 5.12 [New] Post-landing hardening and test gaps

1. `[DONE]` **Device-sched decline guard (`ggml-sycl.cpp:6835-6836`)**: `554bb44c4` added `GGML_ABORT("device-scheduled grouped GEMM declined an admitted node")` so future predicate drift fails loudly instead of falling through to the host-wait path inside a recorded graph.
2. `[NOT STARTED]` **Missing `test-backend-ops` coverage**:
   - No `TOP_K_MASK` test exists, although NemoChonk uses the fused op by default (`LLAMA_NEMOCHONK_FUSED_TOP_K_MASK`).
   - Reordered IQ3 MoE `is_sum` (down-projection) with `GGML_SYCL_MOE_XMXG_IQ3_XXS=1`, and per-expert fallback slices with `ne11 = 1..8` and `9..64` after `fe63337b6`.
   - Device-sched IQ MoE prefill with graphs on and off (`GGML_SYCL_ENABLE_GRAPH=1` / `0`).
3. `[NOT STARTED]` **Document `GGML_SYCL_NATIVE_DP4A`** in the `docs/backend/SYCL.md` CMake options table (default `ON` for `arl-h` AOT, `OFF` as the fallback for toolchains without `SPV_KHR_integer_dot_product`), next to `GGML_SYCL_AOT_4GB_BUFFERS`.
4. `[NOT STARTED]` **NemoChonk `ReLU^2` decode epilogue**: for `ne12 = 1`, `ggml_sycl_moe_relu_sqr_fused()` runs as a separate pass after MMVQ-id (`ggml-sycl.cpp:9155-9160`); fold `ReLU^2` (and the optional tanh clamp) into the MMVQ-id store, and into the device-sched ESIMD epilogue for prefill (section 5.7).

### 5.13 [New] Upstream SYCL fixes synced since the previous audit `[DONE]`

| Commit | Upstream PR | Change |
|---|---|---|
| `c2111bc44` | ggml-org/llama.cpp#35865 | Same-device tensor copies use a plain memcpy (`ggml-sycl.cpp`). |
| `1e93d7d2b` | ggml-org/llama.cpp#35355 | FA mask scan wraps the sequence index for shared masks (`fattn-common.hpp`), with tests. |
| `8e0e0e2ca` | ggml-org/llama.cpp#35708 | `SOFT_MAX` local-memory size fix (`softmax.cpp`), with tests. |
| `74b56480b` | ggml-org/llama.cpp#35253 | Contiguous `CONCAT` along dim 0 packs short rows into one work-group (`concat.cpp`). |
| `899413294` -> `a5fde5ba1` | ggml-org/llama.cpp#35716 | `comm_allreduce_tensor` zeroing added, then reverted. |

---

## 6. Prioritized optimization roadmap (P0-P3)

| Priority | Status | Workstream | Target workloads | Primary bottleneck / risk addressed | Key files |
|---|---|---|---|---|---|
| **P0** | `[DONE]` (Arc 140T validation pending) | Correctness, >4 GiB AOT, SoA safety & graph checks | All `IQ2`/`IQ3` & >4 GiB models | >4 GiB AOT truncation, non-reordered multi-col skips, `GET_ROWS` SoA corruption, `IQ2_XXS` `% 2` slices, `fattn` `K`/`V` mutation, `SET_ROWS`/`device_sched`/`fused_dequant_gemm` graph checks, and per-expert MoE subview reorder corruption followed by first-decode failure; follow-ups in section 5.12 (device-sched decline guard, missing tests) | `CMakeLists.txt`, `mmvq.cpp`, `getrows.cpp`, `vecdotq.hpp`, `dequantize.hpp`, `fattn.cpp`, `set_rows.cpp`, `ggml-sycl.cpp`, `tests/test-backend-ops.cpp` |
| **P1a** | `[PARTIAL]` | `IQ2`/`IQ3` (+ companion/`IQ3_K`/`IQ3_KS`) decode, `Q8_1` & MoE SoA | `N=1..8` dense & MoE | Done: IQ3 MoE SoA, native DP4A build path, `Q8_1` 8-SG work-groups + `inv_d`, per-device `has_fp16` check, IQ2_XS/IQ2_S ILP partials, `reorder_vec_dot_shared_weights` for IQ2/IQ3 (HW validation pending). Reverted (`7559f24e5`): IQ2_S carry-free negation & non-reordered IQ2_XXS `iq_sign_bits()`. Open: DP4A ISA check and A/B, `Q8_1` sibling memoization, SLM codebook caching, `Q2_K`/`Q3_K`/`IQ4_*`/`IQ1_*` SoA reorder, byte-wise SoA loads, `shared_activations` (`rows_per_sg=2`), coalesced small-batch MoE + `is_sum`, `IQ3_K`/`IQ3_KS`, NemoChonk `ReLU^2` decode epilogue | `dpct/helper.hpp`, `quantize.hpp`, `vecdotq.hpp`, `mmvq.cpp`, `layout.hpp`, `ggml-sycl.cpp` |
| **P1b** | `[NOT STARTED]` | Quantized KV cache on Arc 140T (`Q8_0`, `Q4_0`, `IQ4_NL`, `BF16`) | Long-context decode & verify (`N=1..8`, `16k..248k` KV) | `arl-h` `Q8_0`/`Q4_0` GQA `VEC` (up to `n_gqa`x KV reads, to be measured) vs `TILE`, `IQ4_NL` & `BF16` FA support, fused `ROPE+VIEW+SET_ROWS` for `Q8_0`/`Q4_0`/`IQ4_NL`/`BF16`, `fattn-vec` 256-thread tuning | `fattn.cpp`, `fattn-tile*`, `fattn-vec.hpp`, `template-instances/*`, `fusion.cpp`, `rope.cpp` |
| **P1c** | `[PARTIAL]` | Unified ESIMD prefill (`IQ2`/`IQ3`/companion) | `N=9..6096` dense & fine-grained MoE | Done: device-sched for all grouped formats (`ne12 >= 64`), dead duplicates removed, coalesced IQ dequant, oneDNN GEMM cache. Open: 10.3x-16.5x `to_fp16_sycl` DDR traffic for dense `N > 64`, `pack_b` (re-implement only after profiling; first rewrite was slower), bounded device-sched rows (`UNBOUNDED`), `is_sum`/GLU/`ReLU^2` epilogues and zeroing kernel, `GPU_SORT` `q.wait()`, `fg_xmxg` `valid_rows` cliff | `fused-gemm-esimd.cpp`, `fused-gemm-device.cpp`, `fused-gemm.cpp`, `ggml-sycl.cpp` |
| **P1d** | `[NOT STARTED]` (new) | Long-context sparse attention (DSA) & oneDNN SDPA | NemoChonk/Contour, DeepSeek-V3.2-style indexer models; `16k..388k` KV prefill & decode | SDPA execute failure retried per call, unbounded shape-exact SDPA cache, NemoChonk missing `n_kv_max` hint, dense FA under top-k mask, full score/mask materialization, FP32 indexer, sparse FA decode-only | `fattn-onednn.cpp`, `fattn.cpp`, `fattn-common.hpp`, `fattn-sparse.cpp`, `lightning-indexer.cpp`, `topk-radix.cpp`, `src/models/nemochonk.cpp` |
| **P2a** | `[NOT STARTED]` (per-kernel GRF attempt reverted) | Per-TU GRF splitting (`128` vs `256`), LSC L2 cache hints & iGPU unified memory | All Arc 140T decode & prefill ops | Global `-doubleGRF` 50% EU occupancy loss, 8 MiB L2 thrashing by weight streams, load-time `set_tensor` SoA reorder (now also hit by the first wide MoE prefill), `cpy_tensor_async`, host-blocking `SET_ROWS` device kernels, graph threshold & `moe_scratch` bounds | `CMakeLists.txt`, `grouped-gemm-core.hpp`, `esimd.hpp`, `ggml-sycl.cpp`, `set_rows.cpp` |
| **P2b** | `[NOT STARTED]` | iGPU fusions, hybrid ops & `lm_head`/Syclonith sampling | Qwen3.5, NemoChonk, MLA, `IQ2_M`/`IQ3_M`/UD | `IQ2`/`IQ3`/mixed `MUL_MAT+GLU` & `ReLU^2`, `ADD+RMS_NORM+MUL`, sibling `QKV` fusion, narrow-norm row packing (re-scoped), GDN chunked prefill, `topk-moe` bias/>512 experts, 248k-vocab GPU sampling & Syclonith confidence | `norm.cpp`, `fusion.cpp`, `dmmv.cpp`, `gated_delta_net.cpp`, `ssm_conv.cpp`, `topk-moe.cpp`, `softmax.cpp`, `common/speculative.cpp` |
| **P3** | `[NOT STARTED]` | Architectural XMX/MMQ breakthroughs | `IQ2_*`, `IQ3_*`, quantized KV | Native Xe-HPG INT8 DPAS (`8x8x32` `s8 x s8 -> s32`) for `Q8_0 x IQ2/IQ3`, subgroup-8 `fattn-dpas`, `arl-h` SG=8 XMX multi-col decode, SYCL `MMQ` accuracy & `IQ2`/`IQ3` tile loaders | `xmx.hpp`, `fused-gemm-esimd.cpp`, `fattn-dpas.cpp`, `esimd.hpp`, `mmq.cpp` |

---

## 7. Actionable execution checklist

Status markers follow the legend in section 1. `[DONE]` items stay listed until their Arc 140T validation is recorded.

### Phase 0: Baseline, IGC codegen audit, and P0 hardware verification

1. **Validate the 7 implemented P0 fixes on Arc 140T (`arl-h`)** `[NOT STARTED]` (fixes `[DONE]` in `86cf209f8`, `7a3b19c81`):
   - Build AOT (`-DGGML_SYCL_DEVICE_ARCH=arl-h -DGGML_SYCL_F16=ON`) and run `test-backend-ops` for `MUL_MAT`, `MUL_MAT_ID`, `GET_ROWS` (including `test_get_rows_after_mul_mat` on `IQ2_*`/`IQ3_*` and odd-row `IQ2_XXS`), `SET_ROWS`, and `FLASH_ATTN_EXT`, plus a >4 GiB single-buffer allocation/offset test.
   - Run the `test_mul_mat_id_prefill_decode` regression case (`test-backend-ops.cpp:7253`) for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, and `Q4_K`. It must prefill and then decode with the same expert-weight tensor, preserve CPU-reference parity, and avoid partial expert-slice reorders or the `ggml_sycl_mul_mat_id_needs_sync` assertion. Since `fe63337b6` this case also covers IQ3 MoE SoA decode.
   - On the Arc host, reproduce the reported large-MoE shape with `Contour-C2-Lite-95B-A7B-MTP.gguf`, 512 experts, `-ub 2848`, and a long prompt; check that prompt completion proceeds into generation without the assertion and that subsequent requests still produce correct outputs. The supplied log is one diagnostic run: it reports 42,942 prompt tokens at 124.44 tokens/s before the first-decode crash. This is not a controlled benchmark or post-fix validation result. Since `3cfe36bfb`, non-sum MoE prefill with `ne12 >= 64` tries device-sched first, so also record which path ran (`GGML_SYCL_DEBUG=1` prints `SYCL MoE prefill: upstream device scheduler + grouped ... GEMM active`).
   - Already confirmed by the owner: IQ3 MoE SoA output on a real model (`fe63337b6`), and the `arl-h` AOT build with `GGML_SYCL_NATIVE_DP4A` and the default `GGML_SYCL_AOT_4GB_BUFFERS`.
   - `[NOT STARTED]` Reconcile the `ggml_sycl_mmid_small_batch_limit()` default (`2` in `ggml-sycl.cpp:6011-6018` vs opt-in in `AGENTS.md`) explicitly before benchmarking.
2. **Capture controlled Arc 140T baseline and IGC shader disassembly** `[NOT STARTED]`:
   - Record exact `sycl::architecture`, Linux `xe` vs `i915` driver, Level Zero / oneAPI / oneDNN / oneMKL versions, LPDDR5X/DDR5 speed, CPU `taskset`, and model GGUF tensor-type breakdown (`llama-gguf-hash` / load log).
   - Dump SPIR-V / GenISA (`IGC_ShaderDumpEnable=1`) on `arl-h` to check: (a) whether the `GGML_SYCL_NATIVE_DP4A` builtins lower to hardware `dp4a` (and what the `OFF` build emits), and (b) register counts, spill bytes, and thread occupancy across `mmvq` (including the 4-accumulator IQ dots), `fattn-tile`, `fattn-vec`, `norm`, and `grouped_gemm_esimd` at 128-GRF vs 256-GRF.
   - Run `>= 3` alternating samples across `IQ2_XXS`, `IQ2_XS`, `IQ2_S`/`IQ2_M`, `IQ3_XXS`, `IQ3_S`/`IQ3_M`, and `Q4_K`/`Q5_K` (graphs on/off, `F16` vs `Q8_0` KV cache, `GGML_SYCL_NATIVE_DP4A=ON` vs `OFF`).
3. **[New] Profile long-prompt prefill and attribute the landed experimental commits** `[NOT STARTED]`:
   - Capture per-op device time at about 0k, 20k, and 40k KV on the Contour model (the FA kernel actually used, `LIGHTNING_INDEXER`, `TOP_K`, `TOP_K_MASK`, MoE device-sched vs host path, `pack_b`), graphs on and off, to explain the observed 139.65 -> 124.44 tokens/s decline before choosing P1d work.
   - Count oneDNN SDPA warnings per request. If every FA call warns, apply section 5.11 item 1 before any attention benchmark.
   - Attribute `d8aabaef3`, `6c3522044`, `b111ced48`, `3cfe36bfb`, and `fe63337b6` with A/B runs (one change toggled at a time) so this plan can record measured effects instead of hypotheses.

### Phase 1: Core IQ2/IQ3 decode, quantized KV cache, unified ESIMD prefill, and long-context attention (P1a + P1b + P1c + P1d)

4. **[P1a] Accelerate `Q8_1` activation quantization, `dp4a`, IQ2/IQ3 decode (`N=1..8`), and `IQ3_K`/`IQ3_KS`** `[PARTIAL]`:
   - `[PARTIAL]` `quantize_row_q8_1_sycl` (`quantize.hpp`): 128-work-item multi-subgroup work-groups, `inv_d` (`d8aabaef3`), and per-device `has_fp16` check (`554bb44c4`, also in `convert.cpp`) landed. Remaining: add graph-step `Q8_1` memoization across sibling `MUL_MAT` / `MUL_MAT_ID` nodes sharing `src1`. Keep `sycl::round` (`[RE-SCOPED]`: CUDA also uses `roundf`).
   - `[PARTIAL]` Native DP4A builtins landed (`b111ced48`, `fe63337b6`, `09579b66b`); verify ISA lowering (Phase 0 item 2). In `vecdotq.hpp`: `[DONE]` `IQ2_S` `iq_sign_mask` and `IQ2_XS`/`IQ2_S` ILP partials; `[RE-IMPLEMENT]` `IQ2_S` carry-free negation and non-reordered `IQ2_XXS` `iq_sign_bits` (reverted in `7559f24e5` after TG/PP regression on `IQ2_XXS`/`IQ2_XS`); `[NOT STARTED]` 32/64-bit SoA loads and cooperative SLM codebook caching (`1-8 KiB`) benchmark in `mmvq.cpp`.
   - `[PARTIAL]` SoA reorder coverage: `[DONE]` `IQ3_XXS`/`IQ3_S` MoE (`fe63337b6`). `[NOT STARTED]` `Q2_K`/`Q3_K` MoE, and `IQ4_NL`, `IQ4_XS`, `IQ1_S`, `IQ1_M` in dense and MoE `reorder_qw()`, `opt_for_reorder_id()`, and `ggml_sycl_mul_mat_vec_q_id_reorder()` (plus `GET_ROWS` SoA support for `IQ4_NL`/`IQ4_XS`).
   - `[PARTIAL]` `reorder_vec_dot_shared_weights` (`load()` + `dot()`) landed for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` (pending HW validation); `[NOT STARTED]` `reorder_vec_dot_shared_activations` (`rows_per_sg=2`) and `IQ4_XS`.
   - `[NOT STARTED]` Replace the per-token `GGML_SYCL_MMID_SMALL_BATCH` loop (`ggml-sycl.cpp:6766-6795`) with a single coalesced multi-token small-batch MoE kernel (including `ne12=1..8` `is_sum` down-projection without host sync).
   - `[NOT STARTED]` Add full SYCL backend support for `GGML_TYPE_IQ3_K` and `GGML_TYPE_IQ3_KS` (`dequantize.hpp`, `getrows.cpp`, `vecdotq.hpp` using a 16-byte register-shuffle `iq3nl_values` LUT, `mmvq.cpp`, `layout.hpp`, and `fused-gemm-esimd.cpp`).
   - `[NOT STARTED]` Fold NemoChonk `ReLU^2` (+ clamp) into the MMVQ-id decode store (section 5.12 item 4).
5. **[P1b] Fix quantized KV-cache performance and coverage on Arc 140T** `[NOT STARTED]`:
   - Measure first, then change `fattn.cpp:300-319` so GQA-eligible quantized KV caches (`Q8_0`, `Q4_0`, `IQ4_NL`) on `arl-h` route to GQA-folded `TILE` instead of `VEC` if the measurement confirms redundant KV reads during decode and `N=2..8` verification.
   - Add `GGML_TYPE_IQ4_NL` KV-cache instances and dispatch to `fattn.cpp`, `fattn-common.hpp`, `fattn-tile`, and `fattn-vec` (`template-instances/`), plus `BF16` decode support and `nthreads = 256` tuning in `fattn-vec.hpp` on `arl-h`.
   - Extend fused `ROPE + VIEW + SET_ROWS` (`fusion.cpp:99-193`, `rope.cpp:485-500`) to `Q8_0`, `Q4_0`, `IQ4_NL`, and `BF16` KV destinations via in-register subgroup `amax` quantization after RoPE.
6. **[P1c] Unify IQ2/IQ3 MoE & dense prefill on `fused-gemm-esimd`** `[PARTIAL]`:
   - `[RE-IMPLEMENT]` `pack_b`: the `[BN=32][BK=32]` SLM tile-transpose rewrite (`f8c787456`, `3b5177f0c`) was reverted in `ba1e7ec69` because it was slower on Arc 140T. Profile the `pack_b` share first (Phase 0 item 3); if it is material, try gathering `src1` rows inside the ESIMD GEMM B-load instead of a separate pack pass.
   - `[DONE]` Removed the dead `#define ggml_sycl_upstream_*` duplicate `joint_matrix` instantiations and wired `fg_esimd_remap` into the host-sorted grouped GEMM (`0c5dacdd0`).
   - `[PARTIAL]` `ggml_sycl_mul_mat_id_device_sched_supported()` (`ggml-sycl.cpp:5418-5462`) accepts every grouped format for non-sum `ne12 >= 64` (`3cfe36bfb`). Remaining: evaluate `UNBOUNDED` device scheduling on `arl-h` (removes the `total_rows <= min(n_as, total_rows) * 64` bound), extend to `ne12` between the small-batch limit and 64, and cover `is_sum` so the `GGML_SYCL_MMID_GPU_SORT` `q.wait()` is no longer reached. `IQ3_K`/`IQ3_KS` follow their P1a enablement; `Q2_K`/`Q3_K` first need `ggml_sycl_xmx_gather_type_enabled()` support.
   - `[NOT STARTED]` Fold invalid-route zeroing and `SwiGLU`, `ReLU^2`, and `is_sum` epilogues into `grouped_gemm_esimd_kernel` (and benchmark `GGML_SYCL_MOE_XMXG_IQ3_XXS=1` vs ESIMD on `arl-h`).
   - `[NOT STARTED]` Expose a dense `MUL_MAT` entry point over `fused-gemm-esimd.cpp` (`BN=32` N-tiles) to lift `GGML_SYCL_FG_MAX_N = 64` for all `IQ1..IQ4` and `Q2_K..Q8_0` types without `to_fp16_sycl` expansion.
   - `[DONE]` Coalesced `dequantize_block_iq2_*` / `dequantize_block_iq3_*` with vector stores, popcount signs, and 128-thread work-groups (`6c3522044`). SLM grid caching there is optional and low priority.
7. **[P1d, new] Long-context sparse attention and oneDNN SDPA** `[NOT STARTED]`:
   - Cache oneDNN SDPA execute failures per key or per device and log once (`fattn-onednn.cpp:433-437, 469-474`), then root-cause the `arl-h` execute failure.
   - Bound the SDPA partition cache (LRU) and bucket `seq` to stop per-shape recompiles (`fattn-onednn.cpp:403-430`).
   - Pass `n_kv_max = indexer_top_k` (+ slack) from `src/models/nemochonk.cpp` so `GGML_SYCL_SPARSE_FA=1` can gather the selected KV rows during decode; validate parity, then decide whether sparse FA should become the default.
   - Depending on Phase 0 item 3: fused indexer + per-query top-k, sparse FA for `N=2..8`, block-sparse prefill FA from a tile bitmap, and subgroup-8 XMX for the indexer `Q.K^T` (section 5.11 item 5).
8. **[P0 follow-up] Hardening and tests** `[NOT STARTED]`:
   - Add the device-sched decline debug assertion (section 5.12 item 1).
   - Add `TOP_K_MASK`, reordered-IQ3 MoE `is_sum` / per-expert-slice, and graph on/off device-sched cases to `test-backend-ops` (section 5.12 item 2).
   - Document `GGML_SYCL_NATIVE_DP4A` in `docs/backend/SYCL.md` (section 5.12 item 3).

### Phase 2: Per-TU GRF splitting, LSC L2 hints, fusions, and Syclonith/sampling (P2a + P2b)

9. **[P2a] Split AOT GRF targets, protect the 8 MiB L2 cache, and streamline unified memory / graphs** `[NOT STARTED]`:
   - Split `CMakeLists.txt` into `ggml-sycl-grf256` (XMX/ESIMD/FA-tile TUs with `-doubleGRF`) and `ggml-sycl-grf128` (decode MMVQ/quantize/norm/rope/softmax/GDN/FA-vec TUs at 128-GRF or `-autoGRF`) to restore 1,024-thread EU occupancy on bandwidth-bound kernels. The per-kernel `grf_size` attempt (`1f7c4587f`, reverted in `915eaf820`) stays `[RE-IMPLEMENT]`.
   - Add ESIMD LSC `cache_hint::streaming` on weight loads vs `cache_hint::cached` on `Q8_1`/`packed_b`/GDN states, and audit eventless submissions on in-order Level Zero immediate command lists.
   - Move weight SoA reordering to `set_tensor` upload time (removing lazy reorder temp buffers and TTFT spikes, which the first wide MoE prefill now also triggers), evaluate iGPU zero-copy `buffer_from_host_ptr` / `cpy_tensor_async` (testing Linux `xe` vs `i915` coherency), replace host-blocking `set_rows_sycl_*_host` loops where feasible, raise the `GGML_SYCL_GRAPH_RECORD_THRESHOLD` default (still `1`) to avoid recording 2-chunk prefills, and tighten `moe_scratch` bounds.
10. **[P2b] Add iGPU fusions, tune hybrid ops, and optimize large-vocab sampling** `[NOT STARTED]`:
    - `[RE-SCOPED]` Narrow norms already use one subgroup per row for `ncols < 1024`; only consider multi-row packing per work-group and norm/mul/rope fusion after measuring dispatch cost.
    - Extend dense `MUL_MAT + GLU` (including mixed-type UD Gate/Up pairs), 1-token MoE DPAS `esimd_lowrow` GLU (`dmmv.cpp`), and `moe_relu_sqr` (`ggml-sycl.cpp`) to `IQ2_*`, `IQ3_*`, and `IQ4_*`.
    - Add `ADD + RMS_NORM + MUL`, `RMS_NORM/GLU -> Q8_1`, `RMS_NORM + MUL + ROPE [+ VIEW + SET_ROWS]`, `MUL_MAT_ID + ADD_ID`, and horizontal sibling `Q+K+V` GEMV fusion. The `DnnlGemmWrapper::gemm()` primitive cache is `[DONE]` (`6c3522044`).
    - Implement chunked prefill in `gated_delta_net.cpp`, tune `ssm_conv.cpp` at `N=2..8`, add routing-bias fusion and `> 512` experts to `topk-moe.cpp`, and add multi-WG large-vocab `softmax`/`top-k` plus a 16-byte device-side confidence reduction + device-resident hidden-row handoff (`h_dev`) for `draft-syclonith`. The oneDNN SDPA diagnosis moved to P1d.

### Phase 3: Exploratory XMX / MMQ breakthroughs (P3)

11. **[P3] Prototype and benchmark hardware INT8 DPAS, SG=8 `fattn-dpas`, SG=8 multi-col XMX, and SYCL `MMQ`** `[NOT STARTED]`:
    - Prototype native Xe-HPG `8x8x32` `s8 x s8 -> s32` INT8 DPAS in `xmx.hpp` and `fused-gemm-esimd.cpp` for `Q8_0 x IQ2/IQ3` (verifying `matrix_combinations` / ESIMD `dpas` support and `test-backend-ops` NMSE parity on `arl-h`).
    - Prototype a subgroup-8 `fattn-dpas.cpp` path for `Q4_0`/`Q8_0`/`IQ4_NL` GQA decode (`Q <= 31`) and an `arl-h` subgroup-8 XMX multi-col decode path (`N=2..8`), and compare against fixed SYCL `MMQ` (`IQ2`/`IQ3` tile loaders ported from `ggml-cuda/mmq.cuh`).

---

## 8. Validation and benchmark protocol on Arc 140T

```bash
# 1. Configure and build AOT for Intel Arc 140T (arl-h)
#    GGML_SYCL_NATIVE_DP4A and GGML_SYCL_AOT_4GB_BUFFERS both default to ON for this target.
cmake -S . -B build-sycl \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_DEVICE_ARCH=arl-h \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx

cmake --build build-sycl --target ggml-sycl test-backend-ops llama-bench llama-server -j

# 1b. DP4A A/B build: same flags, native packed integer dot products off
cmake -S . -B build-sycl-nodp4a \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_DEVICE_ARCH=arl-h \
  -DGGML_SYCL_NATIVE_DP4A=OFF \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx

cmake --build build-sycl-nodp4a --target ggml-sycl test-backend-ops llama-bench -j

# 1c. IGC ISA dump for the dp4a / GRF / spill checks (AOT device code is compiled by ocloc at build time)
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=/tmp/igc-arlh \
  cmake --build build-sycl --target ggml-sycl --clean-first -j
grep -l "dp4a" /tmp/igc-arlh/*.asm | head

# 2. Operator correctness & SoA / multi-col / GQA / graph parity
./build-sycl/bin/test-backend-ops -o MUL_MAT
./build-sycl/bin/test-backend-ops -o MUL_MAT_ID
./build-sycl/bin/test-backend-ops -o GET_ROWS
./build-sycl/bin/test-backend-ops -o SET_ROWS
./build-sycl/bin/test-backend-ops -o FLASH_ATTN_EXT
./build-sycl/bin/test-backend-ops -o RMS_NORM
./build-sycl/bin/test-backend-ops -o ROPE
./build-sycl/bin/test-backend-ops -o GATED_DELTA_NET
./build-sycl/bin/test-backend-ops -o SSM_CONV

# 3. Long-context DSA ops (TOP_K_MASK has no test yet, see section 5.12)
./build-sycl/bin/test-backend-ops -o LIGHTNING_INDEXER
./build-sycl/bin/test-backend-ops -o TOP_K
GGML_SYCL_SPARSE_FA=1 ./build-sycl/bin/test-backend-ops -o FLASH_ATTN_EXT

# 4. MoE prefill paths: default device-sched, unbounded device-sched (DEVICE | UNBOUNDED = 3), and graphs off
GGML_SYCL_MMID_SCHED=3 ./build-sycl/bin/test-backend-ops -o MUL_MAT_ID
GGML_SYCL_ENABLE_GRAPH=0 ./build-sycl/bin/test-backend-ops -o MUL_MAT_ID
```

- **Controlled throughput runs**: Same GGUF, prompt, generation length, context/KV type (`F16` and `Q8_0`/`IQ4_NL`), `taskset` CPU affinity, and compiler build; alternate baseline and candidate (`>= 3` runs each) with all `GGML_SYCL_DEBUG` / `FA_DIAG` flags disabled. For DP4A, alternate `build-sycl` and `build-sycl-nodp4a` binaries.
- **Long-run & speculative invariants**: Verify graph on/off output parity across changing prompt lengths, context growth, and multi-request slot reuse while confirming `accept_without_rows=0`, `accept_overflow=0`, and `verify_calls` matching draft cycles under `--spec-type draft-syclonith`.
- **Long-context DSA runs (Contour / NemoChonk)**: record per-op device time at about 0k, 20k, and 40k KV, which FA kernel ran, and the number of oneDNN SDPA warnings per request. Treat prompt tokens/s from a single server log as diagnostic only.
