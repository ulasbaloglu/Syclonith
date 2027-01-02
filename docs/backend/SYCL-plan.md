# SYCL backend optimization plan - Intel Arc 140T (`arl-h`)

## 1. Problem statement and engineering approach

Assess and optimize the SYCL backend (`ggml/src/ggml-sycl/`) for the **Intel Arc 140T** integrated GPU (`arl-h`, Arrow Lake-H, Xe-LPG+ / Gen12.74) with emphasis on:

- **Single-token decode (`N=1`) and speculative verification (`N=2..8`) throughput**, prioritizing `IQ2` (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`) and `IQ3` (`IQ3_XXS`, `IQ3_S`, `IQ3_M`, `IQ3_KS`, `IQ3_K`) alongside their real-world companion quantizations (`IQ4_XS`, `IQ4_NL`, `IQ1_S`, `IQ1_M`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`);
- **Quantized KV-cache throughput and memory efficiency (`Q8_0`, `Q4_0`, `IQ4_NL`, `BF16` alongside `F16`)**, which directly bounds long-context (`16k..248k`) capacity and attention bandwidth on shared system RAM;
- **Prompt/prefill throughput (`N > 8`)** across dense, fine-grained MoE (128-512 experts) and hybrid architectures (Qwen3.5 Gated DeltaNet + MoE, NemoChonk / Cascade `ReLU^2` + SSM, MLA `576/512`). Measure FP16 expansion and host synchronization costs separately;
- **Correctness, >4 GiB AOT addressing, SoA tied-embedding/alignment safety, SYCL command-graph compatibility and replay stability, and safe fallbacks.**

**Start with the runtime (sections 5.9 and 8).** For each IQ2/IQ3 workload, first establish which layout and kernels ran, how many steps actually replayed, where the host waited and which allocations overlapped. Use that evidence to choose between reducing submission overhead, freeing shared RAM and tuning a kernel. Report cold load, first token, steady decode and verification separately.

### Architectural guardrails (`AGENTS.md`)

- Source-anchored first, then hardware-validated on Arc 140T (`arl-h`): static inspection guides hypotheses, never performance claims.
- Keep generic GGML/SYCL backend work strictly separated from the `draft-syclonith` controller and model adapters (`qwen35moe_mtp`), and do **not** modify built-in `draft-mtp`.
- Never allow SYCL command-graph recording to capture an operation that performs a blocking host wait or host-side routing loop.
- Land changes as small, reviewable patches (one bug fix, one host-wait removal, or one kernel/dispatch change per measured commit), verified with `test-backend-ops` parity and controlled `>= 3`-sample alternating benchmarks.
- Use the four external snapshots as design references, not evidence of performance on `arl-h`. Paths prefixed by `b-line-main/` (B-Line, Apache-2.0), `engine/` (Strata, no root license found), `ik_llama.cpp-main/` (MIT) and `intel-arc-inference-server-main/` (AGPL-3.0) are relative to the reference collection, not Syclonith dependencies. Other backend filenames are relative to `ggml/src/ggml-sycl/`.
- Check file-level licenses, copyright and notice obligations before any reuse. Do not copy or translate the AGPL or unlicensed implementations into this MIT tree. A vendored license does not cover the parent project. Retune for shared DRAM, subgroup-8 XMX and 1D loads; do not inherit discrete-GPU budgets, driver workarounds or CUDA synchronization assumptions.

### Status legend and implementation dashboard (re-audited at `f8875c3ca`)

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
| P0-1 AOT >4 GiB buffers (`GGML_SYCL_AOT_4GB_BUFFERS`) | `[DONE]` | `86cf209f8`; `ggml/src/ggml-sycl/CMakeLists.txt:263-268` | Confirm the effective device-link flags and test offsets in a single allocation above 4 GiB. |
| P0-2 MMVQ multi-col column skip + plain IQ2/IQ3_XXS multi-col | `[DONE]` | `86cf209f8`; `mmvq.cpp` | Check `N=3` and `N=9` separately. The latter is a boundary control, not proof of MMVQ dispatch. |
| P0-3 `GET_ROWS` SoA readers for IQ2/IQ3 | `[DONE]` | `86cf209f8`; `getrows.cpp` | Select the composed `ADD` case and verify the weight actually reordered (section 8). |
| P0-4 IQ2_XXS 2-byte slice alignment | `[DONE]` | `86cf209f8`; same guard extended to IQ3 MoE SoA in `fe63337b6` | Odd-row `GET_ROWS` and MoE cases on `arl-h`. |
| P0-5 FA non-mutating `K`/`V` view | `[DONE]` | `86cf209f8`; `fattn.cpp` (`ggml_sycl_fattn_normalized_view`) | `test-backend-ops -o FLASH_ATTN_EXT` on `arl-h`. |
| P0-6 Graph-compatibility checks | `[DONE]` | `86cf209f8`; scope widened by `3cfe36bfb` | Check the whole split, including async allocation, actual MoE path and all host waits. Operator eligibility does not imply replay. |
| P0-7 Per-expert reorder isolation (`GGML_ASSERT(needs_sync)` crash) | `[DONE]` | `7a3b19c81`; `test_mul_mat_id_prefill_decode` | Re-run the Contour 42,942-token reproduction on `arl-h`. |
| IQ3_XXS / IQ3_S MoE SoA reorder | `[DONE]` `HW-checked` | `fe63337b6`; `ggml-sycl.cpp:5229-5236, 5327-5358` | Output checked on a real model by the owner. Run `test-backend-ops -o MUL_MAT_ID`. |
| Device-scheduled grouped ESIMD MoE prefill for all grouped formats | `[PARTIAL]` | `3cfe36bfb`; `ggml-sycl.cpp:5418-5462, 6797-6833` | `ne12 >= 64` only; row bound unless `GGML_SYCL_MMID_SCHED` includes `UNBOUNDED` (value `2`, e.g. `GGML_SYCL_MMID_SCHED=3`); no `is_sum` / GLU / `ReLU^2` epilogues; separate zeroing kernel (section 5.7). |
| Remove dead `fused-gemm-device.cpp` duplicates; `fg_esimd_remap` in host-sorted grouped GEMM | `[DONE]` | `0c5dacdd0` | Test parity only. |
| `pack_b` SLM tile-transpose rewrite | `[RE-IMPLEMENT]` | `f8c787456`, `3b5177f0c`; reverted in `ba1e7ec69` | Reverted because it was slower on Arc 140T (owner report, no numbers). Profile the `pack_b` share first (section 5.7). |
| `Q8_1` activation quantization | `[PARTIAL]` | `d8aabaef3`, `554bb44c4`; `quantize.hpp:27-52, 126-150`, `common.hpp` | 8-subgroup work-groups, `inv_d`, and per-device cached `has_fp16` check landed. Remaining: sibling memoization (section 5.3; keeping `sycl::round`). |
| Coalesced IQ2/IQ3 `to_fp16` dequantization | `[DONE]` | `6c3522044`, `554bb44c4`; `dequantize.hpp:1398-1421`, `convert.cpp:349-370` | Per-device `has_fp16` check landed. The `to_fp16` + GEMM DDR amplification itself remains (section 5.7). |
| oneDNN GEMM primitive cache | `[DONE]` | `6c3522044`; `gemm.hpp:46-116`, `common.hpp:578-642` | 512-entry cap, cleared wholesale on a miss when full. |
| oneDNN SDPA execute-failure cache & skip staging | `[DONE]` | `554bb44c4`; `fattn-onednn.cpp:281-330, 451-465` | Looks up cache before `Q`/`K`/`V` staging and caches `E.ok = false` on execute failure (logs once). Root-causing `arl-h` execute failure and bounding/bucketing cache remain open (section 5.11). |
| Device-sched decline `GGML_ABORT` guard | `[DONE]` | `554bb44c4`; `ggml-sycl.cpp:6835-6836` | Fails loudly if `ggml_sycl_grouped_dequant_gemm_device()` declines an admitted node (section 5.12). |
| Native packed DP4A (`GGML_SYCL_NATIVE_DP4A`) | `[PARTIAL]` | `b111ced48`, `fe63337b6`, `09579b66b` | Builds on `arl-h` (owner-confirmed). Check IGC ISA and run an ON/OFF A/B (section 5.2). |
| IQ dot micro-kernels (4 accumulators, IQ2_XS/IQ2_S partials, IQ2_S sign mask) | `[PARTIAL]` | `b111ced48`; `554bb44c4` reverted in `7559f24e5` | `IQ2_S` carry-free negation and non-reordered `IQ2_XXS` `iq_sign_bits()` were **reverted** (`7559f24e5`): regressed TG and PP on `IQ2_XXS`/`IQ2_XS` models (`Q5_K` unaffected; owner-confirmed fixed after revert). Byte-wise SoA loads remain open (section 5.4). |
| IQ2/IQ3 shared-weight MMVQ (`N=2..8`) | `[PARTIAL]` | `f8875c3ca`; `vecdotq.hpp:391-409`, `mmvq.cpp:193-225` | `load`/`dot` landed for reordered weights. Ordinary IQ2 buffers lack the metadata needed to select them; check IQ3 separately (section 5.5). |
| Command-graph reuse and retirement | `[PARTIAL]` | `common.hpp:700-730`, `ggml-sycl.cpp:9426-9428, 9954-10070` | Warmup, update and age-based eviction exist. Measure actual reuse, setup scans, retirement waits and retained bytes across keys. |
| Uploads and scheduler inputs | `[PARTIAL]` | `ggml-sycl.cpp:936-996, 8764-8804, 11237-11260` | Pinned upload slots and individual async transfers exist. The scheduler's batched input hook is not registered for SYCL. |
| Per-kernel GRF selection | `[RE-IMPLEMENT]` | `1f7c4587f`; reverted in `915eaf820` | Per-TU CMake split not started (section 5.9). |
| Narrow-row `norm.cpp` work-groups | `[RE-SCOPED]` | `norm.cpp:256-268` | Earlier claim was wrong (section 5.8). |
| Upstream SYCL fixes synced | `[DONE]` | `c2111bc44`, `1e93d7d2b`, `8e0e0e2ca`, `74b56480b` | Section 5.13. |

---

## 2. Target hardware profile and memory roofline: Intel Arc 140T (`arl-h`)

Use this as a sizing model, not a measurement. Record the actual architecture, driver, `device_id`, `max_compute_units`, `local_mem_size`, subgroup sizes and `matrix_combinations` on the test machine.

| Resource / capability | Arc 140T (`intel_gpu_arl_h` / `GPU_FAMILY_IGPU_XE`) | Backend / compiler implication |
|---|---|---|
| Microarchitecture | Xe-LPG+ (Alchemist+ / Gen12.74) | `ggml_sycl_xmx::xehpg` (`arch<8, false>`) in `xmx-compat.hpp:42` |
| Compute topology | 8 Xe-cores, 128 XVEs (16 XVEs/Xe-core) | Measure active subgroups and stalls for each launch shape; output width is not occupancy. |
| Register pressure | Compare 128-GRF and 256-GRF images | `-doubleGRF` can trade residency for fewer spills. Verify actual register use and latency, not a fixed occupancy penalty. |
| Native XMX systolic engines | 128 XMX engines, **subgroup-8** DPAS (`8x8x16` F16 combo 4, `8x8x16` BF16 combo 7, `8x8x32` INT8 `s8/u8 -> s32`) | Subgroup-16 XMX shapes (`8x16x16`, `16x16x16`, `32x64x16`, `32x64x32`) and TF32 XMX are absent; INT8 DPAS is currently unused |
| Hardware 2D block loads | **Not supported** (`block_2d = false`) | `grouped_gemm_xehpg` uses `NW=8`, `MR=16` (`grouped-gemm-core.hpp:35`) with 1D block/dword LSC loads instead of Xe2 2D loads |
| Cache & SLM hierarchy | **64 KiB SLM / Xe-core**; per-Xe-core L1/LSC; **8 MiB shared GPU L2** + SoC fabric | All IQ codebooks (`16 B..8 KiB`) fit comfortably in SLM; activations (`4..32 KiB`) and GDN states fit in the 8 MiB L2 if streaming weights do not thrash it |
| Unified system memory | Example peak for a 128-bit interface: LPDDR5X-8400 ~134.4 GB/s, DDR5-5600/6400 ~90-102 GB/s | CPU, GPU, OS and display compete for bandwidth and capacity. Measure sustainable bandwidth on the target. Never add GPU free memory to host free memory. |
| Current AOT build flags | `GGML_SYCL_WARP_SIZE=16`, `GGML_SYCL_XMX_AOT_SG=8`, `-options '-doubleGRF -cl-intel-greater-than-4GB-buffer-required'`; `GGML_SYCL_NATIVE_DP4A=ON` by default for `arl-h` (`ggml/CMakeLists.txt:264-274`) with `-Xspirv-translator -spirv-ext=+SPV_KHR_integer_dot_product` on the device link (`ggml/src/ggml-sycl/CMakeLists.txt:209-217, 269-278`) | General SYCL kernels run at subgroup 16 while XMX kernels run at subgroup 8; `dpct::dp4a` maps to SPIR-V packed integer dot builtins in device code |

### Shared-memory bandwidth roofline for IQ2 and IQ3 weights

`to_fp16_sycl` + library GEMM reads `B_q` quantized bytes/weight and writes then reads a 2-byte FP16 temporary. The table models `B_q + 4` logical bytes/weight assuming one pass and no cache reuse. The additional **capacity** is 2 bytes/weight while the temporary is live, not 4. Neither quantity is measured DRAM traffic.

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

The last column assumes `2*N/B_q = 700` FLOPs/byte for illustration. It is not a dispatch threshold. Compare fused decode with conversion plus GEMM at the observed rows per expert, including packing, scratch allocation, cache effects and host waits.

---

## 3. Real-world GGUF quantization mix for IQ2 and IQ3 models

An IQ2/IQ3 file label does not identify every layer's path. Record tensor types and active expert counts from the actual GGUF; even one companion operation requiring a host wait can exclude a whole backend split from capture.

### 3.1 `llama-quantize` (`src/llama-quant.cpp:540-946`) and community recipes

| GGUF `ftype` / recipe | Default weight type | `token_embd` default | `attn_v` promotion | `ffn_down` / `ffn_down_exps` promotion | `attn_output` / `attn_qkv` / other |
|---|---|---|---|---|---|
| `IQ2_XXS` / `IQ2_XS` | `IQ2_XXS` / `IQ2_XS` | `Q2_K` | `Q4_K` (`GQA>=4` or `n_expert>=4`), `Q8_0` (`n_expert==8`), else `Q2_K` | First 1/8 layers -> `Q2_K` | `attn_k` -> `Q4_K`, `attn_output` -> `Q5_K` (`n_expert==8`) |
| `IQ2_S` / `IQ2_M` | `IQ2_XS` (`IQ2_S` ftype) / `IQ2_S` (`IQ2_M` ftype) | `IQ3_S` | `Q4_K` (`GQA>=4` or `n_expert>=4`), `Q8_0` (`n_expert==8`), else `IQ3_S` | First 1/8 layers -> `IQ3_S` | `attn_output` -> `IQ3_S` (or `Q5_K` on 8-expert MoE) |
| `IQ3_XXS` | `IQ3_XXS` | `IQ3_S` | `Q4_K` (`GQA>=4`), `Q8_0` (`n_expert==8`), else `IQ3_S` (no imatrix) / `IQ3_XXS` | Without imatrix: `Q4_K` (first 1/8) / `Q3_K` (rest) | `attn_q`, `attn_k` -> `IQ2_S`; `attn_output` -> `IQ3_S` / `Q5_K` |
| `IQ3_S` / `IQ3_M` | `IQ3_S` | `IQ3_S` (or default) | `Q4_K` (`GQA>=4` or `IQ3_M`), `Q8_0` (`n_expert==8`) | `IQ3_M`: `Q4_K` on first 1/8 or `use_more_bits` MoE layers | `IQ3_M`: `attn_output` / `attn_qkv` -> `Q4_K` / `Q5_K` |
| `IQ3_K` / `IQ3_KS` (`ggml.h:433-434`) | `IQ3_K` / `IQ3_KS` | Mixed `IQ3_K` / `Q4_K` / `Q6_K` | Mixed `Q4_K` / `IQ4_XS` | Mixed `IQ3_K` / `Q4_K` | No dedicated SYCL readers found. Verify placement; do not assume automatic CPU fallback. |
| Unsloth UD / Bartowski imatrix | `IQ2_*` / `IQ3_*` | `Q4_K` / `Q6_K` / `IQ4_XS` | `Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS` | Frequently `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q3_K`, `Q4_K`, `Q6_K` | Untied `output.weight` (`lm_head`) often `Q6_K`, `Q5_K`, `IQ4_XS`, or `IQ3_S`; asymmetric Gate vs Up types; occasional `IQ1_M` cold experts |

Include the output projection (`src/llama-quant.cpp:748-750, 909-946`, `--output-tensor-type`). For `vocab = 248,320` and `K = 2,048` it contains 508.6M weights. Count target and draft calls separately, including skipped drafts and any full-logit readback, rather than assigning a fixed percentage of traffic to the head.

---

## 4. Current coverage matrix on Arc 140T (`arl-h`)

| Workload / path | `IQ2_XXS` / `IQ2_XS` / `IQ2_S` | `IQ3_XXS` | `IQ3_S` | `IQ3_K` / `IQ3_KS` | Companion (`Q2_K`, `Q3_K`, `IQ4_NL`, `IQ4_XS`) | Key source location |
|---|---|---|---|---|---|---|
| `Q8_1` Activation Quantization | `[PARTIAL]` `WG=128` (8 SG), `inv_d` (`d8aabaef3`), and cached `has_fp16` (`554bb44c4`) landed; no sibling `src1` cache, no on-the-fly SLM chunk quantize, no `SwiGLU/ReLU^2 -> Q8_1` | Same | Same | N/A | Same | `quantize.hpp:27-150`, `ggml-sycl.cpp:3955` |
| Dense SoA `reorder_qw()` | `[PARTIAL]` Layout and readers exist; ordinary buffer init does not create IQ2 `extra` | Eligible 2D weights | Eligible 2D weights | Unsupported | `Q2_K`/`Q3_K` supported; `IQ4_NL`/`IQ4_XS` not wired | `ggml-sycl.cpp:884-915, 5266-5302, 5380-5411` |
| Dense MMVQ (`N=1..8`) | Plain multi-column path; `shared_weights=true` applies only to reordered dispatch, not plain | Plain or reordered; shared weights for reordered `N=2..8` | Same as `IQ3_XXS` | Unsupported | `Q2_K`/`Q3_K` reordered (`shared_weights=false`); `IQ4_NL`/`IQ4_XS` plain | `mmvq.cpp:122-240, 2567-2620`, `vecdotq.hpp:391-409` |
| MLA batched `MUL_MAT` (`wk_b`/`wv_b`, `ne[2]=n_head`) | `[NOT STARTED]` Profile head-wise submissions on the generic quantized path | Same | Same | Unsupported | Distinguish batched F16 and strided GEMV shortcuts from the generic loop | `ggml-sycl.cpp:3997-4055, 5281-5288, 5609-5645`, `src/models/deepseek32.cpp:627-654` |
| Dense `MUL_MAT + GLU` Fusion | **Not supported** (plain or reorder) | **Not supported** | **Not supported** | Unsupported | `IQ4_XS` plain (+ `Q5_K` mix) & `Q2_K`/`Q3_K` 1-col ESIMD only | `fusion.cpp:9-79`, `mmvq.cpp:3649-3695` |
| Dense Fused GEMM (`N=9..64`) | `joint_matrix` (`fg_soa` + `fg_stage_a`, `FG_KSPLIT=4`, global grids, SLM `tile_a` + `tile_c`) | Same | Same | Unsupported | `IQ4_NL`/`IQ4_XS` plain `fg_stage_a`; `Q2_K`/`Q3_K` **excluded** (`fg_plain_ok=false`) | `fused-gemm.cpp:989-1215, 1363-1400` |
| Dense prefill (`N > 64`) | Library fallback can materialize FP16 weights; coalesced IQ stores and oneDNN matmul cache landed (`6c3522044`); `MMQ` off | Same | Same | Unsupported | Measure actual conversion, library and scratch costs; see section 2 | `ggml-sycl.cpp:3448-3490, 4509-4514`, `dequantize.hpp:1398-1760`, `gemm.hpp:46-116` |
| MoE decode (`ne12=1`) | Plain MMVQ-id when `extra` is absent; reordered reader exists | `[DONE]` `HW-checked` IQ3 MoE output (`fe63337b6`) | `[DONE]` SoA MMVQ-id reader | Unsupported | Plain MMVQ for `Q2_K`, `Q3_K`, `IQ4_NL`, `IQ4_XS` | `ggml-sycl.cpp:5327-5358, 6086-6141`, `mmvq.cpp:3394-3463` |
| MoE small-batch verify (`ne12=2..8`) | `[PARTIAL]` Eligible non-sum slices use per-token quantize + GEMV through the configured limit (default `2`, not `8`) | Same | Same | Unsupported | Same | `ggml-sycl.cpp:6011-6064, 6766-6795` |
| MoE low-row / `SwiGLU` / `is_sum` (`ne12=1..8`) | Low-row GLU limited to `Q4_K`/`Q5_K`. `is_sum` takes host scheduling: offset readback or host IDs | Same | Same | Unsupported | Same | `ggml-sycl.cpp:6022, 6464-6476, 6854-6863, 7326` |
| MoE prefill `fg_xmxg` | Not supported | `GGML_SYCL_MOE_XMXG_IQ3_XXS=1` opts in. Check actual grouped GEMM, `ReLU^2` and sum dispatch; eligible non-sum device scheduling runs first. | Not supported | Unsupported | Not wired for these companion types | `fused-gemm.cpp:1533-1560, 3346-3390`, `CMakeLists.txt:324-338` |
| MoE Device-Sched ESIMD (`NW=8`, `MR=16`, SLM grids) | `[PARTIAL]` Default path for non-sum `ne12 >= 64` when `total_rows <= min(n_as, total_rows) * 64` (`3cfe36bfb`, AoS+SoA); `UNBOUNDED` off by default; separate route-zeroing kernel; no `is_sum`/GLU/`ReLU^2` epilogue; `pack_b` rewrite reverted (slower) | Same | Same | Unsupported | Same for `IQ4_NL`/`IQ4_XS`/`IQ1_*`/`Q8_0`/`Q4_K..Q6_K`; `Q2_K`/`Q3_K` excluded by `ggml_sycl_xmx_gather_type_enabled()` | `fused-gemm-device.cpp:953-1167`, `fused-gemm-esimd.cpp`, `ggml-sycl.cpp:5418-5462, 6797-6833` |
| MoE host scheduling (non-fused fallback) | Host-visible boundaries or IDs before grouped or per-expert dispatch; not capturable | XMXG opt-in can change the subsequent GEMM, not remove this wait | Same as IQ2 | Unsupported | Same as IQ2 | `ggml-sycl.cpp:6464-6476, 6847-6863, 7050-7133` |
| Flash Attention and quantized KV | `[PARTIAL]` SDPA failure cache landed. Eligible `Q8_0`/`Q4_0` KV decode at `N=1..2` prefers VEC on `arl-h`; check F16 scratch reservations even for VEC. SG8 DPAS and native IQ4_NL VEC/TILE remain open. | Same | Same | Same | Same | `fattn.cpp:284-319, 514-557`, `fattn-dpas.cpp:8-31`, `fattn-onednn.cpp:296-330, 451-465` |
| Long-context DSA attention (NemoChonk/Contour, DeepSeek-V3.2-style indexer) | `[NOT STARTED]` Type-independent: FP32-FMA lightning indexer writes full `[n_kv x n_tokens]` F32 scores; `TOP_K` + full F16 `TOP_K_MASK`; FA runs dense over the full KV (mask scan trims only the tail); sparse FA is opt-in, decode-only, and needs an `n_kv_max` hint that NemoChonk does not set | Same | Same | Same | Same | `lightning-indexer.cpp:49-216`, `fattn-common.hpp:619-674`, `fattn-sparse.cpp:127-170`, `src/models/nemochonk.cpp:336-391` |

---

## 5. Source findings and proposed optimization experiments

### 5.1 Completed P0 correctness, >4 GiB AOT, SoA safety, and graph-check fixes `[DONE]` (Arc 140T validation pending)

Seven P0 defects identified during source audit and live Arc 140T testing (`Contour-C2-Lite-95B-A7B-MTP.gguf` 42,942-token prompt run) have been patched in the tree (`86cf209f8`, `7a3b19c81`) and must be validated first on Arc 140T hardware:

1. `[DONE]` **`spir64_gen` AOT addressing**: `GGML_SYCL_AOT_4GB_BUFFERS=ON` adds `-cl-intel-greater-than-4GB-buffer-required` inside `ocloc -options` (`ggml/src/ggml-sycl/CMakeLists.txt:263-268`). This does not raise a runtime allocation limit or prove offsets above 4 GiB work.
2. `[DONE]` **Non-reordered multi-column `MMVQ` column-skipping bug & missing `IQ2_*`/`IQ3_XXS` multi-col kernels (`mmvq.cpp:2495-2725`)**: `else if (i == 0 || src1_ncols == 1)` silently left columns `1..src1_ncols-1` unwritten whenever `reordered == false` and `src1_ncols > 1` on `IQ2_*` (and whenever `src1_ncols > 8` across `Q4_0..NVFP4`). Removed the broken `else if` guard across all types and wired `launch_mul_mat_vec_q` (`ncols_dst = 2..8`) for non-reordered `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, and `IQ3_XXS`.
3. `[DONE]` **Tied-embedding `GET_ROWS` corruption after SoA reorder (`getrows.cpp:512-580`, `dequantize.hpp`, `convert.cpp`)**: Wired `src0_reordered` branches in `ggml_sycl_op_get_rows()` for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` via `get_rows_sycl_reorder_k<3, 32, 1>`.
4. `[DONE]` **Odd-block `IQ2_XXS` 2-byte slice alignment**: Reordered readers use 16-bit pairs for packed metadata (`vecdotq.hpp:2041-2065`, `dequantize.hpp:1570-1583`). The `sizeof(ggml_half)` guard also covers IQ3 MoE SoA (`fe63337b6`, `ggml-sycl.cpp:5346-5353`). Prove reordered dispatch before crediting the odd-row test.
5. `[DONE]` **In-place `K->ne` / `V->ne` graph-tensor mutation in Flash Attention (`fattn.cpp:321-525`)**: Replaced in-place `K->ne[0]`, `K->ne[2]`, `V->ne[0]`, `V->ne[2]` mutation with stack-local `ggml_sycl_fattn_normalized_view` descriptors (preserving `V->view_src == K` aliasing) across `ggml_sycl_flash_attn_ext`, `supported`, `needs_sync`, `uses_onednn`, and `fattn_get_extra`.
6. `[DONE]` **Command-graph checks** (`ggml-sycl.cpp:9773-9805, 9815-9927`): distinguish fused dequant GEMM from oneDNN, check device-scheduled `MUL_MAT_ID` without reordering in preflight, and exclude host-blocking `SET_ROWS` destinations (`set_rows.cpp:555-576`). The device route still depends on async allocation and shape checks. Keep MKL FA and host-dependent fallbacks outside recording.
7. `[DONE]` **Per-expert fallback layout isolation (`7a3b19c81`)**: A 2D slice receiving `9..64` rows could reorder only that slice yet mark the entire tensor reordered, leaving the other slices in the original layout. Decode could then hit `GGML_ASSERT(ggml_sycl_mul_mat_id_needs_sync(dst))`. Dense reorder now requires the owning `MUL_MAT`, the fallback isolates `src0_row.extra`, and MMVQ-id has IQ3 readers (`ggml-sycl.cpp:5281-5302, 5380-5395, 6870-6881, 7129-7133`, `mmvq.cpp:3394-3463`). The Contour log shows the assertion, not which dispatch ran. Reproduce both the fallback and the newer eligible device path; a successful run that bypasses the fallback cannot validate the fix.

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
- `[NOT STARTED]` **Missing graph-level `Q8_1` memoization, on-the-fly SLM `Q8_1` chunking, and producer `SwiGLU/ReLU^2 -> Q8_1` fusion**:
  - Count actual Q8_1 launches for sibling Q/K/V or gate/up nodes. Only quantizing paths allocate `src1_ddq` (`ggml-sycl.cpp:3921-3960, 4050-4058, 6086-6107`). Start with adjacent consumers of the same unmodified activation on one queue. Match offset, shape, strides, padding and plain vs SoA layout; a reused address is not an activation identity. Keep scratch live through the last consumer. Replay must recompute values for each step, not reuse a previous token's bytes.
  - Compare this with quantizing a `K=2048` chunk inside GEMV (`2.25..18 KiB` of Q8_1 at `N=1..8`). The separate launch disappears, but every work-group may repeat the conversion. Measure the extra reads, barriers and occupancy against quantizing once. Preserve GGML's 32-value blocks, rounding, scale and sum, not the reference HIP kernel's 64-value grouping.
  - Fuse `SwiGLU` or `ReLU^2` (+ optional clamp) into the quantizer only if the downstream projection consumes Q8_1 and no output or other consumer needs the F32 tensor. Check the unfused result and intermediate rounding first.

### 5.4 IQ2/IQ3 micro-kernels, Split-K narrow GEMV, SLM caching, `IQ3_K`/`IQ3_KS` gap, and `dequantize.hpp`

- `[NOT STARTED]` **Deterministic Split-K GEMV for narrow-output matrices (`M < 1,024 && K >= 2,048`) in `mmvq.cpp`**:
  - The reordered multi-column grid has `ceil(M / rows_per_sg)` useful subgroups (`mmvq.cpp:122-151`). For `M=512` and one row per subgroup this is 512, not evidence of underfill. Test the narrow GQA, router, MLA and indexer projections that actually select this kernel.
  - Sweep `split_k = 1,2,4,8,16` only where there are enough complete quantization blocks. Charge `4 * split_k * M * N` bytes for F32 partials plus the merge launch. A fixed part order gives repeatability, not necessarily bit equality with the unsplit reduction. Reject a split if end-to-end latency rises.
- `[NOT STARTED]` **Codebook placement**: Compare read-only gathers (`iq3xxs_grid` 1 KiB through `iq2s_grid` 8 KiB) with cooperative SLM staging. Start with high-reuse `IQ2_XS` and `IQ2_S` groups, accounting for activation scratch too. Strata's `STRATA_GRID_SLM=0` default and the two changes reverted together in `7559f24e5` do not isolate the cost of either strategy on Arc 140T.
- `[PARTIAL]` **`vecdotq.hpp` micro-inefficiencies** (`b111ced48` landed the independent `IQ2_XS`/`IQ2_S` partials, `iq_sign_mask()` sign generation for `IQ2_S`, and 4-accumulator `IQ2_XXS`/`IQ3_XXS` dots):
  - `[RE-IMPLEMENT]` IQ2_S byte negation and plain IQ2_XXS sign lookup (`vecdotq.hpp:1600-1603, 1751-1767, 2363-2370`): `554bb44c4` tried packed negation and `iq_sign_bits()` together. `7559f24e5` reverted those changes after the reported IQ2_XXS/IQ2_XS TG and PP regression (`Q5_K` unaffected). Confirm actual layout, inspect IGC ISA and vary only one change per run before retrying.
  - `[NOT STARTED]` Reordered `IQ2_S` and `IQ3_*` still load `qs`/`signs` byte-by-byte instead of 32/64-bit aligned words.
- `[NOT STARTED]` **IQ3_K and IQ3_KS**: check backend admission against real implementation coverage first. `MUL_MAT`/`MUL_MAT_ID` have a broad support predicate, unlike `GET_ROWS` (`ggml-sycl.cpp:10304-10386`). Verify rejection or a correct implementation before timing these formats (`tests/test-backend-ops.cpp:13165-13174`). Compare subgroup lookup of the 16-byte `iq3nl_values` grid with normal loads. Treat ik_llama.cpp's IQ2_K/KS/KL and IQ4_K/KS variants as optional P3 format research, not existing GGUF support.
- `[DONE]` **Coalesced `dequantize_block_iq2_*` / `dequantize_block_iq3_*`** (`6c3522044`, `554bb44c4`; `dequantize.hpp:1398-1760`, `convert.cpp:349-370`): lanes now map as `ib = tid / 4`, `il = tid % 4`, so adjacent lanes write contiguous 8-element vectors (`dequantize_iq_store8()`), signs use `popcount` parity, the launcher packs 4 blocks per 128-thread work-group with `reqd_sub_group_size`, and `has_fp16` is cached per device. Remaining: global grid gathers; the larger cost is the `to_fp16` + GEMM path itself (section 5.7).

### 5.5 Missing SoA reorder coverage, MLA 3D batching, multi-col `shared_weights`, and small-batch MoE coalescing

- `[PARTIAL]` **Dense, MLA 3D (`ne[2] = n_head`), & MoE SoA reorder matrix (`ggml-sycl.cpp:3997-4055, 5204-5358`, `mmvq.cpp:3394-3463`)**:
  - `[PARTIAL]` **Verify IQ2 dispatch before timing it.** The ordinary non-split initializer skips views and allocates `ggml_tensor_extra_gpu` for `IQ3_XXS/S` but not `IQ2_XXS/XS/S` (`ggml-sycl.cpp:884-915`). Dense, expert and fused IQ reorder all return without `extra` (`ggml-sycl.cpp:5299-5302, 5352-5357, 5406-5411`). The default IQ2 switch and compiled readers alone cannot activate SoA here. Trace `extra`, layout and the selected branch for fresh weights, then after prefill, decode and a second request. Report plain results as plain.
  - Before enabling metadata, verify all readers of the same storage, including tied `GET_ROWS`, per-expert slices and wide prefill. Never reorder a partial upload, shared read-only mapping or isolated view in place. Compare the IQ3 per-expert loop with a bounded multi-expert temporary like the Q4_K path (`ggml-sycl.cpp:4878-4929, 5115-5123, 5224-5238`). Reserve before transforming, keep `nb[2]` slices self-contained and publish the flag only for a complete conversion. Compare load plus first-token cost as well as warm decode.
  - `[DONE]` `HW-checked` `IQ3_XXS` and `IQ3_S` MoE SoA (`fe63337b6`): per-expert `reorder_qw_iq3_xxs()` / `reorder_qw_iq3_s()` via `reorder_qw_each_expert()`, `opt_for_reorder_id()` admission with the 2-byte guard, and MoE MMVQ-id cases. Audited consumers of the reordered expert tensor: MMVQ-id decode, small-batch loop, device-sched (`fg_reorder_layout`, `fused-gemm-device.cpp:679-685`), host grouped GEMM (`fg_soa`), `fg_xmxg` IQ3 decode (`fused-gemm.cpp:1534-1567`, same `[qs 96 B][d]` layout as `layout.hpp:262-270`), and the per-expert dense path (MMVQ reorder, fused GEMM SoA, reorder `to_fp16`).
  - `[NOT STARTED]` **MLA `wk_b`/`wv_b` batching.** On the generic path, `ggml_sycl_op_mul_mat` loops over `ne12*ne13`; strided inputs can add a copy and quantization per head. Contiguous inputs and F16 shortcuts differ (`ggml-sycl.cpp:3945-3959, 3997-4055, 5609-5645`). Count submissions by shape before trying a strided head grid. Keep broadcast rules and skip SoA for illegal block widths, e.g. `K=128` for a 256-value block. Compare eager and replay: fewer recorded nodes need not reduce the same amount of host work on replay.
  - `[NOT STARTED]` Companion types `Q2_K` and `Q3_K` have dense reorder, but are **omitted from MoE reorder**.
  - `[NOT STARTED]` Companion types `IQ4_NL`, `IQ4_XS`, `IQ1_S`, and `IQ1_M` already have full SoA stream definitions in `layout.hpp:231-330` and SoA decoders in `fused-gemm-esimd.cpp`, yet are **omitted from both dense and MoE `reorder_qw()`**.
- `[PARTIAL]` **`shared_weights` and `shared_activations` (`rows_per_sg=2`) for IQ2/IQ3 (`vecdotq.hpp:391-409, 1893-2548`, `mmvq.cpp:122-240`)**: `[DONE]` `f8875c3ca` implemented `reorder_vec_dot_shared_weights` (`load()` + `dot()`) for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` so `mul_mat_vec_q_reorder_ncols` (`ncols_dst = 2..8`) unpacks weights and codebook gathers once per K step (preserving `N=1` `operator()` and `IQ2_S` `uchar4` negation unchanged; Arc 140T parity & A/B pending). Implementation note: enabling `has_fusion == true` (`MUL_MAT + GLU` at `mmvq.cpp:205-208`) or `rows_per_sg > 1` (`:181-188`) also requires `load_activations()` + `apply()` on `reorder_vec_dot_q_sycl<IQ2_*/IQ3_*>`. `[NOT STARTED]` `shared_activations` (`rows_per_sg=2`) for IQ2/IQ3 and `IQ4_XS` remain open.
- `[PARTIAL]` **Small-batch MoE** (`ggml-sycl.cpp:6011-6064, 6766-6795`): the existing per-token fused loop avoids host ID readback on eligible non-sum slices. Preserve it as the baseline. `GGML_SYCL_MMID_SMALL_BATCH` defaults to `2` in code despite the opt-in description in `AGENTS.md`; pin it explicitly. `0` disables this loop, not the single-token kernel.
  - `[NOT STARTED]` Measure repeated experts per window, including disjoint, identical, skewed and dropped routes. For `N=2..8` and at most 128 route slots, compare a bounded single-workgroup device plan with the loop. Reuse the scheduler's mapping conventions (`fused-gemm-device.cpp:946-986`); write the plan to stable device storage for later work-groups. Test 1-4 rows per expert block before double buffering. Avoid a host count readback to size the next launch.
  - For `is_sum`, first test device-side multiplication followed by a fixed slot-order reduction, including zero output for dropped routes. Preserve the generic path until execution and graph preflight both exclude host waits for that shape. Only fuse a shared expert if its weighting and rounding are unchanged.

### 5.6 [P1 Priority] Quantized KV-cache cliffs on Arc 140T (`Q8_0`, `Q4_0`, `IQ4_NL`, `BF16`) `[NOT STARTED]`

**Separate stored KV, reserved conversion space and actual conversion traffic.** The allocator calls `ggml_sycl_flash_attn_ext_get_alloc_size` (`ggml-sycl.cpp:1397-1409`). `ggml_sycl_fattn_get_extra` budgets for possible kernels, including F16 staging for non-F16 K/V even when the selected VEC path reads compressed rows (`fattn.cpp:514-557`, `fattn-vec.hpp:593-619`). For separate K and V at 131,072 positions, four KV heads and width 128, two F16 buffers alone are `2 * 131072 * 4 * 128 * 2 = 256 MiB`. This is a sizing example, not per-layer resident memory. Respect V-as-K views and allocator reuse.

1. **Compare complete attention paths.** Eligible quantized `N=1..2` queries on `arl-h` favor VEC over TILE (`fattn.cpp:284-319`). TILE can share work across GQA heads but requests F16 inputs (`fattn-tile.hpp:1096-1111`, `fattn-common.hpp:971-1034`). Include dequantization, partials, merge, actual DRAM bytes and graph eligibility. Neither a GQA ratio nor smaller stored KV predicts latency. Only narrow scratch reservations if every possible fallback still fits.
2. **Format coverage.** `IQ4_NL` lacks native VEC/TILE dispatch; `BF16` is excluded from VEC and oneDNN, not all FA (`fattn.cpp:254-294`, `fattn-onednn.cpp:54-72`). Check actual placement, mask/stride coverage, quality and parity before proposing `IQ4_NL` as a KV baseline. ik_llama.cpp's CUDA `fattn-vec-f32.cu` / `fattn-vec-f16.cu` are format references.
3. **Split-KV.** The non-stream-K launcher already adjusts `parallel_blocks` by wave efficiency. For `n_head_kv=1..4`, compare the current choice with fewer splits and 128 vs 256 threads. Charge the temporary F32 output and `float2` metadata per split, then measure the merge (`fattn-common.hpp:1082-1134, 1193-1210`). Keep ordered online-softmax rescaling, including fully masked rows.
4. **KV writes.** `ROPE + VIEW + SET_ROWS` fusion currently requires F32/F16 destinations (`fusion.cpp:99-193`, `rope.cpp:485-500`). Measure RoPE and scatter separately; `VIEW` is metadata, not a third kernel. Preserve each destination format's rounding and row-index semantics.
5. **P3 head folding.** The existing DPAS path excludes SG8 (`fattn-dpas.cpp:8-31`). Test tiles of up to eight queries sharing a KV head for `N=1..8`, including tails and `576/512` MLA. Keep precision, masks, strides and supported matrix combinations explicit; preserve VEC/TILE and other valid fallbacks.

### 5.7 Prefill fragmentation: `pack_b`, fine-grained MoE cliffs, and dense `N > 64`

1. `[RE-IMPLEMENT]` **`grouped_gemm_pack_b` / `fused_gemm_pack_b` access patterns (`fused-gemm-device.cpp`, `fused-gemm.cpp`)**:
   - Analysis (analytic only): `grouped_gemm_pack_b` indexes `n = idx % Npad`, `kq = idx / Npad`, so adjacent lanes read different token rows (8-byte `float2` per lane), run a 64-bit division per element, and repeat the `tiles[n / BN]` / `src1.map[row]` lookups. Dense `fused_gemm_pack_b` reads contiguously but scatter-writes `packed_b` with an `Npad * V * sizeof(half)` stride.
   - Attempt: `f8c787456` + `3b5177f0c` replaced both pack kernels; `ba1e7ec69` reverted them because the result was **slower on Arc 140T** (owner report, no numbers recorded). The "8x DDR read amplification" figure came from the access pattern and was never confirmed as a prefill bottleneck; the `src1` rows may already be served by L1/L2.
   - Measure `pack_b` time and empty-tile fraction at `-ub 64/512/2048/2848` with 128-512 experts. If material, test the empty-tile change below first. Compare in-kernel B-gather separately against current packing; include repeated map reads and total GEMM time.
2. `[DONE]` **Dead duplicate `joint_matrix` instantiations** (`0c5dacdd0`): the `#define ggml_sycl_upstream_*` duplicates in `fused-gemm-device.cpp` are gone (shared declarations moved to `fused-gemm.hpp`), and the live host-sorted `ggml_sycl_grouped_dequant_gemm` now calls `fg_esimd_remap()`, so the ESIMD grouped kernel also serves that path.
3. `[PARTIAL]` **Opposing MoE shape cliffs and host `q.wait()`**:
   - `[DONE]` `3cfe36bfb` removed the `Q4_K`/`Q5_K`-only gate. The device route still requires non-sum `ne12 >= 64` and compatible type, layout, strides, precision, device and tile shape (`ggml-sycl.cpp:5421-5462`, `fused-gemm-device.cpp:1117-1148`). Test all 13 registered wide cases (`tests/test-backend-ops.cpp:13157-13162`).
   - `[RE-SCOPED]` `GGML_SYCL_MMID_SCHED=1` (default) bounds `R = tokens * top_k` by `64 * min(experts, R)`; `3` adds `UNBOUNDED` and lifts only this test (`common.hpp:84-92`, `fused-gemm.hpp:41-46`). Sweep 2047/2048/2049 tokens for 256 experts, top-8. The host-side grouped and XMXG paths use actual active experts, not this estimate. Record which ran; `is_sum` and other declined cases can still wait for routing (R2).
   - `[NOT STARTED]` **Skip packing unused tiles before another transpose experiment.** For 512 experts, 64 tokens and top-10, `R=640`. The 32-column worst-case schedule reserves `512 + floor((640-512)/32) = 516` tiles (`Npad=16512`). At `K=512`, two-byte operands need 16.125 MiB vs 0.625 MiB for 640 unpadded rows. These are requested sizes, not measured traffic. The scheduler marks unused tiles empty, but packing still writes zeros (`fused-gemm-device.cpp:47-55, 1035-1054, 1083-1107`). Compare skipping entirely empty tiles only after proving **all** consumers skip them. Retain zero padding for partial tiles. Test stale scratch and skewed routing; a skipped write saves no allocation by itself.
   - Both grouped consumers check for empty tiles (`fused-gemm-device.cpp:848-852`, `fused-gemm-esimd.cpp:1277-1293`). ESIMD currently initializes SLM first. Separately test delaying codebook fill until after a work-group-uniform empty-tile check where ESIMD rules permit. Never skip a required collective. Compare `GGML_SYCL_MMID_ESIMD=0/1/2` and verify actual dispatch.
   - `[NOT STARTED]` The device path separately clears skipped routes (`ggml-sycl.cpp:6810-6828`). Do not drop that step unless a replacement writes every skipped output. When the optional IQ3_XXS `ReLU^2` matcher fires, device scheduling bypasses the XMXG epilogue and uses a separate activation pass (`ggml-sycl.cpp:8947-8957, 9149-9170`).
4. **Dense `N=64` cliff, disabled `MMQ`, and oneDNN primitives**:
   - `[NOT STARTED]` Compare a dense ESIMD wrapper tiled at `BN=32` with the current library path at `N=63,64,65` and real prompt sizes. Include repeated weight decode per tile, packing and spill costs; do not just raise `GGML_SYCL_FG_MAX_N`.
   - `[DONE]` `6c3522044`: `DnnlGemmWrapper::gemm()` caches `matmul` primitives per engine, sizes, types, strides and batches (`gemm.hpp:46-116`, `common.hpp:578-642`). On a miss at 512 entries the whole cache is cleared. Measure clear frequency and recurring-shape misses before trying selective eviction. This is not the SDPA cache.
   - `[NOT STARTED]` `ggml_sycl_supports_mmq()` returns `false` for accuracy reasons (`ggml-sycl.cpp:4510-4514`). Qualify IQ tile loaders independently of dispatch.

### 5.8 Missing iGPU bandwidth-saving fusions and micro-kernel sizing (`norm`, `fusion`, `lm_head`, hybrid ops)

1. `[RE-SCOPED]` **Narrow-row norms (`norm.cpp`)**: The earlier claim (512-1,024-thread work-groups with SLM reduction for `ncols == 128/256`) was wrong. For `ncols < 1024`, the norm, RMS-norm, and L2-norm launchers already use one 16-lane subgroup per row with no SLM and no work-group barrier (`norm.cpp:256-268, 349, 394, 442, 487`). Remaining low-priority opportunity: pack several rows per work-group for 16-32-head QK-norm / GDN L2-norm launches, use vector loads, and fuse the norm with the following `MUL`/`ROPE` (item 2). Measure dispatch cost first.
2. `[NOT STARTED]` **Missing operator fusions in `fusion.cpp` and `ggml-sycl.cpp`**:
   - Dense `MUL_MAT + GLU` (`fusion.cpp:9-79`, `mmvq.cpp:3649-3695`) and 1-token MoE DPAS `esimd_lowrow` SwiGLU (`dmmv.cpp:2590-2735`) exclude `IQ2_*` and `IQ3_*` (both homogeneous and mixed-type Gate/Up pairs such as `IQ2_S + IQ3_S` or `IQ3_XXS + Q4_K` in UD GGUFs).
   - `ggml_sycl_match_iq3xxs_moe_relu_sqr()` (`ggml-sycl.cpp:9000-9094`) is hardcoded to `IQ3_XXS`, excluding `IQ2_*`, `IQ3_S`, `IQ3_K/KS`, and `Q4_K` NemoChonk/Cascade models.
   - Missing residual/quantize chains: `ADD + RMS_NORM + MUL` (pre-norm residual, 2x per layer), `RMS_NORM (+ MUL) -> Q8_1` and `GLU/ReLU^2 -> Q8_1` (fusing activation quantization into the producer), standalone `RMS_NORM (+ MUL) + ROPE` (for Q-heads and M-RoPE even when KV write is unfused) plus `RMS_NORM + MUL + ROPE + VIEW + SET_ROWS` (cf. `ggml-cuda.cu:6485-6561` for QK-norm models), `MUL_MAT_ID + ADD_ID` (expert biases), and horizontal **sibling `MUL_MAT` fusion** (`Q + K + V` or narrow GQA `K + V` projections with `512-1,024` rows that underfill 128 XVEs at `N=1..2`).
3. `[NOT STARTED]` **Hybrid/recurrent & MoE routing ops (`gated_delta_net.cpp`, `ssm_conv.cpp`, `topk-moe.cpp`)**:
   - `gated_delta_net.cpp`: SG16 prefill (`:281-375, 426-445`) is restricted to `S_v == 128` with serial per-token recurrence and SLM barriers; generic fallback (`:456-519`) has an explicit `TODO` for chunked prefill, and `N=2..8` speculative verification latency is unprofiled on `arl-h`. Concrete Xe design: **64-token chunks** staged in 64 KiB SLM with intra-chunk `K*K^T` / `Q*K^T` / WY products mapped onto subgroup-8 `8x8x16` BF16/F16 DPAS (optionally splitting F32 `K`/`Q` into BF16 hi+lo pairs for FP32-grade accuracy, reusing the split-BF16 pattern in `ggml_sycl_bf16_hc_dpas_matvec` at `fused-gemm.hpp:72`) while accumulating inter-chunk state and gating decay in FP32, plus dedicated `4/8`-row fast paths for `N=2..8` verification.
   - `ssm_conv.cpp`: Tiled path (`:148-208`) uses fixed `TT=TC=32`, `WG=256`, 4.1 KiB SLM + barrier (underfilled at `N=2..8`).
   - `topk-moe.cpp`: Rejects routing-bias fusion (`:571-572`), supports only power-of-two expert counts up to `512` (`:257-306`), and uses fixed `WARP_SIZE` subgroups.
4. `[NOT STARTED]` **Large-vocabulary (`152k-248k`) `lm_head`, two-stage GPU sampler, and `draft-syclonith` confidence handoff** (the upstream `SOFT_MAX` local-memory fix `8e0e0e2ca` is a correctness fix, not this multi-work-group change):
   - Trace backend sampler attachment, hidden rows, candidate count and actual bytes read back before changing `softmax.cpp`. `draft-syclonith` requests top-10 offload when enabled, retains a CPU fallback and currently transfers paired hidden rows via the host (`common/speculative.cpp:2467-2516, 2746-2774`). Test device-resident handoff behind the execution backend only, with row order, rejection and rollback checks.
   - Compare two-stage block-top-k and ordered merge with the existing chain. Return only a compact confidence result when the caller does not need the distribution. Top two logits alone do not determine a normalized probability. Preserve the reference normalization set, tie order, `p_min`, sampling order and full candidates when `result_q` is requested (`common/speculative.cpp:2986-3038`).

### 5.9 Runtime: command graphs, host waits and shared RAM `[PARTIAL]`

#### R0. Prove which work ran before optimizing it

| Layer | Current behavior at `f8875c3ca` | What to count |
|---|---|---|
| llama.cpp | Small non-pipeline batches can reuse a graph result by token count and presence of outputs, subject to `can_reuse` (`src/llama-context.cpp:2163-2195, 3796-3814`). | `graphs reused` counts reuse here, not SYCL execution. |
| GGML scheduler | Kept split/allocation plans are valid only for matching graph and allocator generation (`ggml/src/ggml-backend.cpp:3877-3902`). | Plan hits, split changes, reallocations and input copies. |
| SYCL backend | The per-context map key is **`cgraph->nodes[0]`** (`ggml-sycl.cpp:9426-9428`, `common.hpp:700-730`). A matching nonzero UID avoids rescanning compatibility and comparing properties. A zero or changed UID triggers checks, not necessarily a new recording (`ggml-sycl.cpp:9705-9739, 9954-9966`). | Per key: compatible vs rejected and reason, eager calls, warmup resets, recordings, successful updates, re-finalizations and evictions. |
| Queue | With threshold 1, a new compatible graph normally runs eagerly once, records and submits on the next unchanged call, then submits the existing executable (`ggml-sycl.cpp:10007-10071`). | Separate the first submission after record/update from subsequent `ext_oneapi_graph` submissions. Check completion at an existing synchronization boundary. |

`[SYCL-GRAPH] graph id ... reused` is printed on the UID fast path, even before the warmup decision. Neither that line nor `warmup complete` proves repeated execution. Use a queue trace or proposed debug-only counters at the actual branches. Reject empty captures and surface asynchronous errors. Strata separates capture checks from completion events (`engine/sycl/src/core/graph.cpp:95-115, 133-155`); do not poll or add a host wait per token.

#### R1. Remove repeated setup and budget graph retention

1. `[NOT STARTED]` **Match scratch to dispatch.** With async offsets enabled, compatible graphs call `ggml_sycl_graph_reserve_moe_scratch` before the unchanged-UID fast path (`ggml-sycl.cpp:9981-10007`). The scan invokes a forward search for separate gate/up pairs, even for potential misses (`ggml-sycl.cpp:7588-7665, 9545-9572`). Execution and admission already check device scheduling first (`ggml-sycl.cpp:7731-7748, 9181-9192, 9847-9884`). Measure scan time, matches, selected route and bytes reserved vs consumed. An eligible Q4_K/Q5_K pair can bypass the fused executor yet still be considered for its scratch. Check for unused reservations or avoidable capture rejection, not a presumed IQ allocation.
2. `[NOT STARTED]` Reuse a side-effect-free path decision and scratch requirements, including "none", **only** for an unchanged graph and layout. Revalidate on zero/changed UID, binding, allocation, precision, fusion or reorder changes. Complete lazy transforms before recording. Preserve the graph-owned buffers required by the async-offset path and the eager fallback for any host-dependent route. Compare matched pairs, non-matches and mixed IQ/K graphs with device scheduling on and off.
3. `[PARTIAL]` **Admission and eviction.** Today `GGML_SYCL_GRAPH_RECORD_THRESHOLD` counts stable calls (default 1); `GGML_SYCL_GRAPH_EVICTION_TIMEOUT` defaults to 10 seconds, with a sweep on lookup every half-timeout (`ggml-sycl.cpp:518-520`, `common.hpp:706-729`). Age is not a byte budget. Compare thresholds 1/2/3 per workload. Admit recurring prefill shapes only if `reuses * (eager cost - replay cost)` exceeds incremental capture, update and eviction costs. Use comparable completed-step timings. Back off temporarily on update churn; allow re-entry after stability returns. Do not permanently ban all `N >= 64` shapes.
4. `[NOT STARTED]` Add an aggregate entry and retained-byte budget alongside age eviction. Protect frequently replayed decode/verify entries; try least-recently-replayed eviction of cold prefills first. `clear()` waits on the queue (`ggml-sycl.cpp:9387-9424`). Measure retirement stalls; defer release until the last consumer completes, destroy the executable before its captured storage, and include pending retirements in the budget. If no safe space is available, run eagerly. Never retry a possibly submitted state update.

**Reference designs:** B-Line records recurring prompt keys and tracks recency across graph types (`b-line-main/src/arch/qwen38/prefill.cpp:1472-1500, 1527-1534`, `b-line-main/src/arch/qwen38/model.cpp:2599-2644`). ik_llama.cpp limits entries and suppresses capture after consecutive updates (`ik_llama.cpp-main/ggml/src/ggml-cuda.cu:5287-5310, 5603-5618`). Compare these policies without importing their thresholds or queue drains. Only if traces show pointer-only churn, test a stable device table for supported copy destinations (`ik_llama.cpp-main/ggml/src/ggml-cuda.cu:5383-5407`). Update it in queue order before use; never ignore pointer changes in the current comparison.

#### R2. Distinguish host dependencies from queue dependencies

| Trace symptom | Existing path | Experiment and hard boundary |
|---|---|---|
| Many small copies before a split | GGML can batch up to 32 contiguous host inputs of at most 64 KiB **each** (`ggml/src/ggml-backend.cpp:2819-2832, 2844-2871, 3502-3505`). SYCL exposes individual async setters, not `ggml_backend_set_tensors_async` (`ggml-sycl.cpp:8764-8804, 11237-11260`). | First measure input count and host time at `N=1,2`. Prototype the existing hook, not a new API. Prevalidate the entire batch, sizes, aliases and USM accessibility in the destination context. Decline before enqueue for unsupported sources. Keep the scheduler's input-lifetime fence. Compare with `ggml/src/ggml-cuda/ggml-cuda.cu:3408-3463`. |
| Host blocks on a stream handoff | SYCL `event_wait` calls `event->wait()`; device `event_synchronize` also waits (`ggml-sycl.cpp:10080-10107, 10914-10923`). Split events depend on the scheduler configuration. | For compatible SYCL queues only, test an enqueued dependency on the consuming queue. Preserve host completion before CPU reads, input overwrite, buffer destruction or unsupported interop. Do not assume this path is hot on single-device decode. |
| Same-device transfer drains queues | `cpy_tensor_async` is unregistered. The synchronous buffer copy waits on queues and on the same-device memcpy (`ggml-sycl.cpp:1144-1186, 10112-10122`). The scheduler can synchronize both sides (`ggml/src/ggml-backend.cpp:3277-3292`). | Prototype the **two-backend** callback (`ggml/src/ggml-backend-impl.h:144`), not the old single-backend helper. Start with proven same-context, in-order, non-overlapping copies with compatible layouts. Order both source production and destination reuse; otherwise keep the synchronous path. |
| A tiny routing copy stalls prefill | The host-scheduled GPU sort reads `4 * (experts + 1)` bytes then waits (2,052 bytes for 512 experts). The legacy route reads IDs. The retained-offset path instead returns a scatter event (`ggml-sycl.cpp:6461-6476, 6854-6863`). | Measure wait frequency and preceding GPU work, not just copy bandwidth. Prefer device consumption of offsets and an ordered reduction (sections 5.5, 5.7). If the host still reads boundaries, keep the wait and reject capture. |

The SYCL host allocator can use ordinary aligned storage or fall back to CPU buffers (`ggml-sycl.cpp:1930-1976`); a host label alone does not establish GPU accessibility. Do not conflate scheduler host-expert ID readback (`ggml/src/ggml-backend.cpp:3158-3206`) with the SYCL sort. Test split/offload separately from fully resident inference.

A second transfer queue is a later experiment: Strata checks the Level Zero adapter, hardware and copy-only queue group and documents a hang on another Arc stack (`engine/sycl/src/core/copy_queue.cpp:76-116`). Require explicit producer/consumer events, demonstrated overlap and an in-order fallback. Keep unsupported cross-queue dependencies and all blocking host waits outside capture.

#### R3. Account for peak live memory, not just GGUF and KV size

Use **one** shared-DRAM budget on the iGPU. Compare device limits (`mem.cpp:246-269`, `common/fit.cpp:110-146`) with Linux `MemAvailable` and cgroup headroom (`src/llama-mmap.cpp:1090-1117`). Use the tighter known constraint for incremental allocations, with a reserve; unknown is not free. Do not add the two reports, count aliased views twice, or subtract resident buffers again from a free-memory reading.

| Lifetime | Account for | First experiment |
|---|---|---|
| Load and first use | Upload staging is lazy **per buffer**, default `4 * 8 MiB = 32 MiB` per initialized ring. Slots wait before reuse; teardown drains them (`ggml-sycl.cpp:560, 799-841, 936-996`). Planar reorder adds a tail buffer and up to 32 MiB of chunk scratch (`ggml-sycl.cpp:4730-4796`). | Sweep `GGML_SYCL_UPLOAD_STAGING_SLOTS=1,2,4`. `0` selects synchronous fallback, not zero-copy. Count rings, slot waits and bytes retained after load. Test sharing or releasing idle rings only after the last upload, including lazy uploads. |
| Graph lifetime | Async-offset separate Q4_K/Q5_K SwiGLU reserves per-field maxima across matches, capped at **1 GiB per graph** (`ggml-sycl.cpp:9465-9469, 9590-9699`). For `R` routes, output width `M` and input width `K`, output plus packed inputs alone request `R * (4*M + 2*K)` bytes: 192 MiB at `R=16384, M=K=2048`, before maps and histograms. | Sum actual capacities across keys, including draft and target contexts. Compare requested, retained and used bytes. Do not multiply per-layer maxima by layer count. |
| Per-operation pool | Device-scheduled grouped GEMM uses pool-backed maps, offsets, tiles and `K * Npad * sizeof(tsb)` packed bytes, not the above graph arena (`fused-gemm-device.cpp:47-55, 1067-1089`). Generic `is_sum` can hold compact output and full route products together (`ggml-sycl.cpp:7029-7049`). | Record padded vs valid rows and peak pool commitment around the scheduling boundary. VMM reserves address space and commits on growth; freeing a slice rewinds usage, not committed capacity. The legacy pool caches buffers (`ggml-sycl.cpp:2119-2165, 2169-2286, 2384-2390`). Never trim memory still captured by an executable. |
| Long-context attention | KV storage, F16 conversion space, split-KV partials, DSA scores/masks and oneDNN partitions have different lifetimes (sections 5.6 and 5.11). | Inspect the allocator high-water mark by context length and active slots. Count **simultaneously live** temporaries, not the sum of separate operator peaks. |

`GGML_SYCL_MEMTRACE` tracks registered allocations, not total system residency (`memtrace.cpp:43-64, 75-114`). Direct host staging and the graph's raw `sycl::malloc_device` calls need separate accounting. Sample before load, after upload, after first prefill, after warm replay, after a long-to-short transition and after teardown. Correlate process RSS, faults, host headroom and device reports; do not sum overlapping counters.

Strata distinguishes integrated memory and sizes automatic prompt chunks separately from requested ones (`engine/sycl/src/core/expert_cache.cpp:67-107`, `engine/sycl/include/strata/core/short_cache.hpp:24-39`). The Arc server tests scratch against the largest simultaneously active prefill rather than total slot capacity (`intel-arc-inference-server-main/tests/runtime/pool_plan_test.cc:1-13`). Apply that bound only if the scheduler guarantees non-overlap. Sweep smaller `-ub` first; do not silently shrink explicit batch, context, KV precision or offload settings.

#### R4. Defer invasive changes until a trace justifies them

- `[RE-SCOPED]` **Memory placement.** `mmap_support` does not imply `buffer_from_host_ptr`; the latter is false and the callback returns null (`ggml-sycl.cpp:10170-10224`). `GGML_SYCL_USM_SYSTEM` defaults off, requires `usm_system_allocations` and an aligned size of at least 4 GiB (`ggml-sycl.cpp:315, 554, 1303-1355`). This is new storage, not mapped GGUF pages. `docs/backend/SYCL.md:841` targets Xe2+ for this option; do not rely on it on `arl-h`. Evaluate explicit host USM (`zeMemAllocHost`) separately from device allocations. Verify context, alignment, coherence, pointer lifetime and driver behavior before claiming zero-copy.
- `[RE-IMPLEMENT]` **GRF isolation.** `1f7c4587f` was reverted by `915eaf820`. The current `spir64_gen` device link carries a common `-doubleGRF` payload (`ggml/src/ggml-sycl/CMakeLists.txt:258-298`). Plain `OBJECT` groups alone do not establish isolation. Test separate device images (`-fsycl-link=image` if supported, or a separately device-linked helper) for high-register GEMM vs decode. Keep addressing and DP4A options consistent; verify GRFs, spills and final ISA per kernel before timing.
- `[NOT STARTED]` Test LSC streaming hints for weights vs cached activations only if counters indicate cache pressure. Test eventless submission only where no dependency, profiling or lifetime tracking consumes the event. Retain the current queue and cache policies as controls.

### 5.10 Architectural synergy: Native Xe-HPG INT8 DPAS (`8x8x32` `s8 x s8 -> s32`) for `IQ2` and `IQ3` `[NOT STARTED]`

Treat Strata's `8x16x32` ESIMD design as a reference, not a validated `8x8x32` kernel. Confirm the signed combination, generated ISA and `NW=8` layout first. Compare the entire path (activation quantization, scales, packing, partials and epilogue) against F16/BF16 XMX and MMVQ. An exact integer dot does not imply identical quantized inputs or F32 output.

- Start with one scale per 32 values, e.g. `IQ3_XXS`. Retain Q8_1 rounding and metadata; Q8_0 is not interchangeable. Test alternating gate/up rows only after unfused parity.
- **Do not collapse two scales into one.** `IQ2_XS` and `IQ2_S` apply different scales to the two 16-value halves (`vecdotq.hpp:2204-2222, 2317-2335`). `IQ3_K` also differs from `IQ3_KS` (`ggml/src/ggml-quants.c:5381-5410, 5613-5631`). Preserve separate partials or keep the existing supported path.
- For the target compiler, test dynamic kernel-argument indexing, runtime division/modulo and gather widths against constant indexing, multidimensional grids and 1D loads. These are portability checks, not universal ESIMD restrictions.

### 5.11 Long-context sparse attention (DSA) and oneDNN SDPA on Arc 140T `[PARTIAL]`

Context: the owner's Contour run (NemoChonk-style hybrid with a lightning indexer, 512 experts, `-ub 2848`, F16 KV, `-c 388064`) reported prompt throughput falling from 139.65 tokens/s after 2,674 tokens to 124.44 tokens/s after 42,942 tokens. This is one diagnostic run, not a benchmark. Hypothesis: attention-side work that grows with `n_kv`. The source facts below are the candidates to profile.

1. `[PARTIAL]` **Selector vs actual execution.** `554bb44c4` caches build/execute failure for a partition key and skips staging on later hits (`fattn-onednn.cpp:296-330, 451-465`). A selected oneDNN node may actually run TILE. Count attempts, failed-key hits, true executions and fallback separately. Diagnose the `arl-h` exception by shape, strides, mask, precision and oneDNN version. Test `GGML_SYCL_FA_ONEDNN=0` as a control, not a fix: MKL may then win and exclude capture (`fattn.cpp:140-212, 475-483`).
2. `[NOT STARTED]` **Bound the process-global partition cache.** The key includes the engine handle, device, heads, exact `q`, `seq`, head width and KV strides. Partition construction runs under the map mutex; execution uses an entry after unlocking. Measure compile time, lock contention, hit rate, negative entries and lifetime across model reloads. Try bounded exact-key retention first. Pin live entries through execution and any graph use; never evict an in-use partition. Only then test padded length buckets with valid backing storage, strides, live lengths and masks. Rounding the key alone is unsafe.
3. `[NOT STARTED]` **Dense attention under a top-k mask.** Above `indexer_top_k`, NemoChonk builds full scores, `TOP_K` and a dense mask (`src/models/nemochonk.cpp:336-391`). For 42,942 keys and 2,848 query tokens, F32 scores and an F16 mask would occupy about 0.49 GB and 0.24 GB respectively. Use actual live/padded dimensions; these are logical sizes, not measured traffic. The optional native FA mask scan trims the tail, not masked interior tiles (`fattn-common.hpp:619-674, 1041-1047`).
4. `[NOT STARTED]` **Qualify NemoChonk for sparse FA.** Unlike `src/models/deepseek4.cpp:759-760` and `src/models/glm5-next.cpp:1132`, the NemoChonk mask path lacks a finite-key bound. Only supply `n_kv_max` if it bounds every mask row including any always-attended keys. `GGML_SYCL_SPARSE_FA=1` also requires single-query, compatible mask and stride conditions and sufficient savings after padding (`fattn-sparse.cpp:127-170`). Count scan, gather and scratch as well as FA; verify dense parity at the boundary. Never truncate a row to fit a bucket.
5. `[NOT STARTED]` **Indexer and selection kernels**: `lightning_indexer_f32_sycl_tiled()` (`lightning-indexer.cpp:49-216`) is FP32 FMA over SLM tiles (8 queries x 64 keys per work-group, fixed `N_HEAD = 4`, `N_EMBD = 128`). Candidates, highest expected value first: (a) fuse indexer + per-query top-k (streaming selection in SLM/registers) so the score matrix is never written; (b) pass selected indices straight to a sparse FA gather instead of a dense F16 mask; (c) block-sparse prefill FA from a per-`(query tile, KV tile)` occupancy bitmap; (d) subgroup-8 XMX F16/BF16 `Q.K^T` for the indexer; (e) sparse FA for `N=2..8` speculative verification.
6. `[NOT STARTED]` **Stable launch bounds with live device lengths.** B-Line buckets a grid bound while kernels consume the actual length (`b-line-main/src/arch/qwen38/model.cpp:2554-2569`). Syclonith already attaches live counts to Qwen4exp scores and top-k (`src/models/qwen4exp.cpp:1359-1375`, `lightning-indexer.cpp:113-123, 377-378`, `topk-radix.cpp:75-81, 534-540`). If KV growth causes recapture, test that pattern before adding a new interface. A live prefix is not `n_kv_max` and cannot represent mask holes. Preserve masks, initialize padded scores to negative infinity and test below, at and above `k` and every bucket edge. Reject if padded work or memory costs more than the captures saved.

### 5.12 [New] Post-landing hardening and test gaps

1. `[DONE]` **Device-sched decline guard (`ggml-sycl.cpp:6835-6836`)**: `554bb44c4` added `GGML_ABORT("device-scheduled grouped GEMM declined an admitted node")` so future predicate drift fails loudly instead of falling through to the host-wait path inside a recorded graph.
2. `[NOT STARTED]` **Additional regression coverage**:
   - No `TOP_K_MASK` test exists, although NemoChonk uses the fused op by default (`LLAMA_NEMOCHONK_FUSED_TOP_K_MASK`).
   - Reordered IQ3 MoE `is_sum` (down-projection) with `GGML_SYCL_MOE_XMXG_IQ3_XXS=1`, and per-expert fallback slices with `ne11 = 1..8` and `9..64` after `fe63337b6`.
   - Device-scheduled IQ MoE prefill with confirmed repeat replay, separate Q4_K/Q5_K pairs that take or bypass graph scratch, and `is_sum` negative controls.
   - Strided and broadcast MLA 3D inputs, alternating slots with dirty scratch and a changed binding at fixed shape (section 8.4).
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

Run R0 first. Rank R1-R3 by the observed critical path; move R3 first if the target workload cannot fit safely. The order below is an experiment order, not a predicted speedup. Keep the current fallback as the control.

| Priority | Status | Workload and decision | Evidence to proceed | Key files |
|---|---|---|---|---|
| **P0** | `[DONE]` in source | Seven fixes in section 5.1 plus the device-scheduler decline guard | Arc 140T validation pending, including >4 GiB offsets and the prefill-to-decode fallback | `ggml-sycl.cpp`, `tests/test-backend-ops.cpp` |
| **P0 / R0** | `[PARTIAL]` | Establish layout, dispatch, capture and completion for IQ2/IQ3; use Q4_K/Q5_K controls | Repeated submissions of an existing executable, not just matching UIDs. Prove both intended and fallback paths. | `ggml-sycl.cpp`, `mmvq.cpp`, `src/llama-context.cpp` |
| **P1 / R1** | `[PARTIAL]` | Reduce setup on stable graphs, then bound changing shapes | Repeated scans, unused scratch or update/eviction cost. Require lower host cost or retained bytes without replay churn. | `common.hpp`, `ggml-sycl.cpp` |
| **P1 / R2** | `[NOT STARTED]` | Batch small inputs; replace only measured host-blocking handoffs | Many eligible copies or waits on the critical path. Require valid input lifetimes and fewer submissions or blocked host intervals. | `ggml/src/ggml-backend.cpp`, `ggml-sycl.cpp` |
| **P1 / R3** | `[NOT STARTED]` | Bound peak RAM across load, prefill, decode and repeated requests | Compare staging, graph, pool and FA peaks. Require a repeatable plateau at fixed context and no loss of configured capacity. | `memtrace.cpp`, `fattn.cpp`, `common/fit.cpp` |
| **P1a** | `[PARTIAL]` | IQ2/IQ3 decode and `N=2..8` verification (sections 5.3-5.5) | Use measured activation reuse, narrow-grid utilization, MLA launch counts and expert overlap to choose the next kernel. | `quantize.hpp`, `vecdotq.hpp`, `mmvq.cpp` |
| **P1b** | `[NOT STARTED]` | Quantized KV, GQA and split-KV (section 5.6) | Include conversion, staging, merge and fallback in the VEC/TILE comparison. | `fattn.cpp`, `fattn-common.hpp`, `rope.cpp` |
| **P1c** | `[PARTIAL]` | Dense and routed prefill (section 5.7) | Measure padded tiles, `is_sum` scratch and routing waits before changing `pack_b` or the `N=64` boundary. | `fused-gemm-device.cpp`, `fused-gemm-esimd.cpp`, `fused-gemm.cpp` |
| **P1d** | `[PARTIAL]` | Long-context DSA and oneDNN SDPA (section 5.11) | Failure caching landed. Attribute real fallback, partition growth and mask cost as KV grows. | `fattn-onednn.cpp`, `fattn-sparse.cpp`, `lightning-indexer.cpp` |
| **P2a / R4** | `[RE-SCOPED]` | Memory placement, GRF isolation, LSC and optional copy queue | Require measured pressure, device capability, stable pointers and generated ISA evidence. | `CMakeLists.txt`, `ggml-sycl.cpp`, `esimd.hpp` |
| **P2b** | `[NOT STARTED]` | Hybrid ops, fusions and sampling (section 5.8) | Verify row ordering, recurrent state, normalization and candidate parity; measure transfers avoided. | `fusion.cpp`, `gated_delta_net.cpp`, `common/speculative.cpp` |
| **P3** | `[NOT STARTED]` | SG8 INT8 DPAS, GQA folding and MMQ (section 5.10) | Check supported shapes, per-format scale granularity and end-to-end accuracy first. | `xmx.hpp`, `fattn-dpas.cpp`, `mmq.cpp` |

---

## 7. Actionable execution checklist

Status markers follow the legend in section 1. `[DONE]` items stay listed until their Arc 140T validation is recorded.

### Phase 0: Baseline, IGC codegen audit, and P0 hardware verification

1. **Validate the 7 implemented P0 fixes on Arc 140T (`arl-h`)** `[NOT STARTED]` (fixes `[DONE]` in `86cf209f8`, `7a3b19c81`):
   - Build AOT and run the section 8.2 selectors, including `ADD` for `test_get_rows_after_mul_mat`, plus a >4 GiB single-buffer allocation/offset test.
   - Run `MUL_MAT_ID_PREFILL_DECODE` on the same expert weights through prefill and decode. Compare the seven registered types with CPU and record actual layout and routing, not just a passing total. See section 8 for selectors and the row-bound control.
   - Reproduce the Contour 42,942-token prompt with `-b 2848 -ub 2848 -c 388064`, F16 K/V, mmap, lazy mode, the same projector and one slot. Check first decode, continuation and a second request. Record actual microbatch sizes, live KV and top-k. The supplied 124.44 tokens/s before the assertion is a diagnostic observation, not a post-fix result. Keep this non-speculative reproduction separate from `draft-syclonith` runs.
   - Already confirmed by the owner: IQ3 MoE SoA output on a real model (`fe63337b6`) and the `arl-h` AOT build with `GGML_SYCL_NATIVE_DP4A`. Neither establishes a performance improvement.
   - `[NOT STARTED]` R0: pin `GGML_SYCL_MMID_SMALL_BATCH=2`, log the actual buffer type and dispatch, then run the replay matrix in section 8. Use `0` and `8` only as separate controls.
2. **Capture controlled Arc 140T baseline and IGC shader disassembly** `[NOT STARTED]`:
   - Record exact `sycl::architecture`, Linux `xe` vs `i915` driver, Level Zero / oneAPI / oneDNN / oneMKL versions, LPDDR5X/DDR5 speed, CPU `taskset`, and model GGUF tensor-type breakdown (`llama-gguf-hash` / load log).
   - Dump SPIR-V / GenISA (`IGC_ShaderDumpEnable=1`) on `arl-h` to check: (a) whether the `GGML_SYCL_NATIVE_DP4A` builtins lower to hardware `dp4a` (and what the `OFF` build emits), and (b) register counts, spill bytes, and thread occupancy across `mmvq` (including the 4-accumulator IQ dots), `fattn-tile`, `fattn-vec`, `norm`, and `grouped_gemm_esimd` at 128-GRF vs 256-GRF.
   - Run `>= 3` alternating samples across `IQ2_XXS`, `IQ2_XS`, `IQ2_S`/`IQ2_M`, `IQ3_XXS`, `IQ3_S`/`IQ3_M`, and `Q4_K`/`Q5_K` (graphs on/off, `F16` vs `Q8_0` KV cache, `GGML_SYCL_NATIVE_DP4A=ON` vs `OFF`).
3. **Profile long-prompt prefill and attribute runtime costs** `[NOT STARTED]`:
   - Capture per-op device time at about 0k, 20k, and 40k KV on the Contour model (the FA kernel actually used, `LIGHTNING_INDEXER`, `TOP_K`, `TOP_K_MASK`, MoE device-sched vs host path, `pack_b`), graphs on and off, to explain the observed 139.65 -> 124.44 tokens/s decline before choosing P1d work.
   - Count oneDNN SDPA warnings per request (`554bb44c4` should now log once per failing shape key instead of every FA call; verify in the server log).
   - Attribute exactly one change per A/B. Do not credit IQ2 shared-weight kernels from `f8875c3ca` without reordered dispatch or infer a kernel speedup from a changed graph admission rate.

### Phase 1: Runtime experiments first, then the measured IQ2/IQ3 bottleneck

- **R1:** Measure stable replay with async offsets enabled. Compare separate Q4_K/Q5_K gates using device scheduling vs fused offsets, plus IQ2/IQ3 negative controls. Test skipping redundant scans before changing cache policy. Then alternate hot `N=1,2` shapes with recurring and one-off prefills and record the break-even point.
- **R2:** Attribute input, backend event, expert-routing and CPU-read waits separately. Try the batch hook before introducing a second queue. Test mixed eligible/ineligible input batches, buffer reuse and producer/consumer ordering.
- **R3:** Compare one-slot load, long-to-short requests, two interleaved slots and unload/reload. Track each allocation class in section 5.9. If RAM is the limit, prioritize the largest overlapping allocation rather than the most frequent kernel.

4. **[P1a] Accelerate `Q8_1` activation quantization, Split-K, MLA 3D batching, IQ2/IQ3 decode (`N=1..8`), and `IQ3_K`/`IQ3_KS`** `[PARTIAL]`:
   - `[PARTIAL]` `quantize_row_q8_1_sycl` (`quantize.hpp`): 128-work-item multi-subgroup work-groups, `inv_d` (`d8aabaef3`), and per-device `has_fp16` check (`554bb44c4`, also in `convert.cpp`) landed. Remaining: add graph-step `Q8_1` memoization across sibling `MUL_MAT` / `MUL_MAT_ID` nodes sharing `src1`, prototype on-the-fly `2,048`-K SLM `Q8_1` chunk quantization inside `M=1..8` GEMV, and fuse `SwiGLU/ReLU^2 -> Q8_1` before `ffn_down` / `ffn_down_exps`. Keep `sycl::round` (`[RE-SCOPED]`: CUDA also uses `roundf`).
   - `[NOT STARTED]` Add deterministic Split-K (`split_k in {2, 4, 8, 16}`, ordered reduction, no FP32 atomics) in `mmvq.cpp` for narrow projections (`M < 1,024 && K >= 2,048`: GQA `K`/`V`, MoE router, MLA `wkv_a_mqa`, NemoChonk `ffn_latent_down` / `indexer.*`).
   - `[PARTIAL]` Verify native DP4A lowering. Keep the `7559f24e5` revert as the baseline. Compare aligned SoA loads and selective `4-8 KiB` SLM codebook caching with actual layout and GRF counts (section 5.4).
   - `[PARTIAL]` SoA reorder & MLA 3D coverage: `[DONE]` `IQ3_XXS`/`IQ3_S` MoE (`fe63337b6`). `[NOT STARTED]` Enable per-head-slice SoA reorder and single 3D-strided (`z = head`) `quantize_row_q8_1` + MMVQ/ESIMD launch for MLA `wk_b`/`wv_b` (`ne[2] = n_head`, `ggml-sycl.cpp:3997-4055, 5285`); wire `Q2_K`/`Q3_K` MoE and `IQ4_NL`, `IQ4_XS`, `IQ1_S`, `IQ1_M` into dense and MoE `reorder_qw()`, `opt_for_reorder_id()`, and `ggml_sycl_mul_mat_vec_q_id_reorder()` (plus `GET_ROWS` SoA support for `IQ4_NL`/`IQ4_XS`).
   - `[PARTIAL]` Verify the IQ2 metadata gate and all consumers before enabling shared-weight dispatch. The `f8875c3ca` helpers are not shared activations; `has_fusion` and `rows_per_sg=2` also need `load_activations()` and `apply()` (`mmvq.cpp:181-208`).
   - `[NOT STARTED]` A/B the distinct-expert plan and ordered `is_sum` combine against the per-token loop, keeping that fallback for unsupported shapes and low reuse.
   - `[NOT STARTED]` Add full SYCL backend support for `GGML_TYPE_IQ3_K` and `GGML_TYPE_IQ3_KS` (`dequantize.hpp`, `getrows.cpp`, `vecdotq.hpp` using a 16-byte register-shuffle `iq3nl_values` LUT, `mmvq.cpp`, `layout.hpp`, and `fused-gemm-esimd.cpp`).
   - `[NOT STARTED]` Fold NemoChonk `ReLU^2` (+ clamp) into the MMVQ-id decode store (section 5.12 item 4).
5. **[P1b] Fix quantized KV-cache performance and coverage on Arc 140T** `[NOT STARTED]`:
   - Compare actual VEC/TILE routes for supported `Q8_0` and `Q4_0` at `N=1,2`, plus `N=3..8` controls. Include the F16 staging budget and conversion time before changing dispatch.
   - Add `GGML_TYPE_IQ4_NL` KV-cache instances and dispatch to `fattn.cpp`, `fattn-common.hpp`, `fattn-tile`, and `fattn-vec` (`template-instances/`, using MIT `ik_llama.cpp` `fattn-vec` as a reference), plus `BF16` decode support, `nthreads = 256` tuning in `fattn-vec.hpp`, and a `parallel_blocks` split-KV occupancy audit (`fattn-common.hpp:1082-1210`) for `n_head_kv = 1..4` long-context decode.
   - Extend fused `ROPE + VIEW + SET_ROWS` only with the destination's actual block quantizer or BF16 conversion; validate strides, indices and separate-op parity.
6. **[P1c] Unify IQ2/IQ3 MoE & dense prefill on `fused-gemm-esimd`** `[PARTIAL]`:
   - `[RE-IMPLEMENT]` Keep the reverted SLM transpose (`ba1e7ec69`, slower on Arc 140T) out of the baseline. If packing is material, count empty tiles, test skipping their writes, then evaluate in-kernel B-gather separately (section 5.7).
   - `[DONE]` Removed the dead `#define ggml_sycl_upstream_*` duplicate `joint_matrix` instantiations and wired `fg_esimd_remap` into the host-sorted grouped GEMM (`0c5dacdd0`).
   - `[PARTIAL]` Check device eligibility (`ggml-sycl.cpp:5421-5462`) and compare bounded vs unbounded scheduling (section 5.7). Assess intermediate batches and device-side `is_sum` independently. Retain the host route for unsupported formats, layouts or sizes; `Q2_K`/`Q3_K` need gather support first.
   - `[NOT STARTED]` Fold invalid-route zeroing and `SwiGLU`, `ReLU^2`, and `is_sum` epilogues into `grouped_gemm_esimd_kernel` (and benchmark `GGML_SYCL_MOE_XMXG_IQ3_XXS=1` vs ESIMD on `arl-h`).
   - `[NOT STARTED]` Expose a dense `MUL_MAT` entry point over `fused-gemm-esimd.cpp` (`BN=32` N-tiles) to lift `GGML_SYCL_FG_MAX_N = 64` for all `IQ1..IQ4` and `Q2_K..Q8_0` types without `to_fp16_sycl` expansion.
   - `[DONE]` Coalesced `dequantize_block_iq2_*` / `dequantize_block_iq3_*` with vector stores, popcount signs, and 128-thread work-groups (`6c3522044`). SLM grid caching there is optional and low priority.
7. **[P1d, new] Long-context sparse attention and oneDNN SDPA** `[PARTIAL]`:
   - `[DONE]` Cached oneDNN SDPA execute failures per key before `Q`/`K`/`V` staging and logged once (`554bb44c4`, `fattn-onednn.cpp:281-330, 451-465`). `[NOT STARTED]` Root-cause the `arl-h` execute failure.
   - `[NOT STARTED]` Test bounded, lifetime-safe exact-key SDPA retention before padded buckets (`fattn-onednn.cpp:296-330`). Include cold compilation, negative entries, multiple contexts and reload.
   - `[NOT STARTED]` Prove the finite-key bound before supplying a NemoChonk `n_kv_max` hint; compare opt-in sparse and dense decode at identical positions.
   - `[NOT STARTED]` Depending on Phase 0 item 3: fused indexer + per-query top-k, sparse FA for `N=2..8`, block-sparse prefill FA from a tile bitmap, and subgroup-8 XMX for the indexer `Q.K^T` (section 5.11 item 5).
8. **[P0 follow-up] Hardening and tests** `[PARTIAL]`:
   - `[DONE]` Added `GGML_ABORT` device-sched decline guard (`554bb44c4`, `ggml-sycl.cpp:6835-6836`).
   - `[NOT STARTED]` Add `TOP_K_MASK`, reordered-IQ3 MoE `is_sum` / per-expert-slice, MLA 3D `ne[2] > 1` `MUL_MAT`, and graph on/off device-sched cases to `test-backend-ops` (section 5.12 item 2).
   - `[NOT STARTED]` Document `GGML_SYCL_NATIVE_DP4A` in `docs/backend/SYCL.md` (section 5.12 item 3).

### Phase 2: Conditional runtime changes, fusions and sampling

9. **[P2a / R4]** `[RE-SCOPED]` Only after R1-R3: test device-link GRF isolation, LSC hints, USM placement, complete-weight upload reorder or a copy-only queue independently. Keep host `SET_ROWS` fallbacks out of capture until device implementations pass parity. Do not change defaults based on isolated kernel times.
10. **[P2b] Add iGPU fusions, chunked DPAS GDN, hybrid ops, and two-stage GPU sampling** `[NOT STARTED]`:
    - `[RE-SCOPED]` Narrow norms already use one subgroup per row for `ncols < 1024`; only consider multi-row packing per work-group and norm/mul/rope fusion after measuring dispatch cost.
    - Extend dense `MUL_MAT + GLU` (including mixed-type UD Gate/Up pairs), 1-token MoE DPAS `esimd_lowrow` GLU (`dmmv.cpp`), and `moe_relu_sqr` (`ggml-sycl.cpp`) to `IQ2_*`, `IQ3_*`, and `IQ4_*`.
    - Add `ADD + RMS_NORM + MUL`, `RMS_NORM/GLU/ReLU^2 -> Q8_1`, standalone `RMS_NORM (+ MUL) + ROPE` plus `RMS_NORM + MUL + ROPE + VIEW + SET_ROWS`, `MUL_MAT_ID + ADD_ID`, and horizontal sibling `Q+K+V` GEMV fusion. The `DnnlGemmWrapper::gemm()` primitive cache is `[DONE]` (`6c3522044`).
    - Evaluate chunked DPAS GDN with FP32 recurrence, short-window `ssm_conv`, routing bias and larger expert counts. For `draft-syclonith`, measure costs of the two-stage sampler and hidden-row handoff separately; keep the reference candidate path when required.

### Phase 3: Exploratory XMX / MMQ breakthroughs (P3)

11. **[P3] Prototype subgroup-8 INT8 DPAS, SG=8 `fattn-dpas` `M=GQA` head-folding, SG=8 multi-col XMX, and SYCL `MMQ`** `[NOT STARTED]`:
    - Qualify subgroup-8 `8x8x32` INT8 DPAS in `xmx.hpp` and `fused-gemm-esimd.cpp` one format at a time. Check the two-scale exceptions in section 5.10 and `test-backend-ops` NMSE before benchmarking.
    - Prototype a subgroup-8 `fattn-dpas.cpp` path packing `GQA` query heads onto `M=8` of `8x8x16` F16/BF16 (and `8x8x32` INT8) DPAS for `Q4_0`/`Q8_0`/`IQ4_NL` GQA and `576/512` MLA decode (`N=1..8`), an `arl-h` subgroup-8 XMX multi-col decode path (`N=2..8`), and compare against fixed SYCL `MMQ` (plus optional `IQ2_K`/`IQ4_K` GGUF format extensions if needed).

---

## 8. Validation and benchmark protocol on Arc 140T

### 8.1 Build and identify the device

Run each block with Bash error checking (`bash -e`) from the repository root on the Rocky Linux Arc host with oneAPI initialized. Use fresh build directories for comparisons. Verify `SYCL0` is the 140T and substitute the listed name below if needed. Set `MODEL` to one local IQ2 or IQ3 GGUF that fits, then repeat with the other family and a Q4_K/Q5_K control.

```bash
configure_arc() {
  cmake -S . -B "$1" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON \
    -DGGML_SYCL_DEVICE_ARCH=arl-h -DGGML_SYCL_AOT_4GB_BUFFERS=ON \
    -DGGML_SYCL_NATIVE_DP4A="$2"
}
configure_arc build-sycl ON
cmake --build build-sycl --target ggml-sycl test-backend-ops llama-bench llama-server -j4
./build-sycl/bin/llama-bench --list-devices

# Optional DP4A control and separate ISA diagnostic. Do not clean the benchmark build.
configure_arc build-sycl-nodp4a OFF
cmake --build build-sycl-nodp4a --target ggml-sycl test-backend-ops llama-bench -j4
configure_arc build-sycl-isa ON
mkdir -p build-sycl-isa/igc
IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$PWD/build-sycl-isa/igc" \
  cmake --build build-sycl-isa --target ggml-sycl -j4
grep -ril 'dp4a' build-sycl-isa/igc | head
```

Inspect the relevant kernel's final ISA, register count and spills. A grep hit, successful build or missing dump is not proof of hardware DP4A. Record compiler, IGC, Level Zero adapter, driver, oneDNN, CMake cache, device capabilities, memory configuration and revision with each run.

### 8.2 Check correctness and dispatch

`test-backend-ops` filters plain op names exactly and applies `-p` to the parameter string (`tests/test-backend-ops.cpp:1181-1197, 1385-1401, 15236-15253`). `test_get_rows_after_mul_mat` returns `ADD` (`tests/test-backend-ops.cpp:2537-2574`); the MoE regression overrides its name (`tests/test-backend-ops.cpp:7253-7283`). Check the selected backend, matching case counts and unsupported/skipped rows. A zero exit with no matching cases is not a pass.

```bash
ops=./build-sycl/bin/test-backend-ops
"$ops" -b SYCL0 -o ADD -p '^type=iq[23]_(xxs|xs|s),n=256,m=(3|16),r=(2|4)$'
"$ops" -b SYCL0 -o MUL_MAT,MUL_MAT_ID -p '^type_a=iq[23]_(xxs|xs|s),'
for graphs in 0 1; do
  for sched in 0 1 3; do
    GGML_SYCL_ENABLE_GRAPH="$graphs" GGML_SYCL_MMID_SCHED="$sched" \
      GGML_SYCL_MMID_SMALL_BATCH=2 "$ops" -b SYCL0 -o MUL_MAT_ID_PREFILL_DECODE
  done
done
"$ops" -b SYCL0 -o MUL_MAT_ID -p '^type_a=(iq1_[sm]|iq2_(xxs|xs|s)|iq3_(xxs|s)|iq4_(nl|xs)|q8_0|q[456]_K),type_b=f32,n_mats=512,n_used=10,.*m=128,n=64,k=512,'
"$ops" -b SYCL0 -o MOE_BLOCK -p 'type_gu=iq2_s,'
"$ops" -b SYCL0 -o GET_ROWS,SET_ROWS,FLASH_ATTN_EXT,RMS_NORM,ROPE,SOFT_MAX
"$ops" -b SYCL0 -o GATED_DELTA_NET,SSM_CONV,LIGHTNING_INDEXER,TOP_K
GGML_SYCL_SPARSE_FA=1 "$ops" -b SYCL0 -o FLASH_ATTN_EXT
```

- Expect six selected IQ tied-weight cases and seven prefill/decode types (`tests/test-backend-ops.cpp:11821-11826, 13150-13162`). The regression routes `130 * 2 = 260` rows to four experts, just above `4 * 64 = 256`. Scheduler `0` disables device scheduling, `1` keeps the bound, `3` permits exceeding it; the last case still needs every other check to pass. Verify the actual path. `MOE_BLOCK` exercises separate projections and summed/non-summed down paths, not every fusion.
- Repeat focused cases with `GGML_SYCL_DEBUG=1` separately. Check the reordered MMVQ messages (`mmvq.cpp:2574, 2633, 2663`), MoE selection and graph scratch messages (`ggml-sycl.cpp:6123-6127, 6830, 9700`). Confirm kernel selection in a trace. An IQ2 flag is not evidence of IQ2 SoA; the dense `GGML_SYCL_IQ2_REORDER_MMVQ` switch also gates other cases (`ggml-sycl.cpp:4558-4575`). Use fresh processes for layout changes.
- These are operator checks, **not** a replay test. Add the missing cases in section 5.12, including Q4_K/Q5_K separate gate/up with and without device scheduling. Verify >4 GiB addressing with known data on both sides of the boundary in a single supported allocation; a large model split across smaller buffers does not exercise it.

### 8.3 Diagnose the runtime separately from timing

Use a fixed model and fresh processes. The following is a diagnostic prompt followed by generation, not a performance result. Use `-v` for `llama-bench`; for the corresponding server run, use `-lv 4` for memory tracing or `-lv 5` for graph rejection reasons (`docs/backend/SYCL.md:822-823, 843-851`).

```bash
GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_GRAPH_RECORD_THRESHOLD=1 \
GGML_SYCL_MMID_SMALL_BATCH=2 GGML_SYCL_MMID_SCHED=1 \
GGML_SYCL_DEBUG=1 GGML_SYCL_MEMTRACE=1 GGML_SYCL_MEMTRACE_STEP=64 \
GGML_SCHED_TRACE_INPUTS=0 GGML_SCHED_TIME=1 GGML_SCHED_TIME_EVERY=16 \
  taskset -c 0-5 ./build-sycl/bin/llama-bench -v -m "$MODEL" -dev SYCL0 \
  -ngl 99 -sm none -t 6 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 \
  -p 0 -n 0 -pg 2048,64 -r 1
```

- `GGML_SCHED_TRACE_INPUTS=0` starts a 30-graph trace at graph zero; **unset** it for timing. `GGML_SCHED_TIME` reports host time, not device execution (`ggml/src/ggml-backend.cpp:2759-2780, 3392-3402`). `GGML_SCHED_BATCH_INPUTS=0/1` is a useful A/B only after a SYCL hook exists.
- For a separate synchronization diagnostic, `LLAMA_UBATCH_TIMING=1` covers batches above 1024 tokens; add `LLAMA_UBATCH_TIMING_SMALL=1` for eligible decoder batches up to eight tokens. This path explicitly synchronizes after launch (`src/llama-context.cpp:2140-2153, 2257-2267`). FA fingerprints and sparse debug readbacks can also wait. Never time throughput with them enabled.
- Collect R0 branch counts and a device timeline in a separate instrumented run. Verify the same inputs produce the same outputs without instrumentation. Align host and device intervals; do not sum overlapping queue durations or label all fence time "dispatch overhead". Compare idle gaps, actual copy bytes, host-blocking time and completed step latency.

### 8.4 Replay and memory acceptance matrix

Use the same long-lived context for each sequence below. Where counter, snapshot or fault-injection support is missing, these are **proposed tests**, not capabilities of the command above.

| Workload | Exercise | Reject if |
|---|---|---|
| Stable steps | Hold shapes and addresses fixed; change token IDs, positions and expert IDs. Repeat each of `N=1,2` beyond warmup. Compare eager, first graph submission and later replays. | No confirmed replay, stale output, non-finite values or a host wait during capture. |
| Shape and binding changes | Alternate `1 -> 2 -> 1`, `63/64/65`, unequal final chunks and growing KV. Move a binding at the same shape; cover UID zero/change, update failure, re-finalization and an incompatible split. | Stale pointers, skipped/double updates, wrong fallback, or an incompatible split recorded. |
| Stateful verification | Restore the same KV, recurrent and sampler state, replay twice, then re-ingest with reused scratch. Interleave two independent slots, include rejection/rollback and compare a greedy continuation. | Output or persistent-state drift beyond the reference tolerance. Require bitwise repeatability for deterministic unchanged paths; use operator-specific NMSE for changed arithmetic. |
| Pressure and retirement | Repeat short -> long -> short requests at fixed capacity, including the Contour case. Cross an idle eviction interval, trigger another lookup, then reload the model. Record resident and retired bytes, slot waits, faults and eviction latency. | Unbounded growth after warmup for the same working set, use of freed scratch, unexplained stalls or a silent reduction in context, precision or offload. |

The interleaving test follows `b-line-main/tools/probe/pf_graphs.cpp:4-13`. Restored state, dirty scratch and profiled-vs-plain controls are inspired by `intel-arc-inference-server-main/tests/runtime/replay_determinism_test.cc:6-34` and `intel-arc-inference-server-main/tests/runtime/profile_capture_test.cc:8-34`. Do not import their hardware-specific counts or timing thresholds.

### 8.5 Clean alternating A/B

Start with a clean shell and the same oneAPI environment. Unset all debug, trace, timing and dump variables from diagnostics. Pin the settings below; change **one** factor at a time. Record each run's graph setting with its JSONL output.

```bash
for graphs in 0 1 0 1 0 1; do
  printf 'GGML_SYCL_ENABLE_GRAPH=%s\n' "$graphs" >&2
  GGML_SYCL_ENABLE_GRAPH="$graphs" GGML_SYCL_GRAPH_RECORD_THRESHOLD=1 \
  GGML_SYCL_USE_ASYNC_MEM_OP=1 GGML_SYCL_MMID_SMALL_BATCH=2 GGML_SYCL_MMID_SCHED=1 \
    taskset -c 0-5 ./build-sycl/bin/llama-bench -m "$MODEL" -dev SYCL0 \
    -ngl 99 -sm none -t 6 -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 \
    -p 2048 -n 128 -r 1 -o jsonl
done
```

- `-p` and `-n` produce **separate** synthetic prompt-processing (PP) and generation (TG) cases, not TG after that prompt. Use a fixed `-d` for a depth comparison or `-p 0 -n 0 -pg 2048,128` for a combined case (`tools/llama-bench/llama-bench.cpp:1355-1359, 1393-1397, 1431-1440, 2447-2486`). Check effective placement, graph support and async allocation in a diagnostic twin; a requested flag need not be active (`ggml-sycl.cpp:711-732`).
- Repeat paired runs for graph thresholds, staging slots, supported Q8_0 KV, or the separate DP4A build, holding all other inputs constant. For graph policy candidates also compare against today's graph-enabled baseline. Use at least three complete alternating samples per configuration. Keep raw samples, median and spread; repeat if the delta is within baseline noise.
- For server behavior, replay identical tokenized prompts and generation lengths with fixed seed/sampler, cache policy, context, slot count and affinity. Measure cold load, time to first token, warm PP/TG, per-token p50/p95 latency, host waits, peak and retained RAM. Use real per-token samples for percentiles. In a separate `--spec-type draft-syclonith --spec-draft-n-max 1` run verify `accept_without_rows=0`, `accept_overflow=0`, verification calls matching draft cycles, acceptance and output parity.
- Promote an experiment only after correctness passes and its target metric improves beyond run-to-run variation without a repeatable regression in tail latency, throughput or the agreed memory budget. If only a microbenchmark wins, retain the existing default.
