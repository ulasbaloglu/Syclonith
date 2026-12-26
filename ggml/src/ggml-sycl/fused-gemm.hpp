#ifndef GGML_SYCL_FUSED_GEMM_HPP
#define GGML_SYCL_FUSED_GEMM_HPP

#include "common.hpp"


// Shape and type gates for the kernels below. Device capability is separate: it needs a queue to ask.
static constexpr int GGML_SYCL_FG_MAX_N = 64; // widest N taken; each shape covers it in BN-wide tiles

// weight formats the fused A stage decodes; K must cover whole stored blocks
constexpr bool ggml_sycl_fused_dequant_gemm_type_ok(ggml_type src0_type, int64_t K) {
    // iq4_nl and q8_0 store 32 values per block; every other format here is a 256-value superblock
    // that the A stage walks in steps of 32, so K must cover whole superblocks.
    if (src0_type == GGML_TYPE_IQ4_NL || src0_type == GGML_TYPE_Q8_0) {
        return K % 32 == 0;
    }
    const bool superblock =
           src0_type == GGML_TYPE_Q4_K ||
           src0_type == GGML_TYPE_Q5_K ||
           src0_type == GGML_TYPE_Q6_K ||
           src0_type == GGML_TYPE_IQ3_S ||
           src0_type == GGML_TYPE_IQ4_XS ||
           src0_type == GGML_TYPE_IQ3_XXS ||
           src0_type == GGML_TYPE_IQ2_XXS ||
           src0_type == GGML_TYPE_IQ2_XS ||
           src0_type == GGML_TYPE_IQ2_S ||
           src0_type == GGML_TYPE_IQ1_S ||
           src0_type == GGML_TYPE_IQ1_M;
    return superblock && QK_K == 256 && K % QK_K == 0;
}

constexpr bool ggml_sycl_fused_dequant_gemm_shape_ok(ggml_type src0_type, int64_t M, int64_t N, int64_t K,
                                                     int64_t ldd) {
    return ggml_sycl_fused_dequant_gemm_type_ok(src0_type, K) && M > 0 && N > 0 && K > 0 &&
           N <= GGML_SYCL_FG_MAX_N &&
           M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX && ldd <= INT32_MAX;
}

// grouped variant: the per-expert fused kernel is only worth it while each expert is narrow,
// so wider average slices are left to the per-expert library GEMM loop
constexpr bool ggml_sycl_grouped_dequant_gemm_shape_ok(ggml_type src0_type, int64_t M, int64_t K,
                                                       int64_t total_rows, int64_t n_active,
                                                       bool unbounded = false) {
    return ggml_sycl_fused_dequant_gemm_shape_ok(src0_type, M, 1, K, M) && total_rows > 0 &&
           total_rows <= INT32_MAX && (unbounded || total_rows <= n_active * GGML_SYCL_FG_MAX_N);
}

// Runtime type gate, kept out of the constexpr predicates above so those stay pure.
inline bool ggml_sycl_xmx_gather_type_enabled(ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_IQ4_NL:  return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ4_NL  ) != 0;
        case GGML_TYPE_IQ3_S:   return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ3_S   ) != 0;
        case GGML_TYPE_IQ4_XS:  return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ4_XS  ) != 0;
        case GGML_TYPE_IQ3_XXS: return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ3_XXS ) != 0;
        case GGML_TYPE_IQ2_XXS: return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ2_XXS ) != 0;
        case GGML_TYPE_IQ2_XS:  return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ2_XS  ) != 0;
        case GGML_TYPE_IQ2_S:   return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ2_S   ) != 0;
        case GGML_TYPE_IQ1_S:   return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ1_S   ) != 0;
        case GGML_TYPE_IQ1_M:   return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_IQ1_M   ) != 0;
        case GGML_TYPE_Q8_0:    return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_Q8_0    ) != 0;
        case GGML_TYPE_Q4_K:    return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_Q4_K    ) != 0;
        case GGML_TYPE_Q5_K:    return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_Q5_K    ) != 0;
        case GGML_TYPE_Q6_K:    return (g_ggml_sycl_xmx_gather_types & GGML_SYCL_XMX_GATHER_Q6_K    ) != 0;
        default:          return false;
    }
}

// BF16 HC decode matvec using the subgroup-8 BF16 XMX/DPAS combination. The F32
// activation is represented as three BF16 components (hi + mid + lo), and all three
// products accumulate into FP32. Returns false if the device lacks this combination
// or the shape is not one of the Qwen4 HC projections.
bool ggml_sycl_bf16_hc_dpas_matvec(const void * weights, const float * x, float * y,
                                    int M, int K, dpct::queue_ptr stream);

// True only when the current device lists the BF16 DPAS 8x8x16, subgroup-8
// combination used by the direct-layout ESIMD MoE low-row kernel.
bool ggml_sycl_bf16_dpas_8x8x16_supported(dpct::queue_ptr stream);

// dst[n*ldd + m] = sum_k dequant(src0)[m*K + k] * src1[n*K + k], src1 is F32, F16 or BF16.
// The XMX combination is picked per call from the src1 type and its precision request src1_prec
// (op_params[3], [TAG_GGML_PREC]); the accumulator is f32, which meets any request.
// q8_0 and the k-quants are not handled here, only in the grouped path below.
// Returns false when the case is not handled (type, device, precision, or shape).
bool ggml_sycl_fused_dequant_gemm_supported(ggml_type src0_type, bool src0_reordered, ggml_type src1_type,
                                            int32_t src1_prec, int64_t M, int64_t N, int64_t K, int64_t ldd,
                                            dpct::queue_ptr stream);

bool ggml_sycl_fused_dequant_gemm(ggml_type src0_type, bool src0_reordered, const void * src0, const void * src1,
                                  ggml_type src1_type, int32_t src1_prec, float * dst, int64_t M, int64_t N,
                                  int64_t K, int64_t ldd, ggml_sycl_pool & pool, dpct::queue_ptr stream);

// One launch for every expert of a MUL_MAT_ID: rows of src1/dst are grouped by expert, expert e
// owns rows [expert_row_offsets[e], expert_row_offsets[e+1]) and reads its weights at
// src0_base + e*expert_stride. tiles is host scratch that must stay alive until the queue drains.
// reordered: each expert slice is in the reorder (SoA) layout of reorder_qw().
// dst[n*M + m] = sum_k dequant(src0_e)[m*K + k] * src1[n*K + k]
// Returns false when the case is not handled (type, layout, device, precision, or shape).
// Large-row Q4_K/Q5_K MoE XMX kernel adapted from the engine's grouped expert XMX implementation.
// Default enabled for the ARL-H AOT build; override with GGML_SYCL_MOE_XMXG_Q4K_Q5K=0.
// Other compatible subgroup-8 builds remain opt-in via GGML_SYCL_MOE_XMXG_Q4K_Q5K=1.
// Raw and reorder_qw() SoA weight layouts are supported. The optional IQ3_XXS ReLU-squared
// epilogue applies the NemoChonk activation to the F32 XMX accumulator before global output.
bool ggml_sycl_grouped_xmxg_q4k_q5k(ggml_type src0_type, bool reordered, const void * src0_base,
                                     size_t expert_stride, const float * src1, int32_t src1_prec, float * dst,
                                     const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K,
                                     int64_t total_rows, ggml_sycl_pool & pool, dpct::queue_ptr stream,
                                     bool relu_sqr = false, float relu_sqr_scale_in = 1.0f,
                                     float relu_sqr_scale_out = 1.0f, bool relu_sqr_has_clamp = false);
// Fused merged gate-up projection + SwiGLU for Q4_K, Q5_K, and IQ3_XXS. M is half the source weight's output rows;
// the source stores [M gate rows][M up rows], and dst is [valid routed rows, M].
bool ggml_sycl_grouped_xmxg_q4k_q5k_swiglu(ggml_type src0_type, bool reordered, const void * src0_base,
                                             size_t expert_stride, const float * src1, int32_t src1_prec,
                                             float * dst, const int64_t * expert_row_offsets,
                                             int64_t n_as, int64_t M, int64_t K, int64_t total_rows,
                                             ggml_sycl_pool & pool, dpct::queue_ptr stream,
                                             const mmid_row_mapping * row_mapping = nullptr,
                                             int64_t src1_ne1 = 0, int64_t src1_ne2 = 0);
// Fused gate-up/SwiGLU for separate Q4_K, Q5_K, or IQ3_XXS expert tensors sharing activation and expert IDs.
bool ggml_sycl_grouped_xmxg_q4k_q5k_swiglu_separate(
        ggml_type src0_type, bool reordered,
        const void * gate_base, size_t gate_expert_stride,
        const void * up_base, size_t up_expert_stride,
        const float * src1, int32_t src1_prec, float * dst,
        const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K, int64_t total_rows,
        ggml_sycl_pool & pool, dpct::queue_ptr stream,
        const mmid_row_mapping * row_mapping = nullptr,
        int64_t src1_ne1 = 0, int64_t src1_ne2 = 0);
// Query whether the device-offset grouped SwiGLU path can handle this XMX
// precision request on the supplied queue. Used by graph preflight so a graph
// never captures a fused node that would fall back to the host scheduler.
bool ggml_sycl_xmxg_q4k_q5k_swiglu_separate_device_offsets_available(
        ggml_type src0_type, int32_t src1_prec, dpct::queue_ptr stream);
// Prefill path for Q4_K, Q5_K, and IQ3_XXS that keeps expert offsets and tile prefixes on device.
// Enabled by default for supported shapes; GGML_SYCL_MOE_GLU_ASYNC_OFFSETS=0
// selects the host scheduler. Bounded tile grids resolve expert/row tiles from
// device prefix arrays without host readback or descriptor uploads.
bool ggml_sycl_grouped_xmxg_q4k_q5k_swiglu_separate_device_offsets(
        ggml_type src0_type, bool reordered,
        const void * gate_base, size_t gate_expert_stride,
        const void * up_base, size_t up_expert_stride,
        const char * src1_original, size_t src1_nb1, size_t src1_nb2, int64_t src1_ne1, int64_t src1_ne2,
        const mmid_row_mapping * row_mapping, int32_t src1_prec, float * dst,
        const int32_t * expert_offsets_device, int64_t n_as, int64_t M, int64_t K, int64_t total_rows,
        const sycl::event & route_ready, sycl::event * gemm_done,
        const ggml_sycl_moe_scratch_view * scratch,
        ggml_sycl_pool & pool, dpct::queue_ptr stream);
// Fused Q4_K/Q5_K/IQ3_XXS weighted down projection. row_mapping maps compact expert-sorted rows back to
// (slot, token); route_weights is [n_tokens, n_ids], and sum_dst is [M, n_tokens].
bool ggml_sycl_grouped_xmxg_q4k_q5k_sum(ggml_type src0_type, bool reordered, const void * src0_base,
                                          size_t expert_stride, const float * src1, int32_t src1_prec,
                                          const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K,
                                          int64_t total_rows, const mmid_row_mapping * row_mapping,
                                          const float * route_weights, int n_ids, int64_t n_tokens,
                                          float * sum_dst, ggml_sycl_pool & pool, dpct::queue_ptr stream);

bool ggml_sycl_grouped_dequant_gemm(ggml_type src0_type, bool reordered, const void * src0_base, size_t expert_stride,
                                    const float * src1, int32_t src1_prec, float * dst,
                                    const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K,
                                    int64_t total_rows, std::vector<ggml_sycl_gg_tile> & tiles,
                                    ggml_sycl_pool & pool, dpct::queue_ptr stream);

// Device-scheduled grouped GEMM (fused-gemm-device.cpp) row view and its ESIMD kernel
// (fused-gemm-esimd.cpp). Declared here so the host-sorted grouped path above can dispatch
// to the same ESIMD kernel without including fused-gemm-device-esimd.hpp.
using ggml_sycl_grouped_gemm_tile = ggml_sycl_gg_tile;

struct ggml_sycl_grouped_gemm_rows {
    char *                   base;
    const mmid_row_mapping * map;
    int64_t                  ne1;
    size_t                   nb1;
    size_t                   nb2;
};

template <typename block_q_t>
constexpr bool ggml_sycl_grouped_gemm_esimd_has = std::is_same_v<block_q_t, block_q8_0> ||
                                                  std::is_same_v<block_q_t, block_iq4_nl> ||
                                                  std::is_same_v<block_q_t, block_iq4_xs> ||
                                                  std::is_same_v<block_q_t, block_iq3_s> ||
                                                  std::is_same_v<block_q_t, block_iq3_xxs> ||
                                                  std::is_same_v<block_q_t, block_q2_K> ||
                                                  std::is_same_v<block_q_t, block_q3_K> ||
                                                  std::is_same_v<block_q_t, block_q4_K> ||
                                                  std::is_same_v<block_q_t, block_q5_K> ||
                                                  std::is_same_v<block_q_t, block_q6_K> ||
                                                  std::is_same_v<block_q_t, block_q4_0> ||
                                                  std::is_same_v<block_q_t, block_q4_1> ||
                                                  std::is_same_v<block_q_t, block_q5_0> ||
                                                  std::is_same_v<block_q_t, block_q5_1> ||
                                                  std::is_same_v<block_q_t, block_q1_0> ||
                                                  std::is_same_v<block_q_t, block_q2_0> ||
                                                  std::is_same_v<block_q_t, block_mxfp4> ||
                                                  std::is_same_v<block_q_t, block_nvfp4> ||
                                                  std::is_same_v<block_q_t, block_iq2_xxs> ||
                                                  std::is_same_v<block_q_t, block_iq2_xs> ||
                                                  std::is_same_v<block_q_t, block_iq2_s> ||
                                                  std::is_same_v<block_q_t, block_iq1_s> ||
                                                  std::is_same_v<block_q_t, block_iq1_m> ||
                                                  std::is_same_v<block_q_t, sycl::half> ||
                                                  std::is_same_v<block_q_t, sycl::ext::oneapi::bfloat16>;

template <typename block_q_t, typename T, int NW>
bool ggml_sycl_grouped_gemm_esimd(const char * src0_dd, size_t expert_stride, const ggml_sycl_grouped_gemm_tile * tiles,
                                  const T * packed, float * dst, int M, int Npad, int K,
                                  const ggml_sycl_grouped_gemm_rows & dst_rows, bool reordered, int64_t n_tiles,
                                  dpct::queue_ptr stream);

// GGML_SYCL_MMID_ESIMD: 0 disables ESIMD, 1 (default) uses faster accumulation, 2 preserves the joint_matrix K-split order
bool ggml_sycl_grouped_gemm_esimd_enabled();

#endif // GGML_SYCL_FUSED_GEMM_HPP
