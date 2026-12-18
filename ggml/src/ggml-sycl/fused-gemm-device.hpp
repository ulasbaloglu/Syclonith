#ifndef GGML_SYCL_FUSED_GEMM_DEVICE_HPP
#define GGML_SYCL_FUSED_GEMM_DEVICE_HPP

// Device-resident MoE scheduler and ESIMD grouped-GEMM backport. Keep this
// separate from Syclonith's existing fused-gemm.hpp API: the latter owns the
// custom XMXG / fused gate-up kernels and remains the fallback.
#include "fused-gemm.hpp"
#include "layout.hpp"

using ggml_sycl_grouped_gemm_tile = ggml_sycl_gg_tile;

struct ggml_sycl_grouped_gemm_rows {
    char *                   base;
    const mmid_row_mapping * map;
    int64_t                  ne1;
    size_t                   nb1;
    size_t                   nb2;
};

static constexpr int GGML_SYCL_FG_BN = 32;
static constexpr int FG_KSPLIT = 4;
static constexpr int64_t GGML_SYCL_MMID_SCHED_MAX_EXPERTS = 4096;

#if defined(GGML_SYCL_XMX_AOT_SG)
#    define FG_AOT_SG GGML_SYCL_XMX_AOT_SG
#endif

bool ggml_sycl_build_mmid_schedule(const int32_t * ids_dev, size_t ids_token_stride,
                                   int64_t n_as, int64_t n_ids, int64_t n_tokens,
                                   int64_t n_tiles_max, mmid_row_mapping * row_mapping,
                                   ggml_sycl_grouped_gemm_tile * tiles, uint32_t * expert_offsets,
                                   dpct::queue_ptr stream);

bool ggml_sycl_grouped_dequant_gemm_device_supported(ggml_type src0_type, bool reordered,
                                                      int32_t src1_prec, int64_t n_as,
                                                      int64_t n_ids, int64_t n_tokens,
                                                      int64_t M, int64_t K,
                                                      dpct::queue_ptr stream);

bool ggml_sycl_grouped_dequant_gemm_device(ggml_type src0_type, bool reordered,
                                           const void * src0_base, size_t expert_stride,
                                           const ggml_sycl_grouped_gemm_rows & src1,
                                           int32_t src1_prec,
                                           const ggml_sycl_grouped_gemm_rows & dst,
                                           const int32_t * ids_dev, size_t ids_token_stride,
                                           int64_t n_as, int64_t n_ids, int64_t n_tokens,
                                           int64_t M, int64_t K,
                                           ggml_sycl_pool & pool, dpct::queue_ptr stream);

// Upstream per-matrix fused GEMM entry point. The implementation has an extra
// reordered-layout argument and is renamed in fused-gemm-device.cpp to keep it
// separate from Syclonith's existing fused-gemm.cpp implementation.
bool ggml_sycl_upstream_fused_dequant_gemm(ggml_type src0_type, bool src0_reordered,
                                           const void * src0, const void * src1, ggml_type src1_type,
                                           int32_t src1_prec, float * dst, int64_t M, int64_t N, int64_t K,
                                           int64_t ldd, ggml_sycl_pool & pool, dpct::queue_ptr stream);

#endif // GGML_SYCL_FUSED_GEMM_DEVICE_HPP
