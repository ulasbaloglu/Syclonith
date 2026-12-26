#include "fused-gemm.hpp"
#include "layout.hpp"

#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <type_traits>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

namespace mx = sycl::ext::oneapi::experimental::matrix;

// FG_ / fg_ is short for fused GEMM: the weights are dequantized inside the GEMM, into the XMX tiles.

// A k step is one 32-value weight sub-block; iq3_s and the other superblock formats split their
// superblock into steps of this width. The sub-groups of a work-group each walk their own K range
// and are summed at the end.
static constexpr int FG_BK     = QK4_NL;
static constexpr int FG_KSPLIT = 4;

// Element traits of one joint_matrix operand type. The A stage and the B pack compute in f32 and
// convert once, in registers, when they write the element, so any type costs the same one pass.
//   store: storage in SLM (A) and in the packed B buffer
//   mtype: matrix_type in matrix_combinations
//   mode:  GGML_SYCL_DYNAMIC_PRECISION value that selects this type
//   src:   ggml type that needs no conversion into this type (GGML_TYPE_COUNT: none)
//   slow:  XMX throughput class, 0 is fastest. f16 and bf16 share the DPAS rate; tf32 does half the
//          K per instruction. B60, Qwen3-30B-A3B pp512: f16 1108, bf16 1000, tf32 751 t/s
template <typename T> struct fg_elem;

template <> struct fg_elem<sycl::half> {
    using store = sycl::half;
    using pair  = sycl::half2;
    static constexpr mx::matrix_type mtype = mx::matrix_type::fp16;
    static constexpr int             mode  = GGML_SYCL_DYNAMIC_PRECISION_F16;
    static constexpr ggml_type       src   = GGML_TYPE_F16;
    static constexpr int             mant  = 10;
    static constexpr int             slow  = 0;
    static store cvt(float x) { return (store) x; }
    static pair make(float x, float y) { return pair((store) x, (store) y); }
};

// tf32 rounds to nearest even with plain bit ops: round_to_tf32 needs a SPIR-V extension that the
// DG2 AOT target rejects
static inline uint32_t fg_round_bits(float x, int drop) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (u & 0x7fffffu) ? u | (1u << drop) : u; // nan stays nan
    }
    return u + ((1u << (drop - 1)) - 1) + ((u >> drop) & 1);
}

struct alignas(4) fg_bf16x2 {
    sycl::ext::oneapi::bfloat16 x, y;
};

template <> struct fg_elem<sycl::ext::oneapi::bfloat16> {
    using store = sycl::ext::oneapi::bfloat16;
    using pair  = fg_bf16x2;
    static constexpr mx::matrix_type mtype = mx::matrix_type::bf16;
    static constexpr int             mode  = GGML_SYCL_DYNAMIC_PRECISION_BF16;
    static constexpr ggml_type       src   = GGML_TYPE_BF16;
    static constexpr int             mant  = 7;
    static constexpr int             slow  = 0;
    static store cvt(float x) { return store(x); }
    static pair make(float x, float y) { return { cvt(x), cvt(y) }; }
};

// tf32 keeps f32 range and f16 mantissa, in f32 storage
template <> struct fg_elem<mx::precision::tf32> {
    using store = float;
    using pair  = sycl::float2;
    static constexpr mx::matrix_type mtype = mx::matrix_type::tf32;
    static constexpr int             mode  = GGML_SYCL_DYNAMIC_PRECISION_TF32;
    static constexpr ggml_type       src   = GGML_TYPE_COUNT;
    static constexpr int             mant  = 10;
    static constexpr int             slow  = 1;
    static store cvt(float x) { return sycl::bit_cast<float>(fg_round_bits(x, 13) & ~0x1fffu); }
    static pair make(float x, float y) { return pair(cvt(x), cvt(y)); }
};

// One joint_matrix combination (A type, B type, TM x TN x TK, sub-group size; C and D are f32) and
// the tiling built on it. A sub-group owns SG_ROWS rows of A (at least 16) and BN (at least 32)
// columns of B. A and B may differ: the device lists the pairs it supports.
template <typename TA, typename TB, int TM_, int TN_, int TK_, int SG_> struct fg_combo {
    using ta  = TA;
    using tb  = TB;
    using EA  = fg_elem<TA>;
    using EB  = fg_elem<TB>;
    using tsa = typename EA::store;
    using tsb = typename EB::store;
    static constexpr int TM = TM_;
    static constexpr int TN = TN_;
    static constexpr int TK = TK_;
    static constexpr int SG = SG_;
    static constexpr int VNNI    = 4 / sizeof(tsb);  // K rows of B packed in one 32-bit word
    static constexpr int SG_ROWS = TM > 16 ? TM : 16;
    static constexpr int RPL     = SG_ROWS / SG;     // A rows one lane decodes per k step
    static constexpr int MT      = SG_ROWS / TM;
    static constexpr int BN      = TN > 32 ? TN : 32;
    static constexpr int NT      = BN / TN;
    static constexpr int WG_SIZE = FG_KSPLIT * SG;
    static constexpr mx::layout b_layout = VNNI == 1 ? mx::layout::row_major : mx::layout::ext_intel_packed;
    // a 64-wide N is mostly padding here and a 32x64 f32 accumulator needs 128 registers per lane,
    // so it spills: 13x slower on B60
    static constexpr bool efficient = TN <= 32;
    static_assert(SG_ROWS % SG == 0 && SG_ROWS % TM == 0 && BN % TN == 0 && FG_BK % TK == 0, "bad tile");
    static_assert(BN <= GGML_SYCL_FG_MAX_N, "header gate must cover the tile width");
};

using fg_half = sycl::half;
using fg_bf16 = sycl::ext::oneapi::bfloat16;
using fg_tf32 = mx::precision::tf32;

// One bit of GGML_SYCL_XMX_GATHER_SHAPES per combination. Only combinations some device lists in
// matrix_combinations are built (appendix of sycl_ext_oneapi_matrix and the runtime's own list).
template <typename F> static void fg_visit_combo(int idx, F && f);
static constexpr int FG_N_COMBOS = 8;

// A spir64_gen AOT build (GGML_SYCL_XMX_AOT_SG) drops the combinations of the other sub-group size
// entirely: ocloc rejects even an empty kernel that asks for a sub-group size it lacks.
template <int SG> static constexpr bool fg_listed() {
#if defined(GGML_SYCL_XMX_AOT_SG)
    return SG == GGML_SYCL_XMX_AOT_SG;
#else
    return true;
#endif
}

template <typename S, typename F> static void fg_call_combo(F && f) {
    if constexpr (fg_listed<S::SG>()) {
        f(S{});
    }
}

template <typename F> static void fg_visit_combo(int idx, F && f) {
    switch (idx) {
        case 0: fg_call_combo<fg_combo<fg_half, fg_half, 8, 16, 16, 16>>(f);  break; // Xe2, Xe3, Xe-HPC
        case 1: fg_call_combo<fg_combo<fg_half, fg_half, 16, 16, 16, 16>>(f); break; // Xe2, Xe3, Xe-HPC
        case 2: fg_call_combo<fg_combo<fg_half, fg_half, 32, 64, 16, 16>>(f); break; // Xe2, Xe3, Xe-HPC
        case 3: fg_call_combo<fg_combo<fg_half, fg_half, 32, 64, 32, 16>>(f); break; // Xe2, Xe3, Xe-HPC
        case 4: fg_call_combo<fg_combo<fg_half, fg_half, 8, 8, 16, 8>>(f);    break; // Xe-HPG (Arc A), ARL-H
        case 5: fg_call_combo<fg_combo<fg_tf32, fg_tf32, 8, 16, 8, 16>>(f);   break; // Xe2, Xe3, Xe-HPC
        case 6: fg_call_combo<fg_combo<fg_bf16, fg_bf16, 8, 16, 16, 16>>(f);  break; // Xe2, Xe3, Xe-HPC
        case 7: fg_call_combo<fg_combo<fg_bf16, fg_bf16, 8, 8, 16, 8>>(f);    break; // Xe-HPG (Arc A), ARL-H
        default: GGML_ABORT("bad XMX combination %d", idx);
    }
}

// AOT with -fsycl-targets=intel_gpu_*: compile each tile body only for targets with its sub-group
// size, since IGC fails on the other ones. A JIT build keeps them all, but each combination lands in
// its own device image (joint_matrix is an optional kernel feature) and only a combination the
// device reports is launched, so the runtime never asks IGC for the others.
#if defined(__SYCL_DEVICE_ONLY__)
#    if __SYCL_TARGET_INTEL_GPU_ACM_G10__ || __SYCL_TARGET_INTEL_GPU_ACM_G11__ || __SYCL_TARGET_INTEL_GPU_ACM_G12__ || \
        __SYCL_TARGET_INTEL_GPU_ARL_H__
#        define FG_AOT_SG 8
#    elif __SYCL_TARGET_INTEL_GPU_PVC__ || __SYCL_TARGET_INTEL_GPU_PVC_VG__ || __SYCL_TARGET_INTEL_GPU_BMG_G21__ || \
        __SYCL_TARGET_INTEL_GPU_BMG_G31__ || __SYCL_TARGET_INTEL_GPU_LNL_M__ || __SYCL_TARGET_INTEL_GPU_PTL_H__ ||   \
        __SYCL_TARGET_INTEL_GPU_PTL_U__ || __SYCL_TARGET_INTEL_GPU_WCL__ || __SYCL_TARGET_INTEL_GPU_NVL_S__ ||       \
        __SYCL_TARGET_INTEL_GPU_NVL_U__ || __SYCL_TARGET_INTEL_GPU_NVL_P__
#        define FG_AOT_SG 16
#    elif __SYCL_TARGET_INTEL_GPU_TGLLP__ || __SYCL_TARGET_INTEL_GPU_RKL__ || __SYCL_TARGET_INTEL_GPU_ADL_S__ || \
        __SYCL_TARGET_INTEL_GPU_ADL_P__ || __SYCL_TARGET_INTEL_GPU_ADL_N__ || __SYCL_TARGET_INTEL_GPU_DG1__ ||   \
        __SYCL_TARGET_INTEL_GPU_MTL_U__ || __SYCL_TARGET_INTEL_GPU_MTL_H__
#        define FG_AOT_SG 0 // no XMX
#    endif
#endif

template <int SG> static constexpr bool fg_built() {
#if defined(FG_AOT_SG)
    return SG == FG_AOT_SG;
#else
    return true;
#endif
}

// Upper bound on the tile count when total_rows rows are routed to n_as experts: the worst case gives
// each expert one row and fills whole tiles with the rest. The bound depends only on the shape, not
// on the routing, so the pool reuses one buffer every ubatch instead of keeping one per size seen.
static constexpr int64_t grouped_gemm_max_tiles(int64_t total_rows, int64_t n_as, int64_t BN) {
    return total_rows <= n_as ? total_rows : n_as + (total_rows - n_as) / BN;
}
// Tiles do not cross experts, so the bound is not ceil(total_rows / BN): 34 rows over 2 experts with
// BN = 16 split 17 + 17 need 2 + 2 tiles, where the ceil gives 3.
static_assert(grouped_gemm_max_tiles(34, 2, 16) == 4);

// the device lists S with an f32 accumulator and output
template <typename S> static bool fg_device_has_combo(const std::vector<mx::combination> & combinations) {
    for (const auto & c : combinations) {
        if (c.atype == S::EA::mtype && c.btype == S::EB::mtype && c.ctype == mx::matrix_type::fp32 &&
            c.dtype == mx::matrix_type::fp32 &&
            (c.max_msize >= (size_t) S::TM || c.msize == (size_t) S::TM) &&
            (c.max_nsize >= (size_t) S::TN || c.nsize == (size_t) S::TN) &&
            (c.max_ksize >= (size_t) S::TK || c.ksize == (size_t) S::TK)) {
            return true;
        }
    }
    return false;
}

template <typename T> static const char * fg_type_name() {
    return std::is_same_v<T, fg_half> ? "f16" : std::is_same_v<T, fg_bf16> ? "bf16" : "tf32";
}

static std::string fg_combo_name(int idx) {
    std::string name;
    fg_visit_combo(idx, [&](auto s) {
        using S = decltype(s);
        name = std::string(fg_type_name<typename S::ta>()) + "x" + fg_type_name<typename S::tb>() + " " +
               std::to_string(S::TM) + "x" + std::to_string(S::TN) + "x" + std::to_string(S::TK) + " sg" +
               std::to_string(S::SG);
    });
    return name;
}

// Combinations this build has kernels for and the device lists, one bit each. Cached per device:
// on a mixed box the first caller's verdict is not the others'.
static int fg_device_combos(const sycl::device & dev) {
    static std::mutex                            mtx;
    static std::unordered_map<sycl::device, int> known;
    std::lock_guard<std::mutex>                  lock(mtx);
    const auto                                   it = known.find(dev);
    if (it != known.end()) {
        return it->second;
    }
    int available = 0;
    try {
        const auto combinations = dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        const auto sg_sizes     = dev.get_info<sycl::info::device::sub_group_sizes>();
        for (int idx = 0; idx < FG_N_COMBOS; ++idx) {
            fg_visit_combo(idx, [&](auto s) {
                using S = decltype(s);
                const bool sg_ok = std::find(sg_sizes.begin(), sg_sizes.end(), (size_t) S::SG) != sg_sizes.end();
                if (sg_ok && fg_device_has_combo<S>(combinations)) {
                    available |= 1 << idx;
                }
            });
        }
    } catch (const sycl::exception &) {
        available = 0;
    }
    GGML_LOG_INFO("%s: %s: XMX dequant-GEMM combinations available 0x%x, allowed 0x%x\n", __func__,
                  dev.get_info<sycl::info::device::name>().c_str(), available, g_ggml_sycl_xmx_gather_shapes);
    known.emplace(dev, available);
    return available;
}

bool ggml_sycl_bf16_dpas_8x8x16_supported(dpct::queue_ptr stream) {
#if defined(__INTEL_LLVM_COMPILER) && defined(GGML_SYCL_HAS_BF16)
    // Combination bit 7 is BF16 x BF16 -> F32, TM=8, TN=8, TK=16, SG=8.
    // The same runtime query gates the joint_matrix implementation; do not
    // infer ESIMD DPAS support from the generic GGML_SYCL_SUPPORT_XMX build flag.
    return stream != nullptr && fg_built<8>() &&
           (fg_device_combos(stream->get_device()) & (1 << 7)) != 0;
#else
    (void) stream;
    return false;
#endif
}

// Rank of combination S for a src1 of type src1_type, lower is better. Order:
//  1. throughput: a tile that does not spill, then the fastest type class of A and B
//  2. B type equal to the src1 type, so the pack is a plain copy
//  3. B at least as precise as f16
//  4. the device's native DPAS tile (8 x SG x 32 bytes of K), then the largest M x K
// A costs nothing to convert: the A stage emits any type at the same cost.
template <typename S> static int64_t fg_rank(ggml_type src1_type) {
    const int64_t spills  = !S::efficient;
    const int64_t slow    = std::max(S::EA::slow, S::EB::slow);
    const int64_t convert = S::EB::src != src1_type;
    const int64_t lossy   = S::EB::mant < 10;
    const int64_t foreign = !(S::TM == 8 && S::TN == S::SG);
    const int64_t mk      = 1024 - S::TM * S::TK;
    return ((((spills * 2 + slow) * 2 + convert) * 2 + lossy) * 2 + foreign) * 2048 + mk;
}

// whether XMX operands of type mode (a GGML_SYCL_DYNAMIC_PRECISION value) meet the src1 request
// [TAG_GGML_PREC]. f16 lacks the f32 range that BF16 and F32 ask for; an F32 request goes only as far
// down as GGML_SYCL_DYNAMIC_REQUIRED_PRECISION allows.
static bool fg_mode_meets(int mode, int32_t src1_prec) {
    if (src1_prec == GGML_PREC_UNDEFINED || src1_prec >= GGML_PREC_F16) {
        return true;
    }
    if (src1_prec >= GGML_PREC_BF16) {
        return mode != GGML_SYCL_DYNAMIC_PRECISION_F16;
    }
    switch (g_ggml_sycl_dynamic_required_precision) {
        case GGML_SYCL_DYNAMIC_PRECISION_TF32: return mode == GGML_SYCL_DYNAMIC_PRECISION_TF32;
        case GGML_SYCL_DYNAMIC_PRECISION_BF16: return mode != GGML_SYCL_DYNAMIC_PRECISION_F16;
        default:                               return false;
    }
}

// Best allowed combination for this call, or -1 if none. The type is GGML_SYCL_DYNAMIC_PRECISION if it
// meets the src1 request; if not, bf16 then tf32 for a BF16 request (fastest first) and tf32 then bf16
// for an F32 request (most mantissa first).
static int fg_pick_combo(dpct::queue_ptr stream, ggml_type src1_type, int32_t src1_prec) {
    const sycl::device dev     = stream->get_device();
    const int          allowed = fg_device_combos(dev) & g_ggml_sycl_xmx_gather_shapes;
    const bool         f32_req = src1_prec != GGML_PREC_UNDEFINED && src1_prec < GGML_PREC_BF16;
    const int          modes[] = {
        g_ggml_sycl_dynamic_precision,
        f32_req ? GGML_SYCL_DYNAMIC_PRECISION_TF32 : GGML_SYCL_DYNAMIC_PRECISION_BF16,
        f32_req ? GGML_SYCL_DYNAMIC_PRECISION_BF16 : GGML_SYCL_DYNAMIC_PRECISION_TF32,
    };
    int     best      = -1;
    int64_t best_rank = 0;
    for (int i = 0; i < 3 && best < 0; ++i) {
        const int mode = modes[i];
        if (!fg_mode_meets(mode, src1_prec)) {
            continue;
        }
        for (int idx = 0; idx < FG_N_COMBOS; ++idx) {
            if (!(allowed & (1 << idx))) {
                continue;
            }
            fg_visit_combo(idx, [&](auto s) {
                using S = decltype(s);
                if (S::EA::mode != mode || S::EB::mode != mode) {
                    return;
                }
                const int64_t rank = fg_rank<S>(src1_type);
                if (best < 0 || rank < best_rank) {
                    best      = idx;
                    best_rank = rank;
                }
            });
        }
    }
    // log each distinct decision once
    static std::mutex                                      mtx;
    static std::set<std::tuple<size_t, int, int32_t, int>> seen;
    std::lock_guard<std::mutex>                            lock(mtx);
    if (seen.emplace(std::hash<sycl::device>{}(dev), (int) src1_type, src1_prec, best).second) {
        GGML_LOG_INFO("%s: src1 %s, src1 prec %d -> %s\n", __func__, ggml_type_name(src1_type), src1_prec,
                      best >= 0 ? fg_combo_name(best).c_str() : "none (library GEMM)");
    }
    return best;
}

// src1 [N][K] -> packed [K/V][Npad][V] so B tiles load straight from global memory.
// One work-group transposes a 32x32 (n x k) tile through SLM: lanes load along k
// (coalesced), then along n (coalesced packed stores), instead of one scatter side.
template <typename E, typename T_src>
static void fused_gemm_pack_b(const T_src * y, typename E::store * packed, int N, int Npad, int K,
                              dpct::queue_ptr stream) {
    using tsb_t = typename E::store;
    constexpr int V       = 4 / sizeof(tsb_t);
    constexpr int PTN     = 32;
    constexpr int PTK     = 32;
    constexpr int PTWG    = 256;
    constexpr int PSTRIDE = PTK + V;  // pad so SLM column reads hit distinct banks
    const int     kqs     = K / V;
    const int     nblocks = (Npad + PTN - 1) / PTN;
    const int     kblocks = (K + PTK - 1) / PTK;
    if (nblocks <= 0 || kblocks <= 0) {
        return;
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<tsb_t, 1> slm((size_t) PTN * PSTRIDE, cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nblocks * kblocks * PTWG), sycl::range<1>(PTWG)),
                         [=](sycl::nd_item<1> item) {
                             tsb_t *       sm  = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                             const int     lid = item.get_local_id(0);
                             const int     gid = item.get_group(0);
                             const int     cb  = gid / kblocks;
                             const int     kb  = gid - cb * kblocks;
#pragma unroll
                             for (int base = 0; base < PTN; base += PTWG / PTK) {
                                 const int nl = base + lid / PTK;
                                 const int kl = lid - (lid / PTK) * PTK;
                                 const int n  = cb * PTN + nl;
                                 const int k  = kb * PTK + kl;
                                 tsb_t     val{};
                                 if (n < N && k < K) {
                                     val = E::cvt((float) y[(size_t) n * K + k]);
                                 }
                                 sm[nl * PSTRIDE + kl] = val;
                             }
                             sycl::group_barrier(item.get_group());
                             constexpr int stores = PTN * (PTK / V);
                             for (int idx = lid; idx < stores; idx += PTWG) {
                                 const int nl = idx & (PTN - 1);
                                 const int kql = idx / PTN;
                                 const int n   = cb * PTN + nl;
                                 const int kq  = kb * (PTK / V) + kql;
                                 if (n < Npad && kq < kqs) {
                                     tsb_t * out = packed + ((size_t) kq * Npad + n) * V;
#pragma unroll
                                     for (int v = 0; v < V; ++v) {
                                         out[v] = sm[nl * PSTRIDE + kql * V + v];
                                     }
                                 }
                             }
                         });
    });
}

// A stage: one lane owns one row and decodes FG_BK values of it per k step, with every scale
// folded into the value so the mad below sees plain A elements. One overload per weight format.
template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq4_nl * __restrict__ xrow, const int kb, typename E::pair * a) {
    const block_iq4_nl blk = xrow[kb];
    const float        d   = (float) blk.d;
#pragma unroll
    for (int j = 0; j < QK4_NL / 2; j += 2) {
        const uint8_t q0 = blk.qs[j];
        const uint8_t q1 = blk.qs[j + 1];
        a[j / 2]     = E::make(d * kvalues_iq4nl[q0 & 0xf], d * kvalues_iq4nl[q1 & 0xf]);
        a[j / 2 + 8] = E::make(d * kvalues_iq4nl[q0 >> 4], d * kvalues_iq4nl[q1 >> 4]);
    }
}

// iq3_s: k step kb is sub-block kb % 8 of superblock kb / 8. The superblock is 110 bytes, so read
// only the fields of that sub-block instead of copying the block. Same decode as
// dequantize_block_iq3_s: grid entries are taken as dwords and the sign bit is a plain shift.
template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq3_s * __restrict__ xrow, const int kb, typename E::pair * a) {
    static_assert(QK_K == 256, "the iq3_s A stage assumes 8 sub-blocks per superblock");
    const block_iq3_s * blk = xrow + kb / (QK_K / 32);
    const int           ib8 = kb % (QK_K / 32);
    const uint8_t *     qs  = blk->qs + 8 * ib8;
    const int           qh  = blk->qh[ib8];
    const float         d   = (float) blk->d * (1 + 2 * ((blk->scales[ib8 / 2] >> (4 * (ib8 % 2))) & 0xf));
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        const uint32_t grid1 = iq3s_grid[qs[2 * il + 0] | ((qh << (8 - 2 * il)) & 256)];
        const uint32_t grid2 = iq3s_grid[qs[2 * il + 1] | ((qh << (7 - 2 * il)) & 256)];
        const int      signs = blk->signs[4 * ib8 + il];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float g1a = (float) ((grid1 >> (16 * j + 0)) & 0xff);
            const float g1b = (float) ((grid1 >> (16 * j + 8)) & 0xff);
            const float g2a = (float) ((grid2 >> (16 * j + 0)) & 0xff);
            const float g2b = (float) ((grid2 >> (16 * j + 8)) & 0xff);
            const int   s   = 2 * j;
            a[4 * il + j]     = E::make(d * ((signs & (1 << (s + 0))) ? -g1a : g1a),
                                        d * ((signs & (1 << (s + 1))) ? -g1b : g1b));
            a[4 * il + j + 2] = E::make(d * ((signs & (1 << (s + 4))) ? -g2a : g2a),
                                        d * ((signs & (1 << (s + 5))) ? -g2b : g2b));
        }
    }
}

// values per stored block, so a row of K values is K/qk blocks
template <typename block_q_t> struct fg_block_traits;
template <> struct fg_block_traits<block_iq4_nl> { static constexpr int qk = QK4_NL; };
template <> struct fg_block_traits<block_iq3_s>  { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq3_xxs> { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq4_xs>  { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq2_xxs> { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq2_xs>  { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq2_s>   { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq1_s>   { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq1_m>   { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q8_0>    { static constexpr int qk = QK8_0; };
template <> struct fg_block_traits<block_q4_K>    { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q5_K>    { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q6_K>    { static constexpr int qk = QK_K; };

// The A stages below are the dequantize_block_iq* kernels rewritten for one k step. There a
// work-item handled one quarter (il) of one 32-wide sub-block (ib); here one lane produces the
// whole step, so il becomes a loop and ib is kb inside the superblock. Each quarter yields 8
// consecutive values, i.e. 4 pairs at a[4*il], so nothing larger than 8 floats is ever live.
#define FG_SUPERBLOCK(T)                                                         \
    static_assert(QK_K == 256, "the " #T " A stage assumes 8 sub-blocks per superblock"); \
    const T * blk = xrow + kb / (QK_K / 32);                                     \
    const int ib  = kb % (QK_K / 32)

template <typename E>
static __dpct_inline__ void fg_pack_quarter(const float * __restrict__ t, typename E::pair * a, int il) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[4 * il + j] = E::make(t[2 * j], t[2 * j + 1]);
    }
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq4_xs * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_iq4_xs);
    // low nibbles fill the first half of the step, high nibbles the second, so the two halves
    // land at a[0..7] and a[8..15] and no quarter loop is needed
    const float d = (float) blk->d *
        ((((blk->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((blk->scales_h >> (2 * ib)) & 3) << 4)) - 32);
    const uint8_t * q4 = blk->qs + 16 * ib;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        a[j]     = E::make(d * kvalues_iq4nl[q4[2 * j] & 0xf], d * kvalues_iq4nl[q4[2 * j + 1] & 0xf]);
        a[8 + j] = E::make(d * kvalues_iq4nl[q4[2 * j] >> 4],  d * kvalues_iq4nl[q4[2 * j + 1] >> 4]);
    }
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq3_xxs * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_iq3_xxs);
    const uint8_t *  q3    = blk->qs + 8 * ib;
    const uint16_t * gas   = (const uint16_t *) (blk->qs + QK_K / 4) + 2 * ib;
    const uint32_t   aux32 = gas[0] | (gas[1] << 16);
    const float      d     = (float) blk->d * (0.5f + (aux32 >> 28)) * 0.5f;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        const uint8_t * grid1 = (const uint8_t *) (iq3xxs_grid + q3[2 * il + 0]);
        const uint8_t * grid2 = (const uint8_t *) (iq3xxs_grid + q3[2 * il + 1]);
        const uint8_t   signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
        float t[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            t[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
            t[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
        }
        fg_pack_quarter<E>(t, a, il);
    }
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq2_xxs * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_iq2_xxs);
    const uint16_t * q2    = blk->qs + 4 * ib;
    const uint8_t *  aux8  = (const uint8_t *) q2;
    const uint32_t   aux32 = q2[2] | (q2[3] << 16);
    const float      d     = (float) blk->d * (0.5f + (aux32 >> 28)) * 0.25f;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        const uint8_t * grid  = (const uint8_t *) (iq2xxs_grid + aux8[il]);
        const uint8_t   signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }
        fg_pack_quarter<E>(t, a, il);
    }
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq2_xs * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_iq2_xs);
    const uint16_t * q2 = blk->qs + 4 * ib;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        const uint8_t * grid  = (const uint8_t *) (iq2xs_grid + (q2[il] & 511));
        const float     d     = (float) blk->d * (0.5f + ((blk->scales[ib] >> (4 * (il / 2))) & 0xf)) * 0.25f;
        const uint8_t   signs = ksigns_iq2xs[q2[il] >> 9];
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }
        fg_pack_quarter<E>(t, a, il);
    }
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq2_s * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_iq2_s);
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        const uint8_t * grid =
            (const uint8_t *) (iq2s_grid + (blk->qs[4 * ib + il] | ((blk->qh[ib] << (8 - 2 * il)) & 0x300)));
        const float   d     = (float) blk->d * (0.5f + ((blk->scales[ib] >> (4 * (il / 2))) & 0xf)) * 0.25f;
        const uint8_t signs = blk->qs[QK_K / 8 + 4 * ib + il];
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }
        fg_pack_quarter<E>(t, a, il);
    }
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq1_s * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_iq1_s);
    const float delta = blk->qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d     = (float) blk->d * (2 * ((blk->qh[ib] >> 12) & 7) + 1);
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        uint32_t       grid32[2];
        const int8_t * q = (const int8_t *) grid32;
        grid32[0] = iq1s_grid_gpu[blk->qs[4 * ib + il] | (((blk->qh[ib] >> (3 * il)) & 7) << 8)];
        grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
        grid32[0] &= 0x0f0f0f0f;
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = d * (q[j] + delta);
        }
        fg_pack_quarter<E>(t, a, il);
    }
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_iq1_m * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_iq1_m);
    const uint16_t * sc = (const uint16_t *) blk->scales;
    iq1m_scale_t     scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        const int   ib16  = 2 * ib + il / 2;
        const float d     = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> (3 * (ib16 % 4))) & 0x7) + 1);
        const float delta = blk->qh[2 * ib + il / 2] & (0x08 << (4 * (il % 2))) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
        uint32_t       grid32[2];
        const int8_t * q = (const int8_t *) grid32;
        grid32[0] = iq1s_grid_gpu[blk->qs[4 * ib + il] |
                                  (((blk->qh[2 * ib + il / 2] >> (4 * (il % 2))) & 7) << 8)];
        grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
        grid32[0] &= 0x0f0f0f0f;
        float t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            t[j] = d * (q[j] + delta);
        }
        fg_pack_quarter<E>(t, a, il);
    }
}


// q8_0 and the k-quants. Each decode takes the fields of one 32-value sub-block, so the canonical
// layout and the reorder (SoA) layout of reorder_qw() share it and differ only in where the fields
// live, as in dequantize.hpp.
template <typename E>
static __dpct_inline__ void fg_decode_q8_0(const int8_t * __restrict__ qs, const float d, typename E::pair * a) {
#pragma unroll
    for (int j = 0; j < QK8_0 / 2; ++j) {
        a[j] = E::make(d * qs[2 * j], d * qs[2 * j + 1]);
    }
}

// same unpack as get_scale_min_k4() in dequantize.hpp
static __dpct_inline__ void fg_scale_min_k4(const int j, const uint8_t * __restrict__ q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// q4_K sub-block ib (0..7) uses scale/min pair ib and the low (even ib) or high (odd ib) nibbles of
// qs[32 * (ib / 2) ...], as in dequantize_row_q4_K
template <typename E>
static __dpct_inline__ void fg_decode_q4_K(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ scales,
                                           const sycl::half2 dm, const int ib, typename E::pair * a) {
    uint8_t sc, mb;
    fg_scale_min_k4(ib, scales, sc, mb);
    const float     d     = (float) dm[0] * sc;
    const float     m     = (float) dm[1] * mb;
    const uint8_t * q     = qs + 32 * (ib / 2);
    const int       shift = 4 * (ib % 2);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        a[j] = E::make(d * ((q[2 * j] >> shift) & 0xF) - m, d * ((q[2 * j + 1] >> shift) & 0xF) - m);
    }
}

// q5_K: q4_K plus one high bit per value, bit ib of qh[l]
template <typename E>
static __dpct_inline__ void fg_decode_q5_K(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ qh,
                                           const uint8_t * __restrict__ scales, const sycl::half2 dm, const int ib,
                                           typename E::pair * a) {
    uint8_t sc, mb;
    fg_scale_min_k4(ib, scales, sc, mb);
    const float     d     = (float) dm[0] * sc;
    const float     m     = (float) dm[1] * mb;
    const uint8_t * q     = qs + 32 * (ib / 2);
    const int       shift = 4 * (ib % 2);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int l = 2 * j;
        a[j] = E::make(d * (((q[l] >> shift) & 0xF) | (((qh[l] >> ib) & 1) << 4)) - m,
                       d * (((q[l + 1] >> shift) & 0xF) | (((qh[l + 1] >> ib) & 1) << 4)) - m);
    }
}

// q6_K: sub-block ib is quarter r = ib % 4 of half h = ib / 4. The half selects ql + 64h, qh + 32h
// and scales + 8h; the quarter selects ql + 32(r & 1), the ql nibble r / 2, the qh bit pair r and
// scales + 2r, as in dequantize_row_q6_K. The scale changes at value 16 of the sub-block.
template <typename E>
static __dpct_inline__ void fg_decode_q6_K(const uint8_t * __restrict__ ql, const uint8_t * __restrict__ qh,
                                           const int8_t * __restrict__ scales, const float d, const int ib,
                                           typename E::pair * a) {
    const int       h  = ib / 4;
    const int       r  = ib % 4;
    const uint8_t * q  = ql + 64 * h + 32 * (r & 1);
    const uint8_t * hb = qh + 32 * h;
    const int8_t *  sc = scales + 8 * h + 2 * r;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int   l  = 2 * j;
        const float dl = d * sc[j / 8];
        const int   q0 = (((q[l] >> (4 * (r / 2))) & 0xF) | (((hb[l] >> (2 * r)) & 3) << 4)) - 32;
        const int   q1 = (((q[l + 1] >> (4 * (r / 2))) & 0xF) | (((hb[l + 1] >> (2 * r)) & 3) << 4)) - 32;
        a[j] = E::make(dl * q0, dl * q1);
    }
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_q8_0 * __restrict__ xrow, const int kb, typename E::pair * a) {
    fg_decode_q8_0<E>(xrow[kb].qs, (float) xrow[kb].d, a);
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_q4_K * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_q4_K);
    fg_decode_q4_K<E>(blk->qs, blk->scales, blk->dm, ib, a);
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_q5_K * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_q5_K);
    fg_decode_q5_K<E>(blk->qs, blk->qh, blk->scales, blk->dm, ib, a);
}

template <typename E>
static __dpct_inline__ void fg_stage_a(const block_q6_K * __restrict__ xrow, const int kb, typename E::pair * a) {
    FG_SUPERBLOCK(block_q6_K);
    fg_decode_q6_K<E>(blk->ql, blk->qh, blk->scales, (float) blk->d, ib, a);
}

// Reorder (SoA) layout: each block field is one stream over the nblocks of the matrix (of the expert
// slice for MUL_MAT_ID), in the order reorder_qw() writes them. Block ib holds k step kb.
template <typename block_q_t> struct fg_soa {
    static constexpr bool supported = false;
};

template <> struct fg_soa<block_q8_0> {
    static constexpr bool supported = true;
    // [qs][d]
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib, const int,
                                      typename E::pair * a) {
        const float d = (float) ((const sycl::half *) (x + nblocks * QK8_0))[ib];
        fg_decode_q8_0<E>((const int8_t *) x + ib * QK8_0, d, a);
    }
};

template <> struct fg_soa<block_q4_K> {
    static constexpr bool supported = true;
    // [qs][scales][dm]
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib, const int kb,
                                      typename E::pair * a) {
        const uint8_t *   scales = x + nblocks * (QK_K / 2);
        const sycl::half2 dm     = ((const sycl::half2 *) (scales + nblocks * K_SCALE_SIZE))[ib];
        fg_decode_q4_K<E>(x + ib * (QK_K / 2), scales + ib * K_SCALE_SIZE, dm, kb % (QK_K / 32), a);
    }
};

template <> struct fg_soa<block_q5_K> {
    static constexpr bool supported = true;
    // [qs][qh][scales][dm]
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib, const int kb,
                                      typename E::pair * a) {
        const uint8_t *   qh     = x + nblocks * (QK_K / 2);
        const uint8_t *   scales = qh + nblocks * (QK_K / 8);
        const sycl::half2 dm     = ((const sycl::half2 *) (scales + nblocks * K_SCALE_SIZE))[ib];
        fg_decode_q5_K<E>(x + ib * (QK_K / 2), qh + ib * (QK_K / 8), scales + ib * K_SCALE_SIZE, dm,
                          kb % (QK_K / 32), a);
    }
};

template <> struct fg_soa<block_q6_K> {
    static constexpr bool supported = true;
    // [ql][qh][scales][d]
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib, const int kb,
                                      typename E::pair * a) {
        const uint8_t * qh     = x + nblocks * (QK_K / 2);
        const uint8_t * scales = qh + nblocks * (QK_K / 4);
        const float     d      = (float) ((const sycl::half *) (scales + nblocks * (QK_K / 16)))[ib];
        fg_decode_q6_K<E>(x + ib * (QK_K / 2), qh + ib * (QK_K / 4), (const int8_t *) scales + ib * (QK_K / 16), d,
                          kb % (QK_K / 32), a);
    }
};


// IQ SoA access mirrors reorder_qw()'s layout table. Keep field addressing tied to
// ggml_sycl_layout so reorder and fused-GEMM staging cannot silently diverge.
template <typename block_q_t> struct fg_soa_view {
    using L = ggml_sycl_layout<block_q_t>;

    template <int F>
    static __dpct_inline__ const uint8_t * field(const uint8_t * x, const size_t nblocks,
                                                const size_t ib, const int inner = 0) {
        return x + ggml_sycl_layout_at<L>(F, (int64_t) ib, (int64_t) nblocks) + inner;
    }
};

static __dpct_inline__ float fg_soa_f16(const uint8_t * p) {
    return (float) sycl::bit_cast<sycl::half>(*(const uint16_t *) p);
}

static __dpct_inline__ uint16_t fg_soa_u16(const uint8_t * p) {
    return *(const uint16_t *) p;
}

static __dpct_inline__ uint32_t fg_soa_u32(const uint8_t * p) {
    return (uint32_t) fg_soa_u16(p) | ((uint32_t) fg_soa_u16(p + 2) << 16);
}

// iq3_s: planar [qs][qh][signs][d + scales]. The k step is one 32-value
// sub-block within the 256-value superblock; the scale nibble is shared by a pair.
template <> struct fg_soa<block_iq3_s> {
    static constexpr bool supported = true;
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib,
                                      const int kb, typename E::pair * a) {
        static_assert(QK_K == 256, "the iq3_s SoA stage assumes 8 sub-blocks per superblock");
        using L = ggml_sycl_layout<block_iq3_s>;
        const int       ib8   = kb % (QK_K / 32);
        const uint8_t * qs    = fg_soa_view<block_iq3_s>::template field<L::QS>(x, nblocks, ib, 8 * ib8);
        const int       qh    = *fg_soa_view<block_iq3_s>::template field<L::QH>(x, nblocks, ib, ib8);
        const uint8_t * signs = fg_soa_view<block_iq3_s>::template field<L::SG>(x, nblocks, ib, 4 * ib8);
        const float     d     = fg_soa_f16(fg_soa_view<block_iq3_s>::template field<L::D>(x, nblocks, ib)) *
            (1 + 2 * ((*fg_soa_view<block_iq3_s>::template field<L::SC>(x, nblocks, ib, ib8 / 2) >>
                       (4 * (ib8 % 2))) & 0xf));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t grid1 = iq3s_grid[qs[2 * il + 0] | ((qh << (8 - 2 * il)) & 256)];
            const uint32_t grid2 = iq3s_grid[qs[2 * il + 1] | ((qh << (7 - 2 * il)) & 256)];
            const int      sg    = signs[il];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float g1a = (float) ((grid1 >> (16 * j + 0)) & 0xff);
                const float g1b = (float) ((grid1 >> (16 * j + 8)) & 0xff);
                const float g2a = (float) ((grid2 >> (16 * j + 0)) & 0xff);
                const float g2b = (float) ((grid2 >> (16 * j + 8)) & 0xff);
                const int   si  = 2 * j;
                a[4 * il + j]     = E::make(d * ((sg & (1 << (si + 0))) ? -g1a : g1a),
                                            d * ((sg & (1 << (si + 1))) ? -g1b : g1b));
                a[4 * il + j + 2] = E::make(d * ((sg & (1 << (si + 4))) ? -g2a : g2a),
                                            d * ((sg & (1 << (si + 5))) ? -g2b : g2b));
            }
        }
    }
};

// iq3_xxs: [qs + sign/scale words][d]. The auxiliary dword is part of the
// planar qs stream, not a separate metadata stream.
template <> struct fg_soa<block_iq3_xxs> {
    static constexpr bool supported = true;
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib,
                                      const int kb, typename E::pair * a) {
        static_assert(QK_K == 256, "the iq3_xxs SoA stage assumes 8 sub-blocks per superblock");
        using L = ggml_sycl_layout<block_iq3_xxs>;
        const int       ib8   = kb % (QK_K / 32);
        const uint8_t * q3    = fg_soa_view<block_iq3_xxs>::template field<L::QS>(x, nblocks, ib, 8 * ib8);
        const uint32_t  aux32 = fg_soa_u32(
            fg_soa_view<block_iq3_xxs>::template field<L::QS>(x, nblocks, ib, QK_K / 4 + 4 * ib8));
        const float d = fg_soa_f16(fg_soa_view<block_iq3_xxs>::template field<L::D>(x, nblocks, ib)) *
                        (0.5f + (aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint8_t * grid1 = (const uint8_t *) (iq3xxs_grid + q3[2 * il + 0]);
            const uint8_t * grid2 = (const uint8_t *) (iq3xxs_grid + q3[2 * il + 1]);
            const uint8_t signs   = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
            float t[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                t[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                t[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

// iq2_xxs: [qs][d], with four grid bytes and one sign/scale dword per 32-value step.
template <> struct fg_soa<block_iq2_xxs> {
    static constexpr bool supported = true;
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib,
                                      const int kb, typename E::pair * a) {
        static_assert(QK_K == 256, "the iq2_xxs SoA stage assumes 8 sub-blocks per superblock");
        using L = ggml_sycl_layout<block_iq2_xxs>;
        const int       ib8   = kb % (QK_K / 32);
        const uint8_t * aux8  = fg_soa_view<block_iq2_xxs>::template field<L::QS>(x, nblocks, ib, 8 * ib8);
        const uint32_t  aux32 = fg_soa_u32(aux8 + 4);
        const float     d     = fg_soa_f16(fg_soa_view<block_iq2_xxs>::template field<L::D>(x, nblocks, ib)) *
                                (0.5f + (aux32 >> 28)) * 0.25f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint8_t * grid  = (const uint8_t *) (iq2xxs_grid + aux8[il]);
            const uint8_t   signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
            float t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

// iq2_xs: [qs][scales][d]. Each scale byte supplies the two nibble scales
// for adjacent 32-value steps in the superblock.
template <> struct fg_soa<block_iq2_xs> {
    static constexpr bool supported = true;
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib,
                                      const int kb, typename E::pair * a) {
        static_assert(QK_K == 256, "the iq2_xs SoA stage assumes 8 sub-blocks per superblock");
        using L = ggml_sycl_layout<block_iq2_xs>;
        const int           ib8 = kb % (QK_K / 32);
        const uint8_t *     q2  = fg_soa_view<block_iq2_xs>::template field<L::QS>(x, nblocks, ib, 8 * ib8);
        const float         db  = fg_soa_f16(fg_soa_view<block_iq2_xs>::template field<L::D>(x, nblocks, ib));
        const uint8_t       sc  = *fg_soa_view<block_iq2_xs>::template field<L::SC>(x, nblocks, ib, ib8);
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint16_t  q     = fg_soa_u16(q2 + 2 * il);
            const uint8_t * grid  = (const uint8_t *) (iq2xs_grid + (q & 511));
            const float     d     = db * (0.5f + ((sc >> (4 * (il / 2))) & 0xf)) * 0.25f;
            const uint8_t   signs = ksigns_iq2xs[q >> 9];
            float t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

// iq2_s: [qs][qh][scales][d]. The low grid-index bytes and sign bytes
// share the qs stream; qh carries the high two grid-index bits.
template <> struct fg_soa<block_iq2_s> {
    static constexpr bool supported = true;
    template <typename E>
    static __dpct_inline__ void stage(const uint8_t * x, const size_t nblocks, const size_t ib,
                                      const int kb, typename E::pair * a) {
        static_assert(QK_K == 256, "the iq2_s SoA stage assumes 8 sub-blocks per superblock");
        using L = ggml_sycl_layout<block_iq2_s>;
        const int       ib8  = kb % (QK_K / 32);
        const uint8_t * qs   = fg_soa_view<block_iq2_s>::template field<L::QS>(x, nblocks, ib);
        const int       qh   = *fg_soa_view<block_iq2_s>::template field<L::QH>(x, nblocks, ib, ib8);
        const int       sc   = *fg_soa_view<block_iq2_s>::template field<L::SC>(x, nblocks, ib, ib8);
        const float     db   = fg_soa_f16(fg_soa_view<block_iq2_s>::template field<L::D>(x, nblocks, ib));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint8_t * grid = (const uint8_t *)
                (iq2s_grid + (qs[4 * ib8 + il] | ((qh << (8 - 2 * il)) & 0x300)));
            const float d = db * (0.5f + ((sc >> (4 * (il / 2))) & 0xf)) * 0.25f;
            const uint8_t signs = qs[QK_K / 8 + 4 * ib8 + il];
            float t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};


// one SG_ROWS x BN output tile: B columns [b0, b0 + BN) of packed_b go to dst columns [n0, n1),
// n1 - n0 <= BN
template <typename S, typename block_q_t, bool reordered>
static void fused_dequant_gemm_tile(
    const block_q_t * __restrict__ x,
    const typename S::tsb * __restrict__ packed_b,
    float * __restrict__ dst,
    const int M, const int Npad, const int K, const int ldd,
    const int b0, const int n0, const int n1,
    sycl::local_accessor<typename S::tsa, 1> tile_a,
    sycl::local_accessor<float, 1> tile_c,
    const sycl::nd_item<2> & item) {
    if constexpr (fg_built<S::SG>()) {
        using EA = typename S::EA;
        using TA = typename S::ta;
        using TB = typename S::tb;
        const auto sg     = item.get_sub_group();
        const int  sg_id  = sg.get_group_id()[0];
        const int  lane   = sg.get_local_id()[0];
        const int  m0     = item.get_group(1) * S::SG_ROWS;
        const int  nstep  = K / FG_BK;
        const int  a_base = sg_id * S::SG_ROWS * FG_BK;
        const int  c_base = sg_id * S::SG_ROWS * S::BN;

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, S::TM, S::TN> acc[S::MT][S::NT];
#pragma unroll
        for (int mt = 0; mt < S::MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < S::NT; ++nt) {
                mx::joint_matrix_fill(sg, acc[mt][nt], 0.0f);
            }
        }

        // lane decodes rows lane, lane + SG, ... of the sub-group's SG_ROWS
        constexpr int         KPB     = fg_block_traits<block_q_t>::qk / FG_BK; // k steps per block
        const size_t          bpr     = K / fg_block_traits<block_q_t>::qk;
        const size_t          nblocks = (size_t) M * bpr;
        size_t                row_blk[S::RPL];
        bool                  row_ok[S::RPL];
        typename EA::pair *   a[S::RPL];
#pragma unroll
        for (int r = 0; r < S::RPL; ++r) {
            const int row = m0 + r * S::SG + lane;
            row_ok[r]  = row < M;
            row_blk[r] = (size_t) (row_ok[r] ? row : 0) * bpr;
            a[r]       = (typename EA::pair *) &tile_a[a_base + (r * S::SG + lane) * FG_BK];
        }

        const auto b_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                    sycl::access::decorated::no>(packed_b);
        const int b_stride = Npad * S::VNNI;

        const int kb_begin = (sg_id * nstep) / FG_KSPLIT;
        const int kb_end   = ((sg_id + 1) * nstep) / FG_KSPLIT;
        for (int kb = kb_begin; kb < kb_end; ++kb) {
#pragma unroll
            for (int r = 0; r < S::RPL; ++r) {
                if (row_ok[r]) {
                    if constexpr (reordered) {
                        fg_soa<block_q_t>::template stage<EA>((const uint8_t *) x, nblocks, row_blk[r] + kb / KPB, kb,
                                                              a[r]);
                    } else {
                        fg_stage_a<EA>(x + row_blk[r], kb, a[r]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < FG_BK / 2; ++j) {
                        a[r][j] = EA::make(0.0f, 0.0f);
                    }
                }
            }
            sycl::group_barrier(sg);

#pragma unroll
            for (int kt = 0; kt < FG_BK / S::TK; ++kt) {
                const int kq0 = (kb * FG_BK + kt * S::TK) / S::VNNI;
                mx::joint_matrix<sycl::sub_group, TB, mx::use::b, S::TK, S::TN, S::b_layout> sub_b[S::NT];
#pragma unroll
                for (int nt = 0; nt < S::NT; ++nt) {
                    mx::joint_matrix_load(sg, sub_b[nt], b_ptr + (size_t) kq0 * b_stride + (b0 + nt * S::TN) * S::VNNI, b_stride);
                }
#pragma unroll
                for (int mt = 0; mt < S::MT; ++mt) {
                    mx::joint_matrix<sycl::sub_group, TA, mx::use::a, S::TM, S::TK, mx::layout::row_major> sub_a;
                    mx::joint_matrix_load(sg, sub_a,
                        tile_a.template get_multi_ptr<sycl::access::decorated::no>() + a_base + (mt * S::TM) * FG_BK + kt * S::TK,
                        FG_BK);
#pragma unroll
                    for (int nt = 0; nt < S::NT; ++nt) {
                        mx::joint_matrix_mad(sg, acc[mt][nt], sub_a, sub_b[nt], acc[mt][nt]);
                    }
                }
            }
            // the next step overwrites tile_a
            sycl::group_barrier(sg);
        }

#pragma unroll
        for (int mt = 0; mt < S::MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < S::NT; ++nt) {
                mx::joint_matrix_store(sg, acc[mt][nt],
                    tile_c.template get_multi_ptr<sycl::access::decorated::no>() + c_base + (mt * S::TM) * S::BN + nt * S::TN,
                    S::BN, mx::layout::row_major);
            }
        }
        sycl::group_barrier(item.get_group());

        // sum the K splits; consecutive lanes write consecutive rows of one dst column
        for (int idx = item.get_local_linear_id(); idx < S::SG_ROWS * S::BN; idx += S::WG_SIZE) {
            const int r = idx % S::SG_ROWS;
            const int c = idx / S::SG_ROWS;
            const int m = m0 + r;
            const int n = n0 + c;
            if (m < M && n < n1) {
                float sum = 0.0f;
#pragma unroll
                for (int s = 0; s < FG_KSPLIT; ++s) {
                    sum += tile_c[s * S::SG_ROWS * S::BN + r * S::BN + c];
                }
                dst[(size_t) n * ldd + m] = sum;
            }
        }
    }
}

template <typename S, typename block_q_t, bool reordered>
static void fused_dequant_gemm_launch(const void * src0, const typename S::tsb * packed, float * dst, const int M,
                                      const int N, const int Npad, const int K, const int ldd,
                                      const int64_t groups_n, const int64_t groups_m, dpct::queue_ptr stream) {
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<typename S::tsa, 1> tile_a(FG_KSPLIT * S::SG_ROWS * FG_BK, cgh);
        sycl::local_accessor<float, 1>          tile_c(FG_KSPLIT * S::SG_ROWS * S::BN, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(groups_n, groups_m * S::WG_SIZE), sycl::range<2>(1, S::WG_SIZE)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(S::SG)]] {
                const int n0 = item.get_group(0) * S::BN;
                fused_dequant_gemm_tile<S, block_q_t, reordered>((const block_q_t *) src0, packed, dst, M, Npad, K, ldd,
                                                           n0, n0, N, tile_a, tile_c, item);
            });
    });
}

// The ESIMD grouped GEMM (fused-gemm-esimd.cpp) stands in for the 8 x SG x 16 f16/bf16
// combination: its B is packed exactly as grouped_gemm_pack_b packs it.
template <typename S> static constexpr bool fg_esimd_combo() {
    return S::TM == 8 && S::TN == S::SG && S::TK == 16 && (S::SG == 16 || S::SG == 8) &&
           std::is_same_v<typename S::ta, typename S::tb> &&
           (std::is_same_v<typename S::ta, fg_half> || std::is_same_v<typename S::ta, fg_bf16>);
}

// grouped: work-group (t, mt) is tile t of the schedule; its B columns sit at t * BN
template <typename S, typename block_q_t, bool reordered>
static void grouped_dequant_gemm_launch(const char * src0_dd, const size_t expert_stride,
                                        const ggml_sycl_gg_tile * tiles_ptr, const typename S::tsb * packed, float * dst,
                                        const int M, const int Npad, const int K, const int64_t n_tiles,
                                        const int64_t groups_m, dpct::queue_ptr stream) {
    if constexpr (fg_esimd_combo<S>() && ggml_sycl_grouped_gemm_esimd_has<block_q_t>) {
        // the register-operand ESIMD kernel, either weight layout; it declines shapes or
        // alignments it does not take and the joint_matrix kernel below runs instead
        const ggml_sycl_grouped_gemm_rows dst_rows{};
        if (ggml_sycl_grouped_gemm_esimd_enabled() &&
            ggml_sycl_grouped_gemm_esimd<block_q_t, typename S::tsb, S::SG>(src0_dd, expert_stride, tiles_ptr, packed,
                                                                            dst, M, Npad, K, dst_rows, reordered,
                                                                            n_tiles, stream)) {
            return;
        }
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<typename S::tsa, 1> tile_a(FG_KSPLIT * S::SG_ROWS * FG_BK, cgh);
        sycl::local_accessor<float, 1>          tile_c(FG_KSPLIT * S::SG_ROWS * S::BN, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_tiles, groups_m * S::WG_SIZE), sycl::range<2>(1, S::WG_SIZE)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(S::SG)]] {
                const int               t    = item.get_group(0);
                const ggml_sycl_gg_tile tile = tiles_ptr[t];
                const block_q_t *       x    = (const block_q_t *) (src0_dd + (size_t) tile.expert * expert_stride);
                fused_dequant_gemm_tile<S, block_q_t, reordered>(x, packed, dst, M, Npad, K, M, t * S::BN, tile.n0,
                                                                 tile.n1, tile_a, tile_c, item);
            });
    });
}

// src1 f32 rows -> packed [K/V][n_tiles*BN][V], tile t holds its rows [n0, n1) at columns t*BN..,
// zero past n1. One work-group transposes a PTN x PTK (n x k) slice of a tile through SLM:
// lanes load along k (coalesced), then along n (coalesced packed stores), and the tile is
// read once per k-block instead of once per (row, k) element.
template <typename S>
static void grouped_gemm_pack_b(const float * y, typename S::tsb * packed, const ggml_sycl_gg_tile * tiles, int Npad,
                                int K, dpct::queue_ptr stream) {
    using E           = typename S::EB;
    using tsb_t       = typename S::tsb;
    constexpr int V   = S::VNNI;
    constexpr int PTN = 32;
    constexpr int PTK = 32;
    constexpr int PTWG    = 256;
    constexpr int PSTRIDE = PTK + V;
    static_assert(S::BN % PTN == 0, "pack tile must divide the GEMM tile width");
    const int kqs     = K / V;
    const int nblocks = Npad / PTN;
    const int kblocks = (K + PTK - 1) / PTK;
    if (nblocks <= 0 || kblocks <= 0) {
        return;
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<tsb_t, 1> slm((size_t) PTN * PSTRIDE, cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nblocks * kblocks * PTWG), sycl::range<1>(PTWG)),
                         [=](sycl::nd_item<1> item) {
                             tsb_t *       sm  = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                             const int     lid = item.get_local_id(0);
                             const int     gid = item.get_group(0);
                             const int     cb  = gid / kblocks;
                             const int     kb  = gid - cb * kblocks;
                             const int     t   = (cb * PTN) / S::BN;
                             const ggml_sycl_gg_tile tile = tiles[t];
                             const int     col0 = cb * PTN - t * S::BN;
#pragma unroll
                             for (int base = 0; base < PTN; base += PTWG / PTK) {
                                 const int nl  = base + lid / PTK;
                                 const int kl  = lid - (lid / PTK) * PTK;
                                 const int row = tile.n0 + col0 + nl;
                                 const int k   = kb * PTK + kl;
                                 tsb_t     val{};
                                 if (row < tile.n1 && k < K) {
                                     val = E::cvt(y[(size_t) row * K + k]);
                                 }
                                 sm[nl * PSTRIDE + kl] = val;
                             }
                             sycl::group_barrier(item.get_group());
                             constexpr int stores = PTN * (PTK / V);
                             for (int idx = lid; idx < stores; idx += PTWG) {
                                 const int nl  = idx & (PTN - 1);
                                 const int kql = idx / PTN;
                                 const int n   = cb * PTN + nl;
                                 const int kq  = kb * (PTK / V) + kql;
                                 if (kq < kqs) {
                                     tsb_t * out = packed + ((size_t) kq * Npad + n) * V;
#pragma unroll
                                     for (int v = 0; v < V; ++v) {
                                         out[v] = sm[nl * PSTRIDE + kql * V + v];
                                     }
                                 }
                             }
                         });
    });
}

// q8_0 and the k-quants take only the grouped path. The plain kernel decodes A again for every BN columns
// of a dense batch, and for these formats that costs more than the one dequantization of the library GEMM.
template <typename T> static constexpr bool fg_plain_ok() {
    return !std::is_same_v<T, block_q8_0> && !std::is_same_v<T, block_q4_K> && !std::is_same_v<T, block_q5_K> &&
           !std::is_same_v<T, block_q6_K>;
}

template <typename T, bool R> struct fg_tag {
    using type                     = T;
    static constexpr bool reordered = R;
};

// calls f(fg_tag<block_q_t, reordered>{}) for the weight format and layout; false if it has no A stage
template <typename T, typename F> static bool fg_visit_layout(bool reordered, F && f) {
    if (!reordered) {
        f(fg_tag<T, false>{});
        return true;
    }
    if constexpr (fg_soa<T>::supported) {
        f(fg_tag<T, true>{});
        return true;
    }
    return false;
}

template <typename F> static bool fg_visit_type(ggml_type type, bool reordered, F && f) {
    switch (type) {
        case GGML_TYPE_IQ4_NL:  return fg_visit_layout<block_iq4_nl>(reordered, f);
        case GGML_TYPE_IQ3_S:   return fg_visit_layout<block_iq3_s>(reordered, f);
        case GGML_TYPE_IQ4_XS:  return fg_visit_layout<block_iq4_xs>(reordered, f);
        case GGML_TYPE_IQ3_XXS: return fg_visit_layout<block_iq3_xxs>(reordered, f);
        case GGML_TYPE_IQ2_XXS: return fg_visit_layout<block_iq2_xxs>(reordered, f);
        case GGML_TYPE_IQ2_XS:  return fg_visit_layout<block_iq2_xs>(reordered, f);
        case GGML_TYPE_IQ2_S:   return fg_visit_layout<block_iq2_s>(reordered, f);
        case GGML_TYPE_IQ1_S:   return fg_visit_layout<block_iq1_s>(reordered, f);
        case GGML_TYPE_IQ1_M:   return fg_visit_layout<block_iq1_m>(reordered, f);
        case GGML_TYPE_Q8_0:    return fg_visit_layout<block_q8_0>(reordered, f);
        case GGML_TYPE_Q4_K:    return fg_visit_layout<block_q4_K>(reordered, f);
        case GGML_TYPE_Q5_K:    return fg_visit_layout<block_q5_K>(reordered, f);
        case GGML_TYPE_Q6_K:    return fg_visit_layout<block_q6_K>(reordered, f);
        default:                return false;
    }
}

// Move a grouped call whose weight the ESIMD kernel covers to that kernel's combination
// (8 x SG x 16, same operand type and sub-group size), whatever GGML_SYCL_XMX_GATHER_SHAPES
// allows: the shape bits choose among joint_matrix tiles. A call the ESIMD kernel then
// declines runs that combination's joint_matrix kernel.
static int fg_esimd_remap(dpct::queue_ptr stream, int combo, ggml_type src0_type, bool reordered) {
    if (combo < 0 || !ggml_sycl_grouped_gemm_esimd_enabled()) {
        return combo;
    }
    bool covered = false;
    fg_visit_type(src0_type, reordered, [&](auto tag) {
        covered = ggml_sycl_grouped_gemm_esimd_has<typename decltype(tag)::type>;
    });
    if (!covered) {
        return combo;
    }
    int target = -1;
    fg_visit_combo(combo, [&](auto s) {
        using S = decltype(s);
        if constexpr (std::is_same_v<typename S::ta, typename S::tb> &&
                      (std::is_same_v<typename S::ta, fg_half> || std::is_same_v<typename S::ta, fg_bf16>)) {
            for (int idx = 0; idx < FG_N_COMBOS; ++idx) {
                fg_visit_combo(idx, [&](auto t) {
                    using U = decltype(t);
                    if constexpr (fg_esimd_combo<U>() && U::SG == S::SG && std::is_same_v<typename U::ta, typename S::ta>) {
                        target = idx;
                    }
                });
            }
        }
    });
    if (target < 0 || target == combo || !(fg_device_combos(stream->get_device()) & (1 << target))) {
        return combo;
    }
    return target;
}

template <typename S>
static bool fg_fused_run(ggml_type src0_type, bool reordered, const void * src0, const void * src1,
                         ggml_type src1_type, float * dst, int64_t M, int64_t N, int64_t K, int64_t ldd,
                         ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    const int64_t groups_n = (N + S::BN - 1) / S::BN;
    const int64_t groups_m = (M + S::SG_ROWS - 1) / S::SG_ROWS;
    const int     Npad     = (int) (groups_n * S::BN);

    // src1 is read in its own type: one pass, converted in registers only if B differs
    ggml_sycl_pool_alloc<typename S::tsb> packed_b(pool, (size_t) K * Npad);
    if (src1_type == GGML_TYPE_F16) {
        fused_gemm_pack_b<typename S::EB>((const sycl::half *) src1, packed_b.get(), (int) N, Npad, (int) K, stream);
    } else if (src1_type == GGML_TYPE_BF16) {
        fused_gemm_pack_b<typename S::EB>((const fg_bf16 *) src1, packed_b.get(), (int) N, Npad, (int) K, stream);
    } else {
        fused_gemm_pack_b<typename S::EB>((const float *) src1, packed_b.get(), (int) N, Npad, (int) K, stream);
    }

    const typename S::tsb * packed = packed_b.get();
    return fg_visit_type(src0_type, reordered, [&](auto tag) {
        using T         = decltype(tag);
        using block_q_t = typename T::type;
        if constexpr (fg_plain_ok<block_q_t>()) {
            fused_dequant_gemm_launch<S, block_q_t, T::reordered>(src0, packed, dst, (int) M, (int) N, Npad,
                                                                  (int) K, (int) ldd, groups_n, groups_m, stream);
        }
    });
}

// A single-token Qwen4 HC projection has N=1, while the smallest ARL-H BF16 DPAS
// tile is 8x8x16. We replicate the activation into the eight B columns; each output
// row then has eight identical results, and column zero is written back.
//
// Preserve F32 activation precision by splitting x into three BF16 components:
//   hi  = bf16(x)
//   mid = bf16(x - hi)
//   lo  = bf16((x - hi) - mid)
// Their sum retains approximately the full F32 significand. The three DPAS products
// share one loaded weight tile and accumulate into the same FP32 accumulator.
template <int SPLITS> class fg_bf16_hc_dpas_matvec_kernel;

template <int SPLITS>
static void fg_bf16_hc_dpas_matvec_launch(const void * weights, const float * x, float * y,
                                          int M, int K, dpct::queue_ptr stream) {
    using bf16_t = sycl::ext::oneapi::bfloat16;
    constexpr int SG = 8;
    constexpr int TM = 8;
    constexpr int TN = 8;
    constexpr int TK = 16;
    constexpr int WG = SPLITS * SG;
    constexpr int TILE_A = TM * TK;
    constexpr int TILE_B = TN * TK;
    const int tiles_m = (M + TM - 1) / TM;
    const int k_per_split = K / SPLITS;
    const bf16_t * w = static_cast<const bf16_t *>(weights);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<bf16_t, 1> tile_a(SPLITS * TILE_A, cgh);
        sycl::local_accessor<bf16_t, 1> tile_hi(SPLITS * TILE_B, cgh);
        sycl::local_accessor<bf16_t, 1> tile_mid(SPLITS * TILE_B, cgh);
        sycl::local_accessor<bf16_t, 1> tile_lo(SPLITS * TILE_B, cgh);
        sycl::local_accessor<float, 1> partials(SPLITS * TM * TN, cgh);

        cgh.parallel_for<fg_bf16_hc_dpas_matvec_kernel<SPLITS>>(
            sycl::nd_range<1>(sycl::range<1>((size_t) tiles_m * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                const auto sg = item.get_sub_group();
                const int row0 = (int) item.get_group(0) * TM;
                const int split = (int) sg.get_group_id()[0];
                const int lane = (int) sg.get_local_id()[0];

                const auto w_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                            sycl::access::decorated::no>(w);
                auto a_ptr = tile_a.template get_multi_ptr<sycl::access::decorated::no>();
                auto hi_ptr = tile_hi.template get_multi_ptr<sycl::access::decorated::no>();
                auto mid_ptr = tile_mid.template get_multi_ptr<sycl::access::decorated::no>();
                auto lo_ptr = tile_lo.template get_multi_ptr<sycl::access::decorated::no>();
                auto partial_ptr = partials.template get_multi_ptr<sycl::access::decorated::no>();

                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc;
                mx::joint_matrix_fill(sg, acc, 0.0f);

                const int k_begin = split * k_per_split;
                const int k_end = k_begin + k_per_split;
                for (int k0 = k_begin; k0 < k_end; k0 += TK) {
                    const float x0 = x[k0 + 2 * lane];
                    const float x1 = x[k0 + 2 * lane + 1];

                    const bf16_t hi0 = bf16_t(x0);
                    const bf16_t hi1 = bf16_t(x1);
                    const float r10 = x0 - (float) hi0;
                    const float r11 = x1 - (float) hi1;
                    const bf16_t mid0 = bf16_t(r10);
                    const bf16_t mid1 = bf16_t(r11);
                    const bf16_t lo0 = bf16_t(r10 - (float) mid0);
                    const bf16_t lo1 = bf16_t(r11 - (float) mid1);

                    // B uses the same VNNI-packed layout as fused_gemm_pack_b():
                    // [K/2][N][2]. Replicate the vector into all eight N columns.
                    for (int n = 0; n < TN; ++n) {
                        const int b = split * TILE_B + lane * (TN * 2) + n * 2;
                        hi_ptr[b] = hi0;
                        hi_ptr[b + 1] = hi1;
                        mid_ptr[b] = mid0;
                        mid_ptr[b + 1] = mid1;
                        lo_ptr[b] = lo0;
                        lo_ptr[b + 1] = lo1;
                    }
                    sycl::group_barrier(sg);

                    mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major> a;
                    if (row0 + TM <= M) {
                        mx::joint_matrix_load(sg, a, w_ptr + (size_t) row0 * K + k0, K);
                    } else {
                        // The 260-row HC down projection has a four-row tail. Stage
                        // this final tile and zero the invalid rows before the DPAS load.
                        const int row = row0 + lane;
                        for (int j = 0; j < TK; ++j) {
                            a_ptr[split * TILE_A + lane * TK + j] =
                                row < M ? w[(size_t) row * K + k0 + j] : bf16_t(0.0f);
                        }
                        sycl::group_barrier(sg);
                        mx::joint_matrix_load(sg, a, a_ptr + split * TILE_A, TK);
                    }

                    mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::ext_intel_packed> b_hi;
                    mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::ext_intel_packed> b_mid;
                    mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, mx::layout::ext_intel_packed> b_lo;
                    mx::joint_matrix_load(sg, b_hi, hi_ptr + split * TILE_B, TN * 2);
                    mx::joint_matrix_load(sg, b_mid, mid_ptr + split * TILE_B, TN * 2);
                    mx::joint_matrix_load(sg, b_lo, lo_ptr + split * TILE_B, TN * 2);
                    mx::joint_matrix_mad(sg, acc, a, b_hi, acc);
                    mx::joint_matrix_mad(sg, acc, a, b_mid, acc);
                    mx::joint_matrix_mad(sg, acc, a, b_lo, acc);
                    sycl::group_barrier(sg);
                }

                mx::joint_matrix_store(sg, acc, partial_ptr + split * TM * TN, TN, mx::layout::row_major);
                sycl::group_barrier(item.get_group());

                // Only subgroup zero emits the final row sums. The other seven columns
                // are equivalent replicas; split partials are reduced in FP32 here.
                if (split == 0 && row0 + lane < M) {
                    float sum = 0.0f;
                    for (int s = 0; s < SPLITS; ++s) {
                        sum += partial_ptr[s * TM * TN + lane * TN];
                    }
                    y[row0 + lane] = sum;
                }
            });
    });
}

bool ggml_sycl_bf16_hc_dpas_matvec(const void * weights, const float * x, float * y,
                                    int M, int K, dpct::queue_ptr stream) {
#if defined(__INTEL_LLVM_COMPILER) && defined(GGML_SYCL_HAS_BF16)
    if (stream == nullptr || weights == nullptr || x == nullptr || y == nullptr) {
        return false;
    }
    const bool down_shape = M == 260 && K == 8192;
    const bool up_shape = M == 8192 && K == 256;
    if (!down_shape && !up_shape) {
        return false;
    }
    if ((fg_device_combos(stream->get_device()) & (1 << 7)) == 0) {
        return false;
    }
    if constexpr (fg_built<8>()) {
        if (down_shape) {
            fg_bf16_hc_dpas_matvec_launch<4>(weights, x, y, M, K, stream);
        } else {
            fg_bf16_hc_dpas_matvec_launch<1>(weights, x, y, M, K, stream);
        }
        return true;
    }
#else
    GGML_UNUSED(weights);
    GGML_UNUSED(x);
    GGML_UNUSED(y);
    GGML_UNUSED(M);
    GGML_UNUSED(K);
    GGML_UNUSED(stream);
#endif
    return false;
}

bool ggml_sycl_fused_dequant_gemm_supported(ggml_type src0_type, bool src0_reordered, ggml_type src1_type,
                                            int32_t src1_prec, int64_t M, int64_t N, int64_t K, int64_t ldd,
                                            dpct::queue_ptr stream) {
    bool plain_ok = false;
    fg_visit_type(src0_type, false, [&](auto tag) { plain_ok = fg_plain_ok<typename decltype(tag)::type>(); });
    if (!stream || g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type) || !plain_ok ||
        !fg_visit_type(src0_type, src0_reordered, [](auto) {})) {
        return false;
    }
    if (src1_type != GGML_TYPE_F32 && src1_type != GGML_TYPE_F16 && src1_type != GGML_TYPE_BF16) {
        return false;
    }
    if (!ggml_sycl_fused_dequant_gemm_shape_ok(src0_type, M, N, K, ldd)) {
        return false;
    }
    return fg_pick_combo(stream, src1_type, src1_prec) >= 0;
}

bool ggml_sycl_fused_dequant_gemm(ggml_type src0_type, bool src0_reordered, const void * src0, const void * src1,
                                  ggml_type src1_type, int32_t src1_prec, float * dst, int64_t M, int64_t N,
                                  int64_t K, int64_t ldd, ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    // every BN columns dequantize A again, so wide N is left to the library GEMM
    if (!ggml_sycl_fused_dequant_gemm_supported(src0_type, src0_reordered, src1_type, src1_prec, M, N, K, ldd, stream)) {
        return false;
    }
    const int combo = fg_pick_combo(stream, src1_type, src1_prec);
    if (combo < 0) {
        return false;
    }
    bool launched = false;
    fg_visit_combo(combo, [&](auto s) {
        launched = fg_fused_run<decltype(s)>(src0_type, src0_reordered, src0, src1, src1_type, dst, M, N, K, ldd,
                                              pool, stream);
    });
    return launched;
}

template <typename S>
static bool fg_grouped_run(ggml_type src0_type, bool reordered, const void * src0_base, size_t expert_stride,
                           const float * src1, float * dst, const int64_t * expert_row_offsets, int64_t n_as, int64_t M,
                           int64_t K, std::vector<ggml_sycl_gg_tile> & tiles, ggml_sycl_pool & pool,
                           dpct::queue_ptr stream) {
    // the host knows every slice, so it lays out the work-groups: no search on the device
    tiles.clear();
    for (int64_t e = 0; e < n_as; ++e) {
        const int64_t end = expert_row_offsets[e + 1];
        for (int64_t n0 = expert_row_offsets[e]; n0 < end; n0 += S::BN) {
            tiles.push_back({ (int32_t) e, (int32_t) n0, (int32_t) std::min<int64_t>(n0 + S::BN, end) });
        }
    }
    const int64_t n_tiles  = tiles.size();
    const int64_t groups_m = (M + S::SG_ROWS - 1) / S::SG_ROWS;
    const int     Npad     = (int) (n_tiles * S::BN);

    const int64_t max_tiles = grouped_gemm_max_tiles(expert_row_offsets[n_as], n_as, S::BN);
    GGML_ASSERT(n_tiles <= max_tiles);
    ggml_sycl_pool_alloc<ggml_sycl_gg_tile> tiles_dev(pool, max_tiles);
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(tiles_dev.get(), tiles.data(), n_tiles * sizeof(ggml_sycl_gg_tile))));

    ggml_sycl_pool_alloc<typename S::tsb> packed_b(pool, (size_t) K * max_tiles * S::BN);
    grouped_gemm_pack_b<S>(src1, packed_b.get(), tiles_dev.get(), Npad, (int) K, stream);

    const typename S::tsb *   packed    = packed_b.get();
    const ggml_sycl_gg_tile * tiles_ptr = tiles_dev.get();
    const char *              src0_dd   = (const char *) src0_base;
    return fg_visit_type(src0_type, reordered, [&](auto tag) {
        using T = decltype(tag);
        grouped_dequant_gemm_launch<S, typename T::type, T::reordered>(src0_dd, expert_stride, tiles_ptr, packed, dst,
                                                                       (int) M, Npad, (int) K, n_tiles, groups_m,
                                                                       stream);
    });
}

// Large-batch Q4_K/Q5_K MoE prefill path adapted from the engine's xmxg::iq_xmx_grouped
// implementation (engine/sycl/src/kernels/cuda/iq_kernels.dp.cpp).
// Unlike the small grouped path above,
// this uses 64/128-row x 128-output tiles and decodes the GGUF weights directly into SLM. It is
// intended for the large-row regime where the existing grouped path deliberately declines and
// the caller otherwise launches a separate library GEMM for each expert.
namespace fg_xmxg {
#if !defined(GGML_SYCL_XMX_AOT_SG) || GGML_SYCL_XMX_AOT_SG == 8
constexpr int SG = 8;
constexpr int MAX_EXPERTS = 16;
struct group {
    int32_t expert[MAX_EXPERTS];
    int32_t off[MAX_EXPERTS + 1];
    int32_t n;
};

// One workgroup consumes one descriptor. row_start is the absolute row in the
// compact expert-sorted activation/output buffers, not an expert-relative row.
struct tile_desc {
    int32_t expert;
    int32_t row_start;
    int32_t rows;
};
static_assert(std::is_trivially_copyable_v<tile_desc>);
template <int SGM_, int SGN_, int MT_, int NT_> struct config {
    static constexpr int SGM = SGM_, SGN = SGN_, MT = MT_, NT = NT_;
    static constexpr int KS = 32, BM = SGM * MT * 8, BN = SGN * NT * SG, WG = SGM * SGN * SG;
};
using tiny_config  = config<1, 16, 1, 1>; // 8 x 128, short decode/verification batches
using small_config = config<2, 8, 4, 2>;  // 64 x 128, 16 subgroups of 8
using large_config = config<4, 4, 4, 4>;  // 128 x 128, 16 subgroups of 8

static inline void scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <typename T, bool REORDERED, bool Q5, bool IQ3XXS = false>
static inline void decode8(const uint8_t * w, int64_t blocks, int64_t ibs, int ib32, int sub, T * dst) {
    if constexpr (IQ3XXS) {
        // IQ3_XXS stores 64 codebook-index bytes followed by 32 packed scale/sign
        // bytes in qs[96]. The reordered SoA layout keeps all 96 qs bytes per block
        // contiguous and moves only the FP16 block scale to a trailing array.
        const uint8_t * qs;
        float d;
        if constexpr (REORDERED) {
            constexpr size_t QS_BYTES = 3 * QK_K / 8;
            qs = w + (size_t) ibs * QS_BYTES;
            d = (float) ((const sycl::half *) (w + (size_t) blocks * QS_BYTES))[ibs];
        } else {
            const block_iq3_xxs * blk = (const block_iq3_xxs *) w + ibs;
            qs = blk->qs;
            d = (float) blk->d;
        }

        // Use byte assembly rather than an unaligned uint32_t load: in the raw
        // GGUF block the qs array begins immediately after the 16-bit d field.
        const uint8_t * ss = qs + QK_K / 4 + 4 * ib32;
        const uint32_t aux32 = (uint32_t) ss[0] |
                               ((uint32_t) ss[1] << 8) |
                               ((uint32_t) ss[2] << 16) |
                               ((uint32_t) ss[3] << 24);
        const float db = d * (0.5f + (float) (aux32 >> 28)) * 0.5f;
        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * sub)) & 127];
        const uint8_t * grid1 = (const uint8_t *) (iq3xxs_grid + qs[8 * ib32 + 2 * sub + 0]);
        const uint8_t * grid2 = (const uint8_t *) (iq3xxs_grid + qs[8 * ib32 + 2 * sub + 1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sign1 = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
            const float sign2 = (signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
            dst[j]     = (T) (db * (float) grid1[j] * sign1);
            dst[j + 4] = (T) (db * (float) grid2[j] * sign2);
        }
    } else {
        const uint8_t * qs;
        const uint8_t * qh = nullptr;
        const uint8_t * scales;
        sycl::half2 dm;
        if constexpr (Q5) {
            if constexpr (REORDERED) {
                const size_t ql_bytes = (size_t) blocks * (QK_K / 2);
                const size_t qh_bytes = (size_t) blocks * (QK_K / 8);
                qs = w + (size_t) ibs * (QK_K / 2);
                qh = w + ql_bytes + (size_t) ibs * (QK_K / 8);
                scales = w + ql_bytes + qh_bytes + (size_t) ibs * K_SCALE_SIZE;
                dm = ((const sycl::half2 *) (w + ql_bytes + qh_bytes + (size_t) blocks * K_SCALE_SIZE))[ibs];
            } else {
                const block_q5_K * b = (const block_q5_K *) w + ibs;
                qs = b->qs;
                qh = b->qh;
                scales = b->scales;
                dm = b->dm;
            }
        } else {
            if constexpr (REORDERED) {
                const size_t q_bytes = (size_t) blocks * (QK_K / 2);
                qs = w + (size_t) ibs * (QK_K / 2);
                scales = w + q_bytes + (size_t) ibs * K_SCALE_SIZE;
                dm = ((const sycl::half2 *) (w + q_bytes + (size_t) blocks * K_SCALE_SIZE))[ibs];
            } else {
                const block_q4_K * b = (const block_q4_K *) w + ibs;
                qs = b->qs;
                scales = b->scales;
                dm = b->dm;
            }
        }
        uint8_t sc, m;
        scale_min_k4(ib32, scales, sc, m);
        const float d = (float) dm[0] * sc;
        const float min = (float) dm[1] * m;
        const uint8_t * ql = qs + 32 * (ib32 >> 1) + 8 * sub;
        const uint8_t * qh8 = nullptr;
        if constexpr (Q5) qh8 = qh + 8 * sub;
        const uint8_t hm = (uint8_t) (1u << ib32);
    #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (ib32 & 1) ? (ql[j] >> 4) : (ql[j] & 0x0f);
            if constexpr (Q5) q |= (qh8[j] & hm) ? 16 : 0;
            dst[j] = (T) (d * q - min);
        }
    }
}

// Stage one K-slice of activations and decoded Q4_K/Q5_K weights into a selected
// SLM bank. The double-buffered path uses this helper to prepare K+1 in the bank
// that is not being consumed by the current XMX operations.
template <class C, typename T, bool REORDERED, bool Q5, bool MAPPED_INPUT, bool IQ3XXS = false>
static inline void stage_swiglu_k_tile(
        int lid, int rows, int n0, int K, int k0,
        const T * X, const T * Xe, const int32_t * src_rows,
        const uint8_t * weights, int blocks, int weight_row_offset,
        T * pa, T * pb) {
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS;
    constexpr int WG = C::WG, LDA = KS + 8, LDB = KS + 8;
    constexpr int VA = BM * KS / 8;

    for (int v = lid; v < VA; v += WG) {
        const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
        if (r < rows) {
            if constexpr (MAPPED_INPUT) {
                const T * Xr = X + (size_t) src_rows[r] * K;
#pragma unroll
                for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xr[k0 + c + j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xe[(size_t) r * K + k0 + c + j];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = (T) 0.0f;
        }
    }
    for (int v = lid; v < BN * 4; v += WG) {
        const int r = v >> 2, sub = v & 3, nr = weight_row_offset + n0 + r;
        const int64_t flat = (int64_t) nr * K + k0;
        const int64_t ibs = flat >> 8;
        const int ib32 = (int) ((flat & 255) >> 5);
        decode8<T, REORDERED, Q5, IQ3XXS>(weights, blocks, ibs, ib32, sub, pb + (size_t) r * LDB + 8 * sub);
    }
}

// This experiment is deliberately opt-in. It adds a second A/B SLM bank and stages
// the next K slice between the two 16-wide DPAS operations of the current 32-wide
// slice. Set GGML_SYCL_MOE_GLU_XMX_DOUBLE_BUFFER=1 to enable it; unset/0 preserves
// the established single-buffer kernel for clean A/B measurements.
static bool xmxg_swiglu_double_buffer_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SYCL_MOE_GLU_XMX_DOUBLE_BUFFER");
        const bool result = value != nullptr && std::atoi(value) != 0;
        GGML_LOG_INFO("GGML_SYCL_MOE_GLU_XMX_DOUBLE_BUFFER: %d (%s; default OFF, set to 1 to opt in)\n",
                      result ? 1 : 0, value == nullptr ? "default" : "environment override");
        return result;
    }();
    return enabled;
}

// Experimental BM8 scheduler for short MoE decode/verification batches.
// Default OFF: existing single-token decode and large-prefill heuristics remain unchanged.
static bool small_batch_xmx_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SYCL_MOE_XMXG_SMALL_BATCH");
        const bool result = value != nullptr && std::atoi(value) != 0;
        GGML_LOG_INFO("GGML_SYCL_MOE_XMXG_SMALL_BATCH: %d (%s; default OFF, set to 1 to opt in)\n",
                      result ? 1 : 0, value == nullptr ? "default" : "environment override");
        return result;
    }();
    return enabled;
}

template <class C>
static void append_tiles(const group & gp, std::vector<tile_desc> & tiles) {
    for (int i = 0; i < gp.n; ++i) {
        const int32_t end = gp.off[i + 1];
        for (int32_t row = gp.off[i]; row < end; row += C::BM) {
            tiles.push_back({ gp.expert[i], row, std::min<int32_t>(C::BM, end - row) });
        }
    }
}

template <typename T, bool REORDERED, bool Q5, bool SUMMED, bool IQ3XXS = false, bool RELU_SQR = false> class tiny_kernel;
template <typename T, bool REORDERED, bool Q5, bool SUMMED, bool IQ3XXS = false, bool RELU_SQR = false> class small_kernel;
template <typename T, bool REORDERED, bool Q5, bool SUMMED, bool IQ3XXS = false, bool RELU_SQR = false> class large_kernel;
template <class C, class Name, typename T, bool REORDERED, bool Q5, bool SUMMED, bool IQ3XXS = false, bool RELU_SQR = false>
static void launch(sycl::queue & q, const tile_desc * tiles, const void * src0_base, size_t expert_stride,
                   const T * X, float * Y, int blocks, int ntiles, int N, int K,
                   const mmid_row_mapping * row_mapping, const float * route_weights,
                   int n_ids, float * sum_dst, float relu_sqr_scale_in,
                   float relu_sqr_scale_out, bool relu_sqr_has_clamp) {
    static_assert(!(SUMMED && RELU_SQR), "weighted down-sum and ReLU-squared epilogue are mutually exclusive");
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS, WG = C::WG, TN = SG;
    constexpr int LDA = KS + 8, LDB = KS + 8;
    const int nb = N / BN;
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    q.submit([&](sycl::handler & h) {
        // SUMMED and RELU_SQR store one 8x8 result per subgroup in A-bank scratch.
        // BM8 needs a larger scratch allocation than its activation tile alone.
        constexpr size_t OUTPUT_SCRATCH_ELEMS = (size_t) (WG / SG) * 8 * TN * sizeof(float) / sizeof(T);
        constexpr size_t SA_ELEMS = (SUMMED || RELU_SQR) &&
                                    OUTPUT_SCRATCH_ELEMS > (size_t) BM * LDA
                                  ? OUTPUT_SCRATCH_ELEMS : (size_t) BM * LDA;
        sycl::local_accessor<T, 1> sa(SA_ELEMS, h), sb(BN * LDB, h);
        h.parallel_for<Name>(sycl::nd_range<2>({(size_t) ntiles, (size_t) nb * WG}, {1, (size_t) WG}), props,
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int t = (int) it.get_group(0);
            const tile_desc tile = tiles[t];
            const int e = tile.expert;
            const int row_start = tile.row_start;
            const int rows = tile.rows;
            const T * Xe = X + (size_t) row_start * K;
            float * Ye = nullptr;
            if constexpr (!SUMMED) {
                Ye = Y + (size_t) row_start * N;
            }
            const uint8_t * w = (const uint8_t *) src0_base + (size_t) e * expert_stride;
            const int n0 = (int) it.get_group(1) * BN;
            const int lid = (int) it.get_local_id(1), sgid = lid / SG;
            const int sgm = sgid / C::SGN, sgn = sgid % C::SGN;
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, TN> acc[C::MT][C::NT];
            for (int i = 0; i < C::MT; ++i)
                for (int j = 0; j < C::NT; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0.0f);
            T * pa = sa.template get_multi_ptr<sycl::access::decorated::no>().get();
            T * pb = sb.template get_multi_ptr<sycl::access::decorated::no>().get();
            for (int k0 = 0; k0 < K; k0 += KS) {
                constexpr int VA = BM * KS / 8;
                for (int v = lid; v < VA; v += WG) {
                    const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                    if (r < rows) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xe[(size_t) r * K + k0 + c + j];
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = (T) 0.0f;
                    }
                }
                // Decode each output row's next 32 quantized values directly into the B tile.
                for (int v = lid; v < BN * 4; v += WG) {
                    const int r = v >> 2, sub = v & 3, nr = n0 + r;
                    const int64_t flat = (int64_t) nr * K + k0;
                    const int64_t ibs = flat >> 8;
                    const int ib32 = (int) ((flat & 255) >> 5);
                    decode8<T, REORDERED, Q5, IQ3XXS>(w, blocks, ibs, ib32, sub, pb + (size_t) r * LDB + 8 * sub);
                }
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < KS; kk += 16) {
                    mx::joint_matrix<sycl::sub_group, T, mx::use::a, 8, 16, mx::layout::row_major> am[C::MT];
                    mx::joint_matrix<sycl::sub_group, T, mx::use::b, 16, TN, mx::layout::col_major> bm[C::NT];
                    for (int i = 0; i < C::MT; ++i)
                        mx::joint_matrix_load(sg, am[i], sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                                   (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                    for (int j = 0; j < C::NT; ++j)
                        mx::joint_matrix_load(sg, bm[j], sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                                   (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                    for (int i = 0; i < C::MT; ++i)
                        for (int j = 0; j < C::NT; ++j) mx::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);
                }
                sycl::group_barrier(it.get_group());
            }
            for (int i = 0; i < C::MT; ++i) {
                const int r = sgm * C::MT * 8 + i * 8;
                if (r >= rows) continue;
                for (int j = 0; j < C::NT; ++j) {
                    const int c = n0 + sgn * C::NT * TN + j * TN;
                    if constexpr (RELU_SQR) {
                        // Apply the model's F32 SCALE/TANH/SCALE/RELU/SQR activation while the
                        // XMX accumulator tile is still in subgroup-local scratch. The output
                        // tensor therefore receives the activated values directly.
                        float * st = reinterpret_cast<float *>(pa) + sgid * 8 * TN;
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                            TN, mx::layout::row_major);
                        sycl::group_barrier(sg);
                        const int lim = sycl::min(8, rows - r);
                        const int ln = (int) sg.get_local_linear_id();
                        for (int rr = 0; rr < lim; ++rr) {
                            float value = st[rr * TN + ln];
                            if (relu_sqr_has_clamp) {
                                value = value * relu_sqr_scale_in;
                                value = sycl::tanh(value);
                                value = value * relu_sqr_scale_out;
                            }
                            value = sycl::fmax(value, 0.0f);
                            Ye[(size_t) (r + rr) * N + c + ln] = value * value;
                        }
                        sycl::group_barrier(sg);
                    } else if constexpr (SUMMED) {
                        // The down projection is already weighted by its route coefficient here.
                        // Store the 8x8 accumulator into per-subgroup SLM, then atomically add each
                        // routed row into its token's final output. This avoids materializing the
                        // [M, n_expert_used, n_tokens] product tensor.
                        float * st = reinterpret_cast<float *>(pa) + sgid * 8 * TN;
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                            TN, mx::layout::row_major);
                        sycl::group_barrier(sg);
                        const int lim = sycl::min(8, rows - r);
                        const int ln = (int) sg.get_local_linear_id();
                        for (int rr = 0; rr < lim; ++rr) {
                            const int compact_row = row_start + r + rr;
                            const mmid_row_mapping mapping = row_mapping[compact_row];
                            const float weight = route_weights[(int64_t) mapping.i2 * n_ids + mapping.i1];
                            const float value = st[rr * TN + ln] * weight;
                            float * out = sum_dst + (int64_t) mapping.i2 * N + c + ln;
                            sycl::atomic_ref<float, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space> atom(*out);
                            atom.fetch_add(value);
                        }
                        sycl::group_barrier(sg);
                    } else if (r + 8 <= rows) {
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                Ye + (size_t) r * N + c), N, mx::layout::row_major);
                    } else {
                        float * st = reinterpret_cast<float *>(pa) + sgid * 8 * TN;
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                            TN, mx::layout::row_major);
                        sycl::group_barrier(sg);
                        const int lim = rows - r, ln = (int) sg.get_local_linear_id();
                        for (int rr = 0; rr < lim; ++rr) Ye[(size_t) (r + rr) * N + c + ln] = st[rr * TN + ln];
                        sycl::group_barrier(sg);
                    }
                }
            }
        });
    });
}

template <class C, typename T, bool Q5, bool SUMMED, bool IQ3XXS = false, bool RELU_SQR = false>
static void launch_layout(sycl::queue & q, const tile_desc * tiles, const void * src0_base,
                          size_t expert_stride, const T * X, float * Y, int blocks,
                          int ntiles, int N, int K, bool reordered,
                          const mmid_row_mapping * row_mapping, const float * route_weights,
                          int n_ids, float * sum_dst, float relu_sqr_scale_in,
                          float relu_sqr_scale_out, bool relu_sqr_has_clamp) {
    if (reordered) {
        if constexpr (std::is_same_v<C, tiny_config>) {
            launch<C, tiny_kernel<T, true, Q5, SUMMED, IQ3XXS, RELU_SQR>, T, true, Q5, SUMMED, IQ3XXS, RELU_SQR>(q, tiles, src0_base, expert_stride,
                X, Y, blocks, ntiles, N, K, row_mapping, route_weights, n_ids, sum_dst,
                relu_sqr_scale_in, relu_sqr_scale_out, relu_sqr_has_clamp);
        } else if constexpr (std::is_same_v<C, small_config>) {
            launch<C, small_kernel<T, true, Q5, SUMMED, IQ3XXS, RELU_SQR>, T, true, Q5, SUMMED, IQ3XXS, RELU_SQR>(q, tiles, src0_base, expert_stride,
                X, Y, blocks, ntiles, N, K, row_mapping, route_weights, n_ids, sum_dst,
                relu_sqr_scale_in, relu_sqr_scale_out, relu_sqr_has_clamp);
        } else {
            launch<C, large_kernel<T, true, Q5, SUMMED, IQ3XXS, RELU_SQR>, T, true, Q5, SUMMED, IQ3XXS, RELU_SQR>(q, tiles, src0_base, expert_stride,
                X, Y, blocks, ntiles, N, K, row_mapping, route_weights, n_ids, sum_dst,
                relu_sqr_scale_in, relu_sqr_scale_out, relu_sqr_has_clamp);
        }
    } else {
        if constexpr (std::is_same_v<C, tiny_config>) {
            launch<C, tiny_kernel<T, false, Q5, SUMMED, IQ3XXS, RELU_SQR>, T, false, Q5, SUMMED, IQ3XXS, RELU_SQR>(q, tiles, src0_base, expert_stride,
                X, Y, blocks, ntiles, N, K, row_mapping, route_weights, n_ids, sum_dst,
                relu_sqr_scale_in, relu_sqr_scale_out, relu_sqr_has_clamp);
        } else if constexpr (std::is_same_v<C, small_config>) {
            launch<C, small_kernel<T, false, Q5, SUMMED, IQ3XXS, RELU_SQR>, T, false, Q5, SUMMED, IQ3XXS, RELU_SQR>(q, tiles, src0_base, expert_stride,
                X, Y, blocks, ntiles, N, K, row_mapping, route_weights, n_ids, sum_dst,
                relu_sqr_scale_in, relu_sqr_scale_out, relu_sqr_has_clamp);
        } else {
            launch<C, large_kernel<T, false, Q5, SUMMED, IQ3XXS, RELU_SQR>, T, false, Q5, SUMMED, IQ3XXS, RELU_SQR>(q, tiles, src0_base, expert_stride,
                X, Y, blocks, ntiles, N, K, row_mapping, route_weights, n_ids, sum_dst,
                relu_sqr_scale_in, relu_sqr_scale_out, relu_sqr_has_clamp);
        }
    }
}
// Fused gate-up projection. The combined GGUF tensor stores all gate rows followed by
// all up rows. Each workgroup computes the gate tile, publishes it to the compact output,
// then computes the matching up tile and overwrites the gate values with SiLU(gate) * up.
// The compact output buffer temporarily holds only the gate tile; the up pass applies
// SiLU(gate) * up and overwrites it. This avoids materialising the full 2*FFN projection
// and removes the separate GLU kernel. Accumulation stays F32, matching the F32 graph output.
template <class C, typename T, bool REORDERED, bool Q5, bool MAPPED_INPUT, bool DOUBLE_BUFFERED, bool IQ3XXS = false> class swiglu_kernel;
template <class C, typename T, bool REORDERED, bool Q5, bool IQ3XXS = false> class swiglu_device_offsets_kernel;

template <class C, class Name, typename T, bool REORDERED, bool Q5, bool MAPPED_INPUT, bool DOUBLE_BUFFERED, bool IQ3XXS = false>
static sycl::event launch_swiglu(sycl::queue & q, const tile_desc * tiles,
                                 const void * gate_base, size_t gate_expert_stride, int gate_blocks,
                                 const void * up_base, size_t up_expert_stride, int up_blocks, int up_row_offset,
                                 const T * X, float * Y, int ntiles, int N, int K,
                                 const sycl::event * dependency = nullptr,
                                 const mmid_row_mapping * row_mapping = nullptr, int64_t src1_ne1 = 0) {
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS, WG = C::WG, TN = SG;
    constexpr int LDA = KS + 8, LDB = KS + 8;
    const int nb = N / BN;
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    return q.submit([&](sycl::handler & h) {
        if (dependency != nullptr) h.depends_on(*dependency);
        sycl::local_accessor<T, 1> sa((DOUBLE_BUFFERED ? 2 : 1) * BM * LDA, h),
                                     sb((DOUBLE_BUFFERED ? 2 : 1) * BN * LDB, h);
        sycl::local_accessor<int32_t, 1> src_rows(BM, h);
        h.parallel_for<Name>(sycl::nd_range<2>({(size_t) ntiles, (size_t) nb * WG}, {1, (size_t) WG}), props,
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int t = (int) it.get_group(0);
            const tile_desc tile = tiles[t];
            const int e = tile.expert;
            const int row_start = tile.row_start;
            const int rows = tile.rows;
            // In mapped-input mode X is indexed by original token/slot rows, not by
            // the compact routed-row position. Avoid forming an out-of-range pointer
            // into that smaller allocation.
            const T * Xe = nullptr;
            if constexpr (!MAPPED_INPUT) Xe = X + (size_t) row_start * K;
            float * Ye = Y + (size_t) row_start * N;
            const uint8_t * w_gate = (const uint8_t *) gate_base + (size_t) e * gate_expert_stride;
            const uint8_t * w_up   = (const uint8_t *) up_base + (size_t) e * up_expert_stride;
            const int n0 = (int) it.get_group(1) * BN;
            const int lid = (int) it.get_local_id(1), sgid = lid / SG;
            const int sgm = sgid / C::SGN, sgn = sgid % C::SGN;
            if constexpr (MAPPED_INPUT) {
                // The sorted expert row maps back to a source activation row. Load this
                // small row-index table once per tile and reuse it for both gate and up.
                for (int r = lid; r < BM; r += WG) {
                    if (r < rows) {
                        const mmid_row_mapping route = row_mapping[row_start + r];
                        const int32_t slot = route.i1 % (int32_t) src1_ne1;
                        src_rows[r] = route.i2 * (int32_t) src1_ne1 + slot;
                    } else {
                        src_rows[r] = 0;
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            T * pa = sa.template get_multi_ptr<sycl::access::decorated::no>().get();
            T * pb = sb.template get_multi_ptr<sycl::access::decorated::no>().get();
            const int32_t * src_rows_ptr = src_rows.template get_multi_ptr<sycl::access::decorated::no>().get();
            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, TN> acc[C::MT][C::NT];

            // Pass 0: gate. The Y buffer temporarily holds gate values for this tile.
            for (int i = 0; i < C::MT; ++i)
                for (int j = 0; j < C::NT; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0.0f);
            if constexpr (DOUBLE_BUFFERED) {
                constexpr size_t A_BANK = (size_t) BM * LDA;
                constexpr size_t B_BANK = (size_t) BN * LDB;
                auto sa_multi = sa.template get_multi_ptr<sycl::access::decorated::no>();
                auto sb_multi = sb.template get_multi_ptr<sycl::access::decorated::no>();
                T * sa_base = sa_multi.get();
                T * sb_base = sb_multi.get();
                int current_bank = 0;
                stage_swiglu_k_tile<C, T, REORDERED, Q5, MAPPED_INPUT, IQ3XXS>(
                    lid, rows, n0, K, 0, X, Xe, src_rows_ptr,
                    w_gate, gate_blocks, 0, sa_base, sb_base);
                sycl::group_barrier(it.get_group());
                for (int k0 = 0; k0 < K; k0 += KS) {
                    auto pa_current = sa_multi + (size_t) current_bank * A_BANK;
                    auto pb_current = sb_multi + (size_t) current_bank * B_BANK;
                    for (int kk = 0; kk < KS; kk += 16) {
                        mx::joint_matrix<sycl::sub_group, T, mx::use::a, 8, 16, mx::layout::row_major> am[C::MT];
                        mx::joint_matrix<sycl::sub_group, T, mx::use::b, 16, TN, mx::layout::col_major> bm[C::NT];
                        for (int i = 0; i < C::MT; ++i)
                            mx::joint_matrix_load(sg, am[i], pa_current +
                                (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                        for (int j = 0; j < C::NT; ++j)
                            mx::joint_matrix_load(sg, bm[j], pb_current +
                                (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                        for (int i = 0; i < C::MT; ++i)
                            for (int j = 0; j < C::NT; ++j)
                                mx::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);

                        // Prepare K+1 in the alternate bank after issuing the first DPAS
                        // of K. Other subgroups can continue consuming the current bank
                        // while this subgroup decodes its share of the next activation/weight tile.
                        if (kk == 0 && k0 + KS < K) {
                            const int next_bank = 1 - current_bank;
                            stage_swiglu_k_tile<C, T, REORDERED, Q5, MAPPED_INPUT, IQ3XXS>(
                                lid, rows, n0, K, k0 + KS, X, Xe,
                                src_rows_ptr,
                                w_gate, gate_blocks, 0,
                                sa_base + (size_t) next_bank * A_BANK,
                                sb_base + (size_t) next_bank * B_BANK);
                        }
                    }
                    // Protect the newly staged bank before it becomes the next current bank,
                    // and ensure every subgroup has finished reading the current bank.
                    sycl::group_barrier(it.get_group());
                    current_bank = 1 - current_bank;
                }
            } else {
                for (int k0 = 0; k0 < K; k0 += KS) {
                    constexpr int VA = BM * KS / 8;
                    for (int v = lid; v < VA; v += WG) {
                        const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                        if (r < rows) {
                            if constexpr (MAPPED_INPUT) {
                                const T * Xr = X + (size_t) src_rows[r] * K;
#pragma unroll
                                for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xr[k0 + c + j];
                            } else {
#pragma unroll
                                for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xe[(size_t) r * K + k0 + c + j];
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = (T) 0.0f;
                        }
                    }
                    for (int v = lid; v < BN * 4; v += WG) {
                        const int r = v >> 2, sub = v & 3, nr = n0 + r;
                        const int64_t flat = (int64_t) nr * K + k0;
                        const int64_t ibs = flat >> 8;
                        const int ib32 = (int) ((flat & 255) >> 5);
                        decode8<T, REORDERED, Q5, IQ3XXS>(w_gate, gate_blocks, ibs, ib32, sub, pb + (size_t) r * LDB + 8 * sub);
                    }
                    sycl::group_barrier(it.get_group());
                    for (int kk = 0; kk < KS; kk += 16) {
                        mx::joint_matrix<sycl::sub_group, T, mx::use::a, 8, 16, mx::layout::row_major> am[C::MT];
                        mx::joint_matrix<sycl::sub_group, T, mx::use::b, 16, TN, mx::layout::col_major> bm[C::NT];
                        for (int i = 0; i < C::MT; ++i)
                            mx::joint_matrix_load(sg, am[i], sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                                       (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                        for (int j = 0; j < C::NT; ++j)
                            mx::joint_matrix_load(sg, bm[j], sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                                       (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                        for (int i = 0; i < C::MT; ++i)
                            for (int j = 0; j < C::NT; ++j) mx::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            for (int i = 0; i < C::MT; ++i) {
                const int r = sgm * C::MT * 8 + i * 8;
                if (r >= rows) continue;
                for (int j = 0; j < C::NT; ++j) {
                    const int c = n0 + sgn * C::NT * TN + j * TN;
                    if (r + 8 <= rows) {
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                Ye + (size_t) r * N + c), N, mx::layout::row_major);
                    } else {
                        float * st = reinterpret_cast<float *>(pa) + sgid * 8 * TN;
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                            TN, mx::layout::row_major);
                        sycl::group_barrier(sg);
                        const int lim = rows - r, ln = (int) sg.get_local_linear_id();
                        for (int rr = 0; rr < lim; ++rr) Ye[(size_t) (r + rr) * N + c + ln] = st[rr * TN + ln];
                        sycl::group_barrier(sg);
                    }
                }
            }

            // All gate tiles consumed by this workgroup are now visible. Each workgroup owns
            // disjoint (routed-row, output-column) coordinates, so no cross-group barrier is needed.
            sycl::group_barrier(it.get_group());

            // Pass 1: up. Reuse the accumulators and overwrite the temporary gate values in Y.
            for (int i = 0; i < C::MT; ++i)
                for (int j = 0; j < C::NT; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0.0f);
            if constexpr (DOUBLE_BUFFERED) {
                constexpr size_t A_BANK = (size_t) BM * LDA;
                constexpr size_t B_BANK = (size_t) BN * LDB;
                auto sa_multi = sa.template get_multi_ptr<sycl::access::decorated::no>();
                auto sb_multi = sb.template get_multi_ptr<sycl::access::decorated::no>();
                T * sa_base = sa_multi.get();
                T * sb_base = sb_multi.get();
                int current_bank = 0;
                stage_swiglu_k_tile<C, T, REORDERED, Q5, MAPPED_INPUT, IQ3XXS>(
                    lid, rows, n0, K, 0, X, Xe, src_rows_ptr,
                    w_up, up_blocks, up_row_offset, sa_base, sb_base);
                sycl::group_barrier(it.get_group());
                for (int k0 = 0; k0 < K; k0 += KS) {
                    auto pa_current = sa_multi + (size_t) current_bank * A_BANK;
                    auto pb_current = sb_multi + (size_t) current_bank * B_BANK;
                    for (int kk = 0; kk < KS; kk += 16) {
                        mx::joint_matrix<sycl::sub_group, T, mx::use::a, 8, 16, mx::layout::row_major> am[C::MT];
                        mx::joint_matrix<sycl::sub_group, T, mx::use::b, 16, TN, mx::layout::col_major> bm[C::NT];
                        for (int i = 0; i < C::MT; ++i)
                            mx::joint_matrix_load(sg, am[i], pa_current +
                                (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                        for (int j = 0; j < C::NT; ++j)
                            mx::joint_matrix_load(sg, bm[j], pb_current +
                                (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                        for (int i = 0; i < C::MT; ++i)
                            for (int j = 0; j < C::NT; ++j)
                                mx::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);
                        if (kk == 0 && k0 + KS < K) {
                            const int next_bank = 1 - current_bank;
                            stage_swiglu_k_tile<C, T, REORDERED, Q5, MAPPED_INPUT, IQ3XXS>(
                                lid, rows, n0, K, k0 + KS, X, Xe,
                                src_rows_ptr,
                                w_up, up_blocks, up_row_offset,
                                sa_base + (size_t) next_bank * A_BANK,
                                sb_base + (size_t) next_bank * B_BANK);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    current_bank = 1 - current_bank;
                }
            } else {
                for (int k0 = 0; k0 < K; k0 += KS) {
                    constexpr int VA = BM * KS / 8;
                    for (int v = lid; v < VA; v += WG) {
                        const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                        if (r < rows) {
                            if constexpr (MAPPED_INPUT) {
                                const T * Xr = X + (size_t) src_rows[r] * K;
#pragma unroll
                                for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xr[k0 + c + j];
                            } else {
#pragma unroll
                                for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xe[(size_t) r * K + k0 + c + j];
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = (T) 0.0f;
                        }
                    }
                    for (int v = lid; v < BN * 4; v += WG) {
                        const int r = v >> 2, sub = v & 3, nr = up_row_offset + n0 + r;
                        const int64_t flat = (int64_t) nr * K + k0;
                        const int64_t ibs = flat >> 8;
                        const int ib32 = (int) ((flat & 255) >> 5);
                        decode8<T, REORDERED, Q5, IQ3XXS>(w_up, up_blocks, ibs, ib32, sub, pb + (size_t) r * LDB + 8 * sub);
                    }
                    sycl::group_barrier(it.get_group());
                    for (int kk = 0; kk < KS; kk += 16) {
                        mx::joint_matrix<sycl::sub_group, T, mx::use::a, 8, 16, mx::layout::row_major> am[C::MT];
                        mx::joint_matrix<sycl::sub_group, T, mx::use::b, 16, TN, mx::layout::col_major> bm[C::NT];
                        for (int i = 0; i < C::MT; ++i)
                            mx::joint_matrix_load(sg, am[i], sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                                       (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                        for (int j = 0; j < C::NT; ++j)
                            mx::joint_matrix_load(sg, bm[j], sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                                       (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                        for (int i = 0; i < C::MT; ++i)
                            for (int j = 0; j < C::NT; ++j) mx::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
            for (int i = 0; i < C::MT; ++i) {
                const int r = sgm * C::MT * 8 + i * 8;
                if (r >= rows) continue;
                for (int j = 0; j < C::NT; ++j) {
                    const int c = n0 + sgn * C::NT * TN + j * TN;
                    float * st = reinterpret_cast<float *>(pa) + sgid * 8 * TN;
                    mx::joint_matrix_store(sg, acc[i][j],
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                        TN, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    const int lim = sycl::min(8, rows - r), ln = (int) sg.get_local_linear_id();
                    for (int rr = 0; rr < lim; ++rr) {
                        const size_t compact = (size_t) (r + rr) * N + c + ln;
                        const float gate = Ye[compact];
                        const float up = st[rr * TN + ln];
                        Ye[compact] = (gate / (1.0f + sycl::exp(-gate))) * up;
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    });
}

template <class C, class Name, typename T, bool REORDERED, bool Q5, bool IQ3XXS = false>
static sycl::event launch_swiglu_device_offsets(sycl::queue & q,
                          const int32_t * expert_offsets_device, const int32_t * expert_tile_prefix_device,
                          int n_as, int tile_capacity,
                          const void * gate_base, size_t gate_expert_stride, int gate_blocks,
                          const void * up_base, size_t up_expert_stride, int up_blocks, int up_row_offset,
                          const T * X, float * Y, int N, int K,
                          const sycl::event & dependency, const sycl::event & tile_prefix_ready) {
    constexpr int BM = C::BM, BN = C::BN, KS = C::KS, WG = C::WG, TN = SG;
    constexpr int LDA = KS + 8, LDB = KS + 8;
    const int nb = N / BN;
    auto props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    return q.submit([&](sycl::handler & h) {
        h.depends_on(dependency);
        h.depends_on(tile_prefix_ready);
        // Partial 8x8 subgroup stores alias the A-bank scratch when the last M tile
        // is smaller than 8 rows. BM8 therefore needs room for every subgroup's
        // temporary F32 tile, not only its compact activation rows.
        constexpr size_t PARTIAL_FLOATS = (size_t) (WG / SG) * 8 * TN;
        constexpr size_t SA_ELEMS = std::is_same_v<C, tiny_config> &&
                                    PARTIAL_FLOATS * sizeof(float) / sizeof(T) > (size_t) BM * LDA
                                  ? PARTIAL_FLOATS * sizeof(float) / sizeof(T) : (size_t) BM * LDA;
        sycl::local_accessor<T, 1> sa(SA_ELEMS, h), sb(BN * LDB, h);
        h.parallel_for<Name>(sycl::nd_range<2>({(size_t) tile_capacity, (size_t) nb * WG}, {1, (size_t) WG}), props,
                             [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            const int tile_id = (int) it.get_group(0);
            const int ntiles = expert_tile_prefix_device[n_as];
            if (ntiles < 0 || tile_id >= ntiles) return;

            // Resolve this workgroup's compact row tile from the device prefix. Unlike the
            // first async-offset implementation, each row tile is an independent workgroup;
            // no workgroup serially walks an expert's full routed-row range.
            int lo = 0, hi = n_as;
            while (lo < hi) {
                const int mid = lo + (hi - lo + 1) / 2;
                if (expert_tile_prefix_device[mid] <= tile_id) lo = mid;
                else hi = mid - 1;
            }
            const int e = lo;
            const int first = expert_offsets_device[e];
            const int last = expert_offsets_device[e + 1];
            const int row_start = first + (tile_id - expert_tile_prefix_device[e]) * BM;
            if (row_start >= last) return;
            const int rows = sycl::min(BM, last - row_start);
            const T * Xe = X + (size_t) row_start * K;
            float * Ye = Y + (size_t) row_start * N;
            const uint8_t * w_gate = (const uint8_t *) gate_base + (size_t) e * gate_expert_stride;
            const uint8_t * w_up   = (const uint8_t *) up_base + (size_t) e * up_expert_stride;
            const int n0 = (int) it.get_group(1) * BN;
            const int lid = (int) it.get_local_id(1), sgid = lid / SG;
            const int sgm = sgid / C::SGN, sgn = sgid % C::SGN;
            T * pa = sa.template get_multi_ptr<sycl::access::decorated::no>().get();
            T * pb = sb.template get_multi_ptr<sycl::access::decorated::no>().get();

            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, TN> acc[C::MT][C::NT];

                // Pass 0: gate. The Y buffer temporarily holds gate values for this tile.
                for (int i = 0; i < C::MT; ++i)
                    for (int j = 0; j < C::NT; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0.0f);
                for (int k0 = 0; k0 < K; k0 += KS) {
                    constexpr int VA = BM * KS / 8;
                    for (int v = lid; v < VA; v += WG) {
                        const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                        if (r < rows) {
    #pragma unroll
                            for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xe[(size_t) r * K + k0 + c + j];
                        } else {
    #pragma unroll
                            for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = (T) 0.0f;
                        }
                    }
                    for (int v = lid; v < BN * 4; v += WG) {
                        const int r = v >> 2, sub = v & 3, nr = n0 + r;
                        const int64_t flat = (int64_t) nr * K + k0;
                        const int64_t ibs = flat >> 8;
                        const int ib32 = (int) ((flat & 255) >> 5);
                        decode8<T, REORDERED, Q5, IQ3XXS>(w_gate, gate_blocks, ibs, ib32, sub, pb + (size_t) r * LDB + 8 * sub);
                    }
                    sycl::group_barrier(it.get_group());
                    for (int kk = 0; kk < KS; kk += 16) {
                        mx::joint_matrix<sycl::sub_group, T, mx::use::a, 8, 16, mx::layout::row_major> am[C::MT];
                        mx::joint_matrix<sycl::sub_group, T, mx::use::b, 16, TN, mx::layout::col_major> bm[C::NT];
                        for (int i = 0; i < C::MT; ++i)
                            mx::joint_matrix_load(sg, am[i], sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                                       (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                        for (int j = 0; j < C::NT; ++j)
                            mx::joint_matrix_load(sg, bm[j], sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                                       (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                        for (int i = 0; i < C::MT; ++i)
                            for (int j = 0; j < C::NT; ++j) mx::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);
                    }
                    sycl::group_barrier(it.get_group());
                }
                for (int i = 0; i < C::MT; ++i) {
                    const int r = sgm * C::MT * 8 + i * 8;
                    if (r >= rows) continue;
                    for (int j = 0; j < C::NT; ++j) {
                        const int c = n0 + sgn * C::NT * TN + j * TN;
                        if (r + 8 <= rows) {
                            mx::joint_matrix_store(sg, acc[i][j],
                                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                                    Ye + (size_t) r * N + c), N, mx::layout::row_major);
                        } else {
                            float * st = reinterpret_cast<float *>(pa) + sgid * 8 * TN;
                            mx::joint_matrix_store(sg, acc[i][j],
                                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                                TN, mx::layout::row_major);
                            sycl::group_barrier(sg);
                            const int lim = rows - r, ln = (int) sg.get_local_linear_id();
                            for (int rr = 0; rr < lim; ++rr) Ye[(size_t) (r + rr) * N + c + ln] = st[rr * TN + ln];
                            sycl::group_barrier(sg);
                        }
                    }
                }

                // All gate tiles consumed by this workgroup are now visible. Each workgroup owns
                // disjoint (routed-row, output-column) coordinates, so no cross-group barrier is needed.
                sycl::group_barrier(it.get_group());

                // Pass 1: up. Reuse the accumulators and overwrite the temporary gate values in Y.
                for (int i = 0; i < C::MT; ++i)
                    for (int j = 0; j < C::NT; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0.0f);
                for (int k0 = 0; k0 < K; k0 += KS) {
                    constexpr int VA = BM * KS / 8;
                    for (int v = lid; v < VA; v += WG) {
                        const int r = v / (KS / 8), c = (v % (KS / 8)) * 8;
                        if (r < rows) {
    #pragma unroll
                            for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = Xe[(size_t) r * K + k0 + c + j];
                        } else {
    #pragma unroll
                            for (int j = 0; j < 8; ++j) pa[(size_t) r * LDA + c + j] = (T) 0.0f;
                        }
                    }
                    for (int v = lid; v < BN * 4; v += WG) {
                        const int r = v >> 2, sub = v & 3, nr = up_row_offset + n0 + r;
                        const int64_t flat = (int64_t) nr * K + k0;
                        const int64_t ibs = flat >> 8;
                        const int ib32 = (int) ((flat & 255) >> 5);
                        decode8<T, REORDERED, Q5, IQ3XXS>(w_up, up_blocks, ibs, ib32, sub, pb + (size_t) r * LDB + 8 * sub);
                    }
                    sycl::group_barrier(it.get_group());
                    for (int kk = 0; kk < KS; kk += 16) {
                        mx::joint_matrix<sycl::sub_group, T, mx::use::a, 8, 16, mx::layout::row_major> am[C::MT];
                        mx::joint_matrix<sycl::sub_group, T, mx::use::b, 16, TN, mx::layout::col_major> bm[C::NT];
                        for (int i = 0; i < C::MT; ++i)
                            mx::joint_matrix_load(sg, am[i], sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                                       (sgm * C::MT * 8 + i * 8) * LDA + kk, LDA);
                        for (int j = 0; j < C::NT; ++j)
                            mx::joint_matrix_load(sg, bm[j], sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                                       (sgn * C::NT * TN + j * TN) * LDB + kk, LDB);
                        for (int i = 0; i < C::MT; ++i)
                            for (int j = 0; j < C::NT; ++j) mx::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);
                    }
                    sycl::group_barrier(it.get_group());
                }
                for (int i = 0; i < C::MT; ++i) {
                    const int r = sgm * C::MT * 8 + i * 8;
                    if (r >= rows) continue;
                    for (int j = 0; j < C::NT; ++j) {
                        const int c = n0 + sgn * C::NT * TN + j * TN;
                        float * st = reinterpret_cast<float *>(pa) + sgid * 8 * TN;
                        mx::joint_matrix_store(sg, acc[i][j],
                            sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(st),
                            TN, mx::layout::row_major);
                        sycl::group_barrier(sg);
                        const int lim = sycl::min(8, rows - r), ln = (int) sg.get_local_linear_id();
                        for (int rr = 0; rr < lim; ++rr) {
                            const size_t compact = (size_t) (r + rr) * N + c + ln;
                            const float gate = Ye[compact];
                            const float up = st[rr * TN + ln];
                            Ye[compact] = (gate / (1.0f + sycl::exp(-gate))) * up;
                        }
                        sycl::group_barrier(sg);
                    }
                }
            sycl::group_barrier(it.get_group());
        });
    });
}

template <class C, typename T, bool Q5, bool IQ3XXS = false>
static sycl::event launch_layout_swiglu_device_offsets(
        sycl::queue & q, const int32_t * expert_offsets_device, const int32_t * expert_tile_prefix_device,
        int n_as, int tile_capacity,
        const void * gate_base, size_t gate_expert_stride, int gate_blocks,
        const void * up_base, size_t up_expert_stride, int up_blocks, int up_row_offset,
        const T * X, float * Y, int N, int K, bool reordered,
        const sycl::event & dependency, const sycl::event & tile_prefix_ready) {
    if (reordered) {
        return launch_swiglu_device_offsets<C, swiglu_device_offsets_kernel<C, T, true, Q5, IQ3XXS>, T, true, Q5, IQ3XXS>(
            q, expert_offsets_device, expert_tile_prefix_device, n_as, tile_capacity,
            gate_base, gate_expert_stride, gate_blocks,
            up_base, up_expert_stride, up_blocks, up_row_offset, X, Y, N, K, dependency, tile_prefix_ready);
    }
    return launch_swiglu_device_offsets<C, swiglu_device_offsets_kernel<C, T, false, Q5, IQ3XXS>, T, false, Q5, IQ3XXS>(
        q, expert_offsets_device, expert_tile_prefix_device, n_as, tile_capacity,
        gate_base, gate_expert_stride, gate_blocks,
        up_base, up_expert_stride, up_blocks, up_row_offset, X, Y, N, K, dependency, tile_prefix_ready);
}

// Build expert-tile prefixes from the original 16-expert grouping heuristic.
// Normal batches keep BM64/BM128. The opt-in short-batch path writes BM8 counts
// into the small prefix and leaves the large prefix empty. All prefix writes stay
// on the device; the host only supplies conservative launch capacities.
static sycl::event build_swiglu_tile_prefixes(
        sycl::queue & q, const int32_t * expert_offsets_device, int n_as,
        int32_t * small_tile_prefix_device, int32_t * large_tile_prefix_device,
        bool small_batch, const sycl::event & route_ready) {
    return q.submit([&](sycl::handler & h) {
        h.depends_on(route_ready);
        h.single_task([=]() {
            int32_t small_total = 0;
            int32_t large_total = 0;
            int expert = 0;
            small_tile_prefix_device[0] = 0;
            large_tile_prefix_device[0] = 0;

            // Match run_grouped_swiglu() exactly: each group contains the next
            // MAX_EXPERTS *active* experts in increasing expert-ID order. Empty
            // experts do not consume a group slot, but their prefix entries still
            // need to be written so the tile kernel can binary-search by expert.
            while (expert < n_as) {
                const int group_begin = expert;
                int active_experts = 0;
                int active_ids[MAX_EXPERTS];
                int64_t group_rows = 0;

                while (expert < n_as && active_experts < MAX_EXPERTS) {
                    const int e = expert++;
                    const int32_t first = expert_offsets_device[e];
                    const int32_t last = expert_offsets_device[e + 1];
                    if (last > first) {
                        active_ids[active_experts++] = e;
                        group_rows += (int64_t) last - (int64_t) first;
                    }
                }

                const bool use_small = active_experts == 0 || group_rows / active_experts < 96;
                int active_index = 0;
                for (int e = group_begin; e < expert; ++e) {
                    if (active_index < active_experts && active_ids[active_index] == e) {
                        const int32_t rows = expert_offsets_device[e + 1] - expert_offsets_device[e];
                        if (small_batch) {
                            small_total += (rows + tiny_config::BM - 1) / tiny_config::BM;
                        } else if (use_small) {
                            small_total += (rows + small_config::BM - 1) / small_config::BM;
                        } else {
                            large_total += (rows + large_config::BM - 1) / large_config::BM;
                        }
                        ++active_index;
                    }
                    small_tile_prefix_device[e + 1] = small_total;
                    large_tile_prefix_device[e + 1] = large_total;
                }
            }
        });
    });
}

template <class C, typename T, bool REORDERED, bool Q5, bool MAPPED_INPUT, bool DOUBLE_BUFFERED, bool IQ3XXS = false>
static sycl::event launch_swiglu_variant(
        sycl::queue & q, const tile_desc * tiles,
        const void * gate_base, size_t gate_expert_stride, int gate_blocks,
        const void * up_base, size_t up_expert_stride, int up_blocks, int up_row_offset,
        const T * X, float * Y, int ntiles, int N, int K,
        const sycl::event * dependency, const mmid_row_mapping * row_mapping, int64_t src1_ne1) {
    return launch_swiglu<C, swiglu_kernel<C, T, REORDERED, Q5, MAPPED_INPUT, DOUBLE_BUFFERED, IQ3XXS>,
                         T, REORDERED, Q5, MAPPED_INPUT, DOUBLE_BUFFERED, IQ3XXS>(
        q, tiles, gate_base, gate_expert_stride, gate_blocks,
        up_base, up_expert_stride, up_blocks, up_row_offset, X, Y, ntiles, N, K, dependency,
        row_mapping, src1_ne1);
}

template <class C, typename T, bool Q5, bool MAPPED_INPUT = false, bool IQ3XXS = false>
static sycl::event launch_layout_swiglu(sycl::queue & q, const tile_desc * tiles,
                                        const void * gate_base, size_t gate_expert_stride, int gate_blocks,
                                        const void * up_base, size_t up_expert_stride, int up_blocks, int up_row_offset,
                                        const T * X, float * Y, int ntiles, int N, int K, bool reordered,
                                        const sycl::event * dependency = nullptr,
                                        const mmid_row_mapping * row_mapping = nullptr, int64_t src1_ne1 = 0) {
    constexpr size_t A_BANK = (size_t) C::BM * (C::KS + 8);
    constexpr size_t B_BANK = (size_t) C::BN * (C::KS + 8);
    // src_rows is allocated for both mapped and compact-input kernel variants.
    constexpr size_t ROUTE_BYTES = (size_t) C::BM * sizeof(int32_t);
    const bool requested = xmxg_swiglu_double_buffer_enabled();
    size_t double_buffer_bytes = 0;
    size_t local_mem_bytes = 0;
    bool use_double_buffer = false;
    if (requested) {
        double_buffer_bytes = 2 * (A_BANK + B_BANK) * sizeof(T) + ROUTE_BYTES;
        local_mem_bytes = q.get_device().get_info<sycl::info::device::local_mem_size>();
        use_double_buffer = double_buffer_bytes <= local_mem_bytes;
    }
    if (requested && !use_double_buffer && g_ggml_sycl_debug) {
        GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] double buffer rejected: needs %zu SLM bytes, device reports %zu\n",
                      double_buffer_bytes, local_mem_bytes);
    }
    if (requested && use_double_buffer && g_ggml_sycl_debug) {
        GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] double-buffered XMX pipeline: SLM=%zu bytes, BM=%d, BN=%d, KS=%d\n",
                      double_buffer_bytes, C::BM, C::BN, C::KS);
    }

    if (reordered) {
        if (use_double_buffer) {
            return launch_swiglu_variant<C, T, true, Q5, MAPPED_INPUT, true, IQ3XXS>(q, tiles,
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                X, Y, ntiles, N, K, dependency, row_mapping, src1_ne1);
        }
        return launch_swiglu_variant<C, T, true, Q5, MAPPED_INPUT, false, IQ3XXS>(q, tiles,
            gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
            X, Y, ntiles, N, K, dependency, row_mapping, src1_ne1);
    }
    if (use_double_buffer) {
        return launch_swiglu_variant<C, T, false, Q5, MAPPED_INPUT, true, IQ3XXS>(q, tiles,
            gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
            X, Y, ntiles, N, K, dependency, row_mapping, src1_ne1);
    }
    return launch_swiglu_variant<C, T, false, Q5, MAPPED_INPUT, false, IQ3XXS>(q, tiles,
        gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
        X, Y, ntiles, N, K, dependency, row_mapping, src1_ne1);
}

// Grouped runner for fused gate-up/SwiGLU. M is the compact FFN width; gate and up
// may share one [gate; up] expert tensor or come from separate expert tensors.
template <typename T, bool IQ3XXS = false>
static bool run_grouped_swiglu(ggml_type src0_type, bool reordered,
                               const void * gate_base, size_t gate_expert_stride, int gate_blocks,
                               const void * up_base, size_t up_expert_stride, int up_blocks, int up_row_offset,
                               const float * src1, float * dst,
                               const int64_t * expert_row_offsets, int64_t n_as,
                               int64_t M, int64_t K, int64_t valid_rows,
                               ggml_sycl_pool & pool, dpct::queue_ptr stream,
                               bool wait_for_completion = false,
                               const mmid_row_mapping * row_mapping = nullptr,
                               int64_t src1_ne1 = 0, int64_t src1_ne2 = 0) {
    const bool mapped_input = row_mapping != nullptr;
    uint64_t input_rows64 = (uint64_t) valid_rows;
    if (mapped_input) {
        if (src1_ne1 <= 0 || src1_ne2 <= 0 ||
            (uint64_t) src1_ne1 > UINT64_MAX / (uint64_t) src1_ne2) {
            if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: invalid mapped activation shape\n");
            return false;
        }
        input_rows64 = (uint64_t) src1_ne1 * (uint64_t) src1_ne2;
        if (input_rows64 > (uint64_t) INT32_MAX) return false;
    }
    if (input_rows64 > UINT64_MAX / (uint64_t) K ||
        input_rows64 * (uint64_t) K > SIZE_MAX / sizeof(T)) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: activation conversion size overflow\n");
        return false;
    }
    const size_t elements = (size_t) (input_rows64 * (uint64_t) K);
    ggml_sycl_pool_alloc<T> packed_x(pool, elements);
    if (packed_x.get() == nullptr) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: packed activation allocation failed\n");
        return false;
    }

    sycl::queue & q = *stream;
    T * packed = packed_x.get();
    if (g_ggml_sycl_debug && mapped_input) {
        GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] activation reuse: source_rows=%llu routed_rows=%lld reuse_factor=%.2f\n",
                      (unsigned long long) input_rows64, (long long) valid_rows,
                      (double) valid_rows / (double) input_rows64);
    }

    std::vector<tile_desc> small_tiles;
    std::vector<tile_desc> large_tiles;
    int64_t e = 0;
    while (e < n_as) {
        group gp{};
        while (e < n_as && gp.n < MAX_EXPERTS) {
            const int64_t first = expert_row_offsets[e];
            const int64_t last  = expert_row_offsets[e + 1];
            if (last > first) {
                gp.expert[gp.n] = (int32_t) e;
                gp.off[gp.n] = (int32_t) first;
                gp.off[gp.n + 1] = (int32_t) last;
                ++gp.n;
            }
            ++e;
        }
        if (gp.n == 0) continue;
        const int64_t avg_rows = ((int64_t) gp.off[gp.n] - gp.off[0]) / gp.n;
        if (avg_rows < 96) append_tiles<small_config>(gp, small_tiles);
        else                append_tiles<large_config>(gp, large_tiles);
    }

    const size_t n_small_tiles = small_tiles.size();
    const size_t n_large_tiles = large_tiles.size();
    if (n_small_tiles + n_large_tiles == 0) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] no tile descriptors generated\n");
        return true;
    }
    if (n_small_tiles > (size_t) INT_MAX || n_large_tiles > (size_t) INT_MAX) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: tile count exceeds INT_MAX\n");
        return false;
    }
    if (g_ggml_sycl_debug) {
        GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] tile plan: small=%zu (BM=64) large=%zu (BM=128) columns=%lld\n",
                      n_small_tiles, n_large_tiles, (long long) M);
    }

    std::vector<tile_desc> tiles;
    tiles.reserve(n_small_tiles + n_large_tiles);
    tiles.insert(tiles.end(), small_tiles.begin(), small_tiles.end());
    tiles.insert(tiles.end(), large_tiles.begin(), large_tiles.end());
    ggml_sycl_pool_alloc<tile_desc> tiles_dev(pool, tiles.size());
    if (tiles_dev.get() == nullptr) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: tile descriptor allocation failed\n");
        return false;
    }
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(tiles_dev.get(), tiles.data(), tiles.size() * sizeof(tile_desc)).wait()));

    // Convert each original activation row once. In mapped mode the XMX workgroup
    // resolves its expert-sorted rows through row_mapping, avoiding an expanded
    // [valid routed rows, K] activation buffer. The null-map mode preserves the old
    // compact-row path for A/B comparison.
    const sycl::event activation_ready = q.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> id) {
        const size_t i = (size_t) id[0];
        packed[i] = (T) src1[i];
    });

    if constexpr (IQ3XXS) {
        if (n_small_tiles != 0) {
            if (mapped_input) {
                launch_layout_swiglu<small_config, T, false, true, true>(q, tiles_dev.get(),
                    gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                    packed, dst, (int) n_small_tiles, (int) M, (int) K, reordered,
                    &activation_ready, row_mapping, src1_ne1);
            } else {
                launch_layout_swiglu<small_config, T, false, false, true>(q, tiles_dev.get(),
                    gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                    packed, dst, (int) n_small_tiles, (int) M, (int) K, reordered, &activation_ready);
            }
        }
        if (n_large_tiles != 0) {
            const tile_desc * large_begin = tiles_dev.get() + n_small_tiles;
            if (mapped_input) {
                launch_layout_swiglu<large_config, T, false, true, true>(q, large_begin,
                    gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                    packed, dst, (int) n_large_tiles, (int) M, (int) K, reordered,
                    &activation_ready, row_mapping, src1_ne1);
            } else {
                launch_layout_swiglu<large_config, T, false, false, true>(q, large_begin,
                    gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                    packed, dst, (int) n_large_tiles, (int) M, (int) K, reordered, &activation_ready);
            }
        }
    } else {
        const bool q5 = src0_type == GGML_TYPE_Q5_K;
    if (n_small_tiles != 0) {
        if (mapped_input) {
            if (q5) launch_layout_swiglu<small_config, T, true, true>(q, tiles_dev.get(),
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                packed, dst, (int) n_small_tiles, (int) M, (int) K, reordered, &activation_ready, row_mapping, src1_ne1);
            else    launch_layout_swiglu<small_config, T, false, true>(q, tiles_dev.get(),
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                packed, dst, (int) n_small_tiles, (int) M, (int) K, reordered, &activation_ready, row_mapping, src1_ne1);
        } else {
            if (q5) launch_layout_swiglu<small_config, T, true, false>(q, tiles_dev.get(),
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                packed, dst, (int) n_small_tiles, (int) M, (int) K, reordered, &activation_ready);
            else    launch_layout_swiglu<small_config, T, false, false>(q, tiles_dev.get(),
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                packed, dst, (int) n_small_tiles, (int) M, (int) K, reordered, &activation_ready);
        }
    }
    if (n_large_tiles != 0) {
        const tile_desc * large_begin = tiles_dev.get() + n_small_tiles;
        if (mapped_input) {
            if (q5) launch_layout_swiglu<large_config, T, true, true>(q, large_begin,
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                packed, dst, (int) n_large_tiles, (int) M, (int) K, reordered, &activation_ready, row_mapping, src1_ne1);
            else    launch_layout_swiglu<large_config, T, false, true>(q, large_begin,
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                packed, dst, (int) n_large_tiles, (int) M, (int) K, reordered, &activation_ready, row_mapping, src1_ne1);
        } else {
            if (q5) launch_layout_swiglu<large_config, T, true, false>(q, large_begin,
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                packed, dst, (int) n_large_tiles, (int) M, (int) K, reordered, &activation_ready);
            else    launch_layout_swiglu<large_config, T, false, false>(q, large_begin,
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, up_row_offset,
                packed, dst, (int) n_large_tiles, (int) M, (int) K, reordered, &activation_ready);
        }
    }
    }
    // Validation callers may request completion before this function releases its
    // pool-backed packed-input and tile-descriptor buffers.
    if (wait_for_completion) q.wait_and_throw();
    return true;
}

// Optional CPU-reference check for the direct async F32 -> XMX-input gather.
// This validates the new data movement independently of the shared XMX GEMM kernel.
static bool fg_async_io_validation_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SYCL_MOE_GLU_ASYNC_VALIDATE_IO");
        const bool result = value != nullptr && std::atoi(value) != 0;
        GGML_LOG_INFO("GGML_SYCL_MOE_GLU_ASYNC_VALIDATE_IO: %d (activation-pack validation)\n",
                      result ? 1 : 0);
        return result;
    }();
    return enabled;
}

template <typename T>
static bool validate_async_activation_pack(
        const char * src1_original, size_t src1_nb1, size_t src1_nb2, int64_t src1_ne1, int64_t src1_ne2,
        int64_t n_route_slots, const mmid_row_mapping * row_mapping, const T * packed,
        size_t valid_rows, int64_t K, sycl::queue & q) {
    if (src1_original == nullptr || row_mapping == nullptr || packed == nullptr ||
        src1_nb1 == 0 || src1_nb2 == 0 || src1_ne1 <= 0 || src1_ne2 <= 0 || n_route_slots <= 0 || valid_rows == 0 || K <= 0 ||
        valid_rows > SIZE_MAX / sizeof(mmid_row_mapping) ||
        valid_rows > SIZE_MAX / (size_t) K ||
        (size_t) K > SIZE_MAX / sizeof(float)) {
        GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] invalid activation-pack validation arguments\n");
        return false;
    }

    std::vector<mmid_row_mapping> mapping_host(valid_rows);
    q.memcpy(mapping_host.data(), row_mapping, valid_rows * sizeof(mmid_row_mapping)).wait();

    int32_t max_token = -1;
    for (size_t row = 0; row < valid_rows; ++row) {
        const int32_t slot = mapping_host[row].i1;
        const int32_t token = mapping_host[row].i2;
        // i1 is the original route slot, not necessarily an index into src1's ne[1]
        // dimension. The gather kernel deliberately applies slot % src1_ne1 because
        // src1 may broadcast/reuse a smaller slot dimension (commonly ne[1] == 1).
        if (slot < 0 || slot >= n_route_slots || token < 0 || token >= src1_ne2) {
            GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] invalid source mapping at row=%zu: slot=%d token=%d route_slots=%lld\n",
                          row, slot, token, (long long) n_route_slots);
            return false;
        }
        max_token = std::max(max_token, token);
    }

    const size_t k_bytes = (size_t) K * sizeof(float);
    if (src1_nb1 < k_bytes) {
        GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] activation source slot stride is smaller than K bytes\n");
        return false;
    }
    const size_t last_token = (size_t) max_token;
    const size_t last_slot = (size_t) (src1_ne1 - 1);
    if (last_token > (SIZE_MAX - k_bytes) / src1_nb2 ||
        last_slot > (SIZE_MAX - last_token * src1_nb2 - k_bytes) / src1_nb1) {
        GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] activation source span overflow\n");
        return false;
    }
    const size_t source_bytes = last_token * src1_nb2 + last_slot * src1_nb1 + k_bytes;
    const size_t packed_elements = valid_rows * (size_t) K;
    if (packed_elements > SIZE_MAX / sizeof(T)) {
        GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] packed activation readback size overflow\n");
        return false;
    }

    std::vector<uint8_t> source_host(source_bytes);
    std::vector<T> packed_host(packed_elements);
    q.memcpy(source_host.data(), src1_original, source_bytes).wait();
    q.memcpy(packed_host.data(), packed, packed_elements * sizeof(T)).wait();

    for (size_t row = 0; row < valid_rows; ++row) {
        const size_t route_slot = (size_t) mapping_host[row].i1;
        const size_t source_slot = route_slot % (size_t) src1_ne1;
        const size_t token = (size_t) mapping_host[row].i2;
        const uint8_t * src_row = source_host.data() + token * src1_nb2 + source_slot * src1_nb1;
        for (int64_t k = 0; k < K; ++k) {
            float source_value;
            std::memcpy(&source_value, src_row + (size_t) k * sizeof(float), sizeof(float));
            // Use GGML's explicit round-to-nearest-even conversion routines for the CPU
            // reference. A host-side sycl::half/bfloat16 cast may use different rounding
            // semantics from the device conversion on some oneAPI builds.
            uint16_t expected_bits = 0;
            if constexpr (std::is_same_v<T, sycl::half>) {
                expected_bits = ggml_fp32_to_fp16(source_value);
            } else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
                expected_bits = ggml_fp32_to_bf16(source_value).bits;
            } else {
                static_assert(std::is_same_v<T, sycl::half> ||
                              std::is_same_v<T, sycl::ext::oneapi::bfloat16>,
                              "Unsupported async activation element type");
            }
            const T actual = packed_host[row * (size_t) K + (size_t) k];
            uint16_t actual_bits = 0;
            static_assert(sizeof(T) == sizeof(uint16_t), "XMX activation element must be 16-bit");
            std::memcpy(&actual_bits, &actual, sizeof(T));
            if (actual_bits != expected_bits) {
                // Decode the exact bit patterns with GGML's reference conversions. This keeps
                // diagnostics independent of host-side SYCL scalar conversion behaviour.
                float expected_f;
                if constexpr (std::is_same_v<T, sycl::half>) {
                    expected_f = ggml_fp16_to_fp32(expected_bits);
                } else {
                    ggml_bf16_t expected_bf16{};
                    expected_bf16.bits = expected_bits;
                    expected_f = ggml_bf16_to_fp32(expected_bf16);
                }
                const float actual_f = (float) actual;
                GGML_LOG_WARN(
                    "[SYCL][MOE-GLU][VALIDATE] activation-pack mismatch at row=%zu k=%lld "
                    "token=%zu route_slot=%zu source_slot=%zu source_f=% .9g "
                    "expected_f=% .9g actual_f=% .9g abs_diff=% .9g expected_bits=0x%04x actual_bits=0x%04x\n",
                    row, (long long) k, token, route_slot, source_slot, source_value,
                    expected_f, actual_f, std::fabs(expected_f - actual_f),
                    (unsigned) expected_bits, (unsigned) actual_bits);
                return false;
            }
        }
    }

    GGML_LOG_INFO("[SYCL][MOE-GLU][VALIDATE] async activation pack matches CPU reference: rows=%zu K=%lld type_bytes=%zu\n",
                  valid_rows, (long long) K, sizeof(T));
    return true;
}

// Diagnostic lifetime fence: packed_x and tiles_dev are invocation-scoped pool
// allocations. Normally the runner returns after enqueueing XMX work; enable this
// fence to keep those allocations checked out until the GEMM event has completed.
// This is intentionally separate from output-scatter fencing in ggml-sycl.cpp.
static bool fg_async_wait_gemm_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SYCL_MOE_GLU_ASYNC_WAIT_GEMM");
        const bool result = value != nullptr && std::atoi(value) != 0;
        GGML_LOG_INFO("GGML_SYCL_MOE_GLU_ASYNC_WAIT_GEMM: %d (hold packed inputs/descriptors through XMX completion)\n",
                      result ? 1 : 0);
        return result;
    }();
    return enabled;
}

static bool fg_async_gemm_validation_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SYCL_MOE_GLU_ASYNC_VALIDATE_GEMM");
        const bool result = value != nullptr && std::atoi(value) != 0;
        GGML_LOG_INFO("GGML_SYCL_MOE_GLU_ASYNC_VALIDATE_GEMM: %d (sync XMX reference comparison)\n",
                      result ? 1 : 0);
        return result;
    }();
    return enabled;
}

// Compare the async compact MoE result against the established synchronous runner.
// Both paths use the same XMX kernel and host tile scheduler. The reference input is
// reconstructed from the already-validated async packed activations so the two runs
// receive bit-identical FP16/BF16 inputs. This isolates differences in async execution,
// dependency handling, and descriptor delivery without relying on generated text.
template <typename T, bool IQ3XXS = false>
static bool validate_async_gemm_output_against_sync(
        ggml_type src0_type, bool reordered,
        const void * gate_base, size_t gate_expert_stride, int gate_blocks,
        const void * up_base, size_t up_expert_stride, int up_blocks,
        const T * packed_async, float * output_async,
        size_t valid_rows, int64_t M, int64_t K,
        const std::vector<int32_t> & host_offsets, int n_as,
        ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    if (packed_async == nullptr || output_async == nullptr || stream == nullptr ||
        valid_rows == 0 || M <= 0 || K <= 0 || n_as <= 0 ||
        host_offsets.size() != (size_t) n_as + 1 ||
        valid_rows > SIZE_MAX / (size_t) K ||
        valid_rows * (size_t) K > SIZE_MAX / sizeof(T) ||
        valid_rows > SIZE_MAX / (size_t) M ||
        valid_rows * (size_t) M > SIZE_MAX / sizeof(float)) {
        GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] invalid synchronous XMX comparison arguments\n");
        return false;
    }

    const size_t input_elements = valid_rows * (size_t) K;
    const size_t output_elements = valid_rows * (size_t) M;
    std::vector<T> packed_host(input_elements);
    stream->memcpy(packed_host.data(), packed_async, input_elements * sizeof(T)).wait();

    // Every FP16/BF16 value is exactly representable as FP32; repacking this decoded
    // buffer through the synchronous path recreates the same 16-bit input exactly.
    std::vector<float> sync_input_host(input_elements);
    for (size_t i = 0; i < input_elements; ++i) {
        sync_input_host[i] = (float) packed_host[i];
    }

    std::vector<int64_t> sync_offsets(host_offsets.size());
    for (size_t i = 0; i < host_offsets.size(); ++i) {
        if (host_offsets[i] < 0 || (i != 0 && host_offsets[i] < host_offsets[i - 1])) {
            GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] invalid host expert offsets for synchronous reference\n");
            return false;
        }
        sync_offsets[i] = host_offsets[i];
    }
    if (sync_offsets.front() != 0 || (size_t) sync_offsets.back() != valid_rows) {
        GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] synchronous reference offsets do not cover valid rows\n");
        return false;
    }

    ggml_sycl_pool_alloc<float> sync_input_device(pool, input_elements);
    ggml_sycl_pool_alloc<float> sync_output_device(pool, output_elements);
    if (sync_input_device.get() == nullptr || sync_output_device.get() == nullptr) {
        GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] unable to allocate synchronous XMX reference buffers\n");
        return false;
    }
    stream->memcpy(sync_input_device.get(), sync_input_host.data(), input_elements * sizeof(float)).wait();

    if (!run_grouped_swiglu<T, IQ3XXS>(src0_type, reordered,
            gate_base, gate_expert_stride, gate_blocks,
            up_base, up_expert_stride, up_blocks, 0,
            sync_input_device.get(), sync_output_device.get(), sync_offsets.data(), n_as,
            M, K, (int64_t) valid_rows, pool, stream, true)) {
        // The synchronous runner can queue its activation pack before a later decline
        // (for example, a descriptor allocation failure). Drain the queue before the
        // temporary host/device buffers below are released to the pool.
        stream->wait_and_throw();
        GGML_LOG_WARN("[SYCL][MOE-GLU][VALIDATE] synchronous XMX reference runner declined\n");
        return false;
    }

    // Finish both launches before reading results or returning scratch buffers to the pool.
    stream->wait_and_throw();
    std::vector<float> async_host(output_elements);
    std::vector<float> sync_host(output_elements);
    stream->memcpy(async_host.data(), output_async, output_elements * sizeof(float)).wait();
    stream->memcpy(sync_host.data(), sync_output_device.get(), output_elements * sizeof(float)).wait();

    double sum_sq = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t bitwise_mismatches = 0;
    size_t above_tolerance = 0;
    size_t first_mismatch = SIZE_MAX;
    for (size_t i = 0; i < output_elements; ++i) {
        const float actual_f = async_host[i];
        const float expected_f = sync_host[i];
        if (std::memcmp(&actual_f, &expected_f, sizeof(float)) != 0) {
            ++bitwise_mismatches;
        }
        if (!std::isfinite(actual_f) || !std::isfinite(expected_f)) {
            // NaN/Inf outputs are not accepted as a numerically valid MoE result,
            // even when both paths happen to produce the same non-finite value.
            ++above_tolerance;
            if (first_mismatch == SIZE_MAX) first_mismatch = i;
            continue;
        }
        const double actual = actual_f;
        const double expected = expected_f;
        const double diff = std::fabs(actual - expected);
        const double rel = diff / std::max(std::fabs(expected), 1.0e-30);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, rel);
        sum_sq += diff * diff;
        const double tolerance = 1.0e-6 + 1.0e-6 * std::fabs(expected);
        if (diff > tolerance) {
            ++above_tolerance;
            if (first_mismatch == SIZE_MAX) first_mismatch = i;
        }
    }
    const double rms = std::sqrt(sum_sq / (double) output_elements);
    if (above_tolerance != 0) {
        const size_t row = first_mismatch / (size_t) M;
        const size_t col = first_mismatch % (size_t) M;
        GGML_LOG_WARN(
            "[SYCL][MOE-GLU][VALIDATE] compact MoE output differs from synchronous XMX reference: "
            "rows=%zu M=%lld max_abs=% .9g max_rel=% .9g rms=% .9g bitwise_diff=%zu above_tol=%zu first=(row=%zu,col=%zu) "
            "async=% .9g sync=% .9g\n",
            valid_rows, (long long) M, max_abs, max_rel, rms, bitwise_mismatches, above_tolerance, row, col,
            async_host[first_mismatch], sync_host[first_mismatch]);
        return false;
    }

    GGML_LOG_INFO(
        "[SYCL][MOE-GLU][VALIDATE] compact MoE output matches synchronous XMX reference: "
        "rows=%zu M=%lld max_abs=% .9g max_rel=% .9g rms=% .9g bitwise_diff=%zu\n",
        valid_rows, (long long) M, max_abs, max_rel, rms, bitwise_mismatches);
    return true;
}

// Device-offset variant for separate gate/up tensors. It is enabled by default for
// supported shapes; GGML_SYCL_MOE_GLU_ASYNC_OFFSETS=0 selects the host scheduler.
// Expert offsets, BM64/BM128 prefixes, activation staging, and output scratch remain
// on device; the normal path performs no host expert-boundary readback or descriptor upload.
template <typename T, bool IQ3XXS = false>
static bool run_grouped_swiglu_device_offsets(
        ggml_type src0_type, bool reordered,
        const void * gate_base, size_t gate_expert_stride, int gate_blocks,
        const void * up_base, size_t up_expert_stride, int up_blocks,
        const char * src1_original, size_t src1_nb1, size_t src1_nb2, int64_t src1_ne1, int64_t src1_ne2,
        const mmid_row_mapping * row_mapping, float * dst, const int32_t * expert_offsets_device,
        int n_as, int64_t M, int64_t K, int64_t total_rows,
        const sycl::event & route_ready, sycl::event * gemm_done,
        const ggml_sycl_moe_scratch_view * scratch,
        ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    if ((uint64_t) total_rows > SIZE_MAX / (uint64_t) K / sizeof(T) || expert_offsets_device == nullptr ||
        row_mapping == nullptr || src1_original == nullptr || src1_nb1 == 0 || src1_nb2 == 0 ||
        src1_ne1 <= 0 || src1_ne2 <= 0 || gemm_done == nullptr || scratch == nullptr ||
        scratch->packed_activations == nullptr || scratch->small_tile_prefix == nullptr ||
        scratch->large_tile_prefix == nullptr || scratch->dst != dst) {
        return false;
    }
    T * packed = static_cast<T *>(scratch->packed_activations);
    sycl::queue & q = *stream;
    const int32_t * offsets = expert_offsets_device;
    const mmid_row_mapping * mapping = row_mapping;
    const size_t pack_wg = std::min<size_t>((size_t) K,
        q.get_device().get_info<sycl::info::device::max_work_group_size>());
    const bool small_batch = small_batch_xmx_enabled() && src1_ne2 >= 2 && src1_ne2 <= 8;
    const int small_bm = small_batch ? tiny_config::BM : small_config::BM;
    const size_t small_capacity64 = (size_t) n_as + ((size_t) total_rows + small_bm - 1) / small_bm;
    const size_t large_capacity64 = (size_t) n_as + ((size_t) total_rows + large_config::BM - 1) / large_config::BM;
    if (pack_wg == 0 || small_capacity64 > (size_t) INT_MAX || large_capacity64 > (size_t) INT_MAX) {
        return false;
    }
    const int small_capacity = (int) small_capacity64;
    const int large_capacity = (int) large_capacity64;

    // Stage the routed rows into compact F16/BF16 storage. The row mapping and
    // source activation addressing stay on the GPU; this kernel has no host wait.
    sycl::event pack_event = q.submit([&](sycl::handler & h) {
        h.depends_on(route_ready);
        sycl::local_accessor<int32_t, 1> route_info(sycl::range<1>(3), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) total_rows, pack_wg), sycl::range<2>(1, pack_wg)),
            [=](sycl::nd_item<2> item) {
                const int32_t row = (int32_t) item.get_group(0);
                const size_t lane = item.get_local_id(1);
                if (lane == 0) {
                    route_info[0] = offsets[n_as];
                    if (row < route_info[0] && route_info[0] >= 0) {
                        route_info[1] = mapping[row].i1;
                        route_info[2] = mapping[row].i2;
                    }
                }
                sycl::group_barrier(item.get_group());
                const int32_t valid_rows = route_info[0];
                if (valid_rows < 0 || row >= valid_rows) return;
                const int32_t slot = route_info[1];
                const int32_t token = route_info[2];
                const float * src_row = (const float *)(src1_original + (size_t) token * src1_nb2 +
                                                        (size_t) (slot % src1_ne1) * src1_nb1);
                T * dst_row = packed + (size_t) row * K;
                for (int64_t k = (int64_t) lane; k < K; k += (int64_t) pack_wg) {
                    dst_row[k] = (T) src_row[k];
                }
            });
    });

    const sycl::event tile_prefix_ready = build_swiglu_tile_prefixes(
        q, offsets, n_as, scratch->small_tile_prefix, scratch->large_tile_prefix, small_batch, route_ready);

    if (g_ggml_sycl_debug) {
        GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] device tile scheduler: small=%d (BM=%d) large=%d (BM=128)%s; prefixes generated on device\n",
                      small_capacity, small_bm, large_capacity, small_batch ? " [short-batch]" : "");
    }

    const sycl::event small_done = [&]() {
        if constexpr (IQ3XXS) {
            if (small_batch) {
                return launch_layout_swiglu_device_offsets<tiny_config, T, false, true>(
                    q, offsets, scratch->small_tile_prefix, n_as, small_capacity,
                    gate_base, gate_expert_stride, gate_blocks,
                    up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                    pack_event, tile_prefix_ready);
            }
            return launch_layout_swiglu_device_offsets<small_config, T, false, true>(
                q, offsets, scratch->small_tile_prefix, n_as, small_capacity,
                gate_base, gate_expert_stride, gate_blocks,
                up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                pack_event, tile_prefix_ready);
        } else {
            const bool q5 = src0_type == GGML_TYPE_Q5_K;
            if (small_batch) {
                return q5
                    ? launch_layout_swiglu_device_offsets<tiny_config, T, true>(
                        q, offsets, scratch->small_tile_prefix, n_as, small_capacity,
                        gate_base, gate_expert_stride, gate_blocks,
                        up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                        pack_event, tile_prefix_ready)
                    : launch_layout_swiglu_device_offsets<tiny_config, T, false>(
                        q, offsets, scratch->small_tile_prefix, n_as, small_capacity,
                        gate_base, gate_expert_stride, gate_blocks,
                        up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                        pack_event, tile_prefix_ready);
            }
            return q5
                ? launch_layout_swiglu_device_offsets<small_config, T, true>(
                    q, offsets, scratch->small_tile_prefix, n_as, small_capacity,
                    gate_base, gate_expert_stride, gate_blocks,
                    up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                    pack_event, tile_prefix_ready)
                : launch_layout_swiglu_device_offsets<small_config, T, false>(
                    q, offsets, scratch->small_tile_prefix, n_as, small_capacity,
                    gate_base, gate_expert_stride, gate_blocks,
                    up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                    pack_event, tile_prefix_ready);
        }
    }();
    if (small_batch) {
        // The short-batch prefix contains every expert tile, so the BM128 pass is absent.
        *gemm_done = small_done;
    } else {
        const sycl::event large_done = [&]() {
            if constexpr (IQ3XXS) {
                return launch_layout_swiglu_device_offsets<large_config, T, false, true>(
                    q, offsets, scratch->large_tile_prefix, n_as, large_capacity,
                    gate_base, gate_expert_stride, gate_blocks,
                    up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                    pack_event, tile_prefix_ready);
            } else {
                const bool q5 = src0_type == GGML_TYPE_Q5_K;
                return q5
                    ? launch_layout_swiglu_device_offsets<large_config, T, true>(
                        q, offsets, scratch->large_tile_prefix, n_as, large_capacity,
                        gate_base, gate_expert_stride, gate_blocks,
                        up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                        pack_event, tile_prefix_ready)
                    : launch_layout_swiglu_device_offsets<large_config, T, false>(
                        q, offsets, scratch->large_tile_prefix, n_as, large_capacity,
                        gate_base, gate_expert_stride, gate_blocks,
                        up_base, up_expert_stride, up_blocks, 0, packed, dst, (int) M, (int) K, reordered,
                        pack_event, tile_prefix_ready);
            }
        }();
        *gemm_done = q.submit([&](sycl::handler & h) {
            h.depends_on(small_done);
            h.depends_on(large_done);
            h.single_task([=]() {});
        });
    }

    if (fg_async_io_validation_enabled() || fg_async_gemm_validation_enabled()) {
        // Explicit validation modes may read back the small offsets array. The production
        // scheduling path above never transfers expert boundaries to the host.
        std::vector<int32_t> host_offsets((size_t) n_as + 1);
        sycl::event offsets_readback = q.submit([&](sycl::handler & h) {
            h.depends_on(route_ready);
            h.memcpy(host_offsets.data(), offsets, host_offsets.size() * sizeof(int32_t));
        });
        offsets_readback.wait_and_throw();
        if (host_offsets[0] != 0 || host_offsets[n_as] < 0 || host_offsets[n_as] > total_rows) return false;
        for (int e = 0; e < n_as; ++e) {
            if (host_offsets[(size_t) e + 1] < host_offsets[(size_t) e]) return false;
        }
        if (fg_async_io_validation_enabled()) {
            pack_event.wait_and_throw();
            if (!validate_async_activation_pack(src1_original, src1_nb1, src1_nb2, src1_ne1, src1_ne2,
                                                total_rows / src1_ne2, mapping, packed,
                                                (size_t) host_offsets[n_as], K, q)) {
                return false;
            }
        }
        if (fg_async_gemm_validation_enabled()) {
            gemm_done->wait_and_throw();
            if (!validate_async_gemm_output_against_sync<T, IQ3XXS>(
                    src0_type, reordered,
                    gate_base, gate_expert_stride, gate_blocks,
                    up_base, up_expert_stride, up_blocks,
                    packed, dst, (size_t) host_offsets[n_as], M, K, host_offsets, n_as,
                    pool, stream)) {
                return false;
            }
        }
    }
    return true;
}

template <typename T, bool SUMMED, bool IQ3XXS = false, bool RELU_SQR = false>
static bool run_grouped(ggml_type src0_type, bool reordered, const void * src0_base, size_t expert_stride,
                        const float * src1, float * dst, const int64_t * expert_row_offsets,
                        int64_t n_as, int64_t M, int64_t K, int64_t valid_rows,
                        int blocks, ggml_sycl_pool & pool, dpct::queue_ptr stream,
                        const mmid_row_mapping * row_mapping, const float * route_weights,
                        int n_ids, int64_t n_tokens, float * sum_dst,
                        bool small_batch_tiles = false, float relu_sqr_scale_in = 1.0f,
                        float relu_sqr_scale_out = 1.0f, bool relu_sqr_has_clamp = false) {
    static_assert(!RELU_SQR || (IQ3XXS && !SUMMED), "ReLU-squared epilogue is only valid for non-summed IQ3_XXS GEMM");
    const uint64_t elements64 = (uint64_t) valid_rows * (uint64_t) K;
    if (elements64 > SIZE_MAX / sizeof(T)) return false;
    const size_t elements = (size_t) elements64;
    ggml_sycl_pool_alloc<T> packed_x(pool, elements);
    if (packed_x.get() == nullptr) {
        GGML_LOG_WARN("%s: unable to allocate %zu bytes for packed MoE activations; using fallback\n",
                      __func__, elements * sizeof(T));
        return false;
    }

    sycl::queue & q = *stream;
    if constexpr (SUMMED) {
        GGML_ASSERT(row_mapping != nullptr && route_weights != nullptr && sum_dst != nullptr && n_ids > 0 && n_tokens > 0);
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memset(sum_dst, 0, (size_t) M * (size_t) n_tokens * sizeof(float))));
    }
    T * packed = packed_x.get();
    // The engine's XMX kernel consumes half-width activations. Convert the routed rows once here,
    // rather than re-reading F32 and converting the same activation tile for every output-N tile.
    q.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> id) {
        const size_t i = (size_t) id[0];
        packed[i] = (T) src1[i];
    });

    // Retain the existing per-16-expert shape heuristic for normal batches. In
    // short-batch mode use BM8 for every expert so a small verification batch is
    // not padded to BM64. The Intel engine uses the same work-item-table principle:
    // each workgroup reads its expert/row descriptor directly.
    std::vector<tile_desc> tiny_tiles;
    std::vector<tile_desc> small_tiles;
    std::vector<tile_desc> large_tiles;
    int64_t e = 0;
    while (e < n_as) {
        group gp{};
        while (e < n_as && gp.n < MAX_EXPERTS) {
            const int64_t first = expert_row_offsets[e];
            const int64_t last  = expert_row_offsets[e + 1];
            if (last > first) {
                gp.expert[gp.n] = (int32_t) e;
                gp.off[gp.n] = (int32_t) first;
                gp.off[gp.n + 1] = (int32_t) last;
                ++gp.n;
            }
            ++e;
        }
        if (gp.n == 0) continue;

        const int64_t group_rows = (int64_t) gp.off[gp.n] - gp.off[0];
        const int64_t avg_rows = group_rows / gp.n;
        if (small_batch_tiles) {
            append_tiles<tiny_config>(gp, tiny_tiles);
        } else if (avg_rows < 96) {
            append_tiles<small_config>(gp, small_tiles);
        } else {
            append_tiles<large_config>(gp, large_tiles);
        }
    }

    const size_t n_tiny_tiles = tiny_tiles.size();
    const size_t n_small_tiles = small_tiles.size();
    const size_t n_large_tiles = large_tiles.size();
    if (n_tiny_tiles > (size_t) INT_MAX || n_small_tiles > (size_t) INT_MAX || n_large_tiles > (size_t) INT_MAX) {
        GGML_LOG_WARN("%s: MoE tile schedule exceeds the supported launch range\n", __func__);
        return false;
    }

    // Upload the descriptor array while the host-side vector is still alive.
    // The host buffer is local to this function, so the copy must complete before
    // returning or the asynchronous transfer could read freed/reused memory.
    std::vector<tile_desc> tiles;
    tiles.reserve(n_tiny_tiles + n_small_tiles + n_large_tiles);
    tiles.insert(tiles.end(), tiny_tiles.begin(), tiny_tiles.end());
    tiles.insert(tiles.end(), small_tiles.begin(), small_tiles.end());
    tiles.insert(tiles.end(), large_tiles.begin(), large_tiles.end());
    if (tiles.empty()) return true;

    ggml_sycl_pool_alloc<tile_desc> tiles_dev(pool, tiles.size());
    if (tiles_dev.get() == nullptr) {
        GGML_LOG_WARN("%s: unable to allocate %zu bytes for MoE tile descriptors; using fallback\n",
                      __func__, tiles.size() * sizeof(tile_desc));
        return false;
    }
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(tiles_dev.get(), tiles.data(), tiles.size() * sizeof(tile_desc)).wait()));

    if constexpr (IQ3XXS) {
        if (n_tiny_tiles != 0) {
            launch_layout<tiny_config, T, false, SUMMED, true, RELU_SQR>(q, tiles_dev.get(), src0_base, expert_stride,
                packed, dst, blocks, (int) n_tiny_tiles, (int) M, (int) K, reordered,
                row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
                relu_sqr_scale_out, relu_sqr_has_clamp);
        }
        if (n_small_tiles != 0) {
            const tile_desc * small_begin = tiles_dev.get() + n_tiny_tiles;
            launch_layout<small_config, T, false, SUMMED, true, RELU_SQR>(q, small_begin, src0_base, expert_stride,
                packed, dst, blocks, (int) n_small_tiles, (int) M, (int) K, reordered,
                row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
                relu_sqr_scale_out, relu_sqr_has_clamp);
        }
        if (n_large_tiles != 0) {
            const tile_desc * large_begin = tiles_dev.get() + n_tiny_tiles + n_small_tiles;
            launch_layout<large_config, T, false, SUMMED, true, RELU_SQR>(q, large_begin, src0_base, expert_stride,
                packed, dst, blocks, (int) n_large_tiles, (int) M, (int) K, reordered,
                row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
                relu_sqr_scale_out, relu_sqr_has_clamp);
        }
    } else {
        const bool q5 = src0_type == GGML_TYPE_Q5_K;
    if (n_tiny_tiles != 0) {
        if (q5) launch_layout<tiny_config, T, true, SUMMED>(q, tiles_dev.get(), src0_base, expert_stride,
            packed, dst, blocks, (int) n_tiny_tiles, (int) M, (int) K, reordered,
            row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
            relu_sqr_scale_out, relu_sqr_has_clamp);
        else    launch_layout<tiny_config, T, false, SUMMED>(q, tiles_dev.get(), src0_base, expert_stride,
            packed, dst, blocks, (int) n_tiny_tiles, (int) M, (int) K, reordered,
            row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
            relu_sqr_scale_out, relu_sqr_has_clamp);
    }
    if (n_small_tiles != 0) {
        const tile_desc * small_begin = tiles_dev.get() + n_tiny_tiles;
        if (q5) launch_layout<small_config, T, true, SUMMED>(q, small_begin, src0_base, expert_stride,
            packed, dst, blocks, (int) n_small_tiles, (int) M, (int) K, reordered,
            row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
            relu_sqr_scale_out, relu_sqr_has_clamp);
        else    launch_layout<small_config, T, false, SUMMED>(q, small_begin, src0_base, expert_stride,
            packed, dst, blocks, (int) n_small_tiles, (int) M, (int) K, reordered,
            row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
            relu_sqr_scale_out, relu_sqr_has_clamp);
    }

    if (n_large_tiles != 0) {
        const tile_desc * large_begin = tiles_dev.get() + n_tiny_tiles + n_small_tiles;
        if (q5) launch_layout<large_config, T, true, SUMMED>(q, large_begin, src0_base, expert_stride,
            packed, dst, blocks, (int) n_large_tiles, (int) M, (int) K, reordered,
            row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
            relu_sqr_scale_out, relu_sqr_has_clamp);
        else    launch_layout<large_config, T, false, SUMMED>(q, large_begin, src0_base, expert_stride,
            packed, dst, blocks, (int) n_large_tiles, (int) M, (int) K, reordered,
            row_mapping, route_weights, n_ids, sum_dst, relu_sqr_scale_in,
            relu_sqr_scale_out, relu_sqr_has_clamp);
    }
    }
    return true;
}
#endif // GGML_SYCL_XMX_AOT_SG == 8

static bool enabled() {
    static const bool value = [] {
        const char * e = std::getenv("GGML_SYCL_MOE_XMXG_Q4K_Q5K");
#if defined(GGML_SYCL_MOE_XMXG_Q4K_Q5K_DEFAULT)
        constexpr bool default_enabled = true;
#else
        constexpr bool default_enabled = false;
#endif
        // The environment variable is an explicit override: unset uses the
        // build-time default, "0" disables, and a nonzero value enables.
        const bool value = e == nullptr ? default_enabled : std::atoi(e) != 0;
        GGML_LOG_INFO("%s: %d\n", "GGML_SYCL_MOE_XMXG_Q4K_Q5K", value ? 1 : 0);
        return value;
    }();
    return value;
}
static bool iq3_xxs_enabled() {
    static const bool value = [] {
        const char * e = std::getenv("GGML_SYCL_MOE_XMXG_IQ3_XXS");
#if defined(GGML_SYCL_MOE_XMXG_IQ3_XXS_DEFAULT)
        constexpr bool default_enabled = GGML_SYCL_MOE_XMXG_IQ3_XXS_DEFAULT != 0;
#else
        // Keep the new IQ3_XXS path opt-in until it has passed on-device
        // numerical and performance validation. Existing kernels remain fallback.
        constexpr bool default_enabled = false;
#endif
        const bool enabled = e == nullptr ? default_enabled : std::atoi(e) != 0;
        GGML_LOG_INFO("GGML_SYCL_MOE_XMXG_IQ3_XXS: %d (%s)\n",
                      enabled ? 1 : 0, e == nullptr ? "build default" : "environment override");
        return enabled;
    }();
    return value;
}

static bool enabled(ggml_type type) {
    return type == GGML_TYPE_IQ3_XXS ? iq3_xxs_enabled() : enabled();
}
    static size_t moe_block_bytes(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q4_K:    return sizeof(block_q4_K);
            case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);
            case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
            default:                return 0;
        }
    }

    static const char * moe_type_name(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q4_K:    return "Q4_K";
            case GGML_TYPE_Q5_K:    return "Q5_K";
            case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
            default:                return "unknown";
        }
    }
} // namespace fg_xmxg

bool ggml_sycl_grouped_xmxg_q4k_q5k(ggml_type src0_type, bool reordered, const void * src0_base,
                                     size_t expert_stride, const float * src1, int32_t src1_prec, float * dst,
                                     const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K,
                                     int64_t total_rows, ggml_sycl_pool & pool, dpct::queue_ptr stream,
                                     bool relu_sqr, float relu_sqr_scale_in,
                                     float relu_sqr_scale_out, bool relu_sqr_has_clamp) {
    if (!fg_xmxg::enabled(src0_type) ||
        (src0_type != GGML_TYPE_Q4_K && src0_type != GGML_TYPE_Q5_K && src0_type != GGML_TYPE_IQ3_XXS) ||
        g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type)) {
        return false;
    }
    if (src0_base == nullptr || src1 == nullptr || dst == nullptr || expert_row_offsets == nullptr ||
        n_as <= 0 || n_as > INT32_MAX || M <= 0 || K <= 0 || M % 128 != 0 || K % QK_K != 0 ||
        M > INT32_MAX || K > INT32_MAX || total_rows <= 0 || total_rows > INT32_MAX || expert_stride == 0 || !stream) {
        return false;
    }
#if defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 8
    return false;
#else
    // This kernel uses the engine's 8-lane 8x8x16 XMX tile. Support both F16 (combo 4) and
    // BF16 (combo 7), respecting the same precision request as the existing fused-GEMM path.
    const int combo = fg_pick_combo(stream, GGML_TYPE_F32, src1_prec);
    if (combo != 4 && combo != 7) return false;

    const size_t block_bytes = fg_xmxg::moe_block_bytes(src0_type);
    if (expert_stride % block_bytes != 0 || expert_stride / block_bytes > INT32_MAX) return false;
    const int blocks = (int) (expert_stride / block_bytes);
    const uint64_t expected_blocks = (uint64_t) M * (uint64_t) (K / QK_K);
    if ((uint64_t) blocks != expected_blocks) return false;
    if (expert_row_offsets[0] != 0) return false;
    int64_t n_active = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        if (expert_row_offsets[e + 1] < expert_row_offsets[e]) return false;
        n_active += expert_row_offsets[e + 1] > expert_row_offsets[e];
        if (expert_row_offsets[e + 1] > INT32_MAX) return false;
    }
    const int64_t valid_rows = expert_row_offsets[n_as];
    if (n_active == 0 || valid_rows <= n_active * 64 || valid_rows > total_rows) return false;

    if (relu_sqr && src0_type != GGML_TYPE_IQ3_XXS) return false;
    if (src0_type == GGML_TYPE_IQ3_XXS) {
        // IQ3_XXS uses its dedicated packed-A decoder in the grouped XMX kernel.
        // Keep it behind the type-specific opt-in above; Q4_K/Q5_K retain their existing path.
        if (relu_sqr) {
            if (combo == 4) {
                return fg_xmxg::run_grouped<sycl::half, false, true, true>(src0_type, reordered, src0_base, expert_stride,
                    src1, dst, expert_row_offsets, n_as, M, K, valid_rows, blocks, pool, stream,
                    nullptr, nullptr, 0, 0, nullptr, false, relu_sqr_scale_in,
                    relu_sqr_scale_out, relu_sqr_has_clamp);
            }
            using bf16 = sycl::ext::oneapi::bfloat16;
            return fg_xmxg::run_grouped<bf16, false, true, true>(src0_type, reordered, src0_base, expert_stride,
                src1, dst, expert_row_offsets, n_as, M, K, valid_rows, blocks, pool, stream,
                nullptr, nullptr, 0, 0, nullptr, false, relu_sqr_scale_in,
                relu_sqr_scale_out, relu_sqr_has_clamp);
        }
        if (combo == 4) {
            return fg_xmxg::run_grouped<sycl::half, false, true>(src0_type, reordered, src0_base, expert_stride,
                src1, dst, expert_row_offsets, n_as, M, K, valid_rows, blocks, pool, stream,
                nullptr, nullptr, 0, 0, nullptr);
        }
        using bf16 = sycl::ext::oneapi::bfloat16;
        return fg_xmxg::run_grouped<bf16, false, true>(src0_type, reordered, src0_base, expert_stride,
            src1, dst, expert_row_offsets, n_as, M, K, valid_rows, blocks, pool, stream,
            nullptr, nullptr, 0, 0, nullptr);
    }
    if (combo == 4) {
        return fg_xmxg::run_grouped<sycl::half, false>(src0_type, reordered, src0_base, expert_stride,
                                                src1, dst, expert_row_offsets, n_as, M, K,
                                                valid_rows, blocks, pool, stream, nullptr, nullptr, 0, 0, nullptr);
    }
    using bf16 = sycl::ext::oneapi::bfloat16;
    return fg_xmxg::run_grouped<bf16, false>(src0_type, reordered, src0_base, expert_stride,
                                      src1, dst, expert_row_offsets, n_as, M, K,
                                      valid_rows, blocks, pool, stream, nullptr, nullptr, 0, 0, nullptr);
#endif
}

// Fused gate-up/SwiGLU variant for a merged expert tensor with [gate rows][up rows].
// M is the output FFN width (half of src0->ne[1]); src0 stores 2*M rows.
bool ggml_sycl_grouped_xmxg_q4k_q5k_swiglu(ggml_type src0_type, bool reordered, const void * src0_base,
                                             size_t expert_stride, const float * src1, int32_t src1_prec,
                                             float * dst, const int64_t * expert_row_offsets,
                                             int64_t n_as, int64_t M, int64_t K, int64_t total_rows,
                                             ggml_sycl_pool & pool, dpct::queue_ptr stream,
                                             const mmid_row_mapping * row_mapping, int64_t src1_ne1, int64_t src1_ne2) {
    if (!fg_xmxg::enabled(src0_type)) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: grouped XMXG feature/type is disabled\n");
        return false;
    }
    if (src0_type != GGML_TYPE_Q4_K && src0_type != GGML_TYPE_Q5_K &&
        src0_type != GGML_TYPE_IQ3_XXS) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: unsupported weight type\n");
        return false;
    }
    if (g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type)) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: precision or XMX gather-type mask\n");
        return false;
    }
    if (src0_base == nullptr || src1 == nullptr || dst == nullptr || expert_row_offsets == nullptr ||
        n_as <= 0 || n_as > INT32_MAX || M <= 0 || K <= 0 || M % 128 != 0 || K % QK_K != 0 ||
        M > INT32_MAX / 2 || K > INT32_MAX || total_rows <= 0 || total_rows > INT32_MAX ||
        expert_stride == 0 || !stream) {
        if (g_ggml_sycl_debug) {
            GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: invalid arguments/shape (M=%lld K=%lld rows=%lld experts=%lld stride=%zu)\n",
                          (long long) M, (long long) K, (long long) total_rows, (long long) n_as, expert_stride);
        }
        return false;
    }
#if defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 8
    if (g_ggml_sycl_debug) {
        GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: fused gate-up kernel requires subgroup 8; AOT subgroup=%d\n",
                      GGML_SYCL_XMX_AOT_SG);
    }
    return false;
#else
    const int combo = fg_pick_combo(stream, GGML_TYPE_F32, src1_prec);
    if (combo != 4 && combo != 7) {
        if (g_ggml_sycl_debug) {
            GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: no supported F16/BF16 XMX combination (combo=%d, src1_prec=%d)\n",
                          combo, src1_prec);
        }
        return false;
    }

    const size_t block_bytes = fg_xmxg::moe_block_bytes(src0_type);
    if (block_bytes == 0 || expert_stride % block_bytes != 0 || expert_stride / block_bytes > INT32_MAX) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: expert stride is not quant-block aligned\n");
        return false;
    }
    const int blocks = (int) (expert_stride / block_bytes);
    const uint64_t expected_blocks = 2ull * (uint64_t) M * (uint64_t) (K / QK_K);
    if ((uint64_t) blocks != expected_blocks) {
        if (g_ggml_sycl_debug) {
            GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: expert weight block count mismatch (got=%d expected=%llu)\n",
                          blocks, (unsigned long long) expected_blocks);
        }
        return false;
    }
    if (expert_row_offsets[0] != 0) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: first expert row offset is not zero\n");
        return false;
    }
    int64_t n_active = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        if (expert_row_offsets[e + 1] < expert_row_offsets[e]) {
            if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: expert offsets are not monotonic at expert=%lld\n", (long long) e);
            return false;
        }
        n_active += expert_row_offsets[e + 1] > expert_row_offsets[e];
        if (expert_row_offsets[e + 1] > INT32_MAX) {
            if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject: expert row offset exceeds INT32_MAX at expert=%lld\n", (long long) e);
            return false;
        }
    }
    const int64_t valid_rows = expert_row_offsets[n_as];
    if (n_active == 0 || valid_rows <= 0 || valid_rows > total_rows) {
        if (g_ggml_sycl_debug) {
            GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] reject invalid route counts: active=%lld valid_rows=%lld total_rows=%lld\n",
                          (long long) n_active, (long long) valid_rows, (long long) total_rows);
        }
        return false;
    }
    // Exactly 64 rows/expert belongs to small_config (BM=64); partial expert tiles are padded.
    // Do not reject the boundary case using the old strict >64 rows/expert guard.
    if (g_ggml_sycl_debug) {
        GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] accepted: type=%s combo=%s M=%lld K=%lld experts=%lld rows=%lld avg_rows=%.2f subgroup=8\n",
                      fg_xmxg::moe_type_name(src0_type), fg_combo_name(combo).c_str(),
                      (long long) M, (long long) K, (long long) n_active, (long long) valid_rows,
                      (double) valid_rows / (double) n_active);
    }

    if (src0_type == GGML_TYPE_IQ3_XXS) {
        if (combo == 4) {
            return fg_xmxg::run_grouped_swiglu<sycl::half, true>(src0_type, reordered,
                src0_base, expert_stride, blocks, src0_base, expert_stride, blocks, (int) M,
                src1, dst, expert_row_offsets, n_as, M, K, valid_rows, pool, stream, false,
                row_mapping, src1_ne1, src1_ne2);
        }
        using bf16 = sycl::ext::oneapi::bfloat16;
        return fg_xmxg::run_grouped_swiglu<bf16, true>(src0_type, reordered,
            src0_base, expert_stride, blocks, src0_base, expert_stride, blocks, (int) M,
            src1, dst, expert_row_offsets, n_as, M, K, valid_rows, pool, stream, false,
            row_mapping, src1_ne1, src1_ne2);
    }
    if (combo == 4) {
        return fg_xmxg::run_grouped_swiglu<sycl::half>(src0_type, reordered,
            src0_base, expert_stride, blocks, src0_base, expert_stride, blocks, (int) M,
            src1, dst, expert_row_offsets, n_as, M, K, valid_rows, pool, stream, false,
            row_mapping, src1_ne1, src1_ne2);
    }
    using bf16 = sycl::ext::oneapi::bfloat16;
    return fg_xmxg::run_grouped_swiglu<bf16>(src0_type, reordered,
        src0_base, expert_stride, blocks, src0_base, expert_stride, blocks, (int) M,
        src1, dst, expert_row_offsets, n_as, M, K, valid_rows, pool, stream, false,
        row_mapping, src1_ne1, src1_ne2);
#endif
}

// Fused gate-up/SwiGLU for models that store gate and up as separate expert tensors.
// Both matrices use the same sorted routing and packed activation rows; each workgroup
// computes gate first, then up, and overwrites the temporary gate output with SiLU(gate)*up.
bool ggml_sycl_grouped_xmxg_q4k_q5k_swiglu_separate(
        ggml_type src0_type, bool reordered,
        const void * gate_base, size_t gate_expert_stride,
        const void * up_base, size_t up_expert_stride,
        const float * src1, int32_t src1_prec, float * dst,
        const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K, int64_t total_rows,
        ggml_sycl_pool & pool, dpct::queue_ptr stream,
        const mmid_row_mapping * row_mapping, int64_t src1_ne1, int64_t src1_ne2) {
    if (!fg_xmxg::enabled(src0_type) ||
        (src0_type != GGML_TYPE_Q4_K && src0_type != GGML_TYPE_Q5_K && src0_type != GGML_TYPE_IQ3_XXS) ||
        g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type)) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] separate reject: feature/type/precision disabled\n");
        return false;
    }
    if (gate_base == nullptr || up_base == nullptr || src1 == nullptr || dst == nullptr ||
        expert_row_offsets == nullptr || n_as <= 0 || n_as > INT32_MAX || M <= 0 || K <= 0 ||
        M % 128 != 0 || K % QK_K != 0 || M > INT32_MAX || K > INT32_MAX ||
        total_rows <= 0 || total_rows > INT32_MAX || gate_expert_stride == 0 ||
        up_expert_stride == 0 || !stream) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] separate reject: invalid arguments/shape\n");
        return false;
    }
#if defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 8
    if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] separate reject: AOT subgroup is not 8\n");
    return false;
#else
    const int combo = fg_pick_combo(stream, GGML_TYPE_F32, src1_prec);
    if (combo != 4 && combo != 7) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] separate reject: unsupported XMX combo=%d\n", combo);
        return false;
    }
    const size_t block_bytes = fg_xmxg::moe_block_bytes(src0_type);
    if (block_bytes == 0 || gate_expert_stride % block_bytes != 0 || up_expert_stride % block_bytes != 0 ||
        gate_expert_stride / block_bytes > INT32_MAX || up_expert_stride / block_bytes > INT32_MAX) {
        if (g_ggml_sycl_debug) GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] separate reject: expert stride is not quant-block aligned\n");
        return false;
    }
    const int gate_blocks = (int) (gate_expert_stride / block_bytes);
    const int up_blocks = (int) (up_expert_stride / block_bytes);
    const uint64_t expected_blocks = (uint64_t) M * (uint64_t) (K / QK_K);
    if ((uint64_t) gate_blocks != expected_blocks || (uint64_t) up_blocks != expected_blocks) {
        if (g_ggml_sycl_debug) {
            GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] separate reject: block count gate=%d up=%d expected=%llu\n",
                          gate_blocks, up_blocks, (unsigned long long) expected_blocks);
        }
        return false;
    }
    if (expert_row_offsets[0] != 0) return false;
    int64_t n_active = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        if (expert_row_offsets[e + 1] < expert_row_offsets[e] || expert_row_offsets[e + 1] > INT32_MAX) return false;
        n_active += expert_row_offsets[e + 1] > expert_row_offsets[e];
    }
    const int64_t valid_rows = expert_row_offsets[n_as];
    if (n_active == 0 || valid_rows <= 0 || valid_rows > total_rows) return false;
    if (g_ggml_sycl_debug) {
        GGML_LOG_INFO("[SYCL][MOE-GLU][XMXG] separate accepted: type=%s combo=%s M=%lld K=%lld experts=%lld rows=%lld\n",
                      fg_xmxg::moe_type_name(src0_type), fg_combo_name(combo).c_str(),
                      (long long) M, (long long) K, (long long) n_active, (long long) valid_rows);
    }
    if (src0_type == GGML_TYPE_IQ3_XXS) {
        if (combo == 4) {
            return fg_xmxg::run_grouped_swiglu<sycl::half, true>(src0_type, reordered,
                gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, 0,
                src1, dst, expert_row_offsets, n_as, M, K, valid_rows, pool, stream, false,
                row_mapping, src1_ne1, src1_ne2);
        }
        using bf16 = sycl::ext::oneapi::bfloat16;
        return fg_xmxg::run_grouped_swiglu<bf16, true>(src0_type, reordered,
            gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, 0,
            src1, dst, expert_row_offsets, n_as, M, K, valid_rows, pool, stream, false,
            row_mapping, src1_ne1, src1_ne2);
    }
    if (combo == 4) {
        return fg_xmxg::run_grouped_swiglu<sycl::half>(src0_type, reordered,
            gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, 0,
            src1, dst, expert_row_offsets, n_as, M, K, valid_rows, pool, stream, false,
            row_mapping, src1_ne1, src1_ne2);
    }
    using bf16 = sycl::ext::oneapi::bfloat16;
    return fg_xmxg::run_grouped_swiglu<bf16>(src0_type, reordered,
        gate_base, gate_expert_stride, gate_blocks, up_base, up_expert_stride, up_blocks, 0,
        src1, dst, expert_row_offsets, n_as, M, K, valid_rows, pool, stream, false,
        row_mapping, src1_ne1, src1_ne2);
#endif
}

// Keep graph preflight and the execution wrapper on exactly the same runtime
// gates. In particular, do not record a graph for a precision combination that
// would make the operator fall back to the host-scheduled grouped GEMM path.
bool ggml_sycl_xmxg_q4k_q5k_swiglu_separate_device_offsets_available(
        ggml_type src0_type, int32_t src1_prec, dpct::queue_ptr stream) {
    if (!stream || !fg_xmxg::enabled(src0_type) ||
        (src0_type != GGML_TYPE_Q4_K && src0_type != GGML_TYPE_Q5_K && src0_type != GGML_TYPE_IQ3_XXS) ||
        g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type)) {
        return false;
    }
#if defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 8
    return false;
#else
    const int combo = fg_pick_combo(stream, GGML_TYPE_F32, src1_prec);
    return combo == 4 || combo == 7;
#endif
}

// Device-offset variant for separate gate/up SwiGLU. Expert offsets and BM64/BM128
// tile prefixes remain device-resident; no host boundary readback or descriptor upload.
bool ggml_sycl_grouped_xmxg_q4k_q5k_swiglu_separate_device_offsets(
        ggml_type src0_type, bool reordered,
        const void * gate_base, size_t gate_expert_stride,
        const void * up_base, size_t up_expert_stride,
        const char * src1_original, size_t src1_nb1, size_t src1_nb2, int64_t src1_ne1, int64_t src1_ne2,
        const mmid_row_mapping * row_mapping, int32_t src1_prec, float * dst,
        const int32_t * expert_offsets_device, int64_t n_as, int64_t M, int64_t K,
        int64_t total_rows, const sycl::event & route_ready, sycl::event * gemm_done,
        const ggml_sycl_moe_scratch_view * scratch,
        ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    if (!ggml_sycl_xmxg_q4k_q5k_swiglu_separate_device_offsets_available(
            src0_type, src1_prec, stream)) {
        return false;
    }
    if (gate_base == nullptr || up_base == nullptr || src1_original == nullptr || row_mapping == nullptr ||
        dst == nullptr || expert_offsets_device == nullptr || gemm_done == nullptr || scratch == nullptr ||
        src1_nb1 == 0 || src1_nb2 == 0 || src1_ne1 <= 0 || src1_ne2 <= 0 || n_as <= 0 || n_as > INT32_MAX ||
        M <= 0 || M % 128 != 0 || M > INT32_MAX || K <= 0 || K % QK_K != 0 || K > INT32_MAX ||
        total_rows <= 0 || total_rows > INT32_MAX || gate_expert_stride == 0 || up_expert_stride == 0 || !stream) {
        return false;
    }
#if defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 8
    return false;
#else
    const int combo = fg_pick_combo(stream, GGML_TYPE_F32, src1_prec);

    const size_t block_bytes = fg_xmxg::moe_block_bytes(src0_type);
    if (block_bytes == 0 || gate_expert_stride % block_bytes != 0 || up_expert_stride % block_bytes != 0 ||
        gate_expert_stride / block_bytes > INT32_MAX || up_expert_stride / block_bytes > INT32_MAX) {
        return false;
    }
    const int gate_blocks = (int) (gate_expert_stride / block_bytes);
    const int up_blocks = (int) (up_expert_stride / block_bytes);
    const uint64_t expected_blocks = (uint64_t) M * (uint64_t) (K / QK_K);
    if ((uint64_t) gate_blocks != expected_blocks || (uint64_t) up_blocks != expected_blocks) return false;

    if (src0_type == GGML_TYPE_IQ3_XXS) {
        if (combo == 4) {
            return fg_xmxg::run_grouped_swiglu_device_offsets<sycl::half, true>(
                src0_type, reordered, gate_base, gate_expert_stride, gate_blocks,
                up_base, up_expert_stride, up_blocks, src1_original, src1_nb1, src1_nb2, src1_ne1, src1_ne2,
                row_mapping, dst, expert_offsets_device,
                (int) n_as, M, K, total_rows, route_ready, gemm_done, scratch, pool, stream);
        }
        using bf16 = sycl::ext::oneapi::bfloat16;
        return fg_xmxg::run_grouped_swiglu_device_offsets<bf16, true>(
            src0_type, reordered, gate_base, gate_expert_stride, gate_blocks,
            up_base, up_expert_stride, up_blocks, src1_original, src1_nb1, src1_nb2, src1_ne1, src1_ne2,
            row_mapping, dst, expert_offsets_device,
            (int) n_as, M, K, total_rows, route_ready, gemm_done, scratch, pool, stream);
    }
    if (combo == 4) {
        return fg_xmxg::run_grouped_swiglu_device_offsets<sycl::half>(
            src0_type, reordered, gate_base, gate_expert_stride, gate_blocks,
            up_base, up_expert_stride, up_blocks, src1_original, src1_nb1, src1_nb2, src1_ne1, src1_ne2,
            row_mapping, dst, expert_offsets_device,
            (int) n_as, M, K, total_rows, route_ready, gemm_done, scratch, pool, stream);
    }
    using bf16 = sycl::ext::oneapi::bfloat16;
    return fg_xmxg::run_grouped_swiglu_device_offsets<bf16>(
        src0_type, reordered, gate_base, gate_expert_stride, gate_blocks,
        up_base, up_expert_stride, up_blocks, src1_original, src1_nb1, src1_nb2, src1_ne1, src1_ne2,
        row_mapping, dst, expert_offsets_device,
        (int) n_as, M, K, total_rows, route_ready, gemm_done, scratch, pool, stream);
#endif
}

// Fused down-projection variant: route-weight each XMX accumulator tile and reduce it directly
// into [n_embd, n_tokens], avoiding the intermediate [n_embd, top_k, n_tokens] product tensor.
bool ggml_sycl_grouped_xmxg_q4k_q5k_sum(ggml_type src0_type, bool reordered, const void * src0_base,
                                         size_t expert_stride, const float * src1, int32_t src1_prec,
                                         const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K,
                                         int64_t total_rows, const mmid_row_mapping * row_mapping,
                                         const float * route_weights, int n_ids, int64_t n_tokens,
                                         float * sum_dst, ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    if (!fg_xmxg::enabled(src0_type) ||
        (src0_type != GGML_TYPE_Q4_K && src0_type != GGML_TYPE_Q5_K && src0_type != GGML_TYPE_IQ3_XXS) ||
        g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type)) {
        return false;
    }
    if (src0_base == nullptr || src1 == nullptr || expert_row_offsets == nullptr || row_mapping == nullptr ||
        route_weights == nullptr || sum_dst == nullptr || n_ids <= 0 || n_tokens <= 0 ||
        n_as <= 0 || n_as > INT32_MAX || M <= 0 || K <= 0 || M % 128 != 0 || K % QK_K != 0 ||
        M > INT32_MAX || K > INT32_MAX || total_rows <= 0 || total_rows > INT32_MAX ||
        (uint64_t) total_rows != (uint64_t) n_ids * (uint64_t) n_tokens ||
        (uint64_t) M > SIZE_MAX / sizeof(float) / (uint64_t) n_tokens || expert_stride == 0 || !stream) {
        return false;
    }
#if defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 8
    return false;
#else
    const int combo = fg_pick_combo(stream, GGML_TYPE_F32, src1_prec);
    if (combo != 4 && combo != 7) return false;

    const size_t block_bytes = fg_xmxg::moe_block_bytes(src0_type);
    if (block_bytes == 0 || expert_stride % block_bytes != 0 || expert_stride / block_bytes > INT32_MAX) return false;
    const int blocks = (int) (expert_stride / block_bytes);
    const uint64_t expected_blocks = (uint64_t) M * (uint64_t) (K / QK_K);
    if ((uint64_t) blocks != expected_blocks || expert_row_offsets[0] != 0) return false;
    int64_t n_active = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        if (expert_row_offsets[e + 1] < expert_row_offsets[e]) return false;
        n_active += expert_row_offsets[e + 1] > expert_row_offsets[e];
        if (expert_row_offsets[e + 1] > INT32_MAX) return false;
    }
    const int64_t valid_rows = expert_row_offsets[n_as];
    const bool small_batch = fg_xmxg::small_batch_xmx_enabled() &&
                             n_tokens >= 2 && n_tokens <= 8 && valid_rows <= n_active * 8;
    if (n_active == 0 || valid_rows > total_rows ||
        (valid_rows <= n_active * 64 && !small_batch)) return false;

    if (small_batch && g_ggml_sycl_debug) {
        GGML_LOG_INFO("[SYCL][MOE-DOWN][XMXG] short-batch BM8 scheduler enabled: tokens=%lld routed_rows=%lld active_experts=%lld\n",
                      (long long) n_tokens, (long long) valid_rows, (long long) n_active);
    }
    if (src0_type == GGML_TYPE_IQ3_XXS) {
        if (combo == 4) {
            return fg_xmxg::run_grouped<sycl::half, true, true>(src0_type, reordered, src0_base, expert_stride,
                src1, nullptr, expert_row_offsets, n_as, M, K, valid_rows, blocks, pool, stream,
                row_mapping, route_weights, n_ids, n_tokens, sum_dst, small_batch);
        }
        using bf16 = sycl::ext::oneapi::bfloat16;
        return fg_xmxg::run_grouped<bf16, true, true>(src0_type, reordered, src0_base, expert_stride,
            src1, nullptr, expert_row_offsets, n_as, M, K, valid_rows, blocks, pool, stream,
            row_mapping, route_weights, n_ids, n_tokens, sum_dst, small_batch);
    }
    if (combo == 4) {
        return fg_xmxg::run_grouped<sycl::half, true>(src0_type, reordered, src0_base, expert_stride,
            src1, nullptr, expert_row_offsets, n_as, M, K, valid_rows, blocks, pool, stream,
            row_mapping, route_weights, n_ids, n_tokens, sum_dst, small_batch);
    }
    using bf16 = sycl::ext::oneapi::bfloat16;
    return fg_xmxg::run_grouped<bf16, true>(src0_type, reordered, src0_base, expert_stride,
        src1, nullptr, expert_row_offsets, n_as, M, K, valid_rows, blocks, pool, stream,
        row_mapping, route_weights, n_ids, n_tokens, sum_dst, small_batch);
#endif
}

bool ggml_sycl_grouped_dequant_gemm(ggml_type src0_type, bool reordered, const void * src0_base, size_t expert_stride,
                                    const float * src1, int32_t src1_prec, float * dst,
                                    const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K,
                                    int64_t total_rows, std::vector<ggml_sycl_gg_tile> & tiles,
                                    ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    int64_t n_active = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        n_active += expert_row_offsets[e + 1] > expert_row_offsets[e];
    }
    if (g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type) || !fg_visit_type(src0_type, reordered, [](auto) {})) {
        return false;
    }
    if (!ggml_sycl_grouped_dequant_gemm_shape_ok(src0_type, M, K, total_rows, n_active)) {
        return false;
    }
    const int combo = fg_esimd_remap(stream, fg_pick_combo(stream, GGML_TYPE_F32, src1_prec), src0_type, reordered);
    if (combo < 0) {
        return false;
    }
    bool launched = false;
    fg_visit_combo(combo, [&](auto s) {
        launched = fg_grouped_run<decltype(s)>(src0_type, reordered, src0_base, expert_stride, src1, dst,
                                               expert_row_offsets, n_as, M, K, tiles, pool, stream);
    });
    return launched;
}
