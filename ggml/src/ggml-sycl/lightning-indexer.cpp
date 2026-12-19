#include "lightning-indexer.hpp"
#include "dequantize.hpp"

#include <algorithm>
#include <limits>

template <ggml_type K_TYPE>
static __dpct_inline__ float lightning_indexer_load_k_f32(const char * k_row, const int64_t i) {
    if constexpr (K_TYPE == GGML_TYPE_F16) {
        return static_cast<float>(((const sycl::half *) k_row)[i]);
    } else if constexpr (K_TYPE == GGML_TYPE_F32) {
        return ((const float *) k_row)[i];
    } else if constexpr (K_TYPE == GGML_TYPE_BF16) {
        return static_cast<float>(((const sycl::ext::oneapi::bfloat16 *) k_row)[i]);
    } else if constexpr (K_TYPE == GGML_TYPE_Q4_0 || K_TYPE == GGML_TYPE_Q4_1 ||
                         K_TYPE == GGML_TYPE_Q5_0 || K_TYPE == GGML_TYPE_Q5_1) {
        constexpr int64_t QK = QK4_0;
        const int64_t ib = i / QK;
        const int iqs = i % (QK / 2);
        dfloat2 kv;
        if constexpr (K_TYPE == GGML_TYPE_Q4_0) {
            dequantize_q4_0(k_row, ib, iqs, kv);
        } else if constexpr (K_TYPE == GGML_TYPE_Q4_1) {
            dequantize_q4_1(k_row, ib, iqs, kv);
        } else if constexpr (K_TYPE == GGML_TYPE_Q5_0) {
            dequantize_q5_0(k_row, ib, iqs, kv);
        } else {
            dequantize_q5_1(k_row, ib, iqs, kv);
        }
        return i % QK < QK / 2 ? static_cast<float>(kv.x()) : static_cast<float>(kv.y());
    } else if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
        const int64_t i0 = i & ~int64_t(1);
        dfloat2 kv;
        dequantize_q8_0(k_row, i0 / QK8_0, i0 % QK8_0, kv);
        return (i & 1) ? static_cast<float>(kv.y()) : static_cast<float>(kv.x());
    } else if constexpr (K_TYPE == GGML_TYPE_IQ4_NL) {
        const int64_t i0 = i & ~int64_t(1);
        dfloat2 kv;
        dequantize_iq4_nl(k_row, i0 / QK4_NL, i0 % QK4_NL, kv);
        return (i & 1) ? static_cast<float>(kv.y()) : static_cast<float>(kv.x());
    } else {
        return 0.0f;
    }
}

// Each work-group scores eight query rows against one tile of 64 cached keys.
// Keys are staged once and reused by all query rows in the group.
template <ggml_type K_TYPE>
static void lightning_indexer_f32_sycl_tiled(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        const int32_t * n_live,
        queue_ptr stream) {

    constexpr int64_t TILE_TOKENS = 8;
    constexpr int64_t TILE_KEYS = 64;
    constexpr int64_t HEADS_PER_PASS = 2;
    constexpr int64_t N_HEAD = 4;
    constexpr int64_t N_EMBD = 128;
    constexpr int64_t KEY_STRIDE = TILE_KEYS + 1;
    // Match the upstream CUDA tile's 32 key lanes per token. On Intel's 16-lane
    // subgroups, two subgroups cooperate on each token, with two keys per lane.
    constexpr int64_t KEY_LANES = 2 * WARP_SIZE;
    constexpr int64_t GROUP_SIZE = TILE_TOKENS * KEY_LANES;
    constexpr int64_t KEYS_PER_THREAD = TILE_KEYS / KEY_LANES;

    static_assert(WARP_SIZE == 16, "the SYCL Lightning Indexer tile is tuned for 16-lane Intel subgroups");
    static_assert(TILE_KEYS % KEY_LANES == 0, "key tile must be divisible by key lanes");
    static_assert(KEY_LANES == 2 * WARP_SIZE, "the tile uses two Intel subgroups per token");

    const int64_t n_batch_tiles = n_batch / TILE_TOKENS + (n_batch % TILE_TOKENS != 0);
    const int64_t n_kv_tiles = n_kv / TILE_KEYS + (n_kv % TILE_KEYS != 0);
    const int64_t max_kv_tiles_per_launch = std::numeric_limits<int32_t>::max() / GROUP_SIZE;

    GGML_ASSERT(n_stream > 0 && n_stream <= std::numeric_limits<int32_t>::max());
    GGML_ASSERT(n_batch_tiles <= std::numeric_limits<int32_t>::max());
    GGML_ASSERT(n_kv_tiles > 0);

    const sycl::range<3> local_range(1, 1, GROUP_SIZE);

    // Keep every range dimension representable by the default 32-bit SYCL ID query.
    for (int64_t kv_tile_base = 0; kv_tile_base < n_kv_tiles;) {
        const int64_t kv_tiles_this_launch = std::min(
            n_kv_tiles - kv_tile_base, max_kv_tiles_per_launch);
        const sycl::range<3> global_range(
            (size_t) n_stream,
            (size_t) n_batch_tiles,
            (size_t) (kv_tiles_this_launch * GROUP_SIZE));

        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> k_tile(
                sycl::range<1>(N_EMBD * KEY_STRIDE), cgh);
            sycl::local_accessor<float, 1> q_tile(
                sycl::range<1>(HEADS_PER_PASS * TILE_TOKENS * N_EMBD), cgh);
            sycl::local_accessor<float, 1> w_tile(
                sycl::range<1>(HEADS_PER_PASS * TILE_TOKENS), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(global_range, local_range),
                [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    const int64_t i_stream = item.get_group(0);
                    const int64_t start_batch = (int64_t) item.get_group(1) * TILE_TOKENS;
                    const int64_t start_kv = (kv_tile_base + (int64_t) item.get_group(2)) * TILE_KEYS;
                    const int local_id = (int) item.get_local_id(2);
                    const int token = local_id / KEY_LANES;
                    const int lane = local_id % KEY_LANES;
                    const int64_t n_kv_live = n_live
                        ? std::min<int64_t>(n_kv, std::max<int64_t>((int64_t) n_live[0], 0))
                        : n_kv;

                    // Entire key tiles past the live count are uniform across the group.
                    // Skip their query/key work and only write the required -inf scores.
                    if (start_kv >= n_kv_live) {
                        const int64_t i_batch = start_batch + token;
                        if (i_batch < n_batch) {
                            float * dst_row = (float *) ((char *) dst + i_batch * nb1 + i_stream * nb3);
                            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                                const int64_t i_kv = start_kv + lane + j * KEY_LANES;
                                if (i_kv < n_kv) {
                                    dst_row[i_kv] = -std::numeric_limits<float>::infinity();
                                }
                            }
                        }
                        return;
                    }

                    // Stage K in transposed, padded layout for coalesced key-lane reads.
                    for (int64_t i = local_id; i < TILE_KEYS * N_EMBD; i += GROUP_SIZE) {
                        const int64_t i_kv = i / N_EMBD;
                        const int64_t i_embd = i % N_EMBD;
                        float value = 0.0f;
                        if (start_kv + i_kv < n_kv_live) {
                            const char * k_row = k + (start_kv + i_kv) * nbk2 + i_stream * nbk3;
                            value = lightning_indexer_load_k_f32<K_TYPE>(k_row, i_embd);
                        }
                        k_tile[i_embd * KEY_STRIDE + i_kv] = value;
                    }
                    sycl::group_barrier(item.get_group());

                    float score[KEYS_PER_THREAD] = {};

                    for (int64_t head_base = 0; head_base < N_HEAD; head_base += HEADS_PER_PASS) {
                        // Stage two query heads and weights for all query rows in this tile.
                        for (int i = local_id; i < HEADS_PER_PASS * TILE_TOKENS * N_EMBD; i += GROUP_SIZE) {
                            const int head = i / (TILE_TOKENS * N_EMBD);
                            const int batch = (i / N_EMBD) % TILE_TOKENS;
                            const int embd = i % N_EMBD;
                            const int64_t i_batch = start_batch + batch;
                            float value = 0.0f;
                            if (i_batch < n_batch) {
                                const char * q_row = q + (head_base + head) * nbq1 + i_batch * nbq2 + i_stream * nbq3;
                                value = ((const float *) q_row)[embd];
                            }
                            q_tile[i] = value;
                        }
                        for (int i = local_id; i < HEADS_PER_PASS * TILE_TOKENS; i += GROUP_SIZE) {
                            const int head = i / TILE_TOKENS;
                            const int batch = i % TILE_TOKENS;
                            const int64_t i_batch = start_batch + batch;
                            float value = 0.0f;
                            if (i_batch < n_batch) {
                                const char * w_row = w + i_batch * nbw1 + i_stream * nbw3;
                                value = ((const float *) w_row)[head_base + head];
                            }
                            w_tile[i] = value;
                        }
                        sycl::group_barrier(item.get_group());

                        float dot[HEADS_PER_PASS][KEYS_PER_THREAD] = {};
                        for (int embd = 0; embd < N_EMBD; ++embd) {
                            const float q0 = q_tile[(0 * TILE_TOKENS + token) * N_EMBD + embd];
                            const float q1 = q_tile[(1 * TILE_TOKENS + token) * N_EMBD + embd];
                            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                                const int64_t i_kv = lane + j * KEY_LANES;
                                const float k_value = k_tile[embd * KEY_STRIDE + i_kv];
                                dot[0][j] = sycl::fma(q0, k_value, dot[0][j]);
                                dot[1][j] = sycl::fma(q1, k_value, dot[1][j]);
                            }
                        }

                        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                            score[j] += sycl::max(dot[0][j], 0.0f) *
                                w_tile[0 * TILE_TOKENS + token];
                            score[j] += sycl::max(dot[1][j], 0.0f) *
                                w_tile[1 * TILE_TOKENS + token];
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    const int64_t i_batch = start_batch + token;
                    if (i_batch < n_batch) {
                        const char * m_row = m + i_batch * nbm1 + (i_stream % nem3) * nbm3;
                        float * dst_row = (float *) ((char *) dst + i_batch * nb1 + i_stream * nb3);
                        const sycl::half * m_values = (const sycl::half *) m_row;

                        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                            const int64_t i_kv = start_kv + lane + j * KEY_LANES;
                            if (i_kv < n_kv) {
                                dst_row[i_kv] = i_kv < n_kv_live
                                    ? score[j] + static_cast<float>(m_values[i_kv])
                                    : -std::numeric_limits<float>::infinity();
                            }
                        }
                    }
                });
        });

        kv_tile_base += kv_tiles_this_launch;
    }
}

static void lightning_indexer_f32_sycl(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_embd, int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        ggml_type k_type, const int32_t * n_live,
        queue_ptr stream) {

    constexpr int64_t LANES = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE = ROWS_PER_BLOCK * LANES;

    const int64_t n_rows = n_batch * n_stream * n_kv;
    const int64_t n_blocks = (n_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(n_blocks * BLOCK_SIZE),
            sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t ir   = item.get_global_id(0);
            const int64_t lane = ir % LANES;
            const int64_t row  = ir / LANES;
            if (row >= n_rows) {
                return;
            }

            const int64_t i_bs     = row / n_kv;
            const int64_t i_kv     = row % n_kv;
            const int64_t i_batch  = i_bs / n_stream;
            const int64_t i_stream = i_bs % n_stream;
            const int64_t n_kv_live = n_live ?
                std::min<int64_t>(n_kv, std::max<int64_t>(n_live[0], 0)) : n_kv;

            if (i_kv >= n_kv_live) {
                if (lane == 0) {
                    const int64_t dst_idx = i_kv + i_batch*(nb1/sizeof(float)) + i_stream*(nb3/sizeof(float));
                    dst[dst_idx] = -std::numeric_limits<float>::infinity();
                }
                return;
            }

            // load K row slice into registers (row is contiguous, nbk0 == type size)
            const char * k_base = k + i_kv*nbk2 + i_stream*nbk3;
            float k_local[ELEMS_PER_LANE];
            if (k_type == GGML_TYPE_F16) {
                const sycl::half * k_row = (const sycl::half *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = static_cast<float>(k_row[lane*ELEMS_PER_LANE + j]);
                }
            } else if (k_type == GGML_TYPE_F32) {
                const float * k_row = (const float *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = k_row[lane*ELEMS_PER_LANE + j];
                }
            } else {
                const int64_t lane_base = lane * ELEMS_PER_LANE;
                switch (k_type) {
                    case GGML_TYPE_BF16: {
                        const sycl::ext::oneapi::bfloat16 * k_row = (const sycl::ext::oneapi::bfloat16 *) k_base;
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = static_cast<float>(k_row[lane_base + j]);
                        }
                    } break;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1: {
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            const int64_t idx = lane_base + j;
                            const int64_t ib  = idx / QK4_0;
                            const int iqs     = idx % (QK4_0/2);
                            dfloat2 kv;
                            if (k_type == GGML_TYPE_Q4_0) {
                                dequantize_q4_0(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q4_1) {
                                dequantize_q4_1(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q5_0) {
                                dequantize_q5_0(k_base, ib, iqs, kv);
                            } else {
                                dequantize_q5_1(k_base, ib, iqs, kv);
                            }
                            k_local[j] = (idx % QK4_0) < (QK4_0/2) ? static_cast<float>(kv.x()) : static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_Q8_0: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_q8_0(k_base, elem0 / QK8_0, elem0 % QK8_0, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_IQ4_NL: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_iq4_nl(k_base, elem0 / QK4_NL, elem0 % QK4_NL, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    default:
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = 0.0f;
                        }
                        break;
                }
            }

            const char  * q_base = q + i_batch*nbq2 + i_stream*nbq3;
            const float * w_base = (const float *) (w + i_batch*nbw1 + i_stream*nbw3);

            float score = 0.0f;
            for (int64_t h = 0; h < n_head; ++h) {
                const float * q_row = (const float *) (q_base + h*nbq1);
                float dot = 0.0f;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    const int64_t i = lane*ELEMS_PER_LANE + j;
                    if (i < n_embd) {
                        dot += q_row[i] * k_local[j];
                    }
                }
                dot = sycl::reduce_over_group(item.get_sub_group(), dot, sycl::plus<float>());
                if (lane == 0) {
                    score += sycl::max(dot, 0.0f) * w_base[h];
                }
            }

            if (lane == 0) {
                const sycl::half * m_base = (const sycl::half *) (m + i_batch*nbm1 + (i_stream % nem3)*nbm3);
                // flat-index store: storing through a strided base pointer
                // hangs/misroutes writes on this stack when n_batch*n_stream > 1
                const int64_t dst_idx = i_kv + i_batch*(nb1/sizeof(float)) + i_stream*(nb3/sizeof(float));
                dst[dst_idx] = score + static_cast<float>(m_base[i_kv]);
            }
        });
}

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask
    const ggml_tensor * lc = dst->src[GGML_LIVE_COUNT_SRC];
    const int32_t * n_live = lc ? (const int32_t *) lc->data + ggml_get_op_params_i32(dst, GGML_LIVE_COUNT_PARAM) : nullptr;

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q5_1 || k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q4_1 || k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_IQ4_NL);

    GGML_TENSOR_LOCALS(int64_t, neq, q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, k, nb);
    GGML_TENSOR_LOCALS(size_t,  nbw, w, nb);
    GGML_TENSOR_LOCALS(int64_t, nem, m, ne);
    GGML_TENSOR_LOCALS(size_t,  nbm, m, nb);
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    // input rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));

    const int64_t n_embd   = neq0;
    const int64_t n_head   = neq1;
    const int64_t n_batch  = neq2;
    const int64_t n_stream = neq3;
    const int64_t n_kv     = nek2;

    GGML_ASSERT(n_embd == WARP_SIZE * 8);

    if (n_embd == 128 && n_head == 4 && n_batch >= 8) {
#define LIGHTNING_INDEXER_TILE_CASE(TYPE) \
        case TYPE: \
            lightning_indexer_f32_sycl_tiled<TYPE>( \
                (const char *) q->data, (const char *) k->data, \
                (const char *) w->data, (const char *) m->data, (float *) dst->data, \
                n_batch, n_stream, n_kv, nem3, \
                nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, \
                n_live, ctx.stream()); \
            return
        switch (k->type) {
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_F16);
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_F32);
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_BF16);
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_Q4_0);
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_Q4_1);
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_Q5_0);
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_Q5_1);
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_Q8_0);
            LIGHTNING_INDEXER_TILE_CASE(GGML_TYPE_IQ4_NL);
            default:
                break;
        }
#undef LIGHTNING_INDEXER_TILE_CASE
    }

    lightning_indexer_f32_sycl(
            (const char *) q->data, (const char *) k->data,
            (const char *) w->data, (const char *) m->data, (float *) dst->data,
            n_embd, n_head, n_batch, n_stream, n_kv, nem3,
            nbq1, nbq2, nbq3,
            nbk2, nbk3,
            nbw1, nbw3,
            nbm1, nbm3,
            nb1, nb3,
            k->type, n_live,
            ctx.stream());
}
