#include "loop-ctrl.hpp"

#include <cstdint>
#include <cstdlib>

#define SYCL_LOOP_DOWN_BLOCK_SIZE 256
#define SYCL_LOOP_DOWN_SHARED_RMS_SUBGROUP_SIZE 16
#define SYCL_LOOP_DOWN_SHARED_RMS_SUBGROUPS_PER_ROW 4
#define SYCL_LOOP_DOWN_SHARED_RMS_ROWS_PER_GROUP 4
#define SYCL_LOOP_DOWN_SHARED_RMS_BLOCK_SIZE \
    (SYCL_LOOP_DOWN_SHARED_RMS_SUBGROUP_SIZE * SYCL_LOOP_DOWN_SHARED_RMS_SUBGROUPS_PER_ROW * \
     SYCL_LOOP_DOWN_SHARED_RMS_ROWS_PER_GROUP)
#define SYCL_LOOP_GATE_SUBGROUP_SIZE 16
#define SYCL_LOOP_GATE_BLOCK_SIZE 256

void ggml_sycl_loop_down(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * m = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const int64_t n = x->ne[0];
    const int64_t rank = w->ne[1];
    const int64_t n_tokens = x->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);

    const char * x_data = (const char *) x->data;
    const char * m_data = (const char *) m->data;
    const char * w_data = (const char *) w->data;
    float * dst_data = (float *) dst->data;
    const int64_t x_nb1 = (int64_t) x->nb[1];
    const int64_t m_nb1 = (int64_t) m->nb[1];
    const int64_t w_nb1 = (int64_t) w->nb[1];
    const int64_t dst_nb1 = (int64_t) dst->nb[1];
    const int64_t n_groups = rank*n_tokens;

    // Experimental path: process four output rows per workgroup. Each output
    // row is split across four 16-lane subgroups. The first row's four subgroups
    // also calculate the two RMS statistics, which are then shared by all four
    // output rows through local memory. This avoids repeating the RMS work for
    // every output row while retaining more projection parallelism than a
    // single-subgroup-per-row implementation.
    const char * shared_rms_env = std::getenv("INK_LOOP_DOWN_SHARED_RMS");
    const bool use_shared_rms = shared_rms_env != nullptr && std::atoi(shared_rms_env) != 0;
    if (use_shared_rms) {
        constexpr int64_t subgroup_size = SYCL_LOOP_DOWN_SHARED_RMS_SUBGROUP_SIZE;
        constexpr int64_t subgroups_per_row = SYCL_LOOP_DOWN_SHARED_RMS_SUBGROUPS_PER_ROW;
        constexpr int64_t rows_per_group = SYCL_LOOP_DOWN_SHARED_RMS_ROWS_PER_GROUP;
        constexpr int64_t block_size = SYCL_LOOP_DOWN_SHARED_RMS_BLOCK_SIZE;
        constexpr int64_t n_partials = rows_per_group*subgroups_per_row;
        constexpr int64_t dx_offset = 0;
        constexpr int64_t dm_offset = n_partials;
        constexpr int64_t sx_offset = 2*n_partials;
        constexpr int64_t sm_offset = sx_offset + subgroups_per_row;
        constexpr int64_t rms_x_offset = sm_offset + subgroups_per_row;
        constexpr int64_t rms_m_offset = rms_x_offset + 1;
        constexpr int64_t cache_size = rms_m_offset + 1;
        const int64_t groups_per_token = (rank + rows_per_group - 1)/rows_per_group;
        const int64_t shared_n_groups = groups_per_token*n_tokens;

        stream->submit([&](sycl::handler & cgh) {
            // Cache the subgroup partials and the pair of inverse RMS values
            // in workgroup-local memory.
            sycl::local_accessor<float, 1> cache(sycl::range<1>(cache_size), cgh);
            cgh.parallel_for<class GgmlLoopDownSharedRms>(
                sycl::nd_range<1>(sycl::range<1>(shared_n_groups*block_size),
                                  sycl::range<1>(block_size)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SYCL_LOOP_DOWN_SHARED_RMS_SUBGROUP_SIZE)]] {
                    const int64_t group_id = (int64_t) item.get_group(0);
                    const int64_t tile = group_id % groups_per_token;
                    const int64_t t = group_id / groups_per_token;
                    const int64_t tid = (int64_t) item.get_local_id(0);
                    const int64_t subgroup = tid/subgroup_size;
                    const int64_t row_in_tile = subgroup/subgroups_per_row;
                    const int64_t partial = subgroup%subgroups_per_row;
                    const int64_t lane = tid%subgroup_size;
                    const int64_t j = tile*rows_per_group + row_in_tile;

                    float dx = 0.0f;
                    float dm = 0.0f;
                    float sx = 0.0f;
                    float sm = 0.0f;
                    if (j < rank) {
                        const float * xr = (const float *) (x_data + t*x_nb1);
                        const float * mr = (const float *) (m_data + t*m_nb1);
                        const float * wr = (const float *) (w_data + j*w_nb1);
                        const int64_t i_begin = n*partial/subgroups_per_row;
                        const int64_t i_end = n*(partial + 1)/subgroups_per_row;

                        for (int64_t i = i_begin + lane; i < i_end; i += subgroup_size) {
                            const float xv = xr[i];
                            const float mv = mr[i];
                            dx = sycl::fma(xv, wr[i], dx);
                            dm = sycl::fma(mv, wr[n + i], dm);
                            if (row_in_tile == 0) {
                                sx = sycl::fma(xv, xv, sx);
                                sm = sycl::fma(mv, mv, sm);
                            }
                        }

                        const sycl::sub_group sg = item.get_sub_group();
                        dx = sycl::reduce_over_group(sg, dx, sycl::plus<float>());
                        dm = sycl::reduce_over_group(sg, dm, sycl::plus<float>());
                        if (row_in_tile == 0) {
                            sx = sycl::reduce_over_group(sg, sx, sycl::plus<float>());
                            sm = sycl::reduce_over_group(sg, sm, sycl::plus<float>());
                        }

                        if (lane == 0) {
                            const int64_t partial_index = row_in_tile*subgroups_per_row + partial;
                            cache[dx_offset + partial_index] = dx;
                            cache[dm_offset + partial_index] = dm;
                            if (row_in_tile == 0) {
                                cache[sx_offset + partial] = sx;
                                cache[sm_offset + partial] = sm;
                            }
                        }
                    }

                    item.barrier(sycl::access::fence_space::local_space);

                    // One work-item computes and publishes the pair of inverse
                    // RMS values for this token/tile.
                    if (subgroup == 0 && lane == 0) {
                        float sx = 0.0f;
                        float sm = 0.0f;
                        for (int64_t p = 0; p < subgroups_per_row; ++p) {
                            sx += cache[sx_offset + p];
                            sm += cache[sm_offset + p];
                        }
                        cache[rms_x_offset] = sycl::rsqrt(sx/(float)n + eps);
                        cache[rms_m_offset] = sycl::rsqrt(sm/(float)n + eps);
                    }

                    item.barrier(sycl::access::fence_space::local_space);

                    if (j < rank && partial == 0 && lane == 0) {
                        const int64_t partial_base = row_in_tile*subgroups_per_row;
                        float dx = 0.0f;
                        float dm = 0.0f;
                        for (int64_t p = 0; p < subgroups_per_row; ++p) {
                            dx += cache[dx_offset + partial_base + p];
                            dm += cache[dm_offset + partial_base + p];
                        }
                        float * out = (float *) (dst_data + t*(dst_nb1/sizeof(float)));
                        out[j] = dx*cache[rms_x_offset] + dm*cache[rms_m_offset];
                    }
                });
        });
        return;
    }

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_groups*SYCL_LOOP_DOWN_BLOCK_SIZE),
                          sycl::range<1>(SYCL_LOOP_DOWN_BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) {
            const int64_t group = (int64_t) item.get_group(0);
            const int64_t j = group % rank;
            const int64_t t = group / rank;
            const int64_t tid = (int64_t) item.get_local_id(0);

            const float * xr = (const float *) (x_data + t*x_nb1);
            const float * mr = (const float *) (m_data + t*m_nb1);
            const float * wr = (const float *) (w_data + j*w_nb1);

            float dx = 0.0f;
            float dm = 0.0f;
            float sx = 0.0f;
            float sm = 0.0f;
            for (int64_t i = tid; i < n; i += SYCL_LOOP_DOWN_BLOCK_SIZE) {
                const float xv = xr[i];
                const float mv = mr[i];
                dx = sycl::fma(xv, wr[i], dx);
                dm = sycl::fma(mv, wr[n + i], dm);
                sx = sycl::fma(xv, xv, sx);
                sm = sycl::fma(mv, mv, sm);
            }

            const sycl::group<1> group_obj = item.get_group();
            dx = sycl::reduce_over_group(group_obj, dx, sycl::plus<float>());
            dm = sycl::reduce_over_group(group_obj, dm, sycl::plus<float>());
            sx = sycl::reduce_over_group(group_obj, sx, sycl::plus<float>());
            sm = sycl::reduce_over_group(group_obj, sm, sycl::plus<float>());

            if (tid == 0) {
                float * out = (float *) (dst_data + t*(dst_nb1/sizeof(float)));
                const float ix = sycl::rsqrt(sx/(float)n + eps);
                const float im = sycl::rsqrt(sm/(float)n + eps);
                out[j] = dx*ix + dm*im;
            }
        });
}

void ggml_sycl_loop_gate(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/5);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const ggml_tensor * h = dst->src[0];
    const ggml_tensor * gain = dst->src[1];
    const ggml_tensor * forget = dst->src[2];
    const ggml_tensor * cur = dst->src[3];
    const ggml_tensor * msg = dst->src[4];
    const int64_t rank = h->ne[0];
    const int64_t n = gain->ne[1];
    const int64_t n_tokens = h->ne[1];
    const int64_t n_out_groups = (n + SYCL_LOOP_GATE_SUBGROUP_SIZE - 1)/SYCL_LOOP_GATE_SUBGROUP_SIZE;
    const int64_t n_groups = n_out_groups*n_tokens;

    const char * h_data = (const char *) h->data;
    const char * gain_data = (const char *) gain->data;
    const char * forget_data = (const char *) forget->data;
    const char * cur_data = (const char *) cur->data;
    const char * msg_data = (const char *) msg->data;
    float * dst_data = (float *) dst->data;
    const int64_t h_nb1 = (int64_t) h->nb[1];
    const int64_t gain_nb1 = (int64_t) gain->nb[1];
    const int64_t forget_nb1 = (int64_t) forget->nb[1];
    const int64_t cur_nb1 = (int64_t) cur->nb[1];
    const int64_t msg_nb1 = (int64_t) msg->nb[1];
    const int64_t dst_nb1 = (int64_t) dst->nb[1];

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> h_cache(sycl::range<1>(rank), cgh);
        cgh.parallel_for<class GgmlLoopGate>(
            sycl::nd_range<1>(sycl::range<1>(n_groups*SYCL_LOOP_GATE_BLOCK_SIZE),
                              sycl::range<1>(SYCL_LOOP_GATE_BLOCK_SIZE)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SYCL_LOOP_GATE_SUBGROUP_SIZE)]] {
                const int64_t group = (int64_t) item.get_group(0);
                const int64_t t = group / n_out_groups;
                const int64_t output_block = group % n_out_groups;
                const int64_t tid = (int64_t) item.get_local_id(0);
                const int64_t subgroup = tid/SYCL_LOOP_GATE_SUBGROUP_SIZE;
                const int64_t lane = tid%SYCL_LOOP_GATE_SUBGROUP_SIZE;
                const int64_t i = output_block*SYCL_LOOP_GATE_SUBGROUP_SIZE + subgroup;

                const float * hv = (const float *) (h_data + t*h_nb1);
                for (int64_t j = tid; j < rank; j += SYCL_LOOP_GATE_BLOCK_SIZE) {
                    h_cache[j] = hv[j];
                }
                item.barrier(sycl::access::fence_space::local_space);

                float g_partial = 0.0f;
                float f_partial = 0.0f;
                if (i < n) {
                    const float * gw = (const float *) (gain_data + i*gain_nb1);
                    const float * fw = (const float *) (forget_data + i*forget_nb1);
                    for (int64_t j = lane; j < rank; j += SYCL_LOOP_GATE_SUBGROUP_SIZE) {
                        g_partial = sycl::fma(gw[j], h_cache[j], g_partial);
                        f_partial = sycl::fma(fw[j], h_cache[j], f_partial);
                    }
                }

                const sycl::sub_group sg = item.get_sub_group();
                const float g = sycl::reduce_over_group(sg, g_partial, sycl::plus<float>());
                const float f = sycl::reduce_over_group(sg, f_partial, sycl::plus<float>());
                if (lane == 0 && i < n) {
                    const float c = *(const float *) (cur_data + i*sizeof(float) + t*cur_nb1);
                    const float m = *(const float *) (msg_data + i*sizeof(float) + t*msg_nb1);
                    float * out = (float *) (dst_data + t*(dst_nb1/sizeof(float)));
                    out[i] = (1.0f - sycl::tanh(f))*c + sycl::tanh(g)*m;
                }
            });
    });
}
