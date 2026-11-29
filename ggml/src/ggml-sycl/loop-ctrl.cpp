#include "loop-ctrl.hpp"

#include <cstdint>

#define SYCL_LOOP_DOWN_BLOCK_SIZE 256
#define SYCL_LOOP_DOWN_SUBGROUP_SIZE 16
#define SYCL_LOOP_DOWN_FAST_CHUNKS 12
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

    // The Vulkan Inkling branch uses a latency-oriented decode path for short rows:
    // issue the row's x/m/weight loads before doing the arithmetic, reduce within
    // 16-lane subgroups, then combine only the subgroup totals. This avoids four
    // independent work-group-wide reductions for the common Inkling controller row.
    if (n <= SYCL_LOOP_DOWN_FAST_CHUNKS*SYCL_LOOP_DOWN_BLOCK_SIZE) {
        constexpr int n_subgroups = SYCL_LOOP_DOWN_BLOCK_SIZE/SYCL_LOOP_DOWN_SUBGROUP_SIZE;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> subgroup_sums(sycl::range<1>(n_subgroups*4), cgh);
            cgh.parallel_for<class GgmlLoopDownFast>(
                sycl::nd_range<1>(sycl::range<1>(n_groups*SYCL_LOOP_DOWN_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_LOOP_DOWN_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SYCL_LOOP_DOWN_SUBGROUP_SIZE)]] {
                    const int64_t group = (int64_t) item.get_group(0);
                    const int64_t j = group % rank;
                    const int64_t t = group / rank;
                    const int64_t tid = (int64_t) item.get_local_id(0);
                    const sycl::sub_group sg = item.get_sub_group();
                    const int64_t lane = (int64_t) sg.get_local_linear_id();
                    const int64_t sg_id = (int64_t) sg.get_group_linear_id();

                    const float * xr = (const float *) (x_data + t*x_nb1);
                    const float * mr = (const float *) (m_data + t*m_nb1);
                    const float * wr = (const float *) (w_data + j*w_nb1);

                    float xv[SYCL_LOOP_DOWN_FAST_CHUNKS];
                    float mv[SYCL_LOOP_DOWN_FAST_CHUNKS];
                    float w1[SYCL_LOOP_DOWN_FAST_CHUNKS];
                    float w2[SYCL_LOOP_DOWN_FAST_CHUNKS];
#pragma unroll
                    for (int k = 0; k < SYCL_LOOP_DOWN_FAST_CHUNKS; ++k) {
                        const int64_t i = tid + (int64_t) k*SYCL_LOOP_DOWN_BLOCK_SIZE;
                        if (i < n) {
                            xv[k] = xr[i];
                            mv[k] = mr[i];
                            w1[k] = wr[i];
                            w2[k] = wr[n + i];
                        } else {
                            xv[k] = 0.0f;
                            mv[k] = 0.0f;
                            w1[k] = 0.0f;
                            w2[k] = 0.0f;
                        }
                    }

                    float dx = 0.0f;
                    float dm = 0.0f;
                    float sx = 0.0f;
                    float sm = 0.0f;
#pragma unroll
                    for (int k = 0; k < SYCL_LOOP_DOWN_FAST_CHUNKS; ++k) {
                        dx = sycl::fma(xv[k], w1[k], dx);
                        dm = sycl::fma(mv[k], w2[k], dm);
                        sx = sycl::fma(xv[k], xv[k], sx);
                        sm = sycl::fma(mv[k], mv[k], sm);
                    }

                    dx = sycl::reduce_over_group(sg, dx, sycl::plus<float>());
                    dm = sycl::reduce_over_group(sg, dm, sycl::plus<float>());
                    sx = sycl::reduce_over_group(sg, sx, sycl::plus<float>());
                    sm = sycl::reduce_over_group(sg, sm, sycl::plus<float>());

                    if (lane == 0) {
                        subgroup_sums[sg_id*4 + 0] = dx;
                        subgroup_sums[sg_id*4 + 1] = dm;
                        subgroup_sums[sg_id*4 + 2] = sx;
                        subgroup_sums[sg_id*4 + 3] = sm;
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (tid == 0) {
                        float sum_dx = 0.0f;
                        float sum_dm = 0.0f;
                        float sum_sx = 0.0f;
                        float sum_sm = 0.0f;
                        for (int sg_idx = 0; sg_idx < n_subgroups; ++sg_idx) {
                            sum_dx += subgroup_sums[sg_idx*4 + 0];
                            sum_dm += subgroup_sums[sg_idx*4 + 1];
                            sum_sx += subgroup_sums[sg_idx*4 + 2];
                            sum_sm += subgroup_sums[sg_idx*4 + 3];
                        }
                        float * out = (float *) (dst_data + t*(dst_nb1/sizeof(float)));
                        const float ix = sycl::rsqrt(sum_sx/(float)n + eps);
                        const float im = sycl::rsqrt(sum_sm/(float)n + eps);
                        out[j] = sum_dx*ix + sum_dm*im;
                    }
                });
        });
        return;
    }

    // Large rows retain the original general path rather than paying the register
    // and local-memory cost of the fixed-size batched-load kernel.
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

                // Fetch the output-side residual values while the work-group is
                // loading h_cache, rather than waiting until after the subgroup dots.
                const float c = (lane == 0 && i < n)
                    ? *(const float *) (cur_data + i*sizeof(float) + t*cur_nb1) : 0.0f;
                const float m = (lane == 0 && i < n)
                    ? *(const float *) (msg_data + i*sizeof(float) + t*msg_nb1) : 0.0f;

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
                    float * out = (float *) (dst_data + t*(dst_nb1/sizeof(float)));
                    out[i] = (1.0f - sycl::tanh(f))*c + sycl::tanh(g)*m;
                }
            });
    });
}
