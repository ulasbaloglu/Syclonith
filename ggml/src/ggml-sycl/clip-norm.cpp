#include "clip-norm.hpp"

#include <cstdint>

#define SYCL_CLIP_NORM_BLOCK_SIZE 64

void ggml_sycl_clip_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->src[0] && dst->src[0]->type == GGML_TYPE_F32);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * s = dst->src[1];
    const ggml_tensor * tau = dst->src[2];

    const int64_t n = x->ne[0];
    const int64_t n_rows = x->ne[1];
    const int64_t n_tok = x->ne[2];
    const int64_t n_groups = n_rows * n_tok;
    const float t = ggml_get_op_params_f32(dst, 0);

    const char * x_data = (const char *) x->data;
    const float * s_data = s ? (const float *) s->data : nullptr;
    const float * tau_data = tau ? (const float *) tau->data : nullptr;
    float * dst_data = (float *) dst->data;
    const int64_t x_nb1 = (int64_t) x->nb[1];
    const int64_t x_nb2 = (int64_t) x->nb[2];
    const int64_t s_nb1 = s ? (int64_t) s->nb[1] : 0;
    const int64_t dst_nb1 = (int64_t) dst->nb[1];
    const int64_t dst_nb2 = (int64_t) dst->nb[2];
    const bool has_s = s != nullptr;
    const bool has_tau = tau != nullptr;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_groups * SYCL_CLIP_NORM_BLOCK_SIZE),
                          sycl::range<1>(SYCL_CLIP_NORM_BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) {
            const int64_t group = (int64_t) item.get_group(0);
            const int64_t r = group % n_rows;
            const int64_t tok = group / n_rows;
            const int64_t tid = (int64_t) item.get_local_id(0);

            const float * xr = (const float *) (x_data + r*x_nb1 + tok*x_nb2);
            const float * sr = has_s ? (const float *) ((const char *) s_data + r*s_nb1) : nullptr;
            float * dr = (float *) ((char *) dst_data + r*dst_nb1 + tok*dst_nb2);

            float partial = 0.0f;
            for (int64_t i = tid; i < n; i += SYCL_CLIP_NORM_BLOCK_SIZE) {
                const float v = xr[i] * (has_s ? sr[i] : 1.0f);
                partial += v*v;
            }
            const float sum = sycl::reduce_over_group(item.get_group(), partial, sycl::plus<float>());
            const float tau_tok = has_tau ? tau_data[tok] : 1.0f;
            const float scale = t / sycl::fmax(sycl::sqrt(sum), t) * tau_tok;

            for (int64_t i = tid; i < n; i += SYCL_CLIP_NORM_BLOCK_SIZE) {
                const float v = xr[i] * (has_s ? sr[i] : 1.0f);
                dr[i] = v * scale;
            }
        });
}
