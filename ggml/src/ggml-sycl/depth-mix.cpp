#include "depth-mix.hpp"

#include <cstdint>

// Inkling 2 has n_embd=2304. Cache up to 3072 elements per row in registers,
// matching the local fast path used by the Vulkan implementation. Larger rows
// use a two-pass path to avoid unbounded per-work-item register allocation.
#define SYCL_DEPTH_MIX_BLOCK_SIZE 512
#define SYCL_DEPTH_MIX_MAX_EMBD 3072
#define SYCL_DEPTH_MIX_MAX_ELEMS ((SYCL_DEPTH_MIX_MAX_EMBD + SYCL_DEPTH_MIX_BLOCK_SIZE - 1) / SYCL_DEPTH_MIX_BLOCK_SIZE)
#define SYCL_DEPTH_MIX_MAX_STATES 8

template <int MAX_ELEMS>
static void depth_mix_kernel(
        const float * query_data, const int64_t query_nb1,
        const float * cur_data, const int64_t cur_nb1,
        const float * blocks_data, const int64_t blocks_nb1, const int64_t blocks_nb2,
        float * dst_data, const int64_t dst_nb1, const int64_t dst_nb2,
        const int64_t n_embd, const int64_t n_q, const int64_t n_tokens,
        const int64_t n_blocks, const float eps, const float scale,
        const sycl::nd_item<1> & item) {
    const int64_t row = (int64_t) item.get_group(0);
    const int64_t n_rows = n_q*n_tokens;
    if (row >= n_rows) {
        return;
    }

    const int64_t q = row % n_q;
    const int64_t t = row / n_q;
    const int64_t tid = (int64_t) item.get_local_id(0);
    const int64_t n_states = n_blocks + 1;
    const float * qv = (const float *) ((const char *) query_data + q*query_nb1);
    const float * cur = (const float *) ((const char *) cur_data + t*cur_nb1);
    const char * blocks_t = (const char *) blocks_data + t*blocks_nb2;

    float partial_sq[SYCL_DEPTH_MIX_MAX_STATES] = {};
    float partial_dot[SYCL_DEPTH_MIX_MAX_STATES] = {};
    float inv_rms[SYCL_DEPTH_MIX_MAX_STATES] = {};
    float logits[SYCL_DEPTH_MIX_MAX_STATES] = {};
    float weights[SYCL_DEPTH_MIX_MAX_STATES] = {};

    if constexpr (MAX_ELEMS > 0) {
        float values[SYCL_DEPTH_MIX_MAX_STATES][MAX_ELEMS];
        float query_values[MAX_ELEMS];

        // Load the state vectors once. This is the decode-oriented fast path and
        // avoids reading every block again during the weighted output pass.
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int64_t e = tid + (int64_t) i*SYCL_DEPTH_MIX_BLOCK_SIZE;
            const float q_value = e < n_embd ? qv[e] : 0.0f;
            query_values[i] = q_value;
            for (int64_t s = 0; s < n_states; ++s) {
                float x = 0.0f;
                if (e < n_embd) {
                    x = s < n_blocks
                        ? *(const float *) (blocks_t + s*blocks_nb1 + e*sizeof(float))
                        : cur[e];
                }
                values[s][i] = x;
                partial_sq[s] = sycl::fma(x, x, partial_sq[s]);
                partial_dot[s] = sycl::fma(x, q_value, partial_dot[s]);
            }
        }

        const sycl::group<1> group = item.get_group();
        float max_logit = -3.402823466e+38f;
        for (int64_t s = 0; s < n_states; ++s) {
            const float sum_sq = sycl::reduce_over_group(group, partial_sq[s], sycl::plus<float>());
            const float dot = sycl::reduce_over_group(group, partial_dot[s], sycl::plus<float>());
            inv_rms[s] = sycl::rsqrt(sum_sq/(float)n_embd + eps);
            logits[s] = scale*inv_rms[s]*dot;
            max_logit = sycl::fmax(max_logit, logits[s]);
        }

        float denom = 0.0f;
        for (int64_t s = 0; s < n_states; ++s) {
            weights[s] = sycl::exp(logits[s] - max_logit);
            denom += weights[s];
        }
        for (int64_t s = 0; s < n_states; ++s) {
            weights[s] = (weights[s]/denom)*inv_rms[s];
        }

        float * out = (float *) ((char *) dst_data + q*dst_nb1 + t*dst_nb2);
        for (int i = 0; i < MAX_ELEMS; ++i) {
            const int64_t e = tid + (int64_t) i*SYCL_DEPTH_MIX_BLOCK_SIZE;
            if (e < n_embd) {
                float acc = 0.0f;
                for (int64_t s = 0; s < n_states; ++s) {
                    acc = sycl::fma(weights[s], values[s][i], acc);
                }
                out[e] = acc;
            }
        }
    } else {
        // Generic large-row path. It rereads the states for output but keeps
        // per-work-item storage bounded regardless of embedding dimension.
        const sycl::group<1> group = item.get_group();
        float max_logit = -3.402823466e+38f;
        for (int64_t s = 0; s < n_states; ++s) {
            const float * state = s < n_blocks
                ? (const float *) (blocks_t + s*blocks_nb1)
                : cur;
            float sum_sq = 0.0f;
            float dot = 0.0f;
            for (int64_t e = tid; e < n_embd; e += SYCL_DEPTH_MIX_BLOCK_SIZE) {
                const float x = state[e];
                sum_sq = sycl::fma(x, x, sum_sq);
                dot = sycl::fma(x, qv[e], dot);
            }
            sum_sq = sycl::reduce_over_group(group, sum_sq, sycl::plus<float>());
            dot = sycl::reduce_over_group(group, dot, sycl::plus<float>());
            inv_rms[s] = sycl::rsqrt(sum_sq/(float)n_embd + eps);
            logits[s] = scale*inv_rms[s]*dot;
            max_logit = sycl::fmax(max_logit, logits[s]);
        }

        float denom = 0.0f;
        for (int64_t s = 0; s < n_states; ++s) {
            weights[s] = sycl::exp(logits[s] - max_logit);
            denom += weights[s];
        }
        for (int64_t s = 0; s < n_states; ++s) {
            weights[s] = (weights[s]/denom)*inv_rms[s];
        }

        float * out = (float *) ((char *) dst_data + q*dst_nb1 + t*dst_nb2);
        for (int64_t e = tid; e < n_embd; e += SYCL_DEPTH_MIX_BLOCK_SIZE) {
            float acc = 0.0f;
            for (int64_t s = 0; s < n_states; ++s) {
                const float * state = s < n_blocks
                    ? (const float *) (blocks_t + s*blocks_nb1)
                    : cur;
                acc = sycl::fma(weights[s], state[e], acc);
            }
            out[e] = acc;
        }
    }
}

void ggml_sycl_depth_mix(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->src[0] && dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->src[1] && dst->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(!dst->src[2] || dst->src[2]->type == GGML_TYPE_F32);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const ggml_tensor * query = dst->src[0];
    const ggml_tensor * cur = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];

    const int64_t n_embd = query->ne[0];
    const int64_t n_q = query->ne[1];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_blocks = blocks ? blocks->ne[1] : 0;
    const float eps = ggml_get_op_params_f32(dst, 0);
    const float scale = ggml_get_op_params_f32(dst, 1);

    const float * query_data = (const float *) query->data;
    const float * cur_data = (const float *) cur->data;
    // When no blocks exist, this pointer is never dereferenced; using cur as a
    // valid placeholder avoids capturing a null pointer in the device kernel.
    const float * blocks_data = blocks ? (const float *) blocks->data : cur_data;
    float * dst_data = (float *) dst->data;
    const int64_t query_nb1 = (int64_t) query->nb[1];
    const int64_t cur_nb1 = (int64_t) cur->nb[1];
    const int64_t blocks_nb1 = blocks ? (int64_t) blocks->nb[1] : cur_nb1;
    const int64_t blocks_nb2 = blocks ? (int64_t) blocks->nb[2] : cur_nb1;
    const int64_t dst_nb1 = (int64_t) dst->nb[1];
    const int64_t dst_nb2 = (int64_t) dst->nb[2];

    const int64_t n_workgroups = n_q*n_tokens;
    const sycl::nd_range<1> nd_range(
        sycl::range<1>(n_workgroups*SYCL_DEPTH_MIX_BLOCK_SIZE),
        sycl::range<1>(SYCL_DEPTH_MIX_BLOCK_SIZE));

    if (n_embd <= SYCL_DEPTH_MIX_MAX_EMBD) {
        stream->parallel_for(nd_range, [=](sycl::nd_item<1> item) {
            depth_mix_kernel<SYCL_DEPTH_MIX_MAX_ELEMS>(
                query_data, query_nb1, cur_data, cur_nb1,
                blocks_data, blocks_nb1, blocks_nb2,
                dst_data, dst_nb1, dst_nb2,
                n_embd, n_q, n_tokens, n_blocks, eps, scale, item);
        });
    } else {
        stream->parallel_for(nd_range, [=](sycl::nd_item<1> item) {
            depth_mix_kernel<0>(
                query_data, query_nb1, cur_data, cur_nb1,
                blocks_data, blocks_nb1, blocks_nb2,
                dst_data, dst_nb1, dst_nb2,
                n_embd, n_q, n_tokens, n_blocks, eps, scale, item);
        });
    }
}
