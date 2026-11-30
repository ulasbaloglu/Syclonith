#include "rel-mask.hpp"

#include <cstdint>

#define SYCL_REL_MASK_BLOCK_SIZE 256

template <typename TMask>
static void rel_mask_kernel(
        const char * table_data, const int64_t table_nb0, const int64_t table_nb1, const int64_t table_nb2,
        const int32_t * idx_data, const int64_t idx_nb1,
        const TMask * mask_data, const int64_t mask_nb1,
        const float * sink_data, const int64_t sink_nb0, const int64_t sink_nb1,
        sycl::half * dst_data, const int64_t dst_nb1, const int64_t dst_nb2,
        const int64_t n_kv, const int64_t n_q, const int64_t n_h, const int64_t n_rows, const int32_t h0,
        const bool has_sink, const int64_t base_offset, const sycl::nd_item<1> & item) {
    // Each dispatch is kept within INT32_MAX because this kernel may be built
    // with the default -fsycl-id-queries-range=int assumption. The 64-bit base
    // offset lets the complete flattened tensor exceed that per-dispatch limit.
    const int64_t i = base_offset + (int64_t) item.get_global_id(0);
    const int64_t total = n_kv*n_q*n_h;
    if (i >= total) {
        return;
    }

    const int64_t k = i % n_kv;
    const int64_t q = (i / n_kv) % n_q;
    const int64_t h = i / (n_kv*n_q);
    const char * table_qh = table_data + (int64_t)(h0 + h)*table_nb0 + q*table_nb2;
    const int32_t * idx_q = (const int32_t *) ((const char *) idx_data + q*idx_nb1);
    int64_t row = (int64_t) idx_q[k];
    row = row < 0 ? 0 : row;
    row = row >= n_rows ? n_rows - 1 : row;
    const float bias = *(const float *) (table_qh + row*table_nb1);
    const float mask = (float) mask_data[(q*mask_nb1)/sizeof(TMask) + k];
    const float sink = has_sink
        ? *(const float *) ((const char *) sink_data + (int64_t)(h0 + h)*sink_nb0 + q*sink_nb1)
        : 0.0f;
    sycl::half * out_qh = (sycl::half *) ((char *) dst_data + q*dst_nb1 + h*dst_nb2);
    out_qh[k] = sycl::half(mask + (bias - sink));
}

void ggml_sycl_rel_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    GGML_ASSERT(dst->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->src[1]->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->src[2]->type == GGML_TYPE_F16 || dst->src[2]->type == GGML_TYPE_F32);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const ggml_tensor * table = dst->src[0];
    const ggml_tensor * idx = dst->src[1];
    const ggml_tensor * mask = dst->src[2];
    const ggml_tensor * sink = dst->src[3];
    const int32_t h0 = ggml_get_op_params_i32(dst, 0);
    const int64_t n_kv = idx->ne[0];
    const int64_t n_q = idx->ne[1];
    const int64_t n_h = dst->ne[2];
    const int64_t n_rows = table->ne[1];
    const int64_t total = n_kv*n_q*n_h;
    // SYCL kernels compiled with the default int ID-query range must not be
    // launched with a global range greater than INT32_MAX. Keep each dispatch
    // below that limit and use a 64-bit base offset to cover the full tensor.
    const int64_t max_global_range =
        (0x7fffffffLL / SYCL_REL_MASK_BLOCK_SIZE) * SYCL_REL_MASK_BLOCK_SIZE;

    const char * table_data = (const char *) table->data;
    const int32_t * idx_data = (const int32_t *) idx->data;
    const void * mask_data = mask->data;
    const float * sink_data = sink ? (const float *) sink->data : nullptr;
    sycl::half * dst_data = (sycl::half *) dst->data;
    const bool has_sink = sink != nullptr;
    const int64_t table_nb0 = (int64_t) table->nb[0];
    const int64_t table_nb1 = (int64_t) table->nb[1];
    const int64_t table_nb2 = (int64_t) table->nb[2];
    const int64_t idx_nb1 = (int64_t) idx->nb[1];
    const int64_t mask_nb1 = (int64_t) mask->nb[1];
    const int64_t sink_nb0 = sink ? (int64_t) sink->nb[0] : 0;
    const int64_t sink_nb1 = sink ? (int64_t) sink->nb[1] : 0;
    const int64_t dst_nb1 = (int64_t) dst->nb[1];
    const int64_t dst_nb2 = (int64_t) dst->nb[2];

    if (mask->type == GGML_TYPE_F16) {
        const sycl::half * mask_f16 = (const sycl::half *) mask_data;
        for (int64_t base_offset = 0; base_offset < total;) {
            const int64_t chunk_total = total - base_offset < max_global_range
                ? total - base_offset : max_global_range;
            const int64_t n_blocks =
                (chunk_total + SYCL_REL_MASK_BLOCK_SIZE - 1) / SYCL_REL_MASK_BLOCK_SIZE;
            const int64_t global_range = n_blocks * SYCL_REL_MASK_BLOCK_SIZE;
            stream->parallel_for(
                sycl::nd_range<1>(global_range, SYCL_REL_MASK_BLOCK_SIZE),
                [=](sycl::nd_item<1> item) {
                    rel_mask_kernel(table_data, table_nb0, table_nb1, table_nb2,
                        idx_data, idx_nb1, mask_f16, mask_nb1,
                        sink_data, sink_nb0, sink_nb1,
                        dst_data, dst_nb1, dst_nb2,
                        n_kv, n_q, n_h, n_rows, h0, has_sink, base_offset, item);
                });
            base_offset += chunk_total;
        }
    } else {
        const float * mask_f32 = (const float *) mask_data;
        for (int64_t base_offset = 0; base_offset < total;) {
            const int64_t chunk_total = total - base_offset < max_global_range
                ? total - base_offset : max_global_range;
            const int64_t n_blocks =
                (chunk_total + SYCL_REL_MASK_BLOCK_SIZE - 1) / SYCL_REL_MASK_BLOCK_SIZE;
            const int64_t global_range = n_blocks * SYCL_REL_MASK_BLOCK_SIZE;
            stream->parallel_for(
                sycl::nd_range<1>(global_range, SYCL_REL_MASK_BLOCK_SIZE),
                [=](sycl::nd_item<1> item) {
                    rel_mask_kernel(table_data, table_nb0, table_nb1, table_nb2,
                        idx_data, idx_nb1, mask_f32, mask_nb1,
                        sink_data, sink_nb0, sink_nb1,
                        dst_data, dst_nb1, dst_nb2,
                        n_kv, n_q, n_h, n_rows, h0, has_sink, base_offset, item);
                });
            base_offset += chunk_total;
        }
    }
}
