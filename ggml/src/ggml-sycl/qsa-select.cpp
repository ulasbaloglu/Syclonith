#include "qsa-select.hpp"

#include <atomic>
#include <cstdlib>
#include <limits>

namespace {

constexpr size_t QSA_WG_SIZE = 128;

static size_t qsa_grid(size_t n) {
    return ((n + QSA_WG_SIZE - 1) / QSA_WG_SIZE) * QSA_WG_SIZE;
}

static void qsa_select_rows_or_mask(sycl::queue & q, ggml_tensor * dst) {
    const ggml_tensor * sel       = dst->src[0];
    const ggml_tensor * top_score = dst->src[1];
    const ggml_tensor * vis       = dst->src[2];
    const ggml_tensor * tok_pos   = dst->src[3];

    const int32_t kpool = ggml_get_op_params_i32(dst, 0);
    const int32_t mode  = ggml_get_op_params_i32(dst, 1);
    const bool by_pos   = vis->type == GGML_TYPE_I32;

    const int64_t n_sel = sel->ne[0];
    const int64_t n_t   = dst->ne[1];
    const int64_t n_kv  = vis->ne[0];
    const int64_t n_top = top_score->ne[0];
    const int64_t sel_stride = (int64_t) (sel->nb[1] / sizeof(int32_t));
    const int64_t score_stride = (int64_t) (top_score->nb[1] / sizeof(float));
    const int64_t vis_stride = by_pos ? 0 : (int64_t) (vis->nb[1] / sizeof(sycl::half));

    const int32_t * sel_data = (const int32_t *) sel->data;
    const float * score_data = (const float *) top_score->data;
    const int32_t * cell_pos = by_pos ? (const int32_t *) vis->data : nullptr;
    const int32_t * query_pos = by_pos ? (const int32_t *) tok_pos->data : nullptr;
    const sycl::half * pool_mask = by_pos ? nullptr : (const sycl::half *) vis->data;

    const size_t n = (size_t) n_sel * (size_t) n_t;
    if (mode == GGML_QSA_SELECT_ROWS) {
        int32_t * out = (int32_t *) dst->data;
        q.submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(qsa_grid(n)), [=](sycl::id<1> id) {
                const size_t i = id[0];
                if (i >= n) return;
                const int64_t t = (int64_t) (i / (size_t) n_sel);
                const int64_t j = (int64_t) (i % (size_t) n_sel);
                const int32_t c = sel_data[t * sel_stride + j];
                out[i] = c >= 0 && c < n_kv ? c : 0;
            });
        });
        return;
    }

    sycl::half * out = (sycl::half *) dst->data;
    const float score_neg_inf = -std::numeric_limits<float>::infinity();
    const sycl::half neg_inf = (sycl::half) score_neg_inf;
    const sycl::half zero    = (sycl::half) 0.0f;
    q.submit([&](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(qsa_grid(n)), [=](sycl::id<1> id) {
            const size_t i = id[0];
            if (i >= n) return;
            const int64_t t = (int64_t) (i / (size_t) n_sel);
            const int64_t j = (int64_t) (i % (size_t) n_sel);
            const int32_t c = sel_data[t * sel_stride + j];
            const bool cell = c >= 0 && c < n_kv;
            const bool live = cell && (j >= n_top * kpool ||
                    score_data[t * score_stride + j / kpool] != score_neg_inf);
            if (!live) {
                out[i] = neg_inf;
                return;
            }
            if (by_pos) {
                const int32_t p = cell_pos[c];
                out[i] = p >= 0 && p <= query_pos[t] ? zero : neg_inf;
            } else {
                out[i] = pool_mask[t * vis_stride + c];
            }
        });
    });
}

static void qsa_select_dense_or_causal(sycl::queue & q, ggml_tensor * dst) {
    const int32_t mode = ggml_get_op_params_i32(dst, 1);
    const ggml_tensor * vis = dst->src[2];
    const ggml_tensor * tok_pos = dst->src[3];
    const bool by_pos = vis->type == GGML_TYPE_I32;
    const int64_t n_kv = vis->ne[0];
    const int64_t n_t = dst->ne[1];
    const int64_t vis_stride = by_pos ? 0 : (int64_t) (vis->nb[1] / sizeof(sycl::half));
    const int32_t * cell_pos = by_pos ? (const int32_t *) vis->data : nullptr;
    const int32_t * query_pos = by_pos ? (const int32_t *) tok_pos->data : nullptr;
    const sycl::half * pool_mask = by_pos ? nullptr : (const sycl::half *) vis->data;
    sycl::half * out = (sycl::half *) dst->data;
    const float score_neg_inf = -std::numeric_limits<float>::infinity();
    const sycl::half neg_inf = (sycl::half) score_neg_inf;
    const sycl::half zero = (sycl::half) 0.0f;
    const size_t n = (size_t) n_kv * (size_t) n_t;

    if (mode == GGML_QSA_SELECT_CAUSAL) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(qsa_grid(n)), [=](sycl::id<1> id) {
                const size_t i = id[0];
                if (i >= n) return;
                const int64_t t = (int64_t) (i / (size_t) n_kv);
                const int64_t c = (int64_t) (i % (size_t) n_kv);
                const int32_t p = cell_pos[c];
                out[i] = p >= 0 && p <= query_pos[t] ? zero : neg_inf;
            });
        });
        return;
    }

    const ggml_tensor * sel = dst->src[0];
    const ggml_tensor * top_score = dst->src[1];
    const int32_t kpool = ggml_get_op_params_i32(dst, 0);
    const int64_t n_sel = sel->ne[0];
    const int64_t n_top = top_score->ne[0];
    const int64_t sel_stride = (int64_t) (sel->nb[1] / sizeof(int32_t));
    const int64_t score_stride = (int64_t) (top_score->nb[1] / sizeof(float));
    const int32_t * sel_data = (const int32_t *) sel->data;
    const float * score_data = (const float *) top_score->data;

    // The selected cells are unique: top pools contribute disjoint members and the tail
    // contributes only cells outside those complete pools. Initialize the dense mask first,
    // then scatter the visible selected cells without atomics.
    sycl::event init = q.submit([&](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(qsa_grid(n)), [=](sycl::id<1> id) {
            const size_t i = id[0];
            if (i < n) out[i] = neg_inf;
        });
    });
    const size_t scatter_n = (size_t) n_sel * (size_t) n_t;
    q.submit([&](sycl::handler & h) {
        h.depends_on(init);
        h.parallel_for(sycl::range<1>(qsa_grid(scatter_n)), [=](sycl::id<1> id) {
            const size_t i = id[0];
            if (i >= scatter_n) return;
            const int64_t t = (int64_t) (i / (size_t) n_sel);
            const int64_t j = (int64_t) (i % (size_t) n_sel);
            const int32_t c = sel_data[t * sel_stride + j];
            const bool cell = c >= 0 && c < n_kv;
            const bool live = cell && (j >= n_top * kpool ||
                    score_data[t * score_stride + j / kpool] != score_neg_inf);
            if (!live) return;
            if (by_pos) {
                const int32_t p = cell_pos[c];
                out[t * n_kv + c] = p >= 0 && p <= query_pos[t] ? zero : neg_inf;
            } else {
                out[t * n_kv + c] = pool_mask[t * vis_stride + c];
            }
        });
    });
}

static void qsa_pool_layout(sycl::queue & q, ggml_tensor * dst) {
    const int32_t kpool = ggml_get_op_params_i32(dst, 0);
    const int32_t mode = ggml_get_op_params_i32(dst, 1);
    const int32_t * cell_pos = (const int32_t *) dst->src[2]->data;
    const int32_t * meta = (const int32_t *) dst->src[3]->data;
    int32_t * out = (int32_t *) dst->data;
    const int64_t n_kv = dst->src[2]->ne[0];
    const int64_t n_pool = mode == GGML_QSA_SELECT_POOL_MEMBERS ? dst->ne[1] : dst->ne[0];

    if (mode == GGML_QSA_SELECT_POOL_END) {
        const int64_t n = n_pool;
        q.submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(qsa_grid((size_t) n)), [=](sycl::id<1> id) {
                const int64_t i = (int64_t) id[0];
                if (i >= n) return;
                out[i] = i < meta[1] ? meta[0] + (int32_t) i * kpool + kpool - 1 : -1;
            });
        });
        return;
    }

    const int32_t pad = mode == GGML_QSA_SELECT_POOL_MEMBERS ? meta[3] : meta[2];
    const int64_t n_out = mode == GGML_QSA_SELECT_POOL_MEMBERS ? n_pool * kpool : n_pool;
    sycl::event init = q.submit([&](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(qsa_grid((size_t) n_out)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0];
            if (i < n_out) out[i] = pad;
        });
    });
    q.submit([&](sycl::handler & h) {
        h.depends_on(init);
        h.parallel_for(sycl::range<1>(qsa_grid((size_t) n_kv)), [=](sycl::id<1> id) {
            const int64_t c = (int64_t) id[0];
            if (c >= n_kv) return;
            const int32_t p = cell_pos[c];
            const int64_t d = (int64_t) p - meta[0];
            if (p < 0 || d < 0 || d >= (int64_t) meta[1] * kpool) return;
            if (mode == GGML_QSA_SELECT_POOL_MEMBERS) {
                out[d] = (int32_t) c;
            } else if (d % kpool == kpool - 1) {
                out[d / kpool] = (int32_t) c;
            }
        });
    });
}

} // namespace

bool ggml_sycl_qsa_select_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_SYCL_QSA_SELECT");
        const bool result = value != nullptr && std::atoi(value) != 0;
        GGML_LOG_INFO("GGML_SYCL_QSA_SELECT: %d (%s; default OFF, set to 1 to opt in)\n",
                      result ? 1 : 0, value == nullptr ? "default" : "environment override");
        return result;
    }();
    return enabled;
}

void ggml_sycl_op_qsa_select(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const int32_t mode = ggml_get_op_params_i32(dst, 1);
    sycl::queue & q = *ctx.stream();

    // Log each mode once: this confirms the backend actually executes the SYCL kernel,
    // rather than merely having the feature enabled while the scheduler selects CPU.
    static std::atomic<uint32_t> logged_modes{0};
    const uint32_t mode_bit = mode >= 0 && mode < 32 ? (1u << mode) : 0;
    if (mode_bit != 0 && (logged_modes.fetch_or(mode_bit, std::memory_order_relaxed) & mode_bit) == 0) {
        GGML_LOG_INFO("[SYCL][QSA_SELECT] executing mode=%d shape=[%lld,%lld,%lld,%lld] type=%s\n",
                      mode, (long long) dst->ne[0], (long long) dst->ne[1],
                      (long long) dst->ne[2], (long long) dst->ne[3], ggml_type_name(dst->type));
    }

    if (mode == GGML_QSA_SELECT_ROWS || mode == GGML_QSA_SELECT_MASK) {
        qsa_select_rows_or_mask(q, dst);
    } else if (mode == GGML_QSA_SELECT_DENSE || mode == GGML_QSA_SELECT_CAUSAL) {
        qsa_select_dense_or_causal(q, dst);
    } else if (mode == GGML_QSA_SELECT_POOL_MEMBERS || mode == GGML_QSA_SELECT_POOL_REP ||
               mode == GGML_QSA_SELECT_POOL_END) {
        qsa_pool_layout(q, dst);
    } else {
        GGML_ABORT("unsupported SYCL QSA selection mode: %d\n", mode);
    }
}
