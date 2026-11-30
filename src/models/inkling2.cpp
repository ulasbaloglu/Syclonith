#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

#include <cstdlib>
#include <cstring>

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP, hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP, hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE, hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE, hparams.n_shortconv_l_cache);
    ml.get_key(LLM_KV_VOCAB_SIZE, hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);
    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA, hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);
    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }
    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta,
                       hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }
    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32 = true;
    hparams.expert_weights_norm_eps = 1e-20f;
    hparams.rope_pattern.fill(false);
    uint64_t max_channels = 0;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }
        max_channels = std::max<uint64_t>(max_channels, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }
    if (max_channels * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }
    hparams.n_sconv_channels = max_channels;
    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, hparams.n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, hparams.n_vocab_padded}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, 0);
    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & l = layers[i];
        const int64_t nh = hparams.n_head(i);
        const int64_t nk = hparams.n_head_kv(i);
        const int64_t hd = hparams.n_embd_head_k(i);
        const int64_t nr = hparams.n_relative;
        const int64_t kernel = hparams.n_shortconv_l_cache;
        const int64_t extent = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;
        l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, nh*hd}, 0);
        l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, nk*hd}, 0);
        l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, nk*hd}, 0);
        l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {nh*hd, n_embd}, 0);
        l.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, nh*hd}, 0);
        l.attn_rel = create_tensor(tn(LLM_TENSOR_ATTN_REL, "weight", i), {n_embd, nh*nr}, 0);
        l.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {nr, extent}, 0);
        l.attn_q_clip = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP, "weight", i), {hd, nh}, 0);
        l.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {nr, nh}, 0);
        l.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, nh}, 0);
        l.attn_k_conv = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV, "weight", i), {kernel, nk*hd}, 0);
        l.attn_v_conv = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV, "weight", i), {kernel, nk*hd}, 0);
        l.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {kernel, n_embd}, 0);
        l.ffn_post_conv = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV, "weight", i), {kernel, n_embd}, 0);
        if (hparams.is_swa(i)) {
            l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            l.attn_q_inp_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM, "weight", i), {n_embd}, 0);
            l.attn_k_inp_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM, "weight", i), {n_embd}, 0);
            l.attn_v_inp_norm = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM, "weight", i), {n_embd}, 0);
            l.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, kernel*nk}, 0);
            l.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, kernel*nk}, 0);
        }
        if (i > 0) {
            l.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, 0);
        }
        l.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, 0);
        l.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        l.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
        l.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);
        l.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*hparams.n_ff_exp(i), n_expert}, 0);
        l.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {hparams.n_ff_exp(i), n_embd, n_expert}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold, ggml_tensor * tau) {
    // One CLIP_NORM op fuses optional channel scaling, row L2 clipping and
    // the full-attention per-token position multiplier.
    return ggml_clip_norm(ctx0, cur, scale, tau, threshold);
}

// The normalized states of a list, last first: [norm(l_n-1), ..., norm(l_0)].
// Cache each prefix so blocks shared by multiple mix() calls are normalized and
// concatenated only once while this graph is being built.
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list) {
    GGML_ASSERT(!list.empty());

    const auto it = mix_stacks.find(list);
    if (it != mix_stacks.end()) {
        return it->second;
    }

    auto * res = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f);
    if (list.size() > 1) {
        res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
    }

    mix_stacks.emplace(list, res);
    return res;
}

// Attention over depth: mix the earlier block outputs and cur with learned queries.
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    static const bool old_mix = std::getenv("INK_OLD_MIX") != nullptr;
    if (!old_mix && query->type == GGML_TYPE_F32 && blocks.size() + 1 <= 8) {
        // One DEPTH_MIX op replaces concat + RMS norm + query repeat + QK matmul
        // + softmax + transpose/contiguous + weighted-state matmul.
        // The order of the states is immaterial to the softmax-weighted sum.
        ggml_tensor * stacked = nullptr;
        if (!blocks.empty()) {
            const auto it = depth_mix_stacks.find(blocks);
            if (it != depth_mix_stacks.end()) {
                stacked = it->second;
            } else {
                for (ggml_tensor * block : blocks) {
                    ggml_tensor * b = ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens);
                    stacked = stacked ? ggml_concat(ctx0, stacked, b, 1) : b;
                }
                depth_mix_stacks.emplace(blocks, stacked);
            }
        }
        return ggml_depth_mix(ctx0, query,
                ggml_reshape_2d(ctx0, cur, n_embd, n_tokens),
                stacked, 1e-6f, 1.0f/sqrtf(n_embd));
    }

    // Reference graph path, retained for A/B testing and unsupported dimensions.
    // [norm(b_n-1), ..., norm(b_0), norm(cur)]
    auto * states = mix_stack({cur});
    if (!blocks.empty()) {
        states = ggml_concat(ctx0, mix_stack(blocks), states, 1);
    }

    // With one token, query already has the target shape; avoid an identity repeat.
    auto * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));
    auto * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);
    return ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
}

ggml_tensor * llama_model_inkling2::graph::convolve(ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * dynamic,
        ggml_tensor * state, ggml_tensor * history, llm_graph_input_rs * inp, int64_t offset) {
    const int64_t kernel = hparams.n_shortconv_l_cache;
    const int64_t channels = cur->ne[0];
    const int64_t nt = ubatch.n_seq_tokens;
    const int64_t ns = ubatch.n_seqs;
    auto * past = ggml_view_3d(ctx0, history, kernel - 1, channels, ns, history->nb[1], history->nb[2], offset*history->nb[1]);
    auto * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, channels, nt, ns));
    x = ggml_concat(ctx0, past, x, 0);
    const auto * mctx_cur = inp->mctx;
    const int64_t state_cols = kernel - 1;
    const int64_t row_count = state_cols * channels;
    const size_t row_size = ggml_row_size(state->type, hparams.n_embd_r());
    const int64_t n_slots = (int64_t) cparams.n_rs_seq + 1;
    for (int64_t slot = 0; slot < n_slots; ++slot) {
        const int64_t s_idx = std::max<int64_t>(0, x->ne[0] - state_cols - slot);
        ggml_tensor * tail = ggml_view_3d(ctx0, x, state_cols, channels, ns,
                x->nb[1], x->nb[2], ggml_row_size(x->type, s_idx));
        ggml_tensor * dst = ggml_view_2d(ctx0, state, row_count, ns, state->nb[1],
                (slot * mctx_cur->get_size() + mctx_cur->get_head()) * row_size + offset*state_cols*ggml_element_size(state));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
    }
    auto * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, channels, n_tokens);
    if (dynamic) {
        const int64_t heads = dynamic->ne[0]/kernel;
        dynamic = ggml_reshape_3d(ctx0, dynamic, kernel, heads, n_tokens);

        // For a single sequence, transpose/contiguize the complete convolution window
        // once and take each lag as a view. The old path materialised one full
        // [channels, n_tokens] CONT for every lag. Keep the original path for multiple
        // sequences, where a per-lag slice is not contiguous across sequence boundaries.
        static const bool use_shared_dynamic_window = [] {
            const char * env = std::getenv("INK_DYN_WINDOW_SHARED_CONT");
            return env == nullptr || std::atoi(env) != 0;
        }();
        const bool can_share_dynamic_window = use_shared_dynamic_window && ns == 1 && nt == n_tokens;
        ggml_tensor * dynamic_window_source = can_share_dynamic_window
            ? ggml_cont(ctx0, ggml_transpose(ctx0, x))
            : nullptr;

        for (int64_t lag = 0; lag < kernel; ++lag) {
            auto * tap = ggml_view_3d(ctx0, dynamic, 1, heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window;
            if (dynamic_window_source != nullptr) {
                const int64_t start = kernel - 1 - lag;
                window = ggml_view_3d(ctx0, dynamic_window_source, channels, nt, 1,
                        dynamic_window_source->nb[1], dynamic_window_source->nb[2],
                        (size_t) start * dynamic_window_source->nb[1]);
                GGML_ASSERT(ggml_is_contiguous(window));
            } else {
                window = ggml_view_3d(ctx0, x, nt, channels, ns, x->nb[1], x->nb[2], (kernel - 1 - lag)*x->nb[0]);
                window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            }
            window = ggml_reshape_3d(ctx0, window, channels/heads, heads, n_tokens);
            auto * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), channels, n_tokens);
            out = ggml_add(ctx0, out, term);
        }
    }
    return ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*kernel + 1));
}

ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    const auto has_lora = [this](ggml_tensor * w) {
        if (loras == nullptr) {
            return false;
        }
        for (const auto & lora : *loras) {
            if (lora.first->get_weight(w) != nullptr) {
                return true;
            }
        }
        return false;
    };
    static const bool old_down = [] {
        const char * env = std::getenv("INK_OLD_DOWN");
        return env == nullptr || std::atoi(env) != 0;
    }();
    const bool old_ctl = std::getenv("INK_OLD_CTL") != nullptr;
    ggml_tensor * down = loop.ctrl_down[ctrl];
    ggml_tensor * gain = loop.ctrl_gain[ctrl];
    ggml_tensor * forget = loop.ctrl_forget[ctrl];
    const bool inputs_ok = ggml_n_dims(cur) <= 2 && ggml_n_dims(message) <= 2 &&
            cur->ne[1] == n_tokens && message->ne[1] == n_tokens &&
            cur->nb[0] == sizeof(float) && message->nb[0] == sizeof(float);

    if (!old_ctl && !old_down && inputs_ok && down->type == GGML_TYPE_F32 &&
            gain->type == GGML_TYPE_F32 && forget->type == GGML_TYPE_F32 &&
            down->ne[1] <= 256 && !has_lora(down) && !has_lora(gain) && !has_lora(forget)) {
        auto * h = ggml_loop_down(ctx0, cur, message, down, 1e-6f);
        return ggml_loop_gate(ctx0, h, gain, forget, cur, message);
    }

    auto * gate = ggml_concat(ctx0,
            ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens),
            ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    gate = build_lora_mm(down, gate);

    if (!old_ctl && gain->type == GGML_TYPE_F32 && forget->type == GGML_TYPE_F32 &&
            gate->ne[0] <= 256 && inputs_ok && !has_lora(gain) && !has_lora(forget) && ggml_is_contiguous(gate)) {
        return ggml_loop_gate(ctx0, gate, gain, forget, cur, message);
    }

    auto * gain_out = ggml_tanh(ctx0, build_lora_mm(gain, gate));
    auto * forget_out = ggml_tanh(ctx0, build_lora_mm(forget, gate));
    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget_out, cur)), ggml_mul(ctx0, gain_out, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    auto * inp = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    attn = inp->get_attn();
    recr = inp->get_recr();
    distances[0] = inp->self_rel_pos;
    distances[1] = inp->self_rel_pos_swa;
    auto * positions = build_inp_pos();
    out_ids = build_inp_out_ids();
    auto * cur = build_inp_embd(model.tok_embd);
    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, positions, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, int visit, ggml_tensor * cur,
        std::vector<ggml_tensor *> & blocks, ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);
    GGML_ASSERT(visit >= 0 && visit < n_layer);

    // DFlash target_layer_ids for Inkling2 refer to executed block visits, not
    // just the physical weight layer or the cache slot used by a loop pass.
    // Capture the state entering this visit (visit 0 is the normalized embedding).
    res->t_layer_inp[visit] = cur;
    cb(cur, "layer_inp", visit);
    auto message = [&](int ctrl) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[2], ctrl*messages->nb[1]));
    };
    const auto & l = model.layers[il];
    const bool swa = hparams.is_swa(il);
    const int64_t nh = hparams.n_head(il);
    const int64_t nk = hparams.n_head_kv(il);
    const int64_t hd = hparams.n_embd_head_k(il);
    const int64_t kv = nk*hd;
    auto * state = recr->mctx->get_r_l(il);
    auto * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);
    auto * residual = cur;
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (l.attn_res_query) {
        auto * mixed = mix(blocks, cur, l.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_cont(ctx0, ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], (swa ? 0 : j)*mixed->nb[1]));
        }
    }
    if (messages) {
        // the messages make the q, k and v inputs of a sliding layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }
    if (swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], l.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (swa) {
        inputs[0] = build_norm(inputs[0], l.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], l.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], l.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], l.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }
    auto * q = build_lora_mm(l.wq, inputs[0]);
    auto * k = convolve(build_lora_mm(l.wk, inputs[1]), l.attn_k_conv,
            swa ? nullptr : build_lora_mm(l.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
    auto * v = convolve(build_lora_mm(l.wv, inputs[2]), l.attn_v_conv,
            swa ? nullptr : build_lora_mm(l.attn_v_conv_proj, inputs[2]), state, history, recr, kv);
    auto * r = build_lora_mm(l.attn_rel, inputs[0]);
    q = clip(ggml_reshape_3d(ctx0, q, hd, nh, n_tokens), l.attn_q_clip, hparams.f_qk_clip, swa ? nullptr : tau);
    k = clip(ggml_reshape_3d(ctx0, k, hd, nk, n_tokens), nullptr, hparams.f_qk_clip);
    v = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, v, hd, nk, n_tokens), hparams.f_norm_rms_eps);
    r = clip(ggml_reshape_3d(ctx0, r, hparams.n_relative, nh, n_tokens), l.attn_rel_clip, hparams.f_relative_clip, swa ? nullptr : tau);
    auto * mask = swa ? attn->get_kq_mask_swa() : attn->get_kq_mask();
    auto * sinks = build_lora_mm(l.attn_sink_proj, inputs[0]);
    auto * rel_sink = sinks;

    // Project relative features onto the compact bias table. The opt-in
    // indexed-bias path lets supported FlashAttention backends (currently the
    // SYCL MKL path) gather the bias while consuming each KV chunk, avoiding
    // the full [n_kv, n_tokens, n_head] F16 REL_MASK temporary.
    auto * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, l.attn_rel_bias, 0, 1, 0, 0), r);
    const auto rel_mask_dev = model.dev_layer(il);
    static const bool use_indexed_rel_bias = [] {
        const char * env = std::getenv("INK_REL_MASK_FUSION");
        return env == nullptr || std::atoi(env) != 0;
    }();

    ggml_tensor * rel_mask = nullptr;
    if (!use_indexed_rel_bias && cparams.flash_attn && mask->ne[2] == 1 && mask->ne[3] == 1 &&
            rel_mask_dev != nullptr &&
            (cparams.offload_kqv || ggml_backend_dev_type(rel_mask_dev) == GGML_BACKEND_DEVICE_TYPE_CPU)) {
        // table is [n_rows, n_head, n_tokens]; REL_MASK accepts the permuted
        // [n_head, n_rows, n_tokens] view and handles its non-contiguous head stride.
        auto * table_heads = ggml_permute(ctx0, table, 1, 0, 2, 3);
        auto * candidate = ggml_rel_mask_sink(ctx0, table_heads, distances[swa], mask, rel_sink, 0, (int) nh);
        if (ggml_backend_dev_supports_op(rel_mask_dev, candidate)) {
            rel_mask = ggml_reshape_4d(ctx0, candidate, candidate->ne[0], candidate->ne[1], candidate->ne[2], 1);
            cb(rel_mask, "kq_mask_rel_mask", il);
        }
    }

    // The relative sink is folded into the compact bias table. A zero-valued
    // sink slot is still passed to FlashAttention, preserving the extra
    // denominator contribution used by the original REL_MASK path.
    auto *& zero_sink = zero_sinks[nh];
    if (zero_sink == nullptr) {
        zero_sink = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, nh), 0.0f);
    }
    sinks = zero_sink;

    if (rel_mask) {
        cur = build_attn(attn, nullptr, nullptr, nullptr, q, k, v, nullptr, sinks, nullptr,
                1.0f/sqrtf(hd), il, rel_mask);
    } else {
        table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, rel_sink, 1, nh, n_tokens));
        if (!cparams.flash_attn) {
            // The dense mask is added after QK scaling in the non-flash path.
            table = ggml_scale(ctx0, table, sqrtf(hd));
        }
        if (use_indexed_rel_bias) {
            // The indexed FATTN ABI requires a dense [n_bins, n_head, n_tokens]
            // table. This is compact (n_bins << n_kv) compared with REL_MASK.
            table = ggml_cont(ctx0, table);
            cb(table, "kq_rel_bias_table", il);
        }
        cur = build_attn(attn, nullptr, nullptr, nullptr, q, k, v, nullptr, sinks, nullptr,
                1.0f/sqrtf(hd), il, mask, table, distances[swa], rel_mask_dev);
    }
    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, build_lora_mm(l.wqkv_gate, inputs[0])));
    cur = convolve(build_lora_mm(l.wo, cur), l.attn_post_conv, nullptr, state, history, recr, 2*kv);
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(residual);
    } else {
        cur = ggml_add(ctx0, residual, cur);
    }
    residual = cur;
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, l.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    cur = build_moe_ffn(cur, l.ffn_gate_inp, nullptr, nullptr, l.ffn_down_exps, l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il), LLM_FFN_SITU, true, hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID, il, nullptr, l.ffn_gate_up_exps,
            l.ffn_gate_up_exps_s, nullptr, l.ffn_down_exps_s);
    cur = convolve(cur, l.ffn_post_conv, nullptr, state, history, recr, 2*kv + n_embd);
    cur = ggml_add(ctx0, residual, cur);
    cb(cur, "l_out", il);
    return cur;
}

void llama_model_inkling2::graph::profile_graph() const {
    const char * env = std::getenv("INK_GRAPH_PROFILE");
    if (env == nullptr || std::atoi(env) == 0) {
        return;
    }

    struct op_stats {
        uint64_t count = 0;
        uint64_t output_bytes = 0;
    };

    std::map<ggml_op, op_stats> stats;
    uint64_t depth_mix_block_bytes = 0;
    uint64_t depth_mix_current_bytes = 0;
    uint64_t dynamic_window_cont_bytes = 0;
    uint64_t dynamic_window_cont_count = 0;
    uint64_t depth_stack_concat_bytes = 0;
    uint64_t depth_stack_concat_count = 0;
    uint64_t conv_window_concat_bytes = 0;
    uint64_t conv_window_concat_count = 0;
    long double mul_mat_flops = 0.0L;

    auto bytes = [](const ggml_tensor * t) -> uint64_t {
        return t == nullptr ? 0 : (uint64_t) ggml_nbytes(t);
    };

    const int n_nodes = ggml_graph_n_nodes(gf);
    ggml_tensor ** nodes = ggml_graph_nodes(gf);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = nodes[i];
        if (node == nullptr) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_CONT:
            case GGML_OP_CONCAT:
            case GGML_OP_CPY:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_CLIP_NORM:
            case GGML_OP_DEPTH_MIX:
            case GGML_OP_SSM_CONV:
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K:
            case GGML_OP_FLASH_ATTN_EXT:
            case GGML_OP_REL_MASK:
                stats[node->op].count++;
                stats[node->op].output_bytes += bytes(node);
                break;
            default:
                break;
        }

        if (node->op == GGML_OP_DEPTH_MIX) {
            depth_mix_block_bytes += bytes(node->src[2]);
            depth_mix_current_bytes += bytes(node->src[1]);
        } else if (node->op == GGML_OP_CONT && node->src[0] != nullptr &&
                   node->src[0]->op == GGML_OP_TRANSPOSE &&
                   node->src[0]->src[0] != nullptr &&
                   node->src[0]->src[0]->op == GGML_OP_VIEW &&
                   node->src[0]->src[0]->src[0] != nullptr &&
                   node->src[0]->src[0]->src[0]->op == GGML_OP_CONCAT) {
            // Inkling2 dynamic K/V convolution explicitly materializes each
            // lagged window as CONT(TRANSPOSE(VIEW(CONCAT(...)))).
            dynamic_window_cont_count++;
            dynamic_window_cont_bytes += bytes(node);
        } else if (node->op == GGML_OP_CONCAT) {
            int32_t axis = 0;
            std::memcpy(&axis, node->op_params, sizeof(axis));
            if (axis == 1 && node->ne[0] == n_embd && node->ne[2] == n_tokens) {
                depth_stack_concat_count++;
                depth_stack_concat_bytes += bytes(node);
            } else if (axis == 0) {
                conv_window_concat_count++;
                conv_window_concat_bytes += bytes(node);
            }
        }

        if (node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr && node->src[1] != nullptr) {
            const ggml_tensor * a = node->src[0];
            const ggml_tensor * b = node->src[1];
            const long double batch = (long double) std::max<int64_t>(1, node->ne[2]) *
                                      (long double) std::max<int64_t>(1, node->ne[3]);
            mul_mat_flops += 2.0L * (long double) a->ne[0] * (long double) a->ne[1] *
                             (long double) b->ne[1] * batch;
        }
    }

    LLAMA_LOG_INFO("[INK-GRAPH] tokens=%lld layers=%lld graph_nodes=%d embd=%lld ctx=%lld\n",
            (long long) n_tokens, (long long) n_layer, n_nodes,
            (long long) n_embd, (long long) n_ctx);
    for (const auto & entry : stats) {
        const op_stats & st = entry.second;
        LLAMA_LOG_INFO("[INK-GRAPH] op=%-16s count=%llu output=%.2f MiB\n",
                ggml_op_name(entry.first), (unsigned long long) st.count,
                (double) st.output_bytes / (1024.0 * 1024.0));
    }
    LLAMA_LOG_INFO("[INK-GRAPH] depth_mix_block_inputs=%.2f MiB depth_mix_current_inputs=%.2f MiB\n",
            (double) depth_mix_block_bytes / (1024.0 * 1024.0),
            (double) depth_mix_current_bytes / (1024.0 * 1024.0));
    LLAMA_LOG_INFO("[INK-GRAPH] depth_stack_concat_count=%llu output=%.2f MiB\n",
            (unsigned long long) depth_stack_concat_count,
            (double) depth_stack_concat_bytes / (1024.0 * 1024.0));
    LLAMA_LOG_INFO("[INK-GRAPH] dynamic_window_cont_count=%llu output=%.2f MiB\n",
            (unsigned long long) dynamic_window_cont_count,
            (double) dynamic_window_cont_bytes / (1024.0 * 1024.0));
    LLAMA_LOG_INFO("[INK-GRAPH] conv_window_concat_count=%llu output=%.2f MiB\n",
            (unsigned long long) conv_window_concat_count,
            (double) conv_window_concat_bytes / (1024.0 * 1024.0));
    LLAMA_LOG_INFO("[INK-GRAPH] MUL_MAT approximate_flops=%.3Lf GFLOP\n",
            mul_mat_flops / 1.0e9L);
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // Inkling2's final DFlash feature is the post-output-norm hidden state.
    // Keep all token rows here; out_ids below may crop the ordinary model output.
    GGML_ASSERT(n_layer >= 0 && n_layer <= LLAMA_MAX_LAYERS);
    res->t_layer_inp[n_layer] = cur;
    cb(cur, "layer_inp_final", n_layer);

    if (out_ids) {
        cur = ggml_get_rows(ctx0, cur, out_ids);
    }
    res->t_embd = cur;
    cur = build_lora_mm(model.output, cur);
    ggml_prec_set_acc(cur, GGML_PREC_F32);
    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;
        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));
    res->t_logits = cur;
    cb(cur, "result_output", -1);
    ggml_build_forward_expand(gf, cur);
}

llama_model_inkling2::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params), model(model) {
    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        cur = build_layer(il, il, il, cur, blocks);
    }
    build_output(cur, blocks);
    profile_graph();
}
