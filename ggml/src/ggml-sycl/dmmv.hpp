//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_DMMV_HPP
#define GGML_SYCL_DMMV_HPP

#include "common.hpp"

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
// Work-group width for the direct-layout low-row MoE ESIMD kernel. Keep this
// in the shared declaration header so both the dispatcher and implementation
// use the same bound without depending on esimd.hpp's private namespace.
constexpr int GGML_SYCL_MOE_GLU_ESIMD_WG_SIZE = 4;
#endif


void ggml_sycl_op_dequantize_mul_mat_vec(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const dpct::queue_ptr &stream);

// Fused dense-FFN mat-vec: writes glu(gate . y, up . y) for same-type reordered
// weights (Q2_K..Q6_K, Q8_0) and a single F32 activation column, using the ESIMD DMMV kernels.
// vx is the up weight, vgate the gate weight. Only defined when GGML_SYCL_DMMV_HAS_ESIMD;
// returns false if the type is unhandled.
bool ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(
    enum ggml_type src0_type, enum ggml_glu_op glu_op,
    const void * vx, const void * vgate, const float * y,
    float * dst, int ncols, int nrows, dpct::queue_ptr stream);

// One-token MoE gate/up + SwiGLU using the original GGUF Q4_K/Q5_K blocks.
// Expert IDs are read on-device; no expert-weight reorder or temporary tensor is used.
// This is an ESIMD FMA path (not the Xe2 DPAS/XMX path).
bool ggml_sycl_dequantize_mul_mat_id_glu_esimd(
    enum ggml_type src0_type, enum ggml_glu_op glu_op,
    const void * vup, size_t up_expert_stride,
    const void * vgate, size_t gate_expert_stride,
    const int32_t * ids, size_t ids_stride_bytes,
    const float * y, size_t y_slot_stride_bytes,
    float * dst, size_t dst_slot_stride_bytes,
    int ncols, int nrows, int n_experts, int n_experts_used,
    dpct::queue_ptr stream);

#ifdef GGML_SYCL_HAS_BF16
// ARL-H BF16 DPAS (8x8x16) implementation. Returns false unless the caller has
// confirmed the native matrix combination and the requested Q4_K/Q5_K shape.
bool ggml_sycl_dequantize_mul_mat_id_glu_dpas_esimd(
    enum ggml_type src0_type, enum ggml_glu_op glu_op,
    const void * vup, size_t up_expert_stride,
    const void * vgate, size_t gate_expert_stride,
    const int32_t * ids, size_t ids_stride_bytes,
    const float * y, size_t y_slot_stride_bytes,
    float * dst, size_t dst_slot_stride_bytes,
    int ncols, int nrows, int n_experts, int n_experts_used,
    dpct::queue_ptr stream);
#endif

#endif // GGML_SYCL_DMMV_HPP
