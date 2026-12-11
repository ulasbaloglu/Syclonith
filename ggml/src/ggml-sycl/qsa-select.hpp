#ifndef GGML_SYCL_QSA_SELECT_HPP
#define GGML_SYCL_QSA_SELECT_HPP

#include "common.hpp"

bool ggml_sycl_qsa_select_enabled();
void ggml_sycl_op_qsa_select(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif // GGML_SYCL_QSA_SELECT_HPP
