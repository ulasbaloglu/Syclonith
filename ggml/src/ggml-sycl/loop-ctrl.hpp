#pragma once

#include "common.hpp"

void ggml_sycl_loop_down(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_loop_gate(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
