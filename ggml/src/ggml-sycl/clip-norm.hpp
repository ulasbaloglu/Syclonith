#pragma once

#include "common.hpp"

void ggml_sycl_clip_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
