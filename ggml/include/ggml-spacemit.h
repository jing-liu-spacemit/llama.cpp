// SPDX-License-Identifier: MIT

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Query the physical stride used by the selected expert compute kernel.
typedef size_t (*ggml_backend_spacemit_expert_stride_t)(const struct ggml_tensor *);

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_spacemit_init(void);

GGML_BACKEND_API bool ggml_backend_is_spacemit(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_spacemit_reg(void);

#ifdef __cplusplus
}
#endif
