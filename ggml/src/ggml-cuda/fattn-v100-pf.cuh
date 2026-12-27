#pragma once

#include "common.cuh"

// V100 fork (E015): Volta prefill flash attention for D=256 (fattn-v100-pf2.cu). Returns false if the shape is not covered.
bool ggml_cuda_v100_fattn_pf(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
