// V100 fork (E011): Volta mma FA instances that read q8_0 K/V directly (see flash_attn_load_tile_impl for block_q8_0).
// Only the shapes the validation models use: Qwen3.8 D=256 (GQA 6 padded to 8), Inkling 2 D=128 (GQA 3 padded to 4).
#include "fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(256, 256,  4, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
DECL_FATTN_MMA_F16_CASE(128, 128,  8, 4, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
