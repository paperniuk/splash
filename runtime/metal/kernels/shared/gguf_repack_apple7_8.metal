// Apple7/8 shader validation needs the explicit IQ3_S case. Build the two
// entries separately to preserve the inlining of their shared helpers.
#define GGUF_REPACK_APPLE7_8
#define gguf_repack gguf_repack_apple7_8
#define moe_expert_load moe_expert_load_apple7_8
#include "gguf_repack.metal"
