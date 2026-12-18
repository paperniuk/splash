#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  uint32_t rows;
  uint32_t hidden;
} NemoWideInitParams;

typedef struct {
  uint32_t rows;
  uint32_t hidden;
  float eps;
  uint32_t has_shortcut;
  uint32_t has_add;
} NemoWideReadParams;

typedef struct {
  float val;
  uint32_t idx;
} NemoArgmaxPartial;

#define NEMO_ALLOW_ALL 1u
#define NEMO_ALLOW_END 2u
#define NEMO_ALLOW_END_THINK 4u
#define NEMO_ALLOW_CALL 8u
#define NEMO_ALLOW_ARGS 16u

typedef struct {
  uint32_t vocab;
  uint32_t allow_mask;
} NemoArgmaxParams;

typedef struct {
  uint32_t rows;
  uint32_t hidden_size;
  uint32_t routes_per_row;
  float eps;
} NemoMoeCombineNormParams;

typedef struct {
  uint32_t rows;
  uint32_t hidden;
} NemoWideWriteParams;

typedef struct {
  uint64_t count;
  float scale;
  float inv_scale;
} NemoClampedRelu2Params;

typedef struct {
  uint32_t rows;
  uint32_t width;
  float eps;
} NemoNormParams;

typedef struct {
  uint32_t tokens;
  uint32_t heads;
  uint32_t key_dim;
  uint32_t val_dim;
  uint32_t householder;
  uint32_t conv_k;
  uint32_t conv_channels;
  uint32_t qkvg_stride;
  uint32_t ba_stride;
  float rms_eps;
} NemoGdpParams;

typedef struct {
  uint32_t rows;
  uint32_t first_pos;
  uint32_t qkv_stride;
  uint32_t head_dim;
  uint32_t idx_dim;
  float k_norm_eps;
} NemoDsaWriteParams;

typedef struct {
  uint32_t q_rows;
  uint32_t first_pos;
  uint32_t kv_len;
  uint32_t top_k;
  uint32_t idx_heads;
  uint32_t idx_dim;
  uint32_t score_stride;
  uint32_t iw_stride;
  float weight_scale;
} NemoDsaIndexerParams;

typedef struct {
  uint32_t first_pos;
  uint32_t top_k;
  uint32_t groups;
  uint32_t pass;
} NemoDsaTopkPassParams;

typedef struct {
  uint32_t q_rows;
  uint32_t first_pos;
  uint32_t kv_len;
  uint32_t top_k;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t q_stride;
  uint32_t splits;
  float attn_scale;
} NemoDsaMqaParams;

#ifdef __cplusplus
}
#endif
