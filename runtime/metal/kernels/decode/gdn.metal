#include "metal/kernels/common/gdn_decode.h"

// A lane's state after the first `rows` rows of the path it accepted of its
// step (`retained_rows`, the row mask its acceptance wrote, metal/abi/
// VerifyTree.h), the one its next step folds when the lane retained exactly
// those, of one value head of one layer: those rows of the step's tape folded
// into the state before them (the cell the step wrote, `state`), and the
// convolution rows they leave, as the next step's prologue carries them, in
// `fold`, a cached state's cell: the rows at the lane cell's offsets, the
// recurrent state as the codes ops::StateCodec makes of it as the lane's
// cell would store it (the codec's arithmetic, common/state_codec.h, on the
// values the scan's lanes hold), or as the lane's cell would hold it with
// Exact (--cached-states exact). Nothing when the path holds fewer rows.
// Grid {value heads, layers}.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint RowsInFlight, class State, bool Exact = false>
inline void gdn_fold_phase(device const uchar *state, device uchar *fold,
                           device uchar *tape, device const uint *retained_rows,
                           constant GDNFoldParams &params, uint2 group,
                           uint lane, uint simd_group,
                           threadgroup GdnPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> &pending) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  constexpr uint Batches = HeadDim / kDecodeSimdgroups;
  const uint rows = params.rows, path = retained_rows[0];
  if (uint(popcount(path)) < rows)
    return;
  const uint value_head = group.x, layer = group.y;
  const GdnTape step = gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(
      tape, params.step_tape +
                ulong(layer) * gdn_tape_layer_bytes(ConvDim, KvWidth, ValueHeads));
  for (uint token = simd_group; token < rows; token += kDecodeSimdgroups)
    gdn_load_pending<KeyHeads, ValueHeads, HeadDim, SPLASH_TARGET_VERIFY_ROWS>(
        step, pending, token, splash_path_row(path, token), value_head, lane);
  // The head's v channels, and its key head's q and k channels from the first
  // of the key head's value heads.
  if (simd_group < SPLASH_GDN_CONVOLUTION_TAPS - 1) {
    const GdnConvHistory history = gdn_conv_history(
        reinterpret_cast<device const bfloat *>(state + ulong(layer) * params.conv_layer_bytes), step.inputs,
        ConvDim, ConvDim, rows, path);
    device bfloat *carried =
        reinterpret_cast<device bfloat *>(fold + ulong(layer) * params.conv_layer_bytes) +
        simd_group * ConvDim;
    const uint q_channel = value_head / HeadsPerKey * HeadDim + lane;
    const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
    for (uint g = 0; g < HeadDim / 32; ++g) {
      carried[v_channel + 32 * g] = history.at(simd_group, v_channel + 32 * g);
      if (value_head % HeadsPerKey == 0) {
        carried[q_channel + 32 * g] = history.at(simd_group, q_channel + 32 * g);
        carried[KeyWidth + q_channel + 32 * g] =
            history.at(simd_group, KeyWidth + q_channel + 32 * g);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const State *state_in = reinterpret_cast<device const State *>(
      state + params.convolution_state_bytes + ulong(layer) * params.recurrent_layer_bytes);
  device char *codes = reinterpret_cast<device char *>(fold + params.convolution_state_bytes +
                                                       ulong(layer) * params.codes_layer_bytes);
  device bfloat *scales =
      reinterpret_cast<device bfloat *>(codes + state_codec_scales_offset(ValueHeads * HeadDim, HeadDim));
  const auto base = [&](uint value_dim) {
    return (ulong(value_head) * HeadDim + value_dim) * HeadDim + lane * 4;
  };
  for (uint batch = 0; batch < Batches; batch += RowsInFlight) {
    uint value_dim[RowsInFlight];
    float values[RowsInFlight][4];
    for (uint r = 0; r < RowsInFlight; ++r) {
      value_dim[r] = (batch + r) * kDecodeSimdgroups + simd_group;
      for (uint i = 0; i < 4; ++i)
        values[r][i] = float(state_in[base(value_dim[r]) + i]);
    }
    gdn_fold_rows<HeadDim, SPLASH_TARGET_VERIFY_ROWS, RowsInFlight>(values, pending, rows, value_dim, lane);
    for (uint r = 0; r < RowsInFlight; ++r)
      if (Exact)
        *reinterpret_cast<device vec<State, 4> *>(reinterpret_cast<device State *>(codes) + base(value_dim[r])) =
            vec<State, 4>(float4(values[r][0], values[r][1], values[r][2], values[r][3]));
      else
        state_code_quad<State>(values[r], codes + base(value_dim[r]),
                               scales + base(value_dim[r]) / SPLASH_STATE_CODEC_BLOCK, lane);
  }
}

// Apple7/8 fold phase: matches gdn_decode_scan_apple7's 8-lane float4 pending
// fold bit for bit, leaving gdn_fold_phase untouched for Apple9+.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, class State, bool Exact = false>
inline void gdn_fold_phase_apple7(device const uchar *state, device uchar *fold,
                                  device uchar *tape, device const uint *retained_rows,
                                  constant GDNFoldParams &params, uint2 group,
                                  uint lane, uint simd_group,
                                  threadgroup GdnPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> &pending) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  const uint rows = params.rows, path = retained_rows[0];
  if (uint(popcount(path)) < rows)
    return;
  const uint value_head = group.x, layer = group.y;
  const GdnTape step = gdn_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(
      tape, params.step_tape +
                ulong(layer) * gdn_tape_layer_bytes(ConvDim, KvWidth, ValueHeads));
  for (uint token = simd_group; token < rows; token += kDecodeSimdgroups)
    gdn_load_pending<KeyHeads, ValueHeads, HeadDim, SPLASH_TARGET_VERIFY_ROWS>(
        step, pending, token, splash_path_row(path, token), value_head, lane);
  if (simd_group < SPLASH_GDN_CONVOLUTION_TAPS - 1) {
    const GdnConvHistory history = gdn_conv_history(
        reinterpret_cast<device const bfloat *>(state + ulong(layer) * params.conv_layer_bytes), step.inputs,
        ConvDim, ConvDim, rows, path);
    device bfloat *carried =
        reinterpret_cast<device bfloat *>(fold + ulong(layer) * params.conv_layer_bytes) +
        simd_group * ConvDim;
    const uint q_channel = value_head / HeadsPerKey * HeadDim + lane;
    const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
    for (uint g = 0; g < HeadDim / 32; ++g) {
      carried[v_channel + 32 * g] = history.at(simd_group, v_channel + 32 * g);
      if (value_head % HeadsPerKey == 0) {
        carried[q_channel + 32 * g] = history.at(simd_group, q_channel + 32 * g);
        carried[KeyWidth + q_channel + 32 * g] =
            history.at(simd_group, KeyWidth + q_channel + 32 * g);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const State *state_in = reinterpret_cast<device const State *>(
      state + params.convolution_state_bytes + ulong(layer) * params.recurrent_layer_bytes);
  device char *codes = reinterpret_cast<device char *>(fold + params.convolution_state_bytes +
                                                       ulong(layer) * params.codes_layer_bytes);
  device bfloat *scales =
      reinterpret_cast<device bfloat *>(codes + state_codec_scales_offset(ValueHeads * HeadDim, HeadDim));
  constexpr uint RowsPerSg = 4;
  constexpr uint RowStride = kDecodeSimdgroups * RowsPerSg;
  constexpr uint Passes = HeadDim / RowStride;
  const uint r_sg = lane >> 3;
  const uint r_lane = lane & 7u;
  const uint col_base = r_lane * 16u;
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint value_dim = pass * RowStride + simd_group * RowsPerSg + r_sg;
    const ulong row_offset = (ulong(value_head) * HeadDim + value_dim) * HeadDim + col_base;
    float4 values[4];
#pragma unroll
    for (uint c = 0; c < 4; ++c)
      values[c] = float4(*reinterpret_cast<device const vec<State, 4> *>(state_in + row_offset + c * 4));
    gdn_fold_rows_apple7<HeadDim, SPLASH_TARGET_VERIFY_ROWS>(values, pending, rows, value_dim, col_base);
    if (Exact) {
#pragma unroll
      for (uint c = 0; c < 4; ++c)
        *reinterpret_cast<device vec<State, 4> *>(reinterpret_cast<device State *>(codes) + row_offset + c * 4) =
            vec<State, 4>(values[c]);
    } else {
      float4 stored[4];
      uint amax = 0;
#pragma unroll
      for (uint c = 0; c < 4; ++c) {
        stored[c] = float4(vec<State, 4>(values[c]));
#pragma unroll
        for (uint i = 0; i < 4; ++i)
          amax = max(amax, state_codec_magnitude(stored[c][i]));
      }
      amax = max(amax, simd_shuffle_xor(amax, 1u));
      const bfloat block = state_codec_scale(amax);
      const float wide = float(block);
#pragma unroll
      for (uint c = 0; c < 4; ++c) {
        *reinterpret_cast<device char4 *>(codes + row_offset + c * 4) = char4(
            state_code(stored[c][0], wide), state_code(stored[c][1], wide),
            state_code(stored[c][2], wide), state_code(stored[c][3], wide));
      }
      if ((r_lane & 1u) == 0)
        scales[row_offset / SPLASH_STATE_CODEC_BLOCK] = block;
    }
  }
}

// Two rows overlap reductions and arithmetic without the register cost of
// four (gdn_rows_in_flight; Apple7/8 run four); each entry of eight
// simdgroups (gdn_sg16.metal: of sixteen).
#define GDN_DECODE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_STATES(GDN_DECODE_KERNEL, Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, 8, W)
#define GDN_DECODE_TABLE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Layout, W) \
  GDN_DECODE_STATES(GDN_DECODE_TABLE_KERNEL, Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, 8, Layout, W)
GDN_DECODE_SHAPES(GDN_DECODE_ENTRY, GDN_DECODE_TABLE_ENTRY)
// Table16F and plain _apple7 entries: 8-lane float4 scan for Apple7/8.
#define GDN_DECODE_APPLE7_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_STATES(GDN_DECODE_APPLE7_KERNEL, Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, 8, W)
GDN_DECODE_APPLE7_ENTRY(verify_gdn_fused_apple7, 16, 48, 128, 10240, 16640, bfloat)
GDN_DECODE_APPLE7_ENTRY(verify_gdn_fused_apple7_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_DECODE_APPLE7_ENTRY(verify_gdn_fused_apple7_f32, 16, 48, 128, 10240, 16640, float)
GDN_DECODE_APPLE7_ENTRY(verify_gdn_fused_apple7_vh32_f32, 16, 32, 128, 8192, 12544, float)
GDN_DECODE_APPLE7_ENTRY(verify_gdn_fused_apple7_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_DECODE_APPLE7_ENTRY(verify_gdn_fused_apple7_vh64_f32, 16, 64, 128, 12288, 20736, float)
GDN_DECODE_APPLE7_ENTRY(verify_gdn_fused_apple7_p16512_f32, 16, 48, 128, 10240, 16512, float)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16f, 16, 48, 128, 10240, 16640, gguf_sg::Table16F, bfloat)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16f_vh32, 16, 32, 128, 8192, 12544, gguf_sg::Table16F, bfloat)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16f_f32, 16, 48, 128, 10240, 16640, gguf_sg::Table16F, float)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16f_vh32_f32, 16, 32, 128, 8192, 12544, gguf_sg::Table16F, float)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16f_vh64, 16, 64, 128, 12288, 20736, gguf_sg::Table16F, bfloat)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16f_vh64_f32, 16, 64, 128, 12288, 20736, gguf_sg::Table16F, float)
GDN_DECODE_TABLE_ENTRY(verify_gdn_fused_table16f_p16512_f32, 16, 48, 128, 10240, 16512, gguf_sg::Table16F, float)

// The fold of a step's rows alone (GDN::addFold), over an fp32 state and, as
// Name_bf16_state, a bf16 one. It reads no packed rows, so shapes of one head
// layout share it.
#define GDN_FOLD_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, State, Exact) \
  kernel void Name(device const uchar *state [[buffer(0)]], device uchar *fold [[buffer(1)]], \
      device uchar *tape [[buffer(2)]], device const uint *retained_rows [[buffer(3)]], \
      constant GDNFoldParams &params [[buffer(4)]], GDN_DECODE_THREADS) { \
    threadgroup GdnPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> pending; \
    gdn_fold_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, 2, State, Exact>( \
        state, fold, tape, retained_rows, params, group, lane, simd_group, pending); \
  }
#define GDN_FOLD_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, Exact) \
  GDN_FOLD_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, float, Exact) \
  GDN_FOLD_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, bfloat, Exact)

GDN_FOLD_ENTRY(verify_gdn_fold, 16, 48, 128, 10240, false)
GDN_FOLD_ENTRY(verify_gdn_fold_vh32, 16, 32, 128, 8192, false)
GDN_FOLD_ENTRY(verify_gdn_fold_vh64, 16, 64, 128, 12288, false)
// A cached state in the running format (--cached-states exact).
GDN_FOLD_ENTRY(verify_gdn_fold_exact, 16, 48, 128, 10240, true)
GDN_FOLD_ENTRY(verify_gdn_fold_exact_vh32, 16, 32, 128, 8192, true)
GDN_FOLD_ENTRY(verify_gdn_fold_exact_vh64, 16, 64, 128, 12288, true)
#define GDN_FOLD_APPLE7_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, State, Exact) \
  kernel void Name(device const uchar *state [[buffer(0)]], device uchar *fold [[buffer(1)]], \
      device uchar *tape [[buffer(2)]], device const uint *retained_rows [[buffer(3)]], \
      constant GDNFoldParams &params [[buffer(4)]], GDN_DECODE_THREADS) { \
    alignas(16) threadgroup GdnPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> pending; \
    gdn_fold_phase_apple7<KeyHeads, ValueHeads, HeadDim, ConvDim, State, Exact>( \
        state, fold, tape, retained_rows, params, group, lane, simd_group, pending); \
  }
#define GDN_FOLD_APPLE7_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, Exact) \
  GDN_FOLD_APPLE7_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, float, Exact) \
  GDN_FOLD_APPLE7_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, bfloat, Exact)
GDN_FOLD_APPLE7_ENTRY(verify_gdn_fold_apple7, 16, 48, 128, 10240, false)
GDN_FOLD_APPLE7_ENTRY(verify_gdn_fold_apple7_vh32, 16, 32, 128, 8192, false)
GDN_FOLD_APPLE7_ENTRY(verify_gdn_fold_apple7_vh64, 16, 64, 128, 12288, false)
GDN_FOLD_APPLE7_ENTRY(verify_gdn_fold_exact_apple7, 16, 48, 128, 10240, true)
GDN_FOLD_APPLE7_ENTRY(verify_gdn_fold_exact_apple7_vh32, 16, 32, 128, 8192, true)
GDN_FOLD_APPLE7_ENTRY(verify_gdn_fold_exact_apple7_vh64, 16, 64, 128, 12288, true)
#undef GDN_FOLD_APPLE7_ENTRY
#undef GDN_FOLD_APPLE7_KERNEL
#undef GDN_FOLD_ENTRY
#undef GDN_FOLD_KERNEL
#undef GDN_DECODE_APPLE7_ENTRY
#undef GDN_DECODE_APPLE7_KERNEL
#undef GDN_DECODE_ENTRY
#undef GDN_DECODE_TABLE_ENTRY
#undef GDN_DECODE_SHAPES
#undef GDN_DECODE_STATES
#undef GDN_DECODE_KERNEL
#undef GDN_DECODE_TABLE_KERNEL
#undef GDN_DECODE_BODY
#undef GDN_DECODE_THREADS
#undef GDN_DECODE_BUFFERS
