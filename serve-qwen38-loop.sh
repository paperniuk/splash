#!/bin/bash
# Qwen3.8-Flash-Next on the source build (~/src/splash), with
# sliderforthewin's merged loop adapter (incoai/splash#921, merged 3be731fe),
# T=2 over layers 16-31, DFlash2 draft, at the model's native 256K window.
#
# The loop is a forward-pass structure, not a decode trick: prefill runs the
# same 64 layer applications and writes the second pass's K/V, so it can only
# be on or off for the whole model. SPLASH_LOOP=0 serves the stock model
# (--loop-adapter is left out) for long-prompt and agent traffic; the default
# is on, for reasoning.
#   loop T=2  decode 24.5 tok/s  prefill 232 tok/s  560 KiB KV/page
#   stock T=1 decode 37.2 tok/s  prefill 340 tok/s  416 KiB KV/page
#
# Adapter: sliderforthewin/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors
# (281 MB, alesha_v3 schema: workspace entry, 16 core mixers, per-pass LoRAs,
# 8 coda LoRAs and DFlash bridges) -- the file form of --loop-adapter, which
# #921's loader reads. The folder form still selects the Qwen4-35B-A3B
# mlx sidecar (model::withLoopAdapter, rms_match or mul_ref_rms).
#
# Draft: the looped v3 DFlash2 (trained on the adapter's final-pass T=2 hidden
# states, 61% acceptance against the looped target, 49% for the standard
# incoai draft). Decode and prefill measured equal in wall clock to the
# standard draft: this box is bound by per-layer GPU work at batch 1, so
# acceptance buys no tokens per second. The standard draft is one flag away
# (--draft-model /Users/pc/models/Qwen3.8-Flash-Next-DFlash2).
#
# Memory, measured on this M1 Max (64 GB, 59 GB wired limit): 48G is the
# fastest plan that keeps ~20% of RAM free. 52G grows the expert store from
# 64% to 72% of 24,576 experts and changes nothing (23.1 vs 23.8 tok/s at
# 256K) while adding ~2 GB of swap; 46G is within noise of 48G with 24% free.
# At 256K the planner keeps 147,441 tokens of KV resident (~9.3 GB) and spills
# the rest to the 24G SSD cache, compressed with the q4 cold-KV codec (~4x
# less disk than raw for a full-window request).
#
# Measured (256K window, loop T=2, v3 draft): decode 24-29 tok/s short-prompt,
# prefill 196-236 tok/s, needles at 63K and 119K tokens exact; 2/4 concurrent
# requests give 37/49 tok/s aggregate. Decode is 99.7% GPU-busy (42.4 ms/token)
# at 26-30 W, so expert reads, residency (52G), deeper read-ahead (16 readers),
# drafter choice and dispatch fusion (LoRA A.B, -186 launches) all measured
# within +-2%; the wall is per-layer GPU work at batch 1. --prefill-mode full
# measured +3% prefill (noise) and drops the 2 s command-buffer bound.
#
# SPLASH_LOOP=0 serves without the adapter; SPLASH_HOST / SPLASH_PORT /
# SPLASH_API_KEY override bind, port and key (default port 8082: :8080 is
# omp's implicit llama.cpp discovery port, and the tuned sushi server's). extra arguments pass through to
# `splash serve`.
#
# Usage: ./serve-qwen38-loop.sh [extra splash flags...]
set -e
ROOT=/Users/pc/src/splash
PY="$ROOT/.venv/bin/python"
MODEL=/Users/pc/models/Qwen3.8-Flash-Next-UD-Q3_K_XL/UD-Q3_K_XL
DRAFT=/Users/pc/models/Qwen3.8-Flash-Next-Looped-T2-DFlash2-v3-Universal
LOOP=/Users/pc/models/Qwen3.8-Flash-Next-loop-merged/ckpt_final.safetensors
LOOP_FLAGS=()
if [ "${SPLASH_LOOP:-1}" = "1" ]; then
  LOOP_FLAGS=(--loop-adapter "$LOOP" --loop-passes 2 --loop-cd-omega 0)
fi

cd "$ROOT"
exec "$PY" -u install/launcher.py serve \
  --model unsloth/Qwen3.8-Flash-Next-GGUF --model-dir "$MODEL" \
  --draft-model "$DRAFT" \
  "${LOOP_FLAGS[@]}" \
  --language-only --no-webui \
  --host "${SPLASH_HOST:-127.0.0.1}" --port "${SPLASH_PORT:-8082}" \
  ${SPLASH_API_KEY:+--api-key "$SPLASH_API_KEY"} \
  --max-memory 48G --max-context 262144 \
  --kv-format int8 --state-format fp32 --activations bf16 \
  --ple-memory auto --max-cache-disk 24G --kv-cold-codec q4 \
  --sampling-default temperature=0.7 --sampling-default top_p=0.95 \
  "$@"
