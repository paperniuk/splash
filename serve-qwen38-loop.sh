#!/bin/bash
# Qwen3.8-Flash-Next on the source build (~/src/splash, branch m1-loop) with
# sliderforthewin's merged loop adapter (incoai/splash#921, merged 3be731fe),
# T=2 over layers 16-31, DFlash2 draft, at the model's native 256K window.
#
# Adapter: sliderforthewin/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors
# (281 MB, alesha_v3 schema: workspace entry, 16 core mixers, per-pass LoRAs,
# 8 coda LoRAs and DFlash bridges) -- the file form of --loop-adapter, which
# #921's loader reads. The folder form still selects the Qwen4-35B-A3B
# mlx sidecar (model::withLoopAdapter, rms_match or mul_ref_rms).
#
# Draft: the looped v3 DFlash2 (trained on the adapter's final-pass T=2 hidden
# states, 61% acceptance against the looped target, 49% for the standard
# incoai draft). Decode and prefill measured equal in wall clock: this box is
# bound by routed-expert SSD reads, so acceptance buys no tokens per second.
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
# prefill 196-236 tok/s, needles at 63K and 119K tokens exact. The drafter has
# no tuning knob in the engine: --draft-model and --verify-rows are the whole
# surface. --prefill-mode full measured +3% prefill (noise) and drops the 2 s
# command-buffer bound that protects long prefill from display-stall aborts.
#
# SPLASH_HOST / SPLASH_PORT / SPLASH_API_KEY override bind, port and key;
# extra arguments pass through to `splash serve`.
#
# Usage: ./serve-qwen38-loop.sh [extra splash flags...]
set -e
ROOT=/Users/pc/src/splash
PY="$ROOT/.venv/bin/python"
MODEL=/Users/pc/models/Qwen3.8-Flash-Next-UD-Q3_K_XL/UD-Q3_K_XL
DRAFT=/Users/pc/models/Qwen3.8-Flash-Next-Looped-T2-DFlash2-v3-Universal
LOOP=/Users/pc/models/Qwen3.8-Flash-Next-loop-merged/ckpt_final.safetensors

cd "$ROOT"
exec "$PY" -u install/launcher.py serve \
  --model unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q3_K_XL --model-dir "$MODEL" \
  --draft-model "$DRAFT" \
  --loop-adapter "$LOOP" --loop-passes 2 --loop-cd-omega 0 \
  --language-only --no-webui \
  --host "${SPLASH_HOST:-127.0.0.1}" --port "${SPLASH_PORT:-8080}" \
  ${SPLASH_API_KEY:+--api-key "$SPLASH_API_KEY"} \
  --max-memory 48G --max-context 262144 \
  --kv-format int8 --state-format fp32 --activations bf16 \
  --ple-memory auto --max-cache-disk 24G --kv-cold-codec q4 \
  --sampling-default temperature=0.7 --sampling-default top_p=0.95 \
  "$@"
