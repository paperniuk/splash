# Splash for M1 and M2 Macs

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/paperniuk/splash)](https://github.com/paperniuk/splash/releases/latest)
[![Stars](https://img.shields.io/github/stars/paperniuk/splash)](#star-history)

An unofficial port of [Inco's Splash](https://github.com/incoai/splash) to
Macs with an M1 or M2 chip. Splash is a local inference engine that serves
Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next, Flint,
Inkling-2-Mini, Ternary Bonsai 2.5, Muse Glimmer 1.5 30B and Mistral 5 Nano to
coding agents and to any OpenAI or Anthropic compatible client. Official Splash needs an M3 or
newer; this fork runs the same engine, version 1.9.3, on M1 and M2.

**On an M3 or newer, use official Splash:** `brew install incoai/tap/splash`.
Nothing here is faster there.

Project page with the download, benchmarks and FAQ:
**[paperniuk.com/splash-m1](https://paperniuk.com/splash-m1/)**.

The engine, the models and the draft models are Inco's work. What this fork
adds:

- **It starts on M1/M2.** Upstream refuses GPUs older than the M3 family.
- **Metal kernels written for these GPUs.** Upstream's kernels use Apple's
  matrix library, which runs far below these GPUs' simdgroup matrix rate and
  hangs the GPU on some GGUF shapes. The kernels here cover the MLX 4-bit
  checkpoints, GGUF files, attention, the vision encoder and Flash-Next's
  own kernels.
- **Neural Engine prefill on M1/M2.** The dense 27B splits each FFN layer of
  long prompts between the GPU and the Neural Engine, about 1.5x faster
  prefill on an M1 Max.
- **Long prompts in short GPU commands.** macOS aborts a GPU command that
  holds the GPU for too long, and on M1/M2 a full prefill chunk does. Prefill
  is split, so agent sessions do not end with an engine failure. See
  [Long prompts](#long-prompts).
- **A prebuilt release.** One line installs it, with no Xcode, Homebrew or pip.

Measured on an M1 Max with 64 GB. M1 Pro, M1 Ultra and M2 run the same code,
and owners of an M1 Ultra and an M2 Max have reported it working.

## Install

Needs macOS 26.4 or later.

```bash
curl -fsSL https://github.com/paperniuk/splash/releases/latest/download/install-m1.sh | sh
splash-m1 serve --model mlx-community/Qwen3.8-27B-4bit
```

This installs the command `splash-m1` and leaves an official `splash` alone.
The first run downloads the model and its draft and prepares the weights;
later starts reuse them. Once it prints `Ready`, open
<http://127.0.0.1:8000>, or start an installed agent from another terminal:

```bash
splash-m1 opencode    # or: splash-m1 claude / codex / hermes / pi
```

Running the same `curl` line again upgrades. Models live in the Hugging Face
cache and survive upgrades.

Prefer a window to a terminal? Each release also has `Splash-<version>.dmg`,
upstream's desktop app with the M1/M2 engine inside. It is not notarized:
open Splash.app once, then allow it in System Settings, Privacy & Security,
with Open Anyway. It does not update itself; new versions come from the releases page.

### Uninstall

```bash
curl -fsSL https://github.com/paperniuk/splash/releases/latest/download/uninstall-m1.sh | sh
```

This stops a running `splash-m1` and removes the `splash-m1` command, every
installed version under `~/Library/Application Support/Splash-M1`, and
Splash.app if it is the M1/M2 build. An official `splash` and its app are
left alone. Chats, calibration and caches in
`~/Library/Application Support/Splash` stay unless you add `--data`
(`... | sh -s -- --data`), since an official Splash uses them too; `--dry-run`
only lists what would go. Model weights stay in the Hugging Face cache
(`~/.cache/huggingface/hub`); delete a model's `models--<org>--<name>` folder
there to free its space.

## Which model for your Mac

| Memory | Model | `--model` | Weights |
|---|---|---|---|
| 36 GB or more | Qwen4-35B-A3B, MoE, fastest, 1M context, reads images | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | 23 GB |
| 64 GB | Qwen3.8-Flash-Next, MoE | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0` | 66 GB |
| 64 GB | Mistral 5 Nano, MoE, reads images ([run by users](https://github.com/paperniuk/splash/pull/217)) | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS` | 42 GB |
| 64 GB | Flint | `unsloth/flint-GGUF:UD-Q4_K_XL` | 25 GB |
| 36 GB or more | Qwen3.8-27B, dense | `mlx-community/Qwen3.8-27B-4bit` | 15 GB |
| 36 GB or more | Qwen3.6-35B-A3B, MoE | `mlx-community/Qwen3.6-35B-A3B-4bit` | 20 GB |
| 36 GB or more | Inkling-2-Mini, MoE, reads images | `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` | 17 GB |
| 32 GB or more | Muse Glimmer 1.5 30B, reads images and video | `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` | 16 GB |
| 36 GB or more | Qwen3.8-27B as GGUF, other quants | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` | 17 GB |
| 24 GB | a smaller GGUF quant | `unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS` | |
| 16 GB | Ternary Bonsai 2, a 27B in 7 GB | `prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0` | 7 GB |

The old `incoai/...-Splash` packages no longer load since Splash 1.3; serve
the MLX checkpoint of the same model instead.

Everything here but Mistral 5 Nano was measured on a 64 GB Mac. On 32 GB, Muse Glimmer was run
with `--language-only` ([by a user, on an M2 Max](https://github.com/paperniuk/splash/pull/192)).
The memory column for the 27B and 35B rows is upstream's requirement. Qwen4-35B-A3B keeps its 11 GB per-layer
embedding table on the SSD and runs in about 27 GB; on a 32 GB M1 Pro with
`iogpu.wired_limit_mb=28000`, UD-IQ4_XS on 1.8.2-m1.1
[ran at 95 to 101 tok/s on short prompts and 43 to 56 tok/s at 58K to 90K tokens](https://github.com/paperniuk/splash/issues/189).
1.7.7-m1.1 fixes decode that slowed several times over on 32 GB Macs under
memory pressure ([#128](https://github.com/paperniuk/splash/issues/128)).
Flash-Next fits a 64 GB Mac because
its 27 GB per-layer embedding table stays on the SSD and is read as needed;
the experts stay in memory. Bonsai was run with memory capped to
11 GB, where it starts with a 28K context; a stock 16 GB Mac gives the GPU
about 10.7 GB, slightly too little, so raise the limit first:

```bash
sudo sysctl iogpu.wired_limit_mb=12288   # resets at reboot
splash-m1 serve --model prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0 --language-only
```

`--language-only` skips vision and saves its memory. Reports from 16, 24 and
32 GB Macs are welcome.

## Speed on an M1 Max

M1 Max, 32-core GPU, 64 GB, release 1.9.3-m1 unless noted below, temperature 0,
up to 400 tokens on a short prompt. Decode in tok/s, one request / two at once:

| Model | 1 request | 2 requests |
|---|---:|---:|
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | 155 | 210 |
| `mlx-community/Qwen4-35B-A3B-4bit` | 134 | 191 |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0` | 96 | 113 |
| `unsloth/flint-GGUF:UD-Q4_K_XL` | 77 | 94 |
| `mlx-community/Qwen3.8-27B-4bit` | 61 | 72 |
| `unsloth/Qwen3.8-27B-GGUF:UD-Q5_K_M` | 55 | 67 |
| `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` | 78 | 105 |
| `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` | 53 | 64 |

Prose is slower than code because the draft model guesses fewer tokens, and the
numbers move by several percent with the text of the answer. On 20 other
prompts both Qwen4 builds wrote at about 125 tok/s.
Flint was measured on 1.5.0-m1 with its fork pull request and the 27B MLX on
1.7.0-m1. The first token of a cold 20K-token Qwen4 prompt takes about 18 s.
`--kv-format nvfp4` (4-bit KV) holds about 71% more Qwen4
tokens in the same memory and decodes at the same speed on M1.
`--gpu-share 60` limits GPU use and decodes Qwen4 at about half the speed.
Since 1.7.7, Qwen4-35B-A3B and Flash-Next
keep their state at the end of a reply, so an agent's next turn does not
read the reply again.
Flash-Next ran with `--weights auto`, which stores its 16-bit projections as
Q8_0; without it they stay as the file stores them, and 1.7.4-m1
decoded 74 / 90 tok/s. Inkling-2-Mini reasons even with reasoning
off, so give it room in `max_tokens`. With four requests at once the 27B MLX
decodes 80 tok/s in total.

The 27B reads a cold 16K prompt at about 225 tok/s with the Neural Engine.
In a replayed agent session that grows to 128K of context, prompt reading
averaged 175 tok/s up to 32K, 119 at 64K, 91 at 96K and 73 at 128K, and
decode 25, 26, 21 and 17 tok/s. Splash keeps the prompt in a prefix cache,
so an agent's next turn reads only what is new while that cache is kept.

On an M2 Max, [a user measured](https://github.com/paperniuk/splash/issues/5)
the same kind of session at about 204 tok/s of prompt reading up to 32K and 79 at
128K.

Method and the other numbers are in the
[release notes](https://github.com/paperniuk/splash/releases).

## Flags that behave differently on M1/M2

Upstream's README describes every flag. These matter more here.

### Long prompts

`--prefill-mode bounded` is the default: every GPU command buffer of a
prefill stays within 2 seconds (`--prefill-bound-ms`). When a command holds
the GPU for too long while the display needs it, macOS aborts it
(`ImpactingInteractivity`) and the engine restarts with the bound halved,
down to 500 ms.

Do not pass `--prefill-mode full` on M1/M2. It restores upstream's behaviour,
which is what gets aborted. Keep `--prefill-bound-scope` at its default,
`buffer`: `command` bounds whole commands instead, and on an M2 Max
`buffer` read prompts 9 to 36% faster. The engine switches to `command` by
itself after an abort, only when it has to.

### Neural Engine

The dense 27B prefills with the Neural Engine by default. The first start
measures it against the GPU and remembers the split; MoE models run their
prefill on the GPU only, as upstream. `--disable-ane` keeps everything on
the GPU.

Since 1.7.0-m1 the first start also times prefill as a pair of chunks, the
Neural Engine on one while the GPU runs the other, and uses it for prompts
of 769 tokens and more: about 15% faster on a 16K prompt on an M1 Max. This
first start takes about 5 minutes on the 27B; later starts reuse the result.
`--ane-ffn-share` still sets a share by hand.

### `--kv-format bf16`

Keep the default INT8 cache unless you are comparing quality. BF16 takes
twice the memory, and in a 128K agent session on an M1 Max it read prompts
2 to 4% slower and decoded up to 8% slower.

## LoRA adapters

```bash
splash-m1 serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --lora /path/to/adapter
```

The folder holds a PEFT adapter: `adapter_config.json` and
`adapter_model.safetensors`, trained for the same model. The base weights are
not changed. On an M1 Max, a rank-16 adapter over the attention and
feed-forward layers cost 16 to 18% of the decode speed on Qwen4-35B-A3B and
6 to 11% on Qwen3.8-27B. On the 27B, an adapter that changes the feed-forward
layers also keeps long prompts off the Neural Engine, so they are read more
slowly. Inkling-2-Mini takes a GGUF attention adapter instead, set up by hand
as in the [1.8.0-m1.1 notes](https://github.com/paperniuk/splash/releases/tag/1.8.0-m1.1). [Supported layers](https://github.com/paperniuk/splash/blob/apple7-m1-1.9.3/docs/models.md#lora-adapters).

## API and settings

The API is upstream's: OpenAI Chat Completions, OpenAI Responses and
Anthropic Messages on `127.0.0.1:8000`, with streaming, tool calls, images
and PDFs. `splash-m1 serve --help` lists the options. For the rest, read
[the README of the 1.9.3 branch](https://github.com/paperniuk/splash/blob/apple7-m1-1.9.3/README.md)
with `splash-m1` in place of `splash`. Since 1.4, `--max-context` can go past
a model's native window with YaRN (`--yarn-factor`).

Reasoning is turned off per request with `"reasoning_effort": "none"`.

## Build from source

Needs Xcode with the Metal Toolchain.

```bash
git clone -b apple7-m1-1.9.3 https://github.com/paperniuk/splash.git
cd splash
make -j4
./splash serve --model mlx-community/Qwen3.8-27B-4bit
```

Branch `apple7-m1-1.9.3` is upstream 1.9.3 plus the M1/M2 commits. `main`
follows upstream and does not run on M1/M2.

## Status

- Stable: [1.9.3-m1](https://github.com/paperniuk/splash/releases/latest),
  upstream 1.9.3 plus the M1/M2 work. New in 1.9.3-m1: Mistral 5 Nano runs,
  text and images (#217 by @CarloArpini). Qwen4, Flash-Next and Inkling-2-Mini
  take 4 to 6% less time a step with one request (#214 by @joelwebb), and MoE
  files in IQ3, IQ2, MXFP4 and IQ4_XS run faster (#217, #219 by @sady4850).
- New in 1.9.2-m1.1: Inkling-2-Mini reads
  a 120K prompt in 260 s instead of 303 (#211, #212 by @tristanazote-star),
  Qwen4 reads prompts about 4% faster (#206 by @CarloArpini) and Qwen4 GGUF
  writes a little faster with three or four requests at once (#208 by
  @brobert1984). `--ane-ffn-share` no longer stops the start (#210).
- New in 1.9.2-m1: Muse Glimmer 1.5 writes about 13% faster (#201 by
  @tvillaluz), Qwen4 about 7% and 11% with four requests at once (#204 by
  @CarloArpini helped), Qwen3.8-27B reads long prompts about 5% faster,
  experts in Q6_K, Q5_K and Q3_K files run faster (#203 by @brobert1984), and
  decode should no longer slow down on Macs with a lot of memory in use (#177,
  #202 by @CarloArpini).
- New in 1.9.1-m1: Muse Glimmer 1.5 30B runs (text, images, video and DFlash2
  draft), with an opt-in 4-bit KV cache (`--kv-format q4_gs32_zpf16`). Up to
  64 requests run at once (was 8); the default stays 4. The port to 1.9.0 is
  by @CarloArpini (#192).
- Known gap: I tested this release on a 64 GB M1 Max only, not on smaller
  Macs or an M2, and Muse Glimmer only with text. Mistral 5 Nano was run by
  users on M1 Max Macs with 64 GB, not by me.

Problems on M1/M2 belong in [this fork's issues](https://github.com/paperniuk/splash/issues),
not upstream's.

## Star history

![Stars of paperniuk/splash over time, with its releases marked](.github/star-history/stars.svg)

## Credits

Splash is built by [Inco](https://github.com/incoai/splash); the
[launch post](https://inco.ai/blog/splash/) explains its design. If this port
is useful to you, please star the original too. The installer is based on
npanj's `install-q8.sh`. [@ghisguth](https://github.com/ghisguth) tested
the port on an M2 Max and contributed most of its decode speedups: GGUF Q4_0,
the K-quant and MLX decode kernels and fewer decode passes.
[@sady4850](https://github.com/sady4850) contributed the faster long-context
attention and Neural Engine prefill from 128 rows,
[@wtfsayo](https://github.com/wtfsayo) the Neural Engine pair of chunks and
faster MLX 4-bit decode, [@abssoul](https://github.com/abssoul) Flint and the small MoE tiles, and
[@airiclenz](https://github.com/airiclenz) and
[@UtmostMaker](https://github.com/UtmostMaker) scheduler and upstream port work,
and [@brobert1984](https://github.com/brobert1984) found and fixed the slow
decode on 32 GB Macs.

Apache-2.0, see [LICENSE](LICENSE); the GGUF kernels include MIT-licensed
material from llama.cpp, see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
Model weights keep their own licenses.
