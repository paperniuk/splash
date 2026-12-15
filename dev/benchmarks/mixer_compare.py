"""Measure mixer projection errors and KL(GPU || mixer) on cold text prompts.

Run ``python -m dev.benchmarks.mixer_compare MODEL_ROOT OUTPUT`` after building
build/engine-tests/backend-benchmark. The native mixer scenario compares the
loaded weights on identical synthetic bf16 inputs. Each logits run scores the
next token after each prefix of each file over the full vocabulary. An active
mixer must complete at least one offload per prompt in the second run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

from dev.benchmarks.logit_compare import compare

ROOT = Path(__file__).resolve().parents[2]
TEXTS = [ROOT / "docs" / name for name in ("models.md", "server.md", "internals.md")]


def prompts(model: Path, output: Path, texts: list[Path], prefixes: list[int]):
    tokenizer = Tokenizer.from_file(str(model / "tokenizer" / "tokenizer.json"))
    with (output / "sequences.txt").open("w") as sequences:
        for text in texts:
            ids = tokenizer.encode(text.read_text(), add_special_tokens=False).ids
            if len(ids) <= max(prefixes):
                raise ValueError(f"{text} has no token after prefix {max(prefixes)}")
            print(*ids[: max(prefixes) + 1], file=sequences)
    with (output / "records.txt").open("w") as records:
        for length in prefixes:
            for index in range(len(texts)):
                print(index, length, file=records)


def score(model: Path, source: Path, output: Path, mixer: bool) -> dict:
    result = subprocess.run(
        [
            ROOT / "build/engine-tests/backend-benchmark",
            ROOT / "build/splash.metallib",
            model,
            "--scenario",
            "mixer,logits" if mixer else "logits",
            "--logits-from",
            source,
            "--logits",
            output,
        ],
        env=dict(os.environ, SPLASH_ANE_MIXER=str(int(mixer))),
        stdout=subprocess.PIPE,
        check=True,
    )
    (output / "benchmark.json").write_bytes(result.stdout)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--texts", nargs="+", type=Path, default=TEXTS)
    parser.add_argument("--prefixes", nargs="+", type=int, default=[3072, 4608])
    args = parser.parse_args()
    if min(args.prefixes) <= 0 or len(set(args.prefixes)) != len(args.prefixes):
        parser.error("--prefixes must be distinct positive lengths")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    prompts(args.model, root, args.texts, args.prefixes)
    gpu = score(args.model, root, root / "gpu", False)
    mixed = score(args.model, root, root / "mixer", True)
    if gpu["build_id"] != mixed["build_id"] or gpu["identity"] != mixed["identity"]:
        raise RuntimeError("build, model or device changed between runs")
    if gpu["ane_mixer_bytes"] or not mixed["ane_mixer_bytes"]:
        raise RuntimeError("expected only the candidate to reserve mixer memory")
    logits = compare(root / "gpu", root / "mixer")
    if logits["records"] != len(args.prefixes) * len(args.texts):
        raise ValueError("the scored prefixes must be distinct")
    report = {"projections": mixed["mixer"], "logits": logits}
    summary = json.dumps(report, indent=2, allow_nan=False)
    (root / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
