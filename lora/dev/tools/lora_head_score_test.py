#!/usr/bin/env python3
"""Check public judgment logits against an analytic output-head bias delta.

Runs one local server; creates temporary PEFT output-head bias fixtures only.
Base and adapted requests use the same installed model and server settings.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def request(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{path}: HTTP {error.code}: {error.read().decode()}") from error


def fixture(root, vocab, name, bias):
    folder = root / name
    folder.mkdir()
    (folder / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "target_modules": ["lm_head"],
        "r": 1, "lora_alpha": 1, "bias": "all",
    }))
    values = bytearray(vocab * 4)
    struct.pack_into("<f", values, 32 * 4, bias[0])
    struct.pack_into("<f", values, 33 * 4, bias[1])
    header = json.dumps({"base_model.model.lm_head.bias": {
        "dtype": "F32", "shape": [vocab], "data_offsets": [0, len(values)]
    }}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="built isolated LoRA source view")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    config = json.loads((args.model_path / "config.json").read_text())
    vocab = (config.get("text_config") or config)["vocab_size"]
    with tempfile.TemporaryDirectory(prefix="lora-head-score-") as temp:
        root = Path(temp)
        fixture(root, vocab, "head-bias", (8.0, -4.0))
        fixture(root, vocab, "swapped-bias", (-4.0, 8.0))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        command = [sys.executable, "-m", "server.server", str(args.model_path),
                   "--model", args.model, "--binary", str(args.binary), "--port", str(port),
                   "--max-context", "1024", "--disable-ane", "--weights", "original",
                   "--activations", "bf16", "--kv-format", "bf16", "--state-format", "fp32",
                   "--cached-states", "exact", "--prefill-mode", "full", "--verify-rows", "all",
                   "--lora-root", str(root)]
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        with (root / "server.log").open("w+") as log:
            process = subprocess.Popen(command, cwd=args.source, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + 180
                while True:
                    if process.poll() is not None or time.monotonic() > deadline:
                        log.flush()
                        raise RuntimeError("server failed to become ready:\n" + (root / "server.log").read_text())
                    try:
                        status = request(url, "/status")
                        if status.get("ready"):
                            break
                    except (OSError, urllib.error.URLError):
                        pass
                    time.sleep(0.5)
                binding = {"target_model_sha256": status["identity"]["kv"]["target_model_sha256"]}
                for name in ("head-bias", "swapped-bias"):
                    (root / name / "splash_base_binding.json").write_text(json.dumps(binding))
                body = {"id": "lifecycle", "state": {"evidence": "the sky is blue"},
                        "question": "Is the claim supported?", "options": [
                            {"id": "yes", "description": "supported"},
                            {"id": "no", "description": "not supported"}], "model": args.model,
                        "cache_salt": "head-score-proof"}
                base = request(url, "/v1/judgments", body)
                assert base["answer_token_ids"] == [32, 33], base["answer_token_ids"]
                request(url, "/v1/adapters", {"name": "head-bias", "path": "head-bias"})
                adapted = request(url, "/v1/judgments", {**body, "lora_adapter": "head-bias"})
                assert adapted["answer_token_ids"] == base["answer_token_ids"]
                assert adapted["prompt_sha256"] == base["prompt_sha256"]
                request(url, "/v1/adapters", {"name": "swapped-bias", "path": "swapped-bias"})
                swapped = request(url, "/v1/judgments", {**body, "lora_adapter": "swapped-bias"})
                assert swapped["answer_token_ids"] == base["answer_token_ids"]
                assert swapped["prompt_sha256"] == base["prompt_sha256"]
                expected = [base["option_logits"][0] + 8.0, base["option_logits"][1] - 4.0]
                actual = adapted["option_logits"]
                # The head logits and F32 biases are added in F32. One F32 ULP
                # at each expected result covers rounding; two allow another
                # F32 operation without masking either intentionally large delta.
                tolerances = [2 * 2 ** (math.floor(math.log2(abs(x))) - 23) if x else 2 ** -148 for x in expected]
                def matches(values):
                    return all(abs(a - b) <= t for a, b, t in zip(values, expected, tolerances))
                assert matches(actual), (actual, expected, tolerances)
                assert not matches(base["option_logits"]), "omitted-update control passed"
                assert not matches(swapped["option_logits"]), "swapped-update control passed"
                swapped_expected = [base["option_logits"][0] - 4.0, base["option_logits"][1] + 8.0]
                assert all(abs(a - b) <= t for a, b, t in zip(swapped["option_logits"], swapped_expected, tolerances)), (swapped["option_logits"], swapped_expected)
                print(json.dumps({"base": base["option_logits"], "adapted": actual, "expected": expected,
                                  "swapped": swapped["option_logits"], "tolerances": tolerances,
                                  "answer_token_ids": base["answer_token_ids"],
                                  "prompt_sha256": base["prompt_sha256"],
                                  "target_sha256": status["identity"]["kv"]["target_model_sha256"],
                                  "omitted_control": "rejected", "swapped_control": "rejected"}))
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()


if __name__ == "__main__":
    main()
