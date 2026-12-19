"""Cold, single-request Muse measurements against an otherwise idle Splash.

Start Muse with --verify-rows all --max-concurrent-requests 1 --kv-format bf16.
Pass the model's tokenizer.json to this script in Splash's Python environment.
Compare --disable-ane with SPLASH_ANE_SWIGLU=1 on the same server configuration.
"""

import argparse
import hashlib
import json
import random
import secrets
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

QUESTIONS = (
    "Write a clean Python function implementing binary search on a sorted list with type hints and docstring.",
    "Explain in 4 concise bullet points how sliding window attention interleaved with global NoPE layers reduces KV cache memory at 1M context.",
    "Compute 347 * 89 step by step, then verify by factoring.",
    "Implement a thread-safe LRU cache in Rust using only std. Show a unit test for eviction.",
    "I have a PostgreSQL table events(user_id, ts, event_id). Write a query to compute weekly cohorts of new users and 7-day retention. Explain two edge cases.",
    "Show carefully why every integer greater than one is a product of primes. Give both existence and uniqueness arguments.",
)


def prompts(tokenizer, length):
    # Use the same single-turn framing across checkpoints, independent of
    # template defaults, tool declarations and the current date.
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = encode("<|begin_of_text|><|start|>user<|message|>")
    suffix = encode("<|eot|><|start|>assistant")
    for question in QUESTIONS:
        yield prefix + encode(question) + suffix
    rng = random.Random(17)
    notes = []
    while len(notes) < length:
        notes.extend(
            encode(f"Sample {rng.randrange(100000)} took {rng.randrange(999)} ms.\n")
        )
    tail = (
        encode("\nSummarize the distribution of latencies and identify outliers.")
        + suffix
    )
    if length <= len(prefix) + len(tail):
        raise ValueError("long prompt needs room for sample data")
    yield prefix + notes[: length - len(prefix) - len(tail)] + tail


def benchmark(url, tokenizer, length, tokens):
    def request(path, body=None):
        req = urllib.request.Request(
            url.rstrip("/") + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=1200) as response:
            return json.load(response)

    model = request("/v1/models")["data"][0]["id"]

    def run(ids, count):
        before = request("/status")
        reply = request(
            "/v1/completions",
            dict(
                model=model,
                prompt=ids,
                max_tokens=count,
                temperature=0,
                seed=1234,
                cache_salt=secrets.token_hex(12),
            ),
        )
        after = request("/status")

        def delta(field, section="metrics"):
            return after[section][field] - before[section][field]

        if (
            delta("prefill_input_tokens") != len(ids)
            or delta("completed", "requests") != 1
        ):
            raise RuntimeError(
                "prefix reuse or another request affected the measurement"
            )
        return {
            "input": len(ids),
            "output": delta("decode_output_tokens"),
            "prefill_ms": delta("prefill_wall_ms"),
            "decode_ms": delta("decode_wall_ms"),
            "accepted": delta("accepted_draft_tokens"),
            "drafted": delta("drafted_tokens"),
            "ane_evaluations": delta("evaluations", "ane_ffn"),
            "ane_reruns": delta("reruns", "ane_ffn"),
            "sha256": hashlib.sha256(reply["choices"][0]["text"].encode()).hexdigest(),
            "thermal": after["thermal_state"],
        }

    cases = list(prompts(tokenizer, length))
    run(cases[0], 16)
    status = request("/status")
    measured = [run(ids, tokens) for ids in cases]
    short, long = measured[:-1], measured[-1]
    return {
        "model": model,
        "ane": status["ane_ffn"]["state"],
        "kv": status["kv"]["format"],
        "draft_rows": status["draft_context"]["block_rows"],
        "verify": status["verify_rows"],
        "warm_bytes": status["memory_actual"]["current_bytes"],
        "short_decode_tps": 1000
        * sum(s["output"] for s in short)
        / sum(s["decode_ms"] for s in short),
        "long_prefill_tps": 1000 * long["input"] / long["prefill_ms"],
        "long_decode_tps": 1000 * long["output"] / long["decode_ms"],
        "measurements": measured,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--length", type=int, default=1280)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    result = benchmark(
        args.url, Tokenizer.from_file(str(args.tokenizer)), args.length, args.tokens
    )
    print(json.dumps(result, indent=2))
