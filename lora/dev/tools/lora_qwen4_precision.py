#!/usr/bin/env python3
"""Isolated Qwen4 native-boundary diagnostics; not integrated into reference.

Inputs and original checkpoint weights are supplied by the caller. All helpers
reject cache/history or masks whose semantics have not been verified. They
preserve BF16 projection and convolution boundaries but are not a substitute
for validating quantized matmul reduction order or the output head.
"""
import mlx.core as mx
import mlx.nn as nn


def _check_uncached(cache, mask):
    if cache is not None or mask is not None:
        raise ValueError('Only one uncached, unmasked sequence is supported')


def _rms(x, gamma, eps):
    x = x.astype(mx.float32)
    return x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + eps) * gamma.astype(mx.float32)


def hyper_mix(streams, gamma, down, up, inject=None, *, branch=None,
              prior_gate=None, eps=1e-6, cache=None, mask=None):
    """F32 stream/normalization/injection; BF16 down, low, up and mixed output.

    ``down`` and ``up`` are caller-supplied original projection modules.
    ``inject`` is the four-row original projection dequantized to F32. A
    previous BF16 branch and F32 gate may be combined before this mix.
    Returns (mixed BF16, updated streams F32, injection gate F32 or None).
    """
    _check_uncached(cache, mask)
    if streams.ndim != 4 or streams.shape[0] != 1 or streams.shape[2] != 4:
        raise ValueError('expected streams [1, rows, 4, hidden]')
    if streams.dtype != mx.float32:
        raise ValueError('streams must be F32')
    if (branch is None) != (prior_gate is None):
        raise ValueError('branch and prior gate must be provided together')
    if branch is not None:
        if branch.dtype != mx.bfloat16 or prior_gate.dtype != mx.float32:
            raise ValueError('expected BF16 branch and F32 prior gate')
        streams = streams + branch.astype(mx.float32)[..., None, :] * prior_gate[..., None]
    norm = _rms(streams, gamma.reshape(4, streams.shape[-1]), eps)
    gate = None
    if inject is not None:
        if inject.dtype != mx.float32 or inject.shape != (4, 4 * streams.shape[-1]):
            raise ValueError('expected F32 injection weight [4, 4*hidden]')
        gate = 2 * mx.sigmoid((norm.reshape(1, streams.shape[1], -1) @ inject.T) / 4)
    norm_bf16 = norm.astype(mx.bfloat16).reshape(1, streams.shape[1], -1)
    low = down(norm_bf16)
    if low.dtype != mx.bfloat16:
        raise ValueError('down projection did not return BF16')
    low = nn.silu(low.astype(mx.float32) / 4).astype(mx.bfloat16)
    up_value = up(low)
    if up_value.dtype != mx.bfloat16 or up_value.shape[-1] != 4 * streams.shape[-1]:
        raise ValueError('up projection did not return expected BF16 stream width')
    mixing = mx.sigmoid(up_value.astype(mx.float32).reshape(streams.shape))
    mixed = mx.mean(norm_bf16.astype(mx.float32).reshape(streams.shape) * mixing, axis=2).astype(mx.bfloat16)
    return mixed, streams, gate


def ple_after_projections(key, value, streams, key_gamma, query_gamma,
                          conv_gamma, taps, *, dilation=3, eps=1e-6,
                          cache=None, mask=None):
    """PLE from BF16 projected key/value and F32 residual, no history.

    Returns F32 gated values, BF16 convolution input, F32 updated streams.
    Key/value projection GEMMs and n-gram gathering are deliberately excluded.
    Original depthwise taps have shape [4, hidden, kernel_size].
    """
    _check_uncached(cache, mask)
    if streams.ndim != 4 or streams.shape[0] != 1 or streams.shape[2] != 4 or streams.dtype != mx.float32:
        raise ValueError('expected F32 streams [1, rows, 4, hidden]')
    if key.dtype != mx.bfloat16 or value.dtype != mx.bfloat16:
        raise ValueError('key/value must be BF16')
    batch, rows, count, hidden = streams.shape
    if key.shape != streams.shape or value.shape != (batch, rows, hidden):
        raise ValueError('key/value shape mismatch')
    if taps.ndim != 3 or taps.shape[:2] != (count, hidden) or dilation < 1:
        raise ValueError('invalid causal convolution geometry')
    k = _rms(key, key_gamma.reshape(count, hidden), eps)
    q = _rms(streams, query_gamma.reshape(count, hidden), eps)
    score = mx.sum(k * q, axis=-1) / (hidden ** .5)
    gate = mx.sigmoid(mx.sign(score) * mx.sqrt(mx.maximum(mx.abs(score), 1e-6)))
    gated = value.astype(mx.float32)[..., None, :] * gate[..., None]
    conv_input = _rms(gated, conv_gamma.reshape(count, hidden), eps).astype(mx.bfloat16)
    total = mx.zeros_like(streams)
    for i in range(taps.shape[2]):
        lag = (taps.shape[2] - 1 - i) * dilation
        if lag >= rows:
            continue
        pad = mx.zeros((1, lag, count, hidden), dtype=mx.float32)
        shifted = mx.concatenate((pad, conv_input[:, :rows-lag].astype(mx.float32)), axis=1)
        total = total + shifted * taps[:, :, i].astype(mx.float32)
    return gated, conv_input, streams + gated + nn.silu(total)
