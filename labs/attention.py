"""Scaled dot-product attention with a stable softmax and causal masking."""
import numpy as np


def scaled_attention(q, k, v, causal=False):
    """q, k, v are rank-two arrays; return outputs and attention weights."""
    q, k, v = (np.asarray(a, dtype=float) for a in (q, k, v))
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2 or q.shape[1] != k.shape[1] or k.shape[0] != v.shape[0]:
        raise ValueError('incompatible Q, K, V dimensions')
    if causal and q.shape[0] != k.shape[0]:
        raise ValueError('this simple causal lab requires matching sequence lengths')
    logits = q @ k.T / np.sqrt(q.shape[1])
    if causal:
        forbidden = np.triu(np.ones(logits.shape, dtype=bool), k=1)
        logits = np.where(forbidden, -np.inf, logits)
    weights = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ v, weights


def multihead_self_attention(x, wq, wk, wv, wo, heads, causal=True):
    if heads <= 0:
        raise ValueError('heads must be positive')
    q, k, v = x @ wq, x @ wk, x @ wv
    if q.shape != k.shape or q.shape != v.shape or q.shape[1] % heads:
        raise ValueError('projected width must match and be divisible by heads')
    chunks = zip(np.split(q, heads, axis=1), np.split(k, heads, axis=1), np.split(v, heads, axis=1))
    output = [scaled_attention(qh, kh, vh, causal)[0] for qh, kh, vh in chunks]
    return np.concatenate(output, axis=1) @ wo


if __name__ == '__main__':
    rng = np.random.default_rng(42); tokens = rng.normal(size=(4, 3))
    output, weights = scaled_attention(tokens, tokens, tokens, causal=True)
    print(np.round(weights, 3)); print('output shape:', output.shape)
