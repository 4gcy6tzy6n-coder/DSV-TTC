"""Cross-order aggregation: reliability-calibrated test-time correction (RC-TTC).

Aggregates per-order TTC outputs (preds, per-candidate margins, reliability gaps)
into a single prediction per sample. No labels are used.

Variants
--------
vote        : hard majority vote, ties broken by summed reliability.
soft_equal  : margin-softmax evidence averaged with equal order weights.
soft_rel    : margin-softmax evidence weighted by per-order reliability gap (Ours).
"""
from __future__ import annotations

import numpy as np


def _softmax_neg(margins: np.ndarray, top_n: np.ndarray, n_classes: int) -> np.ndarray:
    """(R, N, K) margins -> (R, N, C) evidence, zeros outside each order's top-k.

    Scale-free temperature: per-sample std of that order's candidate margins.
    """
    R, N, K = margins.shape
    T = margins.std(axis=2, keepdims=True)
    T = np.where(T < 1e-6, 1.0, T)
    e = np.exp(-(margins - margins.min(axis=2, keepdims=True)) / T)
    e = e / e.sum(axis=2, keepdims=True)
    out = np.zeros((R, N, n_classes), dtype=np.float64)
    idx = np.broadcast_to(top_n[:, :, :, None], (R, N, K, 1))
    np.put_along_axis(out.reshape(R, N, n_classes, 1), idx, e[..., None], axis=2)
    return out


def aggregate(preds: np.ndarray, margins: np.ndarray, top_n: np.ndarray,
              rels: np.ndarray, n_classes: int, mode: str) -> np.ndarray:
    R, N = preds.shape
    if mode == "vote":
        out = np.empty(N, dtype=np.int64)
        for i in range(N):
            p = preds[:, i]
            classes, counts = np.unique(p, return_counts=True)
            best_c = None
            best_key = None
            for c, cnt in zip(classes, counts):
                key = (cnt, rels[p == c, i].sum())
                if best_key is None or key > best_key:
                    best_key, best_c = key, (c)
            out[i] = best_c
        return out

    ev = _softmax_neg(margins, top_n, n_classes)  # (R, N, C)
    if mode == "soft_equal":
        w = np.full((R, N), 1.0 / R)
    elif mode == "soft_rel":
        rel_sum = rels.sum(axis=0)  # (N,)
        w = np.where(rel_sum[None, :] > 1e-9,
                     rels / np.maximum(rel_sum[None, :], 1e-9),
                     1.0 / R)
    else:
        raise ValueError(mode)
    agg = (w[:, :, None] * ev).sum(axis=0)  # (N, C)
    return agg.argmax(axis=1).astype(np.int64)
