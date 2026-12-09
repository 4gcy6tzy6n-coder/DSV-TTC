"""Extra aggregation variants on cached per-order outputs (E1 experiment)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy  # noqa: E402

CACHE = RESULTS_ROOT / "p3" / "cache"


def rel_weights(rels, mode, beta=0.5):
    R, N = rels.shape
    if mode == "equal":
        return np.full((R, N), 1.0 / R)
    s = rels.sum(axis=0)
    linear = np.where(s[None] > 1e-9, rels / np.maximum(s[None], 1e-9), 1.0 / R)
    if mode == "linear":
        return linear
    if mode == "mix":
        return beta * linear + (1 - beta) * (1.0 / R)
    raise ValueError(mode)


def borda(preds, rels, C, weighted):
    R, N = preds.shape
    score = np.zeros((N, C), dtype=np.float64)
    for r in range(R):
        w = rels[r] / max(rels[r].sum(), 1e-9) if weighted else np.ones(N) / N
        # each order gives rank score K..1 to its own prediction only -> use margin ranks
    return score


def vote_weighted(preds, rels, mode, beta=0.5):
    """Vote where each order's vote carries reliability weight."""
    R, N = preds.shape
    w = rel_weights(rels, mode, beta)
    out = np.empty(N, dtype=np.int64)
    for i in range(N):
        acc = {}
        for r in range(R):
            acc[preds[r, i]] = acc.get(preds[r, i], 0.0) + w[r, i]
        out[i] = max(acc.items(), key=lambda kv: (kv[1], rels[preds[:, i] == kv[0], i].sum()))[0]
    return out


def margin_borda(margins, topn, rels, C, mode, beta=0.5):
    """Rank-based evidence: candidate ranked j in order o gets (K-j) weighted by w."""
    R, N, K = margins.shape
    w = rel_weights(rels, mode, beta)
    order_idx = np.argsort(margins, axis=2)  # ascending margins = best first
    score = np.zeros((R, N, C), dtype=np.float64)
    ranks = np.zeros((R, N, K), dtype=np.float64)
    for j in range(K):
        ranks[:, :, j] = (K - j)
    ranked_classes = np.take_along_axis(topn, order_idx, axis=2)
    vals = w[:, :, None] * ranks
    idx = np.broadcast_to(ranked_classes[:, :, :, None], (R, N, K, 1))
    np.put_along_axis(score.reshape(R, N, C, 1), idx, vals[..., None], axis=2)
    return score.sum(axis=0).argmax(axis=1).astype(np.int64)


def rel_mix_soft(margins, topn, rels, C, beta):
    R, N, K = margins.shape
    T = margins.std(axis=2, keepdims=True)
    T = np.where(T < 1e-6, 1.0, T)
    e = np.exp(-(margins - margins.min(axis=2, keepdims=True)) / T)
    e = e / e.sum(axis=2, keepdims=True)
    ev = np.zeros((R, N, C), dtype=np.float64)
    idx = np.broadcast_to(topn[:, :, :, None], (R, N, K, 1))
    np.put_along_axis(ev.reshape(R, N, C, 1), idx, e[..., None], axis=2)
    w = rel_weights(rels, "mix", beta)
    return (w[:, :, None] * ev).sum(axis=0).argmax(axis=1).astype(np.int64)


def main():
    rows = []
    for ds in DEV_DATASETS:
        d = dict(np.load(CACHE / f"{ds}_orders.npz"))
        labels = d["labels"]
        C = int(labels.max()) + 1
        preds, margins, topn, rels = d["preds"], d["margins"], d["topn"], d["rels"]
        res = {}
        for R in (3, 5, 7, 10):
            p, m, t, r = preds[:R], margins[:R], topn[:R], rels[:R]
            res[f"vote_wlinear@R{R}"] = accuracy(vote_weighted(p, r, "linear"), labels)
            res[f"vote_wmix05@R{R}"] = accuracy(vote_weighted(p, r, "mix", 0.5), labels)
            res[f"borda_eq@R{R}"] = accuracy(margin_borda(m, t, r, C, "equal"), labels)
            res[f"borda_rel@R{R}"] = accuracy(margin_borda(m, t, r, C, "linear"), labels)
            for b in (0.25, 0.5, 0.75):
                res[f"mix{b}@R{R}"] = accuracy(rel_mix_soft(m, t, r, C, b), labels)
        rows.append((ds, res))

    variants = list(rows[0][1].keys())
    print(f"{'variant':<22}" + "".join(f"{ds:>15}" for ds, _ in rows) + f"{'mean':>9}")
    for v in variants:
        vals = [res[v] for _, res in rows]
        print(f"{v:<22}" + "".join(f"{x:>15.2f}" for x in vals) + f"{sum(vals)/len(vals):>9.2f}")


if __name__ == "__main__":
    main()
