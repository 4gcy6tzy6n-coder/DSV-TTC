"""P3/P4 exploration: cache per-order TTC outputs, sweep cross-order aggregation.

Protocol: all design choices are made on DEV datasets only (dtd, eurosat,
oxfordiiitpet, flowers102); the final frozen variant is evaluated once on the
HOLDOUT datasets. Labels are used here for variant comparison on DEV only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy, load_dataset, stream_order  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

CACHE = RESULTS_ROOT / "p3" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
R_MAX = 10
SEEDS = list(range(3407, 3407 + R_MAX))


def cache_orders(ds: str):
    path = CACHE / f"{ds}_orders.npz"
    if path.exists():
        return dict(np.load(path))
    feats, labels, weights = load_dataset(ds)
    n = len(labels)
    preds = np.zeros((R_MAX, n), dtype=np.int64)
    margins = np.zeros((R_MAX, n, 3), dtype=np.float32)
    topn = np.zeros((R_MAX, n, 3), dtype=np.int64)
    rels = np.zeros((R_MAX, n), dtype=np.float32)
    zs = (feats @ weights.T * 100.0).astype(np.float32)
    for r, seed in enumerate(SEEDS):
        out = run_stream(feats, weights, order=stream_order(n, seed))
        preds[r] = out["preds"]
        margins[r] = out["margins"]
        topn[r] = out["top_n"]
        rels[r] = out["reliability"]
        print(f"  cached {ds} seed={seed} acc={accuracy(out['preds'], labels):.2f}")
    np.savez_compressed(path, preds=preds, margins=margins, topn=topn, rels=rels,
                        zs_logits=zs, labels=labels)
    return dict(np.load(path))


# ---------------- aggregation variants ----------------
def evidence_softmax(margins, topn, C):
    R, N, K = margins.shape
    T = margins.std(axis=2, keepdims=True)
    T = np.where(T < 1e-6, 1.0, T)
    e = np.exp(-(margins - margins.min(axis=2, keepdims=True)) / T)
    e = e / e.sum(axis=2, keepdims=True)
    out = np.zeros((R, N, C), dtype=np.float64)
    idx = np.broadcast_to(topn[:, :, :, None], (R, N, K, 1))
    np.put_along_axis(out.reshape(R, N, C, 1), idx, e[..., None], axis=2)
    return out


def zscore_margins(margins):
    mu = margins.mean(axis=2, keepdims=True)
    sd = margins.std(axis=2, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (margins - mu) / sd


def rel_weights(rels, mode):
    R, N = rels.shape
    if mode == "equal":
        return np.full((R, N), 1.0 / R)
    if mode == "linear":
        s = rels.sum(axis=0)
        return np.where(s[None] > 1e-9, rels / np.maximum(s[None], 1e-9), 1.0 / R)
    if mode == "sharp":
        T = rels.std(axis=0)[None]
        T = np.where(T < 1e-6, 1.0, T)
        e = np.exp((rels - rels.max(axis=0)[None]) / T)
        return e / e.sum(axis=0)[None]
    if mode == "pow2":
        s = (rels ** 2).sum(axis=0)
        return np.where(s[None] > 1e-9, (rels ** 2) / np.maximum(s[None], 1e-9), 1.0 / R)
    raise ValueError(mode)


def aggregate_variant(data, C, variant, R):
    preds = data["preds"][:R]
    margins = data["margins"][:R]
    topn = data["topn"][:R]
    rels = data["rels"][:R]
    zs_logits = data["zs_logits"]
    N = preds.shape[1]

    if variant == "vote":
        out = np.empty(N, dtype=np.int64)
        for i in range(N):
            p = preds[:, i]
            cls, cnt = np.unique(p, return_counts=True)
            best, best_key = cls[0], None
            for c, n_ in zip(cls, cnt):
                key = (n_, float(rels[p == c, i].sum()))
                if best_key is None or key > best_key:
                    best_key, best = key, c
            out[i] = best
        return out

    if variant == "best_order":
        return preds[rels.argmax(axis=0), np.arange(N)]

    ev = evidence_softmax(margins, topn, C)
    wmap = {"soft_equal": "equal", "soft_rel_linear": "linear",
            "soft_rel_sharp": "sharp", "soft_rel_pow2": "pow2"}
    clip_beta = 0.0
    base = variant
    if variant.startswith("clipmix_"):
        base, b = variant.split("_")[0], variant.split("_")[1]
        clip_beta = float(b)
        base = "soft_rel_sharp"

    w = rel_weights(rels, wmap.get(base, "equal"))
    agg = (w[:, :, None] * ev).sum(axis=0)

    if clip_beta > 0:
        zl = zs_logits - zs_logits.max(axis=1, keepdims=True)
        pz = np.exp(zl / max(zs_logits.std(), 1e-6))
        pz = pz / pz.sum(axis=1, keepdims=True)
        agg = agg + clip_beta * pz

    if variant.startswith("z_"):
        z = zscore_margins(margins)
        score_r = np.zeros((R, N, C), dtype=np.float64)
        cnt_r = np.zeros((R, N, C), dtype=np.float64)
        w2 = rel_weights(rels, "equal" if variant in ("z_equal", "z_mean") else "sharp")
        idx = np.broadcast_to(topn[:, :, :, None], (R, N, 3, 1))
        np.put_along_axis(score_r.reshape(R, N, C, 1), idx,
                          (w2[:, :, None] * z)[..., None], axis=2)
        ones = np.broadcast_to(w2[:, :, None], (R, N, 3))
        np.put_along_axis(cnt_r.reshape(R, N, C, 1), idx, ones[..., None], axis=2)
        score = score_r.sum(axis=0)
        if variant == "z_mean":
            score = score / np.maximum(cnt_r.sum(axis=0), 1e-9)
        return score.argmin(axis=1).astype(np.int64)

    return agg.argmax(axis=1).astype(np.int64)


VARIANTS = ["vote", "best_order",
            "soft_equal", "soft_rel_linear", "soft_rel_sharp", "soft_rel_pow2",
            "z_equal", "z_mean", "z_sharp",
            "clipmix_0.25", "clipmix_0.5", "clipmix_1.0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DEV_DATASETS))
    ap.add_argument("--r", default="3,5,10")
    args = ap.parse_args()

    Rs = [int(x) for x in args.r.split(",")]
    table = {}
    for ds in args.datasets.split(","):
        data = cache_orders(ds)
        C = int(data["labels"].max()) + 1
        labels = data["labels"]
        ttc_accs = [accuracy(data["preds"][r], labels) for r in range(R_MAX)]
        table[ds] = {"ttc_single_mean": float(np.mean(ttc_accs[:max(Rs)])),
                     "ttc_single_worst": float(np.min(ttc_accs[:max(Rs)]))}
        for v in VARIANTS:
            for R in Rs:
                acc = accuracy(aggregate_variant(data, C, v, R), labels)
                table[ds][f"{v}@R{R}"] = acc

    # print matrix
    keys = [f"{v}@R{R}" for R in Rs for v in VARIANTS]
    print(f"{'variant':<22}" + "".join(f"{ds:>16}" for ds in table) + f"{'mean':>10}")
    print(f"{'ttc_single_mean':<22}" + "".join(
        f"{table[ds]['ttc_single_mean']:>16.2f}" for ds in table)
        + f"{np.mean([table[ds]['ttc_single_mean'] for ds in table]):>10.2f}")
    for k in keys:
        vals = [table[ds].get(k, float('nan')) for ds in table]
        print(f"{k:<22}" + "".join(f"{v:>16.2f}" for v in vals)
              + f"{np.nanmean(vals):>10.2f}")

    import json
    out = RESULTS_ROOT / "p3" / "agg_sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({ds: {k: float(v) for k, v in t.items()} for ds, t in table.items()},
                  f, indent=2)
    print("saved:", out)


if __name__ == "__main__":
    main()
