"""E5: cross-order agreement as the reliability signal for memory init.

Diagnostics: consensus accuracy vs vote-share bins (labels used offline only).
Variants: agreement-gated init vs evidence-gated vs matched-rate random gate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy, load_dataset, stream_order  # noqa: E402
from explore_agg import evidence_softmax  # noqa: E402
from explore_round2 import margin_borda, vote  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

CACHE = RESULTS_ROOT / "p3" / "cache"
R = 5
SEEDS = list(range(3407, 3407 + R))


def run_variant(feats, weights, labels, n, C, kw):
    preds = np.zeros((R, n), dtype=np.int64)
    margins = np.zeros((R, n, 3), dtype=np.float32)
    topn = np.zeros((R, n, 3), dtype=np.int64)
    accs = []
    for r, seed in enumerate(SEEDS):
        out = run_stream(feats, weights, order=stream_order(n, seed), **kw)
        preds[r] = out["preds"]
        margins[r] = out["margins"]
        topn[r] = out["top_n"]
        accs.append(accuracy(out["preds"], labels))
    return float(np.mean(accs)), accuracy(margin_borda(margins, topn, C), labels), accs


def main():
    for ds in DEV_DATASETS:
        feats, labels, weights = load_dataset(ds)
        n = len(labels)
        C = int(labels.max()) + 1
        d = dict(np.load(CACHE / f"{ds}_orders.npz"))
        p1 = d["preds"][:R]
        ev = evidence_softmax(d["margins"][:R], d["topn"][:R], C)
        agg = ev.mean(axis=0)
        cons = agg.argmax(axis=1).astype(np.int64)
        cons_conf = agg[np.arange(n), cons].astype(np.float32)

        vote_share = (p1 == cons[None, :]).mean(axis=0).astype(np.float32)
        cons_ok = cons == labels

        print(f"\n[{ds}] consensus acc={cons_ok.mean()*100:.2f}")
        for lo, hi in [(1.0, 1.01), (0.8, 1.0), (0.6, 0.8), (0.4, 0.6), (0.0, 0.4)]:
            m = (vote_share >= lo) & (vote_share < hi)
            if m.sum() == 0:
                continue
            print(f"   share[{lo},{hi}): n={int(m.sum()):5d} ({m.mean()*100:4.1f}%) "
                  f"consensus_acc={cons_ok[m].mean()*100:5.2f}")

        results = {}
        for thr in (0.6, 0.8, 1.0):
            tau = thr
            keep = vote_share >= tau
            results[f"agree_gate_{thr}"] = run_variant(
                feats, weights, labels, n, C,
                dict(init_mode="consensus", init_assign=cons,
                     init_conf=vote_share, init_min_conf=tau - 1e-6))
            # matched-rate random gate
            rate = keep.mean()
            rnd = []
            for rep in range(3):
                rng = np.random.default_rng(rep)
                rk = (rng.random(n) < rate).astype(np.float32)
                s, b, _ = run_variant(
                    feats, weights, labels, n, C,
                    dict(init_mode="consensus", init_assign=cons,
                         init_conf=rk, init_min_conf=0.5))
                rnd.append((s, b))
            results[f"rand_matched_{thr}"] = (float(np.mean([x[0] for x in rnd])),
                                              float(np.mean([x[1] for x in rnd])), [])
        # combined: share * evidence conf
        comb = (vote_share * cons_conf).astype(np.float32)
        tau = float(np.quantile(comb, 0.5))
        results["share_x_conf_q0.5"] = run_variant(
            feats, weights, labels, n, C,
            dict(init_mode="consensus", init_assign=cons,
                 init_conf=comb, init_min_conf=tau))

        for k, (single, borda, _) in results.items():
            print(f"  {k:<22} single={single:.2f} borda@R{R}={borda:.2f}")


if __name__ == "__main__":
    main()
