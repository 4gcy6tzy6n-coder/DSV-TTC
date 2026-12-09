"""E2/E3: consensus-refined and coverage-aware memory initialization.

Round 1: R vanilla TTC runs -> aggregated consensus (label-free).
Round 2: re-run each order with the memory initialized from the consensus
         (or from farthest-point-selected hypothesis candidates), then
         aggregate again. Compare against round-1 aggregation alone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy, load_dataset, stream_order  # noqa: E402
from explore_agg import evidence_softmax  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

CACHE = RESULTS_ROOT / "p3" / "cache"
R = 5
SEEDS = list(range(3407, 3407 + R))


def margin_borda(margins, topn, C):
    R_, N, K = margins.shape
    order_idx = np.argsort(margins, axis=2)
    score = np.zeros((R_, N, C), dtype=np.float64)
    ranks = np.zeros((R_, N, K), dtype=np.float64)
    for j in range(K):
        ranks[:, :, j] = (K - j)
    ranked_classes = np.take_along_axis(topn, order_idx, axis=2)
    idx = np.broadcast_to(ranked_classes[:, :, :, None], (R_, N, K, 1))
    np.put_along_axis(score.reshape(R_, N, C, 1), idx, ranks[..., None], axis=2)
    return score.sum(axis=0).argmax(axis=1).astype(np.int64)


def vote(preds):
    R_, N = preds.shape
    out = np.empty(N, dtype=np.int64)
    for i in range(N):
        cls, cnt = np.unique(preds[:, i], return_counts=True)
        out[i] = cls[np.argmax(cnt)]
    return out


def main():
    for ds in DEV_DATASETS:
        feats, labels, weights = load_dataset(ds)
        n = len(labels)
        C = int(labels.max()) + 1
        d = dict(np.load(CACHE / f"{ds}_orders.npz"))

        # ---- round 1: consensus from cached vanilla runs ----
        p1 = d["preds"][:R]
        m1 = d["margins"][:R]
        t1 = d["topn"][:R]
        ev = evidence_softmax(m1, t1, C)          # (R, N, C)
        agg = ev.mean(axis=0)                      # equal-weight evidence
        cons = agg.argmax(axis=1).astype(np.int64)
        cons_conf = agg[np.arange(n), cons]
        borda1 = margin_borda(m1, t1, C)
        vote1 = vote(p1)
        print(f"\n[{ds}] round1: single={np.mean([accuracy(p1[r], labels) for r in range(R)]):.2f} "
              f"borda={accuracy(borda1, labels):.2f} vote={accuracy(vote1, labels):.2f} "
              f"consensus(evidence argmax)={accuracy(cons, labels):.2f}")
        min_conf = float(np.quantile(cons_conf, 0.5))

        variants = {
            "cons_init": dict(init_mode="consensus", init_assign=cons),
            "cons_init_gate": dict(init_mode="consensus", init_assign=cons,
                                   init_conf=cons_conf.astype(np.float32),
                                   init_min_conf=min_conf),
            "div_init": dict(init_mode="diverse"),
        }
        for vname, kw in variants.items():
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
            a_borda = accuracy(margin_borda(margins, topn, C), labels)
            a_vote = accuracy(vote(preds), labels)
            print(f"  {vname:<18} single={np.mean(accs):.2f} "
                  f"borda@R{R}={a_borda:.2f} vote@R{R}={a_vote:.2f}  "
                  f"per-order={[f'{a:.2f}' for a in accs]}")


if __name__ == "__main__":
    main()
