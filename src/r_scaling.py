"""R-scaling: accuracy of baselines and Ours as the number of permutations grows.

Protocol per R: consensus computed from the first R cached round-1 runs; round-2
(gated consensus init) re-run on exactly those R orders; Borda aggregation over
the R round-2 runs. No information from orders > R is used.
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
R_MAX = 10
SEEDS = list(range(3407, 3407 + R_MAX))
OUT = RESULTS_ROOT / "p4" / "r_scaling.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
R_LIST = (1, 2, 3, 5, 10)


def main():
    rows = ["dataset,R,ttc_mean,borda_r1,vote_r1,ours"]
    for ds in DEV_DATASETS:
        feats, labels, weights = load_dataset(ds)
        n = len(labels)
        C = int(labels.max()) + 1
        d = dict(np.load(CACHE / f"{ds}_orders.npz"))

        for R in R_LIST:
            p1 = d["preds"][:R]
            m1 = d["margins"][:R]
            t1 = d["topn"][:R]

            ev = evidence_softmax(m1, t1, C)
            agg1 = ev.mean(axis=0)
            cons = agg1.argmax(axis=1).astype(np.int64)
            vote_share = (p1 == cons[None, :]).mean(axis=0).astype(np.float32)

            preds2 = np.zeros((R, n), dtype=np.int64)
            margins2 = np.zeros((R, n, 3), dtype=np.float32)
            topn2 = np.zeros((R, n, 3), dtype=np.int64)
            for r in range(R):
                out = run_stream(feats, weights, order=stream_order(n, SEEDS[r]),
                                 init_mode="consensus", init_assign=cons,
                                 init_conf=vote_share, init_min_conf=0.6 - 1e-6)
                preds2[r] = out["preds"]
                margins2[r] = out["margins"]
                topn2[r] = out["top_n"]

            ttc_mean = float(np.mean([accuracy(p1[r], labels) for r in range(R)]))
            b1 = accuracy(margin_borda(m1, t1, C), labels)
            v1 = accuracy(vote(p1), labels)
            o = accuracy(margin_borda(margins2, topn2, C), labels)
            rows.append(f"{ds},{R},{ttc_mean:.4f},{b1:.4f},{v1:.4f},{o:.4f}")
            print(f"{ds} R={R}: ttc={ttc_mean:.2f} borda_r1={b1:.2f} vote_r1={v1:.2f} ours={o:.2f}",
                  flush=True)
    OUT.write_text("\n".join(rows) + "\n")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
