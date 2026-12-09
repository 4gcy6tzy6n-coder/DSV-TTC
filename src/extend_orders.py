"""Equal-compute control: extend round-1 vanilla runs to 10 orders on all datasets.

Writes results/p5/equal_compute.csv with vote/borda aggregates at R=5 and R=10
and per-order accuracies (for the efficiency + fairness discussion).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ALL_DATASETS, RESULTS_ROOT, accuracy, load_dataset, stream_order  # noqa: E402
from explore_agg import evidence_softmax  # noqa: E402
from explore_round2 import margin_borda, vote  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

OUT = RESULTS_ROOT / "p5" / "equal_compute.csv"
SEEDS = list(range(3407, 3407 + 10))


def main():
    rows = ["dataset,R,vote,borda,ttc_mean"]
    for ds in ALL_DATASETS:
        feats, labels, weights = load_dataset(ds)
        n = len(labels)
        C = int(labels.max()) + 1
        preds = np.zeros((10, n), dtype=np.int64)
        margins = np.zeros((10, n, 3), dtype=np.float32)
        topn = np.zeros((10, n, 3), dtype=np.int64)
        for r, seed in enumerate(SEEDS):
            out = run_stream(feats, weights, order=stream_order(n, seed))
            preds[r] = out["preds"]
            margins[r] = out["margins"]
            topn[r] = out["top_n"]
            print(f"  {ds} seed={seed} acc={accuracy(out['preds'], labels):.2f}", flush=True)
        for R in (5, 10):
            rows.append(f"{ds},{R},{accuracy(vote(preds[:R]), labels):.4f},"
                        f"{accuracy(margin_borda(margins[:R], topn[:R], C), labels):.4f},"
                        f"{np.mean([accuracy(preds[r], labels) for r in range(R)]):.4f}")
        np.savez_compressed(RESULTS_ROOT / "p5" / f"orders10_{ds}.npz",
                            preds=preds, margins=margins, topn=topn, labels=labels)
    OUT.write_text("\n".join(rows) + "\n")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
