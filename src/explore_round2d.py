"""E6: combined reliability gates for consensus memory init (final selection)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy, load_dataset, stream_order  # noqa: E402
from explore_agg import evidence_softmax  # noqa: E402
from explore_round2 import margin_borda  # noqa: E402
from explore_round2c import run_variant  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

CACHE = RESULTS_ROOT / "p3" / "cache"
R = 5
SEEDS = list(range(3407, 3407 + R))


def main():
    grand = {}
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

        results = {}
        # combined gate: majority agreement AND above-median evidence confidence
        comb = (vote_share >= 0.6) & (cons_conf >= np.median(cons_conf))
        conf_comb = np.where(comb, vote_share * cons_conf, -1.0).astype(np.float32)
        results["agree06_x_confmed"] = run_variant(
            feats, weights, labels, n, C,
            dict(init_mode="consensus", init_assign=cons,
                 init_conf=conf_comb, init_min_conf=0.0))

        rate = comb.mean()
        rnd = []
        for rep in range(3):
            rng = np.random.default_rng(rep)
            rk = (rng.random(n) < rate).astype(np.float32)
            s, b, _ = run_variant(
                feats, weights, labels, n, C,
                dict(init_mode="consensus", init_assign=cons,
                     init_conf=rk, init_min_conf=0.5))
            rnd.append((s, b))
        results["rand_matched"] = (float(np.mean([x[0] for x in rnd])),
                                   float(np.mean([x[1] for x in rnd])), [])

        for q in (0.25, 0.75):
            comb2 = vote_share * cons_conf
            results[f"share_x_conf_q{q}"] = run_variant(
                feats, weights, labels, n, C,
                dict(init_mode="consensus", init_assign=cons,
                     init_conf=comb2.astype(np.float32),
                     init_min_conf=float(np.quantile(comb2, q))))

        print(f"\n[{ds}] keep_rate(comb)={rate:.3f}")
        for k, (single, borda, _) in results.items():
            print(f"  {k:<22} single={single:.2f} borda@R{R}={borda:.2f}")
            grand.setdefault(k, []).append(borda)

    print("\nmean borda@R5 over dev:")
    for k, vals in grand.items():
        print(f"  {k:<22} {np.mean(vals):.3f}")


if __name__ == "__main__":
    main()
