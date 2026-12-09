"""Run all baseline and RC-TTC variants over datasets x stream orders.

Every variant is training-free; no test labels are used in scoring, memory
updates, gating or aggregation. Labels appear only in the final metric column.

Outputs
-------
results/p4/per_sample/<dataset>_<variant>.npz   per-sample predictions
results/p4/runs.csv                              one row per dataset/variant/seed
results/p4/summary.csv                           aggregated table
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import aggregate  # noqa: E402
from common import (ALL_DATASETS, DEV_DATASETS, RESULTS_ROOT,  # noqa: E402
                    accuracy, load_dataset, paired_bootstrap_delta,
                    stream_order)
from rc_ttc import run_stream  # noqa: E402

OUT = RESULTS_ROOT / "p4"
PER_SAMPLE = OUT / "per_sample"
PER_SAMPLE.mkdir(parents=True, exist_ok=True)

SEEDS = [3407, 3408, 3409]


def gate_threshold(rels: np.ndarray, q: float) -> float:
    """Label-free reliability threshold: q-quantile of observed margin gaps."""
    return float(np.quantile(rels, q))


def run_dataset(ds: str, seeds, gate_q=0.5, delta=0.98, drop_repeats=3):
    feats, labels, weights = load_dataset(ds)
    n = len(labels)
    C = int(labels.max()) + 1
    rows = []
    zs_pred = (feats @ weights.T * 100.0).astype(np.float32).argmax(-1)
    rows.append(dict(dataset=ds, variant="zs", seed=-1, accuracy=accuracy(zs_pred, labels),
                     writes=0, wall_s=0.0))
    np.savez_compressed(PER_SAMPLE / f"{ds}__zs.npz", preds=zs_pred)

    store = {}
    for seed in seeds:
        order = stream_order(n, seed)

        t0 = time.perf_counter()
        out_v = run_stream(feats, weights, order=order)
        t_v = time.perf_counter() - t0
        preds_v = out_v["preds"]
        rows.append(dict(dataset=ds, variant="ttc", seed=seed, accuracy=accuracy(preds_v, labels),
                         writes=int(out_v["writes"].sum()), wall_s=t_v))
        store[(seed, "ttc")] = out_v

        # --- gate variants (label-free thresholds) ---
        tau = gate_threshold(out_v["reliability"], gate_q)
        t0 = time.perf_counter()
        out_g = run_stream(feats, weights, order=order, gate_tau=tau)
        t_g = time.perf_counter() - t0
        rows.append(dict(dataset=ds, variant="gate", seed=seed, accuracy=accuracy(out_g["preds"], labels),
                         writes=int(out_g["writes"].sum()), wall_s=t_g))
        store[(seed, "gate")] = out_g

        out_d = run_stream(feats, weights, order=order, use_diverse=True, delta=delta)
        rows.append(dict(dataset=ds, variant="div", seed=seed, accuracy=accuracy(out_d["preds"], labels),
                         writes=int(out_d["writes"].sum()), wall_s=0.0))
        store[(seed, "div")] = out_d

        out_o = run_stream(feats, weights, order=order, gate_tau=tau, use_diverse=True, delta=delta)
        rows.append(dict(dataset=ds, variant="ours1", seed=seed, accuracy=accuracy(out_o["preds"], labels),
                         writes=int(out_o["writes"].sum()), wall_s=0.0))
        store[(seed, "ours1")] = out_o

        # --- equal-budget random-drop control: match gate's write count ---
        write_rate = max(out_g["writes"].mean(), 1e-6)
        drop_p = float(1.0 - write_rate)
        for rep in range(drop_repeats):
            out_r = run_stream(feats, weights, order=order, drop_p=drop_p,
                               drop_seed=seed * 100 + rep)
            rows.append(dict(dataset=ds, variant=f"randdrop{rep}", seed=seed,
                             accuracy=accuracy(out_r["preds"], labels),
                             writes=int(out_r["writes"].sum()), wall_s=0.0))
            store[(seed, f"randdrop{rep}")] = out_r

    # --- cross-order aggregation over the same runs (equal compute) ---
    def stack(key):
        ps = np.stack([store[(s, key)]["preds"] for s in seeds])
        ms = np.stack([store[(s, key)]["margins"] for s in seeds])
        tn = np.stack([store[(s, key)]["top_n"] for s in seeds])
        rl = np.stack([store[(s, key)]["reliability"] for s in seeds])
        return ps, ms, tn, rl

    agg_rows = []
    for key, name in [("ttc", "vote3"), ("ttc", "soft3"),
                      ("ours1", "ours3")]:
        ps, ms, tn, rl = stack(key)
        for mode, vname in (("vote", name if name == "vote3" else None),
                            ("soft_equal", name if name == "soft3" else None),
                            ("soft_rel", name if name == "ours3" else None)):
            if vname is None:
                continue
            pred = aggregate(ps, ms, tn, rl, C, mode)
            acc = accuracy(pred, labels)
            rows.append(dict(dataset=ds, variant=vname, seed=-1, accuracy=acc,
                             writes=int(sum(store[(s, key)]["writes"].sum() for s in seeds)),
                             wall_s=0.0))
            np.savez_compressed(PER_SAMPLE / f"{ds}__{vname}.npz", preds=pred)
            agg_rows.append((vname, pred, acc))

    # reliability-weighted aggregation on top of vanilla runs (weighting only)
    ps, ms, tn, rl = stack("ttc")
    pred = aggregate(ps, ms, tn, rl, C, "soft_rel")
    rows.append(dict(dataset=ds, variant="soft_rel_vanilla", seed=-1,
                     accuracy=accuracy(pred, labels), writes=0, wall_s=0.0))
    np.savez_compressed(PER_SAMPLE / f"{ds}__soft_rel_vanilla.npz", preds=pred)

    return rows, {"labels": labels, "zs": zs_pred, **{k: v for k, v in store.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DEV_DATASETS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--gate-q", type=float, default=0.5)
    ap.add_argument("--delta", type=float, default=0.98)
    ap.add_argument("--out-tag", default="main")
    args = ap.parse_args()

    datasets = args.datasets.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]

    all_rows = []
    for ds in datasets:
        rows, ctx = run_dataset(ds, seeds, gate_q=args.gate_q, delta=args.delta)
        all_rows.extend(rows)
        # quick view
        by = {}
        for r in rows:
            by.setdefault(r["variant"], []).append(r["accuracy"])
        view = " | ".join(f"{k}:{np.mean(v):.2f}" for k, v in sorted(by.items()))
        print(f"[{ds}] {view}")

        # paired bootstrap of ours3 vs per-seed ttc and vs soft3
        labels = ctx["labels"]
        ours3 = np.load(PER_SAMPLE / f"{ds}__ours3.npz")["preds"]
        for seed in seeds:
            ttc_pred = ctx[(seed, "ttc")]["preds"]
            m, lo, hi = paired_bootstrap_delta(ours3, ttc_pred, labels)
            print(f"    ours3 - ttc(seed {seed}): {m:+.2f} pp  95%CI [{lo:+.2f}, {hi:+.2f}]")
        s3 = np.load(PER_SAMPLE / f"{ds}__soft3.npz")["preds"]
        m, lo, hi = paired_bootstrap_delta(ours3, s3, labels)
        print(f"    ours3 - soft3: {m:+.2f} pp  95%CI [{lo:+.2f}, {hi:+.2f}]")

    import csv
    out_csv = OUT / f"runs_{args.out_tag}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("saved:", out_csv)


if __name__ == "__main__":
    main()
