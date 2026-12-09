"""Frozen final evaluation: baselines + RC-TTC on all datasets.

Reads configs/final_frozen.yaml for the frozen method parameters (selected on
DEV datasets only). Produces:
  results/p5/final_runs.csv      per dataset/variant/seed accuracy + timing
  results/p5/final_summary.csv   aggregated per-dataset table
  results/p5/per_sample/*.npz    per-sample predictions for every variant
  results/p5/paired_bootstrap.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ALL_DATASETS, RESULTS_ROOT, accuracy,  # noqa: E402
                    load_dataset, paired_bootstrap_delta, stream_order)
from explore_agg import evidence_softmax  # noqa: E402
from explore_round2 import margin_borda, vote  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

OUT = RESULTS_ROOT / "p5"
PER_SAMPLE = OUT / "per_sample"
PER_SAMPLE.mkdir(parents=True, exist_ok=True)


def load_cfg():
    with open(Path(__file__).resolve().parents[1] / "configs" / "final_frozen.yaml") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(ALL_DATASETS))
    ap.add_argument("--seeds", default="3407,3408,3409,3410,3411")
    args = ap.parse_args()
    cfg = load_cfg()
    R = int(cfg["R"])
    gate_mode = cfg["gate_mode"]          # consensus_conf | agree | share_x_conf | none
    gate_q = float(cfg.get("gate_q", 0.5))
    agree_thr = float(cfg.get("agree_thr", 0.6))
    agg_rule = cfg["agg_rule"]            # borda | vote
    seeds = [int(s) for s in args.seeds.split(",")]
    assert len(seeds) == R

    rows = []
    boot = {}
    for ds in args.datasets.split(","):
        feats, labels, weights = load_dataset(ds)
        n = len(labels)
        C = int(labels.max()) + 1

        # ---- B0 zero-shot ----
        logits = (feats @ weights.T * 100.0).astype(np.float32)
        zs_pred = logits.argmax(-1)
        rows.append(dict(dataset=ds, variant="zs", seed=-1,
                         accuracy=accuracy(zs_pred, labels), wall_s=0.0))
        np.savez_compressed(PER_SAMPLE / f"{ds}__zs.npz", preds=zs_pred)

        # ---- B1 vanilla TTC per order ----
        store = {}
        for r, seed in enumerate(seeds):
            t0 = time.perf_counter()
            out = run_stream(feats, weights, order=stream_order(n, seed))
            wall = time.perf_counter() - t0
            rows.append(dict(dataset=ds, variant="ttc", seed=seed,
                             accuracy=accuracy(out["preds"], labels), wall_s=wall))
            store[r] = out

        # ---- round 1 consensus ----
        p1 = np.stack([store[r]["preds"] for r in range(R)])
        m1 = np.stack([store[r]["margins"] for r in range(R)])
        t1 = np.stack([store[r]["top_n"] for r in range(R)])
        r1 = np.stack([store[r]["reliability"] for r in range(R)])
        ev = evidence_softmax(m1, t1, C)
        agg1 = ev.mean(axis=0)
        cons = agg1.argmax(axis=1).astype(np.int64)
        cons_conf = agg1[np.arange(n), cons].astype(np.float32)
        vote_share = (p1 == cons[None, :]).mean(axis=0).astype(np.float32)

        for name, pred in (("vote_r1", vote(p1)), ("borda_r1", margin_borda(m1, t1, C))):
            rows.append(dict(dataset=ds, variant=name, seed=-1,
                             accuracy=accuracy(pred, labels), wall_s=0.0))
            np.savez_compressed(PER_SAMPLE / f"{ds}__{name}.npz", preds=pred)

        # ---- round 2: reliability-governed init ----
        if gate_mode == "consensus_conf":
            init_conf, min_conf = cons_conf, float(np.quantile(cons_conf, gate_q))
        elif gate_mode == "agree":
            init_conf, min_conf = vote_share, agree_thr - 1e-6
        elif gate_mode == "share_x_conf":
            init_conf = (vote_share * cons_conf).astype(np.float32)
            min_conf = float(np.quantile(init_conf, gate_q))
        elif gate_mode == "none":
            init_conf, min_conf = None, None
        else:
            raise ValueError(gate_mode)

        store2 = {}
        for r, seed in enumerate(seeds):
            t0 = time.perf_counter()
            out = run_stream(feats, weights, order=stream_order(n, seed),
                             init_mode="consensus", init_assign=cons,
                             init_conf=init_conf, init_min_conf=min_conf)
            wall = time.perf_counter() - t0
            rows.append(dict(dataset=ds, variant="rc_ttc_single", seed=seed,
                             accuracy=accuracy(out["preds"], labels), wall_s=wall))
            store2[r] = out

        p2 = np.stack([store2[r]["preds"] for r in range(R)])
        m2 = np.stack([store2[r]["margins"] for r in range(R)])
        t2 = np.stack([store2[r]["top_n"] for r in range(R)])
        final = margin_borda(m2, t2, C) if agg_rule == "borda" else vote(p2)
        ours_acc = accuracy(final, labels)
        rows.append(dict(dataset=ds, variant="ours", seed=-1, accuracy=ours_acc, wall_s=0.0))
        np.savez_compressed(PER_SAMPLE / f"{ds}__ours.npz", preds=final)

        # ---- paired bootstrap: ours vs each baseline aggregate ----
        boot[ds] = {}
        for name, pred in (("vote_r1", vote(p1)), ("borda_r1", margin_borda(m1, t1, C))):
            m, lo, hi = paired_bootstrap_delta(final, pred, labels)
            boot[ds][f"ours_vs_{name}"] = [m, lo, hi]
        for r, seed in enumerate(seeds):
            m, lo, hi = paired_bootstrap_delta(final, store[r]["preds"], labels)
            boot[ds][f"ours_vs_ttc_seed{seed}"] = [m, lo, hi]

        print(f"[{ds}] zs={accuracy(zs_pred, labels):.2f} "
              f"ttc={np.mean([accuracy(store[r]['preds'], labels) for r in range(R)]):.2f} "
              f"borda_r1={accuracy(margin_borda(m1, t1, C), labels):.2f} "
              f"ours={ours_acc:.2f}", flush=True)

    with open(OUT / "final_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "paired_bootstrap.json", "w") as f:
        json.dump(boot, f, indent=2)
    print("saved:", OUT / "final_runs.csv", OUT / "paired_bootstrap.json")


if __name__ == "__main__":
    main()
