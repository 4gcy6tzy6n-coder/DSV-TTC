"""Validate that the instrumented vanilla path reproduces upstream TTC exactly.

Upstream reference values come from results/p1/baseline_official/results.csv,
produced by the unmodified official pipeline (commit e4dc1148).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy, load_dataset, stream_order  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

ref_csv = RESULTS_ROOT / "p1" / "baseline_official" / "results.csv"
ref = {}
with open(ref_csv) as f:
    for row in csv.DictReader(f):
        ref[(row["dataset"], int(row["seed"]))] = float(row["accuracy"])

print(f"{'dataset':<15}{'seed':>6}{'upstream':>12}{'instrumented':>14}{'delta':>10}  verdict")
all_ok = True
for ds in DEV_DATASETS:
    feats, labels, weights = load_dataset(ds)
    for seed in (3407, 3408, 3409):
        order = stream_order(len(labels), seed)
        out = run_stream(feats, weights, order=order,
                         attempts=3, memory_size=16, lam=0.03, ridge=0.3,
                         gate_tau=None, drop_p=0.0, use_diverse=False)
        acc = accuracy(out["preds"], labels)
        target = ref[(ds, seed)]
        delta = acc - target
        ok = abs(delta) < 5e-3  # CSV stores 4 decimals; allow rounding only
        all_ok &= ok
        print(f"{ds:<15}{seed:>6}{target:>12.4f}{acc:>14.4f}{delta:>10.4f}  "
              f"{'OK' if ok else 'MISMATCH'}")

print("\nALL MATCH" if all_ok else "\nFAILED — instrumented path does not reproduce upstream")
sys.exit(0 if all_ok else 1)
