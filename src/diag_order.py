"""P2 diagnostics: order sensitivity, reliability vs correctness, memory composition.

All test labels are used OFF-LINE for diagnosis statistics only; no result of this
script feeds back into the method's scoring or memory updates.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy, load_dataset, save_json, stream_order  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

OUT = RESULTS_ROOT / "p2"
OUT.mkdir(parents=True, exist_ok=True)

R = 10
SEEDS = list(range(3407, 3407 + R))

summary = {}
per_order_rows = ["dataset,seed,accuracy,zs_accuracy,topk_hit,rel_mean,rel_mean_correct,"
                  "rel_mean_wrong,flips_so_far,writes"]
mem_rows = ["dataset,seed,memory_size,accuracy"]

for ds in DEV_DATASETS:
    feats, labels, weights = load_dataset(ds)
    n, C = len(labels), int(labels.max()) + 1
    logits = (feats @ weights.T * 100.0).astype(np.float32)
    zs_pred = logits.argmax(-1)
    zs_acc = accuracy(zs_pred, labels)

    preds_mat = np.zeros((R, n), dtype=np.int64)
    rels_mat = np.zeros((R, n), dtype=np.float32)
    topn_mat = np.zeros((R, n, 3), dtype=np.int64)
    writes_mat = np.zeros((R, n), dtype=np.int64)
    accs = []

    for r, seed in enumerate(SEEDS):
        order = stream_order(n, seed)
        out = run_stream(feats, weights, order=order)
        preds_mat[r] = out["preds"]
        rels_mat[r] = out["reliability"]
        topn_mat[r] = out["top_n"]
        writes_mat[r] = out["writes"]
        acc = accuracy(out["preds"], labels)
        accs.append(acc)

        topk_hit = float((out["top_n"] == labels[:, None]).any(1).mean() * 100)
        correct = out["preds"] == labels
        rel = out["reliability"]
        per_order_rows.append(
            f"{ds},{seed},{acc:.4f},{zs_acc:.4f},{topk_hit:.4f},"
            f"{rel.mean():.6f},{rel[correct].mean():.6f},{rel[~correct].mean():.6f},"
            f"{int((preds_mat[:r] != out['preds']).any(0).sum()) if r else 0},"
            f"{int(out['writes'].sum())}")
        print(f"[diag] {ds} seed={seed} acc={acc:.2f} topk_hit={topk_hit:.2f} "
              f"rel(c)={rel[correct].mean():.4f} rel(w)={rel[~correct].mean():.4f}")

    # order sensitivity statistics (labels only for offline diagnosis)
    per_sample_mode_correct = np.empty(n)
    flip_counts = np.empty(n)
    for i in range(n):
        p = preds_mat[:, i]
        flip_counts[i] = len(np.unique(p))
    stable_correct = ((preds_mat == labels[None, :]).all(0)).mean() * 100
    stable_wrong = ((preds_mat != labels[None, :]).all(0)).mean() * 100
    unanimous_correct = ((preds_mat == labels[None, :]).all(0)).sum()
    ever_correct = ((preds_mat == labels[None, :]).any(0)).sum()

    # reliability -> correctness diagnostic (AUC of margin gap predicting correctness)
    rel_flat = rels_mat.ravel()
    cor_flat = (preds_mat == labels[None, :]).ravel().astype(np.int64)
    try:
        from sklearn.metrics import roc_auc_score
        rel_auc = float(roc_auc_score(cor_flat, rel_flat))
    except Exception:
        rel_auc = float("nan")

    # memory-size ablation (seed 3407 only, plus 3408/3409 for stability)
    for msize in (8, 16, 32):
        for seed in (3407, 3408, 3409):
            order = stream_order(n, seed)
            out = run_stream(feats, weights, order=order, memory_size=msize)
            mem_rows.append(f"{ds},{seed},{msize},{accuracy(out['preds'], labels):.4f}")

    summary[ds] = {
        "n": n, "classes": C, "zs_acc": zs_acc,
        "order_accs": accs,
        "order_mean": float(np.mean(accs)), "order_std": float(np.std(accs)),
        "order_min": float(np.min(accs)), "order_max": float(np.max(accs)),
        "order_range": float(np.max(accs) - np.min(accs)),
        "stable_correct_pct": stable_correct, "stable_wrong_pct": stable_wrong,
        "unanimous_correct": int(unanimous_correct), "ever_correct": int(ever_correct),
        "mean_distinct_preds_per_sample": float(flip_counts.mean()),
        "samples_with_2plus_preds_pct": float((flip_counts >= 2).mean() * 100),
        "reliability_auc_correctness": rel_auc,
    }
    print(f"[diag] {ds}: mean={summary[ds]['order_mean']:.2f} "
          f"std={summary[ds]['order_std']:.2f} range={summary[ds]['order_range']:.2f} "
          f"relAUC={rel_auc:.3f} ever_correct={ever_correct}/{n}")

(OUT / "diag_per_order.csv").write_text("\n".join(per_order_rows) + "\n")
(OUT / "diag_memory_size.csv").write_text("\n".join(mem_rows) + "\n")
save_json(summary, OUT / "diag_summary.json")
print("\nsaved:", OUT / "diag_per_order.csv", OUT / "diag_memory_size.csv", OUT / "diag_summary.json")
