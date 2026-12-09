"""Dev-set prototype benchmark for P06-TTC ICML upgrade.

Tests ONLY the 4 development datasets (dtd, eurosat, oxfordiiitpet, flowers102)
under:
1. i.i.d. random streams (seeds 3407..3411)
2. Non-i.i.d. correlated streams (Dirichlet alpha=0.1, class_sorted, conf_asc, conf_desc)
Compares vanilla TTC, TTC-Agg-5x, RC-TTC, TDA, and our new order-invariant
Sync-TTC / RWS-TTC variants!
"""
import time
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, accuracy, load_dataset, stream_order
from rc_ttc import run_stream
from icml_ttc import make_stream_order, run_sync_ttc, run_tda


def borda_agg(runs_margins, top_n):
    N, K = top_n.shape
    scores = np.zeros((N, K), dtype=np.float64)
    for m in runs_margins:
        ranks = np.argsort(np.argsort(m, axis=1), axis=1)
        scores += (K - ranks)
    return top_n[np.arange(N), scores.argmax(axis=1)]


def run_rcttc_5(feats, weights, orders):
    """Our previous ICME RC-TTC (R=5 -> consensus >=0.6 -> R=5 -> Borda)."""
    r1 = [run_stream(feats, weights, order=o, want_margins=True) for o in orders]
    N, K = r1[0]["top_n"].shape
    C = weights.shape[0]
    top_n = r1[0]["top_n"]
    # consensus
    probs_sum = np.zeros((N, K), dtype=np.float64)
    for res in r1:
        m = res["margins"]
        sd = np.maximum(m.std(axis=1, keepdims=True), 1e-4)
        z = -(m - m.min(axis=1, keepdims=True)) / sd
        e = np.exp(np.clip(z, -30, 0))
        probs_sum += e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)
    cons_k = probs_sum.argmax(axis=1)
    cons_label = top_n[np.arange(N), cons_k]
    votes = np.mean([res["preds"] == cons_label for res in r1], axis=0)
    r2 = [
        run_stream(feats, weights, order=o, want_margins=True,
                   init_mode="consensus", init_assign=cons_label,
                   init_conf=votes.astype(np.float32), init_min_conf=0.6)
        for o in orders
    ]
    preds = borda_agg([x["margins"] for x in r2], top_n)
    borda_r1 = borda_agg([x["margins"] for x in r1], top_n)
    return preds, borda_r1, [x["preds"] for x in r1]


def main():
    seeds = [3407, 3408, 3409, 3410, 3411]
    data = {ds: load_dataset(ds, "ViT-B16") for ds in DEV_DATASETS}

    print("=== PART 1: STREAM ORDER REGIME STRESS TEST (Vanilla TTC vs TDA) ===")
    regimes = [
        ("iid", {}),
        ("dir_0.5", {"regime": "dirichlet", "alpha": 0.5}),
        ("dir_0.1", {"regime": "dirichlet", "alpha": 0.1}),
        ("dir_0.01", {"regime": "dirichlet", "alpha": 0.01}),
        ("cls_sort", {"regime": "class_sorted"}),
        ("conf_asc", {"regime": "conf_asc"}),
        ("conf_desc", {"regime": "conf_desc"}),
    ]
    header = f"{'Dataset':<14} | {'ZS':>5} | " + " | ".join(f"{r[0]:>11}" for r in regimes)
    print(header)
    print("-" * len(header))
    for ds in DEV_DATASETS:
        feats, labels, weights = data[ds]
        logits = (feats @ weights.T) * 100.0
        zs = accuracy(logits.argmax(axis=1), labels)
        row = f"{ds:<14} | {zs:5.2f}"
        for name, kw in regimes:
            reg = kw.get("regime", "iid")
            alpha = kw.get("alpha", 0.1)
            use_seeds = [3407] if reg in ("conf_asc", "conf_desc") else seeds
            accs = []
            for s in use_seeds:
                o = make_stream_order(labels, logits, regime=reg, seed=s, alpha=alpha)
                res = run_stream(feats, weights, order=o, want_margins=False)
                accs.append(accuracy(res["preds"], labels))
            if len(accs) == 1:
                row += f" | {accs[0]:11.2f}"
            else:
                row += f" | {np.mean(accs):5.2f}±{np.std(accs):4.2f}"
        print(row)

    print("\n=== PART 2: ORDER-INVARIANT SYNC-TTC / RWS-TTC SWEEP ON DEV DATASETS ===")
    # Reference baselines (i.i.d. 5 orders)
    ref_rows = {}
    for ds in DEV_DATASETS:
        feats, labels, weights = data[ds]
        orders = [stream_order(len(labels), s) for s in seeds]
        t0 = time.time()
        rc_pred, b5_pred, r1_preds = run_rcttc_5(feats, weights, orders)
        t_rc = time.time() - t0
        ref_rows[ds] = {
            "ttc_mean": float(np.mean([accuracy(p, labels) for p in r1_preds])),
            "ttc_worst": float(np.min([accuracy(p, labels) for p in r1_preds])),
            "agg5": accuracy(b5_pred, labels),
            "rc_ttc": accuracy(rc_pred, labels),
            "t_rc": t_rc,
        }

    def show_row(name, accs, elapsed=None):
        vals = [accs[ds] for ds in DEV_DATASETS]
        tstr = f" ({elapsed:.2f}s)" if elapsed is not None else ""
        print(f"{name:<38} | " + " | ".join(f"{v:6.2f}" for v in vals) + f" | Mean={np.mean(vals):6.2f}{tstr}")

    print(f"{'Method':<38} | {'DTD':>6} | {'ESAT':>6} | {'Pets':>6} | {'Flwr':>6} | {'Mean':>11}")
    print("-" * 88)
    show_row("TTC (i.i.d. mean, 1 pass)", {d: ref_rows[d]["ttc_mean"] for d in DEV_DATASETS})
    show_row("TTC (i.i.d. worst, 1 pass)", {d: ref_rows[d]["ttc_worst"] for d in DEV_DATASETS})
    show_row("TTC-Agg-5x (5 passes)", {d: ref_rows[d]["agg5"] for d in DEV_DATASETS})
    show_row("RC-TTC [ICME] (10 passes)", {d: ref_rows[d]["rc_ttc"] for d in DEV_DATASETS},
             sum(ref_rows[d]["t_rc"] for d in DEV_DATASETS))

    # Verify strict order invariance first!
    f0, l0, w0 = data["eurosat"]
    o_a = make_stream_order(l0, None, regime="iid", seed=3407)
    o_b = make_stream_order(l0, None, regime="class_sorted", seed=9999)
    p_a = run_sync_ttc(f0, w0, rounds=3, order=o_a)["preds"]
    p_b = run_sync_ttc(f0, w0, rounds=3, order=o_b)["preds"]
    print(f"\n[Permutation invariance check on EuroSAT iid vs class_sorted]: diff={int((p_a != p_b).sum())} / {len(l0)}")

    variants = [
        ("Sync-TTC T=1 (topk, 1 pass)", dict(rounds=1, init_mode="topk")),
        ("Sync-TTC T=2 (topk, rel, last)", dict(rounds=2, init_mode="topk", rank_by="rel", agg_rounds="last")),
        ("Sync-TTC T=3 (topk, rel, last)", dict(rounds=3, init_mode="topk", rank_by="rel", agg_rounds="last")),
        ("Sync-TTC T=5 (topk, rel, last)", dict(rounds=5, init_mode="topk", rank_by="rel", agg_rounds="last")),
        ("Sync-TTC T=3 (topk, neg_m, last)", dict(rounds=3, init_mode="topk", rank_by="neg_margin", agg_rounds="last")),
        ("Sync-TTC T=3 (topk, prob, last)", dict(rounds=3, init_mode="topk", rank_by="prob", agg_rounds="last")),
        ("Sync-TTC T=3 (topk, rxconf, last)", dict(rounds=3, init_mode="topk", rank_by="rel_x_conf", agg_rounds="last")),
        ("Sync-TTC T=3 (top1, rel, last)", dict(rounds=3, init_mode="top1", rank_by="rel", agg_rounds="last")),
        ("Sync-TTC T=3 (topk, rel, borda_late)", dict(rounds=3, init_mode="topk", rank_by="rel", agg_rounds="borda_late")),
        ("Sync-TTC T=4 (topk, rel, borda_late)", dict(rounds=4, init_mode="topk", rank_by="rel", agg_rounds="borda_late")),
        ("Sync-TTC T=4 (topk, rel, mmean_late)", dict(rounds=4, init_mode="topk", rank_by="rel", agg_rounds="margin_mean_late")),
        ("Sync-TTC T=3 (consist gate)", dict(rounds=3, init_mode="topk", rank_by="rel", require_consistent=True)),
        ("Sync-TTC T=4 (consist gate, borda)", dict(rounds=4, init_mode="topk", rank_by="rel", require_consistent=True, agg_rounds="borda_late")),
        ("Sync-TTC T=3 (gate q=0.3)", dict(rounds=3, init_mode="topk", rank_by="rel", gate_quantile=0.3)),
        ("RWS-TTC T=3 (w=rel_norm t=1)", dict(rounds=3, init_mode="topk", rank_by="rel", weight_mode="rel_norm", weight_temp=1.0)),
        ("RWS-TTC T=3 (w=rel_sig t=1)", dict(rounds=3, init_mode="topk", rank_by="rel", weight_mode="rel_sig", weight_temp=1.0)),
        ("RWS-TTC T=3 (w=prob t=1)", dict(rounds=3, init_mode="topk", rank_by="rel", weight_mode="prob", weight_temp=1.0)),
        ("RWS-TTC T=4 (w=rel_norm, borda_late)", dict(rounds=4, init_mode="topk", rank_by="rel", weight_mode="rel_norm", agg_rounds="borda_late")),
        ("RWS-TTC T=4 (w=prob, mmean_late)", dict(rounds=4, init_mode="topk", rank_by="rel", weight_mode="prob", agg_rounds="margin_mean_late")),
        ("RWS-TTC T=4 (w=rel_norm, consist)", dict(rounds=4, init_mode="topk", rank_by="rel", weight_mode="rel_norm", require_consistent=True, agg_rounds="borda_late")),
    ]
    print()
    for name, kw in variants:
        t0 = time.time()
        accs = {}
        for ds in DEV_DATASETS:
            feats, labels, weights = data[ds]
            out = run_sync_ttc(feats, weights, **kw)
            accs[ds] = accuracy(out["preds"], labels)
        show_row(name, accs, time.time() - t0)


if __name__ == "__main__":
    main()
