"""E4 ablations for consensus-gated memory init: gate quantile, label source,
equal-budget random gate, confidence-only selection, capacity control."""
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
    return np.mean(accs), accuracy(margin_borda(margins, topn, C), labels), accs


def main():
    for ds in DEV_DATASETS:
        feats, labels, weights = load_dataset(ds)
        n = len(labels)
        C = int(labels.max()) + 1
        d = dict(np.load(CACHE / f"{ds}_orders.npz"))

        ev = evidence_softmax(d["margins"][:R], d["topn"][:R], C)
        agg = ev.mean(axis=0)
        cons = agg.argmax(axis=1).astype(np.int64)
        cons_conf = agg[np.arange(n), cons].astype(np.float32)

        logits = (feats @ weights.T * 100.0).astype(np.float32)
        e_zs = np.exp(logits - logits.max(axis=1, keepdims=True))
        p_zs = e_zs / e_zs.sum(axis=1, keepdims=True)
        clip_lab = logits.argmax(-1).astype(np.int64)
        clip_conf = p_zs[np.arange(n), clip_lab].astype(np.float32)

        results = {}
        for q in (0.25, 0.5, 0.75):
            tau = float(np.quantile(cons_conf, q))
            results[f"cons_gate_q{q}"] = run_variant(
                feats, weights, labels, n, C,
                dict(init_mode="consensus", init_assign=cons,
                     init_conf=cons_conf, init_min_conf=tau))
        tau_clip = float(np.quantile(clip_conf, 0.5))
        results["clip_gate_q0.5"] = run_variant(
            feats, weights, labels, n, C,
            dict(init_mode="consensus", init_assign=clip_lab,
                 init_conf=clip_conf, init_min_conf=tau_clip))
        results["topk_conf_gate"] = run_variant(
            feats, weights, labels, n, C,
            dict(init_mode="topk_gated",
                 init_min_conf=float(np.quantile(
                     np.sort(0.03 * (feats @ weights.T * 100.0)[
                         np.arange(n)[:, None], d["topn"][0]] /
                             np.arange(1, 4)[None, :]).ravel(), 0.5))))
        results["topk_cap8"] = run_variant(
            feats, weights, labels, n, C, dict(memory_size=8))
        # equal-budget random gate on consensus labels (3 repeats)
        rnd_accs, rnd_bordas = [], []
        for rep in range(3):
            rng = np.random.default_rng(rep)
            keep = (rng.random(n) < 0.5).astype(np.float32)
            s, b, _ = run_variant(
                feats, weights, labels, n, C,
                dict(init_mode="consensus", init_assign=cons,
                     init_conf=keep, init_min_conf=0.5))
            rnd_accs.append(s)
            rnd_bordas.append(b)
        results["cons_randgate"] = (float(np.mean(rnd_accs)), float(np.mean(rnd_bordas)), [])

        print(f"\n[{ds}]")
        for k, (single, borda, _) in results.items():
            print(f"  {k:<18} single={single:.2f} borda@R{R}={borda:.2f}")


if __name__ == "__main__":
    main()
