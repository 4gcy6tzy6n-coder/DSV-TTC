"""Consolidated ablation table on DEV datasets (single source of truth -> CSV)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy, load_dataset, stream_order  # noqa: E402
from explore_agg import evidence_softmax, rel_weights  # noqa: E402
from explore_round2 import margin_borda, vote  # noqa: E402
from rc_ttc import run_stream  # noqa: E402

CACHE = RESULTS_ROOT / "p3" / "cache"
OUT = RESULTS_ROOT / "p4" / "ablation.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)
R = 5
SEEDS = list(range(3407, 3407 + R))


def soft_rel(margins, topn, rels, C):
    R_, N, K = margins.shape
    T = margins.std(axis=2, keepdims=True)
    T = np.where(T < 1e-6, 1.0, T)
    e = np.exp(-(margins - margins.min(axis=2, keepdims=True)) / T)
    e = e / e.sum(axis=2, keepdims=True)
    ev = np.zeros((R_, N, C), dtype=np.float64)
    idx = np.broadcast_to(topn[:, :, :, None], (R_, N, K, 1))
    np.put_along_axis(ev.reshape(R_, N, C, 1), idx, e[..., None], axis=2)
    w = rel_weights(rels, "linear")
    return (w[:, :, None] * ev).sum(axis=0).argmax(axis=1).astype(np.int64)


def main():
    rows = ["dataset,config,single_mean,agg_borda,agg_vote,agg_softrel"]
    for ds in DEV_DATASETS:
        feats, labels, weights = load_dataset(ds)
        n = len(labels)
        C = int(labels.max()) + 1
        d = dict(np.load(CACHE / f"{ds}_orders.npz"))
        p1, m1, t1, r1 = d["preds"][:R], d["margins"][:R], d["topn"][:R], d["rels"][:R]

        ev = evidence_softmax(m1, t1, C)
        agg1 = ev.mean(axis=0)
        cons = agg1.argmax(axis=1).astype(np.int64)
        cons_conf = agg1[np.arange(n), cons].astype(np.float32)
        vote_share = (p1 == cons[None, :]).mean(axis=0).astype(np.float32)
        logits = (feats @ weights.T * 100.0).astype(np.float32)
        ez = np.exp(logits - logits.max(axis=1, keepdims=True))
        pz = ez / ez.sum(axis=1, keepdims=True)
        clip_lab = logits.argmax(-1).astype(np.int64)
        clip_conf = pz[np.arange(n), clip_lab].astype(np.float32)
        hyp_conf = 0.03 * logits[np.arange(n)[:, None], t1[0]] / np.arange(1, 4)[None, :]
        hyp_thr = float(np.quantile(hyp_conf, 0.5))

        def run_cfg(**kw):
            preds = np.zeros((R, n), dtype=np.int64)
            marg = np.zeros((R, n, 3), dtype=np.float32)
            topn = np.zeros((R, n, 3), dtype=np.int64)
            rels = np.zeros((R, n), dtype=np.float32)
            accs = []
            for r, seed in enumerate(SEEDS):
                out = run_stream(feats, weights, order=stream_order(n, seed), **kw)
                preds[r] = out["preds"]
                marg[r] = out["margins"]
                topn[r] = out["top_n"]
                rels[r] = out["reliability"]
                accs.append(accuracy(out["preds"], labels))
            return (float(np.mean(accs)),
                    accuracy(margin_borda(marg, topn, C), labels),
                    accuracy(vote(preds), labels),
                    accuracy(soft_rel(marg, topn, rels, C), labels))

        cfgs = {}
        cfgs["ttc_vanilla"] = (float(np.mean([accuracy(p1[r], labels) for r in range(R)])),
                               accuracy(margin_borda(m1, t1, C), labels),
                               accuracy(vote(p1), labels),
                               accuracy(soft_rel(m1, t1, r1, C), labels))
        cfgs["write_gate_q0.5"] = run_cfg(gate_tau=float(np.quantile(r1, 0.5)))
        cfgs["diverse_write"] = run_cfg(use_diverse=True, delta=0.98)
        cfgs["mem_cap8"] = run_cfg(memory_size=8)
        cfgs["topk_conf_gate"] = run_cfg(init_mode="topk_gated", init_min_conf=hyp_thr)
        cfgs["clip_init_gate"] = run_cfg(init_mode="consensus", init_assign=clip_lab,
                                         init_conf=clip_conf,
                                         init_min_conf=float(np.quantile(clip_conf, 0.5)))
        cfgs["cons_init_nogate"] = run_cfg(init_mode="consensus", init_assign=cons)
        for rep in range(3):
            rng = np.random.default_rng(rep)
            rk = (rng.random(n) < 0.5).astype(np.float32)
            cfgs[f"cons_randgate_r{rep}"] = run_cfg(init_mode="consensus", init_assign=cons,
                                                    init_conf=rk, init_min_conf=0.5)
        cfgs["cons_agree_gate"] = run_cfg(init_mode="consensus", init_assign=cons,
                                          init_conf=vote_share, init_min_conf=0.6 - 1e-6)
        comb = (vote_share >= 0.6) & (cons_conf >= np.median(cons_conf))
        cfgs["cons_2factor_gate"] = run_cfg(
            init_mode="consensus", init_assign=cons,
            init_conf=np.where(comb, vote_share * cons_conf, -1.0).astype(np.float32),
            init_min_conf=0.0)
        comb2 = (vote_share * cons_conf).astype(np.float32)
        for q in (0.25, 0.75):
            cfgs[f"cons_sxc_q{q}"] = run_cfg(init_mode="consensus", init_assign=cons,
                                             init_conf=comb2,
                                             init_min_conf=float(np.quantile(comb2, q)))

        for name, (single, b, v, s) in cfgs.items():
            rows.append(f"{ds},{name},{single:.4f},{b:.4f},{v:.4f},{s:.4f}")
        print(f"[{ds}] done", flush=True)

    OUT.write_text("\n".join(rows) + "\n")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
