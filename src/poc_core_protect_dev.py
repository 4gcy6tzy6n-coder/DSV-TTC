"""Test fixing the Round-2 confidence scale mismatch discovered via memory purity audit!

In RC-TTC / Canon-RC:
  - Governed init entries had mem_confidence = vote_share in [0.6, 1.0],
  - While streaming writes use -margins[best] in [1.2, 2.2],
  causing noisy Round-2 streaming writes to EVICT the high-purity governed memory
  (Flowers102 purity dropped 82.4% -> 79.4%, DTD 69.8% -> 68.5%!).

We test on DEV datasets ONLY:
  1. scale_match : set governed init mem_confidence = Round-1 consensus -mean_margin
  2. freeze_core : freeze all governed consensus entries (fixed_size = valid_count, or pure frozen R2!)
  3. anchor_half : freeze top-k (e.g. half or unanimous) governed entries, allow remaining slots to stream
  4. rel_write   : use scale-matched init + consensus-confidence ranking
  5. Also test R=3 (6 passes) and R=5 (10 passes) — ALL 100% STRICTLY ORDER-INVARIANT!
"""
import time
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, accuracy, load_dataset
from rc_ttc import _alloc_memory, _run_loop_v2, _zca_apply, _zca_fit, run_stream
from icml_ttc import _refresh_invs_weighted, _verify_frozen_parallel
from poc_icml_breakthrough import borda_agg, canonical_order, canonical_permutations, soft_agg


def run_governed_r2(feats, weights, order, cons_label, rank_score, init_conf_vals,
                    admit_mask, memory_size=16, lam=0.03, ridge=0.3, attempts=3,
                    freeze_mode="none", freeze_frac=0.5):
    """Run one Round-2 pass with scale-matched or anchored/frozen governed memory."""
    feats = np.asarray(feats, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    order = np.asarray(order)
    N, D = feats.shape
    C = weights.shape[0]
    f_ord = feats[order]
    logits = (f_ord @ weights.T * 100.0).astype(np.float32)
    mu, W = _zca_fit(f_ord)
    X = _zca_apply(f_ord, mu, W)
    top_n = np.ascontiguousarray(np.argsort(logits, axis=-1)[:, -attempts:][:, ::-1].astype(np.int64))

    cl = cons_label[order]
    rs = rank_score[order]
    ic = init_conf_vals[order]
    am = admit_mask[order]

    mf, mc, vc, inv_c, cv = _alloc_memory(C, D, memory_size)
    anchor_w = np.float32(0.375 * (attempts - 1))
    min_vk = min(8, memory_size)

    for c in range(C):
        idx = np.where((cl == c) & am)[0]
        if idx.size == 0:
            continue
        sc = rs[idx]
        if idx.size > memory_size:
            keep = np.argpartition(-sc, memory_size)[:memory_size]
            idx = idx[keep]
            sc = sc[keep]
        # Sort descending by rank_score so top-k slots [0..fixed_size) are the MOST reliable!
        srt = np.argsort(-sc)
        idx = idx[srt]
        m = idx.size
        mf[c, :m] = X[idx]
        mc[c, :m] = ic[idx]
        vc[c] = m
    cv[:] = False

    if freeze_mode == "frozen":
        # Pure frozen parallel verification on the governed memory (ZERO streaming drift, 10x faster!)
        mw = np.ones((C, memory_size), dtype=np.float32)
        inv_all = _refresh_invs_weighted(mf, mw, vc, np.float32(ridge), memory_size)
        preds, margins, rels = _verify_frozen_parallel(
            X, logits, top_n, mf, inv_all, vc,
            attempts, np.float32(lam), np.float32(ridge), anchor_w, memory_size, min_vk)
    else:
        if freeze_mode == "none":
            fixed_size = 0
        elif freeze_mode == "anchor":
            fixed_size = int(round(memory_size * freeze_frac))
        elif freeze_mode == "full_lock":
            fixed_size = memory_size
        else:
            raise ValueError(freeze_mode)
        gate_taus = np.full(N, -np.inf, dtype=np.float32)
        drop_draws = np.ones(N, dtype=np.float32)
        preds, margins, rels, _ = _run_loop_v2(
            X, logits, top_n, mf, mc, vc, inv_c, cv,
            attempts, np.float32(lam), np.float32(ridge), anchor_w,
            memory_size, fixed_size, min_vk,
            gate_taus, drop_draws, np.float32(0.0), np.float32(0.98), False, True)

    inv = np.empty_like(order)
    inv[order] = np.arange(N)
    return {"preds": preds[inv], "margins": margins[inv], "top_n": top_n[inv]}


def main():
    data = {ds: load_dataset(ds, "ViT-B16") for ds in DEV_DATASETS}

    # Precompute canonical Round-1 (R=5) once per dev dataset
    r1_cache = {}
    for ds in DEV_DATASETS:
        feats, labels, weights = data[ds]
        N = len(labels)
        logits = (feats @ weights.T * 100.0).astype(np.float32)
        mu, W = _zca_fit(feats)
        X = _zca_apply(feats, mu, W)
        canon = canonical_order(X, logits)
        orders5 = canonical_permutations(N, 5, canon, base_seed=3407)
        r1 = [run_stream(feats, weights, order=o, want_margins=True) for o in orders5]
        r1_cache[ds] = (orders5, r1)

    def eval_variant(name, R, freeze_mode, conf_scale, rank_mode="vote_x_prob",
                     agree_thr=0.6, freeze_frac=0.5, include_r1=False, agg="borda",
                     r2_single_frozen=False):
        t0 = time.time()
        accs = {}
        for ds in DEV_DATASETS:
            feats, labels, weights = data[ds]
            N = len(labels)
            orders5, r1_all = r1_cache[ds]
            orders = orders5[:R]
            r1 = r1_all[:R]
            top_n = r1[0]["top_n"]

            cons_label, probs = soft_agg([x["margins"] for x in r1], top_n)
            cons_k = probs.argmax(axis=1)
            cons_prob = probs[np.arange(N), cons_k]
            vote_share = np.mean([x["preds"] == cons_label for x in r1], axis=0)
            # Round-1 mean negative margin for the consensus candidate
            mean_neg_m = np.mean([-x["margins"][np.arange(N), cons_k] for x in r1], axis=0).astype(np.float32)
            admit = vote_share >= agree_thr

            if rank_mode == "vote":
                rscore = vote_share.astype(np.float32)
            elif rank_mode == "vote_x_prob":
                rscore = (vote_share + 0.5 * cons_prob).astype(np.float32)
            elif rank_mode == "neg_margin":
                rscore = mean_neg_m
            elif rank_mode == "vote_x_negm":
                rscore = (vote_share * 2.0 + mean_neg_m).astype(np.float32)

            if conf_scale == "raw_vote":
                ic = rscore
            elif conf_scale == "neg_margin":
                ic = mean_neg_m
            elif conf_scale == "boosted_margin":
                # Scale-matched + slight consensus bonus so noisy newcomers can't evict unanimous core
                ic = (mean_neg_m + 0.25 * vote_share).astype(np.float32)
            elif conf_scale == "inf":
                ic = np.full(N, 1e6, dtype=np.float32)

            if r2_single_frozen:
                # ONLY 1 frozen verification pass in Round 2! (Total = R + 1 passes!!)
                out = run_governed_r2(feats, weights, orders[0], cons_label, rscore, ic, admit,
                                      freeze_mode="frozen")
                if include_r1:
                    ms = [x["margins"] for x in r1] + [out["margins"]] * R
                    preds = borda_agg(ms, top_n) if agg == "borda" else soft_agg(ms, top_n)[0]
                else:
                    preds = out["preds"]
            else:
                r2 = [
                    run_governed_r2(feats, weights, orders[i], cons_label, rscore, ic, admit,
                                    freeze_mode=freeze_mode, freeze_frac=freeze_frac)
                    for i in range(R)
                ]
                ms = ([x["margins"] for x in r1] + [x["margins"] for x in r2]) if include_r1 else [x["margins"] for x in r2]
                preds = borda_agg(ms, top_n) if agg == "borda" else soft_agg(ms, top_n)[0]
            accs[ds] = accuracy(preds, labels)
        vals = [accs[d] for d in DEV_DATASETS]
        print(f"{name:<48} | " + " | ".join(f"{v:6.2f}" for v in vals) + f" | Mean={np.mean(vals):6.2f} ({time.time()-t0:.2f}s)", flush=True)

    print(f"{'Round-2 Core Protection / Scale-Match Sweep':<48} | {'DTD':>6} | {'ESAT':>6} | {'Pets':>6} | {'Flwr':>6} | {'Mean':>12}")
    print("-" * 100)
    print(f"{'[Ref] TTC (i.i.d. mean, 1 pass)':<48} |  55.27 |  62.23 |  92.12 |  76.70 | Mean= 71.58")
    print(f"{'[Ref] TTC-Agg-5x (5 passes)':<48} |  55.50 |  62.94 |  92.67 |  77.34 | Mean= 72.11")
    print(f"{'[Ref] RC-TTC [ICME] (10 passes)':<48} |  55.56 |  63.57 |  92.72 |  77.67 | Mean= 72.38")
    print("-" * 100)

    # FAST R+1 = 6 passes (R=5 round-1 + 1 frozen governed round-2 pass!)
    eval_variant("Fast-Gov R=5+1 (6p, frozen R2, vote_x_prob)", 5, "frozen", "neg_margin", "vote_x_prob", r2_single_frozen=True)
    eval_variant("Fast-Gov R=5+1 (6p, frozen R2, neg_margin)", 5, "frozen", "neg_margin", "neg_margin", r2_single_frozen=True)
    eval_variant("Fast-Gov R=5+1 (6p, frozen R2, vote_x_negm)", 5, "frozen", "neg_margin", "vote_x_negm", r2_single_frozen=True)
    eval_variant("Fast-Gov R=5+1 (6p, R1+R2 frozen, borda)", 5, "frozen", "neg_margin", "vote_x_prob", r2_single_frozen=True, include_r1=True)

    # R=5, T=2 (10 passes) with scale-matched confidence & core anchoring!
    eval_variant("Canon-RC (10p, scale=neg_m, rank=vxp)", 5, "none", "neg_margin", "vote_x_prob")
    eval_variant("Canon-RC (10p, scale=neg_m, rank=vxnegm)", 5, "none", "neg_margin", "vote_x_negm")
    eval_variant("Canon-RC (10p, scale=boost, rank=vxp)", 5, "none", "boosted_margin", "vote_x_prob")
    eval_variant("Canon-RC (10p, scale=boost, rank=vxnegm)", 5, "none", "boosted_margin", "vote_x_negm")
    eval_variant("Canon-RC (10p, anchor 25%, scale=neg_m)", 5, "anchor", "neg_margin", "vote_x_prob", freeze_frac=0.25)
    eval_variant("Canon-RC (10p, anchor 50%, scale=neg_m)", 5, "anchor", "neg_margin", "vote_x_prob", freeze_frac=0.50)
    eval_variant("Canon-RC (10p, anchor 75%, scale=neg_m)", 5, "anchor", "neg_margin", "vote_x_prob", freeze_frac=0.75)
    eval_variant("Canon-RC (10p, full_lock, rank=vxp)", 5, "full_lock", "inf", "vote_x_prob")
    eval_variant("Canon-RC (10p, scale=neg_m, soft agg)", 5, "none", "neg_margin", "vote_x_prob", agg="soft")
    eval_variant("Canon-RC (10p, anchor 50%, rank=vxnegm)", 5, "anchor", "neg_margin", "vote_x_negm", freeze_frac=0.50)

    # Also test R=3 (6 passes total!) with scale-matched / anchored core!
    eval_variant("Canon-RC R=3 (6p, scale=neg_m, rank=vxp)", 3, "none", "neg_margin", "vote_x_prob")
    eval_variant("Canon-RC R=3 (6p, anchor 50%, scale=neg_m)", 3, "anchor", "neg_margin", "vote_x_prob", freeze_frac=0.50)
    eval_variant("Canon-RC R=3 (6p, scale=boost, rank=vxnegm)", 3, "none", "boosted_margin", "vote_x_negm")


if __name__ == "__main__":
    main()
