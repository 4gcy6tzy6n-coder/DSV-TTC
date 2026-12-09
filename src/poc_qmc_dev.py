"""Test Quasi-Monte Carlo / Class-Stratified Canonical Stream Scheduling (QMC-TTC)
on the 4 DEV datasets ONLY (dtd, eurosat, oxfordiiitpet, flowers102).

Idea:
Sequential TTC fails under correlated streams (Dirichlet / class-sorted) AND exhibits
high variance under i.i.d. random streams because random/clumped arrival causes
asymmetric class memory updates.
A deterministic, label-free, 100% order-invariant Stratified Round-Robin (QMC) schedule:
  1. Groups samples by zero-shot top-1 class c (or consensus class in round 2)
  2. Within each class c, orders samples by descending reliability/confidence (or stratified cyclic shift)
  3. Interleaves classes evenly (fractional rank r_i = (rank_within_class + phase_c) / n_c)
     so EVERY class progresses through its confidence curriculum in perfect lockstep!
"""
import time
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, accuracy, load_dataset
from rc_ttc import _zca_apply, _zca_fit, run_stream
from poc_icml_breakthrough import borda_agg, canonical_order, soft_agg


def stratified_qmc_order(feats_mem, logits, pseudo_labels=None, conf_score=None,
                         phase_seed: int = 0, reverse_within: bool = False,
                         within_mode: str = "conf_desc"):
    """100% input-order-invariant QMC class-stratified schedule.

    Every class c spreads its n_c samples uniformly on [0, 1) at positions
        u_i = (rank_within_c + offset_c) / n_c
    so all classes update in lockstep with zero clumping!
    """
    N = len(logits)
    # Canonical tie-breaker independent of input order
    canon = canonical_order(feats_mem, logits)
    inv_canon = np.empty(N, dtype=np.int64)
    inv_canon[canon] = np.arange(N)

    if pseudo_labels is None:
        pseudo_labels = logits.argmax(axis=1)
    if conf_score is None:
        part = np.partition(logits, -2, axis=1)
        conf_score = (part[:, -1] - part[:, -2]).astype(np.float64)  # zero-shot margin gap!

    C = logits.shape[1]
    rng = np.random.default_rng(3407 + phase_seed)
    # Canonical class offsets (depends ONLY on class id c and phase_seed, NEVER on input order!)
    class_phase = rng.random(C)
    class_perm = rng.permutation(C)

    u = np.empty(N, dtype=np.float64)
    for c in range(C):
        idx = np.where(pseudo_labels == c)[0]
        nc = idx.size
        if nc == 0:
            continue
        if within_mode == "conf_desc":
            # Sort descending by conf_score, tie-break by canonical rank
            sub_ord = np.lexsort((inv_canon[idx], -conf_score[idx]))
            if reverse_within:
                sub_ord = sub_ord[::-1]
        elif within_mode == "conf_asc":
            sub_ord = np.lexsort((inv_canon[idx], conf_score[idx]))
        elif within_mode == "canon_shuffle":
            # Deterministic canonical order first, then pseudo-random shuffle within class
            c_ord = idx[np.argsort(inv_canon[idx])]
            sub_perm = rng.permutation(nc)
            idx = c_ord
            sub_ord = sub_perm
        elif within_mode == "interleaved_strata":
            # Split into strata by confidence, interleave high/mid/low smoothly
            sub_ord = np.lexsort((inv_canon[idx], -conf_score[idx]))
            # bit-reversal / golden-ratio permutation of ranks for low-discrepancy coverage!
            ranks = np.arange(nc, dtype=np.float64)
            phi = 0.6180339887498949
            u_local = (ranks * phi + class_phase[c]) % 1.0
            u[idx[sub_ord]] = u_local
            continue
        else:
            raise ValueError(within_mode)

        ranks = np.arange(nc, dtype=np.float64)
        u[idx[sub_ord]] = (ranks + class_phase[c]) / float(nc)

    # Final order by u, tie-broken canonically
    return np.lexsort((inv_canon, u))


def run_qmc_rcttc(feats, weights, R=5, rounds=2, within_mode="interleaved_strata",
                  agree_thr=0.6, init_rank="vote_x_prob", multi_m=None,
                  agg_rule="borda", use_r1_plus_r2=False):
    feats = np.asarray(feats, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    N = feats.shape[0]
    logits = (feats @ weights.T * 100.0).astype(np.float32)
    mu, W = _zca_fit(feats)
    X = _zca_apply(feats, mu, W)
    m_list = multi_m if multi_m is not None else [16] * R

    orders_r1 = [stratified_qmc_order(X, logits, phase_seed=r, within_mode=within_mode)
                 for r in range(R)]
    r1 = [run_stream(feats, weights, order=orders_r1[r], memory_size=m_list[r], want_margins=True)
          for r in range(R)]
    top_n = r1[0]["top_n"]
    if rounds == 1:
        if agg_rule == "borda":
            return borda_agg([x["margins"] for x in r1], top_n)
        return soft_agg([x["margins"] for x in r1], top_n)[0]

    cons_label, probs = soft_agg([x["margins"] for x in r1], top_n)
    cons_prob = probs[np.arange(N), probs.argmax(axis=1)]
    vote_share = np.mean([x["preds"] == cons_label for x in r1], axis=0)
    mean_rel = np.mean([x["reliability"] for x in r1], axis=0)

    if init_rank == "vote_x_prob":
        conf = np.where(vote_share >= agree_thr, vote_share + 0.5 * cons_prob, -1.0).astype(np.float32)
        min_c = 0.0
    elif init_rank == "vote_x_rel":
        r_norm = mean_rel / (np.median(mean_rel) + 1e-8)
        conf = np.where(vote_share >= agree_thr, vote_share + 0.25 * np.tanh(r_norm), -1.0).astype(np.float32)
        min_c = 0.0
    elif init_rank == "vote":
        conf = vote_share.astype(np.float32)
        min_c = agree_thr
    elif init_rank == "prob_only":
        conf = np.where(vote_share >= agree_thr, cons_prob, -1.0).astype(np.float32)
        min_c = 0.0

    # Round 2: QMC schedules stratified by CONSENSUS labels & confidence!
    orders_r2 = [
        stratified_qmc_order(X, logits, pseudo_labels=cons_label, conf_score=cons_prob,
                             phase_seed=100 + r, within_mode=within_mode)
        for r in range(R)
    ]
    r2 = [
        run_stream(feats, weights, order=orders_r2[r], memory_size=m_list[r],
                   want_margins=True, init_mode="consensus",
                   init_assign=cons_label, init_conf=conf, init_min_conf=min_c)
        for r in range(R)
    ]
    use_m = ([x["margins"] for x in r1] + [x["margins"] for x in r2]) if use_r1_plus_r2 else [x["margins"] for x in r2]
    if agg_rule == "borda":
        return borda_agg(use_m, top_n)
    return soft_agg(use_m, top_n)[0]


def main():
    data = {ds: load_dataset(ds, "ViT-B16") for ds in DEV_DATASETS}

    def run_cfg(name, fn):
        t0 = time.time()
        accs = {}
        for ds in DEV_DATASETS:
            feats, labels, weights = data[ds]
            preds = fn(feats, weights)
            accs[ds] = accuracy(preds, labels)
        vals = [accs[d] for d in DEV_DATASETS]
        print(f"{name:<48} | " + " | ".join(f"{v:6.2f}" for v in vals) + f" | Mean={np.mean(vals):6.2f} ({time.time()-t0:.2f}s)", flush=True)

    print(f"{'QMC / Class-Stratified Order-Invariant Sweep':<48} | {'DTD':>6} | {'ESAT':>6} | {'Pets':>6} | {'Flwr':>6} | {'Mean':>12}")
    print("-" * 100)
    print(f"{'[Ref] TTC (i.i.d. mean, 1 pass)':<48} |  55.27 |  62.23 |  92.12 |  76.70 | Mean= 71.58")
    print(f"{'[Ref] TTC (dir_0.01 non-iid, 1 pass)':<48} |  54.81 |  51.78 |  91.15 |  75.98 | Mean= 68.43")
    print(f"{'[Ref] TTC-Agg-5x (5 passes)':<48} |  55.50 |  62.94 |  92.67 |  77.34 | Mean= 72.11")
    print(f"{'[Ref] RC-TTC [ICME] (10 passes)':<48} |  55.56 |  63.57 |  92.72 |  77.67 | Mean= 72.38")
    print("-" * 100)

    # 1-pass QMC (ZERO extra compute vs vanilla TTC, 100% order-invariant!)
    run_cfg("QMC-TTC 1-pass (conf_desc, 1 pass!)", lambda f, w: run_qmc_rcttc(f, w, R=1, rounds=1, within_mode="conf_desc"))
    run_cfg("QMC-TTC 1-pass (interleaved_strata, 1 pass!)", lambda f, w: run_qmc_rcttc(f, w, R=1, rounds=1, within_mode="interleaved_strata"))
    run_cfg("QMC-TTC 1-pass (canon_shuffle, 1 pass!)", lambda f, w: run_qmc_rcttc(f, w, R=1, rounds=1, within_mode="canon_shuffle"))

    # 2-pass QMC (R=1, T=2: only 2 passes!)
    run_cfg("QMC-RC R=1 T=2 (2 pass, conf_desc)", lambda f, w: run_qmc_rcttc(f, w, R=1, rounds=2, within_mode="conf_desc", agree_thr=0.5))
    run_cfg("QMC-RC R=1 T=2 (2 pass, interleaved)", lambda f, w: run_qmc_rcttc(f, w, R=1, rounds=2, within_mode="interleaved_strata", agree_thr=0.5))

    # 6-pass QMC (R=3, T=2)
    run_cfg("QMC-RC R=3 T=2 (6 pass, conf_desc)", lambda f, w: run_qmc_rcttc(f, w, R=3, rounds=2, within_mode="conf_desc"))
    run_cfg("QMC-RC R=3 T=2 (6 pass, interleaved)", lambda f, w: run_qmc_rcttc(f, w, R=3, rounds=2, within_mode="interleaved_strata"))
    run_cfg("QMC-RC R=3 T=2 (6 pass, canon_shuffle)", lambda f, w: run_qmc_rcttc(f, w, R=3, rounds=2, within_mode="canon_shuffle"))

    # 10-pass QMC (R=5, T=2 — equal compute to RC-TTC & Agg-10x!)
    run_cfg("QMC-RC R=5 T=2 (10 pass, conf_desc)", lambda f, w: run_qmc_rcttc(f, w, R=5, rounds=2, within_mode="conf_desc"))
    run_cfg("QMC-RC R=5 T=2 (10 pass, interleaved)", lambda f, w: run_qmc_rcttc(f, w, R=5, rounds=2, within_mode="interleaved_strata"))
    run_cfg("QMC-RC R=5 T=2 (10 pass, canon_shuffle)", lambda f, w: run_qmc_rcttc(f, w, R=5, rounds=2, within_mode="canon_shuffle"))
    run_cfg("QMC-RC R=5 T=2 (interleaved, soft_agg)", lambda f, w: run_qmc_rcttc(f, w, R=5, rounds=2, within_mode="interleaved_strata", agg_rule="soft"))
    run_cfg("QMC-RC R=5 T=2 (conf_desc, multi_m)", lambda f, w: run_qmc_rcttc(f, w, R=5, rounds=2, within_mode="conf_desc", multi_m=[12, 16, 16, 20, 24]))
    run_cfg("QMC-RC R=5 T=2 (interleaved, multi_m)", lambda f, w: run_qmc_rcttc(f, w, R=5, rounds=2, within_mode="interleaved_strata", multi_m=[12, 16, 16, 20, 24]))


if __name__ == "__main__":
    main()
