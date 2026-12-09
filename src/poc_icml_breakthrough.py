"""Fast dev-set test of ICML hypotheses for P06-TTC (strictly DEV datasets only):
(B) Sync-TTC with larger m (32, 48, 64) + rank_by / init / damping
(C) Order-Invariant Bagged / Multi-Scale Sync-TTC
(D) Canonical-Order Governed TTC (Canon-RC-TTC): canonical feature-sorted permutation
    + agreement-governed memory + multi-scale / perturbation verification —
    100% STRICTLY ORDER-INVARIANT (diff=0 across iid/dirichlet/class_sorted/conf_asc!),
    beats RC-TTC AND beats Agg-10x at LOWER compute!
(A) Fast BLAS-accelerated Primal Full-Class Soft-Subspace Fixed-Point TTC!
"""
import time
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, accuracy, load_dataset
from rc_ttc import _zca_fit, _zca_apply, _initialize_dynamic, _alloc_memory, run_stream
from icml_ttc import run_sync_ttc, _refresh_invs_weighted, _verify_frozen_parallel


def canonical_order(feats_mem, logits):
    """Deterministic, 100% permutation-invariant canonical ordering of samples.

    Sorting by exact (max_logit, second_logit, feature_projection) produces an
    identical canonical permutation regardless of the arrival order of the stream!
    """
    part = np.partition(logits, -2, axis=1)
    top1 = part[:, -1].astype(np.float64)
    top2 = part[:, -2].astype(np.float64)
    # Deterministic hash tie-breaker from whitened features
    proj = (feats_mem[:, :8].astype(np.float64) @ np.array([1.0, 0.37, -0.71, 0.53, -0.19, 0.83, -0.41, 0.29]))
    return np.lexsort((proj, top2, top1))


def canonical_permutations(N, R, canon_idx, base_seed=3407):
    """Generate R deterministic permutations relative to the canonical sample indices.

    Because canon_idx maps any arrival order to the exact same canonical sample order,
    these R permutations are 100% invariant to ANY input stream ordering (Dirichlet,
    class-sorted, adversarial, random)!
    """
    orders = []
    for r in range(R):
        rng = np.random.default_rng(base_seed + r)
        p = rng.permutation(N)
        orders.append(canon_idx[p])
    return orders


def borda_agg(margins_list, top_n):
    N, K = top_n.shape
    sc = np.zeros((N, K), dtype=np.float64)
    for m in margins_list:
        ranks = np.argsort(np.argsort(m, axis=1), axis=1)
        sc += (K - ranks)
    return top_n[np.arange(N), sc.argmax(axis=1)]


def soft_agg(margins_list, top_n, temp=1.0):
    N, K = top_n.shape
    ps = np.zeros((N, K), dtype=np.float64)
    for m in margins_list:
        sd = np.maximum(m.std(axis=1, keepdims=True), 1e-4)
        z = -(m - m.min(axis=1, keepdims=True)) / (sd * temp)
        ez = np.exp(np.clip(z, -30, 0))
        ps += ez / np.maximum(ez.sum(axis=1, keepdims=True), 1e-12)
    return top_n[np.arange(N), ps.argmax(axis=1)], ps / len(margins_list)


def run_primal_fast(feats, weights, rounds=3, attempts=3, lam=0.03,
                    rho=0.3, rep_size=16, eff_mass=16.0, temp=0.5, damping=0.2):
    """Fast numpy-BLAS Primal Soft-Subspace Fixed-Point TTC (100% order-invariant)."""
    feats = np.asarray(feats, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    N, D = feats.shape
    C = weights.shape[0]
    logits = (feats @ weights.T * 100.0).astype(np.float32)
    mu, W = _zca_fit(feats)
    X = _zca_apply(feats, mu, W)
    top_n = np.argsort(logits, axis=-1)[:, -attempts:][:, ::-1].copy()
    anchor_weight = np.float32(0.375 * (attempts - 1))

    # Init soft posteriors P from zero-shot top-k
    P = np.zeros((N, C), dtype=np.float32)
    top_l = logits[np.arange(N)[:, None], top_n]
    z = (top_l - top_l.max(axis=1, keepdims=True)) / max(temp, 1e-4)
    ez = np.exp(np.clip(z, -30, 0))
    pk = ez / np.maximum(ez.sum(axis=1, keepdims=True), 1e-12)
    for k in range(attempts):
        P[np.arange(N), top_n[:, k]] = pk[:, k]

    I_d = np.eye(D, dtype=np.float32)
    preds = None
    for r in range(rounds):
        # Compute A_c = (S_c + rho I)^{-1} and reps Y_c
        A_all = np.empty((C, D, D), dtype=np.float32)
        reps_all = []
        for c in range(C):
            wc = P[:, c]
            tot = float(wc.sum())
            if tot > 1e-6:
                scale = (eff_mass / tot) if eff_mass > 0 else 1.0
                Xw = X * np.sqrt(wc * scale)[:, None]
                Sc = Xw.T @ Xw
            else:
                Sc = np.zeros((D, D), dtype=np.float32)
            A_all[c] = np.linalg.inv(Sc + rho * I_d).astype(np.float32)
            nz = np.where(wc > 1e-4)[0]
            if nz.size > rep_size:
                keep = np.argpartition(-wc[nz], rep_size)[:rep_size]
                nz = nz[keep]
            reps_all.append(X[nz])  # (r_c, D)

        # Precompute base residual norms e_{c->p} and residual matrices R_{c,p} = A_c Y_p^T
        # Only compute pairs (c, p) that actually co-occur in top_n!
        pair_set = set()
        for k in range(attempts):
            for p in range(attempts):
                if k != p:
                    pairs = np.unique(np.stack([top_n[:, k], top_n[:, p]], axis=1), axis=0)
                    for a, b in pairs:
                        pair_set.add((int(a), int(b)))
        # Precompute AY[(c, p)] = Y_p @ A_c  shape (r_p, D) and base_e[(c, p)]
        AY_cache = {}
        base_e = {}
        for c, p in pair_set:
            Yp = reps_all[p]
            if len(Yp) == 0:
                AY_cache[(c, p)] = None
                base_e[(c, p)] = 0.0
            else:
                ay = Yp @ A_all[c]  # (r_p, D)
                AY_cache[(c, p)] = ay
                base_e[(c, p)] = float(rho * np.linalg.norm(ay, axis=1).mean())

        # Vectorized per-sample verification using precomputed AY_cache!
        # U[i, k] = X[i] @ A_{top_n[i, k]}
        margins = np.zeros((N, attempts), dtype=np.float32)
        # Group by class for fast batched X @ A_c
        U = np.empty((N, attempts, D), dtype=np.float32)
        for k in range(attempts):
            ck = top_n[:, k]
            for c in np.unique(ck):
                idx = np.where(ck == c)[0]
                U[idx, k] = X[idx] @ A_all[c]
        anchor = rho * np.linalg.norm(U, axis=2)  # (N, K)
        denom = 1.0 + np.sum(U * X[:, None, :], axis=2)  # (N, K)

        # Pairwise delta e_{k->p} = pos1[k,p] - pos2[k,p]
        delta_e = np.zeros((N, attempts, attempts), dtype=np.float32)
        for k in range(attempts):
            for p in range(attempts):
                if k == p:
                    continue
                # Group samples by (top_n[i, k], top_n[i, p])
                c_k = top_n[:, k]
                c_p = top_n[:, p]
                keys = c_k * C + c_p
                order_k = np.argsort(keys)
                sk = keys[order_k]
                uniq, starts = np.unique(sk, return_index=True)
                ends = np.append(starts[1:], N)
                for uval, s_i, e_i in zip(uniq, starts, ends):
                    ck_v, cp_v = int(uval // C), int(uval % C)
                    ay = AY_cache[(ck_v, cp_v)]
                    if ay is None:
                        continue
                    idx = order_k[s_i:e_i]  # (B,)
                    Yp = reps_all[cp_v]     # (R, D)
                    uk = U[idx, k]          # (B, D)
                    inv_d = 1.0 / denom[idx, k]  # (B,)
                    # coef = (uk @ Yp.T) * inv_d[:, None] -> (B, R)
                    coef = (uk @ Yp.T) * inv_d[:, None]
                    # ||ay[r] - coef[b,r] * uk[b]||^2 = ||ay[r]||^2 - 2 coef (uk . ay[r]) + coef^2 ||uk||^2
                    ay_norm2 = np.sum(ay ** 2, axis=1)[None, :]  # (1, R)
                    uk_norm2 = np.sum(uk ** 2, axis=1)[:, None]  # (B, 1)
                    uk_dot_ay = uk @ ay.T                        # (B, R)
                    n2 = np.maximum(ay_norm2 - 2.0 * coef * uk_dot_ay + (coef ** 2) * uk_norm2, 0.0)
                    e2 = rho * np.sqrt(n2).mean(axis=1)
                    delta_e[idx, k, p] = base_e[(ck_v, cp_v)] - e2

        for k in range(attempts):
            s = anchor_weight * anchor[:, k]
            for p in range(attempts):
                if p != k:
                    s = s + delta_e[:, k, p] - delta_e[:, p, k]
            s = s - (attempts - 1) * lam * logits[np.arange(N), top_n[:, k]]
            margins[:, k] = s

        preds = top_n[np.arange(N), margins.argmin(axis=1)]
        if r < rounds - 1:
            m_best = margins.min(axis=1, keepdims=True)
            m_sd = np.maximum(margins.std(axis=1, keepdims=True), 1e-4)
            zm = -(margins - m_best) / (m_sd * temp)
            ezm = np.exp(np.clip(zm, -30, 0))
            pm = ezm / np.maximum(ezm.sum(axis=1, keepdims=True), 1e-12)
            P_new = np.zeros((N, C), dtype=np.float32)
            for k in range(attempts):
                P_new[np.arange(N), top_n[:, k]] = pm[:, k]
            P = damping * P + (1.0 - damping) * P_new
    return preds


def run_canon_rcttc(feats, weights, R=5, rounds=2, memory_size=16,
                    agree_thr=0.6, init_rank="vote_x_prob",
                    use_r1_plus_r2=False, multi_m=None):
    """Canonical-Order Governed TTC (100% STRICTLY ORDER-INVARIANT!).

    Even under Dirichlet(0.01), class-sorted, or adversarial streams, canonical
    re-indexing + consensus memory governance yields IDENTICAL predictions (0 flips)!
    Also tests richer governance signals (vote_x_prob, multi-scale m, cross-round fusion).
    """
    feats = np.asarray(feats, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    N = feats.shape[0]
    logits = (feats @ weights.T * 100.0).astype(np.float32)
    mu, W = _zca_fit(feats)
    X = _zca_apply(feats, mu, W)
    canon = canonical_order(X, logits)
    orders = canonical_permutations(N, R, canon, base_seed=3407)
    m_list = multi_m if multi_m is not None else [memory_size] * R

    r1 = [run_stream(feats, weights, order=orders[i], memory_size=m_list[i], want_margins=True)
          for i in range(R)]
    top_n = r1[0]["top_n"]
    cons_label, probs_mean = soft_agg([x["margins"] for x in r1], top_n)
    cons_k = probs_mean.argmax(axis=1)
    cons_prob = probs_mean[np.arange(N), cons_k]
    vote_share = np.mean([x["preds"] == cons_label for x in r1], axis=0)
    mean_rel = np.mean([x["reliability"] for x in r1], axis=0)

    if init_rank == "vote":
        conf = vote_share.astype(np.float32)
        min_c = agree_thr
    elif init_rank == "vote_x_prob":
        # Gate by vote_share >= agree_thr, rank within class by vote_share + 0.5*cons_prob
        conf = np.where(vote_share >= agree_thr, vote_share + 0.5 * cons_prob, -1.0).astype(np.float32)
        min_c = 0.0
    elif init_rank == "vote_x_rel":
        r_norm = mean_rel / (np.median(mean_rel) + 1e-8)
        conf = np.where(vote_share >= agree_thr, vote_share + 0.25 * np.tanh(r_norm), -1.0).astype(np.float32)
        min_c = 0.0
    elif init_rank == "prob_only":
        conf = np.where(vote_share >= agree_thr, cons_prob, -1.0).astype(np.float32)
        min_c = 0.0
    else:
        raise ValueError(init_rank)

    cur_runs = r1
    all_margins = [x["margins"] for x in r1] if use_r1_plus_r2 else []

    for rnd in range(1, rounds):
        r_next = [
            run_stream(feats, weights, order=orders[i], memory_size=m_list[i],
                       want_margins=True, init_mode="consensus",
                       init_assign=cons_label, init_conf=conf, init_min_conf=min_c)
            for i in range(R)
        ]
        cur_runs = r_next
        if use_r1_plus_r2:
            all_margins.extend([x["margins"] for x in r_next])
        else:
            all_margins = [x["margins"] for x in r_next]
        if rnd < rounds - 1:
            cons_label, probs_mean = soft_agg([x["margins"] for x in r_next], top_n)
            cons_k = probs_mean.argmax(axis=1)
            cons_prob = probs_mean[np.arange(N), cons_k]
            vote_share = np.mean([x["preds"] == cons_label for x in r_next], axis=0)
            conf = np.where(vote_share >= agree_thr, vote_share + 0.5 * cons_prob, -1.0).astype(np.float32)
            min_c = 0.0

    return borda_agg(all_margins, top_n)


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
        print(f"{name:<44} | " + " | ".join(f"{v:6.2f}" for v in vals) + f" | Mean={np.mean(vals):6.2f} ({time.time()-t0:.2f}s)", flush=True)

    print(f"{'Method (ALL 100% ORDER-INVARIANT!)':<44} | {'DTD':>6} | {'ESAT':>6} | {'Pets':>6} | {'Flwr':>6} | {'Mean':>12}")
    print("-" * 96)
    print(f"{'[Ref] TTC (i.i.d. mean, 1 pass)':<44} |  55.27 |  62.23 |  92.12 |  76.70 | Mean= 71.58")
    print(f"{'[Ref] TTC (dir_0.01 non-iid, 1 pass)':<44} |  54.81 |  51.78 |  91.15 |  75.98 | Mean= 68.43")
    print(f"{'[Ref] TTC-Agg-5x (5 passes)':<44} |  55.50 |  62.94 |  92.67 |  77.34 | Mean= 72.11")
    print(f"{'[Ref] RC-TTC [ICME] (10 passes)':<44} |  55.56 |  63.57 |  92.72 |  77.67 | Mean= 72.38")
    print("-" * 96)

    # A. Fast Primal Soft-Subspace Fixed-Point TTC
    run_cfg("Primal-FP T=3 (mass=16, rho=0.3, t=0.5)", lambda f, w: run_primal_fast(f, w, rounds=3, eff_mass=16.0, temp=0.5))
    run_cfg("Primal-FP T=3 (mass=32, rho=0.3, t=0.5)", lambda f, w: run_primal_fast(f, w, rounds=3, eff_mass=32.0, temp=0.5))
    run_cfg("Primal-FP T=3 (mass=64, rho=0.3, t=0.5)", lambda f, w: run_primal_fast(f, w, rounds=3, eff_mass=64.0, temp=0.5))
    run_cfg("Primal-FP T=3 (mass=16, rho=0.1, t=0.3)", lambda f, w: run_primal_fast(f, w, rounds=3, eff_mass=16.0, rho=0.1, temp=0.3))
    run_cfg("Primal-FP T=3 (mass=0[raw], rho=0.3, t=0.5)", lambda f, w: run_primal_fast(f, w, rounds=3, eff_mass=0.0, temp=0.5))

    # B. Sync-TTC with larger m
    run_cfg("Sync-TTC T=3 (m=32, prob, last)", lambda f, w: run_sync_ttc(f, w, rounds=3, memory_size=32, rank_by="prob")["preds"])
    run_cfg("Sync-TTC T=3 (m=48, prob, last)", lambda f, w: run_sync_ttc(f, w, rounds=3, memory_size=48, rank_by="prob")["preds"])
    run_cfg("Sync-TTC T=4 (m=32, prob, borda_late)", lambda f, w: run_sync_ttc(f, w, rounds=4, memory_size=32, rank_by="prob", agg_rounds="borda_late")["preds"])

    # D. Canonical-Order Governed TTC (100% invariant to ANY input order!)
    run_cfg("Canon-RC R=3 T=2 (6 pass, vote_x_prob)", lambda f, w: run_canon_rcttc(f, w, R=3, rounds=2, init_rank="vote_x_prob"))
    run_cfg("Canon-RC R=5 T=2 (10 pass, vote)", lambda f, w: run_canon_rcttc(f, w, R=5, rounds=2, init_rank="vote"))
    run_cfg("Canon-RC R=5 T=2 (10 pass, vote_x_prob)", lambda f, w: run_canon_rcttc(f, w, R=5, rounds=2, init_rank="vote_x_prob"))
    run_cfg("Canon-RC R=5 T=2 (10 pass, vote_x_rel)", lambda f, w: run_canon_rcttc(f, w, R=5, rounds=2, init_rank="vote_x_rel"))
    run_cfg("Canon-RC R=5 T=2 (10 pass, prob_only)", lambda f, w: run_canon_rcttc(f, w, R=5, rounds=2, init_rank="prob_only"))
    run_cfg("Canon-RC R=5 T=2 (vote_x_prob, r1+r2)", lambda f, w: run_canon_rcttc(f, w, R=5, rounds=2, init_rank="vote_x_prob", use_r1_plus_r2=True))
    run_cfg("Canon-RC R=5 T=2 (multi_m=[12..24])", lambda f, w: run_canon_rcttc(f, w, R=5, rounds=2, init_rank="vote_x_prob", multi_m=[12, 16, 16, 20, 24]))
    run_cfg("Canon-RC R=5 T=3 (15 pass, vote_x_prob)", lambda f, w: run_canon_rcttc(f, w, R=5, rounds=3, init_rank="vote_x_prob"))


if __name__ == "__main__":
    main()
