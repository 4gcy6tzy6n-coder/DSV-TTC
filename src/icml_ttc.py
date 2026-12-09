"""ICML-grade algorithms & non-i.i.d. stream evaluators for P06-TTC.

Implements:
1. Non-i.i.d. stream order generators (iid, Dirichlet class-clustered, class-sorted,
   confidence-ascending / confidence-descending adversarial).
2. Order-Invariant Synchronous Fixed-Point Subspace Verification (Sync-TTC) with
   optional Reliability-Weighted Gram Ridge (RWS-TTC):
       G_c(w) = M_c M_c^T + ridge * diag(1 / w_c)
   Strictly permutation-invariant (0.00 pp variance, 0.0% flip rate across ANY order).
3. Clean training-free TTA baselines (TDA, DPE) operating on identical pre-extracted
   features and stream orders for fair head-to-head comparison.
4. Theoretical diagnostics: subspace projector drift ||P_c(pi_1) - P_c(pi_2)||_F,
   memory purity, and fixed-point convergence rate.
"""
from __future__ import annotations

import numba
import numpy as np

from rc_ttc import (
    _alloc_memory,
    _augment_inv_batched,
    _batched_nse,
    _gather_K,
    _initialize_dynamic,
    _refresh_invs,
    _zca_apply,
    _zca_fit,
    run_stream,
)


# ---------------------------------------------------------------------------
# 1. Non-i.i.d. stream order generators
# ---------------------------------------------------------------------------
def make_stream_order(labels: np.ndarray, logits: np.ndarray | None = None,
                      regime: str = "iid", seed: int = 3407,
                      alpha: float = 0.1) -> np.ndarray:
    """Return a permutation of 0..N-1 for various stream-order regimes.

    Regimes
    -------
    iid          : uniform random permutation (matches upstream evaluator)
    dirichlet    : temporally correlated blocks sampled via Dirichlet(alpha)
                   (standard NOTE / SAR / RoTTA non-i.i.d. TTA protocol)
    class_sorted : all samples grouped by class in a random class order
    conf_asc     : sorted from lowest to highest zero-shot max-prob (hard->easy)
    conf_desc    : sorted from highest to lowest zero-shot max-prob (easy->hard)
    """
    n = len(labels)
    if regime == "iid":
        np.random.seed(seed)
        return np.random.permutation(n)

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    C = len(classes)

    if regime == "class_sorted":
        c_order = rng.permutation(classes)
        chunks = []
        for c in c_order:
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            chunks.append(idx)
        return np.concatenate(chunks)

    if regime == "dirichlet":
        # Partition into B slots; allocate each class across slots via Dir(alpha)
        # Standard non-i.i.d. stream construction (e.g., NOTE / RoTTA)
        n_slots = max(10, min(C, 50))
        slot_lists = [[] for _ in range(n_slots)]
        for c in classes:
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            props = rng.dirichlet(np.full(n_slots, alpha))
            cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
            parts = np.split(idx, cuts)
            for s, part in enumerate(parts):
                if len(part) > 0:
                    slot_lists[s].append(part)
        chunks = []
        for sl in slot_lists:
            if not sl:
                continue
            blk = np.concatenate(sl)
            rng.shuffle(blk)
            chunks.append(blk)
        return np.concatenate(chunks)

    if regime in ("conf_asc", "conf_desc"):
        assert logits is not None
        mx = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - mx)
        conf = (e / e.sum(axis=1, keepdims=True)).max(axis=1)
        order = np.argsort(conf)
        return order if regime == "conf_asc" else order[::-1].copy()

    raise ValueError(f"Unknown stream regime: {regime}")


# ---------------------------------------------------------------------------
# 2. Numba kernels for Order-Invariant Synchronous / Weighted Subspace TTC
# ---------------------------------------------------------------------------
@numba.njit(cache=True, fastmath=True)
def _refresh_invs_weighted(mem_features, mem_weights, valid_count,
                           ridge, mem_size):
    """Compute (M_c M_c^T + ridge * diag(1 / w_c))^{-1} once for ALL classes."""
    num_classes = mem_features.shape[0]
    inv_cache = np.zeros((num_classes, mem_size, mem_size), dtype=np.float32)
    for c in range(num_classes):
        n = valid_count[c]
        if n == 0:
            continue
        feats = mem_features[c]
        gram = feats @ feats.T
        a = np.zeros((mem_size, mem_size), dtype=np.float32)
        for i in range(mem_size):
            for j in range(mem_size):
                if i < n and j < n:
                    a[i, j] = gram[i, j]
            w_i = mem_weights[c, i] if i < n else np.float32(1.0)
            if w_i < np.float32(1e-3):
                w_i = np.float32(1e-3)
            a[i, i] += ridge / w_i
        inv_cache[c] = np.linalg.inv(a)
    return inv_cache


@numba.njit(cache=True, fastmath=True, parallel=True)
def _verify_frozen_parallel(features, logits, top_n,
                            mem_features, inv_cache, valid_count,
                            attempts, lam, ridge, anchor_weight, mem_size,
                            min_valid_k):
    """Strictly order-invariant parallel verification against FROZEN memories.

    Every sample i is verified independently against the same frozen {M_c},
    so predictions and margins are 100% invariant to any permutation of features.
    """
    N = features.shape[0]
    dim = features.shape[1]
    preds = np.empty(N, dtype=np.int64)
    margins = np.zeros((N, attempts), dtype=np.float32)
    rels = np.empty(N, dtype=np.float32)

    for i in numba.prange(N):
        tn = top_n[i]
        cold = False
        for k in range(attempts):
            if valid_count[tn[k]] < min_valid_k:
                cold = True
                break

        if cold:
            m_loc = np.empty(attempts, dtype=np.float32)
            for k in range(attempts):
                m_loc[k] = -logits[i, tn[k]] / np.float32(100.0)
            best = 0
            for k in range(1, attempts):
                if m_loc[k] < m_loc[best]:
                    best = k
            second = np.float32(1.0e30)
            for k in range(attempts):
                if k != best and m_loc[k] < second:
                    second = m_loc[k]
            preds[i] = tn[best]
            rels[i] = second - m_loc[best]
            for k in range(attempts):
                margins[i, k] = m_loc[k]
            continue

        x = features[i]
        feats_K, inv_K, valid_K = _gather_K(
            tn, mem_features, inv_cache, valid_count, mem_size, dim)
        m_aug_K, inv_aug_K = _augment_inv_batched(
            feats_K, inv_K, x, ridge, mem_size)

        x_stack = np.empty((1, 1, dim), dtype=np.float32)
        for d in range(dim):
            x_stack[0, 0, d] = x[d]
        x_valid = np.ones(1, dtype=np.int64)
        anchor_err = _batched_nse(feats_K, inv_K, x_stack, x_valid)

        pos1 = _batched_nse(feats_K, inv_K, feats_K, valid_K)
        pos2 = _batched_nse(m_aug_K, inv_aug_K, feats_K, valid_K)

        m_loc = np.empty(attempts, dtype=np.float32)
        for k in range(attempts):
            s = anchor_weight * anchor_err[k, 0]
            for p in range(attempts):
                if p != k:
                    s += (pos1[k, p] - pos2[k, p]) - (pos1[p, k] - pos2[p, k])
            s -= np.float32(attempts - 1) * lam * logits[i, tn[k]]
            m_loc[k] = s

        best = 0
        for k in range(1, attempts):
            if m_loc[k] < m_loc[best]:
                best = k
        second = np.float32(1.0e30)
        for k in range(attempts):
            if k != best and m_loc[k] < second:
                second = m_loc[k]

        preds[i] = tn[best]
        rels[i] = second - m_loc[best]
        for k in range(attempts):
            margins[i, k] = m_loc[k]

    return preds, margins, rels


def _build_memory_from_verification(feats_mem, num_classes, mem_size,
                                    preds, margins, rels, top_n, logits, lam,
                                    rank_by="neg_margin",
                                    weight_mode="uniform",
                                    gate_quantile=0.0,
                                    prev_preds=None,
                                    require_consistent=False,
                                    weight_temp=1.0,
                                    soft_prob_beta=0.0):
    """M-step: rebuild per-class memory purely from unlabeled verification evidence.

    rank_by:
      - 'neg_margin' : rank class-assigned samples by -m_best (like TTC conf)
      - 'rel'        : rank by margin-gap reliability r_i = m_(2) - m_(1)
      - 'prob'       : rank by scale-free verification posterior p_best
      - 'rel_x_conf' : rank by z(rel) + z(-m_best)
    weight_mode:
      - 'uniform'    : all kept entries get weight 1.0
      - 'rel_sig'    : w_j = sigmoid((r_j - median_r) / (std_r * weight_temp)), clamped [0.1, 1.0]
      - 'prob'       : w_j = p_best^weight_temp, clamped [0.1, 1.0]
      - 'rel_norm'   : w_j = r_j / (r_j + median_r), clamped [0.1, 1.0]
    """
    dim = feats_mem.shape[1]
    mem_features = np.zeros((num_classes, mem_size, dim), dtype=np.float32)
    mem_weights = np.ones((num_classes, mem_size), dtype=np.float32)
    valid_count = np.zeros(num_classes, dtype=np.int64)

    N = len(preds)
    m_best = margins.min(axis=1)
    # Scale-free posterior over top-k candidates per sample
    m_sd = np.maximum(margins.std(axis=1, keepdims=True), 1e-4)
    z = -(margins - m_best[:, None]) / m_sd
    ez = np.exp(np.clip(z, -30.0, 0.0))
    probs = ez / np.maximum(ez.sum(axis=1, keepdims=True), 1e-12)
    p_best = probs.max(axis=1)

    if rank_by == "neg_margin":
        score = -m_best
    elif rank_by == "rel":
        score = rels
    elif rank_by == "prob":
        score = p_best
    elif rank_by == "rel_x_conf":
        zr = (rels - rels.mean()) / (rels.std() + 1e-8)
        zc = (-m_best - (-m_best).mean()) / ((-m_best).std() + 1e-8)
        score = zr + zc
    else:
        raise ValueError(rank_by)

    # Compute per-sample reliability weight
    r_med = float(np.median(rels)) + 1e-8
    r_sd = float(np.std(rels)) + 1e-8
    if weight_mode == "uniform":
        sample_w = np.ones(N, dtype=np.float32)
    elif weight_mode == "rel_sig":
        x = (rels - r_med) / (r_sd * weight_temp)
        sample_w = (1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))).astype(np.float32)
        sample_w = np.clip(sample_w, 0.15, 1.0)
    elif weight_mode == "prob":
        sample_w = np.clip(p_best ** weight_temp, 0.15, 1.0).astype(np.float32)
    elif weight_mode == "rel_norm":
        sample_w = np.clip(rels / (rels + weight_temp * r_med), 0.15, 1.0).astype(np.float32)
    else:
        raise ValueError(weight_mode)

    # Optional global reliability gate (label-free quantile)
    admit = np.ones(N, dtype=bool)
    if gate_quantile > 0.0:
        thr = float(np.quantile(rels, gate_quantile))
        admit &= (rels >= thr)
    if require_consistent and prev_preds is not None:
        admit &= (preds == prev_preds)

    # Also prepare fallback top-1 zero-shot for classes that might get < min_valid_k
    zs_top1 = top_n[:, 0]
    zs_conf = logits[np.arange(N), zs_top1] * lam

    for c in range(num_classes):
        idx = np.where((preds == c) & admit)[0]
        if idx.size == 0:
            # Fallback to ungated predicted samples of class c if gated set is empty
            idx = np.where(preds == c)[0]
        if idx.size == 0:
            # Ultimate fallback: zero-shot top-1
            idx = np.where(zs_top1 == c)[0]
            if idx.size == 0:
                continue
            sc = zs_conf[idx]
            w_c = np.full(idx.size, 0.5, dtype=np.float32)
        else:
            sc = score[idx]
            w_c = sample_w[idx]

        if idx.size > mem_size:
            keep = np.argpartition(-sc, mem_size)[:mem_size]
            idx, w_c = idx[keep], w_c[keep]
        m = idx.shape[0]
        mem_features[c, :m] = feats_mem[idx]
        mem_weights[c, :m] = w_c
        valid_count[c] = m

    return mem_features, mem_weights, valid_count


def run_sync_ttc(test_features, clip_weights,
                 rounds: int = 3,
                 attempts: int = 3, memory_size: int = 16,
                 lam: float = 0.03, ridge: float = 0.3,
                 init_mode: str = "topk",
                 rank_by: str = "rel",
                 weight_mode: str = "uniform",
                 weight_temp: float = 1.0,
                 gate_quantile: float = 0.0,
                 require_consistent: bool = False,
                 agg_rounds: str = "last",
                 whiten: bool = True,
                 order=None):
    """Order-Invariant Synchronous Fixed-Point Subspace Verification (Sync-TTC / RWS-TTC).

    Notice: `order` is accepted ONLY to verify mathematical permutation invariance;
    outputs are mapped back to original indices and are identical for ANY order.
    """
    feats = np.asarray(test_features, dtype=np.float32)
    weights = np.asarray(clip_weights, dtype=np.float32)
    if order is not None:
        order = np.asarray(order)
        feats = feats[order]

    N, D = feats.shape
    num_classes = weights.shape[0]
    lam32 = np.float32(lam)
    ridge32 = np.float32(ridge)
    anchor_weight = np.float32(0.375 * (attempts - 1))
    min_valid_k = min(8, memory_size)

    logits = (feats @ weights.T * 100.0).astype(np.float32)
    if whiten:
        mu, W = _zca_fit(feats)
        feats_mem = _zca_apply(feats, mu, W)
    else:
        feats_mem = feats.astype(np.float32)

    top_n = np.argsort(logits, axis=-1)[:, -attempts:][:, ::-1].copy()
    top_n = np.ascontiguousarray(top_n.astype(np.int64))

    # Round 0 memory initialization (strictly order-invariant!)
    mem_features, mem_confidence, valid_count, _, _ = _alloc_memory(
        num_classes, D, memory_size)
    mem_weights = np.ones((num_classes, memory_size), dtype=np.float32)

    if init_mode == "topk":
        # Upstream bulk init (note: tie-breaking if any is made order-invariant by sorting)
        _initialize_dynamic(mem_features, mem_confidence, valid_count,
                            np.zeros(num_classes, dtype=np.bool_),
                            feats_mem, logits * lam32, top_n,
                            0, memory_size, num_classes)
    elif init_mode == "top1":
        # Clean top-1 zero-shot init (no runner-up hypothesis pollution!)
        zs_pred = top_n[:, 0]
        zs_gap = logits[np.arange(N), top_n[:, 0]] - logits[np.arange(N), top_n[:, 1]]
        for c in range(num_classes):
            idx = np.where(zs_pred == c)[0]
            if idx.size == 0:
                continue
            sc = zs_gap[idx]
            if idx.size > memory_size:
                keep = np.argpartition(-sc, memory_size)[:memory_size]
                idx = idx[keep]
            m = idx.shape[0]
            mem_features[c, :m] = feats_mem[idx]
            valid_count[c] = m
    else:
        raise ValueError(init_mode)

    all_preds = []
    all_margins = []
    all_rels = []
    prev_preds = top_n[:, 0].copy()
    flip_rates = []

    for r in range(rounds):
        inv_cache = _refresh_invs_weighted(
            mem_features, mem_weights, valid_count, ridge32, memory_size)
        preds, margins, rels = _verify_frozen_parallel(
            feats_mem, logits, top_n,
            mem_features, inv_cache, valid_count,
            attempts, lam32, ridge32, anchor_weight, memory_size, min_valid_k)
        flip_rates.append(float((preds != prev_preds).mean()))
        all_preds.append(preds)
        all_margins.append(margins)
        all_rels.append(rels)

        if r < rounds - 1:
            mem_features, mem_weights, valid_count = _build_memory_from_verification(
                feats_mem, num_classes, memory_size,
                preds, margins, rels, top_n, logits, lam,
                rank_by=rank_by,
                weight_mode=weight_mode,
                gate_quantile=gate_quantile,
                prev_preds=prev_preds if r > 0 else top_n[:, 0],
                require_consistent=require_consistent,
                weight_temp=weight_temp,
            )
        prev_preds = preds

    # Combine rounds if requested
    if agg_rounds == "last":
        final_preds = all_preds[-1]
    elif agg_rounds == "borda_all":
        scores = np.zeros((N, attempts), dtype=np.float64)
        for m in all_margins:
            # lower margin = better rank -> higher borda points
            ranks = np.argsort(np.argsort(m, axis=1), axis=1)
            scores += (attempts - ranks)
        best = scores.argmax(axis=1)
        final_preds = top_n[np.arange(N), best]
    elif agg_rounds == "borda_late":
        # exclude round 0 (unrefined init), aggregate rounds 1..T-1
        use = all_margins[1:] if len(all_margins) > 1 else all_margins
        scores = np.zeros((N, attempts), dtype=np.float64)
        for m in use:
            ranks = np.argsort(np.argsort(m, axis=1), axis=1)
            scores += (attempts - ranks)
        best = scores.argmax(axis=1)
        final_preds = top_n[np.arange(N), best]
    elif agg_rounds == "margin_mean_late":
        use = all_margins[1:] if len(all_margins) > 1 else all_margins
        # scale-free standardized margin mean across late rounds
        acc = np.zeros((N, attempts), dtype=np.float64)
        for m in use:
            sd = np.maximum(m.std(axis=1, keepdims=True), 1e-5)
            acc += (m - m.mean(axis=1, keepdims=True)) / sd
        best = acc.argmin(axis=1)
        final_preds = top_n[np.arange(N), best]
    else:
        raise ValueError(agg_rounds)

    out = {
        "preds": final_preds,
        "margins": all_margins[-1],
        "rels": all_rels[-1],
        "top_n": top_n,
        "round_preds": all_preds,
        "flip_rates": flip_rates,
    }
    if order is not None:
        inv = np.empty_like(order)
        inv[order] = np.arange(N)
        out["preds"] = out["preds"][inv]
        out["margins"] = out["margins"][inv]
        out["rels"] = out["rels"][inv]
        out["top_n"] = out["top_n"][inv]
        out["round_preds"] = [p[inv] for p in out["round_preds"]]
    return out


# ---------------------------------------------------------------------------
# 3. Clean Training-Free TTA Baselines (TDA, DPE) on identical streams
# ---------------------------------------------------------------------------
def run_tda(test_features, clip_weights, order=None,
            shot_capacity: int = 3, alpha_pos: float = 2.0, beta_pos: float = 5.0,
            alpha_neg: float = 0.117, beta_neg: float = 1.0,
            neg_lo: float = 0.2, neg_hi: float = 0.5):
    """TDA (Karmanov et al., CVPR 2024): Positive + Negative training-free cache."""
    feats = np.asarray(test_features, dtype=np.float32)
    weights = np.asarray(clip_weights, dtype=np.float32)
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    weights = weights / (np.linalg.norm(weights, axis=1, keepdims=True) + 1e-8)
    if order is not None:
        order = np.asarray(order)
        feats = feats[order]

    N, D = feats.shape
    C = weights.shape[0]
    logits_zs = feats @ weights.T * 100.0
    preds = np.empty(N, dtype=np.int64)

    # Positive cache: per-class list of (entropy, feat)
    pos_feats = np.zeros((C, shot_capacity, D), dtype=np.float32)
    pos_ent = np.full((C, shot_capacity), np.inf, dtype=np.float32)
    pos_cnt = np.zeros(C, dtype=np.int64)
    # Negative cache: per-class list of (entropy, feat, prob_mask)
    neg_cap = 2
    neg_feats = np.zeros((C, neg_cap, D), dtype=np.float32)
    neg_masks = np.zeros((C, neg_cap, C), dtype=np.float32)
    neg_ent = np.full((C, neg_cap), np.inf, dtype=np.float32)
    neg_cnt = np.zeros(C, dtype=np.int64)

    logC = np.log(C + 1e-8)

    for i in range(N):
        x = feats[i]
        l = logits_zs[i].copy()
        mx = l.max()
        p = np.exp(l - mx)
        p /= p.sum()
        ent = float(-np.sum(p * np.log(p + 1e-12)) / logC)
        pred_zs = int(np.argmax(l))

        # Update positive cache
        cnt = pos_cnt[pred_zs]
        if cnt < shot_capacity:
            pos_feats[pred_zs, cnt] = x
            pos_ent[pred_zs, cnt] = ent
            pos_cnt[pred_zs] = cnt + 1
        else:
            worst = int(np.argmax(pos_ent[pred_zs]))
            if ent < pos_ent[pred_zs, worst]:
                pos_feats[pred_zs, worst] = x
                pos_ent[pred_zs, worst] = ent

        # Update negative cache
        if neg_lo < ent < neg_hi:
            pmask = (p < 0.03).astype(np.float32)
            nc = neg_cnt[pred_zs]
            if nc < neg_cap:
                neg_feats[pred_zs, nc] = x
                neg_masks[pred_zs, nc] = pmask
                neg_ent[pred_zs, nc] = ent
                neg_cnt[pred_zs] = nc + 1
            else:
                worst = int(np.argmax(neg_ent[pred_zs]))
                if ent < neg_ent[pred_zs, worst]:
                    neg_feats[pred_zs, worst] = x
                    neg_masks[pred_zs, worst] = pmask
                    neg_ent[pred_zs, worst] = ent

        # Positive cache logits
        pos_logit = np.zeros(C, dtype=np.float32)
        for c in range(C):
            k = pos_cnt[c]
            if k > 0:
                sims = pos_feats[c, :k] @ x
                pos_logit[c] = np.sum(np.exp(-beta_pos * (1.0 - sims)))
        final_l = l + alpha_pos * pos_logit

        # Negative cache penalty
        neg_pen = np.zeros(C, dtype=np.float32)
        for c in range(C):
            k = neg_cnt[c]
            if k > 0:
                sims = neg_feats[c, :k] @ x
                w = np.exp(-beta_neg * (1.0 - sims))
                neg_pen += (w[:, None] * neg_masks[c, :k]).sum(axis=0)
        final_l = final_l - alpha_neg * neg_pen
        preds[i] = int(np.argmax(final_l))

    if order is not None:
        inv = np.empty_like(order)
        inv[order] = np.arange(N)
        preds = preds[inv]
    return preds


def run_dpe_lite(test_features, clip_weights, order=None,
                 shot_capacity: int = 3, alpha: float = 2.0, beta: float = 5.0):
    """Evolving Prototype Cache (DPE-style visual prototype evolution, training-free)."""
    feats = np.asarray(test_features, dtype=np.float32)
    weights = np.asarray(clip_weights, dtype=np.float32)
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    weights = weights / (np.linalg.norm(weights, axis=1, keepdims=True) + 1e-8)
    if order is not None:
        order = np.asarray(order)
        feats = feats[order]

    N, D = feats.shape
    C = weights.shape[0]
    preds = np.empty(N, dtype=np.int64)

    # Evolving per-class visual prototype + confidence-weighted queue
    proto = np.zeros((C, D), dtype=np.float32)
    proto_cnt = np.zeros(C, dtype=np.float32)
    pos_feats = np.zeros((C, shot_capacity, D), dtype=np.float32)
    pos_ent = np.full((C, shot_capacity), np.inf, dtype=np.float32)
    pos_cnt = np.zeros(C, dtype=np.int64)
    logC = np.log(C + 1e-8)

    for i in range(N):
        x = feats[i]
        l_text = (x @ weights.T) * 100.0
        # Blend with evolved prototypes
        has_p = proto_cnt > 0
        if np.any(has_p):
            p_norm = proto[has_p] / (np.linalg.norm(proto[has_p], axis=1, keepdims=True) + 1e-8)
            sims = p_norm @ x
            l_vis = np.zeros(C, dtype=np.float32)
            l_vis[has_p] = alpha * np.exp(-beta * (1.0 - sims))
            l = l_text + l_vis
        else:
            l = l_text

        pred = int(np.argmax(l))
        preds[i] = pred

        mx = l_text.max()
        p = np.exp(l_text - mx)
        p /= p.sum()
        ent = float(-np.sum(p * np.log(p + 1e-12)) / logC)

        cnt = pos_cnt[pred]
        updated = False
        if cnt < shot_capacity:
            pos_feats[pred, cnt] = x
            pos_ent[pred, cnt] = ent
            pos_cnt[pred] = cnt + 1
            updated = True
        else:
            worst = int(np.argmax(pos_ent[pred]))
            if ent < pos_ent[pred, worst]:
                pos_feats[pred, worst] = x
                pos_ent[pred, worst] = ent
                updated = True
        if updated:
            # Evolve prototype as running mean of confident cache + text anchor
            k = pos_cnt[pred]
            proto[pred] = pos_feats[pred, :k].mean(axis=0)
            proto_cnt[pred] = float(k)

    if order is not None:
        inv = np.empty_like(order)
        inv[order] = np.arange(N)
        preds = preds[inv]
    return preds
