"""Instrumented, gate-aware re-implementation of TTC's candidate verification.

The numba kernels are copied from upstream commit e4dc1148c1735a386f091f1dc58f0199d96ad333
(MMAI-Laboratory/TTC, Apache-2.0) with the following changes only:
  * ``_predict_one_v2`` returns per-candidate margins, the reliability gap and the
    write decision in addition to the prediction (upstream returns pred only);
  * ``_update_memory_diverse`` optionally replaces the confidence-only replacement
    policy by a redundancy-aware one (cosine-similarity capped);
  * writes can be gated by a reliability threshold (``gate_tau``) or dropped at
    random with probability ``drop_p`` (equal-budget control).

With ``gate_tau=-inf`` / ``use_diverse=False`` / ``drop_p=0`` the behaviour is
identical to upstream TTC (validated bit-exact against upstream predictions).
No test labels are used anywhere in scoring or memory updates.
"""
from __future__ import annotations

import numba
import numpy as np


# ---------------------------------------------------------------------------
# kernels copied from upstream (verbatim math)
# ---------------------------------------------------------------------------
@numba.njit(cache=True, fastmath=True)
def _refresh_invs(classes, mem_features, valid_count, inv_cache,
                  cache_valid, ridge, mem_size):
    K = classes.shape[0]
    for k in range(K):
        c = classes[k]
        if cache_valid[c]:
            continue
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
            a[i, i] += ridge
        inv_cache[c] = np.linalg.inv(a)
        cache_valid[c] = True


@numba.njit(cache=True, fastmath=True)
def _gather_K(top_n, mem_features, inv_cache, valid_count, mem_size, dim):
    K = top_n.shape[0]
    feats_K = np.empty((K, mem_size, dim), dtype=np.float32)
    inv_K = np.empty((K, mem_size, mem_size), dtype=np.float32)
    valid_K = np.empty(K, dtype=np.int64)
    for k in range(K):
        c = top_n[k]
        feats_K[k] = mem_features[c]
        inv_K[k] = inv_cache[c]
        valid_K[k] = valid_count[c]
    return feats_K, inv_K, valid_K


@numba.njit(cache=True, fastmath=True)
def _augment_inv_batched(m_K, inv_K, x, ridge, mem_size):
    K = m_K.shape[0]
    n1 = mem_size + 1
    dim = x.shape[0]

    inv_aug = np.zeros((K, n1, n1), dtype=np.float32)
    m_aug = np.empty((K, n1, dim), dtype=np.float32)

    xx = 0.0
    for d in range(dim):
        xx += x[d] * x[d]
    c_const = xx + ridge

    for k in range(K):
        m = m_K[k]
        inv = inv_K[k]
        b = m @ x
        inv_b = inv @ b
        s = c_const
        for i in range(mem_size):
            s -= b[i] * inv_b[i]
        s_safe = s if abs(s) > 1e-12 else 1e-12
        inv_s = np.float32(1.0 / s_safe)

        for i in range(mem_size):
            for j in range(mem_size):
                inv_aug[k, i, j] = inv[i, j] + inv_b[i] * inv_b[j] * inv_s
        for i in range(mem_size):
            inv_aug[k, i, mem_size] = -inv_b[i] * inv_s
            inv_aug[k, mem_size, i] = -inv_b[i] * inv_s
        inv_aug[k, mem_size, mem_size] = inv_s

        for i in range(mem_size):
            for d in range(dim):
                m_aug[k, i, d] = m[i, d]
        for d in range(dim):
            m_aug[k, mem_size, d] = x[d]

    return m_aug, inv_aug


@numba.njit(cache=True, fastmath=True)
def _batched_nse(m_i, inv_i, m_j, valid_j):
    K_i = m_i.shape[0]
    K_j = m_j.shape[0]
    m_j_max = m_j.shape[1]
    dim = m_i.shape[2]

    err = np.zeros((K_i, K_j), dtype=np.float32)
    for ki in range(K_i):
        for kj in range(K_j):
            n_j = valid_j[kj]
            if n_j == 0:
                continue
            proj = m_j[kj] @ m_i[ki].T
            coef = proj @ inv_i[ki]
            recon = coef @ m_i[ki]

            sum_norms = 0.0
            for r in range(m_j_max):
                if r < n_j:
                    nrm = 0.0
                    for d in range(dim):
                        diff = recon[r, d] - m_j[kj, r, d]
                        nrm += diff * diff
                    sum_norms += np.sqrt(nrm)
            err[ki, kj] = np.float32(sum_norms / n_j)
    return err


@numba.njit(cache=True, fastmath=True)
def _update_memory(x, conf, target, mem_features, mem_confidence,
                   valid_count, cache_valid, mem_size, fixed_size):
    ptr = valid_count[target]
    dim = x.shape[0]

    if ptr >= mem_size:
        if fixed_size >= mem_size:
            return
        j = fixed_size
        min_v = mem_confidence[target, fixed_size]
        for i in range(fixed_size + 1, mem_size):
            if mem_confidence[target, i] < min_v:
                min_v = mem_confidence[target, i]
                j = i
        if conf <= min_v:
            return
        for d in range(dim):
            mem_features[target, j, d] = x[d]
        mem_confidence[target, j] = conf
    else:
        for d in range(dim):
            mem_features[target, ptr, d] = x[d]
        mem_confidence[target, ptr] = conf
        valid_count[target] = ptr + 1

    cache_valid[target] = False


@numba.njit(cache=True, fastmath=True)
def _update_memory_diverse(x, conf, target, mem_features, mem_confidence,
                           valid_count, cache_valid, mem_size, fixed_size,
                           delta, use_diverse):
    """Memory write with optional redundancy cap.

    If the new feature is a near-duplicate of an existing entry (cosine > delta)
    the write either replaces that most-redundant entry (when the new feature is
    more confident) or is skipped; otherwise the upstream confidence-replacement
    policy applies unchanged.
    """
    if use_diverse:
        ptr_d = valid_count[target]
        best_sim = -2.0
        best_j = -1
        dim = x.shape[0]
        for j in range(ptr_d):
            if j < fixed_size:
                continue
            s = 0.0
            for d in range(dim):
                s += x[d] * mem_features[target, j, d]
            if s > best_sim:
                best_sim = s
                best_j = j
        if best_j >= 0 and best_sim > delta:
            if conf > mem_confidence[target, best_j]:
                for d in range(dim):
                    mem_features[target, best_j, d] = x[d]
                mem_confidence[target, best_j] = conf
                cache_valid[target] = False
            return
    _update_memory(x, conf, target, mem_features, mem_confidence,
                   valid_count, cache_valid, mem_size, fixed_size)


@numba.njit(cache=True, fastmath=True)
def _update_topk(x, scaled_logit, top_n, mem_features, mem_confidence,
                 valid_count, cache_valid, mem_size, fixed_size,
                 delta, use_diverse):
    K = top_n.shape[0]
    for rank in range(K):
        c = top_n[rank]
        conf = scaled_logit[c] / np.float32(rank + 1)
        _update_memory_diverse(x, conf, c, mem_features, mem_confidence,
                               valid_count, cache_valid, mem_size, fixed_size,
                               delta, use_diverse)


# ---------------------------------------------------------------------------
# instrumented predict step
# ---------------------------------------------------------------------------
@numba.njit(cache=True, fastmath=True)
def _predict_one_v2(x, logit, top_n,
                    mem_features, mem_confidence, valid_count,
                    inv_cache, cache_valid,
                    attempts, lam, ridge, anchor_weight, mem_size, fixed_size,
                    min_valid_k, gate_tau, drop_draw, drop_p,
                    delta, use_diverse, want_margins):
    """One streaming verification step.

    Returns (pred, margins[K], reliability, wrote).
    ``margins`` holds the aggregated verification score per candidate (lower =
    better); for the cold path it holds -logit[c]/100 so that argmin still
    reproduces the upstream top-1 fallback. ``reliability`` is the gap between
    the runner-up and the winning margin (larger = more separated).
    ``wrote`` reports whether this sample produced a memory write.
    """
    margins = np.zeros(attempts, dtype=np.float32)

    cold = False
    for k in range(attempts):
        if valid_count[top_n[k]] < min_valid_k:
            cold = True
            break

    if cold:
        for k in range(attempts):
            margins[k] = -logit[top_n[k]] / np.float32(100.0)
        best = 0
        for k in range(1, attempts):
            if margins[k] < margins[best]:
                best = k
        pred = top_n[best]
        second = 1.0e30
        for k in range(attempts):
            if k != best and margins[k] < second:
                second = margins[k]
        reliability = second - margins[best]

        wrote = 0
        if gate_tau <= reliability and drop_draw >= drop_p:
            _update_topk(x, logit * lam, top_n, mem_features, mem_confidence,
                         valid_count, cache_valid, mem_size, fixed_size,
                         delta, use_diverse)
            wrote = 1
        return pred, margins, reliability, wrote

    _refresh_invs(top_n, mem_features, valid_count, inv_cache,
                  cache_valid, ridge, mem_size)

    feats_K, inv_K, valid_K = _gather_K(
        top_n, mem_features, inv_cache, valid_count, mem_size, x.shape[0])

    m_aug_K, inv_aug_K = _augment_inv_batched(
        feats_K, inv_K, x, ridge, mem_size)

    x_stack = np.empty((1, 1, x.shape[0]), dtype=np.float32)
    for d in range(x.shape[0]):
        x_stack[0, 0, d] = x[d]
    x_valid = np.ones(1, dtype=np.int64)
    anchor_err = _batched_nse(feats_K, inv_K, x_stack, x_valid)
    anchor = np.empty(attempts, dtype=np.float32)
    for k in range(attempts):
        anchor[k] = anchor_err[k, 0]

    pos1 = _batched_nse(feats_K, inv_K, feats_K, valid_K)
    pos2 = _batched_nse(m_aug_K, inv_aug_K, feats_K, valid_K)

    for k in range(attempts):
        s = anchor_weight * anchor[k]
        for p in range(attempts):
            if p != k:
                s += (pos1[k, p] - pos2[k, p]) - (pos1[p, k] - pos2[p, k])
        s -= np.float32(attempts - 1) * lam * logit[top_n[k]]
        margins[k] = s

    best = 0
    for k in range(1, attempts):
        if margins[k] < margins[best]:
            best = k
    pred = top_n[best]
    second = 1.0e30
    for k in range(attempts):
        if k != best and margins[k] < second:
            second = margins[k]
    reliability = second - margins[best]

    wrote = 0
    if gate_tau <= reliability and drop_draw >= drop_p:
        _update_memory_diverse(x, -margins[best], pred,
                               mem_features, mem_confidence,
                               valid_count, cache_valid, mem_size, fixed_size,
                               delta, use_diverse)
        wrote = 1

    if not want_margins:
        margins[:] = 0.0
    return pred, margins, reliability, wrote


@numba.njit(cache=True, fastmath=True, parallel=False)
def _run_loop_v2(features, logits, top_n,
                 mem_features, mem_confidence, valid_count,
                 inv_cache, cache_valid,
                 attempts, lam, ridge, anchor_weight, mem_size, fixed_size,
                 min_valid_k, gate_taus, drop_draws, drop_p,
                 delta, use_diverse, want_margins):
    n = features.shape[0]
    preds = np.empty(n, dtype=np.int64)
    margins = np.zeros((n, attempts), dtype=np.float32)
    rels = np.empty(n, dtype=np.float32)
    writes = np.empty(n, dtype=np.int64)
    for i in range(n):
        pred, m, r, w = _predict_one_v2(
            features[i], logits[i], top_n[i],
            mem_features, mem_confidence, valid_count,
            inv_cache, cache_valid,
            attempts, lam, ridge, anchor_weight, mem_size, fixed_size,
            min_valid_k, gate_taus[i], drop_draws[i], drop_p,
            delta, use_diverse, want_margins)
        preds[i] = pred
        margins[i, :] = m
        rels[i] = r
        writes[i] = w
    return preds, margins, rels, writes


@numba.njit(cache=True, fastmath=True)
def _alloc_memory(num_classes, dim, total_mem_size):
    mem_features = np.zeros((num_classes, total_mem_size, dim), dtype=np.float32)
    mem_confidence = np.full((num_classes, total_mem_size), -np.inf,
                             dtype=np.float32)
    valid_count = np.zeros(num_classes, dtype=np.int64)
    cache_valid = np.zeros(num_classes, dtype=np.bool_)
    inv_cache = np.zeros((num_classes, total_mem_size, total_mem_size),
                         dtype=np.float32)
    return mem_features, mem_confidence, valid_count, inv_cache, cache_valid


@numba.njit(cache=True, fastmath=True)
def _initialize_dynamic(mem_features, mem_confidence, valid_count, cache_valid,
                        features, scaled_logit, top_n, fixed_size,
                        total_mem_size, num_classes):
    dyn_capacity = total_mem_size - fixed_size
    if dyn_capacity == 0:
        return

    N, K = top_n.shape
    flat_class = top_n.reshape(-1)
    rank_div = np.arange(1, K + 1, dtype=np.float32)[None, :]
    flat_conf = (scaled_logit[np.arange(N)[:, None], top_n]
                 / rank_div).reshape(-1).astype(np.float32)
    flat_src = np.repeat(np.arange(N), K)

    order = np.argsort(flat_class, kind='stable')
    sc = flat_class[order]
    scc = flat_conf[order]
    sf = flat_src[order]
    bounds = np.searchsorted(sc, np.arange(num_classes + 1))

    for c in range(num_classes):
        s, e = int(bounds[c]), int(bounds[c + 1])
        if s == e:
            continue
        n = e - s
        confs_c = scc[s:e]
        srcs_c = sf[s:e]
        if n > dyn_capacity:
            top = np.argpartition(-confs_c, dyn_capacity)[:dyn_capacity]
        else:
            top = np.arange(n)
        m = top.shape[0]
        mem_features[c, fixed_size:fixed_size + m] = features[srcs_c[top]]
        mem_confidence[c, fixed_size:fixed_size + m] = confs_c[top]
        valid_count[c] = fixed_size + m

    cache_valid[:] = False


def _init_assignments(mem_features, mem_confidence, valid_count, cache_valid,
                      features, scaled_logit, assignments, init_conf,
                      fixed_size, total_mem_size, num_classes,
                      min_conf=None):
    """Init memory from one hard assignment per sample (consensus labels).

    Each sample is inserted only into ``assignments[i]`` with confidence
    ``init_conf[i]`` (or lam*logit scale when None). Samples with
    ``init_conf < min_conf`` are skipped (label-free reliability gate at init).
    Per class the top-capacity entries by confidence are kept.
    """
    dyn_capacity = total_mem_size - fixed_size
    N = assignments.shape[0]
    for c in range(num_classes):
        mask = assignments == c
        if min_conf is not None and init_conf is not None:
            mask = mask & (init_conf >= min_conf)
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue
        confs = init_conf[idx] if init_conf is not None else \
            scaled_logit[idx, np.full(idx.shape, c)]
        if idx.size > dyn_capacity:
            keep = np.argpartition(-confs, dyn_capacity)[:dyn_capacity]
            idx, confs = idx[keep], confs[keep]
        m = idx.shape[0]
        mem_features[c, fixed_size:fixed_size + m] = features[idx]
        mem_confidence[c, fixed_size:fixed_size + m] = confs
        valid_count[c] = fixed_size + m
    cache_valid[:] = False


def _init_diverse(mem_features, mem_confidence, valid_count, cache_valid,
                  features, scaled_logit, top_n, fixed_size,
                  total_mem_size, num_classes):
    """Upstream hypothesis candidates, but farthest-point selection per class.

    Seeds with the most-confident candidate, then greedily adds the candidate
    with the smallest maximum cosine similarity to the selected set (pure
    coverage of the whitened feature space; ties broken by confidence).
    """
    dyn_capacity = total_mem_size - fixed_size
    N, K = top_n.shape
    flat_class = top_n.reshape(-1)
    rank_div = np.arange(1, K + 1, dtype=np.float32)[None, :]
    flat_conf = (scaled_logit[np.arange(N)[:, None], top_n]
                 / rank_div).reshape(-1).astype(np.float32)
    flat_src = np.repeat(np.arange(N), K)

    order = np.argsort(flat_class, kind='stable')
    sc = flat_class[order]
    scc = flat_conf[order]
    sf = flat_src[order]
    bounds = np.searchsorted(sc, np.arange(num_classes + 1))

    for c in range(num_classes):
        s, e = int(bounds[c]), int(bounds[c + 1])
        if s == e:
            continue
        srcs = sf[s:e]
        confs = scc[s:e]
        n = srcs.size
        cand = features[srcs]  # (n, D)
        m = min(n, dyn_capacity)
        selected = np.empty(m, dtype=np.int64)
        selected[0] = int(np.argmax(confs))
        chosen = np.zeros(n, dtype=np.bool_)
        chosen[selected[0]] = True
        max_sim = cand @ cand[selected[0]]
        for j in range(1, m):
            masked = np.where(chosen, 2.0, max_sim)
            best = int(np.argmin(masked))
            selected[j] = best
            chosen[best] = True
            sim = cand @ cand[best]
            max_sim = np.maximum(max_sim, sim)
        mem_features[c, fixed_size:fixed_size + m] = cand[selected]
        mem_confidence[c, fixed_size:fixed_size + m] = confs[selected]
        valid_count[c] = fixed_size + m

    cache_valid[:] = False


def _init_topk_gated(mem_features, mem_confidence, valid_count, cache_valid,
                     features, scaled_logit, top_n, fixed_size,
                     total_mem_size, num_classes, min_conf):
    """Upstream hypothesis candidates, but only those with confidence >= min_conf."""
    dyn_capacity = total_mem_size - fixed_size
    N, K = top_n.shape
    flat_class = top_n.reshape(-1)
    rank_div = np.arange(1, K + 1, dtype=np.float32)[None, :]
    flat_conf = (scaled_logit[np.arange(N)[:, None], top_n]
                 / rank_div).reshape(-1).astype(np.float32)
    flat_src = np.repeat(np.arange(N), K)

    order = np.argsort(flat_class, kind='stable')
    sc = flat_class[order]
    scc = flat_conf[order]
    sf = flat_src[order]
    bounds = np.searchsorted(sc, np.arange(num_classes + 1))

    for c in range(num_classes):
        s, e = int(bounds[c]), int(bounds[c + 1])
        if s == e:
            continue
        confs_c = scc[s:e]
        srcs_c = sf[s:e]
        keep = confs_c >= min_conf
        confs_c, srcs_c = confs_c[keep], srcs_c[keep]
        n = confs_c.size
        if n == 0:
            continue
        if n > dyn_capacity:
            top = np.argpartition(-confs_c, dyn_capacity)[:dyn_capacity]
        else:
            top = np.arange(n)
        m = top.shape[0]
        mem_features[c, fixed_size:fixed_size + m] = features[srcs_c[top]]
        mem_confidence[c, fixed_size:fixed_size + m] = confs_c[top]
        valid_count[c] = fixed_size + m

    cache_valid[:] = False


def _zca_fit(X, eps_ratio=1e-1):
    mu = X.mean(axis=0, keepdims=True).astype(np.float32)
    Xc = X - mu
    n = Xc.shape[0]
    Sigma = (Xc.T @ Xc) / max(n - 1, 1)
    w, V = np.linalg.eigh(Sigma)
    eps = eps_ratio * float(w.max())
    w_inv_sqrt = 1.0 / np.sqrt(np.maximum(w, eps))
    W = ((V * w_inv_sqrt) @ V.T).astype(np.float32)
    return mu, W


def _zca_apply(X, mu, W):
    out = (X - mu) @ W
    out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# python-level driver
# ---------------------------------------------------------------------------
def _to_np(t, dtype=np.float32):
    import torch
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()
    return np.asarray(t, dtype=dtype)


def run_stream(test_features, clip_weights,
               order=None,
               attempts=3, memory_size=16, lam=0.03, ridge=0.3,
               gate_tau=None, drop_p=0.0, drop_seed=0,
               use_diverse=False, delta=0.98,
               whiten=True, want_margins=True,
               init_mode="topk", init_assign=None, init_conf=None,
               init_min_conf=None):
    """Run instrumented TTC over one stream order.

    Parameters
    ----------
    test_features : (N, D) array — the *stream* features (already permuted or not;
        ``order`` permutes internally when given).
    clip_weights : (C, D) array.
    gate_tau : None for no gate; float threshold on reliability gap.
    drop_p : probability of dropping a write at random (equal-budget control).
    use_diverse : enable redundancy-capped memory writes.
    init_mode : "topk" (upstream), "consensus" (hard assignment init; needs
        ``init_assign`` in stream order), or "diverse" (farthest-point
        selection over the upstream hypothesis candidates).
    init_min_conf : label-free gate on ``init_conf`` for consensus init.

    Returns dict with preds (N,), margins (N, K), top_n (N, K), reliability (N,),
    writes (N,), logits (N, C) and per-class valid_count.
    """
    feats = _to_np(test_features)
    weights = _to_np(clip_weights)

    if order is not None:
        order = np.asarray(order)
        feats = feats[order]
        logits_order = order
        if init_assign is not None:
            init_assign = np.asarray(init_assign)[order]
        if init_conf is not None:
            init_conf = np.asarray(init_conf)[order]
    else:
        logits_order = None

    lam = np.float32(lam)
    ridge = np.float32(ridge)
    anchor_weight = np.float32(0.375 * (attempts - 1))
    num_classes = weights.shape[0]

    logits = (feats @ weights.T * 100.0).astype(np.float32)

    if whiten:
        mu, W = _zca_fit(feats)
        feats_mem = _zca_apply(feats, mu, W)
    else:
        feats_mem = feats.astype(np.float32)

    fixed_size = 0
    total_mem_size = fixed_size + memory_size
    min_valid_k = min(8, total_mem_size)

    top_n = np.argsort(logits, axis=-1)[:, -attempts:][:, ::-1].copy()
    top_n = np.ascontiguousarray(top_n.astype(np.int64))

    mem_features, mem_confidence, valid_count, inv_cache, cache_valid = \
        _alloc_memory(num_classes, feats_mem.shape[-1], total_mem_size)

    if init_mode == "topk":
        _initialize_dynamic(mem_features, mem_confidence, valid_count,
                            cache_valid, feats_mem, logits * lam, top_n,
                            fixed_size, total_mem_size, num_classes)
    elif init_mode == "topk_gated":
        _init_topk_gated(mem_features, mem_confidence, valid_count,
                         cache_valid, feats_mem, logits * lam, top_n,
                         fixed_size, total_mem_size, num_classes,
                         np.float32(-np.inf if init_min_conf is None else init_min_conf))
    elif init_mode == "consensus":
        if init_assign is None:
            raise ValueError("init_mode='consensus' requires init_assign")
        _init_assignments(mem_features, mem_confidence, valid_count,
                          cache_valid, feats_mem, logits * lam,
                          np.asarray(init_assign, dtype=np.int64),
                          None if init_conf is None else np.asarray(init_conf, dtype=np.float32),
                          fixed_size, total_mem_size, num_classes,
                          None if init_min_conf is None else np.float32(init_min_conf))
    elif init_mode == "diverse":
        _init_diverse(mem_features, mem_confidence, valid_count,
                      cache_valid, feats_mem, logits * lam, top_n,
                      fixed_size, total_mem_size, num_classes)
    else:
        raise ValueError(f"unknown init_mode {init_mode!r}")

    n = feats_mem.shape[0]
    if gate_tau is None:
        gate_taus = np.full(n, -np.inf, dtype=np.float32)
    else:
        gate_taus = np.full(n, float(gate_tau), dtype=np.float32)
    rng = np.random.default_rng(drop_seed)
    drop_draws = rng.random(n).astype(np.float32) if drop_p > 0 else np.ones(n, dtype=np.float32)

    preds, margins, rels, writes = _run_loop_v2(
        feats_mem, logits, top_n,
        mem_features, mem_confidence, valid_count,
        inv_cache, cache_valid,
        attempts, lam, ridge, anchor_weight, total_mem_size, fixed_size,
        min_valid_k, gate_taus, drop_draws, np.float32(drop_p),
        np.float32(delta), use_diverse, want_margins)

    out = {
        "preds": preds,
        "margins": margins,
        "top_n": top_n,
        "reliability": rels,
        "writes": writes,
        "logits": logits,
        "valid_count": valid_count.copy(),
    }
    if logits_order is not None:
        inv = np.empty_like(logits_order)
        inv[logits_order] = np.arange(len(logits_order))
        out = {k: (v[inv] if isinstance(v, np.ndarray) and v.shape[0] == n else v)
               for k, v in out.items()}
    return out
