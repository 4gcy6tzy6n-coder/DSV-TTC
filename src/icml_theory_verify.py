"""Empirical verification of Theoretical Claims (Prop. 1, Thm. 1, Thm. 2) for P06-TTC ICML paper.

Computes (offline diagnostics; labels used ONLY for measuring ground-truth purity):
1. Subspace projector drift ||P_c(pi_1) - P_c(pi_2)||_F across iid & non-iid streams.
2. Memory label purity (fraction of entries in M_c whose true label == c) for:
   - Vanilla TTC bulk top-k init
   - Vanilla TTC end-of-stream (iid vs Dirichlet 0.01 vs class_sorted)
   - Consensus-governed init (RC-TTC / Canon-RC-TTC)
3. Rank-1 insertion leverage & divergence-shift magnitude vs memory rank m in {4,8,16,32,64,128}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEV_DATASETS, RESULTS_ROOT, accuracy, load_dataset
from rc_ttc import _alloc_memory, _initialize_dynamic, _zca_apply, _zca_fit, run_stream
from icml_ttc import make_stream_order


def subspace_projectors(mem_feats, valid_count, ridge=0.3):
    """Return list of (D, D) ridge projectors P_c = M_c^T (M_c M_c^T + rho I)^{-1} M_c."""
    C, M_max, D = mem_feats.shape
    projs = []
    for c in range(C):
        n = int(valid_count[c])
        if n == 0:
            projs.append(np.zeros((D, D), dtype=np.float32))
            continue
        Mc = mem_feats[c, :n]  # (n, D)
        G = Mc @ Mc.T + ridge * np.eye(n, dtype=np.float32)
        P = Mc.T @ np.linalg.solve(G, Mc)
        projs.append(P)
    return projs


def run_with_final_memory(feats, weights, labels, order, memory_size=16, lam=0.03,
                          ridge=0.3, attempts=3, init_mode="topk",
                          init_assign=None, init_conf=None, init_min_conf=None):
    """Run TTC and also track exact final memory entries & their true labels for purity/drift audit."""
    from rc_ttc import _init_assignments, _predict_one_v2
    feats = np.asarray(feats, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.asarray(order)

    f_ord = feats[order]
    y_ord = labels[order]
    N, D = f_ord.shape
    C = weights.shape[0]
    logits = (f_ord @ weights.T * 100.0).astype(np.float32)
    mu, W = _zca_fit(f_ord)
    X = _zca_apply(f_ord, mu, W)
    top_n = np.ascontiguousarray(np.argsort(logits, axis=-1)[:, -attempts:][:, ::-1].astype(np.int64))

    mf, mc, vc, inv_c, cv = _alloc_memory(C, D, memory_size)
    # Track sample indices stored in each memory slot to measure purity
    mem_src = np.full((C, memory_size), -1, dtype=np.int64)

    if init_mode == "topk":
        # Replicate _initialize_dynamic while recording source indices
        flat_class = top_n.reshape(-1)
        rank_div = np.arange(1, attempts + 1, dtype=np.float32)[None, :]
        flat_conf = ((logits * np.float32(lam))[np.arange(N)[:, None], top_n] / rank_div).reshape(-1).astype(np.float32)
        flat_src = np.repeat(np.arange(N), attempts)
        ord_k = np.argsort(flat_class, kind="stable")
        sc, scc, sf = flat_class[ord_k], flat_conf[ord_k], flat_src[ord_k]
        bounds = np.searchsorted(sc, np.arange(C + 1))
        for c in range(C):
            s, e = int(bounds[c]), int(bounds[c + 1])
            if s == e:
                continue
            cc, srcs = scc[s:e], sf[s:e]
            top = np.argpartition(-cc, memory_size)[:memory_size] if (e - s) > memory_size else np.arange(e - s)
            m = top.shape[0]
            mf[c, :m] = X[srcs[top]]
            mc[c, :m] = cc[top]
            vc[c] = m
            mem_src[c, :m] = srcs[top]
        cv[:] = False
    elif init_mode == "consensus":
        ia = np.asarray(init_assign)[order]
        ic = np.asarray(init_conf)[order]
        for c in range(C):
            mask = (ia == c) & (ic >= init_min_conf)
            idx = np.where(mask)[0]
            if idx.size == 0:
                continue
            confs = ic[idx]
            if idx.size > memory_size:
                keep = np.argpartition(-confs, memory_size)[:memory_size]
                idx, confs = idx[keep], confs[keep]
            m = idx.size
            mf[c, :m] = X[idx]
            mc[c, :m] = confs
            vc[c] = m
            mem_src[c, :m] = idx
        cv[:] = False

    def calc_purity(src_arr, vcnt):
        tot, corr = 0, 0
        for c in range(C):
            n = int(vcnt[c])
            if n == 0:
                continue
            ys = y_ord[src_arr[c, :n]]
            corr += int((ys == c).sum())
            tot += n
        return corr / max(tot, 1)

    init_purity = calc_purity(mem_src, vc)

    # Stream loop (tracking writes to mem_src too)
    anchor_w = np.float32(0.375 * (attempts - 1))
    min_vk = min(8, memory_size)
    preds = np.empty(N, dtype=np.int64)
    n_writes = 0
    for i in range(N):
        # Record snapshot of mc before step to see which slot changed
        tn = top_n[i]
        pred, m, r, w = _predict_one_v2(
            X[i], logits[i], tn,
            mf, mc, vc, inv_c, cv,
            attempts, np.float32(lam), np.float32(ridge), anchor_w,
            memory_size, 0, min_vk, np.float32(-np.inf), np.float32(1.0),
            np.float32(0.0), np.float32(0.98), False, True)
        preds[i] = pred
        if w:
            # Find if X[i] was placed in mf[pred]
            n_c = int(vc[pred])
            # Match exact feature row (fast dot check)
            sims = mf[pred, :n_c] @ X[i]
            j = int(np.argmax(sims))
            if sims[j] > 0.9999:
                mem_src[pred, j] = i
                n_writes += 1

    final_purity = calc_purity(mem_src, vc)
    acc = accuracy(preds, y_ord)
    projs = subspace_projectors(mf, vc, ridge=ridge)
    return {
        "acc": acc,
        "init_purity": init_purity * 100.0,
        "final_purity": final_purity * 100.0,
        "projs": projs,
        "n_writes": n_writes,
    }


def main():
    from poc_icml_breakthrough import canonical_order, canonical_permutations, soft_agg

    report = {}
    for ds in DEV_DATASETS:
        feats, labels, weights = load_dataset(ds, "ViT-B16")
        N, D = feats.shape
        C = weights.shape[0]
        logits = (feats @ weights.T * 100.0).astype(np.float32)

        o_iid1 = make_stream_order(labels, logits, "iid", seed=3407)
        o_iid2 = make_stream_order(labels, logits, "iid", seed=3408)
        o_dir = make_stream_order(labels, logits, "dirichlet", seed=3407, alpha=0.01)
        o_cls = make_stream_order(labels, logits, "class_sorted", seed=3407)

        r_iid1 = run_with_final_memory(feats, weights, labels, o_iid1)
        r_iid2 = run_with_final_memory(feats, weights, labels, o_iid2)
        r_dir = run_with_final_memory(feats, weights, labels, o_dir)
        r_cls = run_with_final_memory(feats, weights, labels, o_cls)

        # Consensus-governed init purity
        mu, W = _zca_fit(feats)
        X = _zca_apply(feats, mu, W)
        canon = canonical_order(X, logits)
        orders = canonical_permutations(N, 5, canon, base_seed=3407)
        r1 = [run_stream(feats, weights, order=o, want_margins=True) for o in orders]
        top_n = r1[0]["top_n"]
        cons_label, probs = soft_agg([x["margins"] for x in r1], top_n)
        cons_prob = probs[np.arange(N), probs.argmax(axis=1)]
        vote_share = np.mean([x["preds"] == cons_label for x in r1], axis=0)
        conf = np.where(vote_share >= 0.6, vote_share + 0.5 * cons_prob, -1.0).astype(np.float32)
        r_gov1 = run_with_final_memory(feats, weights, labels, orders[0],
                                       init_mode="consensus", init_assign=cons_label,
                                       init_conf=conf, init_min_conf=0.0)
        r_gov2 = run_with_final_memory(feats, weights, labels, orders[1],
                                       init_mode="consensus", init_assign=cons_label,
                                       init_conf=conf, init_min_conf=0.0)

        def mean_proj_drift(pa, pb):
            return float(np.mean([np.linalg.norm(a - b, "fro") for a, b in zip(pa, pb)]))

        drift_iid = mean_proj_drift(r_iid1["projs"], r_iid2["projs"])
        drift_dir = mean_proj_drift(r_iid1["projs"], r_dir["projs"])
        drift_gov = mean_proj_drift(r_gov1["projs"], r_gov2["projs"])

        # Rank-1 insertion leverage vs m
        leverage_by_m = {}
        for m_val in (4, 8, 16, 32, 64, 128):
            mf, mc, vc, _, _ = _alloc_memory(C, D, m_val)
            _initialize_dynamic(mf, mc, vc, np.zeros(C, dtype=np.bool_),
                                X, logits * np.float32(0.03), top_n, 0, m_val, C)
            projs_m = subspace_projectors(mf, vc, ridge=0.3)
            # Sample 500 points to measure mean rank-1 leverage ||(I-P_c)x||^2 / (rho + ||(I-P_c)x||^2)
            idx_s = np.linspace(0, N - 1, min(500, N), dtype=int)
            levs = []
            for i in idx_s:
                c = int(top_n[i, 0])
                x = X[i]
                res = x - projs_m[c] @ x
                rn2 = float(np.dot(res, res))
                levs.append(rn2 / (0.3 + rn2))
            leverage_by_m[str(m_val)] = float(np.mean(levs))

        report[ds] = {
            "init_purity_vanilla": r_iid1["init_purity"],
            "final_purity_iid": r_iid1["final_purity"],
            "final_purity_dir001": r_dir["final_purity"],
            "final_purity_cls": r_cls["final_purity"],
            "init_purity_governed": r_gov1["init_purity"],
            "final_purity_governed": r_gov1["final_purity"],
            "proj_drift_vanilla_iid": drift_iid,
            "proj_drift_vanilla_vs_dir001": drift_dir,
            "proj_drift_governed_iid": drift_gov,
            "leverage_by_m": leverage_by_m,
        }
        print(f"[{ds}] Purity: init={r_iid1['init_purity']:.1f}% -> iid={r_iid1['final_purity']:.1f}% "
              f"| dir001={r_dir['final_purity']:.1f}% | gov_init={r_gov1['init_purity']:.1f}% -> gov_fin={r_gov1['final_purity']:.1f}% "
              f"| Drift: iid={drift_iid:.3f}, dir={drift_dir:.3f}, gov={drift_gov:.3f}")
        print(f"       Rank-1 leverage by m: { {k: round(v, 3) for k, v in leverage_by_m.items()} }")

    out_p = RESULTS_ROOT / "icml" / "theory_verify.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print("Saved", out_p)


if __name__ == "__main__":
    main()
