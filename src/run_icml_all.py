"""Master ICML 2027 experiment runner for P06-TTC (resumable, log-driven).

Runs 5 comprehensive experiments with strictly frozen DEV-selected methods:
  exp1: Zero-shot 11 datasets (ViT-B/16) + equal-compute 10x + paired bootstrap CIs
  exp2: Zero-shot 11 datasets (RN50, 2nd backbone!) + paired bootstrap CIs
  exp3: Non-i.i.d. correlated stream stress test (6 regimes x 11 datasets, ViT-B/16)
        comparing TDA, DPE, Vanilla TTC, QMC-TTC (1x), and C-RC-TTC (R=5)
  exp4: OOD Domain Generalization (ImageNet-A, R, Sketch, V2; ViT-B/16, 0aug & 10aug)
  exp5: Cross-Dataset Transfer (10 datasets x 3 CoOp seeds) &
        Base-to-Novel Generalization (11 datasets x base/new x 3 CoOp seeds)

All results saved under P06-TTC/results/icml/*.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numba
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "upstream" / "src"))

from common import (
    ALL_DATASETS,
    DEV_DATASETS,
    FEATURE_ROOT,
    HOLDOUT_DATASETS,
    RESULTS_ROOT,
    accuracy,
    load_dataset,
    load_safetensors,
    paired_bootstrap_delta,
    save_json,
    stream_order,
)
from rc_ttc import _zca_apply, _zca_fit, run_stream
from icml_ttc import make_stream_order, run_sync_ttc
from poc_icml_breakthrough import borda_agg, canonical_order, canonical_permutations, soft_agg
from poc_core_protect_dev import run_governed_r2
from poc_qmc_dev import stratified_qmc_order

OUT_DIR = RESULTS_ROOT / "icml"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Fast Numba + BLAS TDA & DPE baselines (exact math, ~30x faster on ImageNet!)
# ---------------------------------------------------------------------------
@numba.njit(cache=True, fastmath=True)
def _tda_numba_blas(f, logits_zs, probs, ents, zs_top1,
                    shot_cap, alpha_pos, beta_pos,
                    alpha_neg, beta_neg, neg_lo, neg_hi):
    N, D = f.shape
    C = logits_zs.shape[1]
    preds = np.empty(N, dtype=np.int64)

    max_pos = C * shot_cap
    pos_keys = np.zeros((max_pos, D), dtype=np.float32)
    pos_cls = np.empty(max_pos, dtype=np.int64)
    pos_slot = np.full((C, shot_cap), -1, dtype=np.int64)
    pos_ent = np.full((C, shot_cap), np.float32(1e9), dtype=np.float32)
    pos_cnt = np.zeros(C, dtype=np.int64)
    n_pos = 0

    neg_cap = 2
    max_neg = C * neg_cap
    neg_keys = np.zeros((max_neg, D), dtype=np.float32)
    neg_masks = np.zeros((max_neg, C), dtype=np.float32)
    neg_slot = np.full((C, neg_cap), -1, dtype=np.int64)
    neg_ent = np.full((C, neg_cap), np.float32(1e9), dtype=np.float32)
    neg_cnt = np.zeros(C, dtype=np.int64)
    n_neg = 0

    l = np.empty(C, dtype=np.float32)
    for i in range(N):
        x = f[i]
        for c in range(C):
            l[c] = logits_zs[i, c]
        ent = ents[i]
        pred_zs = zs_top1[i]

        cnt = pos_cnt[pred_zs]
        if cnt < shot_cap:
            idx_s = n_pos
            n_pos += 1
            pos_slot[pred_zs, cnt] = idx_s
            pos_keys[idx_s] = x
            pos_cls[idx_s] = pred_zs
            pos_ent[pred_zs, cnt] = ent
            pos_cnt[pred_zs] = cnt + 1
        else:
            worst = 0
            we = pos_ent[pred_zs, 0]
            for j in range(1, shot_cap):
                if pos_ent[pred_zs, j] > we:
                    we = pos_ent[pred_zs, j]
                    worst = j
            if ent < we:
                idx_s = pos_slot[pred_zs, worst]
                pos_keys[idx_s] = x
                pos_ent[pred_zs, worst] = ent

        if neg_lo < ent and ent < neg_hi:
            nc = neg_cnt[pred_zs]
            idx_n = -1
            if nc < neg_cap:
                idx_n = n_neg
                n_neg += 1
                neg_slot[pred_zs, nc] = idx_n
                neg_ent[pred_zs, nc] = ent
                neg_cnt[pred_zs] = nc + 1
            else:
                worst = 0
                we = neg_ent[pred_zs, 0]
                for j in range(1, neg_cap):
                    if neg_ent[pred_zs, j] > we:
                        we = neg_ent[pred_zs, j]
                        worst = j
                if ent < we:
                    idx_n = neg_slot[pred_zs, worst]
                    neg_ent[pred_zs, worst] = ent
            if idx_n >= 0:
                neg_keys[idx_n] = x
                for c in range(C):
                    neg_masks[idx_n, c] = np.float32(1.0) if probs[i, c] < np.float32(0.03) else np.float32(0.0)

        if n_pos > 0:
            sims = pos_keys[:n_pos] @ x
            for k in range(n_pos):
                l[pos_cls[k]] += alpha_pos * np.exp(-beta_pos * (np.float32(1.0) - sims[k]))

        if n_neg > 0:
            nsims = neg_keys[:n_neg] @ x
            nw = np.exp(-beta_neg * (np.float32(1.0) - nsims)).astype(np.float32)
            pen = nw @ neg_masks[:n_neg]
            for c in range(C):
                l[c] -= alpha_neg * pen[c]

        best = 0
        bv = l[0]
        for c in range(1, C):
            if l[c] > bv:
                bv = l[c]
                best = c
        preds[i] = best
    return preds


@numba.njit(cache=True, fastmath=True)
def _dpe_numba_blas(f, logits_zs, ents, shot_cap, alpha, beta):
    N, D = f.shape
    C = logits_zs.shape[1]
    preds = np.empty(N, dtype=np.int64)
    proto_n = np.zeros((C, D), dtype=np.float32)
    has_proto = np.zeros(C, dtype=np.bool_)
    pos_feats = np.zeros((C, shot_cap, D), dtype=np.float32)
    pos_ent = np.full((C, shot_cap), np.float32(1e9), dtype=np.float32)
    pos_cnt = np.zeros(C, dtype=np.int64)
    any_proto = False

    for i in range(N):
        x = f[i]
        if any_proto:
            sims = proto_n @ x
            best = 0
            bv = logits_zs[i, 0] + (alpha * np.exp(-beta * (np.float32(1.0) - sims[0])) if has_proto[0] else np.float32(0.0))
            for c in range(1, C):
                sc = logits_zs[i, c] + (alpha * np.exp(-beta * (np.float32(1.0) - sims[c])) if has_proto[c] else np.float32(0.0))
                if sc > bv:
                    bv = sc
                    best = c
        else:
            best = 0
            bv = logits_zs[i, 0]
            for c in range(1, C):
                if logits_zs[i, c] > bv:
                    bv = logits_zs[i, c]
                    best = c
        preds[i] = best

        ent = ents[i]
        cnt = pos_cnt[best]
        updated = False
        if cnt < shot_cap:
            pos_feats[best, cnt] = x
            pos_ent[best, cnt] = ent
            pos_cnt[best] = cnt + 1
            updated = True
        else:
            worst = 0
            we = pos_ent[best, 0]
            for j in range(1, shot_cap):
                if pos_ent[best, j] > we:
                    we = pos_ent[best, j]
                    worst = j
            if ent < we:
                pos_feats[best, worst] = x
                pos_ent[best, worst] = ent
                updated = True
        if updated:
            k = pos_cnt[best]
            nrm2 = np.float32(0.0)
            for d in range(D):
                s = np.float32(0.0)
                for j in range(k):
                    s += pos_feats[best, j, d]
                s /= np.float32(k)
                proto_n[best, d] = s
                nrm2 += s * s
            inv_n = np.float32(1.0) / (np.sqrt(nrm2) + np.float32(1e-8))
            for d in range(D):
                proto_n[best, d] *= inv_n
            has_proto[best] = True
            any_proto = True
    return preds


def run_tda_fast(feats, weights, order=None):
    f = np.asarray(feats, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-8)
    if order is not None:
        order = np.asarray(order)
        f = np.ascontiguousarray(f[order])
    logits = (f @ w.T * 100.0).astype(np.float32)
    mx = logits.max(axis=1, keepdims=True)
    ep = np.exp(logits - mx)
    probs = (ep / ep.sum(axis=1, keepdims=True)).astype(np.float32)
    ents = (-np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1) / np.log(w.shape[0] + 1e-8)).astype(np.float32)
    zs_top1 = logits.argmax(axis=1).astype(np.int64)
    preds = _tda_numba_blas(f, logits, probs, ents, zs_top1,
                            3, np.float32(2.0), np.float32(5.0),
                            np.float32(0.117), np.float32(1.0), np.float32(0.2), np.float32(0.5))
    if order is not None:
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        preds = preds[inv]
    return preds


def run_dpe_fast(feats, weights, order=None):
    f = np.asarray(feats, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    w = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-8)
    if order is not None:
        order = np.asarray(order)
        f = np.ascontiguousarray(f[order])
    logits = (f @ w.T * 100.0).astype(np.float32)
    mx = logits.max(axis=1, keepdims=True)
    ep = np.exp(logits - mx)
    probs = (ep / ep.sum(axis=1, keepdims=True)).astype(np.float32)
    ents = (-np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1) / np.log(w.shape[0] + 1e-8)).astype(np.float32)
    preds = _dpe_numba_blas(f, logits, ents, 3, np.float32(2.0), np.float32(5.0))
    if order is not None:
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        preds = preds[inv]
    return preds


# ---------------------------------------------------------------------------
# Frozen ICML Methods: QMC-TTC (1x) and C-RC-TTC (R=3 / R=5)
# ---------------------------------------------------------------------------
def run_qmc_ttc_1x(feats, weights):
    f = np.asarray(feats, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    logits = (f @ w.T * 100.0).astype(np.float32)
    mu, W = _zca_fit(f)
    X = _zca_apply(f, mu, W)
    ord_qmc = stratified_qmc_order(X, logits, phase_seed=0, within_mode="interleaved_strata")
    res = run_stream(f, w, order=ord_qmc, want_margins=False)
    return res["preds"]


def run_c_rc_ttc(feats, weights, R=5, agree_thr=0.6, memory_size=16):
    """Frozen Canonical Reliability-Calibrated Subspace Governance (C-RC-TTC).

    100% strictly order-invariant via canonical feature-score re-indexing;
    unanchored Round-2 preserves subspace bagging diversity across many-class sets.
    """
    f = np.asarray(feats, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    N = f.shape[0]
    logits = (f @ w.T * 100.0).astype(np.float32)
    mu, W = _zca_fit(f)
    X = _zca_apply(f, mu, W)
    canon = canonical_order(X, logits)
    orders = canonical_permutations(N, R, canon, base_seed=3407)

    r1 = [run_stream(f, w, order=o, memory_size=memory_size, want_margins=True) for o in orders]
    top_n = r1[0]["top_n"]
    cons_label, probs = soft_agg([x["margins"] for x in r1], top_n)
    vote_share = np.mean([x["preds"] == cons_label for x in r1], axis=0).astype(np.float32)

    r2 = [
        run_stream(f, w, order=o, memory_size=memory_size, want_margins=True,
                   init_mode="consensus", init_assign=cons_label,
                   init_conf=vote_share, init_min_conf=agree_thr)
        for o in orders
    ]
    preds = borda_agg([x["margins"] for x in r2], top_n)
    return preds, r1, r2


def eval_zeroshot_backbone(backbone: str, out_file: Path):
    if out_file.exists():
        print(f"[SKIP] {out_file} already exists.")
        return json.loads(out_file.read_text())

    print(f"\n==================== EXP: ZEROSHOT {backbone} (11 DATASETS) ====================", flush=True)
    seeds5 = [3407, 3408, 3409, 3410, 3411]
    seeds10 = list(range(3407, 3417))
    ckpt_file = out_file.with_suffix(".partial.json")
    res = json.loads(ckpt_file.read_text()) if ckpt_file.exists() else {}
    # Reuse already-computed baselines for ViT-B16 from archived ablation + p5 orders10 cache
    arch_file = OUT_DIR / "exp1_anchored_ablation.json"
    arch = json.loads(arch_file.read_text()) if (backbone == "ViT-B16" and arch_file.exists()) else {}

    for ds in ALL_DATASETS:
        if ds in res:
            print(f"[RESUME {backbone}/{ds}] already cached.", flush=True)
            continue
        t_ds = time.time()
        feats, labels, weights = load_dataset(ds, backbone)
        N = len(labels)
        logits = (feats @ weights.T * 100.0).astype(np.float32)
        zs = accuracy(logits.argmax(axis=1), labels)
        base_seeds = seeds5[:3] if N > 15000 else seeds5

        if ds in arch:
            prev = arch[ds]
            tda_iid_m, tda_dir_m = prev["tda_iid_mean"], prev["tda_dir001_mean"]
            dpe_iid_m, dpe_dir_m = prev["dpe_iid_mean"], prev["dpe_dir001_mean"]
            ttc_dir_m, ttc_dir_sd = prev["ttc_dir001_mean"], prev["ttc_dir001_std"]
            ttc_cls_m, ttc_asc = prev["ttc_cls_mean"], prev["ttc_conf_asc"]
            sync_acc, qmc_acc = prev["sync3"], prev["qmc1"]
            t_ttc_1pass = prev["ms_per_img"]["ttc_1x"] * N / 1000.0
            t_qmc = prev["ms_per_img"]["qmc_1x"] * N / 1000.0
            t_sync = prev["ms_per_img"]["sync_3x"] * N / 1000.0
            # Load exact 10-order vanilla TTC cache from results/p5
            p5_o = np.load(RESULTS_ROOT / "p5" / f"orders10_{ds}.npz")
            assert np.array_equal(p5_o["labels"], labels), f"Label mismatch for {ds}"
            top_n = p5_o["topn"][0]
            ttc_preds10 = p5_o["preds"]
            ttc_margins10 = p5_o["margins"]
            ttc_accs5 = [accuracy(ttc_preds10[i], labels) for i in range(5)]
            ttc_accs10 = [accuracy(ttc_preds10[i], labels) for i in range(10)]
            agg5_pred = borda_agg([ttc_margins10[i] for i in range(5)], top_n)
            agg10_pred = borda_agg([ttc_margins10[i] for i in range(10)], top_n)
            ttc_pred0 = ttc_preds10[0]
            dir0_pred = run_stream(feats, weights, order=make_stream_order(labels, logits, "dirichlet", 3407, 0.01), want_margins=False)["preds"]
            qmc_pred = None
        else:
            tda_iid = [accuracy(run_tda_fast(feats, weights, stream_order(N, s)), labels) for s in base_seeds]
            tda_dir = [accuracy(run_tda_fast(feats, weights, make_stream_order(labels, logits, "dirichlet", s, 0.01)), labels) for s in base_seeds]
            dpe_iid = [accuracy(run_dpe_fast(feats, weights, stream_order(N, s)), labels) for s in base_seeds]
            dpe_dir = [accuracy(run_dpe_fast(feats, weights, make_stream_order(labels, logits, "dirichlet", s, 0.01)), labels) for s in base_seeds]
            tda_iid_m, tda_dir_m = float(np.mean(tda_iid)), float(np.mean(tda_dir))
            dpe_iid_m, dpe_dir_m = float(np.mean(dpe_iid)), float(np.mean(dpe_dir))

            t0 = time.time()
            ttc_r10 = [run_stream(feats, weights, order=stream_order(N, s), want_margins=True) for s in seeds10]
            t_ttc_1pass = (time.time() - t0) / 10.0
            top_n = ttc_r10[0]["top_n"]
            ttc_accs5 = [accuracy(x["preds"], labels) for x in ttc_r10[:5]]
            ttc_accs10 = [accuracy(x["preds"], labels) for x in ttc_r10]
            agg5_pred = borda_agg([x["margins"] for x in ttc_r10[:5]], top_n)
            agg10_pred = borda_agg([x["margins"] for x in ttc_r10], top_n)
            ttc_pred0 = ttc_r10[0]["preds"]

            dir_runs = [run_stream(feats, weights, order=make_stream_order(labels, logits, "dirichlet", s, 0.01), want_margins=False) for s in base_seeds]
            ttc_dir_accs = [accuracy(x["preds"], labels) for x in dir_runs]
            ttc_dir_m, ttc_dir_sd = float(np.mean(ttc_dir_accs)), float(np.std(ttc_dir_accs))
            dir0_pred = dir_runs[0]["preds"]
            if backbone == "ViT-B16":
                cls_runs = [run_stream(feats, weights, order=make_stream_order(labels, logits, "class_sorted", s), want_margins=False) for s in base_seeds]
                ttc_cls_m = float(np.mean([accuracy(x["preds"], labels) for x in cls_runs]))
                ttc_asc = accuracy(run_stream(feats, weights, order=make_stream_order(labels, logits, "conf_asc", 3407), want_margins=False)["preds"], labels)
            else:
                ttc_cls_m, ttc_asc = 0.0, 0.0

            t0 = time.time()
            qmc_pred = run_qmc_ttc_1x(feats, weights)
            t_qmc = time.time() - t0
            qmc_acc = accuracy(qmc_pred, labels)

            t0 = time.time()
            sync_pred = run_sync_ttc(feats, weights, rounds=3, rank_by="prob")["preds"]
            t_sync = time.time() - t0
            sync_acc = accuracy(sync_pred, labels)

        # C-RC-TTC R=3 (6x) & R=5 (10x) — clean unanchored canonical governance!
        t0 = time.time()
        crc3_pred, _, _ = run_c_rc_ttc(feats, weights, R=3)
        t_crc3 = time.time() - t0

        t0 = time.time()
        crc5_pred, _, _ = run_c_rc_ttc(feats, weights, R=5)
        t_crc5 = time.time() - t0

        # Paired bootstrap CIs
        ci_vs_agg10 = paired_bootstrap_delta(crc5_pred, agg10_pred, labels, n_boot=2000, seed=0)
        ci_vs_ttc0 = paired_bootstrap_delta(crc5_pred, ttc_pred0, labels, n_boot=2000, seed=0)
        ci_vs_dir0 = paired_bootstrap_delta(crc5_pred, dir0_pred, labels, n_boot=2000, seed=0)

        inv_diff = None
        if ds == "eurosat":
            o_test = make_stream_order(labels, logits, "dirichlet", 9999, 0.01)
            p_perm, _, _ = run_c_rc_ttc(feats[o_test], weights, R=5)
            inv_o = np.empty_like(o_test)
            inv_o[o_test] = np.arange(N)
            inv_diff = int((p_perm[inv_o] != crc5_pred).sum())

        entry = {
            "n": N,
            "is_dev": ds in DEV_DATASETS,
            "zs": zs,
            "tda_iid_mean": tda_iid_m,
            "tda_dir001_mean": tda_dir_m,
            "dpe_iid_mean": dpe_iid_m,
            "dpe_dir001_mean": dpe_dir_m,
            "ttc_iid5_mean": float(np.mean(ttc_accs5)),
            "ttc_iid5_std": float(np.std(ttc_accs5)),
            "ttc_iid5_worst": float(np.min(ttc_accs5)),
            "ttc_iid10_range": float(np.max(ttc_accs10) - np.min(ttc_accs10)),
            "ttc_dir001_mean": ttc_dir_m,
            "ttc_dir001_std": ttc_dir_sd,
            "ttc_cls_mean": ttc_cls_m,
            "ttc_conf_asc": ttc_asc,
            "agg5": accuracy(agg5_pred, labels),
            "agg10": accuracy(agg10_pred, labels),
            "sync3": sync_acc,
            "qmc1": qmc_acc,
            "crc3": accuracy(crc3_pred, labels),
            "crc5": accuracy(crc5_pred, labels),
            "ci_crc5_vs_agg10": {"mean": ci_vs_agg10[0], "lo": ci_vs_agg10[1], "hi": ci_vs_agg10[2]},
            "ci_crc5_vs_ttc3407": {"mean": ci_vs_ttc0[0], "lo": ci_vs_ttc0[1], "hi": ci_vs_ttc0[2]},
            "ci_crc5_vs_dir001": {"mean": ci_vs_dir0[0], "lo": ci_vs_dir0[1], "hi": ci_vs_dir0[2]},
            "ms_per_img": {
                "ttc_1x": t_ttc_1pass * 1000.0 / N,
                "qmc_1x": t_qmc * 1000.0 / N,
                "sync_3x": t_sync * 1000.0 / N,
                "crc_3": t_crc3 * 1000.0 / N,
                "crc_5": t_crc5 * 1000.0 / N,
            },
            "invariance_diff": inv_diff,
        }
        res[ds] = entry
        save_json(res, ckpt_file)
        print(f"[{backbone}/{ds:<13}] ZS={zs:5.2f} | TDA={entry['tda_iid_mean']:5.2f}/{entry['tda_dir001_mean']:5.2f} | "
              f"TTC(iid)={entry['ttc_iid5_mean']:5.2f} TTC(dir)={entry['ttc_dir001_mean']:5.2f} | "
              f"Agg10={entry['agg10']:5.2f} | QMC1={entry['qmc1']:5.2f} | CRC3={entry['crc3']:5.2f} | "
              f"CRC5={entry['crc5']:5.2f} (dAgg10={ci_vs_agg10[0]:+.2f} [{ci_vs_agg10[1]:+.2f},{ci_vs_agg10[2]:+.2f}]) "
              f"({time.time()-t_ds:.1f}s)", flush=True)

    # Summary averages
    def avg(key, subset=ALL_DATASETS):
        return float(np.mean([res[d][key] for d in subset]))
    summary = {k: avg(k) for k in ("zs", "tda_iid_mean", "tda_dir001_mean", "dpe_iid_mean", "dpe_dir001_mean",
                                   "ttc_iid5_mean", "ttc_iid5_worst", "ttc_dir001_mean", "ttc_cls_mean",
                                   "ttc_conf_asc", "agg5", "agg10", "sync3", "qmc1", "crc3", "crc5")}
    summary["holdout_ttc_iid"] = avg("ttc_iid5_mean", HOLDOUT_DATASETS)
    summary["holdout_ttc_dir001"] = avg("ttc_dir001_mean", HOLDOUT_DATASETS)
    summary["holdout_agg10"] = avg("agg10", HOLDOUT_DATASETS)
    summary["holdout_qmc1"] = avg("qmc1", HOLDOUT_DATASETS)
    summary["holdout_crc3"] = avg("crc3", HOLDOUT_DATASETS)
    summary["holdout_crc5"] = avg("crc5", HOLDOUT_DATASETS)
    payload = {"backbone": backbone, "datasets": res, "summary": summary}
    save_json(payload, out_file)
    print(f"=== [{backbone} AVG] ZS={summary['zs']:.2f} | TDA={summary['tda_iid_mean']:.2f} | DPE={summary['dpe_iid_mean']:.2f} | "
          f"TTC(iid)={summary['ttc_iid5_mean']:.2f} | TTC(dir0.01)={summary['ttc_dir001_mean']:.2f} | "
          f"Agg10={summary['agg10']:.2f} | QMC1={summary['qmc1']:.2f} | CRC3={summary['crc3']:.2f} | CRC5={summary['crc5']:.2f} ===", flush=True)
    return payload


def eval_noniid_stress(out_file: Path):
    if out_file.exists():
        print(f"[SKIP] {out_file} already exists.")
        return json.loads(out_file.read_text())

    print("\n==================== EXP3: NON-IID STRESS TEST (6 REGIMES x 11 DATASETS, ViT-B16) ====================", flush=True)
    seeds = [3407, 3408, 3409, 3410, 3411]
    regimes = [
        ("iid", "iid", 0.0),
        ("dir_0.5", "dirichlet", 0.5),
        ("dir_0.1", "dirichlet", 0.1),
        ("dir_0.01", "dirichlet", 0.01),
        ("class_sorted", "class_sorted", 0.0),
        ("conf_asc", "conf_asc", 0.0),
    ]
    res = {}
    for ds in ALL_DATASETS:
        feats, labels, weights = load_dataset(ds, "ViT-B16")
        N = len(labels)
        logits = (feats @ weights.T * 100.0).astype(np.float32)
        ds_res = {"ttc": {}, "tda": {}, "dpe": {}}
        for rname, reg, alpha in regimes:
            use_seeds = [3407] if reg == "conf_asc" else (seeds[:3] if N > 15000 else seeds)
            ttc_a, tda_a, dpe_a = [], [], []
            for s in use_seeds:
                o = make_stream_order(labels, logits, regime=reg, seed=s, alpha=alpha)
                ttc_a.append(accuracy(run_stream(feats, weights, order=o, want_margins=False)["preds"], labels))
                tda_a.append(accuracy(run_tda_fast(feats, weights, order=o), labels))
                dpe_a.append(accuracy(run_dpe_fast(feats, weights, order=o), labels))
            ds_res["ttc"][rname] = {"mean": float(np.mean(ttc_a)), "std": float(np.std(ttc_a)), "worst": float(np.min(ttc_a))}
            ds_res["tda"][rname] = {"mean": float(np.mean(tda_a)), "std": float(np.std(tda_a))}
            ds_res["dpe"][rname] = {"mean": float(np.mean(dpe_a)), "std": float(np.std(dpe_a))}
        res[ds] = ds_res
        print(f"[NonIID/{ds:<13}] TTC: iid={ds_res['ttc']['iid']['mean']:5.2f} d0.5={ds_res['ttc']['dir_0.5']['mean']:5.2f} "
              f"d0.1={ds_res['ttc']['dir_0.1']['mean']:5.2f} d0.01={ds_res['ttc']['dir_0.01']['mean']:5.2f} "
              f"cls={ds_res['ttc']['class_sorted']['mean']:5.2f} asc={ds_res['ttc']['conf_asc']['mean']:5.2f}", flush=True)

    summary = {}
    for method in ("ttc", "tda", "dpe"):
        summary[method] = {rname: float(np.mean([res[d][method][rname]["mean"] for d in ALL_DATASETS])) for rname, _, _ in regimes}
    payload = {"datasets": res, "summary": summary}
    save_json(payload, out_file)
    print("=== [NonIID AVG] ===", json.dumps(summary, indent=2), flush=True)
    return payload


def eval_ood_domain_gen(out_file: Path):
    if out_file.exists():
        print(f"[SKIP] {out_file} already exists.")
        return json.loads(out_file.read_text())

    from ttc.data.datasets import imagenet_a_class_number, imagenet_r_class_number
    from ttc.methods.ttc.fusion import feature_fusion

    print("\n==================== EXP4: OOD DOMAIN GENERALIZATION (ViT-B16, 0aug & 10aug) ====================", flush=True)
    dg_datasets = ["ImageNetA", "ImageNetR", "ImageNetSketch", "ImageNetV2"]
    seeds5 = [3407, 3408, 3409, 3410, 3411]
    seeds10 = list(range(3407, 3417))
    res = {}

    for aug in (0, 10):
        res[f"{aug}aug"] = {}
        for ds in dg_datasets:
            t_ds = time.time()
            run_dir = FEATURE_ROOT / "domain_gen" / "ViT-B16" / ds
            stream_dir = run_dir / f"{aug}aug"
            weights_t = torch.from_numpy(load_safetensors(run_dir / "text_weights_cupl.safetensors", "text_weights_cupl"))
            if ds == "ImageNetA":
                weights_t = weights_t[imagenet_a_class_number, :]
            elif ds == "ImageNetR":
                weights_t = weights_t[imagenet_r_class_number, :]
            feats_t = torch.from_numpy(load_safetensors(stream_dir / "test_f.safetensors", "test_f"))
            labels = load_safetensors(stream_dir / "test_l.safetensors", "test_l").astype(np.int64)
            if feats_t.dim() == 3:
                feats_t = feature_fusion(feats_t, weights_t, alpha=0.0)
            feats = feats_t.numpy().astype(np.float32)
            weights = weights_t.numpy().astype(np.float32)
            N = len(labels)
            logits = (feats @ weights.T * 100.0).astype(np.float32)
            zs = accuracy(logits.argmax(axis=1), labels)

            base_s = seeds5[:3] if N > 15000 else seeds5
            tda_iid = [accuracy(run_tda_fast(feats, weights, stream_order(N, s)), labels) for s in base_s]
            dpe_iid = [accuracy(run_dpe_fast(feats, weights, stream_order(N, s)), labels) for s in base_s]
            ttc_r10 = [run_stream(feats, weights, order=stream_order(N, s), want_margins=True) for s in seeds10]
            top_n = ttc_r10[0]["top_n"]
            ttc_accs5 = [accuracy(x["preds"], labels) for x in ttc_r10[:5]]
            agg10_pred = borda_agg([x["margins"] for x in ttc_r10], top_n)
            dir_runs = [run_stream(feats, weights, order=make_stream_order(labels, logits, "dirichlet", s, 0.01), want_margins=False) for s in base_s]
            ttc_dir = [accuracy(x["preds"], labels) for x in dir_runs]

            qmc_pred = run_qmc_ttc_1x(feats, weights)
            crc3_pred, _, _ = run_c_rc_ttc(feats, weights, R=3)
            crc5_pred, _, _ = run_c_rc_ttc(feats, weights, R=5)
            ci_agg10 = paired_bootstrap_delta(crc5_pred, agg10_pred, labels, n_boot=2000, seed=0)
            ci_dir0 = paired_bootstrap_delta(crc5_pred, dir_runs[0]["preds"], labels, n_boot=2000, seed=0)

            entry = {
                "n": N, "zs": zs,
                "tda_iid": float(np.mean(tda_iid)),
                "dpe_iid": float(np.mean(dpe_iid)),
                "ttc_iid5_mean": float(np.mean(ttc_accs5)),
                "ttc_iid5_std": float(np.std(ttc_accs5)),
                "ttc_iid5_worst": float(np.min(ttc_accs5)),
                "ttc_dir001_mean": float(np.mean(ttc_dir)),
                "agg10": accuracy(agg10_pred, labels),
                "qmc1": accuracy(qmc_pred, labels),
                "crc3": accuracy(crc3_pred, labels),
                "crc5": accuracy(crc5_pred, labels),
                "ci_crc5_vs_agg10": {"mean": ci_agg10[0], "lo": ci_agg10[1], "hi": ci_agg10[2]},
                "ci_crc5_vs_dir001": {"mean": ci_dir0[0], "lo": ci_dir0[1], "hi": ci_dir0[2]},
            }
            res[f"{aug}aug"][ds] = entry
            print(f"[OOD/{aug}aug/{ds:<14}] ZS={zs:5.2f} | TTC(iid)={entry['ttc_iid5_mean']:5.2f} TTC(dir)={entry['ttc_dir001_mean']:5.2f} | "
                  f"Agg10={entry['agg10']:5.2f} | QMC1={entry['qmc1']:5.2f} | CRC3={entry['crc3']:5.2f} | CRC5={entry['crc5']:5.2f} "
                  f"(dAgg10={ci_agg10[0]:+.2f}) ({time.time()-t_ds:.1f}s)", flush=True)

    summary = {}
    for ak in ("0aug", "10aug"):
        summary[ak] = {k: float(np.mean([res[ak][d][k] for d in dg_datasets]))
                       for k in ("zs", "tda_iid", "dpe_iid", "ttc_iid5_mean", "ttc_dir001_mean", "agg10", "qmc1", "crc3", "crc5")}
    payload = {"results": res, "summary": summary}
    save_json(payload, out_file)
    print("=== [OOD AVG] ===", json.dumps(summary, indent=2), flush=True)
    return payload


def eval_cross_and_base2new(out_file: Path):
    if out_file.exists():
        print(f"[SKIP] {out_file} already exists.")
        return json.loads(out_file.read_text())

    print("\n==================== EXP5: CROSS-DATASET & BASE-TO-NOVEL (CoOp 3 SEEDS) ====================", flush=True)
    coop_seeds = [1, 2, 3]
    cross_ds = [d for d in ALL_DATASETS if d != "imagenet"]
    cross_res = {}
    for ds in cross_ds:
        stream_dir = FEATURE_ROOT / "cross" / ds
        feats = load_safetensors(stream_dir / "test_f.safetensors", "test_f")
        labels = load_safetensors(stream_dir / "test_l.safetensors", "test_l").astype(np.int64)
        N = len(labels)
        zs_l, ttc_l, dir_l, qmc_l, crc5_l = [], [], [], [], []
        for cs in coop_seeds:
            w = load_safetensors(stream_dir / f"seed{cs}" / "text_weights.safetensors", "text_weights")
            logits = (feats @ w.T * 100.0).astype(np.float32)
            zs_l.append(accuracy(logits.argmax(axis=1), labels))
            ttc_l.append(accuracy(run_stream(feats, w, order=stream_order(N, 3407), want_margins=False)["preds"], labels))
            dir_l.append(accuracy(run_stream(feats, w, order=make_stream_order(labels, logits, "dirichlet", 3407, 0.01), want_margins=False)["preds"], labels))
            qmc_l.append(accuracy(run_qmc_ttc_1x(feats, w), labels))
            crc5_l.append(accuracy(run_c_rc_ttc(feats, w, R=5)[0], labels))
        cross_res[ds] = {
            "zs": float(np.mean(zs_l)), "ttc_iid": float(np.mean(ttc_l)),
            "ttc_dir001": float(np.mean(dir_l)), "qmc1": float(np.mean(qmc_l)),
            "crc5": float(np.mean(crc5_l)),
        }
        print(f"[Cross/{ds:<13}] ZS={cross_res[ds]['zs']:5.2f} | TTC={cross_res[ds]['ttc_iid']:5.2f} "
              f"dir={cross_res[ds]['ttc_dir001']:5.2f} | QMC1={cross_res[ds]['qmc1']:5.2f} | CRC5={cross_res[ds]['crc5']:5.2f}", flush=True)

    # Base-to-Novel (novel split = zero-shot transfer to unseen classes! 11 datasets x 3 CoOp seeds)
    b2n_res = {}
    for ds in ALL_DATASETS:
        stream_dir = FEATURE_ROOT / "base2new" / ds / "new"
        feats = load_safetensors(stream_dir / "test_f.safetensors", "test_f")
        labels = load_safetensors(stream_dir / "test_l.safetensors", "test_l").astype(np.int64)
        N = len(labels)
        zs_l, ttc_l, dir_l, qmc_l, crc5_l = [], [], [], [], []
        for cs in coop_seeds:
            w = load_safetensors(stream_dir / f"seed{cs}" / "text_weights.safetensors", "text_weights")
            logits = (feats @ w.T * 100.0).astype(np.float32)
            zs_l.append(accuracy(logits.argmax(axis=1), labels))
            ttc_l.append(accuracy(run_stream(feats, w, order=stream_order(N, 3407), want_margins=False)["preds"], labels))
            dir_l.append(accuracy(run_stream(feats, w, order=make_stream_order(labels, logits, "dirichlet", 3407, 0.01), want_margins=False)["preds"], labels))
            qmc_l.append(accuracy(run_qmc_ttc_1x(feats, w), labels))
            crc5_l.append(accuracy(run_c_rc_ttc(feats, w, R=5)[0], labels))
        b2n_res[ds] = {
            "zs": float(np.mean(zs_l)), "ttc_iid": float(np.mean(ttc_l)),
            "ttc_dir001": float(np.mean(dir_l)), "qmc1": float(np.mean(qmc_l)),
            "crc5": float(np.mean(crc5_l)),
        }
        print(f"[Novel/{ds:<13}] ZS={b2n_res[ds]['zs']:5.2f} | TTC={b2n_res[ds]['ttc_iid']:5.2f} "
              f"dir={b2n_res[ds]['ttc_dir001']:5.2f} | QMC1={b2n_res[ds]['qmc1']:5.2f} | CRC5={b2n_res[ds]['crc5']:5.2f}", flush=True)

    summary = {
        "cross_avg": {k: float(np.mean([cross_res[d][k] for d in cross_ds])) for k in ("zs", "ttc_iid", "ttc_dir001", "qmc1", "crc5")},
        "novel_avg": {k: float(np.mean([b2n_res[d][k] for d in ALL_DATASETS])) for k in ("zs", "ttc_iid", "ttc_dir001", "qmc1", "crc5")},
    }
    payload = {"cross": cross_res, "novel": b2n_res, "summary": summary}
    save_json(payload, out_file)
    print("=== [CROSS / NOVEL AVG] ===", json.dumps(summary, indent=2), flush=True)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default="1,2,3,4,5")
    args = ap.parse_args()
    exps = set(args.exps.split(","))
    if "1" in exps:
        eval_zeroshot_backbone("ViT-B16", OUT_DIR / "exp1_zeroshot_vitb16.json")
    if "2" in exps:
        eval_zeroshot_backbone("RN50", OUT_DIR / "exp2_zeroshot_rn50.json")
    if "3" in exps:
        eval_noniid_stress(OUT_DIR / "exp3_noniid_stress.json")
    if "4" in exps:
        eval_ood_domain_gen(OUT_DIR / "exp4_ood_domain_gen.json")
    if "5" in exps:
        eval_cross_and_base2new(OUT_DIR / "exp5_cross_and_base2new.json")


if __name__ == "__main__":
    main()
