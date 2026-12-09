"""Full ICML 2027 Evaluation of Dual-Space Verification TTC (DSV-TTC) + TransCLIP Baseline.

Strictly frozen on the 4 ViT-B/16 development datasets (DTD, EuroSAT, Pets, Flowers102):
  - Step 1 (1x QMC-TTC): Strictly order-invariant golden-ratio class-stratified candidate verification.
  - Step 2 (ZCA-Manifold EM): Closed-form Gaussian-Laplacian transductive calibration on ZCA features
    anchored by QMC-TTC verification shifts (delta_scale=2.0, ll_mul=20.0, lap_mul=6.0, k_nn=5, n_iter=15).
  - Step 3 (Calibrated Multi-Phase QMC Verification): Re-verifies calibrated logits
    (beta=0.5 blend of CLIP + standardized manifold log-posterior) with consensus-governed memories
    over 1 phase (DSV-2x, 2x verification passes) or 3 phases (DSV-4x, 4x verification passes).

Evaluates head-to-head against CLIP-ZS, TDA, DPE, TransCLIP (NeurIPS 2024), TTC (NeurIPS 2026),
Agg-10x, and C-RC-TTC across:
  - Exp 1: 11 Zero-Shot Benchmarks (CLIP ViT-B/16) + exact order invariance test + paired bootstrap CIs
  - Exp 2: 11 Zero-Shot Benchmarks (CLIP ResNet-50)
  - Exp 4: 4 OOD Domain Generalization Benchmarks (ImageNet-A/R/Sketch/V2, 0aug & 10aug)
  - Exp 5: Prompt-Tuned Transfer (Cross-Dataset 10 targets + Base-to-Novel 11 novel, 3 CoOp seeds)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "icml"
FEATURE_ROOT = ROOT / "features"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "upstream" / "src"))

import rc_ttc
from run_icml_all import (
    ALL_DATASETS, DEV_DATASETS, HOLDOUT_DATASETS,
    load_dataset, load_safetensors, accuracy, borda_agg,
    stratified_qmc_order, _zca_fit, _zca_apply, paired_bootstrap_delta,
    make_stream_order, run_stream,
)


def build_knn_graph(X: np.ndarray, k_nn: int = 5, chunk: int = 2048):
    """Memory-safe O(N*k) chunked cosine k-NN affinity matrix (strictly permutation-equivariant)."""
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    # Use MPS acceleration for large N (e.g. ImageNet 50K) if available!
    N = Xf.shape[0]
    use_mps = (N >= 15000) and torch.backends.mps.is_available()
    rows_l, cols_l, vals_l = [], [], []
    if use_mps:
        Xt = torch.from_numpy(Xf).to("mps", dtype=torch.float16)
        for i0 in range(0, N, chunk):
            i1 = min(i0 + chunk, N)
            sim = (Xt[i0:i1] @ Xt.T).float()
            ar = torch.arange(i1 - i0, device="mps")
            sim[ar, ar + i0] = -2.0
            topv, topi = torch.topk(sim, k=k_nn, dim=1)
            rows_l.append(np.repeat(np.arange(i0, i1, dtype=np.int64), k_nn))
            cols_l.append(topi.cpu().numpy().astype(np.int64).ravel())
            vals_l.append(np.maximum(topv.cpu().numpy().astype(np.float64).ravel(), 0.0) ** 2)
        del Xt
        torch.mps.empty_cache()
    else:
        for i0 in range(0, N, chunk):
            i1 = min(i0 + chunk, N)
            sim = Xf[i0:i1] @ Xf.T
            sim[np.arange(i1 - i0), np.arange(i0, i1)] = -2.0
            idx = np.argpartition(-sim, k_nn, axis=1)[:, :k_nn]
            rr = np.repeat(np.arange(i0, i1, dtype=np.int64), k_nn)
            cc = idx.ravel().astype(np.int64)
            vv = np.maximum(sim[np.arange(i1 - i0)[:, None], idx].ravel(), 0.0).astype(np.float64) ** 2
            rows_l.append(rr); cols_l.append(cc); vals_l.append(vv)

    W_sp = csr_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(N, N))
    W_sp = 0.5 * (W_sp + W_sp.T)
    deg = np.asarray(W_sp.sum(axis=1)).ravel()[:, None] + 1e-8
    return W_sp, deg


def transductive_gmm_lap(X: np.ndarray, logits_anchor: np.ndarray, W_sp, deg,
                         n_iter: int = 15, ll_mul: float = 20.0, lap_mul: float = 6.0, gamma: float = 1.0):
    """Order-invariant closed-form Gaussian + Laplacian + KL-text-anchor EM."""
    Xf = np.asarray(X, dtype=np.float64)
    N, D = Xf.shape
    l0 = np.asarray(logits_anchor, dtype=np.float64)
    l0 = l0 - l0.max(axis=1, keepdims=True)
    y_hat = np.exp(l0); y_hat /= y_hat.sum(axis=1, keepdims=True)
    log_yhat = np.log(np.maximum(y_hat, 1e-12))

    z = y_hat.copy()
    ex2 = np.mean(Xf * Xf, axis=0)
    for _ in range(n_iter):
        nk = z.sum(axis=0) + 1e-6
        mu = (z.T @ Xf) / nk[:, None]
        emu2 = (nk[:, None] * (mu * mu)).sum(axis=0) / N
        var = np.maximum(ex2 - emu2, 1e-4)
        inv_var = 1.0 / var
        quad_mu = 0.5 * np.sum((mu * mu) * inv_var[None, :], axis=1)
        gmm_ll = ((Xf * inv_var[None, :]) @ mu.T - quad_mu[None, :]) / D
        lap = (W_sp @ z) / deg
        sc = gmm_ll * ll_mul + gamma * log_yhat + lap_mul * lap
        sc -= sc.max(axis=1, keepdims=True)
        z = np.exp(sc); z /= z.sum(axis=1, keepdims=True)
    return z, sc


def run_ttc_custom(X_zca: np.ndarray, logits_eff: np.ndarray, order: np.ndarray,
                   init_assign=None, init_conf=None, init_min_conf: float = 0.5,
                   memory_size: int = 16, lam: float = 0.03, ridge: float = 0.3, attempts: int = 3):
    N, D = X_zca.shape
    C = logits_eff.shape[1]
    X = np.ascontiguousarray(X_zca[order], dtype=np.float32)
    L = np.ascontiguousarray(logits_eff[order], dtype=np.float32)
    top_n = np.ascontiguousarray(np.argsort(L, axis=-1)[:, -attempts:][:, ::-1].astype(np.int64))
    mem_f, mem_c, vc, inv_c, cv = rc_ttc._alloc_memory(C, D, memory_size)
    if init_assign is not None:
        ia = np.asarray(init_assign)[order].astype(np.int64)
        ic = np.asarray(init_conf)[order].astype(np.float32)
        rc_ttc._init_assignments(mem_f, mem_c, vc, cv, X, L * np.float32(lam), ia, ic,
                                 0, memory_size, C, np.float32(init_min_conf))
        # Class-coverage guarantee: fallback to top-m calibrated logits for any starved class
        for c in range(C):
            if vc[c] == 0:
                idx_c = np.argsort(-L[:, c])[:memory_size]
                k_c = len(idx_c)
                mem_f[c, :k_c] = X[idx_c]
                mem_c[c, :k_c] = (lam * L[idx_c, c]).astype(np.float32)
                vc[c] = k_c
                cv[c] = False
    else:
        rc_ttc._initialize_dynamic(mem_f, mem_c, vc, cv, X, L * np.float32(lam), top_n, 0, memory_size, C)

    gt = np.full(N, -np.inf, dtype=np.float32)
    dd = np.ones(N, dtype=np.float32)
    preds_o, margins_o, _, _ = rc_ttc._run_loop_v2(
        X, L, top_n, mem_f, mem_c, vc, inv_c, cv,
        attempts, np.float32(lam), np.float32(ridge), np.float32(0.375 * (attempts - 1)),
        memory_size, 0, min(8, memory_size), gt, dd, np.float32(0.0), np.float32(0.98), False, True
    )
    inv = np.empty_like(order)
    inv[order] = np.arange(N)
    return preds_o[inv], margins_o[inv], top_n[inv]


def run_dsv_suite(feats: np.ndarray, weights: np.ndarray, need_baselines: bool = True):
    """Run TransCLIP (raw), ZCA-TransCLIP (ablation), DSV-EM, DSV-2x, and DSV-4x.
    ALL methods are 100% strictly permutation-equivariant (0.00 pp order variance).
    """
    f = np.asarray(feats, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    fn_raw = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    wn = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-8)
    N = fn_raw.shape[0]
    logits_raw = (fn_raw @ wn.T * 100.0).astype(np.float32)
    # Pre-index all rows by canonical order for bit-exact 0/N permutation equivariance!
    from run_icml_all import canonical_order
    canon_idx = canonical_order(fn_raw, logits_raw)
    inv_canon = np.empty_like(canon_idx)
    inv_canon[canon_idx] = np.arange(N)
    fn = np.ascontiguousarray(fn_raw[canon_idx])
    logits_clip = np.ascontiguousarray(logits_raw[canon_idx])

    out = {}
    if need_baselines:
        W_raw, deg_raw = build_knn_graph(fn, k_nn=5)
        z_tc_raw, _ = transductive_gmm_lap(fn, logits_clip, W_raw, deg_raw, n_iter=15, ll_mul=20.0, lap_mul=6.0, gamma=1.0)
        out["transclip_raw"] = z_tc_raw.argmax(axis=1)

    t0 = time.time()
    mu_z, W_z = _zca_fit(fn)
    X_zca = _zca_apply(fn, mu_z, W_z)
    W_zca, deg_zca = build_knn_graph(X_zca, k_nn=5)

    if need_baselines:
        z_tc_zca, _ = transductive_gmm_lap(X_zca, logits_clip, W_zca, deg_zca, n_iter=15, ll_mul=20.0, lap_mul=6.0, gamma=1.0)
        out["transclip_zca"] = z_tc_zca.argmax(axis=1)

    # Step 1: 1x QMC-TTC (strictly order-invariant!)
    ord0 = stratified_qmc_order(X_zca, logits_clip, phase_seed=0, within_mode="interleaved_strata")
    p1, m1, tn1 = run_ttc_custom(X_zca, logits_clip, ord0)
    out["qmc1"] = p1

    # Step 2: ZCA-Manifold EM anchored on QMC-TTC verification shifts (frozen delta_scale=2.0)
    m1_f = m1.astype(np.float64)
    sd1 = np.maximum(m1_f.std(axis=1, keepdims=True), 1e-6)
    delta_l = -(m1_f - m1_f.mean(axis=1, keepdims=True)) / sd1
    logits_p1 = logits_clip.astype(np.float64).copy()
    logits_p1[np.arange(N)[:, None], tn1] += 2.0 * delta_l
    z_em, sc_em = transductive_gmm_lap(X_zca, logits_p1, W_zca, deg_zca, n_iter=15, ll_mul=20.0, lap_mul=6.0, gamma=1.0)
    out["dsv_em"] = z_em.argmax(axis=1)

    # Step 3: Calibrated Dual-Space Multi-Phase QMC Verification (beta=0.5 frozen)
    sc_z = (sc_em - sc_em.mean(1, keepdims=True)) / (sc_em.std(1, keepdims=True) + 1e-6)
    logits_cal = (0.5 * logits_clip + 0.5 * (logits_clip.mean(1, keepdims=True) + sc_z * logits_clip.std(1, keepdims=True))).astype(np.float32)

    t_s3 = time.time()
    ms = []
    for ph in (1, 2, 3):
        op = stratified_qmc_order(X_zca, logits_cal, phase_seed=ph, within_mode="interleaved_strata")
        p_ph, m_ph, tn_ph = run_ttc_custom(X_zca, logits_cal, op,
                                           init_assign=z_em.argmax(1), init_conf=z_em.max(1), init_min_conf=0.5)
        ms.append(m_ph)
        if ph == 1:
            out["dsv_2x"] = p_ph
            t_2x = time.time() - t0
    out["dsv_4x"] = borda_agg(ms, tn_ph)
    t_4x = time.time() - t0
    # Un-permute all sample-aligned prediction arrays back to caller order!
    for k in list(out.keys()):
        if isinstance(out[k], np.ndarray) and out[k].shape[0] == N:
            out[k] = out[k][inv_canon]
    out["ms_2x"] = t_2x * 1000.0 / N
    out["ms_4x"] = t_4x * 1000.0 / N
    return out


def eval_backbone(backbone: str, prev_json: Path, out_json: Path):
    print(f"\n==================== DSV-TTC ZEROSHOT {backbone} (11 DATASETS) ====================", flush=True)
    prev = json.loads(prev_json.read_text())
    res = {}
    for ds in ALL_DATASETS:
        t0 = time.time()
        feats, labels, weights = load_dataset(ds, backbone)
        N = len(labels)
        d = run_dsv_suite(feats, weights, need_baselines=True)
        pr = prev["datasets"][ds]

        # Paired bootstrap CIs on ViT-B16 (using cached orders10 for exact Agg10 & TTC comparison!)
        ci_vs_agg10 = None
        ci_vs_tc = paired_bootstrap_delta(d["dsv_4x"], d["transclip_raw"], labels, n_boot=2000, seed=0)
        if backbone == "ViT-B16":
            p5_o = np.load(ROOT / "results" / "p5" / f"orders10_{ds}.npz")
            agg10_pred = borda_agg([p5_o["margins"][i] for i in range(10)], p5_o["topn"][0])
            ci_agg = paired_bootstrap_delta(d["dsv_4x"], agg10_pred, labels, n_boot=2000, seed=0)
            ci_ttc = paired_bootstrap_delta(d["dsv_4x"], p5_o["preds"][0], labels, n_boot=2000, seed=0)
            ci_vs_agg10 = {"mean": ci_agg[0], "lo": ci_agg[1], "hi": ci_agg[2]}
            ci_vs_ttc0 = {"mean": ci_ttc[0], "lo": ci_ttc[1], "hi": ci_ttc[2]}
        else:
            # 1-run TTC seed 3407 for RN50 bootstrap
            ttc0 = run_stream(feats, weights, order=np.random.default_rng(3407).permutation(N), want_margins=False)["preds"]
            ci_ttc = paired_bootstrap_delta(d["dsv_4x"], ttc0, labels, n_boot=2000, seed=0)
            ci_vs_ttc0 = {"mean": ci_ttc[0], "lo": ci_ttc[1], "hi": ci_ttc[2]}

        inv_diff = None
        if ds == "eurosat":
            logits = (feats @ weights.T * 100.0).astype(np.float32)
            o_test = make_stream_order(labels, logits, "dirichlet", 9999, 0.01)
            d_perm = run_dsv_suite(feats[o_test], weights, need_baselines=False)
            inv_o = np.empty_like(o_test); inv_o[o_test] = np.arange(N)
            inv_diff = int((d_perm["dsv_4x"][inv_o] != d["dsv_4x"]).sum())

        entry = dict(pr)
        entry.update({
            "transclip": accuracy(d["transclip_raw"], labels),
            "transclip_zca": accuracy(d["transclip_zca"], labels),
            "dsv_em": accuracy(d["dsv_em"], labels),
            "dsv_2x": accuracy(d["dsv_2x"], labels),
            "dsv_4x": accuracy(d["dsv_4x"], labels),
            "ci_dsv4_vs_agg10": ci_vs_agg10,
            "ci_dsv4_vs_ttc3407": ci_vs_ttc0,
            "ci_dsv4_vs_transclip": {"mean": ci_vs_tc[0], "lo": ci_vs_tc[1], "hi": ci_vs_tc[2]},
            "ms_dsv_2x": d["ms_2x"],
            "ms_dsv_4x": d["ms_4x"],
            "dsv_invariance_diff": inv_diff,
        })
        res[ds] = entry
        print(f"[{backbone}/{ds:<13}] ZS={entry['zs']:5.2f} | TTC={entry['ttc_iid5_mean']:5.2f} | Agg10={entry['agg10']:5.2f} | "
              f"TCLIP={entry['transclip']:5.2f} | TC-ZCA={entry['transclip_zca']:5.2f} | "
              f"DSV-2x={entry['dsv_2x']:5.2f} | DSV-4x={entry['dsv_4x']:5.2f} "
              f"(vsAgg10={entry['dsv_4x']-entry['agg10']:+.2f}, vsTC={entry['dsv_4x']-entry['transclip']:+.2f}) ({time.time()-t0:.1f}s)", flush=True)

    def avg(k, sub=ALL_DATASETS):
        return float(np.mean([res[x][k] for x in sub]))
    keys = ("zs", "tda_iid_mean", "dpe_iid_mean", "transclip", "transclip_zca",
            "ttc_iid5_mean", "ttc_dir001_mean", "agg10", "qmc1", "crc5", "dsv_em", "dsv_2x", "dsv_4x")
    summary = {k: avg(k) for k in keys}
    for k in ("transclip", "transclip_zca", "ttc_iid5_mean", "ttc_dir001_mean", "agg10", "crc5", "dsv_2x", "dsv_4x"):
        summary[f"holdout_{k}"] = avg(k, HOLDOUT_DATASETS)
    payload = {"backbone": backbone, "datasets": res, "summary": summary}
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"=== [{backbone} AVG] TTC={summary['ttc_iid5_mean']:.2f} | TCLIP={summary['transclip']:.2f} | "
          f"Agg10={summary['agg10']:.2f} | DSV-2x={summary['dsv_2x']:.2f} | DSV-4x={summary['dsv_4x']:.2f} "
          f"(Held-out7: Agg10={summary['holdout_agg10']:.2f}, TCLIP={summary['holdout_transclip']:.2f}, DSV-4x={summary['holdout_dsv_4x']:.2f}) ===", flush=True)


def eval_ood(prev_json: Path, out_json: Path):
    from ttc.data.datasets import imagenet_a_class_number, imagenet_r_class_number
    from ttc.methods.ttc.fusion import feature_fusion
    print("\n==================== DSV-TTC OOD DOMAIN GENERALIZATION ====================", flush=True)
    prev = json.loads(prev_json.read_text())
    dg_datasets = ["ImageNetA", "ImageNetR", "ImageNetSketch", "ImageNetV2"]
    res = {}
    for aug in (0, 10):
        ak = f"{aug}aug"
        res[ak] = {}
        for ds in dg_datasets:
            t0 = time.time()
            run_dir = FEATURE_ROOT / "domain_gen" / "ViT-B16" / ds
            stream_dir = run_dir / ak
            weights_t = torch.from_numpy(load_safetensors(run_dir / "text_weights_cupl.safetensors", "text_weights_cupl"))
            if ds == "ImageNetA": weights_t = weights_t[imagenet_a_class_number, :]
            elif ds == "ImageNetR": weights_t = weights_t[imagenet_r_class_number, :]
            feats_t = torch.from_numpy(load_safetensors(stream_dir / "test_f.safetensors", "test_f"))
            labels = load_safetensors(stream_dir / "test_l.safetensors", "test_l").astype(np.int64)
            if feats_t.dim() == 3:
                feats_t = feature_fusion(feats_t, weights_t, alpha=0.0)
            d = run_dsv_suite(feats_t.numpy().astype(np.float32), weights_t.numpy().astype(np.float32), need_baselines=True)
            entry = dict(prev["results"][ak][ds])
            entry.update({
                "transclip": accuracy(d["transclip_raw"], labels),
                "transclip_zca": accuracy(d["transclip_zca"], labels),
                "dsv_em": accuracy(d["dsv_em"], labels),
                "dsv_2x": accuracy(d["dsv_2x"], labels),
                "dsv_4x": accuracy(d["dsv_4x"], labels),
            })
            res[ak][ds] = entry
            print(f"[OOD/{ak}/{ds:<14}] TTC={entry['ttc_iid5_mean']:5.2f} | Agg10={entry['agg10']:5.2f} | "
                  f"TCLIP={entry['transclip']:5.2f} | DSV-2x={entry['dsv_2x']:5.2f} | DSV-4x={entry['dsv_4x']:5.2f} ({time.time()-t0:.1f}s)", flush=True)
    summary = {}
    for ak in ("0aug", "10aug"):
        summary[ak] = {k: float(np.mean([res[ak][d][k] for d in dg_datasets]))
                       for k in ("zs", "tda_iid", "dpe_iid", "transclip", "transclip_zca", "ttc_iid5_mean", "ttc_dir001_mean", "agg10", "qmc1", "crc5", "dsv_2x", "dsv_4x")}
    out_json.write_text(json.dumps({"results": res, "summary": summary}, indent=2))
    print("=== [OOD DSV AVG] ===", json.dumps(summary, indent=2), flush=True)


def eval_transfer(prev_json: Path, out_json: Path):
    print("\n==================== DSV-TTC CROSS & BASE-TO-NOVEL (3 CoOp SEEDS) ====================", flush=True)
    prev = json.loads(prev_json.read_text())
    coop_seeds = [1, 2, 3]
    cross_ds = [d for d in ALL_DATASETS if d != "imagenet"]
    cross_res = {}
    for ds in cross_ds:
        stream_dir = FEATURE_ROOT / "cross" / ds
        feats = load_safetensors(stream_dir / "test_f.safetensors", "test_f")
        labels = load_safetensors(stream_dir / "test_l.safetensors", "test_l").astype(np.int64)
        tc_l, d2_l, d4_l = [], [], []
        for cs in coop_seeds:
            w = load_safetensors(stream_dir / f"seed{cs}" / "text_weights.safetensors", "text_weights")
            d = run_dsv_suite(feats, w, need_baselines=True)
            tc_l.append(accuracy(d["transclip_raw"], labels))
            d2_l.append(accuracy(d["dsv_2x"], labels))
            d4_l.append(accuracy(d["dsv_4x"], labels))
        entry = dict(prev["cross"][ds])
        entry.update({"transclip": float(np.mean(tc_l)), "dsv_2x": float(np.mean(d2_l)), "dsv_4x": float(np.mean(d4_l))})
        cross_res[ds] = entry
        print(f"[Cross/{ds:<13}] TTC={entry['ttc_iid']:5.2f} | TCLIP={entry['transclip']:5.2f} | CRC5={entry['crc5']:5.2f} | DSV-2x={entry['dsv_2x']:5.2f} | DSV-4x={entry['dsv_4x']:5.2f}", flush=True)

    novel_res = {}
    for ds in ALL_DATASETS:
        stream_dir = FEATURE_ROOT / "base2new" / ds / "new"
        feats = load_safetensors(stream_dir / "test_f.safetensors", "test_f")
        labels = load_safetensors(stream_dir / "test_l.safetensors", "test_l").astype(np.int64)
        tc_l, d2_l, d4_l = [], [], []
        for cs in coop_seeds:
            w = load_safetensors(stream_dir / f"seed{cs}" / "text_weights.safetensors", "text_weights")
            d = run_dsv_suite(feats, w, need_baselines=True)
            tc_l.append(accuracy(d["transclip_raw"], labels))
            d2_l.append(accuracy(d["dsv_2x"], labels))
            d4_l.append(accuracy(d["dsv_4x"], labels))
        entry = dict(prev["novel"][ds])
        entry.update({"transclip": float(np.mean(tc_l)), "dsv_2x": float(np.mean(d2_l)), "dsv_4x": float(np.mean(d4_l))})
        novel_res[ds] = entry
        print(f"[Novel/{ds:<13}] TTC={entry['ttc_iid']:5.2f} | TCLIP={entry['transclip']:5.2f} | CRC5={entry['crc5']:5.2f} | DSV-2x={entry['dsv_2x']:5.2f} | DSV-4x={entry['dsv_4x']:5.2f}", flush=True)

    summary = {
        "cross_avg": {k: float(np.mean([cross_res[d][k] for d in cross_ds])) for k in ("zs", "ttc_iid", "ttc_dir001", "transclip", "qmc1", "crc5", "dsv_2x", "dsv_4x")},
        "novel_avg": {k: float(np.mean([novel_res[d][k] for d in ALL_DATASETS])) for k in ("zs", "ttc_iid", "ttc_dir001", "transclip", "qmc1", "crc5", "dsv_2x", "dsv_4x")},
    }
    out_json.write_text(json.dumps({"cross": cross_res, "novel": novel_res, "summary": summary}, indent=2))
    print("=== [CROSS / NOVEL DSV AVG] ===", json.dumps(summary, indent=2), flush=True)


def main():
    eval_backbone("ViT-B16", OUT_DIR / "exp1_zeroshot_vitb16.json", OUT_DIR / "exp1_dsv_vitb16.json")
    eval_backbone("RN50", OUT_DIR / "exp2_zeroshot_rn50.json", OUT_DIR / "exp2_dsv_rn50.json")
    eval_ood(OUT_DIR / "exp4_ood_domain_gen.json", OUT_DIR / "exp4_dsv_ood.json")
    eval_transfer(OUT_DIR / "exp5_cross_and_base2new.json", OUT_DIR / "exp5_dsv_transfer.json")


if __name__ == "__main__":
    main()
