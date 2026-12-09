"""ICML 2027 Gap-Closing Experiments for P06-TTC (DSV-TTC):
Benchmarking against top 2025-2026 VLM-TTA standards (StatA CVPR'25 Highlight,
BCA & FreeTTA CVPR'25, PTA ICML'26, BITTA ICLR'26, DLAE CVPR'26):
  1. Realistic Small Mini-Batch (B in {64, 128, 256, 512, 1024, Full}) &
     Low Effective Classes (K_eff in {2, 5, 10, All}) Stress Tests (StatA protocol).
  2. Held-Out Hyperparameter Sensitivity Sweeps (delta_loc, eta_g, eta_lap, k_nn, beta).
  3. Probability Calibration Audit (15-bin ECE & NLL) across all 11 ViT-B/16 datasets.
  4. Wall-Clock Latency (ms/img) & Peak Memory (MB) Profiling across small/medium/ImageNet-50K.
"""
from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "icml"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "upstream" / "src"))

from run_icml_all import (
    ALL_DATASETS, HOLDOUT_DATASETS, load_dataset, accuracy, borda_agg,
    stratified_qmc_order, _zca_fit, _zca_apply, run_stream, canonical_order,
)
from run_icml_dsv import build_knn_graph, transductive_gmm_lap, run_ttc_custom, run_dsv_suite


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def compute_ece_nll(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += (m.mean()) * abs(acc[m].mean() - conf[m].mean())
    nll = float(-np.mean(np.log(np.maximum(probs[np.arange(len(labels)), labels], 1e-12))))
    return float(ece * 100.0), nll


def run_dsv_parametric(feats: np.ndarray, weights: np.ndarray,
                       delta_scale: float = 2.0, ll_mul: float = 20.0,
                       lap_mul: float = 6.0, k_nn: int = 5, beta: float = 0.5,
                       n_phases: int = 1, return_probs: bool = False):
    f = np.asarray(feats, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    fn_raw = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    wn = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-8)
    N = fn_raw.shape[0]
    logits_raw = (fn_raw @ wn.T * 100.0).astype(np.float32)
    canon_idx = canonical_order(fn_raw, logits_raw)
    inv_canon = np.empty_like(canon_idx)
    inv_canon[canon_idx] = np.arange(N)
    fn = np.ascontiguousarray(fn_raw[canon_idx])
    logits_clip = np.ascontiguousarray(logits_raw[canon_idx])

    k_eff = min(k_nn, max(1, N - 1))
    mu_z, W_z = _zca_fit(fn)
    X_zca = _zca_apply(fn, mu_z, W_z)
    W_zca, deg_zca = build_knn_graph(X_zca, k_nn=k_eff)

    ord0 = stratified_qmc_order(X_zca, logits_clip, phase_seed=0, within_mode="interleaved_strata")
    p1, m1, tn1 = run_ttc_custom(X_zca, logits_clip, ord0)

    m1_f = m1.astype(np.float64)
    sd1 = np.maximum(m1_f.std(axis=1, keepdims=True), 1e-6)
    delta_l = -(m1_f - m1_f.mean(axis=1, keepdims=True)) / sd1
    logits_p1 = logits_clip.astype(np.float64).copy()
    logits_p1[np.arange(N)[:, None], tn1] += delta_scale * delta_l
    z_em, sc_em = transductive_gmm_lap(X_zca, logits_p1, W_zca, deg_zca,
                                       n_iter=15, ll_mul=ll_mul, lap_mul=lap_mul, gamma=1.0)

    sc_z = (sc_em - sc_em.mean(1, keepdims=True)) / (sc_em.std(1, keepdims=True) + 1e-6)
    logits_cal = ((1.0 - beta) * logits_clip + beta * (logits_clip.mean(1, keepdims=True) + sc_z * logits_clip.std(1, keepdims=True))).astype(np.float32)

    ms = []
    for ph in range(1, n_phases + 1):
        op = stratified_qmc_order(X_zca, logits_cal, phase_seed=ph, within_mode="interleaved_strata")
        p_ph, m_ph, tn_ph = run_ttc_custom(X_zca, logits_cal, op,
                                           init_assign=z_em.argmax(1), init_conf=z_em.max(1), init_min_conf=0.5)
        ms.append(m_ph)
    pred = p_ph if n_phases == 1 else borda_agg(ms, tn_ph)
    pred_out = pred[inv_canon]
    if return_probs:
        # Calibrated probability from dual-space posterior + verification margin refinement
        p_clip = softmax_np(logits_clip)[inv_canon]
        p_em = z_em[inv_canon]
        p_cal = softmax_np(logits_cal)[inv_canon]
        return pred_out, p_clip, p_em, p_cal
    return pred_out


def eval_realistic_batches():
    """Exp 6A: StatA-style realistic mini-batch size B and low-K_eff stress test!"""
    print("\n=== EXP 6A: Realistic Mini-Batch Size B & Low-K_eff Stress Test (StatA Protocol) ===", flush=True)
    test_ds = ["flowers102", "fgvc", "stanfordcars", "eurosat", "caltech101"]
    rng = np.random.default_rng(42)

    # Part 1: Mini-batch size sweep B in {64, 128, 256, 512, 1024, Full}
    batch_sizes = [64, 128, 256, 512, 1024, -1]
    res_B = {str(b): {"zs": [], "ttc": [], "transclip": [], "dsv_2x": []} for b in batch_sizes}
    for ds in test_ds:
        feats, labels, weights = load_dataset(ds, "ViT-B16")
        N = len(labels)
        perm = rng.permutation(N)
        feats_p, labels_p = feats[perm], labels[perm]
        fn = feats_p / (np.linalg.norm(feats_p, axis=1, keepdims=True) + 1e-8)
        wn = weights / (np.linalg.norm(weights, axis=1, keepdims=True) + 1e-8)
        zs_all = (fn @ wn.T * 100.0).argmax(axis=1)

        for b in batch_sizes:
            if b == -1 or b >= N:
                chunks = [np.arange(N)]
            else:
                chunks = [np.arange(i, min(i + b, N)) for i in range(0, N, b) if min(i + b, N) - i >= 16]
            p_zs, p_ttc, p_tc, p_dsv, y_all = [], [], [], [], []
            for idx in chunks:
                fc, lc = feats_p[idx], labels_p[idx]
                p_zs.append(zs_all[idx])
                p_ttc.append(run_stream(fc, weights, order=np.arange(len(idx)), want_margins=False)["preds"])
                d = run_dsv_suite(fc, weights, need_baselines=True)
                p_tc.append(d["transclip_raw"])
                p_dsv.append(d["dsv_2x"])
                y_all.append(lc)
            yy = np.concatenate(y_all)
            res_B[str(b)]["zs"].append(accuracy(np.concatenate(p_zs), yy))
            res_B[str(b)]["ttc"].append(accuracy(np.concatenate(p_ttc), yy))
            res_B[str(b)]["transclip"].append(accuracy(np.concatenate(p_tc), yy))
            res_B[str(b)]["dsv_2x"].append(accuracy(np.concatenate(p_dsv), yy))

    summary_B = {}
    print(f"{'Batch B':<8} | {'ZS':>6} | {'TTC':>6} | {'TransCLIP':>9} | {'DSV-2x':>7}")
    for b in batch_sizes:
        k = str(b)
        summary_B[k] = {m: float(np.mean(v)) for m, v in res_B[k].items()}
        summary_B[k]["per_ds"] = {m: {ds: float(res_B[k][m][i]) for i, ds in enumerate(test_ds)} for m in res_B[k]}
        s = summary_B[k]
        print(f"{('Full' if b==-1 else str(b)):<8} | {s['zs']:6.2f} | {s['ttc']:6.2f} | {s['transclip']:9.2f} | {s['dsv_2x']:7.2f}", flush=True)

    # Part 2: Low effective classes per batch (K_eff in {2, 5, 10, All}, B=256)
    keff_list = [2, 5, 10, -1]
    res_K = {str(k): {"zs": [], "ttc": [], "transclip": [], "dsv_2x": []} for k in keff_list}
    for ds in test_ds:
        feats, labels, weights = load_dataset(ds, "ViT-B16")
        N = len(labels)
        classes = np.unique(labels)
        C = len(classes)
        fn = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
        wn = weights / (np.linalg.norm(weights, axis=1, keepdims=True) + 1e-8)
        zs_all = (fn @ wn.T * 100.0).argmax(axis=1)

        for ke in keff_list:
            k_use = C if (ke == -1 or ke >= C) else ke
            # Construct 12 class-restricted batches of size ~256 covering active classes
            p_zs, p_ttc, p_tc, p_dsv, y_all = [], [], [], [], []
            for trial in range(12):
                chosen = rng.choice(classes, size=k_use, replace=False)
                pool = np.where(np.isin(labels, chosen))[0]
                if len(pool) < 16:
                    continue
                sel = rng.choice(pool, size=min(256, len(pool)), replace=False)
                fc, lc = feats[sel], labels[sel]
                p_zs.append(zs_all[sel])
                p_ttc.append(run_stream(fc, weights, order=np.arange(len(sel)), want_margins=False)["preds"])
                d = run_dsv_suite(fc, weights, need_baselines=True)
                p_tc.append(d["transclip_raw"])
                p_dsv.append(d["dsv_2x"])
                y_all.append(lc)
            yy = np.concatenate(y_all)
            res_K[str(ke)]["zs"].append(accuracy(np.concatenate(p_zs), yy))
            res_K[str(ke)]["ttc"].append(accuracy(np.concatenate(p_ttc), yy))
            res_K[str(ke)]["transclip"].append(accuracy(np.concatenate(p_tc), yy))
            res_K[str(ke)]["dsv_2x"].append(accuracy(np.concatenate(p_dsv), yy))

    summary_K = {}
    print(f"\n{'K_eff':<8} | {'ZS':>6} | {'TTC':>6} | {'TransCLIP':>9} | {'DSV-2x':>7}")
    for ke in keff_list:
        k = str(ke)
        summary_K[k] = {m: float(np.mean(v)) for m, v in res_K[k].items()}
        summary_K[k]["per_ds"] = {m: {ds: float(res_K[k][m][i]) for i, ds in enumerate(test_ds)} for m in res_K[k]}
        s = summary_K[k]
        print(f"{('All' if ke==-1 else str(ke)):<8} | {s['zs']:6.2f} | {s['ttc']:6.2f} | {s['transclip']:9.2f} | {s['dsv_2x']:7.2f}", flush=True)

    return {"datasets": test_ds, "batch_size_sweep": summary_B, "keff_sweep": summary_K}


def eval_sensitivity_holdout():
    """Exp 6B: Hyperparameter sensitivity sweeps strictly on 5 held-out datasets!"""
    print("\n=== EXP 6B: Held-Out Hyperparameter Sensitivity Sweeps ===", flush=True)
    sub = ["caltech101", "fgvc", "stanfordcars", "ucf101", "sun397"]
    cache = {ds: load_dataset(ds, "ViT-B16") for ds in sub}

    sweeps = {
        "delta_scale": [0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
        "ll_mul": [5.0, 10.0, 20.0, 30.0, 40.0],
        "lap_mul": [0.0, 2.0, 6.0, 10.0, 15.0],
        "k_nn": [3, 5, 10, 20],
        "beta": [0.0, 0.25, 0.5, 0.75, 1.0],
    }
    out = {}
    for pname, vals in sweeps.items():
        out[pname] = {}
        row = []
        for v in vals:
            kw = {"delta_scale": 2.0, "ll_mul": 20.0, "lap_mul": 6.0, "k_nn": 5, "beta": 0.5, "n_phases": 1}
            kw[pname] = v
            accs = [accuracy(run_dsv_parametric(cache[ds][0], cache[ds][2], **kw), cache[ds][1]) for ds in sub]
            mean_a = float(np.mean(accs))
            out[pname][str(v)] = {"mean": mean_a, "per_ds": {ds: float(accs[i]) for i, ds in enumerate(sub)}}
            row.append(f"{v}:{mean_a:.2f}")
        print(f"  {pname:<12}: " + " | ".join(row), flush=True)
    return {"datasets": sub, "sweeps": out}


def eval_calibration_and_efficiency():
    """Exp 6C & 6D: 15-bin ECE/NLL across 11 ViT-B/16 datasets + Wall-clock Latency & Peak Memory!"""
    print("\n=== EXP 6C: Calibration Audit (15-bin ECE & NLL, 11 ViT-B/16 Datasets) ===", flush=True)
    cal = {}
    for ds in ALL_DATASETS:
        feats, labels, weights = load_dataset(ds, "ViT-B16")
        f = np.asarray(feats, dtype=np.float32)
        w = np.asarray(weights, dtype=np.float32)
        fn = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
        wn = w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-8)
        logits_raw = (fn @ wn.T * 100.0).astype(np.float32)

        # TransCLIP raw posterior
        W_r, deg_r = build_knn_graph(fn, k_nn=5)
        z_tc, _ = transductive_gmm_lap(fn, logits_raw, W_r, deg_r, n_iter=15, ll_mul=20.0, lap_mul=6.0, gamma=1.0)
        ece_zs, nll_zs = compute_ece_nll(softmax_np(logits_raw), labels)
        ece_tc, nll_tc = compute_ece_nll(z_tc, labels)

        _, _, p_em, p_cal = run_dsv_parametric(feats, weights, n_phases=1, return_probs=True)
        ece_em, nll_em = compute_ece_nll(p_em, labels)
        ece_dsv, nll_dsv = compute_ece_nll(p_cal, labels)
        cal[ds] = {
            "zs": {"ece": ece_zs, "nll": nll_zs},
            "transclip": {"ece": ece_tc, "nll": nll_tc},
            "dsv_em": {"ece": ece_em, "nll": nll_em},
            "dsv_cal": {"ece": ece_dsv, "nll": nll_dsv},
        }
    cal_avg = {
        m: {
            "ece": float(np.mean([cal[ds][m]["ece"] for ds in ALL_DATASETS])),
            "nll": float(np.mean([cal[ds][m]["nll"] for ds in ALL_DATASETS])),
        }
        for m in ("zs", "transclip", "dsv_em", "dsv_cal")
    }
    print(f"  11-ds Mean ECE (%): ZS={cal_avg['zs']['ece']:.2f} | TransCLIP={cal_avg['transclip']['ece']:.2f} | "
          f"DSV-EM={cal_avg['dsv_em']['ece']:.2f} | DSV-Cal={cal_avg['dsv_cal']['ece']:.2f}", flush=True)
    print(f"  11-ds Mean NLL    : ZS={cal_avg['zs']['nll']:.3f} | TransCLIP={cal_avg['transclip']['nll']:.3f} | "
          f"DSV-EM={cal_avg['dsv_em']['nll']:.3f} | DSV-Cal={cal_avg['dsv_cal']['nll']:.3f}", flush=True)

    print("\n=== EXP 6D: Wall-Clock Latency & Peak Memory Profiling ===", flush=True)
    eff = {}
    for ds in ("flowers102", "food101", "imagenet"):
        feats, labels, weights = load_dataset(ds, "ViT-B16")
        N, C = len(labels), weights.shape[0]
        fn = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
        wn = weights / (np.linalg.norm(weights, axis=1, keepdims=True) + 1e-8)

        def profile(fn_call):
            tracemalloc.start()
            t0 = time.perf_counter()
            fn_call()
            dt = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return {"total_s": float(dt), "ms_per_img": float(dt * 1000.0 / N), "peak_mb": float(peak / (1024 * 1024))}

        p_zs = profile(lambda: (fn @ wn.T * 100.0).argmax(1))
        p_ttc = profile(lambda: run_stream(feats, weights, order=np.arange(N), want_margins=False))
        def run_tc():
            lr = (fn @ wn.T * 100.0).astype(np.float32)
            Wr, dr = build_knn_graph(fn, k_nn=5)
            transductive_gmm_lap(fn, lr, Wr, dr, n_iter=15, ll_mul=20.0, lap_mul=6.0, gamma=1.0)
        p_tc = profile(run_tc)
        p_dsv2 = profile(lambda: run_dsv_parametric(feats, weights, n_phases=1))
        p_dsv4 = profile(lambda: run_dsv_parametric(feats, weights, n_phases=3))
        eff[ds] = {"N": N, "C": C, "zs": p_zs, "ttc": p_ttc, "transclip": p_tc, "dsv_2x": p_dsv2, "dsv_4x": p_dsv4}
        print(f"  [{ds:<14} N={N:>5}, C={C:>4}] TTC={p_ttc['total_s']:.2f}s ({p_ttc['peak_mb']:.1f}MB) | "
              f"TC={p_tc['total_s']:.2f}s ({p_tc['peak_mb']:.1f}MB) | "
              f"DSV-2x={p_dsv2['total_s']:.2f}s ({p_dsv2['peak_mb']:.1f}MB) | "
              f"DSV-4x={p_dsv4['total_s']:.2f}s ({p_dsv4['peak_mb']:.1f}MB)", flush=True)

    return {"calibration": {"per_ds": cal, "mean": cal_avg}, "efficiency": eff}


def main():
    t0 = time.time()
    out = {
        "realistic": eval_realistic_batches(),
        "sensitivity": eval_sensitivity_holdout(),
    }
    ce = eval_calibration_and_efficiency()
    out.update(ce)
    out_p = OUT_DIR / "exp6_gap_ablations.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[SAVED] {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
