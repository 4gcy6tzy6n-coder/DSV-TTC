"""Emit LaTeX table snippets from logged CSVs (numbers never hand-entered)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ALL_DATASETS, DEV_DATASETS, RESULTS_ROOT,  # noqa: E402
                    paired_bootstrap_delta)
from explore_round2 import margin_borda  # noqa: E402

PAPER = Path(__file__).resolve().parents[1] / "paper"
PAPER.mkdir(exist_ok=True)
SHORT = {"caltech101": "Caltech101", "dtd": "DTD", "eurosat": "EuroSAT", "fgvc": "Aircraft",
         "flowers102": "Flowers102", "food101": "Food101", "imagenet": "ImageNet",
         "oxfordiiitpet": "Pets", "stanfordcars": "Cars", "sun397": "SUN397", "ucf101": "UCF101"}


def table_main():
    rows = list(csv.DictReader(open(RESULTS_ROOT / "p5" / "final_runs.csv")))
    out = ["\\begin{tabular}{l c c c c c c c}", "\\toprule",
           "Dataset & CLIP-ZS & TTC (mean) & TTC (worst) & Agg.~$5\\times$ & "
           "Agg.~$10\\times$ & Ours & $\\Delta$ [95\\% CI] \\\\", "\\midrule"]
    deltas, deltas_eq = [], []
    boot10 = {}
    for ds in ALL_DATASETS:
        r_ds = [r for r in rows if r["dataset"] == ds]
        zs = float([r for r in r_ds if r["variant"] == "zs"][0]["accuracy"])
        ttc = [float(r["accuracy"]) for r in r_ds if r["variant"] == "ttc"]
        b1 = float([r for r in r_ds if r["variant"] == "borda_r1"][0]["accuracy"])
        ours = float([r for r in r_ds if r["variant"] == "ours"][0]["accuracy"])

        d10 = dict(np.load(RESULTS_ROOT / "p5" / f"orders10_{ds}.npz"))
        C10 = int(d10["labels"].max()) + 1
        b10_pred = margin_borda(d10["margins"], d10["topn"], C10)
        b10 = float((b10_pred == d10["labels"]).mean() * 100)
        ours_pred = np.load(RESULTS_ROOT / "p5" / "per_sample" / f"{ds}__ours.npz")["preds"]
        d_eq, lo_eq, hi_eq = paired_bootstrap_delta(ours_pred, b10_pred, d10["labels"])
        # point estimate (bootstrap mean reported separately)
        d_point = float((ours_pred == d10["labels"]).mean() * 100) - b10
        boot10[ds] = {"point": d_point, "boot_mean": d_eq, "ci95": [lo_eq, hi_eq]}
        deltas.append(ours - float(np.mean(ttc)))
        deltas_eq.append(d_point)
        mark = "$^\\dagger$" if ds in DEV_DATASETS else ""
        best = max(np.mean(ttc), b1, b10, ours)
        def _cell(v):
            return f"\\textbf{{{v:.2f}}}" if abs(v - best) < 1e-9 else f"{v:.2f}"
        out.append(
            f"{SHORT[ds]}{mark} & {zs:.2f} & {_cell(float(np.mean(ttc)))}"
            f"$\\pm${np.std(ttc):.2f} & "
            f"{np.min(ttc):.2f} & {_cell(b1)} & {_cell(b10)} & {_cell(ours)} & "
            f"{d_point:+.2f} [{lo_eq:+.2f},{hi_eq:+.2f}] \\\\")
    zs_all = float(np.mean([float([r for r in rows if r["dataset"] == ds
                                   and r["variant"] == "zs"][0]["accuracy"])
                            for ds in ALL_DATASETS]))
    ttc_means, b1s, b10s, ours_all = [], [], [], []
    for ds in ALL_DATASETS:
        r_ds = [r for r in rows if r["dataset"] == ds]
        ttc_means.append(np.mean([float(r["accuracy"]) for r in r_ds if r["variant"] == "ttc"]))
        b1s.append(float([r for r in r_ds if r["variant"] == "borda_r1"][0]["accuracy"]))
        ours_all.append(float([r for r in r_ds if r["variant"] == "ours"][0]["accuracy"]))
        d10 = dict(np.load(RESULTS_ROOT / "p5" / f"orders10_{ds}.npz"))
        b10s.append(float((margin_borda(d10["margins"], d10["topn"],
                                        int(d10["labels"].max()) + 1)
                           == d10["labels"]).mean() * 100))
    out.append("\\midrule")
    out.append(f"Average & {zs_all:.2f} & {np.mean(ttc_means):.2f} & -- & {np.mean(b1s):.2f} & "
               f"{np.mean(b10s):.2f} & \\textbf{{{np.mean(ours_all):.2f}}} & "
               f"{np.mean(deltas_eq):+.2f} \\\\")
    out.append("\\bottomrule\n\\end{tabular}")
    (PAPER / "table_main.tex").write_text("\n".join(out))
    with open(RESULTS_ROOT / "p5" / "paired_bootstrap_10x.json", "w") as f:
        json.dump(boot10, f, indent=2)
    print("table_main.tex:", f"ours {np.mean(ours_all):.2f} vs ttc {np.mean(ttc_means):.2f} "
          f"(+{np.mean(deltas):.2f}) vs agg10 {np.mean(b10s):.2f} (+{np.mean(deltas_eq):.2f})")


def table_ablation():
    rows = list(csv.DictReader(open(RESULTS_ROOT / "p4" / "ablation.csv")))
    order = ["ttc_vanilla", "write_gate_q0.5", "diverse_write", "mem_cap8", "topk_conf_gate",
             "clip_init_gate", "cons_init_nogate", "cons_randgate_r0", "cons_randgate_r1",
             "cons_randgate_r2", "cons_agree_gate", "cons_2factor_gate",
             "cons_sxc_q0.25", "cons_sxc_q0.75"]
    names = {"ttc_vanilla": "TTC vanilla (round 1)", "write_gate_q0.5": "~~+ write gate "
             "($q{=}0.5$)", "diverse_write": "~~+ redundancy-capped writes",
             "mem_cap8": "~~+ memory cap 8", "topk_conf_gate": "~~+ conf-only init select",
             "clip_init_gate": "~~+ CLIP-label init gate", "cons_init_nogate": "~~+ consensus "
             "init (no gate)", "cons_randgate_r0": "~~+ random gate (rep. 1)",
             "cons_randgate_r1": "~~+ random gate (rep. 2)", "cons_randgate_r2": "~~+ random "
             "gate (rep. 3)", "cons_agree_gate": "~~+ agreement gate (Ours)",
             "cons_2factor_gate": "~~+ two-factor gate", "cons_sxc_q0.25": "~~+ conf-quantile "
             "gate $q{=}0.25$", "cons_sxc_q0.75": "~~+ conf-quantile gate $q{=}0.75$"}
    out = ["\\begin{tabular}{l c c c c c}", "\\toprule",
           "Configuration & DTD & ESAT & Pets & Flower & Mean \\\\", "\\midrule"]
    for cfg in order:
        rr = [r for r in rows if r["config"] == cfg]
        if not rr:
            continue
        vals = [float(r["agg_borda"]) for r in rr]
        line = names.get(cfg, cfg) + "".join(f" & {v:.2f}" for v in vals)
        line += f" & {np.mean(vals):.2f} \\\\"
        if cfg == "cons_agree_gate":
            line = "\\midrule\n" + line
        out.append(line)
    out.append("\\bottomrule\n\\end{tabular}")
    (PAPER / "table_ablation.tex").write_text("\n".join(out))
    print("table_ablation.tex")


def table_efficiency():
    rows = list(csv.DictReader(open(RESULTS_ROOT / "p5" / "final_runs.csv")))
    out = ["\\begin{tabular}{l c c c c}", "\\toprule",
           "Dataset & $N$ & TTC (ms/img) & Ours (ms/img) & Ratio \\\\", "\\midrule"]
    ratios = []
    n_map = {"caltech101": 2465, "dtd": 1692, "eurosat": 8100, "fgvc": 3333,
             "flowers102": 2463, "food101": 25000, "imagenet": 50000,
             "oxfordiiitpet": 3669, "stanfordcars": 8041, "sun397": 19850,
             "ucf101": 3783}
    for ds in ALL_DATASETS:
        r_ds = [r for r in rows if r["dataset"] == ds]
        ttc_w = float(np.mean([float(r["wall_s"]) for r in r_ds if r["variant"] == "ttc"]))
        r2_w = float(np.mean([float(r["wall_s"]) for r in r_ds
                              if r["variant"] == "rc_ttc_single"]))
        n = n_map[ds]
        ratio = (5 * ttc_w + 5 * r2_w) / ttc_w
        ratios.append(ratio)
        out.append(f"{SHORT[ds]} & {n} & {ttc_w/n*1000:.2f} & "
                   f"{(5*ttc_w+5*r2_w)/n*1000:.2f} & {ratio:.1f}$\\times$ \\\\")
    out.append("\\midrule")
    out.append(f"Average & -- & -- & -- & {np.mean(ratios):.1f}$\\times$ \\\\")
    out.append("\\bottomrule\n\\end{tabular}")
    (PAPER / "table_efficiency.tex").write_text("\n".join(out))
    print("table_efficiency.tex")


def table_context():
    # Values as reported in the TTC paper (Table 1, ViT-B/16); cited, not reproduced.
    out = ["\\begin{tabular}{l c c c c c c c c c c c c}", "\\toprule",
           "Method & Cal. & DTD & ESAT & Air. & Flo. & Foo. & IN. & Pet. & Car. & SUN & UCF & Avg.\\\\",
           "\\midrule",
           "TDA~\\cite{karmanov2024tda} & 94.24 & 47.40 & 58.00 & 23.91 & 71.42 & 86.14 & "
           "69.51 & 88.63 & 67.28 & 67.62 & 70.66 & 67.71\\\\",
           "DPE~\\cite{zhang2024dpe} & 94.81 & 54.20 & 55.79 & 28.95 & 75.07 & 86.17 & "
           "69.91 & 91.14 & 67.31 & 70.07 & 70.44 & 69.44\\\\",
           "BCA~\\cite{zhou2025bayes} & 94.69 & 53.49 & 56.63 & 28.59 & 73.12 & 85.97 & "
           "70.22 & 90.43 & 66.86 & 68.41 & 67.59 & 68.73\\\\",
           "TTC~\\cite{oh2026ttc} & 94.24 & 55.50 & 60.81 & 28.41 & 76.61 & 86.62 & "
           "71.57 & 91.69 & 69.99 & 71.43 & 75.26 & 71.10\\\\",
           "\\bottomrule\n\\end{tabular}"]
    (PAPER / "table_context.tex").write_text("\n".join(out))
    print("table_context.tex")


if __name__ == "__main__":
    table_main()
    table_ablation()
    table_efficiency()
    table_context()
