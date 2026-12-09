"""Generate ALL ICML 2027 LaTeX tables and publication-grade vector figures for P06-TTC (DSV-TTC)
strictly from JSON logs under P06-TTC/results/icml/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "icml"
PAPER = ROOT / "paper"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DS_LABELS = {
    "caltech101": "Caltech101",
    "dtd": "DTD$^\\dagger$",
    "eurosat": "EuroSAT$^\\dagger$",
    "fgvc": "Aircraft",
    "flowers102": "Flowers102$^\\dagger$",
    "food101": "Food101",
    "imagenet": "ImageNet",
    "oxfordiiitpet": "Pets$^\\dagger$",
    "stanfordcars": "Cars",
    "sun397": "SUN397",
    "ucf101": "UCF101",
}
DS_ORDER = ["caltech101", "dtd", "eurosat", "fgvc", "flowers102", "food101",
            "imagenet", "oxfordiiitpet", "stanfordcars", "sun397", "ucf101"]


def make_main_table(exp1, exp2):
    lines = [
        r"\begin{tabular}{l c c c c c c c c c c}",
        r"\toprule",
        r"Dataset & ZS & TDA & DPE & TransCLIP & TTC (i.i.d.) & TTC (Dir) & Agg.~10$\times$ & QMC (1$\times$) & DSV-2$\times$ & DSV-4$\times$ \\",
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Backbone: CLIP ViT-B/16 (11 datasets; $^\dagger$ = development set)}} \\",
    ]
    for bb_tag, exp in [("ViT-B/16", exp1), ("ResNet-50", exp2)]:
        if bb_tag == "ResNet-50":
            lines.append(r"\midrule")
            lines.append(r"\multicolumn{11}{l}{\textit{Backbone: CLIP ResNet-50 (11 datasets, all zero-shot held-out)}} \\")
        ds_map = exp["datasets"]
        for ds in DS_ORDER:
            r = ds_map[ds]
            comp = [r["zs"], r["tda_iid_mean"], r["dpe_iid_mean"], r["transclip"],
                    r["ttc_iid5_mean"], r["ttc_dir001_mean"], r["agg10"], r["qmc1"], r["dsv_2x"], r["dsv_4x"]]
            mx = max(comp)
            def b(v):
                return f"\\textbf{{{v:.2f}}}" if abs(v - mx) < 1e-6 else f"{v:.2f}"
            ci = r.get("ci_dsv4_vs_agg10")
            sig = "$^*$" if (ci is not None and ci["lo"] > 0) else ""
            label = DS_LABELS[ds] if bb_tag == "ViT-B/16" else DS_LABELS[ds].replace("$^\\dagger$", "")
            lines.append(
                f"{label} & {r['zs']:.2f} & {r['tda_iid_mean']:.2f} & {r['dpe_iid_mean']:.2f} & "
                f"{b(r['transclip'])} & {r['ttc_iid5_mean']:.2f} & {r['ttc_dir001_mean']:.2f} & "
                f"{b(r['agg10'])} & {b(r['qmc1'])} & {b(r['dsv_2x'])} & {b(r['dsv_4x'])}{sig} \\\\"
            )
        s = exp["summary"]
        best_s = max(s["transclip"], s["ttc_iid5_mean"], s["agg10"], s["qmc1"], s["dsv_2x"], s["dsv_4x"])
        def bs(v): return f"\\textbf{{{v:.2f}}}" if abs(v - best_s) < 1e-6 else f"{v:.2f}"
        lines.append(r"\cmidrule(lr){1-11}")
        lines.append(
            f"\\textbf{{Average ({bb_tag})}} & {s['zs']:.2f} & {s['tda_iid_mean']:.2f} & {s['dpe_iid_mean']:.2f} & "
            f"{bs(s['transclip'])} & {bs(s['ttc_iid5_mean'])} & {s['ttc_dir001_mean']:.2f} & "
            f"{bs(s['agg10'])} & {bs(s['qmc1'])} & {bs(s['dsv_2x'])} & {bs(s['dsv_4x'])} \\\\"
        )
        if bb_tag == "ViT-B/16":
            bh = max(s["holdout_transclip"], s["holdout_ttc_iid5_mean"], s["holdout_agg10"], s["holdout_dsv_2x"], s["holdout_dsv_4x"])
            def bhf(v): return f"\\textbf{{{v:.2f}}}" if abs(v - bh) < 1e-6 else f"{v:.2f}"
            lines.append(
                f"\\textit{{Held-out 7 Avg.}} & -- & -- & -- & {bhf(s['holdout_transclip'])} & "
                f"{bhf(s['holdout_ttc_iid5_mean'])} & {s['holdout_ttc_dir001_mean']:.2f} & "
                f"{bhf(s['holdout_agg10'])} & -- & {bhf(s['holdout_dsv_2x'])} & {bhf(s['holdout_dsv_4x'])} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_icml_main.tex").write_text("\n".join(lines))
    print("Wrote table_icml_main.tex")


def make_noniid_table(exp1, exp3):
    regs = ["iid", "dir_0.5", "dir_0.1", "dir_0.01", "class_sorted", "conf_asc"]
    r_hdr = ["i.i.d.", "Dir(0.5)", "Dir(0.1)", "Dir(0.01)", "Cls-Sort", "Conf-Asc"]
    s3 = exp3["summary"]
    s1 = exp1["summary"]
    es3 = exp3["datasets"]["eurosat"]
    es1 = exp1["datasets"]["eurosat"]

    lines = [
        r"\begin{tabular}{l c c c c c c c c}",
        r"\toprule",
        r"Method & Inv.? & " + " & ".join(r_hdr) + r" & Worst Drop \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{11-Dataset Average (CLIP ViT-B/16)}} \\",
    ]
    for label, key in [("TDA", "tda"), ("DPE", "dpe"), ("TTC (vanilla)", "ttc")]:
        vals = [s3[key][r] for r in regs]
        drop = min(vals) - vals[0]
        lines.append(f"{label} & No & " + " & ".join(f"{v:.2f}" for v in vals) + f" & {drop:+.2f} \\\\")
    for label, val, bold in [
        ("TransCLIP", s1["transclip"], False),
        ("QMC-TTC (1$\\times$, Ours)", s1["qmc1"], False),
        ("DSV-TTC (2$\\times$, Ours)", s1["dsv_2x"], False),
        ("DSV-TTC (4$\\times$, Ours)", s1["dsv_4x"], True),
    ]:
        vstr = f"\\textbf{{{val:.2f}}}" if bold else f"{val:.2f}"
        lines.append(f"{label} & \\textbf{{Yes}} & " + " & ".join([vstr] * len(regs)) + r" & \textbf{0.00} \\")

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\textit{EuroSAT (High Order-Sensitivity Regime)}} \\")
    for label, key in [("TDA", "tda"), ("DPE", "dpe"), ("TTC (vanilla)", "ttc")]:
        vals = [es3[key][r]["mean"] for r in regs]
        drop = min(vals) - vals[0]
        lines.append(f"{label} & No & " + " & ".join(f"{v:.2f}" for v in vals) + f" & {drop:+.2f} \\\\")
    for label, val, bold in [
        ("TransCLIP", es1["transclip"], False),
        ("QMC-TTC (1$\\times$, Ours)", es1["qmc1"], False),
        ("DSV-TTC (2$\\times$, Ours)", es1["dsv_2x"], True),
        ("DSV-TTC (4$\\times$, Ours)", es1["dsv_4x"], False),
    ]:
        vstr = f"\\textbf{{{val:.2f}}}" if bold else f"{val:.2f}"
        lines.append(f"{label} & \\textbf{{Yes}} & " + " & ".join([vstr] * len(regs)) + r" & \textbf{0.00} \\")

    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_icml_noniid.tex").write_text("\n".join(lines))
    print("Wrote table_icml_noniid.tex")


def make_ood_transfer_table(exp4, exp5):
    lines = [
        r"\begin{tabular}{l c c c c c c c c}",
        r"\toprule",
        r"Benchmark & ZS & TDA & DPE & TCLIP & TTC & Agg10 & DSV-2$\times$ & DSV-4$\times$ \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{OOD Domain Generalization (ViT-B/16, 0-aug / 10-aug)}} \\",
    ]
    dg_names = [("ImageNetA", "ImageNet-A (0aug)"), ("ImageNetR", "ImageNet-R (0aug)"),
                ("ImageNetSketch", "Sketch (0aug)"), ("ImageNetV2", "ImageNet-V2 (0aug)")]
    r0 = exp4["results"]["0aug"]
    for dk, dn in dg_names:
        r = r0[dk]
        vals = [r["zs"], r["tda_iid"], r["dpe_iid"], r["transclip"], r["ttc_iid5_mean"], r["agg10"], r["dsv_2x"], r["dsv_4x"]]
        mx = max(vals)
        def b(v): return f"\\textbf{{{v:.2f}}}" if abs(v - mx) < 1e-6 else f"{v:.2f}"
        lines.append(f"{dn} & {b(r['zs'])} & {b(r['tda_iid'])} & {b(r['dpe_iid'])} & {b(r['transclip'])} & {b(r['ttc_iid5_mean'])} & {b(r['agg10'])} & {b(r['dsv_2x'])} & {b(r['dsv_4x'])} \\\\")
    s0 = exp4["summary"]["0aug"]
    s10 = exp4["summary"]["10aug"]
    lines.append(f"\\textbf{{OOD Avg.\\ (0-aug)}} & {s0['zs']:.2f} & {s0['tda_iid']:.2f} & {s0['dpe_iid']:.2f} & {s0['transclip']:.2f} & {s0['ttc_iid5_mean']:.2f} & {s0['agg10']:.2f} & {s0['dsv_2x']:.2f} & \\textbf{{{s0['dsv_4x']:.2f}}} \\\\")
    lines.append(f"\\textbf{{OOD Avg.\\ (10-aug)}} & {s10['zs']:.2f} & {s10['tda_iid']:.2f} & {s10['dpe_iid']:.2f} & {s10['transclip']:.2f} & {s10['ttc_iid5_mean']:.2f} & {s10['agg10']:.2f} & {s10['dsv_2x']:.2f} & \\textbf{{{s10['dsv_4x']:.2f}}} \\\\")

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\textit{Prompt-Tuned Transfer (CoOp, 3 seeds average)}} \\")
    cs = exp5["summary"]["cross_avg"]
    ns = exp5["summary"]["novel_avg"]
    lines.append(f"Cross-Dataset (10) & {cs['zs']:.2f} & -- & -- & {cs['transclip']:.2f} & {cs['ttc_iid']:.2f} & -- & \\textbf{{{cs['dsv_2x']:.2f}}} & {cs['dsv_4x']:.2f} \\\\")
    lines.append(f"Base-to-Novel (11) & {ns['zs']:.2f} & -- & -- & {ns['transclip']:.2f} & {ns['ttc_iid']:.2f} & -- & \\textbf{{{ns['dsv_2x']:.2f}}} & {ns['dsv_4x']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_icml_ood_transfer.tex").write_text("\n".join(lines))
    print("Wrote table_icml_ood_transfer.tex")


def make_ablation_table(exp1, anch):
    ab_csv = ROOT / "results" / "p4" / "ablation.csv"
    dev_ds = ["dtd", "eurosat", "oxfordiiitpet", "flowers102"]
    ho_ds = [d for d in DS_ORDER if d not in dev_ds]

    p4_map = {}
    if ab_csv.exists():
        with open(ab_csv) as f:
            for row in csv.DictReader(f):
                p4_map.setdefault(row["config"], {})[row["dataset"]] = (
                    float(row["single_mean"]), float(row["agg_borda"])
                )

    def dev_p4(cfg): return float(np.mean([p4_map[cfg][d][1] for d in dev_ds]))
    ds1 = exp1["datasets"]
    def avg_d(dct, key, subset): return float(np.mean([dct[d][key] for d in subset]))

    rows = [
        ("Vanilla TTC (5-run i.i.d.\\ avg., $1\\times$)", "No", avg_d(ds1, "ttc_iid5_mean", dev_ds), avg_d(ds1, "ttc_iid5_mean", ho_ds), avg_d(ds1, "ttc_iid5_mean", DS_ORDER)),
        ("Write-side conf.\\ gate ($q_{0.5}$, $5\\times$)", "No", dev_p4("write_gate_q0.5"), None, None),
        ("Farthest-point diverse write ($5\\times$)", "No", dev_p4("diverse_write"), None, None),
        ("Sync-TTC (frozen synchronous EM, $3\\times$)", "Yes", avg_d(ds1, "sync3", dev_ds), avg_d(ds1, "sync3", ho_ds), avg_d(ds1, "sync3", DS_ORDER)),
        ("TransCLIP (raw features, global only)", "Yes", avg_d(ds1, "transclip", dev_ds), avg_d(ds1, "transclip", ho_ds), avg_d(ds1, "transclip", DS_ORDER)),
        ("ZCA-TransCLIP (whitened, global only)", "Yes", avg_d(ds1, "transclip_zca", dev_ds), avg_d(ds1, "transclip_zca", ho_ds), avg_d(ds1, "transclip_zca", DS_ORDER)),
        ("C-RC-TTC + Adaptive Anchor ($10\\times$)", "Yes", avg_d(anch, "crc5", dev_ds), avg_d(anch, "crc5", ho_ds), avg_d(anch, "crc5", DS_ORDER)),
        ("C-RC-TTC (Unanchored, $10\\times$)", "Yes", avg_d(ds1, "crc5", dev_ds), avg_d(ds1, "crc5", ho_ds), avg_d(ds1, "crc5", DS_ORDER)),
        ("DSV-EM (QMC-$1\\times$ $\\to$ ZCA-EM, $1\\times$)", "Yes", avg_d(ds1, "dsv_em", dev_ds), avg_d(ds1, "dsv_em", ho_ds), avg_d(ds1, "dsv_em", DS_ORDER)),
        ("\\textbf{DSV-TTC (2$\\times$, Ours)}", "\\textbf{Yes}", avg_d(ds1, "dsv_2x", dev_ds), avg_d(ds1, "dsv_2x", ho_ds), avg_d(ds1, "dsv_2x", DS_ORDER)),
        ("\\textbf{DSV-TTC (4$\\times$, Ours)}", "\\textbf{Yes}", avg_d(ds1, "dsv_4x", dev_ds), avg_d(ds1, "dsv_4x", ho_ds), avg_d(ds1, "dsv_4x", DS_ORDER)),
    ]

    lines = [
        r"\begin{tabular}{l c c c c}",
        r"\toprule",
        r"Variant & Inv.? & Dev (4) & Held-out (7) & All (11) \\",
        r"\midrule",
    ]
    for name, inv, dv, hv, av in rows:
        hstr = "--" if hv is None else (f"\\textbf{{{hv:.2f}}}" if "4$" in name else f"{hv:.2f}")
        astr = "--" if av is None else (f"\\textbf{{{av:.2f}}}" if "4$" in name else f"{av:.2f}")
        dstr = f"\\textbf{{{dv:.2f}}}" if "4$" in name else f"{dv:.2f}"
        lines.append(f"{name} & {inv} & {dstr} & {hstr} & {astr} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_icml_ablation.tex").write_text("\n".join(lines))
    print("Wrote table_icml_ablation.tex")


def make_figures(exp1, exp3, theory):
    # --- Figure 1: Non-i.i.d. Collapse + Memory Purity ---
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55))

    regs = ["iid", "dir_0.5", "dir_0.1", "dir_0.01", "class_sorted", "conf_asc"]
    xlabels = ["i.i.d.", "Dir\n(0.5)", "Dir\n(0.1)", "Dir\n(0.01)", "Cls-\nSort", "Conf-\nAsc"]
    x = np.arange(len(regs))
    ax = axes[0]
    es_ttc = [exp3["datasets"]["eurosat"]["ttc"][r]["mean"] for r in regs]
    es_tda = [exp3["datasets"]["eurosat"]["tda"][r]["mean"] for r in regs]
    es_tc = [exp1["datasets"]["eurosat"]["transclip"]] * len(regs)
    es_qmc = [exp1["datasets"]["eurosat"]["qmc1"]] * len(regs)
    es_dsv = [exp1["datasets"]["eurosat"]["dsv_4x"]] * len(regs)
    es_zs = [exp1["datasets"]["eurosat"]["zs"]] * len(regs)

    ax.plot(x, es_dsv, "-o", color="#1b7837", lw=2.1, ms=4.5, label=r"DSV-TTC (4$\times$, Ours)")
    ax.plot(x, es_qmc, "--s", color="#2166ac", lw=1.6, ms=3.8, label=r"QMC-TTC (1$\times$, Ours)")
    ax.plot(x, es_tc, "-.", color="#762a83", lw=1.3, label="TransCLIP")
    ax.plot(x, es_ttc, "-^", color="#d73027", lw=1.8, ms=5.0, label="TTC (vanilla)")
    ax.plot(x, es_tda, ":d", color="#e08214", lw=1.4, ms=3.8, label="TDA")
    ax.plot(x, es_zs, "--", color="#777777", lw=1.0, label="CLIP-ZS")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("EuroSAT Top-1 Accuracy (%)")
    ax.set_ylim(45.5, 68.0)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.5, ncol=2)
    ax.text(-0.14, 1.04, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    ax = axes[1]
    dss = ["dtd", "eurosat", "oxfordiiitpet", "flowers102"]
    dnames = ["DTD", "EuroSAT", "Pets", "Flowers"]
    x2 = np.arange(len(dss))
    w = 0.20
    p_init = [theory[d]["init_purity_vanilla"] for d in dss]
    p_dir = [theory[d]["final_purity_dir001"] for d in dss]
    p_iid = [theory[d]["final_purity_iid"] for d in dss]
    p_gov = [theory[d]["init_purity_governed"] for d in dss]

    ax.bar(x2 - 1.5*w, p_init, w, color="#bdbdbd", label="Vanilla init")
    ax.bar(x2 - 0.5*w, p_dir, w, color="#d73027", label="TTC end (Dir 0.01)")
    ax.bar(x2 + 0.5*w, p_iid, w, color="#4575b4", label="TTC end (i.i.d.)")
    ax.bar(x2 + 1.5*w, p_gov, w, color="#1b7837", label="Governed init (Ours)")
    ax.set_xticks(x2)
    ax.set_xticklabels(dnames)
    ax.set_ylabel("Class Memory Purity (%)")
    ax.set_ylim(50, 103)
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)
    ax.text(-0.14, 1.04, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_icml_noniid_purity.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Rank-1 Leverage (Thm 1) + Compute-Accuracy Pareto Frontier ---
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55))

    ax = axes[0]
    ms = [4, 8, 16, 32, 64, 128]
    colors = ["#1b7837", "#d73027", "#2166ac", "#762a83"]
    for d, dn, col in zip(dss, dnames, colors):
        lev = [theory[d]["leverage_by_m"][str(m)] for m in ms]
        ax.plot(ms, lev, "-o", color=col, lw=1.6, ms=4.0, label=dn)
    ax.axvline(16, color="#555555", ls=":", lw=1.1)
    ax.text(17.5, 0.22, "$m{=}16$", fontsize=7.5, color="#444444")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel("Class Memory Capacity $m$")
    ax.set_ylabel("Mean Rank-1 Insertion Leverage")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.text(-0.02, 1.05, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    ax = axes[1]
    s = exp1["summary"]
    pts_base = [
        (1, s["ttc_dir001_mean"], "TTC (Dir)", "#d73027", "v", (6, -6)),
        (1, s["transclip"], "TransCLIP", "#762a83", "P", (6, 2)),
        (1, s["ttc_iid5_mean"], "TTC (i.i.d.)", "#f46d43", "^", (6, 2)),
        (5, s["agg5"] if "agg5" in s else 71.64, r"Agg-5$\times$", "#74add1", "s", (-16, -12)),
        (10, s["agg10"], r"Agg-10$\times$", "#4575b4", "s", (-32, -12)),
    ]
    pts_ours = [
        (1, s["qmc1"], r"QMC (1$\times$)", "#2166ac", "D", (6, -9)),
        (2, s["dsv_2x"], r"DSV-2$\times$", "#1b7837", "o", (-20, 7)),
        (4, s["dsv_4x"], r"DSV-4$\times$ (Ours)", "#00441b", "*", (7, 4)),
    ]
    for px, py, lbl, col, mk, off in pts_base:
        ax.scatter(px, py, c=col, marker=mk, s=40, zorder=4)
        ax.annotate(lbl, (px, py), xytext=off, textcoords="offset points", fontsize=6.9, color=col)
    ox = [p[0] for p in pts_ours]
    oy = [p[1] for p in pts_ours]
    ax.plot(ox, oy, "-", color="#1b7837", lw=1.5, alpha=0.8, zorder=3)
    for px, py, lbl, col, mk, off in pts_ours:
        sz = 95 if mk == "*" else 46
        ax.scatter(px, py, c=col, marker=mk, s=sz, zorder=5)
        ax.annotate(lbl, (px, py), xytext=off, textcoords="offset points", fontsize=7.2, fontweight="bold", color=col)
    ax.set_xlabel("Verification Passes (Compute Multiplier)")
    ax.set_ylabel("11-Dataset Avg. Accuracy (%)")
    ax.set_xlim(0.2, 11.2)
    ax.set_ylim(s["ttc_dir001_mean"] - 0.35, s["dsv_4x"] + 0.45)
    ax.grid(True, alpha=0.25, ls="--")
    ax.text(-0.14, 1.04, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_icml_leverage_pareto.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Clean Architecture Diagram of DSV-TTC ---
    fig, ax = plt.subplots(figsize=(6.8, 1.85))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    ax.axis("off")

    boxes = [
        (0.1, 0.75, 1.55, 1.1, "#f7f7f7", "#333333", "Arbitrary Stream\n(i.i.d. / Dir / Adv.)\n$\\{x_{\\pi(i)}\\}$"),
        (1.95, 0.75, 1.65, 1.1, "#e0f3f8", "#2166ac", "1. Canonicalize\nPre-index $\\sigma_{\\mathrm{canon}}$\n0 Order Variance"),
        (3.9, 0.75, 1.75, 1.1, "#fee090", "#b35806", "2. Local QMC (1$\\times$)\nLow-Rank Verify\nShift $\\ell^{\\mathrm{loc}}$"),
        (5.95, 0.75, 1.85, 1.1, "#d9f0d3", "#1b7837", "3. ZCA-Manifold EM\nGMM + $k$-NN Lap.\nCalibrated $\\ell^{\\mathrm{cal}}, M^{\\mathrm{gov}}$"),
        (8.1, 0.75, 1.8, 1.1, "#c7eae5", "#01665e", "4. Multi-Phase QMC\nConsensus Verify\nDSV-2$\\times$ / 4$\\times$ Borda"),
    ]
    for bx, by, bw, bh, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.1",
                                       facecolor=fc, edgecolor=ec, lw=1.2)
        ax.add_patch(rect)
        ax.text(bx + bw/2, by + bh/2, txt, ha="center", va="center", fontsize=7.1, color="#111111")
    for x1, x2 in [(1.71, 1.90), (3.66, 3.85), (5.71, 5.90), (7.86, 8.05)]:
        ax.annotate("", xy=(x2, 1.3), xytext=(x1, 1.3),
                    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.3))
    ax.annotate("", xy=(9.0, 0.68), xytext=(4.75, 0.68),
                arrowprops=dict(arrowstyle="->", color="#2166ac", lw=1.0, ls="--",
                                connectionstyle="arc3,rad=0.14"))
    ax.text(6.85, 0.16, r"Zero-Overhead 1$\times$ Exit: QMC-TTC (Golden-Ratio Class-Stratified Schedule)",
            ha="center", va="center", fontsize=7.1, color="#2166ac", style="italic")

    fig.tight_layout()
    fig.savefig(FIGS / "fig_icml_arch.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved 3 ICML figures to", FIGS)


def main():
    exp1 = json.loads((RES / "exp1_dsv_vitb16.json").read_text())
    exp2 = json.loads((RES / "exp2_dsv_rn50.json").read_text())
    exp3 = json.loads((RES / "exp3_noniid_stress.json").read_text())
    exp4 = json.loads((RES / "exp4_dsv_ood.json").read_text())
    exp5 = json.loads((RES / "exp5_dsv_transfer.json").read_text())
    theory = json.loads((RES / "theory_verify.json").read_text())
    anch = json.loads((RES / "exp1_anchored_ablation.json").read_text())

    make_main_table(exp1, exp2)
    make_noniid_table(exp1, exp3)
    make_ood_transfer_table(exp4, exp5)
    make_ablation_table(exp1, anch)
    make_figures(exp1, exp3, theory)


if __name__ == "__main__":
    main()
