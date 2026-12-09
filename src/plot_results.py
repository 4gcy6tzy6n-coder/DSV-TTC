"""Generate paper figures from logged results (no hand-entered numbers)."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS_ROOT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})

SHORT = {"caltech101": "Caltech", "dtd": "DTD", "eurosat": "ESAT", "fgvc": "Aircraft",
         "flowers102": "Flower", "food101": "Food", "imagenet": "INet",
         "oxfordiiitpet": "Pets", "stanfordcars": "Cars", "sun397": "SUN", "ucf101": "UCF"}


def fig_order_sensitivity():
    diag = json.load(open(RESULTS_ROOT / "p2" / "diag_summary.json"))
    ds = list(diag.keys())
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ys = np.arange(len(ds))[::-1]
    for y, d in zip(ys, ds):
        accs = np.array(diag[d]["order_accs"])
        ax.plot([accs.min(), accs.max()], [y, y], lw=6, color="#9ecae1", solid_capstyle="butt")
        ax.plot(accs.mean(), y, "o", color="#08519c", ms=5)
        ax.annotate(f"{accs.max()-accs.min():.1f} pp",
                    (accs.max(), y), xytext=(4, -3), textcoords="offset points", fontsize=7)
    ax.set_yticks(ys, [SHORT[d] for d in ds])
    ax.set_xlabel("TTC accuracy (%) over 10 stream permutations")
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(FIG / "fig_order_sensitivity.pdf")
    plt.close(fig)


def fig_reliability():
    diag = json.load(open(RESULTS_ROOT / "p2" / "diag_summary.json"))
    text = (RESULTS_ROOT / "p3" / "e5_agreement.txt").read_text()
    bins = {}
    for blk in re.split(r"\n\[", text):
        m = re.match(r"(\w+)\]", blk)
        if not m:
            continue
        ds = m.group(1)
        rows = re.findall(r"share\[([\d.]+),([\d.]+)\): n=\s*(\d+).*?consensus_acc=([\d.]+)", blk)
        bins[ds] = [(float(lo), int(n), float(a)) for lo, hi, n, a in rows]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    ds = list(diag.keys())
    aucs = [diag[d]["reliability_auc_correctness"] for d in ds]
    axes[0].bar([SHORT[d] for d in ds], aucs, color="#6baed6")
    axes[0].axhline(0.5, color="gray", ls="--", lw=1)
    axes[0].set_ylim(0.45, 1.0)
    axes[0].set_ylabel("AUC (margin gap $\\rightarrow$ correct)")
    axes[0].set_title("(a) verification reliability", fontsize=9)

    labels = ["unanimous\n(R/R)", "majority\n(0.8)", "weak\n(0.6)", "<0.6"]
    x = np.arange(len(labels))
    width = 0.2
    for i, d in enumerate(ds):
        vals = []
        for lo in (1.0, 0.8, 0.6, 0.0):
            match = [a for l, n, a in bins.get(d, []) if abs(l - lo) < 1e-9]
            vals.append(match[0] if match else np.nan)
        axes[1].bar(x + (i - 1.5) * width, vals, width, label=SHORT[d])
    axes[1].set_xticks(x, labels, fontsize=7)
    axes[1].set_ylabel("consensus accuracy (%)")
    axes[1].set_title("(b) agreement $\\leftrightarrow$ correctness", fontsize=9)
    axes[1].legend(fontsize=6, ncol=2)
    fig.savefig(FIG / "fig_reliability.pdf")
    plt.close(fig)


def fig_r_scaling():
    rows = list(csv.DictReader(open(RESULTS_ROOT / "p4" / "r_scaling.csv")))
    ds = sorted({r["dataset"] for r in rows},
                key=lambda d: ["dtd", "eurosat", "oxfordiiitpet", "flowers102"].index(d))
    fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.3), sharey=False)
    for ax, d in zip(axes, ds):
        rr = [r for r in rows if r["dataset"] == d]
        R = [int(r["R"]) for r in rr]
        ax.plot(R, [float(r["ttc_mean"]) for r in rr], "o--", ms=3, label="TTC (mean)", color="#969696")
        ax.plot(R, [float(r["borda_r1"]) for r in rr], "s-", ms=3, label="Agg. R1", color="#3182bd")
        ax.plot(R, [float(r["ours"]) for r in rr], "^-", ms=4, label="Ours", color="#e6550d")
        ax.set_title(SHORT[d], fontsize=9)
        ax.set_xlabel("R permutations")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy (%)")
    axes[-1].legend(fontsize=6)
    fig.savefig(FIG / "fig_r_scaling.pdf")
    plt.close(fig)


def fig_method():
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    ax.axis("off")


    def box(x, y, w, h, text, fc="#f7fbff", ec="#3182bd"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    box(0.02, 0.55, 0.14, 0.3, "test stream\n(1 order of R)")
    box(0.22, 0.55, 0.18, 0.3, "frozen CLIP\n+ ZCA whitening")
    box(0.46, 0.55, 0.20, 0.3, "TTC candidate\nverification")
    box(0.72, 0.68, 0.25, 0.24, "margin evidence\n+ reliability gap", fc="#fff7ec", ec="#e6550d")
    box(0.72, 0.32, 0.25, 0.24, "agreement gate\n$\\geq$ 3/5 orders", fc="#fff7ec", ec="#e6550d")
    box(0.40, 0.06, 0.26, 0.24, "consensus memory\nre-init (round 2)", fc="#fee6ce", ec="#e6550d")
    box(0.72, 0.02, 0.25, 0.2, "evidence Borda\naggregation", fc="#fdd0a2", ec="#e6550d")

    ax.annotate("", xy=(0.22, 0.7), xytext=(0.16, 0.7),
                arrowprops=dict(arrowstyle="->", color="#333"))
    ax.annotate("", xy=(0.46, 0.7), xytext=(0.40, 0.7),
                arrowprops=dict(arrowstyle="->", color="#333"))
    ax.annotate("", xy=(0.72, 0.76), xytext=(0.66, 0.72),
                arrowprops=dict(arrowstyle="->", color="#333"))
    ax.annotate("", xy=(0.72, 0.44), xytext=(0.66, 0.55),
                arrowprops=dict(arrowstyle="->", color="#333"))
    ax.annotate("", xy=(0.53, 0.30), xytext=(0.845, 0.32),
                arrowprops=dict(arrowstyle="->", color="#333"))
    ax.annotate("", xy=(0.72, 0.12), xytext=(0.66, 0.18),
                arrowprops=dict(arrowstyle="->", color="#333"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.savefig(FIG / "fig_method.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_order_sensitivity()
    fig_reliability()
    try:
        fig_r_scaling()
    except FileNotFoundError:
        print("r_scaling.csv missing; skipping")
    fig_method()
    print("figures saved in", FIG)
