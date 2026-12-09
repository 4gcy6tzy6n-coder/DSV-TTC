"""Generate additional IEEE TNNLS journal tables and publication-grade vector figures
for P06-TTC (DSV-TTC) strictly from P06-TTC/results/icml/exp6_gap_ablations.json
(complementing the existing log-driven tables/figures from make_icml_assets.py).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "icml"
PAPER = ROOT / "paper"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_batch_keff_table(gap):
    rb = gap["realistic"]["batch_size_sweep"]
    rk = gap["realistic"]["keff_sweep"]
    lines = [
        r"\begin{tabular}{l c c c c | l c c c c}",
        r"\toprule",
        r"Batch $B$ & ZS & TTC & TCLIP & \textbf{DSV-2$\times$} & $K_{\mathrm{eff}}$ ($B{=}256$) & ZS & TTC & TCLIP & \textbf{DSV-2$\times$} \\",
        r"\midrule",
    ]
    b_keys = [("64", "64"), ("128", "128"), ("256", "256"), ("512", "512"), ("1024", "1024"), ("-1", "Full")]
    k_keys = [("2", "2"), ("5", "5"), ("10", "10"), ("-1", "All"), (None, ""), (None, "")]
    for (bk, bl), (kk, kl) in zip(b_keys, k_keys):
        sb = rb[bk]
        mb = max(sb["zs"], sb["ttc"], sb["transclip"], sb["dsv_2x"])
        def fb(v): return f"\\textbf{{{v:.2f}}}" if abs(v - mb) < 1e-6 else f"{v:.2f}"
        left = f"{bl} & {fb(sb['zs'])} & {fb(sb['ttc'])} & {fb(sb['transclip'])} & {fb(sb['dsv_2x'])}"
        if kk is not None:
            sk = rk[kk]
            mk = max(sk["zs"], sk["ttc"], sk["transclip"], sk["dsv_2x"])
            def fk(v): return f"\\textbf{{{v:.2f}}}" if abs(v - mk) < 1e-6 else f"{v:.2f}"
            right = f"{kl} & {fk(sk['zs'])} & {fk(sk['ttc'])} & {fk(sk['transclip'])} & {fk(sk['dsv_2x'])}"
        else:
            right = " & & & & "
        lines.append(f"{left} & {right} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "table_tnnls_batch_keff.tex").write_text("\n".join(lines))
    print("Wrote table_tnnls_batch_keff.tex")


def make_cal_eff_table(gap, exp1):
    cm = gap["calibration"]["mean"]
    eff = gap["efficiency"]
    s1 = exp1["summary"]

    lines = [
        r"\begin{tabular}{l c c c c c c}",
        r"\toprule",
        r"Method & 11-ds Acc.\ (\%) & ECE$\downarrow$ (\%) & NLL$\downarrow$ & Flowers ($N{=}2.5$K) & Food101 ($N{=}30.3$K) & ImageNet ($N{=}50$K) \\",
        r"\midrule",
        f"CLIP-ZS & {s1['zs']:.2f} & \\textbf{{{cm['zs']['ece']:.2f}}} & \\textbf{{{cm['zs']['nll']:.3f}}} & "
        f"{eff['flowers102']['zs']['total_s']:.2f}s ({eff['flowers102']['zs']['ms_per_img']:.2f}ms) & "
        f"{eff['food101']['zs']['total_s']:.2f}s ({eff['food101']['zs']['ms_per_img']:.2f}ms) & "
        f"{eff['imagenet']['zs']['total_s']:.2f}s ({eff['imagenet']['zs']['ms_per_img']:.2f}ms) \\\\",
        f"TTC (vanilla, $1\\times$) & {s1['ttc_iid5_mean']:.2f} & -- & -- & "
        f"{eff['flowers102']['ttc']['total_s']:.2f}s ({eff['flowers102']['ttc']['ms_per_img']:.2f}ms) & "
        f"{eff['food101']['ttc']['total_s']:.2f}s ({eff['food101']['ttc']['ms_per_img']:.2f}ms) & "
        f"{eff['imagenet']['ttc']['total_s']:.2f}s ({eff['imagenet']['ttc']['ms_per_img']:.2f}ms) \\\\",
        f"TransCLIP & {s1['transclip']:.2f} & {cm['transclip']['ece']:.2f} & {cm['transclip']['nll']:.3f} & "
        f"{eff['flowers102']['transclip']['total_s']:.2f}s ({eff['flowers102']['transclip']['ms_per_img']:.2f}ms) & "
        f"{eff['food101']['transclip']['total_s']:.2f}s ({eff['food101']['transclip']['ms_per_img']:.2f}ms) & "
        f"{eff['imagenet']['transclip']['total_s']:.2f}s ({eff['imagenet']['transclip']['ms_per_img']:.2f}ms) \\\\",
        f"DSV-EM ($1\\times$) & {s1['dsv_em']:.2f} & {cm['dsv_em']['ece']:.2f} & {cm['dsv_em']['nll']:.3f} & -- & -- & -- \\\\",
        f"\\textbf{{DSV-TTC (2$\\times$, Ours)}} & {s1['dsv_2x']:.2f} & {cm['dsv_cal']['ece']:.2f} & {cm['dsv_cal']['nll']:.3f} & "
        f"{eff['flowers102']['dsv_2x']['total_s']:.2f}s ({eff['flowers102']['dsv_2x']['ms_per_img']:.2f}ms) & "
        f"{eff['food101']['dsv_2x']['total_s']:.2f}s ({eff['food101']['dsv_2x']['ms_per_img']:.2f}ms) & "
        f"{eff['imagenet']['dsv_2x']['total_s']:.2f}s ({eff['imagenet']['dsv_2x']['ms_per_img']:.2f}ms) \\\\",
        f"\\textbf{{DSV-TTC (4$\\times$, Ours)}} & \\textbf{{{s1['dsv_4x']:.2f}}} & {cm['dsv_cal']['ece']:.2f} & {cm['dsv_cal']['nll']:.3f} & "
        f"{eff['flowers102']['dsv_4x']['total_s']:.2f}s ({eff['flowers102']['dsv_4x']['ms_per_img']:.2f}ms) & "
        f"{eff['food101']['dsv_4x']['total_s']:.2f}s ({eff['food101']['dsv_4x']['ms_per_img']:.2f}ms) & "
        f"{eff['imagenet']['dsv_4x']['total_s']:.2f}s ({eff['imagenet']['dsv_4x']['ms_per_img']:.2f}ms) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (PAPER / "table_tnnls_cal_eff.tex").write_text("\n".join(lines))
    print("Wrote table_tnnls_cal_eff.tex")


def make_figures(gap):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))

    # Panel (a): Mini-batch size B scaling (StatA protocol)
    ax = axes[0]
    rb = gap["realistic"]["batch_size_sweep"]
    b_keys = ["64", "128", "256", "512", "1024", "-1"]
    b_lbl = ["64", "128", "256", "512", "1K", "Full"]
    x = np.arange(len(b_keys))
    ax.plot(x, [rb[k]["dsv_2x"] for k in b_keys], "-o", color="#1b7837", lw=2.0, ms=4.2, label="DSV-2$\\times$")
    ax.plot(x, [rb[k]["transclip"] for k in b_keys], "-s", color="#762a83", lw=1.5, ms=3.8, label="TransCLIP")
    ax.plot(x, [rb[k]["ttc"] for k in b_keys], "--^", color="#d73027", lw=1.5, ms=4.0, label="TTC")
    ax.plot(x, [rb[k]["zs"] for k in b_keys], ":", color="#555555", lw=1.2, label="CLIP-ZS")
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbl)
    ax.set_xlabel("Test Batch Size $B$")
    ax.set_ylabel("5-Dataset Avg. Acc. (%)")
    ax.set_ylim(58.0, 68.8)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.2)
    ax.text(-0.18, 1.04, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=9.5)

    # Panel (b): Held-out sensitivity of delta_loc & beta
    ax = axes[1]
    sw = gap["sensitivity"]["sweeps"]
    ds_vals = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
    ax.plot(ds_vals, [sw["delta_scale"][str(v)]["mean"] for v in ds_vals], "-o", color="#2166ac", lw=1.8, ms=4.2,
            label=r"$\delta_{\mathrm{loc}}$ (Anchor)")
    ax.axvline(2.0, color="#2166ac", ls=":", lw=1.0)
    ax.set_xlabel(r"Verification Shift Scale $\delta_{\mathrm{loc}}$")
    ax.set_ylabel("Held-Out 5-ds Avg. (%)")
    ax.set_ylim(66.3, 68.9)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)
    ax.text(-0.18, 1.04, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=9.5)

    # Panel (c): Flat plateau across eta_g (5..40) and beta (0.25..1.0)
    ax = axes[2]
    ll_vals = [5.0, 10.0, 20.0, 30.0, 40.0]
    b_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    x_idx = np.arange(5)
    ax.plot(x_idx, [sw["ll_mul"][str(v)]["mean"] for v in ll_vals], "-s", color="#1b7837", lw=1.8, ms=4.0,
            label=r"$\eta_g \in [5,40]$")
    ax.plot(x_idx, [sw["beta"][str(v)]["mean"] for v in b_vals], "--^", color="#e08214", lw=1.7, ms=4.2,
            label=r"$\beta \in [0,1]$")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["5/0", "10/.25", "20/.5", "30/.75", "40/1"], fontsize=6.8)
    ax.set_xlabel(r"$\eta_g$ / Blend $\beta$ Grid")
    ax.set_ylim(66.3, 68.9)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)
    ax.text(-0.14, 1.04, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=9.5)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGS / "fig_tnnls_realistic_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_tnnls_realistic_sensitivity.pdf")


def main():
    gap = json.loads((RES / "exp6_gap_ablations.json").read_text())
    exp1 = json.loads((RES / "exp1_dsv_vitb16.json").read_text())
    make_batch_keff_table(gap)
    make_cal_eff_table(gap, exp1)
    make_figures(gap)


if __name__ == "__main__":
    main()
