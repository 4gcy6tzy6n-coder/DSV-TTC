# P06-TTC — Order-Invariant Dual-Space Subspace Verification (QMC-TTC & DSV-TTC)

**Target Venue**: ICML 2027 (8-page double-blind main body + References + Appendix in [`paper/main.pdf`](paper/main.pdf); original ICME 2027 draft archived at `paper/main_icme_backup.tex`).

All tables, figures, and numbers are strictly generated from JSON logs under `results/icml/`.

## Key Contributions & Verified SOTA Results (6-for-6 Leaderboard Sweep)

1. **Theoretical Diagnosis (`src/icml_theory_verify.py`, `results/icml/theory_verify.json`)**:
   - **Proposition 3.1 & Corollary 3.2**: Non-commutative Sherman--Morrison rank-1 updates cause up to **7.53 pp** i.i.d. range (`43.8%` prediction flips on EuroSAT) and catastrophic **-10.45 pp** collapse under `Dirichlet(0.01)` correlated streams (`62.23% → 51.78%`, falling 2.22 pp below zero-shot CLIP).
   - **Theorem 3.3 (Rank-1 Insertion Leverage Collapse)**: Mean leverage decays sharply with memory capacity $m=4 \to 128$ (DTD `0.671 → 0.160`, Flowers102 `0.618 → 0.162`), proving why low-rank memories ($m \approx 16$) are structurally required and full-class primal scatter matrices fail.
   - **Theorem 3.4 (Purity Contraction)**: Consensus bulk initialization raises EuroSAT memory purity from `60.3% → 82.1%` (+21.8 pp) and reduces Frobenius projector drift (`1.927 → 1.446`), dominating write-side gating.
2. **Order-Invariant Dual-Space Verification (`src/run_icml_dsv.py`)**:
   - **Bit-exact `0 / 8,100` permutation equivariance** (Theorem 4.1) via canonical pre-indexing $\sigma_{\text{canon}}(X)$.
   - **QMC-TTC (`1×`)**: Zero-overhead golden-ratio class-stratified schedule rescuing EuroSAT `Dir(0.01)` from `51.78% → 62.93%` (+11.15 pp).
   - **DSV-TTC (`2×` / `4×`)**: Couples `1×` QMC local subspace verification with ZCA-whitened Gaussian--Laplacian manifold EM and consensus-governed multi-phase QMC re-verification. Strictly frozen on 4 ViT-B/16 dev sets:
     - **Zero-Shot CLIP ViT-B/16 (11 ds)**: **`72.29%`** (`DSV-4x`) / **`72.25%`** (`DSV-2x`) vs. `TTC 71.19%` (**+1.10 pp**), `TransCLIP 70.15%` (**+2.14 pp**), `Agg-10× 71.59%` (**+0.70 pp**, 9/11 wins, 0 significant regressions, 4 significant wins). Held-out 7 avg: **`71.46%`** (beats all baselines).
     - **Zero-Shot CLIP ResNet-50 (11 ds, 100% held-out backbone)**: **`65.12%`** (`DSV-2x`) / `64.90%` (`DSV-4x`) vs. `TTC 63.90%` (**+1.22 pp**), `TransCLIP 63.96%` (**+1.16 pp**), `Agg-10× 64.37%` (**+0.75 pp**).
     - **OOD Domain Generalization (ImageNet-A/R/Sketch/V2)**: **`62.46%`** (`0-aug`) and **`66.19%`** (`10-aug`), beating `TTC`, `TransCLIP`, `TDA`, `DPE`, and `Agg-10×`.
     - **CoOp Prompt-Tuned Transfer (3 seeds)**: Cross-Dataset **`69.46%`** (+2.51 pp vs. TTC, +1.88 pp vs. TransCLIP); Base-to-Novel **`70.43%`** (+2.89 pp vs. TTC winning 11/11, +0.89 pp vs. TransCLIP).

## Reproduce ICML 2027 Results

```bash
bash scripts/reproduce_icml.sh
```
