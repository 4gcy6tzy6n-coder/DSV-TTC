#!/usr/bin/env bash
# End-to-end reproduction of the RC-TTC paper results.
# Requires: the bundled features/ directory (SoongE/TTC-features, zeroshot/ViT-B16)
# and a Python env with torch/numpy/numba/safetensors/sklearn/matplotlib/pyyaml.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-upstream/.venv/bin/python}"
test -x "$PY" || PY=python3

echo "== 1. bit-exactness check against the official pipeline =="
$PY src/validate_vanilla.py

echo "== 2. P2 diagnostics =="
$PY src/diag_order.py

echo "== 3. write-gate / diversity / random-drop comparison =="
$PY src/run_methods.py --datasets dtd,eurosat,oxfordiiitpet,flowers102 --out-tag dev3

echo "== 4. consolidated ablation =="
$PY src/ablation_table.py

echo "== 5. permutation scaling =="
$PY src/r_scaling.py

echo "== 6. equal-compute 10-order control =="
$PY src/extend_orders.py

echo "== 7. frozen final evaluation (all 11 datasets) =="
$PY src/final_run.py

echo "== 8. tables and figures =="
$PY src/make_tables.py
$PY src/plot_results.py

echo "== 9. paper =="
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
echo "done: paper/main.pdf"
