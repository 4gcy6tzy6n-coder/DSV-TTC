#!/usr/bin/env bash
# End-to-end ICML 2027 reproduction of P06-TTC (QMC-TTC & DSV-TTC).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-upstream/.venv/bin/python}"
test -x "$PY" || PY=../.venv/bin/python

echo "== 1. Validate bit-exact upstream TTC reproduction =="
$PY src/validate_vanilla.py

echo "== 2. Verify theory (Theorems 3.1-3.4: purity, drift, rank-1 leverage) =="
$PY src/icml_theory_verify.py

echo "== 3. Run baseline & non-i.i.d. stress tests (Exp 1-5) =="
$PY src/run_icml_all.py --exps 1,2,3,4,5

echo "== 4. Run Dual-Space Verification (DSV-TTC 2x/4x) + TransCLIP across all suites =="
$PY src/run_icml_dsv.py

echo "== 5. Generate ICML 2027 LaTeX tables and vector figures =="
$PY src/make_icml_assets.py

echo "== 6. Compile ICML 2027 paper =="
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
echo "done: paper/main.pdf"
