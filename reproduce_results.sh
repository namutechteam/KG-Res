#!/usr/bin/env bash
# Regenerate Tables 1-3, Additional file 1 and Figs. 2-5 from the TxPert predictions (CPU only).
# Usage: bash reproduce_results.sh [python]
set -euo pipefail
cd "$(dirname "$0")"
PY="${1:-python}"
"$PY" analysis/evaluate.py
"$PY" analysis/extended.py
"$PY" analysis/make_tables.py
"$PY" analysis/make_figures.py
