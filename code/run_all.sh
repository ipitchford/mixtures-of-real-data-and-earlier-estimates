#!/bin/sh
# Replay every computation and redraw the figures. Run from this folder.
# Uses uv to pin Python 3.12, NumPy 2.3.5, SciPy 1.17.0, matplotlib 3.10.7.
# Single-threaded. Never add -O: the checks are assertions and the scripts refuse it.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY="uv run --no-project --python 3.12 --with numpy==2.3.5 --with scipy==1.17.0 --with matplotlib==3.10.7 python3 -I -B"
for s in schedule binary replay_lp rule_of_thumb verify_independent; do
  $PY $s.py > ../results/$s-log.txt
  echo "$s done"
done
$PY make_figures.py
