#!/usr/bin/env bash
# Reproduce the p = 20 simulation of the paper (Section 7): 9 settings x 100 random SEMs x 10 interventional samples,
# all methods, then the summary table and the cumulative rank figures.
#
#   bash reproduce_p20.sh                       # 4 worker processes
#   N_JOBS=12 bash reproduce_p20.sh             # more workers (see README.md for time and memory)
#   PYTHON=/path/to/python bash reproduce_p20.sh
#
# About 1 core-hour in total.  An interrupted run continues where it stopped when started again.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
N_JOBS="${N_JOBS:-4}"
OUT=results/p20

"$PYTHON" simulation/run_simulation.py --p 20 --n_jobs "$N_JOBS" --out "$OUT"

# results/p20/summary.csv and ranks.csv (all methods), and the figure with SJ at anomaly-mask threshold 2 added
"$PYTHON" simulation/make_plots.py --results "$OUT" --plots plots --tag p20_SJ2

# the figure of the paper (seven methods): plots/cumulative_rank_p20.png
"$PYTHON" simulation/make_plots.py --results "$OUT" --plots plots --figure_only \
    --methods Zscore,Cholesky,SJ,Proposed-rel,Proposed-thr,Prescreen-rel,Prescreen-thr --tag p20
