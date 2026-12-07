# Multiple root cause discovery via iterative residual screening

Code for the paper *Multiple root cause discovery via iterative residual screening*.

The setting: we observe n observational samples of p variables from a linear structural equation model (SEM), and
**one** interventional (anomalous) sample in which a few unknown variables, the **root causes**, received mean shifts
in their structural equations. The shifts propagate to the descendants of the root causes, so many more variables look
anomalous than there are root causes. Every method returns one score per variable (higher = more likely a root
cause). The proposed methods need neither the causal graph nor the number of root causes.

## Contents

| Path | |
|---|---|
| `rcd/` | the methods: the Python package `rcd` (`methods.py`, and `search_fast.py` with the array implementation of the search) |
| `example.ipynb` | a short example of how to use the method |
| `simulation/sim_settings.py` | data generation and the simulation design |
| `simulation/run_simulation.py` | runs all methods on the design |
| `simulation/make_plots.py` | summary table and cumulative rank figure of a run |
| `reproduce_p20.sh` | the p = 20 simulation from start to end |
| `reference_results/p20/` the figure of the simulation results in the paper |
| `requirements.txt` | the package versions of our runs |

## Installation

The code is plain Python; there is nothing to build. With Python 3.12 (we used 3.12.3), install the packages,
preferably in a virtual environment:

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the versions of our runs (numpy 1.26.4, scipy 1.11.4, scikit-learn 1.5.1, pandas 2.2.2,
joblib 1.4.2, matplotlib 3.9.2, threadpoolctl 3.5.0). Other recent versions should work as well, but can change the
scores in the last digits (see [Numerical reproducibility](#numerical-reproducibility)).

## Quick start

```python
import sys
import numpy as np
sys.path.insert(0, "path/to/this/repository")      # the folder that contains rcd/
from rcd import proposed_scores, prescreen_scores

# X_obs: n x p array of observational data; x_int: the interventional sample (length p)
Omega = (2, 2.5, 3, 3.5, 4, 4.5, 5)                 # the threshold grid of the paper
S_rel, S_thr = proposed_scores(X_obs, x_int, Omega, max_depth=10, dedup=True)    # Section 5.2
P_rel, P_thr = prescreen_scores(X_obs, x_int, Omega, max_depth=10, dedup=True)   # Section 5.3 (faster)
ranking = np.argsort(-S_rel)                        # variables from most to least likely root cause
```

`S_rel` and `S_thr` are the scores with the two local scores of the paper (relative separation and threshold margin);
one search gives both. [`example.ipynb`](example.ipynb) works through a small example with six variables and then
simulated data of the paper's design; it runs in a few seconds.