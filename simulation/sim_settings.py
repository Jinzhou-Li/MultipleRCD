"""Data generation and the simulation design of Section 7 of the paper.

Model: a linear Gaussian structural equation model (SEM) with a mean shift at the root causes,

    observational sample    X   = B X   + b + eps,          eps ~ N(0, D), D diagonal
    interventional sample   X^I = B X^I + b + eps + delta,  delta_j != 0 exactly for the K root causes j.

Random SEM (``generate_sem``):
  * a random DAG: in a random causal order, every pair of variables is joined by an edge with probability s;
  * nonzero weights with magnitude U(2, 6) and a random sign;
  * the internally standardized SCM (iSCM) of Ormaniec et al. (2025): noise eps_j ~ N(0, 1) and, in causal order,
    the right-hand side sum_k w_jk X_k + eps_j of every node is divided by its standard deviation, so that every
    variable has unit variance;
  * every variable X_j is then rescaled to the marginal variance v_j ~ U(5, 20), so the noise variances are
    rho_j v_j with the iSCM noise fractions rho_j (all methods are invariant to this rescaling);
  * intercepts b_j ~ U(-10, 10).
Interventional samples (``generate_data``): K root causes are drawn at random for every interventional sample, and
root cause r gets the mean shift delta_r * sd(X_r) (delta_r marginal standard deviations) in its structural equation,
which propagates to its descendants.

Design: base setting (n, delta_r, s, K) = (2500, 50, 0.5, 3) and one-at-a-time variations K in {1, 3, 5},
delta_r in {20, 50, 80}, n in {500, 2500, 4500} and s in {0.2, 0.5, 0.8}: nine settings, each with nB random SEMs
(default 100) and m interventional samples per SEM (default 10).

Seeds: graph b of the setting at position i of ``SETTINGS`` uses ``graph_seed(seed, i, b) = seed * 1000003 +
i * 1009 + b`` for its SEM and data (the paper uses seed 7), so any subset of settings or graphs reproduces the data of
the full design.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

# Single-threaded BLAS, as in the rcd package: the data of the paper were generated this way, and multi-threaded BLAS
# can round the small matrix products differently (in the last digits).
try:
    from threadpoolctl import threadpool_limits
    _BLAS_LIMITER = threadpool_limits(limits=1)
except Exception:  # pragma: no cover
    _BLAS_LIMITER = None


def generate_sem(p: int, s: float, rng: np.random.Generator, B_range=(2.0, 6.0), var_range=(5.0, 20.0),
                 b_range=(-10.0, 10.0)) -> Dict:
    """Random SEM X = B X + b + eps (see the module docstring).  Returns a dict with the weight matrix ``B``
    (B[j, k] = weight of the edge k -> j), the noise variances ``d``, the intercepts ``b``, ``A`` = (I - B)^{-1}
    (so that X = A (b + eps)), the marginal variances ``var_target`` and the random permutation ``perm`` of the
    causal order."""
    I = np.eye(p)
    B = np.zeros((p, p))
    mask = np.tril(rng.random((p, p)) < s, k=-1)      # edges k -> j for k < j in the causal order 0, 1, ..., p-1
    nnz = int(mask.sum())
    B[mask] = rng.uniform(B_range[0], B_range[1], size=nnz) * rng.choice([-1.0, 1.0], size=nnz)
    d = np.ones(p)
    for j in range(p):                                # iSCM: standardize the right-hand side of every non-source node
        if np.any(B[j, :j] != 0):
            A_prev = np.linalg.inv(I[:j, :j] - B[:j, :j])
            Sigma_prev = A_prev @ np.diag(d[:j]) @ A_prev.T
            V = float(B[j, :j] @ Sigma_prev @ B[j, :j]) + 1.0   # Var(sum_k w_jk X_k + eps_j)
            B[j, :j] /= np.sqrt(V)                              # Var(X_j) = 1
            d[j] = 1.0 / V
    b = rng.uniform(b_range[0], b_range[1], size=p)
    perm = rng.permutation(p)                         # hide the causal order
    P = I[perm]
    B = P @ B @ P.T
    d, b = d[perm], b[perm]
    v = rng.uniform(var_range[0], var_range[1], size=p)   # X_j -> c_j X_j with c_j^2 = v_j
    c = np.sqrt(v)
    B = B * c[:, None] / c[None, :]
    d = d * v
    A = np.linalg.inv(I - B)
    return {"B": B, "d": d, "b": b, "A": A, "var_target": v, "perm": perm}


def generate_data(sem: Dict, n: int, m: int, k: int, delta: float, rng: np.random.Generator
                  ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """n observational samples (n x p array), m interventional samples (m x p array) and, for each interventional
    sample, its K = ``k`` root causes (sorted indices).  Root cause r is shifted by ``delta`` * sd(X_r)."""
    A, b, d = sem["A"], sem["b"], sem["d"]
    p = len(b)
    sd = np.sqrt(d)
    E = rng.normal(size=(n, p)) * sd
    X_obs = (b + E) @ A.T
    X_int = np.zeros((m, p))
    targets = []
    for j in range(m):
        rc = np.sort(rng.choice(p, size=k, replace=False))
        dv = np.zeros(p)
        dv[rc] = delta
        dv[rc] *= np.sqrt(sem["var_target"][rc])       # delta marginal standard deviations
        e = rng.normal(size=p) * sd
        X_int[j] = A @ (b + e + dv)
        targets.append(rc)
    return X_obs, X_int, targets


# The settings of the design, in run order: the position of a setting fixes its seeds.
_BASE = dict(n=2500, delta=50.0, s=0.5, k=3)
SETTINGS: Dict[str, Dict] = {
    "base": dict(_BASE, desc="base (K=3, delta=50, n=2500, s=0.5)"),
    "k1": dict(_BASE, k=1, desc="K=1"),
    "k5": dict(_BASE, k=5, desc="K=5"),
    "d20": dict(_BASE, delta=20.0, desc="delta=20"),
    "d80": dict(_BASE, delta=80.0, desc="delta=80"),
    "n500": dict(_BASE, n=500, desc="n=500"),
    "n4500": dict(_BASE, n=4500, desc="n=4500"),
    "s02": dict(_BASE, s=0.2, desc="s=0.2"),
    "s08": dict(_BASE, s=0.8, desc="s=0.8"),
}

# Rows of the cumulative rank figure: (row label, [(setting, panel title), ...]); the base setting is in every row.
PANELS = [
    ("Varying $K$", [("k1", "$K=1$"), ("base", "$K=3$"), ("k5", "$K=5$")]),
    (r"Varying $\delta_r$", [("d20", r"$\delta_r=20$"), ("base", r"$\delta_r=50$"), ("d80", r"$\delta_r=80$")]),
    ("Varying $n$", [("n500", "$n=500$"), ("base", "$n=2500$"), ("n4500", "$n=4500$")]),
    ("Varying $s$", [("s02", "$s=0.2$"), ("base", "$s=0.5$"), ("s08", "$s=0.8$")]),
]


def settings_grid(p: int = 20) -> Dict[str, Dict]:
    """The settings of the design for p variables, in run order."""
    return {name: dict(st, p=p, name=name) for name, st in SETTINGS.items()}


def table_order() -> List[str]:
    """Settings in the order of the figure rows."""
    order: List[str] = []
    for _, row in PANELS:
        for name, _ in row:
            if name not in order:
                order.append(name)
    return order


def graph_seed(seed: int, position: int, b: int) -> int:
    """Seed of graph b of the setting at ``position`` in ``SETTINGS``."""
    return seed * 1000003 + position * 1009 + b


def make_graph_data(setting: Dict, seed_b: int, m: int):
    """The SEM, the observational data, the m interventional samples and their root causes of one graph."""
    rng = np.random.default_rng(seed_b)
    sem = generate_sem(setting["p"], setting["s"], rng)
    X_obs, X_int, targets = generate_data(sem, setting["n"], m, setting["k"], setting["delta"], rng)
    return sem, X_obs, X_int, targets
