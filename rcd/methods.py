"""Root cause discovery from one interventional sample: the methods of the paper and the competitors used in its
simulations.

All methods take n observational samples ``X_obs`` (n x p) and ONE interventional sample ``x_int`` (length p) and
return a score vector of length p (larger = more likely to be a root cause).

Methods
-------
zscore_scores     : absolute marginal z-score.
cholesky_scores   : permutation-Cholesky method of Li et al. (2024), ported from the authors' code (function
                    ``root_cause_discovery_main``), with a seeded RNG.
sj_scores         : Schkoda & Janzing (2025), re-implemented from the authors' package CyclicRCA (``CyclicRCAScorer``
                    with ``EmpiricalCovariance`` precision, ``MeanDeviationScorer2D`` on standardized data, default
                    anomaly mask 0.1).
proposed_scores   : the path-based scoring algorithm of Section 5.2 of the paper, including its tie-breaking rule and
                    the fallback scores.  Both local scores, relative separation and threshold margin, come from the
                    same search and are returned together.
prescreen_scores  : the fast version of Section 5.3: greedy pre-screening of the candidate root causes for every
                    threshold, then the same scoring search restricted to those candidates.

Tie-breaking: every variable keeps L_i, its largest (truncated) local score among the terminal paths that attain its
final score; equal positive final scores are ordered by decreasing L_i, remaining ties at random, through small
positive adjustments that keep the order of unequal scores.  For p <= 62 the search runs on numpy arrays
(search_fast.py); for larger p on the per-state loop of this module, which is also the reference implementation (both
give identical results).
"""
from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.linalg import pinvh
from sklearn.covariance import ShrunkCovariance

try:                                    # array implementation of the search (same results, far faster)
    from .search_fast import MAX_P as _ARRAY_MAX_P, search_threshold as _search_threshold_array
except ImportError:                     # imported as a plain module (sys.path on the rcd folder)
    from search_fast import MAX_P as _ARRAY_MAX_P, search_threshold as _search_threshold_array

# All linear algebra here is on tiny matrices (at most p x p).  The OpenBLAS bundled with
# numpy spins up one thread per core for them, which makes a 19 x 19 solve take ~130 ms
# instead of ~50 us (and far worse when several processes run at once).
# Pin the BLAS thread pools to a single thread for the whole process.
try:
    from threadpoolctl import threadpool_limits
    _BLAS_LIMITER = threadpool_limits(limits=1)
except Exception:  # pragma: no cover
    _BLAS_LIMITER = None


# ----------------------------------------------------------------------------
# 1. Marginal z-score
# ----------------------------------------------------------------------------
def zscore_scores(X_obs: np.ndarray, x_int: np.ndarray) -> np.ndarray:
    """Absolute marginal z-score |x_i - mu_i| / sd_i (sample sd, ddof=1)."""
    mu = X_obs.mean(axis=0)
    sd = X_obs.std(axis=0, ddof=1)
    return np.abs(x_int - mu) / sd


# ----------------------------------------------------------------------------
# 2. Permutation-Cholesky method of Li et al. (2024)  [port of Codes version]
# ----------------------------------------------------------------------------
def _squared_zscore(X_obs: np.ndarray, x_int: np.ndarray) -> np.ndarray:
    mu = X_obs.mean(axis=0)
    sd = X_obs.std(axis=0, ddof=1)
    return ((x_int - mu) / sd) ** 2


def _aberrant_thresholds(z_vec, thre_min=0.1, thre_max=5, thre_seq=0.2):
    """Thresholds on squared z-scores that give distinct aberrant sets (as in Codes)."""
    thresholds_raw = np.arange(thre_min, thre_max, thre_seq)
    thre_new = []
    count_temp = -1
    for threshold in thresholds_raw:
        if np.sum(z_vec >= threshold) > 0:
            if np.sum(z_vec <= threshold) != count_temp:
                count_temp = np.sum(z_vec <= threshold)
                thre_new.append(threshold)
    return np.array(thre_new)


def _compute_permutations(z, threshold, nshuffles, rnd: random.Random):
    """Feasible permutations: normal variables first, then aberrant ones with each
    aberrant variable placed first in turn (as in Codes, but with a local RNG)."""
    idx_abberent = [i for i, x in enumerate(z) if x > threshold]
    idx_abberent_copy = idx_abberent.copy()
    idx_normal = list(set(range(len(z))) - set(idx_abberent))
    perms = []
    for i in range(len(idx_abberent)):
        for _ in range(nshuffles):
            rnd.shuffle(idx_normal)
            rnd.shuffle(idx_abberent)
            target = idx_abberent_copy[i]
            index = idx_abberent.index(target)
            idx_abberent[0], idx_abberent[index] = idx_abberent[index], idx_abberent[0]
            perms.append(idx_normal + idx_abberent)
    return perms


def _xtilde(mu, Sigma, x_int, perm, n, p):
    """|L^{-1}(x^I - mu)| under the ordering ``perm`` (identical to Codes, where the
    covariance is recomputed from the permuted data; here Sigma is permuted instead)."""
    perm = np.asarray(perm)
    mu_p = mu[perm]
    x_p = x_int[perm]
    sigma = Sigma[np.ix_(perm, perm)]
    min_eigenvalue = np.min(np.linalg.eigvalsh(sigma))
    if min_eigenvalue < 1e-6:
        sigma = sigma + (abs(min_eigenvalue) + 1e-6) * np.eye(p)
    L = np.linalg.cholesky(sigma)
    xt = np.linalg.solve(L, x_p - mu_p)
    return np.abs(xt[perm.argsort()])


def cholesky_scores(X_obs: np.ndarray, x_int: np.ndarray, nshuffles: int = 10,
                    seed: int = 0, thresholds=None) -> np.ndarray:
    """Li et al. (2024) root cause scores (Algorithm 2 of that paper)."""
    rnd = random.Random(seed)
    n, p = X_obs.shape
    mu = X_obs.mean(axis=0)
    if n > p:
        Sigma = np.cov(X_obs, rowvar=False)
    else:  # kept for completeness; not used in the simulations (n > p)
        Sigma = ShrunkCovariance().fit(X_obs).covariance_
    z = _squared_zscore(X_obs, x_int)
    if thresholds is None:
        thresholds = _aberrant_thresholds(z, thre_min=0.1, thre_max=5, thre_seq=0.2)

    root_cause_score = np.zeros(p)
    for threshold in thresholds:
        for perm in _compute_permutations(z, threshold, nshuffles, rnd):
            xt = _xtilde(mu, Sigma, x_int, perm, n, p)
            sorted_x = np.sort(xt)
            one_nonzero = (sorted_x[-1] - sorted_x[-2]) / sorted_x[-2]
            max_index = int(np.argmax(xt))
            if root_cause_score[max_index] < one_nonzero:
                root_cause_score[max_index] = one_nonzero

    idx2 = np.where(root_cause_score == 0)[0]
    idx1 = np.where(root_cause_score != 0)[0]
    if len(idx2) != 0:
        if len(idx1) != 0:
            max_rc_score_idx2 = np.min(root_cause_score[idx1]) / 2
            root_cause_score[idx2] = z[idx2] / (np.max(z[idx2]) / max_rc_score_idx2)
        else:
            root_cause_score = z
    return root_cause_score


# ----------------------------------------------------------------------------
# 3. Schkoda & Janzing (2025)  [re-implementation of CyclicRCAScorer]
# ----------------------------------------------------------------------------
def _mean_deviation_score(baseline: np.ndarray, x: np.ndarray) -> np.ndarray:
    """MeanDeviationScorer2D of CyclicRCA: |x - mean(X u {x})| / std(X u {x}), std with ddof=0."""
    all_points = np.vstack([baseline, x[None, :]])
    means = all_points.mean(axis=0)
    stds = all_points.std(axis=0)
    return np.divide(np.abs(x - means), stds, out=np.zeros_like(x, dtype=float), where=stds > 0)


def sj_scores(X_obs: np.ndarray, x_int: np.ndarray, anomaly_threshold: float = 0.1) -> np.ndarray:
    """CyclicRCAScorer(precision_learner=EmpiricalCovariance()) applied after the
    package's ``Standardize`` step (mean / sd of X_obs, sd with ddof=1)."""
    mu = X_obs.mean(axis=0)
    sd = X_obs.std(axis=0, ddof=1)
    Xs = (X_obs - mu) / sd
    xs = (x_int - mu) / sd
    anomaly = _mean_deviation_score(Xs, xs)
    cov = np.cov(Xs, rowvar=False, ddof=0)          # sklearn EmpiricalCovariance: 1/n normalisation
    precision = pinvh(cov, check_finite=False)       # sklearn uses pinvh as well
    xi = xs @ precision.T
    Xi = Xs @ precision.T
    rca = _mean_deviation_score(Xi, xi)
    rca = np.where(anomaly > anomaly_threshold, rca, 0.0)
    return rca


# ----------------------------------------------------------------------------
# 4. Proposed: path-based scoring (Section 5.2) and its pre-screened version (Section 5.3)
# ----------------------------------------------------------------------------
class ResidualStatCache:
    """Absolute standardized linear residual statistics M_{j|C} of the paper
    for one interventional sample, cached per conditioning set C.

    For C = {} the marginal absolute z-score |x_j - mu_j| / sqrt(Sigma_jj) is used, as in
    the paper (absolute z-score).
    """

    def __init__(self, mu: np.ndarray, Sigma: np.ndarray, x_int: np.ndarray, n: int,
                 min_var: float = 1e-12):
        self.mu = np.asarray(mu, float)
        self.Sigma = np.asarray(Sigma, float)
        self.x = np.asarray(x_int, float)
        self.n = int(n)
        self.p = len(self.mu)
        self.min_var = min_var
        self.diag = np.diag(self.Sigma)
        self.xc = self.x - self.mu
        self.z = np.abs(self.xc) / np.sqrt(np.maximum(self.diag, min_var))
        self._cache: Dict[int, np.ndarray] = {}
        self.n_regressions = 0

    def stats(self, C) -> np.ndarray:
        """Vector of length p with M_{j|C} for j not in C (NaN for j in C).

        ``C`` is an integer bit mask (bit j set <=> j in C) or any iterable of indices."""
        if isinstance(C, (int, np.integer)):
            key = int(C)
        else:
            key = 0
            for c in C:
                key |= 1 << int(c)
        out = self._cache.get(key)
        if out is not None:
            return out
        if key == 0:
            out = self.z.copy()
        else:
            C_list = [j for j in range(self.p) if (key >> j) & 1]
            rest = [j for j in range(self.p) if not (key >> j) & 1]
            S_CC = self.Sigma[np.ix_(C_list, C_list)]
            S_Cr = self.Sigma[np.ix_(C_list, rest)]
            xC = self.xc[C_list]
            try:
                sol = np.linalg.solve(S_CC, np.column_stack([S_Cr, xC]))
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(S_CC, np.column_stack([S_Cr, xC]), rcond=None)[0]
            beta = sol[:, :-1]                      # |C| x |rest|  (= Sigma_CC^{-1} Sigma_C,rest)
            u = sol[:, -1]                          # Sigma_CC^{-1} (x_C - mu_C)
            resid = self.xc[rest] - beta.T @ xC     # x_j - alpha_j - beta_j' x_C
            sigma2 = self.diag[rest] - np.sum(S_Cr * beta, axis=0)
            sigma2 = np.maximum(sigma2, self.min_var)
            leverage = max(float(xC @ u), 0.0)
            nu2 = sigma2 * (1.0 + 1.0 / self.n + leverage / self.n)
            out = np.full(self.p, np.nan)
            out[rest] = np.abs(resid) / np.sqrt(nu2)
            self.n_regressions += 1
        self._cache[key] = out
        return out


class BatchStatCache(ResidualStatCache):
    """``ResidualStatCache`` that also looks up and computes the statistics of many conditioning sets at once
    (``stats_many``; used by the array search, search_fast.py).

    The sets not cached yet are computed together, one numpy call per set size.  Inside those calls every set goes
    through the same floating-point operations as in ``ResidualStatCache.stats`` (the same LAPACK solve and BLAS
    products, set by set), so the statistics are identical bit for bit, and so is the number of regressions.  A
    group with a singular Sigma_CC is computed set by set by ``ResidualStatCache.stats`` (least-squares fallback).
    """

    DIRECT_MAX_P = 22                   # p up to which row indices are kept in a table over all 2^p sets
    FEW = 3                             # sets of one size computed one by one if there are at most this many

    def __init__(self, mu: np.ndarray, Sigma: np.ndarray, x_int: np.ndarray, n: int, min_var: float = 1e-12):
        super().__init__(mu, Sigma, x_int, n, min_var)
        self._rows = np.empty((256, self.p))            # cached statistics, one row per set
        self._nrows = 0
        self._row_of: Dict[int, int] = {}
        # row + 1 of every set (0 = not cached); np.zeros leaves untouched pages unallocated
        self._table = np.zeros(1 << self.p, np.int32) if self.p <= self.DIRECT_MAX_P else None
        self._skeys = np.empty(0, np.int64)             # sorted keys and their rows (p > DIRECT_MAX_P)
        self._srows = np.empty(0, np.int64)

    def _append(self, keys: np.ndarray, vals: np.ndarray) -> np.ndarray:
        k, start = len(keys), self._nrows
        if start + k > len(self._rows):
            grown = np.empty((max(2 * len(self._rows), start + k), self.p))
            grown[:start] = self._rows[:start]
            self._rows = grown
        self._rows[start:start + k] = vals
        self._nrows = start + k
        rows = np.arange(start, start + k, dtype=np.int64)
        self._row_of.update(zip(keys.tolist(), rows.tolist()))
        if self._table is not None:
            self._table[keys] = rows + 1
        else:
            allk = np.concatenate([self._skeys, keys])
            o = np.argsort(allk, kind="stable")
            self._skeys, self._srows = allk[o], np.concatenate([self._srows, rows])[o]
        return rows

    def stats(self, C) -> np.ndarray:
        """As ``ResidualStatCache.stats``."""
        if isinstance(C, (int, np.integer)):
            key = int(C)
        else:
            key = 0
            for c in C:
                key |= 1 << int(c)
        row = self._row_of.get(key)
        if row is None:
            vec = ResidualStatCache.stats(self, key)
            row = int(self._append(np.array([key], np.int64), vec[None, :])[0])
        return self._rows[row]

    def stats_many(self, keys: np.ndarray) -> np.ndarray:
        """Statistics M_{.|C} (len(keys) x p, rows as returned by ``stats``) of the DISTINCT sets ``keys`` (int64 bit
        masks)."""
        keys = np.asarray(keys, np.int64)
        if self._table is not None:
            rows = self._table[keys].astype(np.int64) - 1
        elif len(self._skeys):
            pos = np.minimum(np.searchsorted(self._skeys, keys), len(self._skeys) - 1)
            rows = np.where(self._skeys[pos] == keys, self._srows[pos], -1)
        else:
            rows = np.full(len(keys), -1, np.int64)
        miss = np.flatnonzero(rows < 0)
        if len(miss):
            rows[miss] = self._append(keys[miss], self._compute_many(keys[miss]))
        return self._rows[rows]

    def _compute_many(self, keys: np.ndarray) -> np.ndarray:
        """``ResidualStatCache.stats`` for the distinct sets ``keys``, grouped by set size."""
        p = self.p
        out = np.full((len(keys), p), np.nan)
        inC = ((keys[:, None] >> np.arange(p, dtype=np.int64)) & 1).astype(bool)
        sizes = inC.sum(axis=1)
        for c in np.unique(sizes):
            c = int(c)
            sel = np.flatnonzero(sizes == c)
            r = p - c
            if c == 0:                                  # C = {}: marginal z-scores, no regression
                out[sel] = self.z
                continue
            if r == 0:                                  # C = all variables: no statistic left (all NaN)
                self.n_regressions += len(sel)
                continue
            if len(sel) <= self.FEW:                    # a few sets: one by one is cheaper
                for i, key in zip(sel, keys[sel]):
                    out[i] = ResidualStatCache.stats(self, int(key))
                continue
            I = np.nonzero(inC[sel])[1].reshape(len(sel), c)       # C in increasing order, as C_list in stats()
            J = np.nonzero(~inC[sel])[1].reshape(len(sel), r)      # the rest, as rest in stats()
            S_CC = self.Sigma[I[:, :, None], I[:, None, :]]
            S_Cr = self.Sigma[I[:, :, None], J[:, None, :]]
            xC = self.xc[I]
            try:
                sol = np.linalg.solve(S_CC, np.concatenate([S_Cr, xC[:, :, None]], axis=2))
            except np.linalg.LinAlgError:
                for i, key in zip(sel, keys[sel]):
                    out[i] = ResidualStatCache.stats(self, int(key))
                continue
            beta = sol[:, :, :-1]                       # Sigma_CC^{-1} Sigma_C,rest, per set
            u = sol[:, :, -1]                           # Sigma_CC^{-1} (x_C - mu_C)
            resid = self.xc[J] - np.matmul(beta.transpose(0, 2, 1), xC[:, :, None])[:, :, 0]
            sigma2 = np.maximum(self.diag[J] - np.sum(S_Cr * beta, axis=1), self.min_var)
            leverage = np.maximum(np.matmul(xC[:, None, :], u[:, :, None])[:, 0, 0], 0.0)
            nu2 = sigma2 * (1.0 + 1.0 / self.n + leverage / self.n)[:, None]
            rows = np.full((len(sel), p), np.nan)
            np.put_along_axis(rows, J, np.abs(resid) / np.sqrt(nu2), axis=1)
            out[sel] = rows
            self.n_regressions += len(sel)
        return out


def _local_scores(L: float, N_stats: np.ndarray, omega: float) -> Tuple[float, float]:
    """Relative-separation (G1) and threshold-margin (G2) local scores, before the truncation [.]_+
    (applied in ``update_path_scores``; truncating each local score or the path minimum is the same).

    L = min( min_{j in A_t} M_{j|C_t}, M_{r_t | C_t \\ {r_t}} )  (already computed by caller;
    the minimum over an empty A_t is +inf, so L is always finite).
    N_stats = statistics of the normal set N_t (may be empty -> boundary convention).
    """
    if len(N_stats) == 0:
        g = (L - omega) / omega
        return g, g
    U = float(np.max(N_stats))
    denom = max(U, 1.0)
    g_rel = (L - U) / denom
    g_thr = min(L / omega - 1.0, omega / denom - 1.0)
    return g_rel, g_thr


def update_path_scores(S: np.ndarray, L: np.ndarray, R: Sequence[int], G: Sequence[float]) -> None:
    """Score update of Algorithm 3 for one terminal path with candidates ``R`` = (r_1, ..., r_l) and local scores
    ``G`` = (G_1, ..., G_l) (truncated here at zero): path score g = min_t [G_t]_+; for every t, if g > S[r_t] then
    S[r_t] = g and L[r_t] = [G_t]_+, and if g == S[r_t] then L[r_t] = max(L[r_t], [G_t]_+).  In place."""
    Gt = [g if g > 0.0 else 0.0 for g in (float(v) for v in G)]
    g_path = min(Gt)
    for r, gt in zip(R, Gt):
        if g_path > S[r]:
            S[r] = g_path
            L[r] = gt
        elif g_path == S[r] and gt > L[r]:
            L[r] = gt


def combine_threshold_scores(S, L, S_w, L_w, aggregate: str = "max"):
    """Combine the scores of one threshold (S_w, L_w) with those of the previous thresholds (S, L).
    "max" is Algorithm 3 (S_i = max over thresholds; L_i follows the paths attaining that maximum).
    "sum" is the variant S_i = sum over thresholds (L_i = max over thresholds); not used in the paper."""
    if aggregate == "max":
        gt = S_w > S
        eq = S_w == S
        L = np.where(gt, L_w, np.where(eq, np.maximum(L, L_w), L))
        S = np.maximum(S, S_w)
    elif aggregate == "sum":
        S = S + S_w
        L = np.maximum(L, L_w)
    else:
        raise ValueError("aggregate must be 'max' (Algorithm 3) or 'sum'")
    return S, L


def tie_break(S: np.ndarray, L: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Final tie-breaking step of Algorithm 3: among equal positive scores, rank by decreasing L, then at random.

    Implemented through small positive adjustments: within a group of g tied scores the variable of rank q
    (q = 0 lowest priority) gets + (q + 1) * delta, with delta = min(1e-8, Delta / 2) / (largest group + 1) and
    Delta the smallest gap between distinct positive scores, so the order of unequal scores is kept.  Untied
    scores are left unchanged.  The random keys are drawn for all positive scores (one draw per variable)."""
    S = np.array(S, dtype=float)
    pos = np.flatnonzero(S > 0)
    if len(pos) < 2:
        return S
    vals = S[pos]
    u = rng.random(len(pos))
    order = np.lexsort((u, np.asarray(L, float)[pos], vals))    # by score, then L, then the random key
    sv = vals[order]
    new_group = np.r_[True, sv[1:] != sv[:-1]]
    starts = np.flatnonzero(new_group)
    sizes = np.diff(np.r_[starts, len(sv)])
    if sizes.max() < 2:
        return S
    gaps = np.diff(sv[starts])
    Delta = float(gaps.min()) if len(gaps) else math.inf
    delta = min(1e-8, Delta / 2.0) / (int(sizes.max()) + 1)
    group = np.cumsum(new_group) - 1
    q = np.arange(len(sv)) - starts[group]
    tied = sizes[group] > 1
    S[pos[order[tied]]] = sv[tied] + (q[tied] + 1) * delta
    return S


def fallback_scores(S: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Fallback scores of the paper: variables with zero score get marginal-z-score based scores that stay
    below every positive path-based score."""
    S = S.copy()
    I0 = np.where(S == 0)[0]
    I1 = np.where(S != 0)[0]
    if len(I0) == 0:
        return S
    c_min = 1.0 if len(I1) == 0 else 0.5 * float(np.min(S[I1]))
    z2 = Z[I0] ** 2
    tot = float(np.sum(z2))
    w = z2 / tot if tot > 0 else np.full(len(I0), 1.0 / len(I0))
    S[I0] = w * c_min
    return S


def greedy_candidates(cache: ResidualStatCache, omega: float) -> List[int]:
    """Greedy pre-screening of Section 5.3 (the first loop of the pre-screened algorithm) for threshold ``omega``.

    Start from C = N_0 and D = A_0 (marginal statistics); while D is not empty, add the k in D whose inclusion in
    the conditioning set makes the largest number of the other variables in D normal (M_{j | C u {k}} <= omega),
    ties to the smallest index, and move k and those variables from D to C.  Returns the chosen variables in order."""
    p = cache.p
    Z = cache.z
    D = [i for i in range(p) if Z[i] > omega]
    C = 0
    for i in range(p):
        if not Z[i] > omega:
            C |= 1 << i
    chosen: List[int] = []
    many = getattr(cache, "stats_many", None)          # BatchStatCache: all sets of a step at once (same values)
    while D:
        best_k, best_N = -1, None
        Ms = many(np.array([C | (1 << k) for k in D], np.int64)) if many is not None else None
        for i, k in enumerate(D):
            M = Ms[i] if Ms is not None else cache.stats(C | (1 << k))
            N_k = [j for j in D if j != k and M[j] <= omega]
            if best_N is None or len(N_k) > len(best_N):
                best_k, best_N = k, N_k
        chosen.append(best_k)
        C |= 1 << best_k
        for j in best_N:
            C |= 1 << j
        removed = set(best_N)
        removed.add(best_k)
        D = [j for j in D if j not in removed]
    return chosen


def _search_threshold_loop(cache: ResidualStatCache, omega: float, max_depth=None, dedup: bool = False,
                           allowed=None, trace=None):
    """One threshold of Algorithm 3, per-state Python loop (reference implementation of search_fast.search_threshold,
    any p).  Returns (S_rel, L_rel, S_thr, L_thr, n_states): threshold-specific scores S_i(omega) = max over the
    shortest terminal paths containing i (0 if none) and the retained local scores L_i, for both local scores.

    ``allowed``: bit mask of the variables that may be added to the candidate set (all if None; the greedy
    candidates for the Section 5.3 version).  ``max_depth``: cap on the path length (None = |A_0|).

    Sets of variables are integer bit masks.  Frontier entries are (R_rel, R_thr, C, D, G_rel, G_thr): the
    ordered candidate tuple and the local scores collected so far, kept separately for the two local-score types.
    Without ``dedup`` the two orderings coincide.  With ``dedup``, paths reaching the same search state (set(R),
    C, D, last candidate) are merged and, for each score type, the prefix with the largest running minimum is
    kept (the earliest on ties).  The rest of a path depends only on the state, so path scores are unchanged;
    L_i can change only when the dropped prefix attains the same path score."""
    p = cache.p
    Z = cache.z
    S_rel, L_rel, S_thr, L_thr = np.zeros(p), np.zeros(p), np.zeros(p), np.zeros(p)
    n_states = 0

    def ok(k):
        return allowed is None or (int(allowed) >> k) & 1

    def finalize(R_rel, R_thr, G_rel, G_thr):
        if trace is not None:
            trace.append({"omega": omega, "R": R_rel, "G_rel": G_rel, "R_thr": R_thr, "G_thr": G_thr})
        update_path_scores(S_rel, L_rel, R_rel, G_rel)
        update_path_scores(S_thr, L_thr, R_thr, G_thr)

    A0 = [i for i in range(p) if Z[i] > omega]
    N0 = 0
    for i in range(p):
        if not Z[i] > omega:
            N0 |= 1 << i
    if len(A0) == 0:
        return S_rel, L_rel, S_thr, L_thr, n_states
    if len(A0) == 1:
        r = A0[0]
        if ok(r):
            M_r = cache.stats(N0)[r]          # M_{r | C_t \\ {r}} with C_t = N0 u {r}
            g = (M_r - omega) / omega         # N_t = A0 \\ {r} = {} and A_t = {}: boundary case
            update_path_scores(S_rel, L_rel, (r,), (g,))
            update_path_scores(S_thr, L_thr, (r,), (g,))
        return S_rel, L_rel, S_thr, L_thr, n_states

    frontier = [((k,), (k,), N0 | (1 << k), tuple(i for i in A0 if i != k), (), ()) for k in A0 if ok(k)]
    depth_limit = len(A0) if max_depth is None else min(len(A0), max_depth)
    for level in range(1, depth_limit + 1):
        next_frontier = {} if dedup else []
        terminal = False
        for (R_rel, R_thr, C, D, G_rel, G_thr) in frontier:
            n_states += 1
            r = R_rel[-1]
            M_r = cache.stats(C & ~(1 << r))[r]    # candidate statistic M_{r_t | C_t \\ {r_t}}
            if len(D) == 0:                          # terminal: nothing left to explain
                g = (M_r - omega) / omega
                finalize(R_rel, R_thr, G_rel + (g,), G_thr + (g,))
                terminal = True
                continue
            M = cache.stats(C)
            MD = M[list(D)]
            ab_mask = MD > omega
            A_cur = [d for d, a in zip(D, ab_mask) if a]
            N_stats = MD[~ab_mask]
            a_min = float(np.min(MD[ab_mask])) if len(A_cur) else math.inf
            L = min(a_min, float(M_r))
            g_rel, g_thr = _local_scores(L, N_stats, omega)
            G_rel_new = G_rel + (g_rel,)
            G_thr_new = G_thr + (g_thr,)
            if len(A_cur) == 0:                      # terminal: all aberrancy explained
                finalize(R_rel, R_thr, G_rel_new, G_thr_new)
                terminal = True
                continue
            if level == depth_limit:                 # no children beyond the depth cap
                continue
            C_base = C
            for d, a in zip(D, ab_mask):
                if not a:
                    C_base |= 1 << d
            kids = [k for k in A_cur if ok(k)]
            if not dedup:
                for k in kids:
                    next_frontier.append((R_rel + (k,), R_thr + (k,), C_base | (1 << k),
                                          tuple(d for d in A_cur if d != k), G_rel_new, G_thr_new))
            else:
                m_rel, m_thr = min(G_rel_new), min(G_thr_new)
                R_mask = 0
                for x in R_rel:
                    R_mask |= 1 << x
                for k in kids:
                    C_new = C_base | (1 << k)
                    D_new = tuple(d for d in A_cur if d != k)
                    key = (R_mask | (1 << k), C_new, D_new, k)
                    old = next_frontier.get(key)
                    if old is None:
                        next_frontier[key] = [R_rel + (k,), R_thr + (k,), C_new, D_new,
                                              G_rel_new, G_thr_new, m_rel, m_thr]
                    else:
                        if m_rel > old[6]:
                            old[0], old[4], old[6] = R_rel + (k,), G_rel_new, m_rel
                        if m_thr > old[7]:
                            old[1], old[5], old[7] = R_thr + (k,), G_thr_new, m_thr
        if terminal or len(next_frontier) == 0:
            break
        frontier = [tuple(e[:6]) for e in next_frontier.values()] if dedup else next_frontier
    return S_rel, L_rel, S_thr, L_thr, n_states


def proposed_scores(X_obs: np.ndarray, x_int: np.ndarray, Omega: Iterable[float],
                    rng: np.random.Generator | None = None, max_depth: int | None = None,
                    return_info: bool = False, aggregate: str = "max", dedup: bool = False,
                    prescreen: bool = False, keep_trace: bool = False):
    """Path-based scoring algorithm of the paper (Section 5.2); with ``prescreen=True`` the pre-screened version of
    Section 5.3.  Returns (S_rel, S_thr): final scores for the relative-separation local score (G1) and the
    threshold-margin local score (G2).  Both are produced by the same search, since the screening decisions do
    not depend on the local score.  The moments are the sample mean and the sample covariance (divisor n - 1).

    ``max_depth``: the cap K_max on the path length (None = no cap: |A_0|, or |R_greedy(omega)| with pre-screening).
    ``rng``: random keys of the final tie-breaking (only used for equal positive scores with equal L_i).
    ``aggregate``: "max" = Algorithm 3; "sum" = sum of the threshold-specific scores (variant, not in the paper).
    ``dedup``: merge search paths that reach the same state (path scores unchanged; see _search_threshold_loop).
    ``return_info``: also return a dict of search statistics (``keep_trace=True`` adds every terminal path).
    """
    X_obs = np.asarray(X_obs, float)
    n = X_obs.shape[0]
    mu = X_obs.mean(axis=0)
    Sigma = np.cov(X_obs, rowvar=False, ddof=1)
    return proposed_scores_from_moments(mu, Sigma, n, x_int, Omega, rng=rng, max_depth=max_depth,
                                        return_info=return_info, aggregate=aggregate, dedup=dedup,
                                        prescreen=prescreen, keep_trace=keep_trace)


def prescreen_scores(X_obs: np.ndarray, x_int: np.ndarray, Omega: Iterable[float], **kwargs):
    """Section 5.3: ``proposed_scores`` with greedy pre-screening of the candidate root causes."""
    return proposed_scores(X_obs, x_int, Omega, prescreen=True, **kwargs)


def proposed_scores_from_moments(mu, Sigma, n, x_int, Omega, rng=None, max_depth=None, return_info=False,
                                 aggregate="max", dedup=False, prescreen=False, keep_trace=False):
    """``proposed_scores`` run from moments: mean ``mu``, covariance ``Sigma`` and observational sample size ``n``.
    With population moments and a huge ``n`` this is the population algorithm (statistics are then exactly
    zero / nonzero up to floating point error)."""
    if rng is None:
        rng = np.random.default_rng(0)
    mu = np.asarray(mu, float)
    Sigma = np.asarray(Sigma, float)
    x_int = np.asarray(x_int, float).reshape(-1)
    p = len(mu)
    array = p <= _ARRAY_MAX_P                          # array search (search_fast.py), else the per-state loop
    cache = (BatchStatCache if array else ResidualStatCache)(mu, Sigma, x_int, n)
    Z = cache.z
    S_rel, L_rel, S_thr, L_thr = np.zeros(p), np.zeros(p), np.zeros(p), np.zeros(p)
    trace: List[dict] | None = [] if (return_info and keep_trace) else None
    by_omega: Dict[float, dict] = {}
    n_states = 0
    search = _search_threshold_array if array else _search_threshold_loop
    for omega in Omega:
        omega = float(omega)
        allowed, depth, chosen = None, max_depth, None
        if prescreen and np.any(Z > omega):
            chosen = greedy_candidates(cache, omega)
            allowed = 0
            for k in chosen:
                allowed |= 1 << k
            depth = len(chosen) if max_depth is None else min(len(chosen), max_depth)
        Sr_w, Lr_w, St_w, Lt_w, ns = search(cache, omega, max_depth=depth, dedup=dedup, allowed=allowed,
                                             trace=trace)
        n_states += ns
        S_rel, L_rel = combine_threshold_scores(S_rel, L_rel, Sr_w, Lr_w, aggregate)
        S_thr, L_thr = combine_threshold_scores(S_thr, L_thr, St_w, Lt_w, aggregate)
        if return_info:
            by_omega[omega] = {"S_rel": Sr_w, "L_rel": Lr_w, "S_thr": St_w, "L_thr": Lt_w, "n_states": ns,
                               "n_aberrant": int(np.sum(Z > omega)), "greedy": chosen}
    S_rel_tb = tie_break(S_rel, L_rel, rng)
    S_thr_tb = tie_break(S_thr, L_thr, rng)
    S_rel_out = fallback_scores(S_rel_tb, Z)
    S_thr_out = fallback_scores(S_thr_tb, Z)
    if return_info:
        return S_rel_out, S_thr_out, {"n_states": n_states, "n_regressions": cache.n_regressions,
                                      "S_rel_raw": S_rel, "L_rel": L_rel, "S_thr_raw": S_thr, "L_thr": L_thr,
                                      "by_omega": by_omega, "trace": trace, "Z": Z,
                                      "search": "array" if array else "loop"}
    return S_rel_out, S_thr_out


DEFAULT_OMEGA = tuple(np.round(np.arange(1.0, 5.01, 0.5), 2))
