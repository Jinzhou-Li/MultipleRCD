"""rcd: root cause discovery from one interventional sample.

The proposed methods of the paper: the path-based scoring algorithm of Section 5.2
(with its tie-breaking rule and the fallback scores) and its greedy pre-screened version of Section 5.3, and the three
competitors used in the simulations.  Every method takes n observational samples ``X_obs`` (n x p array) and one
interventional sample ``x_int`` (length-p array) and returns scores of length p (larger = more likely to be a root
cause).

    import sys; sys.path.insert(0, "<path containing the rcd folder>")
    from rcd import proposed_scores, prescreen_scores, zscore_scores, cholesky_scores, sj_scores, DEFAULT_OMEGA
    S_rel, S_thr = proposed_scores(X_obs, x_int, DEFAULT_OMEGA)    # relative-separation and threshold-margin scores
    P_rel, P_thr = prescreen_scores(X_obs, x_int, DEFAULT_OMEGA)   # Section 5.3 (greedy pre-screening)

See the README for the options of the methods.
"""
from .methods import (DEFAULT_OMEGA, ResidualStatCache, cholesky_scores, combine_threshold_scores, fallback_scores,
                      greedy_candidates, prescreen_scores, proposed_scores, proposed_scores_from_moments, sj_scores,
                      tie_break, update_path_scores, zscore_scores)

__all__ = ["DEFAULT_OMEGA", "ResidualStatCache", "cholesky_scores", "combine_threshold_scores", "fallback_scores",
           "greedy_candidates", "prescreen_scores", "proposed_scores", "proposed_scores_from_moments", "sj_scores",
           "tie_break", "update_path_scores", "zscore_scores"]
