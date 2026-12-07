"""Cumulative rank figure and summary table of a simulation run (the output folder of run_simulation.py).

Examples (from the repository root):
  python simulation/make_plots.py --results results/p20 --plots plots --tag p20_SJ2
  python simulation/make_plots.py --results results/p20 --plots plots --figure_only \
      --methods Zscore,Cholesky,SJ,Proposed-rel,Proposed-thr,Prescreen-rel,Prescreen-thr --tag p20

Ranks: 1 = largest score.  Exact ties are broken uniformly at random within the tied group (seeded per setting,
graph, sample and method, so a method's ranks do not depend on the other methods in the file), which leaves the
order between untied variables unchanged.

Outputs
  <plots>/cumulative_rank_<tag>.png : one row of 3 panels per varied factor (K, delta_r, n, s); each panel shows, for
                                      r = 1, ..., p, the fraction of true root causes with rank <= r
  <results>/summary.csv             : per setting and method: mean and median rank of the root causes, fraction of
                                      root causes within the top K, fraction ranked first, exact top-K recovery rate,
                                      mean rank of the worst-ranked root cause, mean runtime
  <results>/ranks.csv               : rank of every true root cause (long format)
A panel whose setting has fewer than nB x m interventional samples in scores.csv says how many it is based on.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))      # <repository>/simulation
ROOT = os.path.dirname(HERE)                            # <repository>
sys.path[:0] = [ROOT, HERE]
from sim_settings import PANELS, settings_grid  # noqa: E402

METHOD_ORDER = ["Zscore", "Cholesky", "SJ", "Proposed-rel", "Proposed-thr", "Prescreen-rel", "Prescreen-thr"]
LABELS = {"Zscore": "Z-score", "Cholesky": "Cholesky", "SJ": "SJ",
          "Proposed-rel": "Proposed (relative)", "Proposed-thr": "Proposed (threshold)",
          "Prescreen-rel": "Pre-screened (relative)", "Prescreen-thr": "Pre-screened (threshold)"}
# Okabe-Ito hues.  A pre-screened method (Section 5.3) shares the hue and marker shape of
# the full method with the same local score (blue = relative, green = threshold) and is drawn dashed with larger
# hollow markers, so that a curve on top of its full counterpart stays visible (a ring around the filled marker).
COLORS = {"Zscore": "#CC79A7", "Cholesky": "#D55E00", "SJ": "#E69F00",
          "Proposed-rel": "#0072B2", "Proposed-thr": "#009E73",
          "Prescreen-rel": "#0072B2", "Prescreen-thr": "#009E73"}
MARKERS = {"Zscore": "o", "Cholesky": "s", "SJ": "^", "Proposed-rel": "D", "Proposed-thr": "v",
           "Prescreen-rel": "D", "Prescreen-thr": "v"}
DASHED = (0, (4.0, 1.8))


def method_style(method: str) -> dict:
    """Keyword arguments of ax.plot for one method.  SJ-thr<t> = SJ with the anomaly-mask threshold t instead of
    the package default 0.1 (``run_simulation.py --sj_extra_thresholds``): dashed, darker orange, plus markers."""
    base = {"linewidth": 1.4, "markersize": 3.5}
    if method.startswith("Prescreen-"):
        return {**base, "label": LABELS[method], "color": COLORS[method], "marker": MARKERS[method],
                "linestyle": DASHED, "markersize": 6.0, "markerfacecolor": "none", "markeredgewidth": 1.0}
    if method in LABELS:
        return {**base, "label": LABELS[method], "color": COLORS[method], "marker": MARKERS[method], "linestyle": "-"}
    if method.startswith("SJ-thr"):
        return {**base, "label": f"SJ (mask threshold {method[6:]})", "color": "#8C5A00", "marker": "P",
                "linestyle": "--"}
    return {**base, "label": method, "color": "black", "marker": "x", "linestyle": ":"}


def order_methods(present) -> list:
    """METHOD_ORDER restricted to the methods present, with the SJ-thr<t> variants inserted after SJ."""
    present = set(present)
    out = []
    for m in METHOD_ORDER:
        if m in present:
            out.append(m)
        if m == "SJ":
            out += sorted((v for v in present if v.startswith("SJ-thr")), key=lambda v: float(v[6:]))
    return out


def ranks_random_ties(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    key = rng.random(len(scores))
    order = np.lexsort((key, -scores))      # primary: score descending, secondary: random
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def _case_rng(seed: int, setting: str, B: int, sample: int, method: str) -> np.random.Generator:
    """Tie-breaking stream of one (setting, graph, sample, method): a method's ranks do not depend on which other
    methods are in scores.csv."""
    return np.random.default_rng([seed, zlib.crc32(setting.encode()), int(B), int(sample), zlib.crc32(method.encode())])


def compute_ranks(scores: pd.DataFrame, seed: int):
    rank_rows, rec_rows = [], []
    scores = scores.sort_values(["setting", "B", "sample", "method", "variable"])
    for (setting, B, sample, method), g in scores.groupby(["setting", "B", "sample", "method"], sort=False):
        sc = g["score"].to_numpy()
        is_rc = g["is_rc"].to_numpy().astype(bool)
        k = int(is_rc.sum())
        r = ranks_random_ties(sc, _case_rng(seed, setting, B, sample, method))
        rc_ranks = r[is_rc]
        for v, rk in zip(g["variable"].to_numpy()[is_rc], rc_ranks):
            rank_rows.append((setting, B, sample, method, int(v), int(rk)))
        rec_rows.append((setting, B, sample, method, bool(np.all(rc_ranks <= k)), int(np.max(rc_ranks))))
    ranks = pd.DataFrame(rank_rows, columns=["setting", "B", "sample", "method", "variable", "rank"])
    recov = pd.DataFrame(rec_rows, columns=["setting", "B", "sample", "method", "exact_topk", "max_rank"])
    return ranks, recov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=str, default=os.path.join(ROOT, "results", "p20"))
    ap.add_argument("--plots", type=str, default=os.path.join(ROOT, "plots"))
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0, help="seed for random tie-breaking")
    ap.add_argument("--counts", action="store_true", help="plot counts instead of fractions")
    ap.add_argument("--methods", type=str, default="auto",
                    help="comma-separated methods to plot; 'auto' = every method in scores.csv, in the standard order")
    ap.add_argument("--figure_only", action="store_true",
                    help="draw the figure only; leave ranks.csv and summary.csv of the results directory untouched")
    args = ap.parse_args()
    tag = args.tag or os.path.basename(os.path.normpath(args.results))

    scores = pd.read_csv(os.path.join(args.results, "scores.csv"))
    methods = order_methods(scores["method"].unique()) if args.methods == "auto" else args.methods.split(",")
    timing = pd.read_csv(os.path.join(args.results, "timing.csv"))
    p = int(scores["variable"].max()) + 1
    cfg_path = os.path.join(args.results, "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    n_expected = None                   # interventional samples per setting in the run (nB x m)
    if "nB" in cfg and "m" in cfg:
        n_graphs = len(range(cfg["nB"])[slice(*(int(v) for v in cfg["graphs"].split(":")))]) if cfg.get("graphs") \
            else cfg["nB"]
        n_expected = n_graphs * cfg["m"]
    n_cases = scores.drop_duplicates(["setting", "B", "sample"]).groupby("setting").size()
    grid = settings_grid(p)
    ranks, recov = compute_ranks(scores, args.seed)
    if not args.figure_only:
        ranks.to_csv(os.path.join(args.results, "ranks.csv"), index=False)

    # ---- summary table -------------------------------------------------------------
    rows = []
    for setting in ranks["setting"].unique():
        k = grid[setting]["k"]
        for method in methods:
            rk = ranks[(ranks.setting == setting) & (ranks.method == method)]["rank"].to_numpy()
            rc = recov[(recov.setting == setting) & (recov.method == method)]
            tm = timing[(timing.setting == setting) & (timing.method == method)]["seconds"]
            rows.append({"setting": setting, "K": k, "method": method, "n_rc": len(rk),
                         "mean_rank": rk.mean(), "median_rank": np.median(rk),
                         "frac_rank_le_K": np.mean(rk <= k), "frac_rank_1": np.mean(rk == 1),
                         "exact_topK_recovery": rc["exact_topk"].mean(),
                         "mean_max_rank": rc["max_rank"].mean(), "mean_seconds": tm.mean()})
    summary = pd.DataFrame(rows)
    if not args.figure_only:
        summary.to_csv(os.path.join(args.results, "summary.csv"), index=False)
        with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
            print(summary.to_string(index=False))

    # ---- cumulative rank figure ----------------------------------------------------
    os.makedirs(args.plots, exist_ok=True)
    nrow, ncol = len(PANELS), 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow))
    x = np.arange(1, p + 1)
    # markers at every rank up to p = 25; beyond, markers that close overlap: keep them at r <= 5 (where the curves
    # rise and r = K lies) and at every 5th rank
    mark = None if p <= 25 else [i for i, r in enumerate(x) if r <= 5 or r % 5 == 0]
    for i, (row_label, panels) in enumerate(PANELS):
        for jcol, (setting, title) in enumerate(panels):
            ax = axes[i, jcol]
            if setting not in set(ranks["setting"]):
                ax.set_visible(False)
                continue
            for method in methods:
                rk = ranks[(ranks.setting == setting) & (ranks.method == method)]["rank"].to_numpy()
                if len(rk) == 0:
                    continue
                cum = np.array([np.sum(rk <= r) for r in x], dtype=float)
                if not args.counts:
                    cum = cum / len(rk)
                ax.plot(x, cum, markevery=mark, **method_style(method))
            ax.set_title(title)
            if n_expected and n_cases.get(setting, 0) < n_expected:     # samples the run did not finish
                ax.text(0.97, 0.04, f"{n_cases[setting]:,} of {n_expected:,}\ninterventional samples",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#4d4d4d")
            ax.set_xticks(x if p <= 12 else x[1::2] if p <= 25 else x[4::5])   # avoid crowded tick labels
            ax.grid(True, linestyle="-", linewidth=0.5, color="#d9d9d9")    # solid: dashed lines are methods
            ax.set_axisbelow(True)
            if not args.counts:
                y_low = min(line.get_ydata()[0] for line in ax.get_lines())
                ax.set_ylim(max(0.0, np.floor((y_low - 0.05) * 10) / 10), 1.02)
            if jcol == 0:
                ax.set_ylabel(row_label)
            if i == nrow - 1:
                ax.set_xlabel("RC rank")
        for jcol in range(len(panels), ncol):      # rows with fewer than 3 panels
            axes[i, jcol].set_visible(False)
    handles = {}
    for ax in axes.ravel():            # first visible panel provides the legend entries
        h, l = ax.get_legend_handles_labels()
        if h:
            handles = dict(zip(l, h))
            break
    labels = [method_style(m)["label"] for m in methods if method_style(m)["label"] in handles]
    family = [lb for lb in labels if lb.startswith(("Proposed", "Pre-screened"))]
    others = [lb for lb in labels if lb not in family]
    if len(labels) <= 5 or not family or not others:
        fig.legend([handles[lb] for lb in labels], labels, loc="lower center", ncol=len(labels), frameon=True,
                   bbox_to_anchor=(0.5, -0.005))
    else:                              # two rows: competitors on top, the proposed methods below
        ncol_leg = max(len(others), len(family))
        blank = matplotlib.lines.Line2D([], [], linestyle="none")
        top = [(handles[lb], lb) for lb in others] + [(blank, "")] * (ncol_leg - len(others))
        bottom = [(handles[lb], lb) for lb in family] + [(blank, "")] * (ncol_leg - len(family))
        entries = [e for pair in zip(top, bottom) for e in pair]      # legend columns are filled top to bottom
        fig.legend([e[0] for e in entries], [e[1] for e in entries], loc="lower center", ncol=ncol_leg,
                   frameon=True, bbox_to_anchor=(0.5, -0.03))
    ylab = "cumulative count of root causes" if args.counts else "fraction of root causes with rank $\\leq r$"
    fig.supylabel(ylab, x=0.005)
    fig.tight_layout(rect=(0.02, 0.04, 1, 1))
    fig.savefig(os.path.join(args.plots, f"cumulative_rank_{tag}.png"), dpi=200, bbox_inches="tight")
    print("figure ->", os.path.join(args.plots, f"cumulative_rank_{tag}.png"))


if __name__ == "__main__":
    main()
