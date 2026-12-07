"""Run the simulation of Section 7 of the paper: every method on every interventional sample of the design.

Examples (from the repository root):
  python simulation/run_simulation.py --p 20 --n_jobs 4 --out results/p20                    # the p = 20 run
  python simulation/run_simulation.py --p 20 --settings base --graphs 0:2 --out results/test  # a quick test

One task = one random SEM (graph b of a setting).  Its data are generated from the seed
seed * 1000003 + position * 1009 + b (``sim_settings.graph_seed``; position = place of the setting in the design),
and every method runs on each of its m interventional samples j.  The methods' own randomness (the random orderings
of the Cholesky method, the random tie-breaking of the proposed scores) uses the seed (graph seed) * 1000 + j, and
[(graph seed) * 1000 + j, 1] for the pre-screened version.  Each finished graph is written to <out>/parts/;
rerunning the same command skips the finished graphs (resume after an interruption).  At the end the parts are
collected into
  <out>/scores.csv   one row per setting, graph B, sample, method and variable: the score and is_rc (true root cause)
  <out>/timing.csv   seconds per setting, graph, sample and method (the two scores of Proposed, and of Pre-screened,
                     come from one search and both get its time)
  <out>/config.json  run parameters and package versions

Methods (--methods, comma-separated groups; default all):
  zscore    -> Zscore
  cholesky  -> Cholesky (permutation-Cholesky method of Li et al. 2024)
  sj        -> SJ (Schkoda & Janzing 2025) and SJ-thr<t> (anomaly-mask threshold t instead of the default 0.1) for
               every value t of --sj_extra_thresholds
  proposed  -> Proposed-rel / Proposed-thr   (Section 5.2: relative-separation and threshold-margin local scores)
  prescreen -> Prescreen-rel / Prescreen-thr (Section 5.3: greedy pre-screened version)

Cost at p = 20 (all methods, 9 settings x 100 graphs x 10 samples): about 1 core-hour.  Most samples take well under
a second, but the full search (Proposed) of a few samples takes minutes (the slowest about 6 minutes) and up to about
9 GB of memory, so choose --n_jobs with the memory of the machine in mind.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))      # <repository>/simulation
ROOT = os.path.dirname(HERE)                            # <repository>
sys.path[:0] = [ROOT, HERE]
from rcd import cholesky_scores, proposed_scores, sj_scores, zscore_scores  # noqa: E402
from sim_settings import graph_seed, make_graph_data, settings_grid  # noqa: E402

GROUPS = ("zscore", "cholesky", "sj", "proposed", "prescreen")
PART_COLS = ["setting", "B", "sample", "method", "variable", "score", "is_rc", "seconds"]


def method_list(groups, sj_extra) -> list:
    """Method names in output order."""
    out = []
    if "zscore" in groups:
        out.append("Zscore")
    if "cholesky" in groups:
        out.append("Cholesky")
    if "sj" in groups:
        out += ["SJ"] + [f"SJ-thr{t:g}" for t in sj_extra]
    if "proposed" in groups:
        out += ["Proposed-rel", "Proposed-thr"]
    if "prescreen" in groups:
        out += ["Prescreen-rel", "Prescreen-thr"]
    return out


def _timed(f):
    t0 = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t0


def run_graph(name: str, position: int, b: int, cfg: dict) -> pd.DataFrame:
    """All methods on the m interventional samples of graph b of setting ``name``: one row per sample, method and
    variable (columns PART_COLS)."""
    st = cfg["grid"][name]
    seed_b = graph_seed(cfg["seed"], position, b)
    _, X_obs, X_int, targets = make_graph_data(st, seed_b, cfg["m"])
    p, groups, Omega, kw = st["p"], cfg["groups"], tuple(cfg["Omega"]), cfg["proposed_kw"]
    rows = []
    for j in range(cfg["m"]):
        x = X_int[j]
        sub_seed = seed_b * 1000 + j
        scores, secs = {}, {}
        if "zscore" in groups:
            scores["Zscore"], secs["Zscore"] = _timed(lambda: zscore_scores(X_obs, x))
        if "cholesky" in groups:
            scores["Cholesky"], secs["Cholesky"] = _timed(
                lambda: cholesky_scores(X_obs, x, nshuffles=cfg["nshuffles"], seed=sub_seed))
        if "sj" in groups:
            scores["SJ"], secs["SJ"] = _timed(lambda: sj_scores(X_obs, x))
            for t in cfg["sj_extra"]:
                scores[f"SJ-thr{t:g}"], secs[f"SJ-thr{t:g}"] = _timed(
                    lambda: sj_scores(X_obs, x, anomaly_threshold=t))
        if "proposed" in groups:            # full search (Section 5.2), both local scores
            (S_rel, S_thr), dt = _timed(
                lambda: proposed_scores(X_obs, x, Omega, rng=np.random.default_rng(sub_seed), **kw))
            scores["Proposed-rel"], scores["Proposed-thr"] = S_rel, S_thr
            secs["Proposed-rel"] = secs["Proposed-thr"] = dt
        if "prescreen" in groups:           # greedy pre-screened search (Section 5.3)
            (S_rel, S_thr), dt = _timed(
                lambda: proposed_scores(X_obs, x, Omega, rng=np.random.default_rng([sub_seed, 1]), prescreen=True,
                                        **kw))
            scores["Prescreen-rel"], scores["Prescreen-thr"] = S_rel, S_thr
            secs["Prescreen-rel"] = secs["Prescreen-thr"] = dt
        is_rc = np.zeros(p, dtype=bool)
        is_rc[targets[j]] = True
        for meth in cfg["methods"]:
            for v in range(p):
                rows.append((name, b, j, meth, v, float(scores[meth][v]), bool(is_rc[v]), secs[meth]))
    return pd.DataFrame(rows, columns=PART_COLS)


def part_path(out: str, name: str, b: int) -> str:
    return os.path.join(out, "parts", f"{name}_B{b:03d}.csv")


def run_and_save(name: str, position: int, b: int, cfg: dict, out: str):
    t0 = time.perf_counter()
    df = run_graph(name, position, b, cfg)
    path = part_path(out, name, b)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)                    # a part file is either complete or absent
    return name, b, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=int, default=20, help="number of variables")
    ap.add_argument("--nB", type=int, default=100, help="random SEMs (graphs) per setting")
    ap.add_argument("--m", type=int, default=10, help="interventional samples per SEM")
    ap.add_argument("--settings", default="all", help="comma-separated subset of the settings (default all)")
    ap.add_argument("--graphs", default=None,
                    help="optional range a:b of graph indices (python slice of range(nB)), e.g. 0:5 for a test")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--methods", default=",".join(GROUPS), help="comma-separated method groups: " + ",".join(GROUPS))
    ap.add_argument("--omega", default="2,2.5,3,3.5,4,4.5,5", help="threshold grid Omega of the proposed methods")
    ap.add_argument("--max_depth", type=int, default=10, help="K_max, the cap on the length of a search path (0 = none)")
    ap.add_argument("--nshuffles", type=int, default=10, help="random orderings per threshold of the Cholesky method")
    ap.add_argument("--sj_extra_thresholds", default="2",
                    help="anomaly-mask thresholds of additional SJ variants, comma-separated ('' for none)")
    ap.add_argument("--n_jobs", type=int, default=1, help="worker processes (-1 = all cores)")
    ap.add_argument("--out", default=None, help="output folder (default results/p<p>)")
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, "results", f"p{args.p}")

    grid = settings_grid(args.p)
    positions = {name: i for i, name in enumerate(grid)}
    names = list(grid) if args.settings == "all" else args.settings.split(",")
    unknown = [nm for nm in names if nm not in grid]
    if unknown:
        raise SystemExit(f"unknown settings {unknown}; settings: {list(grid)}")
    graphs = range(args.nB) if args.graphs is None else range(args.nB)[slice(*(int(v) for v in args.graphs.split(":")))]
    groups = tuple(g for g in args.methods.split(",") if g)
    if set(groups) - set(GROUPS):
        raise SystemExit(f"unknown method groups {sorted(set(groups) - set(GROUPS))}; choose from {GROUPS}")
    Omega = tuple(float(w) for w in args.omega.split(","))
    sj_extra = tuple(float(v) for v in args.sj_extra_thresholds.split(",") if v.strip())
    methods = method_list(groups, sj_extra)
    cfg = {"grid": grid, "seed": args.seed, "m": args.m, "Omega": Omega, "nshuffles": args.nshuffles,
           "sj_extra": sj_extra, "groups": groups, "methods": methods,
           "proposed_kw": {"max_depth": args.max_depth if args.max_depth > 0 else None, "dedup": True}}

    # parameters of the run; a results folder holds one run, so resuming with other parameters is refused
    run = {"p": args.p, "nB": args.nB, "m": args.m, "seed": args.seed, "Omega": list(Omega),
           "max_depth": args.max_depth, "dedup": True, "nshuffles": args.nshuffles,
           "sj_extra_thresholds": list(sj_extra), "methods": methods}
    os.makedirs(os.path.join(out, "parts"), exist_ok=True)
    run_path = os.path.join(out, "parts", "run.json")
    if os.path.exists(run_path):
        if json.load(open(run_path)) != run:
            raise SystemExit(f"{out} holds a run with other parameters ({run_path}); choose another --out")
    else:
        json.dump(run, open(run_path, "w"), indent=2)

    tasks = [(nm, positions[nm], b) for nm in names for b in graphs]
    tasks.sort(key=lambda t: (-grid[t[0]]["k"], -grid[t[0]]["s"]))  # likely slowest settings first (stable sort)
    todo = [t for t in tasks if not os.path.exists(part_path(out, t[0], t[2]))]
    n_jobs = args.n_jobs if args.n_jobs > 0 else os.cpu_count()
    print(f"{len(tasks)} graphs x {args.m} interventional samples, p = {args.p}, methods {methods}; "
          f"{len(tasks) - len(todo)} graphs already done, {len(todo)} to run on {n_jobs} worker(s) -> {out}",
          flush=True)
    t0 = last = time.time()
    for i, (name, b, sec) in enumerate(Parallel(n_jobs=n_jobs, return_as="generator_unordered", batch_size=1)(
            delayed(run_and_save)(nm, pos, b, cfg, out) for nm, pos, b in todo), start=1):
        if time.time() - last > 30 or i == len(todo):
            print(f"  {i}/{len(todo)} graphs done, {time.time() - t0:.0f} s elapsed (last: {name} graph {b}, "
                  f"{sec:.1f} s)", flush=True)
            last = time.time()

    # collect the parts of this run into scores.csv and timing.csv
    parts = [pd.read_csv(part_path(out, nm, b), float_precision="round_trip") for nm, _, b in tasks]
    df = pd.concat(parts, ignore_index=True).sort_values(["setting", "B", "sample", "method", "variable"],
                                                         kind="stable")
    df.drop(columns="seconds").to_csv(os.path.join(out, "scores.csv"), index=False)
    df.drop_duplicates(["setting", "B", "sample", "method"])[["setting", "B", "sample", "method", "seconds"]].to_csv(
        os.path.join(out, "timing.csv"), index=False)
    import joblib, scipy, sklearn  # noqa: E401  (versions for the record)
    conf = {**run, "settings": {nm: grid[nm] for nm in names}, "positions": {nm: positions[nm] for nm in names},
            "graphs": args.graphs, "groups": list(groups), "n_cases": len(tasks) * args.m,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                         "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
            "platform": platform.platform(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(conf, f, indent=2)
    print(f"done in {time.time() - t0:.0f} s: {len(tasks) * args.m} interventional samples -> "
          f"{os.path.join(out, 'scores.csv')}, timing.csv, config.json", flush=True)


if __name__ == "__main__":
    main()
