"""Evaluation helpers (DRAFT: belongs in eval/ and should be frozen by the owner).

Design fixed before any model is fit:
  label     y = 1 if status >= 2 (the binarisation used by the original pipeline)
  site      taken from the pointID suffix (the `site` column is corrupted by date parsing)
  cell      site x visit; every covariate except species is constant within a cell
  min cell  cells with fewer than MIN_CELL_N rows are dropped from the cell-level tasks
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA = "data/bleaching.csv"
MIN_CELL_N = 30
SEED = 20261210

CELL_COVARIATES = [
    "dhw", "mean_dhw", "max_dhw", "depth_m", "lat", "lon",
    "coral_length_cm_mean", "coral_width_cm_mean",
    "coral_health_initial_mean", "coral_health_t1_mean", "coral_health_t2_mean",
    "time", "region", "block",
]
ROW_COVARIATES = CELL_COVARIATES + ["species_code"]


def load_rows():
    d = pd.read_csv(DATA, low_memory=False)
    t = d.pointID.str.rsplit("_", n=3, expand=True)
    d["site_id"] = t[2] + "_" + t[3]
    d = d.dropna(subset=["status"]).copy()
    d["y"] = (d.status >= 2).astype(int)
    d["cell"] = d.site_id + "|" + d.time.astype(int).astype(str)
    d["species_code"] = d["sub"].astype("category").cat.codes
    for c in CELL_COVARIATES:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.reset_index(drop=True)


def load_cells(rows):
    agg = {k: (k, "first") for k in CELL_COVARIATES if k != "time"}
    c = rows.groupby("cell").agg(
        site_id=("site_id", "first"), time=("time", "first"), n=("y", "size"),
        prev=("y", "mean"), mean_status=("status", "mean"),
        share_mcap=("sub", lambda s: (s == "Montipora capitata").mean()), **agg,
    ).reset_index()
    return c


def site_cluster_bootstrap(site, stat_fn, n_boot=500, seed=SEED):
    """stat_fn(index_array) -> float on rows of resampled sites; returns a 95% percentile interval."""
    rng = np.random.default_rng(seed)
    sites = np.unique(site)
    by = {s: np.flatnonzero(site == s) for s in sites}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(sites, size=len(sites), replace=True)
        idx = np.concatenate([by[s] for s in pick])
        out.append(stat_fn(idx))
    out = np.array(out)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), len(out)


def skill(y, p, p_base):
    """1 - MSE(model)/MSE(baseline); positive means better than the training-mean baseline."""
    return 1.0 - np.mean((y - p) ** 2) / np.mean((y - p_base) ** 2)
