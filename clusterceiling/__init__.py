"""clusterceiling: model-free checks for random-split evaluation on clustered data.

Given a binary label y, a cluster id, and a covariate table X:
  loo_ceiling(y, groups)            AUC of the leave-one-out cluster share (the recall bound)
  constant_share(X, groups)         share of covariate columns that are constant within every cluster
  distinct_profile_share(X, groups) distinct covariate rows divided by rows
  split_gap(X, y, groups, make_model, n_splits=5, seed=0)
                                    pooled out-of-fold AUC under random folds and under cluster-held-out folds
  report(...)                       one dict with all of the above plus the gap
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, GroupKFold

__all__ = ["loo_ceiling", "profile_ids", "constant_share", "distinct_profile_share", "split_gap", "report"]


def _check_groups(groups):
    g = pd.Series(np.asarray(groups))
    if g.isna().any():
        raise ValueError("group ids contain missing values")
    return g


def loo_ceiling(y, groups):
    """AUC of the leave-one-out cluster share. Records in singleton clusters get the overall prevalence.
    Under random labels the value is near 0.5 only when there are many clusters; with a few very large clusters it falls below 0.5."""
    y = np.asarray(y, dtype=float); g = _check_groups(groups)
    if len(np.unique(y)) < 2:
        raise ValueError("labels have a single class")
    n = g.map(g.value_counts()).to_numpy(dtype=float)
    tot = pd.Series(y).groupby(g.to_numpy()).transform("sum").to_numpy()
    prev = y.mean()
    s = np.where(n > 1, (tot - y) / np.maximum(n - 1, 1), prev)
    return float(roc_auc_score(y, s))


def profile_ids(X):
    """Integer id of each distinct covariate row (records with identical covariates share an id)."""
    X = pd.DataFrame(X)
    return X.groupby(list(X.columns), dropna=False, sort=False).ngroup().to_numpy()


def constant_share(X, groups):
    X = pd.DataFrame(X); g = _check_groups(groups).to_numpy()
    nun = X.groupby(g).nunique(dropna=False)
    return float((nun.max(axis=0) <= 1).mean())


def distinct_profile_share(X, groups=None):
    X = pd.DataFrame(X)
    return float(X.drop_duplicates().shape[0] / len(X))


def split_gap(X, y, groups, make_model, n_splits=5, seed=0):
    X = pd.DataFrame(X).reset_index(drop=True); y = np.asarray(y); g = np.asarray(groups)
    def oof(splits):
        p = np.full(len(y), np.nan)
        for tr, te in splits:
            if len(np.unique(y[tr])) < 2:
                raise ValueError("a training fold has a single class")
            p[te] = make_model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        if np.isnan(p).any():
            raise AssertionError("missing predictions")
        return float(roc_auc_score(y, p))
    r = oof(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y))
    h = oof(GroupKFold(n_splits).split(X, y, g))
    return {"random_auc": r, "grouped_auc": h, "gap": r - h}


def report(X, y, groups, make_model, **kw):
    out = {"n": int(len(y)), "clusters": int(pd.Series(np.asarray(groups)).nunique()),
           "records_per_cluster": float(len(y) / pd.Series(np.asarray(groups)).nunique()),
           "constant_share": constant_share(X, groups), "distinct_profile_share": distinct_profile_share(X),
           "loo_ceiling": loo_ceiling(y, groups)}
    pid = profile_ids(X); out["profile_loo_ceiling"] = loo_ceiling(y, pid)
    sizes = pd.Series(pid).map(pd.Series(pid).value_counts()); out["share_in_profiles_ge10"] = float((sizes >= 10).mean())
    out.update(split_gap(X, y, groups, make_model, **kw))
    out["random_minus_ceiling"] = out["random_auc"] - out["loo_ceiling"]
    return out
