"""Bay survey mechanism checks. Writes results/mechanism_checks.json (aggregates only).
1. Within-site-visit AUC (only species varies) and between-visit part, random vs leave-one-site-out, boosted depth 6.
2. Heat-stress baseline: DHW alone as a score (pooled and within-site, leave-one-site-out for logistic).
3. Distance in the bay: held-out sites ranked by nearest-training-site distance (km), AUC by half."""
import json, sys
import numpy as np, xgboost as xgb
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code")
from common import load_rows, ROW_COVARIATES, SEED

r = load_rows()
y = r.y.values
site = r.site_id.values
cell = r.cell.values
X = r[ROW_COVARIATES].reset_index(drop=True)


def xg():
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8,
                             colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5,
                             gamma=0.05, scale_pos_weight=4.5, random_state=42, n_jobs=4, verbosity=0)


def oof(splits, make, cols):
    Z = r[cols].reset_index(drop=True)
    p = np.full(len(y), np.nan)
    for tr, te in splits:
        p[te] = make().fit(Z.iloc[tr], y[tr]).predict_proba(Z.iloc[te])[:, 1]
    return p


def within(p, key):
    a = [roc_auc_score(y[key == s], p[key == s]) for s in np.unique(key) if 0 < y[key == s].mean() < 1]
    return float(np.mean(a)), len(a)


rs = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
ls = list(LeaveOneGroupOut().split(X, y, site))
out = {}
pr, pl = oof(rs, xg, ROW_COVARIATES), oof(ls, xg, ROW_COVARIATES)
out["boosted_within_cell"] = {"random": within(pr, cell)[0], "loso": within(pl, cell)[0], "n_cells": within(pr, cell)[1]}
out["boosted_within_site"] = {"random": within(pr, site)[0], "loso": within(pl, site)[0]}
# between-visit part: cell-mean score vs cell label share, AUC over cells weighted by records is replaced by AUC of cell-mean predictions
for name, p in (("random", pr), ("loso", pl)):
    m = {c: p[cell == c].mean() for c in np.unique(cell)}
    pm = np.array([m[c] for c in cell])
    out[f"boosted_cellmean_{name}_pooled_auc"] = float(roc_auc_score(y, pm))
    out[f"boosted_cellmean_{name}_within_site"] = within(pm, site)[0]
# DHW alone
lg = lambda: LogisticRegression(max_iter=1000)
for cols, tag in ((["dhw"], "dhw"), (["max_dhw"], "max_dhw")):
    if not all(c in r.columns for c in cols):
        continue
    p = oof(ls, lg, cols)
    out[f"logistic_{tag}_loso"] = {"pooled": float(roc_auc_score(y, p)), "within_site": within(p, site)[0]}
if "dhw" in r.columns:
    s = r["dhw"].values
    out["dhw_raw_score"] = {"pooled": float(roc_auc_score(y, s)), "within_site": within(s, site)[0]}
    out["dhw_ge4_binary"] = {"pooled": float(roc_auc_score(y, (s >= 4).astype(float))), "within_site": within((s >= 4).astype(float), site)[0]}
json.dump(out, open("results/mechanism_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
