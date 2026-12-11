"""Exhibit 2: same XGBoost (original config.yaml values) under four split rules."""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code")
from common import *

rows = load_rows()
X = rows[ROW_COVARIATES]; y = rows.y.values
def model():
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05,
        scale_pos_weight=4.5, random_state=42, n_jobs=4, verbosity=0)

def oof(splits):
    p = np.full(len(y), np.nan)
    for tr, te in splits:
        m = model().fit(X.iloc[tr], y[tr]); p[te] = m.predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(p).any()
    return p

res = {}
# a. random rows, 5-fold, 3 repeats
aucs = []
for r in range(3):
    sp = StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y)
    aucs.append(roc_auc_score(y, oof(sp)))
res["random_rows"] = (float(np.mean(aucs)), float(np.std(aucs)))
# b. group by colony (pointID)
p = oof(GroupKFold(5).split(X, y, rows.pointID)); res["group_pointID"] = roc_auc_score(y, p)
# c. group by site-visit cell
p = oof(GroupKFold(5).split(X, y, rows.cell)); res["group_cell"] = roc_auc_score(y, p)
# d. leave one site out, pooled
p = oof(LeaveOneGroupOut().split(X, y, rows.site_id)); res["leave_site_out"] = roc_auc_score(y, p)
site = rows.site_id.values
lo, hi, k = site_cluster_bootstrap(site, lambda i: roc_auc_score(y[i], p[i]))
res["leave_site_out_ci"] = (lo, hi, k)
per = [roc_auc_score(y[site == s], p[site == s]) for s in np.unique(site) if 0 < y[site == s].mean() < 1]
res["leave_site_out_within_site_mean_auc"] = (float(np.mean(per)), len(per))
# oracle: in-sample cell prevalence (needs no features; ceiling for any cell-constant predictor)
res["oracle_cell_prevalence_auc"] = roc_auc_score(y, rows.groupby("cell").y.transform("mean"))
res["oracle_site_prevalence_auc"] = roc_auc_score(y, rows.groupby("site_id").y.transform("mean"))
res["n_rows"] = len(rows); res["n_cells"] = rows.cell.nunique(); res["n_sites"] = rows.site_id.nunique()
print(json.dumps(res, indent=1))
