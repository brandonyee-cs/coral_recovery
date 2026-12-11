"""Bay survey: hold out whole visits versus whole sites (same learner and covariates as final_table).
Writes results/visit_holdout.json. Uses the private bay file locally; reports aggregates only."""
import json, sys
import numpy as np, xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code")
from common import load_rows, ROW_COVARIATES

r = load_rows()
y = r.y.values
site = r.site_id.values
vis = r.time.values
X = r[ROW_COVARIATES].reset_index(drop=True)


def xg():
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8,
                             colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5,
                             gamma=0.05, scale_pos_weight=4.5, random_state=42, n_jobs=4, verbosity=0)


def oof(groups):
    p = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        p[te] = xg().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return p


def within(p, key):
    a = [roc_auc_score(y[key == s], p[key == s]) for s in np.unique(key) if 0 < y[key == s].mean() < 1]
    return float(np.mean(a)), len(a)


out = {}
for name, g in (("site", site), ("visit", vis)):
    p = oof(g)
    w, n = within(p, site)
    out[name] = {"pooled": float(roc_auc_score(y, p)), "within_site": w, "n_sites": n}
json.dump(out, open("results/visit_holdout.json", "w"), indent=1)
print(out)
