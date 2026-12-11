"""Within-site paired comparison of boosted and logistic losses (audit round 3). Seed 0 predictions as in bay_extra.py; site bootstrap (500) over per-site AUCs."""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "code"); from common import load_rows, ROW_COVARIATES, SEED
xg = lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=4.5, random_state=42, n_jobs=4, verbosity=0)
lr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000))
r = load_rows(); X = r[ROW_COVARIATES].reset_index(drop=True); y = r.y.values; site = r.site_id.values
def oof(mk, sp):
    p = np.full(len(y), np.nan)
    for tr, te in sp: p[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return p
P = {k: (oof(m, StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)), oof(m, LeaveOneGroupOut().split(X, y, site))) for k, m in [("boosted", xg), ("logistic", lr)]}
sites = [s for s in np.unique(site) if 0 < y[site == s].mean() < 1]
A = {k: np.array([[roc_auc_score(y[site == s], P[k][j][site == s]) for s in sites] for j in (0, 1)]) for k in P}   # [random, loso] x sites
loss = {k: A[k][0] - A[k][1] for k in A}; ld = loss["boosted"] - loss["logistic"]; hd = A["boosted"][1] - A["logistic"][1]
rg = np.random.default_rng(0); n = len(sites); idx = [rg.integers(0, n, n) for _ in range(500)]
ci = lambda v: [round(float(np.percentile([v[i].mean() for i in idx], q)), 4) for q in (2.5, 97.5)]
out = {"sites": n, "within_loss_boosted": round(float(loss["boosted"].mean()), 4), "within_loss_logistic": round(float(loss["logistic"].mean()), 4),
       "within_loss_difference": {"est": round(float(ld.mean()), 4), "ci": ci(ld)}, "within_heldout_difference_boosted_minus_logistic": {"est": round(float(hd.mean()), 4), "ci": ci(hd)}}
print(out); json.dump(out, open("results/bay_within_paired.json", "w"), indent=1)
