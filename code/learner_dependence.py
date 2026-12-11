"""Bay: how much of the random vs held-out gap depends on the learner? Fixed before running (audit round 1).
 learners   logistic regression (median impute, standardise, C=1); XGBoost depth 1, 2, 3, 6 (200 trees, lr 0.08, class weight 4.5)
 rules      random 5-fold (3 seeds, mean) and leave-one-site-out (30 folds, one seed)
 extra      for the depth-6 booster, AUC of the leave-one-site-out predictions within each species
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "code"); from common import load_rows, ROW_COVARIATES, SEED
r = load_rows(); X = r[ROW_COVARIATES].reset_index(drop=True); y = r.y.values; site = r.site_id.values
def xg(depth, s): return lambda: xgb.XGBClassifier(n_estimators=200, max_depth=depth, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=4.5, random_state=42 + s, n_jobs=4, verbosity=0)
lr = lambda s: (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)))
def oof(mk, sp):
    p = np.full(len(y), np.nan)
    for tr, te in sp: p[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(p).any(); return p
out = {}
for name, f in [("logistic", lr), ("xgb_depth1", lambda s: xg(1, s)), ("xgb_depth2", lambda s: xg(2, s)), ("xgb_depth3", lambda s: xg(3, s)), ("xgb_depth6", lambda s: xg(6, s))]:
    rnd = [roc_auc_score(y, oof(f(s), StratifiedKFold(5, shuffle=True, random_state=SEED + s).split(X, y))) for s in range(3)]
    p = oof(f(0), LeaveOneGroupOut().split(X, y, site)); loso = roc_auc_score(y, p)
    out[name] = {"random": round(float(np.mean(rnd)), 4), "random_sd": round(float(np.std(rnd)), 4), "loso": round(float(loso), 4), "gap": round(float(np.mean(rnd) - loso), 4)}
    if name == "xgb_depth6":
        out["xgb_depth6_by_species_loso"] = {sp: round(float(roc_auc_score(y[(r["sub"] == sp).values], p[(r["sub"] == sp).values])), 4) for sp in ["Porites compressa", "Montipora capitata"]}
    print(name, out[name], flush=True)
print(out.get("xgb_depth6_by_species_loso"))
json.dump(out, open("results/learner_dependence.json", "w"), indent=1)
