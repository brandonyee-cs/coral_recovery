"""Final-round extras (audit round 3). Seed 0.
 a bay_regularised: boosted with min_child_weight 300, and depth 2 with 50 trees: random and leave-one-site-out pooled AUC and within-site AUC (mean over sites with both classes)
 b program_paired: global database, countries held out: boosted (all 42) minus program-only logistic, pooled AUC difference with a country-clustered bootstrap (500) on fixed predictions
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "code"); from common import load_rows, ROW_COVARIATES, SEED, site_cluster_bootstrap
out = {}
r = load_rows(); X = r[ROW_COVARIATES].reset_index(drop=True); y = r.y.values; site = r.site_id.values
def xg(**kw):
    base = dict(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=4.5, random_state=42, n_jobs=4, verbosity=0); base.update(kw)
    return lambda: xgb.XGBClassifier(**base)
def oof(mk, X, y, sp):
    p = np.full(len(y), np.nan)
    for tr, te in sp: p[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(p).any(); return p
def within(p):
    v = [roc_auc_score(y[site == s], p[site == s]) for s in np.unique(site) if 0 < y[site == s].mean() < 1]; return round(float(np.mean(v)), 4)
for nm, kw in [("min_child_weight_300", dict(min_child_weight=300)), ("depth2_50trees", dict(max_depth=2, n_estimators=50))]:
    pr = oof(xg(**kw), X, y, StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)); pl = oof(xg(**kw), X, y, LeaveOneGroupOut().split(X, y, site))
    out[nm] = {"random": round(float(roc_auc_score(y, pr)), 4), "loso": round(float(roc_auc_score(y, pl)), 4), "within_random": within(pr), "within_loso": within(pl)}; print(nm, out[nm], flush=True)
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
yg = (d.Percent_Bleaching > 0).astype(int).values; ctry = d.Country_Name.values; Xg = d[feat]; prog = pd.get_dummies(d.Data_Source).astype(float)
pb = oof(xg(scale_pos_weight=1.0), Xg, yg, GroupKFold(5).split(Xg, yg, ctry))
pp = np.full(len(yg), np.nan)
for tr, te in GroupKFold(5).split(prog, yg, ctry): pp[te] = LogisticRegression(max_iter=3000).fit(prog.iloc[tr], yg[tr]).predict_proba(prog.iloc[te])[:, 1]
f = lambda i: roc_auc_score(yg[i], pb[i]) - roc_auc_score(yg[i], pp[i])
lo, hi, _ = site_cluster_bootstrap(ctry, f); out["program_paired"] = {"boosted": round(float(roc_auc_score(yg, pb)), 4), "program_only": round(float(roc_auc_score(yg, pp)), 4), "difference": round(float(f(np.arange(len(yg)))), 4), "ci": [round(lo, 4), round(hi, 4)]}
print(out["program_paired"]); json.dump(out, open("results/final_extras.json", "w"), indent=1)
