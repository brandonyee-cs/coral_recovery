"""Boosted trees on degree heating weeks alone, global database, random vs country-held (audit round 3). Seed 0, 200 trees."""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code"); from common import SEED
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
y = (d.Percent_Bleaching > 0).astype(int).values; c = d.Country_Name.values
mk = lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, random_state=42, n_jobs=4, verbosity=0)
out = {}
for nm, cols in [("boosted_dhw_only", ["TSA_DHW"])]:
    X = d[cols]; o = {}
    for rule, sp in [("random", StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)), ("country", GroupKFold(5).split(X, y, c))]:
        p = np.full(len(y), np.nan)
        for tr, te in sp: p[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        o[rule] = round(float(roc_auc_score(y, p)), 4)
    out[nm] = o; print(nm, o, flush=True)
json.dump(out, open("results/dhw_boosted.json", "w"))
