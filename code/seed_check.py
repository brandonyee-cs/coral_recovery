"""Second model seed (random_state 43) for the distance bins of Fig. 3 (audit round 3). Same folds, same settings as gcbd_deep.py section B otherwise."""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import BallTree
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
y = (d.Percent_Bleaching > 0).astype(int).values; X = d[feat]; c = d.Country_Name.values
rad = np.radians(d[["Latitude_Degrees", "Longitude_Degrees"]].values); dist = np.full(len(d), np.nan); p = np.full(len(y), np.nan)
for tr, te in GroupKFold(5).split(X, y, c):
    dist[te] = BallTree(rad[tr], metric="haversine").query(rad[te], k=1)[0][:, 0] * 6371.0
    p[te] = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=1.0, random_state=43, n_jobs=4, verbosity=0).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
bins = [0, 10, 50, 200, 1000, 1e9]; out = {}
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (dist >= lo) & (dist < hi); out[f"{lo}-{hi if hi < 1e9 else 'inf'}km"] = {"n": int(m.sum()), "auc": round(float(roc_auc_score(y[m], p[m])), 4)}
out["pooled_country_held"] = round(float(roc_auc_score(y, p)), 4); print(out); json.dump(out, open("results/seed_check.json", "w"), indent=1)
