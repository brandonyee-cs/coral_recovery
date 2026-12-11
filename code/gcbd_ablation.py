"""Which covariate groups carry the country-held-out score? Fixed before running. Same label, XGBoost (100 trees), GroupKFold(5) by country.
Groups: thermal (all TSA/SSTA/Temperature columns), site (Distance_to_Shore, exposure_code, Turbidity, Cyclone_Frequency, Windspeed),
depth (Depth_m), time (Date_Year, Date_Month), coords (Latitude_Degrees, Longitude_Degrees). Report pooled AUC dropping each group and using only each group.
"""
import numpy as np, pandas as pd, xgboost as xgb, json
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"])
d = d.dropna(subset=["Percent_Bleaching"]).reset_index(drop=True); d["y"] = (d.Percent_Bleaching > 0).astype(int)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name",
        "Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Bleaching_Comments","y","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
G = {"coords": ["Latitude_Degrees", "Longitude_Degrees"], "depth": ["Depth_m"], "time": ["Date_Year", "Date_Month"],
     "site": ["Distance_to_Shore", "exposure_code", "Turbidity", "Cyclone_Frequency", "Windspeed"]}
G["thermal"] = [c for c in feat if c.startswith(("TSA", "SSTA", "Temperature", "ClimSST"))]
assigned = set(sum(G.values(), [])); G["other"] = [c for c in feat if c not in assigned]
print({k: len(v) for k, v in G.items()}, flush=True)
y = d.y.values
def auc(cols):
    p = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(d, y, d.Country_Name):
        m = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5,
            min_child_weight=5, gamma=0.05, random_state=42, n_jobs=4, verbosity=0).fit(d.loc[tr, cols], y[tr])
        p[te] = m.predict_proba(d.loc[te, cols])[:, 1]
    return round(float(roc_auc_score(y, p)), 4)
out = {"all": auc(feat)}; print("all", out["all"], flush=True)
for g, cols in G.items():
    if not cols:
        continue  # the 'other' group is empty for this covariate set; nothing to drop or keep
    out[f"drop_{g}"] = auc([c for c in feat if c not in cols]); out[f"only_{g}"] = auc(cols); print(g, out[f"drop_{g}"], out[f"only_{g}"], flush=True)
json.dump(out, open("results/gcbd_ablation.json", "w"), indent=1)
