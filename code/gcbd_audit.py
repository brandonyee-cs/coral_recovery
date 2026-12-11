"""Second dataset: global coral-bleaching database (public). Same diagnostic as the Kaneohe file.
Fixed before fitting:
  label   y = 1 if Percent_Bleaching > 0 (rows with missing Percent_Bleaching dropped)
  model   XGBoost, original config.yaml values except scale_pos_weight 4.5 -> 1.0 (prevalence is not 18%)
  splits  5-fold grouped by: none (random, 3 repeats), Site_ID, 2-degree lat/lon block, Country, Year
  ci      country-clustered bootstrap, 500 draws
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code")
from common import SEED, site_cluster_bootstrap

d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"])
d = d.dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["y"] = (d.Percent_Bleaching > 0).astype(int)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
d["block"] = (np.floor(d.Latitude_Degrees / 2).astype(int).astype(str) + "_" + np.floor(d.Longitude_Degrees / 2).astype(int).astype(str))
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name",
        "City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments",
        "Sample_Comments","Bleaching_Comments","y","block","Date_Day"}
feat_all = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
coords = ["Latitude_Degrees", "Longitude_Degrees"]
sets = {"all": feat_all, "no_coords": [c for c in feat_all if c not in coords]}
y = d.y.values
def model():
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=1.0, random_state=42, n_jobs=4, verbosity=0)
def oof(X, splits):
    p = np.full(len(y), np.nan)
    for tr, te in splits:
        p[te] = model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(p).any(); return p
res = {"n": len(d), "prevalence": float(y.mean()), "sites": int(d.Site_ID.nunique()), "countries": int(d.Country_Name.nunique()),
       "unique_covariate_rows": float(d[feat_all].drop_duplicates().shape[0] / len(d)), "features": {k: len(v) for k, v in sets.items()}}
cell = d.Site_ID.astype(str) + "|" + d.Date_Year.astype(str) + "|" + d.Date_Month.astype(str)
res["oracle_site_date_cell_auc"] = float(roc_auc_score(y, d.groupby(cell).y.transform("mean")))
res["oracle_site_auc"] = float(roc_auc_score(y, d.groupby("Site_ID").y.transform("mean")))
res["n_site_date_cells"] = int(cell.nunique())
rules = {"site": d.Site_ID, "block2deg": d.block, "country": d.Country_Name, "year": d.Date_Year}
country = d.Country_Name.values
for sname, cols in sets.items():
    X = d[cols]; out = {}
    a = [roc_auc_score(y, oof(X, StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y))) for r in range(3)]
    out["random"] = {"auc": float(np.mean(a)), "sd": float(np.std(a))}
    for rname, g in rules.items():
        p = oof(X, GroupKFold(5).split(X, y, g))
        lo, hi, _ = site_cluster_bootstrap(country, lambda i: roc_auc_score(y[i], p[i]))
        out[rname] = {"auc": float(roc_auc_score(y, p)), "ci": [lo, hi]}
    res[sname] = out; print(sname, json.dumps(out), flush=True)
print(json.dumps(res, indent=1))
