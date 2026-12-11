"""Global database: hold out whole monitoring programs (Data_Source). Same label, model and covariates as gcbd_audit.py.
Fixed before fitting: leave-one-program-out; report per-program AUC for programs with >= 500 labelled rows and both classes, plus pooled AUC.
"""
import numpy as np, pandas as pd, xgboost as xgb, json
from sklearn.metrics import roc_auc_score
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"])
d = d.dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["y"] = (d.Percent_Bleaching > 0).astype(int)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name",
        "City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments",
        "Sample_Comments","Bleaching_Comments","y","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
sets = {"all": feat, "no_coords": [c for c in feat if c not in ("Latitude_Degrees", "Longitude_Degrees")]}
y = d.y.values; src = d.Data_Source.values
print(d.Data_Source.value_counts().to_dict())
def model():
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=1.0, random_state=42, n_jobs=4, verbosity=0)
res = {}
for name, cols in sets.items():
    X = d[cols]; p = np.full(len(y), np.nan); per = {}
    for s in np.unique(src):
        te = src == s; tr = ~te
        if len(np.unique(y[tr])) < 2: raise ValueError("single class in training")
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        if te.sum() >= 500 and len(np.unique(y[te])) == 2:
            per[s] = {"n": int(te.sum()), "prevalence": round(float(y[te].mean()), 3), "auc": round(float(roc_auc_score(y[te], p[te])), 3)}
    assert not np.isnan(p).any()
    res[name] = {"pooled_auc": round(float(roc_auc_score(y, p)), 4), "per_program": per}
    print(name, json.dumps(res[name]), flush=True)
