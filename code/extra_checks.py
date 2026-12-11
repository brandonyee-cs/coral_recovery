"""Extra checks requested by the audit. Fixed before running.
 1 baseline_fair: global database, countries held out and random, on the six thermal+depth columns: logistic vs boosted (200 trees)
 2 within_unit: mean AUC within units (global: country, n>=100 with both classes; Reef Check: region, n>=50), random vs unit-held-out, boosted all covariates
 3 distance_ci: country-held-out predictions, AUC by distance bin with country-cluster bootstrap (500) intervals
 4 year_fold_2010_2019: GroupKFold(5) by year over all years; AUC restricted to test rows from 2010-2019
 5 bay_ceiling_ci: bay profile LOO-share score and the seed-0 random-fold predictions; site-clustered bootstrap (500) of the ceiling, the random AUC and their difference
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import BallTree
sys.path.insert(0, "code"); sys.path.insert(0, ".")
from common import SEED, site_cluster_bootstrap, load_rows, ROW_COVARIATES
from clusterceiling import profile_ids
def xg(w=1.0): return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=w, random_state=42, n_jobs=4, verbosity=0)
lr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
def oof(mk, X, y, sp):
    p = np.full(len(y), np.nan)
    for tr, te in sp: p[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(p).any(); return p
res = {}
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Bleaching_Level","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
y = (d.Percent_Bleaching > 0).astype(int).values; X = d[feat]; ctry = d.Country_Name.values
rnd = lambda: StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)
# 1
th = ["TSA_DHW", "SSTA_DHW", "TSA_DHWMax", "SSTA_DHWMax", "Temperature_Maximum", "Depth_m"]; B = {}
for nm, mk in [("logit", lr), ("boosted", xg)]:
    B[nm] = {"random": round(float(roc_auc_score(y, oof(mk, d[th], y, rnd()))), 4), "country": round(float(roc_auc_score(y, oof(mk, d[th], y, GroupKFold(5).split(d, y, ctry)))), 4)}
res["baseline_fair"] = B; print("1", B, flush=True)
# 2 + 3 + 4 share predictions
pr = oof(xg, X, y, rnd()); pc = oof(xg, X, y, GroupKFold(5).split(X, y, ctry))
def within(yv, p, g, minn):
    r = []
    for k in np.unique(g):
        m = g == k
        if m.sum() >= minn and 0 < yv[m].mean() < 1: r.append(roc_auc_score(yv[m], p[m]))
    return {"mean": round(float(np.mean(r)), 4), "units": len(r)}
W = {"global": {"random": within(y, pr, ctry, 100), "held": within(y, pc, ctry, 100)}}
q = pd.read_csv("data/public/RC_ERG_SST_DHW_Pop_MPA.csv", na_values=["NA"]); q["Count"] = pd.to_numeric(q.Count, errors="coerce"); q = q.dropna(subset=["Count"]).reset_index(drop=True)
q["mpa"] = (q.MPA != "Non MPA").astype(int)
cols = ["Year", "Depth", "SSTA_DHW", "SSTFilled", "human100km", "human50km", "human25km", "Latitude.Degrees", "Longitude.Degrees", "mpa", "STATUS_YR"]
for k in cols: q[k] = pd.to_numeric(q[k], errors="coerce")
yq = (q.Count > 0).astype(int).values; Xq = q[cols]; reg = q.Region.values
qr = oof(xg, Xq, yq, StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xq, yq)); qc = oof(xg, Xq, yq, GroupKFold(5).split(Xq, yq, reg))
W["reefcheck"] = {"random": within(yq, qr, reg, 50), "held": within(yq, qc, reg, 50)}
res["within_unit"] = W; print("2", W, flush=True)
rad = np.radians(d[["Latitude_Degrees", "Longitude_Degrees"]].values); dist = np.full(len(d), np.nan)
for tr, te in GroupKFold(5).split(X, y, ctry): dist[te] = BallTree(rad[tr], metric="haversine").query(rad[te], k=1)[0][:, 0] * 6371.0
bins = [0, 10, 50, 200, 1000, 1e9]; D = {}
for lo, hi in zip(bins[:-1], bins[1:]):
    m = np.flatnonzero((dist >= lo) & (dist < hi)); a = roc_auc_score(y[m], pc[m])
    lo_ci, hi_ci, _ = site_cluster_bootstrap(ctry[m], lambda i, m=m: roc_auc_score(y[m][i], pc[m][i]))
    D[f"{lo}-{hi if hi < 1e9 else 'inf'}km"] = {"n": int(len(m)), "auc": round(float(a), 4), "ci": [round(lo_ci, 4), round(hi_ci, 4)]}
res["distance_ci"] = D; print("3", D, flush=True)
yr = d.Date_Year.values; py = oof(xg, X, y, GroupKFold(5).split(X, y, yr)); m = (yr >= 2010) & (yr <= 2019)
res["year_fold_2010_2019"] = {"auc": round(float(roc_auc_score(y[m], py[m])), 4), "n": int(m.sum()), "all_years_auc": round(float(roc_auc_score(y, py)), 4)}; print("4", res["year_fold_2010_2019"], flush=True)
# 5
r = load_rows(); Xb = r[ROW_COVARIATES].reset_index(drop=True); yb = r.y.values; site = r.site_id.values
pid = profile_ids(Xb); g = pd.Series(pid); n = g.map(g.value_counts()).to_numpy(float); tot = pd.Series(yb.astype(float)).groupby(pid).transform("sum").to_numpy()
s = np.where(n > 1, (tot - yb) / np.maximum(n - 1, 1), yb.mean())
pb = oof(lambda: xg(4.5), Xb, yb, StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xb, yb))
f_c = lambda i: roc_auc_score(yb[i], s[i]); f_r = lambda i: roc_auc_score(yb[i], pb[i]); f_d = lambda i: roc_auc_score(yb[i], pb[i]) - roc_auc_score(yb[i], s[i])
allidx = np.arange(len(yb)); out = {}
for nm, f in [("ceiling", f_c), ("random", f_r), ("random_minus_ceiling", f_d)]:
    lo_ci, hi_ci, _ = site_cluster_bootstrap(site, f); out[nm] = {"est": round(float(f(allidx)), 4), "ci": [round(lo_ci, 4), round(hi_ci, 4)]}
res["bay_ceiling_ci"] = out; print("5", out, flush=True)
json.dump(res, open("results/extra_checks.json", "w"), indent=1)
