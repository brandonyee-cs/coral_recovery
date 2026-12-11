"""Global database sensitivity (audit round 1). Fixed before running. XGBoost 200 trees, class weight 1.
 a dedup        drop rows whose covariate vector exactly repeats an earlier row; random / site / country, 3 seeds (protocol of final_table.py)
 b subsets      Reef Check rows only, other rows only: random / site / country, seed 0
 c units        random assignment of sites to 89 groups; k-means blocks on latitude/longitude with k = 89, 500, 2000; seed 0
 d partitions   8 random assignments of countries (global) and of regions (Reef Check) to five folds: pooled AUC mean, min, max
 e intervals    region-cluster bootstrap (500) of the pooled region-held AUC for Reef Check
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
sys.path.insert(0, "code"); from common import SEED, site_cluster_bootstrap
def xg(s=0): return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=1.0, random_state=42 + s, n_jobs=4, verbosity=0)
def oof(X, y, sp, s=0):
    p = np.full(len(y), np.nan)
    for tr, te in sp: p[te] = xg(s).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(p).any(); return p
A = lambda y, p: round(float(roc_auc_score(y, p)), 4)
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
res = {}
dup = d.duplicated(subset=feat, keep=False); res["share_rows_in_repeated_profiles"] = round(float(dup.mean()), 4)
res["share_repeated_profile_rows_reefcheck"] = round(float((d[dup].Data_Source == "Reef_Check").mean()), 4)
u = d.drop_duplicates(subset=feat).reset_index(drop=True); yu = (u.Percent_Bleaching > 0).astype(int).values; Xu = u[feat]
res["dedup_n"] = int(len(u)); out = {k: [] for k in ["random", "site", "country"]}
for s in range(3):
    out["random"].append(roc_auc_score(yu, oof(Xu, yu, StratifiedKFold(5, shuffle=True, random_state=SEED + s).split(Xu, yu), s)))
    out["site"].append(roc_auc_score(yu, oof(Xu, yu, GroupKFold(5).split(Xu, yu, u.Site_ID), s)))
    out["country"].append(roc_auc_score(yu, oof(Xu, yu, GroupKFold(5).split(Xu, yu, u.Country_Name), s)))
    print("a", s, {k: round(v[-1], 4) for k, v in out.items()}, flush=True)
res["dedup"] = {k: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)} for k, v in out.items()}
for nm, m in [("reefcheck_only", u.Data_Source == "Reef_Check"), ("other_only", u.Data_Source != "Reef_Check")]:
    z = u[m].reset_index(drop=True); yz = (z.Percent_Bleaching > 0).astype(int).values; Xz = z[feat]
    res[nm] = {"n": int(len(z)), "random": A(yz, oof(Xz, yz, StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xz, yz))), "site": A(yz, oof(Xz, yz, GroupKFold(5).split(Xz, yz, z.Site_ID))), "country": A(yz, oof(Xz, yz, GroupKFold(5).split(Xz, yz, z.Country_Name)))}
    print("b", nm, res[nm], flush=True)
# c on the full (not deduplicated) data, as in the main text
y = (d.Percent_Bleaching > 0).astype(int).values; X = d[feat]; rng = np.random.default_rng(1); sites = d.Site_ID.unique(); asg = dict(zip(sites, rng.integers(0, 89, len(sites))))
C = {"sites": A(y, oof(X, y, GroupKFold(5).split(X, y, d.Site_ID))), "random_89_site_groups": A(y, oof(X, y, GroupKFold(5).split(X, y, d.Site_ID.map(asg))))}
ll = d[["Latitude_Degrees", "Longitude_Degrees"]].values
for k in (89, 500, 2000):
    lab = KMeans(k, n_init=1, random_state=0).fit_predict(ll); C[f"kmeans_{k}"] = A(y, oof(X, y, GroupKFold(5).split(X, y, lab)))
res["units"] = C; print("c", C, flush=True)
def partitions(Xp, yp, grp, reps=8):
    vals = []
    for s in range(reps):
        rg = np.random.default_rng(100 + s); cs = pd.Series(grp).unique(); f = dict(zip(cs, rg.integers(0, 5, len(cs)))); fold = pd.Series(grp).map(f).values
        sp = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(5) if (fold == k).any()]
        vals.append(A(yp, oof(Xp, yp, sp)))
    return {"mean": round(float(np.mean(vals)), 4), "min": min(vals), "max": max(vals)}
D = {"global_countries": partitions(X, y, d.Country_Name.values)}
q = pd.read_csv("data/public/RC_ERG_SST_DHW_Pop_MPA.csv", na_values=["NA"]); q["Count"] = pd.to_numeric(q.Count, errors="coerce"); q = q.dropna(subset=["Count"]).reset_index(drop=True); q["mpa"] = (q.MPA != "Non MPA").astype(int)
cols = ["Year", "Depth", "SSTA_DHW", "SSTFilled", "human100km", "human50km", "human25km", "Latitude.Degrees", "Longitude.Degrees", "mpa", "STATUS_YR"]
for c in cols: q[c] = pd.to_numeric(q[c], errors="coerce")
yq = (q.Count > 0).astype(int).values; Xq = q[cols]; reg = q.Region.values
D["reefcheck_regions"] = partitions(Xq, yq, reg); res["partitions"] = D; print("d", D, flush=True)
pq = oof(Xq, yq, GroupKFold(5).split(Xq, yq, reg)); lo, hi, _ = site_cluster_bootstrap(reg, lambda i: roc_auc_score(yq[i], pq[i]))
res["reefcheck_region_held"] = {"auc": A(yq, pq), "ci": [round(lo, 4), round(hi, 4)]}; print("e", res["reefcheck_region_held"], flush=True)
json.dump(res, open("results/global_sensitivity.json", "w"), indent=1)
