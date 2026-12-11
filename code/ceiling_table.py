"""Apply clusterceiling.report to every dataset. Fixed before running.
Model: XGBoost (bay: original config values; others: 100 trees, depth 6, lr 0.08, class weight 1). Five folds, one repeat, seed 0.
Datasets and units:
  bay        rows = colony records; profile = identical covariate row; held-out unit = site
  gcbd       rows = survey records with a bleaching percentage; label Percent_Bleaching > 0; held-out units = site, country
  reefcheck  Zenodo 7029064 (Reef Check surveys); label Count > 0; held-out units = site, region (country)
  maui_rec / maui_ons   Maui colony transition pairs (recovery, onset), features of model D; held-out unit = site
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
sys.path.insert(0, "code"); sys.path.insert(0, ".")
from common import load_rows, ROW_COVARIATES
from clusterceiling import report, constant_share, loo_ceiling, profile_ids, split_gap

def mk(n=100, w=1.0):
    return lambda: xgb.XGBClassifier(n_estimators=n, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05,
        reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=w, random_state=42, n_jobs=2, verbosity=0)
res = {}
def run(name, X, y, ceil_groups, holds, make):
    X = pd.DataFrame(X).reset_index(drop=True); y = np.asarray(y)
    out = {"n": int(len(y)), "prevalence": round(float(y.mean()), 3), "unit_clusters": int(pd.Series(np.asarray(ceil_groups)).nunique()),
           "constant_share_in_unit": round(constant_share(X, ceil_groups), 3),
           "distinct_profile_share": round(float(X.drop_duplicates().shape[0] / len(X)), 3),
           "unit_loo_ceiling": round(loo_ceiling(y, ceil_groups), 4), "profile_loo_ceiling": round(loo_ceiling(y, profile_ids(X)), 4)}
    pid = profile_ids(X); sizes = pd.Series(pid).map(pd.Series(pid).value_counts()); out["share_in_profiles_ge10"] = round(float((sizes >= 10).mean()), 3)
    for hname, h in holds.items():
        r = split_gap(X, y, h, make, seed=0); out[f"random_auc"] = round(r["random_auc"], 4)
        out[f"held_{hname}_auc"] = round(r["grouped_auc"], 4)
    res[name] = out; print(name, json.dumps(out), flush=True)
# bay
r = load_rows(); run("bay", r[ROW_COVARIATES], r.y.values, r.cell.values, {"site": r.site_id.values}, mk(200, 4.5))
# gcbd
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name",
        "Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Bleaching_Comments","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
cell = d.Site_ID.astype(str) + "|" + d.Date_Year.astype(str) + "|" + d.Date_Month.astype(str)
run("gcbd", d[feat], (d.Percent_Bleaching > 0).astype(int).values, cell.values, {"site": d.Site_ID.values, "country": d.Country_Name.values}, mk())
# reef check
q = pd.read_csv("data/public/RC_ERG_SST_DHW_Pop_MPA.csv", na_values=["NA"]); q["Count"] = pd.to_numeric(q.Count, errors="coerce"); q = q.dropna(subset=["Count"]).reset_index(drop=True)
q["mpa"] = (q.MPA != "Non MPA").astype(int)
cols = ["Year", "Depth", "SSTA_DHW", "SSTFilled", "human100km", "human50km", "human25km", "Latitude.Degrees", "Longitude.Degrees", "mpa", "STATUS_YR"]
for c in cols: q[c] = pd.to_numeric(q[c], errors="coerce")
rc_cell = q.Site.astype(str) + "|" + q.Year.astype(str)
run("reefcheck", q[cols], (q.Count > 0).astype(int).values, rc_cell.values, {"site": q.Site.values, "region": q.Region.values}, mk())
# maui
m = pd.read_csv("data/public/All_sites_bleaching_by_genet.csv"); m = m[m.bleaching_severity.isin(["S0", "S1", "S2", "S3"])].copy()
m["sev"] = m.bleaching_severity.str[1].astype(int); m["year"] = m["TagLab.Date"].astype(int); m = m.sort_values(["ind", "year"]); gg = m.groupby("ind")
n = m.assign(sev_next=gg.sev.shift(-1), year_next=gg.year.shift(-1)).dropna(subset=["sev_next"]).copy(); n["interval"] = n.year_next - n.year
n["log_area"] = np.log(n.total_area); n["log_sa"] = np.log(n.total_surf_area / n.total_area); n["log_per"] = np.log(n.total_perimeter / np.sqrt(n.total_area))
for s in sorted(n.species.unique())[1:]: n["sp_" + s] = (n.species == s).astype(int)
for yv in (2015, 2017, 2019, 2021): n[f"yn_{yv}"] = (n.year_next == yv).astype(int)
feats = ["sev", "interval", "log_area", "log_sa", "log_per"] + [c for c in n.columns if c.startswith(("sp_", "yn_"))]
for nm, sel, lab in [("maui_recovery", n.sev >= 2, lambda x: x.sev_next <= 1), ("maui_onset", n.sev <= 1, lambda x: x.sev_next >= 2)]:
    z = n[sel].reset_index(drop=True); run(nm, z[feats], lab(z).astype(int).values, (z.site + "|" + z.year_next.astype(str)).values, {"site": z.site.values}, mk(100))
json.dump(res, open("results/ceiling_table.json", "w"), indent=1)
