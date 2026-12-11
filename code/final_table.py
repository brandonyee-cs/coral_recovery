"""Fresh consistent run for Table I, Fig. 2 and Table II. Same protocol for every dataset.
 model     XGBoost, 200 trees, depth 6, lr 0.08 (original config); class weight 4.5 for the bay (original), 1.0 elsewhere
 seeds     s in {0,1,2}: fold seed 20261210+s for random folds, model random_state 42+s
 rules     random 5-fold (stratified); grouped 5-fold by the named units (GroupKFold, deterministic); bay also leave-one-site-out, colony folds, cell folds
 output    mean and sd over the three seeds of pooled out-of-fold AUC; recall ceiling and profile statistics (deterministic)
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys, hashlib
from sklearn.model_selection import StratifiedKFold, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code"); sys.path.insert(0, ".")
from common import load_rows, ROW_COVARIATES, SEED
from clusterceiling import loo_ceiling, profile_ids, constant_share

def mk(s, w): return lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05,
        reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=w, random_state=42 + s, n_jobs=4, verbosity=0)
def oof(X, y, splits, make):
    p = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2: raise ValueError("single class in a training fold")
        p[te] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    if np.isnan(p).any(): raise AssertionError("missing predictions")
    return float(roc_auc_score(y, p))
res = {}
def run(name, X, y, unit_groups, rules, w):
    X = pd.DataFrame(X).reset_index(drop=True); y = np.asarray(y)
    pid = profile_ids(X); sizes = pd.Series(pid).map(pd.Series(pid).value_counts())
    out = {"n": int(len(y)), "prevalence": round(float(y.mean()), 4), "distinct_profile_share": round(float(X.drop_duplicates().shape[0] / len(X)), 4),
           "share_in_profiles_ge10": round(float((sizes >= 10).mean()), 4), "profile_loo_ceiling": round(loo_ceiling(y, pid), 4),
           "unit_loo_ceiling": round(loo_ceiling(y, unit_groups), 4), "constant_share_in_unit": round(constant_share(X, unit_groups), 4)}
    vals = {k: [] for k in ["random"] + list(rules)}
    for s in range(3):
        make = mk(s, w)
        vals["random"].append(oof(X, y, StratifiedKFold(5, shuffle=True, random_state=SEED + s).split(X, y), make))
        for rname, g in rules.items():
            sp = LeaveOneGroupOut().split(X, y, g) if rname.startswith("loso_") else GroupKFold(5).split(X, y, g)
            vals[rname].append(oof(X, y, sp, make))
        print(name, "seed", s, {k: round(v[-1], 4) for k, v in vals.items()}, flush=True)
    out["auc"] = {k: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)} for k, v in vals.items()}
    res[name] = out
    json.dump(res, open("results/final_table.json", "w"), indent=1)
# bay
r = load_rows()
run("bay", r[ROW_COVARIATES], r.y.values, r.cell.values,
    {"colony": r.pointID.values, "cell": r.cell.values, "site5": r.site_id.values, "loso_site": r.site_id.values}, 4.5)
# global
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name",
        "Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Bleaching_Comments","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
cell = d.Site_ID.astype(str) + "|" + d.Date_Year.astype(str) + "|" + d.Date_Month.astype(str)
run("global", d[feat], (d.Percent_Bleaching > 0).astype(int).values, cell.values, {"site": d.Site_ID.values, "country": d.Country_Name.values}, 1.0)
# reef check
q = pd.read_csv("data/public/RC_ERG_SST_DHW_Pop_MPA.csv", na_values=["NA"]); q["Count"] = pd.to_numeric(q.Count, errors="coerce"); q = q.dropna(subset=["Count"]).reset_index(drop=True)
q["mpa"] = (q.MPA != "Non MPA").astype(int)
cols = ["Year", "Depth", "SSTA_DHW", "SSTFilled", "human100km", "human50km", "human25km", "Latitude.Degrees", "Longitude.Degrees", "mpa", "STATUS_YR"]
for c in cols: q[c] = pd.to_numeric(q[c], errors="coerce")
run("reefcheck", q[cols], (q.Count > 0).astype(int).values, (q.Site.astype(str) + "|" + q.Year.astype(str)).values, {"site": q.Site.values, "region": q.Region.values}, 1.0)
# maui
m = pd.read_csv("data/public/All_sites_bleaching_by_genet.csv"); m = m[m.bleaching_severity.isin(["S0", "S1", "S2", "S3"])].copy()
m["sev"] = m.bleaching_severity.str[1].astype(int); m["year"] = m["TagLab.Date"].astype(int); m = m.sort_values(["ind", "year"]); gg = m.groupby("ind")
n = m.assign(sev_next=gg.sev.shift(-1), year_next=gg.year.shift(-1)).dropna(subset=["sev_next"]).copy(); n["interval"] = n.year_next - n.year
n["log_area"] = np.log(n.total_area); n["log_sa"] = np.log(n.total_surf_area / n.total_area); n["log_per"] = np.log(n.total_perimeter / np.sqrt(n.total_area))
for s in sorted(n.species.unique())[1:]: n["sp_" + s] = (n.species == s).astype(int)
for yv in (2015, 2017, 2019, 2021): n[f"yn_{yv}"] = (n.year_next == yv).astype(int)
feats = ["sev", "interval", "log_area", "log_sa", "log_per"] + [c for c in n.columns if c.startswith(("sp_", "yn_"))]
for nm, sel, lab in [("maui_recovery", n.sev >= 2, lambda x: x.sev_next <= 1), ("maui_onset", n.sev <= 1, lambda x: x.sev_next >= 2)]:
    z = n[sel].reset_index(drop=True); run(nm, z[feats], lab(z).astype(int).values, (z.site + "|" + z.year_next.astype(str)).values, {"site": z.site.values}, 1.0)
