"""Baselines and gap intervals (audit round 1). Fixed before running.
 For each dataset: boosted (paper settings, seed 0) and logistic (median impute, standardise, C=1) on all covariates; rules: random 5-fold (fold seed 20261210),
 fine unit held out (bay leave-one-site-out, others five grouped folds by site), coarse unit held out (global and dedup: country, Reef Check: region).
 Intervals: 500 bootstrap draws over the coarsest unit (bay and Maui: site) on fixed out-of-fold predictions, for the held-out AUC and for gap = random - held on the same records.
 Extra: global program-only logistic (one-hot Data_Source) and latitude/longitude + program logistic; bay variants (class weight 1; site 4_14 dropped; logistic on species + degree heating weeks).
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
sys.path.insert(0, "code"); from common import load_rows, ROW_COVARIATES, SEED, site_cluster_bootstrap
def xg(w): return lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=w, random_state=42, n_jobs=4, verbosity=0)
lr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000))
def oof(mk, X, y, sp):
    p = np.full(len(y), np.nan)
    for tr, te in sp: p[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(p).any(); return p
res = {}
def evaluate(name, X, y, fine, coarse, boot_units, learners):
    X = X.reset_index(drop=True); y = np.asarray(y); out = {}
    for lname, mk in learners.items():
        pr = oof(mk, X, y, StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
        pf = oof(mk, X, y, (LeaveOneGroupOut() if name.startswith("bay") else GroupKFold(5)).split(X, y, fine))
        preds = {"random": pr, "fine": pf}
        if coarse is not None: preds["coarse"] = oof(mk, X, y, GroupKFold(5).split(X, y, coarse))
        o = {k: round(float(roc_auc_score(y, p)), 4) for k, p in preds.items()}
        for k in [k for k in preds if k != "random"]:
            f = lambda i, k=k: roc_auc_score(y[i], preds["random"][i]) - roc_auc_score(y[i], preds[k][i]); g = lambda i, k=k: roc_auc_score(y[i], preds[k][i])
            lo, hi, _ = site_cluster_bootstrap(boot_units, f); glo, ghi, _ = site_cluster_bootstrap(boot_units, g)
            o[k + "_gap"] = round(float(f(np.arange(len(y)))), 4); o[k + "_gap_ci"] = [round(lo, 4), round(hi, 4)]; o[k + "_ci"] = [round(glo, 4), round(ghi, 4)]
        out[lname] = o; print(name, lname, o, flush=True)
    res[name] = out; json.dump(res, open("results/baselines_and_intervals.json", "w"), indent=1)
    return out
# bay
r = load_rows(); Xb = r[ROW_COVARIATES]; yb = r.y.values; site = r.site_id.values
evaluate("bay", Xb, yb, site, None, site, {"boosted": xg(4.5), "logistic": lr})
# bay variants (random vs LOSO only)
def bay_variant(tag, X, y, s, mk):
    X = X.reset_index(drop=True); pr = oof(mk, X, y, StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)); pf = oof(mk, X, y, LeaveOneGroupOut().split(X, y, s))
    a, b = roc_auc_score(y, pr), roc_auc_score(y, pf); res.setdefault("bay_variants", {})[tag] = {"random": round(float(a), 4), "loso": round(float(b), 4)}; print("variant", tag, res["bay_variants"][tag], flush=True)
bay_variant("boosted_weight1", Xb, yb, site, xg(1.0))
keep = (site != "4_14"); bay_variant("boosted_drop_4_14", Xb[keep], yb[keep], site[keep], xg(4.5)); bay_variant("logistic_drop_4_14", Xb[keep], yb[keep], site[keep], lr)
bay_variant("logistic_species_dhw", r[["species_code", "dhw"]], yb, site, lr)
json.dump(res, open("results/baselines_and_intervals.json", "w"), indent=1)
# global and dedup
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
for nm, dd in [("global", d), ("global_dedup", d.drop_duplicates(subset=feat).reset_index(drop=True))]:
    evaluate(nm, dd[feat], (dd.Percent_Bleaching > 0).astype(int).values, dd.Site_ID.values, dd.Country_Name.values, dd.Country_Name.values, {"boosted": xg(1.0), "logistic": lr})
    if nm == "global":
        yy = (dd.Percent_Bleaching > 0).astype(int).values
        prog = pd.get_dummies(dd.Data_Source).astype(float); ll = dd[["Latitude_Degrees", "Longitude_Degrees"]]
        plain = lambda: LogisticRegression(max_iter=3000)
        evaluate("global_program_only", prog, yy, dd.Site_ID.values, dd.Country_Name.values, dd.Country_Name.values, {"logistic": plain})
        evaluate("global_latlon_program", pd.concat([ll.reset_index(drop=True), prog.reset_index(drop=True)], axis=1), yy, dd.Site_ID.values, dd.Country_Name.values, dd.Country_Name.values, {"logistic": lr})
# reef check
q = pd.read_csv("data/public/RC_ERG_SST_DHW_Pop_MPA.csv", na_values=["NA"]); q["Count"] = pd.to_numeric(q.Count, errors="coerce"); q = q.dropna(subset=["Count"]).reset_index(drop=True); q["mpa"] = (q.MPA != "Non MPA").astype(int)
cols = ["Year", "Depth", "SSTA_DHW", "SSTFilled", "human100km", "human50km", "human25km", "Latitude.Degrees", "Longitude.Degrees", "mpa", "STATUS_YR"]
for c in cols: q[c] = pd.to_numeric(q[c], errors="coerce")
evaluate("reefcheck", q[cols], (q.Count > 0).astype(int).values, q.Site.values, q.Region.values, q.Region.values, {"boosted": xg(1.0), "logistic": lr})
# maui
m = pd.read_csv("data/public/All_sites_bleaching_by_genet.csv"); m = m[m.bleaching_severity.isin(["S0", "S1", "S2", "S3"])].copy()
m["sev"] = m.bleaching_severity.str[1].astype(int); m["year"] = m["TagLab.Date"].astype(int); m = m.sort_values(["ind", "year"]); gg = m.groupby("ind")
n = m.assign(sev_next=gg.sev.shift(-1), year_next=gg.year.shift(-1)).dropna(subset=["sev_next"]).copy(); n["interval"] = n.year_next - n.year
n["log_area"] = np.log(n.total_area); n["log_sa"] = np.log(n.total_surf_area / n.total_area); n["log_per"] = np.log(n.total_perimeter / np.sqrt(n.total_area))
for s in sorted(n.species.unique())[1:]: n["sp_" + s] = (n.species == s).astype(int)
for yv in (2015, 2017, 2019, 2021): n[f"yn_{yv}"] = (n.year_next == yv).astype(int)
feats = ["sev", "interval", "log_area", "log_sa", "log_per"] + [c for c in n.columns if c.startswith(("sp_", "yn_"))]
for nm, sel, lab in [("maui_recovery", n.sev >= 2, lambda x: x.sev_next <= 1), ("maui_onset", n.sev <= 1, lambda x: x.sev_next >= 2)]:
    z = n[sel].reset_index(drop=True); evaluate(nm, z[feats], lab(z).astype(int).values, z.site.values, None, z.site.values, {"boosted": xg(1.0), "logistic": lr})
json.dump(res, open("results/baselines_and_intervals.json", "w"), indent=1)
