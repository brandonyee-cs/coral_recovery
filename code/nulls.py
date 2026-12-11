"""Pooled AUC of a constant (training-prevalence) predictor under each dataset's grouped folds, and of a program-prevalence predictor with countries held out (audit round 4). Deterministic."""
import numpy as np, pandas as pd, json, sys
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code"); from common import load_rows, SEED
def null(y, splits):
    p = np.zeros(len(y))
    for tr, te in splits: p[te] = y[tr].mean()
    return round(float(roc_auc_score(y, p)), 4)
out = {}
r = load_rows(); y = r.y.values; out["bay_loso"] = null(y, LeaveOneGroupOut().split(y, y, r.site_id.values)); out["bay_site5"] = null(y, GroupKFold(5).split(y, y, r.site_id.values))
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
y = (d.Percent_Bleaching > 0).astype(int).values
out["global_site"] = null(y, GroupKFold(5).split(y, y, d.Site_ID.values)); out["global_country"] = null(y, GroupKFold(5).split(y, y, d.Country_Name.values))
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Date_Day"}
d["exposure_code"] = d.Exposure.astype("category").cat.codes; feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(c if False else d[c])]
u = d.drop_duplicates(subset=feat).reset_index(drop=True); yu = (u.Percent_Bleaching > 0).astype(int).values
out["dedup_site"] = null(yu, GroupKFold(5).split(yu, yu, u.Site_ID.values)); out["dedup_country"] = null(yu, GroupKFold(5).split(yu, yu, u.Country_Name.values))
p = np.zeros(len(y)); prog = d.Data_Source.values
for tr, te in GroupKFold(5).split(y, y, d.Country_Name.values):
    pr = pd.Series(y[tr]).groupby(prog[tr]).mean(); p[te] = pd.Series(prog[te]).map(pr).fillna(y[tr].mean()).values
out["global_country_program_prevalence_predictor"] = round(float(roc_auc_score(y, p)), 4)
q = pd.read_csv("data/public/RC_ERG_SST_DHW_Pop_MPA.csv", na_values=["NA"]); q["Count"] = pd.to_numeric(q.Count, errors="coerce"); q = q.dropna(subset=["Count"]).reset_index(drop=True); yq = (q.Count > 0).astype(int).values
out["reefcheck_site"] = null(yq, GroupKFold(5).split(yq, yq, q.Site.values)); out["reefcheck_region"] = null(yq, GroupKFold(5).split(yq, yq, q.Region.values))
m = pd.read_csv("data/public/All_sites_bleaching_by_genet.csv"); m = m[m.bleaching_severity.isin(["S0", "S1", "S2", "S3"])].copy(); m["sev"] = m.bleaching_severity.str[1].astype(int); m["year"] = m["TagLab.Date"].astype(int); m = m.sort_values(["ind", "year"]); gg = m.groupby("ind")
n = m.assign(sev_next=gg.sev.shift(-1)).dropna(subset=["sev_next"])
for nm, sel, lab in [("maui_recovery", n.sev >= 2, lambda x: x.sev_next <= 1), ("maui_onset", n.sev <= 1, lambda x: x.sev_next >= 2)]:
    z = n[sel].reset_index(drop=True); yz = lab(z).astype(int).values; out[nm + "_site"] = null(yz, GroupKFold(5).split(yz, yz, z.site.values))
print(out); json.dump(out, open("results/nulls.json", "w"), indent=1)
