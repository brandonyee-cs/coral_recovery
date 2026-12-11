"""Share of records in repeated profiles (size >= 2) and in profiles of ten or more, per dataset (audit round 1). Deterministic."""
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, "code"); sys.path.insert(0, ".")
from common import load_rows, ROW_COVARIATES
from clusterceiling import profile_ids
def st(X):
    pid = profile_ids(pd.DataFrame(X).reset_index(drop=True)); sz = pd.Series(pid).map(pd.Series(pid).value_counts())
    return {"share_ge2": round(float((sz >= 2).mean()), 4), "share_ge10": round(float((sz >= 10).mean()), 4), "distinct": round(float(len(set(pid)) / len(pid)), 4), "n": int(len(pid))}
out = {}; r = load_rows(); out["bay"] = st(r[ROW_COVARIATES])
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
out["global"] = st(d[feat]); out["global_dedup"] = st(d.drop_duplicates(subset=feat)[feat])
q = pd.read_csv("data/public/RC_ERG_SST_DHW_Pop_MPA.csv", na_values=["NA"]); q["Count"] = pd.to_numeric(q.Count, errors="coerce"); q = q.dropna(subset=["Count"]).reset_index(drop=True); q["mpa"] = (q.MPA != "Non MPA").astype(int)
cols = ["Year", "Depth", "SSTA_DHW", "SSTFilled", "human100km", "human50km", "human25km", "Latitude.Degrees", "Longitude.Degrees", "mpa", "STATUS_YR"]
for c in cols: q[c] = pd.to_numeric(q[c], errors="coerce")
out["reefcheck"] = st(q[cols])
m = pd.read_csv("data/public/All_sites_bleaching_by_genet.csv"); m = m[m.bleaching_severity.isin(["S0", "S1", "S2", "S3"])].copy()
m["sev"] = m.bleaching_severity.str[1].astype(int); m["year"] = m["TagLab.Date"].astype(int); m = m.sort_values(["ind", "year"]); gg = m.groupby("ind")
n = m.assign(sev_next=gg.sev.shift(-1), year_next=gg.year.shift(-1)).dropna(subset=["sev_next"]).copy(); n["interval"] = n.year_next - n.year
n["log_area"] = np.log(n.total_area); n["log_sa"] = np.log(n.total_surf_area / n.total_area); n["log_per"] = np.log(n.total_perimeter / np.sqrt(n.total_area))
for s in sorted(n.species.unique())[1:]: n["sp_" + s] = (n.species == s).astype(int)
for yv in (2015, 2017, 2019, 2021): n[f"yn_{yv}"] = (n.year_next == yv).astype(int)
feats = ["sev", "interval", "log_area", "log_sa", "log_per"] + [c for c in n.columns if c.startswith(("sp_", "yn_"))]
out["maui_recovery"] = st(n[n.sev >= 2][feats]); out["maui_onset"] = st(n[n.sev <= 1][feats])
for k, v in out.items(): print(k, v)
json.dump(out, open("results/profile_stats.json", "w"), indent=1)
