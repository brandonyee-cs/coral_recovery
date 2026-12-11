"""Share of rows whose coordinates are shared by more than one site identifier (global database and Reef Check rows). Deterministic."""
import pandas as pd, json
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"])
k = d.Latitude_Degrees.round(6).astype(str) + "|" + d.Longitude_Degrees.round(6).astype(str); n = d.groupby(k).Site_ID.transform("nunique")
q = pd.read_csv("data/public/RC_ERG_SST_DHW_Pop_MPA.csv", na_values=["NA"]); q["Count"] = pd.to_numeric(q.Count, errors="coerce"); q = q.dropna(subset=["Count"])
kq = q["Latitude.Degrees"].round(6).astype(str) + "|" + q["Longitude.Degrees"].round(6).astype(str); nq = q.groupby(kq).Site.transform("nunique")
out = {"global_share_rows_shared_coordinates": round(float((n > 1).mean()), 4), "reefcheck_share_rows_shared_coordinates": round(float((nq > 1).mean()), 4)}
print(out); json.dump(out, open("results/coordinate_overlap.json", "w"))
