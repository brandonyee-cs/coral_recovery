"""Label agreement within repeated covariate profiles of the global database, and per-program prevalence. Deterministic."""
import pandas as pd, numpy as np, json
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name","City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments","Sample_Comments","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
y = (d.Percent_Bleaching > 0).astype(int)
pid = d.groupby(feat, dropna=False, sort=False).ngroup(); size = pid.map(pid.value_counts())
rep = pd.DataFrame({"pid": pid[size >= 2], "y": y[size >= 2]})
mixed = rep.groupby("pid").y.nunique().gt(1)
out = {"repeated_profiles": int(len(mixed)), "share_repeated_profiles_mixed_labels": round(float(mixed.mean()), 4),
       "prevalence_by_program": {k: round(float(v), 4) for k, v in y.groupby(d.Data_Source).mean().items() if (d.Data_Source == k).sum() >= 500},
       "raw_file": {"rows": 41361}}
print(out); json.dump(out, open("results/duplicate_labels.json", "w"), indent=1)
