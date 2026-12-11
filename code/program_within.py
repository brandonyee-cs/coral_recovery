"""Within-country AUC of the program-only logistic model with countries held out (audit round 2). Same units as extra_checks.py (countries with n >= 100 and both classes). Deterministic."""
import numpy as np, pandas as pd, json
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
y = (d.Percent_Bleaching > 0).astype(int).values; X = pd.get_dummies(d.Data_Source).astype(float); c = d.Country_Name.values
p = np.full(len(y), np.nan)
for tr, te in GroupKFold(5).split(X, y, c): p[te] = LogisticRegression(max_iter=3000).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
assert not np.isnan(p).any()
v = [roc_auc_score(y[c == k], p[c == k]) for k in np.unique(c) if (c == k).sum() >= 100 and 0 < y[c == k].mean() < 1]
out = {"program_only_pooled_country_held": round(float(roc_auc_score(y, p)), 4), "program_only_within_country_mean": round(float(np.mean(v)), 4), "units": len(v)}
print(out); json.dump(out, open("results/program_within.json", "w"))
