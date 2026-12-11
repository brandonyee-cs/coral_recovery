"""Global database analogue of the bay within-site comparison: sites with at least 3 site-visits (site, year, month),
boosted and logistic with random, site-held and visit-held folds (five folds, three seeds), raw TSA_DHW score,
and a site-clustered paired bootstrap of boosted minus raw DHW. Writes results/public_analogue.json."""
import json, warnings
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"]).dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID", "Sample_ID", "Data_Source", "Ocean_Name", "Reef_ID", "Realm_Name", "Ecoregion_Name", "Country_Name", "State_Island_Province_Name", "City_Town_Name", "Site_Name", "Exposure", "Substrate_Name", "Percent_Cover", "Bleaching_Level", "Percent_Bleaching", "Date", "Site_Comments", "Sample_Comments", "Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
y = (d.Percent_Bleaching > 0).astype(int).values
X = d[feat]
Xf = X.fillna(X.median())
st = d.Site_ID.values
sv = (d.Site_ID.astype(str) + "|" + d.Date_Year.astype(str) + "|" + d.Date_Month.astype(str)).values
d["sv"] = sv
nv = d.groupby("Site_ID").sv.nunique()
ok = set(nv[nv >= 3].index)
mkx = lambda seed: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, random_state=seed, n_jobs=4, verbosity=0)
mkl = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))


def wsite(p):
    out = {}
    for u in np.unique(st):
        if u not in ok:
            continue
        m = st == u
        if m.sum() >= 10 and 0 < y[m].mean() < 1:
            out[u] = roc_auc_score(y[m], p[m])
    return out


def folds(kind, seed):
    if kind == "random":
        return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    g = st if kind == "site" else sv
    rng = np.random.default_rng(seed)
    u = np.unique(g)
    assign = dict(zip(u, rng.integers(0, 5, len(u))))
    f = np.array([assign[x] for x in g])
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(5)]


res = {}
raw = d.TSA_DHW.fillna(d.TSA_DHW.median()).values
wraw = wsite(raw)
res["raw_tsa_dhw_within"] = float(np.mean(list(wraw.values())))
res["n_sites"] = len(wraw)
per = {}
for kind in ("random", "site", "visit"):
    vals = {"boosted": [], "logistic": []}
    pooled = {"boosted": [], "logistic": []}
    for seed in (0, 1, 2):
        sp = folds(kind, seed)
        for name, mk, Z in (("boosted", lambda: mkx(42 + seed), X), ("logistic", mkl, Xf)):
            p = np.full(len(y), np.nan)
            for tr, te in sp:
                p[te] = mk().fit(Z.iloc[tr], y[tr]).predict_proba(Z.iloc[te])[:, 1]
            w = wsite(p)
            vals[name].append(float(np.mean(list(w.values()))))
            pooled[name].append(float(roc_auc_score(y, p)))
            if kind == "site" and name == "boosted":
                per.setdefault("site_boosted", []).append(w)
    for name in vals:
        res[f"{kind}_{name}_within"] = float(np.mean(vals[name]))
        res[f"{kind}_{name}_within_seeds"] = vals[name]
        res[f"{kind}_{name}_pooled"] = float(np.mean(pooled[name]))
sites = sorted(wraw)
mb = {k: np.mean([w[k] for w in per["site_boosted"]]) for k in sites}
dd = np.array([mb[k] - wraw[k] for k in sites])
rng = np.random.default_rng(1)
b = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
res["site_boosted_minus_raw_dhw"] = {"diff": float(dd.mean()), "ci": [float(x) for x in np.percentile(b, [2.5, 97.5])]}
json.dump(res, open("results/public_analogue.json", "w"), indent=1)
print(json.dumps(res, indent=1))
