"""Deep analysis on the public global bleaching database. Fixed before running. Same label/covariates/model as gcbd_audit.py.
A  baselines   under random / country-held-out / program-held-out: (i) logistic on TSA_DHW only, (ii) logistic on thermal set
               [TSA_DHW, SSTA_DHW, TSA_DHWMax, SSTA_DHWMax, Temperature_Maximum] + Depth_m, (iii) XGBoost, all 42 covariates.
B  distance    country-held-out 5-fold; AUC of test rows binned by great-circle km to nearest training site:
               [0,10) [10,50) [50,200) [200,1000) [1000,inf).
C  forward     expanding window: train on years < T, test year T, T = 2010..2019; pooled and per-year AUC.
D  dose-resp.  per country with >= 300 labelled rows and both classes: ICC of y by site (one-way ANOVA estimator), in-sample site-mean AUC (ceiling),
               random 5-fold AUC, site-held-out 5-fold AUC (XGBoost, 100 trees); Spearman of (random - site-held) with ICC, across countries.
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import BallTree
sys.path.insert(0, "code"); from common import SEED

d = pd.read_csv("data/public/global_bleaching_environmental.csv", low_memory=False, na_values=["nd"])
d = d.dropna(subset=["Percent_Bleaching"]).reset_index(drop=True)
d["y"] = (d.Percent_Bleaching > 0).astype(int); d["exposure_code"] = d.Exposure.astype("category").cat.codes
drop = {"Site_ID","Sample_ID","Data_Source","Ocean_Name","Reef_ID","Realm_Name","Ecoregion_Name","Country_Name","State_Island_Province_Name",
        "City_Town_Name","Site_Name","Exposure","Substrate_Name","Percent_Cover","Bleaching_Level","Percent_Bleaching","Date","Site_Comments",
        "Sample_Comments","Bleaching_Comments","y","Date_Day"}
feat = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
thermal = ["TSA_DHW", "SSTA_DHW", "TSA_DHWMax", "SSTA_DHWMax", "Temperature_Maximum", "Depth_m"]
for c in thermal + ["TSA_DHW"]: assert c in d.columns, c
y = d.y.values; res = {}
def xg(n=200):
    return xgb.XGBClassifier(n_estimators=n, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05,
        reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=1.0, random_state=42, n_jobs=4, verbosity=0)
def lr(): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
def oof(mk, cols, splits, idx=None):
    X = d[cols]; p = np.full(len(y), np.nan)
    for tr, te in splits: p[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    assert not np.isnan(p).any(); return p
rnd = lambda: StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, y)
cty = lambda: GroupKFold(5).split(d, y, d.Country_Name)
# ---- A
A = {}
for rule, mk_split in [("random", rnd), ("country", cty)]:
    A[rule] = {n: round(float(roc_auc_score(y, oof(m, c, mk_split()))), 4) for n, m, c in
               [("logit_TSA_DHW", lr, ["TSA_DHW"]), ("logit_thermal", lr, thermal), ("xgb_all", xg, feat)]}
src = d.Data_Source.values; A["program"] = {}
for n, m, c in [("logit_TSA_DHW", lr, ["TSA_DHW"]), ("logit_thermal", lr, thermal), ("xgb_all", xg, feat)]:
    p = np.full(len(y), np.nan)
    for s in np.unique(src):
        te = src == s; p[te] = m().fit(d.loc[~te, c], y[~te]).predict_proba(d.loc[te, c])[:, 1]
    A["program"][n] = {"Reef_Check_auc": round(float(roc_auc_score(y[src == "Reef_Check"], p[src == "Reef_Check"])), 4),
                       "pooled_auc": round(float(roc_auc_score(y, p)), 4)}
res["A_baselines"] = A; print("A", json.dumps(A), flush=True)
# ---- B
rad = np.radians(d[["Latitude_Degrees", "Longitude_Degrees"]].values); dist = np.full(len(d), np.nan); p = np.full(len(y), np.nan)
for tr, te in cty():
    tree = BallTree(rad[tr], metric="haversine"); dist[te] = tree.query(rad[te], k=1)[0][:, 0] * 6371.0
    p[te] = xg().fit(d.loc[tr, feat], y[tr]).predict_proba(d.loc[te, feat])[:, 1]
bins = [0, 10, 50, 200, 1000, 1e9]; B = {}
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (dist >= lo) & (dist < hi)
    B[f"{lo}-{hi if hi<1e9 else 'inf'}km"] = {"n": int(m.sum()), "auc": round(float(roc_auc_score(y[m], p[m])), 4) if len(np.unique(y[m])) == 2 else None}
res["B_distance"] = B; print("B", json.dumps(B), flush=True)
# ---- C
C = {}; ps, ys = [], []
for T in range(2010, 2020):
    tr = (d.Date_Year < T).values; te = (d.Date_Year == T).values
    if te.sum() < 100 or len(np.unique(y[te])) < 2: continue
    q = xg().fit(d.loc[tr, feat], y[tr]).predict_proba(d.loc[te, feat])[:, 1]
    C[T] = {"n_test": int(te.sum()), "auc": round(float(roc_auc_score(y[te], q)), 4)}; ps.append(q); ys.append(y[te])
C["pooled"] = round(float(roc_auc_score(np.concatenate(ys), np.concatenate(ps))), 4)
res["C_forward"] = C; print("C", json.dumps(C), flush=True)
# ---- D
rows = []
for c, g in d.groupby("Country_Name"):
    if len(g) < 300 or g.y.nunique() < 2 or g.Site_ID.nunique() < 10: continue
    gi = g.index.values; yy = y[gi]
    # ICC (one-way ANOVA estimator) of y by site
    grp = g.groupby("Site_ID").y; k = grp.ngroups; N = len(g); ni = grp.size().values; mi = grp.mean().values; gm = yy.mean()
    msb = (ni * (mi - gm) ** 2).sum() / (k - 1); msw = ((yy - g.Site_ID.map(grp.mean()).values) ** 2).sum() / (N - k)
    n0 = (N - (ni ** 2).sum() / N) / (k - 1); icc = (msb - msw) / (msb + (n0 - 1) * msw) if (msb + (n0 - 1) * msw) > 0 else np.nan
    ceil = roc_auc_score(yy, g.groupby("Site_ID").y.transform("mean"))
    X = d.loc[gi, feat].reset_index(drop=True)
    def cv(splits):
        pp = np.full(N, np.nan)
        for tr, te in splits:
            if len(np.unique(yy[tr])) < 2: return np.nan
            pp[te] = xg(100).fit(X.iloc[tr], yy[tr]).predict_proba(X.iloc[te])[:, 1]
        return roc_auc_score(yy, pp)
    a_r = cv(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, yy)); a_s = cv(GroupKFold(5).split(X, yy, g.Site_ID.values))
    rows.append({"country": c, "n": N, "sites": k, "icc": icc, "ceiling": ceil, "random": a_r, "site_held": a_s})
_n_all = len(rows); D = pd.DataFrame(rows).dropna(); print("countries dropped for a single-class training fold or undefined ICC:", _n_all - len(D), flush=True); D["gap"] = D.random - D.site_held
res["D_countries"] = len(D)
for a, b in [("gap", "icc"), ("random", "ceiling"), ("site_held", "icc")]:
    r = spearmanr(D[a], D[b]); res[f"D_spearman_{a}_vs_{b}"] = [round(float(r.statistic), 3), round(float(r.pvalue), 4)]
print("D", json.dumps({k: v for k, v in res.items() if k.startswith("D")}), flush=True)
D.round(4).to_csv("results/gcbd_deep_countries.csv", index=False)
json.dump(res, open("results/gcbd_deep.json", "w"), indent=1)
