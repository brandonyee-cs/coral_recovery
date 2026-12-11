"""Colony-level transition on the Kaneohe file. Fixed before fitting.
  pairs      same pointID at consecutive visits (t, t+1); pointID-visit duplicates dropped
  recovery   among colonies with status_t >= 2: y = 1 if status_{t+1} <= 1     (primary)
  onset      among colonies with status_t <= 1: y = 1 if status_{t+1} >= 2     (secondary, same code)
  model A    logistic regression on status_t, species code, visit t
  model B    A + site-visit covariates: dhw_t, change in dhw (t+1 minus t), depth_m, mean_dhw, max_dhw, g/day2_mean
  scoring    leave-one-site-out pooled AUC, site-clustered bootstrap (500) for A, B and B minus A
"""
import numpy as np, pandas as pd, sys, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code")
from common import load_rows, site_cluster_bootstrap

r = load_rows()
r["sp"] = r["sub"].astype("category").cat.codes
r = r.drop_duplicates(["pointID", "time"], keep=False)
cell = r.groupby("cell").first()[["dhw"]].rename(columns={"dhw": "dhw_t"})
a = r[["pointID", "site_id", "time", "status", "sp", "dhw", "mean_dhw", "max_dhw", "depth_m", "g/day2_mean"]].copy()
b = r[["pointID", "time", "status", "dhw"]].copy(); b["time"] -= 1
m = a.merge(b, on=["pointID", "time"], suffixes=("", "_next"))
m["d_dhw"] = m.dhw_next - m.dhw
m = m.rename(columns={"dhw": "dhw_t", "g/day2_mean": "sed"})
featA = ["status", "sp", "time"]; featB = featA + ["dhw_t", "d_dhw", "depth_m", "mean_dhw", "max_dhw", "sed"]
def mk(): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
out = {"pairs_total": len(m)}
for name, sel, lab in [("recovery", m.status >= 2, lambda d: (d.status_next <= 1)), ("onset", m.status <= 1, lambda d: (d.status_next >= 2))]:
    d = m[sel].reset_index(drop=True); y = lab(d).astype(int).values; site = d.site_id.values
    pA = np.zeros(len(d)); pB = np.zeros(len(d))
    for s in np.unique(site):
        tr, te = site != s, site == s
        if len(np.unique(y[tr])) < 2: raise ValueError("single class in training")
        pA[te] = mk().fit(d.loc[tr, featA], y[tr]).predict_proba(d.loc[te, featA])[:, 1]
        pB[te] = mk().fit(d.loc[tr, featB], y[tr]).predict_proba(d.loc[te, featB])[:, 1]
    aA, aB = roc_auc_score(y, pA), roc_auc_score(y, pB)
    ci = lambda f: site_cluster_bootstrap(site, f)[:2]
    out[name] = dict(n=len(d), sites=int(len(np.unique(site))), rate=float(y.mean()), auc_A=aA, auc_B=aB, diff=aB - aA,
        ci_A=ci(lambda i: roc_auc_score(y[i], pA[i])), ci_B=ci(lambda i: roc_auc_score(y[i], pB[i])),
        ci_diff=ci(lambda i: roc_auc_score(y[i], pB[i]) - roc_auc_score(y[i], pA[i])))
    print(name, json.dumps(out[name]), flush=True)
print(json.dumps(out, indent=1))
