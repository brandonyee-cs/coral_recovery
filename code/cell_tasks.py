"""Exhibits 3 and 4: cell-level prevalence under leave-one-site-out; next-visit forecast."""
import numpy as np, pandas as pd, json, sys
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "code")
from common import *

rows = load_rows(); c = load_cells(rows)
n_all = len(c); c = c[c.n >= MIN_CELL_N].reset_index(drop=True)
print("cells kept", len(c), "of", n_all, "sites", c.site_id.nunique())
site = c.site_id.values; yv = c.prev.values

def loso(make, feats):
    p = np.zeros(len(c)); b = np.zeros(len(c))
    for s in np.unique(site):
        tr, te = site != s, site == s
        b[te] = yv[tr].mean()
        if make is None: p[te] = b[te]; continue
        m = make().fit(c.loc[tr, feats], yv[tr]); p[te] = m.predict(c.loc[te, feats])
    return p, b

ridge = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
gbr = lambda: make_pipeline(SimpleImputer(strategy="median"),
                            GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42))
sets = {"dhw_only": ["dhw"], "thermal": ["dhw", "mean_dhw", "max_dhw"],
        "all_covariates": [f for f in CELL_COVARIATES], "all_plus_species_mix": CELL_COVARIATES + ["share_mcap"]}
out = {}
def report(name, p, b, y=yv, s=site):
    sk = skill(y, p, b)
    lo, hi, _ = site_cluster_bootstrap(s, lambda i: skill(y[i], p[i], b[i]))
    rho = spearmanr(p, y).statistic if (np.std(p) > 0 and name != "grand_mean") else float("nan")
    out[name] = dict(skill=round(float(sk), 5), ci=(round(float(lo), 5), round(float(hi), 5)), spearman=None if rho != rho else round(float(rho), 5))
    print(name, out[name])
p, b = loso(None, []); report("grand_mean", p, b)
for k, f in sets.items():
    report(f"ridge:{k}", *loso(ridge, f))
report("gbr:all_covariates", *loso(gbr, sets["all_covariates"]))
report("gbr:all_plus_species_mix", *loso(gbr, sets["all_plus_species_mix"]))

# Forecast: prevalence at the next visit from the current one (consecutive time index, same site)
c2 = c.set_index(["site_id", "time"])
recs = []
for (s, t), r in c2.iterrows():
    if (s, t + 1) in c2.index:
        n = c2.loc[(s, t + 1)]
        hist = c2.loc[s].loc[:t, "prev"].mean()
        recs.append(dict(site_id=s, t=t, prev_t=r.prev, hist=hist, prev_next=n.prev, dhw_next=n.dhw, dhw_t=r.dhw, d_dhw=n.dhw - r.dhw))
f = pd.DataFrame(recs); print("forecast pairs", len(f), "sites", f.site_id.nunique())
fs = f.site_id.values; fy = f.prev_next.values
def floso(feats):
    p = np.zeros(len(f)); b = np.zeros(len(f))
    for s in np.unique(fs):
        tr, te = fs != s, fs == s
        b[te] = fy[tr].mean()
        if not feats: p[te] = b[te]; continue
        m = Ridge(alpha=1.0).fit(f.loc[tr, feats], fy[tr]); p[te] = m.predict(f.loc[te, feats])
    return p, b
fout = {}
def freport(name, p, b):
    sk = skill(fy, p, b); lo, hi, _ = site_cluster_bootstrap(fs, lambda i: skill(fy[i], p[i], b[i]))
    fout[name] = dict(skill=round(float(sk), 5), ci=(round(float(lo), 5), round(float(hi), 5))); print("forecast", name, fout[name])
_, b = floso([])
freport("persistence (copy current visit)", f.prev_t.values, b)
freport("site history mean", f["hist"].values, b)
for name, feats in {"ridge: prev_t": ["prev_t"], "ridge: dhw_next": ["dhw_next"], "ridge: prev_t + dhw_next": ["prev_t", "dhw_next"],
                    "ridge: prev_t + d_dhw": ["prev_t", "d_dhw"]}.items():
    freport(name, *floso(feats))
print(json.dumps(dict(cell=out, forecast=fout), indent=1))
