"""Bay survey: boosted vs logistic vs raw DHW, within-site, with seeds and a paired site bootstrap.
Writes results/bay_visit_dhw.json (aggregates only)."""
import json, sys, warnings
import numpy as np, xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, "code")
from common import load_rows, ROW_COVARIATES

r = load_rows()
y = r.y.values
site = r.site_id.values
vis = r.time.values
X = r[ROW_COVARIATES].reset_index(drop=True)
Xf = X.fillna(X.median())


def xg(seed=42, spw=4.5):
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                             reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=spw,
                             random_state=seed, n_jobs=4, verbosity=0)


lg = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def oof(mk, Z, g):
    p = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(Z, y, g):
        p[te] = mk().fit(Z.iloc[tr], y[tr]).predict_proba(Z.iloc[te])[:, 1]
    return p


def wsite(p):
    return {k: roc_auc_score(y[site == k], p[site == k]) for k in np.unique(site) if 0 < y[site == k].mean() < 1}


def mean(d):
    return float(np.mean(list(d.values())))


out = {}
dhw = r.dhw.values.astype(float)
wd = wsite(dhw)
out["dhw_within_site"] = mean(wd)
pb = {}
for sd in (0, 1, 2):
    p = oof(lambda: xg(seed=42 + sd), X, site)
    pb[sd] = wsite(p)
    out[f"boosted_site_seed{sd}_within"] = mean(pb[sd])
    out[f"boosted_site_seed{sd}_pooled"] = float(roc_auc_score(y, p))
pl = oof(lg, Xf, site)
wl = wsite(pl)
out["logistic_site_within"] = mean(wl)
out["logistic_site_pooled"] = float(roc_auc_score(y, pl))
pv = oof(lg, Xf, vis)
out["logistic_visit_within"] = mean(wsite(pv))
out["logistic_visit_pooled"] = float(roc_auc_score(y, pv))
pvb = oof(lambda: xg(), X, vis)
out["boosted_visit_within"] = mean(wsite(pvb))
out["boosted_visit_pooled"] = float(roc_auc_score(y, pvb))
Xn = X.drop(columns=["dhw"])
out["boosted_no_dhw_site_within"] = mean(wsite(oof(lambda: xg(), Xn, site)))
rng = np.random.default_rng(1)
sites = sorted(wd)
wb_mean = {k: np.mean([pb[s][k] for s in pb]) for k in sites}


def boot(wa, wb_):
    d = np.array([wa[k] - wb_[k] for k in sites])
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    return {"diff": float(d.mean()), "ci": [float(x) for x in np.percentile(b, [2.5, 97.5])]}


out["boosted_minus_dhw_within"] = boot(wb_mean, wd)
out["logistic_minus_dhw_within"] = boot(wl, wd)
out["n_sites"] = len(sites)
json.dump(out, open("results/bay_visit_dhw.json", "w"), indent=1)
print(json.dumps(out, indent=1))
