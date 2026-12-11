"""Bay extras from audit round 2. Fixed before running.
 within-site AUC (mean over sites with both classes) for random folds and leave-one-site-out, boosted (paper settings, seed 0) and logistic; null of the pooled LOSO AUC for a constant (training-prevalence) predictor;
 logistic on one-hot cell x species (memoriser) with random folds and LOSO; paired site-bootstrap (500) of loss(boosted) - loss(logistic) and held-out(boosted) - held-out(logistic);
 ceiling estimators: plug-in full share, split-half share, leave-one-out share; share of positive-negative pairs within a profile;
 fingerprint ablation: boosted without the 2017 site-mean columns, and with species + degree heating weeks only (random and LOSO).
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "code"); sys.path.insert(0, ".")
from common import load_rows, ROW_COVARIATES, SEED, site_cluster_bootstrap
from clusterceiling import profile_ids, loo_ceiling
xg = lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=0.5, min_child_weight=5, gamma=0.05, scale_pos_weight=4.5, random_state=42, n_jobs=4, verbosity=0)
lr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000))
r = load_rows(); X = r[ROW_COVARIATES].reset_index(drop=True); y = r.y.values; site = r.site_id.values
def oof(mk, X, sp, sparse=False):
    p = np.full(len(y), np.nan)
    for tr, te in sp: p[te] = mk().fit(X[tr] if sparse else X.iloc[tr], y[tr]).predict_proba(X[te] if sparse else X.iloc[te])[:, 1]
    assert not np.isnan(p).any(); return p
RND = lambda: StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y); LOS = lambda: LeaveOneGroupOut().split(X, y, site)
def within(p):
    v = [roc_auc_score(y[site == s], p[site == s]) for s in np.unique(site) if 0 < y[site == s].mean() < 1]; return round(float(np.mean(v)), 4), len(v)
out = {}; P = {}
for nm, mk in [("boosted", xg), ("logistic", lr)]:
    P[nm] = (oof(mk, X, RND()), oof(mk, X, LOS()))
    out[nm] = {"random": round(float(roc_auc_score(y, P[nm][0])), 4), "loso": round(float(roc_auc_score(y, P[nm][1])), 4), "within_site_random": within(P[nm][0]), "within_site_loso": within(P[nm][1])}
    print(nm, out[nm], flush=True)
const = np.zeros(len(y))
for s in np.unique(site): const[site == s] = y[site != s].mean()
out["loso_null_constant_prevalence"] = round(float(roc_auc_score(y, const)), 4)
# memoriser: one-hot of cell x species
Xi = OneHotEncoder(handle_unknown="ignore").fit_transform(pd.DataFrame({"p": profile_ids(X).astype(str)}))
Xi = Xi.tocsr(); mm = lambda: LogisticRegression(max_iter=3000)
pr = oof(mm, Xi, RND(), sparse=True); pl = oof(mm, Xi, LOS(), sparse=True)
out["memoriser_onehot"] = {"random": round(float(roc_auc_score(y, pr)), 4), "loso": round(float(roc_auc_score(y, pl)), 4)}
# paired bootstrap
f1 = lambda i: (roc_auc_score(y[i], P["boosted"][0][i]) - roc_auc_score(y[i], P["boosted"][1][i])) - (roc_auc_score(y[i], P["logistic"][0][i]) - roc_auc_score(y[i], P["logistic"][1][i]))
f2 = lambda i: roc_auc_score(y[i], P["boosted"][1][i]) - roc_auc_score(y[i], P["logistic"][1][i])
for nm, f in [("loss_difference_boosted_minus_logistic", f1), ("heldout_difference_boosted_minus_logistic", f2)]:
    lo, hi, _ = site_cluster_bootstrap(site, f); out[nm] = {"est": round(float(f(np.arange(len(y)))), 4), "ci": [round(lo, 4), round(hi, 4)]}
# ceiling estimators
pid = profile_ids(X); g = pd.Series(pid); n = g.map(g.value_counts()).to_numpy(float); tot = pd.Series(y.astype(float)).groupby(pid).transform("sum").to_numpy()
out["ceiling_loo"] = round(float(loo_ceiling(y, pid)), 4); out["ceiling_plugin_full_share"] = round(float(roc_auc_score(y, tot / n)), 4)
rg = np.random.default_rng(0); half = rg.integers(0, 2, len(y)); sh = np.full(len(y), y.mean())
for h in (0, 1):
    m = half == h; o = ~m; t0 = pd.Series(y[o].astype(float)).groupby(pid[o]).sum(); c0 = pd.Series(o.astype(float)).groupby(pid).sum()
    ssum = pd.Series(y[o].astype(float)).groupby(pid[o]).sum().reindex(pid[m]).to_numpy(); cnt = pd.Series(1.0, index=np.arange(len(y)))[o].groupby(pid[o]).sum().reindex(pid[m]).to_numpy()
    v = np.where(np.isnan(cnt), y.mean(), ssum / np.where(np.isnan(cnt), 1, cnt)); sh[m] = v
out["ceiling_split_half"] = round(float(roc_auc_score(y, sh)), 4)
pos = pd.Series(y == 1).groupby(pid).sum().to_numpy(float); neg = pd.Series(y == 0).groupby(pid).sum().to_numpy(float)
out["share_pos_neg_pairs_within_profile"] = round(float((pos * neg).sum() / (y.sum() * (len(y) - y.sum()))), 4)
# fingerprint ablation
fp = ["coral_length_cm_mean", "coral_width_cm_mean", "coral_health_initial_mean", "coral_health_t1_mean", "coral_health_t2_mean"]
for nm, cols in [("boosted_without_2017_site_means", [c for c in ROW_COVARIATES if c not in fp]), ("boosted_species_dhw_only", ["species_code", "dhw"])]:
    Xa = r[cols].reset_index(drop=True)
    pa = oof(xg, Xa, StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xa, y)); pb = oof(xg, Xa, LeaveOneGroupOut().split(Xa, y, site))
    out[nm] = {"random": round(float(roc_auc_score(y, pa)), 4), "loso": round(float(roc_auc_score(y, pb)), 4)}; print(nm, out[nm], flush=True)
json.dump(out, open("results/bay_extra.json", "w"), indent=1); print(json.dumps(out, indent=1))
