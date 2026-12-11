"""Simulation: when does the random-split score reach the recall ceiling? Fixed before running.
 clusters G=150; records per cluster n in {3,10,30,100}; latent ICC in {0.1,0.3,0.6}; within-cluster covariate effect beta in {0,1,2}; 5 replicates.
 y_ig ~ Bernoulli(sigmoid(u_g + beta z_ig)),  u_g ~ N(0, s2),  s2 = ICC/(1-ICC) * pi^2/3
 covariates: x1_g = u_g + N(0,tau^2) with tau in {0.5 informative, 3 weak} (cluster-constant), x2_g ~ N(0,1) (cluster-constant, noise), z_ig ~ N(0,1) (varies within cluster)
 learner: XGBoost, 60 trees, depth 4. Five folds: random vs cluster-held-out. Reports AUC of random folds, held-out folds, LOO cluster-share ceiling,
 and the oracle AUC of the true probability sigmoid(u_g + beta z_ig).
"""
import numpy as np, pandas as pd, xgboost as xgb, json, sys, itertools
sys.path.insert(0, ".")
from sklearn.metrics import roc_auc_score
from clusterceiling import loo_ceiling, split_gap
rows = []
for icc, n, beta, tau, rep in itertools.product([0.1, 0.3, 0.6], [3, 10, 30, 100], [0.0, 1.0, 2.0], [0.5, 3.0], range(5)):
    setting_id = len(rows); rng = np.random.default_rng(777000 + setting_id); G = 150
    s2 = icc / (1 - icc) * np.pi ** 2 / 3; u = rng.normal(0, np.sqrt(s2), G)
    g = np.repeat(np.arange(G), n); z = rng.normal(size=G * n)
    p = 1 / (1 + np.exp(-(u[g] + beta * z))); y = (rng.random(G * n) < p).astype(int)
    X = pd.DataFrame({"x1": (u + tau * rng.normal(size=G))[g], "x2": rng.normal(size=G)[g], "z": z})
    mkm = lambda: xgb.XGBClassifier(n_estimators=60, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=1, n_jobs=2, verbosity=0)
    r = split_gap(X, y, g, mkm, seed=rep)
    rows.append({"icc": icc, "n": n, "beta": beta, "tau": tau, "rep": rep, "random": r["random_auc"], "held": r["grouped_auc"],
                 "ceiling_loo": loo_ceiling(y, g), "oracle_prob": float(roc_auc_score(y, p)), "oracle_cluster": float(roc_auc_score(y, u[g]))})
    if rep == 4: print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/simulation.csv", index=False)
