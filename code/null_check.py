"""Null level of the leave-one-out share AUC under random labels for few large clusters, and the share of bay records in profiles of 30 or more (audit round 2). Seeded."""
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, "code"); sys.path.insert(0, ".")
from clusterceiling import loo_ceiling, profile_ids
from common import load_rows, ROW_COVARIATES
rg = np.random.default_rng(0); out = {}
for k, n in [(3, 100), (5, 100), (10, 100), (100, 10), (300, 3)]:
    v = [loo_ceiling(rg.integers(0, 2, k * n), np.repeat(np.arange(k), n)) for _ in range(200)]; out[f"{k}x{n}"] = round(float(np.mean(v)), 3)
r = load_rows(); pid = profile_ids(r[ROW_COVARIATES].reset_index(drop=True)); sz = pd.Series(pid).map(pd.Series(pid).value_counts())
out["bay_share_records_in_profiles_ge30"] = round(float((sz >= 30).mean()), 4); out["bay_profiles"] = int(len(set(pid)))
print(out); json.dump(out, open("results/null_check.json", "w"))
