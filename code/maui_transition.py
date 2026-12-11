"""Maui colony tracking (public, CC0; McCarthy et al. 2024, Zenodo 10966510). Fixed before running.
  pairs     consecutive surveys of the same genet (2014, 2015, 2017, 2019, 2021); 'Too small to assess' dropped
  recovery  severity >= S2 now -> <= S1 at the next survey ; onset  severity <= S1 now -> >= S2
  models    A: severity_t, species, interval years
            B: A + log colony area, log surface/planar area ratio, log perimeter/sqrt(area)
            C: A + bleaching_extent_t (finer own state)
            D: B + next-year dummies (timing of heat events)
  scoring   leave-one-site-out pooled AUC (6 sites); CI = genet-clustered bootstrap (6 sites cannot support site-level intervals);
            plus random-record and genet-grouped 5-fold AUC for model D to repeat the split comparison.
"""
import numpy as np, pandas as pd, sys, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "code"); from common import site_cluster_bootstrap, SEED
d = pd.read_csv("data/public/All_sites_bleaching_by_genet.csv")
d = d[d.bleaching_severity.isin(["S0", "S1", "S2", "S3"])].copy()
d["sev"] = d.bleaching_severity.str[1].astype(int); d["year"] = d["TagLab.Date"].astype(int)
d = d.sort_values(["ind", "year"]); g = d.groupby("ind")
n = d.assign(sev_next=g.sev.shift(-1), year_next=g.year.shift(-1)).dropna(subset=["sev_next"]).copy()
n["interval"] = n.year_next - n.year
n["log_area"] = np.log(n.total_area); n["log_sa"] = np.log(n.total_surf_area / n.total_area); n["log_per"] = np.log(n.total_perimeter / np.sqrt(n.total_area))
for s in sorted(n.species.unique())[1:]: n["sp_" + s] = (n.species == s).astype(int)
for yv in (2015, 2017, 2019, 2021)[1:]: n[f"yn_{yv}"] = (n.year_next == yv).astype(int)
n["n_2015"] = (n.year_next == 2015).astype(int)
spc = [c for c in n.columns if c.startswith("sp_")]; yc = [c for c in n.columns if c.startswith("yn_")] + ["n_2015"]
A = ["sev", "interval"] + spc; B = A + ["log_area", "log_sa", "log_per"]; C = A + ["bleaching_extent"]; D = B + yc
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
out = {}
for name, sel, lab in [("recovery", n.sev >= 2, lambda x: x.sev_next <= 1), ("onset", n.sev <= 1, lambda x: x.sev_next >= 2)]:
    z = n[sel].reset_index(drop=True); y = lab(z).astype(int).values; site = z.site.values; gen = z.ind.values  # the file's tagged-colony identifier (site_species_genet); clonal dependence among ramets is not modelled
    R = {"pairs": len(z), "colonies": int(z.ind.nunique()), "rate": round(float(y.mean()), 3)}
    P = {}
    for mname, cols in [("A", A), ("B", B), ("C", C), ("D", D)]:
        p = np.zeros(len(z))
        for s in np.unique(site):
            te = site == s; p[te] = mk().fit(z.loc[~te, cols], y[~te]).predict_proba(z.loc[te, cols])[:, 1]
        P[mname] = p; auc = roc_auc_score(y, p); lo, hi, _ = site_cluster_bootstrap(gen, lambda i: roc_auc_score(y[i], p[i]))
        R[mname] = {"loso_auc": round(float(auc), 4), "ci_colony_boot": [round(lo, 4), round(hi, 4)]}
    for mname in ["B", "C", "D"]:
        f = lambda i, m=mname: roc_auc_score(y[i], P[m][i]) - roc_auc_score(y[i], P["A"][i])
        lo, hi, _ = site_cluster_bootstrap(gen, f); R[mname]["diff_vs_A"] = [round(float(f(np.arange(len(z)))), 4), round(lo, 4), round(hi, 4)]
    # split comparison with model D
    def oof(splits):
        p = np.zeros(len(z))
        for tr, te in splits: p[te] = mk().fit(z.loc[tr, D], y[tr]).predict_proba(z.loc[te, D])[:, 1]
        return round(float(roc_auc_score(y, p)), 4)
    R["D_split_compare"] = {"random_records": oof(StratifiedKFold(5, shuffle=True, random_state=SEED).split(z, y)),
                            "grouped_by_genet": oof(GroupKFold(5).split(z, y, gen)), "leave_site_out": R["D"]["loso_auc"]}
    out[name] = R; print(name, json.dumps(R), flush=True)
json.dump(out, open("results/maui_transition.json", "w"), indent=1)
