"""Exploratory: paired difference in forecast skill, prev_t + d_dhw minus prev_t alone, site-cluster bootstrap."""
import numpy as np, pandas as pd, sys
from sklearn.linear_model import Ridge
sys.path.insert(0, "code")
from common import *
rows = load_rows(); c = load_cells(rows); c = c[c.n >= MIN_CELL_N]
c2 = c.set_index(["site_id", "time"]); recs = []
for (s, t), r in c2.iterrows():
    if (s, t + 1) in c2.index:
        n = c2.loc[(s, t + 1)]; recs.append(dict(site_id=s, prev_t=r.prev, prev_next=n.prev, d_dhw=n.dhw - r.dhw))
f = pd.DataFrame(recs); fs = f.site_id.values; fy = f.prev_next.values
def pred(feats):
    p = np.zeros(len(f)); b = np.zeros(len(f))
    for s in np.unique(fs):
        tr, te = fs != s, fs == s; b[te] = fy[tr].mean()
        m = Ridge(alpha=1.0).fit(f.loc[tr, feats], fy[tr]); p[te] = m.predict(f.loc[te, feats])
    return p, b
p1, b = pred(["prev_t"]); p2, _ = pred(["prev_t", "d_dhw"])
d = lambda i: skill(fy[i], p2[i], b[i]) - skill(fy[i], p1[i], b[i])
print("diff", round(float(d(np.arange(len(f)))), 5), site_cluster_bootstrap(fs, d))
m = Ridge(alpha=1.0).fit(f[["prev_t", "d_dhw"]], fy); print("coef prev_t, d_dhw", m.coef_.round(5), "intercept", round(float(m.intercept_), 5))
print("sd d_dhw", f.d_dhw.std().round(4), "corr(prev_t, prev_next)", np.corrcoef(f.prev_t, fy)[0,1].round(3))
