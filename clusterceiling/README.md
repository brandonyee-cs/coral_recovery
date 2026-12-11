# clusterceiling

Model-free checks for random-split evaluation on clustered data (draft, not yet released).

```python
from clusterceiling import report
import xgboost as xgb
make = lambda: xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.08, n_jobs=2, verbosity=0)
print(report(X, y, groups, make))   # X: covariate table, y: 0/1 labels, groups: cluster id per record
```

`report` returns the number of clusters, records per cluster, the share of covariate columns constant within clusters, the share of distinct covariate rows, the leave-one-out recall ceiling (by cluster and by identical covariate profile), the share of records in profiles of ten or more, the random-fold and cluster-held-out pooled AUC, and their difference.

Read the ceiling as an upper bound only when `share_in_profiles_ge10` is high. Tests: `python -m pytest tests_cc`.
