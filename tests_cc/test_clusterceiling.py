import numpy as np, pandas as pd, sys
sys.path.insert(0, ".")
from clusterceiling import loo_ceiling, constant_share, distinct_profile_share
def test_singletons_get_chance():
    y = np.array([0, 1, 0, 1]); g = np.arange(4)
    assert abs(loo_ceiling(y, g) - 0.5) < 1e-12
def test_pure_clusters_give_one():
    g = np.repeat(np.arange(6), 10); y = (g % 2 == 0).astype(int)
    assert loo_ceiling(y, g) == 1.0
def test_constant_share_and_profiles():
    g = np.repeat([0, 1], 5); X = pd.DataFrame({"a": g * 2.0, "b": np.arange(10)})
    assert constant_share(X, g) == 0.5 and distinct_profile_share(X) == 1.0
def test_ceiling_matches_closed_form_two_clusters():
    g = np.repeat([0, 1], 4); y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    # cluster 0: three 1s one 0 ; cluster 1: three 0s one 1 ; LOO shares: pos in c0 -> 2/3, neg in c0 -> 1; pos in c1 -> 0, neg in c1 -> 1/3
    assert abs(loo_ceiling(y, g) - 0.5625) < 1e-12
def test_profile_ids_and_report_keys():
    from clusterceiling import profile_ids
    X = pd.DataFrame({"a": [1, 1, 2, 2, 3], "b": [0, 0, 0, 1, 1]})
    pid = profile_ids(X); assert pid[0] == pid[1] and len(set(pid)) == 4

def test_single_class_and_nan_groups_raise():
    import pytest
    with pytest.raises(ValueError):
        loo_ceiling(np.zeros(6), np.repeat([0, 1], 3))
    with pytest.raises(ValueError):
        loo_ceiling(np.array([0, 1, 0, 1]), np.array([0, 0, np.nan, 1]))
    with pytest.raises(ValueError):
        constant_share(pd.DataFrame({"a": [1, 2, 3, 4]}), np.array([0, 0, np.nan, 1]))

def test_split_gap_noise_is_near_chance_and_report_keys():
    from sklearn.linear_model import LogisticRegression
    from clusterceiling import split_gap, report
    rng = np.random.default_rng(0); g = np.repeat(np.arange(60), 10); X = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)}); y = rng.integers(0, 2, 600)
    r = split_gap(X, y, g, lambda: LogisticRegression(), seed=1)
    assert 0.4 < r["random_auc"] < 0.6 and 0.4 < r["grouped_auc"] < 0.6
    rep = report(X, y, g, lambda: LogisticRegression(), seed=1)
    for k in ["n", "clusters", "records_per_cluster", "constant_share", "distinct_profile_share", "loo_ceiling", "profile_loo_ceiling", "share_in_profiles_ge10", "random_auc", "grouped_auc", "gap", "random_minus_ceiling"]:
        assert k in rep
