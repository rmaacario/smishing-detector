import numpy as np

from smishing.data import near_duplicate_groups
from smishing.evaluation import make_folds, split_indices, threshold_for_fpr


def test_groups_never_cross_folds():
    rng = np.random.default_rng(0)
    groups = rng.integers(60, size=300)
    y = (groups % 4 == 0).astype(int)
    fold = make_folds(y, groups)
    for k in range(5):
        train, validation, test = split_indices(fold, k)
        assert not set(groups[train]) & set(groups[test])
        assert not set(groups[validation]) & set(groups[test])
        assert len(train) + len(validation) + len(test) == 300


def test_threshold_respects_limit():
    p, y = np.linspace(0, 1, 1000), np.zeros(1000, dtype=int)
    assert (p >= threshold_for_fpr(p, y, 0.01)).sum() == 10


def test_same_template_shares_a_group():
    texts = ["manda o valor para <TELEFONE> ok", "Manda o valor para <TELEFONE>, ok", "bom dia familia"]
    groups = near_duplicate_groups(texts, 0.6)
    assert groups[0] == groups[1] != groups[2]
