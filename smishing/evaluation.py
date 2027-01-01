import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

MAX_FPR = 0.01


def make_folds(y, groups=None, n_splits=5, seed=0):
    if groups is None:
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    fold = np.empty(len(y), dtype=int)
    for i, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
        fold[test] = i
    return fold


def split_indices(fold, k):
    n = fold.max() + 1
    validation = (k + 1) % n
    return (
        np.flatnonzero((fold != k) & (fold != validation)),
        np.flatnonzero(fold == validation),
        np.flatnonzero(fold == k),
    )


def fit_platt(scores, y):
    return LogisticRegression(C=1e6).fit(np.reshape(scores, (-1, 1)), y)


def apply_platt(model, scores):
    return model.predict_proba(np.reshape(scores, (-1, 1)))[:, 1]


def threshold_for_fpr(p, y, max_fpr=MAX_FPR):
    """Lowest threshold that flags at most `max_fpr` of the legitimate messages."""
    legitimate = np.sort(p[y == 0])[::-1]
    allowed = int(np.floor(max_fpr * len(legitimate)))
    return float(np.nextafter(legitimate[allowed], 1))


def expected_calibration_error(p, y, bins=10):
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(abs(p[bucket == b].mean() - y[bucket == b].mean()) * (bucket == b).mean() for b in np.unique(bucket))
    )


def metrics(y, p, flagged):
    tp, fp = (flagged & (y == 1)).sum(), (flagged & (y == 0)).sum()
    return {
        "pr_auc": average_precision_score(y, p),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / (y == 1).sum(),
        "false_blocks_per_10k": 1e4 * fp / (y == 0).sum(),
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(p, y),
    }


def bootstrap(y, p, flagged, groups, rounds=1000, seed=0):
    """Point estimates with 95% intervals, resampling whole near-duplicate groups."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    samples = []
    for _ in range(rounds):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        samples.append(list(metrics(y[idx], p[idx], flagged[idx]).values()))
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    point = metrics(y, p, flagged)
    return {k: [round(float(v), 4) for v in (point[k], lo, hi)] for k, lo, hi in zip(point, low, high)}


def cross_validate(fit_score, y, fold):
    """`fit_score(train, evaluate)` returns one raw score per index in `evaluate`."""
    p, flagged = np.zeros(len(y)), np.zeros(len(y), dtype=bool)
    for k in range(fold.max() + 1):
        train, validation, test = split_indices(fold, k)
        scores = fit_score(train, np.concatenate([validation, test]))
        platt = fit_platt(scores[: len(validation)], y[validation])
        calibrated = apply_platt(platt, scores)
        threshold = threshold_for_fpr(calibrated[: len(validation)], y[validation])
        p[test] = calibrated[len(validation):]
        flagged[test] = p[test] >= threshold
    return p, flagged
