"""Compare models on the same folds: calibration, thresholds, error cost and external recall."""
import json

import numpy as np

from smishing.baseline import build
from smishing.data import RESULTS, ROOT, load_imc_portuguese, load_moz, near_duplicate_groups
from smishing.evaluation import (
    apply_platt, bootstrap, expected_calibration_error, fit_platt, make_folds, metrics, split_indices,
    threshold_for_fpr,
)

COSTS = (1, 10, 50)
PREVALENCE = 0.01


def tfidf_scores(df, external, y, fold):
    for k in range(5):
        train, _, _ = split_indices(fold, k)
        model = build().fit(df.clean.to_numpy()[train], y[train])
        yield model.decision_function(df.clean), model.decision_function(external.clean)


def xlmr_scores(spanish=0):
    for k in range(5):
        saved = np.load(ROOT / "data" / "scores" / f"xlmr_{spanish}_{k}.npz")
        yield saved["moz"], saved["external"]


def cheapest_threshold(p, y, cost):
    """Threshold with the lowest cost when one false block costs `cost` missed scams."""
    candidates = np.append(np.unique(p), 1.01)
    total = [cost * ((p >= t) & (y == 0)).sum() + ((p < t) & (y == 1)).sum() for t in candidates]
    return candidates[int(np.argmin(total))]


def evaluate(scores, y, fold, groups, external):
    n = len(y)
    p, uncalibrated, flagged = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
    by_cost = {c: np.zeros(n, dtype=bool) for c in COSTS}
    external_flagged = []
    for k, (moz, outside) in enumerate(scores):
        _, validation, test = split_indices(fold, k)
        platt = fit_platt(moz[validation], y[validation])
        calibrated = apply_platt(platt, moz)
        threshold = threshold_for_fpr(calibrated[validation], y[validation])
        p[test], flagged[test] = calibrated[test], calibrated[test] >= threshold
        uncalibrated[test] = 1 / (1 + np.exp(-moz[test]))
        for c in COSTS:
            by_cost[c][test] = calibrated[test] >= cheapest_threshold(calibrated[validation], y[validation], c)
        external_flagged.append(apply_platt(platt, outside) >= threshold)

    result = bootstrap(y, p, flagged, groups)
    result["ece_before_calibration"] = round(expected_calibration_error(uncalibrated, y), 4)
    recall, false_rate = result["recall"][0], result["false_blocks_per_10k"][0] / 1e4
    result["precision_if_1_percent_are_scams"] = round(
        recall * PREVALENCE / (recall * PREVALENCE + false_rate * (1 - PREVALENCE)), 4
    )
    result["by_cost_of_a_false_block"] = {
        str(c): {m: round(float(metrics(y, p, f)[m]), 4) for m in ("recall", "precision", "false_blocks_per_10k")}
        for c, f in by_cost.items()
    }
    caught = np.array(external_flagged)
    result["external_recall"] = {
        "all": round(float(caught.mean()), 4),
        "lowest_and_highest_fold": [round(float(v), 4) for v in (caught.mean(1).min(), caught.mean(1).max())],
        "with_link": round(float(caught[:, external.has_link].mean()), 4),
        "without_link": round(float(caught[:, ~external.has_link].mean()), 4),
        "by_type": {
            t: {"messages": int((external.scam_type == t).sum()),
                "recall": round(float(caught[:, external.scam_type == t].mean()), 4)}
            for t in external.scam_type.value_counts().index
        },
    }
    return result, flagged


def main():
    df, external = load_moz(), load_imc_portuguese()
    y = df.y.to_numpy()
    groups = near_duplicate_groups(df.clean, 0.6)
    fold = make_folds(y, groups)
    results, decisions = {}, {}
    for name, scores in (("tfidf", tfidf_scores(df, external, y, fold)), ("xlmr", xlmr_scores())):
        results[name], decisions[name] = evaluate(scores, y, fold, groups, external)
        print(name, json.dumps(results[name], indent=1))
    a, b = decisions["tfidf"] == (y == 1), decisions["xlmr"] == (y == 1)
    results["only_one_model_right"] = {"tfidf": int((a & ~b).sum()), "xlmr": int((b & ~a).sum())}
    print(results["only_one_model_right"])
    (RESULTS / "models.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
