"""Measure split leakage, dataset shortcuts and unseen campaigns with a simple model."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from smishing.baseline import build
from smishing.data import RESULTS, load_moz, near_duplicate_groups
from smishing.evaluation import (
    apply_platt, bootstrap, cross_validate, fit_platt, make_folds, metrics, split_indices, threshold_for_fpr,
)

MARKER = re.compile(r"<[^>]+>")
RECEIPT = re.compile(r"(?i)confirmad|saldo|ponto24\.|millennium|transac|codigo|trf\.")
REQUEST = re.compile(r"(?i)\b(?:mand|envi|transf|valor|dinheiro|emprest)")


def tfidf_scorer(texts, y):
    def fit_score(train, evaluate):
        model = build().fit(texts[train], y[train])
        return model.decision_function(texts[evaluate])
    return fit_score


def main():
    df = load_moz()
    y = df.y.to_numpy()
    groups = near_duplicate_groups(df.clean, 0.6)
    grouped, random = make_folds(y, groups), make_folds(y)
    clean = df.clean.to_numpy()
    without_markers = np.array([re.sub(r"\d+", " ", MARKER.sub(" ", t)) for t in clean])
    markers_only = np.array([" ".join(re.sub(r":.*>", ">", m) for m in MARKER.findall(t)) or "none" for t in clean])

    hard = np.array([bool(REQUEST.search(t)) and not RECEIPT.search(t) for t in df.text]) & (y == 0)
    runs = {
        "random split, raw text": (df.text.to_numpy(), random),
        "grouped split, raw text": (df.text.to_numpy(), grouped),
        "grouped split, masked text": (clean, grouped),
        "grouped split, markers and digits removed": (without_markers, grouped),
        "grouped split, markers only": (markers_only, grouped),
    }
    results = {"money_request_legitimate": int(hard.sum())}
    for name, (texts, fold) in runs.items():
        p, flagged = cross_validate(tfidf_scorer(texts, y), y, fold)
        results[name] = bootstrap(y, p, flagged, groups)
        results[name]["blocked_money_requests"] = int((flagged & hard).sum())
        results[name]["blocked_legitimate"] = int((flagged & (y == 0)).sum())
        print(name, json.dumps(results[name]))

        if name == "grouped split, masked text":
            review = df.loc[flagged & (y == 0), ["id", "text"]].assign(your_label="")
            path = RESULTS.parent / "data" / "review_blocked.csv"
            if not path.exists() or pd.read_csv(path).your_label.isna().all():
                review.to_csv(path, index=False)
            conflicts = pd.read_csv(RESULTS.parent / "data" / "label_conflicts.csv")
            copies = conflicts.loc[conflicts.similarity >= 0.7, "legitimate_id"]
            results["blocked_that_copy_a_scam"] = int(review.id.isin(copies).sum())

    repeated = {"random": [], "grouped": []}
    for seed in range(5):
        for name, g in (("random", None), ("grouped", groups)):
            p, flagged = cross_validate(tfidf_scorer(clean, y), y, make_folds(y, g, seed=seed))
            m = metrics(y, p, flagged)
            repeated[name].append({k: round(float(m[k]), 4) for k in ("pr_auc", "recall", "false_blocks_per_10k")})
    results["five_seeds_masked_text"] = repeated
    print(json.dumps(repeated, indent=1))

    rule = np.array(["<TELEFONE>" in t and bool(REQUEST.search(t)) and not RECEIPT.search(t) for t in clean])
    results["rule: number plus money request"] = {
        "precision": round(float(y[rule].mean()), 4),
        "recall": round(float(rule[y == 1].mean()), 4),
        "false_blocks_per_10k": round(float(1e4 * rule[y == 0].mean()), 1),
    }
    print("rule", results["rule: number plus money request"])

    scams = np.flatnonzero(y == 1)
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(clean[scams])
    campaign = KMeans(8, n_init=10, random_state=0).fit_predict(vectors)
    campaigns = []
    for c in range(8):
        held_out = scams[campaign == c]
        blocked = np.isin(groups, groups[held_out])
        train, validation, test = split_indices(grouped, 0)
        train = np.concatenate([train, test])
        train, validation = train[~blocked[train]], validation[~blocked[validation]]
        scores = tfidf_scorer(clean, y)(train, np.concatenate([validation, held_out]))
        platt = fit_platt(scores[: len(validation)], y[validation])
        p = apply_platt(platt, scores)
        threshold = threshold_for_fpr(p[: len(validation)], y[validation])
        campaigns.append(
            {"messages": len(held_out), "recall": round(float((p[len(validation):] >= threshold).mean()), 4),
             "scams_left_in_training": int(y[train].sum())}
        )
    results["held_out_campaigns"] = campaigns
    print("campaigns", campaigns)
    (RESULTS / "baseline.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
