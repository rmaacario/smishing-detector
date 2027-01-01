"""Add Spanish scams to training and measure recall on unseen Portuguese scams and new false blocks."""
import json
import re

import numpy as np

from smishing.baseline import build
from smishing.data import (
    RESULTS, load_imc_portuguese, load_imc_spanish, load_moz, model_text, near_duplicate_groups,
)
from smishing.evaluation import apply_platt, bootstrap, fit_platt, make_folds, split_indices
from scripts.evaluate import cheapest_threshold, xlmr_scores

COST = 10
COMPANY = r"(?i)cliente|millennium|\bbci\b|\bbim\b|standard bank|movitel|vodacom|tmcel|m-pesa e facil|ponto24\."


RECEIPT = r"(?i)confirmad|saldo|ponto24\.|millennium|transac|codigo|trf\."
REQUEST = r"(?i)\b(?:mand|envi|transf|valor|dinheiro|emprest)"


def interval(values, groups, rounds=1000, seed=0):
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    means = [
        values[np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])].mean()
        for _ in range(rounds)
    ]
    return [round(float(v), 4) for v in (values.mean(), *np.percentile(means, [2.5, 97.5]))]


def rule(clean, raw):
    """A mobile number plus a money request, unless it reads like a receipt."""
    return (clean.str.contains("<TELEFONE>") & clean.str.contains(REQUEST) & ~raw.str.contains(RECEIPT)).to_numpy()


def summarize(scores, df, y, fold, external):
    p, flagged, caught = np.zeros(len(y)), np.zeros(len(y), dtype=bool), []
    for k, (moz, outside) in enumerate(scores):
        _, validation, test = split_indices(fold, k)
        platt = fit_platt(moz[validation], y[validation])
        calibrated = apply_platt(platt, moz)
        threshold = cheapest_threshold(calibrated[validation], y[validation], COST)
        p[test], flagged[test] = calibrated[test], calibrated[test] >= threshold
        caught.append(apply_platt(platt, outside) >= threshold)
    caught = np.array(caught)
    linked = df.clean.str.contains("<LINK").to_numpy() & (y == 0)
    company = df.text.str.contains(COMPANY).to_numpy() & (y == 0)
    m = bootstrap(y, p, flagged, near_duplicate_groups(df.clean, 0.6))
    outside_groups = near_duplicate_groups(external.clean, 0.6)
    return {
        **{k: m[k] for k in ("pr_auc", "recall", "precision", "false_blocks_per_10k")},
        "external_recall": interval(caught.mean(0), outside_groups),
        "external_by_fold": caught.mean(1).round(3).tolist(),
        "external_with_link": round(float(caught[:, external.has_link].mean()), 4),
        "external_without_link": round(float(caught[:, ~external.has_link].mean()), 4),
        "blocked_legitimate_with_link": f"{int((flagged & linked).sum())}/{int(linked.sum())}",
        "blocked_company_messages": f"{int((flagged & company).sum())}/{int(company.sum())}",
    }


def tfidf_scores(moz_text, y, fold, extra_text, outside_text):
    for k in range(5):
        train, _, _ = split_indices(fold, k)
        x = np.concatenate([moz_text[train], extra_text])
        model = build().fit(x, np.concatenate([y[train], np.ones(len(extra_text), dtype=int)]))
        yield model.decision_function(moz_text), model.decision_function(outside_text)


def main():
    df, external = load_moz(), load_imc_portuguese()
    y = df.y.to_numpy()
    fold = make_folds(y, near_duplicate_groups(df.clean, 0.6))
    spanish = load_imc_spanish(10_000, external)
    print("Spanish templates available:", len(spanish))
    moz_text, outside_text = model_text(df.clean), model_text(external.clean)
    strip = np.vectorize(lambda t: re.sub(r"<LINK>", " ", t), otypes=[object])
    flagged = rule(df.clean, df.text)
    b = bootstrap(y, flagged.astype(float), flagged, near_duplicate_groups(df.clean, 0.6))
    results = {"rule": {
        **{k: b[k] for k in ("recall", "precision", "false_blocks_per_10k")},
        "external_recall": interval(rule(external.clean, external.text).astype(float),
                                    near_duplicate_groups(external.clean, 0.6)),
    }}
    print("rule", json.dumps(results["rule"]))
    for size in (0, 100, 600, len(spanish)):
        extra = model_text(spanish.clean.head(size))
        results[f"tfidf +{size}"] = summarize(tfidf_scores(moz_text, y, fold, extra, outside_text), df, y, fold, external)
        print(size, json.dumps(results[f"tfidf +{size}"]), flush=True)
    extra = model_text(spanish.clean.head(600))
    results["tfidf +600, links hidden"] = summarize(
        tfidf_scores(strip(moz_text), y, fold, strip(extra), strip(outside_text)), df, y, fold, external)
    print("no links", json.dumps(results["tfidf +600, links hidden"]))
    for size in (0, 600):
        results[f"xlmr +{size}"] = summarize(xlmr_scores(size), df, y, fold, external)
        print("xlmr", size, json.dumps(results[f"xlmr +{size}"]))
    (RESULTS / "broaden.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
