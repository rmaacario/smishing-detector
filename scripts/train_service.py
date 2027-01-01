"""Train the model used by the API: TF-IDF with Mozambican data plus 600 Spanish scams."""
import hashlib

import joblib
import numpy as np

from scripts.evaluate import cheapest_threshold
from smishing.baseline import build
from smishing.data import (
    ROOT, load_imc_portuguese, load_imc_spanish, load_moz, model_text, near_duplicate_groups,
)
from smishing.evaluation import apply_platt, fit_platt, make_folds

BLOCK_COST, REVIEW_COST = 10, 0.1


def main():
    df = load_moz()
    y = df.y.to_numpy()
    fold = make_folds(y, near_duplicate_groups(df.clean, 0.6))
    text, extra = model_text(df.clean), model_text(load_imc_spanish(600, load_imc_portuguese()).clean)
    train, validation = fold != 1, fold == 1
    model = build().fit(
        np.concatenate([text[train], extra]), np.concatenate([y[train], np.ones(len(extra), dtype=int)])
    )
    scores = model.decision_function(text[validation])
    platt = fit_platt(scores, y[validation])
    p = apply_platt(platt, scores)
    block = float(cheapest_threshold(p, y[validation], BLOCK_COST))
    review = min(float(cheapest_threshold(p, y[validation], REVIEW_COST)), block)
    path = ROOT / "data" / "model.joblib"
    joblib.dump({"model": model, "platt": platt, "block": block, "review": review}, path)
    print(f"review from {review:.3f}, block from {block:.3f}, file {hashlib.sha256(path.read_bytes()).hexdigest()[:12]}")


if __name__ == "__main__":
    main()
