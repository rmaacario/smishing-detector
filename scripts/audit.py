"""Check the dataset for shortcuts, near-duplicates and conflicting labels."""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from smishing.data import RESULTS, load_moz, near_duplicate_groups

SIGNALS = {
    "mobile_number": r"(?<!\d)(?:\+?258[ .-]?)?8[2-7](?:[ .-]?\d){7}(?!\d)",
    "link": r"https?://|www\.",
    "amount": r"(?i)\d\s?(?:mt|mts|mzn|meticais)\b",
    "forwarded_prefix": r"(?i)^(?:reencaminhad|encaminhad|fwd?:)",
    "accented_letter": r"[áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ]",
}


def main():
    df = load_moz()
    report = {
        "messages": df.label.value_counts().to_dict(),
        "source_by_label": pd.crosstab(df.source, df.label).to_dict(),
        "signal_rate_by_label": {
            name: df.text.str.contains(p).groupby(df.label).mean().round(4).to_dict() for name, p in SIGNALS.items()
        },
        "repeated_after_masking": int(df.clean.str.lower().duplicated().sum()),
        "near_duplicate_groups": {},
    }
    for threshold in (0.6, 0.7, 0.8):
        groups = pd.Series(near_duplicate_groups(df.clean, threshold))
        labels = df.y.groupby(groups.values).nunique()
        report["near_duplicate_groups"][str(threshold)] = {
            "groups": int(groups.nunique()),
            "largest": groups.value_counts().head(5).tolist(),
            "with_both_labels": int((labels > 1).sum()),
        }
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(df.clean.str.lower())
    legitimate, smishing = np.flatnonzero(df.y == 0), np.flatnonzero(df.y == 1)
    similarity = (x[legitimate] @ x[smishing].T).toarray()
    closest = similarity.max(axis=1)
    report["legitimate_close_to_a_scam"] = {str(t): int((closest >= t).sum()) for t in (0.6, 0.7, 0.8)}
    pairs = pd.DataFrame(
        {
            "similarity": closest.round(3),
            "legitimate_id": df.id.values[legitimate],
            "legitimate_text": df.clean.values[legitimate],
            "smishing_id": df.id.values[smishing[similarity.argmax(axis=1)]],
            "smishing_text": df.clean.values[smishing[similarity.argmax(axis=1)]],
        }
    ).sort_values("similarity", ascending=False)
    pairs[pairs.similarity >= 0.5].to_csv(RESULTS.parent / "data" / "label_conflicts.csv", index=False)
    (RESULTS / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
