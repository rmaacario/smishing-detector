import hashlib
import json
from pathlib import Path

import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from smishing.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"


def prepare_many(texts):
    """Normalize and mask, reusing saved output while the text and the code stay the same."""
    code = b"".join((ROOT / "smishing" / f).read_bytes() for f in ("normalize.py", "pii.py", "pii_rules.py"))
    texts = list(texts)
    key = hashlib.sha256(code + json.dumps(texts).encode()).hexdigest()[:16]
    cache = ROOT / "data" / "cache" / f"{key}.json"
    if not cache.exists():
        from smishing.pii import mask_many

        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(mask_many([normalize(t) for t in texts])))
    return json.loads(cache.read_text())


def load_moz():
    df = pd.read_csv(RAW / "moz_smishing.csv")
    df["y"] = (df.label == "Smishing").astype(int)
    df["clean"] = prepare_many(df.text)
    return df


def _load_imc(language):
    df = pd.read_csv(RAW / "imc25_smishing.csv", low_memory=False)
    df = df[df.language.astype(str).str.lower().eq(language) & df.text.notna()].copy()
    text = df.text.str.replace("<URL>", " https://removed.invalid ", regex=False)
    text = text.str.replace(r"<[A-Z_]+>", " ", regex=True).str.replace(r"\*{2,}", "", regex=True)
    df["clean"] = prepare_many(text)
    df["has_link"] = df.text.str.contains(r"<URL>|https?:|www\.|\b[\w*-]+\.[a-z]{2,4}(?:/|\b)", case=False)
    return df


def load_imc_portuguese():
    return _load_imc("portuguese")


def load_imc_spanish(size, external, seed=0):
    """Spanish scams for training, one per template and none close to the Portuguese test set."""
    df = _load_imc("spanish")
    df = df[df.scam_type.isin(["banking", "delivery", "government", "telecom"])].reset_index(drop=True)
    groups = near_duplicate_groups(pd.concat([df.clean, external.clean]), 0.6)
    own, held_out = groups[: len(df)], groups[len(df):]
    df = df[~pd.Series(own).isin(held_out)].assign(group=own)
    df = df.sample(frac=1, random_state=seed).drop_duplicates("group")
    return df.head(size)


def model_text(texts):
    """Hide link domains so the model cannot tell the datasets apart by them."""
    return pd.Series(list(texts)).str.replace(r"<LINK:[^>]*>", "<LINK>", regex=True).to_numpy()


def near_duplicate_groups(texts, threshold):
    """Connected components of messages whose masked text is at least `threshold` similar."""
    template = pd.Series(texts).str.lower().str.replace(r"\d+", "0", regex=True)
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(template)
    similar = x @ x.T
    similar.data = (similar.data >= threshold).astype("int8")
    similar.eliminate_zeros()
    return connected_components(similar, directed=False)[1]
