"""Draw the messages to annotate by hand for the masking evaluation."""
import pandas as pd

from smishing.data import ROOT, load_moz, near_duplicate_groups


def main():
    path = ROOT / "data" / "pii_annotation.csv"
    if path.exists():
        raise SystemExit(f"{path} already exists, not overwriting annotations")
    df = load_moz()
    df = df.assign(group=near_duplicate_groups(df.clean, 0.8)).sample(frac=1, random_state=0).drop_duplicates("group")
    sample = pd.concat([df[df.y == 1].head(80), df[df.y == 0].head(120)]).sample(frac=1, random_state=0)
    sample[["id", "text"]].assign(names="", other_personal_data="", done="").to_csv(path, index=False)
    print(f"{len(sample)} messages written to {path}")


if __name__ == "__main__":
    main()
