"""Write the result tables in README.md from the files in results/."""
import json
import re

from smishing.data import RESULTS, ROOT

ROWS = {
    "rule": "Hand-written rule",
    "tfidf +0": "TF-IDF + logistic regression",
    "xlmr +0": "XLM-R, fine-tuned",
    "tfidf +600": "TF-IDF + 600 Spanish scams",
    "xlmr +600": "XLM-R + 600 Spanish scams",
}


def percent(v):
    if v[0] == 0:
        return "0 of 280"
    return f"{100 * v[0]:.1f}% ({100 * v[1]:.0f} to {100 * v[2]:.0f})"


def main():
    runs = json.loads((RESULTS / "broaden.json").read_text())
    seeds = json.loads((RESULTS / "baseline.json").read_text())["five_seeds_masked_text"]
    models = json.loads((RESULTS / "models.json").read_text())
    main_table = [
        "| Model | Scams caught, same dataset | Legitimate blocked, per 10,000 | Scams caught, other dataset |",
        "|---|---|---|---|",
    ]
    for key, label in ROWS.items():
        r = runs[key]
        fp = r["false_blocks_per_10k"]
        main_table.append(
            f"| {label} | {percent(r['recall'])} | {fp[0]:.0f} ({fp[1]:.0f} to {fp[2]:.0f}) | {percent(r['external_recall'])} |"
        )
    span = lambda name, k, scale: "{:.1f} to {:.1f}".format(
        scale * min(s[k] for s in seeds[name]), scale * max(s[k] for s in seeds[name]))
    leakage = ["| Split | Scams caught, five seeds | Legitimate blocked, per 10,000 |", "|---|---|---|"]
    for name, label in (("random", "Random"), ("grouped", "Near-duplicates kept together")):
        leakage.append(f"| {label} | {span(name, 'recall', 100)}% | {span(name, 'false_blocks_per_10k', 1)} |")
    hidden, shown = runs["tfidf +600, links hidden"], runs["tfidf +600"]
    links = (
        f"With Spanish scams added, TF-IDF catches {100 * shown['external_with_link']:.1f}% of outside scams that have a "
        f"link and {100 * shown['external_without_link']:.1f}% of those without one. With links hidden from the model, "
        f"total outside recall falls from {100 * shown['external_recall'][0]:.1f}% to {100 * hidden['external_recall'][0]:.1f}%."
    )
    calibration = ["| Model | Calibration error before | After |", "|---|---|---|"] + [
        f"| {label} | {models[k]['ece_before_calibration']:.3f} | {models[k]['ece'][0]:.3f} |"
        for k, label in (("tfidf", "TF-IDF"), ("xlmr", "XLM-R"))
    ]
    load = ["| Copies | Requests at a time | Messages per second | Median | 95% within | 99% within |", "|---|---|---|---|---|---|"] + [
        f"| {r['copies']} | {r['clients']} | {r['messages_per_second']:.0f} | {r['p50_ms']:.0f} ms | {r['p95_ms']:.0f} ms | {r['p99_ms']:.0f} ms |"
        for r in json.loads((RESULTS / "load.json").read_text()).values()
    ]
    text = (ROOT / "README.md").read_text()
    for name, block in (("main", main_table), ("leakage", leakage), ("links", [links]), ("calibration", calibration),
                        ("load", load)):
        text, n = re.subn(
            rf"(<!-- {name} -->\n).*?(\n<!-- /{name} -->)", lambda m: m[1] + "\n".join(block) + m[2], text, flags=re.S)
        assert n == 1, name
    (ROOT / "README.md").write_text(text)


if __name__ == "__main__":
    main()
