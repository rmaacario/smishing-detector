"""Draw results/recall.svg from results/broaden.json."""
import json

from smishing.data import RESULTS

MODELS = [
    ("rule", "Hand-written rule"),
    ("tfidf +0", "TF-IDF"),
    ("xlmr +0", "XLM-R"),
    ("tfidf +600", "TF-IDF + Spanish scams"),
    ("xlmr +600", "XLM-R + Spanish scams"),
]
SERIES = [("recall", "Same dataset", "#257de0"), ("external_recall", "Other dataset", "#f47230")]
LEFT, WIDTH, TOP, ROW, BAR = 190, 480, 92, 54, 16


def bar(x, y, width, color):
    r = min(4, width)
    return (f'<path d="M{x} {y}h{width - r:.1f}a{r} {r} 0 0 1 {r} {r}v{BAR - 2 * r}'
            f'a{r} {r} 0 0 1 -{r} {r}h-{width - r:.1f}z" fill="{color}"/>')


def main():
    runs = json.loads((RESULTS / "broaden.json").read_text())
    height = TOP + ROW * len(MODELS) + 34
    bottom = TOP + ROW * len(MODELS) - 6
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" role="img" '
        'aria-label="Share of scams caught on the same dataset and on another dataset, by model" '
        'font-family="system-ui, -apple-system, Segoe UI, Arial, sans-serif" font-size="13">',
        f'<rect width="760" height="{height}" fill="#ffffff"/>',
        '<text x="20" y="30" font-size="17" font-weight="600" fill="#191919">'
        'Scams caught drop sharply on messages from another source</text>',
    ]
    x = 20
    for _, label, color in SERIES:
        out.append(f'<rect x="{x}" y="49" width="12" height="12" rx="2" fill="{color}"/>'
                   f'<text x="{x + 18}" y="60" fill="#666666">{label}</text>')
        x += 130
    for tick in range(0, 101, 25):
        tx = LEFT + WIDTH * tick / 100
        out.append(f'<line x1="{tx}" x2="{tx}" y1="{TOP - 8}" y2="{bottom}" stroke="#e7e7e7"/>'
                   f'<text x="{tx}" y="{bottom + 20}" text-anchor="middle" fill="#666666">{tick}%</text>')
    for i, (key, label) in enumerate(MODELS):
        y = TOP + i * ROW
        out.append(f'<text x="{LEFT - 12}" y="{y + 22}" text-anchor="end" fill="#191919">{label}</text>')
        for j, (field, _, color) in enumerate(SERIES):
            value, top = runs[key][field][0], y + j * (BAR + 2)
            if value:
                out.append(bar(LEFT, top, WIDTH * value, color))
            out.append(f'<text x="{LEFT + WIDTH * value + 7:.1f}" y="{top + 12.5}" fill="#191919">{100 * value:.1f}%</text>')
    (RESULTS / "recall.svg").write_text("\n".join(out + ["</svg>"]) + "\n")


if __name__ == "__main__":
    main()
