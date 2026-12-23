"""Generate a table and figure from a measured summary.json file."""
import argparse
import hashlib
import json
from pathlib import Path
from .noise import VARIANTS
from .retrieval import METHODS

LABELS = ("Clean", "No diacritics", "Adjacent typo", "Simulated OCR")
COLORS = ("#2f72b7", "#087d72", "#9954a6", "#b95420")


def render(summary, output):
    cfg = summary["provenance"]
    k = cfg["k"]
    bundled = Path(__file__).resolve().parents[1] / "data" / "smoke"
    smoke = all((bundled / name).is_file() and hashlib.sha256((bundled / name).read_bytes()).hexdigest() == digest
                for name, digest in cfg["data_fingerprints"].items())
    pretrained = cfg["dense_backend"]["name"] != "signed_char_ngram_tfidf"
    device = cfg["dense_backend"].get("encoder_device", "cpu").upper()
    dataset = "Synthetic smoke" if smoke else "Local dataset"
    lookup = {(r["variant"],r["method"]):r for r in summary["rows"]}
    table = [f"# Recorded benchmark: {dataset}", "",
             f'{cfg["query_count"]} queries, {cfg["document_count"]} passages, '
             f'{cfg["repeats"]} timed repeats. Macro quality at k={k}.',
             "Δ nDCG compares each condition to clean for its own method on the same queries.",
             "", "| Condition | Method | Recall | MRR | nDCG | Δ nDCG | p50 ms | p95 ms |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 390" role="img" aria-labelledby="title desc">',
           f'<title id="title">Vietnamese retrieval results (nDCG@{k})</title>',
           '<desc id="desc">Four retrieval methods across four Vietnamese query conditions.</desc>',
           '<rect width="820" height="390" rx="16" fill="#f7fafc"/>',
           '<g font-family="Arial,sans-serif" fill="#233245">',
           f'<text x="35" y="38" font-size="23" font-weight="700">Vietnamese retrieval under query noise · nDCG@{k}</text>',
           f'<text x="35" y="64" font-size="15">{dataset} · {cfg["query_count"]} queries · {cfg["document_count"]} passages · {device} encoding</text>']
    for t in (0,.25,.5,.75,1):
        y = 295 - round(205*t)
        svg += [f'<line x1="66" y1="{y}" x2="790" y2="{y}" stroke="#d3dce5"/>',
                f'<text x="53" y="{y+4}" text-anchor="end" font-size="13">{t:.2f}</text>']
    for i,(v,label) in enumerate(zip(VARIANTS,LABELS)):
        x = 89 + i*177
        for j,(m,color) in enumerate(zip(METHODS,COLORS)):
            r = lookup[v,m]
            n = r["ndcg"]
            delta = n-lookup["clean",m]["ndcg"]
            table.append(f'| {label} | {m} | {r["recall"]:.3f} | {r["mrr"]:.3f} | {n:.3f} | {delta:+.3f} | {r["p50_ms"]:.2f} | {r["p95_ms"]:.2f} |')
            h = round(n*205)
            svg.append(f'<rect x="{x+32*j}" y="{295-h}" width="26" height="{h}" rx="4" fill="{color}"><title>{m}: {n:.3f}</title></rect>')
        svg.append(f'<text x="{x+60}" y="321" text-anchor="middle" font-size="14">{label}</text>')
    for i,(m,color) in enumerate(zip(METHODS,COLORS)):
        x = 97+166*i
        svg.append(f'<rect x="{x}" y="348" width="16" height="16" rx="3" fill="{color}"/><text x="{x+23}" y="362" font-size="14">{m}</text>')
    svg.append("</g></svg>")
    table += ["", "Timed latencies are descriptive for this environment.", ""]
    if smoke and not pretrained:
        table += ["No GPU, pretrained encoder, hosted service or external corpus was used in this run.", ""]

    (output/"table.md").write_text("\n".join(table), encoding="utf-8")
    (output/"chart.svg").write_text("\n".join(svg)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    a = p.parse_args()
    render(json.loads((a.results/"summary.json").read_text()), a.results)


if __name__ == "__main__":
    main()
