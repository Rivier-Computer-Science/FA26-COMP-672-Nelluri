"""Label-free preliminary analysis (runs before relevance labels exist).

    python -m src.preliminary

1) Top-5 overlap between systems (Jaccard), all JDs: how differently do the systems rank?
2) Category-proxy precision@5 on the DEV split only: share of a system's top-5 resumes whose Kaggle
   category matches the JD's target category. This is a weak PROXY, not relevance: category labels
   come from the resume's job title and favour lexical matching; they are never used as test labels.
3) Resume length vs. the encoder limit (summarised from results/diagnostic_truncation.csv).
"""
from __future__ import annotations

import itertools
import json

import pandas as pd

from .common import load_config, load_corpus, load_splits, resolve

SYSTEMS = ["tfidf", "bm25", "sbert_trunc", "sbert_chunk", "hybrid"]


def main() -> None:
    cfg = load_config()
    runs_dir, res = resolve(cfg["paths"]["runs_dir"]), resolve(cfg["paths"]["results_dir"])
    cat = load_corpus(cfg).set_index("resume_id")["category"]
    jd_cat = pd.read_csv(resolve("data/job_descriptions.csv"), dtype=str).set_index("jd_id")["kaggle_category"]
    dev = set(load_splits(cfg)["dev"])

    top = {}
    for split in ("dev", "test"):
        for s in SYSTEMS:
            r = pd.read_csv(runs_dir / f"{s}_{split}.tsv", sep="\t", dtype={"jd_id": str, "resume_id": str})
            for jd, g in r[r["rank"] <= 5].groupby("jd_id"):
                top[(s, jd)] = set(g["resume_id"])
    jds = sorted({jd for _, jd in top})

    rows = []
    for a, b in itertools.combinations(SYSTEMS, 2):
        j = [len(top[(a, q)] & top[(b, q)]) / len(top[(a, q)] | top[(b, q)]) for q in jds]
        rows.append({"system_a": a, "system_b": b, "mean_jaccard_top5": round(sum(j) / len(j), 3), "n_jds": len(jds)})
    overlap = pd.DataFrame(rows)
    overlap.to_csv(res / "preliminary_overlap_top5.csv", index=False)

    proxy = []
    for s in SYSTEMS:
        vals = [sum(cat.get(r) == jd_cat[q] for r in top[(s, q)]) / 5 for q in sorted(dev)]
        proxy.append({"system": s, "dev_category_proxy_p@5": round(sum(vals) / len(vals), 3), "n_dev_jds": len(vals)})
    proxy = pd.DataFrame(proxy)
    proxy.to_csv(res / "preliminary_category_proxy_dev.csv", index=False)

    t = pd.read_csv(res / "diagnostic_truncation.csv")
    trunc = {"n_resumes": int(len(t)), "median_wordpieces": int(t["wordpieces"].median()),
             "p25_wordpieces": int(t["wordpieces"].quantile(.25)), "p75_wordpieces": int(t["wordpieces"].quantile(.75)),
             "share_over_256": round(float((t["wordpieces"] > 256).mean()), 3),
             "mean_share_unseen_truncated": round(float(t["share_unseen_when_truncated"].mean()), 3)}
    with open(res / "preliminary_truncation_summary.json", "w", encoding="utf-8") as f:
        json.dump(trunc, f, indent=2)
    print(overlap.to_string(index=False), "\n")
    print(proxy.to_string(index=False), "\n")
    print(trunc)


if __name__ == "__main__":
    main()
