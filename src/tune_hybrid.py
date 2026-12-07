"""Tune the hybrid weight alpha on the DEV split only.

    python -m src.tune_hybrid

Writes results/hybrid_alpha_dev.csv. Copy the chosen alpha into configs/experiment.yaml
and commit it before any test run. There is deliberately no --split option.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import load_config, load_corpus, load_jds, load_qrels, load_splits, qrels_by_query, resolve
from .metrics import ndcg_at_k
from .systems import build_systems, rank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    qrels = load_qrels(cfg)
    if qrels is None:
        raise SystemExit("Need dev labels first (data/labels/qrels.csv).")
    judged = qrels_by_query(qrels)
    dev_ids = set(load_splits(cfg)["dev"])
    jds = load_jds(cfg)
    jds = jds[jds["jd_id"].isin(dev_ids) & jds["jd_id"].isin(judged)]
    corpus = load_corpus(cfg)
    doc_ids = corpus["resume_id"].tolist()
    hybrid = build_systems(cfg, doc_ids, corpus["text"].tolist(), ["hybrid"])["hybrid"]
    k = int(cfg["eval"]["primary_metric"].split("@")[1])

    cached = {jd.jd_id: (hybrid.lexical.score(jd.text), hybrid.dense.score(jd.text)) for jd in jds.itertuples()}
    rows = []
    for alpha in np.round(np.linspace(0, 1, 11), 2):
        vals = [
            ndcg_at_k([r for r, _ in rank(doc_ids, hybrid.fuse(lex, den, alpha))], judged[q], k)
            for q, (lex, den) in cached.items()
        ]
        rows.append({"alpha": alpha, f"ndcg@{k}": float(np.nanmean(vals))})
    df = pd.DataFrame(rows)
    out = resolve(cfg["paths"]["results_dir"]) / "hybrid_alpha_dev.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    best = df.loc[df[f"ndcg@{k}"].idxmax()]
    print(f"\nBest alpha on dev: {best['alpha']} (alpha=0 is pure BM25, alpha=1 is pure dense). Set it in the config.")


if __name__ == "__main__":
    main()
