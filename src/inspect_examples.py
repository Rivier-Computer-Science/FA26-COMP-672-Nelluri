"""Failure analysis helper: side-by-side examples where two systems disagree most.

    python -m src.inspect_examples --split dev --baseline bm25 --proposed sbert_chunk --n 10

Writes results/examples_{split}_{baseline}_vs_{proposed}.md with, for each selected job
description: per-query nDCG for both systems, both top-5 lists with their grades, and short
resume snippets. Picks the biggest wins AND the biggest losses for the proposed system so the
analysis covers successes and failures. Grouping the errors (vocabulary mismatch, keyword
stuffing, seniority, truncation, domain mismatch...) is done by hand in the report.
"""
from __future__ import annotations

import argparse

import pandas as pd

from .common import load_config, load_corpus, load_jds, load_qrels, qrels_by_query, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--baseline", default="bm25")
    ap.add_argument("--proposed", default="sbert_chunk")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(args.config)
    res_dir, runs_dir = resolve(cfg["paths"]["results_dir"]), resolve(cfg["paths"]["runs_dir"])
    metric = cfg["eval"]["primary_metric"]

    pq = pd.read_csv(res_dir / f"per_query_{args.split}.csv", dtype={"jd_id": str})
    wide = pq.pivot(index="jd_id", columns="system", values=metric)
    wide["diff"] = wide[args.proposed] - wide[args.baseline]
    half = max(1, args.n // 2)
    picks = pd.concat([wide.nlargest(half, "diff"), wide.nsmallest(args.n - half, "diff")])
    picks = picks[~picks.index.duplicated()]

    judged = qrels_by_query(load_qrels(cfg))
    jds = load_jds(cfg).set_index("jd_id")
    text_of = dict(zip(*load_corpus(cfg)[["resume_id", "text"]].values.T))
    runs = {s: pd.read_csv(runs_dir / f"{s}_{args.split}.tsv", sep="\t", dtype={"jd_id": str, "resume_id": str})
            for s in (args.baseline, args.proposed)}

    lines = [f"# Examples: {args.proposed} vs {args.baseline} ({args.split}, {metric})\n",
             "Grades: 2 strong, 1 partial, 0 not relevant, `?` unjudged (scored as 0).\n"]
    for jd_id, row in picks.iterrows():
        lines.append(f"\n## {jd_id}: {jds.loc[jd_id, 'title']}  ({args.baseline} {row[args.baseline]:.3f} -> "
                     f"{args.proposed} {row[args.proposed]:.3f}, diff {row['diff']:+.3f})\n")
        lines.append(f"> {jds.loc[jd_id, 'text'][:400]}...\n")
        for s, df in runs.items():
            lines.append(f"\n**{s}** top {args.top}:\n")
            for r in df[df["jd_id"] == jd_id].nsmallest(args.top, "rank").itertuples():
                g = judged.get(jd_id, {}).get(r.resume_id, "?")
                lines.append(f"- #{r.rank} `{r.resume_id}` grade={g} score={r.score:.3f}: {text_of[r.resume_id][:160]}...")
        missed = [rid for rid, g in judged.get(jd_id, {}).items() if g == 2]
        lines.append(f"\nStrongly relevant resumes for this JD: {', '.join(f'`{m}`' for m in missed) or 'none'}\n")
        lines.append("\n_Error category / mechanism (fill in):_\n")
    out = res_dir / f"examples_{args.split}_{args.baseline}_vs_{args.proposed}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
