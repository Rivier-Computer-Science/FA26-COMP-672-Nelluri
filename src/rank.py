"""Inference: rank the frozen resume corpus for a new job description.

    python -m src.rank --jd-file examples/data_engineer.txt --system sbert_chunk --top 10
    python -m src.rank --jd-text "Data engineer with ETL and Airflow experience" --system bm25

Boundary cases handled:
  - empty or whitespace-only job description  -> error message, exit code 2
  - no query word in the lexical vocabulary    -> warning; all lexical scores are 0 (no NaN)
  - very long job description                  -> chunked and averaged by the dense systems (note printed)
  - non-Latin-script input                     -> warning (heuristic; Latin-script languages such as Spanish are NOT detected)
  - unreadable file                            -> error message, exit code 2
"""
from __future__ import annotations

import argparse
import sys

from .common import load_config, load_corpus
from .preprocess import looks_non_english, normalize
from .systems import build_systems, rank


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--jd-file")
    src.add_argument("--jd-text")
    ap.add_argument("--system", default="sbert_chunk")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.jd_file:
        try:
            with open(args.jd_file, encoding="utf-8") as f:
                raw = f.read()
        except (OSError, UnicodeDecodeError) as e:
            print(f"ERROR: could not read {args.jd_file}: {e}", file=sys.stderr)
            return 2
    else:
        raw = args.jd_text
    query = normalize(raw)
    if not query:
        print("ERROR: the job description is empty after normalization; nothing to match.", file=sys.stderr)
        return 2
    if looks_non_english(query):
        print("WARNING: input looks non-English; the corpus and models are English-only, results are unreliable.")
    n_words = len(query.split())
    if n_words > cfg["dense"]["chunk_words"]:
        print(f"NOTE: job description has {n_words} words; dense systems encode it in chunks and average them.")

    if args.system not in cfg["systems"]:
        print(f"ERROR: unknown system {args.system!r}; choose from {cfg['systems']}", file=sys.stderr)
        return 2
    corpus = load_corpus(cfg)
    doc_ids = corpus["resume_id"].tolist()
    system = build_systems(cfg, doc_ids, corpus["text"].tolist(), [args.system])[args.system]
    scores = system.score(query)
    if args.system in ("tfidf", "bm25") and not scores.any():
        print("WARNING: no job-description word appears in the resume vocabulary; lexical scores are all 0.")

    text_of = dict(zip(corpus["resume_id"], corpus["text"]))
    print(f"\nTop {args.top} resumes ({args.system}):")
    for i, (rid, s) in enumerate(rank(doc_ids, scores, args.top), 1):
        print(f"{i:>3}. {rid:<12} {s:8.4f}  {text_of[rid][:90]}")
    print("\nThis ranking is a screening aid only; it must not be the sole basis for a hiring decision.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
