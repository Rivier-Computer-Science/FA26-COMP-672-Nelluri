"""Step 1: raw data -> frozen, normalized, de-duplicated corpus.

Example (column names depend on the dataset you download; see data/README.md):
    python -m src.ingest --resumes data/raw/Resume.csv --resume-id-col ID --resume-text-col Resume_str \
        --resume-category-col Category --jds data/raw/job_descriptions.csv

Writes data/processed/resumes.csv, data/processed/job_descriptions.csv and
data/processed/MANIFEST.json (counts, dropped ids, file hashes) so the corpus can be checked.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import resolve, sha256_file, sha256_text
from .preprocess import normalize, tokenize

MIN_WORDS = 30  # shorter resumes are almost always parsing failures


def near_duplicate_ids(ids: list[str], texts: list[str], threshold: float) -> set[str]:
    """Return ids to drop because a resume is a near-copy (cosine >= threshold) of an earlier one.

    Duplicates would inflate results: the same person could appear twice in a ranking.
    """
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    X = vec.fit_transform(texts)
    drop: set[str] = set()
    block = 500  # process in blocks to keep memory small
    for start in range(0, X.shape[0], block):
        sims = (X[start : start + block] @ X.T).toarray()
        for local, row in enumerate(sims):
            i = start + local
            if ids[i] in drop:
                continue
            later = np.where(row[i + 1 :] >= threshold)[0] + i + 1
            drop.update(ids[j] for j in later)
    return drop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resumes", required=True)
    ap.add_argument("--resume-id-col", default="ID")
    ap.add_argument("--resume-text-col", default="Resume_str")
    ap.add_argument("--resume-category-col", default=None)
    ap.add_argument("--jds", required=True, help="CSV with columns jd_id, title, text")
    ap.add_argument("--dedup-threshold", type=float, default=0.95)
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()

    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"source_files": {}}

    # ---- resumes ----
    raw = pd.read_csv(resolve(args.resumes), dtype=str)
    manifest["source_files"]["resumes"] = {"path": args.resumes, "sha256": sha256_file(resolve(args.resumes))}
    df = pd.DataFrame({"resume_id": raw[args.resume_id_col].astype(str), "text": raw[args.resume_text_col].map(normalize)})
    if args.resume_category_col:
        df["category"] = raw[args.resume_category_col]
    n_raw = len(df)

    too_short = df["text"].str.split().str.len().fillna(0) < MIN_WORDS
    dropped_short = df.loc[too_short, "resume_id"].tolist()
    df = df[~too_short]

    exact_dup = df["text"].map(lambda t: sha256_text(t.lower())).duplicated()
    dropped_exact = df.loc[exact_dup, "resume_id"].tolist()
    df = df[~exact_dup].reset_index(drop=True)

    near = near_duplicate_ids(df["resume_id"].tolist(), df["text"].tolist(), args.dedup_threshold)
    df = df[~df["resume_id"].isin(near)].reset_index(drop=True)

    resumes_out = out_dir / "resumes.csv"
    df.to_csv(resumes_out, index=False)
    manifest["resumes"] = {
        "raw_count": n_raw,
        "kept_count": len(df),
        "dropped_too_short": dropped_short,
        "dropped_exact_duplicate": dropped_exact,
        "dropped_near_duplicate": sorted(near),
        "dedup_threshold": args.dedup_threshold,
        "kept_ids": df["resume_id"].tolist(),
        "sha256": sha256_file(resumes_out),
    }

    # ---- job descriptions ----
    jds = pd.read_csv(resolve(args.jds), dtype=str)
    manifest["source_files"]["jds"] = {"path": args.jds, "sha256": sha256_file(resolve(args.jds))}
    missing = {"jd_id", "text"} - set(jds.columns)
    if missing:
        raise SystemExit(f"Job description file is missing columns: {missing}")
    jds["text"] = jds["text"].map(normalize)
    if "title" not in jds.columns:
        jds["title"] = ""
    empty = jds["text"].str.len() == 0
    if empty.any():
        print(f"WARNING: dropping {empty.sum()} empty job descriptions: {jds.loc[empty, 'jd_id'].tolist()}")
    jds = jds[~empty][["jd_id", "title", "text"]]
    jds_out = out_dir / "job_descriptions.csv"
    jds.to_csv(jds_out, index=False)
    manifest["jds"] = {"count": len(jds), "ids": jds["jd_id"].tolist(), "sha256": sha256_file(jds_out)}

    with open(out_dir / "MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"Resumes: {n_raw} raw -> {len(df)} kept "
        f"({len(dropped_short)} too short, {len(dropped_exact)} exact dup, {len(near)} near dup). "
        f"JDs: {len(jds)}. Wrote {out_dir}"
    )


if __name__ == "__main__":
    main()
