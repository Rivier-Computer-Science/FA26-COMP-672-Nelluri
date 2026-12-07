"""Step 4: build the blind labeling pool from saved runs.

    python -m src.run_experiment --split dev --no-eval   # first, to create runs
    python -m src.pooling --split dev

Labeling every resume for every job description is infeasible, so (as in shared retrieval
evaluations) we label the union of each system's top-`depth` results plus `random_extra`
random resumes. Rows are shuffled and carry no system or rank information, so labelers
cannot tell which system retrieved a resume.

Writes data/labels/pool_{split}.csv and an empty labeling sheet per annotator:
data/labels/sheet_{split}_{annotator}.csv (columns: jd_id, resume_id, score, notes).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import load_config, load_corpus, load_splits, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--annotators", nargs="+", default=["A1", "A2"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = cfg["pooling"]
    rng = np.random.default_rng(cfg["seed"] + (0 if args.split == "dev" else 1))

    runs_dir = resolve(cfg["paths"]["runs_dir"])
    all_ids = load_corpus(cfg)["resume_id"].tolist()
    jd_ids = load_splits(cfg)[args.split]
    runs = {}
    for s in pc["systems"]:
        path = runs_dir / f"{s}_{args.split}.tsv"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run: python -m src.run_experiment --split {args.split} --no-eval")
        runs[s] = pd.read_csv(path, sep="\t", dtype={"jd_id": str, "resume_id": str})

    rows = []
    for jd in jd_ids:
        pool: set[str] = set()
        for df in runs.values():
            pool |= set(df[(df["jd_id"] == jd) & (df["rank"] <= pc["depth"])]["resume_id"])
        rest = sorted(set(all_ids) - pool)
        extra = rng.choice(rest, size=min(pc["random_extra"], len(rest)), replace=False) if rest else []
        pool |= set(extra)
        rows += [{"jd_id": jd, "resume_id": rid} for rid in sorted(pool)]
    pool_df = pd.DataFrame(rows).sample(frac=1.0, random_state=cfg["seed"]).reset_index(drop=True)

    lab_dir = resolve(cfg["paths"].get("labels_dir", "data/labels"))
    lab_dir.mkdir(parents=True, exist_ok=True)
    pool_df.to_csv(lab_dir / f"pool_{args.split}.csv", index=False)
    for a in args.annotators:
        sheet = pool_df.assign(score="", notes="")
        path = lab_dir / f"sheet_{args.split}_{a}.csv"
        if path.exists():
            print(f"Not overwriting existing {path}")
            continue
        sheet.to_csv(path, index=False)
    per_jd = pool_df.groupby("jd_id").size()
    print(f"{len(pool_df)} pairs to label for {len(per_jd)} JDs (mean {per_jd.mean():.1f}/JD) -> {lab_dir}")


if __name__ == "__main__":
    main()
