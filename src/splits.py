"""Step 2: fix the dev/test split ONCE, by job description (the query).

Splitting by job description (not by resume pair) prevents leakage: every judgment for a
test query stays in test, so tuning on dev never sees a test query or its labels.
The resume corpus is shared by both splits; it is the frozen collection being searched.

    python -m src.splits [--config configs/experiment.yaml] [--force]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .common import load_config, load_jds, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split (avoid once labeling starts)")
    args = ap.parse_args()
    cfg = load_config(args.config)

    out = resolve(cfg["paths"]["splits"])
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists. The split must stay fixed; use --force only before any labeling.")

    jd_ids = sorted(load_jds(cfg)["jd_id"].tolist())
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(jd_ids))
    n_dev = max(1, round(len(jd_ids) * cfg["split"]["dev_fraction"]))
    split = {
        "seed": cfg["seed"],
        "unit": "jd_id",
        "dev": sorted(jd_ids[i] for i in order[:n_dev]),
        "test": sorted(jd_ids[i] for i in order[n_dev:]),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    print(f"dev={len(split['dev'])} test={len(split['test'])} -> {out}")


if __name__ == "__main__":
    main()
