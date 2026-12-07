"""Step 3/5: rank resumes for every job description in a split, save runs, and (if labels exist) evaluate.

    python -m src.run_experiment --split dev              # development: run as often as you like
    python -m src.run_experiment --split test --final     # ONCE, after freezing the config

Outputs (all keyed by jd_id/resume_id so every number can be re-checked):
    runs/{system}_{split}.tsv            jd_id, resume_id, rank, score
    results/per_query_{split}.csv        metric per system per job description
    results/summary_{split}.csv          mean + 95% bootstrap CI per system/metric
    results/comparisons_{split}.csv      paired bootstrap for each [baseline, proposed] pair
    results/run_info_{split}.json        config snapshot, environment, git commit, model revision
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from .bootstrap import mean_ci, paired_bootstrap
from .common import (
    environment_info, git_is_dirty, load_config, load_corpus, load_jds, load_qrels,
    load_splits, qrels_by_query, resolve, set_seed, sha256_file,
)
from .metrics import evaluate_query
from .systems import build_systems, rank


def write_runs(cfg, systems, doc_ids, jds, split) -> dict[str, dict[str, list[str]]]:
    runs_dir = resolve(cfg["paths"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    depth = cfg["eval"]["run_depth"]
    rankings: dict[str, dict[str, list[str]]] = {}
    timing = {}
    for name, system in systems.items():
        rows, rankings[name] = [], {}
        if len(jds):
            system.score(jds.iloc[0]["text"])  # warm-up: model loading is not query latency
        t0 = time.perf_counter()
        for jd in jds.itertuples(index=False):
            ranked = rank(doc_ids, system.score(jd.text), depth)
            rankings[name][jd.jd_id] = [r for r, _ in ranked]
            rows += [(jd.jd_id, rid, i + 1, round(s, 6)) for i, (rid, s) in enumerate(ranked)]
        timing[name] = (time.perf_counter() - t0) / max(len(jds), 1)
        pd.DataFrame(rows, columns=["jd_id", "resume_id", "rank", "score"]).to_csv(
            runs_dir / f"{name}_{split}.tsv", sep="\t", index=False
        )
    print("Mean query latency (s): " + ", ".join(f"{k}={v:.4f}" for k, v in timing.items()))
    return rankings, timing


def evaluate(cfg, rankings, judged_by_q, split) -> None:
    ev = cfg["eval"]
    res_dir = resolve(cfg["paths"]["results_dir"])
    seed, B = cfg["seed"], ev["bootstrap_samples"]

    rows = []
    for name, per_q in rankings.items():
        for jd_id, ranked in per_q.items():
            judged = judged_by_q.get(jd_id)
            if not judged:
                continue  # unlabeled query
            rows.append({"system": name, "jd_id": jd_id, **evaluate_query(ranked, judged, ev["k_values"], ev["relevance_threshold"])})
    if not rows:
        print("No labeled queries in this split yet: runs saved, metrics skipped.")
        return
    per_query = pd.DataFrame(rows)
    per_query.to_csv(res_dir / f"per_query_{split}.csv", index=False)
    metrics = [c for c in per_query.columns if c not in ("system", "jd_id")]

    summary = []
    for name, g in per_query.groupby("system", sort=False):
        for m in metrics:
            mean, lo, hi = mean_ci(g[m], B, seed)
            summary.append({"system": name, "metric": m, "mean": mean, "ci_low": lo, "ci_high": hi, "n_queries": int(g[m].notna().sum())})
    pd.DataFrame(summary).to_csv(res_dir / f"summary_{split}.csv", index=False)

    primary = ev["primary_metric"]
    comps = []
    wide = per_query.pivot(index="jd_id", columns="system")
    for base, prop in cfg["comparisons"]:
        if base not in rankings or prop not in rankings:
            continue
        for m in metrics:
            r = paired_bootstrap(wide[(m, base)].values, wide[(m, prop)].values, B, seed)
            comps.append({"baseline": base, "proposed": prop, "metric": m, **r})
    comps_df = pd.DataFrame(comps)
    comps_df.to_csv(res_dir / f"comparisons_{split}.csv", index=False)

    print(f"\n{primary} by system ({split}, n={per_query['jd_id'].nunique()} queries):")
    for s in summary:
        if s["metric"] == primary:
            print(f"  {s['system']:<12} {s['mean']:.3f}  [{s['ci_low']:.3f}, {s['ci_high']:.3f}]")
    print(f"\nPaired differences on {primary} (proposed - baseline):")
    delta = ev["success_delta"]
    for r in comps_df[comps_df["metric"] == primary].to_dict("records"):
        ok = r["mean_diff"] >= delta and r["ci_low"] > 0
        print(f"  {r['proposed']} vs {r['baseline']}: {r['mean_diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
              f"W/T/L={r['wins']}/{r['ties']}/{r['losses']}  meets criterion: {ok}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--systems", nargs="+", help="subset of systems (default: all in config)")
    ap.add_argument("--no-eval", action="store_true", help="only write runs (e.g. before labeling, for pooling)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # --no-eval on test only writes rankings (needed to build the labeling pool); no metrics are seen.
    if args.split == "test" and not args.final and not args.no_eval:
        raise SystemExit("Test evaluation is final. Freeze and commit the config, then rerun with --final.")
    if args.split == "test" and git_is_dirty():
        print("WARNING: uncommitted changes to tracked files. Commit first so the test run maps to one commit.")
    set_seed(cfg["seed"])

    corpus, jds, splits = load_corpus(cfg), load_jds(cfg), load_splits(cfg)
    jds = jds[jds["jd_id"].isin(set(splits[args.split]))]
    doc_ids, texts = corpus["resume_id"].tolist(), corpus["text"].tolist()
    print(f"Corpus: {len(doc_ids)} resumes | {args.split}: {len(jds)} job descriptions")

    t0 = time.perf_counter()
    systems = build_systems(cfg, doc_ids, texts, args.systems)
    build_s = time.perf_counter() - t0
    rankings, latency = write_runs(cfg, systems, doc_ids, jds, args.split)

    res_dir = resolve(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    dense = next((s for s in systems.values() if hasattr(s, "resolved_revision")), None)
    info = {
        "split": args.split,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "config_path": cfg["_config_path"],
        "corpus_sha256": sha256_file(resolve(cfg["paths"]["resumes"])),
        "n_resumes": len(doc_ids),
        "jd_ids": jds["jd_id"].tolist(),
        "index_build_seconds": round(build_s, 2),
        "mean_query_seconds": latency,
        "model_revision": dense.resolved_revision() if dense else None,
        "environment": environment_info(),
    }
    with open(res_dir / f"run_info_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    if info["model_revision"]:
        print(f"Model revision: {info['model_revision']}  (pin this in configs/experiment.yaml)")

    if args.no_eval:
        return
    qrels = load_qrels(cfg)
    if qrels is None:
        print("No qrels file yet: runs saved, metrics skipped. Next: python -m src.pooling")
        return
    evaluate(cfg, rankings, qrels_by_query(qrels), args.split)


if __name__ == "__main__":
    main()
