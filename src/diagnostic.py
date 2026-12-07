"""Controlled diagnostics that test the project's assumptions.

1) substitution: does dense retrieval really handle vocabulary mismatch?
       python -m src.diagnostic substitution --split dev
   For each strongly relevant (jd, resume) pair, replace skill terms in the resume with
   meaning-preserving paraphrases (configs/synonyms.yaml) and re-rank that resume against the
   unchanged rest of the corpus. Index statistics (IDF, avgdl) stay fixed, so ONLY the surface
   words change. Reports rank before/after per system.

2) truncation: how much of each resume does the truncated encoder never see?
       python -m src.diagnostic truncation
   Word-piece length of every resume vs. the model limit. This explains (or fails to explain)
   the sbert_trunc vs. sbert_chunk ablation.
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
import yaml

from .bootstrap import mean_ci
from .common import load_config, load_corpus, load_jds, load_qrels, load_splits, resolve
from .systems import build_systems


def load_substitutions(path) -> list[tuple[re.Pattern, str]]:
    with open(resolve(path), encoding="utf-8") as f:
        subs = yaml.safe_load(f)["substitutions"]
    # longest terms first so "machine learning" is replaced before "learning"-like overlaps
    return [(re.compile(rf"(?<![\w+#]){re.escape(k)}(?![\w+#])", re.IGNORECASE), v)
            for k, v in sorted(subs.items(), key=lambda kv: -len(kv[0]))]


def perturb(text: str, subs) -> tuple[str, int]:
    n = 0
    for pat, repl in subs:
        text, k = pat.subn(repl, text)
        n += k
    return text, n


def substitution(cfg, split: str) -> None:
    qrels = load_qrels(cfg)
    if qrels is None:
        raise SystemExit("Needs labels (qrels.csv): the diagnostic uses strongly relevant pairs.")
    jd_ids = set(load_splits(cfg)[split])
    corpus = load_corpus(cfg)
    text_of = dict(zip(corpus["resume_id"], corpus["text"]))
    jds = load_jds(cfg).set_index("jd_id")
    subs = load_substitutions(cfg["diagnostic"]["synonyms"])
    names = [s for s in cfg["systems"] if s != "hybrid"]
    systems = build_systems(cfg, corpus["resume_id"].tolist(), corpus["text"].tolist(), names)
    id_index = {rid: i for i, rid in enumerate(corpus["resume_id"])}

    pairs = qrels[(qrels["jd_id"].isin(jd_ids)) & (qrels["grade"] >= cfg["diagnostic"]["min_grade"])]
    rows = []
    for jd_id, group in pairs.groupby("jd_id"):
        query = jds.loc[jd_id, "text"]
        base_scores = {n: s.score(query) for n, s in systems.items()}
        for rid in group["resume_id"]:
            new_text, n_subs = perturb(text_of[rid], subs)
            if n_subs == 0:
                continue  # nothing to perturb; excluded and counted below
            i = id_index[rid]
            for name, system in systems.items():
                scores = base_scores[name]
                others = np.delete(scores, i)
                new_score = float(system.score_texts(query, [new_text])[0])
                rows.append({
                    "jd_id": jd_id, "resume_id": rid, "system": name, "n_substitutions": n_subs,
                    "rank_before": int((others > scores[i]).sum() + 1),
                    "rank_after": int((others > new_score).sum() + 1),
                    "score_before": float(scores[i]), "score_after": new_score,
                })
    if not rows:
        raise SystemExit("No relevant resume contained a listed term. Extend configs/synonyms.yaml.")
    df = pd.DataFrame(rows)
    df["rank_drop"] = df["rank_after"] - df["rank_before"]
    out_dir = resolve(cfg["paths"]["results_dir"])
    df.to_csv(out_dir / f"diagnostic_substitution_{split}.csv", index=False)

    summary = []
    for name, g in df.groupby("system", sort=False):
        per_q = g.groupby("jd_id")["rank_drop"].mean()  # bootstrap unit stays the job description
        mean, lo, hi = mean_ci(per_q.values, cfg["eval"]["bootstrap_samples"], cfg["seed"])
        summary.append({"system": name, "n_pairs": len(g), "mean_rank_drop": mean, "ci_low": lo, "ci_high": hi,
                        "share_left_top10": float(((g["rank_before"] <= 10) & (g["rank_after"] > 10)).mean())})
    sdf = pd.DataFrame(summary)
    sdf.to_csv(out_dir / f"diagnostic_substitution_summary_{split}.csv", index=False)
    print(sdf.to_string(index=False))


def truncation(cfg) -> None:
    corpus = load_corpus(cfg)
    dense = build_systems(cfg, corpus["resume_id"].tolist()[:1], corpus["text"].tolist()[:1], ["sbert_trunc"])["sbert_trunc"]
    lengths = dense.token_lengths(corpus["text"].tolist())
    limit = cfg["dense"]["max_seq_length"]
    df = pd.DataFrame({"resume_id": corpus["resume_id"], "wordpieces": lengths})
    df["share_unseen_when_truncated"] = np.clip(1 - limit / np.maximum(df["wordpieces"], 1), 0, 1)
    out = resolve(cfg["paths"]["results_dir"]) / "diagnostic_truncation.csv"
    df.to_csv(out, index=False)
    print(f"Resumes: {len(df)} | median length {int(df['wordpieces'].median())} word pieces | "
          f"{(df['wordpieces'] > limit).mean():.1%} exceed the {limit}-token limit | "
          f"mean share unseen by sbert_trunc: {df['share_unseen_when_truncated'].mean():.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["substitution", "truncation"])
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    args = ap.parse_args()
    cfg = load_config(args.config)
    resolve(cfg["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    if args.which == "substitution":
        substitution(cfg, args.split)
    else:
        truncation(cfg)


if __name__ == "__main__":
    main()
