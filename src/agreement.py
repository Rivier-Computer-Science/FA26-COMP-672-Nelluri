"""Step 5: inter-annotator agreement and adjudication -> final qrels.

Inputs (data/labels/):
    sheet_{split}_{annotator}.csv  filled labeling sheets (jd_id, resume_id, score 0/1/2, notes)
    adjudication.csv               jd_id, resume_id, final_score, reason   (for disagreements)

    python -m src.agreement

Procedure (matches the documented protocol in data/labels/rubric_v1.md):
1. Agreement (Cohen's kappa, unweighted and quadratic-weighted) is computed on doubly labeled
   pairs BEFORE any discussion, and saved to results/agreement.json.
2. Every disagreement is written to data/labels/disagreements.csv.
3. A disagreement must have a row in adjudication.csv; the script stops if any is missing.
4. qrels.csv = agreed labels + adjudicated labels + singly labeled pairs.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .common import load_config, resolve

TECHNICAL_CATEGORIES = {"INFORMATION-TECHNOLOGY", "ENGINEERING"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--interim-from", metavar="ANNOTATOR",
                    help="write INTERIM qrels from one annotator's grades (used while adjudication is "
                         "pending); agreement is still computed and reported as usual")
    args = ap.parse_args()
    cfg = load_config(args.config)
    lab_dir = resolve(cfg["paths"].get("labels_dir", "data/labels"))

    frames = []
    for path in sorted(lab_dir.glob("sheet_*_*.csv")):
        split, annotator = path.stem.split("_")[1:3]
        df = pd.read_csv(path, dtype={"jd_id": str, "resume_id": str})
        df = df[pd.to_numeric(df["score"], errors="coerce").notna()]  # unlabeled rows are skipped
        df["score"] = df["score"].astype(int)
        bad = ~df["score"].isin([0, 1, 2])
        if bad.any():
            raise SystemExit(f"{path.name}: scores must be 0, 1 or 2 (rows {df.index[bad].tolist()[:5]})")
        frames.append(df.assign(annotator=annotator, split=split)[["split", "jd_id", "resume_id", "annotator", "score"]])
    if not frames:
        raise SystemExit("No filled labeling sheets found in data/labels/.")
    labels = pd.concat(frames)
    labels.to_csv(lab_dir / "judgments.csv", index=False)

    wide = labels.pivot_table(index=["split", "jd_id", "resume_id"], columns="annotator", values="score", aggfunc="first")
    annotators = list(wide.columns)
    report = {"n_pairs": int(len(wide)), "annotators": annotators}
    if len(annotators) >= 2:
        a1, a2 = annotators[:2]
        both = wide.dropna(subset=[a1, a2])
        report.update({
            "n_double_labeled": int(len(both)),
            "cohen_kappa": float(cohen_kappa_score(both[a1], both[a2])),
            "cohen_kappa_quadratic": float(cohen_kappa_score(both[a1], both[a2], weights="quadratic")),
            "raw_agreement": float((both[a1] == both[a2]).mean()),
            "confusion_matrix_rows_A1_cols_A2": confusion_matrix(both[a1], both[a2], labels=[0, 1, 2]).tolist(),
        })
        dis = both[both[a1] != both[a2]].reset_index()
        dis["gap"] = (dis[a1] - dis[a2]).abs()
        dis.to_csv(lab_dir / "disagreements.csv", index=False)
        report["n_disagreements"] = int(len(dis))
        report["n_disagreements_gap2"] = int((dis["gap"] == 2).sum())

        # Agreement per job family: both annotators are technical, so check non-technical JDs separately.
        occ = pd.read_csv(resolve(cfg["paths"].get("jd_occupations", "data/jd_occupations.csv")), dtype=str)
        family_of = occ.set_index("jd_id")["kaggle_category"].map(
            lambda c: "technical" if c in TECHNICAL_CATEGORIES else "non-technical")
        fam = both.reset_index()["jd_id"].map(family_of).astype(object).fillna("unknown").values
        report["by_job_family"] = {}
        for name in sorted(set(fam)):
            sub = both[fam == name]
            kappa = cohen_kappa_score(sub[a1], sub[a2]) if sub[a1].nunique() + sub[a2].nunique() > 2 else float("nan")
            report["by_job_family"][name] = {"n": int(len(sub)), "cohen_kappa": float(kappa),
                                             "raw_agreement": float((sub[a1] == sub[a2]).mean())}
            print(f"  {name}: kappa={kappa:.3f} raw agreement={(sub[a1] == sub[a2]).mean():.2f} on {len(sub)} pairs")
        print(f"kappa={report['cohen_kappa']:.3f} (quadratic {report['cohen_kappa_quadratic']:.3f}) "
              f"on {len(both)} pairs; {len(dis)} disagreements")
    res_dir = resolve(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "agreement.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    out = resolve(cfg["paths"]["qrels"])
    if args.interim_from:
        if args.interim_from not in wide.columns:
            raise SystemExit(f"No labels from annotator {args.interim_from}")
        col = wide[args.interim_from].dropna().astype(int).reset_index()
        col.columns = ["split", "jd_id", "resume_id", "grade"]
        col[["jd_id", "resume_id", "grade"]].to_csv(out, index=False)
        with open(out.with_name("qrels_source.json"), "w", encoding="utf-8") as f:
            json.dump({"source": f"interim: annotator {args.interim_from} only (adjudication pending)",
                       "n": int(len(col))}, f, indent=2)
        print(f"Wrote {len(col)} INTERIM judgments from {args.interim_from} -> {out}")
        return

    adj_path = lab_dir / "adjudication.csv"
    adj = pd.read_csv(adj_path, dtype={"jd_id": str, "resume_id": str}) if adj_path.exists() else pd.DataFrame(columns=["jd_id", "resume_id", "final_score", "reason"])
    adj = adj[pd.to_numeric(adj["final_score"], errors="coerce").notna()]  # blank rows = not yet adjudicated
    adj_map = {(r.jd_id, r.resume_id): int(float(r.final_score)) for r in adj.itertuples()}

    final, missing = [], []
    for (split, jd, rid), row in wide.iterrows():
        scores = row.dropna().astype(int).unique()
        if len(scores) == 1:
            final.append((jd, rid, int(scores[0])))
        elif (jd, rid) in adj_map:
            final.append((jd, rid, adj_map[(jd, rid)]))
        else:
            missing.append((jd, rid))
    if missing:
        raise SystemExit(f"{len(missing)} disagreements lack an entry in {adj_path.name} (see disagreements.csv). "
                         f"First: {missing[:3]}")
    pd.DataFrame(final, columns=["jd_id", "resume_id", "grade"]).to_csv(out, index=False)
    with open(out.with_name("qrels_source.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "adjudicated (agreed + adjudicated + singly labeled)", "n": len(final)}, f, indent=2)
    print(f"Wrote {len(final)} final judgments -> {out}")


if __name__ == "__main__":
    main()
