"""Build job descriptions (the queries) from the O*NET 31.0 Database, deterministically.

    python -m src.build_jds --onet-dir data/raw/onet

Input:  data/jd_occupations.csv   chosen occupations (jd_id, onet_soc, kaggle_category, title)
Output: data/job_descriptions.csv jd_id, title, onet_soc, kaggle_category, text
        data/jd_sources.csv       exactly which O*NET task IDs and software items each JD uses

Each JD = occupation description + the `n_tasks` most-endorsed Core tasks (by "Incumbents
Responding", falling back to Supplemental tasks when an occupation has no Core tasks) + up to
`n_tools` "Hot Technology" software items (In-Demand items first). The text is O*NET wording,
selected and assembled; it is not rewritten. O*NET phrasing is task-oriented ("Confer with...",
"Prepare..."), which differs from how resumes describe the same work: a natural source of the
vocabulary mismatch this project studies.

Content from the O*NET 31.0 Database by USDOL/ETA, used under CC BY 4.0 (see data/README.md).
"""
from __future__ import annotations

import argparse

import pandas as pd

from .common import resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onet-dir", default="data/raw/onet")
    ap.add_argument("--occupations", default="data/jd_occupations.csv")
    ap.add_argument("--n-tasks", type=int, default=6)
    ap.add_argument("--n-tools", type=int, default=6)
    args = ap.parse_args()
    d = resolve(args.onet_dir)
    read = lambda name: pd.read_csv(d / name, sep="\t", dtype=str, encoding="utf-8")  # noqa: E731

    occ = read("Occupation Data.txt").set_index("O*NET-SOC Code")
    tasks = read("Task Statements.txt")
    tasks["n_resp"] = pd.to_numeric(tasks["Incumbents Responding"], errors="coerce").fillna(0)
    soft = read("Software Skills.txt")
    chosen = pd.read_csv(resolve(args.occupations), dtype=str).fillna("")

    jds, sources = [], []
    for row in chosen.itertuples(index=False):
        soc = row.onet_soc
        if soc not in occ.index:
            raise SystemExit(f"{row.jd_id}: unknown O*NET-SOC code {soc}")
        t = tasks[tasks["O*NET-SOC Code"] == soc]
        core = t[t["Task Type"] == "Core"]
        pool = core if len(core) else t
        picked = pool.sort_values(["n_resp", "Task ID"], ascending=[False, True]).head(args.n_tasks)

        s = soft[(soft["O*NET-SOC Code"] == soc) & (soft["Hot Technology"] == "Y")]
        s = s.assign(demand=(s["In Demand"] == "Y").astype(int))
        tools = s.sort_values(["demand", "Workplace Example"], ascending=[False, True]).head(args.n_tools)

        text = (
            f"{row.title}. {occ.loc[soc, 'Description']} "
            f"Responsibilities: {' '.join(picked['Task'])} "
            + (f"Required tools and technologies: {', '.join(tools['Workplace Example'])}." if len(tools) else "")
        ).strip()
        jds.append({"jd_id": row.jd_id, "title": row.title, "onet_soc": soc,
                    "kaggle_category": row.kaggle_category, "text": text})
        sources.append({"jd_id": row.jd_id, "onet_soc": soc, "onet_title": occ.loc[soc, "Title"],
                        "task_type_used": "Core" if len(core) else "Supplemental/all",
                        "task_ids": ";".join(picked["Task ID"]),
                        "software": ";".join(tools["Workplace Example"]),
                        "modification": "selected and concatenated; title shortened; no rewording"})

    pd.DataFrame(jds).to_csv(resolve("data/job_descriptions.csv"), index=False)
    pd.DataFrame(sources).to_csv(resolve("data/jd_sources.csv"), index=False)
    lens = [len(j["text"].split()) for j in jds]
    print(f"Wrote {len(jds)} job descriptions (words: min {min(lens)}, median {sorted(lens)[len(lens)//2]}, max {max(lens)})")


if __name__ == "__main__":
    main()
