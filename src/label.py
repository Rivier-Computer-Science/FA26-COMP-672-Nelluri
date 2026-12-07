"""Terminal labeling tool for the blind relevance sheets.

    python -m src.label --split dev --annotator A1
    python -m src.label --split dev --annotator A2 --sample 0.25   # second annotator: 25% subset
    python -m src.label --split dev --annotator A1 --redo JD18:54201930,JD11   # re-grade items

Shows the job description, then one resume at a time (no system, rank or score shown), and
saves your grade to data/labels/sheet_{split}_{annotator}.csv after EVERY answer, so you can
stop and resume at any time. Keys:
    0 / 1 / 2   grade (see data/labels/rubric_v1.md)
    n           add a note to the previous answer
    s           skip for now          b   go back one item
    q           save and quit
The --sample subset is drawn per job description with a fixed seed, so it is reproducible.
"""
from __future__ import annotations

import argparse
import os
import shutil
import textwrap

import numpy as np
import pandas as pd

from .common import load_config, load_corpus, load_jds, resolve


def wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.fill(p, width) for p in text.split("\n"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of pairs per JD to label")
    ap.add_argument("--max-words", type=int, default=0, help="truncate resume display (0 = full text)")
    ap.add_argument("--no-suggestions", action="store_true",
                    help="hide suggested grades (always hidden for annotators other than A1)")
    ap.add_argument("--redo", default="",
                    help="re-grade already labeled items: comma-separated JD ids and/or JD:resume pairs, "
                         "e.g. JD18 or JD18:54201930,JD18:13014900")
    args = ap.parse_args()
    cfg = load_config(args.config)

    path = resolve(cfg["paths"].get("labels_dir", "data/labels")) / f"sheet_{args.split}_{args.annotator}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python -m src.pooling --split {args.split} --annotators {args.annotator}")
    sheet = pd.read_csv(path, dtype=str).fillna("")
    for col in ("suggested", "accepted_suggestion", "revised"):
        if col not in sheet.columns:
            sheet[col] = ""
    # Suggested grades (protocol in rubric_v1.md) are shown only to A1, who verifies each one.
    # A2 never sees them, so A1-A2 agreement stays an independent check.
    sugg = {}
    sugg_path = path.parent / f"suggestions_{args.split}.csv"
    if args.annotator == "A1" and not args.no_suggestions and sugg_path.exists():
        sdf = pd.read_csv(sugg_path, dtype=str).fillna("")
        sugg = {(r.jd_id, r.resume_id): (r.suggested, r.reason) for r in sdf.itertuples()}
        print(f"Showing suggested grades from {sugg_path.name}: press Enter to accept, or type 0/1/2 to change.")
    if args.sample < 1.0:
        rng = np.random.default_rng(cfg["seed"])
        keep = []
        for _, g in sheet.groupby("jd_id", sort=False):
            n = max(1, round(len(g) * args.sample))
            keep += list(rng.choice(g.index.to_numpy(), size=n, replace=False))
        todo_idx = [i for i in sheet.index if i in set(keep)]
    else:
        todo_idx = list(sheet.index)

    jds = load_jds(cfg).set_index("jd_id")
    text_of = dict(zip(*load_corpus(cfg)[["resume_id", "text"]].values.T))
    width = min(shutil.get_terminal_size((100, 40)).columns, 110)

    # order by JD so the labeler reads each job description once
    todo_idx.sort(key=lambda i: (sheet.at[i, "jd_id"], i))
    redo = [t.strip() for t in args.redo.split(",") if t.strip()]
    if redo:
        jd_ids = {t for t in redo if ":" not in t}
        pairs = {tuple(t.split(":", 1)) for t in redo if ":" in t}
        pending = [i for i in todo_idx if sheet.at[i, "jd_id"] in jd_ids
                   or (sheet.at[i, "jd_id"], sheet.at[i, "resume_id"]) in pairs]
        if not pending:
            raise SystemExit(f"--redo matched no items in {path.name}")
        print(f"Re-grading {len(pending)} item(s). [Enter] keeps the current grade.")
    else:
        pending = [i for i in todo_idx if sheet.at[i, "score"] == ""]
        print(f"{len(todo_idx) - len(pending)}/{len(todo_idx)} already labeled. Rubric: data/labels/rubric_v1.md")

    pos, last_jd, prev = 0, None, None
    while pos < len(pending):
        i = pending[pos]
        jd_id, rid = sheet.at[i, "jd_id"], sheet.at[i, "resume_id"]
        if jd_id != last_jd:
            os.system("cls" if os.name == "nt" else "clear")
            print("=" * width + f"\nJOB DESCRIPTION {jd_id}: {jds.loc[jd_id, 'title']}\n" + "=" * width)
            print(wrap(jds.loc[jd_id, "text"], width))
            input("\n[Enter] to start labeling resumes for this job description...")
            last_jd = jd_id
        words = text_of[rid].split()
        shown = " ".join(words[: args.max_words]) + " [...]" if args.max_words and len(words) > args.max_words else text_of[rid]
        if redo:
            counter = f"redo {pos + 1}/{len(pending)}"
        else:
            counter = f"{sum(sheet.at[j, 'score'] != '' for j in todo_idx) + 1}/{len(todo_idx)}"
        print("\n" + "-" * width + f"\n[{counter}] JD {jd_id} ({jds.loc[jd_id, 'title']})  |  resume {rid}\n" + "-" * width)
        print(wrap(shown, width))
        sg = sugg.get((jd_id, rid))
        if sg:
            print(f"\nSUGGESTED: {sg[0]}  ({sg[1]})")
        current = sheet.at[i, "score"]
        if redo:
            print(f"YOUR CURRENT GRADE: {current or '(none)'}")
            prompt = "[Enter]=keep current, " if current else ""
        else:
            prompt = "[Enter]=accept suggestion, " if sg else ""
        ans = input(f"\nGrade {prompt}0/1/2 (n=note on previous, s=skip, b=back, q=quit): ").strip().lower()
        if ans == "":
            ans = current if redo else (sg[0] if sg else "")
        if ans in {"0", "1", "2"}:
            if redo and current and ans != current:
                sheet.at[i, "revised"] = "1"
            sheet.at[i, "score"] = ans
            if sg:
                sheet.at[i, "suggested"] = sg[0]
                sheet.at[i, "accepted_suggestion"] = "1" if ans == sg[0] else "0"
            sheet.to_csv(path, index=False)
            prev, pos = i, pos + 1
        elif ans == "n" and prev is not None:
            sheet.at[prev, "notes"] = input("Note: ").strip()
            sheet.to_csv(path, index=False)
        elif ans == "s":
            pos += 1
        elif ans == "b" and pos > 0:
            pos -= 1
            if not redo:
                sheet.at[pending[pos], "score"] = ""
        elif ans == "q":
            break
    sheet.to_csv(path, index=False)
    left = sum(sheet.at[j, "score"] == "" for j in todo_idx)
    print(f"Saved {path}. Remaining in this set: {left}")


if __name__ == "__main__":
    main()
