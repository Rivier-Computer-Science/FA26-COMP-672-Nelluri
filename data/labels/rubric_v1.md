# Relevance Labeling Rubric (v1.0)

**Task:** given one job description (JD) and one resume, judge how well the resume matches the
JD's requirements. Judge from the resume text only, with no outside knowledge about the person.

## Who labels
| Annotator ID | Who | Labels |
|---|---|---|
| A1 | Project author; MS in Computer Science, currently an MS in AI student; working as an AI/Python data engineer; has interviewed and evaluated candidates for AI developer roles | all pooled pairs (dev and test) |
| A2 | Second annotator; MS in Computer Science; working as a data engineer; no hiring experience | ≥ 25% of pairs, sampled across JDs (`--sample 0.25`, seed 672) |

Note: both annotators have technical backgrounds. Agreement is reported per job family (technical vs.
non-technical JDs) so that any weaker judgment on non-technical roles (e.g. nurse, chef, aircraft
mechanic) is visible, and this is discussed as a limitation.

Annotators label independently and do not see system names, ranks or scores (the pool is shuffled).

**Suggested grades (A1 only).** For each pooled pair, an AI assistant applied this rubric to propose a
grade with a one-line reason (`suggestions_{split}.csv`). A1 reviews the full resume for every pair and
accepts or changes the suggestion; the final grade is A1's. The labeling tool records each suggestion and
whether it was accepted (`suggested`, `accepted_suggestion` columns), and the acceptance rate is reported.
Grades changed on a second pass (`--redo`) are marked in the `revised` column.
A2 never sees the suggestions, so A1–A2 agreement remains an independent check.

## Grades
| Grade | Label | Rule |
|---|---|---|
| **2** | Strong match | Shows most (≈70%+) of the JD's *required* skills or clear equivalents **and** a roughly matching experience level |
| **1** | Partial match | Same field or role family but missing key required skills, **or** right skills at the wrong seniority |
| **0** | Not relevant | Different role or field; few required skills; or only incidental keyword overlap |

## Decision rules
1. **Equivalents count.** A skill counts if the resume describes it in other words, e.g. "Airflow DAGs" counts for "workflow orchestration" and "ETL" counts for "data pipelines". Add each new equivalence you rely on to the log below.
2. **Evidence over keywords.** A skills list with no supporting experience counts for at most grade 1. Keyword stuffing (a list of terms unrelated to the actual work history) = 0.
3. **Seniority mismatch** (e.g. a senior JD and an entry-level resume, or the reverse) caps the grade at 1.
4. **Preferred/"nice to have"** skills never decide between grades 1 and 2; only required skills do.
5. **Unreadable or garbled resume** = 0, with "parse" in the notes.
6. When torn between two grades, write the reason in `notes`; do not discuss with the other annotator until agreement is computed.

## Disagreement procedure
1. Run `python -m src.agreement` **before** any discussion; the reported Cohen's kappa (unweighted and quadratic-weighted) is the agreement number in the report.
2. Every disagreement is listed in `disagreements.csv`.
   - **Gap of 1** (0 vs 1, 1 vs 2): the annotators discuss; if still unresolved, take the **lower** grade.
   - **Gap of 2** (0 vs 2): always discussed; if the rubric was unclear, add a decision rule (new rubric version, see change log).
3. The final grade and a one-line reason go in `adjudication.csv` (`jd_id,resume_id,final_score,reason`).

## Test-set protection
- Dev and test JDs are fixed in `data/splits.json` before labeling.
- Rubric changes after test labeling begins are logged and applied to all test pairs.
- Test labels are never used for tuning (`tune_hybrid` and all design choices use dev only).

## Equivalence log
| Term in JD | Accepted equivalent in resume | Added (date) |
|---|---|---|
| | | |

## Change log
| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-12-07 | Initial version; frozen after the practice round (number of practice pairs recorded here) |
