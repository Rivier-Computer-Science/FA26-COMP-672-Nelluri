# Data

## Layout
| Path | In git? | Contents |
|---|---|---|
| `raw/` | **no** (gitignored) | Downloaded resume dataset and your job-description CSV, exactly as obtained |
| `processed/` | **no** by default | `resumes.csv`, `job_descriptions.csv` from `src.ingest` |
| `processed/MANIFEST.json` | yes | Kept/dropped resume IDs, counts, SHA-256 hashes of raw and processed files |
| `splits.json` | yes | Fixed dev/test job-description IDs and the seed |
| `labels/` | yes | Rubric, labeling sheets, judgments, disagreements, adjudication, final `qrels.csv` |
| `toy/` | yes | Tiny **synthetic** dataset (12 resumes, 4 JDs) for smoke tests only |

Raw resume text is **not** committed (see the copyright caveat below). The resume IDs in
`MANIFEST.json` plus the steps below reproduce the processed corpus exactly.

## Resume corpus: Kaggle "Resume Dataset"
- **Source:** Snehaan Bhawal, *Resume Dataset*, Kaggle, version 1 (last updated 2021-08-08).
  https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset
- **License as listed on Kaggle:** CC0: Public Domain.
- **Provenance and caveat:** according to the dataset description, the resumes are *example resumes*
  scraped from livecareer.com. The CC0 label is the uploader's claim; the underlying text may remain
  subject to LiveCareer's rights. It is therefore used here for **non-commercial academic research
  only**, and the raw text is not redistributed in this repository.
- **Contents:** 2,400+ resumes; CSV columns `ID`, `Resume_str` (plain text), `Resume_html`,
  `Category` (24 job categories, e.g. HR, Information-Technology, Finance, Healthcare, Teacher,
  Engineering, Accountant, Banking, Sales, Construction). PDFs are also included but not used.
- **Download:** requires a free Kaggle account. Download the archive and place `Resume/Resume.csv`
  at `data/raw/Resume.csv`.
- **Download date:** TODO
- **Raw file SHA-256:** TODO (recorded automatically in `processed/MANIFEST.json`)
- **Columns used:** `ID` → `--resume-id-col`, `Resume_str` → `--resume-text-col`,
  `Category` → `--resume-category-col`. `Resume_html` is ignored.
- **Personal information:** the source resumes are templates/examples rather than real applicants'
  submissions, which lowers (but does not remove) privacy risk. `src.preprocess` also removes
  emails, URLs and phone numbers; names cannot be reliably removed with rules.
- **Category labels** are NOT used as relevance labels (they derive from job titles and would favor
  lexical matching). They are used only to choose which occupations the job descriptions cover.

## Job descriptions: adapted from the O*NET 31.0 Database
- **Source:** O*NET 31.0 Database, U.S. Department of Labor, Employment and Training Administration
  (USDOL/ETA). https://www.onetcenter.org/database.html
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://www.onetcenter.org/license_db.html
- **Download:** `db_31_0_text.zip` from https://www.onetcenter.org/dl_files/database/db_31_0_text.zip
  (no login), downloaded 2026-12-06, SHA-256
  `6883548adf5fde64cf6f801b35d15519c9225f2732c3cab0e281c652d16b23a9`. Unzip into `data/raw/onet/`.
- **Files used:** `Occupation Data.txt`, `Task Statements.txt`, `Software Skills.txt`
  (in release 31.0 the software list is named "Software Skills").
- **Occupations:** `data/jd_occupations.csv`: 22 occupations matched to 13 resume categories,
  including four same-field pairs at different seniority (HR specialist/manager, accountant/
  bookkeeping clerk, sales representative/manager) to test whether systems separate seniority.
- **Construction (deterministic):** `python -m src.build_jds`. Each JD = O*NET occupation description +
  its 6 most-endorsed Core tasks (by "Incumbents Responding"; Financial Analysts has no Core tasks, so
  its first 6 tasks by Task ID are used) + up to 6 "Hot Technology" software items, In-Demand first.
  O*NET wording is selected and concatenated, not reworded. Lengths: 100–209 words (median 133).
- **Output (committed, redistributable under CC BY 4.0):** `data/job_descriptions.csv`
  (`jd_id,title,onet_soc,kaggle_category,text`).
- **Change log:** `data/jd_sources.csv` lists, for each `jd_id`, the O*NET-SOC code, the exact task IDs
  and software items used, and the modification made, as the license page recommends.
- **Required attribution (keep in this README and in the report):**
  > This project includes information from the O*NET 31.0 Database by the U.S. Department of Labor,
  > Employment and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license. O*NET® is a
  > trademark of USDOL/ETA. [YOUR NAME] has modified all or some of this information. USDOL/ETA
  > has not approved, endorsed, or tested these modifications.

  (TODO: replace [YOUR NAME] with your name as you want it credited.)

## Considered and not used
| Dataset | Reason |
|---|---|
| `cnamuangtoun/resume-job-description-fit` (Hugging Face) | No license and no dataset card; label provenance cannot be documented |
| `saptarshideveloper/resume-score-details`, `0xnbk/resume-ats-score-v1-en` (Hugging Face) | Relevance/ATS scores generated by an LLM, not human judgments |
| RJDB benchmark (arXiv:2311.06383) | GPT-4-generated resumes and job descriptions; synthetic labels |
| CareerCorpus (Mendeley Data, CC BY 4.0) | Mostly derived from the same Kaggle resumes; adds little |

## Reproduce
```powershell
python -m src.build_jds
python -m src.ingest --resumes data/raw/Resume.csv --resume-id-col ID --resume-text-col Resume_str --resume-category-col Category --jds data/job_descriptions.csv
python -m src.splits
```
Ingest rules: NFKC normalization, PII removal, drop resumes under 30 words, drop exact
duplicates, then drop near-duplicates (TF-IDF cosine ≥ 0.95, keeping the first occurrence).
