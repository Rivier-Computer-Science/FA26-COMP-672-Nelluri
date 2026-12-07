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

If the dataset's license allows redistribution, you may commit `processed/`; otherwise the IDs
in `MANIFEST.json` plus the steps below reproduce it exactly.

## Resume corpus (TODO: fill in once chosen)
- **Name / source URL:**
- **License / usage conditions:** (check that academic use is allowed, and whether redistribution is)
- **Download date:**
- **Raw file SHA-256:** (printed in `processed/MANIFEST.json`)
- **Columns used:** id → `--resume-id-col`, text → `--resume-text-col`, category → `--resume-category-col`
- **Personal information:** describe what the dataset already anonymizes. `src.preprocess` removes
  emails, URLs and phone numbers; names are not reliably removable with rules.

## Job descriptions (TODO)
Format: `data/raw/job_descriptions.csv` with columns `jd_id,title,text`.
Document where each came from. Options that avoid licensing problems: write them yourself,
or adapt the public-domain task and skill descriptions from O*NET (U.S. Department of Labor).
Aim for about 20 JDs spread over the occupations present in the resume corpus.

## Reproduce
```powershell
python -m src.ingest --resumes data/raw/<file>.csv --resume-id-col <id> --resume-text-col <text> --resume-category-col <category> --jds data/raw/job_descriptions.csv
python -m src.splits
```
Ingest rules: NFKC normalization, PII removal, drop resumes under 30 words, drop exact
duplicates, then drop near-duplicates (TF-IDF cosine ≥ 0.95, keeping the first occurrence).
