# Resume and Job Description Matching: Lexical vs. Dense Retrieval

COMP 672 Speech and Language Processing, Final Project (Fall 2026).

## Question
Given an English job description (JD) and a fixed pool of resumes, does **dense retrieval with
a pretrained Sentence-BERT bi-encoder** rank relevant resumes higher than a **BM25 lexical
baseline**? And how much of any difference comes from letting the encoder see the whole resume
(chunking) rather than only its first 256 word pieces (truncation)?

- **Input:** one JD (English text). **Output:** resumes ranked by score.
- **Users:** recruiters screening applicants. This is a decision *aid*, not a decision maker (see Ethics).
- **Primary metric:** nDCG@5 on graded labels (0/1/2), averaged over held-out JDs. (Depth 5 matches the
  labeling pool: the top 5 of each system + 5 random resumes per JD are judged.)
- **Pre-registered success criterion:** `sbert_chunk − bm25` nDCG@5 ≥ 0.05 **and** the 95% paired
  bootstrap CI (resampled over JDs) excludes 0. A negative or null result is reported as such.
- **Budget:** CPU only, no paid APIs; 22 JDs (6 dev, 16 test), about 410 judged pairs.

## Systems
| Name | What it is | Role |
|---|---|---|
| `tfidf` | TF-IDF (1–2 grams, sublinear tf) + cosine | lexical baseline |
| `bm25` | Okapi BM25 (k1=1.2, b=0.75), implemented in `src/lexical.py` | **main baseline** |
| `sbert_trunc` | `all-MiniLM-L6-v2`, resume truncated at 256 word pieces | ablation |
| `sbert_chunk` | same model, resume split into 150-word windows, max chunk similarity | **proposed** |
| `hybrid` | α·dense + (1−α)·BM25 after min-max normalization, α tuned on dev | extension |

The pretrained encoder is used **unchanged** (no fine-tuning). Everything else (BM25, chunking,
fusion, metrics, bootstrap, diagnostics) is implemented in this repository.

**Controlled comparison:** `sbert_trunc` vs. `sbert_chunk` use the same model, corpus, split and JD
encoding; only resume coverage changes.
**Diagnostic:** `src.diagnostic substitution` replaces skill terms in strongly relevant resumes with
paraphrases and measures each system's rank drop, testing the assumption that dense retrieval is
robust to vocabulary mismatch. `src.diagnostic truncation` measures how much text truncation hides.

## Course connections (Jurafsky & Martin, *Speech and Language Processing*, 3rd ed., Aug 2026 draft)
- **Ch. 2, words and tokens:** normalization and the technical-aware tokenizer (`src/preprocess.py`).
- **Ch. 5, embeddings:** TF-IDF weighting and cosine similarity vs. dense vectors.
- **Ch. 11, information retrieval:** BM25, bi-encoder dense retrieval, nDCG/Recall@k/MRR, pooling.
- **Transformer / contextual-embedding chapters:** WordPiece input limit and mean pooling of contextual
  token vectors, which motivate the truncation-vs-chunking ablation.

## Repository layout
```
configs/       experiment.yaml (all settings), toy.yaml (smoke test), synonyms.yaml (diagnostic)
data/          see data/README.md: provenance, splits, labels, rubric
src/           pipeline modules (run as python -m src.<module>)
tests/         unit tests (metrics, tokenizer, boundary cases)
runs/          saved rankings: {system}_{split}.tsv  (jd_id, resume_id, rank, score)
results/       metrics, CIs, comparisons, diagnostics, tables, figures, run_info_*.json
examples/      sample JDs for the inference demo
report/        written report source and PDF
```

## Setup
Tested with Python 3.13 on Windows 11, CPU only.
```powershell
py -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q
```
The Sentence-BERT model (~90 MB) is downloaded from Hugging Face on first use and cached.
Record the exact versions in `requirements-lock.txt` with `pip freeze > requirements-lock.txt`.

## Smoke test (synthetic toy data, about 1 minute)
```powershell
python -m src.splits --config configs/toy.yaml --force
python -m src.run_experiment --config configs/toy.yaml --split dev
python -m src.rank --config configs/toy.yaml --jd-file examples/data_engineer.txt --top 5
```
Toy results show only that the code runs; they are **not** evidence about resume matching.

## Full workflow (run in this order)
| # | Step | Command |
|---|---|---|
| 0 | Build JDs from O*NET | `python -m src.build_jds` |
| 1 | Ingest + freeze corpus | `python -m src.ingest --resumes data/raw/Resume.csv --resume-id-col ID --resume-text-col Resume_str --resume-category-col Category --jds data/job_descriptions.csv` |
| 2 | Fix dev/test split by JD | `python -m src.splits` |
| 3 | Rankings for pooling (no labels yet) | `python -m src.run_experiment --split dev --no-eval` (repeat for `test`) |
| 4 | Build blind labeling pools | `python -m src.pooling --split dev` (repeat for `test`) |
| 5 | Label (blind), then agreement + adjudication → `qrels.csv` | `python -m src.label --split dev --annotator A1` (A2: add `--sample 0.25`; re-grade with `--redo`), repeat for `test`, then `python -m src.agreement` (interim: `--interim-from A1`) |
| 6 | Development evaluation + tuning | `python -m src.run_experiment --split dev`, `python -m src.tune_hybrid`, `python -m src.diagnostic truncation` |
| 7 | **Freeze**: commit config with pinned model revision and α | `git commit` |
| 8 | Final test evaluation (once) | `python -m src.run_experiment --split test --final` |
| 9 | Diagnostic + failure examples | `python -m src.diagnostic substitution --split test`, `python -m src.inspect_examples --split test` |
| 10 | Tables and figures | `python -m src.make_tables --split test` |
| 11 | Demo / inference | `python -m src.rank --jd-file examples/data_engineer.txt --system sbert_chunk` |

## Project status (2026-12-07)
| Stage | Status |
|---|---|
| Data: corpus frozen (2,473 resumes), 22 JDs, dev/test split | Done |
| All five systems run; rankings saved (`runs/`) | Done |
| Truncation diagnostic, label-free system comparison (`src.preliminary`) | Done |
| Blind labeling pools (414 pairs) and rubric | Done |
| Relevance labeling: A1 all 414 pairs; A2 dev sample (28 pairs) | Done |
| Agreement before discussion (κ = 0.125 on 28 dev pairs) | Done |
| Dev tuning (α = 0.3), frozen config, single final test evaluation, diagnostics | Done, on **interim labels** (A1 only) |
| A2 test sample, adjudication, re-run of the frozen test evaluation on adjudicated labels | Pending |

## Results (test, 16 JDs, interim A1 labels)
| System | nDCG@5 [95% CI] |
|---|---|
| TF-IDF | 0.589 [0.496, 0.676] |
| BM25 (baseline) | 0.536 [0.454, 0.623] |
| SBERT truncated | 0.670 [0.570, 0.770] |
| SBERT chunked (proposed) | 0.581 [0.474, 0.691] |
| Hybrid (α = 0.3) | 0.572 [0.489, 0.656] |

Main comparison (chunked − BM25): +0.045 [−0.073, +0.161], so the success criterion is **not met** (null result).
Full tables: `results/tables_test.md`; agreement: `results/agreement.json`; label source: `data/labels/qrels_source.json`.
Labels were entered with suggested grades that A1 reviewed (see `data/labels/rubric_v1.md`); the report discusses
the resulting limitation. After adjudication, `python -m src.agreement` (without `--interim-from`) rebuilds
`qrels.csv`, and the frozen test evaluation can be re-run.

## Reproducibility record
- Seed: `672` (`configs/experiment.yaml`); the split, pooling and bootstrap use it.
- Model: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`,
  max_seq_length 256, L2-normalized embeddings, CPU inference.
- Hardware: Intel Core i7-1360P (13th gen), 16 GB RAM, Windows 11, no GPU.
- Runtime: corpus embedding about 11 minutes (cached afterwards in `cache/`); mean per-query latency
  0.01 s (BM25), 0.03 s (TF-IDF), 0.07 s (Sentence-BERT), from `results/run_info_test_pooling.json`.
- Corpus: raw `Resume.csv` SHA-256 `816a7cd985a9a41e3ce8d1e83cb7e1beb1e854a89c1cf1fd0d75494faaa0559d`;
  processed-corpus hash and kept IDs in `data/processed/MANIFEST.json`.
- Exact package versions: `requirements-lock.txt`.

## Evaluation conventions
Labels 0/1/2 from pooled, blind judgments (`data/labels/rubric_v1.md`); unjudged = 0. nDCG gain
2^g − 1. P@k/R@k/MRR count grade ≥ 1 as relevant. Uncertainty: 95% bootstrap (10,000 resamples),
unit = JD; paired for system differences. This captures variation across JDs, not labeling noise
(reported separately as Cohen's kappa) or pool bias (systems outside the pool may be under-credited).

## Ethics and responsible use (expanded in the report)
Rankings can encode bias present in resumes, in the pretrained model, and in labels. Resumes are
personal data: PII is scrubbed where possible and raw data is not committed. Output is a screening
aid only and must not be the sole basis for hiring decisions.

## Acknowledgments
- Pretrained model: Reimers & Gurevych (2019), Sentence-BERT; `all-MiniLM-L6-v2` from the sentence-transformers project.
- Libraries: scikit-learn, sentence-transformers, PyTorch, pandas, NumPy, SciPy, matplotlib.
- Data: Kaggle *Resume Dataset* (S. Bhawal) and the O*NET 31.0 Database (USDOL/ETA, CC BY 4.0); see `data/README.md`.
- Annotation: a second annotator (A2) provides relevance labels for a 25% sample (see `data/labels/rubric_v1.md`).
- An AI assistant (Claude) was used for coding and documentation assistance.
