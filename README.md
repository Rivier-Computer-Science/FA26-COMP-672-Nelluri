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

## Course connections (Jurafsky & Martin, SLP3, Aug 2026 draft; TODO: verify chapter numbers)
- **Ch. 2, words and tokens:** normalization and the technical-aware tokenizer (`src/preprocess.py`).
- **Ch. 5, embeddings:** TF-IDF weighting and cosine similarity vs. dense vectors.
- **Ch. 11, information retrieval:** BM25, bi-encoder dense retrieval, nDCG/Recall@k/MRR, pooling.
- **Encoder / transformer chapters:** WordPiece input limit, mean pooling (motivates the ablation).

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
| 5 | Label (blind), then agreement + adjudication → `qrels.csv` | `python -m src.label --split dev --annotator A1` (A2: add `--sample 0.25`), repeat for `test`, then `python -m src.agreement` |
| 6 | Development evaluation + tuning | `python -m src.run_experiment --split dev`, `python -m src.tune_hybrid`, `python -m src.diagnostic truncation` |
| 7 | **Freeze**: commit config with pinned model revision and α | `git commit` |
| 8 | Final test evaluation (once) | `python -m src.run_experiment --split test --final` |
| 9 | Diagnostic + failure examples | `python -m src.diagnostic substitution --split test`, `python -m src.inspect_examples --split test` |
| 10 | Tables and figures | `python -m src.make_tables --split test` |
| 11 | Demo / inference | `python -m src.rank --jd-file examples/data_engineer.txt --system sbert_chunk` |

## Reproducibility record (TODO: fill in from results/run_info_test.json)
- Seed: `672` (`configs/experiment.yaml`); the split, pooling and bootstrap use it.
- Model: `sentence-transformers/all-MiniLM-L6-v2`, revision `TODO`, max_seq_length 256, normalized embeddings.
- Hardware: TODO (CPU model, RAM). Runtime: TODO (index build, per-query latency per system).
- Corpus SHA-256: TODO. Final commit for submission: TODO.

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
- **Generative AI assistance:** the initial project scaffold (module structure and first drafts of
  the pipeline code, tests and documentation) was produced with Claude (Anthropic) in Claude Code.
  TODO: describe your own contributions (data selection, labeling, experiments, analysis, changes
  to the code, report writing) and any further AI use.
