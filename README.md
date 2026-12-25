# Document Intelligence

[Live demo](https://saniya-document-intelligence.streamlit.app)

[![Project checks](https://github.com/saniyapu/document-intelligence/actions/workflows/checks.yml/badge.svg)](https://github.com/saniyapu/document-intelligence/actions/workflows/checks.yml)

Search NIST AI risk publications using keyword, semantic, and hybrid retrieval. Inspect ranked source excerpts, open the cited PDF pages, and download search results as JSON.

## Features

- PDF extraction with document provenance and PDF page references.
- Overlapping chunks with preserved source text and character offsets.
- SQLite FTS5 keyword search with BM25 ranking.
- Semantic search using pretrained `intfloat/e5-small-v2` embeddings.
- Hybrid retrieval using reciprocal rank fusion.
- Development and held-out retrieval evaluation.
- Streamlit interface with source links and JSON export.
- Automated chunking, keyword search, and evaluation-integrity checks.

## Documents and index

The corpus contains two public NIST publications:

- [AI Risk Management Framework 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf)
- [Generative Artificial Intelligence Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)

| Property | Value |
|---|---|
| Documents | 2 |
| PDF pages | 112 |
| Searchable chunks | 493 |
| Target chunk size | 100 words |
| Overlap | 20 words |
| Embedding dimensions | 384 |
| Embedding model | `intfloat/e5-small-v2` |
| Model revision | `ffb93f3bd4047442299a41ebb6fa998a38507c52` |

Citations use PDF page positions starting at 1. These can differ from the page numbers printed inside the documents.

The index stores normalized embeddings and corpus metadata. Loading validates the source chunk hash, chunk ordering, dimensions, and vector integrity.

## Retrieval evaluation

The curated evaluation set contains 28 questions: 14 development and 14 held-out test questions. Each split contains 10 answerable and 4 unsupported questions.

The following retrieval metrics apply only to the 10 answerable questions in each split. A hit requires a retrieved chunk containing the annotated evidence anchor on the annotated source page.

### Development results

| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| Keyword | 60% | 90% | 90% | 0.750 |
| Semantic | 90% | 100% | 100% | 0.950 |
| Hybrid | 90% | 90% | 100% | 0.925 |

### Held-out test results

| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| Keyword | 80% | 90% | 90% | 0.850 |
| Semantic | 50% | 70% | 80% | 0.625 |
| Hybrid | 70% | 90% | 90% | 0.783 |

Semantic search was selected as the interface default using development results. Keyword and hybrid retrieval performed better on the held-out test set. All three methods remain available.

These results describe a small, curated benchmark; they do not establish performance on other documents or question distributions.

Questions and evidence annotations are in `evaluation/questions.json`. Detailed results are in `reports/retrieval_dev.json` and `reports/retrieval_test.json`.

## Run locally

Use Python 3.12. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

On Linux or macOS, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

The supplied index and chunks allow the app to run without rebuilding embeddings. The embedding model downloads on the first semantic or hybrid search and is cached for reuse.

If Windows application-control policy blocks scientific-library binaries, use a compatible Linux or Colab environment.

## Tests and evaluation

Run from the repository root with the project environment active:

```bash
python -m unittest discover -s src -p "test_*.py" -v
python src/validate_evaluation.py
```

Run retrieval evaluation:

```bash
python src/evaluate_retrieval.py --split dev
python src/evaluate_retrieval.py --split test
```

GitHub Actions runs syntax checks, chunking and keyword tests, and evaluation-anchor validation. It does not rerun the embedding model benchmark.

## Project organization

- `streamlit_app.py`: deployed search interface.
- `src/`: document processing, retrieval, evaluation, and tests.
- `data/documents/`: source PDFs and manifest.
- `data/processed/`: extracted pages and searchable chunks.
- `data/index/`: precomputed semantic index.
- `evaluation/`: annotated development and test questions.
- `reports/`: validation and evaluation outputs.
- `.github/workflows/`: automated checks.

## Scope and limitations

The deployed application returns document excerpts. It does not generate answers or determine whether a question is answerable.

Semantic and hybrid search can return related excerpts for unsupported questions. Ranking scores are not confidence probabilities, and scores from different methods are not directly comparable.

PDF extraction can preserve awkward line breaks, hyphenation, footnotes, or table fragments. Source links allow users to inspect the original pages.

Answer-generation experiments were excluded from the deployed application after development checks revealed factual, citation, and abstention errors.

## Technology

Python, pypdf, SQLite FTS5, NumPy, Sentence Transformers, E5 embeddings, Streamlit, unittest, and GitHub Actions.
