# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

Small hands-on projects for learning Generative AI concepts by building. Each topic lives in its own numbered folder (`01_vector_databases/`, ...). Keep code short and readable, with comments that explain the concept, because being understood matters more than being production-ready.

## Commands

There is no build step, test suite or linter. Use the project's `.venv` (Python 3.11), not the global Python installs, which have different packages.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python 01_vector_databases/01_vector_database.py   # index the movies, run sample queries, then prompt
python 01_vector_databases/02_sparse_dense_hybrid_search.py   # compare BM25, dense and hybrid (RRF) results
python 02_rag_pipeline/01_basic_rag_pipeline.py   # index the PDF, then answer questions with Claude
python 02_rag_pipeline/02_evaluate_rag.py   # score retrieval and answers (--retrieval-only skips API calls)
python 02_rag_pipeline/03_sentence_window_retrieval.py   # same Q&A, but retrieves by sentence and sends a window
```

`tokenizers` must stay below 1.0: chromadb 1.5.9 calls `Tokenizer.enable_truncation`, which 1.0 removed, and indexing fails with an `AttributeError`.

The script ends in an interactive prompt. To run it unattended, pipe input to it (`"a magical school" | python ...`); it exits at end of input.

## 01_vector_databases

Data flow: `assets/movies_50.csv` → `01_vector_database.py` → `chroma_db/`

- Embeddings are implicit. `upsert(documents=...)` and `query(query_texts=...)` both use Chroma's default local model (all-MiniLM-L6-v2, downloaded on first run), so no API key is needed. Changing the model means using it for both indexing and queries, and rebuilding `chroma_db/`.
- `chroma_db/` is generated and gitignored. Indexing uses `upsert` and never deletes, so remove the folder after removing movies from the CSV, changing their IDs or changing the collection configuration.

## 02_rag_pipeline

Data flow: `assets/*.pdf` → `01_basic_rag_pipeline.py` (chunks) → `chroma_db/` → top 4 chunks → Claude

- Reuses Chroma's local default embeddings like 01, so only the answer step needs `ANTHROPIC_API_KEY` (read from the repo root `.env` by `python-dotenv`).
- Chunk ids are `<pdf name>-p<page>-c<n>` and indexing uses `upsert` without deleting, so remove `chroma_db/` after changing the PDF, `CHUNK_SIZE` or `CHUNK_OVERLAP`.
- Claude's reply can start with a thinking block, so read the text blocks, not `content[0]`.
- `02_evaluate_rag.py` imports the pipeline by file path (the name starts with a digit) and reuses its functions. Gold pages in `assets/eval_questions.json` are specific to the bundled PDF; rewrite them if you change it.
- `03_sentence_window_retrieval.py` loads the basic pipeline by path and reuses `load_pdf` and `answer`. It stores sentences in a separate collection (`pdf_sentences`) in the same `chroma_db/`. A pipeline file scored by `02_evaluate_rag.py --pipeline` must expose `chunk_pages`, `build_collection`, `retrieve`, `answer`, `SETTINGS`, `PDF_FILE`, `MODEL` and `TOP_K`.
