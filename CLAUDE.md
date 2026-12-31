# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

Small hands-on projects for learning Generative AI concepts by building. Each topic lives in its own numbered folder (`01_vector_databases/`, ...). Keep code short and readable, with comments that explain the concept, because being understood matters more than being production-ready.

## Commands

There is no build step, test suite or linter. Use the project's `.venv` (Python 3.11), not the global Python installs, which have different packages.

```powershell
.\.venv\Scripts\Activate.ps1
pip install chromadb "tokenizers<1.0" rank_bm25 requests pandas
python 01_vector_databases/01_vector_database.py   # index the movies, run sample queries, then prompt
python 01_vector_databases/02_sparse_dense_hybrid_search.py   # compare BM25, dense and hybrid (RRF) results
```

`tokenizers` must stay below 1.0: chromadb 1.5.9 calls `Tokenizer.enable_truncation`, which 1.0 removed, and indexing fails with an `AttributeError`.

The script ends in an interactive prompt. To run it unattended, pipe input to it (`"a magical school" | python ...`); it exits at end of input.

## 01_vector_databases

`utils.py` (optional, TMDB API) → `assets/movies_50.csv` → `01_vector_database.py` → `chroma_db/`

- Embeddings are implicit. `upsert(documents=...)` and `query(query_texts=...)` both use Chroma's default local model (all-MiniLM-L6-v2, downloaded on first run), so no API key is needed. Changing the model means using it for both indexing and queries, and rebuilding `chroma_db/`.
- `chroma_db/` is generated and gitignored. Indexing uses `upsert` and never deletes, so remove the folder after removing movies from the CSV, changing their IDs or changing the collection configuration.
- The committed CSV uses IDs 1–50. `utils.py` overwrites it using TMDB IDs, so delete `chroma_db/` after running it, or the old movies stay alongside the new ones.
- `utils.py` reads `TMDB_API_KEY` from the environment (it does not load `.env`).
