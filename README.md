# genAI
Small hands-on projects for learning Generative AI: experimenting with LLMs, tools, and frameworks to understand the concepts by building.

## Projects

| Folder | What it covers |
|---|---|
| [01_vector_databases](01_vector_databases/) | Semantic search over 50 movies with Chroma DB |

## Setup

You need Python 3.11. From the repository root, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install chromadb "tokenizers<1.0" rank_bm25
```

On macOS or Linux, use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

Keep `tokenizers` below 1.0. With 1.0, chromadb 1.5.9 fails with `'tokenizers.Tokenizer' object has no attribute 'enable_truncation'`.

## 01. Vector databases

```powershell
python 01_vector_databases/01_vector_database.py
```

The script loads [movies_50.csv](01_vector_databases/assets/movies_50.csv) into Chroma, runs a few sample searches, then waits for your own queries. Press Enter on an empty line to quit. The first run downloads the embedding model (about 80 MB). It runs locally, so you don't need an API key.

To compare keyword (BM25), meaning-based (dense) and hybrid search side by side:

```powershell
python 01_vector_databases/02_sparse_dense_hybrid_search.py
```

### How it works

1. Each movie's title, genre and overview are turned into an embedding, a list of numbers that captures meaning.
2. Year, genre and rating are stored as metadata.
3. A query is embedded the same way, and Chroma returns the closest movies. A lower distance means a closer match.

### What you can try

- Search by meaning: `a prison escape and friendship` finds *The Shawshank Redemption*.
- Filter by metadata, in code:

  ```python
  search(collection, "space survival", where={"genre": "Sci-Fi"})
  ```

The database is saved in `01_vector_databases/chroma_db/`. Delete that folder to rebuild it from scratch.

### Fetching different movies (optional)

[utils.py](01_vector_databases/utils.py) replaces `movies_50.csv` with top-rated movies from [TMDB](https://www.themoviedb.org). It needs a free API key. Delete `chroma_db/` first if it exists, so old and new movies don't mix.

```powershell
pip install requests pandas
$env:TMDB_API_KEY = "your_key_here"
python 01_vector_databases/utils.py
```
