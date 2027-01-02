# genAI
Small hands-on projects for learning Generative AI: experimenting with LLMs, tools, and frameworks to understand the concepts by building.

## Projects

| Folder | What it covers |
|---|---|
| [01_vector_databases](01_vector_databases/) | Semantic search over 50 movies with Chroma DB |
| [02_rag_pipeline](02_rag_pipeline/) | Ask questions about a PDF: chunk, embed, retrieve, answer with Claude, then evaluate and improve |

## Setup

You need Python 3.11. From the repository root, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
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

## 02. RAG pipeline

Add `ANTHROPIC_API_KEY=...` to the `.env` file in the repository root, then:

```powershell
python 02_rag_pipeline/01_basic_rag_pipeline.py              # uses the PDF in assets/
python 02_rag_pipeline/01_basic_rag_pipeline.py other.pdf    # or pass your own
```

### How it works

1. **Load**: `pypdf` reads the text of each page.
2. **Chunk**: each page is cut into 800-character pieces that overlap by 150, so a sentence at a boundary keeps its context.
3. **Embed and store**: Chroma embeds the chunks locally and saves them in `02_rag_pipeline/chroma_db/`.
4. **Retrieve**: your question is embedded and the 4 closest chunks are found.
5. **Generate**: Claude gets those chunks plus the question, and is told to answer only from them, cite page numbers, and say "I don't know" otherwise.

The script prints the retrieved chunks before each answer, so you can see what the model was given. Delete `chroma_db/` after changing the PDF or the chunk settings.

### Evaluating it

```powershell
python 02_rag_pipeline/02_evaluate_rag.py                    # retrieval + generation scores (calls the API)
python 02_rag_pipeline/02_evaluate_rag.py --retrieval-only   # retrieval only: free and fast
```

It runs the questions in [eval_questions.json](02_rag_pipeline/assets/eval_questions.json). Each has the pages that hold the answer and a reference answer. Four questions have no answer in the PDF, to check that the system says "I don't know".

- **Retrieval** (no LLM): hit rate@k is the share of questions where a gold page is in the top k chunks. MRR rewards ranking it higher.
- **Generation** (Claude as judge): is the answer correct, is it faithful to the retrieved chunks, and does it refuse unanswerable questions.

Change one setting at a time (`CHUNK_SIZE`, `TOP_K`), delete `chroma_db/`, and compare the numbers.

To score any pipeline file: `python 02_rag_pipeline/02_evaluate_rag.py --pipeline 03_sentence_window_retrieval.py`.

### Sentence window retrieval

```powershell
python 02_rag_pipeline/03_sentence_window_retrieval.py
```

Basic RAG uses one chunk size both to match the question and to give Claude context. Here each sentence is embedded on its own, for sharp matching, and Claude receives each matched sentence with the 2 sentences on either side. Overlapping windows are dropped so the same text isn't sent twice.

Results on the 16 eval questions (top 4):

| | Basic (800-char chunks) | Sentence window |
|---|---|---|
| Retrieval hit rate@4 | 92% | 100% |
| Retrieval MRR | 0.55 | 0.81 |
| Answer correct | 92% | 100% |

With only 12 answerable questions, treat this as a clear direction, not a precise measurement.
