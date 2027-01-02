"""
A basic RAG (Retrieval-Augmented Generation) pipeline over a PDF.

  PDF -> pages -> chunks -> Chroma (embeddings) -> retrieve top chunks -> Claude answers

Setup:
  1. pip install -r requirements.txt
  2. Put ANTHROPIC_API_KEY in the .env file at the repository root
  3. python 01_basic_rag_pipeline.py            (or pass another PDF: python 01_basic_rag_pipeline.py my.pdf)

Embeddings use Chroma's default local model (as in 01_vector_databases), so only
the answer step calls an API.
"""
import sys
from pathlib import Path

import anthropic
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
PDF_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE_DIR / "assets" / "2024-wttc-introduction-to-ai.pdf"
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "pdf_chunks"

CHUNK_SIZE = 800  # characters per chunk
CHUNK_OVERLAP = 150  # characters shared between neighbouring chunks
TOP_K = 4  # how many chunks to give the LLM
MODEL = "claude-sonnet-5-6"
SETTINGS = f"chunk={CHUNK_SIZE}/{CHUNK_OVERLAP}"  # shown by 02_evaluate_rag.py

# Read ANTHROPIC_API_KEY from the repo root .env
load_dotenv(BASE_DIR.parent / ".env")

SYSTEM_PROMPT = (
    "You answer questions using ONLY the context provided by the user. "
    "Cite the page numbers you used, like (p. 12). "
    "If the context does not contain the answer, say you don't know instead of guessing."
)


# ---- 1. Load -------------------------------------------------------------
def load_pdf(path):
    """Return a list of (page_number, text). Page numbers start at 1."""
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # skip pages with no text (covers, image-only pages)
            pages.append((number, text))
    return pages


# ---- 2. Chunk ------------------------------------------------------------
def chunk_pages(pages):
    """
    Split each page into overlapping pieces.

    Why chunk? A whole page mixes many topics, so its embedding is blurry, and
    sending everything to the LLM is slow and costly. Small chunks match a
    question precisely.
    Why overlap? A sentence cut at a boundary would lose its context, so
    neighbouring chunks share a few words.
    """
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for page_number, text in pages:
        for n, start in enumerate(range(0, len(text), step)):
            chunks.append(
                {
                    "id": f"{PDF_FILE.stem}-p{page_number}-c{n}",
                    "text": text[start : start + CHUNK_SIZE],
                    "page": page_number,
                }
            )
            if start + CHUNK_SIZE >= len(text):
                break  # the last chunk already reaches the end of the page
    return chunks


# ---- 3. Embed and store --------------------------------------------------
def build_collection(chunks):
    """Store the chunks in Chroma, which embeds them with its default model."""
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    # Chunk ids are stable, so "upsert" never duplicates on a re-run
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"], "source": PDF_FILE.name} for c in chunks],
    )
    return collection


# ---- 4. Retrieve ---------------------------------------------------------
def retrieve(collection, question):
    """Find the chunks whose meaning is closest to the question."""
    results = collection.query(query_texts=[question], n_results=TOP_K)
    # Results are nested lists (one per query text), hence the [0]
    return [
        {"text": text, "page": meta["page"], "distance": dist}
        for text, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


# ---- 5. Generate ---------------------------------------------------------
def answer(client, question, retrieved):
    """Ask Claude to answer from the retrieved chunks only."""
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in retrieved)
    message = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"<context>\n{context}\n</context>\n\nQuestion: {question}",
            }
        ],
    )
    # The reply is a list of blocks, and may start with a thinking block
    return "".join(block.text for block in message.content if block.type == "text")


def main():
    print(f"Reading {PDF_FILE.name} ...")
    chunks = chunk_pages(load_pdf(PDF_FILE))
    collection = build_collection(chunks)
    print(f"Indexed {collection.count()} chunks.")

    client = anthropic.Anthropic()  # finds ANTHROPIC_API_KEY in the environment

    print("\nAsk a question about the document (press Enter on an empty line to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break

        retrieved = retrieve(collection, question)
        print("\nRetrieved chunks (lower distance = closer match):")
        for c in retrieved:
            preview = c["text"][:80].replace("\n", " ")
            print(f"  {c['distance']:.3f}  p.{c['page']}  {preview}...")

        print(f"\nAnswer:\n{answer(client, question, retrieved)}")


if __name__ == "__main__":
    main()
