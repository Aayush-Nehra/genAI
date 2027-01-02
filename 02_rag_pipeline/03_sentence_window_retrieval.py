"""
RAG with sentence window retrieval.

Basic RAG uses one chunk size for two jobs: matching the question and giving the
LLM context. Here they are separated:

  index:    embed every SENTENCE on its own (sharp, single-idea embeddings)
  query:    find the closest sentences
  generate: hand the LLM each match plus the sentences around it (its "window")

Usage:
  python 03_sentence_window_retrieval.py          # ask questions interactively
  python 02_evaluate_rag.py --pipeline 03_sentence_window_retrieval.py   # score it

It reuses the PDF loader and the Claude answer step from 01_basic_rag_pipeline.py.
"""
import importlib.util
import re
from pathlib import Path

import anthropic
import chromadb

BASE_DIR = Path(__file__).resolve().parent

# The basic pipeline's file name starts with a digit, so load it by path
_spec = importlib.util.spec_from_file_location("basic", BASE_DIR / "01_basic_rag_pipeline.py")
basic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(basic)

PDF_FILE = basic.PDF_FILE
MODEL = basic.MODEL
TOP_K = basic.TOP_K
load_pdf = basic.load_pdf
answer = basic.answer  # same prompt, same Claude call: only retrieval changes

COLLECTION_NAME = "pdf_sentences"
WINDOW = 2  # sentences kept on each side of a match, so a window is up to 5 sentences
MIN_SENTENCE = 20  # shorter fragments (page numbers, stray words) are not embedded
SETTINGS = f"sentence window +/-{WINDOW}"

# Split after . ! ? when the next sentence starts with a capital letter or quote
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'“‘(])")


# ---- 2. Split into sentences (replaces fixed-size chunking) ---------------
def chunk_pages(pages):
    """
    One record per sentence. Each record also stores its window: the sentence
    with WINDOW neighbours on each side. The sentence is what gets embedded,
    the window is what the LLM will read.
    """
    records = []
    for page_number, text in pages:
        # PDF text has hard line breaks, so collapse whitespace before splitting
        sentences = SENTENCE_END.split(" ".join(text.split()))
        for i, sentence in enumerate(sentences):
            if len(sentence) < MIN_SENTENCE:
                continue
            lo, hi = max(0, i - WINDOW), min(len(sentences), i + WINDOW + 1)
            records.append(
                {
                    "id": f"{PDF_FILE.stem}-p{page_number}-s{i}",
                    "text": sentence,
                    "window": " ".join(sentences[lo:hi]),
                    "page": page_number,
                    "index": i,
                    "lo": lo,
                    "hi": hi,
                }
            )
    return records


# ---- 3. Embed and store ---------------------------------------------------
def build_collection(records):
    client = chromadb.PersistentClient(path=str(basic.DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.upsert(
        ids=[r["id"] for r in records],
        documents=[r["text"] for r in records],  # only the sentence is embedded
        metadatas=[
            {"page": r["page"], "window": r["window"], "lo": r["lo"], "hi": r["hi"], "index": r["index"]}
            for r in records
        ],
    )
    return collection


# ---- 4. Retrieve sentences, return windows --------------------------------
def retrieve(collection, question):
    # Ask for extra sentences: neighbours of one match often match too, and
    # their windows overlap, so some will be dropped below.
    results = collection.query(query_texts=[question], n_results=TOP_K * 4)

    selected = []
    for sentence, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        # Skip a match that already sits inside a window we are sending
        if any(s["page"] == meta["page"] and s["lo"] <= meta["index"] < s["hi"] for s in selected):
            continue
        selected.append(
            {
                "text": meta["window"],  # what the LLM reads
                "matched": sentence,  # what was actually matched
                "page": meta["page"],
                "distance": dist,
                "lo": meta["lo"],
                "hi": meta["hi"],
            }
        )
        if len(selected) == TOP_K:
            break
    return selected


def main():
    print(f"Reading {PDF_FILE.name} ...")
    records = chunk_pages(load_pdf(PDF_FILE))
    collection = build_collection(records)
    print(f"Indexed {collection.count()} sentences.")

    client = anthropic.Anthropic()
    print("\nAsk a question about the document (press Enter on an empty line to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break

        retrieved = retrieve(collection, question)
        print("\nMatched sentences (lower distance = closer match):")
        for c in retrieved:
            print(f"  {c['distance']:.3f}  p.{c['page']}  {c['matched'][:90]}")
        print(f"\nAnswer:\n{answer(client, question, retrieved)}")


if __name__ == "__main__":
    main()
