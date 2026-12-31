"""
Store 50 movies in Chroma DB and search them by meaning.

Setup:
  1. pip install chromadb
  2. python 01_vector_database.py

The first run downloads Chroma's default embedding model (all-MiniLM-L6-v2),
which runs locally, so no API key is needed.
"""
import csv
from pathlib import Path

import chromadb

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "assets" / "movies_50.csv"
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "movies"


def load_movies():
    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def open_collection():
    """Open the movie collection on disk, creating it on the first run."""
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        # Compare embeddings by the angle between them (cosine distance)
        configuration={"hnsw": {"space": "cosine"}},
    )


def make_document(movie):
    """The text that Chroma turns into an embedding and searches by meaning."""
    print(f"Embedding {movie['title']}.{movie['genre']}. {movie['overview']}")
    return f"{movie['title']}. {movie['genre']}. {movie['overview']}"


def make_metadata(movie):
    """The fields used for filtering and display."""
    return {
        "title": movie["title"],
        "year": int(movie["year"]),  # CSV values are text, and filters
        "genre": movie["genre"],  # like "year < 2000" need real numbers
        "rating": float(movie["rating"]),
    }


def build_collection(movies):
    """Save all the movies in Chroma and return the collection."""
    ids = []
    documents = []
    metadatas = []

    # The three lists line up: position 0 in each one describes the same movie
    for movie in movies:
        ids.append(movie["id"])
        documents.append(make_document(movie))
        metadatas.append(make_metadata(movie))

    collection = open_collection()
    # "upsert" means update or insert, so running again never duplicates movies
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return collection


def search(collection, text, n=5, where=None):
    results = collection.query(query_texts=[text], n_results=n, where=where)

    print(f'\nQuery: "{text}"' + (f"  filter: {where}" if where else ""))
    # Results are nested lists (one per query text), hence the [0]
    matches = zip(results["metadatas"][0], results["distances"][0])
    for meta, distance in matches:
        print(
            f"  {distance:.3f}  {meta['title']} ({meta['year']}) "
            f"- {meta['genre']}, {meta['rating']}"
        )
    if not results["ids"][0]:
        print("  No movies match.")


def main():
    collection = build_collection(load_movies())
    print(f"Collection '{collection.name}' holds {collection.count()} movies.")
    print("Lower distance = closer match.")

    # Semantic search: no keywords need to match
    search(collection, "a prison escape and friendship")
    search(collection, "robots and artificial intelligence hunting humans")

    # Semantic search combined with metadata filters
    search(collection, "space survival", where={"genre": "Sci-Fi"})
    search(
        collection,
        "crime story",
        where={"$and": [{"year": {"$lt": 2000}}, {"rating": {"$gte": 8.5}}]},
    )

    print("\nType your own query (press Enter on an empty line to quit).")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        search(collection, text)


if __name__ == "__main__":
    main()
