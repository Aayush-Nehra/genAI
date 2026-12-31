"""
Compare sparse, dense and hybrid search over the 50 movies.

  Sparse (BM25)  matches the words in the query. Good for names and exact terms.
  Dense          matches the meaning, using embeddings stored in Chroma.
  Hybrid         merges both rankings with Reciprocal Rank Fusion (RRF).

Setup:
  1. pip install chromadb "tokenizers<1.0" rank_bm25
  2. python 02_sparse_dense_hybrid_search.py
"""
import importlib
import re

from rank_bm25 import BM25Okapi

# A normal "import" can't load a module whose name starts with a digit
basics = importlib.import_module("01_vector_database")

# Very common words that say nothing about what a movie is about
STOPWORDS = set(
    "a an and are as at be by for from he her his in into is it its of on or "
    "she that the their them they to who whose with".split()
)

# How many results each method contributes to the hybrid ranking
CANDIDATES = 10

# RRF constant: a larger value narrows the gap between rank 1 and rank 10
RRF_K = 60


def tokenize(text):
    """Split text into lowercase words. BM25 only matches identical words."""
    words = re.findall(r"\w+", text.lower())
    return [word for word in words if word not in STOPWORDS]


def build_bm25(movies):
    """Index the same text that the dense search embeds, so the two compare fairly."""
    return BM25Okapi([tokenize(basics.make_document(movie)) for movie in movies])


def sparse_search(bm25, movies, query, n=CANDIDATES):
    """Return (movie id, BM25 score) pairs, best first. Higher is better."""
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(zip(movies, scores), key=lambda pair: pair[1], reverse=True)
    # A score of 0 means no query word appears in the movie at all
    return [(movie["id"], score) for movie, score in ranked[:n] if score > 0]


def dense_search(collection, query, n=CANDIDATES):
    """Return (movie id, cosine distance) pairs, best first. Lower is better."""
    results = collection.query(query_texts=[query], n_results=n)
    return list(zip(results["ids"][0], results["distances"][0]))


def hybrid_search(sparse_results, dense_results):
    """
    Merge two rankings with RRF and return (movie id, RRF score), best first.

    BM25 scores and cosine distances are on different scales, so RRF ignores
    them and only looks at positions: each list adds 1 / (RRF_K + rank).
    """
    fused = {}
    for results in (sparse_results, dense_results):
        for rank, (movie_id, _) in enumerate(results, start=1):
            fused[movie_id] = fused.get(movie_id, 0) + 1 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)


def show(label, results, titles, n=5):
    print(f"  {label}")
    for movie_id, score in results[:n]:
        print(f"    {score:7.3f}  {titles[movie_id]}")
    if not results:
        print("    No movies match.")


def compare(query, collection, bm25, movies):
    """Run all three searches for one query and print them one after another."""
    titles = {movie["id"]: movie["title"] for movie in movies}
    sparse = sparse_search(bm25, movies, query)
    dense = dense_search(collection, query)

    print(f'\nQuery: "{query}"')
    show("Sparse / BM25 (higher score is better)", sparse, titles)
    show("Dense (lower distance is better)", dense, titles)
    show("Hybrid / RRF (higher score is better)", hybrid_search(sparse, dense), titles)


def main():
    movies = basics.load_movies()
    collection = basics.build_collection(movies)
    bm25 = build_bm25(movies)

    # An exact word, a meaning with few shared words, and a mix of both
    for query in (
        "Nazis",
        "artificial intelligence turning against people",
        "a detective chasing a serial killer",
    ):
        compare(query, collection, bm25, movies)

    print("\nType your own query (press Enter on an empty line to quit).")
    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        compare(query, collection, bm25, movies)


if __name__ == "__main__":
    main()
