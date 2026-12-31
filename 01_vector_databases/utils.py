"""
Fetch 50 top-rated movies from the TMDB API and save them to assets/movies_50.csv.

Setup:
  1. Create a free account at https://www.themoviedb.org and request an API key
     (Settings > API). Use the "API Key" (v3 auth) value.
  2. pip install requests pandas
  3. Set the key as an environment variable:
       PowerShell:  $env:TMDB_API_KEY = "your_key_here"
       Mac/Linux:   export TMDB_API_KEY="your_key_here"
  4. python utils.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.themoviedb.org/3"
API_KEY = os.environ.get("TMDB_API_KEY")
NUM_RECORDS = 50
OUTPUT_FILE = Path(__file__).resolve().parent / "assets" / "movies_50.csv"


def get(path, **params):
    params["api_key"] = API_KEY
    resp = requests.get(f"{BASE_URL}{path}", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def main():
    if not API_KEY:
        sys.exit("Set the TMDB_API_KEY environment variable first.")

    # Map genre ids (e.g. 28) to names (e.g. "Action")
    genres = {g["id"]: g["name"] for g in get("/genre/movie/list")["genres"]}

    # Each page returns 20 movies, so 3 pages cover 50
    movies, page = [], 1
    while len(movies) < NUM_RECORDS:
        data = get("/movie/top_rated", language="en-US", page=page)
        movies.extend(data["results"])
        page += 1
    movies = movies[:NUM_RECORDS]

    rows = []
    for m in movies:
        if not m.get("overview") or not m.get("release_date"):
            continue  # skip incomplete records
        rows.append(
            {
                "id": m["id"],
                "title": m["title"],
                "year": int(m["release_date"][:4]),
                "genre": genres.get(m["genre_ids"][0], "Unknown") if m["genre_ids"] else "Unknown",
                "rating": m["vote_average"],
                "overview": m["overview"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(df)} movies to {OUTPUT_FILE}")
    print(df[["title", "year", "genre", "rating"]].head(10))


if __name__ == "__main__":
    main()
