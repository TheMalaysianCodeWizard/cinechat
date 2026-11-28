#!/usr/bin/env python3
"""Generate a small *synthetic* dataset in MovieLens CSV format.

Used only to smoke-test build_model.py and the web app without downloading
MovieLens. Titles are fake ("Synthetic Film 12 (1994)"). Never use the
results from this data in the report.

    python make_synthetic_movielens.py --out synthetic_ml
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama",
          "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_ml")
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--movies", type=int, default=800)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    G = len(GENRES)
    movie_g = rng.random((args.movies, G)) < 0.12
    movie_g[np.arange(args.movies), rng.integers(0, G, args.movies)] = True
    quality = rng.normal(0, 0.5, args.movies)
    pop = rng.pareto(1.2, args.movies) + 0.1
    years = rng.integers(1940, 2019, args.movies)
    movies = pd.DataFrame({
        "movieId": np.arange(1, args.movies + 1),
        "title": [f"Synthetic Film {j + 1} ({y})" for j, y in enumerate(years)],
        "genres": ["|".join(g for g, on in zip(GENRES, row) if on) for row in movie_g],
    })

    taste = rng.normal(0, 1, (args.users, G))
    rows = []
    for uid in range(args.users):
        n = int(rng.integers(20, 150))
        seen = rng.choice(args.movies, size=n, replace=False, p=pop / pop.sum())
        for m in seen:
            score = 3.4 + quality[m] + 0.6 * (taste[uid] @ movie_g[m]) / max(1, movie_g[m].sum()) + rng.normal(0, 0.6)
            rows.append((uid + 1, m + 1, float(np.clip(np.round(score * 2) / 2, 0.5, 5.0)), 1_500_000_000 + len(rows)))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    tag_words = ["twist ending", "visually appealing", "funny", "dark", "atmospheric", "classic", "quirky"]
    tags = pd.DataFrame([(int(rng.integers(1, args.users)), int(rng.integers(1, args.movies)),
                          tag_words[int(rng.integers(0, len(tag_words)))], 1_500_000_000) for _ in range(600)],
                        columns=["userId", "movieId", "tag", "timestamp"])
    movies.to_csv(out / "movies.csv", index=False)
    ratings.to_csv(out / "ratings.csv", index=False)
    tags.to_csv(out / "tags.csv", index=False)
    print(f"Wrote synthetic dataset to {out}: {len(ratings)} ratings")


if __name__ == "__main__":
    main()
