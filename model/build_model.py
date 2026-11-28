#!/usr/bin/env python3
"""
CineChat model builder
======================

Builds the recommendation model used by the CineChat web app from the
MovieLens "ml-latest-small" dataset (Harper & Konstan, 2015) and writes
evaluation results.

Foundation / credit
-------------------
This project is adapted from Gabriele Albini's two-part tutorial
"Building a Movie Recommender Web App from Scratch with SVD and Flask"
(Medium / Towards Data Science, 2023; code: https://github.com/gabri-al/recommender_system).
The original trains a Funk-style SVD with the Surprise library on a sample of
the Netflix Prize data, stores predicted ratings in MongoDB, and serves them
through a Flask web app.

What this version changes
-------------------------
1. Dataset: MovieLens ml-latest-small instead of the Netflix Prize sample.
2. Model: biased matrix factorization trained with alternating least squares
   (ALS) written directly in NumPy (no Surprise), with a small grid search.
3. New users: instead of pre-computing predictions for existing users in a
   database, the item factors are exported so that a *new* visitor's taste
   vector can be solved in the browser from just a few ratings ("fold-in").
   The fold-in is exactly one ALS user step, so training and serving match.
4. Hybrid signals for explanations and cold start: content similarity
   (genres + user tags, TF-IDF) and pairwise association rules
   (Agrawal & Srikant, 1994, level-2 itemsets) mined from "liked" sets.
5. Evaluation: RMSE against two baselines plus a top-10 ranking check.

Usage
-----
    python build_model.py --data path/to/ml-latest-small --out ../space/model.json

Only numpy and pandas are required.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ARTICLES = ("The", "A", "An", "Les", "La", "Le", "L'", "Il", "El", "Das", "Die", "Der", "Los", "Las")


# --------------------------------------------------------------------------
# Data loading and cleaning
# --------------------------------------------------------------------------
def split_title(raw: str):
    """'Matrix, The (1999)' -> ('The Matrix', 1999, aka)."""
    raw = raw.strip()
    year = None
    m = re.match(r"^(.*)\((\d{4})(?:[-–]\d{0,4})?\)\s*$", raw)
    if m:
        raw, year = m.group(1).strip(), int(m.group(2))
    aka = ""
    m2 = re.match(r"^(.*?)\s+\((.+)\)$", raw)  # "Main (Alternate title)"
    if m2:
        raw, aka = m2.group(1).strip(), m2.group(2).strip()

    def fix_article(s: str) -> str:
        for art in ARTICLES:
            suffix = ", " + art
            if s.endswith(suffix):
                base = s[: -len(suffix)]
                return f"{art}{'' if art.endswith(chr(39)) else ' '}{base}"
        return s

    return fix_article(raw), year, fix_article(aka) if aka else ""


def load_movielens(data_dir: Path):
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    tags_path = data_dir / "tags.csv"
    tags = pd.read_csv(tags_path) if tags_path.exists() else pd.DataFrame(columns=["userId", "movieId", "tag"])
    return movies, ratings, tags


# --------------------------------------------------------------------------
# Matrix factorization (biased ALS)
# --------------------------------------------------------------------------
def group_indices(keys: np.ndarray, n: int):
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    bounds = np.searchsorted(sorted_keys, np.arange(n + 1))
    return [order[bounds[j]: bounds[j + 1]] for j in range(n)]


def train_als(u, i, r, n_users, n_items, k=20, lam=5.0, iters=12, seed=42):
    """Biased MF: r_ui ~ mu + b_u + b_i + p_u . q_i, solved by ALS.

    Each half-step is a ridge regression; the bias is learned as an extra
    column of ones. The same update is used in the browser for new users.
    """
    rng = np.random.default_rng(seed)
    mu = float(r.mean())
    P = rng.normal(0, 0.1, (n_users, k))
    Q = rng.normal(0, 0.1, (n_items, k))
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    by_user = group_indices(u, n_users)
    by_item = group_indices(i, n_items)
    reg = lam * np.eye(k + 1)

    for _ in range(iters):
        Qa = np.hstack([Q, np.ones((n_items, 1))])
        for uu, idx in enumerate(by_user):
            if len(idx) == 0:
                continue
            A = Qa[i[idx]]
            y = r[idx] - mu - bi[i[idx]]
            x = np.linalg.solve(A.T @ A + reg, A.T @ y)
            P[uu], bu[uu] = x[:k], x[k]
        Pa = np.hstack([P, np.ones((n_users, 1))])
        for ii, idx in enumerate(by_item):
            if len(idx) == 0:
                continue
            A = Pa[u[idx]]
            y = r[idx] - mu - bu[u[idx]]
            x = np.linalg.solve(A.T @ A + reg, A.T @ y)
            Q[ii], bi[ii] = x[:k], x[k]
    return dict(mu=mu, P=P, Q=Q, bu=bu, bi=bi)


def train_biases(u, i, r, n_users, n_items, lam=5.0, iters=10):
    mu = float(r.mean())
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    for _ in range(iters):
        bi = np.bincount(i, weights=r - mu - bu[u], minlength=n_items) / (np.bincount(i, minlength=n_items) + lam)
        bu = np.bincount(u, weights=r - mu - bi[i], minlength=n_users) / (np.bincount(u, minlength=n_users) + lam)
    return mu, bu, bi


def rmse(pred, truth):
    return float(np.sqrt(np.mean((np.clip(pred, 0.5, 5.0) - truth) ** 2)))


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate(u, i, r, n_users, n_items, grid, seed=7):
    rng = np.random.default_rng(seed)
    test_mask = rng.random(len(r)) < 0.2
    tr, te = ~test_mask, test_mask
    ut, it, rt = u[tr], i[tr], r[tr]
    ue, ie, re_ = u[te], i[te], r[te]

    results = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "rmse": {}, "grid": []}
    mu = float(rt.mean())
    results["rmse"]["Global mean"] = rmse(np.full(len(re_), mu), re_)
    mu_b, bu, bi = train_biases(ut, it, rt, n_users, n_items)
    results["rmse"]["User + movie bias"] = rmse(mu_b + bu[ue] + bi[ie], re_)

    best = None
    for k, lam in grid:
        t0 = time.time()
        m = train_als(ut, it, rt, n_users, n_items, k=k, lam=lam)
        pred = m["mu"] + m["bu"][ue] + m["bi"][ie] + np.sum(m["P"][ue] * m["Q"][ie], axis=1)
        score = rmse(pred, re_)
        results["grid"].append({"k": k, "lambda": lam, "rmse": score, "seconds": round(time.time() - t0, 1)})
        print(f"  ALS k={k:<3} lambda={lam:<5} RMSE={score:.4f}")
        if best is None or score < best[0]:
            best = (score, k, lam, m)
    score, k, lam, m = best
    results["rmse"][f"Biased MF / ALS (k={k}, lambda={lam})"] = score
    results["best"] = {"k": k, "lambda": lam}

    # Top-10 ranking check: can the model surface held-out movies the user liked (>= 4 stars)?
    seen = [set() for _ in range(n_users)]
    for a, b in zip(ut, it):
        seen[a].add(b)
    liked_test = [set() for _ in range(n_users)]
    for a, b, c in zip(ue, ie, re_):
        if c >= 4.0:
            liked_test[a].add(b)
    popularity = np.bincount(it, minlength=n_items).astype(float)
    log_pop = np.log1p(popularity)
    # The web app ranks by predicted rating + w * log(1 + #ratings); w is the
    # "Familiar <-> Adventurous" slider (w = 0.25 by default, 0 when adventurous).
    weights = (0.0, 0.1, 0.25, 0.5)
    hits = {"Most popular": []}
    hits.update({f"Hybrid MF + popularity (w={w})": [] for w in weights})
    for uu in range(n_users):
        if not liked_test[uu]:
            continue
        mf = m["bu"][uu] + m["bi"] + m["Q"] @ m["P"][uu]
        candidates = [("Most popular", popularity.copy())]
        candidates += [(f"Hybrid MF + popularity (w={w})", mf + w * log_pop) for w in weights]
        for name, s in candidates:
            s[list(seen[uu])] = -np.inf
            top = np.argpartition(-s, 10)[:10]
            hits[name].append(len(liked_test[uu] & set(top.tolist())) / min(10, len(liked_test[uu])))
    hits["Biased MF / ALS only"] = hits.pop("Hybrid MF + popularity (w=0.0)")
    results["recall_at_10"] = {k_: float(np.mean(v)) for k_, v in hits.items()}
    results["n_users_ranked"] = len(hits["Most popular"])
    return results


# --------------------------------------------------------------------------
# Content features and association rules
# --------------------------------------------------------------------------
def content_vectors(sub_movies: pd.DataFrame, tags: pd.DataFrame):
    docs = []
    tag_map = {}
    if len(tags):
        t = tags.copy()
        t["tag"] = t["tag"].astype(str).str.lower().str.strip()
        tag_map = t.groupby("movieId")["tag"].apply(list).to_dict()
    for mid, genres in zip(sub_movies.movieId, sub_movies.genres):
        toks = ["g:" + g for g in genres.split("|") if g != "(no genres listed)"]
        toks += ["t:" + x for x in tag_map.get(mid, [])]
        docs.append(toks)
    vocab = {}
    for d in docs:
        for tok in set(d):
            vocab[tok] = vocab.get(tok, 0) + 1
    vocab = {tok: df for tok, df in vocab.items() if df >= 2}
    index = {tok: j for j, tok in enumerate(sorted(vocab))}
    n = len(docs)
    X = np.zeros((n, len(index)), dtype=np.float32)
    for row, d in enumerate(docs):
        for tok in d:
            j = index.get(tok)
            if j is not None:
                X[row, j] += 1.0
    idf = np.array([math.log((1 + n) / (1 + vocab[tok])) + 1 for tok in sorted(vocab)], dtype=np.float32)
    # Genres get extra weight so tags refine rather than dominate.
    gmask = np.array([tok.startswith("g:") for tok in sorted(vocab)])
    X = np.minimum(X, 3) * idf * np.where(gmask, 1.5, 1.0)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X


def top_neighbors(S: np.ndarray, k: int, min_sim: float = 0.0):
    S = S.copy()
    np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    out = []
    for row in range(S.shape[0]):
        cand = sorted(idx[row], key=lambda j: -S[row, j])
        out.append([[int(j), round(float(S[row, j]), 3)] for j in cand if S[row, j] > min_sim])
    return out


def association_rules(liked: np.ndarray, top: int = 5, min_pair_users: int = 8, min_conf: float = 0.25):
    """Level-2 Apriori rules X -> Y over users' liked sets, ranked by lift."""
    n_users = liked.shape[0]
    L = liked.astype(np.float32)
    support = L.sum(axis=0)                      # users who liked each item
    pair = L.T @ L                                # users who liked both
    np.fill_diagonal(pair, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        conf = pair / support[:, None]            # P(Y | X)
        lift = conf / (support[None, :] / n_users)
    valid = (pair >= min_pair_users) & (conf >= min_conf)
    lift = np.where(valid, lift, 0)
    rules = []
    for x in range(L.shape[1]):
        cand = np.nonzero(lift[x])[0]
        cand = sorted(cand, key=lambda y: -lift[x, y])[:top]
        rules.append([[int(y), round(float(lift[x, y]), 2), round(float(conf[x, y]), 2)] for y in cand])
    return rules


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Folder containing movies.csv, ratings.csv, tags.csv")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "space" / "model.json"))
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent / "results"))
    ap.add_argument("--min-ratings", type=int, default=10, help="Only movies with at least this many ratings are shown in the app")
    ap.add_argument("--quick", action="store_true", help="Smaller grid search (for testing)")
    args = ap.parse_args()

    t_start = time.time()
    movies, ratings, tags = load_movielens(Path(args.data))
    print(f"Loaded {len(ratings):,} ratings, {ratings.userId.nunique():,} users, {len(movies):,} movies")

    # Index users and rated movies.
    user_ids = np.sort(ratings.userId.unique())
    item_ids = np.sort(ratings.movieId.unique())
    uix = {v: j for j, v in enumerate(user_ids)}
    iix = {v: j for j, v in enumerate(item_ids)}
    u = ratings.userId.map(uix).to_numpy()
    i = ratings.movieId.map(iix).to_numpy()
    r = ratings.rating.to_numpy(dtype=float)
    n_users, n_items = len(user_ids), len(item_ids)

    grid = [(10, 5.0), (20, 5.0), (20, 10.0)] if args.quick else \
        [(k, lam) for k in (10, 20, 40) for lam in (2.0, 5.0, 10.0, 20.0)]
    print("Evaluating (80/20 split)...")
    results = evaluate(u, i, r, n_users, n_items, grid)
    best_k, best_lam = results["best"]["k"], results["best"]["lambda"]

    print(f"Training final model on all ratings (k={best_k}, lambda={best_lam})...")
    m = train_als(u, i, r, n_users, n_items, k=best_k, lam=best_lam)

    # Movies shown in the app.
    counts = np.bincount(i, minlength=n_items)
    sums = np.bincount(i, weights=r, minlength=n_items)
    keep = np.nonzero(counts >= args.min_ratings)[0]
    keep_ids = item_ids[keep]
    sub = movies.set_index("movieId").loc[keep_ids].reset_index()
    print(f"Exporting {len(keep):,} movies with >= {args.min_ratings} ratings")

    # Content similarity and latent similarity.
    X = content_vectors(sub, tags)
    content_nb = top_neighbors(X @ X.T, 10, 0.05)
    Qk = m["Q"][keep]
    Qn = Qk / (np.linalg.norm(Qk, axis=1, keepdims=True) + 1e-9)
    latent_nb = top_neighbors(Qn @ Qn.T, 10, 0.2)

    # Association rules over "liked" (>= 4 stars) sets, restricted to exported movies.
    pos = {int(j): n for n, j in enumerate(keep)}
    liked = np.zeros((n_users, len(keep)), dtype=bool)
    sel = r >= 4.0
    for a, b in zip(u[sel], i[sel]):
        if b in pos:
            liked[a, pos[b]] = True
    rules = association_rules(liked)

    # Bayesian-average rating for popularity ranking (C = 10 pseudo-ratings).
    C = 10
    bayes = (sums[keep] + C * m["mu"]) / (counts[keep] + C)

    genres_all = sorted({g for gs in sub.genres for g in gs.split("|") if g != "(no genres listed)"})
    gix = {g: j for j, g in enumerate(genres_all)}
    items = []
    for n, row in sub.iterrows():
        title, year, aka = split_title(row["title"])
        j = keep[n]
        items.append({
            "id": int(row["movieId"]),
            "t": title,
            "y": year,
            "a": aka,
            "g": [gix[g] for g in row["genres"].split("|") if g in gix],
            "n": int(counts[j]),
            "avg": round(float(sums[j] / counts[j]), 2),
            "bay": round(float(bayes[n]), 3),
            "b": round(float(m["bi"][j]), 4),
            "q": [round(float(x), 4) for x in m["Q"][j]],
            "cn": content_nb[n],
            "ln": [nb[0] for nb in latent_nb[n]],
            "ar": rules[n],
        })

    model = {
        "meta": {
            "name": "CineChat",
            "dataset": "MovieLens ml-latest-small (Harper & Konstan, 2015)",
            "ratings": int(len(r)),
            "users": int(n_users),
            "movies_in_dataset": int(len(movies)),
            "movies_exported": len(items),
            "k": best_k,
            "lambda": best_lam,
            "mu": round(m["mu"], 4),
            "built": time.strftime("%Y-%m-%d"),
        },
        "genres": genres_all,
        "items": items,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")

    # Results for the report.
    res_dir = Path(args.results)
    res_dir.mkdir(parents=True, exist_ok=True)
    results["meta"] = model["meta"]
    results["n_rules"] = int(sum(len(x) for x in rules))
    results["build_seconds"] = round(time.time() - t_start, 1)
    (res_dir / "results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "# CineChat evaluation results", "",
        f"Dataset: {model['meta']['dataset']} — {len(r):,} ratings from {n_users:,} users.",
        f"Split: random 80/20 by rating ({results['n_train']:,} train / {results['n_test']:,} test).", "",
        "## Rating prediction (lower RMSE is better)", "",
        "| Model | RMSE |", "|---|---|",
    ]
    lines += [f"| {name} | {score:.4f} |" for name, score in results["rmse"].items()]
    lines += ["", "## Grid search", "", "| Latent factors (k) | Lambda | RMSE |", "|---|---|---|"]
    lines += [f"| {g['k']} | {g['lambda']} | {g['rmse']:.4f} |" for g in results["grid"]]
    lines += ["", f"## Top-10 ranking ({results['n_users_ranked']} test users with a held-out 4+ star rating)", "",
              "| Model | Recall@10 |", "|---|---|"]
    lines += [f"| {name} | {score:.4f} |" for name, score in results["recall_at_10"].items()]
    lines += ["", f"Association rules exported: {results['n_rules']:,}. Movies in app: {len(items):,}.",
              f"Total build time: {results['build_seconds']} s."]
    (res_dir / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
