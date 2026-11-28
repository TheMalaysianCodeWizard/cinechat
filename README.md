# CineChat — a conversational, proactive movie recommender

CineChat is a movie recommender you talk to. Tell it what you've watched ("I loved Heat", "movies like Alien but funnier", "90s comedies, no horror") and it suggests what to watch next, explains every pick, and occasionally speaks up on its own: it points out patterns in your taste, warns when your list is turning into a filter bubble, and nudges you with a pick if you go quiet. Everything runs in the browser, so your ratings never leave your device.

Built for MSAI-631 *Artificial Intelligence for Human-Computer Interaction* (University of the Cumberlands).

**Live demo:** `https://huggingface.co/spaces/kawaiiface/cinechat` *(after you deploy — see below)*

## Foundation and credit

This project is adapted from **Gabriele Albini's** tutorial series *Building a Movie Recommender Web App from Scratch with SVD and Flask* (Parts 1 and 2, 2023) and its code at <https://github.com/gabri-al/recommender_system>. The original trains an SVD model with the Surprise library on a sample of the Netflix Prize data, stores predicted ratings in MongoDB, and serves them through a Flask web app.

| | Original (Albini, 2023) | CineChat (this project) |
|---|---|---|
| Data | Netflix Prize sample (Kaggle) | MovieLens ml-latest-small (GroupLens) |
| Model | Surprise `SVD`, 80 factors | Biased matrix factorization trained with ALS in NumPy, grid-searched |
| New users | Predictions pre-computed for existing users in MongoDB | New visitor's taste vector solved live in the browser from a few ratings ("fold-in") |
| Extra signals | — | Content similarity (genres + tags, TF-IDF) and association rules (Apriori, level 2) |
| Interface | Flask pages with a catalogue and rating forms | Chat with quick replies + recommendation cards + taste profile |
| Explanations | — | Every card says why ("Because you liked…", "62% of people who liked X also liked this") |
| Initiative | User-driven only | Mixed-initiative: proactive insights, filter-bubble warnings, idle nudges — all switchable off |
| Hosting | Local Flask + MongoDB | Static files (Hugging Face Static Space / GitHub Pages); no server |
| Evaluation | RMSE, 5-fold CV | RMSE vs two baselines, grid search, Recall@10 vs popularity |

## Repository layout

```
model/build_model.py              # data prep, training, evaluation, export to space/model.json
model/results/                    # results.md / results.json written by the build
space/index.html, app.js, style.css   # the web app (chat + cards + profile)
space/model.json                  # generated model (item factors, neighbours, rules)
space/README.md                   # Hugging Face Space config
tests/make_synthetic_movielens.py # fake MovieLens-format data for smoke tests
requirements.txt
```

## How to run

1. Download **ml-latest-small.zip** from <https://grouplens.org/datasets/movielens/latest/> and unzip it next to this folder.
2. Build the model (about a minute on a typical laptop):
   ```bash
   pip install -r requirements.txt
   python model/build_model.py --data ml-latest-small
   ```
   This writes `space/model.json` and prints the evaluation tables (also saved to `model/results/results.md`).
3. Run the app locally:
   ```bash
   cd space
   python -m http.server 8000
   ```
   Open <http://localhost:8000>. (Opening `index.html` directly from disk won't work because the browser blocks loading `model.json` from `file://`.)

### Smoke test without MovieLens

```bash
python tests/make_synthetic_movielens.py --out /tmp/synth
python model/build_model.py --data /tmp/synth --out /tmp/space/model.json --results /tmp/results --quick
```

## Deploy to Hugging Face (Static Space)

1. Create a new Space named `cinechat`, SDK **Static**.
2. Upload the four files in `space/` (`index.html`, `app.js`, `style.css`, `model.json`) plus `space/README.md`.
3. The Space serves `index.html` directly — no server code needed.

## How it works

1. **Training (offline, Python).** Ratings are factorised as *r̂ = μ + b_user + b_movie + p_user · q_movie*. Alternating least squares solves a ridge regression for each user, then for each movie, and repeats. The number of latent factors *k* and the regularisation λ are picked by grid search on an 80/20 split.
2. **Fold-in (online, JavaScript).** When you rate movies, the app solves the same ridge regression for *you* against the fixed movie factors — a (k+1)×(k+1) linear system, solved in under a millisecond.
3. **Ranking.** Score = predicted rating + *w*·log(1 + #ratings) + boosts for movies similar to what you liked − penalties for movies similar to what you disliked. The *Familiar ↔ Adventurous* slider sets *w* and how strongly results are diversified by genre (maximal marginal relevance).
4. **Explanations** come from the strongest available evidence: the movie you asked about, an association rule, content overlap with something you liked, your predicted rating, or crowd ratings.
5. **Language understanding** is rule-based (regular expressions + fuzzy title matching), so it is predictable and runs offline.

## Data licence and citation

MovieLens data © GroupLens Research, University of Minnesota, used under the MovieLens usage licence (research/non-commercial use, redistribution under the same terms, no endorsement implied). Please cite:

> Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM Transactions on Interactive Intelligent Systems, 5*(4), Article 19. https://doi.org/10.1145/2827872

`space/model.json` is a transformation of that dataset and is distributed under the same licence. Code is MIT-licensed (see `LICENSE`).
