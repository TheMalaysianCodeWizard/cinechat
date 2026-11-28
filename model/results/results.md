# CineChat evaluation results

Dataset: MovieLens ml-latest-small (Harper & Konstan, 2015) — 100,836 ratings from 610 users.
Split: random 80/20 by rating (80,693 train / 20,143 test).

## Rating prediction (lower RMSE is better)

| Model | RMSE |
|---|---|
| Global mean | 1.0455 |
| User + movie bias | 0.8669 |
| Biased MF / ALS (k=40, lambda=10.0) | 0.8581 |

## Grid search

| Latent factors (k) | Lambda | RMSE |
|---|---|---|
| 10 | 2.0 | 0.9557 |
| 10 | 5.0 | 0.8996 |
| 10 | 10.0 | 0.8641 |
| 10 | 20.0 | 0.8653 |
| 20 | 2.0 | 1.0006 |
| 20 | 5.0 | 0.9165 |
| 20 | 10.0 | 0.8655 |
| 20 | 20.0 | 0.8654 |
| 40 | 2.0 | 0.9864 |
| 40 | 5.0 | 0.9017 |
| 40 | 10.0 | 0.8581 |
| 40 | 20.0 | 0.8656 |

## Top-10 ranking (594 test users with a held-out 4+ star rating)

| Model | Recall@10 |
|---|---|
| Most popular | 0.1565 |
| Hybrid MF + popularity (w=0.1) | 0.1500 |
| Hybrid MF + popularity (w=0.25) | 0.1615 |
| Hybrid MF + popularity (w=0.5) | 0.1672 |
| Biased MF / ALS only | 0.1277 |

Association rules exported: 5,899. Movies in app: 2,269.
Total build time: 40.0 s.
