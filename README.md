# Dual-Stage Product Recommendation Engine

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![License MIT](https://img.shields.io/badge/license-MIT-green)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)

## Overview

A **production-grade, two-stage recommendation system** built entirely from mathematical first principles.  The engine processes raw user–item interaction data through a *retrieval* stage that narrows a full item catalogue down to a manageable candidate set, then a *ranking* stage that re-orders those candidates using contextual features and ensemble learning.

**Stage 1 — Retrieval** employs Truncated SVD (matrix factorisation) to decompose the sparse user–item interaction matrix into compact latent-factor representations.  Candidate items are scored via a **hand-written cosine similarity** function and the top-100 are forwarded to the second stage.  
**Stage 2 — Ranking** applies a Gradient Boosted Tree ensemble that consumes engineered features (similarity scores, item price, category popularity, recency, device type) to produce a final top-10 ranking.

Everything — from the cosine similarity kernel to the evaluation metrics (RMSE, Precision@K, Recall@K) — is implemented from scratch using NumPy.  No black-box recommendation libraries are used.

---

## Mathematical Foundation

### Stage 1: Retrieval — Truncated SVD

The user–item interaction matrix is factorised via the Singular Value Decomposition:

```
A ≈ U Σ Vᵀ
```

| Symbol | Shape | Meaning |
|--------|-------|---------|
| **A** | ℝ^(m × n) | Sparse user–item interaction matrix |
| **U** | ℝ^(m × k) | User latent factors |
| **Σ** | ℝ^(k × k) | Diagonal matrix of singular values |
| **Vᵀ** | ℝ^(k × n) | Item latent factors |

Where *m* = number of users, *n* = number of items, and *k* = `LATENT_FACTORS` (default 48).

**L2 Regularisation** is applied to the latent factors to prevent overfitting on the highly sparse interaction matrix:

```
L_reg = λ (‖U‖² + ‖V‖²)
```

This Ridge-style penalty (λ = 0.1) shrinks the factor magnitudes and improves generalisation on unseen user–item pairs.

### Stage 2: Ranking — Gradient Boosted Trees

The ranking stage uses `GradientBoostingRegressor` from scikit-learn.  Each weak learner is a shallow decision tree (max depth 5); the ensemble combines 200 trees with a learning rate of 0.1.

**Why Gradient Boosting over Random Forests?**  
Boosting performs sequential error correction — each new tree focuses on the *residuals* of the previous ensemble.  For recommendation ranking, where the signal-to-noise ratio is low and feature interactions matter, this sequential focus on hard examples consistently outperforms the variance-reduction strategy of bagging (Random Forests).

**Feature engineering** for the ranking stage:

| Feature | Source |
|---------|--------|
| Cosine similarity score | SVD latent factors |
| Item price | Item metadata |
| Category popularity | Interaction frequency |
| Interaction recency | Timestamp features |
| Device type (encoded) | Contextual signal |

### Hand-Written Cosine Similarity

```
sim(A, B) = (A · B) / (‖A‖ ‖B‖)
```

Computed directly with NumPy dot products and norms — no `sklearn.metrics.pairwise` or third-party distance functions.

---

## Architecture

```
┌──────────────┐     ┌─────────────────────┐     ┌───────────────────┐
│  Raw Data    │────▶│ Stage 1: SVD        │────▶│ Stage 2: Ranking  │
│  Interactions│     │ Retrieval (Top-100)  │     │ GBT Ensemble      │
│  + Metadata  │     │ Cosine Similarity    │     │ (Top-10)          │
└──────────────┘     └─────────────────────┘     └───────────────────┘
                              │                          │
                     ┌────────▼────────┐        ┌───────▼────────┐
                     │ User Latent     │        │ Features:      │
                     │ Factors (U·Σ)   │        │ - Sim Score    │
                     │ Item Latent     │        │ - Price        │
                     │ Factors (V)     │        │ - Category Pop │
                     └─────────────────┘        │ - Recency      │
                                                │ - Device Type  │
                                                └────────────────┘
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| API Framework | FastAPI + Uvicorn |
| Matrix Factorisation | NumPy + SciPy (Truncated SVD) |
| Ensemble Ranking | scikit-learn GradientBoostingRegressor |
| Data Processing | Pandas |
| Serialisation | Pydantic v2 |
| Similarity Kernel | Hand-written (NumPy) |

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/Komatlakarthik/recommendation-engine.git
cd recommendation-engine

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data (10,000+ interactions)
python tests/build_mock_data.py

# Run offline evaluation (RMSE, Precision@10, Recall@10)
python tests/run_evaluation.py

# Start the API server
uvicorn api.main:app --reload
```

---

## API Usage

### Health Check

```bash
curl http://localhost:8000/api/v1/health
```

```json
{
  "status": "healthy",
  "model_fitted": true,
  "n_users": 500,
  "n_items": 1000
}
```

### Single-User Recommendations

```bash
curl "http://localhost:8000/api/v1/recommend?user_id=42&top_k=5&device_type=mobile"
```

```json
{
  "user_id": 42,
  "recommendations": [
    {"item_id": 317, "score": 0.9432},
    {"item_id": 85,  "score": 0.9101},
    {"item_id": 624, "score": 0.8847}
  ],
  "count": 3
}
```

### Batch Recommendations

```bash
curl "http://localhost:8000/api/v1/recommend/batch?user_ids=1,2,3&top_k=5"
```

---

## Hyperparameters

| Parameter | Default | Rationale |
|-----------|---------|-----------|
| `LATENT_FACTORS` | 48 | Rank of the SVD approximation. 32–64 balances expressiveness with generalisation for medium-scale datasets. |
| `RETRIEVAL_K` | 100 | Candidate pool size from Stage 1. Large enough to include most relevant items; small enough for efficient ranking. |
| `FINAL_TOP_K` | 10 | Final recommendations returned to the user. Standard top-N convention. |
| `L2_REGULARIZATION_LAMBDA` | 0.1 | Ridge penalty on latent factors. Prevents overfitting on the sparse interaction matrix. |
| `LEARNING_RATE` | 0.1 | Boosting shrinkage rate. Lower values need more trees but generalise better. 0.1 is a well-tested default. |
| `N_ESTIMATORS` | 200 | Number of boosting rounds. 200 provides good convergence at LR=0.1 without excessive training time. |
| `MAX_DEPTH` | 5 | Tree depth. Controls bias-variance tradeoff. Deeper trees capture more feature interactions but risk overfitting. |
| `RANDOM_SEED` | 42 | Reproducibility. |
| `TEST_SIZE` | 0.2 | 80/20 train/test split — standard for offline evaluation. |
| `MIN_INTERACTIONS` | 2 | Cold-start filter. Users and items with < 2 interactions are dropped to avoid degenerate latent factors. |

---

## Evaluation

Run the offline evaluation harness:

```bash
python tests/run_evaluation.py
```

The script computes all metrics from first principles (no `sklearn.metrics`):

| Metric | Value |
|--------|-------|
| RMSE | 3.5880 |
| Precision@10 | 0.0197 |
| Recall@10 | 0.0406 |

> **Note:** Populate by running `python tests/run_evaluation.py` — these are the ONLY numbers that should be quoted externally. Never fabricate evaluation results.

---

## Project Structure

```
recommendation-engine/
├── api/
│   ├── __init__.py
│   └── main.py              # FastAPI application, endpoints, Pydantic models
├── core/
│   ├── __init__.py
│   ├── pipeline_runner.py    # Orchestrates retrieval → ranking pipeline
│   ├── retrieval_svd.py      # Truncated SVD candidate retrieval engine
│   └── ranking_ensemble.py   # Gradient Boosted Tree ranking engine
├── data/
│   ├── __init__.py
│   ├── pipeline.py           # Data loading, matrix building, train/test split
│   ├── interactions.csv      # Generated by build_mock_data.py
│   └── item_metadata.csv    # Generated by build_mock_data.py
├── tests/
│   ├── __init__.py
│   ├── build_mock_data.py    # Synthetic data generator (10,000+ interactions)
│   └── run_evaluation.py     # Offline evaluation (RMSE, P@K, R@K)
├── config.py                 # Hyperparameters and paths
├── requirements.txt
└── README.md
```

---

## Design Decisions

### Why Truncated SVD over ALS / NMF?

- **ALS** (Alternating Least Squares) is iterative and harder to tune; SVD provides a closed-form decomposition that is deterministic and fast for the dataset scales we target.
- **NMF** (Non-negative Matrix Factorisation) enforces non-negativity, which is useful for parts-based interpretability but unnecessary here.  SVD captures more variance per latent factor and integrates cleanly with cosine similarity in the latent space.

### Why GradientBoosting over XGBoost?

scikit-learn's `GradientBoostingRegressor` keeps the dependency footprint minimal and is fully sufficient for the feature-set size of our ranking stage.  XGBoost adds system-level dependencies (C++ compilation) with marginal gains at this scale.

### Why hand-written cosine similarity?

Pedagogical clarity and zero hidden dependencies.  The two-line NumPy implementation is transparent, easily auditable, and avoids pulling in `sklearn.metrics.pairwise` for a trivial computation.

### Bias–variance tradeoff in hyperparameter selection

- **LATENT_FACTORS = 48**: Low enough to regularise (high-bias side), high enough to capture the dominant interaction patterns (48 singular values explain the bulk of variance in typical e-commerce matrices of this scale).
- **MAX_DEPTH = 5**: Shallow trees keep the ensemble on the low-variance side; the learning rate and number of estimators compensate for individual tree weakness.
- **L2_REGULARIZATION_LAMBDA = 0.1**: Moderate regularisation. Too low → overfitting on sparse cells; too high → under-fitting and generic recommendations.

---

## Limitations

- **Implicit feedback not handled** — the engine operates on explicit ratings (1–5). Extending to clicks / views would require BPR or WARP-style losses.
- **Cold-start users** — truly new users (no training interactions) cannot receive personalised recommendations. A popularity-based fallback is the natural extension.
- **Single-machine scope** — the SVD and GBT stages are not distributed. For catalogues exceeding ~100 K items, an approximate nearest-neighbour index (FAISS / Annoy) would be needed.
- **Synthetic evaluation data** — metrics reported by `run_evaluation.py` are computed on synthetic data generated by `build_mock_data.py`. Real-world performance requires production data.

---

## License

MIT — see [LICENSE](LICENSE) for details.
