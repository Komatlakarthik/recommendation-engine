"""Offline evaluation harness for the Dual-Stage Recommendation Engine.

Run standalone::

    python tests/run_evaluation.py

Computes RMSE, Precision@K, and Recall@K entirely from first principles
using NumPy — no ``sklearn.metrics`` shortcuts.

Workflow
--------
1. Load interaction and item-metadata CSVs.
2. Train/test split (80 / 20).
3. Fit the full :class:`PipelineRunner` on the training fold.
4. Reconstruct predicted ratings from the SVD factors to compute RMSE.
5. For every test user, retrieve top-K recommendations and compute
   Precision@K and Recall@K against the held-out interactions.
6. Print a formatted results table and return a metrics dict.
"""

from __future__ import annotations

import logging
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

# Project imports
import config
from core.pipeline_runner import PipelineRunner
from data.pipeline import (
    build_interaction_matrix,
    load_interactions,
    load_item_metadata,
    train_test_split_interactions,
)

logger = logging.getLogger("recommendation_engine.evaluation")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)


# =====================================================================
# Metrics — implemented from scratch (NumPy only)
# =====================================================================


def compute_rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Root Mean Squared Error computed from first principles.

    .. math::

        \\text{RMSE} = \\sqrt{\\frac{1}{n} \\sum_{i=1}^{n}
        (\\hat{y}_i - y_i)^2}

    Parameters
    ----------
    predicted:
        Predicted ratings, shape ``(n,)``.
    actual:
        Ground-truth ratings, shape ``(n,)``.

    Returns
    -------
    float
        RMSE value.

    Raises
    ------
    ValueError
        If the arrays have different lengths.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if predicted.shape != actual.shape:
        raise ValueError(
            f"Shape mismatch: predicted {predicted.shape} vs actual {actual.shape}"
        )
    diff = predicted - actual
    return float(np.sqrt(np.mean(diff ** 2)))


def compute_precision_at_k(
    recommended: list[int], relevant: set[int], k: int
) -> float:
    """Precision@K from first principles.

    .. math::

        \\text{Precision@K} = \\frac{|\\text{recommended}_{1:K}
        \\cap \\text{relevant}|}{K}

    Parameters
    ----------
    recommended:
        Ordered list of recommended item indices.
    relevant:
        Set of item indices the user actually interacted with in the test
        fold.
    k:
        Cutoff.

    Returns
    -------
    float
        Precision@K value in ``[0, 1]``.
    """
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = len(set(top_k) & relevant)
    return hits / k


def compute_recall_at_k(
    recommended: list[int], relevant: set[int], k: int
) -> float:
    """Recall@K from first principles.

    .. math::

        \\text{Recall@K} = \\frac{|\\text{recommended}_{1:K}
        \\cap \\text{relevant}|}{|\\text{relevant}|}

    Parameters
    ----------
    recommended:
        Ordered list of recommended item indices.
    relevant:
        Set of relevant (test) items.
    k:
        Cutoff.

    Returns
    -------
    float
        Recall@K value in ``[0, 1]``.
    """
    if k <= 0 or len(relevant) == 0:
        return 0.0
    top_k = recommended[:k]
    hits = len(set(top_k) & relevant)
    return hits / len(relevant)


# =====================================================================
# RMSE via SVD factor reconstruction
# =====================================================================


def _compute_svd_rmse(
    pipeline: PipelineRunner,
    test_df: pd.DataFrame,
    interaction_data,
) -> float:
    """Reconstruct ratings from SVD factors and compute RMSE on test set.

    The SVD decomposition gives us ``U``, ``Σ``, and ``Vᵀ`` such that
    ``A ≈ U · Σ · Vᵀ``.  We use these factors to predict the rating for
    each ``(user, item)`` pair in the test fold and compare against the
    actual rating.

    Parameters
    ----------
    pipeline:
        Fitted :class:`PipelineRunner` (exposes the retrieval engine).
    test_df:
        Test-fold DataFrame with ``user_id``, ``item_id``, ``rating``.
    interaction_data:
        The :class:`InteractionData` object built from training data,
        providing ``user_to_idx`` / ``item_to_idx`` mappings.

    Returns
    -------
    float
        RMSE over the test interactions that can be mapped to known
        user/item indices.
    """
    retrieval = pipeline.retrieval_engine
    # TruncatedSVD stores components_ (Vᵀ) and we need to reconstruct U·Σ
    # from the transformed training matrix.
    svd = retrieval.svd  # sklearn TruncatedSVD instance
    # U_sigma = svd.transform(training_matrix)  — stored during fit
    u_sigma = retrieval.user_factors  # shape (n_users, k)
    vt = svd.components_               # shape (k, n_items)

    user_to_idx = interaction_data.user_to_idx
    item_to_idx = interaction_data.item_to_idx

    predicted_list: list[float] = []
    actual_list: list[float] = []

    for _, row in test_df.iterrows():
        uid = row["user_id"]
        iid = row["item_id"]
        if uid not in user_to_idx or iid not in item_to_idx:
            continue
        u_idx = user_to_idx[uid]
        i_idx = item_to_idx[iid]
        # Predicted rating = dot(U_sigma[u, :], Vt[:, i])
        pred = float(np.dot(u_sigma[u_idx], vt[:, i_idx]))
        predicted_list.append(pred)
        actual_list.append(float(row["rating"]))

    if not predicted_list:
        logger.warning("No overlapping (user, item) pairs between train and test.")
        return float("nan")

    return compute_rmse(np.array(predicted_list), np.array(actual_list))


# =====================================================================
# Precision@K / Recall@K
# =====================================================================


def _compute_ranking_metrics(
    pipeline: PipelineRunner,
    test_df: pd.DataFrame,
    k: int,
) -> tuple[float, float]:
    """Compute mean Precision@K and Recall@K over all test users.

    For each user that appears in the test fold, the pipeline's
    ``.recommend()`` method is called to obtain the top-K items.  The
    recommended item ids are compared against the set of items the user
    actually interacted with in the test data.

    Parameters
    ----------
    pipeline:
        Fitted pipeline.
    test_df:
        Test-fold interactions.
    k:
        Cutoff for Precision/Recall.

    Returns
    -------
    tuple[float, float]
        ``(mean_precision_at_k, mean_recall_at_k)``
    """
    # Build ground-truth relevant sets per user
    user_relevant: dict[int | str, set[int]] = defaultdict(set)
    for _, row in test_df.iterrows():
        user_relevant[row["user_id"]].add(row["item_id"])

    precisions: list[float] = []
    recalls: list[float] = []
    skipped = 0

    for user_id, relevant_items in user_relevant.items():
        try:
            recs = pipeline.recommend(
                user_id=user_id, top_k=k, device_type="desktop"
            )
        except ValueError:
            # User not in training data — skip
            skipped += 1
            continue

        recommended_ids = [r["item_id"] for r in recs]
        precisions.append(compute_precision_at_k(recommended_ids, relevant_items, k))
        recalls.append(compute_recall_at_k(recommended_ids, relevant_items, k))

    if skipped:
        logger.info(
            "Skipped %d test users not present in training data.", skipped
        )

    mean_prec = float(np.mean(precisions)) if precisions else 0.0
    mean_rec = float(np.mean(recalls)) if recalls else 0.0
    return mean_prec, mean_rec


# =====================================================================
# Pretty-print results
# =====================================================================


def _print_results(
    rmse: float,
    precision: float,
    recall: float,
    n_users: int,
    n_items: int,
    k: int,
    elapsed_s: float,
) -> None:
    """Print a formatted evaluation results table.

    Parameters
    ----------
    rmse:
        Root mean squared error.
    precision:
        Mean Precision@K.
    recall:
        Mean Recall@K.
    n_users:
        Number of users in the dataset.
    n_items:
        Number of items in the dataset.
    k:
        Top-K cutoff used.
    elapsed_s:
        Wall-clock time for the full evaluation run.
    """
    w = 54  # inner width

    print()
    print(f"{'':>2}╔{'═' * w}╗")
    print(f"{'':>2}║{'Dual-Stage Recommendation Engine — Evaluation':^{w}}║")
    print(f"{'':>2}╠{'═' * w}╣")
    print(f"{'':>2}║  {'Metric':<24}│ {'Value':<25} ║")
    print(f"{'':>2}║  {'─' * 24}│ {'─' * 25} ║")
    print(f"{'':>2}║  {'RMSE':<24}│ {rmse:<25.4f} ║")
    print(f"{'':>2}║  {f'Precision@{k}':<24}│ {precision:<25.4f} ║")
    print(f"{'':>2}║  {f'Recall@{k}':<24}│ {recall:<25.4f} ║")
    print(f"{'':>2}║  {'─' * 24}│ {'─' * 25} ║")
    cfg_line = (
        f"Config: K={k}, Latent={config.LATENT_FACTORS}, "
        f"L2={config.L2_REGULARIZATION_LAMBDA}"
    )
    print(f"{'':>2}║  {cfg_line:<{w - 2}} ║")
    split_line = (
        f"Train/Test Split: "
        f"{int((1 - config.TEST_SIZE) * 100)}/{int(config.TEST_SIZE * 100)}"
    )
    print(f"{'':>2}║  {split_line:<{w - 2}} ║")
    stats_line = f"N_Users: {n_users:,}, N_Items: {n_items:,}"
    print(f"{'':>2}║  {stats_line:<{w - 2}} ║")
    time_line = f"Elapsed: {elapsed_s:.1f}s"
    print(f"{'':>2}║  {time_line:<{w - 2}} ║")
    print(f"{'':>2}╚{'═' * w}╝")
    print()


# =====================================================================
# Main evaluation runner
# =====================================================================


def run_evaluation() -> dict[str, float]:
    """Run the full offline evaluation pipeline.

    Steps
    -----
    1. Load interaction and item-metadata CSVs.
    2. Split interactions into train / test folds.
    3. Fit the :class:`PipelineRunner` on the training fold.
    4. Compute RMSE by reconstructing ratings from SVD factors.
    5. Compute Precision@K and Recall@K for every test user.
    6. Print a formatted results table.

    Returns
    -------
    dict[str, float]
        ``{'rmse': …, 'precision_at_k': …, 'recall_at_k': …}``
    """
    t0 = time.perf_counter()
    k = config.FINAL_TOP_K

    # 1. Load data
    logger.info("Loading data …")
    interactions_df = load_interactions(config.INTERACTIONS_FILE)
    item_metadata_df = load_item_metadata(config.ITEM_METADATA_FILE)

    n_users = interactions_df["user_id"].nunique()
    n_items = item_metadata_df["item_id"].nunique()
    logger.info(
        "Loaded %d interactions, %d users, %d items.",
        len(interactions_df),
        n_users,
        n_items,
    )

    # 2. Train / test split
    logger.info("Splitting train/test (%.0f%% test) …", config.TEST_SIZE * 100)
    train_df, test_df = train_test_split_interactions(
        interactions_df,
        test_size=config.TEST_SIZE,
        seed=config.RANDOM_SEED,
    )
    logger.info("Train: %d rows, Test: %d rows.", len(train_df), len(test_df))

    # 3. Fit pipeline on training data
    logger.info("Fitting pipeline on training data …")
    pipeline = PipelineRunner()
    pipeline.fit(train_df, item_metadata_df)
    logger.info("Pipeline fitted.")

    # 4. RMSE via SVD reconstruction
    logger.info("Computing RMSE via SVD factor reconstruction …")
    interaction_data = build_interaction_matrix(train_df)
    rmse = _compute_svd_rmse(pipeline, test_df, interaction_data)
    logger.info("RMSE = %.4f", rmse)

    # 5. Precision@K / Recall@K
    logger.info("Computing Precision@%d and Recall@%d …", k, k)
    precision, recall = _compute_ranking_metrics(pipeline, test_df, k)
    logger.info("Precision@%d = %.4f, Recall@%d = %.4f", k, precision, k, recall)

    elapsed = time.perf_counter() - t0

    # 6. Print results
    _print_results(rmse, precision, recall, n_users, n_items, k, elapsed)

    return {
        "rmse": rmse,
        "precision_at_k": precision,
        "recall_at_k": recall,
    }


# =====================================================================
# Entry point
# =====================================================================

if __name__ == "__main__":
    results = run_evaluation()
    sys.exit(0)
