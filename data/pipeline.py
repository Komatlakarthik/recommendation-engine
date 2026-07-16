"""Data ingestion and preprocessing pipeline for the Dual-Stage Recommendation Engine.

Handles loading raw interaction logs and item metadata from CSV, filtering
cold-start users/items, building sparse interaction matrices, and producing
stratified train/test splits.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import LabelEncoder

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

_INTERACTION_REQUIRED_COLS = {"user_id", "item_id", "rating", "timestamp", "device_type"}
_ITEM_METADATA_REQUIRED_COLS = {"item_id", "price", "category"}


@dataclass
class InteractionData:
    """Container for processed interaction data.

    Attributes:
        interaction_matrix: Sparse matrix of shape ``(n_users, n_items)``
            where non-zero entries are ratings.
        user_encoder: :class:`LabelEncoder` mapping raw ``user_id`` values
            to contiguous ``[0, n_users)`` indices.
        item_encoder: :class:`LabelEncoder` mapping raw ``item_id`` values
            to contiguous ``[0, n_items)`` indices.
        n_users: Total number of unique users after encoding.
        n_items: Total number of unique items after encoding.
        raw_df: The original :class:`DataFrame` (post-dedup) used to build
            the matrix, retained for downstream metadata joins.
    """

    interaction_matrix: csr_matrix
    user_encoder: LabelEncoder
    item_encoder: LabelEncoder
    n_users: int
    n_items: int
    raw_df: pd.DataFrame


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def load_interactions(filepath: str = config.INTERACTIONS_FILE) -> pd.DataFrame:
    """Load raw interaction logs from a CSV file.

    Expected columns: ``user_id``, ``item_id``, ``rating``, ``timestamp``,
    ``device_type``.

    When duplicate ``(user_id, item_id)`` pairs exist the *last* occurrence
    is kept (most-recent interaction wins).

    Args:
        filepath: Path to the interactions CSV.  Defaults to
            :pydata:`config.INTERACTIONS_FILE`.

    Returns:
        A :class:`DataFrame` with validated columns and duplicates removed.

    Raises:
        FileNotFoundError: If *filepath* does not point to an existing file.
        ValueError: If required columns are missing.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(
            f"Interactions file not found at '{path.resolve()}'. "
            "Please place a CSV with columns "
            f"{sorted(_INTERACTION_REQUIRED_COLS)} at that location."
        )

    df = pd.read_csv(path)
    _validate_columns(df, _INTERACTION_REQUIRED_COLS, filepath)

    pre_dedup = len(df)
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="last")
    n_dropped = pre_dedup - len(df)
    if n_dropped:
        logger.info("Dropped %d duplicate (user_id, item_id) rows.", n_dropped)

    logger.info(
        "Loaded interactions: %d rows, %d unique users, %d unique items.",
        len(df),
        df["user_id"].nunique(),
        df["item_id"].nunique(),
    )
    return df


def load_item_metadata(filepath: str = config.ITEM_METADATA_FILE) -> pd.DataFrame:
    """Load item metadata from a CSV file.

    Expected columns: ``item_id``, ``price``, ``category``.

    Args:
        filepath: Path to the item metadata CSV.  Defaults to
            :pydata:`config.ITEM_METADATA_FILE`.

    Returns:
        A :class:`DataFrame` of item-level features.

    Raises:
        FileNotFoundError: If *filepath* does not point to an existing file.
        ValueError: If required columns are missing.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(
            f"Item metadata file not found at '{path.resolve()}'. "
            "Please place a CSV with columns "
            f"{sorted(_ITEM_METADATA_REQUIRED_COLS)} at that location."
        )

    df = pd.read_csv(path)
    _validate_columns(df, _ITEM_METADATA_REQUIRED_COLS, filepath)

    logger.info(
        "Loaded item metadata: %d items, %d categories.",
        len(df),
        df["category"].nunique(),
    )
    return df


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def filter_cold_start(
    df: pd.DataFrame,
    min_interactions: int = config.MIN_INTERACTIONS,
) -> pd.DataFrame:
    """Remove users and items with fewer than *min_interactions*.

    Filtering is applied iteratively — first users, then items — because
    removing items may cause some users to fall below the threshold (and
    vice-versa).  A single pass is typically sufficient for reasonable
    thresholds.

    Args:
        df: Interaction dataframe with ``user_id`` and ``item_id`` columns.
        min_interactions: Minimum number of interactions required for a
            user or item to be retained.

    Returns:
        Filtered :class:`DataFrame` with cold-start entities removed.
    """
    if df.empty:
        logger.warning("filter_cold_start received an empty DataFrame; returning as-is.")
        return df

    n_users_before = df["user_id"].nunique()
    n_items_before = df["item_id"].nunique()

    # Filter users
    user_counts = df["user_id"].value_counts()
    active_users = user_counts[user_counts >= min_interactions].index
    df = df[df["user_id"].isin(active_users)]

    # Filter items
    item_counts = df["item_id"].value_counts()
    active_items = item_counts[item_counts >= min_interactions].index
    df = df[df["item_id"].isin(active_items)]

    n_users_after = df["user_id"].nunique()
    n_items_after = df["item_id"].nunique()

    logger.info(
        "Cold-start filter (min=%d): removed %d users (%d → %d), "
        "%d items (%d → %d).",
        min_interactions,
        n_users_before - n_users_after,
        n_users_before,
        n_users_after,
        n_items_before - n_items_after,
        n_items_before,
        n_items_after,
    )
    return df.reset_index(drop=True)


def build_interaction_matrix(df: pd.DataFrame) -> InteractionData:
    """Encode raw IDs into contiguous indices and build a sparse interaction matrix.

    The resulting CSR matrix has shape ``(n_users, n_items)`` with rating
    values as entries.  Zero entries denote *unobserved* interactions (not
    necessarily a rating of zero).

    Args:
        df: :class:`DataFrame` with at least columns
            ``[user_id, item_id, rating]``.

    Returns:
        An :class:`InteractionData` instance containing the sparse matrix,
        fitted encoders, and summary statistics.

    Raises:
        ValueError: If *df* is empty or missing required columns.
    """
    required = {"user_id", "item_id", "rating"}
    _validate_columns(df, required, "interaction dataframe")

    if df.empty:
        raise ValueError(
            "Cannot build interaction matrix from an empty DataFrame."
        )

    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()

    user_indices = user_encoder.fit_transform(df["user_id"].values)
    item_indices = item_encoder.fit_transform(df["item_id"].values)
    ratings = df["rating"].values.astype(np.float32)

    n_users = len(user_encoder.classes_)
    n_items = len(item_encoder.classes_)

    matrix = csr_matrix(
        (ratings, (user_indices, item_indices)),
        shape=(n_users, n_items),
    )

    density = matrix.nnz / (n_users * n_items) * 100
    logger.info(
        "Built interaction matrix: shape=(%d, %d), nnz=%d, density=%.4f%%.",
        n_users,
        n_items,
        matrix.nnz,
        density,
    )

    return InteractionData(
        interaction_matrix=matrix,
        user_encoder=user_encoder,
        item_encoder=item_encoder,
        n_users=n_users,
        n_items=n_items,
        raw_df=df,
    )


def train_test_split_interactions(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split interactions into train and test sets, stratified per user.

    For every user a *test_size* fraction of their interactions is sampled
    uniformly at random for the test set.  Users with only a single
    interaction are placed entirely into the training set to avoid leaving
    a user with zero training signal.

    Args:
        df: Interaction :class:`DataFrame` with at least a ``user_id``
            column.
        test_size: Fraction of each user's interactions to hold out.
            Must be in ``(0, 1)``.
        seed: Random seed for reproducibility.

    Returns:
        A ``(train_df, test_df)`` tuple of :class:`DataFrame` objects.

    Raises:
        ValueError: If *test_size* is not in ``(0, 1)`` or *df* is empty.
    """
    if not 0 < test_size < 1:
        raise ValueError(
            f"test_size must be in (0, 1), got {test_size}."
        )
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")

    rng = np.random.RandomState(seed)

    train_indices: list[int] = []
    test_indices: list[int] = []

    for _user_id, group in df.groupby("user_id"):
        idx = group.index.tolist()
        if len(idx) == 1:
            # Single interaction → train only
            train_indices.extend(idx)
            continue

        n_test = max(1, int(len(idx) * test_size))
        test_idx = rng.choice(idx, size=n_test, replace=False).tolist()
        train_idx = [i for i in idx if i not in set(test_idx)]

        train_indices.extend(train_idx)
        test_indices.extend(test_idx)

    train_df = df.loc[train_indices].reset_index(drop=True)
    test_df = df.loc[test_indices].reset_index(drop=True)

    logger.info(
        "Train/test split: %d train rows, %d test rows (test_size=%.2f, seed=%d).",
        len(train_df),
        len(test_df),
        test_size,
        seed,
    )
    return train_df, test_df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _validate_columns(
    df: pd.DataFrame,
    required: set[str],
    source: str,
) -> None:
    """Raise :class:`ValueError` if *df* is missing any of *required* columns.

    Args:
        df: The dataframe to validate.
        required: Set of column names that must be present.
        source: Human-readable label for the data source (used in error
            messages).
    """
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in '{source}': {sorted(missing)}. "
            f"Found columns: {sorted(df.columns)}."
        )
