"""Stage 2 — Gradient-boosted ensemble ranking engine.

Re-ranks the candidate items surfaced by :class:`SvdRetrievalEngine` using
a ``GradientBoostingClassifier`` trained on contextual features:

* **similarity_score** — cosine similarity from Stage 1
* **item_price** — min-max normalised item price
* **category_popularity** — interaction share of the item's category
* **recency_days** — normalised days since last interaction with the item
* **device_type_encoded** — ordinal encoding of the user's device type
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder

import config

if TYPE_CHECKING:
    from core.retrieval_svd import SvdRetrievalEngine
    from data.pipeline import InteractionData

logger = logging.getLogger(__name__)

# Ordinal mapping for device types (extensible).
_DEVICE_TYPE_MAP: dict[str, int] = {
    "mobile": 0,
    "tablet": 1,
    "desktop": 2,
}


class EnsembleRankingEngine:
    """Gradient-boosted ensemble re-ranker (Stage 2).

    Attributes
    ----------
    model : GradientBoostingClassifier
        Underlying tree-ensemble classifier.
    feature_names : list[str]
        Ordered feature column names used during training and inference.
    _fitted : bool
        Whether :meth:`fit` has been called successfully.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        n_estimators: int | None = None,
        max_depth: int | None = None,
        learning_rate: float | None = None,
    ) -> None:
        """Initialise the ranking engine.

        Parameters
        ----------
        n_estimators:
            Number of boosting stages.  Falls back to
            ``config.N_ESTIMATORS``.
        max_depth:
            Maximum depth per tree.  Falls back to ``config.MAX_DEPTH``.
        learning_rate:
            Shrinkage rate.  Falls back to ``config.LEARNING_RATE``.
        """
        _n_estimators = n_estimators if n_estimators is not None else config.N_ESTIMATORS
        _max_depth = max_depth if max_depth is not None else config.MAX_DEPTH
        _learning_rate = learning_rate if learning_rate is not None else config.LEARNING_RATE

        self.model = GradientBoostingClassifier(
            n_estimators=_n_estimators,
            max_depth=_max_depth,
            learning_rate=_learning_rate,
            random_state=config.RANDOM_SEED,
        )

        self.feature_names: list[str] = [
            "similarity_score",
            "item_price",
            "category_popularity",
            "recency_days",
            "device_type_encoded",
        ]
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    @staticmethod
    def build_feature_matrix(
        candidate_items: list[int],
        similarity_scores: list[float],
        item_metadata: pd.DataFrame,
        item_encoder: LabelEncoder,
        interaction_df: pd.DataFrame,
        device_type: str = "desktop",
    ) -> pd.DataFrame:
        """Assemble the feature matrix for ranking candidates.

        Parameters
        ----------
        candidate_items:
            List of **internal** item indices (encoded).
        similarity_scores:
            Cosine-similarity scores from Stage 1 (same order as
            *candidate_items*).
        item_metadata:
            DataFrame with at least ``item_id``, ``price``, ``category``
            columns.
        item_encoder:
            Fitted ``LabelEncoder`` that maps internal indices ↔ raw
            ``item_id`` values.
        interaction_df:
            Raw interaction DataFrame (must contain ``item_id`` and a
            ``timestamp`` or ``date`` column) for computing recency and
            popularity.
        device_type:
            The current user's device type (``'mobile'``, ``'tablet'``,
            or ``'desktop'``).

        Returns
        -------
        pd.DataFrame
            Shape ``(n_candidates, 5)`` with columns
            ``['similarity_score', 'item_price', 'category_popularity',
            'recency_days', 'device_type_encoded']``.
        """
        n_candidates = len(candidate_items)
        if n_candidates == 0:
            return pd.DataFrame(
                columns=[
                    "similarity_score",
                    "item_price",
                    "category_popularity",
                    "recency_days",
                    "device_type_encoded",
                ]
            )

        # --- Decode internal indices to raw item IDs ------------------
        raw_item_ids = item_encoder.inverse_transform(
            np.asarray(candidate_items, dtype=np.intp)
        )

        # --- Similarity score (already computed) ----------------------
        sim_scores = np.asarray(similarity_scores, dtype=np.float64)

        # --- Item price -----------------------------------------------
        meta_indexed = item_metadata.set_index("item_id")
        prices = np.array(
            [
                meta_indexed.at[rid, "price"]
                if rid in meta_indexed.index
                else np.nan
                for rid in raw_item_ids
            ],
            dtype=np.float64,
        )
        median_price = np.nanmedian(prices) if not np.all(np.isnan(prices)) else 0.0
        prices = np.where(np.isnan(prices), median_price, prices)

        # Min-max normalisation to [0, 1]
        p_min, p_max = prices.min(), prices.max()
        if p_max > p_min:
            prices_norm = (prices - p_min) / (p_max - p_min)
        else:
            prices_norm = np.zeros_like(prices)

        # --- Category popularity --------------------------------------
        if "category" in item_metadata.columns and "item_id" in interaction_df.columns:
            item_to_cat = meta_indexed["category"].to_dict()

            # Count interactions per category
            interaction_cats = interaction_df["item_id"].map(item_to_cat)
            cat_counts = interaction_cats.value_counts()
            total_interactions = max(len(interaction_df), 1)

            cat_pop = np.array(
                [
                    cat_counts.get(
                        item_to_cat.get(rid, None), 0
                    )
                    / total_interactions
                    for rid in raw_item_ids
                ],
                dtype=np.float64,
            )
        else:
            cat_pop = np.zeros(n_candidates, dtype=np.float64)

        # --- Recency (days since last interaction) --------------------
        # Determine the timestamp column name
        ts_col: str | None = None
        for col_candidate in ("timestamp", "date", "event_time"):
            if col_candidate in interaction_df.columns:
                ts_col = col_candidate
                break

        if ts_col is not None:
            interaction_df = interaction_df.copy()
            interaction_df[ts_col] = pd.to_datetime(
                interaction_df[ts_col], errors="coerce"
            )
            now = interaction_df[ts_col].max()
            if pd.isna(now):
                now = datetime.utcnow()

            last_interaction = interaction_df.groupby("item_id")[ts_col].max()
            recency_raw = np.array(
                [
                    (now - last_interaction[rid]).days
                    if rid in last_interaction.index
                    else np.nan
                    for rid in raw_item_ids
                ],
                dtype=np.float64,
            )
            max_recency = np.nanmax(recency_raw) if not np.all(np.isnan(recency_raw)) else 1.0
            recency_raw = np.where(np.isnan(recency_raw), max_recency, recency_raw)

            # Normalise to [0, 1]
            if max_recency > 0:
                recency_norm = recency_raw / max_recency
            else:
                recency_norm = np.zeros_like(recency_raw)
        else:
            recency_norm = np.full(n_candidates, 0.5, dtype=np.float64)

        # --- Device type encoding -------------------------------------
        device_code = _DEVICE_TYPE_MAP.get(device_type.lower(), 2)
        device_arr = np.full(n_candidates, device_code, dtype=np.float64)

        # --- Assemble DataFrame ---------------------------------------
        features = pd.DataFrame(
            {
                "similarity_score": sim_scores,
                "item_price": prices_norm,
                "category_popularity": cat_pop,
                "recency_days": recency_norm,
                "device_type_encoded": device_arr,
            }
        )
        return features

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> EnsembleRankingEngine:
        """Fit the ranking classifier on labelled training data.

        Parameters
        ----------
        X:
            Feature matrix, shape ``(n_samples, n_features)``.
        y:
            Binary labels (``1`` = positive interaction, ``0`` = negative),
            shape ``(n_samples,)``.

        Returns
        -------
        EnsembleRankingEngine
            ``self``, for method chaining.

        Raises
        ------
        ValueError
            If *X* and *y* have incompatible shapes or contain fewer than
            two classes.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}.")
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D, got shape {y.shape}.")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y have different sample counts: "
                f"{X.shape[0]} vs {y.shape[0]}."
            )
        n_classes = len(np.unique(y))
        if n_classes < 2:
            raise ValueError(
                f"y must contain at least 2 classes, found {n_classes}."
            )

        logger.info(
            "Fitting ranking model  |  samples=%d  features=%d  "
            "positive_rate=%.3f",
            X.shape[0],
            X.shape[1],
            y.mean(),
        )

        self.model.fit(X, y)
        self._fitted = True

        # Log feature importances
        importances = self.model.feature_importances_
        for name, imp in zip(self.feature_names, importances):
            logger.info("  feature_importance  %-25s  %.4f", name, imp)

        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def rank(
        self, candidates_features: np.ndarray
    ) -> list[tuple[int, float]]:
        """Score and rank candidate items.

        Parameters
        ----------
        candidates_features:
            Feature matrix for candidates, shape
            ``(n_candidates, n_features)``.

        Returns
        -------
        list[tuple[int, float]]
            ``(index_in_candidates, probability_score)`` pairs sorted
            **descending** by predicted probability of positive
            interaction.

        Raises
        ------
        ValueError
            If the model is not fitted.
        """
        if not self._fitted:
            raise ValueError("Ranking model is not fitted.  Call fit() first.")

        candidates_features = np.asarray(candidates_features, dtype=np.float64)
        if candidates_features.ndim != 2:
            raise ValueError(
                f"candidates_features must be 2-D, got shape "
                f"{candidates_features.shape}."
            )

        if candidates_features.shape[0] == 0:
            return []

        # Calibrated probability of positive class
        proba = self.model.predict_proba(candidates_features)[:, 1]

        # Descending sort
        ranked_indices = np.argsort(proba)[::-1]

        return [(int(idx), float(proba[idx])) for idx in ranked_indices]

    # ------------------------------------------------------------------
    # Training-data generation
    # ------------------------------------------------------------------
    def prepare_training_data(
        self,
        retrieval_engine: SvdRetrievalEngine,
        train_interaction_data: InteractionData,
        item_metadata: pd.DataFrame,
        n_negative_samples: int = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate labelled training data for the ranking model.

        For every user in the training set:

        * **Positive examples**: items they actually interacted with.
        * **Negative examples**: ``n_negative_samples`` randomly sampled
          items per positive that the user did *not* interact with.

        Parameters
        ----------
        retrieval_engine:
            A **fitted** :class:`SvdRetrievalEngine`.
        train_interaction_data:
            :class:`InteractionData` built from the training split.
        item_metadata:
            Item metadata DataFrame (``item_id``, ``price``,
            ``category``).
        n_negative_samples:
            Number of negatives to sample per positive example.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(X, y)`` where ``X`` has shape
            ``(n_samples, 5)`` and ``y`` is binary ``{0, 1}``.
        """
        from core.retrieval_svd import SvdRetrievalEngine  # noqa: runtime import

        rng = np.random.RandomState(config.RANDOM_SEED)
        interaction_matrix = train_interaction_data.interaction_matrix
        item_encoder = train_interaction_data.item_encoder
        n_users = train_interaction_data.n_users
        n_items = train_interaction_data.n_items
        raw_df = train_interaction_data.raw_df

        all_item_indices = np.arange(n_items)
        feature_rows: list[np.ndarray] = []
        label_rows: list[int] = []

        logger.info(
            "Generating ranking training data  |  n_users=%d  "
            "n_negative_per_positive=%d",
            n_users,
            n_negative_samples,
        )

        for user_idx in range(n_users):
            # Positive items for this user (column indices with non-zero entries)
            user_row = interaction_matrix.getrow(user_idx)
            positive_items = user_row.indices.tolist()

            if len(positive_items) == 0:
                continue

            # Negative sampling: items the user did NOT interact with
            mask = np.ones(n_items, dtype=bool)
            mask[positive_items] = False
            negative_pool = all_item_indices[mask]

            n_negatives_needed = min(
                n_negative_samples * len(positive_items),
                len(negative_pool),
            )
            if n_negatives_needed == 0:
                continue

            negative_items = rng.choice(
                negative_pool, size=n_negatives_needed, replace=False
            ).tolist()

            # User embedding for similarity
            user_emb = retrieval_engine.user_factors[user_idx]

            # --- Positive feature rows --------------------------------
            for item_idx in positive_items:
                item_emb = retrieval_engine.item_factors[item_idx]
                sim = float(
                    SvdRetrievalEngine.cosine_similarity(user_emb, item_emb.reshape(1, -1))[0]
                )
                feat_df = self.build_feature_matrix(
                    candidate_items=[item_idx],
                    similarity_scores=[sim],
                    item_metadata=item_metadata,
                    item_encoder=item_encoder,
                    interaction_df=raw_df,
                    device_type="desktop",
                )
                feature_rows.append(feat_df.values[0])
                label_rows.append(1)

            # --- Negative feature rows --------------------------------
            for item_idx in negative_items:
                item_emb = retrieval_engine.item_factors[item_idx]
                sim = float(
                    SvdRetrievalEngine.cosine_similarity(user_emb, item_emb.reshape(1, -1))[0]
                )
                feat_df = self.build_feature_matrix(
                    candidate_items=[item_idx],
                    similarity_scores=[sim],
                    item_metadata=item_metadata,
                    item_encoder=item_encoder,
                    interaction_df=raw_df,
                    device_type="desktop",
                )
                feature_rows.append(feat_df.values[0])
                label_rows.append(0)

        X = np.vstack(feature_rows).astype(np.float64)
        y = np.asarray(label_rows, dtype=np.int64)

        # Shuffle
        shuffle_idx = rng.permutation(len(y))
        X = X[shuffle_idx]
        y = y[shuffle_idx]

        logger.info(
            "Training data ready  |  total_samples=%d  positives=%d  "
            "negatives=%d",
            len(y),
            int(y.sum()),
            int((y == 0).sum()),
        )

        return X, y
