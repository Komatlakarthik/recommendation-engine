"""Pipeline runner — orchestrates the full 2-stage recommendation pipeline.

1. **Stage 1 (Retrieval):** :class:`SvdRetrievalEngine` decomposes the
   user-item interaction matrix via TruncatedSVD and retrieves a broad
   candidate set for each user.
2. **Stage 2 (Ranking):** :class:`EnsembleRankingEngine` re-ranks the
   candidates with a gradient-boosted classifier using contextual features.
"""

from __future__ import annotations

import logging
from typing import Union

import numpy as np
import pandas as pd

import config
from core.ranking_ensemble import EnsembleRankingEngine
from core.retrieval_svd import SvdRetrievalEngine
from data.pipeline import (
    InteractionData,
    build_interaction_matrix,
    filter_cold_start,
)

logger = logging.getLogger(__name__)


class PipelineRunner:
    """End-to-end dual-stage recommendation pipeline.

    Attributes
    ----------
    retrieval_engine : SvdRetrievalEngine
        Stage 1 retrieval model.
    ranking_engine : EnsembleRankingEngine
        Stage 2 ranking model.
    interaction_data : InteractionData | None
        Training interaction data (populated after :meth:`fit`).
    item_metadata : pd.DataFrame | None
        Item metadata catalogue (populated after :meth:`fit`).
    _fitted : bool
        Whether the pipeline has been trained end-to-end.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self) -> None:
        """Create retrieval and ranking sub-engines with config defaults."""
        self.retrieval_engine = SvdRetrievalEngine()
        self.ranking_engine = EnsembleRankingEngine()
        self.interaction_data: InteractionData | None = None
        self.item_metadata: pd.DataFrame | None = None
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(
        self,
        interactions_df: pd.DataFrame,
        item_metadata: pd.DataFrame,
    ) -> PipelineRunner:
        """Fit the full 2-stage pipeline end-to-end.

        Steps
        -----
        1. Filter cold-start users/items (< ``config.MIN_INTERACTIONS``).
        2. Build the sparse interaction matrix.
        3. Fit the SVD retrieval engine (Stage 1).
        4. Generate ranking training data (positives + negatives).
        5. Fit the gradient-boosted ranking engine (Stage 2).

        Parameters
        ----------
        interactions_df:
            Raw interaction DataFrame (must have ``user_id``, ``item_id``
            columns plus optional ``timestamp``/``date``).
        item_metadata:
            Item catalogue DataFrame (must have ``item_id``, ``price``,
            ``category`` columns).

        Returns
        -------
        PipelineRunner
            ``self``, for method chaining.

        Raises
        ------
        ValueError
            If the DataFrames are empty after cold-start filtering.
        """
        logger.info("=" * 60)
        logger.info("Pipeline fit — starting")
        logger.info("=" * 60)

        # 1. Cold-start filtering
        filtered_df = filter_cold_start(
            interactions_df, min_interactions=config.MIN_INTERACTIONS
        )
        if filtered_df.empty:
            raise ValueError(
                "No interactions remain after cold-start filtering "
                f"(min_interactions={config.MIN_INTERACTIONS})."
            )
        logger.info(
            "After cold-start filter: %d interactions  "
            "(was %d, dropped %d)",
            len(filtered_df),
            len(interactions_df),
            len(interactions_df) - len(filtered_df),
        )

        # 2. Build interaction matrix
        self.interaction_data = build_interaction_matrix(filtered_df)
        self.item_metadata = item_metadata.copy()
        logger.info(
            "Interaction matrix  |  shape=(%d, %d)  nnz=%d",
            self.interaction_data.n_users,
            self.interaction_data.n_items,
            self.interaction_data.interaction_matrix.nnz,
        )

        # 3. Stage 1 — Retrieval
        logger.info("-" * 40)
        logger.info("Stage 1: Fitting SVD retrieval engine")
        self.retrieval_engine.fit(self.interaction_data.interaction_matrix)

        # 4. Generate ranking training data
        logger.info("-" * 40)
        logger.info("Generating ranking training data")
        X_train, y_train = self.ranking_engine.prepare_training_data(
            retrieval_engine=self.retrieval_engine,
            train_interaction_data=self.interaction_data,
            item_metadata=self.item_metadata,
        )

        # 5. Stage 2 — Ranking
        logger.info("-" * 40)
        logger.info("Stage 2: Fitting ensemble ranking engine")
        self.ranking_engine.fit(X_train, y_train)

        self._fitted = True
        logger.info("=" * 60)
        logger.info("Pipeline fit — complete")
        logger.info("=" * 60)

        return self

    # ------------------------------------------------------------------
    # Single-user recommendation
    # ------------------------------------------------------------------
    def recommend(
        self,
        user_id: int | str,
        top_k: int | None = None,
        device_type: str = "desktop",
    ) -> list[dict]:
        """Generate top-K recommendations for a single user.

        **Stage 1** retrieves ``config.RETRIEVAL_K`` candidates via SVD
        cosine similarity.  **Stage 2** re-ranks them with the ensemble
        model and returns the final ``top_k``.

        Parameters
        ----------
        user_id:
            Raw (un-encoded) user identifier.
        top_k:
            Number of final items to return.  Defaults to
            ``config.FINAL_TOP_K``.
        device_type:
            User device context (``'mobile'``, ``'tablet'``, or
            ``'desktop'``).

        Returns
        -------
        list[dict]
            ``[{'item_id': <raw_id>, 'score': <float>}, ...]``
            sorted descending by score.

        Raises
        ------
        ValueError
            If the pipeline is not fitted or ``user_id`` is unknown.
        """
        if not self._fitted:
            raise ValueError("Pipeline is not fitted.  Call fit() first.")

        top_k = top_k if top_k is not None else config.FINAL_TOP_K

        # Encode user_id → internal index
        user_encoder = self.interaction_data.user_encoder
        try:
            user_idx: int = int(
                user_encoder.transform(np.array([user_id]))[0]
            )
        except (ValueError, KeyError):
            raise ValueError(
                f"Unknown user_id '{user_id}'.  "
                "It was not present in the training data."
            )

        # Items the user has already interacted with (for exclusion)
        known_items = self.interaction_data.interaction_matrix.getrow(
            user_idx
        ).indices

        # --- Stage 1: Retrieval ---------------------------------------
        candidates = self.retrieval_engine.retrieve_top_k(
            user_idx=user_idx,
            k=config.RETRIEVAL_K,
            exclude_known=known_items,
        )

        if len(candidates) == 0:
            logger.warning(
                "No candidates retrieved for user_id=%s (idx=%d).",
                user_id,
                user_idx,
            )
            return []

        candidate_items = [c[0] for c in candidates]
        similarity_scores = [c[1] for c in candidates]

        # --- Stage 2: Ranking ----------------------------------------
        features_df = EnsembleRankingEngine.build_feature_matrix(
            candidate_items=candidate_items,
            similarity_scores=similarity_scores,
            item_metadata=self.item_metadata,
            item_encoder=self.interaction_data.item_encoder,
            interaction_df=self.interaction_data.raw_df,
            device_type=device_type,
        )

        ranked = self.ranking_engine.rank(features_df.values)

        # Take top-K from ranked results
        final = ranked[:top_k]

        # Decode internal indices → raw item IDs
        item_encoder = self.interaction_data.item_encoder
        results: list[dict] = []
        for rank_idx, score in final:
            # rank_idx is the position within candidate_items
            internal_item_idx = candidate_items[rank_idx]
            raw_item_id = item_encoder.inverse_transform(
                np.array([internal_item_idx])
            )[0]
            results.append(
                {
                    "item_id": raw_item_id,
                    "score": round(score, 6),
                }
            )

        logger.debug(
            "Recommendations for user_id=%s  |  returned=%d",
            user_id,
            len(results),
        )
        return results

    # ------------------------------------------------------------------
    # Batch recommendation
    # ------------------------------------------------------------------
    def recommend_batch(
        self,
        user_ids: list,
        top_k: int | None = None,
        device_type: str = "desktop",
    ) -> dict[str, list[dict]]:
        """Generate recommendations for multiple users.

        Parameters
        ----------
        user_ids:
            List of raw user identifiers.
        top_k:
            Number of final items per user.  Defaults to
            ``config.FINAL_TOP_K``.
        device_type:
            Default device context applied to all users.

        Returns
        -------
        dict[str, list[dict]]
            Mapping ``{user_id: [{'item_id': …, 'score': …}, …]}``.
            Users that cannot be resolved (unknown IDs) will have an
            empty list.
        """
        if not self._fitted:
            raise ValueError("Pipeline is not fitted.  Call fit() first.")

        top_k = top_k if top_k is not None else config.FINAL_TOP_K
        results: dict[str, list[dict]] = {}

        logger.info(
            "Batch recommendation  |  n_users=%d  top_k=%d",
            len(user_ids),
            top_k,
        )

        for uid in user_ids:
            try:
                results[str(uid)] = self.recommend(
                    user_id=uid, top_k=top_k, device_type=device_type
                )
            except ValueError as exc:
                logger.warning("Skipping user_id=%s: %s", uid, exc)
                results[str(uid)] = []

        return results
