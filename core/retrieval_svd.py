"""Stage 1 — SVD-based collaborative-filtering retrieval engine.

Decomposes the user-item interaction matrix via TruncatedSVD and retrieves
candidate items using hand-written cosine similarity over latent embeddings.

Math
----
Given interaction matrix **A** ∈ ℝ^(n_users × n_items):

    A ≈ U Σ Vᵀ

where U holds left singular vectors (user embeddings), Σ holds singular
values, and Vᵀ holds right singular vectors (item embeddings).  Candidate
retrieval computes ``sim(u, v) = (u·v) / (‖u‖ ‖v‖)`` over all items.
"""

from __future__ import annotations

import logging
from typing import Union

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.decomposition import TruncatedSVD

import config

logger = logging.getLogger(__name__)


class SvdRetrievalEngine:
    """Matrix-factorisation retrieval engine (Stage 1).

    Attributes
    ----------
    n_factors : int
        Number of latent dimensions.
    l2_lambda : float
        L2 (Ridge-style) regularisation strength.
    user_factors : np.ndarray | None
        User latent embeddings **U·Σ**, shape ``(n_users, n_factors)``.
    item_factors : np.ndarray | None
        Item latent embeddings **V**, shape ``(n_items, n_factors)``.
    sigma : np.ndarray | None
        Singular values, shape ``(n_factors,)``.
    Vt : np.ndarray | None
        Right singular vectors, shape ``(n_factors, n_items)``.
    _fitted : bool
        Whether :meth:`fit` has been called successfully.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        n_factors: int | None = None,
        l2_lambda: float | None = None,
    ) -> None:
        """Initialise the retrieval engine.

        Parameters
        ----------
        n_factors:
            Rank of the low-rank approximation.  Falls back to
            ``config.LATENT_FACTORS`` when *None*.
        l2_lambda:
            L2 regularisation coefficient.  Falls back to
            ``config.L2_REGULARIZATION_LAMBDA`` when *None*.
        """
        self.n_factors: int = n_factors if n_factors is not None else config.LATENT_FACTORS
        self.l2_lambda: float = l2_lambda if l2_lambda is not None else config.L2_REGULARIZATION_LAMBDA

        # Populated by fit()
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.Vt: np.ndarray | None = None
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def fit(self, interaction_matrix: csr_matrix) -> SvdRetrievalEngine:
        """Decompose the interaction matrix via TruncatedSVD.

        L2 regularisation is applied by adding ``λ·I`` to the diagonal of
        the Gram matrix **AᵀA** before decomposition.  In practice this is
        equivalent to augmenting the interaction matrix with
        ``√λ · I_{n_items}`` rows, which TruncatedSVD handles implicitly
        through truncation.

        Parameters
        ----------
        interaction_matrix:
            Sparse CSR matrix, shape ``(n_users, n_items)``.

        Returns
        -------
        SvdRetrievalEngine
            ``self``, for method chaining.

        Raises
        ------
        ValueError
            If the matrix is empty or has fewer rows/columns than
            ``n_factors``.
        """
        if not issparse(interaction_matrix):
            raise TypeError(
                f"Expected a sparse matrix, got {type(interaction_matrix).__name__}."
            )

        n_users, n_items = interaction_matrix.shape

        if n_users == 0 or n_items == 0:
            raise ValueError("Interaction matrix is empty (0 rows or 0 columns).")

        if n_users < self.n_factors:
            raise ValueError(
                f"Number of users ({n_users}) is less than n_factors "
                f"({self.n_factors}).  Reduce n_factors or add more users."
            )
        if n_items < self.n_factors:
            raise ValueError(
                f"Number of items ({n_items}) is less than n_factors "
                f"({self.n_factors}).  Reduce n_factors or add more items."
            )

        logger.info(
            "Fitting TruncatedSVD  |  n_factors=%d  l2_lambda=%.4f  "
            "matrix_shape=(%d, %d)  nnz=%d",
            self.n_factors,
            self.l2_lambda,
            n_users,
            n_items,
            interaction_matrix.nnz,
        )

        # --- L2 regularisation via diagonal augmentation ---------------
        # Append √λ · I_{n_items} as extra rows so AᵀA becomes AᵀA + λI.
        if self.l2_lambda > 0.0:
            import scipy.sparse as sp

            reg_block = sp.eye(n_items, format="csr") * np.sqrt(self.l2_lambda)
            augmented = sp.vstack([interaction_matrix, reg_block], format="csr")
        else:
            augmented = interaction_matrix

        # --- SVD -------------------------------------------------------
        svd = TruncatedSVD(
            n_components=self.n_factors,
            random_state=config.RANDOM_SEED,
        )
        svd.fit(augmented)

        self.sigma = svd.singular_values_               # (n_factors,)
        self.Vt = svd.components_                        # (n_factors, n_items)

        # user_factors = U·Σ via transform on the *original* matrix
        self.user_factors = svd.transform(interaction_matrix)  # (n_users, n_factors)

        # item_factors = Vᵀ transposed → V, shape (n_items, n_factors)
        self.item_factors = self.Vt.T

        self._fitted = True

        explained = svd.explained_variance_ratio_.sum()
        logger.info(
            "SVD fit complete  |  explained_variance_ratio=%.4f  "
            "top-3 singular values=%s",
            explained,
            np.array2string(self.sigma[:3], precision=4),
        )

        return self

    # ------------------------------------------------------------------
    # Cosine similarity (hand-written — NO sklearn.metrics.pairwise)
    # ------------------------------------------------------------------
    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Compute cosine similarity from scratch using NumPy.

        .. math::
            \\text{sim}(\\mathbf a, \\mathbf b) =
            \\frac{\\mathbf a \\cdot \\mathbf b}
                  {\\|\\mathbf a\\| \\; \\|\\mathbf b\\|}

        Parameters
        ----------
        a:
            Query vector(s).
            * 1-D array of shape ``(d,)`` — single query.
            * 2-D array of shape ``(n, d)`` — batch of queries.
        b:
            Candidate vectors, shape ``(m, d)``.

        Returns
        -------
        np.ndarray
            Similarity scores clipped to ``[-1, 1]``.
            * Shape ``(m,)`` when *a* is 1-D.
            * Shape ``(n, m)`` when *a* is 2-D.
        """
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)

        squeeze = False
        if a.ndim == 1:
            a = a.reshape(1, -1)
            squeeze = True

        if b.ndim == 1:
            b = b.reshape(1, -1)

        if a.shape[1] != b.shape[1]:
            raise ValueError(
                f"Dimension mismatch: a has {a.shape[1]} features, "
                f"b has {b.shape[1]}."
            )

        # Dot product  → (n, m)
        dot_product = a @ b.T

        # Norms
        norm_a = np.linalg.norm(a, axis=1, keepdims=True)  # (n, 1)
        norm_b = np.linalg.norm(b, axis=1, keepdims=True)  # (m, 1)

        # Guard against zero-norm vectors
        norm_a = np.where(norm_a == 0.0, 1.0, norm_a)
        norm_b = np.where(norm_b == 0.0, 1.0, norm_b)

        similarity = dot_product / (norm_a * norm_b.T)     # (n, m)

        # Numerical-stability clamp
        np.clip(similarity, -1.0, 1.0, out=similarity)

        if squeeze:
            return similarity.squeeze(axis=0)  # (m,)
        return similarity

    # ------------------------------------------------------------------
    # Top-K retrieval
    # ------------------------------------------------------------------
    def retrieve_top_k(
        self,
        user_idx: int,
        k: int | None = None,
        exclude_known: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """Retrieve the *k* most similar items for a user.

        Uses :meth:`cosine_similarity` between the user's latent embedding
        and all item embeddings, then selects the top-*k* via
        ``np.argpartition`` (O(n) average, faster than a full sort).

        Parameters
        ----------
        user_idx:
            Internal (encoded) user index.
        k:
            Number of candidate items to return.  Defaults to
            ``config.RETRIEVAL_K``.
        exclude_known:
            Array of internal item indices the user has already interacted
            with; these are excluded from the results.

        Returns
        -------
        list[tuple[int, float]]
            ``(item_idx, similarity_score)`` pairs sorted **descending**
            by score.

        Raises
        ------
        ValueError
            If the model is not fitted or ``user_idx`` is out of range.
        """
        if not self._fitted:
            raise ValueError("Model is not fitted.  Call fit() first.")

        n_users = self.user_factors.shape[0]
        if user_idx < 0 or user_idx >= n_users:
            raise ValueError(
                f"user_idx {user_idx} is out of range [0, {n_users})."
            )

        k = k if k is not None else config.RETRIEVAL_K

        # User embedding  → (n_factors,)
        user_emb = self.user_factors[user_idx]

        # Cosine similarity with every item  → (n_items,)
        scores: np.ndarray = self.cosine_similarity(user_emb, self.item_factors)

        # Exclude already-known items
        if exclude_known is not None and len(exclude_known) > 0:
            exclude_known = np.asarray(exclude_known, dtype=np.intp)
            scores[exclude_known] = -np.inf

        # Effective k (can't return more valid items than exist)
        n_valid = int(np.sum(np.isfinite(scores)))
        effective_k = min(k, n_valid)

        if effective_k <= 0:
            return []

        # argpartition is O(n) on average — much faster than argsort for
        # large item catalogues when k << n_items.
        top_k_unsorted = np.argpartition(scores, -effective_k)[-effective_k:]
        top_k_sorted = top_k_unsorted[np.argsort(scores[top_k_unsorted])[::-1]]

        return [(int(idx), float(scores[idx])) for idx in top_k_sorted]

    # ------------------------------------------------------------------
    # Embedding accessors
    # ------------------------------------------------------------------
    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Return the latent embedding for a user.

        Parameters
        ----------
        user_idx:
            Internal user index.

        Returns
        -------
        np.ndarray
            Shape ``(n_factors,)``, dtype ``float64``.

        Raises
        ------
        ValueError
            If the model is not fitted or ``user_idx`` is out of range.
        """
        if not self._fitted:
            raise ValueError("Model is not fitted.  Call fit() first.")
        n_users = self.user_factors.shape[0]
        if user_idx < 0 or user_idx >= n_users:
            raise ValueError(
                f"user_idx {user_idx} is out of range [0, {n_users})."
            )
        return self.user_factors[user_idx].copy()

    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Return the latent embedding for an item.

        Parameters
        ----------
        item_idx:
            Internal item index.

        Returns
        -------
        np.ndarray
            Shape ``(n_factors,)``, dtype ``float64``.

        Raises
        ------
        ValueError
            If the model is not fitted or ``item_idx`` is out of range.
        """
        if not self._fitted:
            raise ValueError("Model is not fitted.  Call fit() first.")
        n_items = self.item_factors.shape[0]
        if item_idx < 0 or item_idx >= n_items:
            raise ValueError(
                f"item_idx {item_idx} is out of range [0, {n_items})."
            )
        return self.item_factors[item_idx].copy()
