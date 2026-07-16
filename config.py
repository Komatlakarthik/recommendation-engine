"""Hyperparameter configuration for the Dual-Stage Recommendation Engine.

All parameters are tunable. Rationale for defaults is documented inline.
"""

# --- Stage 1: Retrieval (SVD) ---
LATENT_FACTORS: int = 48  # Rank of the low-rank approximation. 32-64 is typical for medium-scale collaborative filtering.
RETRIEVAL_K: int = 100    # Size of the candidate pool passed from Stage 1 to Stage 2.

# --- Stage 2: Ranking (Ensemble Trees) ---
FINAL_TOP_K: int = 10       # Final number of items returned to the user.
N_ESTIMATORS: int = 200     # Number of boosting rounds. Higher = lower bias, risk of overfit.
MAX_DEPTH: int = 5          # Max tree depth. Controls model complexity (bias-variance tradeoff).
LEARNING_RATE: float = 0.1  # Shrinkage rate. Lower values need more estimators but generalize better.

# --- Regularization ---
L2_REGULARIZATION_LAMBDA: float = 0.1  # Ridge-style penalty on latent factors to reduce overfitting on sparse data.

# --- Data ---
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2      # Fraction of interactions held out for evaluation.
MIN_INTERACTIONS: int = 2   # Users/items with fewer interactions are filtered (cold-start handling).

# --- Paths ---
DATA_DIR: str = "data"
INTERACTIONS_FILE: str = "data/interactions.csv"
ITEM_METADATA_FILE: str = "data/item_metadata.csv"
