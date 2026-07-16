"""Generate realistic synthetic interaction and item-metadata datasets.

Run standalone::

    python tests/build_mock_data.py

The script writes two CSV files under ``data/``:

*   ``interactions.csv``  — (user_id, item_id, rating, timestamp, device_type)
*   ``item_metadata.csv`` — (item_id, price, category)

Characteristics of the generated data:

*   500 users across three demographic segments (power / casual / new).
*   1 000 items spanning 8 product categories.
*   Ratings follow a positive-skewed distribution (mean ≈ 3.5).
*   Each user has 1–3 *preferred* categories, creating realistic clustering.
*   Device-type proportions mirror real e-commerce traffic
    (mobile 55 %, desktop 30 %, tablet 15 %).
*   Total interactions: 10 000 – 15 000.
*   Fully reproducible via ``RANDOM_SEED = 42``.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
N_USERS: int = 500
N_ITEMS: int = 1_000

CATEGORIES: list[str] = [
    "electronics",
    "clothing",
    "books",
    "home",
    "sports",
    "food",
    "beauty",
    "toys",
]

# Demographic segment → (fraction_of_users, min_interactions, max_interactions)
SEGMENTS: dict[str, tuple[float, int, int]] = {
    "power_user": (0.10, 50, 200),
    "casual": (0.60, 10, 50),
    "new_user": (0.30, 2, 15),
}

# Device-type probabilities
DEVICE_PROBS: dict[str, float] = {
    "mobile": 0.55,
    "desktop": 0.30,
    "tablet": 0.15,
}

# Price range for items
PRICE_MIN: float = 5.0
PRICE_MAX: float = 500.0

# Timestamp window (last 365 days from a fixed anchor)
ANCHOR_TS = datetime(2026, 7, 15, tzinfo=timezone.utc)
WINDOW_DAYS: int = 365

DATA_DIR: str = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
)


# ---------------------------------------------------------------------------
# Item metadata generation
# ---------------------------------------------------------------------------


def generate_item_metadata(rng: np.random.Generator) -> pd.DataFrame:
    """Create item catalogue with id, price, and category.

    Parameters
    ----------
    rng:
        NumPy random generator for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: ``item_id``, ``price``, ``category``.
    """
    item_ids = np.arange(1, N_ITEMS + 1)
    categories = rng.choice(CATEGORIES, size=N_ITEMS)
    # Log-uniform prices so cheap items are more common
    log_prices = rng.uniform(np.log(PRICE_MIN), np.log(PRICE_MAX), size=N_ITEMS)
    prices = np.round(np.exp(log_prices), 2)

    return pd.DataFrame(
        {"item_id": item_ids, "price": prices, "category": categories}
    )


# ---------------------------------------------------------------------------
# Interaction generation
# ---------------------------------------------------------------------------


def _rating_sample(rng: np.random.Generator, size: int) -> np.ndarray:
    """Sample ratings with a positive-skewed distribution (mean ≈ 3.5).

    Uses a clipped normal distribution centred at 3.6 with σ = 1.1 so that
    the bulk of mass is between 2 and 5, discretised to integers 1–5.

    Parameters
    ----------
    rng:
        NumPy random generator.
    size:
        Number of ratings to draw.

    Returns
    -------
    np.ndarray
        Integer ratings in [1, 5].
    """
    raw = rng.normal(loc=3.6, scale=1.1, size=size)
    clipped = np.clip(raw, 1.0, 5.0)
    return np.round(clipped).astype(int)


def _random_timestamps(
    rng: np.random.Generator, size: int
) -> list[str]:
    """Generate ISO-8601 timestamps uniformly distributed over the past year.

    Parameters
    ----------
    rng:
        NumPy random generator.
    size:
        Number of timestamps.

    Returns
    -------
    list[str]
        ISO-format timestamp strings.
    """
    offsets = rng.uniform(0, WINDOW_DAYS * 86_400, size=size)
    base = ANCHOR_TS - timedelta(days=WINDOW_DAYS)
    return [
        (base + timedelta(seconds=float(s))).strftime("%Y-%m-%dT%H:%M:%S")
        for s in offsets
    ]


def generate_interactions(
    item_meta: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate user–item interactions with realistic clustering.

    Each user is assigned 1–3 *preferred* categories.  70 % of their
    interactions come from items in those categories; the remaining 30 %
    are uniformly sampled from the full catalogue.  This mirrors real
    purchase behaviour where users cluster around a few interests.

    Parameters
    ----------
    item_meta:
        Item metadata DataFrame (must contain ``item_id`` and ``category``).
    rng:
        NumPy random generator.

    Returns
    -------
    pd.DataFrame
        Columns: ``user_id``, ``item_id``, ``rating``, ``timestamp``,
        ``device_type``.
    """
    # Pre-index items by category for fast sampling
    cat_to_items: dict[str, np.ndarray] = {
        cat: item_meta.loc[item_meta["category"] == cat, "item_id"].values
        for cat in CATEGORIES
    }
    all_item_ids = item_meta["item_id"].values

    device_types = list(DEVICE_PROBS.keys())
    device_probs = np.array(list(DEVICE_PROBS.values()))

    records: list[dict] = []
    user_id = 0

    for segment, (frac, lo, hi) in SEGMENTS.items():
        n_segment_users = int(N_USERS * frac)
        for _ in range(n_segment_users):
            user_id += 1
            n_interactions = rng.integers(lo, hi + 1)

            # Assign 1–3 preferred categories
            n_pref = rng.integers(1, 4)
            preferred = rng.choice(CATEGORIES, size=n_pref, replace=False)
            pref_items = np.concatenate(
                [cat_to_items[c] for c in preferred]
            )

            # 70 % from preferred categories, 30 % from full catalogue
            n_pref_interactions = int(n_interactions * 0.7)
            n_explore = n_interactions - n_pref_interactions

            chosen_pref = rng.choice(
                pref_items, size=n_pref_interactions, replace=True
            )
            chosen_explore = rng.choice(
                all_item_ids, size=n_explore, replace=True
            )
            chosen_items = np.concatenate([chosen_pref, chosen_explore])

            ratings = _rating_sample(rng, n_interactions)
            timestamps = _random_timestamps(rng, n_interactions)
            devices = rng.choice(
                device_types, size=n_interactions, p=device_probs
            )

            for idx in range(n_interactions):
                records.append(
                    {
                        "user_id": user_id,
                        "item_id": int(chosen_items[idx]),
                        "rating": int(ratings[idx]),
                        "timestamp": timestamps[idx],
                        "device_type": devices[idx],
                    }
                )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


def print_summary(interactions: pd.DataFrame, items: pd.DataFrame) -> None:
    """Print a human-readable summary of the generated data.

    Parameters
    ----------
    interactions:
        Interaction DataFrame.
    items:
        Item-metadata DataFrame.
    """
    n_users = interactions["user_id"].nunique()
    n_items_used = interactions["item_id"].nunique()
    n_interactions = len(interactions)
    density = n_interactions / (n_users * len(items)) * 100

    print("\n" + "=" * 56)
    print("  Synthetic Data Generation — Summary")
    print("=" * 56)
    print(f"  Users:               {n_users:>8,}")
    print(f"  Items (catalogue):   {len(items):>8,}")
    print(f"  Items (interacted):  {n_items_used:>8,}")
    print(f"  Interactions:        {n_interactions:>8,}")
    print(f"  Density:             {density:>7.3f}%")
    print("-" * 56)
    print("  Rating distribution:")
    dist = interactions["rating"].value_counts().sort_index()
    for rating, count in dist.items():
        pct = count / n_interactions * 100
        bar = "█" * int(pct)
        print(f"    {rating}★  {count:>6,}  ({pct:5.1f}%)  {bar}")
    print("-" * 56)
    print("  Device breakdown:")
    for device, count in interactions["device_type"].value_counts().items():
        pct = count / n_interactions * 100
        print(f"    {device:<8s}  {count:>6,}  ({pct:5.1f}%)")
    print("-" * 56)
    print("  Category breakdown:")
    merged = interactions.merge(items[["item_id", "category"]], on="item_id")
    for cat, count in merged["category"].value_counts().items():
        pct = count / n_interactions * 100
        print(f"    {cat:<12s}  {count:>6,}  ({pct:5.1f}%)")
    print("=" * 56 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point: generate data, save CSVs, print summary."""
    rng = np.random.default_rng(RANDOM_SEED)

    # Generate
    item_meta = generate_item_metadata(rng)
    interactions = generate_interactions(item_meta, rng)

    # Shuffle interactions so train/test splits are unbiased
    interactions = interactions.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(
        drop=True
    )

    # Ensure output directory exists
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

    interactions_path = os.path.join(DATA_DIR, "interactions.csv")
    metadata_path = os.path.join(DATA_DIR, "item_metadata.csv")

    interactions.to_csv(interactions_path, index=False)
    item_meta.to_csv(metadata_path, index=False)

    print(f"Saved: {interactions_path}")
    print(f"Saved: {metadata_path}")

    print_summary(interactions, item_meta)


if __name__ == "__main__":
    main()
