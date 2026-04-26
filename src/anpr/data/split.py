"""Stratified random splitting of a DataFrame into train / val / test."""

from __future__ import annotations

import pandas as pd


def split_dataframe(
    df: pd.DataFrame,
    train_split: float,
    val_split: float,
    test_split: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Shuffle *df* and partition it according to the given ratios."""
    total = train_split + val_split + test_split
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train_split + val_split + test_split must equal 1.0")

    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    count = len(shuffled)
    n_train = int(count * train_split)
    n_val = int(count * val_split)

    part_train = shuffled.iloc[:n_train].copy()
    part_val = shuffled.iloc[n_train : n_train + n_val].copy()
    part_test = shuffled.iloc[n_train + n_val :].copy()

    return part_train, part_val, part_test
