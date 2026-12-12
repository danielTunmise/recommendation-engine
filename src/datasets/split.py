"""
Time-based split and negative sampling for recommendation system.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.config import load_config


def time_based_split(
    events_df: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split events DataFrame into train, validation, and test sets based on timestamp.
    
    Args:
        events_df: DataFrame with columns [timestamp, visitorid, event, itemid, transactionid]
        train_frac: Fraction of data for training (default 0.7)
        val_frac: Fraction of data for validation (default 0.15)
    
    Returns:
        Tuple of (train_df, val_df, test_df) DataFrames
    """
    if not (0 < train_frac < 1):
        raise ValueError(f"train_frac must be between 0 and 1, got {train_frac}")
    if not (0 <= val_frac < 1):
        raise ValueError(f"val_frac must be between 0 and 1, got {val_frac}")
    if train_frac + val_frac >= 1:
        raise ValueError(f"train_frac + val_frac must be less than 1, got {train_frac + val_frac}")
    # Load config for split ratios if not using defaults
    config = load_config()
    
    # Sort by timestamp to ensure proper time-based split
    df_sorted = events_df.sort_values('timestamp').reset_index(drop=True)
    
    n_total = len(df_sorted)
    n_train = int(n_total * train_frac)
    n_val = int(n_total * val_frac)
    
    # Split by timestamp order (no shuffling)
    train_df = df_sorted.iloc[:n_train].copy()
    val_df = df_sorted.iloc[n_train:n_train + n_val].copy()
    test_df = df_sorted.iloc[n_train + n_val:].copy()
    
    return train_df, val_df, test_df


def negative_sampling(
    train_df: pd.DataFrame,
    num_negatives: int,
    item_pool: pd.DataFrame
) -> pd.DataFrame:
    """
    Add negative samples to training data.
    
    Args:
        train_df: Training DataFrame with user-item interactions
        num_negatives: Number of negative samples per positive sample
        item_pool: DataFrame containing all items (used to sample negatives)
    
    Returns:
        DataFrame with original positive samples and added negative samples (weight=0)
    """
    if isinstance(num_negatives, bool) or not isinstance(num_negatives, (int, np.integer)) or num_negatives < 0:
        raise ValueError(f"num_negatives must be a non-negative integer, got {num_negatives!r}")

    # Get all unique items from the item pool
    all_items = item_pool['itemid'].unique()
    
    # Create a set of positive (user, item) pairs for quick lookup
    positive_pairs = set(zip(train_df['visitorid'], train_df['itemid']))
    
    # Prepare lists for new rows
    negative_rows = []
    
    # For each positive sample, generate negative samples
    for _, row in train_df.iterrows():
        user_id = row['visitorid']
        
        user_positive_items = set(
            train_df.loc[train_df['visitorid'] == user_id, 'itemid']
        )

        available_negatives = [
            item for item in all_items if item not in user_positive_items
        ]

        if len(available_negatives) < num_negatives:
            raise ValueError(f"Not enough negative items for user {user_id}")

        neg_items = np.random.choice(
            available_negatives,
            size=num_negatives,
            replace=False
        ).tolist()
        
        # Create negative sample rows
        for neg_item in neg_items:
            negative_row = row.copy()
            negative_row['itemid'] = neg_item
            negative_row['weight'] = 0  # Negative samples have weight 0
            negative_rows.append(negative_row)
    
    # Combine original positive samples with negative samples
    # Ensure weight column exists
    if 'weight' not in train_df.columns:
        train_df = train_df.copy()
        train_df['weight'] = 1  # Positive samples have weight 1
    
    # Create DataFrame from negative rows
    negative_df = pd.DataFrame(negative_rows)
    
    # Concatenate positive and negative samples
    result_df = pd.concat([train_df, negative_df], ignore_index=True)
    
    return result_df


def overlap_report(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame
) -> None:
    """
    Print report of user and item overlap across train, validation, and test sets.
    
    Args:
        train: Training DataFrame
        val: Validation DataFrame
        test: Test DataFrame
    """
    # Get unique users and items in each split
    train_users = set(train['visitorid'].unique())
    val_users = set(val['visitorid'].unique())
    test_users = set(test['visitorid'].unique())
    
    train_items = set(train['itemid'].unique())
    val_items = set(val['itemid'].unique())
    test_items = set(test['itemid'].unique())
    
    # Calculate overlaps
    user_overlap_train_val = len(train_users & val_users)
    user_overlap_train_test = len(train_users & test_users)
    user_overlap_val_test = len(val_users & test_users)
    user_overlap_all = len(train_users & val_users & test_users)
    
    item_overlap_train_val = len(train_items & val_items)
    item_overlap_train_test = len(train_items & test_items)
    item_overlap_val_test = len(val_items & test_items)
    item_overlap_all = len(train_items & val_items & test_items)
    
    # Print report
    print("=" * 60)
    print("OVERLAP REPORT")
    print("=" * 60)
    print(f"\nTotal samples:")
    print(f"  Train: {len(train)}")
    print(f"  Validation: {len(val)}")
    print(f"  Test: {len(test)}")
    
    print(f"\nUnique users:")
    print(f"  Train: {len(train_users)}")
    print(f"  Validation: {len(val_users)}")
    print(f"  Test: {len(test_users)}")
    print(f"  Overlap (Train ∩ Val): {user_overlap_train_val}")
    print(f"  Overlap (Train ∩ Test): {user_overlap_train_test}")
    print(f"  Overlap (Val ∩ Test): {user_overlap_val_test}")
    print(f"  Overlap (Train ∩ Val ∩ Test): {user_overlap_all}")
    
    print(f"\nUnique items:")
    print(f"  Train: {len(train_items)}")
    print(f"  Validation: {len(val_items)}")
    print(f"  Test: {len(test_items)}")
    print(f"  Overlap (Train ∩ Val): {item_overlap_train_val}")
    print(f"  Overlap (Train ∩ Test): {item_overlap_train_test}")
    print(f"  Overlap (Val ∩ Test): {item_overlap_val_test}")
    print(f"  Overlap (Train ∩ Val ∩ Test): {item_overlap_all}")
    print("=" * 60)


# For testing
if __name__ == "__main__":
    # Create sample data for testing
    np.random.seed(42)
    n_samples = 1000
    
    timestamps = pd.date_range('2023-01-01', periods=n_samples, freq='h')
    visitorids = np.random.randint(1, 100, n_samples)
    itemids = np.random.randint(1, 50, n_samples)
    events = np.random.choice(['view', 'addtocart', 'transaction'], n_samples)
    transactionids = [None] * n_samples
    transactionids[::10] = [f'txn_{i}' for i in range(n_samples // 10)]
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'visitorid': visitorids,
        'event': events,
        'itemid': itemids,
        'transactionid': transactionids
    })
    
    # Test time-based split
    train, val, test = time_based_split(df)
    print(f"Train size: {len(train)}")
    print(f"Val size: {len(val)}")
    print(f"Test size: {len(test)}")
    
    # Test overlap report
    overlap_report(train, val, test)
    
    # Test negative sampling
    item_pool = pd.DataFrame({'itemid': range(1, 51)})
    train_neg = negative_sampling(train, num_negatives=3, item_pool=item_pool)
    print(f"\nAfter negative sampling:")
    print(f"Original train size: {len(train)}")
    print(f"After negative sampling: {len(train_neg)}")
    print(f"Negative samples added: {len(train_neg) - len(train)}")
