"""
Cleaning and encoding module for preprocessing events data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict
import os

from src.config import load_config


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean events DataFrame by removing invalid and duplicate rows,
    and converting timestamps.
    
    Args:
        df: DataFrame with columns [timestamp, visitorid, event, itemid, transactionid]
    
    Returns:
        Cleaned DataFrame with timestamp as datetime
    """
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Remove rows with missing visitorid or itemid
    df = df.dropna(subset=['visitorid', 'itemid'])
    
    # Remove duplicate rows based on (timestamp, visitorid, itemid, event)
    df = df.drop_duplicates(subset=['timestamp', 'visitorid', 'itemid', 'event'])
    
    # Convert timestamp to datetime (timestamps are in milliseconds)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    
    return df


def encode_ids(events_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Encode visitorid and itemid into dense integer indices.
    
    Args:
        events_df: Cleaned events DataFrame
    
    Returns:
        Tuple of (events_df with user_idx and item_idx columns, 
                  user_mapping DataFrame, 
                  item_mapping DataFrame)
    """
    # Create dense mappings for visitorid (users)
    unique_visitors = events_df['visitorid'].unique()
    visitor_to_idx = {vid: idx for idx, vid in enumerate(sorted(unique_visitors))}
    
    # Create dense mappings for itemid
    unique_items = events_df['itemid'].unique()
    item_to_idx = {iid: idx for idx, iid in enumerate(sorted(unique_items))}
    
    # Add encoded columns to events DataFrame
    events_df = events_df.copy()
    events_df['user_idx'] = events_df['visitorid'].map(visitor_to_idx)
    events_df['item_idx'] = events_df['itemid'].map(item_to_idx)
    
    # Create mapping DataFrames
    user_mapping = pd.DataFrame({
        'original_id': list(visitor_to_idx.keys()),
        'encoded_id': list(visitor_to_idx.values())
    })
    
    item_mapping = pd.DataFrame({
        'original_id': list(item_to_idx.keys()),
        'encoded_id': list(item_to_idx.values())
    })
    
    return events_df, user_mapping, item_mapping


def save_mappings(mappings: Dict[str, pd.DataFrame], path: str) -> None:
    """
    Save ID mappings to Parquet files.
    
    Args:
        mappings: Dictionary with 'user_mapping' and 'item_mapping' DataFrames
        path: Directory path to save the mappings
    """
    os.makedirs(path, exist_ok=True)
    
    if 'user_mapping' in mappings:
        user_mapping = mappings['user_mapping']
        user_mapping.to_parquet(os.path.join(path, 'user_mapping.parquet'), index=False)
    
    if 'item_mapping' in mappings:
        item_mapping = mappings['item_mapping']
        item_mapping.to_parquet(os.path.join(path, 'item_mapping.parquet'), index=False)


def apply_event_weights(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply event weights from config to events DataFrame.
    
    Args:
        events_df: Events DataFrame with 'event' column
    
    Returns:
        DataFrame with 'weight' column added
    """
    config = load_config()
    
    # Map event types to weights
    event_weights = {
        'view': config.event_weights.get('view', 1),
        'addtocart': config.event_weights.get('addtocart', 3),
        'transaction': config.event_weights.get('transaction', 5)
    }
    
    events_df = events_df.copy()
    events_df['weight'] = events_df['event'].map(event_weights).fillna(0)
    
    return events_df


def process_events(events_df: pd.DataFrame, mappings_path: str) -> pd.DataFrame:
    """
    Full processing pipeline: clean, encode, apply weights, and save mappings.
    
    Args:
        events_df: Raw events DataFrame
        mappings_path: Path to save ID mappings
    
    Returns:
        Fully processed events DataFrame
    """
    # Clean events
    events_df = clean_events(events_df)
    
    # Encode IDs
    events_df, user_mapping, item_mapping = encode_ids(events_df)
    
    # Apply event weights
    events_df = apply_event_weights(events_df)
    
    # Save mappings
    mappings = {
        'user_mapping': user_mapping,
        'item_mapping': item_mapping
    }
    save_mappings(mappings, mappings_path)
    
    return events_df
