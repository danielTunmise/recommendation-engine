"""
Data loading module for loading CSV files and validating schemas.
"""

import pandas as pd
from typing import Tuple
from src.config import load_config


def load_events(path: str, row_limit: int = None) -> pd.DataFrame:
    """
    Load events CSV file with configurable row limit.
    
    Args:
        path: Path to the events CSV file
        row_limit: Maximum number of rows to load (from config if not provided)
    
    Returns:
        DataFrame with columns [timestamp, visitorid, event, itemid, transactionid],
        sorted by timestamp
    """
    if row_limit is None:
        config = load_config()
        row_limit = config.row_limit
    
    df = pd.read_csv(path, nrows=row_limit)
    
    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    return df


def load_item_properties(path: str) -> pd.DataFrame:
    """
    Load item properties CSV file.
    
    Args:
        path: Path to the item properties CSV file
    
    Returns:
        DataFrame with columns [timestamp, itemid, property, value]
    """
    df = pd.read_csv(path)
    return df


def load_category_tree(path: str) -> pd.DataFrame:
    """
    Load category tree CSV file.
    
    Args:
        path: Path to the category tree CSV file
    
    Returns:
        DataFrame with columns [categoryid, parentid]
    """
    df = pd.read_csv(path)
    return df


def validate_schemas() -> None:
    """
    Validate that all CSV files have correct column names and dtypes.
    
    Raises:
        ValueError: If any schema validation fails
    """
    config = load_config()
    
    # Validate events schema
    events_df = load_events(config.events_path, row_limit=1000)
    expected_events_cols = ['timestamp', 'visitorid', 'event', 'itemid', 'transactionid']
    if list(events_df.columns) != expected_events_cols:
        raise ValueError(f"Events schema mismatch. Expected {expected_events_cols}, got {list(events_df.columns)}")
    
    # Validate item properties schema
    item_props_df = load_item_properties(config.item_properties_path)
    expected_item_props_cols = ['timestamp', 'itemid', 'property', 'value']
    if list(item_props_df.columns) != expected_item_props_cols:
        raise ValueError(f"Item properties schema mismatch. Expected {expected_item_props_cols}, got {list(item_props_df.columns)}")
    
    # Validate category tree schema
    cat_tree_df = load_category_tree(config.category_tree_path)
    expected_cat_tree_cols = ['categoryid', 'parentid']
    if list(cat_tree_df.columns) != expected_cat_tree_cols:
        raise ValueError(f"Category tree schema mismatch. Expected {expected_cat_tree_cols}, got {list(cat_tree_df.columns)}")
    
    # Validate dtypes for events
    if not pd.api.types.is_numeric_dtype(events_df['timestamp']):
        raise ValueError("Events timestamp column must be numeric")
    if not pd.api.types.is_numeric_dtype(events_df['visitorid']):
        raise ValueError("Events visitorid column must be numeric")
    if not pd.api.types.is_numeric_dtype(events_df['itemid']):
        raise ValueError("Events itemid column must be numeric")
    
    # Validate dtypes for item properties
    if not pd.api.types.is_numeric_dtype(item_props_df['timestamp']):
        raise ValueError("Item properties timestamp column must be numeric")
    if not pd.api.types.is_numeric_dtype(item_props_df['itemid']):
        raise ValueError("Item properties itemid column must be numeric")
    
    # Validate dtypes for category tree
    if not pd.api.types.is_numeric_dtype(cat_tree_df['categoryid']):
        raise ValueError("Category tree categoryid column must be numeric")
    if not pd.api.types.is_numeric_dtype(cat_tree_df['parentid']):
        raise ValueError("Category tree parentid column must be numeric")
    
    print("Schema validation passed successfully.")
