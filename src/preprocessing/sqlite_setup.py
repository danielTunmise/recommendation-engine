import sqlite3
import pandas as pd
from pathlib import Path
from typing import Dict, Any
from datetime import datetime


def init_db(db_path: str) -> None:
    """
    Initialize SQLite database with required tables.
    
    Creates tables: events, item_property_history, category_tree, 
    id_mappings, evaluation_results, model_artifacts with appropriate indexes.
    
    Args:
        db_path: Path to the SQLite database file
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    
    # Create events table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS events (
            timestamp_ms INTEGER NOT NULL,
            visitorid INTEGER NOT NULL,
            itemid INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            transactionid TEXT,
            PRIMARY KEY (timestamp_ms, visitorid, itemid, event_type)
        )
    ''')
    
    # Create indexes for events table
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_visitorid ON events(visitorid)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_itemid ON events(itemid)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp_ms)')
    
    # Create item_property_history table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS item_property_history (
            timestamp_ms INTEGER NOT NULL,
            itemid INTEGER NOT NULL,
            property TEXT NOT NULL,
            value TEXT NOT NULL,
            PRIMARY KEY (timestamp_ms, itemid, property)
        )
    ''')
    
    # Create indexes for item_property_history table
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_item_prop_itemid ON item_property_history(itemid)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_item_prop_property ON item_property_history(property)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_item_prop_timestamp ON item_property_history(timestamp_ms)')
    
    # Create category_tree table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS category_tree (
            categoryid INTEGER NOT NULL PRIMARY KEY,
            parentid INTEGER
        )
    ''')
    
    # Create id_mappings table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS id_mappings (
            entity_type TEXT NOT NULL,
            original_id TEXT NOT NULL,
            encoded_id INTEGER NOT NULL,
            PRIMARY KEY (entity_type, original_id)
        )
    ''')
    
    # Create evaluation_results table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS evaluation_results (
            model_name TEXT NOT NULL,
            metric TEXT NOT NULL,
            k INTEGER NOT NULL,
            value REAL NOT NULL,
            dataset_split TEXT NOT NULL,
            PRIMARY KEY (model_name, metric, k, dataset_split)
        )
    ''')
    
    # Create model_artifacts table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_artifacts (
            name TEXT NOT NULL PRIMARY KEY,
            path TEXT NOT NULL,
            trained_at TEXT NOT NULL
        )
    ''')
    
    conn.commit()
    conn.close()


def import_processed_data(
    db_path: str,
    events_df: pd.DataFrame,
    item_props_df: pd.DataFrame,
    cat_tree_df: pd.DataFrame,
    mappings: Dict[str, pd.DataFrame]
) -> None:
    """
    Import processed data into SQLite database.
    
    Bulk-inserts events, item_property_history, category_tree, and id_mappings
    using parameterized queries.
    
    Args:
        db_path: Path to the SQLite database file
        events_df: Processed events DataFrame with columns [timestamp_ms, visitorid, itemid, event_type, transactionid]
        item_props_df: Item properties DataFrame with columns [timestamp_ms, itemid, property, value]
        cat_tree_df: Category tree DataFrame with columns [categoryid, parentid]
        mappings: Dictionary with 'user_mapping' and 'item_mapping' DataFrames
    """
    db_path = Path(db_path)
    
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found at {db_path}. Run init_db first.")
    
    conn = sqlite3.connect(str(db_path))
    
    # Import events
    if not events_df.empty:
        events_df.to_sql('events', conn, if_exists='append', index=False, method='multi')
    
    # Import item_property_history
    if not item_props_df.empty:
        item_props_df.to_sql('item_property_history', conn, if_exists='append', index=False, method='multi')
    
    # Import category_tree
    if not cat_tree_df.empty:
        cat_tree_df.to_sql('category_tree', conn, if_exists='append', index=False, method='multi')
    
    # Import id_mappings
    if 'user_mapping' in mappings and not mappings['user_mapping'].empty:
        user_mapping = mappings['user_mapping'].copy()
        user_mapping['entity_type'] = 'user'
        user_mapping = user_mapping.rename(columns={'original_id': 'original_id', 'encoded_id': 'encoded_id'})
        user_mapping[['entity_type', 'original_id', 'encoded_id']].to_sql(
            'id_mappings', conn, if_exists='append', index=False, method='multi'
        )
    
    if 'item_mapping' in mappings and not mappings['item_mapping'].empty:
        item_mapping = mappings['item_mapping'].copy()
        item_mapping['entity_type'] = 'item'
        item_mapping = item_mapping.rename(columns={'original_id': 'original_id', 'encoded_id': 'encoded_id'})
        item_mapping[['entity_type', 'original_id', 'encoded_id']].to_sql(
            'id_mappings', conn, if_exists='append', index=False, method='multi'
        )
    
    conn.commit()
    conn.close()
