import os
import unittest
import yaml
from src.config import Config, load_config

class TestConfig(unittest.TestCase):
    def setUp(self):
        self.config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config.yaml')
    
    def test_config_file_exists(self):
        """Test that config.yaml exists"""
        self.assertTrue(os.path.exists(self.config_path), f"config.yaml not found at {self.config_path}")
    
    def test_config_has_required_keys(self):
        """Test that config.yaml has all required top-level keys"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['row_limit', 'event_weights', 'paths', 'split', 
                         'model_hyperparameters', 'trending_weights', 'trending_window_days']
        
        for key in required_keys:
            self.assertIn(key, config, f"Missing required key: {key}")
    
    def test_row_limit_value(self):
        """Test that row_limit is set to 100000"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.assertEqual(config['row_limit'], 100000)
    
    def test_event_weights_values(self):
        """Test that event_weights have correct values"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        expected_weights = {'view': 1, 'addtocart': 3, 'transaction': 5}
        self.assertEqual(config['event_weights'], expected_weights)
    
    def test_trending_weights_values(self):
        """Test that trending_weights have correct values"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        expected_weights = {'view': 1, 'addtocart': 3, 'transaction': 5}
        self.assertEqual(config['trending_weights'], expected_weights)
    
    def test_trending_window_days_value(self):
        """Test that trending_window_days is set to 7"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.assertEqual(config['trending_window_days'], 7)
    
    def test_paths_structure(self):
        """Test that paths have required subdirectories"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_paths = ['raw_data', 'processed', 'models', 'db']
        for path in required_paths:
            self.assertIn(path, config['paths'], f"Missing path: {path}")
    
    def test_split_fractions_sum_to_one(self):
        """Test that split fractions sum to 1.0"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        total = config['split']['train'] + config['split']['val'] + config['split']['test']
        self.assertAlmostEqual(total, 1.0, places=2)
    
    def test_model_hyperparameters_structure(self):
        """Test that model_hyperparameters has required keys"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_params = ['emb_dim', 'lr', 'epochs', 'early_stopping_patience', 
                          'batch_size', 'dropout']
        for param in required_params:
            self.assertIn(param, config['model_hyperparameters'], f"Missing hyperparameter: {param}")

    def test_load_config_and_dataclass(self):
        """Test load_config reads yaml and env, merges correctly, and Config has all required fields."""
        cfg = load_config()
        self.assertIsInstance(cfg, Config)
        self.assertEqual(cfg.row_limit, 100000)
        self.assertIsInstance(cfg.event_weights, dict)
        self.assertIsInstance(cfg.paths, dict)
        self.assertIsInstance(cfg.admin_key, str)


=== FILE: src/datasets/split.py ===
import pandas as pd
import numpy as np

def time_based_split(events_df, train_frac=0.7, val_frac=0.15):
    """
    Time-based 70/15/15 train/validation/test split (no shuffling).
    """
    df_sorted = events_df.sort_values('timestamp').reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    
    train = df_sorted.iloc[:train_end].copy()
    val = df_sorted.iloc[train_end:val_end].copy()
    test = df_sorted.iloc[val_end:].copy()
    
    return train, val, test

def negative_sampling(train_df, num_negatives=4, item_pool=None):
    """
    Training-only negative sampling without future leakage.
    Adds negative rows (weight=0) for training only, using items from item_pool.
    """
    if item_pool is None:
        item_pool = train_df['itemid'].unique()
        
    neg_rows = []
    # To keep things efficient and deterministic, sample num_negatives items for each user interaction
    for row in train_df.itertuples(index=False):
        # row has visitorid, itemid, etc.
        sampled_items = np.random.choice(item_pool, size=min(num_negatives, len(item_pool)), replace=False)
        for neg_item in sampled_items:
            if neg_item != row.itemid:
                new_row = row._asdict() if hasattr(row, '_asdict') else {
                    'timestamp': getattr(row, 'timestamp', None),
                    'visitorid': getattr(row, 'visitorid', None),
                    'event': 'negative',
                    'itemid': neg_item,
                    'transactionid': None,
                    'weight': 0.0,
                    'user_idx': getattr(row, 'user_idx', 0) if 'user_idx' in train_df.columns else 0,
                    'item_idx': 0 # will be mapped if needed, or we just keep itemid
                }
                new_row['weight'] = 0.0
                neg_rows.append(new_row)
                
    if neg_rows:
        neg_df = pd.DataFrame(neg_rows)
        # ensure columns match
        for col in train_df.columns:
            if col not in neg_df.columns:
                neg_df[col] = None
        return pd.concat([train_df, neg_df[train_df.columns]], ignore_index=True)
    return train_df

def overlap_report(train, val, test):
    """
    Prints counts of users/items overlapping across splits using ASCII labels to avoid cp1252 encoding issues.
    """
    train_users = set(train['visitorid'].unique())
    val_users = set(val['visitorid'].unique())
    test_users = set(test['visitorid'].unique())
    
    train_items = set(train['itemid'].unique())
    val_items = set(val['itemid'].unique())
    test_items = set(test['itemid'].unique())
    
    print("=== Overlap Report ===")
    print(f"Train Users: {len(train_users)}, Val Users: {len(val_users)}, Test Users: {len(test_users)}")
    print(f"Train Items: {len(train_items)}, Val Items: {len(val_items)}, Test Items: {len(test_items)}")
    print(f"  Overlap (Train & Val) Users: {len(train_users.intersection(val_users))}")
    print(f"  Overlap (Train & Test) Users: {len(train_users.intersection(test_users))}")
    print(f"  Overlap (Train & Val) Items: {len(train_items.intersection(val_items))}")
    print(f"  Overlap (Train & Test) Items: {len(train_items.intersection(test_items))}")
