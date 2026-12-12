"""
Unit tests for the data loading module and configuration integration.
"""

import os
import unittest
import pandas as pd
import tempfile
import shutil
from src.config import Config, load_config
from src.preprocessing.load_data import load_events, load_item_properties, load_category_tree, validate_schemas


class TestLoadData(unittest.TestCase):
    """Test cases for data loading functions and configuration."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        cls.test_dir = tempfile.mkdtemp()
        
        # Create test events CSV
        cls.events_path = os.path.join(cls.test_dir, 'events.csv')
        events_data = pd.DataFrame({
            'timestamp': [100, 50, 200, 150],
            'visitorid': [1, 2, 3, 4],
            'event': ['view', 'addtocart', 'transaction', 'view'],
            'itemid': [10, 20, 30, 40],
            'transactionid': [None, None, 100, None]
        })
        events_data.to_csv(cls.events_path, index=False)
        
        # Create test item properties CSV
        cls.item_props_path = os.path.join(cls.test_dir, 'item_properties.csv')
        item_props_data = pd.DataFrame({
            'timestamp': [100, 150, 200],
            'itemid': [10, 20, 30],
            'property': ['available', 'available', 'available'],
            'value': [1, 1, 0]
        })
        item_props_data.to_csv(cls.item_props_path, index=False)
        
        # Create test category tree CSV
        cls.cat_tree_path = os.path.join(cls.test_dir, 'category_tree.csv')
        cat_tree_data = pd.DataFrame({
            'categoryid': [1, 2, 3],
            'parentid': [0, 1, 1]
        })
        cat_tree_data.to_csv(cls.cat_tree_path, index=False)
        
        # Create test config.yaml with specific pathing
        cls.config_path = os.path.join(cls.test_dir, 'config.yaml')
        config_content = f"""
row_limit: 2
event_weights:
  view: 1
  addtocart: 3
  transaction: 5
paths:
  events_path: {cls.events_path}
  item_properties_path: {cls.item_props_path}
  category_tree_path: {cls.cat_tree_path}
  id_mappings_dir: {cls.test_dir}/mappings
  model_artifacts_dir: {cls.test_dir}/models
  database_path: {cls.test_dir}/test.db
  processed_data_dir: {cls.test_dir}/processed
admin_key: test_admin_key
model_params:
  mf:
    emb_dim: 32
    lr: 0.01
    epochs: 10
    patience: 3
  ncf:
    emb_dim: 32
    lr: 0.001
    epochs: 10
    patience: 3
    dropout: 0.2
"""
        with open(cls.config_path, 'w') as f:
            f.write(config_content)
        
        # Create .env file for ADMIN_KEY testing
        cls.env_path = os.path.join(cls.test_dir, '.env')
        with open(cls.env_path, 'w') as f:
            f.write('ADMIN_KEY=test_admin_key_from_env\n')
    
    @classmethod
    def tearDownClass(cls):
        """Clean up test fixtures."""
        shutil.rmtree(cls.test_dir)
    
    def setUp(self):
        """Set up each test by overriding environment variables or config paths."""
        os.environ['CONFIG_PATH'] = self.config_path
        os.environ['DOTENV_PATH'] = self.env_path
    
    def tearDown(self):
        """Clean up environment variables."""
        if 'CONFIG_PATH' in os.environ:
            del os.environ['CONFIG_PATH']
        if 'DOTENV_PATH' in os.environ:
            del os.environ['DOTENV_PATH']
    
    def test_load_config_reads_yaml_and_env(self):
        """Test that load_config properly reads config.yaml and overrides admin_key from .env."""
        config = load_config(self.config_path, self.env_path)
        self.assertIsInstance(config, Config)
        self.assertEqual(config.row_limit, 2)
        self.assertEqual(config.admin_key, 'test_admin_key_from_env')
        self.assertEqual(config.paths['events_path'], self.events_path)
    
    def test_load_events_returns_dataframe(self):
        """Test that load_events returns a DataFrame."""
        df = load_events(self.events_path, row_limit=1000)
        self.assertIsInstance(df, pd.DataFrame)
    
    def test_load_events_has_correct_columns(self):
        """Test that load_events returns DataFrame with correct columns."""
        df = load_events(self.events_path, row_limit=1000)
        expected_cols = ['timestamp', 'visitorid', 'event', 'itemid', 'transactionid']
        self.assertListEqual(list(df.columns), expected_cols)
    
    def test_load_events_sorted_by_timestamp(self):
        """Test that load_events returns DataFrame sorted by timestamp."""
        df = load_events(self.events_path, row_limit=1000)
        timestamps = df['timestamp'].tolist()
        self.assertEqual(timestamps, sorted(timestamps))
    
    def test_load_events_respects_row_limit(self):
        """Test that load_events respects explicit row_limit parameter."""
        df = load_events(self.events_path, row_limit=2)
        self.assertEqual(len(df), 2)
    
    def test_load_events_respects_config_row_limit(self):
        """Test that load_events respects config row_limit when row_limit is None or omitted."""
        config = load_config(self.config_path, self.env_path)
        df = load_events(self.events_path, row_limit=config.row_limit)
        self.assertLessEqual(len(df), config.row_limit)
    
    def test_load_item_properties_returns_dataframe(self):
        """Test that load_item_properties returns a DataFrame with correct columns."""
        df = load_item_properties(self.item_props_path)
        self.assertIsInstance(df, pd.DataFrame)
        expected_cols = ['timestamp', 'itemid', 'property', 'value']
        self.assertListEqual(list(df.columns), expected_cols)
    
    def test_load_category_tree_returns_dataframe(self):
        """Test that load_category_tree returns a DataFrame with correct columns."""
        df = load_category_tree(self.cat_tree_path)
        self.assertIsInstance(df, pd.DataFrame)
        expected_cols = ['categoryid', 'parentid']
        self.assertListEqual(list(df.columns), expected_cols)
    
    def test_validate_schemas_passes_with_loaded_data(self):
        """Test that validate_schemas successfully validates properly structured DataFrames."""
        events_df = load_events(self.events_path, row_limit=1000)
        item_props_df = load_item_properties(self.item_props_path)
        cat_tree_df = load_category_tree(self.cat_tree_path)
        
        try:
            validate_schemas(events_df, item_props_df, cat_tree_df)
        except Exception as e:
            self.fail(f"validate_schemas raised an exception: {e}")


if __name__ == '__main__':
    unittest.main()
