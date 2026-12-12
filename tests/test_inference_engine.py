import os
import tempfile
import unittest
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import numpy as np
import sqlite3

from src.inference.engine import InferenceEngine
from src.config import Config


class TestInferenceEngine(unittest.TestCase):
    """Tests for InferenceEngine class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.models_dir = os.path.join(self.temp_dir, 'models')
        self.mappings_dir = os.path.join(self.temp_dir, 'output')
        self.db_path = os.path.join(self.temp_dir, 'test.db')
        
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.mappings_dir, exist_ok=True)
        
        # Create test ID mappings
        self.user_mapping = pd.DataFrame({
            'original_id': [1, 2, 3, 4, 5],
            'encoded_id': [0, 1, 2, 3, 4]
        })
        self.item_mapping = pd.DataFrame({
            'original_id': [100, 101, 102, 103, 104],
            'encoded_id': [0, 1, 2, 3, 4]
        })
        
        self.user_mapping.to_parquet(os.path.join(self.mappings_dir, 'user_mapping.parquet'))
        self.item_mapping.to_parquet(os.path.join(self.mappings_dir, 'item_mapping.parquet'))
        
        # Create test database
        self._create_test_db()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def _create_test_db(self):
        """Create a test database with required tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS events (
                timestamp_ms INTEGER,
                visitorid INTEGER,
                itemid INTEGER,
                event_type TEXT,
                transactionid TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS item_property_history (
                timestamp_ms INTEGER,
                itemid INTEGER,
                property TEXT,
                value TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS evaluation_results (
                model_name TEXT,
                metric TEXT,
                k INTEGER,
                value REAL,
                dataset_split TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_artifacts (
                name TEXT,
                path TEXT,
                trained_at TEXT
            )
        ''')
        
        # Insert test data
        cursor.executemany(
            'INSERT INTO events VALUES (?, ?, ?, ?, ?)',
            [
                (1000000, 1, 100, 'view', None),
                (1000001, 1, 101, 'view', None),
                (1000002, 2, 100, 'transaction', 't1'),
            ]
        )
        
        cursor.executemany(
            'INSERT INTO item_property_history VALUES (?, ?, ?, ?)',
            [
                (2000000, 100, 'available', '1'),
                (2000000, 100, 'categoryid', '10'),
                (2000000, 101, 'available', '1'),
                (2000000, 101, 'categoryid', '11'),
                (2000000, 102, 'available', '0'),
            ]
        )
        
        cursor.executemany(
            'INSERT INTO evaluation_results VALUES (?, ?, ?, ?, ?)',
            [
                ('hybrid', 'ndcg@10', 10, 0.75, 'test'),
                ('mf', 'precision@10', 10, 0.65, 'test'),
            ]
        )
        
        conn.commit()
        conn.close()
    
    def test_load_artifacts_initializes_paths(self):
        """Test that load_artifacts sets the correct paths."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        self.assertEqual(engine.models_dir, self.models_dir)
        self.assertEqual(engine.mappings_dir, self.mappings_dir)
        self.assertEqual(engine.db_path, self.db_path)
    
    def test_load_artifacts_loads_mappings(self):
        """Test that load_artifacts loads ID mappings correctly."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        self.assertIsNotNone(engine.user_mapping)
        self.assertIsNotNone(engine.item_mapping)
        self.assertEqual(len(engine.user_mapping), 5)
        self.assertEqual(len(engine.item_mapping), 5)
    
    def test_load_artifacts_loads_availability(self):
        """Test that load_artifacts loads latest availability from database."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        self.assertIn(100, engine.latest_availability)
        self.assertIn(101, engine.latest_availability)
        self.assertIn(102, engine.latest_availability)
        self.assertEqual(engine.latest_availability[100], 1)
        self.assertEqual(engine.latest_availability[102], 0)
    
    def test_load_artifacts_loads_item_categories(self):
        """Test that load_artifacts loads item categories from database."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        self.assertIn(100, engine.item_categories)
        self.assertIn(101, engine.item_categories)
        self.assertEqual(engine.item_categories[100], '10')
        self.assertEqual(engine.item_categories[101], '11')
    
    def test_get_available_items(self):
        """Test getting list of available items."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        available = engine._get_available_items()
        self.assertIn(100, available)
        self.assertIn(101, available)
        self.assertNotIn(102, available)
    
    def test_get_encoded_user_idx(self):
        """Test encoding user_id to index."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        idx = engine._get_encoded_user_idx(1)
        self.assertEqual(idx, 0)
        
        idx = engine._get_encoded_user_idx(2)
        self.assertEqual(idx, 1)
        
        idx = engine._get_encoded_user_idx(999)
        self.assertIsNone(idx)
    
    def test_get_encoded_item_idx(self):
        """Test encoding item_id to index."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        idx = engine._get_encoded_item_idx(100)
        self.assertEqual(idx, 0)
        
        idx = engine._get_encoded_item_idx(101)
        self.assertEqual(idx, 1)
        
        idx = engine._get_encoded_item_idx(999)
        self.assertIsNone(idx)
    
    def test_recommend_for_user_unknown_user(self):
        """Test recommendation for unknown user returns empty list."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        results = engine.recommend_for_user(999, k=5)
        self.assertEqual(results, [])
    
    def test_recommend_trending(self):
        """Test getting trending recommendations."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        results = engine.recommend_trending(k=5, days=7)
        self.assertIsInstance(results, list)
    
    def test_recommend_similar_unknown_item(self):
        """Test similar items for unknown item returns empty list."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        results = engine.recommend_similar(999, k=5)
        self.assertEqual(results, [])
    
    def test_get_model_comparison(self):
        """Test getting model comparison results."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        results = engine.get_model_comparison()
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        
        # Check structure
        first_result = results[0]
        self.assertIn('model', first_result)
        self.assertIn('metric', first_result)
        self.assertIn('k', first_result)
        self.assertIn('value', first_result)
        self.assertIn('split', first_result)
    
    def test_recommend_for_user_with_popularity_model(self):
        """Test recommendation using popularity model."""
        # Create mock popularity model
        mock_pop = Mock()
        mock_pop.recommend = Mock(return_value=[0, 1, 2])
        
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        engine.popularity_model = mock_pop
        
        results = engine.recommend_for_user(1, k=3, model_name='popularity')
        self.assertEqual(len(results), 3)
    
    def test_recommend_for_user_with_hybrid_model(self):
        """Test recommendation using hybrid model."""
        # Create mock hybrid model
        mock_hybrid = Mock()
        mock_hybrid.recommend = Mock(return_value=[0, 1, 2])
        
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        engine.hybrid_model = mock_hybrid
        
        results = engine.recommend_for_user(1, k=3, model_name='hybrid')
        self.assertEqual(len(results), 3)
    
    def test_recommend_trending_filters_by_availability(self):
        """Test that trending recommendations filter by availability."""
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        results = engine.recommend_trending(k=10, days=7)
        
        # All returned items should be available
        for result in results:
            item_id = result['item_id']
            self.assertEqual(engine.latest_availability.get(item_id, 0), 1)
    
    def test_recommend_similar_filters_by_availability(self):
        """Test that similar items filter by availability."""
        # Create mock content model
        mock_content = Mock()
        mock_content.recommend = Mock(return_value=[0, 1, 2])
        
        engine = InferenceEngine()
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        engine.content_model = mock_content
        
        results = engine.recommend_similar(100, k=3)
        
        # All returned items should be available
        for result in results:
            item_id = result['item_id']
            self.assertEqual(engine.latest_availability.get(item_id, 0), 1)
    
    def test_load_artifacts_handles_missing_files(self):
        """Test that load_artifacts handles missing mapping files gracefully."""
        # Remove mapping files
        os.remove(os.path.join(self.mappings_dir, 'user_mapping.parquet'))
        os.remove(os.path.join(self.mappings_dir, 'item_mapping.parquet'))
        
        engine = InferenceEngine()
        # Should not raise exception
        engine.load_artifacts(self.models_dir, self.mappings_dir, self.db_path)
        
        self.assertIsNone(engine.user_mapping)
        self.assertIsNone(engine.item_mapping)
    
    def test_load_artifacts_handles_missing_db(self):
        """Test that load_artifacts handles missing database gracefully."""
        engine = InferenceEngine()
        # Should not raise exception
        engine.load_artifacts(self.models_dir, self.mappings_dir, '/nonexistent/path.db')
        
        self.assertEqual(engine.latest_availability, {})
        self.assertEqual(engine.item_categories, {})


if __name__ == '__main__':
    unittest.main()
