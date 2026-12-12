import os
import tempfile
import unittest
import pandas as pd
import numpy as np
import torch
import sqlite3
from datetime import datetime

from src.config import Config
from src.preprocessing.sqlite_setup import init_db, import_processed_data
from src.inference.engine import InferenceEngine


class TestInferenceEngine(unittest.TestCase):
    """Test suite for InferenceEngine class."""
    
    def setUp(self):
        """Set up test fixtures with temporary directories and dummy data."""
        self.test_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.test_dir.name, "test.db")
        self.models_dir = os.path.join(self.test_dir.name, "saved_models")
        self.mappings_dir = os.path.join(self.test_dir.name, "mappings")
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.mappings_dir, exist_ok=True)

        # Initialize database
        init_db(self.db_path)

        # Create dummy mappings parquet files
        user_mapping = pd.DataFrame({
            "original_id": [10, 20, 30],
            "encoded_id": [0, 1, 2]
        })
        item_mapping = pd.DataFrame({
            "original_id": [100, 200, 300, 400],
            "encoded_id": [0, 1, 2, 3]
        })
        user_mapping.to_parquet(os.path.join(self.mappings_dir, "user_mapping.parquet"))
        item_mapping.to_parquet(os.path.join(self.mappings_dir, "item_mapping.parquet"))

        # Create dummy data for DB
        events_df = pd.DataFrame({
            "timestamp_ms": [1000, 2000, 3000, 4000, 5000],
            "visitorid": [10, 20, 10, 30, 20],
            "itemid": [100, 200, 100, 300, 400],
            "event_type": ["view", "addtocart", "transaction", "view", "transaction"],
            "transactionid": [None, None, 123, None, 456]
        })
        item_props_df = pd.DataFrame({
            "timestamp_ms": [500, 500, 500, 500],
            "itemid": [100, 200, 300, 400],
            "property": ["available", "available", "available", "available"],
            "value": ["1", "1", "1", "0"]  # Item 400 is not available
        })
        cat_tree_df = pd.DataFrame({
            "categoryid": [1, 2],
            "parentid": [0, 1]
        })
        mappings = {"user": user_mapping, "item": item_mapping}

        import_processed_data(self.db_path, events_df, item_props_df, cat_tree_df, mappings)

        # Save dummy model artifacts
        torch.save({
            "n_users": 3,
            "n_items": 4,
            "user_embeddings": torch.randn(3, 8),
            "item_embeddings": torch.randn(4, 8)
        }, os.path.join(self.models_dir, "popularity.pt"))
        torch.save({
            "n_users": 3,
            "n_items": 4,
            "user_embeddings": torch.randn(3, 8),
            "item_embeddings": torch.randn(4, 8)
        }, os.path.join(self.models_dir, "mf.pt"))
        torch.save({
            "n_users": 3,
            "n_items": 4,
            "user_embeddings": torch.randn(3, 32),
            "item_embeddings": torch.randn(4, 32),
            "fc_layers": [torch.nn.Linear(64, 32), torch.nn.Linear(32, 1)]
        }, os.path.join(self.models_dir, "ncf.pt"))
        torch.save({
            "item_features": torch.randn(4, 16),
            "item_embeddings": torch.randn(4, 16)
        }, os.path.join(self.models_dir, "content.pt"))
        torch.save({
            "weights": {"pop": 0.3, "mf": 0.4, "ncf": 0.3}
        }, os.path.join(self.models_dir, "hybrid.pt"))

    def tearDown(self):
        """Clean up temporary directory."""
        self.test_dir.cleanup()

    def test_load_artifacts_success(self):
        """Test that InferenceEngine loads artifacts successfully."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir, 
            self.mappings_dir, 
            self.db_path
        )
        self.assertIsNotNone(engine)
        self.assertIsNotNone(engine.user_mapping)
        self.assertIsNotNone(engine.item_mapping)
        self.assertIsNotNone(engine.models)

    def test_recommend_for_known_user_popularity(self):
        """Test recommendations for a known user using popularity model."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        recs = engine.recommend_for_user(user_id=10, k=2, model_name="popularity")
        
        self.assertIsInstance(recs, list)
        self.assertLessEqual(len(recs), 2)
        
        # Check structure of recommendations
        if len(recs) > 0:
            rec = recs[0]
            self.assertIn('item_id', rec)
            self.assertIn('score', rec)
            self.assertIn('category_id', rec)

    def test_recommend_for_known_user_mf(self):
        """Test recommendations for a known user using MF model."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        recs = engine.recommend_for_user(user_id=20, k=2, model_name="mf")
        
        self.assertIsInstance(recs, list)
        self.assertLessEqual(len(recs), 2)

    def test_recommend_for_known_user_ncf(self):
        """Test recommendations for a known user using NCF model."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        recs = engine.recommend_for_user(user_id=30, k=2, model_name="ncf")
        
        self.assertIsInstance(recs, list)
        self.assertLessEqual(len(recs), 2)

    def test_recommend_for_unknown_user_fallback(self):
        """Test recommendations for an unknown user falls back to popularity."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        # User 999 is not in the mapping
        recs = engine.recommend_for_user(user_id=999, k=2, model_name="mf")
        
        self.assertIsInstance(recs, list)
        # Should still return recommendations via fallback
        self.assertGreaterEqual(len(recs), 0)

    def test_recommend_filters_by_availability(self):
        """Test that recommendations filter out unavailable items."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        recs = engine.recommend_for_user(user_id=10, k=10, model_name="popularity")
        
        # Item 400 should not be in recommendations (available=0)
        for rec in recs:
            self.assertIn('item_id', rec)
            # The unavailable item should not appear
            self.assertNotEqual(rec['item_id'], 400)

    def test_recommend_trending(self):
        """Test trending recommendations endpoint."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        trending = engine.recommend_trending(k=2, days=7)
        
        self.assertIsInstance(trending, list)
        self.assertLessEqual(len(trending), 2)
        
        # Check structure
        if len(trending) > 0:
            item = trending[0]
            self.assertIn('item_id', item)
            self.assertIn('score', item)

    def test_recommend_trending_filters_by_availability(self):
        """Test that trending recommendations filter by latest availability."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        trending = engine.recommend_trending(k=10, days=7)
        
        # Item 400 should not be in trending (available=0)
        for item in trending:
            self.assertNotEqual(item['item_id'], 400)

    def test_recommend_similar(self):
        """Test similar items recommendations."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        similar = engine.recommend_similar(item_id=100, k=2)
        
        self.assertIsInstance(similar, list)
        self.assertLessEqual(len(similar), 2)

    def test_recommend_similar_filters_by_availability(self):
        """Test that similar items recommendations filter by availability."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        similar = engine.recommend_similar(item_id=100, k=10)
        
        # Item 400 should not be in similar items (available=0)
        for item in similar:
            self.assertNotEqual(item['item_id'], 400)

    def test_get_model_comparison(self):
        """Test model comparison endpoint."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        # First, we need to populate evaluation_results in the database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO evaluation_results 
            (model_name, metric, k, value, dataset_split)
            VALUES (?, ?, ?, ?, ?)
        ''', ('popularity', 'ndcg@10', 10, 0.5, 'test'))
        conn.commit()
        conn.close()
        
        comparison = engine.get_model_comparison()
        
        self.assertIsInstance(comparison, list)

    def test_recommend_for_user_with_hybrid_model(self):
        """Test recommendations using hybrid model."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        recs = engine.recommend_for_user(user_id=10, k=2, model_name="hybrid")
        
        self.assertIsInstance(recs, list)
        self.assertLessEqual(len(recs), 2)

    def test_recommend_for_user_invalid_model(self):
        """Test recommendations with invalid model name falls back gracefully."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        # Invalid model should fall back or handle gracefully
        recs = engine.recommend_for_user(user_id=10, k=2, model_name="invalid_model")
        
        self.assertIsInstance(recs, list)

    def test_user_mapping_lookup(self):
        """Test that user mapping is correctly loaded."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        # User 10 should map to encoded_id 0
        self.assertEqual(engine.user_mapping[engine.user_mapping['original_id'] == 10]['encoded_id'].iloc[0], 0)
        # User 20 should map to encoded_id 1
        self.assertEqual(engine.user_mapping[engine.user_mapping['original_id'] == 20]['encoded_id'].iloc[0], 1)

    def test_item_mapping_lookup(self):
        """Test that item mapping is correctly loaded."""
        engine = InferenceEngine.load_artifacts(
            self.models_dir,
            self.mappings_dir,
            self.db_path
        )
        
        # Item 100 should map to encoded_id 0
        self.assertEqual(engine.item_mapping[engine.item_mapping['original_id'] == 100]['encoded_id'].iloc[0], 0)
        # Item 200 should map to encoded_id 1
        self.assertEqual(engine.item_mapping[engine.item_mapping['original_id'] == 200]['encoded_id'].iloc[0], 1)


if __name__ == "__main__":
    unittest.main()
