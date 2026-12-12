import unittest
import os
import sys
import tempfile
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.services.recommendation_service import RecommendationService
from api.schemas import (
    TrendingResponse,
    UserRecommendationsResponse,
    SimilarItemsResponse,
    EvaluationResultsResponse
)


class TestRecommendationService(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, 'test_recommender.db')
        self.models_dir = os.path.join(self.temp_dir, 'models')
        self.mappings_dir = os.path.join(self.temp_dir, 'mappings')
        
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.mappings_dir, exist_ok=True)
        
        self._create_test_db()
    
    def _create_test_db(self):
        """Create a test database with required tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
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
            CREATE TABLE IF NOT EXISTS category_tree (
                categoryid INTEGER,
                parentid INTEGER
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS id_mappings (
                entity_type TEXT,
                original_id INTEGER,
                encoded_id INTEGER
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
        
        test_events = [
            (1000000, 1, 101, 'view', None),
            (1000001, 1, 102, 'view', None),
            (1000002, 2, 101, 'view', None),
            (1000003, 2, 103, 'transaction', 't1'),
            (1000004, 3, 102, 'addtocart', None),
        ]
        
        cursor.executemany(
            'INSERT INTO events VALUES (?, ?, ?, ?, ?)',
            test_events
        )
        
        test_properties = [
            (1000000, 101, 'available', '1'),
            (1000001, 102, 'available', '1'),
            (1000002, 103, 'available', '0'),
        ]
        
        cursor.executemany(
            'INSERT INTO item_property_history VALUES (?, ?, ?, ?)',
            test_properties
        )
        
        test_categories = [
            (101, 100),
            (102, 100),
            (103, 101),
        ]
        
        cursor.executemany(
            'INSERT INTO category_tree VALUES (?, ?)',
            test_categories
        )
        
        test_mappings = [
            ('user', 1, 0),
            ('user', 2, 1),
            ('user', 3, 2),
            ('item', 101, 0),
            ('item', 102, 1),
            ('item', 103, 2),
        ]
        
        cursor.executemany(
            'INSERT INTO id_mappings VALUES (?, ?, ?)',
            test_mappings
        )
        
        test_evaluations = [
            ('popularity', 'ndcg@10', 10, 0.5, 'test'),
            ('mf', 'precision@10', 10, 0.3, 'test'),
        ]
        
        cursor.executemany(
            'INSERT INTO evaluation_results VALUES (?, ?, ?, ?, ?)',
            test_evaluations
        )
        
        conn.commit()
        conn.close()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_recommend_trending_returns_trending_response(self):
        """Test that recommend_trending returns TrendingResponse."""
        with patch('api.services.recommendation_service.InferenceEngine') as mock_inf, \
             patch('api.services.recommendation_service.DatabaseLayer') as mock_db:
            
            mock_db_instance = Mock()
            mock_db_instance.get_trending.return_value = [
                {'item_id': 101, 'score': 1.0, 'category_id': 100}
            ]
            mock_db.return_value = mock_db_instance
            
            mock_inf_instance = Mock()
            mock_inf.load_artifacts.return_value = mock_inf_instance
            
            service = RecommendationService(
                models_dir=self.models_dir,
                mappings_dir=self.mappings_dir,
                db_path=self.db_path
            )
            
            response = service.recommend_trending(k=5, days=7)
            
            self.assertIsInstance(response, TrendingResponse)
            self.assertEqual(response.window_days, 7)
            self.assertIsInstance(response.items, list)
            mock_db_instance.get_trending.assert_called_once_with(limit=5, days=7)
    
    def test_recommend_for_user_returns_user_recommendations_response(self):
        """Test that recommend_for_user returns UserRecommendationsResponse."""
        with patch('api.services.recommendation_service.InferenceEngine') as mock_inf, \
             patch('api.services.recommendation_service.DatabaseLayer') as mock_db:
            
            mock_db_instance = Mock()
            mock_db.return_value = mock_db_instance
            
            mock_inf_instance = Mock()
            mock_inf_instance.recommend_for_user.return_value = [
                {'item_id': 101, 'score': 0.9, 'category_id': 100}
            ]
            mock_inf.load_artifacts.return_value = mock_inf_instance
            
            service = RecommendationService(
                models_dir=self.models_dir,
                mappings_dir=self.mappings_dir,
                db_path=self.db_path
            )
            
            response = service.recommend_for_user(user_id=1, k=5, model='hybrid')
            
            self.assertIsInstance(response, UserRecommendationsResponse)
            self.assertEqual(response.user_id, 1)
            self.assertEqual(response.model, 'hybrid')
            self.assertIsInstance(response.items, list)
            mock_inf_instance.recommend_for_user.assert_called_once_with(
                user_id=1, k=5, model_name='hybrid'
            )
    
    def test_recommend_similar_returns_similar_items_response(self):
        """Test that recommend_similar returns SimilarItemsResponse."""
        with patch('api.services.recommendation_service.InferenceEngine') as mock_inf, \
             patch('api.services.recommendation_service.DatabaseLayer') as mock_db:
            
            mock_db_instance = Mock()
            mock_db.return_value = mock_db_instance
            
            mock_inf_instance = Mock()
            mock_inf_instance.recommend_similar.return_value = [
                {'item_id': 102, 'score': 0.8, 'category_id': 100}
            ]
            mock_inf.load_artifacts.return_value = mock_inf_instance
            
            service = RecommendationService(
                models_dir=self.models_dir,
                mappings_dir=self.mappings_dir,
                db_path=self.db_path
            )
            
            response = service.recommend_similar(item_id=101, k=5)
            
            self.assertIsInstance(response, SimilarItemsResponse)
            self.assertEqual(response.item_id, 101)
            self.assertIsInstance(response.items, list)
            mock_inf_instance.recommend_similar.assert_called_once_with(
                item_id=101, k=5
            )
    
    def test_get_model_comparison_returns_evaluation_results_response(self):
        """Test that get_model_comparison returns EvaluationResultsResponse."""
        with patch('api.services.recommendation_service.InferenceEngine') as mock_inf, \
             patch('api.services.recommendation_service.DatabaseLayer') as mock_db:
            
            mock_db_instance = Mock()
            mock_db_instance.get_evaluation_results.return_value = [
                {'model': 'popularity', 'metric': 'ndcg@10', 'k': 10, 'value': 0.5, 'split': 'test'}
            ]
            mock_db.return_value = mock_db_instance
            
            mock_inf_instance = Mock()
            mock_inf.load_artifacts.return_value = mock_inf_instance
            
            service = RecommendationService(
                models_dir=self.models_dir,
                mappings_dir=self.mappings_dir,
                db_path=self.db_path
            )
            
            response = service.get_model_comparison()
            
            self.assertIsInstance(response, EvaluationResultsResponse)
            self.assertIsInstance(response.results, list)
            mock_db_instance.get_evaluation_results.assert_called_once()


if __name__ == '__main__':
    unittest.main()
