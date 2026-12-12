import unittest
import tempfile
import os
import sqlite3
import pandas as pd
from pathlib import Path

from src.preprocessing.sqlite_setup import init_db, import_processed_data


class TestSQLiteSetup(unittest.TestCase):
    """Test cases for SQLite setup module."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, 'test.db')
        
        # Create sample data for testing
        self.events_df = pd.DataFrame({
            'timestamp_ms': [1672574400000, 1672660800000, 1672747200000],
            'visitorid': [1001, 1002, 1003],
            'itemid': [2001, 2002, 2003],
            'event_type': ['view', 'transaction', 'addtocart'],
            'transactionid': [None, 'txn_001', None]
        })
        
        self.item_props_df = pd.DataFrame({
            'timestamp_ms': [1672574400000, 1672660800000, 1672747200000],
            'itemid': [2001, 2002, 2003],
            'property': ['available', 'available', 'available'],
            'value': ['1', '1', '1']
        })
        
        self.cat_tree_df = pd.DataFrame({
            'categoryid': [101, 102, 103],
            'parentid': [None, 101, 102]
        })
        
        self.mappings = {
            'user_mapping': pd.DataFrame({
                'original_id': [1001, 1002, 1003],
                'encoded_id': [0, 1, 2]
            }),
            'item_mapping': pd.DataFrame({
                'original_id': [2001, 2002, 2003],
                'encoded_id': [0, 1, 2]
            })
        }
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_init_db_creates_database_file(self):
        """Test that init_db creates the database file."""
        init_db(self.db_path)
        self.assertTrue(os.path.exists(self.db_path))
    
    def test_init_db_creates_events_table(self):
        """Test that init_db creates events table with correct schema."""
        init_db(self.db_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='events'")
        result = cursor.fetchone()
        conn.close()
        
        self.assertIsNotNone(result)
        self.assertEqual(result[0], 'events')
    
    def test_init_db_creates_item_property_history_table(self):
        """Test that init_db creates item_property_history table."""
        init_db(self.db_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='item_property_history'")
        result = cursor.fetchone()
        conn.close()
        
        self.assertIsNotNone(result)
    
    def test_init_db_creates_category_tree_table(self):
        """Test that init_db creates category_tree table."""
        init_db(self.db_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='category_tree'")
        result = cursor.fetchone()
        conn.close()
        
        self.assertIsNotNone(result)
    
    def test_init_db_creates_id_mappings_table(self):
        """Test that init_db creates id_mappings table."""
        init_db(self.db_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='id_mappings'")
        result = cursor.fetchone()
        conn.close()
        
        self.assertIsNotNone(result)
    
    def test_init_db_creates_evaluation_results_table(self):
        """Test that init_db creates evaluation_results table."""
        init_db(self.db_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='evaluation_results'")
        result = cursor.fetchone()
        conn.close()
        
        self.assertIsNotNone(result)
    
    def test_init_db_creates_model_artifacts_table(self):
        """Test that init_db creates model_artifacts table."""
        init_db(self.db_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='model_artifacts'")
        result = cursor.fetchone()
        conn.close()
        
        self.assertIsNotNone(result)
    
    def test_init_db_creates_indexes(self):
        """Test that init_db creates appropriate indexes."""
        init_db(self.db_path)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check for indexes on events table
        cursor.execute("SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_events_%'")
        events_indexes = cursor.fetchall()
        
        # Check for indexes on item_property_history table
        cursor.execute("SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_item_prop_%'")
        item_prop_indexes = cursor.fetchall()
        
        conn.close()
        
        self.assertGreater(len(events_indexes), 0)
        self.assertGreater(len(item_prop_indexes), 0)
    
    def test_import_processed_data_imports_events(self):
        """Test that import_processed_data imports events correctly."""
        init_db(self.db_path)
        import_processed_data(self.db_path, self.events_df, self.item_props_df, 
                             self.cat_tree_df, self.mappings)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM events")
        count = cursor.fetchone()[0]
        conn.close()
        
        self.assertEqual(count, len(self.events_df))
    
    def test_import_processed_data_imports_item_properties(self):
        """Test that import_processed_data imports item properties correctly."""
        init_db(self.db_path)
        import_processed_data(self.db_path, self.events_df, self.item_props_df,
                             self.cat_tree_df, self.mappings)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM item_property_history")
        count = cursor.fetchone()[0]
        conn.close()
        
        self.assertEqual(count, len(self.item_props_df))
    
    def test_import_processed_data_imports_category_tree(self):
        """Test that import_processed_data imports category tree correctly."""
        init_db(self.db_path)
        import_processed_data(self.db_path, self.events_df, self.item_props_df,
                             self.cat_tree_df, self.mappings)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM category_tree")
        count = cursor.fetchone()[0]
        conn.close()
        
        self.assertEqual(count, len(self.cat_tree_df))
    
    def test_import_processed_data_imports_user_mappings(self):
        """Test that import_processed_data imports user mappings correctly."""
        init_db(self.db_path)
        import_processed_data(self.db_path, self.events_df, self.item_props_df,
                             self.cat_tree_df, self.mappings)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM id_mappings WHERE entity_type='user'")
        count = cursor.fetchone()[0]
        conn.close()
        
        self.assertEqual(count, len(self.mappings['user_mapping']))
    
    def test_import_processed_data_imports_item_mappings(self):
        """Test that import_processed_data imports item mappings correctly."""
        init_db(self.db_path)
        import_processed_data(self.db_path, self.events_df, self.item_props_df,
                             self.cat_tree_df, self.mappings)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM id_mappings WHERE entity_type='item'")
        count = cursor.fetchone()[0]
        conn.close()
        
        self.assertEqual(count, len(self.mappings['item_mapping']))
    
    def test_import_processed_data_raises_error_without_init(self):
        """Test that import_processed_data raises error if database not initialized."""
        with self.assertRaises(FileNotFoundError):
            import_processed_data(self.db_path, self.events_df, self.item_props_df,
                                 self.cat_tree_df, self.mappings)
    
    def test_import_processed_data_handles_empty_dataframes(self):
        """Test that import_processed_data handles empty DataFrames gracefully."""
        init_db(self.db_path)
        
        empty_events = pd.DataFrame(columns=['timestamp_ms', 'visitorid', 'itemid', 'event_type', 'transactionid'])
        empty_props = pd.DataFrame(columns=['timestamp_ms', 'itemid', 'property', 'value'])
        empty_cats = pd.DataFrame(columns=['categoryid', 'parentid'])
        
        # Should not raise any errors
        import_processed_data(self.db_path, empty_events, empty_props, empty_cats, self.mappings)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM events")
        count = cursor.fetchone()[0]
        conn.close()
        
        self.assertEqual(count, 0)
    
    def test_import_processed_data_preserves_data_types(self):
        """Test that import_processed_data preserves data types."""
        init_db(self.db_path)
        import_processed_data(self.db_path, self.events_df, self.item_props_df,
                             self.cat_tree_df, self.mappings)
        
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM events", conn)
        conn.close()
        
        # Check that timestamp_ms is stored as integer
        self.assertEqual(df['timestamp_ms'].dtype, 'int64')
        # Check that visitorid is stored as integer
        self.assertEqual(df['visitorid'].dtype, 'int64')
        # Check that itemid is stored as integer
        self.assertEqual(df['itemid'].dtype, 'int64')


if __name__ == '__main__':
    unittest.main()
