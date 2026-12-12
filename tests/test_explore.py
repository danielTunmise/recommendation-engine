"""Unit tests for the exploration module."""

import unittest
import os
import tempfile
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
sys.path.insert(0, '/home/user/project')

from src.preprocessing.explore import generate_report


class TestExplore(unittest.TestCase):
    """Test cases for generate_report function."""
    
    def setUp(self):
        """Set up test data."""
        # Create sample events data
        self.events_df = pd.DataFrame({
            'timestamp': pd.to_datetime([
                '2023-01-01 10:00:00',
                '2023-01-01 11:00:00',
                '2023-01-01 12:00:00',
                '2023-01-02 10:00:00',
                '2023-01-02 11:00:00',
                '2023-01-03 10:00:00',
            ]),
            'visitorid': [1, 1, 2, 2, 3, 3],
            'itemid': [101, 102, 101, 103, 102, 103],
            'event': ['view', 'addtocart', 'transaction', 'view', 'view', 'transaction'],
            'transactionid': [np.nan, np.nan, 't1', np.nan, np.nan, 't2']
        })
        
        # Create sample item properties data
        self.item_props_df = pd.DataFrame({
            'timestamp': pd.to_datetime([
                '2023-01-01 00:00:00',
                '2023-01-02 00:00:00',
                '2023-01-01 00:00:00',
                '2023-01-02 00:00:00',
            ]),
            'itemid': [101, 101, 102, 103],
            'property': ['available', 'available', 'available', 'available'],
            'value': [1, 1, 1, 1]
        })
        
        # Create sample category tree data
        self.cats_df = pd.DataFrame({
            'categoryid': [1, 2, 3],
            'parentid': [0, 1, 1]
        })
        
        # Create temporary output directory
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_generate_report_creates_markdown(self):
        """Test that generate_report creates markdown report."""
        generate_report(self.events_df, self.item_props_df, self.cats_df, self.temp_dir)
        
        report_path = os.path.join(self.temp_dir, 'exploration_report.md')
        self.assertTrue(os.path.exists(report_path), "Report file not created")
        
        with open(report_path, 'r') as f:
            content = f.read()
        
        self.assertIn('# Data Exploration Report', content)
        self.assertIn('## Dataset Overview', content)
        self.assertIn('## Event Type Distribution', content)
        self.assertIn('## Date Range', content)
        self.assertIn('## Sparsity', content)
        self.assertIn('## Missing Values', content)
    
    def test_generate_report_creates_charts(self):
        """Test that generate_report creates chart files."""
        generate_report(self.events_df, self.item_props_df, self.cats_df, self.temp_dir)
        
        expected_charts = ['item_popularity.png', 'user_activity.png', 'event_distribution.png']
        
        for chart in expected_charts:
            chart_path = os.path.join(self.temp_dir, chart)
            self.assertTrue(os.path.exists(chart_path), f"Missing chart: {chart}")
    
    def test_generate_report_includes_statistics(self):
        """Test that report includes correct statistics."""
        generate_report(self.events_df, self.item_props_df, self.cats_df, self.temp_dir)
        
        report_path = os.path.join(self.temp_dir, 'exploration_report.md')
        with open(report_path, 'r') as f:
            content = f.read()
        
        # Check for key statistics
        self.assertIn('Number of Events', content)
        self.assertIn('Number of Unique Items', content)
        self.assertIn('Number of Unique Users', content)
        self.assertIn('Average Events per Item', content)
    
    def test_generate_report_includes_event_types(self):
        """Test that report includes event type distribution."""
        generate_report(self.events_df, self.item_props_df, self.cats_df, self.temp_dir)
        
        report_path = os.path.join(self.temp_dir, 'exploration_report.md')
        with open(report_path, 'r') as f:
            content = f.read()
        
        # Check for event types
        self.assertIn('view', content)
        self.assertIn('addtocart', content)
        self.assertIn('transaction', content)
    
    def test_generate_report_includes_missing_values(self):
        """Test that report includes missing values table."""
        generate_report(self.events_df, self.item_props_df, self.cats_df, self.temp_dir)
        
        report_path = os.path.join(self.temp_dir, 'exploration_report.md')
        with open(report_path, 'r') as f:
            content = f.read()
        
        # Check for missing values section
        self.assertIn('## Missing Values', content)
        self.assertIn('transactionid', content)


if __name__ == '__main__':
    unittest.main()
