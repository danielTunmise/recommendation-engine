"""
Unit tests for the exploration module.
"""

import os
import tempfile
import unittest
import pandas as pd
import numpy as np
from src.preprocessing.explore import generate_report


class TestExploreModule(unittest.TestCase):
    """Test cases for the explore module."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create sample events DataFrame
        self.events_df = pd.DataFrame({
            'timestamp': pd.date_range('2023-01-01', periods=100, freq='h'),
            'visitorid': np.random.randint(1, 100, 100),
            'event': np.random.choice(['view', 'addtocart', 'transaction'], 100),
            'itemid': np.random.randint(1, 50, 100),
            'transactionid': [None] * 90 + ['T1', 'T2', 'T3', 'T4', 'T5']
        })
        
        # Create sample items DataFrame
        self.items_df = pd.DataFrame({
            'itemid': range(1, 51),
            'categoryid': np.random.randint(1, 10, 50)
        })
        
        # Create sample categories DataFrame
        self.cats_df = pd.DataFrame({
            'categoryid': range(1, 11),
            'parentid': [0] * 11
        })
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_generate_report_creates_markdown_file(self):
        """Test that generate_report creates a markdown file."""
        generate_report(self.events_df, self.items_df, self.cats_df, self.temp_dir)
        
        report_path = os.path.join(self.temp_dir, 'exploration_report.md')
        self.assertTrue(os.path.exists(report_path), "Markdown report file should exist")
    
    def test_generate_report_creates_charts(self):
        """Test that generate_report creates chart PNG files."""
        generate_report(self.events_df, self.items_df, self.cats_df, self.temp_dir)
        
        # Check for event distribution chart
        event_chart_path = os.path.join(self.temp_dir, 'event_distribution.png')
        self.assertTrue(os.path.exists(event_chart_path), "Event distribution chart should exist")
        
        # Check for user activity chart
        user_chart_path = os.path.join(self.temp_dir, 'user_activity.png')
        self.assertTrue(os.path.exists(user_chart_path), "User activity chart should exist")
        
        # Check for item activity chart
        item_chart_path = os.path.join(self.temp_dir, 'item_activity.png')
        self.assertTrue(os.path.exists(item_chart_path), "Item activity chart should exist")
    
    def test_generate_report_contains_required_sections(self):
        """Test that the markdown report contains required sections."""
        generate_report(self.events_df, self.items_df, self.cats_df, self.temp_dir)
        
        report_path = os.path.join(self.temp_dir, 'exploration_report.md')
        with open(report_path, 'r') as f:
            content = f.read()
        
        # Check for required sections
        self.assertIn('# Data Exploration Report', content)
        self.assertIn('## Overview', content)
        self.assertIn('## Event Type Distribution', content)
        self.assertIn('## User Activity Statistics', content)
        self.assertIn('## Item Activity Statistics', content)
        self.assertIn('## Date Range', content)
        self.assertIn('## Sparsity', content)
        self.assertIn('## Missing Values', content)
    
    def test_generate_report_handles_empty_dataframes(self):
        """Test that generate_report handles empty DataFrames gracefully."""
        empty_events = pd.DataFrame()
        empty_items = pd.DataFrame()
        empty_cats = pd.DataFrame()
        
        # Should not raise an exception
        generate_report(empty_events, empty_items, empty_cats, self.temp_dir)
        
        report_path = os.path.join(self.temp_dir, 'exploration_report.md')
        self.assertTrue(os.path.exists(report_path), "Markdown report should be created even with empty data")
    
    def test_generate_report_creates_output_directory(self):
        """Test that generate_report creates the output directory if it doesn't exist."""
        new_dir = os.path.join(self.temp_dir, 'new_output_dir')
        
        generate_report(self.events_df, self.items_df, self.cats_df, new_dir)
        
        self.assertTrue(os.path.exists(new_dir), "Output directory should be created")
    
    def test_generate_report_includes_event_counts(self):
        """Test that the report includes event type counts."""
        generate_report(self.events_df, self.items_df, self.cats_df, self.temp_dir)
        
        report_path = os.path.join(self.temp_dir, 'exploration_report.md')
        with open(report_path, 'r') as f:
            content = f.read()
        
        # Check that event types are mentioned
        self.assertIn('Event Type', content)
        self.assertIn('Count', content)


if __name__ == '__main__':
    unittest.main()
