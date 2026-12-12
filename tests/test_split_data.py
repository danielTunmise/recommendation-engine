import unittest
import pandas as pd
import numpy as np
from src.datasets.split import time_based_split, negative_sampling, overlap_report

class TestSplitData(unittest.TestCase):
    def setUp(self):
        # Create dummy events data with sequential timestamps
        timestamps = list(range(1000, 1100)) # 100 rows
        visitorids = [i % 10 for i in range(100)]
        itemids = [(i * 3) % 20 for i in range(100)]
        event_types = ['view'] * 100
        weights = [1.0] * 100
        
        self.df = pd.DataFrame({
            'timestamp': timestamps,
            'visitorid': visitorids,
            'itemid': itemids,
            'event': event_types,
            'weight': weights
        })

    def test_time_based_split_order_and_no_leakage(self):
        train, val, test = time_based_split(self.df, train_frac=0.7, val_frac=0.15)
        
        self.assertEqual(len(train), 70)
        self.assertEqual(len(val), 15)
        self.assertEqual(len(test), 15)
        
        # Verify temporal order: max train timestamp <= min val timestamp, max val <= min test
        self.assertLessEqual(train['timestamp'].max(), val['timestamp'].min())
        self.assertLessEqual(val['timestamp'].max(), test['timestamp'].min())

    def test_negative_sampling_uses_train_only(self):
        train, val, test = time_based_split(self.df, train_frac=0.7, val_frac=0.15)
        item_pool = list(train['itemid'].unique())
        
        sampled_train = negative_sampling(train, num_negatives=2, item_pool=item_pool)
        
        # Check that negative samples have weight 0
        negatives = sampled_train[sampled_train['weight'] == 0]
        self.assertGreater(len(negatives), 0)
        
        # Check that all negative items come from item_pool
        for item in negatives['itemid']:
            self.assertIn(item, item_pool)

    def test_overlap_report_runs(self):
        train, val, test = time_based_split(self.df, train_frac=0.7, val_frac=0.15)
        try:
            overlap_report(train, val, test)
        except Exception as e:
            self.fail(f"overlap_report raised exception: {e}")

if __name__ == '__main__':
    unittest.main()
