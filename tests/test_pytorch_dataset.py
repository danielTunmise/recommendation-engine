import unittest
import torch
import numpy as np
from src.datasets.loader import RecSysDataset, get_dataloaders
import pandas as pd

class TestPyTorchDataset(unittest.TestCase):
    def test_recsys_dataset_returns_correct_tensors(self):
        user_item_pairs = np.array([
            [1, 10],
            [2, 20],
            [3, 30]
        ], dtype=np.int64)
        labels = np.array([1.0, 0.0, 1.0], dtype=np.float32)

        dataset = RecSysDataset(user_item_pairs, labels)
        self.assertEqual(len(dataset), 3)

        u, i, l = dataset[0]
        self.assertIsInstance(u, torch.Tensor)
        self.assertIsInstance(i, torch.Tensor)
        self.assertIsInstance(l, torch.Tensor)

        self.assertEqual(u.item(), 1)
        self.assertEqual(i.item(), 10)
        self.assertEqual(l.item(), 1.0)
        self.assertEqual(u.dtype, torch.long)
        self.assertEqual(i.dtype, torch.long)
        self.assertEqual(l.dtype, torch.float32)

    def test_get_dataloaders_yields_batches(self):
        train_df = pd.DataFrame({
            'user_idx': [0, 1, 2, 3, 4, 5],
            'item_idx': [10, 11, 12, 13, 14, 15],
            'weight': [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
        })
        val_df = pd.DataFrame({
            'user_idx': [0, 1],
            'item_idx': [10, 11],
            'weight': [1.0, 1.0]
        })
        test_df = pd.DataFrame({
            'user_idx': [2, 3],
            'item_idx': [12, 13],
            'weight': [1.0, 1.0]
        })

        train_loader, val_loader, test_loader = get_dataloaders(train_df, val_df, test_df, batch_size=2)
        
        self.assertIsNotNone(train_loader)
        self.assertIsNotNone(val_loader)
        self.assertIsNotNone(test_loader)

        batch_u, batch_i, batch_l = next(iter(train_loader))
        self.assertEqual(batch_u.shape, (2,))
        self.assertEqual(batch_i.shape, (2,))
        self.assertEqual(batch_l.shape, (2,))
        self.assertEqual(batch_u.dtype, torch.long)
        self.assertEqual(batch_i.dtype, torch.long)
        self.assertEqual(batch_l.dtype, torch.float32)

if __name__ == '__main__':
    unittest.main()
