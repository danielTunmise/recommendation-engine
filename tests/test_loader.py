import unittest
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.datasets.loader import RecSysDataset, get_dataloaders


class TestDataLoaderModule(unittest.TestCase):

    def setUp(self):
        self.train_df = pd.DataFrame({
            'user_idx': [0, 1, 2],
            'item_idx': [10, 20, 30],
            'weight': [1.0, 3.0, 5.0]
        })
        self.val_df = pd.DataFrame({
            'user_idx': [0, 1],
            'item_idx': [11, 21],
            'weight': [1.0, 1.0]
        })
        self.test_df = pd.DataFrame({
            'user_idx': [2],
            'item_idx': [31],
            'weight': [1.0]
        })

    def test_recsys_dataset_len_and_getitem(self):
        pairs = self.train_df[['user_idx', 'item_idx']].to_numpy()
        labels = self.train_df['weight'].to_numpy()
        dataset = RecSysDataset(pairs, labels)

        self.assertEqual(len(dataset), 3)
        user_tensor, item_tensor, label_tensor = dataset[0]

        self.assertIsInstance(user_tensor, torch.Tensor)
        self.assertIsInstance(item_tensor, torch.Tensor)
        self.assertIsInstance(label_tensor, torch.Tensor)

        self.assertEqual(user_tensor.item(), 0)
        self.assertEqual(item_tensor.item(), 10)
        self.assertEqual(label_tensor.item(), 1.0)
        
        self.assertEqual(user_tensor.device.type, 'cpu')
        self.assertEqual(item_tensor.device.type, 'cpu')
        self.assertEqual(label_tensor.device.type, 'cpu')

    def test_get_dataloaders(self):
        train_loader, val_loader, test_loader = get_dataloaders(
            self.train_df, self.val_df, self.test_df, batch_size=2
        )

        self.assertIsInstance(train_loader, DataLoader)
        self.assertIsInstance(val_loader, DataLoader)
        self.assertIsInstance(test_loader, DataLoader)

        # Check batch count and types
        batches = list(train_loader)
        self.assertEqual(len(batches), 2)  # 3 rows, batch_size=2 -> 2 batches
        
        u, i, l = batches[0]
        self.assertEqual(u.shape, (2,))
        self.assertEqual(i.shape, (2,))
        self.assertEqual(l.shape, (2,))


if __name__ == '__main__':
    unittest.main()
