"""
[DataLoaderModule v1] symbols=['src.datasets.loader.RecSysDataset', 'src.datasets.loader.get_dataloaders']
RecSysDataset(user_item_pairs, labels) -> PyTorch Dataset returning (user_idx, item_idx, label).
get_dataloaders(train_df, val_df, test_df, batch_size) -> (train_loader, val_loader, test_loader) with CPU tensors.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Tuple, Optional


class RecSysDataset(Dataset):
    """
    PyTorch Dataset for user-item recommendation pairs and labels (or weights).
    Returns CPU tensors for (user_idx, item_idx, label).
    """
    def __init__(self, user_item_pairs: np.ndarray, labels: np.ndarray):
        super().__init__()
        # Ensure correct tensor dtypes: user_idx (long), item_idx (long), label (float)
        self.user_ids = torch.tensor(user_item_pairs[:, 0], dtype=torch.long)
        self.item_ids = torch.tensor(user_item_pairs[:, 1], dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.user_ids[idx], self.item_ids[idx], self.labels[idx]


def get_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 256
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates PyTorch DataLoaders for train, validation, and test DataFrames.
    Expects DataFrames to contain 'user_idx', 'item_idx', and 'weight' (or 'label').
    """
    def df_to_dataset(df: pd.DataFrame) -> RecSysDataset:
        if df is None or len(df) == 0:
            pairs = np.zeros((0, 2), dtype=np.int64)
            labels = np.zeros(0, dtype=np.float32)
            return RecSysDataset(pairs, labels)
        
        pairs = df[['user_idx', 'item_idx']].to_numpy(dtype=np.int64)
        if 'weight' in df.columns:
            labels = df['weight'].to_numpy(dtype=np.float32)
        elif 'label' in df.columns:
            labels = df['label'].to_numpy(dtype=np.float32)
        else:
            labels = np.ones(len(df), dtype=np.float32)
            
        return RecSysDataset(pairs, labels)

    train_dataset = df_to_dataset(train_df)
    val_dataset = df_to_dataset(val_df)
    test_dataset = df_to_dataset(test_df)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
