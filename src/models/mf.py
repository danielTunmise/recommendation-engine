import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import sys
from typing import Dict, List, Tuple, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation.metrics import precision_at_k, recall_at_k, ndcg_at_k, map_at_k, hit_rate_at_k


class MatrixFactorization(nn.Module):
    """
    Matrix Factorization model for collaborative filtering.
    
    Uses user and item embeddings with dot product for scoring.
    """
    
    def __init__(self, n_users: int, n_items: int, emb_dim: int):
        """
        Initialize the Matrix Factorization model.
        
        Args:
            n_users: Number of unique users
            n_items: Number of unique items
            emb_dim: Dimension of embedding vectors
        """
        super(MatrixFactorization, self).__init__()
        
        self.n_users = n_users
        self.n_items = n_items
        self.emb_dim = emb_dim
        
        # User and item embeddings
        self.user_embedding = nn.Embedding(n_users, emb_dim)
        self.item_embedding = nn.Embedding(n_items, emb_dim)
        
        # Initialize embeddings
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
    
    def forward(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        """
        Forward pass - compute scores for user-item pairs.
        
        Args:
            user_indices: Tensor of user indices
            item_indices: Tensor of item indices
        
        Returns:
            Tensor of scores (dot product of user and item embeddings)
        """
        user_emb = self.user_embedding(user_indices)
        item_emb = self.item_embedding(item_indices)
        
        # Dot product
        scores = torch.sum(user_emb * item_emb, dim=1)
        
        return scores


def train_mf(
    model: MatrixFactorization,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lr: float = 0.001,
    epochs: int = 50,
    early_stopping_patience: int = 5,
    device: str = 'cpu',
    weight: float = 1.0
) -> Tuple[MatrixFactorization, Dict[str, float]]:
    """
    Train a Matrix Factorization model.
    
    Args:
        model: MatrixFactorization model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        lr: Learning rate
        epochs: Maximum number of epochs
        early_stopping_patience: Patience for early stopping
        device: Device to train on
        weight: Weight for positive samples
    
    Returns:
        Tuple of (trained model, validation metrics dict)
    """
    model = model.to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_ndcg = -float('inf')
    best_val_metrics = {}
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch in train_loader:
            user_indices = batch[0].to(device)
            item_indices = batch[1].to(device)
            labels = batch[2].float().to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            scores = model(user_indices, item_indices)
            
            # Compute weighted loss
            loss_per_sample = criterion(scores, labels)
            sample_weights = torch.where(labels == 1, weight, 0.0)
            loss = (loss_per_sample * sample_weights).mean()
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
        
        avg_train_loss = train_loss / train_batches if train_batches > 0 else 0.0
        
        # Validation
        model.eval()
        val_metrics = _evaluate_model(model, val_loader, device, k=10)
        val_ndcg = val_metrics.get('ndcg@10', 0.0)
        
        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {avg_train_loss:.4f} - Val NDCG@10: {val_ndcg:.4f}")
        
        # Check for improvement
        if val_ndcg > best_val_ndcg:
            best_val_ndcg = val_ndcg
            best_val_metrics = val_metrics.copy()
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, best_val_metrics


def _evaluate_model(
    model: MatrixFactorization,
    data_loader: DataLoader,
    device: str,
    k: int = 10
) -> Dict[str, float]:
    """Evaluate model on a dataset and return metrics."""
    model.eval()
    
    # Collect all predictions
    all_users = []
    all_items = []
    all_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            all_users.append(batch[0])
            all_items.append(batch[1])
            all_labels.append(batch[2])
    
    all_users = torch.cat(all_users).to(device)
    all_items = torch.cat(all_items).to(device)
    all_labels = torch.cat(all_labels).to(device)
    
    # Get scores
    scores = model(all_users, all_items)
    
    # Group by user for ranking
    user_to_items = {}
    user_to_labels = {}
    user_to_scores = {}
    
    for i in range(len(all_users)):
        user_idx = all_users[i].item()
        item_idx = all_items[i].item()
        label = all_labels[i].item()
        score = scores[i].item()
        
        if user_idx not in user_to_items:
            user_to_items[user_idx] = []
            user_to_labels[user_idx] = []
            user_to_scores[user_idx] = []
        
        user_to_items[user_idx].append(item_idx)
        user_to_labels[user_idx].append(label)
        user_to_scores[user_idx].append(score)
    
    # Compute metrics
    precisions = []
    recalls = []
    ndcgs = []
    hits = []
    maps = []
    
    for user_idx in user_to_items:
        items = user_to_items[user_idx]
        labels = user_to_labels[user_idx]
        scores_list = user_to_scores[user_idx]
        
        # Sort by score descending
        sorted_indices = np.argsort(scores_list)[::-1]
        ranked_items = [items[i] for i in sorted_indices]
        ranked_labels = [labels[i] for i in sorted_indices]
        
        # Get top-k
        top_k_items = ranked_items[:k]
        top_k_labels = ranked_labels[:k]
        
        # Compute metrics
        relevant = set(i for i, l in zip(items, labels) if l == 1)
        recommended = set(top_k_items)
        
        if len(relevant) > 0:
            precisions.append(precision_at_k(top_k_items, relevant, k))
            recalls.append(recall_at_k(top_k_items, relevant, k))
            ndcgs.append(ndcg_at_k(top_k_items, relevant, k))
            hits.append(hit_rate_at_k(top_k_items, relevant, k))
            maps.append(map_at_k(top_k_items, relevant, k))
    
    return {
        'precision@10': np.mean(precisions) if precisions else 0.0,
        'recall@10': np.mean(recalls) if recalls else 0.0,
        'ndcg@10': np.mean(ndcgs) if ndcgs else 0.0,
        'hit_rate@10': np.mean(hits) if hits else 0.0,
        'map@10': np.mean(maps) if maps else 0.0
    }


def tune_mf(
    param_grid: Dict[str, List],
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_users: int,
    n_items: int,
    device: str = 'cpu',
    max_epochs: int = 50,
    early_stopping_patience: int = 5,
    saved_models_dir: str = 'saved_models'
) -> Tuple[Dict, MatrixFactorization]:
    """
    Grid search over hyperparameters to find best Matrix Factorization model.
    
    Args:
        param_grid: Dictionary with hyperparameter names as keys and lists of values
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        n_users: Number of users
        n_items: Number of items
        device: Device to train on
        max_epochs: Maximum epochs per training run
        early_stopping_patience: Early stopping patience
        saved_models_dir: Directory to save model artifacts
    
    Returns:
        Tuple of (best hyperparameters dict, best trained model)
    """
    emb_dims = param_grid.get('emb_dim', [16, 32, 64])
    lrs = param_grid.get('lr', [0.001, 0.01])
    num_negatives_list = param_grid.get('num_negatives', [1, 3, 5])
    weights = param_grid.get('weight', [1.0, 3.0, 5.0])
    
    best_ndcg = -float('inf')
    best_params = {}
    best_model = None
    
    os.makedirs(saved_models_dir, exist_ok=True)
    
    total_combinations = len(emb_dims) * len(lrs) * len(num_negatives_list) * len(weights)
    current_combination = 0
    
    for emb_dim in emb_dims:
        for lr in lrs:
            for num_neg in num_negatives_list:
                for weight in weights:
                    current_combination += 1
                    print(f"\n=== Training MF {current_combination}/{total_combinations} ===")
                    print(f"Params: emb_dim={emb_dim}, lr={lr}, num_neg={num_neg}, weight={weight}")
                    
                    # Create model
                    model = MatrixFactorization(n_users, n_items, emb_dim)
                    
                    # Train model
                    trained_model, val_metrics = train_mf(
                        model=model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        lr=lr,
                        epochs=max_epochs,
                        early_stopping_patience=early_stopping_patience,
                        device=device,
                        weight=weight
                    )
                    
                    val_ndcg = val_metrics.get('ndcg@10', 0.0)
                    print(f"Validation NDCG@10: {val_ndcg:.4f}")
                    
                    if val_ndcg > best_ndcg:
                        best_ndcg = val_ndcg
                        best_params = {
                            'emb_dim': emb_dim,
                            'lr': lr,
                            'num_negatives': num_neg,
                            'weight': weight
                        }
                        best_model = trained_model
                        
                        # Save best model
                        model_path = os.path.join(saved_models_dir, 'mf.pt')
                        torch.save({
                            'model_state_dict': trained_model.state_dict(),
                            'n_users': n_users,
                            'n_items': n_items,
                            'emb_dim': emb_dim,
                            'best_val_ndcg': best_ndcg,
                            'best_params': best_params
                        }, model_path)
                        print(f"Saved best model to {model_path}")
    
    print(f"\n=== Best MF Model ===")
    print(f"Best params: {best_params}")
    print(f"Best NDCG@10: {best_ndcg:.4f}")
    
    return best_params, best_model


def load_mf_model(model_path: str, device: str = 'cpu') -> MatrixFactorization:
    """Load a trained Matrix Factorization model from disk."""
    checkpoint = torch.load(model_path, map_location=device)
    
    model = MatrixFactorization(
        n_users=checkpoint['n_users'],
        n_items=checkpoint['n_items'],
        emb_dim=checkpoint['emb_dim']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    return model
