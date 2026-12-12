import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
from typing import Dict, List, Tuple, Optional
from itertools import product


class NCF(nn.Module):
    """
    Neural Collaborative Filtering model.
    
    Architecture:
    - User and item embeddings (emb_dim each)
    - Concatenation -> 128 (ReLU, dropout 0.2) -> 64 (ReLU) -> 32 (ReLU) -> 1 output
    """
    
    def __init__(self, n_users: int, n_items: int, emb_dim: int = 32):
        """
        Initialize NCF model.
        
        Args:
            n_users: Number of unique users
            n_items: Number of unique items
            emb_dim: Embedding dimension (default 32)
        """
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.emb_dim = emb_dim
        
        # Embedding layers
        self.user_embedding = nn.Embedding(n_users, emb_dim)
        self.item_embedding = nn.Embedding(n_items, emb_dim)
        
        # MLP layers: concat(emb_dim * 2) -> 128 -> 64 -> 32 -> 1
        self.fc1 = nn.Linear(emb_dim * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        
        # Activation and dropout
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.xavier_uniform_(self.fc4.weight)
        
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)
        nn.init.zeros_(self.fc4.bias)
    
    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            user_idx: Tensor of user indices [batch_size]
            item_idx: Tensor of item indices [batch_size]
        
        Returns:
            Tensor of predictions [batch_size, 1]
        """
        # Get embeddings
        user_emb = self.user_embedding(user_idx)  # [batch_size, emb_dim]
        item_emb = self.item_embedding(item_idx)  # [batch_size, emb_dim]
        
        # Concatenate
        x = torch.cat([user_emb, item_emb], dim=-1)  # [batch_size, emb_dim * 2]
        
        # MLP layers
        x = self.dropout(self.relu(self.fc1(x)))  # [batch_size, 128]
        x = self.relu(self.fc2(x))  # [batch_size, 64]
        x = self.relu(self.fc3(x))  # [batch_size, 32]
        x = self.fc4(x)  # [batch_size, 1]
        
        return x


def train_ncf(
    model: NCF,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lr: float = 0.001,
    epochs: int = 50,
    early_stopping_patience: int = 5,
    device: str = 'cpu',
    model_path: str = 'saved_models/ncf.pt'
) -> NCF:
    """
    Train the NCF model with early stopping.
    
    Args:
        model: NCF model instance
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        lr: Learning rate
        epochs: Maximum number of epochs
        early_stopping_patience: Patience for early stopping
        device: Device to train on
        model_path: Path to save the best model
    
    Returns:
        Trained model
    """
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_ndcg = 0.0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for batch in train_loader:
            user_idx, item_idx, labels = batch
            user_idx = user_idx.to(device)
            item_idx = item_idx.to(device)
            labels = labels.float().to(device)
            
            optimizer.zero_grad()
            predictions = model(user_idx, item_idx).squeeze(-1)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_ndcg = _evaluate_model(model, val_loader, device, k=10)
        
        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {avg_train_loss:.4f}, Val NDCG@10: {val_ndcg:.4f}")
        
        # Early stopping check
        if val_ndcg > best_val_ndcg:
            best_val_ndcg = val_ndcg
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            
            # Save best model
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'n_users': model.n_users,
                'n_items': model.n_items,
                'emb_dim': model.emb_dim,
                'val_ndcg': val_ndcg
            }, model_path)
            print(f"  -> Saved best model with Val NDCG@10: {val_ndcg:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping triggered after {epoch + 1} epochs")
                break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model


def _evaluate_model(model: NCF, data_loader: DataLoader, device: str, k: int = 10) -> float:
    """
    Evaluate model using NDCG@k.
    
    Args:
        model: Model to evaluate
        data_loader: DataLoader for evaluation
        device: Device to use
        k: Value of k for ranking metrics
    
    Returns:
        NDCG@k score
    """
    model.eval()
    all_ndcg = []
    
    with torch.no_grad():
        for batch in data_loader:
            user_idx, item_idx, labels = batch
            user_idx = user_idx.to(device)
            item_idx = item_idx.to(device)
            labels = labels.float().to(device)
            
            predictions = model(user_idx, item_idx).squeeze(-1)
            
            # Group by user for ranking
            user_predictions = {}
            user_labels = {}
            
            for i in range(len(user_idx)):
                u = user_idx[i].item()
                item = item_idx[i].item()
                pred = predictions[i].item()
                label = labels[i].item()
                
                if u not in user_predictions:
                    user_predictions[u] = []
                    user_labels[u] = []
                
                user_predictions[u].append((item, pred))
                user_labels[u].append(label)
            
            # Compute NDCG for each user
            for u in user_predictions:
                items_preds = user_predictions[u]
                labels_list = user_labels[u]
                
                # Sort by prediction score (descending)
                items_preds.sort(key=lambda x: x[1], reverse=True)
                ranked_items = [item for item, _ in items_preds[:k]]
                
                # Get relevant items (label == 1)
                relevant = set(item for item, label in zip([x[0] for x in items_preds], labels_list) if label == 1)
                
                if len(relevant) > 0:
                    ndcg = _ndcg_at_k(ranked_items, relevant, k)
                    all_ndcg.append(ndcg)
    
    return np.mean(all_ndcg) if all_ndcg else 0.0


def _ndcg_at_k(ranked_items: List[int], relevant: set, k: int) -> float:
    """
    Compute NDCG@k for a single user.
    
    Args:
        ranked_items: List of item indices ranked by predicted score
        relevant: Set of relevant item indices
        k: Cutoff value
    
    Returns:
        NDCG@k score
    """
    if not relevant:
        return 0.0
    
    # DCG
    dcg = 0.0
    for i, item in enumerate(ranked_items[:k]):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)
    
    # IDCG
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    
    return dcg / idcg if idcg > 0 else 0.0


def tune_ncf(
    param_grid: Dict[str, List],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str = 'cpu',
    model_path: str = 'saved_models/ncf.pt'
) -> Tuple[Dict, NCF]:
    """
    Tune NCF hyperparameters using grid search.
    
    Args:
        param_grid: Dictionary of hyperparameter values to try
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        device: Device to train on
        model_path: Path to save the best model
    
    Returns:
        Tuple of (best_params, best_model)
    """
    best_val_ndcg = 0.0
    best_params = None
    best_model = None
    
    # Generate all parameter combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    
    total_combinations = 1
    for v in values:
        total_combinations *= len(v)
    
    print(f"Starting hyperparameter tuning with {total_combinations} combinations...")
    
    combination_count = 0
    for combo in product(*values):
        combination_count += 1
        params = dict(zip(keys, combo))
        
        print(f"\nCombination {combination_count}/{total_combinations}: {params}")
        
        # Create model with current parameters
        n_users = max(train_loader.dataset.user_idx.max().item(), 
                      val_loader.dataset.user_idx.max().item()) + 1
        n_items = max(train_loader.dataset.item_idx.max().item(),
                      val_loader.dataset.item_idx.max().item()) + 1
        
        model = NCF(
            n_users=n_users,
            n_items=n_items,
            emb_dim=params.get('emb_dim', 32)
        )
        
        # Train model
        trained_model = train_ncf(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=params.get('lr', 0.001),
            epochs=params.get('epochs', 50),
            early_stopping_patience=params.get('patience', 5),
            device=device,
            model_path=model_path
        )
        
        # Evaluate on validation set
        val_ndcg = _evaluate_model(trained_model, val_loader, device, k=10)
        print(f"  -> Val NDCG@10: {val_ndcg:.4f}")
        
        if val_ndcg > best_val_ndcg:
            best_val_ndcg = val_ndcg
            best_params = params.copy()
            best_model = trained_model
    
    print(f"\nBest parameters: {best_params}")
    print(f"Best Val NDCG@10: {best_val_ndcg:.4f}")
    
    # Save best model
    if best_model is not None:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save({
            'model_state_dict': best_model.state_dict(),
            'n_users': best_model.n_users,
            'n_items': best_model.n_items,
            'emb_dim': best_model.emb_dim,
            'val_ndcg': best_val_ndcg,
            'best_params': best_params
        }, model_path)
    
    return best_params, best_model


def load_ncf_model(model_path: str, device: str = 'cpu') -> NCF:
    """
    Load a trained NCF model from disk.
    
    Args:
        model_path: Path to the saved model
        device: Device to load the model on
    
    Returns:
        Loaded NCF model
    """
    checkpoint = torch.load(model_path, map_location=device)
    
    model = NCF(
        n_users=checkpoint['n_users'],
        n_items=checkpoint['n_items'],
        emb_dim=checkpoint['emb_dim']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model

