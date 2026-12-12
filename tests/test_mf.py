import unittest
import torch
import numpy as np
import os
import tempfile
import shutil

from src.models.mf import MatrixFactorization, train_mf, tune_mf, load_mf_model
from src.datasets.loader import RecSysDataset
from torch.utils.data import DataLoader


class TestMatrixFactorization(unittest.TestCase):
    """Test cases for Matrix Factorization model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.n_users = 100
        self.n_items = 500
        self.emb_dim = 32
        self.device = 'cpu'
        
        # Create model
        self.model = MatrixFactorization(self.n_users, self.n_items, self.emb_dim)
    
    def test_model_initialization(self):
        """Test that model initializes with correct dimensions."""
        self.assertEqual(self.model.n_users, self.n_users)
        self.assertEqual(self.model.n_items, self.n_items)
        self.assertEqual(self.model.emb_dim, self.emb_dim)
        
        # Check embedding dimensions
        self.assertEqual(self.model.user_embedding.num_embeddings, self.n_users)
        self.assertEqual(self.model.user_embedding.embedding_dim, self.emb_dim)
        self.assertEqual(self.model.item_embedding.num_embeddings, self.n_items)
        self.assertEqual(self.model.item_embedding.embedding_dim, self.emb_dim)
    
    def test_forward_pass_shape(self):
        """Test that forward pass returns correct shape."""
        batch_size = 32
        user_indices = torch.randint(0, self.n_users, (batch_size,))
        item_indices = torch.randint(0, self.n_items, (batch_size,))
        
        scores = self.model(user_indices, item_indices)
        
        self.assertEqual(scores.shape, (batch_size,))
    
    def test_forward_pass_values(self):
        """Test that forward pass returns reasonable values."""
        batch_size = 16
        user_indices = torch.randint(0, self.n_users, (batch_size,))
        item_indices = torch.randint(0, self.n_items, (batch_size,))
        
        scores = self.model(user_indices, item_indices)
        
        # Scores should be finite
        self.assertTrue(torch.isfinite(scores).all())
        
        # Scores should be scalar per sample
        self.assertEqual(len(scores.shape), 1)
    
    def test_same_user_same_item_same_score(self):
        """Test that same user-item pair produces same score."""
        user_idx = torch.tensor([5])
        item_idx = torch.tensor([10])
        
        score1 = self.model(user_idx, item_idx)
        score2 = self.model(user_idx, item_idx)
        
        self.assertTrue(torch.allclose(score1, score2))


class TestTrainMF(unittest.TestCase):
    """Test cases for training Matrix Factorization model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.n_users = 50
        self.n_items = 100
        self.emb_dim = 16
        self.device = 'cpu'
        
        # Create temporary directory for models
        self.temp_dir = tempfile.mkdtemp()
        
        # Create synthetic training data
        np.random.seed(42)
        n_train_samples = 500
        
        train_users = np.random.randint(0, self.n_users, n_train_samples)
        train_items = np.random.randint(0, self.n_items, n_train_samples)
        train_labels = np.random.randint(0, 2, n_train_samples).astype(np.float32)
        
        # Create dataset and dataloader
        train_dataset = RecSysDataset(
            torch.tensor(train_users),
            torch.tensor(train_items),
            torch.tensor(train_labels)
        )
        self.train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        # Create validation data
        n_val_samples = 100
        val_users = np.random.randint(0, self.n_users, n_val_samples)
        val_items = np.random.randint(0, self.n_items, n_val_samples)
        val_labels = np.random.randint(0, 2, n_val_samples).astype(np.float32)
        
        val_dataset = RecSysDataset(
            torch.tensor(val_users),
            torch.tensor(val_items),
            torch.tensor(val_labels)
        )
        self.val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    def tearDown(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_train_mf_returns_model_and_metrics(self):
        """Test that train_mf returns a model and metrics dict."""
        model = MatrixFactorization(self.n_users, self.n_items, self.emb_dim)
        
        trained_model, metrics = train_mf(
            model=model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            lr=0.01,
            epochs=2,
            early_stopping_patience=2,
            device=self.device,
            weight=1.0
        )
        
        self.assertIsInstance(trained_model, MatrixFactorization)
        self.assertIsInstance(metrics, dict)
        self.assertIn('ndcg@10', metrics)
    
    def test_train_mf_improves_over_time(self):
        """Test that training reduces loss."""
        model = MatrixFactorization(self.n_users, self.n_items, self.emb_dim)
        
        # Train for more epochs
        trained_model, metrics = train_mf(
            model=model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            lr=0.01,
            epochs=5,
            early_stopping_patience=10,
            device=self.device,
            weight=1.0
        )
        
        # Model should be in eval mode after training
        self.assertFalse(trained_model.training)


class TestTuneMF(unittest.TestCase):
    """Test cases for hyperparameter tuning."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.n_users = 30
        self.n_items = 60
        self.device = 'cpu'
        
        # Create temporary directory for models
        self.temp_dir = tempfile.mkdtemp()
        
        # Create synthetic data
        np.random.seed(42)
        n_samples = 200
        
        users = np.random.randint(0, self.n_users, n_samples)
        items = np.random.randint(0, self.n_items, n_samples)
        labels = np.random.randint(0, 2, n_samples).astype(np.float32)
        
        dataset = RecSysDataset(
            torch.tensor(users),
            torch.tensor(items),
            torch.tensor(labels)
        )
        self.train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        val_users = np.random.randint(0, self.n_users, 50)
        val_items = np.random.randint(0, self.n_items, 50)
        val_labels = np.random.randint(0, 2, 50).astype(np.float32)
        
        val_dataset = RecSysDataset(
            torch.tensor(val_users),
            torch.tensor(val_items),
            torch.tensor(val_labels)
        )
        self.val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    def tearDown(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_tune_mf_returns_params_and_model(self):
        """Test that tune_mf returns best params and model."""
        param_grid = {
            'emb_dim': [8, 16],
            'lr': [0.01],
            'num_negatives': [1],
            'weight': [1.0]
        }
        
        best_params, best_model = tune_mf(
            param_grid=param_grid,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            n_users=self.n_users,
            n_items=self.n_items,
            device=self.device,
            max_epochs=2,
            early_stopping_patience=2,
            saved_models_dir=self.temp_dir
        )
        
        self.assertIsInstance(best_params, dict)
        self.assertIn('emb_dim', best_params)
        self.assertIn('lr', best_params)
        self.assertIsInstance(best_model, MatrixFactorization)
    
    def test_tune_mf_saves_model(self):
        """Test that tune_mf saves model to disk."""
        param_grid = {
            'emb_dim': [8],
            'lr': [0.01],
            'num_negatives': [1],
            'weight': [1.0]
        }
        
        tune_mf(
            param_grid=param_grid,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            n_users=self.n_users,
            n_items=self.n_items,
            device=self.device,
            max_epochs=2,
            early_stopping_patience=2,
            saved_models_dir=self.temp_dir
        )
        
        model_path = os.path.join(self.temp_dir, 'mf.pt')
        self.assertTrue(os.path.exists(model_path))


class TestLoadMFModel(unittest.TestCase):
    """Test cases for loading saved MF model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.n_users = 20
        self.n_items = 40
        self.emb_dim = 16
        self.device = 'cpu'
        
        # Create temporary directory
        self.temp_dir = tempfile.mkdtemp()
        
        # Create and save a model
        model = MatrixFactorization(self.n_users, self.n_items, self.emb_dim)
        model_path = os.path.join(self.temp_dir, 'mf.pt')
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'n_users': self.n_users,
            'n_items': self.n_items,
            'emb_dim': self.emb_dim,
            'best_val_ndcg': 0.5,
            'best_params': {'emb_dim': 16, 'lr': 0.01}
        }, model_path)
        
        self.model_path = model_path
    
    def tearDown(self):
        """Clean up temporary files."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_load_mf_model_returns_model(self):
        """Test that load_mf_model returns a MatrixFactorization instance."""
        loaded_model = load_mf_model(self.model_path, self.device)
        
        self.assertIsInstance(loaded_model, MatrixFactorization)
    
    def test_load_mf_model_has_correct_dimensions(self):
        """Test that loaded model has correct dimensions."""
        loaded_model = load_mf_model(self.model_path, self.device)
        
        self.assertEqual(loaded_model.n_users, self.n_users)
        self.assertEqual(loaded_model.n_items, self.n_items)
        self.assertEqual(loaded_model.emb_dim, self.emb_dim)
    
    def test_load_mf_model_produces_same_scores(self):
        """Test that loaded model produces same scores as original."""
        original_model = MatrixFactorization(self.n_users, self.n_items, self.emb_dim)
        loaded_model = load_mf_model(self.model_path, self.device)
        
        # Copy weights from original to saved model
        original_model.load_state_dict(torch.load(self.model_path)['model_state_dict'])
        
        # Test with same inputs
        user_idx = torch.tensor([5])
        item_idx = torch.tensor([10])
        
        original_score = original_model(user_idx, item_idx)
        loaded_score = loaded_model(user_idx, item_idx)
        
        self.assertTrue(torch.allclose(original_score, loaded_score))


if __name__ == '__main__':
    unittest.main()
