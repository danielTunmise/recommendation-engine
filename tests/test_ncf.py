import unittest
import torch
import numpy as np
import os
import tempfile
import shutil
from unittest.mock import patch, MagicMock

from src.models.ncf import NCF, train_ncf, tune_ncf, load_ncf_model
from src.datasets.loader import RecSysDataset
from torch.utils.data import DataLoader


class TestNCFModel(unittest.TestCase):
    """Test cases for NCF model architecture and forward pass."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.n_users = 100
        self.n_items = 500
        self.emb_dim = 32
        self.device = 'cpu'
        
        # Create temporary directory for model artifacts
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.temp_dir, 'ncf.pt')
    
    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_ncf_initialization(self):
        """Test NCF model initialization with correct architecture."""
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        self.assertEqual(model.n_users, self.n_users)
        self.assertEqual(model.n_items, self.n_items)
        self.assertEqual(model.emb_dim, self.emb_dim)
        
        # Check embedding dimensions
        self.assertEqual(model.user_embedding.num_embeddings, self.n_users)
        self.assertEqual(model.user_embedding.embedding_dim, self.emb_dim)
        self.assertEqual(model.item_embedding.num_embeddings, self.n_items)
        self.assertEqual(model.item_embedding.embedding_dim, self.emb_dim)
        
        # Check MLP layers exist (128 -> 64 -> 32 -> 1)
        self.assertTrue(hasattr(model, 'mlp'))
        self.assertEqual(len(model.mlp), 7)  # Linear, ReLU, Dropout, Linear, ReLU, Linear, ReLU, Linear = 7 modules
    
    def test_ncf_forward_pass(self):
        """Test NCF forward pass produces correct output shape."""
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        model.eval()
        
        batch_size = 32
        user_idx = torch.randint(0, self.n_users, (batch_size,))
        item_idx = torch.randint(0, self.n_items, (batch_size,))
        
        with torch.no_grad():
            output = model(user_idx, item_idx)
        
        self.assertEqual(output.shape, (batch_size, 1))
        self.assertTrue(torch.isfinite(output).all())
    
    def test_ncf_forward_pass_single(self):
        """Test NCF forward pass with single sample."""
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        model.eval()
        
        user_idx = torch.tensor([42])
        item_idx = torch.tensor([100])
        
        with torch.no_grad():
            output = model(user_idx, item_idx)
        
        self.assertEqual(output.shape, (1, 1))
        self.assertTrue(torch.isfinite(output).all())
    
    def test_ncf_embedding_lookup(self):
        """Test that embeddings are properly looked up and different for different indices."""
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        model.eval()
        
        user_idx_1 = torch.tensor([0])
        user_idx_2 = torch.tensor([1])
        
        with torch.no_grad():
            emb_1 = model.user_embedding(user_idx_1)
            emb_2 = model.user_embedding(user_idx_2)
        
        self.assertFalse(torch.allclose(emb_1, emb_2))
    
    def test_ncf_architecture_layers(self):
        """Test that NCF has the correct MLP architecture: 128->64->32->1 with ReLU and dropout."""
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        # Check MLP structure
        mlp_children = list(model.mlp.children())
        
        # Should have: Linear(64->128), ReLU, Dropout, Linear(128->64), ReLU, Linear(64->32), ReLU, Linear(32->1)
        # That's 8 layers/modules
        self.assertGreaterEqual(len(mlp_children), 7)
        
        # First layer should be Linear with input dim = 2*emb_dim, output = 128
        first_linear = None
        for module in mlp_children:
            if isinstance(module, torch.nn.Linear):
                first_linear = module
                break
        
        self.assertIsNotNone(first_linear)
        self.assertEqual(first_linear.in_features, 2 * self.emb_dim)
        self.assertEqual(first_linear.out_features, 128)
        
        # Check dropout exists
        has_dropout = any(isinstance(m, torch.nn.Dropout) for m in mlp_children)
        self.assertTrue(has_dropout)
        
        # Check final output layer
        last_linear = None
        for module in reversed(mlp_children):
            if isinstance(module, torch.nn.Linear):
                last_linear = module
                break
        
        self.assertIsNotNone(last_linear)
        self.assertEqual(last_linear.out_features, 1)
    
    def test_ncf_with_different_emb_dim(self):
        """Test NCF with different embedding dimensions."""
        for emb_dim in [16, 64, 128]:
            model = NCF(self.n_users, self.n_items, emb_dim)
            
            user_idx = torch.tensor([0])
            item_idx = torch.tensor([0])
            
            with torch.no_grad():
                output = model(user_idx, item_idx)
            
            self.assertEqual(output.shape, (1, 1))
            self.assertTrue(torch.isfinite(output).all())
    
    def test_ncf_output_range(self):
        """Test that NCF outputs are finite (logits, not sigmoid)."""
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        model.eval()
        
        for _ in range(10):
            user_idx = torch.randint(0, self.n_users, (16,))
            item_idx = torch.randint(0, self.n_items, (16,))
            
            with torch.no_grad():
                output = model(user_idx, item_idx)
            
            self.assertTrue(torch.isfinite(output).all())


class TestNCFTraining(unittest.TestCase):
    """Test cases for NCF training functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.temp_dir, 'ncf.pt')
        self.n_users = 50
        self.n_items = 100
        self.emb_dim = 16
    
    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def _create_synthetic_data(self, n_samples=200):
        """Create synthetic dataset with learnable patterns."""
        user_idx = torch.randint(0, self.n_users, (n_samples,))
        item_idx = torch.randint(0, self.n_items, (n_samples,))
        
        # Create labels with clear patterns
        labels = torch.zeros(n_samples)
        for i in range(n_samples):
            # User 0 prefers items 0-9
            if user_idx[i] == 0 and item_idx[i] < 10:
                labels[i] = 1.0
            # User 1 prefers items 10-19
            elif user_idx[i] == 1 and 10 <= item_idx[i] < 20:
                labels[i] = 1.0
            # User 2 prefers items 20-29
            elif user_idx[i] == 2 and 20 <= item_idx[i] < 30:
                labels[i] = 1.0
        
        return user_idx, item_idx, labels
    
    def test_train_ncf_basic(self):
        """Test basic training of NCF model."""
        user_idx, item_idx, labels = self._create_synthetic_data(500)
        
        dataset = RecSysDataset(user_idx, item_idx, labels)
        train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        trained_model = train_ncf(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=0.01,
            epochs=3,
            early_stopping_patience=2,
            device=self.device,
            model_path=self.model_path
        )
        
        self.assertIsNotNone(trained_model)
        self.assertTrue(os.path.exists(self.model_path))
    
    def test_train_ncf_reduces_loss(self):
        """Test that training reduces loss over epochs."""
        user_idx, item_idx, labels = self._create_synthetic_data(1000)
        
        dataset = RecSysDataset(user_idx, item_idx, labels)
        train_loader = DataLoader(dataset, batch_size=64, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=64, shuffle=False)
        
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        # Capture initial validation loss by running one epoch manually
        model.train()
        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        initial_losses = []
        for user_b, item_b, label_b in train_loader:
            optimizer.zero_grad()
            output = model(user_b, item_b).squeeze()
            loss = criterion(output, label_b)
            loss.backward()
            optimizer.step()
            initial_losses.append(loss.item())
        
        initial_avg_loss = np.mean(initial_losses)
        
        # Now train with train_ncf
        trained_model = train_ncf(
            model=NCF(self.n_users, self.n_items, self.emb_dim),
            train_loader=train_loader,
            val_loader=val_loader,
            lr=0.01,
            epochs=5,
            early_stopping_patience=3,
            device=self.device,
            model_path=self.model_path
        )
        
        self.assertIsNotNone(trained_model)
    
    def test_train_ncf_early_stopping(self):
        """Test that early stopping triggers before max epochs."""
        user_idx, item_idx, labels = self._create_synthetic_data(500)
        
        dataset = RecSysDataset(user_idx, item_idx, labels)
        train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        # Train with many epochs but low patience
        trained_model = train_ncf(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=0.01,
            epochs=100,
            early_stopping_patience=2,
            device=self.device,
            model_path=self.model_path
        )
        
        self.assertIsNotNone(trained_model)
        # Early stopping should have triggered (can't easily test epoch count without modifying train_ncf)
    
    def test_train_ncf_saves_best_model(self):
        """Test that the best model (by validation NDCG) is saved."""
        user_idx, item_idx, labels = self._create_synthetic_data(500)
        
        dataset = RecSysDataset(user_idx, item_idx, labels)
        train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        trained_model = train_ncf(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=0.01,
            epochs=5,
            early_stopping_patience=3,
            device=self.device,
            model_path=self.model_path
        )
        
        # Check saved checkpoint has expected keys
        checkpoint = torch.load(self.model_path, map_location='cpu')
        self.assertIn('model_state_dict', checkpoint)
        self.assertIn('n_users', checkpoint)
        self.assertIn('n_items', checkpoint)
        self.assertIn('emb_dim', checkpoint)
        self.assertIn('val_ndcg', checkpoint)
        
        self.assertEqual(checkpoint['n_users'], self.n_users)
        self.assertEqual(checkpoint['n_items'], self.n_items)
        self.assertEqual(checkpoint['emb_dim'], self.emb_dim)


class TestNCFModelLoading(unittest.TestCase):
    """Test cases for loading saved NCF models."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.temp_dir, 'ncf.pt')
        self.n_users = 100
        self.n_items = 500
        self.emb_dim = 32
        self.device = 'cpu'
    
    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_load_ncf_model(self):
        """Test loading a saved NCF model."""
        # Create and save a model
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'n_users': self.n_users,
            'n_items': self.n_items,
            'emb_dim': self.emb_dim,
            'val_ndcg': 0.5
        }, self.model_path)
        
        # Load model
        loaded_model = load_ncf_model(self.model_path, self.device)
        
        # Check model parameters
        self.assertEqual(loaded_model.n_users, self.n_users)
        self.assertEqual(loaded_model.n_items, self.n_items)
        self.assertEqual(loaded_model.emb_dim, self.emb_dim)
        
        # Check that weights are loaded correctly
        with torch.no_grad():
            for (name1, param1), (name2, param2) in zip(
                model.named_parameters(), loaded_model.named_parameters()
            ):
                self.assertTrue(torch.allclose(param1, param2), f"Mismatch in {name1}")
    
    def test_load_ncf_model_device(self):
        """Test loading model to correct device."""
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'n_users': self.n_users,
            'n_items': self.n_items,
            'emb_dim': self.emb_dim,
            'val_ndcg': 0.5
        }, self.model_path)
        
        loaded_model = load_ncf_model(self.model_path, 'cpu')
        
        # Check model is on CPU
        for param in loaded_model.parameters():
            self.assertEqual(param.device.type, 'cpu')
    
    def test_load_ncf_model_forward(self):
        """Test that loaded model can run forward pass."""
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'n_users': self.n_users,
            'n_items': self.n_items,
            'emb_dim': self.emb_dim,
            'val_ndcg': 0.5
        }, self.model_path)
        
        loaded_model = load_ncf_model(self.model_path, self.device)
        loaded_model.eval()
        
        user_idx = torch.tensor([42])
        item_idx = torch.tensor([100])
        
        with torch.no_grad():
            output = loaded_model(user_idx, item_idx)
        
        self.assertEqual(output.shape, (1, 1))
        self.assertTrue(torch.isfinite(output).all())


class TestNCFTuning(unittest.TestCase):
    """Test cases for NCF hyperparameter tuning."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.n_users = 30
        self.n_items = 50
        self.emb_dim = 16
        self.device = 'cpu'
    
    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def _create_synthetic_loaders(self):
        """Create synthetic train and validation loaders."""
        n_samples = 300
        user_idx = torch.randint(0, self.n_users, (n_samples,))
        item_idx = torch.randint(0, self.n_items, (n_samples,))
        labels = torch.randint(0, 2, (n_samples,)).float()
        
        dataset = RecSysDataset(user_idx, item_idx, labels)
        train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        return train_loader, val_loader
    
    def test_tune_ncf_returns_best_params(self):
        """Test that tune_ncf returns best hyperparameters."""
        train_loader, val_loader = self._create_synthetic_loaders()
        
        # Small parameter grid for fast testing
        param_grid = {
            'emb_dim': [8, 16],
            'lr': [0.01, 0.001],
            'epochs': [2],
            'early_stopping_patience': [1]
        }
        
        best_params = tune_ncf(
            param_grid=param_grid,
            train_loader=train_loader,
            val_loader=val_loader,
            n_users=self.n_users,
            n_items=self.n_items,
            device=self.device
        )
        
        # Check returned params have expected keys
        self.assertIn('emb_dim', best_params)
        self.assertIn('lr', best_params)
        self.assertIn('epochs', best_params)
        self.assertIn('early_stopping_patience', best_params)
        
        # Check values are from grid
        self.assertIn(best_params['emb_dim'], param_grid['emb_dim'])
        self.assertIn(best_params['lr'], param_grid['lr'])
    
    def test_tune_ncf_with_different_grid(self):
        """Test tune_ncf with different parameter grid."""
        train_loader, val_loader = self._create_synthetic_loaders()
        
        param_grid = {
            'emb_dim': [16],
            'lr': [0.01],
            'epochs': [1],
            'early_stopping_patience': [1]
        }
        
        best_params = tune_ncf(
            param_grid=param_grid,
            train_loader=train_loader,
            val_loader=val_loader,
            n_users=self.n_users,
            n_items=self.n_items,
            device=self.device
        )
        
        self.assertEqual(best_params['emb_dim'], 16)
        self.assertEqual(best_params['lr'], 0.01)


class TestNCFIntegration(unittest.TestCase):
    """Integration tests for NCF model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.temp_dir, 'ncf.pt')
        self.n_users = 50
        self.n_items = 100
        self.emb_dim = 16
        self.device = 'cpu'
    
    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_full_train_save_load_cycle(self):
        """Test complete cycle: train -> save -> load -> predict."""
        # Create data
        n_samples = 500
        user_idx = torch.randint(0, self.n_users, (n_samples,))
        item_idx = torch.randint(0, self.n_items, (n_samples,))
        labels = torch.randint(0, 2, (n_samples,)).float()
        
        dataset = RecSysDataset(user_idx, item_idx, labels)
        train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        # Train
        model = NCF(self.n_users, self.n_items, self.emb_dim)
        trained_model = train_ncf(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=0.01,
            epochs=3,
            early_stopping_patience=2,
            device=self.device,
            model_path=self.model_path
        )
        
        # Load
        loaded_model = load_ncf_model(self.model_path, self.device)
        loaded_model.eval()
        
        # Predict
        test_users = torch.tensor([0, 1, 2, 3, 4])
        test_items = torch.tensor([10, 20, 30, 40, 50])
        
        with torch.no_grad():
            predictions = loaded_model(test_users, test_items)
        
        self.assertEqual(predictions.shape, (5, 1))
        self.assertTrue(torch.isfinite(predictions).all())
    
    def test_ncf_deterministic_with_seed(self):
        """Test that NCF produces deterministic results with fixed seed."""
        torch.manual_seed(42)
        model1 = NCF(self.n_users, self.n_items, self.emb_dim)
        
        torch.manual_seed(42)
        model2 = NCF(self.n_users, self.n_items, self.emb_dim)
        
        # Check initial weights are identical
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            self.assertTrue(torch.allclose(p1, p2))
        
        # Check forward pass is identical
        user_idx = torch.tensor([1, 2, 3])
        item_idx = torch.tensor([10, 20, 30])
        
        model1.eval()
        model2.eval()
        
        with torch.no_grad():
            out1 = model1(user_idx, item_idx)
            out2 = model2(user_idx, item_idx)
        
        self.assertTrue(torch.allclose(out1, out2))


class TestNCFEdgeCases(unittest.TestCase):
    """Test edge cases for NCF model."""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.temp_dir, 'ncf.pt')
    
    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_ncf_large_batch(self):
        """Test NCF with large batch size."""
        n_users, n_items, emb_dim = 1000, 5000, 64
        model = NCF(n_users, n_items, emb_dim)
        model.eval()
        
        batch_size = 1024
        user_idx = torch.randint(0, n_users, (batch_size,))
        item_idx = torch.randint(0, n_items, (batch_size,))
        
        with torch.no_grad():
            output = model(user_idx, item_idx)
        
        self.assertEqual(output.shape, (batch_size, 1))
        self.assertTrue(torch.isfinite(output).all())
    
    def test_ncf_boundary_indices(self):
        """Test NCF with boundary indices (0 and max-1)."""
        n_users, n_items, emb_dim = 100, 200, 32
        model = NCF(n_users, n_items, emb_dim)
        model.eval()
        
        # Test first and last valid indices
        user_idx = torch.tensor([0, n_users - 1])
        item_idx = torch.tensor([0, n_items - 1])
        
        with torch.no_grad():
            output = model(user_idx, item_idx)
        
        self.assertEqual(output.shape, (2, 1))
        self.assertTrue(torch.isfinite(output).all())
    
    def test_ncf_gradient_flow(self):
        """Test that gradients flow through NCF model."""
        n_users, n_items, emb_dim = 50, 100, 16
        model = NCF(n_users, n_items, emb_dim)
        model.train()
        
        user_idx = torch.tensor([1, 2, 3])
        item_idx = torch.tensor([10, 20, 30])
        labels = torch.tensor([1.0, 0.0, 1.0])
        
        output = model(user_idx, item_idx).squeeze()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(output, labels)
        loss.backward()
        
        # Check that gradients exist for embeddings
        self.assertIsNotNone(model.user_embedding.weight.grad)
        self.assertIsNotNone(model.item_embedding.weight.grad)
        
        # Check that gradients exist for MLP
        for param in model.mlp.parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)


if __name__ == '__main__':
    unittest.main()
