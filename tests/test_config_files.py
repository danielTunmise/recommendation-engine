import os
import unittest
import yaml


class TestConfigFiles(unittest.TestCase):
    """Test that config.yaml and .env.example exist and have correct structure."""
    
    def setUp(self):
        self.config_path = 'config.yaml'
        self.env_example_path = '.env.example'
    
    def test_config_yaml_exists(self):
        """Test that config.yaml exists."""
        self.assertTrue(os.path.exists(self.config_path), 
                       f"config.yaml not found at {self.config_path}")
    
    def test_env_example_exists(self):
        """Test that .env.example exists."""
        self.assertTrue(os.path.exists(self.env_example_path),
                       f".env.example not found at {self.env_example_path}")
    
    def test_config_yaml_structure(self):
        """Test that config.yaml has all required keys."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['row_limit', 'event_weights', 'paths', 'split', 
                        'model_hyperparameters', 'trending_weights', 'trending_window_days']
        
        for key in required_keys:
            self.assertIn(key, config, f"Missing required key: {key}")
    
    def test_event_weights_structure(self):
        """Test event_weights has view, addtocart, transaction."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        weights = config.get('event_weights', {})
        self.assertIn('view', weights)
        self.assertIn('addtocart', weights)
        self.assertIn('transaction', weights)
    
    def test_paths_structure(self):
        """Test paths has all required paths."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        paths = config.get('paths', {})
        self.assertIn('raw_data', paths)
        self.assertIn('processed', paths)
        self.assertIn('models', paths)
        self.assertIn('db', paths)
    
    def test_split_structure(self):
        """Test split has train, val, test fractions."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        split = config.get('split', {})
        self.assertIn('train', split)
        self.assertIn('val', split)
        self.assertIn('test', split)
        
        # Verify fractions sum to 1.0
        total = split['train'] + split['val'] + split['test']
        self.assertAlmostEqual(total, 1.0, places=2, 
                              msg="Split fractions must sum to 1.0")
    
    def test_model_hyperparameters_structure(self):
        """Test model_hyperparameters has required keys."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        hp = config.get('model_hyperparameters', {})
        required_hp = ['emb_dim', 'lr', 'epochs', 'early_stopping_patience', 
                      'dropout', 'batch_size']
        
        for key in required_hp:
            self.assertIn(key, hp, f"Missing hyperparameter: {key}")
    
    def test_trending_weights_structure(self):
        """Test trending_weights has view, addtocart, transaction."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        weights = config.get('trending_weights', {})
        self.assertIn('view', weights)
        self.assertIn('addtocart', weights)
        self.assertIn('transaction', weights)
    
    def test_row_limit_value(self):
        """Test row_limit is set correctly."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.assertEqual(config.get('row_limit'), 100000)
    
    def test_trending_window_days_value(self):
        """Test trending_window_days is set correctly."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.assertEqual(config.get('trending_window_days'), 7)
    
    def test_env_example_has_admin_key(self):
        """Test .env.example contains ADMIN_KEY placeholder."""
        with open(self.env_example_path, 'r') as f:
            content = f.read()
        
        self.assertIn('ADMIN_KEY=', content, 
                     ".env.example must contain ADMIN_KEY=")
    
    def test_env_example_no_actual_secret(self):
        """Test .env.example doesn't contain actual secret values."""
        with open(self.env_example_path, 'r') as f:
            content = f.read()
        
        # Should contain placeholder, not actual secret
        self.assertIn('your-secret-key-here', content,
                     ".env.example should contain placeholder value")


if __name__ == '__main__':
    unittest.main()
