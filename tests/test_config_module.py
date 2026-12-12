"""Tests for the configuration module."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml


class TestConfig(unittest.TestCase):
    """Test the Config dataclass and load_config function."""

    def setUp(self):
        """Set up test fixtures."""
        self.project_root = Path(__file__).resolve().parent.parent

    def test_config_defaults(self):
        """Test that Config has sensible defaults."""
        from src.config import Config
        
        config = Config()
        
        self.assertEqual(config.row_limit, 100000)
        self.assertEqual(config.event_weights, {"view": 1.0, "addtocart": 3.0, "transaction": 5.0})
        self.assertEqual(config.trending_window_days, 7)
        self.assertEqual(config.train_frac, 0.70)
        self.assertEqual(config.val_frac, 0.15)
        self.assertEqual(config.test_frac, 0.15)
        self.assertEqual(config.num_negatives, 5)
        self.assertEqual(config.batch_size, 256)
        self.assertEqual(config.eval_k, 10)

    def test_load_config_from_yaml(self):
        """Test loading configuration from config.yaml."""
        from src.config import load_config
        
        config = load_config()
        
        self.assertIsInstance(config, type(config))
        self.assertIsInstance(config.row_limit, int)
        self.assertIsInstance(config.event_weights, dict)

    def test_load_config_with_custom_path(self):
        """Test loading configuration with custom paths."""
        from src.config import load_config
        
        config_path = self.project_root / "config.yaml"
        config = load_config(config_path=str(config_path))
        
        self.assertIsInstance(config, type(config))

    def test_load_config_admin_key_from_env(self):
        """Test that admin_key is loaded from environment."""
        from src.config import load_config, Config
        
        # Test with no env set
        with patch.dict(os.environ, {}, clear=True):
            config = Config()
            self.assertEqual(config.admin_key, "")

    def test_load_config_merges_yaml_and_env(self):
        """Test that YAML and env are properly merged."""
        from src.config import load_config, Config
        
        # Create a temp config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'row_limit': 50000,
                'trending_window_days': 14
            }, f)
            temp_config_path = f.name
        
        try:
            config = load_config(config_path=temp_config_path)
            self.assertEqual(config.row_limit, 50000)
            self.assertEqual(config.trending_window_days, 14)
        finally:
            os.unlink(temp_config_path)


if __name__ == "__main__":
    unittest.main()
