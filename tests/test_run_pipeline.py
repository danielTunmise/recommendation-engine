import os
import unittest


class TestRunPipeline(unittest.TestCase):
    """Tests for run_pipeline.py orchestration script structure."""

    def setUp(self):
        self.pipeline_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'run_pipeline.py')

    def test_pipeline_file_exists(self):
        """Test that run_pipeline.py exists at project root."""
        self.assertTrue(os.path.exists(self.pipeline_path),
                        f"run_pipeline.py not found at {self.pipeline_path}")

    def test_pipeline_has_main(self):
        """Test that run_pipeline.py has a main function."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        self.assertIn('def main', content, "run_pipeline.py should have a main function")

    def test_pipeline_has_if_main_block(self):
        """Test that run_pipeline.py has if __name__ == '__main__' block."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        self.assertIn("__name__", content, "run_pipeline.py should have __name__ check")
        self.assertIn("main()", content, "run_pipeline.py should call main()")

    def test_pipeline_imports_config(self):
        """Test that run_pipeline.py imports from src.config."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        self.assertIn('src.config', content, "run_pipeline.py should import from src.config")
        self.assertIn('load_config', content, "run_pipeline.py should import load_config")

    def test_pipeline_imports_set_seed(self):
        """Test that run_pipeline.py imports set_seed from src.utils."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        self.assertIn('set_seed', content, "run_pipeline.py should import set_seed")
        self.assertIn('src.utils', content, "run_pipeline.py should import from src.utils")

    def test_pipeline_wraps_steps_in_try_except(self):
        """Test that run_pipeline.py wraps steps in try/except with fail-fast."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        self.assertIn('try:', content, "run_pipeline.py should use try/except")
        self.assertIn('except', content, "run_pipeline.py should use try/except")
        self.assertIn('sys.exit(1)', content, "run_pipeline.py should fail fast with sys.exit(1)")

    def test_pipeline_calls_all_required_steps(self):
        """Test that run_pipeline.py calls all pipeline steps in order."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        required_calls = [
            'load_config',
            'set_seed',
            'load_raw_data',
            'clean_and_encode',
            'init_db',
            'import_processed_data',
            'time_based_split',
            'negative_sampling',
            'create_dataloaders',
            'train_popularity',
            'train_mf',
            'train_ncf',
            'train_content',
            'train_hybrid',
            'run_final_evaluation',
        ]
        for call in required_calls:
            self.assertIn(call, content, f"run_pipeline.py should call {call}")

    def test_pipeline_uses_correct_config_paths(self):
        """Test that run_pipeline.py uses config.paths.db and config.paths.models per contract."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        self.assertIn('config.paths.db', content, "Should use config.paths.db per contract")
        self.assertIn('config.paths.models', content, "Should use config.paths.models per contract")
        self.assertNotIn('config.paths.database', content, "Should not use config.paths.database (contract violation)")
        self.assertNotIn('config.paths.model_dir', content, "Should not use config.paths.model_dir (contract violation)")

    def test_pipeline_hybrid_returns_single_model(self):
        """Test that train_hybrid is called expecting a single HybridModel return (not tuple)."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        # Should not unpack train_hybrid into two variables
        self.assertNotIn('hybrid_model, hybrid_weights = train_hybrid', content,
                         "train_hybrid returns HybridModel only, not a tuple")
        # Should load weights from JSON file
        self.assertIn('hybrid_weights.json', content,
                      "Should load hybrid weights from JSON file saved by train_hybrid")

    def test_pipeline_prints_metrics_table(self):
        """Test that run_pipeline.py prints the final metrics comparison table."""
        with open(self.pipeline_path, 'r') as f:
            content = f.read()
        self.assertIn('Precision@10', content, "Should print Precision@10")
        self.assertIn('Recall@10', content, "Should print Recall@10")
        self.assertIn('NDCG@10', content, "Should print NDCG@10")
        self.assertIn('MAP@10', content, "Should print MAP@10")
        self.assertIn('HitRate@10', content, "Should print HitRate@10")


if __name__ == '__main__':
    unittest.main()
