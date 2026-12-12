import os
import pickle
import tempfile
import unittest

import numpy as np

from src.models.hybrid import HybridModel, tune_hybrid_weights, save_hybrid_artifact


class MockModel:
    """Mock model for testing."""

    def __init__(self, scores_dict=None):
        self.scores_dict = scores_dict or {}

    def __call__(self, user_idx, item_idx):
        return self.scores_dict.get((user_idx, item_idx), 0.5)

    def recommend(self, user_idx, k, available_items):
        items = sorted(available_items)[:k]
        return [{'item_idx': item, 'score': 0.5} for item in items]


class TestHybridModel(unittest.TestCase):
    """Tests for HybridModel class."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.available_items = {0, 1, 2, 3, 4}

        self.mock_pop = MockModel()
        self.mock_mf = MockModel()
        self.mock_ncf = MockModel()
        self.mock_content = MockModel()

        self.models_dict = {
            'pop': self.mock_pop,
            'mf': self.mock_mf,
            'ncf': self.mock_ncf,
            'content': self.mock_content
        }

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_with_weights(self):
        weights = {'pop': 0.4, 'mf': 0.3, 'ncf': 0.2, 'content': 0.1}
        model = HybridModel(self.models_dict, weights)

        self.assertEqual(model.weights['pop'], 0.4)
        self.assertEqual(model.weights['mf'], 0.3)
        self.assertEqual(model.weights['ncf'], 0.2)
        self.assertEqual(model.weights['content'], 0.1)

    def test_init_without_weights(self):
        model = HybridModel(self.models_dict)

        expected_weight = 1.0 / 4
        self.assertAlmostEqual(model.weights['pop'], expected_weight)
        self.assertAlmostEqual(model.weights['mf'], expected_weight)
        self.assertAlmostEqual(model.weights['ncf'], expected_weight)
        self.assertAlmostEqual(model.weights['content'], expected_weight)

    def test_recommend_returns_correct_format(self):
        model = HybridModel(self.models_dict)
        item_indices = np.array([0, 1, 2, 3, 4])

        recommendations = model.recommend(0, item_indices, 3, self.available_items)

        self.assertIsInstance(recommendations, list)
        self.assertEqual(len(recommendations), 3)

        for rec in recommendations:
            self.assertIn('item_idx', rec)
            self.assertIn('score', rec)
            self.assertIsInstance(rec['item_idx'], int)
            self.assertIsInstance(rec['score'], float)

    def test_recommend_respects_available_items(self):
        model = HybridModel(self.models_dict)
        item_indices = np.array([0, 1, 2, 3, 4, 5, 6])
        available_items = {0, 2, 4}

        recommendations = model.recommend(0, item_indices, 5, available_items)

        for rec in recommendations:
            self.assertIn(rec['item_idx'], available_items)

    def test_recommend_empty_available_items(self):
        model = HybridModel(self.models_dict)
        item_indices = np.array([0, 1, 2])

        recommendations = model.recommend(0, item_indices, 5, set())

        self.assertEqual(len(recommendations), 0)

    def test_save_and_load(self):
        model = HybridModel(self.models_dict, {'pop': 0.5, 'mf': 0.5})
        path = os.path.join(self.temp_dir, 'hybrid_model.pkl')

        model.save(path)
        self.assertTrue(os.path.exists(path))

        loaded_model = HybridModel.load(path, self.models_dict)
        self.assertEqual(loaded_model.weights['pop'], 0.5)
        self.assertEqual(loaded_model.weights['mf'], 0.5)

    def test_normalize_scores(self):
        model = HybridModel(self.models_dict)

        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        normalized = model._normalize_scores(scores)

        expected = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        np.testing.assert_array_almost_equal(normalized, expected)

    def test_normalize_scores_constant(self):
        model = HybridModel(self.models_dict)

        scores = np.array([5.0, 5.0, 5.0])
        normalized = model._normalize_scores(scores)

        np.testing.assert_array_almost_equal(normalized, np.array([1.0, 1.0, 1.0]))


class TestTuneHybridWeights(unittest.TestCase):
    """Tests for tune_hybrid_weights function."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.available_items = {0, 1, 2, 3, 4}

        self.mock_pop = MockModel()
        self.mock_mf = MockModel()
        self.mock_ncf = MockModel()
        self.mock_content = MockModel()

        self.models_dict = {
            'pop': self.mock_pop,
            'mf': self.mock_mf,
            'ncf': self.mock_ncf,
            'content': self.mock_content
        }

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_tune_returns_dict(self):
        class MockDataLoader:
            def __iter__(self):
                for i in range(5):
                    yield (np.array([i]), np.array([i % 5]), np.array([1]))

        val_loader = MockDataLoader()

        weights = tune_hybrid_weights(
            self.models_dict, val_loader, self.available_items,
            save_path=os.path.join(self.temp_dir, 'hybrid.pt')
        )

        self.assertIsInstance(weights, dict)
        self.assertIn('pop', weights)
        self.assertIn('mf', weights)
        self.assertIn('ncf', weights)
        self.assertIn('content', weights)

    def test_tune_weights_sum_to_one(self):
        class MockDataLoader:
            def __iter__(self):
                for i in range(5):
                    yield (np.array([i]), np.array([i % 5]), np.array([1]))

        val_loader = MockDataLoader()

        weights = tune_hybrid_weights(
            self.models_dict, val_loader, self.available_items,
            save_path=os.path.join(self.temp_dir, 'hybrid.pt')
        )

        total = sum(weights.values())
        self.assertAlmostEqual(total, 1.0, places=5)

    def test_tune_with_custom_grid(self):
        class MockDataLoader:
            def __iter__(self):
                for i in range(5):
                    yield (np.array([i]), np.array([i % 5]), np.array([1]))

        val_loader = MockDataLoader()
        custom_grid = [{'pop': 0.5, 'mf': 0.5, 'ncf': 0.0, 'content': 0.0}]

        weights = tune_hybrid_weights(
            self.models_dict, val_loader, self.available_items,
            weight_grid=custom_grid,
            save_path=os.path.join(self.temp_dir, 'hybrid.pt')
        )

        self.assertEqual(weights['pop'], 0.5)
        self.assertEqual(weights.get('mf', 0.0), 0.5)

    def test_tune_saves_artifact(self):
        class MockDataLoader:
            def __iter__(self):
                for i in range(5):
                    yield (np.array([i]), np.array([i % 5]), np.array([1]))

        val_loader = MockDataLoader()
        save_path = os.path.join(self.temp_dir, 'hybrid.pt')

        tune_hybrid_weights(
            self.models_dict, val_loader, self.available_items,
            save_path=save_path
        )

        self.assertTrue(os.path.exists(save_path))

        with open(save_path, 'rb') as f:
            data = pickle.load(f)

        self.assertIn('weights', data)
        self.assertIn('model_names', data)


class TestSaveHybridArtifact(unittest.TestCase):
    """Tests for save_hybrid_artifact function."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_artifact(self):
        models_dict = {
            'pop': MockModel(),
            'mf': MockModel(),
            'ncf': MockModel(),
            'content': MockModel()
        }
        model = HybridModel(models_dict, {
            'pop': 0.25, 'mf': 0.25, 'ncf': 0.25, 'content': 0.25
        })

        path = os.path.join(self.temp_dir, 'hybrid.pt')
        save_hybrid_artifact(model, path)

        self.assertTrue(os.path.exists(path))

        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.assertIn('weights', data)
        self.assertIn('model_names', data)


if __name__ == '__main__':
    unittest.main()
