"""Unit tests for src.evaluation.final.run_final_evaluation."""

import os
import sqlite3
import tempfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.final import (
    K,
    DATASET_SPLIT,
    evaluation_available_items,
    run_final_evaluation,
)


def _make_item_properties():
    return pd.DataFrame(
        {
            "timestamp": [1000, 1000, 1500, 2000, 1000, 3000],
            "itemid": [0, 1, 1, 2, 3, 0],
            "property": ["available"] * 6,
            "value": [1, 1, 0, 1, 1, 0],
        }
    )


def _make_test_loader():
    users = torch.tensor([0, 0, 1], dtype=torch.long)
    items = torch.tensor([0, 3, 0], dtype=torch.long)
    labels = torch.tensor([1, 1, 1], dtype=torch.long)
    return DataLoader(TensorDataset(users, items, labels), batch_size=3)


class RecordingModel:
    def __init__(self, recs):
        self.recs = list(recs)
        self.calls = []

    def recommend(self, user_idx, k, available_items):
        self.calls.append((int(user_idx), int(k), set(available_items)))
        return list(self.recs)


def _create_db(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE evaluation_results ("
        "model_name TEXT, metric TEXT, k INTEGER, value REAL, dataset_split TEXT)"
    )
    conn.commit()
    conn.close()


def test_available_items_respects_cutoff():
    props = _make_item_properties()
    # item 0: latest before cutoff is 1 (eligible, even though a later row says 0)
    # item 1: latest before cutoff is 0 (ineligible)
    # item 2: only has rows after the cutoff (ineligible)
    # item 3: latest before cutoff is 1 (eligible)
    available = evaluation_available_items(props, 1800)
    assert available == {0, 3}

    available_ts = evaluation_available_items(props, pd.Timestamp(1800, unit="ms"))
    assert available_ts == {0, 3}

    empty = evaluation_available_items(props.iloc[0:0], 1800)
    assert empty == set()


def test_run_final_evaluation_persists_all_models_and_metrics():
    props = _make_item_properties()
    loader = _make_test_loader()

    all_recs = [0, 1, 2, 3, 4]  # contains ineligible items 1, 2, 4
    models_dict = {
        "pop": RecordingModel(all_recs),
        "mf": RecordingModel(all_recs),
        "ncf": RecordingModel([1, 2, 4]),  # all ineligible -> empty after filtering
        "content": RecordingModel(all_recs),
    }
    hybrid_weights = {"pop": 0.4, "mf": 0.3, "ncf": 0.2, "content": 0.1}

    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        _create_db(db_path)
        result = run_final_evaluation(
            loader, models_dict, hybrid_weights, props, 1800, db_path
        )

        assert isinstance(result, list)
        assert len(result) == 5 * 5  # 5 models x 5 metrics
        expected_keys = {"model_name", "metric", "k", "value", "dataset_split"}
        assert all(set(row) == expected_keys for row in result)

        rows_by_model = {}
        for row in result:
            rows_by_model.setdefault(row["model_name"], []).append(row)

        assert set(rows_by_model) == {"pop", "mf", "ncf", "content", "hybrid"}
        for model_rows in rows_by_model.values():
            assert len(model_rows) == 5
            assert {row["metric"] for row in model_rows} == {
                "precision", "recall", "ndcg", "map", "hit_rate"
            }
            assert all(row["k"] == K for row in model_rows)
            assert all(row["dataset_split"] == DATASET_SPLIT for row in model_rows)
            assert all(isinstance(row["value"], float) for row in model_rows)
            assert all(0.0 <= row["value"] <= 1.0 for row in model_rows)

        # hit_rate is robust to the precision denominator convention.
        pop_hit = [r["value"] for r in rows_by_model["pop"] if r["metric"] == "hit_rate"][0]
        ncf_hit = [r["value"] for r in rows_by_model["ncf"] if r["metric"] == "hit_rate"][0]
        assert pop_hit == 1.0
        assert ncf_hit == 0.0

        # ineligible items must never be offered as candidates.
        for model in models_dict.values():
            for _, _, available in model.calls:
                assert available == {0, 3}

        # idempotent: re-running replaces rather than duplicates test rows.
        result2 = run_final_evaluation(
            loader, models_dict, hybrid_weights, props, 1800, db_path
        )
        assert len(result2) == 25

        conn = sqlite3.connect(db_path)
        try:
            count = conn.execute(
                "SELECT COUNT(*) FROM evaluation_results WHERE dataset_split = ?",
                (DATASET_SPLIT,),
            ).fetchone()[0]
            models = conn.execute(
                "SELECT DISTINCT model_name FROM evaluation_results "
                "WHERE dataset_split = ?",
                (DATASET_SPLIT,),
            ).fetchall()
        finally:
            conn.close()
        assert count == 25
        assert {m[0] for m in models} == {"pop", "mf", "ncf", "content", "hybrid"}
    finally:
        os.unlink(db_path)


def test_run_final_evaluation_with_empty_recommendations():
    """Test that evaluation handles models that return empty recommendations."""
    props = _make_item_properties()
    loader = _make_test_loader()

    # Model that always returns empty recommendations
    class EmptyModel:
        def recommend(self, user_idx, k, available_items):
            return []

    models_dict = {
        "empty": EmptyModel(),
    }
    hybrid_weights = {"empty": 1.0}

    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        _create_db(db_path)
        result = run_final_evaluation(
            loader, models_dict, hybrid_weights, props, 1800, db_path
        )

        assert isinstance(result, list)
        assert len(result) == 6  # 1 model + hybrid, each with 5 metrics
        assert all(row["value"] == 0.0 for row in result)  # All metrics should be 0
    finally:
        os.unlink(db_path)


def test_run_final_evaluation_filters_by_availability():
    """Test that ineligible items are filtered from recommendations."""
    props = _make_item_properties()
    loader = _make_test_loader()

    class TrackingModel:
        def __init__(self):
            self.recommendations = []

        def recommend(self, user_idx, k, available_items):
            self.recommendations.append((user_idx, available_items))
            # Return all items, including ineligible ones
            return [0, 1, 2, 3, 4]

    model = TrackingModel()
    models_dict = {"test_model": model}
    hybrid_weights = {"test_model": 1.0}

    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        _create_db(db_path)
        result = run_final_evaluation(
            loader, models_dict, hybrid_weights, props, 1800, db_path
        )

        # Check that the model was called with correct available items
        assert len(model.recommendations) > 0
        for _, available in model.recommendations:
            # Only items 0 and 3 should be available (eligible)
            assert available == {0, 3}
    finally:
        os.unlink(db_path)


def test_run_final_evaluation_returns_correct_structure():
    """Test that the return value has the correct structure."""
    props = _make_item_properties()
    loader = _make_test_loader()

    class SimpleModel:
        def recommend(self, user_idx, k, available_items):
            return []

    models_dict = {"simple": SimpleModel()}
    hybrid_weights = {"simple": 1.0}

    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        _create_db(db_path)
        result = run_final_evaluation(
            loader, models_dict, hybrid_weights, props, 1800, db_path
        )

        # Check structure
        assert isinstance(result, list)
        assert len(result) > 0
        assert all(isinstance(row, dict) for row in result)
        assert all("model_name" in row for row in result)
        assert all("metric" in row for row in result)
        assert all("k" in row for row in result)
        assert all("value" in row for row in result)
        assert all("dataset_split" in row for row in result)
    finally:
        os.unlink(db_path)


def test_run_final_evaluation_with_list_weights():
    """Test that hybrid_weights can be provided as a list."""
    props = _make_item_properties()
    loader = _make_test_loader()

    class SimpleModel:
        def recommend(self, user_idx, k, available_items):
            return []

    models_dict = {"pop": SimpleModel(), "mf": SimpleModel(), "ncf": SimpleModel(), "content": SimpleModel()}
    # Weights as list in order: pop, mf, ncf, content
    hybrid_weights = [0.25, 0.25, 0.25, 0.25]

    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        _create_db(db_path)
        result = run_final_evaluation(
            loader, models_dict, hybrid_weights, props, 1800, db_path
        )

        assert isinstance(result, list)
        assert len(result) == 5 * 5  # 5 models x 5 metrics
    finally:
        os.unlink(db_path)
