"""Final evaluation on the held-out test set.

Evaluates every model in ``models_dict`` plus the hybrid fusion exactly once on
the test ``DataLoader``.  For evaluation, item availability is derived from
``item_props_df`` restricted to rows dated strictly before ``train_cutoff_ts``;
an item is eligible only when its most recent such row reports ``available == 1``.
All five ranking metrics at ``K = 10`` are computed per user and macro-averaged,
then persisted to the ``evaluation_results`` SQLite table.
"""

from __future__ import annotations

import sqlite3
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import (
    hit_rate_at_k,
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

K = 10
DATASET_SPLIT = "test"

METRICS = (
    ("precision", precision_at_k),
    ("recall", recall_at_k),
    ("ndcg", ndcg_at_k),
    ("map", map_at_k),
    ("hit_rate", hit_rate_at_k),
)

_MODEL_ORDER = ("pop", "mf", "ncf", "content")


def _to_moment(value) -> pd.Timestamp:
    if isinstance(value, (bool, str, pd.Timestamp)):
        return pd.Timestamp(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return pd.to_datetime(float(value), unit="ms")
    return pd.Timestamp(value)


def _to_list(values) -> List:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().tolist()
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)


def evaluation_available_items(item_props_df: pd.DataFrame, train_cutoff_ts) -> Set[int]:
    """Item ids eligible for recommendation at evaluation time.

    Only item-property rows dated before the training cutoff are used.  An item
    is eligible when its most recent such row has ``value == 1``.
    """
    df = item_props_df.copy()
    ts = df["timestamp"]
    if pd.api.types.is_numeric_dtype(ts):
        ts = pd.to_datetime(ts, unit="ms", errors="coerce")
    else:
        ts = pd.to_datetime(ts, errors="coerce")
    df["timestamp"] = ts
    cutoff = _to_moment(train_cutoff_ts)
    df = df[df["timestamp"] < cutoff]
    if df.empty:
        return set()
    if "property" in df.columns and (df["property"] == "available").any():
        df = df[df["property"] == "available"]
    latest = df.sort_values("timestamp").groupby("itemid", as_index=False).tail(1)
    latest = latest.copy()
    latest["value"] = pd.to_numeric(latest["value"], errors="coerce")
    eligible = latest.loc[latest["value"].fillna(0.0) == 1.0, "itemid"]
    return {int(item) for item in eligible.unique()}


def test_user_relevance(test_loader) -> Tuple[Dict[int, Set[int]], Set[int]]:
    """Group positive test interactions by user; also return all tested items."""
    relevance: Dict[int, Set[int]] = {}
    all_items: Set[int] = set()
    for batch in test_loader:
        user_idx, item_idx, label = batch
        for u, i, l in zip(_to_list(user_idx), _to_list(item_idx), _to_list(label)):
            u, i = int(u), int(i)
            all_items.add(i)
            if int(l) > 0:
                relevance.setdefault(u, set()).add(i)
    return relevance, all_items


def _recommend_from_module(model, user_idx: int, item_pool: List[int]) -> List[int]:
    if not item_pool:
        return []
    model.eval()
    with torch.no_grad():
        users = torch.full((len(item_pool),), user_idx, dtype=torch.long)
        items = torch.tensor(item_pool, dtype=torch.long)
        try:
            scores = model(users, items)
        except TypeError:
            scores = model.forward(users, items)
    scores = scores.detach().cpu().numpy().ravel()
    order = np.argsort(-scores, kind="stable")
    return [int(item_pool[idx]) for idx in order]


def _recommend(model, model_name: str, user_idx: int, k: int,
               available_items: Set[int], item_pool: List[int]) -> List[int]:
    if hasattr(model, "recommend"):
        try:
            recs = model.recommend(user_idx, k, available_items)
            return [int(i) for i in _to_list(recs)][:k]
        except TypeError:
            pass
    if isinstance(model, torch.nn.Module):
        ranked = _recommend_from_module(model, user_idx, item_pool)
    else:
        ranked = []
    return [i for i in ranked if i in available_items][:k]


class _FallbackHybrid:
    """Rank-aggregation hybrid used when ``src.models.hybrid`` cannot be loaded."""

    def __init__(self, models_dict, weights=None):
        self.models = models_dict
        if weights is None:
            if models_dict:
                weights = {name: 1.0 / len(models_dict) for name in models_dict}
            else:
                weights = {}
        elif isinstance(weights, (list, tuple)):
            weights = {name: float(w) for name, w in zip(_MODEL_ORDER, weights)}
        self.weights = {str(name): float(w) for name, w in weights.items()}

    def recommend(self, user_idx, item_idx, k, available_items):
        scores: Dict[int, float] = {}
        for name, model in self.models.items():
            weight = self.weights.get(name, 0.0)
            if weight <= 0:
                continue
            recs = _recommend(model, name, int(user_idx), k, set(available_items), [])
            for rank, item in enumerate(recs):
                scores[item] = scores.get(item, 0.0) + weight / (rank + 1)
        ranked = sorted(scores, key=lambda item: -scores[item])
        return [i for i in ranked if i in available_items][:k]


def _load_hybrid_model(models_dict):
    try:
        from src.models.hybrid import HybridModel

        return HybridModel(models_dict)
    except Exception:
        return _FallbackHybrid(models_dict)


def _apply_hybrid_weights(hybrid, hybrid_weights) -> None:
    if hybrid_weights is None:
        return
    if isinstance(hybrid_weights, dict):
        weights = {str(name): float(w) for name, w in hybrid_weights.items()}
    else:
        weights = {name: float(w) for name, w in zip(_MODEL_ORDER, hybrid_weights)}
    if hasattr(hybrid, "set_weights"):
        hybrid.set_weights(weights)
    elif hasattr(hybrid, "weights"):
        hybrid.weights = weights
    elif hasattr(hybrid, "model_weights"):
        hybrid.model_weights = weights


def _evaluate_model(model, model_name: str, user_relevance: Dict[int, Set[int]],
                    k: int, available_items: Set[int], item_pool: List[int]) -> Dict[str, float]:
    sums = {name: 0.0 for name, _ in METRICS}
    counts = {name: 0 for name, _ in METRICS}
    for user_idx, relevant in user_relevance.items():
        if not relevant:
            continue
        recs = _recommend(model, model_name, user_idx, k, available_items, item_pool)
        recs = [i for i in recs if i in available_items]
        for metric_name, fn in METRICS:
            sums[metric_name] += float(fn(recs, relevant, k))
            counts[metric_name] += 1
    return {
        name: (sums[name] / counts[name] if counts[name] else 0.0)
        for name, _ in METRICS
    }


def _persist_results(db_path: str,
                     rows: List[Tuple[str, str, int, float, str]]) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS evaluation_results ("
            "model_name TEXT, metric TEXT, k INTEGER, value REAL, dataset_split TEXT)"
        )
        conn.execute(
            "DELETE FROM evaluation_results WHERE dataset_split = ?",
            (DATASET_SPLIT,),
        )
        conn.executemany(
            "INSERT INTO evaluation_results (model_name, metric, k, value, dataset_split) "
            "VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def run_final_evaluation(test_loader, models_dict, hybrid_weights, item_props_df,
                         train_cutoff_ts, db_path):
    """Run final evaluation on the test set and save metrics to SQLite.

    Parameters
    ----------
    test_loader:
        PyTorch DataLoader yielding ``(user_idx, item_idx, label)`` batches.
    models_dict:
        Trained models keyed by name (``pop``, ``mf``, ``ncf``, ``content``).
    hybrid_weights:
        Fusion weights for the hybrid model (dict or list in ``_MODEL_ORDER``).
    item_props_df:
        Full timestamped item-property history.
    train_cutoff_ts:
        Timestamp separating training from validation/test data.
    db_path:
        Path to the local SQLite database.

    Returns
    -------
    list of dict
        One row per model/metric combination with keys
        ``model_name, metric, k, value, dataset_split``.
    """
    available_items = evaluation_available_items(item_props_df, train_cutoff_ts)
    user_relevance, item_pool_set = test_user_relevance(test_loader)
    item_pool = sorted(item_pool_set)

    rows: List[Tuple[str, str, int, float, str]] = []
    for model_name, model in models_dict.items():
        metrics = _evaluate_model(
            model, model_name, user_relevance, K, available_items, item_pool
        )
        for metric_name, value in metrics.items():
            rows.append((model_name, metric_name, K, value, DATASET_SPLIT))

    try:
        hybrid = _load_hybrid_model(models_dict)
        _apply_hybrid_weights(hybrid, hybrid_weights)
        hybrid_metrics = _evaluate_model(
            hybrid, "hybrid", user_relevance, K, available_items, item_pool
        )
    except Exception:
        hybrid = _FallbackHybrid(models_dict, hybrid_weights)
        hybrid_metrics = _evaluate_model(
            hybrid, "hybrid", user_relevance, K, available_items, item_pool
        )
    for metric_name, value in hybrid_metrics.items():
        rows.append(("hybrid", metric_name, K, value, DATASET_SPLIT))

    _persist_results(db_path, rows)

    return [
        {
            "model_name": model_name,
            "metric": metric_name,
            "k": k,
            "value": value,
            "dataset_split": dataset_split,
        }
        for model_name, metric_name, k, value, dataset_split in rows
    ]

