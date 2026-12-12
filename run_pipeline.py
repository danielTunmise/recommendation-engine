#!/usr/bin/env python3
"""run_pipeline.py - runs the recommendation pipeline on the real files in data/raw.

Steps: load -> clean and encode -> split by time -> train popularity, matrix
factorization and neural CF -> evaluate on the TEST split once -> save models
and results.

Run from the project folder:   python run_pipeline.py

Also runs a content-based model (item categories) and a hybrid that blends all four
with weights tuned on the VALIDATION split.
"""
import json
import os
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import load_config
from src.utils import set_seed
from src.preprocessing.load_data import (
    load_events,
    load_item_properties,
    load_category_tree,
)
from src.preprocessing.clean_encode import process_events
from src.datasets.split import time_based_split
from src.models.mf import MatrixFactorization
from src.models.ncf import NCF

K = 10
NUM_NEGATIVES = 4
MAX_EVAL_USERS = 3000
MAX_TUNE_USERS = 800
WEIGHT_GRID = [
    {"pop": 0.25, "mf": 0.25, "ncf": 0.25, "content": 0.25},
    {"pop": 0.1, "mf": 0.4, "ncf": 0.3, "content": 0.2},
    {"pop": 0.1, "mf": 0.3, "ncf": 0.4, "content": 0.2},
    {"pop": 0.4, "mf": 0.2, "ncf": 0.2, "content": 0.2},
    {"pop": 0.2, "mf": 0.2, "ncf": 0.2, "content": 0.4},
    {"pop": 0.05, "mf": 0.45, "ncf": 0.45, "content": 0.05},
    {"pop": 0.15, "mf": 0.35, "ncf": 0.35, "content": 0.15},
]
METRIC_NAMES = ["precision@10", "recall@10", "ndcg@10", "map@10", "hit_rate@10"]
HEADERS = ["Precision@10", "Recall@10", "NDCG@10", "MAP@10", "HitRate@10"]


def cfg_get(obj, key, default=None):
    """Read a setting from a dict or an object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def step(message):
    print("\n" + "=" * 60)
    print("STEP: " + message)
    print("=" * 60, flush=True)


# ---------------------------------------------------------------- metrics
def metrics_at_k(ranked, relevant, k=K):
    """precision, recall, ndcg, map, hit rate for one user (binary relevance)."""
    top = list(ranked[:k])
    hits = [1 if item in relevant else 0 for item in top]
    n_hit = sum(hits)
    precision = n_hit / k
    recall = n_hit / len(relevant)
    dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
    idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(relevant), k)))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    ap, running = 0.0, 0
    for r, h in enumerate(hits):
        if h:
            running += 1
            ap += running / (r + 1)
    ap = ap / min(len(relevant), k)
    hit = 1.0 if n_hit > 0 else 0.0
    return precision, recall, ndcg, ap, hit


# ---------------------------------------------------------------- data prep
def positive_pairs(df):
    """One row per (user, item), keeping the strongest event weight."""
    g = df.groupby(["user_idx", "item_idx"], as_index=False)["weight"].max()
    return (
        g["user_idx"].to_numpy(np.int64),
        g["item_idx"].to_numpy(np.int64),
        g["weight"].to_numpy(np.float32),
    )


def build_samples(users, items, weights, n_items, item_pool, rng, num_neg):
    """Positives (label 1) plus random negatives (label 0), as flat arrays."""
    n = len(users)
    pos_keys = set((users * n_items + items).tolist())
    neg_users = np.repeat(users, num_neg)
    neg_items = rng.choice(item_pool, size=n * num_neg)
    keys = neg_users * n_items + neg_items
    bad = np.fromiter((k in pos_keys for k in keys.tolist()), dtype=bool, count=len(keys))
    if bad.any():  # draw again once, then drop anything that still collides
        neg_items[bad] = rng.choice(item_pool, size=int(bad.sum()))
        keys = neg_users * n_items + neg_items
        bad = np.fromiter((k in pos_keys for k in keys.tolist()), dtype=bool, count=len(keys))
    keep = ~bad
    neg_users, neg_items = neg_users[keep], neg_items[keep]
    u = np.concatenate([users, neg_users])
    i = np.concatenate([items, neg_items])
    y = np.concatenate([np.ones(n, np.float32), np.zeros(len(neg_users), np.float32)])
    w = np.concatenate([weights, np.ones(len(neg_users), np.float32)])
    return (
        torch.as_tensor(u),
        torch.as_tensor(i),
        torch.as_tensor(y),
        torch.as_tensor(w),
    )


# ---------------------------------------------------------------- training
def train_model(model, name, tr, va, hp, seed):
    epochs = int(cfg_get(hp, "epochs", 10))
    patience = int(cfg_get(hp, "early_stopping_patience", 3))
    lr = float(cfg_get(hp, "lr", 0.001))
    bs = int(cfg_get(hp, "batch_size", 256))

    has_sigmoid = any(isinstance(m, nn.Sigmoid) for m in model.modules())
    if has_sigmoid:
        print(f"  ({name} already ends in a sigmoid, so BCELoss is used)")
        base_loss = nn.BCELoss(reduction="none")
    else:
        base_loss = nn.BCEWithLogitsLoss(reduction="none")

    def loss_fn(out, y):
        out = out.view(-1)
        if has_sigmoid:
            out = out.clamp(1e-6, 1 - 1e-6)
        return base_loss(out, y)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = len(tr[0])
    best, best_state, bad = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, generator=gen)
        total, wsum = 0.0, 0.0
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            u, i, y, w = tr[0][idx], tr[1][idx], tr[2][idx], tr[3][idx]
            opt.zero_grad()
            loss = (loss_fn(model(u, i), y) * w).sum() / w.sum()
            loss.backward()
            opt.step()
            total += loss.item() * w.sum().item()
            wsum += w.sum().item()
        train_loss = total / wsum

        val_loss = float("nan")
        if va is not None:
            model.eval()
            vt, vw = 0.0, 0.0
            with torch.no_grad():
                for start in range(0, len(va[0]), 4096):
                    sl = slice(start, start + 4096)
                    l = loss_fn(model(va[0][sl], va[1][sl]), va[2][sl]) * va[3][sl]
                    vt += l.sum().item()
                    vw += va[3][sl].sum().item()
            val_loss = vt / vw
        print(f"  {name} epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  ({time.time() - t0:.0f}s)", flush=True)

        if va is not None:
            if val_loss < best:
                best, bad = val_loss, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    print(f"  early stopping at epoch {epoch}")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


# ---------------------------------------------------------------- evaluation
def latest_unavailable_ids(item_props, cutoff_ms):
    """Raw item ids whose latest 'available' value (before the cutoff) is 0."""
    a = item_props[(item_props["property"] == "available") & (item_props["timestamp"] <= cutoff_ms)]
    a = a.sort_values("timestamp").drop_duplicates("itemid", keep="last")
    return set(a.loc[a["value"].astype(str).isin(["0", "0.0"]), "itemid"].tolist())


def model_scores(model):
    @torch.no_grad()
    def fn(users_chunk, cand_items):
        u = torch.as_tensor(users_chunk).repeat_interleave(len(cand_items))
        i = torch.as_tensor(cand_items).repeat(len(users_chunk))
        s = model(u, i).reshape(len(users_chunk), len(cand_items))
        return s.numpy().astype(np.float64)
    return fn


def evaluate(score_fn, eval_users, relevance, cand_items, pos_of_item, seen_by_user):
    """Rank every candidate item for each user and average the five metrics."""
    sums = np.zeros(5)
    chunk = max(1, 400_000 // len(cand_items))
    for start in range(0, len(eval_users), chunk):
        users = eval_users[start:start + chunk]
        s = score_fn(users, cand_items)
        for row, u in enumerate(users):
            seen = pos_of_item[seen_by_user.get(u, np.zeros(0, np.int64))]
            s[row, seen[seen >= 0]] = -np.inf
        top = np.argpartition(-s, K, axis=1)[:, :K]
        vals = np.take_along_axis(s, top, 1)
        top = np.take_along_axis(top, np.argsort(-vals, axis=1), 1)
        recs = cand_items[top]
        for row, u in enumerate(users):
            sums += np.array(metrics_at_k(recs[row].tolist(), relevance[u]))
    return sums / len(eval_users)



# ---------------------------------------------------------------- content + hybrid
def build_category_features(item_props, cat_tree, cutoff_ms, item_map, n_items):
    """Item x category matrix: 1 for the item's latest category and all its parents.
    Uses only property rows up to the training cutoff. Returns (matrix, n_items_with_category)."""
    parent = {}
    for c, p in zip(cat_tree["categoryid"].tolist(), cat_tree["parentid"].tolist()):
        if pd.notna(c) and pd.notna(p):
            parent[int(c)] = int(p)

    def chain(c):
        out, seen = [c], {c}
        while c in parent and parent[c] not in seen:
            c = parent[c]
            out.append(c)
            seen.add(c)
        return out

    cp = item_props[(item_props["property"] == "categoryid") & (item_props["timestamp"] <= cutoff_ms)]
    cp = cp.sort_values("timestamp").drop_duplicates("itemid", keep="last")
    cp = cp.assign(cat=pd.to_numeric(cp["value"], errors="coerce")).dropna(subset=["cat"])
    cat_of_raw = dict(zip(cp["itemid"].astype(np.int64).tolist(), cp["cat"].astype(np.int64).tolist()))
    pairs = []
    for raw, idx in zip(item_map["itemid"].tolist(), item_map["item_idx"].tolist()):
        if int(raw) in cat_of_raw:
            pairs.append((int(idx), chain(cat_of_raw[int(raw)])))
    cols = sorted({c for _, ch in pairs for c in ch})
    col_of = {c: j for j, c in enumerate(cols)}
    F = np.zeros((n_items, max(1, len(cols))), dtype=np.float32)
    for idx, ch in pairs:
        for c in ch:
            F[idx, col_of[c]] = 1.0
    return F, len(pairs)


def content_scorer(F, tu, ti, tw):
    """Score = cosine(user's category profile, item's category vector).
    The profile is the weighted sum of category vectors of the items the user had in TRAINING."""
    norms = np.linalg.norm(F, axis=1, keepdims=True)
    Fn = F / np.where(norms == 0, 1, norms)

    def fn(users_chunk, cand_items):
        users_chunk = np.asarray(users_chunk)
        mask = np.isin(tu, users_chunk)
        rows = np.searchsorted(users_chunk, tu[mask])  # users_chunk must be sorted
        P = np.zeros((len(users_chunk), F.shape[1]), dtype=np.float32)
        np.add.at(P, rows, tw[mask][:, None] * F[ti[mask]])
        pn = np.linalg.norm(P, axis=1, keepdims=True)
        P = P / np.where(pn == 0, 1, pn)
        return (P @ Fn[cand_items].T).astype(np.float64)
    return fn


def minmax_rows(s):
    mn, mx = s.min(1, keepdims=True), s.max(1, keepdims=True)
    rng = mx - mn
    return np.where(rng > 0, (s - mn) / np.where(rng > 0, rng, 1), 0.0)


def hybrid_fn(weights, fns):
    """Weighted sum of min-max normalised scores (each model normalised per user)."""
    def fn(users_chunk, cand_items):
        out = 0.0
        for name, w in weights.items():
            out = out + w * minmax_rows(fns[name](users_chunk, cand_items))
        return out
    return fn


def cached_fns(fns, users, cand_items):
    """Score each model once for a fixed user set, so many weight settings can be tried quickly."""
    users = np.asarray(users)
    mats = {}
    for name, f in fns.items():
        parts = []
        step_n = max(1, 400_000 // len(cand_items))
        for st in range(0, len(users), step_n):
            parts.append(minmax_rows(f(users[st:st + step_n], cand_items)).astype(np.float32))
        mats[name] = np.concatenate(parts)

    def make(name):
        def fn(users_chunk, cand):
            return mats[name][np.searchsorted(users, users_chunk)].astype(np.float64)
        return fn
    return {n: make(n) for n in mats}


def save_results(db_path, rows):
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE IF NOT EXISTS evaluation_results "
                "(model_name TEXT, metric TEXT, k INTEGER, value REAL, dataset_split TEXT)")
    con.execute("DELETE FROM evaluation_results WHERE dataset_split='test' "
                "AND model_name IN ('pop','mf','ncf','content','hybrid')")
    con.executemany("INSERT INTO evaluation_results VALUES (?,?,?,?,?)", rows)
    con.commit()
    con.close()


# ---------------------------------------------------------------- main
def main():
    started = time.time()

    step("Load configuration")
    cfg = load_config()
    paths = cfg.paths
    raw_dir = cfg_get(paths, "raw_data", "data/raw")
    processed_dir = cfg_get(paths, "processed", "data/processed")
    models_dir = cfg_get(paths, "models", "saved_models")
    db_path = cfg_get(paths, "db", "data/recsys.db")
    hp = cfg.model_hyperparameters
    seed = int(getattr(cfg, "seed", 42))
    print(f"row_limit={cfg.row_limit}  raw_dir={raw_dir}  models_dir={models_dir}  db={db_path}")
    set_seed(seed)
    rng = np.random.default_rng(seed)
    print(f"Random seed: {seed}")

    step("Load the real CSV files")
    events = load_events(os.path.join(raw_dir, "events_100k.csv"), row_limit=cfg.row_limit)
    item_props = load_item_properties(os.path.join(raw_dir, "item_properties_100k.csv"))
    cat_tree = load_category_tree(os.path.join(raw_dir, "category_tree.csv"))
    print(f"Rows loaded: events={len(events)}, item_properties={len(item_props)}, categories={len(cat_tree)}")
    if len(events) < 1000:
        raise SystemExit("Too few events loaded - is this the real data?")

    step("Clean and encode IDs")
    os.makedirs(processed_dir, exist_ok=True)
    df = process_events(events, os.path.join(processed_dir, "mappings"))
    n_users = int(df["user_idx"].max()) + 1
    n_items = int(df["item_idx"].max()) + 1
    print(f"Events after cleaning: {len(df)}  users: {n_users}  items: {n_items}")
    print("Event weights:", df.groupby("event")["weight"].first().to_dict())

    step("Split by time (train / validation / test)")
    split = cfg.split
    train_df, val_df, test_df = time_based_split(
        df, train_frac=float(cfg_get(split, "train", 0.7)), val_frac=float(cfg_get(split, "val", 0.15)))
    print(f"Split sizes: train={len(train_df)}  validation={len(val_df)}  test={len(test_df)}")
    assert train_df["timestamp"].max() <= val_df["timestamp"].min(), "time leak: train after validation"
    assert val_df["timestamp"].max() <= test_df["timestamp"].min(), "time leak: validation after test"
    print("Time order check passed (no future data in training).")

    train_users = set(train_df["user_idx"].unique().tolist())
    train_items = np.sort(train_df["item_idx"].unique()).astype(np.int64)
    test_users_all = set(test_df["user_idx"].unique().tolist())
    print(f"Users in training: {len(train_users)}  items in training: {len(train_items)}")
    print(f"Test users: {len(test_users_all)}, of which also seen in training: "
          f"{len(test_users_all & train_users)}  (the rest are new users no model can personalise)")

    step("Availability (latest value before the training cutoff)")
    cutoff = train_df["timestamp"].max()
    if getattr(cutoff, "tzinfo", None) is not None:
        cutoff = cutoff.tz_convert(None)
    cutoff_ms = int((cutoff - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1))
    unavailable_raw = latest_unavailable_ids(item_props, cutoff_ms)
    item_map = df[["itemid", "item_idx"]].drop_duplicates()
    unavailable_idx = set(item_map.loc[item_map["itemid"].isin(unavailable_raw), "item_idx"].tolist())
    cand_items = np.array([i for i in train_items.tolist() if i not in unavailable_idx], dtype=np.int64)
    print(f"Items marked unavailable: {len(unavailable_idx)}  recommendable items: {len(cand_items)}")
    pos_of_item = np.full(n_items, -1, dtype=np.int64)
    pos_of_item[cand_items] = np.arange(len(cand_items))

    step("Build training samples (positives plus random negatives)")
    tu, ti, tw = positive_pairs(train_df)
    tr = build_samples(tu, ti, tw, n_items, train_items, rng, NUM_NEGATIVES)
    print(f"Training samples: {len(tr[0])}  ({len(tu)} positive pairs + negatives)")
    vu, vi, vw = positive_pairs(val_df)
    ok = np.isin(vu, np.fromiter(train_users, dtype=np.int64)) & np.isin(vi, train_items)
    va = None
    if ok.sum() > 0:
        va = build_samples(vu[ok], vi[ok], vw[ok], n_items, train_items, rng, NUM_NEGATIVES)
        print(f"Validation samples (known users and items only): {len(va[0])}")
    else:
        print("No usable validation samples - training without early stopping.")

    os.makedirs(models_dir, exist_ok=True)
    emb_dim = int(cfg_get(hp, "emb_dim", 32))
    trained = {}

    step("Train matrix factorization")
    mf = MatrixFactorization(n_users, n_items, emb_dim)
    trained["mf"] = train_model(mf, "MF", tr, va, hp, seed)
    torch.save({"state_dict": trained["mf"].state_dict(), "n_users": n_users,
                "n_items": n_items, "emb_dim": emb_dim}, os.path.join(models_dir, "mf.pt"))
    print("Saved", os.path.join(models_dir, "mf.pt"))

    step("Train neural collaborative filtering")
    ncf = NCF(n_users, n_items, emb_dim)
    trained["ncf"] = train_model(ncf, "NCF", tr, va, hp, seed)
    torch.save({"state_dict": trained["ncf"].state_dict(), "n_users": n_users,
                "n_items": n_items, "emb_dim": emb_dim}, os.path.join(models_dir, "ncf.pt"))
    print("Saved", os.path.join(models_dir, "ncf.pt"))

    step("Popularity baseline")
    pop = np.zeros(n_items, dtype=np.float64)
    np.add.at(pop, train_df["item_idx"].to_numpy(np.int64), train_df["weight"].to_numpy(np.float64))
    torch.save({"item_scores": torch.as_tensor(pop)}, os.path.join(models_dir, "popularity.pt"))
    top5 = np.argsort(-pop)[:5].tolist()
    print("Most popular item indices:", top5)
    print("Saved", os.path.join(models_dir, "popularity.pt"))

    step("Final evaluation on the held-out TEST set (done once)")
    relevance = {}
    for u, grp in test_df.groupby("user_idx"):
        rel = set(grp["item_idx"].tolist()) & set(cand_items.tolist())
        if rel and u in train_users:
            relevance[int(u)] = rel
    eval_users = np.array(sorted(relevance), dtype=np.int64)
    if len(eval_users) > MAX_EVAL_USERS:
        eval_users = np.sort(rng.choice(eval_users, MAX_EVAL_USERS, replace=False))
    if len(eval_users) == 0:
        raise SystemExit("No test users with history and recommendable test items - cannot evaluate.")
    print(f"Users evaluated: {len(eval_users)} (known from training, with at least one recommendable test item)")
    seen_by_user = {int(u): g["item_idx"].to_numpy(np.int64)
                    for u, g in train_df.groupby("user_idx") if int(u) in set(eval_users.tolist())}

    def pop_scores(users_chunk, cand):
        return np.tile(pop[cand], (len(users_chunk), 1))

    step("Content-based model (item categories, built from data before the training cutoff)")
    F, n_with_cat = build_category_features(item_props, cat_tree, cutoff_ms, item_map, n_items)
    print(f"Items with a known category: {n_with_cat} of {len(item_map)}   category columns: {F.shape[1]}")
    cand_with_cat = int((F[cand_items].sum(1) > 0).sum())
    print(f"Recommendable items that have a category: {cand_with_cat} of {len(cand_items)}")
    content_fn = content_scorer(F, tu, ti, tw)
    torch.save({"item_features": torch.as_tensor(F)}, os.path.join(models_dir, "content.pt"))
    print("Saved", os.path.join(models_dir, "content.pt"))

    fns = {"pop": pop_scores, "mf": model_scores(trained["mf"]),
           "ncf": model_scores(trained["ncf"]), "content": content_fn}

    step("Hybrid: choose blend weights on the VALIDATION split")
    val_rel = {}
    cand_set = set(cand_items.tolist())
    for u, grp in val_df.groupby("user_idx"):
        rel = set(grp["item_idx"].tolist()) & cand_set
        if rel and u in train_users:
            val_rel[int(u)] = rel
    val_users = np.array(sorted(val_rel), dtype=np.int64)
    if len(val_users) > MAX_TUNE_USERS:
        val_users = np.sort(rng.choice(val_users, MAX_TUNE_USERS, replace=False))
    print(f"Validation users used for tuning: {len(val_users)}")
    val_seen = {int(u): g["item_idx"].to_numpy(np.int64)
                for u, g in train_df.groupby("user_idx") if int(u) in set(val_users.tolist())}
    best_w, best_v = None, -1.0
    if len(val_users) > 0:
        vc = cached_fns(fns, val_users, cand_items)
        for w in WEIGHT_GRID:
            v = evaluate(hybrid_fn(w, vc), val_users, val_rel, cand_items, pos_of_item, val_seen)[2]
            print(f"  weights {w}  validation NDCG@10 = {v:.4f}")
            if v > best_v:
                best_w, best_v = w, v
    else:
        best_w = WEIGHT_GRID[0]
        print("No validation users - using equal weights.")
    print("Chosen weights:", best_w)
    with open(os.path.join(models_dir, "hybrid.json"), "w") as f:
        json.dump(best_w, f, indent=2)
    fns["hybrid"] = hybrid_fn(best_w, fns)

    results = {}
    for key, name in [("pop", "popularity"), ("mf", "mf"), ("ncf", "ncf"),
                      ("content", "content"), ("hybrid", "hybrid")]:
        t0 = time.time()
        results[key] = evaluate(fns[key], eval_users, relevance, cand_items, pos_of_item, seen_by_user)
        print(f"  evaluated {name} ({time.time() - t0:.0f}s)", flush=True)

    step("Final results (test set, K=10)")
    label = {"pop": "popularity", "mf": "mf", "ncf": "ncf", "content": "content", "hybrid": "hybrid"}
    head = f"{'Model':<14}" + "".join(f"{h:<14}" for h in HEADERS)
    print(head)
    print("-" * len(head))
    rows = []
    for key in ["pop", "mf", "ncf", "content", "hybrid"]:
        print(f"{label[key]:<14}" + "".join(f"{v:<14.4f}" for v in results[key]))
        for m, v in zip(METRIC_NAMES, results[key]):
            rows.append((key, m, K, float(v), "test"))
    best = max(results, key=lambda k: results[k][2])
    print(f"\nBest NDCG@10 among the models run: {label[best]}")
    print(f"Rows loaded: {len(events)}   Split: {len(train_df)} / {len(val_df)} / {len(test_df)}"
          f"   Users evaluated: {len(eval_users)}")

    with open(os.path.join(models_dir, "results.json"), "w") as f:
        json.dump({label[k]: dict(zip(METRIC_NAMES, map(float, v))) for k, v in results.items()}, f, indent=2)
    print("Saved", os.path.join(models_dir, "results.json"))
    try:
        save_results(db_path, rows)
        print("Saved results to", db_path)
    except Exception as e:  # the JSON file above is still saved
        print("WARNING: could not save results to SQLite:", e)

    print(f"\nPipeline finished in {(time.time() - started) / 60:.1f} minutes.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n!!! PIPELINE FAILED: {e} !!!")
        sys.exit(1)