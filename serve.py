#!/usr/bin/env python3
"""serve.py - the recommendation API and dashboard, using the models saved by run_pipeline.py.

Run from the project folder (after run_pipeline.py has finished):
    python serve.py
then open http://127.0.0.1:8000

Endpoints (same paths the dashboard uses):
    GET  /                                 dashboard page
    GET  /recommendations/trending?k=10&days=7
    GET  /recommendations/{user_id}?k=10&model=hybrid   (hybrid|popularity|mf|ncf|content)
    GET  /recommendations/similar/{item_id}?k=10
    GET  /evaluation                       test-set scores saved by run_pipeline.py
    POST /interactions                     record a view / addtocart / transaction
    POST /admin/retrain                    header X-Admin-Key must equal ADMIN_KEY in .env
    GET  /admin/retrain/status

Users with no history in the training data get trending items (cold start).
"""
import hmac
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import run_pipeline as rp
from src.config import load_config
from src.preprocessing.load_data import load_events, load_item_properties
from src.preprocessing.clean_encode import process_events
from src.datasets.split import time_based_split
from src.models.mf import MatrixFactorization
from src.models.ncf import NCF

ROOT = Path(__file__).resolve().parent
DASH_DIR = ROOT / "api" / "web" / "dashboard"
VALID_EVENTS = {"view", "addtocart", "transaction"}
MODEL_ALIASES = {"hybrid": "hybrid", "popularity": "pop", "pop": "pop", "mf": "mf", "ncf": "ncf",
                 "content": "content"}


def load_dotenv(path=ROOT / ".env"):
    """Tiny .env reader (KEY=VALUE lines). Real environment variables win. Never prints values."""
    try:
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


load_dotenv()


# ---------------------------------------------------------------- loading
class State:
    pass


def load_state():
    cfg = load_config()
    paths = cfg.paths
    raw_dir = rp.cfg_get(paths, "raw_data", "data/raw")
    processed_dir = rp.cfg_get(paths, "processed", "data/processed")
    models_dir = rp.cfg_get(paths, "models", "saved_models")
    db_path = rp.cfg_get(paths, "db", "data/recsys.db")

    for f in ["mf.pt", "ncf.pt", "popularity.pt", "content.pt", "hybrid.json"]:
        if not os.path.exists(os.path.join(models_dir, f)):
            raise RuntimeError(f"{os.path.join(models_dir, f)} is missing - run run_pipeline.py first.")

    st = State()
    st.db_path = db_path
    events = load_events(os.path.join(raw_dir, "events_100k.csv"), row_limit=cfg.row_limit)
    item_props = load_item_properties(os.path.join(raw_dir, "item_properties_100k.csv"))
    # Same cleaning and encoding as the pipeline, so the indices match the trained models.
    os.makedirs(processed_dir, exist_ok=True)
    df = process_events(events, os.path.join(processed_dir, "mappings"))
    split = cfg.split
    train_df, _, _ = time_based_split(
        df, train_frac=float(rp.cfg_get(split, "train", 0.7)), val_frac=float(rp.cfg_get(split, "val", 0.15)))

    st.n_users = int(df["user_idx"].max()) + 1
    st.n_items = int(df["item_idx"].max()) + 1
    um = df[["visitorid", "user_idx"]].drop_duplicates()
    im = df[["itemid", "item_idx"]].drop_duplicates()
    st.user_to_idx = dict(zip(um["visitorid"].astype(np.int64).tolist(), um["user_idx"].tolist()))
    st.item_to_idx = dict(zip(im["itemid"].astype(np.int64).tolist(), im["item_idx"].tolist()))
    st.idx_to_item = np.zeros(st.n_items, dtype=np.int64)
    st.idx_to_item[im["item_idx"].to_numpy()] = im["itemid"].to_numpy(np.int64)

    # Latest value per item (live inference uses the newest row overall).
    def latest(prop):
        p = item_props[item_props["property"] == prop].sort_values("timestamp")
        return p.drop_duplicates("itemid", keep="last")

    av = latest("available")
    st.unavailable_raw = set(av.loc[av["value"].astype(str).isin(["0", "0.0"]), "itemid"].astype(np.int64).tolist())
    ct = latest("categoryid")
    ct = ct.assign(cat=pd.to_numeric(ct["value"], errors="coerce")).dropna(subset=["cat"])
    st.category = dict(zip(ct["itemid"].astype(np.int64).tolist(), ct["cat"].astype(np.int64).tolist()))

    train_items = np.sort(train_df["item_idx"].unique()).astype(np.int64)
    ok = ~np.isin(st.idx_to_item[train_items], list(st.unavailable_raw))
    st.cand = train_items[ok]
    st.pos_of_item = np.full(st.n_items, -1, dtype=np.int64)
    st.pos_of_item[st.cand] = np.arange(len(st.cand))

    st.train_users = set(train_df["user_idx"].unique().tolist())
    st.seen = {int(u): g["item_idx"].to_numpy(np.int64) for u, g in df.groupby("user_idx")}

    # Models
    def load_net(cls, name):
        ck = torch.load(os.path.join(models_dir, name), map_location="cpu")
        m = cls(ck["n_users"], ck["n_items"], ck["emb_dim"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m

    mf = load_net(MatrixFactorization, "mf.pt")
    ncf = load_net(NCF, "ncf.pt")
    pop = torch.load(os.path.join(models_dir, "popularity.pt"), map_location="cpu")["item_scores"].numpy()
    F = torch.load(os.path.join(models_dir, "content.pt"), map_location="cpu")["item_features"].numpy()
    import json
    with open(os.path.join(models_dir, "hybrid.json")) as f:
        st.weights = json.load(f)
    tu, ti, tw = rp.positive_pairs(train_df)
    st.F = F
    st.Fn = F / np.where(np.linalg.norm(F, axis=1, keepdims=True) == 0, 1, np.linalg.norm(F, axis=1, keepdims=True))
    st.fns = {
        "pop": lambda users, cand: np.tile(pop[cand], (len(users), 1)),
        "mf": rp.model_scores(mf),
        "ncf": rp.model_scores(ncf),
        "content": rp.content_scorer(F, tu, ti, tw),
    }
    st.fns["hybrid"] = rp.hybrid_fn(st.weights, st.fns)

    # Trending data: weighted events with their time
    st.events = df[["timestamp", "itemid", "weight"]].copy()
    st.max_ts = st.events["timestamp"].max()
    print(f"Loaded: {len(df)} events, {st.n_users} users, {st.n_items} items, "
          f"{len(st.cand)} recommendable items. Weights: {st.weights}", flush=True)
    return st


STATE: Optional[State] = None
STATE_LOCK = threading.Lock()
RETRAIN = {"running": False, "status": "idle", "message": "", "finished_at": None}


def item_row(st, raw_id, score):
    return {"item_id": int(raw_id), "score": float(score), "category_id": st.category.get(int(raw_id))}


def trending(st, k, days):
    cutoff = st.max_ts - pd.Timedelta(days=days)
    w = st.events[st.events["timestamp"] >= cutoff].groupby("itemid")["weight"].sum().sort_values(ascending=False)
    out = []
    for raw, score in w.items():
        if int(raw) in st.unavailable_raw:
            continue
        out.append(item_row(st, raw, score))
        if len(out) >= k:
            break
    return out


def recommend_user(st, user_idx, k, model):
    users = np.array([user_idx], dtype=np.int64)
    s = st.fns[model](users, st.cand)
    s = s.copy()
    seen = st.pos_of_item[st.seen.get(user_idx, np.zeros(0, np.int64))]
    s[0, seen[seen >= 0]] = -np.inf
    k = min(k, len(st.cand))
    top = np.argpartition(-s[0], k - 1)[:k]
    top = top[np.argsort(-s[0][top])]
    return [item_row(st, st.idx_to_item[st.cand[j]], s[0][j]) for j in top if np.isfinite(s[0][j])]


def similar(st, item_idx, k):
    sims = st.Fn[st.cand] @ st.Fn[item_idx]
    sims = np.where(st.cand == item_idx, -np.inf, sims)
    k = min(k, len(st.cand))
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return [item_row(st, st.idx_to_item[st.cand[j]], sims[j]) for j in top if np.isfinite(sims[j])]


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app):
    global STATE
    STATE = load_state()
    yield


app = FastAPI(title="Recommendation API", version="2.0", lifespan=lifespan)


def need_state():
    if STATE is None:
        raise HTTPException(503, "Models are still loading")
    return STATE


@app.get("/", include_in_schema=False)
def dashboard():
    index = DASH_DIR / "index.html"
    if not index.exists():
        return JSONResponse({"detail": "api/web/dashboard/index.html not found"}, status_code=404)
    return FileResponse(index)


@app.get("/dashboard.js", include_in_schema=False)
@app.get("/static/dashboard.js", include_in_schema=False)
def dash_js():
    return FileResponse(DASH_DIR / "dashboard.js", media_type="application/javascript")


@app.get("/dashboard.css", include_in_schema=False)
@app.get("/static/dashboard.css", include_in_schema=False)
def dash_css():
    return FileResponse(DASH_DIR / "dashboard.css", media_type="text/css")


@app.get("/recommendations/trending")
def get_trending(k: int = 10, days: int = 7):
    st = need_state()
    k = max(1, min(k, 50))
    days = max(1, min(days, 365))
    return {"items": trending(st, k, days), "window_days": days}


@app.get("/recommendations/similar/{item_id}")
def get_similar(item_id: int, k: int = 10):
    st = need_state()
    k = max(1, min(k, 50))
    idx = st.item_to_idx.get(item_id)
    if idx is None:
        return {"item_id": item_id, "items": []}
    return {"item_id": item_id, "items": similar(st, idx, k)}


@app.get("/recommendations/{user_id}")
def get_user(user_id: int, k: int = 10, model: str = "hybrid"):
    st = need_state()
    k = max(1, min(k, 50))
    key = MODEL_ALIASES.get(model.lower())
    if key is None:
        raise HTTPException(400, f"model must be one of {sorted(set(MODEL_ALIASES))}")
    idx = st.user_to_idx.get(user_id)
    # A user is "known" only if they have history in the TRAINING data; others get trending.
    if idx is None or idx not in st.train_users:
        return {"user_id": user_id, "items": trending(st, k, 7), "model": "trending", "cold_start": True}
    return {"user_id": user_id, "items": recommend_user(st, idx, k, key), "model": model, "cold_start": False}


@app.get("/evaluation")
def get_evaluation():
    st = need_state()
    try:
        con = sqlite3.connect(st.db_path)
        rows = con.execute("SELECT model_name, metric, k, value, dataset_split FROM evaluation_results "
                           "ORDER BY model_name, metric, k").fetchall()
        con.close()
    except sqlite3.Error:
        rows = []
    return {"results": [{"model": r[0], "metric": r[1], "k": int(r[2]), "value": float(r[3]), "split": r[4]}
                        for r in rows]}


class InteractionRequest(BaseModel):
    visitorid: int
    itemid: int
    event: str
    timestamp_ms: Optional[int] = None


@app.post("/interactions")
def post_interaction(req: InteractionRequest):
    st = need_state()
    if req.event not in VALID_EVENTS:
        raise HTTPException(400, f"event must be one of {sorted(VALID_EVENTS)}")
    ts = req.timestamp_ms if req.timestamp_ms is not None else int(time.time() * 1000)
    con = sqlite3.connect(st.db_path)
    con.execute("CREATE TABLE IF NOT EXISTS interactions "
                "(timestamp_ms INTEGER, visitorid INTEGER, itemid INTEGER, event TEXT, "
                "UNIQUE(timestamp_ms, visitorid, itemid, event))")
    con.execute("INSERT OR IGNORE INTO interactions VALUES (?,?,?,?)", (ts, req.visitorid, req.itemid, req.event))
    con.commit()
    con.close()
    return {"success": True, "visitorid": req.visitorid, "itemid": req.itemid,
            "event": req.event, "timestamp_ms": ts}


def _retrain_job():
    global STATE
    try:
        proc = subprocess.run([sys.executable, str(ROOT / "run_pipeline.py")], cwd=str(ROOT),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            RETRAIN.update(status="failed", message=(proc.stdout + proc.stderr)[-500:])
        else:
            new = load_state()
            with STATE_LOCK:
                STATE = new
            RETRAIN.update(status="done", message="Models retrained and reloaded")
    except Exception as e:
        RETRAIN.update(status="failed", message=str(e)[:500])
    finally:
        RETRAIN.update(running=False, finished_at=time.time())


@app.post("/admin/retrain")
def post_retrain(x_admin_key: Optional[str] = Header(default=None)):
    expected = os.environ.get("ADMIN_KEY", "")
    if not expected:
        raise HTTPException(503, "Retraining is disabled: ADMIN_KEY is not set in .env")
    if not x_admin_key or not hmac.compare_digest(x_admin_key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid admin key")
    with STATE_LOCK:
        if RETRAIN["running"]:
            raise HTTPException(409, "Retraining is already running")
        RETRAIN.update(running=True, status="running", message="", finished_at=None)
    threading.Thread(target=_retrain_job, daemon=True).start()
    return {"status": "started", "message": "Retraining started"}


@app.get("/admin/retrain/status")
def retrain_status():
    return dict(RETRAIN)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
