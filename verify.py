#!/usr/bin/env python3
"""verify.py - checks the finished project on the real data. Run from the project folder:
    pip install httpx      (once)
    python verify.py
Prints PASS/FAIL per check and a summary. It does not change any data or models."""
import json
import os
import sqlite3
import sys

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append((True, name, detail or ""))
    except Exception as e:  # noqa
        results.append((False, name, f"{type(e).__name__}: {e}"))
    ok, _, d = results[-1]
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({d})" if d else ""), flush=True)


METRICS = ["precision@10", "recall@10", "ndcg@10", "map@10", "hit_rate@10"]
MODELS = ["popularity", "mf", "ncf", "content", "hybrid"]


def files():
    for f in ["mf.pt", "ncf.pt", "popularity.pt", "content.pt", "hybrid.json", "results.json"]:
        assert os.path.exists(os.path.join("saved_models", f)), f + " missing"


def scores():
    r = json.load(open(os.path.join("saved_models", "results.json")))
    assert set(r) >= set(MODELS), f"models found: {sorted(r)}"
    for m in MODELS:
        for k in METRICS:
            assert isinstance(r[m][k], float) and 0 <= r[m][k] <= 1, (m, k)
    return "best NDCG@10: " + max(MODELS, key=lambda m: r[m]["ndcg@10"])


def sqlite_rows():
    con = sqlite3.connect("data/recsys.db")
    rows = con.execute("select distinct model_name from evaluation_results where dataset_split='test'").fetchall()
    names = {r[0] for r in rows}
    assert names >= {"pop", "mf", "ncf", "content", "hybrid"}, names
    n = con.execute("select count(*) from evaluation_results where dataset_split='test'").fetchone()[0]
    return f"{n} rows"


def api_checks():
    from fastapi.testclient import TestClient
    import serve
    with TestClient(serve.app) as c:
        st = serve.STATE
        t = c.get("/recommendations/trending?k=5").json()
        check("trending returns items", lambda: (len(t["items"]) == 5 or 1 / 0, "5 items")[1])
        known = next(u for u, i in st.user_to_idx.items() if i in st.train_users and i in st.seen)
        for m in ["hybrid", "popularity", "mf", "ncf", "content"]:
            def f(m=m):
                r = c.get(f"/recommendations/{known}?k=10&model={m}").json()
                assert r["cold_start"] is False and len(r["items"]) == 10, r
                ids = [x["item_id"] for x in r["items"]]
                assert len(set(ids)) == 10
                return "10 items"
            check(f"user recommendations, model={m}", f)

        def cold():
            r = c.get("/recommendations/999999999?k=5").json()
            assert r["cold_start"] is True and len(r["items"]) == 5, r
        check("unknown visitor gets trending (cold start)", cold)

        def sim():
            it = t["items"][0]["item_id"]
            r = c.get(f"/recommendations/similar/{it}?k=5").json()
            assert len(r["items"]) == 5 and all(x["item_id"] != it for x in r["items"]), r
        check("similar products", sim)

        def ev():
            r = c.get("/evaluation").json()["results"]
            assert {x["model"] for x in r} >= {"pop", "mf", "ncf", "content", "hybrid"}
        check("evaluation endpoint", ev)

        def bad_model():
            assert c.get("/recommendations/1?model=nope").status_code == 400
        check("bad model name is rejected", bad_model)

        def bad_event():
            assert c.post("/interactions", json={"visitorid": 1, "itemid": 2, "event": "nope"}).status_code == 400
        check("bad interaction event is rejected", bad_event)

        def admin():
            code = c.post("/admin/retrain").status_code
            assert code in (401, 503), code
            code2 = c.post("/admin/retrain", headers={"X-Admin-Key": "wrong-key"}).status_code
            assert code2 in (401, 503), code2
        check("retrain refuses a missing or wrong key", admin)


def main():
    check("saved model files exist", files)
    check("saved scores are valid for all 5 models", scores)
    check("scores are in SQLite", sqlite_rows)
    try:
        api_checks()
    except Exception as e:
        results.append((False, "API start-up", f"{type(e).__name__}: {e}"))
        print("FAIL  API start-up  " + str(e))
    passed = sum(1 for ok, _, _ in results if ok)
    print(f"\n{passed} of {len(results)} checks passed")
    if os.path.exists("saved_models/results.json"):
        r = json.load(open("saved_models/results.json"))
        print("\nReal test scores (K=10):")
        for m in MODELS:
            if m in r:
                print(f"  {m:<11} NDCG {r[m]['ndcg@10']:.4f}  Precision {r[m]['precision@10']:.4f}  "
                      f"Recall {r[m]['recall@10']:.4f}  MAP {r[m]['map@10']:.4f}  HitRate {r[m]['hit_rate@10']:.4f}")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
