import glob, json, os
import numpy as np
import pandas as pd
K = 10
sh = os.environ.get("AAC_SHUFFLE_TARGET", "0") == "1"
here = os.path.dirname(os.path.abspath(__file__))
f = glob.glob(os.path.join(here, "**", "events.csv"), recursive=True)
if not f:
    raise SystemExit("events.csv not found in project")
df = pd.read_csv(f[0])
ts = "timestamp" if "timestamp" in df.columns else "timestamp_ms"
df = df[[ts, "itemid"]].sort_values(ts).reset_index(drop=True)
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut].copy(), df.iloc[cut:]
if sh:
    rng = np.random.default_rng(0)
    it = train["itemid"].unique()
    train["itemid"] = train["itemid"].map(dict(zip(it, rng.permutation(it))))
top = set(train["itemid"].value_counts().index[:K])
model = float(test["itemid"].isin(top).mean())
base = K / train["itemid"].nunique()
json.dump({"metric": "hit_rate@10", "model": model, "baseline": base,
           "higher_is_better": True, "train_rows": len(train),
           "test_rows": len(test), "split": "time",
           "target_shuffled": sh},
          open("metrics.json", "w", encoding="utf-8"))
