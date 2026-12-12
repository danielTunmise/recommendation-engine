# How to use it

First, once: install the free add-ons it uses:

    python -m pip install -r requirements.txt

## Run the Pipeline

Before starting the API, run the full training pipeline once:

    python run_pipeline.py

This single command loads config, loads and cleans the raw CSVs, initializes SQLite, splits the data, trains all models (popularity, matrix factorization, neural CF, content-based, hybrid), runs final evaluation on the held-out test set, and saves model artifacts to `saved_models/`.

## Run the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.

### API Endpoints

- `GET /recommendations/trending?k=10&days=7` - Get trending products
- `GET /recommendations/{user_id}?k=10&model=hybrid` - Get user recommendations
- `GET /recommendations/similar/{item_id}?k=10` - Get similar items
- `GET /evaluation` - Get model comparison results
- `POST /interactions` - Log user interactions
- `POST /admin/retrain` - Retrain models (requires admin key)

## Run Tests

```bash
python -m unittest discover -s . -p 'test*.py'
```

Or using pytest:

```bash
pytest
```

## Use the Dashboard

Open your browser and navigate to:

```
http://localhost:8000/
```

The dashboard provides:
- User Recommendations: Enter a user ID to get personalized recommendations
- Trending Products: View currently trending items
- Similar Products: Find items similar to a given product
- Model Comparison: See performance metrics for all models
