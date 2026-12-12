# Recommendation Engine v2

A product recommendation engine built for internal testing using collaborative filtering, content-based methods, and hybrid approaches.

## Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment

```bash
cp .env.example .env
```

Edit `.env` and set your `ADMIN_KEY`:

```
ADMIN_KEY=your-secret-admin-key-here
```

## Run the Pipeline

### 1. Load Data

```bash
python -m src.preprocessing.load_data
```

This loads and validates the CSV files, respecting the row limit from config.

### 2. Clean and Encode

```bash
python -m src.preprocessing.clean_encode
```

This removes invalid/duplicate rows, converts timestamps, and encodes visitorid/itemid to dense integer indices.

### 3. Setup SQLite Database

```bash
python -m src.preprocessing.sqlite_setup
```

This creates the local SQLite database and imports processed data.

### 4. Split Data and Negative Sample

```bash
python -m src.datasets.split
```

This performs time-based 70/15/15 train/validation/test split and adds negative samples for training.

### 5. Train Models

Train individual models:

```bash
# Popularity baseline
python -m src.models.popularity

# Matrix Factorization
python -m src.models.mf

# Neural Collaborative Filtering
python -m src.models.ncf

# Content-based model
python -m src.models.content
```

Train hybrid model (automatically tunes weights on validation data):

```bash
python -m src.models.hybrid
```

### 6. Run Final Evaluation

```bash
python -m src.evaluation.final
```

This evaluates all models on the test set exactly once and saves results to SQLite.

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

## Project Structure

```
├── config.yaml              # Configuration file
├── .env.example             # Environment variables template
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── data/                    # Input data files
│   ├── events_100k.csv
│   ├── item_properties_100k.csv
│   └── category_tree.csv
├── src/
│   ├── config.py            # Configuration loader
│   ├── preprocessing/
│   │   ├── load_data.py     # Data loading
│   │   ├── clean_encode.py  # Cleaning and encoding
│   │   └── sqlite_setup.py  # Database setup
│   ├── datasets/
│   │   ├── split.py         # Train/val/test split
│   │   └── loader.py        # PyTorch DataLoader
│   ├── models/
│   │   ├── popularity.py    # Popularity baseline
│   │   ├── mf.py            # Matrix Factorization
│   │   ├── ncf.py           # Neural Collaborative Filtering
│   │   ├── content.py       # Content-based model
│   │   ├── hybrid.py        # Hybrid fusion model
│   │   └── cold_start.py    # Cold-start handling
│   ├── evaluation/
│   │   └── final.py         # Final evaluation
│   └── inference/
│       └── engine.py        # Inference engine
├── api/
│   ├── main.py              # FastAPI application
│   ├── auth.py              # Authentication
│   ├── database.py          # Database layer
│   ├── schemas.py           # Pydantic schemas
│   ├── services/
│   │   └── recommendation_service.py
│   └── web/
│       ├── dashboard.py     # Dashboard HTML/JS/CSS
│       └── static/          # Static assets
├── tests/                   # Unit tests
└── saved_models/            # Trained model artifacts
```

## Configuration

Edit `config.yaml` to adjust:
- `row_limit`: Maximum rows to load from CSV files
- `event_weights`: Weights for different event types (view, addtocart, transaction)
- `model_hyperparameters`: Embedding dimensions, learning rates, etc.
- `paths`: Input/output file paths

## Model Details

### Popularity Model
Baseline model using item popularity scores based on views, add-to-carts, and purchases.

### Matrix Factorization (MF)
Collaborative filtering using user and item embeddings with dot product scoring.

### Neural Collaborative Filtering (NCF)
Neural network model with embedding layers followed by fully connected layers.

### Content-Based Model
Uses item categories and availability to compute item similarity.

### Hybrid Model
Weighted combination of all models, with weights tuned on validation data.

## Metrics

All models are evaluated using:
- Precision@10
- Recall@10
- NDCG@10
- MAP@10
- Hit Rate@10

## Notes

- All model training and inference runs on CPU PyTorch
- No external services (Redis, Celery, MLflow, etc.) are used
- The retrain endpoint is protected by the admin key from `.env`
- Recommendations only include items with latest availability = 1
- Trending scores are computed over the last 7 days from the newest event timestamp
