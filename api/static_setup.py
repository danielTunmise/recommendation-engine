"""
TASK-29: Static file setup and .env verification.
Ensures static directory exists, creates dashboard static assets,
and provides helpers to create .env.example and verify .env existence at runtime.
"""
import os
from pathlib import Path
from dotenv import load_dotenv


def ensure_static_dir(static_dir: str = "api/static") -> Path:
    """Ensures the static directory exists and returns its Path."""
    path = Path(static_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_env_example(path: str = ".env.example") -> None:
    """Creates .env.example with default placeholders if it doesn't exist."""
    env_example_path = Path(path)
    if not env_example_path.exists():
        env_example_path.write_text("ADMIN_KEY=\nAAC_SHUFFLE_TARGET=\n", encoding="utf-8")


def verify_env_exists() -> bool:
    """Verifies that .env exists at runtime and that ADMIN_KEY is configured."""
    env_path = Path(".env")
    if env_path.exists():
        load_dotenv(env_path)
    else:
        load_dotenv()
    key = os.getenv("ADMIN_KEY")
    return key is not None and key != ""


def setup_dashboard_assets(static_dir: str = "api/static") -> None:
    """Creates the dashboard HTML, CSS, and JS files required by DashboardUI contract."""
    p = ensure_static_dir(static_dir)
    
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>E-Commerce Recommender Dashboard</title>
    <link rel="stylesheet" href="/static/dashboard.css">
</head>
<body>
    <div class="container">
        <h1>E-Commerce Recommendation System Dashboard</h1>
        
        <!-- Section 1: User Recommendations -->
        <section class="card">
            <h2>User Recommendations</h2>
            <div class="form-group">
                <label for="userIdInput">User ID:</label>
                <input type="number" id="userIdInput" value="1" />
                <label for="modelSelect">Model:</label>
                <select id="modelSelect">
                    <option value="hybrid">Hybrid</option>
                    <option value="pop">Popularity</option>
                    <option value="mf">Matrix Factorization</option>
                    <option value="ncf">NCF</option>
                    <option value="content">Content-Based</option>
                </select>
                <button id="fetchUserRecs">Fetch Recommendations</button>
            </div>
            <div id="userRecsResult"></div>
        </section>

        <!-- Section 2: Trending Products -->
        <section class="card">
            <h2>Trending Products</h2>
            <div class="form-group">
                <button id="fetchTrending">Refresh Trending</button>
            </div>
            <div id="trendingResult"></div>
        </section>

        <!-- Section 3: Similar Products -->
        <section class="card">
            <h2>Similar Products</h2>
            <div class="form-group">
                <label for="itemIdInput">Item ID:</label>
                <input type="number" id="itemIdInput" value="1" />
                <button id="fetchSimilar">Fetch Similar</button>
            </div>
            <div id="similarResult"></div>
        </section>

        <!-- Section 4: Model Comparison -->
        <section class="card">
            <h2>Model Comparison Table</h2>
            <div class="form-group">
                <button id="fetchEvaluation">Load Evaluation Results</button>
            </div>
            <div id="evaluationResult"></div>
        </section>
    </div>
    <script src="/static/dashboard.js"></script>
</body>
</html>
"""
    
    css_content = """body {
    font-family: Arial, sans-serif;
    background-color: #f4f6f9;
    margin: 0;
    padding: 20px;
    color: #333;
}
.container {
    max-width: 1200px;
    margin: 0 auto;
}
h1 {
    text-align: center;
    color: #2c3e50;
    margin-bottom: 30px;
}
.card {
    background: #ffffff;
    padding: 20px;
    margin-bottom: 20px;
    border-radius: 8px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
h2 {
    margin-top: 0;
    color: #34495e;
    font-size: 1.25rem;
    border-bottom: 2px solid #ecf0f1;
    padding-bottom: 8px;
}
.form-group {
    margin-bottom: 15px;
    display: flex;
    gap: 10px;
    align-items: center;
    flex-wrap: wrap;
}
label {
    font-weight: bold;
    font-size: 0.9rem;
}
input, select, button {
    padding: 8px 12px;
    border: 1px solid #bdc3c7;
    border-radius: 4px;
    font-size: 0.9rem;
}
button {
    background-color: #3498db;
    color: white;
    border: none;
    cursor: pointer;
    font-weight: bold;
}
button:hover {
    background-color: #2980b9;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 10px;
}
th, td {
    padding: 10px;
    border: 1px solid #ddd;
    text-align: left;
}
th {
    background-color: #f8f9fa;
}
"""

    js_content = """document.addEventListener('DOMContentLoaded', () => {
    // 1. User Recommendations
    document.getElementById('fetchUserRecs').addEventListener('click', async () => {
        const userId = document.getElementById('userIdInput').value;
        const model = document.getElementById('modelSelect').value;
        const container = document.getElementById('userRecsResult');
        container.innerHTML = 'Loading...';
        try {
            const res = await fetch(`/recommendations/${userId}?k=10&model=${model}`);
            const data = await res.json();
            if (res.ok) {
                let html = `<table><tr><th>Item ID</th><th>Score</th><th>Category ID</th></tr>`;
                data.items.forEach(item => {
                    html += `<tr><td>${item.item_id}</td><td>${item.score.toFixed(4)}</td><td>${item.category_id !== null ? item.category_id : 'N/A'}</td></tr>`;
                });
                html += `</table>`;
                container.innerHTML = html;
            } else {
                container.innerHTML = `<p style="color:red;">Error: ${data.detail || 'Failed to fetch'}</p>`;
            }
        } catch (err) {
            container.innerHTML = `<p style="color:red;">Network Error: ${err.message}</p>`;
        }
    });

    // 2. Trending Products
    const fetchTrendingFunc = async () => {
        const container = document.getElementById('trendingResult');
        container.innerHTML = 'Loading...';
        try {
            const res = await fetch('/recommendations/trending?k=10&days=7');
            const data = await res.json();
            if (res.ok) {
                let html = `<p>Window Days: ${data.window_days}</p><table><tr><th>Item ID</th><th>Score</th><th>Category ID</th></tr>`;
                data.items.forEach(item => {
                    html += `<tr><td>${item.item_id}</td><td>${item.score.toFixed(4)}</td><td>${item.category_id !== null ? item.category_id : 'N/A'}</td></tr>`;
                });
                html += `</table>`;
                container.innerHTML = html;
            } else {
                container.innerHTML = `<p style="color:red;">Error: ${data.detail || 'Failed to fetch'}</p>`;
            }
        } catch (err) {
            container.innerHTML = `<p style="color:red;">Network Error: ${err.message}</p>`;
        }
    };
    document.getElementById('fetchTrending').addEventListener('click', fetchTrendingFunc);
    fetchTrendingFunc();

    // 3. Similar Products
    document.getElementById('fetchSimilar').addEventListener('click', async () => {
        const itemId = document.getElementById('itemIdInput').value;
        const container = document.getElementById('similarResult');
        container.innerHTML = 'Loading...';
        try {
            const res = await fetch(`/recommendations/similar/${itemId}?k=10`);
            const data = await res.json();
            if (res.ok) {
                let html = `<table><tr><th>Item ID</th><th>Score</th><th>Category ID</th></tr>`;
                data.items.forEach(item => {
                    html += `<tr><td>${item.item_id}</td><td>${item.score.toFixed(4)}</td><td>${item.category_id !== null ? item.category_id : 'N/A'}</td></tr>`;
                });
                html += `</table>`;
                container.innerHTML = html;
            } else {
                container.innerHTML = `<p style="color:red;">Error: ${data.detail || 'Failed to fetch'}</p>`;
            }
        } catch (err) {
            container.innerHTML = `<p style="color:red;">Network Error: ${err.message}</p>`;
        }
    });

    // 4. Model Comparison
    const fetchEvalFunc = async () => {
        const container = document.getElementById('evaluationResult');
        container.innerHTML = 'Loading...';
        try {
            const res = await fetch('/evaluation');
            const data = await res.json();
            if (res.ok) {
                let html = `<table><tr><th>Model</th><th>Metric</th><th>K</th><th>Value</th><th>Split</th></tr>`;
                data.results.forEach(r => {
                    html += `<tr><td>${r.model}</td><td>${r.metric}</td><td>${r.k}</td><td>${r.value.toFixed(4)}</td><td>${r.split}</td></tr>`;
                });
                html += `</table>`;
                container.innerHTML = html;
            } else {
                container.innerHTML = `<p style="color:red;">Error: ${data.detail || 'Failed to fetch'}</p>`;
            }
        } catch (err) {
            container.innerHTML = `<p style="color:red;">Network Error: ${err.message}</p>`;
        }
    };
    document.getElementById('fetchEvaluation').addEventListener('click', fetchEvalFunc);
    fetchEvalFunc();
});
"""

    (p / "index.html").write_text(html_content, encoding="utf-8")
    (p / "dashboard.css").write_text(css_content, encoding="utf-8")
    (p / "dashboard.js").write_text(js_content, encoding="utf-8")
