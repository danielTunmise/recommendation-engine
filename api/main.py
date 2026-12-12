from fastapi import FastAPI, Depends, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import os

from src.config import Config, load_config
from api.auth import AuthService, verify_admin_key
from api.database import DatabaseLayer
from api.schemas import (
    TrendingResponse,
    UserRecommendationsResponse,
    SimilarItemsResponse,
    EvaluationResultsResponse,
    InteractionRequest,
    InteractionResponse,
    RetrainRequest,
    RetrainResponse,
    ErrorResponse,
    ItemScore,
    ModelMetric
)
from api.services.recommendation_service import RecommendationService
from api.web.dashboard import index_html, dashboard_js, dashboard_css

# Load configuration
config = load_config()

# Create FastAPI app
app = FastAPI(
    title="Recommendation API",
    description="Product recommendation service with trending, user, and similar item endpoints",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="api/web/dashboard"), name="static")

# Global service instances
recommendation_service = None
database_layer = None


@app.on_event("startup")
async def startup_event():
    """Initialize services on application startup"""
    global recommendation_service, database_layer
    recommendation_service = RecommendationService()
    database_layer = DatabaseLayer(config.db_path)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global error handler that returns ErrorResponse"""
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)}
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def get_dashboard():
    """Serve the dashboard HTML at root"""
    return HTMLResponse(content=index_html, status_code=200)


@app.get("/static/dashboard.js")
async def get_dashboard_js():
    """Serve dashboard JavaScript"""
    return HTMLResponse(content=dashboard_js, media_type="application/javascript")


@app.get("/static/dashboard.css")
async def get_dashboard_css():
    """Serve dashboard CSS"""
    return HTMLResponse(content=dashboard_css, media_type="text/css")


@app.get("/recommendations/trending", response_model=TrendingResponse)
async def get_trending(k: int = 10, days: int = 7):
    """Get trending products"""
    return await recommendation_service.recommend_trending(k, days)


@app.get("/recommendations/{user_id}", response_model=UserRecommendationsResponse)
async def get_user_recommendations(user_id: int, k: int = 10, model: str = "hybrid"):
    """Get recommendations for a specific user"""
    return await recommendation_service.recommend_for_user(user_id, k, model)


@app.get("/recommendations/similar/{item_id}", response_model=SimilarItemsResponse)
async def get_similar_items(item_id: int, k: int = 10):
    """Get items similar to a specific item"""
    return await recommendation_service.recommend_similar(item_id, k)


@app.get("/evaluation", response_model=EvaluationResultsResponse)
async def get_evaluation():
    """Get model evaluation results"""
    return await recommendation_service.get_model_comparison()


@app.post("/interactions", response_model=InteractionResponse)
async def post_interaction(interaction: InteractionRequest):
    """Record a user interaction"""
    return await database_layer.save_interaction(
        interaction.visitorid,
        interaction.itemid,
        interaction.event,
        interaction.timestamp_ms
    )


@app.post("/admin/retrain", response_model=RetrainResponse)
async def post_retrain(
    request: RetrainRequest,
    auth_service: AuthService = Depends(verify_admin_key)
):
    """Retrain models (admin only)"""
    # Retraining logic would go here
    return RetrainResponse(
        status="started",
        message="Retraining initiated"
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
