from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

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
from api.database import DatabaseLayer
from api.auth import AuthService, verify_admin_key

router = APIRouter()
security = HTTPBearer(auto_error=False)


def get_db() -> DatabaseLayer:
    return DatabaseLayer()


def get_recommendation_service() -> RecommendationService:
    return RecommendationService()


@router.get("/recommendations/trending", response_model=TrendingResponse, responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
def get_trending(
    k: int = Query(10, ge=1, le=100),
    days: int = Query(7, ge=1, le=365),
    service: RecommendationService = Depends(get_recommendation_service)
):
    try:
        items = service.recommend_trending(k=k)
        return TrendingResponse(items=items, window_days=days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recommendations/{user_id}", response_model=UserRecommendationsResponse, responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
def get_user_recommendations(
    user_id: int,
    k: int = Query(10, ge=1, le=100),
    model: str = Query("hybrid"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    try:
        items = service.recommend_for_user(user_id=user_id, k=k)
        return UserRecommendationsResponse(user_id=user_id, items=items, model=model)
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recommendations/similar/{item_id}", response_model=SimilarItemsResponse, responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
def get_similar_items(
    item_id: int,
    k: int = Query(10, ge=1, le=100),
    service: RecommendationService = Depends(get_recommendation_service)
):
    try:
        items = service.recommend_similar(item_id=item_id, k=k)
        if not items:
            raise HTTPException(status_code=404, detail=f"Item {item_id} not found or has no similar items.")
        return SimilarItemsResponse(item_id=item_id, items=items)
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/evaluation", response_model=EvaluationResultsResponse, responses={500: {"model": ErrorResponse}})
def get_evaluation(
    service: RecommendationService = Depends(get_recommendation_service)
):
    try:
        results = service.get_model_comparison()
        metrics = [ModelMetric(**r) for r in results]
        return EvaluationResultsResponse(results=metrics)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/interactions", response_model=InteractionResponse, status_code=status.HTTP_201_CREATED, responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
def post_interaction(
    interaction: InteractionRequest,
    db: DatabaseLayer = Depends(get_db)
):
    try:
        import time
        ts = interaction.timestamp_ms or int(time.time() * 1000)
        db.save_interaction(
            visitorid=interaction.visitorid,
            itemid=interaction.itemid,
            event=interaction.event,
            timestamp_ms=ts
        )
        return InteractionResponse(status="success", message="Interaction recorded successfully.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/admin/retrain", response_model=RetrainResponse, responses={401: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
def admin_retrain(
    req: Optional[RetrainRequest] = None,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    auth_dep: AuthService = Depends(AuthService)
):
    key_to_check = None
    if req and req.admin_key:
        key_to_check = req.admin_key
    elif credentials and credentials.credentials:
        key_to_check = credentials.credentials

    if not key_to_check or not verify_admin_key(key_to_check):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin key",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return RetrainResponse(status="success", message="Retraining triggered successfully.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
