from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query

from app.schemas import (Health, HistoryResponse, ModelInfo, Movie, RecommendationResponse, SessionRequest,
                         SimilarResponse)
from app.service import RecommenderService, UnknownModel, get_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_service()
    yield


app = FastAPI(
    title="MovieLens Recommender API",
    version="1.0.0",
    description="Heuristic, classic and generative (HSTU) movie recommenders trained on MovieLens-1M.",
    lifespan=lifespan,
)


def _unknown_model(name: str, svc: RecommenderService) -> HTTPException:
    return HTTPException(400, f"Unknown model '{name}'. Available: {sorted(svc.models)}")


@app.get("/health", response_model=Health)
def health(svc: RecommenderService = Depends(get_service)):
    return Health(status="ok", models_loaded=len(svc.models), users=svc.ds.n_users, movies=svc.ds.n_items)


@app.get("/models", response_model=list[ModelInfo])
def list_models(svc: RecommenderService = Depends(get_service)):
    return [ModelInfo(name=n, label=m.label, family=m.family, description=m.description) for n, m in svc.models.items()]


@app.get("/metrics")
def offline_metrics():
    path = Path(os.environ.get("RECSYS_RESULTS", "results")) / "metrics.json"
    if not path.exists():
        raise HTTPException(404, "Offline metrics not found. Run python -m recsys.evaluate first.")
    return json.loads(path.read_text())


@app.get("/movies/search", response_model=list[Movie])
def search_movies(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=50),
                  svc: RecommenderService = Depends(get_service)):
    return svc.search(q, limit)


@app.get("/movies/{movie_id}", response_model=Movie)
def get_movie(movie_id: int, svc: RecommenderService = Depends(get_service)):
    if not svc.has_movie(movie_id):
        raise HTTPException(404, f"Movie {movie_id} not found")
    return svc.movie(movie_id)


@app.get("/movies/{movie_id}/similar", response_model=SimilarResponse)
def similar_movies(movie_id: int, method: str = "item_knn", k: int = Query(10, ge=1, le=100),
                   svc: RecommenderService = Depends(get_service)):
    if not svc.has_movie(movie_id):
        raise HTTPException(404, f"Movie {movie_id} not found")
    try:
        items = svc.similar(movie_id, method, k)
    except UnknownModel:
        raise HTTPException(400, f"Unknown similarity method '{method}'")
    return SimilarResponse(movie=svc.movie(movie_id), method=method, items=items)


@app.get("/users/{user_id}/history", response_model=HistoryResponse)
def user_history(user_id: int, limit: int = Query(20, ge=1, le=500), svc: RecommenderService = Depends(get_service)):
    if not svc.has_user(user_id):
        raise HTTPException(404, f"User {user_id} not found")
    total, items = svc.history(user_id, limit)
    return HistoryResponse(user_id=user_id, total=total, items=items)


@app.get("/users/{user_id}/recommendations", response_model=RecommendationResponse)
def recommend_user(user_id: int, model: str | None = None, k: int = Query(10, ge=1, le=100),
                   exclude_seen: bool = True, svc: RecommenderService = Depends(get_service)):
    if not svc.has_user(user_id):
        raise HTTPException(404, f"User {user_id} not found")
    try:
        name, items = svc.recommend_for_user(user_id, model, k, exclude_seen)
    except UnknownModel:
        raise _unknown_model(model, svc)
    return RecommendationResponse(model=name, user_id=user_id, items=items)


@app.post("/recommendations/session", response_model=RecommendationResponse)
def recommend_session(req: SessionRequest, svc: RecommenderService = Depends(get_service)):
    unknown = [m for m in req.movie_ids if not svc.has_movie(m)]
    if unknown:
        raise HTTPException(404, f"Unknown movie ids: {unknown}")
    if req.ratings is not None and len(req.ratings) != len(req.movie_ids):
        raise HTTPException(422, "ratings must have the same length as movie_ids")
    try:
        name, items = svc.recommend_for_session(req.movie_ids, req.ratings, req.model, req.k)
    except UnknownModel:
        raise _unknown_model(req.model, svc)
    return RecommendationResponse(model=name, items=items)
