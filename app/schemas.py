from __future__ import annotations

from pydantic import BaseModel, Field


class Movie(BaseModel):
    movie_id: int
    title: str
    genres: list[str]
    year: int


class ScoredMovie(Movie):
    rank: int
    score: float


class ModelInfo(BaseModel):
    name: str
    label: str
    family: str
    description: str


class Health(BaseModel):
    status: str
    models_loaded: int
    users: int
    movies: int


class RecommendationResponse(BaseModel):
    model: str
    user_id: int | None = None
    items: list[ScoredMovie]


class SessionRequest(BaseModel):
    movie_ids: list[int] = Field(..., min_length=1, max_length=500, description="Movies watched in this session, oldest first")
    ratings: list[float] | None = Field(None, description="Optional 1-5 ratings aligned with movie_ids")
    model: str | None = Field(None, description="Model name; the service default (HSTU) when omitted")
    k: int = Field(10, ge=1, le=100)


class HistoryItem(Movie):
    rating: float
    timestamp: int


class HistoryResponse(BaseModel):
    user_id: int
    total: int
    items: list[HistoryItem]


class SimilarResponse(BaseModel):
    movie: Movie
    method: str
    items: list[ScoredMovie]
