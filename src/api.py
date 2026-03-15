"""FastAPI inference API for the rock music recommender system."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.model import load_model, get_recommendations

app = FastAPI(
    title="Rock Music Recommender API",
    description="SVD-based collaborative filtering recommender for rock music.",
    version="1.0.0",
)

# Load model at startup
algo, mappings = load_model()


class RecommendRequest(BaseModel):
    user_id: int = Field(..., description="Existing user ID")
    n: int = Field(default=10, ge=1, le=50, description="Number of recommendations")


class SongRecommendation(BaseModel):
    song_id: str
    artist: str
    song: str
    score: float
    radio_plays: int
    primary_genre: str | None


class RecommendResponse(BaseModel):
    user_id: int | None = None
    recommendations: list[SongRecommendation]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest) -> RecommendResponse:
    """Get personalized recommendations for an existing user."""
    known_users = set(mappings["user_data"]["USER_ID"].unique())
    if request.user_id not in known_users:
        raise HTTPException(
            status_code=404,
            detail=f"User {request.user_id} not found. Known user IDs range from "
                   f"{min(known_users)} to {max(known_users)}."
        )

    recs = get_recommendations(
        algo, request.user_id, mappings["user_data"],
        mappings["all_song_ids"], mappings["song_metadata"], n=request.n
    )
    return RecommendResponse(user_id=request.user_id, recommendations=recs)
