"""SVD-based collaborative filtering recommender model."""

import json
from pathlib import Path
from typing import Any, TypedDict

import joblib
import pandas as pd
import numpy as np
from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate

from src.feature_engineering import FeatureSet, prepare_all_features


class Metrics(TypedDict):
    rmse_mean: float
    rmse_std: float
    mae_mean: float
    mae_std: float


class Mappings(TypedDict):
    all_song_ids: list[str]
    song_metadata: pd.DataFrame
    user_data: pd.DataFrame


class SongRecommendation(TypedDict):
    song_id: str
    artist: str
    song: str
    score: float
    radio_plays: int
    primary_genre: str | None

MODELS_DIR = Path(__file__).parent.parent / "models"


def train_svd(surprise_dataset: Dataset, n_factors: int = 100, n_epochs: int = 30,
              lr_all: float = 0.005, reg_all: float = 0.02) -> tuple[SVD, Metrics]:
    """Train SVD model with cross-validation.

    Returns the trained model and cross-validation results.
    """
    algo = SVD(n_factors=n_factors, n_epochs=n_epochs, lr_all=lr_all, reg_all=reg_all)

    # Cross-validate
    cv_results = cross_validate(algo, surprise_dataset, measures=["RMSE", "MAE"], cv=5, verbose=True)

    # Train on full dataset
    trainset = surprise_dataset.build_full_trainset()
    algo.fit(trainset)

    metrics = {
        "rmse_mean": float(np.mean(cv_results["test_rmse"])),
        "rmse_std": float(np.std(cv_results["test_rmse"])),
        "mae_mean": float(np.mean(cv_results["test_mae"])),
        "mae_std": float(np.std(cv_results["test_mae"])),
    }

    return algo, metrics


def get_recommendations(algo: SVD, user_id: int, user_data: pd.DataFrame,
                        all_song_ids: list[str], song_metadata: pd.DataFrame,
                        n: int = 10) -> list[SongRecommendation]:
    """Get top-N song recommendations for a user.

    Predicts scores for all songs the user hasn't listened to,
    then returns the top-N by predicted score.
    """
    # Songs the user already listened to
    listened = set(user_data[user_data["USER_ID"] == user_id]["song_id"].unique())

    # Predict scores for unseen songs
    predictions = []
    for song_id in all_song_ids:
        if song_id not in listened:
            pred = algo.predict(user_id, song_id)
            predictions.append((song_id, pred.est))

    # Sort by predicted score (descending)
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_n = predictions[:n]

    # Enrich with metadata
    meta_lookup = song_metadata.set_index("song_id").to_dict("index") if song_metadata is not None else {}
    results = []
    for song_id, score in top_n:
        meta = meta_lookup.get(song_id, {})
        results.append({
            "song_id": song_id,
            "artist": meta.get("artist", song_id.split(" - ")[0] if " - " in song_id else "unknown"),
            "song": meta.get("song", song_id.split(" - ")[1] if " - " in song_id else song_id),
            "score": round(score, 4),
            "radio_plays": int(meta.get("total_plays", 0)),
            "primary_genre": meta.get("primary_genre", None),
        })

    return results


def save_model(algo: SVD, features: FeatureSet, metrics: Metrics) -> None:
    """Save the trained model and associated data."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(algo, MODELS_DIR / "svd_model.pkl")
    joblib.dump({
        "all_song_ids": features["all_song_ids"],
        "song_metadata": features["song_metadata"],
        "user_data": features["user_data"],
    }, MODELS_DIR / "mappings.pkl")

    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model saved to {MODELS_DIR}/")


def load_model() -> tuple[SVD, Mappings]:
    """Load the trained model and mappings."""
    algo = joblib.load(MODELS_DIR / "svd_model.pkl")
    mappings = joblib.load(MODELS_DIR / "mappings.pkl")
    return algo, mappings


if __name__ == "__main__":
    print("Preparing features...")
    features = prepare_all_features()

    print("\nTraining SVD model with 5-fold cross-validation...")
    algo, metrics = train_svd(features["surprise_dataset"])

    print(f"\nCross-validation results:")
    print(f"  RMSE: {metrics['rmse_mean']:.4f} (+/- {metrics['rmse_std']:.4f})")
    print(f"  MAE:  {metrics['mae_mean']:.4f} (+/- {metrics['mae_std']:.4f})")

    save_model(algo, features, metrics)

    # Demo: recommend for an existing user
    sample_user = features["user_data"]["USER_ID"].iloc[0]
    print(f"\nSample recommendations for user {sample_user}:")
    recs = get_recommendations(algo, sample_user, features["user_data"],
                               features["all_song_ids"], features["song_metadata"], n=5)
    for i, rec in enumerate(recs, 1):
        print(f"  {i}. {rec['artist']} - {rec['song']} (score: {rec['score']}, genre: {rec['primary_genre']})")

