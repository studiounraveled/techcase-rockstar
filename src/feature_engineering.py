"""Feature engineering for the SVD-based recommender system."""

from pathlib import Path
from typing import TypedDict

import pandas as pd
import numpy as np
from surprise import Dataset, Reader

from src.data_cleaning import get_cleaned_datasets


class FeatureSet(TypedDict):
    interactions: pd.DataFrame
    surprise_dataset: Dataset
    song_metadata: pd.DataFrame
    all_song_ids: list[str]
    rock_songs: pd.DataFrame
    user_data: pd.DataFrame


def build_interaction_matrix(user_data: pd.DataFrame) -> pd.DataFrame:
    """Build a user-song interaction DataFrame for the surprise library.

    Since we have implicit feedback (listened/not-listened), we assign
    a rating of 1 for all listened songs. The surprise library will learn
    to distinguish between observed (1) and unobserved (0) interactions.

    Returns a DataFrame with columns: user_id, song_id, rating.
    """
    interactions = (
        user_data[["USER_ID", "song_id"]]
        .drop_duplicates()
        .assign(rating=1)
        .rename(columns={"USER_ID": "user_id"})
    )
    return interactions


def get_surprise_dataset(interactions: pd.DataFrame) -> Dataset:
    """Convert interactions DataFrame to a surprise Dataset."""
    reader = Reader(rating_scale=(0, 1))
    return Dataset.load_from_df(interactions[["user_id", "song_id", "rating"]], reader)


def get_song_metadata(rock_songs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate radio data to get song-level metadata.

    Returns one row per song_id with aggregated features:
    - total_plays: total radio plays
    - avg_listeners: average listener count across plays
    - subgenres: most common subgenres for the song
    """
    song_meta = rock_songs.groupby("song_id").agg(
        total_plays=("UNIQUE_ID", "count"),
        avg_listeners=("LISTENER_COUNT", "mean"),
        artist=("artist_clean", "first"),
        song=("song_clean", "first"),
    ).reset_index()

    # Get primary subgenre per song
    subgenre_data = rock_songs.explode("subgenres_list").dropna(subset=["subgenres_list"])
    if not subgenre_data.empty:
        primary_genre = (
            subgenre_data.groupby("song_id")["subgenres_list"]
            .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None)
            .rename("primary_genre")
        )
        song_meta = song_meta.merge(primary_genre, on="song_id", how="left")
    else:
        song_meta["primary_genre"] = None

    return song_meta


def prepare_all_features() -> FeatureSet:
    """Prepare all features needed for model training.

    Returns a dict with:
    - interactions: user-song interaction DataFrame
    - surprise_dataset: surprise Dataset object
    - song_metadata: song-level metadata from radio data
    - all_song_ids: list of all unique song IDs
    - rock_songs: cleaned rock songs DataFrame
    - user_data: cleaned user data DataFrame
    """
    rock_songs, user_data = get_cleaned_datasets()
    interactions = build_interaction_matrix(user_data)
    surprise_dataset = get_surprise_dataset(interactions)
    song_metadata = get_song_metadata(rock_songs)

    # All songs available for recommendation (union of both datasets)
    all_song_ids = list(
        set(rock_songs["song_id"].unique()) | set(user_data["song_id"].unique())
    )

    return {
        "interactions": interactions,
        "surprise_dataset": surprise_dataset,
        "song_metadata": song_metadata,
        "all_song_ids": all_song_ids,
        "rock_songs": rock_songs,
        "user_data": user_data,
    }


if __name__ == "__main__":
    features = prepare_all_features()
    interactions = features["interactions"]
    print(f"Interaction matrix: {len(interactions)} interactions")
    print(f"  Users: {interactions['user_id'].nunique()}")
    print(f"  Songs: {interactions['song_id'].nunique()}")
    print(f"  Sparsity: {1 - len(interactions) / (interactions['user_id'].nunique() * interactions['song_id'].nunique()):.2%}")
    print(f"\nSong metadata: {len(features['song_metadata'])} songs with radio data")
    print(f"All available songs: {len(features['all_song_ids'])}")
