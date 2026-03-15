"""Data cleaning module for rock music datasets."""

import ast
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

DATA_DIR = Path(__file__).parent.parent / "data"


def load_rock_songs(filepath: str | Path | None = None) -> pd.DataFrame:
    """Load the raw rock songs radio airplay dataset."""
    if filepath is None:
        filepath = DATA_DIR / "rock-songs-raw-data-ml.txt"
    return pd.read_csv(filepath, sep=";")


def load_user_data(filepath: str | Path | None = None) -> pd.DataFrame:
    """Load the raw user listening data."""
    if filepath is None:
        filepath = DATA_DIR / "user_data.txt"
    return pd.read_csv(filepath, sep=";")


def normalize_text(series: pd.Series) -> pd.Series:
    """Normalize a text column: strip, collapse whitespace, lowercase."""
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


def normalize_artist(series: pd.Series) -> pd.Series:
    """Normalize artist names with special handling for known variants."""
    cleaned = normalize_text(series)
    # Remove leading dots/periods from artist names (e.g., ".38 special" -> "38 special")
    cleaned = cleaned.str.replace(r"^\.+", "", regex=True).str.strip()
    # Standardize common separators
    cleaned = cleaned.str.replace(r"\s*&\s*", " & ", regex=True)
    return cleaned


def normalize_song(series: pd.Series) -> pd.Series:
    """Normalize song titles."""
    cleaned = normalize_text(series)
    # Remove trailing slashes and punctuation artifacts
    cleaned = cleaned.str.replace(r"/+$", "", regex=True).str.strip()
    return cleaned


def parse_subgenres(series: pd.Series) -> pd.Series:
    """Parse subgenre strings from Python list format to actual lists.

    Uses ast.literal_eval which safely parses Python literal expressions
    (strings, numbers, tuples, lists, dicts, booleans, None) without
    executing arbitrary code.
    """
    def safe_parse(val: Any) -> list[str]:
        if pd.isna(val):
            return []
        try:
            # ast.literal_eval safely parses Python literals without executing code
            result = ast.literal_eval(str(val))
            return result if isinstance(result, list) else []
        except (ValueError, SyntaxError):
            return []
    return series.apply(safe_parse)


def parse_timestamp(series: pd.Series) -> pd.Series:
    """Convert Unix timestamps to datetime."""
    return pd.to_datetime(series, unit="s")


def clean_rock_songs(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the rock songs dataset end-to-end."""
    df = df.copy()

    # Drop rows with missing artist
    df = df.dropna(subset=["RAW_ARTIST"])

    # Normalize artist and song names
    df["artist_clean"] = normalize_artist(df["RAW_ARTIST"])
    df["song_clean"] = normalize_song(df["RAW_SONG"])

    # Parse timestamp
    df["datetime"] = parse_timestamp(df["TIME"])
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.day_name()

    # Parse subgenres
    df["subgenres_list"] = parse_subgenres(df["SUBGENRES"])

    # Clean release year: float -> nullable int
    df["release_year"] = df["RELEASE_YEAR"].where(df["RELEASE_YEAR"].notna()).astype("Int64")

    return df


def clean_user_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the user listening data end-to-end."""
    df = df.copy()

    # Normalize artist and song names
    df["artist_clean"] = normalize_artist(df["RAW_ARTIST"])
    df["song_clean"] = normalize_song(df["RAW_SONG"])

    # Remove exact duplicates (same user, same artist_clean, same song_clean)
    df = df.drop_duplicates(subset=["USER_ID", "artist_clean", "song_clean"])

    return df


def create_canonical_song_id(artist: str, song: str) -> str:
    """Create a canonical song identifier from artist and song name."""
    return f"{artist} - {song}"


def get_cleaned_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and clean both datasets. Returns (rock_songs_df, user_data_df)."""
    rock_songs = clean_rock_songs(load_rock_songs())
    user_data = clean_user_data(load_user_data())

    # Add canonical song IDs
    rock_songs["song_id"] = rock_songs.apply(
        lambda r: create_canonical_song_id(r["artist_clean"], r["song_clean"]), axis=1
    )
    user_data["song_id"] = user_data.apply(
        lambda r: create_canonical_song_id(r["artist_clean"], r["song_clean"]), axis=1
    )

    return rock_songs, user_data


if __name__ == "__main__":
    rock_songs, user_data = get_cleaned_datasets()

    print(f"Rock songs: {rock_songs.shape[0]} rows, {rock_songs['artist_clean'].nunique()} artists, "
          f"{rock_songs['song_clean'].nunique()} songs")
    print(f"User data: {user_data.shape[0]} rows, {user_data['USER_ID'].nunique()} users, "
          f"{user_data['artist_clean'].nunique()} artists")

    # Save cleaned data
    rock_songs.to_csv(DATA_DIR / "rock_songs_cleaned.csv", index=False)
    user_data.to_csv(DATA_DIR / "user_data_cleaned.csv", index=False)
    print("\nCleaned datasets saved to data/")
