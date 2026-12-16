"""Central configuration: file locations and shared constants.

All paths are resolved relative to this file so the notebooks work no matter
where Jupyter is started from. The raw-data directory can be overridden with
the ``ANIME_DATA_DIR`` environment variable (useful if the 4.5 GB of CSV files
live on another disk).
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SOLUTION_DIR = PACKAGE_DIR.parent
PROJECT_DIR = SOLUTION_DIR.parent

RAW_DIR = Path(os.environ.get("ANIME_DATA_DIR", PROJECT_DIR / "datasets"))
DATA_DIR = SOLUTION_DIR / "data"
CLEAN_DIR = DATA_DIR / "clean"
AGG_DIR = DATA_DIR / "aggregates"
FIG_DIR = PROJECT_DIR / "report" / "figures"

# Raw CSV files shipped with the assignment.
RAW_FILES = {
    "details": "details.csv",
    "stats": "stats.csv",
    "characters": "characters.csv",
    "character_anime_works": "character_anime_works.csv",
    "character_nicknames": "character_nicknames.csv",
    "person_details": "person_details.csv",
    "person_alternate_names": "person_alternate_names.csv",
    "person_anime_works": "person_anime_works.csv",
    "person_voice_works": "person_voice_works.csv",
    "profiles": "profiles.csv",
    "favs": "favs.csv",
    "recommendations": "recommendations.csv",
    "ratings": "ratings.csv",
}

# MyAnimeList list statuses, stored in the clean ratings table as int8 codes.
STATUS_LABELS = ["watching", "completed", "on_hold", "dropped", "plan_to_watch"]

# Formats that represent actual shows/films (Music videos, commercials and
# promotional videos are excluded from most catalogue analyses).
MAIN_TYPES = ["TV", "Movie", "OVA", "ONA", "Special", "TV Special"]

ADULT_RATING = "Rx - Hentai"

# Plausibility bounds used during cleaning.
FIRST_ANIME_YEAR = 1907
MAL_FOUNDED_YEAR = 2004
MAX_UNKNOWN_EPISODES = 3500
MIN_BIRTH_YEAR = 1920
MAX_BIRTH_YEAR = 2020

# Number of rows read at once from ratings.csv (~4.5 GB, 124 M rows).
RATINGS_CHUNK_ROWS = 4_000_000


def raw_path(name: str) -> Path:
    """Return the path of a raw CSV file given its logical name."""
    return RAW_DIR / RAW_FILES[name]


def clean_path(name: str) -> Path:
    """Return the path of a cleaned parquet table."""
    return CLEAN_DIR / f"{name}.parquet"


def agg_path(name: str) -> Path:
    """Return the path of a pre-computed aggregate table."""
    return AGG_DIR / f"{name}.parquet"


def ensure_dirs() -> None:
    """Create output directories if they do not exist yet."""
    for directory in (CLEAN_DIR, AGG_DIR, FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
