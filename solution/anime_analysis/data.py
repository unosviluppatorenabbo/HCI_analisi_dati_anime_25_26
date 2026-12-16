"""Loading helpers for the cleaned tables used by the analysis notebooks."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import config
from .config import STATUS_LABELS


class MissingCleanDataError(FileNotFoundError):
    """Raised when the analysis notebooks run before the cleaning notebook."""


def _read(path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise MissingCleanDataError(
            f"{path} not found. Run 00_data_cleaning.ipynb first to build the clean data."
        )
    return pd.read_parquet(path, columns=columns)


@lru_cache(maxsize=None)
def _cached(kind: str, name: str) -> pd.DataFrame:
    path = config.clean_path(name) if kind == "clean" else config.agg_path(name)
    return _read(path)


def load(name: str) -> pd.DataFrame:
    """Load a cleaned table by name (cached; returns a copy)."""
    return _cached("clean", name).copy()


def load_agg(name: str) -> pd.DataFrame:
    """Load a pre-computed aggregate by name (cached; returns a copy)."""
    return _cached("agg", name).copy()


def load_ratings(columns: list[str] | None = None, labelled_status: bool = True) -> pd.DataFrame:
    """Load the (large) clean ratings table, optionally only some columns."""
    df = _read(config.clean_path("ratings"), columns)
    if labelled_status and "status" in df.columns:
        df["status"] = pd.Categorical.from_codes(df["status"], categories=STATUS_LABELS)
    return df


def load_anime(main_types_only: bool = True, include_adult: bool = False) -> pd.DataFrame:
    """Anime details joined with the MAL stats table.

    By default keeps only real shows/films (no music videos, ads, PVs) and
    excludes adult titles, which is what most fans and journalists expect.
    """
    details = load("details")
    stats = load("stats").drop(columns=["watching", "completed", "on_hold", "dropped", "plan_to_watch"])
    anime = details.merge(stats, on="mal_id", how="left")
    if main_types_only:
        anime = anime[anime["is_main_type"]]
    if not include_adult:
        anime = anime[~anime["is_adult"]]
    return anime.reset_index(drop=True)
