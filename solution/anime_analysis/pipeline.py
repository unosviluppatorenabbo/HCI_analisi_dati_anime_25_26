"""End-to-end cleaning pipeline: raw CSV -> clean parquet + aggregates."""
from __future__ import annotations

import time

import pandas as pd

from . import cleaning, config
from .aggregates import RatingsAggregator
from .cleaning import CleaningLog


def _save(df: pd.DataFrame, path) -> None:
    df.to_parquet(path, index=False, compression="zstd")


def run_pipeline(include_ratings: bool = True, verbose: bool = True) -> CleaningLog:
    """Clean every dataset and write the results to ``solution/data``.

    Reference tables are cleaned first so that every foreign key of the fact
    tables can be validated against the *clean* reference tables.
    """
    config.ensure_dirs()
    log = CleaningLog()
    started = time.perf_counter()

    def step(message: str) -> None:
        if verbose:
            print(f"[{time.perf_counter() - started:7.1f}s] {message}", flush=True)

    step("details")
    details = cleaning.clean_details(log)
    anime_ids = pd.Index(details["mal_id"])
    _save(details, config.clean_path("details"))

    step("characters")
    characters = cleaning.clean_characters(log)
    character_ids = pd.Index(characters["character_mal_id"])
    _save(characters, config.clean_path("characters"))

    step("person_details")
    people = cleaning.clean_person_details(log)
    person_ids = pd.Index(people["person_mal_id"])
    _save(people, config.clean_path("person_details"))

    step("profiles")
    profiles = cleaning.clean_profiles(log, catalogue_size=len(details))
    user_index = pd.Index(profiles["username"])
    _save(profiles, config.clean_path("profiles"))

    step("stats, characters, people links, recommendations")
    tables = {
        "stats": cleaning.clean_stats(log, anime_ids),
        "character_anime_works": cleaning.clean_character_anime_works(log, anime_ids, character_ids),
        "character_nicknames": cleaning.clean_character_nicknames(log, character_ids),
        "person_alternate_names": cleaning.clean_person_alternate_names(log, person_ids),
        "person_anime_works": cleaning.clean_person_anime_works(log, person_ids, anime_ids),
        "person_voice_works": cleaning.clean_person_voice_works(log, person_ids, anime_ids, character_ids),
        "recommendations": cleaning.clean_recommendations(log, anime_ids),
    }
    for name, table in tables.items():
        _save(table, config.clean_path(name))

    step("favs")
    favs = cleaning.clean_favs(log, user_index, anime_ids, character_ids, person_ids)
    _save(favs, config.clean_path("favs"))

    if include_ratings:
        step("ratings (streaming ~4.5 GB, this takes a few minutes)")
        aggregator = RatingsAggregator(profiles)
        cleaning.clean_ratings(log, details, user_index, on_chunk=aggregator.update)
        step("ratings aggregates")
        for name, table in aggregator.finalize().items():
            _save(table, config.agg_path(name))

    _save(log.steps_table(), config.DATA_DIR / "cleaning_log.parquet")
    _save(log.summary_table(), config.DATA_DIR / "cleaning_summary.parquet")
    step("done")
    return log
