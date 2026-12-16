"""Data cleaning for every CSV file of the anime dataset.

Every ``clean_*`` function follows the same recipe:

1. read the raw CSV with explicit, memory-friendly dtypes;
2. normalise types (dates, comma-formatted numbers, list-like strings);
3. evaluate a set of named validity checks;
4. either *drop* invalid rows (for fact tables, where a broken row carries no
   usable information) or *nullify* invalid fields (for dimension tables, where
   dropping the row would orphan valid facts referencing it);
5. record what happened in a :class:`CleaningLog` so that the notebook can show
   a transparent, reproducible cleaning report.

The order matters: reference tables (anime details, characters, people,
profiles) are cleaned first so that fact tables can be checked for orphan
foreign keys against the *clean* reference tables.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config
from .config import STATUS_LABELS, raw_path


# --------------------------------------------------------------------------- #
# Cleaning log
# --------------------------------------------------------------------------- #
@dataclass
class CleaningLog:
    """Collects one entry per cleaning step for every dataset."""

    entries: list[dict] = field(default_factory=list)
    sizes: dict[str, tuple[int, int]] = field(default_factory=dict)

    def add(self, dataset: str, step: str, rows: int, action: str) -> None:
        self.entries.append(
            {"dataset": dataset, "step": step, "rows": int(rows), "action": action}
        )

    def size(self, dataset: str, before: int, after: int) -> None:
        self.sizes[dataset] = (int(before), int(after))

    def steps_table(self, dataset: str | None = None) -> pd.DataFrame:
        table = pd.DataFrame(self.entries, columns=["dataset", "step", "rows", "action"])
        if dataset is not None:
            table = table[table["dataset"] == dataset]
        return table.reset_index(drop=True)

    def summary_table(self) -> pd.DataFrame:
        rows = [
            {
                "dataset": name,
                "raw_rows": before,
                "clean_rows": after,
                "removed": before - after,
                "removed_pct": 100 * (before - after) / before if before else 0.0,
            }
            for name, (before, after) in self.sizes.items()
        ]
        return pd.DataFrame(rows)


def _drop_invalid(
    df: pd.DataFrame, checks: dict[str, pd.Series], dataset: str, log: CleaningLog
) -> pd.DataFrame:
    """Drop rows failing any check. ``checks`` maps a label to a *valid* mask.

    Each check is logged with the number of rows it rejects on its own, so the
    counts of different checks can overlap.
    """
    keep = pd.Series(True, index=df.index)
    for label, valid in checks.items():
        log.add(dataset, label, (~valid).sum(), "dropped")
        keep &= valid
    return df.loc[keep].reset_index(drop=True)


def _nullify(
    df: pd.DataFrame,
    invalid: pd.Series,
    columns: list[str],
    dataset: str,
    step: str,
    log: CleaningLog,
) -> None:
    """Set ``columns`` to missing (in place) where ``invalid`` is True."""
    log.add(dataset, step, invalid.sum(), f"set to null: {', '.join(columns)}")
    if not invalid.any():
        return
    for col in columns:
        kind = df[col].dtype.kind
        if kind in "iu" and not isinstance(df[col].dtype, pd.api.extensions.ExtensionDtype):
            df[col] = df[col].astype("Int64")  # numpy ints cannot hold missing values
        if kind in "Mm":
            df.loc[invalid, col] = pd.NaT
        elif kind == "f":
            df.loc[invalid, col] = np.nan
        else:
            df.loc[invalid, col] = pd.NA


def _not_blank(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype("string").str.strip().ne("")


def _parse_list(value: object) -> list[str]:
    """Parse a python-literal list stored as text, e.g. "['Action', 'Drama']"."""
    if not isinstance(value, str) or not value.startswith("["):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return [str(item).strip() for item in parsed if str(item).strip()]


def _parse_utc_dates(series: pd.Series) -> pd.Series:
    """Parse ISO-8601 timestamps and drop the (always UTC) timezone."""
    return pd.to_datetime(series, errors="coerce", utc=True).dt.tz_localize(None)


def _valid_ids(series: pd.Series, unique: bool = False) -> pd.Series:
    valid = series.notna() & (series > 0)
    if unique:
        valid &= ~series.duplicated()
    return valid


# --------------------------------------------------------------------------- #
# Reference (dimension) tables
# --------------------------------------------------------------------------- #
LIST_COLUMNS = [
    "genres", "studios", "themes", "demographics",
    "producers", "explicit_genres", "licensors", "streaming",
]


def clean_details(log: CleaningLog) -> pd.DataFrame:
    """Anime catalogue (one row per anime)."""
    name = "details"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)

    df["title"] = df["title"].astype("string").str.strip()
    df = _drop_invalid(
        df,
        {
            "missing / non-positive / duplicate mal_id": _valid_ids(df["mal_id"], unique=True),
            "missing or blank title": _not_blank(df["title"]),
            "missing type": df["type"].notna(),
        },
        name,
        log,
    )
    df["mal_id"] = df["mal_id"].astype("int32")

    for col in LIST_COLUMNS:
        df[col] = df[col].map(_parse_list)
    df["start_date"] = _parse_utc_dates(df["start_date"])
    df["end_date"] = _parse_utc_dates(df["end_date"])

    # Invalid numeric values carry no information: null them, keep the anime.
    _nullify(df, df["score"].notna() & ~df["score"].between(1, 10),
             ["score", "scored_by"], name, "score outside 1-10", log)
    _nullify(df, df["score"].notna() & (df["scored_by"].fillna(0) <= 0),
             ["score", "scored_by"], name, "score without any voter", log)
    _nullify(df, (df["status"] == "Not yet aired") & df["score"].notna(),
             ["score", "scored_by", "rank"], name, "score on a not-yet-aired anime", log)
    _nullify(df, df["episodes"].notna() & (df["episodes"] <= 0),
             ["episodes"], name, "non-positive episode count", log)
    _nullify(df, df["rank"].notna() & (df["rank"] <= 0),
             ["rank"], name, "non-positive rank", log)
    _nullify(df, df["favorites"] > df["members"],
             ["favorites"], name, "more favourites than members", log)
    _nullify(df, df["end_date"].notna() & (df["end_date"] < df["start_date"]),
             ["end_date"], name, "end_date before start_date", log)
    too_early = df["start_date"].dt.year < config.FIRST_ANIME_YEAR
    _nullify(df, too_early, ["start_date"], name, "start_date before the first anime", log)

    # ``year``/``season`` are only filled for TV series: derive a usable year
    # for every anime from the start date.
    df["start_year"] = df["start_date"].dt.year.fillna(df["year"]).astype("Int16")
    df["decade"] = (df["start_year"] // 10 * 10).astype("Int16")
    df["rating"] = df["rating"].fillna("Unknown")
    df["is_adult"] = (df["rating"] == config.ADULT_RATING) | df["explicit_genres"].map(bool)
    df["is_main_type"] = df["type"].isin(config.MAIN_TYPES)
    for col in ["scored_by", "rank", "episodes"]:
        df[col] = df[col].astype("Int32")

    df = df.drop(columns=["year"])
    log.size(name, raw_rows, len(df))
    return df


def clean_characters(log: CleaningLog) -> pd.DataFrame:
    name = "characters"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    df["name"] = df["name"].astype("string").str.strip()
    df = _drop_invalid(
        df,
        {
            "missing / non-positive / duplicate character_mal_id":
                _valid_ids(df["character_mal_id"], unique=True),
            "missing or blank name": _not_blank(df["name"]),
        },
        name,
        log,
    )
    _nullify(df, df["favorites"] < 0, ["favorites"], name, "negative favourites", log)
    df["character_mal_id"] = df["character_mal_id"].astype("int32")
    df["favorites"] = df["favorites"].astype("Int32")
    # The free-text biography is large (~70 MB) and not analysed: keep a flag.
    df["has_about"] = _not_blank(df["about"])
    df = df.drop(columns=["about"])
    log.size(name, raw_rows, len(df))
    return df


def clean_person_details(log: CleaningLog) -> pd.DataFrame:
    name = "person_details"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    df["name"] = df["name"].astype("string").str.strip()
    df = _drop_invalid(
        df,
        {
            "missing / non-positive / duplicate person_mal_id":
                _valid_ids(df["person_mal_id"], unique=True),
            "missing or blank name": _not_blank(df["name"]),
        },
        name,
        log,
    )
    df["person_mal_id"] = df["person_mal_id"].astype("int32")
    df["birthday"] = _parse_utc_dates(df["birthday"])
    year = df["birthday"].dt.year
    _nullify(df, df["birthday"].notna() & ((year < 1850) | (year > 2020)),
             ["birthday"], name, "implausible birthday", log)
    _nullify(df, df["favorites"] < 0, ["favorites"], name, "negative favourites", log)
    log.size(name, raw_rows, len(df))
    return df


def clean_profiles(log: CleaningLog, catalogue_size: int) -> pd.DataFrame:
    """User profiles. Only rows with an unusable username are dropped; invalid
    attributes are nulled so that the user's ratings/favourites stay linked."""
    name = "profiles"
    df = pd.read_csv(raw_path(name), dtype="string")
    raw_rows = len(df)
    df["username"] = df["username"].str.strip()
    df = _drop_invalid(
        df,
        {
            "missing or blank username": _not_blank(df["username"]),
            "duplicate username": ~df["username"].duplicated(),
        },
        name,
        log,
    )

    count_cols = ["watching", "completed", "on_hold", "dropped", "plan_to_watch"]
    for col in count_cols:
        df[col] = pd.to_numeric(df[col].str.replace(",", "", regex=False), errors="coerce")
    df["joined"] = pd.to_datetime(df["joined"], format="%b %d, %Y", errors="coerce")
    _nullify(df, df["joined"].notna() & ~df["joined"].dt.year.between(config.MAL_FOUNDED_YEAR, 2026),
             ["joined"], name, "joined outside MAL lifetime", log)

    negative = (df[count_cols] < 0).any(axis=1)
    too_many = df[count_cols].sum(axis=1) > catalogue_size
    _nullify(df, negative | too_many, count_cols, name,
             "negative list counts or more entries than the catalogue", log)
    for col in count_cols:
        df[col] = df[col].astype("Int32")

    # Birthdays come as "Apr 5, 1995", "Apr 1995", "1995" or year-less "Apr 5".
    # Only the year matters for age analyses, so extract it when present.
    birth_year = pd.to_numeric(df["birthday"].str.extract(r"(\d{4})\s*$")[0], errors="coerce")
    implausible = birth_year.notna() & ~birth_year.between(config.MIN_BIRTH_YEAR, config.MAX_BIRTH_YEAR)
    log.add(name, "birthday without a year (e.g. 'Sep 8')",
            (df["birthday"].notna() & birth_year.isna()).sum(), "set to null: birth_year")
    log.add(name, "implausible birth year", implausible.sum(), "set to null: birth_year")
    birth_year = birth_year.mask(implausible)
    born_after_join = birth_year.notna() & df["joined"].notna() & (birth_year > df["joined"].dt.year)
    log.add(name, "born after joining MAL", born_after_join.sum(), "set to null: birth_year")
    df["birth_year"] = birth_year.mask(born_after_join).astype("Int16")

    valid_gender = df["gender"].isin(["Male", "Female", "Non-Binary"])
    _nullify(df, df["gender"].notna() & ~valid_gender, ["gender"], name, "unknown gender label", log)

    # The data is a snapshot: compute ages at the latest join date observed.
    snapshot_year = int(df["joined"].dt.year.max())
    df["age"] = (snapshot_year - df["birth_year"]).astype("Int16")
    df["age_group"] = pd.cut(
        df["age"].astype("float"),
        bins=[0, 17, 24, 29, 34, 44, 120],
        labels=["<18", "18-24", "25-29", "30-34", "35-44", "45+"],
    )
    df = df.drop(columns=["birthday"])
    df.insert(0, "user_id", np.arange(len(df), dtype="int32"))
    log.size(name, raw_rows, len(df))
    return df


# --------------------------------------------------------------------------- #
# Link / fact tables
# --------------------------------------------------------------------------- #
def clean_stats(log: CleaningLog, anime_ids: pd.Index) -> pd.DataFrame:
    name = "stats"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    status_cols = ["watching", "completed", "on_hold", "dropped", "plan_to_watch"]
    vote_cols = [f"score_{i}_votes" for i in range(1, 11)]
    pct_cols = [f"score_{i}_percentage" for i in range(1, 11)]

    # Not-yet-aired anime simply have no votes: that is a zero, not an error.
    no_votes = df[vote_cols + pct_cols].isna().all(axis=1)
    log.add(name, "no score histogram (not yet aired)", no_votes.sum(), "filled with 0")
    df.loc[no_votes, vote_cols + pct_cols] = 0

    vote_sum = df[vote_cols].sum(axis=1)
    df = _drop_invalid(
        df,
        {
            "missing / duplicate / unknown mal_id":
                _valid_ids(df["mal_id"], unique=True) & df["mal_id"].isin(anime_ids),
            "partially missing values": df.notna().all(axis=1),
            "negative status counts": (df[status_cols + ["total"]] >= 0).all(axis=1),
            "status counts do not add up to total": df[status_cols].sum(axis=1) == df["total"],
            "negative votes": (df[vote_cols] >= 0).all(axis=1),
            "more votes than users": vote_sum <= df["total"],
        },
        name,
        log,
    )
    df[vote_cols] = df[vote_cols].astype("int32")
    df = df.drop(columns=pct_cols)  # derivable from the votes, so recomputed

    votes = df[vote_cols].to_numpy(dtype="float64")
    n_votes = votes.sum(axis=1)
    scores = np.arange(1, 11)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (votes * scores).sum(axis=1) / n_votes
        var = (votes * (scores - mean[:, None]) ** 2).sum(axis=1) / n_votes
    df["n_votes"] = n_votes.astype("int32")
    df["vote_mean"] = np.where(n_votes > 0, mean, np.nan)
    df["vote_std"] = np.where(n_votes > 0, np.sqrt(var), np.nan)
    started = df["total"] - df["plan_to_watch"]
    df["drop_rate"] = (df["dropped"] / started).where(started > 0)
    df["completion_rate"] = (df["completed"] / started).where(started > 0)
    log.size(name, raw_rows, len(df))
    return df


def clean_character_anime_works(
    log: CleaningLog, anime_ids: pd.Index, character_ids: pd.Index
) -> pd.DataFrame:
    name = "character_anime_works"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    df = _drop_invalid(
        df,
        {
            "missing values": df.notna().all(axis=1),
            "invalid role (not Main/Supporting)": df["role"].isin(["Main", "Supporting"]),
            "unknown anime_mal_id": df["anime_mal_id"].isin(anime_ids),
            "unknown character_mal_id": df["character_mal_id"].isin(character_ids),
            "duplicate (anime, character) pair":
                ~df.duplicated(subset=["anime_mal_id", "character_mal_id"]),
        },
        name,
        log,
    )
    df = df.drop(columns=["character_name"])  # duplicated from characters table
    df[["anime_mal_id", "character_mal_id"]] = df[["anime_mal_id", "character_mal_id"]].astype("int32")
    df["role"] = df["role"].astype("category")
    log.size(name, raw_rows, len(df))
    return df


def clean_character_nicknames(log: CleaningLog, character_ids: pd.Index) -> pd.DataFrame:
    name = "character_nicknames"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    df["nickname"] = df["nickname"].astype("string").str.strip()
    df = _drop_invalid(
        df,
        {
            "missing or blank nickname": _not_blank(df["nickname"]),
            "unknown character_mal_id": df["character_mal_id"].isin(character_ids),
            "duplicate (character, nickname)": ~df.duplicated(subset=["character_mal_id", "nickname"]),
        },
        name,
        log,
    )
    df["character_mal_id"] = df["character_mal_id"].astype("int32")
    log.size(name, raw_rows, len(df))
    return df


def clean_person_alternate_names(log: CleaningLog, person_ids: pd.Index) -> pd.DataFrame:
    name = "person_alternate_names"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    df["alt_name"] = df["alt_name"].astype("string").str.strip()
    df = _drop_invalid(
        df,
        {
            "missing or blank alt_name": _not_blank(df["alt_name"]),
            "unknown person_mal_id": df["person_mal_id"].isin(person_ids),
            "duplicate (person, alt_name)": ~df.duplicated(subset=["person_mal_id", "alt_name"]),
        },
        name,
        log,
    )
    df["person_mal_id"] = df["person_mal_id"].astype("int32")
    log.size(name, raw_rows, len(df))
    return df


def clean_person_anime_works(
    log: CleaningLog, person_ids: pd.Index, anime_ids: pd.Index
) -> pd.DataFrame:
    name = "person_anime_works"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    df["position"] = df["position"].astype("string").str.strip()
    df = _drop_invalid(
        df,
        {
            "missing or blank position": _not_blank(df["position"]),
            "unknown person_mal_id": df["person_mal_id"].isin(person_ids),
            "unknown anime_mal_id": df["anime_mal_id"].isin(anime_ids),
            "duplicate (person, position, anime)": ~df.duplicated(),
        },
        name,
        log,
    )
    # "Key Animation (ep 3)" -> "Key Animation": one role family per job.
    df["role_group"] = (
        df["position"].str.replace(r"\s*\(.*?\)", "", regex=True).str.strip().astype("category")
    )
    df[["person_mal_id", "anime_mal_id"]] = df[["person_mal_id", "anime_mal_id"]].astype("int32")
    log.size(name, raw_rows, len(df))
    return df


def clean_person_voice_works(
    log: CleaningLog, person_ids: pd.Index, anime_ids: pd.Index, character_ids: pd.Index
) -> pd.DataFrame:
    name = "person_voice_works"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    df = _drop_invalid(
        df,
        {
            "missing values": df.notna().all(axis=1),
            "invalid role (not Main/Supporting)": df["role"].isin(["Main", "Supporting"]),
            "unknown person_mal_id": df["person_mal_id"].isin(person_ids),
            "unknown anime_mal_id": df["anime_mal_id"].isin(anime_ids),
            "unknown character_mal_id": df["character_mal_id"].isin(character_ids),
            "duplicate rows": ~df.duplicated(),
        },
        name,
        log,
    )
    id_cols = ["person_mal_id", "anime_mal_id", "character_mal_id"]
    df[id_cols] = df[id_cols].astype("int32")
    df[["role", "language"]] = df[["role", "language"]].astype("category")
    log.size(name, raw_rows, len(df))
    return df


def clean_recommendations(log: CleaningLog, anime_ids: pd.Index) -> pd.DataFrame:
    name = "recommendations"
    df = pd.read_csv(raw_path(name))
    raw_rows = len(df)
    df = _drop_invalid(
        df,
        {
            "missing values": df.notna().all(axis=1),
            "self-recommendation": df["mal_id"] != df["recommendation_mal_id"],
            "unknown source anime": df["mal_id"].isin(anime_ids),
            "unknown recommended anime": df["recommendation_mal_id"].isin(anime_ids),
            "duplicate pair": ~df.duplicated(subset=["mal_id", "recommendation_mal_id"]),
        },
        name,
        log,
    )
    df = df.astype("int32")
    log.size(name, raw_rows, len(df))
    return df


def _username_to_id(usernames: pd.Series, user_index: pd.Index) -> np.ndarray:
    """Vectorised username -> user_id lookup (-1 when unknown or missing).

    Works on the (few) distinct categories instead of every row.
    """
    cat = usernames.astype("category")
    lookup = user_index.get_indexer(cat.cat.categories.astype(str).str.strip())
    codes = cat.cat.codes.to_numpy()
    return np.where(codes >= 0, lookup[codes], -1).astype("int32")


def clean_favs(
    log: CleaningLog,
    user_index: pd.Index,
    anime_ids: pd.Index,
    character_ids: pd.Index,
    person_ids: pd.Index,
) -> pd.DataFrame:
    name = "favs"
    df = pd.read_csv(raw_path(name), dtype={"username": "category", "fav_type": "category"})
    raw_rows = len(df)
    df["user_id"] = _username_to_id(df["username"], user_index)
    ref_ok = (
        ((df["fav_type"] == "anime") & df["id"].isin(anime_ids))
        | ((df["fav_type"] == "character") & df["id"].isin(character_ids))
        | ((df["fav_type"] == "people") & df["id"].isin(person_ids))
        | (df["fav_type"] == "company")  # no company table to validate against
    )
    df = _drop_invalid(
        df,
        {
            "missing values": df[["username", "fav_type", "id"]].notna().all(axis=1),
            "username not in profiles": df["user_id"] >= 0,
            "invalid fav_type": df["fav_type"].isin(["anime", "character", "people", "company"]),
            "id not found in the referenced table": ref_ok,
            "duplicate (user, type, id)": ~df.duplicated(subset=["username", "fav_type", "id"]),
        },
        name,
        log,
    )
    df = df.drop(columns=["username"])
    df["id"] = df["id"].astype("int32")
    df["fav_type"] = df["fav_type"].cat.remove_unused_categories()
    log.size(name, raw_rows, len(df))
    return df[["user_id", "fav_type", "id"]]


# --------------------------------------------------------------------------- #
# Ratings: 124 M rows, processed in chunks and streamed to parquet
# --------------------------------------------------------------------------- #
RATINGS_DTYPES = {
    "username": "category",
    "anime_id": "int32",
    "status": "category",
    "score": "int8",
    "is_rewatching": "float32",
    "num_watched_episodes": "int32",
}


def _ratings_chunk_checks(
    chunk: pd.DataFrame,
    user_id: np.ndarray,
    status: np.ndarray,
    max_episodes: pd.Series,
    anime_ids: pd.Index,
    not_aired_ids: pd.Index,
) -> dict[str, np.ndarray]:
    score = chunk["score"].to_numpy()
    eps = chunk["num_watched_episodes"].to_numpy()
    rewatch = chunk["is_rewatching"].to_numpy()
    cap = chunk["anime_id"].map(max_episodes).to_numpy(dtype="float64")
    cap = np.where(np.isnan(cap), config.MAX_UNKNOWN_EPISODES, cap)
    is_ptw = status == STATUS_LABELS.index("plan_to_watch")
    is_completed = status == STATUS_LABELS.index("completed")
    not_aired = chunk["anime_id"].isin(not_aired_ids).to_numpy()
    return {
        "missing or unknown username": user_id >= 0,
        "invalid status": status >= 0,
        "score outside 0-10": (score >= 0) & (score <= 10),
        "is_rewatching not 0/1": np.isin(rewatch, [0.0, 1.0]),
        "unknown anime_id": chunk["anime_id"].isin(anime_ids).to_numpy(),
        "watched episodes < 0 or > anime length": (eps >= 0) & (eps <= cap),
        "plan_to_watch with progress, score or rewatch":
            ~(is_ptw & ((eps > 0) | (score > 0) | (rewatch == 1.0))),
        "completed with 0 watched episodes": ~(is_completed & (eps == 0)),
        "activity on a not-yet-aired anime": ~(not_aired & ((eps > 0) | (score > 0) | ~is_ptw)),
    }


def clean_ratings(
    log: CleaningLog,
    details: pd.DataFrame,
    user_index: pd.Index,
    on_chunk=None,
    chunk_rows: int = config.RATINGS_CHUNK_ROWS,
) -> int:
    """Clean ratings.csv chunk by chunk and stream the result to parquet.

    ``on_chunk(clean_chunk)`` is called for every cleaned chunk, which lets the
    caller compute aggregates in the same single pass over the 4.5 GB file.
    Returns the number of clean rows written.
    """
    name = "ratings"
    anime_ids = pd.Index(details["mal_id"])
    max_episodes = details.dropna(subset=["episodes"]).set_index("mal_id")["episodes"].astype("int32")
    not_aired_ids = pd.Index(details.loc[details["status"] == "Not yet aired", "mal_id"])

    failures: dict[str, int] = {}
    nan_rewatch = 0
    raw_rows = clean_rows = 0
    writer = None
    schema = pa.schema([
        ("user_id", pa.int32()), ("anime_id", pa.int32()), ("status", pa.int8()),
        ("score", pa.int8()), ("is_rewatching", pa.int8()), ("num_watched_episodes", pa.int16()),
    ])
    reader = pd.read_csv(raw_path(name), dtype=RATINGS_DTYPES, chunksize=chunk_rows)
    try:
        writer = pq.ParquetWriter(config.clean_path(name), schema, compression="zstd")
        for chunk in reader:
            raw_rows += len(chunk)
            # Missing rewatch flag: MAL omits it when the user is not rewatching.
            missing = chunk["is_rewatching"].isna()
            nan_rewatch += int(missing.sum())
            chunk["is_rewatching"] = chunk["is_rewatching"].fillna(0.0)

            user_id = _username_to_id(chunk["username"], user_index)
            status = pd.Categorical(chunk["status"], categories=STATUS_LABELS).codes.astype("int8")
            checks = _ratings_chunk_checks(chunk, user_id, status, max_episodes, anime_ids, not_aired_ids)
            keep = np.ones(len(chunk), dtype=bool)
            for label, valid in checks.items():
                failures[label] = failures.get(label, 0) + int((~valid).sum())
                keep &= valid

            clean = pd.DataFrame({
                "user_id": user_id[keep],
                "anime_id": chunk["anime_id"].to_numpy()[keep],
                "status": status[keep],
                "score": chunk["score"].to_numpy()[keep],
                "is_rewatching": chunk["is_rewatching"].to_numpy()[keep].astype("int8"),
                "num_watched_episodes": chunk["num_watched_episodes"].to_numpy()[keep].astype("int16"),
            })
            clean_rows += len(clean)
            writer.write_table(pa.Table.from_pandas(clean, schema=schema, preserve_index=False))
            if on_chunk is not None:
                on_chunk(clean)
    finally:
        if writer is not None:
            writer.close()

    log.add(name, "missing is_rewatching", nan_rewatch, "filled with 0")
    for label, count in failures.items():
        log.add(name, label, count, "dropped")
    log.size(name, raw_rows, clean_rows)
    return clean_rows
