"""Pre-computed aggregates.

The cleaned ratings table has >100 M rows; analysing it interactively in a
notebook would be slow and memory hungry. :class:`RatingsAggregator` is fed
every cleaned chunk during the single cleaning pass and produces compact,
additive summaries (sums and counts, so partial results from different chunks
can simply be added together):

* ``anime_ratings``        - one row per anime (list size, user mean score, ...)
* ``user_ratings``         - one row per user (activity, mean score given, ...)
* ``anime_by_gender``      - per anime and user gender
* ``anime_by_age``         - per anime and user age group
* ``score_hist_by_gender`` - score distribution per gender
* ``score_hist_by_age``    - score distribution per age group
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import STATUS_LABELS

_COMPLETED = STATUS_LABELS.index("completed")
_DROPPED = STATUS_LABELS.index("dropped")
_PTW = STATUS_LABELS.index("plan_to_watch")


class RatingsAggregator:
    """Accumulates additive statistics over cleaned rating chunks."""

    def __init__(self, profiles: pd.DataFrame) -> None:
        # Arrays indexed by user_id give O(1) vectorised attribute lookups.
        self.gender_labels = ["Male", "Female", "Non-Binary"]
        self.age_labels = list(profiles["age_group"].cat.categories)
        self.user_gender = (
            pd.Categorical(profiles["gender"], categories=self.gender_labels).codes.astype("int8")
        )
        self.user_age = profiles["age_group"].cat.codes.to_numpy().astype("int8")
        self._parts: dict[str, list[pd.DataFrame]] = {
            "anime": [], "user": [], "anime_gender": [], "anime_age": [],
            "hist_gender": [], "hist_age": [],
        }

    @staticmethod
    def _measures(chunk: pd.DataFrame) -> pd.DataFrame:
        score = chunk["score"].to_numpy().astype("int32")
        status = chunk["status"].to_numpy()
        return pd.DataFrame({
            "n_entries": np.ones(len(chunk), dtype="int32"),
            "n_scored": (score > 0).astype("int32"),
            "score_sum": score,
            "score_sq_sum": score * score,
            "completed": (status == _COMPLETED).astype("int32"),
            "dropped": (status == _DROPPED).astype("int32"),
            "plan_to_watch": (status == _PTW).astype("int32"),
            "rewatching": chunk["is_rewatching"].to_numpy().astype("int32"),
            "episodes_watched": chunk["num_watched_episodes"].to_numpy().astype("int64"),
        })

    def update(self, chunk: pd.DataFrame) -> None:
        m = self._measures(chunk)
        user_id = chunk["user_id"].to_numpy()
        m["anime_id"] = chunk["anime_id"].to_numpy()
        m["user_id"] = user_id
        m["gender"] = self.user_gender[user_id]
        m["age_group"] = self.user_age[user_id]
        m["score"] = chunk["score"].to_numpy()
        value_cols = [c for c in m.columns if c not in {"anime_id", "user_id", "gender", "age_group", "score"}]

        self._parts["anime"].append(m.groupby("anime_id")[value_cols].sum())
        self._parts["user"].append(m.groupby("user_id")[value_cols].sum())
        known_g = m[m["gender"] >= 0]
        known_a = m[m["age_group"] >= 0]
        self._parts["anime_gender"].append(known_g.groupby(["anime_id", "gender"])[value_cols].sum())
        self._parts["anime_age"].append(known_a.groupby(["anime_id", "age_group"])[value_cols].sum())
        scored_g = known_g[known_g["score"] > 0]
        scored_a = known_a[known_a["score"] > 0]
        self._parts["hist_gender"].append(scored_g.groupby(["gender", "score"]).size().to_frame("n"))
        self._parts["hist_age"].append(scored_a.groupby(["age_group", "score"]).size().to_frame("n"))

    def _combine(self, key: str) -> pd.DataFrame:
        parts = self._parts[key]
        combined = pd.concat(parts).groupby(level=list(range(parts[0].index.nlevels))).sum()
        self._parts[key] = [combined]  # keep memory bounded if called twice
        return combined.reset_index()

    @staticmethod
    def _add_rates(df: pd.DataFrame) -> pd.DataFrame:
        scored = df["n_scored"].where(df["n_scored"] > 0)
        df["mean_score"] = df["score_sum"] / scored
        df["std_score"] = np.sqrt((df["score_sq_sum"] / scored - df["mean_score"] ** 2).clip(lower=0))
        started = (df["n_entries"] - df["plan_to_watch"]).where(lambda s: s > 0)
        df["drop_rate"] = df["dropped"] / started
        df["completion_rate"] = df["completed"] / started
        return df

    def finalize(self) -> dict[str, pd.DataFrame]:
        gender_cat = pd.CategoricalDtype(self.gender_labels)
        age_cat = pd.CategoricalDtype(self.age_labels, ordered=True)

        def label(df: pd.DataFrame, col: str, dtype: pd.CategoricalDtype) -> pd.DataFrame:
            df[col] = pd.Categorical.from_codes(df[col].astype(int), dtype=dtype)
            return df

        return {
            "anime_ratings": self._add_rates(self._combine("anime")),
            "user_ratings": self._add_rates(self._combine("user")),
            "anime_by_gender": label(self._add_rates(self._combine("anime_gender")), "gender", gender_cat),
            "anime_by_age": label(self._add_rates(self._combine("anime_age")), "age_group", age_cat),
            "score_hist_by_gender": label(self._combine("hist_gender"), "gender", gender_cat),
            "score_hist_by_age": label(self._combine("hist_age"), "age_group", age_cat),
        }


def explode_list(details: pd.DataFrame, column: str, value_name: str | None = None) -> pd.DataFrame:
    """One row per (anime, list item), e.g. per (anime, genre).

    Keeps the columns most analyses need alongside the exploded value.
    """
    value_name = value_name or column.rstrip("s")
    keep = ["mal_id", "title", "type", "start_year", "decade", "score", "scored_by",
            "members", "favorites", "is_adult", "is_main_type", column]
    exploded = details[keep].explode(column).dropna(subset=[column])
    return exploded.rename(columns={column: value_name}).reset_index(drop=True)
