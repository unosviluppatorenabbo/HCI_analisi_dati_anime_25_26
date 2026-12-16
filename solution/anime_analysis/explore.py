"""Query functions behind the interactive explorer (notebook 05).

Each function works on its own (call it from any notebook cell) and is wrapped
by ipywidgets in the explorer, so the logic stays testable and the notebook
stays readable. Results are returned as DataFrames / figures so they can be
reused, exported or embedded in an article.
"""
from __future__ import annotations

import html
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import plotting
from .data import load, load_agg, load_anime


# --------------------------------------------------------------------------- #
# Cached data access
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def anime_table(include_adult: bool = False) -> pd.DataFrame:
    anime = load_anime(main_types_only=False, include_adult=include_adult)
    ratings = load_agg("anime_ratings")[["anime_id", "mean_score", "n_scored", "drop_rate"]]
    ratings = ratings.rename(columns={"mean_score": "sample_mean_score", "n_scored": "sample_n_scored",
                                      "drop_rate": "sample_drop_rate"})
    return anime.merge(ratings, left_on="mal_id", right_on="anime_id", how="left").drop(columns="anime_id")


@lru_cache(maxsize=None)
def _anime_favs() -> pd.DataFrame:
    favs = load("favs")
    return favs.loc[favs["fav_type"] == "anime", ["user_id", "id"]].reset_index(drop=True)


def all_values(column: str) -> list[str]:
    """Sorted distinct values of a list column (e.g. every genre)."""
    values = anime_table()[column].explode().dropna().unique()
    return sorted(values)


def find_anime(query: str, limit: int = 10) -> pd.DataFrame:
    """Case-insensitive title search, most popular matches first."""
    anime = anime_table(include_adult=False)
    query = query.strip().lower()
    if not query:
        return anime.iloc[0:0]
    mask = anime["title"].str.lower().str.contains(query, regex=False)
    mask |= anime["title_japanese"].fillna("").str.contains(query, regex=False)
    return anime[mask].sort_values("members", ascending=False).head(limit)


def resolve_anime(query: str | int) -> pd.Series | None:
    """Return the best matching anime for a title query or a MAL id."""
    anime = anime_table(include_adult=False)
    if isinstance(query, (int, np.integer)):
        rows = anime[anime["mal_id"] == query]
    else:
        exact = anime[anime["title"].str.lower() == str(query).strip().lower()]
        rows = exact if len(exact) else find_anime(str(query), limit=1)
    return rows.iloc[0] if len(rows) else None


# --------------------------------------------------------------------------- #
# Ranking / filtering
# --------------------------------------------------------------------------- #
SORT_OPTIONS = {
    "Score (MAL)": "score",
    "Popularity (members)": "members",
    "Favourites": "favorites",
    "Lowest drop rate": "drop_rate",
    "Most polarising (vote std)": "vote_std",
}


def top_anime(
    genre: str | None = None,
    anime_type: str | None = None,
    year_range: tuple[int, int] = (1960, 2026),
    min_members: int = 10_000,
    sort_by: str = "score",
    n: int = 15,
    include_adult: bool = False,
) -> pd.DataFrame:
    """Top-N anime matching the filters. ``genre`` also matches themes and demographics."""
    anime = anime_table(include_adult=include_adult)
    mask = anime["start_year"].between(*year_range) & (anime["members"] >= min_members)
    if anime_type:
        mask &= anime["type"] == anime_type
    if genre:
        has = lambda col: anime[col].map(lambda items: genre in items)  # noqa: E731
        mask &= has("genres") | has("themes") | has("demographics")
    ascending = sort_by == "drop_rate"
    result = anime[mask].dropna(subset=[sort_by]).sort_values(sort_by, ascending=ascending).head(n)
    columns = ["title", "type", "start_year", "episodes", "score", "members", "favorites", "drop_rate", "studios"]
    out = result[columns].copy()
    out["studios"] = out["studios"].map(", ".join)
    out.index = range(1, len(out) + 1)
    return out


def style_top(df: pd.DataFrame):
    """Readable formatting for :func:`top_anime` results."""
    return (df.style
            .format({"score": "{:.2f}", "members": "{:,.0f}", "favorites": "{:,.0f}",
                     "drop_rate": "{:.1%}", "episodes": "{:.0f}", "start_year": "{:.0f}"}, na_rep="–")
            .background_gradient(subset=["score"], cmap="Greens", vmin=6, vmax=9.2)
            .bar(subset=["members"], color="#9ecae1"))


# --------------------------------------------------------------------------- #
# Anime card
# --------------------------------------------------------------------------- #
def anime_characters(mal_id: int, n: int = 8) -> pd.DataFrame:
    links = load("character_anime_works")
    chars = load("characters")[["character_mal_id", "name", "favorites"]]
    out = links[links["anime_mal_id"] == mal_id].merge(chars, on="character_mal_id")
    return out.sort_values(["role", "favorites"], ascending=[True, False]).head(n)[["name", "role", "favorites"]]


def anime_staff(mal_id: int) -> pd.DataFrame:
    roles = ["Director", "Original Creator", "Music", "Character Design", "Series Composition"]
    works = load("person_anime_works")
    people = load("person_details")[["person_mal_id", "name"]]
    staff = works[(works["anime_mal_id"] == mal_id) & works["position"].isin(roles)].merge(people, on="person_mal_id")
    out = staff.groupby("position", observed=True)["name"].agg(", ".join).reindex(roles).dropna()
    return out.rename_axis("role").reset_index(name="people")


def anime_voice_cast(mal_id: int, language: str = "Japanese", n: int = 8) -> pd.DataFrame:
    voice = load("person_voice_works")
    people = load("person_details")[["person_mal_id", "name"]].rename(columns={"name": "voice_actor"})
    chars = load("characters")[["character_mal_id", "name", "favorites"]].rename(columns={"name": "character"})
    cast = voice[(voice["anime_mal_id"] == mal_id) & (voice["language"] == language)]
    cast = cast.merge(people, on="person_mal_id").merge(chars, on="character_mal_id")
    return cast.sort_values(["role", "favorites"], ascending=[True, False]).head(n)[["character", "voice_actor", "role"]]


def recommended_with(mal_id: int, n: int = 8) -> pd.DataFrame:
    """Anime users recommended for ``mal_id`` (both directions of the link)."""
    recs = load("recommendations")
    linked = pd.concat([
        recs.loc[recs["mal_id"] == mal_id, "recommendation_mal_id"],
        recs.loc[recs["recommendation_mal_id"] == mal_id, "mal_id"],
    ]).unique()
    anime = anime_table(include_adult=True)
    out = anime[anime["mal_id"].isin(linked)].sort_values("members", ascending=False).head(n)
    return out[["title", "type", "start_year", "score", "members"]]


def fans_also_love(mal_id: int, n: int = 10, min_common: int = 30) -> pd.DataFrame:
    """Anime most over-represented among the favourites of fans of ``mal_id``.

    ``lift`` = P(fav Y | fav X) / P(fav Y): values > 1 mean fans of X like Y more
    than the average user does. Requiring ``min_common`` shared fans avoids
    spurious high lifts from tiny counts.
    """
    favs = _anime_favs()
    fans = favs.loc[favs["id"] == mal_id, "user_id"]
    if fans.empty:
        return pd.DataFrame(columns=["title", "shared_fans", "pct_of_fans", "lift"])
    n_users = favs["user_id"].nunique()
    co = favs[favs["user_id"].isin(fans) & (favs["id"] != mal_id)]["id"].value_counts()
    co = co[co >= min_common]
    base = favs["id"].value_counts()
    result = pd.DataFrame({"shared_fans": co, "pct_of_fans": co / len(fans)})
    result["lift"] = result["pct_of_fans"] / (base.reindex(result.index) / n_users)
    titles = anime_table(include_adult=True).set_index("mal_id")["title"]
    result.insert(0, "title", titles.reindex(result.index))
    # Rank by a blend of strength and support so famous and niche titles both appear.
    result["rank_key"] = np.log(result["lift"]) * np.log1p(result["shared_fans"])
    return result.sort_values("rank_key", ascending=False).drop(columns="rank_key").head(n)


def _info_html(row: pd.Series) -> str:
    def fmt(value, pattern="{}"):
        return "–" if pd.isna(value) else pattern.format(value)

    facts = {
        "Type": row["type"], "Episodes": fmt(row["episodes"]), "Aired": fmt(row["start_year"]),
        "Status": row["status"], "Source": row["source"],
        "Studios": ", ".join(list(row["studios"])) or "–",
        "Genres": ", ".join(list(row["genres"]) + list(row["themes"])) or "–",
        "Score": f"{fmt(row['score'], '{:.2f}')} (by {fmt(row['scored_by'], '{:,}')} users)",
        "Rank / Popularity": f"#{fmt(row['rank'])} / #{fmt(row['popularity'])}",
        "Members / Favourites": f"{row['members']:,} / {row['favorites']:,}",
        "Streaming": ", ".join(row["streaming"]) or "–",
    }
    rows = "".join(f"<tr><th style='text-align:left;padding-right:12px'>{k}</th>"
                   f"<td style='text-align:left'>{html.escape(str(v))}</td></tr>" for k, v in facts.items())
    synopsis = html.escape(str(row["synopsis"])[:600]) if pd.notna(row["synopsis"]) else ""
    return (
        f"<div style='display:flex;gap:18px;align-items:flex-start'>"
        f"<img src='{row['image_url']}' style='width:160px;border-radius:6px' alt='poster'>"
        f"<div><h2 style='margin:0'><a href='{row['url']}' target='_blank'>{html.escape(row['title'])}</a></h2>"
        f"<div style='color:grey'>{html.escape(str(row['title_japanese'] or ''))}</div>"
        f"<table style='margin-top:6px'>{rows}</table>"
        f"<p style='max-width:720px'>{synopsis}…</p></div></div>"
    )


def plot_anime_votes(row: pd.Series):
    """Score histogram and list-status breakdown for one anime."""
    stats = load("stats").set_index("mal_id")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [3, 2]})
    if row["mal_id"] in stats.index:
        s = stats.loc[row["mal_id"]]
        votes = [s[f"score_{i}_votes"] for i in range(1, 11)]
        total = sum(votes)
        if total:
            ax1.bar(range(1, 11), np.array(votes) / total, color=plotting_color(0))
            ax1.axvline(s["vote_mean"], color="black", ls="--", lw=1, label=f"mean {s['vote_mean']:.2f}")
            ax1.legend()
        ax1.set(xticks=range(1, 11), xlabel="score", title="How users scored it")
        plotting.percent(ax1)
        status = s[["watching", "completed", "on_hold", "dropped", "plan_to_watch"]].astype(float)
        ax2.barh(status.index[::-1], status.values[::-1] / status.sum(), color=plotting_color(1))
        plotting.percent(ax2, "x")
        ax2.set(title="Where it sits in users' lists")
    fig.tight_layout()
    return fig


def plotting_color(i: int):
    import seaborn as sns
    return sns.color_palette(plotting.PALETTE)[i]


def anime_card(query: str | int):
    """Everything about one anime, ready to be shown to a fan or a journalist."""
    from IPython.display import HTML, display

    row = resolve_anime(query)
    if row is None:
        display(HTML(f"<b>No anime matches '{html.escape(str(query))}'.</b>"))
        return
    display(HTML(_info_html(row)))
    plot_anime_votes(row)
    plt.show()
    sections = {
        "Key staff": anime_staff(row["mal_id"]),
        "Main characters & Japanese cast": anime_voice_cast(row["mal_id"]),
        "Users recommend it together with": recommended_with(row["mal_id"]),
        "Fans who favourited it also love": fans_also_love(row["mal_id"]),
    }
    for title, table in sections.items():
        display(HTML(f"<h4 style='margin-bottom:2px'>{title}</h4>"))
        if table.empty:
            display(HTML("<i>no data</i>"))
        else:
            display(table.style.format(precision=2, thousands=",").hide(axis="index"))


# --------------------------------------------------------------------------- #
# Trends, studios, people, comparisons
# --------------------------------------------------------------------------- #
def genre_trend(tags: list[str], year_range: tuple[int, int] = (1980, 2024), share: bool = True,
                smooth: int = 3):
    """Yearly number (or share) of anime carrying each tag (genre, theme or demographic)."""
    anime = anime_table()
    anime = anime[anime["is_main_type"] & anime["start_year"].between(*year_range)]
    per_year = anime.groupby("start_year").size()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for tag in tags:
        has = anime["genres"].map(lambda g: tag in g) | anime["themes"].map(lambda t: tag in t) \
            | anime["demographics"].map(lambda d: tag in d)
        series = anime[has].groupby("start_year").size().reindex(per_year.index, fill_value=0)
        if share:
            series = series / per_year
        ax.plot(series.index, series.rolling(smooth, center=True, min_periods=1).mean(), lw=2.2, label=tag)
    if share:
        plotting.percent(ax)
    ax.set(xlabel="first air year", ylabel="share of new anime" if share else "new anime per year")
    ax.legend(ncol=min(len(tags), 4))
    ax.set_title(f"{'Share' if share else 'Number'} of new anime per year ({smooth}-year rolling mean)",
                 loc="left")
    fig.tight_layout()
    return fig


def studio_profile(studio: str, n_top: int = 10):
    """Output over time and best-rated works of a studio."""
    from IPython.display import HTML, display

    anime = anime_table()
    works = anime[anime["studios"].map(lambda s: studio in s) & anime["is_main_type"]]
    if works.empty:
        display(HTML(f"<b>No anime for studio '{html.escape(studio)}'.</b>"))
        return
    fig, ax1 = plt.subplots(figsize=(11, 4))
    per_year = works.groupby("start_year").agg(n=("mal_id", "size"), score=("score", "mean"))
    ax1.bar(per_year.index, per_year["n"], color=plotting_color(0), alpha=0.7, label="anime released")
    ax1.set_ylabel("anime released")
    ax2 = ax1.twinx()
    ax2.plot(per_year.index, per_year["score"], "o-", color=plotting_color(3), label="mean score")
    ax2.set_ylabel("mean MAL score")
    ax2.grid(False)
    weighted = np.average(works["score"].dropna(), weights=works.dropna(subset=["score"])["scored_by"]) \
        if works["score"].notna().any() else np.nan
    ax1.set_title(f"{studio}: {len(works)} anime, audience-weighted mean score {weighted:.2f}", loc="left")
    fig.tight_layout()
    plt.show()
    display(top_by_ids(works, n_top))


def top_by_ids(works: pd.DataFrame, n: int) -> pd.DataFrame:
    cols = ["title", "type", "start_year", "score", "members"]
    return works.sort_values("members", ascending=False).head(n)[cols].style.format(
        {"score": "{:.2f}", "members": "{:,.0f}", "start_year": "{:.0f}"}, na_rep="–").hide(axis="index")


def find_person(query: str) -> pd.Series | None:
    people = load("person_details")
    query = query.strip().lower()
    exact = people[people["name"].str.lower() == query]
    if exact.empty:
        alt = load("person_alternate_names")
        ids = alt.loc[alt["alt_name"].str.lower() == query, "person_mal_id"]
        exact = people[people["person_mal_id"].isin(ids)]
    if exact.empty:
        exact = people[people["name"].str.lower().str.contains(query, regex=False)]
    return exact.sort_values("favorites", ascending=False).iloc[0] if len(exact) else None


def person_profile(query: str, n: int = 12):
    """Roles of a voice actor or staff member, most popular anime first."""
    from IPython.display import HTML, display

    person = find_person(query)
    if person is None:
        display(HTML(f"<b>No person matches '{html.escape(query)}'.</b>"))
        return
    anime = anime_table(include_adult=True)[["mal_id", "title", "start_year", "score", "members"]]
    voice = load("person_voice_works")
    voice = voice[voice["person_mal_id"] == person["person_mal_id"]]
    chars = load("characters")[["character_mal_id", "name"]].rename(columns={"name": "character"})
    roles = voice.merge(chars, on="character_mal_id").merge(anime, left_on="anime_mal_id", right_on="mal_id")
    staff = load("person_anime_works")
    staff = staff[staff["person_mal_id"] == person["person_mal_id"]].merge(
        anime, left_on="anime_mal_id", right_on="mal_id")
    birthday = person["birthday"].date() if pd.notna(person["birthday"]) else "unknown"
    display(HTML(
        f"<div style='display:flex;gap:16px'><img src='{person['image_url']}' style='width:110px;border-radius:6px'>"
        f"<div><h2 style='margin:0'><a href='{person['url']}' target='_blank'>{html.escape(person['name'])}</a></h2>"
        f"Born: {birthday} · Favourites on MAL: {person['favorites']:,}<br>"
        f"Voice roles: {len(roles):,} · Staff credits: {len(staff):,}</div></div>"))
    if len(roles):
        display(HTML("<h4>Most popular voice roles</h4>"))
        top = roles.sort_values("members", ascending=False).drop_duplicates("character").head(n)
        display(top[["character", "title", "role", "language", "start_year", "score"]]
                .style.format({"score": "{:.2f}", "start_year": "{:.0f}"}, na_rep="–").hide(axis="index"))
    if len(staff):
        display(HTML("<h4>Staff credits by role</h4>"))
        summary = (staff.groupby("role_group", observed=True)
                   .agg(credits=("mal_id", "nunique"), mean_score=("score", "mean"),
                        best_known=("title", lambda t: t.iloc[0]))
                   .sort_values("credits", ascending=False).head(n))
        display(summary.style.format({"mean_score": "{:.2f}"}, na_rep="–"))


def compare_anime(queries: list[str]):
    """Overlay the score distributions and key metrics of several anime."""
    rows = [r for r in (resolve_anime(q) for q in queries) if r is not None]
    if not rows:
        print("No matching anime.")
        return None
    stats = load("stats").set_index("mal_id")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    width = 0.8 / len(rows)
    for i, row in enumerate(rows):
        if row["mal_id"] not in stats.index:
            continue
        s = stats.loc[row["mal_id"]]
        votes = np.array([s[f"score_{k}_votes"] for k in range(1, 11)], dtype=float)
        if votes.sum():
            ax.bar(np.arange(1, 11) + (i - (len(rows) - 1) / 2) * width, votes / votes.sum(), width=width,
                   label=f"{row['title']} (mean {s['vote_mean']:.2f}, drop {s['drop_rate']:.0%})")
    ax.set(xticks=range(1, 11), xlabel="score", ylabel="share of votes")
    plotting.percent(ax)
    ax.legend(fontsize=9)
    ax.set_title("Score distributions compared", loc="left")
    fig.tight_layout()
    return fig
