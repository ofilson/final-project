"""Movie category flags and re-entries, for make_final_dataset.py and review_data.py.

A movie can have any of these flags (they aren't exclusive; a movie with none
is an ordinary new release):
    is_re_release   an older film back in theaters: the year in movie_key is
                    RE_RELEASE_YEARS or more before the chart year ("Godzilla
                    (1954)" on a 2004 chart), or the same movie_key opened
                    RE_ENTRY_DAYS or more earlier in the data.
    is_performance  a concert or stage capture: The Numbers' genre
                    Concert/Performance, or TMDB genres Music and Documentary
                    with a concert word in the title. Music documentaries
                    without one (a biography of a singer) are left as
                    documentaries.
    is_event        an event screening: an EVENT_COMPANIES company, an
                    EVENT_TITLE_PATTERN in the name, or a compilation of mixed
                    genres (Oscar shorts, cat video festivals).
    is_anime        Japanese animation (original language ja and an
                    ANIMATED_METHODS production method). Not a category of release, but the
                    fan-driven releases the critic score target struggles with.

Re-entries: the same movie_key opening again less than RE_ENTRY_DAYS after an
earlier appearance (a film coming back onto the chart, or moving from a
festival run to a release). It is the same film with the same scores, so
make_final_dataset.py keeps only its first appearance.

OVERRIDES_PATH (committed, edit by hand) sets a flag for one movie when the rules
get it wrong; see that file. The rules were checked against review_data.py's
output on the real data; see FUTURE_ENHANCEMENTS.md.
"""

import json
import re
from pathlib import Path

import pandas as pd

OVERRIDES_PATH = Path(__file__).resolve().parent / "category_overrides.csv"

RE_RELEASE_YEARS = 5  # 2-4 years off are mostly late US releases of foreign films, or a production year in the key
RE_ENTRY_DAYS = 365  # same movie_key sooner than this: a re-entry (dropped); later: a re-release
# Not "National Theatre": TMDB lists it on feature films made from its plays (The History Boys).
EVENT_COMPANIES = ["Fathom", "Trafalgar", "Metropolitan Opera", "Met Opera", "CinemaLive", "Cinema Live",
                   "Piece of Magic"]
EVENT_TITLE_PATTERN = (r"\b(\d+(st|nd|rd|th) anniversary|fan event|double feature|marathon|live from|encore|"
                       r"oscar[- ]nominated|oscar shorts|academy award nominated short|re-?release|remastered|"
                       r"national theatre live|nt live|live in hd|live viewing)\b")
CONCERT_TITLE_PATTERN = r"\b(?:live|concert|tour|experience|release party|in performance)\b"
MIXED_GENRES = {"Multiple Genres", "Reality"}  # with source Compilation: an event, not an anthology film
# Not "Animation/Live Action": live action with CGI (Shin Godzilla).
ANIMATED_METHODS = {"Digital Animation", "Hand Animation", "Stop-Motion Animation", "Rotoscoping"}
FLAGS = ["is_re_release", "is_performance", "is_event", "is_anime"]


def items(cell) -> list:
    if isinstance(cell, list):
        return cell
    try:
        value = json.loads(cell) if isinstance(cell, str) else []
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def key_year(movie_key: pd.Series) -> pd.Series:
    return pd.to_numeric(movie_key.str.extract(r"\((\d{4})", expand=False), errors="coerce")


def days_since_first(df: pd.DataFrame) -> pd.Series:
    """Days since the same movie_key first opened in df (0 for its first appearance)."""
    dates = pd.to_datetime(df["chart_date"])
    return (dates - dates.groupby(df["movie_key"]).transform("min")).dt.days


def re_entries(df: pd.DataFrame) -> pd.Series:
    """True for a movie_key opening again less than RE_ENTRY_DAYS after its first appearance."""
    days = days_since_first(df)
    return (days > 0) & (days < RE_ENTRY_DAYS)


def flags(df: pd.DataFrame) -> pd.DataFrame:
    """The FLAGS columns (bool) for every row, plus "why" (what matched, for review),
    with OVERRIDES_PATH applied. df has final_dataset.csv's columns; chart_date
    may be text or dates, genres and companies JSON text or lists."""
    dates = pd.to_datetime(df["chart_date"])
    name = df["movie_name"].fillna("").astype(str)
    genres = df["genres"].map(items)
    companies = df["companies"].map(items)

    old_key = key_year(df["movie_key"]) <= dates.dt.year - RE_RELEASE_YEARS
    back_again = days_since_first(df) >= RE_ENTRY_DAYS
    company_pattern = re.compile("|".join(re.escape(c) for c in EVENT_COMPANIES), re.IGNORECASE)
    event_company = companies.map(lambda names: next((n for n in names if company_pattern.search(str(n))), ""))
    event_title = name.str.extract(f"({EVENT_TITLE_PATTERN})", flags=re.IGNORECASE)[0]
    concert_title = name.str.contains(CONCERT_TITLE_PATTERN, case=False, regex=True)
    music_doc = genres.map(lambda g: "Music" in g and "Documentary" in g)

    result = pd.DataFrame({
        "is_re_release": old_key | back_again,
        "is_performance": (df["genre"] == "Concert/Performance") | (music_doc & concert_title),
        "is_event": (event_company != "") | event_title.notna()
                    | ((df["source"] == "Compilation") & df["genre"].isin(MIXED_GENRES)),
        "is_anime": (df["tmdb_original_language"] == "ja") & df["production_method"].isin(ANIMATED_METHODS),
    }, index=df.index)

    why = pd.Series("", index=df.index)
    why += ("key year " + key_year(df["movie_key"]).astype("Int64").astype(str) + "; ").where(old_key, "")
    why += pd.Series("opened again a year+ later; ", index=df.index).where(back_again, "")
    why += ("company " + event_company + "; ").where(event_company != "", "")
    why += ("title '" + event_title.fillna("") + "'; ").where(event_title.notna(), "")
    result["why"] = why.str.rstrip("; ")
    return apply_overrides(df, result)


def read_overrides() -> pd.DataFrame:
    if not OVERRIDES_PATH.exists():
        return pd.DataFrame(columns=["chart_date", "movie_name", *FLAGS, "note"])
    return pd.read_csv(OVERRIDES_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def apply_overrides(df: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Set the flags OVERRIDES_PATH gives (TRUE/FALSE; blank = keep the rule's)."""
    overrides = read_overrides()
    if overrides.empty:
        return result
    dates = pd.to_datetime(df["chart_date"]).dt.strftime("%Y-%m-%d")
    names = df["movie_name"].fillna("").astype(str).str.strip()
    unmatched = []
    for row in overrides.itertuples(index=False):
        match = (dates == row.chart_date.strip()) & (names == row.movie_name.strip())
        if not match.any():
            unmatched.append(f"{row.movie_name} ({row.chart_date})")
            continue
        for flag in FLAGS:
            value = str(getattr(row, flag, "")).strip().lower()
            if value in ("true", "false"):
                result.loc[match, flag] = value == "true"
                result.loc[match, "why"] = "override: " + row.note.strip()
    if unmatched:
        print(f"WARNING: {len(unmatched)} row(s) in {OVERRIDES_PATH.name} match no movie (chart_date and "
              f"movie_name must match final_dataset.csv exactly): {', '.join(unmatched[:10])}")
    return result
