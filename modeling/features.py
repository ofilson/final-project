"""Shared data loading, holdout split and feature preprocessing for the models.

Every model (box office, booking weekend, legs, critic score) uses the same
inputs: the columns a theater could know before a movie is released. The
modeling scripts import from here so they all see the same features and the
same holdout.

Steps:
    load_dataset       read final_dataset.csv, parse the JSON list columns and
                       sort by WEEK (booking_date, oldest first). Adds the
                       market trend columns (add_market_trend): the mean log
                       booking gross and number of movies booked in the
                       MARKET_WEEKS weeks before each movie's week, from every
                       movie in the file, before the holdout split.
    holdout_split      every weekend from HOLDOUT_START on (a fixed date, so
                       adding or dropping rows doesn't move it). The sample
                       data has no movies before that date, so sample runs
                       use the most recent SAMPLE_HOLDOUT_SHARE instead. The
                       holdout is only scored once, after tuning. Choose
                       features, targets and settings on cross-validation
                       scores only (see .kiro/steering/holdout.md).
    weekend_folds      time-ordered cross-validation folds that split on
                       weekend boundaries, like the holdout, so every movie of
                       a week is scored by the same fold's model.

Weeks: a movie belongs to its booking_date (WEEK), the weekend a theater would
book it: its first weekend, or the first weekend with 200+ theaters when it
opened small and expanded (data/prep/make_wide_weekends.py). The holdout, the
CV folds, release_year and release_month and evaluate.py's weekly picks all
use it. chart_date, the weekend the movie first appeared on a chart, stays the
movie's key (with movie_key) and isn't an input.
    add_derived        stateless columns built from one movie's own values
                       (release year and month, franchise flag, counts, ...),
                       and the calendar categories of its WEEK: holiday (the
                       holiday in the booking weekend's window, or none) and
                       school_status (a best-guess school break, or
                       in_school). See the Calendar settings.
    make_preprocessor  the encoders that learn from the training data
                       (one-hot or native categories and multi-hot list
                       items). Unknown (a blank The Numbers left) is 0 in
                       every one-hot column, or missing for native
                       categories: blanks are far more common in older films,
                       so they aren't given a category of their own. The
                       encoders go inside the model pipeline, so in
                       cross-validation each fold learns its categories from
                       its own training part.

Reports (printed by the modeling scripts, so each run shows what was done):
    load_dataset(report=True)   rows, dates, movies per year, list columns read.
    holdout_split(report=True)  the cutoff, both parts' sizes, training target medians.
    describe_features           what each derived column is built from, and a
                                training vs holdout comparison of every input
                                (a big gap means the holdout looks different).
    describe_preprocessor       the columns the fitted encoders make: which
                                categories and list items get their own column
                                and which are grouped or left out.
    Encoders fitted during cross-validation print nothing.

Columns not used as inputs (see FEATURE_COLUMNS for the ones that are):
    Targets      inflation_adjusted_booking_weekend (the gross on booking_date),
                 inflation_adjusted_domestic_box_office, legs, critical_score.
                 inflation_adjusted_opening_weekend (the first weekend's gross)
                 is kept in the file but isn't a target any more.
    Leakage      imdb_rating, metascore, rotten_tomatoes and
                 critical_score_count: only known after release (and the
                 count follows how big the movie was).
    Theaters     opening_theaters, booking_theaters: announced only days before
                 release, later than a theater books. evaluate.py uses
                 booking_theaters as a tie-breaker.
    Booking      booking_rule (whether the movie reached 200 theaters at all)
                 and pending: only known after the booking weekend.
    Identifiers  movie_key, movie_name, tmdb_original_title, imdb_id, tmdb_id.
    Provenance   the *_source columns: where a value came from, not the movie.
                 budget_missing already covers budget_source = "median".
    Gen 1        tmdb_keywords and the cast and crew names: too many values
                 that each appear in only a few movies. The people ids, the
                 companies and the distributors are used through their track
                 records instead (TRACK_GROUPS, add_track_records); the
                 companies and distributors multi-hots are still there but are
                 excluded in the model scripts.
    Labels       production_detail labels outside PRODUCTION_DETAIL_LABELS:
                 only known after release ("Famously Bad", "Remade") or from
                 watching the film ("Scene in End Credits", "Unnamed
                 Character"). The allowlisted ones (known from the
                 announcement, credits or marketing) are a list input.
"""

import json
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# load_dataset(report=True) lists every franchise-tagged movie franchise_known treats as an original here
# (not committed), for checking the rule by hand.
FRANCHISE_ORIGINALS_PATH = Path(__file__).resolve().parent / "output" / "franchise_originals.csv"

# --- Settings ------------------------------------------------------------------
# First weekend of the holdout (real data). Fixed for all of mk2: don't move it
# to suit a result (see .kiro/steering/holdout.md). Aim for about 10% of movies;
# holdout_split(report=True) prints the share.
HOLDOUT_START = "2024-01-01"
SAMPLE_HOLDOUT_SHARE = 0.10  # sample runs only: the sample's movies all come after HOLDOUT_START
MIN_CATEGORY_COUNT = 10  # training movies a category needs for its own column or code; rarer ones share one
MIN_LIST_ITEM_COUNT = 20  # training movies a list item (genre, studio, ...) needs for its own column
MIN_DISTRIBUTOR_COUNT = 5  # training movies a distributor needs for its own column; rarer ones share "Other"
# List column -> most items it gets columns for (the most common ones); None = no limit.
LIST_COLUMNS = {
    "genres": None,
    "social_setting": 25,
    "geographical_setting": 15,
    "time_period_setting": 15,
    "companies": 30,
    "distributors": None,
    "production_detail": None,
}
# production_detail labels a booker could know before release (announcement, credits, marketing)
# -> the label the model sees. Rare labels of one kind are merged into a shared label, so they
# reach MIN_LIST_ITEM_COUNT together. Every other label is dropped (see the module docstring).
# The spellings are The Numbers' ("Shor-for-Shot Remake" included).
PRODUCTION_DETAIL_LABELS = {
    # Remakes, sequels and reboots
    "Remake": "Remake",
    "Foreign-Language Remake": "Foreign-Language Remake",
    "Live Action Remake": "Live Action Remake",
    "Director Remaking Their Own Movie": "Remake Variant",
    "Remake with a Different Genre": "Remake Variant",
    "Remake with Returning Cast Member": "Remake Variant",
    "Shor-for-Shot Remake": "Remake Variant",
    "Reimagining": "Remake Variant",
    "Reboot": "Reboot",
    "Legacy Sequel": "Legacy Sequel",
    "Prequel": "Prequel",
    "Sequels Without Their Original Stars": "Sequel Recast",
    "Sequel With Lead Character Recast": "Sequel Recast",
    "Sequels With Returning Stars": "Sequel Variant",
    "Sequel With Returning Stars Playing New Characters": "Sequel Variant",
    "Standalone Sequel": "Sequel Variant",
    "Inbetwequel": "Sequel Variant",
    "Midquel": "Sequel Variant",
    "Secret Sequel": "Sequel Variant",
    "Sequels Shot Concurrently": "Sequel Variant",
    "Franchise Crossover": "Sequel Variant",
    "Same Role": "Same Role",
    # Credits
    "Directing Yourself": "Directing Yourself",
    "Screenplay Written By the Star": "Screenplay Written By the Star",
    "Actors Making Their Directorial Debut": "Actors Making Their Directorial Debut",
    "F-Rated": "F-Rated",
    "Family Affair": "Family Affair",
    "Relatives Playing Relatives": "Family Affair",
    # Premise and marketing
    "Animal Lead": "Animal Lead",
    "Ensemble": "Ensemble",
    "Motion Capture Performance": "Motion Capture Performance",
    "Visual Effects": "Visual Effects",
    "Bollywood": "Bollywood",
    "Foreign Language": "Foreign Language",
    "Found Footage": "Found Footage",
    "Segments": "Segments",
    "Compilations": "Compilations",
    "Short Film": "Compilations",
    "Autobiographical": "Autobiographical",
    "Non-Drama Biographies": "Non-Drama Biographies",
    "Agitprop": "Agitprop",
    # Production history
    "Development Hell": "Development Hell",
    "Posthumous Release": "Posthumous Release",
}
# MultiHotEncoder settings of a list column that differ from the defaults. With other=True,
# the items that don't get a column (rare, over the limit or first seen in new data) share one Other column.
LIST_OPTIONS = {"distributors": {"min_count": MIN_DISTRIBUTOR_COUNT, "other": True}}
# -------------------------------------------------------------------------------

WEEK = "booking_date"  # the weekend a movie is booked and judged (see the module docstring)

TARGETS = {
    "box_office": "inflation_adjusted_domestic_box_office",
    "booking_weekend": "inflation_adjusted_booking_weekend",
    "legs": "legs",
    "critic_score": "critical_score",
}
# False: add_competition treats median-filled budgets (budget_missing) as unknown (blank rank and ratio).
# True: it uses them as filled, so the competition columns carry no sign of a missing budget.
COMPETITION_FILLED_BUDGETS = False
MARKET_WEEKS = 52  # weeks before a movie's WEEK that the market trend columns average over
MARKET_COLUMNS = ["market_log_gross_52w", "market_releases_52w"]  # built by add_market_trend in load_dataset
# Track records (add_track_records in load_dataset, see track_record): the distributors' earlier movies.
TRACK_HALF_LIFE_YEARS = 3  # an earlier movie's weight halves every this many years
TRACK_PRIOR_MOVIES = 10  # an average is pulled toward the all-movie one as if it had this many more movies
TRACK_RECENT_YEARS = 3  # dist_movies_recent counts the movies of this many years before
TRACK_YEARS_CAP = 10  # dist_years_active is at most this
CRITIC_SCORE_GAP_WEEKS = 12  # critic scores count from movies booked this many weeks earlier (settled)
# Column prefix -> (list column, extra columns, items used: None = all, n = the first n in the list).
# Every group gets <prefix>_log_gross and <prefix>_critic_score (the mean over the movie's items);
# "activity" adds <prefix>_movies_recent and <prefix>_years_active, "entries" adds <prefix>_entries
# (earlier movies of the item in the data). People are TMDB ids (names can repeat); the cast list is
# in billing order, so "lead" is the first billed and "cast" the mean over the top 5.
TRACK_GROUPS = {
    "dist": ("distributors", ("activity",), None),
    "franchise": ("franchise", ("entries",), None),
    "lead": ("tmdb_cast_ids", (), 1),
    "cast": ("tmdb_cast_ids", (), 5),
    "cast3": ("tmdb_cast_ids", (), 3),  # simplification step: the top 3 instead of the top 5
    "director": ("tmdb_director_ids", (), None),
    "writer": ("tmdb_writer_ids", (), None),
    "producer": ("tmdb_producer_ids", (), None),
    "composer": ("tmdb_composer_ids", (), None),
    "cinematographer": ("tmdb_cinematographer_ids", (), None),
    "editor": ("tmdb_editor_ids", (), None),
    "company": ("companies", (), None),
}
# franchise_known: signs a tagged movie is a sequel, known before release (see franchise_known).
# A sequel number (2-9 or II-X) at the end of the title or before a colon, or "Part"/"Chapter" + a word.
SEQUEL_TITLE = r"(?:\b(?:[2-9]|II|III|IV|V|VI|VII|VIII|IX|X)\b\s*(?::|$))|\b(?:Part|Chapter)\s+\w+"
SEQUEL_DETAIL_LABELS = {"Legacy Sequel", "Prequel", "Reboot", "Same Role", "Sequel Recast", "Sequel Variant"}
TRACK_COLUMNS = [f"{prefix}_{name}" for prefix, (_, extras, _) in TRACK_GROUPS.items()
                 for name in ["log_gross", "critic_score",
                              *(["movies_recent", "years_active"] if "activity" in extras else []),
                              *(["entries"] if "entries" in extras else [])]]
# Built by add_competition in load_dataset, from the other movies booked in the same and nearby weeks.
COMPETITION_COLUMNS = [
    "comp_releases_prev",      # movies booked the week before
    "comp_releases_week",      # other movies booked the same week
    "comp_releases_next",      # movies booked the week after
    "comp_prev_top_budget",    # largest known budget booked the week before (the strongest holdover)
    "comp_budget_rank",        # this movie's known budget among the week's known budgets (1 = largest)
    "comp_budget_vs_top",      # log(own budget / largest other known budget that week); > 0 = the week's biggest
    "comp_same_genre",         # other movies that week with the same genre
    "comp_same_rating",        # other movies that week with the same rating
]
NUMERIC_COLUMNS = [
    "inflation_adjusted_production_budget",
    "running_time",
    "release_year",
    "release_month",
    "num_countries",
    "num_languages",
    *MARKET_COLUMNS,
    *COMPETITION_COLUMNS,
    *TRACK_COLUMNS,
]
CATEGORY_FLAGS = ["is_re_release", "is_performance", "is_event", "is_anime"]  # data/prep/categories.py
BINARY_COLUMNS = ["budget_missing", "is_franchise", "is_us", "is_uk", "has_non_english", "opened_limited",
                  *CATEGORY_FLAGS]
CATEGORICAL_COLUMNS = [
    "rating",
    "genre",
    "subgenre",
    "source",
    "production_method",
    "creative_type",
    "tmdb_original_language",
    "holiday",
    "school_status",
]
CALENDAR_COLUMNS = ["holiday", "school_status"]  # built from WEEK by add_derived (see calendar_columns)
FEATURE_COLUMNS = NUMERIC_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS + list(LIST_COLUMNS)
PEOPLE_COLUMNS = ["tmdb_cast_ids", "tmdb_director_ids", "tmdb_writer_ids", "tmdb_producer_ids",
                  "tmdb_composer_ids", "tmdb_cinematographer_ids", "tmdb_editor_ids"]  # for the track records
JSON_LIST_COLUMNS = ["franchise", "countries", "languages", *LIST_COLUMNS, *PEOPLE_COLUMNS]
# Columns add_derived makes or changes -> what they are built from (for describe_features).
DERIVED_COLUMNS = {
    "release_year": f"year of {WEEK}",
    "release_month": f"month of {WEEK} (1-12)",
    "num_countries": "number of countries",
    "num_languages": "number of languages",
    "budget_missing": "True/False -> 1/0",
    "is_franchise": "1 if franchise_known (no hindsight)",
    "is_us": "1 if countries has United States",
    "is_uk": "1 if countries has United Kingdom",
    "has_non_english": "1 if languages has any code but en",
    "opened_limited": "True/False -> 1/0 (opened before booking)",
    **{flag: "True/False -> 1/0 (categories.py)" for flag in CATEGORY_FLAGS},
    "market_log_gross_52w": f"mean log gross, prior {MARKET_WEEKS} wks",
    "market_releases_52w": f"movies booked, prior {MARKET_WEEKS} wks",
    "comp_releases_prev": "movies booked the week before",
    "comp_releases_week": "other movies booked that week",
    "comp_releases_next": "movies booked the week after",
    "comp_prev_top_budget": "top known budget, week before",
    "comp_budget_rank": "known budget rank in week (1=top)",
    "comp_budget_vs_top": "log own / top other known budget",
    "comp_same_genre": "same-genre movies that week",
    "comp_same_rating": "same-rating movies that week",
    "dist_log_gross": "distributors' earlier log gross",
    "dist_critic_score": "distributors' earlier critic score",
    "dist_movies_recent": f"distributor movies, prior {TRACK_RECENT_YEARS} yrs",
    "dist_years_active": f"yrs since distributor's 1st (<={TRACK_YEARS_CAP})",
    "franchise_log_gross": "franchise's earlier log gross",
    "franchise_critic_score": "franchise's earlier critic score",
    "franchise_entries": "earlier franchise entries in data",
    "holiday": f"holiday in {WEEK}'s window (Wed before to Tue after), or none",
    "school_status": f"school break {WEEK} falls in (best guess), or in_school",
}
for _prefix, (_column, _, _limit) in TRACK_GROUPS.items():
    _who = {"lead": "lead actor's", "cast": "top-5 cast's", "cast3": "top-3 cast's", "company": "companies'"}.get(_prefix, f"{_prefix}s'")
    DERIVED_COLUMNS.setdefault(f"{_prefix}_log_gross", f"{_who} earlier log gross")
    DERIVED_COLUMNS.setdefault(f"{_prefix}_critic_score", f"{_who} earlier critic score")
UNKNOWN = "Unknown"  # make_final_dataset.py's fill for a missing category

# --- Calendar (holiday, school_status) -------------------------------------------
# A booking weekend (a Friday) gets a holiday when the holiday falls between the
# Wednesday before and the Tuesday after: Wednesday openings (Thanksgiving,
# Christmas) are charted on the next Friday, Monday holidays (MLK, Memorial Day,
# Labor Day) end the long weekend, and a Tuesday holiday (July 4th, Christmas)
# belongs to the weekend before it. The window is 7 days, so each holiday date
# has exactly one booking weekend, and Christmas and New Year are always the two
# weekends in a row around Dec 25 and Jan 1.
HOLIDAY_WINDOW_DAYS = (-2, 4)  # days from the booking Friday: Wednesday before to Tuesday after
NO_HOLIDAY = "none"
# School breaks, a best guess for US schools as a whole (dates vary by district):
#   winter_break        the christmas and new_year weekends
#   thanksgiving_break  the thanksgiving weekend
#   spring_break        Fridays from SPRING_BREAK (staggered across March and April), plus the easter weekend
#   summer_break        Fridays from SUMMER_BREAK (most of June, July and the first half of August)
#   in_school           everything else (Memorial Day and Labor Day weekends included)
SPRING_BREAK = ((3, 7), (4, 18))  # (month, day) of the first and last Friday, inclusive
SUMMER_BREAK = ((5, 30), (8, 16))
IN_SCHOOL = "in_school"


def heading(text: str) -> None:
    print(f"\n=== {text} " + "=" * max(0, 74 - len(text)))


def dataset_path(is_sample: bool) -> Path:
    """data/final_dataset.csv, or the sample copy."""
    return DATA_DIR / "sample_data" / "sample_final_dataset.csv" if is_sample else DATA_DIR / "final_dataset.csv"


# ---------------------------------------------------------------------------
# Loading and splitting
# ---------------------------------------------------------------------------
def json_items(cell) -> list:
    """'["a", "b"]' -> ["a", "b"]; blank or unreadable -> []."""
    if pd.isna(cell):
        return []
    try:
        items = json.loads(cell)
    except ValueError:
        return []
    return items if isinstance(items, list) else []


def load_dataset(path: Path, report: bool = False) -> pd.DataFrame:
    """final_dataset.csv with list columns as Python lists, sorted by WEEK (then chart_date)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in ["chart_date", WEEK, "booking_theaters", "opened_limited", *TARGETS.values(),
                           *JSON_LIST_COLUMNS, *CATEGORY_FLAGS] if c not in df.columns]
    if missing:
        raise SystemExit(f"{path.name} has no {', '.join(missing)} column(s). Rerun data/prep/make_final_dataset.py.")
    unreadable = {}
    for name in JSON_LIST_COLUMNS:
        unreadable[name] = int((df[name].notna() & df[name].map(lambda cell: not str(cell).startswith("["))).sum())
        df[name] = df[name].map(json_items)
    df["chart_date"] = pd.to_datetime(df["chart_date"])
    df[WEEK] = pd.to_datetime(df[WEEK], errors="coerce")
    if df[WEEK].isna().any():
        raise SystemExit(f"{int(df[WEEK].isna().sum())} movie(s) in {path.name} have no {WEEK}. "
                         "Rerun data/prep/initial_cleaning.py and make_final_dataset.py.")
    # Movies still in release: booking weekend final, critic scores may still change.
    # Older final_dataset.csv files dropped them and have no column.
    in_release = df["still_in_release"] if "still_in_release" in df.columns else pd.Series(False, index=df.index)
    df["still_in_release"] = in_release.astype(str).str.lower().eq("true")
    df = df.sort_values([WEEK, "chart_date"], kind="stable").reset_index(drop=True)
    df[MARKET_COLUMNS] = add_market_trend(df)
    df[COMPETITION_COLUMNS] = add_competition(df)
    df[TRACK_COLUMNS] = add_track_records(df)
    df["franchise_known"] = franchise_known(df)
    franchise_columns = [c for c in TRACK_COLUMNS if c.startswith("franchise_") and c != "franchise_entries"]
    df.loc[~df["franchise_known"], franchise_columns] = np.nan

    if report:
        heading("1. Load")
        print(f"Read {path}")
        print(f"{len(df):,} movies, {len(df.columns)} columns, booked {df[WEEK].min():%Y-%m-%d} "
              f"to {df[WEEK].max():%Y-%m-%d} ({WEEK})")
        later = int((df[WEEK] != df["chart_date"]).sum())
        print(f"{later:,} movies ({later / len(df):.1%}) are booked after their first chart weekend "
              f"(opened small, expanded later).")
        per_year = df[WEEK].dt.year.value_counts().sort_index()
        print("Movies per year:")
        items = [f"{year}: {count:>4}" for year, count in per_year.items()]
        for start in range(0, len(items), 7):
            print("  " + "   ".join(items[start:start + 7]))
        partial = df[WEEK] < df[WEEK].min() + pd.Timedelta(weeks=MARKET_WEEKS)
        blank = df[MARKET_COLUMNS[0]].isna()
        print(f"Market trend ({', '.join(MARKET_COLUMNS)}): from the {MARKET_WEEKS} weeks before each movie's week, "
              f"every movie in the file (training and holdout alike). {int(partial.sum()):,} movies booked before "
              f"{df[WEEK].min() + pd.Timedelta(weeks=MARKET_WEEKS):%Y-%m-%d} use the weeks seen so far (release "
              f"count scaled to {MARKET_WEEKS} weeks); {int(blank.sum()):,} in the first week are blank.")
        known = df[COMPETITION_COLUMNS[4]].notna()
        print(f"Competition ({len(COMPETITION_COLUMNS)} comp_* columns): from the other movies booked in the same "
              f"week and the weeks either side, budgets, genre and rating only. {int(known.sum()):,} movies have a "
              f"budget to rank (median-filled ones "
              f"{'included' if COMPETITION_FILLED_BUDGETS else 'left out'}, COMPETITION_FILLED_BUDGETS); the first "
              f"week has no week before, the last no week after (blank).")
        print(f"Track records ({', '.join(TRACK_GROUPS)}): each item's earlier movies only (booking gross "
              f"from earlier weeks, critic scores {CRITIC_SCORE_GAP_WEEKS}+ weeks earlier), decayed with a "
              f"{TRACK_HALF_LIFE_YEARS}-year half-life and pulled toward the all-movie average as if it had "
              f"{TRACK_PRIOR_MOVIES} more movies. Movies with a value:")
        for prefix, (column, _, limit) in TRACK_GROUPS.items():
            used = "" if limit is None else f" (first {limit})"
            print(f"  {prefix:16} from {column + used:34} {int(df[f'{prefix}_log_gross'].notna().sum()):>6,}")
        in_franchise = df["franchise"].map(bool)
        first = in_franchise & (df["franchise_entries"] == 0)
        dropped = in_franchise & ~df["franchise_known"]
        print(f"  Franchise known before release (franchise_known): {int(df['franchise_known'].sum()):,} of "
              f"{int(in_franchise.sum()):,} tagged movies. {int(first.sum()):,} have no earlier entry in the data; "
              f"{int((first & ~dropped).sum()):,} of those are kept by a sequel signal (title number, sequel label, "
              f"Spin-Off) and {int(dropped.sum()):,} are treated as originals (is_franchise 0, franchise_* blank).")
        if dropped.any():
            names = df.loc[dropped, ["movie_name", WEEK]].tail(12)
            print("  Latest treated as originals: " + "; ".join(f"{n} ({w:%Y})" for n, w in names.to_numpy()))
            originals = df.loc[dropped, ["movie_name", "chart_date", WEEK, "franchise"]].copy()
            originals["franchise"] = originals["franchise"].map(" | ".join)
            FRANCHISE_ORIGINALS_PATH.parent.mkdir(parents=True, exist_ok=True)
            originals.to_csv(FRANCHISE_ORIGINALS_PATH, index=False, date_format="%Y-%m-%d")
            print(f"  All {len(originals):,} are listed in {FRANCHISE_ORIGINALS_PATH}")
        print("List columns read from JSON (movies with at least one item, average items per movie):")
        for name in JSON_LIST_COLUMNS:
            lengths = df[name].map(len)
            note = f", {unreadable[name]} unreadable cell(s) read as []" if unreadable[name] else ""
            print(f"  {name:22} {int((lengths > 0).sum()):>6,} ({(lengths > 0).mean():6.1%}), "
                  f"{lengths.mean():4.1f} avg{note}")
    return df


def add_market_trend(df: pd.DataFrame) -> pd.DataFrame:
    """MARKET_COLUMNS for every movie, from the movies booked in the MARKET_WEEKS
    weeks before its WEEK (its own week left out): their mean log1p booking
    weekend gross and their number. A booking weekend's gross is known a few days
    later, so a theater booking the next weeks has these numbers.

    Built from every movie in the file before the holdout split, so a movie's
    values are the same whether it is in training or the holdout (the earlier
    movies are known by then either way).

    In the first MARKET_WEEKS weeks of the data the window holds only the weeks
    seen so far (week 10 averages the 9 weeks before it). The release count is
    scaled to a MARKET_WEEKS rate there (count * MARKET_WEEKS / weeks seen), so it
    is comparable with full windows. The data's first week has no earlier weeks
    and is blank."""
    log_gross = np.log1p(df[TARGETS["booking_weekend"]].astype(float))
    weekly = pd.DataFrame({"total": log_gross, "movies": 1.0}).groupby(df[WEEK]).sum().sort_index()
    # Weeks are Fridays: [week - 52 weeks, week) holds the 52 weeks before it.
    window = weekly.rolling(pd.Timedelta(weeks=MARKET_WEEKS), closed="left").sum()
    weeks_seen = np.minimum((weekly.index - weekly.index.min()).days.to_numpy() // 7, MARKET_WEEKS)
    weeks_seen = pd.Series(weeks_seen, index=weekly.index, dtype=float).replace(0, np.nan)
    market = pd.DataFrame({MARKET_COLUMNS[0]: window["total"] / window["movies"],
                           MARKET_COLUMNS[1]: window["movies"] * MARKET_WEEKS / weeks_seen})
    return market.reindex(df[WEEK]).set_axis(df.index)


def franchise_known(df: pd.DataFrame) -> pd.Series:
    """True when a movie's franchise tag could be known before release.

    The Numbers tags an original with its franchise once a sequel is made, so a
    tagged first entry may only be a franchise in hindsight. A tag counts when the
    movie has an earlier entry in the data (franchise_entries > 0) or a sign of
    being a sequel that a booker would see: a sequel number in the title
    (SEQUEL_TITLE), a sequel label in production_detail (SEQUEL_DETAIL_LABELS),
    or source Spin-Off. The signs cover franchises whose earlier entries came out
    before 2000 (legacy sequels). Needs franchise_entries (add_track_records)."""
    tagged = df["franchise"].map(bool)
    title = df["movie_name"].astype(str).str.contains(SEQUEL_TITLE, regex=True)
    labels = df["production_detail"].map(lambda labels: bool(set(allowed_production_details(labels))
                                                            & SEQUEL_DETAIL_LABELS))
    spin_off = df["source"].astype(str).eq("Spin-Off")
    return tagged & ((df["franchise_entries"] > 0) | title | labels | spin_off)


def add_competition(df: pd.DataFrame) -> pd.DataFrame:
    """COMPETITION_COLUMNS for every movie, from the movies booked (WEEK) in the
    same week and the weeks either side. Only inputs known before release are
    used (budgets, genre, rating), never grosses or scores, and release dates
    are set months ahead, so a booker knows the slate. Built before the holdout
    split, like the market trend, so a movie's values don't depend on the split.

    Budgets filled with a median (budget_missing) count as unknown: they aren't
    ranked or compared, and a movie with one gets blank rank and ratio. With
    COMPETITION_FILLED_BUDGETS they are used as filled instead.
    Unknown genre or rating gives a blank same-genre or same-rating count.
    The week before the data's first week and the week after its last are
    blank (not 0), since they weren't collected."""
    week = df[WEEK]
    first, last = week.min(), week.max()
    assumed = df["budget_missing"].astype(str).str.lower().eq("true")
    budget = df[BUDGET].astype(float)
    if not COMPETITION_FILLED_BUDGETS:
        budget = budget.mask(assumed)
    per_week = week.value_counts()
    top_budget = budget.groupby(week).max()

    def at(offset: int, values: pd.Series, fill=np.nan) -> pd.Series:
        """values (indexed by week) for the week `offset` weeks away; blank outside the data."""
        other = week + pd.Timedelta(weeks=offset)
        found = other.map(values).astype(float).fillna(fill)
        return found.mask((other < first) | (other > last))

    by_week = budget.groupby(week)
    top1 = by_week.transform("max")
    top2 = by_week.transform(lambda s: s.nlargest(2).iloc[-1] if s.notna().sum() >= 2 else np.nan)
    # The largest budget among the *other* movies: the week's top unless this movie is it (ties: top2 == top1).
    other_top = top1.where(budget.isna() | (budget < top1), top2)

    def same(column: str) -> pd.Series:
        values = df[column].astype(str)
        counts = values.groupby(week).transform(lambda s: s.map(s.value_counts())) - 1
        return counts.astype(float).mask(values == UNKNOWN)

    out = pd.DataFrame({
        "comp_releases_prev": at(-1, per_week, fill=0),
        "comp_releases_week": week.map(per_week).astype(float) - 1,
        "comp_releases_next": at(1, per_week, fill=0),
        "comp_prev_top_budget": at(-1, top_budget),
        "comp_budget_rank": by_week.rank(ascending=False, method="min"),
        "comp_budget_vs_top": np.log(budget / other_top),
        "comp_same_genre": same("genre"),
        "comp_same_rating": same("rating"),
    }, index=df.index)
    return out[COMPETITION_COLUMNS]


def _decayed_sums(target_days: np.ndarray, source_days: np.ndarray, source_values: np.ndarray,
                  gap_days: int, chunk: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """For each target day: (sum of weights, sum of weight * value) over the sources at least
    gap_days earlier, weight = 0.5 ** (age in years / TRACK_HALF_LIFE_YEARS)."""
    sum_w, sum_wx = np.zeros(len(target_days)), np.zeros(len(target_days))
    for start in range(0, len(target_days), chunk):
        age = target_days[start:start + chunk, None] - source_days[None, :]
        weights = np.where(age >= gap_days, 0.5 ** (age / 365.25 / TRACK_HALF_LIFE_YEARS), 0.0)
        sum_w[start:start + chunk] = weights.sum(axis=1)
        sum_wx[start:start + chunk] = weights @ source_values
    return sum_w, sum_wx


def track_record(df: pd.DataFrame, items: pd.Series, values: pd.Series, usable: pd.Series,
                 gap_weeks: int) -> pd.DataFrame:
    """A track record for a list column (items: one list per movie, e.g. distributors).

    For each movie and each of its items (UNKNOWN left out), the item's earlier
    movies are the ones booked at least gap_weeks before this movie's WEEK whose
    value is usable. Their decayed average (TRACK_HALF_LIFE_YEARS) is pulled toward
    the decayed average of every earlier usable movie, as if the item had
    TRACK_PRIOR_MOVIES more movies at that average:
        (sum of w * value + TRACK_PRIOR_MOVIES * all-movie average) / (sum of w + TRACK_PRIOR_MOVIES)
    A new item gets the all-movie average. A movie with several items gets the
    mean of their averages.

    Returns, per movie (blank if it has no known item):
        average   the mean of its items' pulled averages
        recent    the most movies any of its items had booked in the TRACK_RECENT_YEARS
                  before (every movie, value or not)
        years     years since any of its items' first movie in the data, at most
                  TRACK_YEARS_CAP (the data starts in 2000, so everyone looks new then)
        earlier   the most earlier movies (any earlier week) any of its items has in the data
    Only earlier movies count, so the values are the same in training and holdout."""
    days = (df[WEEK] - pd.Timestamp("2000-01-01")).dt.days.to_numpy(dtype=float)
    vals = values.to_numpy(dtype=float)
    usable = usable.to_numpy() & ~np.isnan(vals)
    gap = gap_weeks * 7

    # The all-movie average for every distinct week.
    weeks = np.unique(days)
    all_w, all_wx = _decayed_sums(weeks, days[usable], vals[usable], gap)
    with np.errstate(invalid="ignore", divide="ignore"):
        prior = pd.Series(np.where(all_w > 0, all_wx / all_w, np.nan), index=weeks)
    movie_prior = prior.reindex(days).to_numpy()

    average_sum, average_n = np.zeros(len(df)), np.zeros(len(df))
    recent, years, before = np.full(len(df), np.nan), np.full(len(df), np.nan), np.full(len(df), np.nan)
    exploded = items.map(lambda names: [n for n in set(names) if n != UNKNOWN]).explode().dropna()
    # Items with one movie have no earlier movies: the all-movie average and zero counts, done at once.
    sizes = exploded.map(exploded.value_counts())
    single = df.index.get_indexer(exploded.index[(sizes == 1).to_numpy()])
    np.add.at(average_sum, single, np.nan_to_num(movie_prior[single]))
    np.add.at(average_n, single, (~np.isnan(movie_prior[single])).astype(float))
    for result in (recent, years, before):
        result[single] = np.fmax(result[single], 0.0)
    exploded = exploded[(sizes > 1).to_numpy()]
    for _, rows in exploded.groupby(exploded).groups.items():
        rows = df.index.get_indexer(rows)
        own = days[rows]
        source = rows[usable[rows]]
        w, wx = _decayed_sums(own, days[source], vals[source], gap)
        pulled = (wx + TRACK_PRIOR_MOVIES * movie_prior[rows]) / (w + TRACK_PRIOR_MOVIES)
        known = ~np.isnan(pulled)
        average_sum[rows[known]] += pulled[known]
        average_n[rows[known]] += 1
        age = own[:, None] - own[None, :]  # every movie of the item, booked earlier (any earlier week)
        earlier = age > 0
        count = (earlier & (age <= TRACK_RECENT_YEARS * 365.25)).sum(axis=1).astype(float)
        first = np.where(earlier, age, 0).max(axis=1) / 365.25
        recent[rows] = np.fmax(recent[rows], count)
        years[rows] = np.fmax(years[rows], np.minimum(first, TRACK_YEARS_CAP))
        before[rows] = np.fmax(before[rows], earlier.sum(axis=1).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        average = np.where(average_n > 0, average_sum / average_n, np.nan)
    return pd.DataFrame({"average": average, "recent": recent, "years": years, "earlier": before}, index=df.index)


def add_track_records(df: pd.DataFrame) -> pd.DataFrame:
    """TRACK_COLUMNS: each TRACK_GROUPS group's earlier booking weekends and critic scores
    (track_record), as <prefix>_log_gross and <prefix>_critic_score, plus its extras.
    Booking weekend gross: movies booked in earlier weeks (known days after their weekend).
    Critic score: reviewed movies (critical_score > 0) out of release, booked
    CRITIC_SCORE_GAP_WEEKS+ weeks earlier, so their scores have settled."""
    log_gross = np.log1p(df[TARGETS["booking_weekend"]].astype(float))
    score = df[TARGETS["critic_score"]].astype(float)
    reviewed = (score > 0) & ~df["still_in_release"]
    out = pd.DataFrame(index=df.index)
    for prefix, (column, extras, limit) in TRACK_GROUPS.items():
        items = df[column] if limit is None else df[column].map(lambda names: names[:limit])
        gross = track_record(df, items, log_gross, pd.Series(True, index=df.index), gap_weeks=1)
        critic = track_record(df, items, score, reviewed, gap_weeks=CRITIC_SCORE_GAP_WEEKS)
        out[f"{prefix}_log_gross"], out[f"{prefix}_critic_score"] = gross["average"], critic["average"]
        if "activity" in extras:
            out[f"{prefix}_movies_recent"], out[f"{prefix}_years_active"] = gross["recent"], gross["years"]
        if "entries" in extras:  # 0 for a movie with no item (not in a franchise)
            out[f"{prefix}_entries"] = gross["earlier"].fillna(0)
    return out[TRACK_COLUMNS]


def holdout_split(df: pd.DataFrame, is_sample: bool = False,
                  report: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """(training movies, holdout movies, first holdout weekend). The holdout is
    every movie booked (WEEK) from HOLDOUT_START on. For the sample data
    (is_sample) it is every weekend from the one where the most recent
    SAMPLE_HOLDOUT_SHARE of movies starts. df must be sorted by WEEK.

    Keep HOLDOUT_START fixed between runs, and don't use holdout scores to
    choose features or settings: compare changes on cross-validation
    (weekend_folds) and score the holdout once at the end."""
    if is_sample:
        cutoff = df[WEEK].iloc[int(len(df) * (1 - SAMPLE_HOLDOUT_SHARE))]
        rule = f"the most recent {SAMPLE_HOLDOUT_SHARE:.0%} of the sample's movies, rounded to a whole weekend"
    else:
        cutoff = pd.Timestamp(HOLDOUT_START)
        rule = "HOLDOUT_START"
    is_holdout = df[WEEK] >= cutoff
    if is_holdout.all() or not is_holdout.any():
        raise SystemExit(f"Holdout start {cutoff:%Y-%m-%d} leaves the training or the holdout part empty "
                         f"(movies run {df[WEEK].min():%Y-%m-%d} to {df[WEEK].max():%Y-%m-%d}). "
                         "Is IS_SAMPLE_RUN set right?")
    # Training only uses movies out of release (their critic scores have settled).
    # With HOLDOUT_START set right this removes nothing; sample runs can lose a few.
    in_release_train = int((~is_holdout & df["still_in_release"]).sum())
    train = df[~is_holdout & ~df["still_in_release"]].reset_index(drop=True)
    holdout = df[is_holdout].reset_index(drop=True)

    if report:
        heading("2. Holdout split")
        print(f"Holdout = every movie booked from {cutoff:%Y-%m-%d} on ({rule}). It is only scored once, "
              f"after tuning.")
        print(f"{'':12} {'movies':>7} {'share':>7}  {'first weekend':13}  {'last weekend':12}")
        for label, part in (("training", train), ("holdout", holdout)):
            print(f"{label:12} {len(part):>7,} {len(part) / len(df):>7.1%}  {part[WEEK].min():%Y-%m-%d}"
                  f"     {part[WEEK].max():%Y-%m-%d}")
        crossing = int((is_holdout & (df["chart_date"] < cutoff)).sum())
        print(f"{crossing:,} holdout movie(s) first appeared on a chart before {cutoff:%Y-%m-%d} and were booked "
              f"after it.")
        print(f"Still in release (booking weekend final, critic scores may change): "
              f"{int(holdout['still_in_release'].sum()):,} holdout movies"
              + (f"; {in_release_train:,} before the holdout start left out of training" if in_release_train else ""))
        # Training only: the holdout's outcomes stay unseen until the final run (.kiro/steering/holdout.md).
        print("Median of each target (training):")
        for name, column in TARGETS.items():
            print(f"  {name:16} {train[column].median():>14,.2f}")
    return train, holdout, cutoff


def weekend_folds(dates: pd.Series, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Time-ordered cross-validation folds as (fit rows, score rows), split on
    weekends: TimeSeriesSplit over the distinct weeks (pass the WEEK column), so
    each fold trains on earlier weekends and is scored on the next block of
    whole weekends. dates must be sorted (row positions are returned)."""
    values = dates.to_numpy()
    weeks = np.unique(values)
    if len(weeks) <= n_splits:
        raise SystemExit(f"Only {len(weeks)} weekends in the training part; need more than {n_splits} folds.")
    return [(np.flatnonzero(np.isin(values, weeks[fit])), np.flatnonzero(np.isin(values, weeks[score])))
            for fit, score in TimeSeriesSplit(n_splits=n_splits).split(weeks)]


def describe_folds(folds: list, dates: pd.Series, fold_scores: list[str] | None = None) -> None:
    """One line per fold: its training and scoring rows and dates, plus an optional score."""
    for i, (fit_rows, score_rows) in enumerate(folds):
        score = f": {fold_scores[i]}" if fold_scores else ""
        print(f"  fold {i + 1}: trained on {len(fit_rows):>5,} movies to {dates.iloc[fit_rows[-1]]:%Y-%m-%d}, "
              f"scored on {len(score_rows):,} from {dates.iloc[score_rows[0]]:%Y-%m-%d} to "
              f"{dates.iloc[score_rows[-1]]:%Y-%m-%d}{score}")


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def easter_sunday(year: int) -> date:
    """Western (Gregorian) Easter Sunday (the anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7  # noqa: E741 (the algorithm's name)
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The nth weekday (Monday = 0) of a month; n = -1 is the last one."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


@lru_cache(maxsize=None)
def holidays_of(year: int) -> dict[date, str]:
    """The holidays of one year: date -> holiday name."""
    return {
        date(year, 1, 1): "new_year",
        nth_weekday(year, 1, 0, 3): "mlk_day",
        nth_weekday(year, 2, 0, 3): "presidents_day",
        easter_sunday(year): "easter",
        nth_weekday(year, 5, 0, -1): "memorial_day",
        date(year, 7, 4): "july_4th",
        nth_weekday(year, 9, 0, 1): "labor_day",
        date(year, 10, 31): "halloween",
        nth_weekday(year, 11, 3, 4): "thanksgiving",
        date(year, 12, 25): "christmas",
    }


def week_holiday(week: pd.Timestamp) -> str:
    """The holiday in a booking weekend's window (HOLIDAY_WINDOW_DAYS), or NO_HOLIDAY."""
    for offset in range(HOLIDAY_WINDOW_DAYS[0], HOLIDAY_WINDOW_DAYS[1] + 1):
        day = (week + pd.Timedelta(days=offset)).date()
        name = holidays_of(day.year).get(day)
        if name:
            return name
    return NO_HOLIDAY


def week_school_status(week: pd.Timestamp, holiday: str) -> str:
    """The school break a booking weekend falls in (see SPRING_BREAK, SUMMER_BREAK), or IN_SCHOOL."""
    month_day = (week.month, week.day)
    if holiday in ("christmas", "new_year"):
        return "winter_break"
    if holiday == "thanksgiving":
        return "thanksgiving_break"
    if holiday == "easter" or SPRING_BREAK[0] <= month_day <= SPRING_BREAK[1]:
        return "spring_break"
    if SUMMER_BREAK[0] <= month_day <= SUMMER_BREAK[1]:
        return "summer_break"
    return IN_SCHOOL


def calendar_columns(weeks: pd.Series) -> pd.DataFrame:
    """WEEK -> the holiday and school_status columns. Only the date is used, so
    this is safe before splitting, like the rest of add_derived."""
    table = {}
    for week in weeks.unique():
        week = pd.Timestamp(week)
        holiday = week_holiday(week)
        table[week] = (holiday, week_school_status(week, holiday))
    values = weeks.map(table)
    return pd.DataFrame({"holiday": values.str[0], "school_status": values.str[1]}, index=weeks.index)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs (FEATURE_COLUMNS) built from final_dataset.csv's columns.
    Each row only uses its own values, so this is safe before splitting."""
    out = df.copy()
    out["release_year"] = out[WEEK].dt.year
    out["release_month"] = out[WEEK].dt.month
    out["budget_missing"] = out["budget_missing"].astype(str).str.lower().eq("true").astype(int)
    out["is_franchise"] = out["franchise_known"].astype(int)  # load_dataset: tag known before release
    out["num_countries"] = out["countries"].map(len)
    out["is_us"] = out["countries"].map(lambda c: "United States" in c).astype(int)
    out["is_uk"] = out["countries"].map(lambda c: "United Kingdom" in c).astype(int)
    out["num_languages"] = out["languages"].map(len)
    out["has_non_english"] = out["languages"].map(lambda langs: any(lang != "en" for lang in langs)).astype(int)
    for flag in ["opened_limited", *CATEGORY_FLAGS]:
        out[flag] = out[flag].astype(str).str.lower().eq("true").astype(int)
    out[CALENDAR_COLUMNS] = calendar_columns(out[WEEK])
    out["production_detail"] = out["production_detail"].map(allowed_production_details)
    return out[FEATURE_COLUMNS]


def allowed_production_details(labels: list) -> list:
    """A movie's production_detail labels -> the PRODUCTION_DETAIL_LABELS it has, renamed, each once."""
    return sorted({PRODUCTION_DETAIL_LABELS[label] for label in labels if label in PRODUCTION_DETAIL_LABELS})


def describe_features(train_X: pd.DataFrame, holdout_X: pd.DataFrame) -> None:
    """Print what add_derived built and compare training and holdout inputs.
    train_X and holdout_X are add_derived's output for each part."""
    heading("3. Model inputs (add_derived)")
    print(f"{len(FEATURE_COLUMNS)} input columns: {len(NUMERIC_COLUMNS)} numeric, {len(BINARY_COLUMNS)} 0/1, "
          f"{len(CATEGORICAL_COLUMNS)} categorical (one-hot), {len(LIST_COLUMNS)} lists (multi-hot). "
          f"Every other column of final_dataset.csv is left out (see this module's docstring).")

    print("\nNumeric and 0/1 columns (training vs holdout; 0/1 columns show the share of 1s):")
    print(f"  {'column':38} {'built from':34} {'training':>13} {'holdout':>13}")
    for name in NUMERIC_COLUMNS + BINARY_COLUMNS:
        source = DERIVED_COLUMNS.get(name, "as is")
        if name in BINARY_COLUMNS:
            values = f"{train_X[name].mean():>13.1%} {holdout_X[name].mean():>13.1%}"
        else:
            number = {"inflation_adjusted_production_budget": ",.0f",
                      "comp_prev_top_budget": ",.0f", "comp_budget_vs_top": ".2f",
                      "dist_years_active": ".1f",
                      "market_log_gross_52w": ".2f"}.get(name, ".0f")  # no comma in years
            if name.endswith("_log_gross"):
                number = ".2f"
            elif name.endswith("_critic_score"):
                number = ".1f"
            values = f"{train_X[name].median():>13{number}} {holdout_X[name].median():>13{number}}"
            source += " (median)"
        print(f"  {name:38} {source:34} {values}")

    print(f"\nCategorical columns (distinct values in training, share of movies that are {UNKNOWN}, "
          f"and the most common value):")
    print(f"  {'column':24} {'values':>6} {UNKNOWN + ' train':>14} {UNKNOWN + ' holdout':>16}   most common (training)")
    for name in CATEGORICAL_COLUMNS:
        top = train_X[name].value_counts(normalize=True)
        flag = "  <- check" if abs((holdout_X[name] == UNKNOWN).mean() - (train_X[name] == UNKNOWN).mean()) >= 0.05 \
            else ""
        print(f"  {name:24} {train_X[name].nunique():>6} {(train_X[name] == UNKNOWN).mean():>14.1%} "
              f"{(holdout_X[name] == UNKNOWN).mean():>16.1%}   {top.index[0]} ({top.iloc[0]:.0%}){flag}")

    print(f"\nCalendar columns (training movies per value; built from {WEEK}, never {UNKNOWN}):")
    for name in CALENDAR_COLUMNS:
        counts = train_X[name].value_counts()
        print(f"  {name:24} " + ", ".join(f"{value} {count:,}" for value, count in counts.items()))

    print("\nList columns (share of movies with at least one item):")
    for name in LIST_COLUMNS:
        train_share, holdout_share = train_X[name].map(bool).mean(), holdout_X[name].map(bool).mean()
        flag = "  <- check" if abs(holdout_share - train_share) >= 0.10 else ""
        print(f"  {name:24} training {train_share:6.1%}   holdout {holdout_share:6.1%}{flag}")
    if "distributors" in LIST_COLUMNS:
        train_unknown = train_X["distributors"].map(lambda names: UNKNOWN in names).mean()
        holdout_unknown = holdout_X["distributors"].map(lambda names: UNKNOWN in names).mean()
        flag = "  <- check" if abs(holdout_unknown - train_unknown) >= 0.05 else ""
        print(f"  {'distributors = ' + UNKNOWN:24} training {train_unknown:6.1%}   holdout {holdout_unknown:6.1%}{flag}")
    print("'<- check' marks a gap of 5+ points (Unknown) or 10+ points (lists) between training and holdout.")


class MultiHotEncoder(BaseEstimator, TransformerMixin):
    """A column of lists -> one 0/1 column per item seen in at least
    min_count training rows (at most max_items of them, the most common).
    min_count None means MIN_LIST_ITEM_COUNT, read when fitting.

    With other=True there is one more column, <column>=Other: 1 when the movie
    has any item that has no column of its own (a rare one, one over max_items,
    or one first seen in new data). Without it those items are left out."""

    def __init__(self, min_count: int | None = None, max_items: int | None = None, other: bool = False):
        self.min_count = min_count
        self.max_items = max_items
        self.other = other

    @staticmethod
    def _lists(X) -> pd.Series:
        column = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).ravel())
        return column.map(lambda v: v if isinstance(v, list) else [])

    def fit(self, X, y=None):
        lists = self._lists(X)
        self.feature_name_in_ = X.columns[0] if isinstance(X, pd.DataFrame) else "items"
        counts = lists.map(set).explode().dropna().value_counts()  # set: an item counts once per movie
        self.n_seen_ = len(counts)
        self.min_count_ = MIN_LIST_ITEM_COUNT if self.min_count is None else self.min_count
        counts = counts[counts >= self.min_count_]
        self.items_ = list(counts.index[: self.max_items] if self.max_items else counts.index)
        self.n_other_ = self.n_seen_ - len(self.items_)  # seen in training, no column of their own
        self.has_other_ = bool(self.other and self.n_other_ > 0)
        return self

    def transform(self, X):
        lists = self._lists(X).map(set)
        named = set(self.items_)
        rows = [[int(item in row) for item in self.items_] + ([int(bool(row - named))] if self.has_other_ else [])
                for row in lists]
        return np.array(rows, dtype=float).reshape(len(lists), len(self.items_) + int(self.has_other_))

    def get_feature_names_out(self, input_features=None):
        names = [f"{self.feature_name_in_}={item}" for item in self.items_]
        return np.array(names + ([f"{self.feature_name_in_}=Other"] if self.has_other_ else []), dtype=object)


class KnownOneHotEncoder(BaseEstimator, TransformerMixin):
    """One-hot encode one category column, where UNKNOWN means "no category":
    those movies are left out when the categories are learned and get 0 in
    every column, so the model can't use "The Numbers left this blank" as a
    signal (older, smaller films are blank far more often than recent ones).

    Categories in fewer than min_frequency training movies, and ones first seen
    in new data, share one <column>_infrequent_sklearn column. min_frequency
    None means MIN_CATEGORY_COUNT, read when fitting."""

    def __init__(self, min_frequency: int | None = None):
        self.min_frequency = min_frequency

    @staticmethod
    def _column(X) -> pd.Series:
        column = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).ravel())
        return column.astype(object).reset_index(drop=True)

    def fit(self, X, y=None):
        column = self._column(X)
        self.feature_name_in_ = X.columns[0] if isinstance(X, pd.DataFrame) else "category"
        self.min_frequency_ = MIN_CATEGORY_COUNT if self.min_frequency is None else self.min_frequency
        known = column[column != UNKNOWN]
        self.n_unknown_ = int(len(column) - len(known))
        self.encoder_ = None
        if len(known):
            self.encoder_ = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=self.min_frequency_,
                                          sparse_output=False)
            self.encoder_.fit(known.to_frame(self.feature_name_in_))
        return self

    def transform(self, X):
        column = self._column(X)
        if self.encoder_ is None:
            return np.zeros((len(column), 0))
        encoded = self.encoder_.transform(column.to_frame(self.feature_name_in_))
        encoded[(column == UNKNOWN).to_numpy()] = 0
        return encoded

    def get_feature_names_out(self, input_features=None):
        if self.encoder_ is None:
            return np.array([], dtype=object)
        return self.encoder_.get_feature_names_out()


def unknown_to_missing(X: pd.DataFrame) -> pd.DataFrame:
    """UNKNOWN -> NaN, so native categories treat it as missing, not as a category.
    A module-level function (not a lambda) so fitted models can be saved."""
    return X.astype(object).mask(X == UNKNOWN, np.nan)


def native_category_encoder() -> Pipeline:
    """Categories -> integer codes for a model that handles categories itself
    (HistGradientBoostingRegressor). Categories in fewer than MIN_CATEGORY_COUNT
    training movies share one code. Unknown and categories first seen in new data
    are missing (NaN), which the model sends down its own learned branch."""
    return Pipeline([
        ("unknown", FunctionTransformer(unknown_to_missing, feature_names_out="one-to-one")),
        ("codes", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                 encoded_missing_value=np.nan, min_frequency=MIN_CATEGORY_COUNT)),
    ])


BUDGET = "inflation_adjusted_production_budget"


def blank_assumed_budget(X: pd.DataFrame) -> pd.DataFrame:
    """[budget, budget_missing] -> the same, with the budget blank (NaN) where it
    was filled with a median, so gradient boosting treats it as unknown."""
    X = X.copy()
    X[BUDGET] = X[BUDGET].astype(float).mask(X["budget_missing"].astype(float) == 1)
    return X


def kept(columns: list[str], exclude) -> list[str]:
    return [c for c in columns if c not in set(exclude or ())]


def native_category_positions(exclude=()) -> list[int]:
    """Output column positions of the native categories in make_preprocessor(True, exclude):
    the numeric and 0/1 columns come first, then the categories, then the lists."""
    start = len(kept(NUMERIC_COLUMNS + BINARY_COLUMNS, exclude))
    return list(range(start, start + len(kept(CATEGORICAL_COLUMNS, exclude))))


def make_preprocessor(native_categories: bool = False, exclude=()) -> ColumnTransformer:
    """Encoders for add_derived's output, leaving out the columns in exclude.
    Categories: one-hot, rare ones share an "infrequent" column and Unknown is
    all zeros; or with native_categories, one integer-code column each
    (positions native_category_positions), Unknown missing. With
    native_categories, median-filled budgets are also blank (missing).
    Lists: multi-hot, items below MIN_LIST_ITEM_COUNT are left out (distributors:
    below MIN_DISTRIBUTOR_COUNT, and they share an Other column)."""
    numeric = kept(NUMERIC_COLUMNS + BINARY_COLUMNS, exclude)
    categorical = kept(CATEGORICAL_COLUMNS, exclude)
    transformers = []
    if native_categories and BUDGET in numeric and "budget_missing" in numeric:
        transformers.append(("budget", FunctionTransformer(blank_assumed_budget, feature_names_out="one-to-one"),
                             [BUDGET, "budget_missing"]))
        numeric = [c for c in numeric if c not in (BUDGET, "budget_missing")]
    if numeric:
        transformers.append(("numeric", "passthrough", numeric))
    if native_categories and categorical:
        transformers.append(("categories", native_category_encoder(), categorical))
    elif categorical:
        transformers += [(name, KnownOneHotEncoder(), [name]) for name in categorical]
    transformers += [(name, MultiHotEncoder(max_items=limit, **LIST_OPTIONS.get(name, {})), [name])
                     for name, limit in LIST_COLUMNS.items() if name in kept(list(LIST_COLUMNS), exclude)]
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def used_columns(preprocessor: ColumnTransformer) -> list[str]:
    """The add_derived columns a (fitted or not) make_preprocessor() reads."""
    return [c for _, _, columns in preprocessor.transformers for c in columns]


def short_list(values, limit: int = 6) -> str:
    values = [str(v) for v in values]
    return ", ".join(values[:limit]) + (f", ... (+{len(values) - limit})" if len(values) > limit else "")


def describe_preprocessor(preprocessor: ColumnTransformer) -> None:
    """Print the columns a fitted make_preprocessor() makes and where they come from."""
    heading("5. Encoded columns (fitted on all training movies)")
    used = used_columns(preprocessor)
    left_out = [c for c in FEATURE_COLUMNS if c not in used]
    if left_out:
        print(f"Left out (EXCLUDE_COLUMNS): {', '.join(left_out)}")
    passthrough = [c for c in NUMERIC_COLUMNS + BINARY_COLUMNS if c in used]
    blanked = " (median-filled budgets blank)" if "budget" in preprocessor.named_transformers_ else ""
    print(f"Numeric and 0/1: {len(passthrough)} columns, passed through unchanged{blanked}")

    if "categories" in preprocessor.named_transformers_:
        describe_native_categories(preprocessor.named_transformers_["categories"])
    else:
        describe_one_hot(preprocessor)

    print(f"\nMulti-hot (an item needs {MIN_LIST_ITEM_COUNT}+ training movies, and only the most common are kept "
          f"up to the limit in LIST_COLUMNS; the rest are left out. Distributors need {MIN_DISTRIBUTOR_COUNT}+; "
          f"the rest share an Other column):")
    for name, limit in LIST_COLUMNS.items():
        if name not in preprocessor.named_transformers_:
            continue
        encoder = preprocessor.named_transformers_[name]
        cap = "no limit" if limit is None else f"limit {limit}"
        items = short_list(encoder.items_) if encoder.items_ else "(none common enough)"
        other = f" + Other ({encoder.n_other_:,} items)" if encoder.has_other_ else ""
        print(f"  {name:24} {len(encoder.items_) + int(encoder.has_other_):>3} columns of {encoder.n_seen_:,} "
              f"items seen ({cap}): {items}{other}")
    print(f"\nTotal: {len(preprocessor.get_feature_names_out())} columns go into the model")


def describe_native_categories(encoder: Pipeline) -> None:
    codes = encoder.named_steps["codes"]
    names = list(codes.feature_names_in_)
    print(f"\nNative categories, one integer-code column each (a category needs {MIN_CATEGORY_COUNT}+ training "
          f"movies for its own code; rarer ones share one; {UNKNOWN} and ones first seen in new data are missing):")
    rare_lists = getattr(codes, "infrequent_categories_", [None] * len(names))
    for name, categories, rare in zip(names, codes.categories_, rare_lists):
        rare = [] if rare is None else list(rare)
        kept = [c for c in categories if not pd.isna(c) and c not in set(rare)]
        print(f"  {name:24} {len(kept) + bool(rare):>3} codes: {short_list(kept)}")
        if rare:
            print(f"  {'':24}     {len(rare)} grouped as infrequent: {short_list(rare, 4)}")


def describe_one_hot(preprocessor: ColumnTransformer) -> None:
    print(f"\nOne-hot (a category needs {MIN_CATEGORY_COUNT}+ training movies for its own column; rarer ones "
          f"and ones first seen in new data share <column>_infrequent_sklearn; {UNKNOWN} gets no column and is "
          f"0 in all of them):")
    for name in CATEGORICAL_COLUMNS:
        if name not in preprocessor.named_transformers_:
            continue
        encoder = preprocessor.named_transformers_[name]
        unknown = f"  {'':24}     {encoder.n_unknown_:,} {UNKNOWN} movie(s) encoded as all zeros"
        if encoder.encoder_ is None:
            print(f"  {name:24}   0 columns: every training movie is {UNKNOWN}")
            continue
        categories = encoder.encoder_.categories_[0]
        rare = getattr(encoder.encoder_, "infrequent_categories_", [None])[0]
        rare = [] if rare is None else list(rare)
        kept = [c for c in categories if c not in set(rare)]
        print(f"  {name:24} {len(kept) + bool(rare):>3} columns: {short_list(kept)}")
        if rare:
            print(f"  {'':24}     {len(rare)} grouped as infrequent: {short_list(rare, 4)}")
        if encoder.n_unknown_:
            print(unknown)
