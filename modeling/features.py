"""Shared data loading, holdout split and feature preprocessing for the models.

Every model (box office, booking weekend, legs, critic score) uses the same
inputs: the columns a theater could know before a movie is released. The
modeling scripts import from here so they all see the same features and the
same holdout.

Steps:
    load_dataset       read final_dataset.csv, parse the JSON list columns and
                       sort by WEEK (booking_date, oldest first).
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
                       (release year and month, franchise flag, counts, ...).
    add_track_record   (called by load_dataset) what a movie's distributors did
                       with their earlier movies: see "Track records" below.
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

Track records (RECORD_COLUMNS): for each movie, from its distributors' movies
booked in EARLIER weeks only (never the movie's own week or later), so a movie
gets the same values whether or not it is in the holdout
(.kiro/steering/holdout.md):
    distributor_mean_gross    average log1p(booking weekend gross) of their earlier movies
    distributor_mean_critic   average critical_score of their earlier movies; a
                              movie only counts CRITIC_SETTLE_WEEKS weeks after it
                              was booked, when its critic scores have settled
    distributor_recent_movies movies they had booked in the last RECENT_WEEKS weeks
                              (how active they are; a count since 2000 would only
                              grow with time)
    distributor_years         years since their first movie in the data, at most
                              YEARS_CAP (the data starts in 2000, so a studio
                              that was already big then looks new until it has a
                              few years of history)
A distributor's average starts from the average of all earlier movies and moves
toward its own as it gets more movies (RECORD_PRIOR_WEIGHT movies' worth), so a
distributor with one movie isn't taken at its word. A movie with several
distributors gets the mean of their averages and the largest count and age.
The first weeks of the data have no earlier movies: the values are blank
(missing), which gradient boosting handles itself.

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
    Gen 1        tmdb_keywords, companies beyond the top ones, and the people
                 columns (cast and crew, names and ids): too many values that
                 each appear in only a few movies. See FUTURE_ENHANCEMENTS.md.
                 production_detail: many of its labels are only known after
                 release ("Famously Bad") or from watching the film ("Scene in
                 End Credits", "Unnamed Character").
"""

import json
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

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
}
# MultiHotEncoder settings of a list column that differ from the defaults. With other=True,
# the items that don't get a column (rare, over the limit or first seen in new data) share one Other column.
LIST_OPTIONS = {"distributors": {"min_count": MIN_DISTRIBUTOR_COUNT, "other": True}}
# Distributor track records (see the module docstring).
RECORD_PRIOR_WEIGHT = 10  # a distributor's average counts as this many movies of the overall average
CRITIC_SETTLE_WEEKS = 12  # weeks after booking before a movie's critic score counts in a track record
RECENT_WEEKS = 156  # distributor_recent_movies looks this far back (3 years)
YEARS_CAP = 10  # distributor_years stops growing here
# -------------------------------------------------------------------------------

WEEK = "booking_date"  # the weekend a movie is booked and judged (see the module docstring)

TARGETS = {
    "box_office": "inflation_adjusted_domestic_box_office",
    "booking_weekend": "inflation_adjusted_booking_weekend",
    "legs": "legs",
    "critic_score": "critical_score",
}
NUMERIC_COLUMNS = [
    "inflation_adjusted_production_budget",
    "running_time",
    "release_year",
    "release_month",
    "num_countries",
    "num_languages",
    "distributor_mean_gross",
    "distributor_mean_critic",
    "distributor_recent_movies",
    "distributor_years",
]
RECORD_COLUMNS = ["distributor_mean_gross", "distributor_mean_critic", "distributor_recent_movies",
                  "distributor_years"]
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
]
FEATURE_COLUMNS = NUMERIC_COLUMNS + BINARY_COLUMNS + CATEGORICAL_COLUMNS + list(LIST_COLUMNS)
JSON_LIST_COLUMNS = ["franchise", "countries", "languages", *LIST_COLUMNS]
# Columns add_derived makes or changes -> what they are built from (for describe_features).
DERIVED_COLUMNS = {
    "release_year": f"year of {WEEK}",
    "release_month": f"month of {WEEK} (1-12)",
    "num_countries": "number of countries",
    "num_languages": "number of languages",
    "distributor_mean_gross": "earlier movies' log booking gross",
    "distributor_mean_critic": "earlier movies' critic score",
    "distributor_recent_movies": "movies booked in the last 3 years",
    "distributor_years": "years since first movie (max 10)",
    "budget_missing": "True/False -> 1/0",
    "is_franchise": "1 if franchise isn't empty",
    "is_us": "1 if countries has United States",
    "is_uk": "1 if countries has United Kingdom",
    "has_non_english": "1 if languages has any code but en",
    "opened_limited": "True/False -> 1/0 (opened before booking)",
    **{flag: "True/False -> 1/0 (categories.py)" for flag in CATEGORY_FLAGS},
}
UNKNOWN = "Unknown"  # make_final_dataset.py's fill for a missing category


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
    df = add_track_record(df)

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
        print("List columns read from JSON (movies with at least one item, average items per movie):")
        for name in JSON_LIST_COLUMNS:
            lengths = df[name].map(len)
            note = f", {unreadable[name]} unreadable cell(s) read as []" if unreadable[name] else ""
            print(f"  {name:22} {int((lengths > 0).sum()):>6,} ({(lengths > 0).mean():6.1%}), "
                  f"{lengths.mean():4.1f} avg{note}")
        print(f"Distributor track records made from earlier weeks only: "
              f"{int(df['distributor_mean_gross'].isna().sum()):,} movies in the first weeks have none; "
              f"{int((df['distributor_recent_movies'] == 0).sum()):,} movies ({(df['distributor_recent_movies'] == 0).mean():.1%}) "
              f"come from a distributor with no movie in the last {RECENT_WEEKS // 52} years.")
    return df


ALL = object()  # key of the all-movies totals in add_track_record


def add_track_record(df: pd.DataFrame) -> pd.DataFrame:
    """df plus RECORD_COLUMNS: what each movie's distributors did with their movies
    booked in earlier weeks (see "Track records" in the module docstring). df must be
    sorted by WEEK and have the booking weekend gross, critical_score and distributors."""
    out = df.copy()
    weeks = list(out[WEEK])
    if any(a > b for a, b in zip(weeks, weeks[1:])):
        raise SystemExit(f"add_track_record needs the movies sorted by {WEEK}.")
    gross = np.log1p(pd.to_numeric(out[TARGETS["booking_weekend"]], errors="coerce")).to_numpy()
    critic = pd.to_numeric(out[TARGETS["critic_score"]], errors="coerce").to_numpy()
    names = [items or [UNKNOWN] for items in out["distributors"]]
    settle, recent_window = pd.Timedelta(weeks=CRITIC_SETTLE_WEEKS), pd.Timedelta(weeks=RECENT_WEEKS)

    # Per distributor: movies and sum of log gross (earlier weeks), movies and sum of critic score
    # (settled), their booking dates in order, and their first one. ALL holds the sums over every movie.
    gross_n, gross_sum = defaultdict(int), defaultdict(float)
    critic_n, critic_sum = defaultdict(int), defaultdict(float)
    booked, first = defaultdict(list), {}
    values = {column: np.full(len(out), np.nan) for column in RECORD_COLUMNS}

    def average(total: float, count: int, prior: float) -> float:
        return (total + RECORD_PRIOR_WEIGHT * prior) / (count + RECORD_PRIOR_WEIGHT)

    settled_up_to = 0  # rows before this have had their critic score added
    by_week = out.groupby(WEEK, sort=True).indices  # week -> row positions
    for week in sorted(by_week):
        while settled_up_to < len(out) and weeks[settled_up_to] + settle <= week:
            k = settled_up_to
            if not np.isnan(critic[k]):
                for name in set(names[k]) | {ALL}:
                    critic_n[name] += 1
                    critic_sum[name] += critic[k]
            settled_up_to += 1
        gross_prior = gross_sum[ALL] / gross_n[ALL] if gross_n[ALL] else np.nan
        critic_prior = critic_sum[ALL] / critic_n[ALL] if critic_n[ALL] else np.nan
        rows = by_week[week]
        for i in rows:
            mine = names[i]
            values["distributor_mean_gross"][i] = np.mean([average(gross_sum[d], gross_n[d], gross_prior) for d in mine])
            values["distributor_mean_critic"][i] = np.mean([average(critic_sum[d], critic_n[d], critic_prior)
                                                            for d in mine])
            values["distributor_recent_movies"][i] = max(
                len(booked[d]) - bisect_right(booked[d], week - recent_window) for d in mine)
            values["distributor_years"][i] = max(
                min(YEARS_CAP, (week - first[d]).days / 365.25) if d in first else 0.0 for d in mine)
        for i in rows:  # only now do this week's movies join the history
            for name in set(names[i]) | {ALL}:
                gross_n[name] += 1
                gross_sum[name] += gross[i]
            for name in set(names[i]):
                booked[name].append(week)
                first.setdefault(name, week)
    for column, array in values.items():
        out[column] = array
    return out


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
# Features
# ---------------------------------------------------------------------------
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs (FEATURE_COLUMNS) built from final_dataset.csv's columns.
    Each row only uses its own values, so this is safe before splitting. (The
    RECORD_COLUMNS were already made by load_dataset from earlier movies.)"""
    out = df.copy()
    out["release_year"] = out[WEEK].dt.year
    out["release_month"] = out[WEEK].dt.month
    out["budget_missing"] = out["budget_missing"].astype(str).str.lower().eq("true").astype(int)
    out["is_franchise"] = out["franchise"].map(bool).astype(int)
    out["num_countries"] = out["countries"].map(len)
    out["is_us"] = out["countries"].map(lambda c: "United States" in c).astype(int)
    out["is_uk"] = out["countries"].map(lambda c: "United Kingdom" in c).astype(int)
    out["num_languages"] = out["languages"].map(len)
    out["has_non_english"] = out["languages"].map(lambda langs: any(lang != "en" for lang in langs)).astype(int)
    for flag in ["opened_limited", *CATEGORY_FLAGS]:
        out[flag] = out[flag].astype(str).str.lower().eq("true").astype(int)
    return out[FEATURE_COLUMNS]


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
            number = ",.0f" if name == "inflation_adjusted_production_budget" else ".0f"  # no comma in years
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


class FillEmptyColumns(BaseEstimator, TransformerMixin):
    """Numeric columns passed through as they are, except any column that is blank
    for every training row, which becomes 0. Gradient boosting fails on such a
    column, and it happens when a fold's training part is the first weeks of the
    data (no critic score has settled yet: distributor_mean_critic) or a sample."""

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.empty_ = np.isnan(values).all(axis=0)
        self.feature_names_in_ = np.asarray(X.columns if isinstance(X, pd.DataFrame) else range(values.shape[1]),
                                            dtype=object)
        return self

    def transform(self, X):
        values = np.array(X, dtype=float)
        values[:, self.empty_] = 0.0
        return values

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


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
        transformers.append(("numeric", FillEmptyColumns(), numeric))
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
