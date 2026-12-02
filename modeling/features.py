"""Shared data loading, holdout split and feature preprocessing for the models.

Every model (box office, opening weekend, legs, critic score) uses the same
inputs: the columns a theater could know before a movie is released. The
modeling scripts import from here so they all see the same features and the
same holdout.

Steps:
    load_dataset       read final_dataset.csv, parse the JSON list columns and
                       sort by chart_date (oldest first).
    holdout_split      the most recent HOLDOUT_SHARE of movies, split on a
                       weekend boundary, so no weekend is in both parts. The
                       holdout is only scored once, after tuning. Choose
                       features, targets and settings on cross-validation
                       scores only (see .kiro/steering/holdout.md).
    add_derived        stateless columns built from one movie's own values
                       (release year and month, franchise flag, counts, ...).
    make_preprocessor  the encoders that learn from the training data
                       (one-hot categories and multi-hot list items). Unknown
                       (a blank The Numbers left) is 0 in every one-hot
                       column: blanks are far more common in older films, so
                       they aren't used as a signal. The encoders go
                       inside the model pipeline, so in cross-validation each
                       fold learns its categories from its own training part.

Reports (printed by the modeling scripts, so each run shows what was done):
    load_dataset(report=True)   rows, dates, movies per year, list columns read.
    holdout_split(report=True)  the cutoff, both parts' sizes and target medians.
    describe_features           what each derived column is built from, and a
                                training vs holdout comparison of every input
                                (a big gap means the holdout looks different).
    describe_preprocessor       the columns the fitted encoders make: which
                                categories and list items get their own column
                                and which are grouped or left out.
    Encoders fitted during cross-validation print nothing.

Columns not used as inputs (see FEATURE_COLUMNS for the ones that are):
    Targets      inflation_adjusted_domestic_box_office,
                 inflation_adjusted_opening_weekend, legs, critical_score.
    Leakage      imdb_rating, metascore, rotten_tomatoes and
                 critical_score_count: only known after release (and the
                 count follows how big the movie was).
    Theaters     opening_theaters: announced only days before release, later
                 than a theater books. evaluate.py uses it as a tie-breaker.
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
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# --- Settings ------------------------------------------------------------------
HOLDOUT_SHARE = 0.10  # most recent share of movies kept out of training and tuning
MIN_CATEGORY_COUNT = 10  # training movies a category needs for its own one-hot column; rarer ones share one
MIN_LIST_ITEM_COUNT = 20  # training movies a list item (genre, studio, ...) needs for its own column
# List column -> most items it gets columns for (the most common ones); None = no limit.
LIST_COLUMNS = {
    "genres": None,
    "social_setting": 25,
    "geographical_setting": 15,
    "time_period_setting": 15,
    "companies": 30,
}
# -------------------------------------------------------------------------------

TARGETS = {
    "box_office": "inflation_adjusted_domestic_box_office",
    "opening_weekend": "inflation_adjusted_opening_weekend",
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
]
BINARY_COLUMNS = ["budget_missing", "is_franchise", "is_us", "is_uk", "has_non_english"]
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
    "release_year": "year of chart_date",
    "release_month": "month of chart_date (1-12)",
    "num_countries": "number of countries",
    "num_languages": "number of languages",
    "budget_missing": "True/False -> 1/0",
    "is_franchise": "1 if franchise isn't empty",
    "is_us": "1 if countries has United States",
    "is_uk": "1 if countries has United Kingdom",
    "has_non_english": "1 if languages has any code but en",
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
    """final_dataset.csv with list columns as Python lists, sorted by chart_date."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in ["chart_date", *TARGETS.values(), *JSON_LIST_COLUMNS] if c not in df.columns]
    if missing:
        raise SystemExit(f"{path.name} has no {', '.join(missing)} column(s).")
    unreadable = {}
    for name in JSON_LIST_COLUMNS:
        unreadable[name] = int((df[name].notna() & df[name].map(lambda cell: not str(cell).startswith("["))).sum())
        df[name] = df[name].map(json_items)
    df["chart_date"] = pd.to_datetime(df["chart_date"])
    df = df.sort_values("chart_date", kind="stable").reset_index(drop=True)

    if report:
        heading("1. Load")
        print(f"Read {path}")
        print(f"{len(df):,} movies, {len(df.columns)} columns, released {df['chart_date'].min():%Y-%m-%d} "
              f"to {df['chart_date'].max():%Y-%m-%d}")
        per_year = df["chart_date"].dt.year.value_counts().sort_index()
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
    return df


def holdout_split(df: pd.DataFrame, share: float = HOLDOUT_SHARE,
                  report: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """(training movies, holdout movies, first holdout chart_date). The holdout is
    every weekend from the one where the most recent `share` of movies starts,
    so it can be a little larger than `share`. df must be sorted by chart_date.

    Keep `share` fixed between runs, and don't use holdout scores to choose
    features or settings: compare changes on cross-validation (TimeSeriesSplit
    in the modeling scripts) and score the holdout once at the end."""
    cutoff = df["chart_date"].iloc[int(len(df) * (1 - share))]
    is_holdout = df["chart_date"] >= cutoff
    train, holdout = df[~is_holdout].reset_index(drop=True), df[is_holdout].reset_index(drop=True)

    if report:
        heading("2. Holdout split")
        print(f"Holdout = every weekend from {cutoff:%Y-%m-%d} on (the most recent {share:.0%} of movies, "
              f"rounded to a whole weekend). It is only scored once, after tuning.")
        print(f"{'':12} {'movies':>7} {'share':>7}  {'first weekend':13}  {'last weekend':12}")
        for label, part in (("training", train), ("holdout", holdout)):
            print(f"{label:12} {len(part):>7,} {len(part) / len(df):>7.1%}  {part['chart_date'].min():%Y-%m-%d}"
                  f"     {part['chart_date'].max():%Y-%m-%d}")
        print("Median of each target:")
        for name, column in TARGETS.items():
            print(f"  {name:16} training {train[column].median():>14,.2f}   holdout {holdout[column].median():>14,.2f}")
    return train, holdout, cutoff


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs (FEATURE_COLUMNS) built from final_dataset.csv's columns.
    Each row only uses its own values, so this is safe before splitting."""
    out = df.copy()
    out["release_year"] = out["chart_date"].dt.year
    out["release_month"] = out["chart_date"].dt.month
    out["budget_missing"] = out["budget_missing"].astype(str).str.lower().eq("true").astype(int)
    out["is_franchise"] = out["franchise"].map(bool).astype(int)
    out["num_countries"] = out["countries"].map(len)
    out["is_us"] = out["countries"].map(lambda c: "United States" in c).astype(int)
    out["is_uk"] = out["countries"].map(lambda c: "United Kingdom" in c).astype(int)
    out["num_languages"] = out["languages"].map(len)
    out["has_non_english"] = out["languages"].map(lambda langs: any(lang != "en" for lang in langs)).astype(int)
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
    print("'<- check' marks a gap of 5+ points (Unknown) or 10+ points (lists) between training and holdout.")


class MultiHotEncoder(BaseEstimator, TransformerMixin):
    """A column of lists -> one 0/1 column per item seen in at least
    min_count training rows (at most max_items of them, the most common).
    min_count None means MIN_LIST_ITEM_COUNT, read when fitting."""

    def __init__(self, min_count: int | None = None, max_items: int | None = None):
        self.min_count = min_count
        self.max_items = max_items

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
        return self

    def transform(self, X):
        lists = self._lists(X).map(set)
        return np.array([[int(item in row) for item in self.items_] for row in lists], dtype=float).reshape(
            len(lists), len(self.items_))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.feature_name_in_}={item}" for item in self.items_], dtype=object)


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


def make_preprocessor() -> ColumnTransformer:
    """Encoders for add_derived's output. Categories: one-hot, rare ones share an
    "infrequent" column and Unknown is all zeros. Lists: multi-hot, items below
    MIN_LIST_ITEM_COUNT are left out."""
    transformers = [
        ("numeric", "passthrough", NUMERIC_COLUMNS + BINARY_COLUMNS),
        *[(name, KnownOneHotEncoder(), [name]) for name in CATEGORICAL_COLUMNS],
        *[(name, MultiHotEncoder(max_items=limit), [name]) for name, limit in LIST_COLUMNS.items()],
    ]
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def short_list(values, limit: int = 6) -> str:
    values = [str(v) for v in values]
    return ", ".join(values[:limit]) + (f", ... (+{len(values) - limit})" if len(values) > limit else "")


def describe_preprocessor(preprocessor: ColumnTransformer) -> None:
    """Print the columns a fitted make_preprocessor() makes and where they come from."""
    heading("5. Encoded columns (fitted on all training movies)")
    passthrough = NUMERIC_COLUMNS + BINARY_COLUMNS
    print(f"Numeric and 0/1: {len(passthrough)} columns, passed through unchanged")

    print(f"\nOne-hot (a category needs {MIN_CATEGORY_COUNT}+ training movies for its own column; rarer ones "
          f"and ones first seen in new data share <column>_infrequent_sklearn; {UNKNOWN} gets no column and is "
          f"0 in all of them):")
    for name in CATEGORICAL_COLUMNS:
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

    print(f"\nMulti-hot (an item needs {MIN_LIST_ITEM_COUNT}+ training movies, and only the most common are kept "
          f"up to the limit in LIST_COLUMNS; the rest are left out):")
    for name, limit in LIST_COLUMNS.items():
        encoder = preprocessor.named_transformers_[name]
        cap = "no limit" if limit is None else f"limit {limit}"
        items = short_list(encoder.items_) if encoder.items_ else "(none common enough)"
        print(f"  {name:24} {len(encoder.items_):>3} columns of {encoder.n_seen_:,} items seen ({cap}): {items}")
    print(f"\nTotal: {len(preprocessor.get_feature_names_out())} columns go into the model")
