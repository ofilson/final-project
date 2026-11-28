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
                       holdout is only scored once, after tuning.
    add_derived        stateless columns built from one movie's own values
                       (release year and month, franchise flag, counts, ...).
    make_preprocessor  the encoders that learn from the training data
                       (one-hot categories and multi-hot list items). They go
                       inside the model pipeline, so in cross-validation each
                       fold learns its categories from its own training part.

Columns not used as inputs (see FEATURE_COLUMNS for the ones that are):
    Targets      inflation_adjusted_domestic_box_office,
                 inflation_adjusted_opening_weekend, legs, critical_score.
    Leakage      imdb_rating, metascore, rotten_tomatoes and
                 critical_score_count: only known after release (and the
                 count follows how big the movie was).
    Identifiers  movie_key, movie_name, tmdb_original_title, imdb_id, tmdb_id.
    Provenance   the *_source columns: where a value came from, not the movie.
                 budget_missing already covers budget_source = "median".
    Gen 1        tmdb_keywords, companies beyond the top ones, and the people
                 columns (cast and crew, names and ids): too many values that
                 each appear in only a few movies. See FUTURE_ENHANCEMENTS.md.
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
    "production_detail": 25,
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


def load_dataset(path: Path) -> pd.DataFrame:
    """final_dataset.csv with list columns as Python lists, sorted by chart_date."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in ["chart_date", *TARGETS.values(), *JSON_LIST_COLUMNS] if c not in df.columns]
    if missing:
        raise SystemExit(f"{path.name} has no {', '.join(missing)} column(s).")
    for name in JSON_LIST_COLUMNS:
        df[name] = df[name].map(json_items)
    df["chart_date"] = pd.to_datetime(df["chart_date"])
    return df.sort_values("chart_date", kind="stable").reset_index(drop=True)


def holdout_split(df: pd.DataFrame, share: float = HOLDOUT_SHARE) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """(training movies, holdout movies, first holdout chart_date). The holdout is
    every weekend from the one where the most recent `share` of movies starts,
    so it can be a little larger than `share`. df must be sorted by chart_date."""
    cutoff = df["chart_date"].iloc[int(len(df) * (1 - share))]
    is_holdout = df["chart_date"] >= cutoff
    return df[~is_holdout].reset_index(drop=True), df[is_holdout].reset_index(drop=True), cutoff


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


class MultiHotEncoder(BaseEstimator, TransformerMixin):
    """A column of lists -> one 0/1 column per item seen in at least
    min_count training rows (at most max_items of them, the most common)."""

    def __init__(self, min_count: int = MIN_LIST_ITEM_COUNT, max_items: int | None = None):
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
        counts = counts[counts >= self.min_count]
        self.items_ = list(counts.index[: self.max_items] if self.max_items else counts.index)
        return self

    def transform(self, X):
        lists = self._lists(X).map(set)
        return np.array([[int(item in row) for item in self.items_] for row in lists], dtype=float).reshape(
            len(lists), len(self.items_))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.feature_name_in_}={item}" for item in self.items_], dtype=object)


def make_preprocessor() -> ColumnTransformer:
    """Encoders for add_derived's output. Unknown or rare categories share one
    "infrequent" column; list items below MIN_LIST_ITEM_COUNT are left out."""
    one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_COUNT,
                            sparse_output=False)
    transformers = [
        ("numeric", "passthrough", NUMERIC_COLUMNS + BINARY_COLUMNS),
        ("categorical", one_hot, CATEGORICAL_COLUMNS),
        *[(name, MultiHotEncoder(max_items=limit), [name]) for name, limit in LIST_COLUMNS.items()],
    ]
    return ColumnTransformer(transformers, verbose_feature_names_out=False)
