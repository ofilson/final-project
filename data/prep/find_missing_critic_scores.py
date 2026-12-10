"""List the movies missing a Metascore or a Rotten Tomatoes score, to look them up by hand.

Reads FINAL_PATH (final_dataset.csv) and writes MISSING_PATH
(missing_critic_scores.csv): one row per movie with metascore or rotten_tomatoes
blank, the ones with the fewest critic scores first, then the widest releases
(the most likely to have been reviewed). Each row has search links for Rotten
Tomatoes and Metacritic, and the movie's category flags, to judge whether a
blank is a gap in the data or a film critics didn't review (concerts, events,
anime, re-releases).

No score values are written or printed, only which scores a movie has, so the
list can include the holdout (see .kiro/steering/holdout.md).

Scores you find go in data/prep/critic_score_overrides.csv (chart_date as
YYYY-MM-DD and movie_name copied from this file; metascore and rotten_tomatoes
as numbers 0-100; leave a cell blank to keep what is there; note = where you
found it). Then rerun initial_cleaning.py and make_final_dataset.py.

Usage (from the repo root), after adjusting the settings below:
    python data/prep/find_missing_critic_scores.py
"""

import sys
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
FINAL_PATH = data_file("final_dataset.csv")
MISSING_PATH = data_file("missing_critic_scores.csv")
# ------------------------------------------------------------------------------

FLAGS = ["is_event", "is_performance", "is_anime", "is_re_release"]
ERAS = [(2000, 2007), (2008, 2015), (2016, 2019), (2020, 2023), (2024, 2100)]


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().eq("true")


def era(year: int) -> str:
    for start, end in ERAS:
        if start <= year <= end:
            return f"{start}-{end}" if end < 2100 else f"{start}+"
    return "other"


def main() -> int:
    if not FINAL_PATH.exists():
        sys.exit(f"{FINAL_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = pd.read_csv(FINAL_PATH, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    has = {column: df[column].notna() for column in ["imdb_rating", "metascore", "rotten_tomatoes"]}
    missing = ~has["metascore"] | ~has["rotten_tomatoes"]
    out = df[missing].copy()
    out.insert(0, "missing", (~has["metascore"][missing]).map({True: "metascore", False: ""}).str.cat(
        (~has["rotten_tomatoes"][missing]).map({True: "rotten_tomatoes", False: ""}), sep=" ").str.strip()
        .str.replace("metascore rotten_tomatoes", "both"))
    out["year"] = out["chart_date"].str[:4].astype(int)
    for column, present in has.items():
        out[f"has_{column}"] = present[missing]
    for flag in FLAGS:
        out[flag] = truthy(out[flag]) if flag in out.columns else False
    out["category"] = out[FLAGS].apply(lambda row: ", ".join(f[3:] for f in FLAGS if row[f]), axis=1)
    search = (out["movie_name"] + " " + out["year"].astype(str)).map(quote_plus)
    out["imdb_url"] = "https://www.imdb.com/title/" + out["imdb_id"].fillna("") + "/"
    out["rotten_tomatoes_search"] = "https://www.rottentomatoes.com/search?search=" + out["movie_name"].map(quote_plus)
    out["metacritic_search"] = "https://www.metacritic.com/search/" + out["movie_name"].map(quote_plus) + "/"
    out["google_search"] = "https://www.google.com/search?q=" + search + "+rotten+tomatoes+metacritic"
    out["theaters"] = pd.to_numeric(out["booking_theaters"], errors="coerce")
    out["critical_score_count"] = pd.to_numeric(out["critical_score_count"], errors="coerce").astype("Int64")
    out = out.sort_values(["critical_score_count", "theaters"], ascending=[True, False])
    columns = ["missing", "critical_score_count", "chart_date", "movie_name", "tmdb_original_title", "year",
               "tmdb_original_language", "genre", "booking_theaters", "category", "still_in_release",
               "has_imdb_rating", "has_metascore", "has_rotten_tomatoes", "imdb_id", "imdb_url",
               "rotten_tomatoes_search", "metacritic_search", "google_search"]
    out[columns].to_csv(MISSING_PATH, index=False, encoding="utf-8")

    print(f"Read {FINAL_PATH}: {len(df):,} movies, {len(out):,} missing a Metascore or a Rotten Tomatoes score")
    print("\nWhat is missing:")
    print(out["missing"].value_counts().to_string())
    only_imdb = out["critical_score_count"] == 1
    print(f"\nWith only an IMDb rating (critical_score_count = 1): {int(only_imdb.sum()):,}")
    kind = out["category"].where(out["category"] != "", "none")
    print("\nBy category flag (only IMDb / missing one or both of the others):")
    table = pd.crosstab(kind, only_imdb.map({True: "only IMDb", False: "has 2"}))
    table.insert(0, "all movies", df.assign(k=df[FLAGS].apply(truthy).apply(
        lambda row: ", ".join(f[3:] for f in FLAGS if row[f]), axis=1).replace("", "none"))["k"].value_counts())
    print(table.fillna(0).astype(int).sort_values("all movies", ascending=False).to_string())
    print("\nBy era (only IMDb):")
    eras = out["year"].map(era)
    print(pd.crosstab(eras, only_imdb.map({True: "only IMDb", False: "has 2"})).to_string())
    print(f"\nWrote {MISSING_PATH}. Put the scores you find in data/prep/critic_score_overrides.csv, then rerun "
          f"initial_cleaning.py and make_final_dataset.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
