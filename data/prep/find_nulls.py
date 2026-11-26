"""Count the empty values in each column of movie_data_cleaned.csv.

Reads CLEANED_PATH (movie_data_cleaned.csv, made by initial_cleaning.py) and
prints one line per column, in the file's column order. No file is written.

What counts as empty:
    blank        no value, or only spaces. This is how the cleaned file stores a
                 missing number or text (e.g. a movie with no metascore).
    empty list   [] in a list column (franchise, tmdb_cast, ...). initial_cleaning.py
                 writes an empty list as [] instead of leaving it blank.
    total        blank + empty list, with its share of all rows.

Usage (from the repo root), after adjusting the settings below:
    python data/prep/find_nulls.py
"""

import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read the sample file (data/sample_data/sample_<name>) instead of the real one
CLEANED_PATH = data_file("movie_data_cleaned.csv")
ONLY_EMPTY_COLUMNS = False  # True: leave out columns with no empty values
# ------------------------------------------------------------------------------

EMPTY_LIST = "[]"


def empty_counts(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column of df: its blank, empty list and total counts, and total as a % of rows."""
    blank = df.isna() | df.apply(lambda column: column.str.strip() == "")
    empty_list = df.apply(lambda column: column.str.strip() == EMPTY_LIST)
    counts = pd.DataFrame({
        "blank": blank.sum(),
        "empty_list": empty_list.fillna(False).sum(),
    })
    counts["total"] = counts["blank"] + counts["empty_list"]
    counts["percent"] = (counts["total"] / len(df) * 100).round(1) if len(df) else 0.0
    return counts


def print_summary(counts: pd.DataFrame, rows: int) -> None:
    print(f"{rows:,} rows, {len(counts)} columns")
    with_empty = counts[counts["total"] > 0]
    print(f"{len(with_empty)} column(s) have empty values, {len(counts) - len(with_empty)} have none\n")

    shown = with_empty if ONLY_EMPTY_COLUMNS else counts
    if shown.empty:
        print("No empty values.")
        return
    width = max(len(name) for name in shown.index)
    print(f"{'column':{width}}  {'blank':>7}  {'empty []':>8}  {'total':>7}  {'%':>6}")
    # itertuples keeps each column's type (iterrows would turn the counts into floats).
    for row in shown.itertuples():
        print(f"{row.Index:{width}}  {row.blank:>7,}  {row.empty_list:>8,}  {row.total:>7,}  {row.percent:>5.1f}%")

    print("\nMost empty first:")
    for row in with_empty.sort_values("total", ascending=False, kind="stable").itertuples():
        print(f"  {row.Index}: {row.total:,} ({row.percent:.1f}%)")


def main() -> int:
    if not CLEANED_PATH.exists():
        sys.exit(f"{CLEANED_PATH} not found. Run data/prep/initial_cleaning.py first, or change CLEANED_PATH.")

    # Read everything as text so nothing is guessed: only a truly blank cell is missing
    # (a title like "None" or "NA" is kept as text).
    df = pd.read_csv(CLEANED_PATH, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    print(f"Read {CLEANED_PATH}\n")
    print_summary(empty_counts(df), len(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
