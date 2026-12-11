"""Review final_dataset.csv before step 2 (movie category, budgets, blanks).

Prints three checks and writes two review files. Only inputs are looked at
(names, dates, genres, companies, budgets, theaters), never outcomes (opening
weekend, critic scores), so it is safe to run on every movie, holdout included
(see .kiro/steering/holdout.md).

Checks:
    1. Blanks by year   the share of Unknown in each category column, and of
                        budget_missing, per release year. A column that is
                        blank far more often in older years teaches the model
                        "blank = old, small film", which doesn't hold for
                        recent films.
    2. Movie category   the is_re_release, is_performance, is_event and is_anime
                        flags make_final_dataset.py set (rules in
                        data/prep/categories.py), per era, with examples and
                        what matched.
    3. Budgets          budgets that may be wrong:
                            foreign_tmdb  from TMDB (The Numbers had none) for
                                          a movie not originally in English:
                                          TMDB budgets are sometimes in the
                                          local currency
                            big_narrow    a known budget of BIG_BUDGET or more
                                          opening in fewer than NARROW_THEATERS
                                          theaters (a bad match or a wrong
                                          budget, or a real platform release)

Files (in data/, not committed; open as comma-separated, UTF-8):
    CATEGORY_REVIEW_PATH  every movie a category rule flags, with the rules
    BUDGET_REVIEW_PATH    every budget a budget check flags

Usage (from the repo root), after adjusting the settings below:
    python data/prep/review_data.py
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import categories  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read the sample file (data/sample_data/sample_<name>) instead of the real one
FINAL_PATH = data_file("final_dataset.csv")
CATEGORY_REVIEW_PATH = data_file("category_review.csv")
BUDGET_REVIEW_PATH = data_file("budget_review.csv")
BIG_BUDGET = 50_000_000  # inflation-adjusted dollars
NARROW_THEATERS = 600  # The Numbers' usual line for a wide release
EXAMPLES = 12  # names printed per rule
# ------------------------------------------------------------------------------

CATEGORY_COLUMNS = ["rating", "genre", "subgenre", "source", "production_method", "creative_type"]
UNKNOWN = "Unknown"
ERAS = [(2000, 2007), (2008, 2015), (2016, 2019), (2020, 2023), (2024, 2100)]


def items(cell) -> list:
    try:
        value = json.loads(cell) if isinstance(cell, str) else []
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def era(year: int) -> str:
    for start, end in ERAS:
        if start <= year <= end:
            return f"{start}-{min(end, 2026)}" if end < 2100 else f"{start}+"
    return "other"


def heading(text: str) -> None:
    print(f"\n=== {text} " + "=" * max(0, 74 - len(text)))


def blanks_by_year(df: pd.DataFrame) -> None:
    heading("1. Blanks by year (share Unknown; budget_missing share)")
    table = pd.DataFrame({name: (df[name] == UNKNOWN) for name in CATEGORY_COLUMNS})
    table["budget_missing"] = df["budget_missing"].astype(str).str.lower().eq("true")
    by_year = table.groupby(df["year"]).mean().mul(100).round(0).astype(int)
    by_year.insert(0, "movies", df.groupby("year").size())
    print("Percent of each year's movies; columns with no blanks in any year are left out.")
    shown = ["movies"] + [c for c in by_year.columns[1:] if by_year[c].any()]
    print(by_year[shown].to_string())


def movie_categories(df: pd.DataFrame) -> None:
    heading("2. Movie category flags (data/prep/categories.py)")
    if not all(flag in df.columns for flag in categories.FLAGS):
        print("final_dataset.csv has no category flags yet. Rerun data/prep/make_final_dataset.py.")
        return
    flags = df[categories.FLAGS].astype(str).apply(lambda c: c.str.lower().eq("true"))
    why = categories.flags(df)["why"]
    eras = df["year"].map(era)
    counts = flags.groupby(eras).sum()
    counts.insert(0, "movies", df.groupby(eras).size())
    print(f"Movies with each flag, by era (a movie can have several; {int(flags.any(axis=1).sum()):,} "
          f"of {len(df):,} have at least one):")
    print(counts.to_string())
    for flag in categories.FLAGS:
        hit = df[flags[flag]]
        if hit.empty:
            continue
        sample = hit.sample(min(EXAMPLES, len(hit)), random_state=0).sort_values("chart_date")
        print(f"\n{flag} ({len(hit):,}), examples:")
        for index, row in sample.iterrows():
            reason = f" [{why[index]}]" if why[index] else ""
            print(f"  {row['chart_date']:%Y-%m-%d}  {row['movie_name']}  ({row['genre']}; {row['source']}; "
                  f"{row['running_time']} min; {row['opening_theaters']} theaters){reason}")
    flagged = flags.any(axis=1)
    out = df.loc[flagged, ["movie_key", "chart_date", "movie_name", "genre", "source", "running_time",
                           "opening_theaters", "tmdb_original_language"]].join(flags[flagged]).assign(why=why[flagged])
    out["chart_date"] = out["chart_date"].dt.date
    out.to_csv(CATEGORY_REVIEW_PATH, index=False, encoding="utf-8")
    print(f"\nWrote every flagged movie to {CATEGORY_REVIEW_PATH}. Fix single movies in "
          f"{categories.OVERRIDES_PATH.name}.")


def budgets(df: pd.DataFrame) -> None:
    heading("3. Budgets to check")
    budget = pd.to_numeric(df["inflation_adjusted_production_budget"], errors="coerce")
    known = ~df["budget_missing"].astype(str).str.lower().eq("true")
    theaters = pd.to_numeric(df["opening_theaters"], errors="coerce")
    checks = pd.DataFrame({
        "foreign_tmdb": known & (df["budget_source"] == "tmdb") & (df["tmdb_original_language"] != "en"),
        "big_narrow": known & (budget >= BIG_BUDGET) & (theaters < NARROW_THEATERS),
    }, index=df.index)
    eras = df["year"].map(era)
    counts = checks.groupby(eras).sum()
    counts.insert(0, "known budgets", known.groupby(eras).sum())
    print(f"foreign_tmdb: a TMDB budget for a movie not originally in English (may be in local currency).")
    print(f"big_narrow: a known budget of ${BIG_BUDGET / 1e6:.0f}M+ opening in under {NARROW_THEATERS} theaters.")
    print(counts.to_string())
    for check in checks.columns:
        hit = df[checks[check]].assign(budget=budget).sort_values("budget", ascending=False)
        if hit.empty:
            continue
        print(f"\n{check} ({len(hit):,}), largest budgets first:")
        for _, row in hit.head(EXAMPLES).iterrows():
            print(f"  {row['chart_date']:%Y-%m-%d}  {row['movie_name']}  ${row['budget'] / 1e6:,.1f}M  "
                  f"({row['tmdb_original_language']}; {row['budget_source']}; {row['opening_theaters']} theaters)")
    flagged = checks.any(axis=1)
    out = df.loc[flagged, ["movie_key", "chart_date", "movie_name", "tmdb_id", "tmdb_original_language",
                           "budget_source", "opening_theaters"]].assign(budget=budget[flagged]).join(checks[flagged])
    out["chart_date"] = out["chart_date"].dt.date
    out.sort_values("budget", ascending=False).to_csv(BUDGET_REVIEW_PATH, index=False, encoding="utf-8")
    print(f"\nWrote every flagged budget to {BUDGET_REVIEW_PATH}")


def main() -> int:
    if not FINAL_PATH.exists():
        sys.exit(f"{FINAL_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = pd.read_csv(FINAL_PATH, encoding="utf-8-sig")
    df["chart_date"] = pd.to_datetime(df["chart_date"])
    df["year"] = df["chart_date"].dt.year
    print(f"Read {FINAL_PATH}: {len(df):,} movies, {df['chart_date'].min():%Y-%m-%d} to "
          f"{df['chart_date'].max():%Y-%m-%d}")
    blanks_by_year(df)
    movie_categories(df)
    budgets(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
