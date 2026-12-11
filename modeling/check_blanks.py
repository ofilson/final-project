"""Check whether blank inputs mark movies that did badly, on the training movies only.

A blank that a source fills in later for movies that got attention (The Numbers'
subgenre, a reported budget) tells the model how the movie did: hindsight, not
something a booker knows. For subgenre this was the case (blank films grossed
0.14x known ones of the same year and budget band, and blanks fade from about
30% of the 2000s to 1% of 2026), so it was dropped. This script runs the same
checks for each blank in BLANKS:

    1. Share by booking year: training, and the holdout's years (input shares
       only, no outcomes). A blank that fades over time is a collection
       artifact, and the holdout will have few of them.
    2. What else is blank or different for those movies.
    3. Booking weekend gross of blank vs filled movies: within the same year,
       the same year and genre, and (except for the budget) the same year and
       known-budget band. A large gap after these means the blank marks small
       or failed films beyond what a booker could see.
    4. Share of the within-year variance of log booking gross that the blank
       flag explains, next to genre and budget bands.

Outcomes (the booking weekend gross) are only read for training movies; the
holdout's are never read (.kiro/steering/holdout.md).

Usage (from the repo root):
    python modeling/check_blanks.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import TARGETS, UNKNOWN, WEEK, dataset_path, heading, holdout_split, load_dataset  # noqa: E402

# --- Settings ------------------------------------------------------------------
IS_SAMPLE_RUN = False  # True: the sample data
BUDGET_BANDS = 5  # known-budget bands (quantiles within each year) for section 3
MIN_GROUP = 10  # section 4: a group needs this many movies for its own mean (as MIN_CATEGORY_COUNT), else pooled
# Year groups for section 1 (inclusive); the years after the last group are shown one by one.
PERIODS = [(2000, 2004), (2005, 2009), (2010, 2014), (2015, 2019)]
# -------------------------------------------------------------------------------

TARGET = TARGETS["booking_weekend"]
BUDGET = "inflation_adjusted_production_budget"


def flag(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


BLANKS = {  # name -> the movies where it is blank
    "subgenre": lambda df: df["subgenre"].eq(UNKNOWN),
    "budget (median-filled, budget_missing)": lambda df: flag(df["budget_missing"]),
    "distributor (Unknown only)": lambda df: df["distributors"].map(lambda d: list(d) == [UNKNOWN]),
    "source, production_method or creative_type": lambda df: df[["source", "production_method",
                                                                  "creative_type"]].eq(UNKNOWN).any(axis=1),
}


def explained(values: pd.Series, groups: pd.Series) -> float:
    """Share of values' variance explained by group means (groups under MIN_GROUP pooled)."""
    counts = groups.map(groups.value_counts())
    groups = groups.where(counts >= MIN_GROUP, "_pooled")
    fitted = values.groupby(groups).transform("mean")
    total = ((values - values.mean()) ** 2).sum()
    return float(1 - ((values - fitted) ** 2).sum() / total) if total > 0 else float("nan")


def period(years: pd.Series) -> pd.Series:
    labels = years.astype(str)
    for first, last in PERIODS:
        labels = labels.mask(years.between(first, last), f"{first}-{str(last)[2:]}")
    return labels


def shares(blank: pd.Series, years: pd.Series) -> str:
    table = pd.DataFrame({"blank": blank.to_numpy(), "period": period(years).to_numpy(), "year": years.to_numpy()})
    rows = table.groupby("period").agg(share=("blank", "mean"), movies=("blank", "size"), first=("year", "min"))
    return "   ".join(f"{p}: {r.share:5.1%} of {int(r.movies):,}" for p, r in rows.sort_values("first").iterrows())


def gap(within: pd.Series, blank: pd.Series) -> str:
    if not blank.any() or blank.all():
        return "-"
    return f"{np.exp(within[blank].mean() - within[~blank].mean()):.2f}x"


def check(name: str, blank: pd.Series, hold_blank: pd.Series, train: pd.DataFrame, holdout: pd.DataFrame,
          others: dict[str, pd.Series], year: pd.Series, log_gross: pd.Series, band: pd.Series) -> None:
    heading(name)
    print(f"Blank for {int(blank.sum()):,} of {len(train):,} training movies ({blank.mean():.1%}), "
          f"{hold_blank.mean():.1%} of the holdout.")
    print("1. Share by year, training:  " + shares(blank, year))
    print("   holdout (inputs only):     " + shares(hold_blank, holdout[WEEK].dt.year))
    if not blank.any():
        print("No training movie has this blank; sections 2-4 skipped.")
        return

    print("2. Also blank or different (blank / filled):")
    traits = {**{f"{other} blank": values for other, values in others.items() if other != name},
              "opened_limited": flag(train["opened_limited"]),
              "original language not English": train["tmdb_original_language"].ne("en")}
    print("   " + ", ".join(f"{t} {v[blank].mean():.0%} / {v[~blank].mean():.0%}" for t, v in traits.items()))

    print(f"3. Booking weekend gross, blank vs filled (geometric mean; medians ${train[TARGET][blank].median():,.0f} "
          f"vs ${train[TARGET][~blank].median():,.0f}):")
    cells = {"same year": year.astype(str), "same year and genre": year.astype(str) + "/" + train["genre"]}
    if not name.startswith("budget"):
        cells["same year and known-budget band"] = (year.astype(str) + "/" + band.astype(str)).where(band.notna())
    for label, cell in cells.items():
        rows = cell.notna()
        within = (log_gross - log_gross.groupby(cell[rows]).transform("mean"))[rows]
        print(f"   {label:32} {gap(within, blank[rows]):>7}  ({int((blank & rows).sum()):,} blank movies)")
    if not name.startswith("budget"):
        rows = band.notna()
        within = log_gross - log_gross.groupby(year.astype(str) + "/" + band.astype(str)).transform("mean")
        parts = [f"band {b}: {gap(within[rows & (band == b)], blank[rows & (band == b)])} "
                 f"({int((rows & (band == b) & blank).sum())})" for b in range(BUDGET_BANDS)]
        print("   by known-budget band (0 = smallest): " + ", ".join(parts))

    within_year = log_gross - log_gross.groupby(year).transform("mean")
    groups = {"the blank flag alone": blank.map({True: "blank", False: "filled"}),
              "genre": train["genre"],
              "genre + the blank flag": train["genre"] + blank.map({True: "/blank", False: ""}),
              "known-budget band (blank = own group)": band.fillna(-1).astype(int).astype(str)}
    print("4. Within-year variance of log gross explained: "
          + ", ".join(f"{g} {explained(within_year, v):.1%}" for g, v in groups.items()))


def main() -> int:
    path = dataset_path(IS_SAMPLE_RUN)
    if not path.exists():
        sys.exit(f"{path} not found.")
    df = load_dataset(path)
    train, holdout, _ = holdout_split(df, is_sample=IS_SAMPLE_RUN)
    year = train[WEEK].dt.year
    log_gross = np.log1p(train[TARGET].astype(float))
    known_budget = ~flag(train["budget_missing"])
    budget = train[BUDGET].astype(float).where(known_budget)
    band = budget.groupby(year).transform(lambda b: pd.qcut(b.rank(method="first"), BUDGET_BANDS, labels=False)
                                          if b.notna().sum() >= BUDGET_BANDS else np.nan)
    blanks = {name: rule(train) for name, rule in BLANKS.items()}
    print(f"{len(train):,} training movies, booked {train[WEEK].min():%Y} to {train[WEEK].max():%Y}. "
          f"Sections 2-4 use training outcomes only.")
    for name, rule in BLANKS.items():
        check(name, blanks[name], rule(holdout), train, holdout, blanks, year, log_gross, band)
    return 0


if __name__ == "__main__":
    sys.exit(main())
