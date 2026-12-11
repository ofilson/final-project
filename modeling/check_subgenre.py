"""Check what the box office model learns from subgenre, on the training movies only.

subgenre is box office's top input (permutation importance about 0.63, the next
is about 0.20), and its Unknown share is about 27% in training but 6% in the
holdout. hgb treats Unknown as missing, so part of what it learns may be what a
blank subgenre meant in older data rather than the subgenre itself. This
script shows:

    1. Unknown share by booking year: training, and the holdout's years (input
       shares only, no outcomes), to see whether the latest CV fold already
       looks like the holdout.
    2. What else is blank or different for Unknown-subgenre movies (other The
       Numbers fields, budget, limited openings, distributor).
    3. Size: the booking weekend gross of Unknown vs known subgenre movies,
       within the same year, and within the same year and known-budget band.
       A large gap left after budget means Unknown marks small films beyond
       what the budget says.
    4. How much of subgenre's signal is the Unknown flag alone: the share of
       the (within-year) variance of log booking gross explained by group
       means of genre, subgenre, subgenre known values only, and Unknown vs
       known.

Outcomes (the booking weekend gross) are only read for training movies; the
holdout's are never read (.kiro/steering/holdout.md).

Usage (from the repo root):
    python modeling/check_subgenre.py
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
# -------------------------------------------------------------------------------

TARGET = TARGETS["booking_weekend"]
BUDGET = "inflation_adjusted_production_budget"


def flag(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


def explained(values: pd.Series, groups: pd.Series) -> float:
    """Share of values' variance explained by group means (groups under MIN_GROUP pooled)."""
    counts = groups.map(groups.value_counts())
    groups = groups.where(counts >= MIN_GROUP, "_pooled")
    fitted = values.groupby(groups).transform("mean")
    total = ((values - values.mean()) ** 2).sum()
    return float(1 - ((values - fitted) ** 2).sum() / total) if total > 0 else float("nan")


def main() -> int:
    path = dataset_path(IS_SAMPLE_RUN)
    if not path.exists():
        sys.exit(f"{path} not found.")
    df = load_dataset(path)
    train, holdout, _ = holdout_split(df, is_sample=IS_SAMPLE_RUN)
    unknown = train["subgenre"].eq(UNKNOWN)
    year = train[WEEK].dt.year
    log_gross = np.log1p(train[TARGET].astype(float))
    print(f"{len(train):,} training movies, {int(unknown.sum()):,} ({unknown.mean():.1%}) with subgenre Unknown; "
          f"{train['subgenre'][~unknown].nunique()} known subgenres.")

    heading("1. Unknown share by booking year")
    table = pd.DataFrame({"movies": year.value_counts().sort_index(),
                          "unknown": unknown.groupby(year).mean()})
    hold_year = holdout[WEEK].dt.year
    hold = pd.DataFrame({"movies": hold_year.value_counts().sort_index(),
                         "unknown": holdout["subgenre"].eq(UNKNOWN).groupby(hold_year).mean()})
    for label, part in (("training", table), ("holdout (inputs only)", hold)):
        print(label + ":")
        items = [f"{y}: {row.unknown:5.1%} of {int(row.movies):>3}" for y, row in part.iterrows()]
        for start in range(0, len(items), 5):
            print("  " + "   ".join(items[start:start + 5]))

    heading("2. What else differs for Unknown-subgenre movies (training)")
    traits = {
        "source Unknown": train["source"].eq(UNKNOWN),
        "production_method Unknown": train["production_method"].eq(UNKNOWN),
        "creative_type Unknown": train["creative_type"].eq(UNKNOWN),
        "budget_missing (median-filled)": flag(train["budget_missing"]),
        "opened_limited": flag(train["opened_limited"]),
        "distributor Unknown only": train["distributors"].map(lambda d: list(d) == [UNKNOWN]),
        "original language not English": train["tmdb_original_language"].ne("en"),
    }
    print(f"{'':34} {'Unknown':>8} {'known':>8}")
    for name, values in traits.items():
        print(f"  {name:32} {values[unknown].mean():8.1%} {values[~unknown].mean():8.1%}")

    heading("3. Booking weekend gross, Unknown vs known subgenre (training)")
    print(f"Median gross: Unknown ${train[TARGET][unknown].median():,.0f}, known ${train[TARGET][~unknown].median():,.0f}")
    within_year = log_gross - log_gross.groupby(year).transform("mean")
    gap = within_year[unknown].mean() - within_year[~unknown].mean()
    print(f"Within the same year: Unknown movies gross {np.exp(gap):.2f}x the known ones (geometric mean).")
    known_budget = ~flag(train["budget_missing"])
    budget = train[BUDGET].astype(float).where(known_budget)
    band = budget.groupby(year).transform(lambda b: pd.qcut(b.rank(method="first"), BUDGET_BANDS, labels=False)
                                          if b.notna().sum() >= BUDGET_BANDS else np.nan)
    cell = year.astype(str) + "/" + band.astype(str)
    rows = known_budget & band.notna()
    within_cell = (log_gross - log_gross.groupby(cell).transform("mean"))[rows]
    if (rows & unknown).any():
        gap_budget = within_cell[unknown[rows]].mean() - within_cell[~unknown[rows]].mean()
        print(f"Within the same year and known-budget band ({BUDGET_BANDS} per year, {int(rows.sum()):,} movies with "
              f"a known budget, {int((rows & unknown).sum()):,} of them Unknown): {np.exp(gap_budget):.2f}x.")
    else:
        print("No Unknown-subgenre movie has a known budget.")
    no_budget = ~known_budget
    if (no_budget & unknown).sum() and (no_budget & ~unknown).sum():
        wy = within_year[no_budget]
        gap_nb = wy[unknown[no_budget]].mean() - wy[~unknown[no_budget]].mean()
        print(f"Movies without a known budget ({int(no_budget.sum()):,}), same year: {np.exp(gap_nb):.2f}x.")
    print("By budget band (within year, known budgets; 0 = smallest):")
    for b in range(BUDGET_BANDS):
        in_band = rows & (band == b)
        u, k = within_cell[in_band & unknown], within_cell[in_band & ~unknown]
        if len(u) and len(k):
            print(f"  band {b}: {len(u):>4} Unknown, {len(k):>5} known, Unknown gross {np.exp(u.mean() - k.mean()):.2f}x")

    heading("4. Variance of within-year log gross explained by group means (training)")
    print("(in-sample, groups under MIN_GROUP pooled; budget bands for scale)")
    groups = {
        "Unknown vs known subgenre": unknown.map({True: "Unknown", False: "known"}),
        "genre": train["genre"],
        "subgenre (Unknown its own group)": train["subgenre"],
        "subgenre, known values only": train["subgenre"].where(~unknown),
        "genre + Unknown flag": train["genre"] + unknown.map({True: "/Unknown", False: ""}),
        "known-budget band (blank = own group)": band.fillna(-1).astype(int).astype(str),
    }
    for name, values in groups.items():
        part = values.notna()
        print(f"  {name:40} {explained(within_year[part], values[part]):6.1%}"
              + ("" if part.all() else f"  ({int(part.sum()):,} movies)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
