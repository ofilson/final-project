"""Confidence thresholds for model recommendations to a theater booker.

The models are regressors, so they give no probability. A booker-facing tool can
use how clearly the model's pick leads the week instead:

    Box office   margin = predicted gross of the model's pick / the next highest
                 prediction that week (1.0 = a tie, 2.0 = predicted to make twice
                 as much as the runner-up).
    Critic score margin = predicted critic score of the model's critic pick minus
                 the next highest among the remaining movies (points), and the
                 pick's predicted level itself.

The picks are evaluate.py's (pick 1: top predicted gross; pick 2: top predicted
critic score of the rest), on the same weeks (more than PICKS movies; the critic
goal only in weeks with no movie still in release).

Sections, chosen on the cross-validation weeks (out-of-fold predictions):
    1. Calibration    hit rate by margin bin (equal-count bins): does a larger
                      margin mean a more reliable pick?
    2. Threshold curve for each candidate margin, the weeks at or above it:
                      coverage (share of weeks with a recommendation), how often
                      the pick was the week's top movie, in the top 3, and
                      what the budget baseline and a random pick got on the
                      same weeks. "Disagree" columns: the weeks where the
                      pick differs from the baseline's, where a recommendation
                      tells the booker something new.
    3. Critic level   hit rate by the critic pick's predicted score, and, per
                      movie, how often a predicted score at or above a level
                      was well reviewed (actual >= WELL_REVIEWED).
    4. Tiers          the smallest margin whose weeks reach each TIER_TARGETS
                      hit rate (high, medium; the rest is low), with at least
                      MIN_WEEKS weeks.
    5. Holdout check  (CHECK_ON_HOLDOUT) the same tiers and levels on the
                      holdout, without refitting the thresholds. Margins are
                      relative within a week, so they should carry over better
                      than absolute levels (the critic model overpredicts the
                      holdout by about 5 points, FUTURE_ENHANCEMENTS.md).

Choose thresholds on CV; the holdout only checks them (.kiro/steering/holdout.md).

Outputs: modeling/output/thresholds_weeks_<cv|holdout>.csv (not committed): one
row per week with both picks, their margins and hits.

Usage (from the repo root), after the model runs evaluate.py needs (for
CHECK_ON_HOLDOUT, also their saved .joblib models):
    python modeling/thresholds.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (BUDGET, GOALS, PICKS, THEATERS, cv_movies, holdout_movies, pick,  # noqa: E402
                      random_hit_chance, settled_weeks)
from features import WEEK, dataset_path, heading, holdout_split, load_dataset  # noqa: E402
from training import OUTPUT_DIR  # noqa: E402

# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: use data/sample_data/sample_final_dataset.csv instead of data/final_dataset.csv
DATASET_PATH = dataset_path(IS_SAMPLE_RUN)
CHECK_ON_HOLDOUT = False  # True: also apply the CV thresholds to the holdout (only once it has been scored)
ASSUMED_BUDGETS_IN_BASELINE = False  # as in evaluate.py
BOX_OFFICE_MARGINS = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0]  # pick's predicted gross / runner-up's
CRITIC_MARGINS = [0, 2, 5, 10, 15, 20, 30]  # pick's predicted critic score - runner-up's, in points
CRITIC_LEVELS = [0, 40, 50, 60, 70, 80, 90]  # predicted critic score
WELL_REVIEWED = 70  # an actual critical_score at or above this counts as well reviewed
TIER_TARGETS = {"box_office": (0.85, 0.70), "critic_score": (0.70, 0.55)}  # hit rate for (high, medium)
BINS = 5  # calibration bins (equal numbers of weeks)
MIN_WEEKS = 30  # a tier needs at least this many CV weeks
# ------------------------------------------------------------------------------

GROSS, CRITIC = GOALS["box_office"], GOALS["critic_score"]
LABELS = {"box_office": "box office", "critic_score": "critic score"}


def flag(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


def prepare(movies: pd.DataFrame, on: str) -> pd.DataFrame:
    """The ranks evaluate.main adds, and the box office prediction on the log scale."""
    movies = movies.copy()
    movies["theaters_rank"] = pd.to_numeric(movies[THEATERS], errors="coerce").fillna(-1)
    movies["baseline_rank"] = movies[BUDGET].astype(float)
    if not ASSUMED_BUDGETS_IN_BASELINE:
        movies.loc[flag(movies["budget_missing"]), "baseline_rank"] -= movies[BUDGET].max() + 1
    predicted = movies["predicted_box_office"].astype(float)
    # cv predictions are in dollars, the saved models predict log1p dollars
    movies["log_predicted_gross"] = np.log1p(predicted) if on == "cv" else predicted
    return movies


def actual_rank(week: pd.DataFrame, column: str, movie) -> int:
    """1 = the week's top (ties share the best rank)."""
    return int((week[column].astype(float) > float(week.at[movie, column])).sum()) + 1


def week_table(movies: pd.DataFrame) -> pd.DataFrame:
    """One row per week with more than PICKS movies: both picks, their margins and hits."""
    settled = settled_weeks(movies)
    rows = []
    for date, week in movies.groupby(WEEK, sort=True):
        n = len(week)
        if n <= PICKS:
            continue
        (box, box_next), _ = pick(week, "log_predicted_gross", 2)
        rest = week.drop(index=box)
        (critic, critic_next), _ = pick(rest, "predicted_critic_score", 2)
        baseline, _ = pick(week, "baseline_rank", PICKS)
        biggest = baseline[0]
        top_gross = set(week.index[week[GROSS] == week[GROSS].max()])
        counted = date in settled
        row = {
            WEEK: date.date(), "movies": n, "counted": counted,
            "box_office_pick": week.at[box, "movie_name"],
            "box_office_margin": float(np.exp(week.at[box, "log_predicted_gross"]
                                              - week.at[box_next, "log_predicted_gross"])),
            "box_office_hit": box in top_gross,
            "box_office_top3": actual_rank(week, GROSS, box) <= 3,
            "box_office_budget_hit": biggest in top_gross,
            "box_office_agrees": box == biggest,
            "box_office_random": random_hit_chance(n, len(top_gross), picks=1),
            "critic_pick": week.at[critic, "movie_name"],
            "critic_level": float(week.at[critic, "predicted_critic_score"]),
            "critic_margin": float(week.at[critic, "predicted_critic_score"]
                                   - week.at[critic_next, "predicted_critic_score"]),
            "critic_actual": float(week.at[critic, CRITIC]) if counted else np.nan,
            "critic_hit": np.nan, "critic_top3": np.nan, "critic_baseline_hit": np.nan,
            "critic_agrees": False, "critic_random": np.nan,
        }
        if counted:
            top_critic = set(week.index[week[CRITIC] == week[CRITIC].max()])
            row.update({
                "critic_hit": critic in top_critic,
                "critic_top3": actual_rank(week, CRITIC, critic) <= 3,
                "critic_baseline_hit": bool(top_critic & set(baseline)),
                "critic_agrees": critic in baseline,
                "critic_random": random_hit_chance(n, len(top_critic), picks=1),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def goal_weeks(table: pd.DataFrame, goal: str) -> pd.DataFrame:
    """The weeks a goal is scored on, with generic column names."""
    prefix = "box_office" if goal == "box_office" else "critic"
    part = table if goal == "box_office" else table[table["counted"]]
    baseline = "box_office_budget_hit" if goal == "box_office" else "critic_baseline_hit"
    return pd.DataFrame({
        "margin": part[f"{prefix}_margin"], "hit": part[f"{prefix}_hit"].astype(float),
        "top3": part[f"{prefix}_top3"].astype(float), "baseline": part[baseline].astype(float),
        "agrees": part[f"{prefix}_agrees"].astype(bool), "random": part[f"{prefix}_random"].astype(float),
    })


def summary(part: pd.DataFrame, total: int) -> dict:
    disagree = part[~part["agrees"]]
    return {
        "weeks": len(part), "coverage": len(part) / total if total else np.nan,
        "hit": part["hit"].mean(), "top3": part["top3"].mean(), "baseline": part["baseline"].mean(),
        "random": part["random"].mean(), "disagree_weeks": len(disagree),
        "disagree_hit": disagree["hit"].mean(), "disagree_baseline": disagree["baseline"].mean(),
    }


def pct(v: float) -> str:
    return "-" if pd.isna(v) else f"{v:.0%}"


def margin_text(goal: str, v: float) -> str:
    return f"{v:.2f}x" if goal == "box_office" else f"{v:+.1f} pts"


def print_rows(rows: list[dict], first: str) -> None:
    table = pd.DataFrame([{
        first: r["label"], "weeks": r["weeks"], "coverage": pct(r["coverage"]), "hit": pct(r["hit"]),
        "top 3": pct(r["top3"]), "baseline": pct(r["baseline"]), "random": pct(r["random"]),
        "disagree wks": r["disagree_weeks"], "hit (disagree)": pct(r["disagree_hit"]),
        "baseline (disagree)": pct(r["disagree_baseline"]),
    } for r in rows])
    print(table.to_string(index=False))


def calibration(goal: str, weeks: pd.DataFrame) -> None:
    print(f"\n{LABELS[goal].capitalize()} pick, by margin ({BINS} equal-count bins):")
    bins = pd.qcut(weeks["margin"].rank(method="first"), BINS, labels=False)
    rows = []
    for b in range(BINS):
        part = weeks[bins == b]
        rows.append({"label": f"{margin_text(goal, part['margin'].min())} to {margin_text(goal, part['margin'].max())}",
                     **summary(part, len(weeks))})
    print_rows(rows, "margin")


def curve(goal: str, weeks: pd.DataFrame, margins: list[float]) -> None:
    print(f"\n{LABELS[goal].capitalize()} pick, weeks with a margin at or above the threshold "
          f"(baseline: {'the biggest budget' if goal == 'box_office' else 'its 2 picks'}; "
          f"random: 1 movie):")
    print_rows([{"label": f">= {margin_text(goal, m)}", **summary(weeks[weeks["margin"] >= m], len(weeks))}
                for m in margins], "margin")


def find_tiers(goal: str, weeks: pd.DataFrame) -> tuple[float, float]:
    """(high, medium) thresholds: the smallest margin whose weeks at or above it reach
    each TIER_TARGETS hit rate with at least MIN_WEEKS weeks (inf if none does)."""
    candidates = np.unique(np.quantile(weeks["margin"], np.linspace(0, 1, 101)))
    found = []
    for target in TIER_TARGETS[goal]:
        ok = [m for m in candidates
              if (weeks["margin"] >= m).sum() >= MIN_WEEKS and weeks.loc[weeks["margin"] >= m, "hit"].mean() >= target]
        found.append(float(min(ok)) if ok else np.inf)
    high, medium = found
    return high, min(medium, high)


def tier_rows(goal: str, weeks: pd.DataFrame, high: float, medium: float) -> list[dict]:
    tiers = [("high", weeks["margin"] >= high), ("medium", (weeks["margin"] >= medium) & (weeks["margin"] < high)),
             ("low", weeks["margin"] < medium)]
    return [{"label": name, **summary(weeks[mask], len(weeks))} for name, mask in tiers]


def print_tiers(goal: str, weeks: pd.DataFrame, high: float, medium: float, where: str) -> list[dict]:
    targets = TIER_TARGETS[goal]
    for name, value, target in (("high", high, targets[0]), ("medium", medium, targets[1])):
        if np.isinf(value):
            print(f"\nNo {LABELS[goal]} margin reaches the {name} target ({target:.0%}) with {MIN_WEEKS}+ weeks.")
    print(f"\n{LABELS[goal].capitalize()} ({where}): high = margin >= {margin_text(goal, high)} "
          f"(target {targets[0]:.0%}), medium = {margin_text(goal, medium)} to {margin_text(goal, high)} "
          f"(target {targets[1]:.0%}), low = below.")
    rows = tier_rows(goal, weeks, high, medium)
    print_rows(rows, "tier")
    return rows


def critic_levels(table: pd.DataFrame, movies: pd.DataFrame, where: str) -> None:
    counted = table[table["counted"]]
    print(f"\nCritic pick by its predicted score ({where}; weeks at or above each level):")
    rows = []
    for level in CRITIC_LEVELS:
        part = counted[counted["critic_level"] >= level]
        rows.append({"level": f">= {level}", "weeks": len(part), "coverage": pct(len(part) / len(counted)),
                     "hit": pct(part["critic_hit"].astype(float).mean()),
                     "mean actual": f"{part['critic_actual'].mean():.1f}" if len(part) else "-",
                     f"actual >= {WELL_REVIEWED}": pct((part["critic_actual"] >= WELL_REVIEWED).mean())
                     if len(part) else "-"})
    print(pd.DataFrame(rows).to_string(index=False))

    settled = movies[~movies["still_in_release"]]
    predicted, actual = settled["predicted_critic_score"].astype(float), settled[CRITIC].astype(float)
    good = actual >= WELL_REVIEWED
    print(f"\nEvery settled movie ({where}, {len(settled):,}): predicted at or above a level -> well reviewed "
          f"(actual >= {WELL_REVIEWED}; {good.mean():.0%} of movies are):")
    rows = []
    for level in CRITIC_LEVELS:
        flagged = predicted >= level
        rows.append({"level": f">= {level}", "movies": int(flagged.sum()), "share": pct(flagged.mean()),
                     "precision": pct(good[flagged].mean()) if flagged.any() else "-",
                     "recall": pct(flagged[good].mean()) if good.any() else "-",
                     "unreviewed (0)": pct((actual[flagged] == 0).mean()) if flagged.any() else "-"})
    print(pd.DataFrame(rows).to_string(index=False))


def load(on: str, df: pd.DataFrame) -> pd.DataFrame:
    train, holdout, _ = holdout_split(df, is_sample=IS_SAMPLE_RUN)
    movies = cv_movies(train) if on == "cv" else holdout_movies(holdout)
    if movies.empty:
        sys.exit(f"No {on} movies to evaluate.")
    return prepare(movies, on)


def main() -> int:
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = load_dataset(DATASET_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cv = load("cv", df)
    table = week_table(cv)
    if table.empty:
        sys.exit("No week has enough releases to compare.")
    table.to_csv(OUTPUT_DIR / "thresholds_weeks_cv.csv", index=False)
    heading("Setup")
    print(f"Read {DATASET_PATH}. CV: {len(cv):,} movies, {len(table)} weeks "
          f"({int(table['counted'].sum())} with the critic goal).")
    print("hit: the pick was the week's top movie. disagree: weeks where the pick isn't one the baseline books.")

    weeks = {goal: goal_weeks(table, goal) for goal in GOALS}
    heading("1. Calibration (CV)")
    for goal in GOALS:
        calibration(goal, weeks[goal])
    heading("2. Threshold curve (CV)")
    curve("box_office", weeks["box_office"], BOX_OFFICE_MARGINS)
    curve("critic_score", weeks["critic_score"], CRITIC_MARGINS)
    heading("3. Critic score level (CV)")
    critic_levels(table, cv, "CV")
    heading("4. Suggested tiers (chosen on CV)")
    tiers = {goal: find_tiers(goal, weeks[goal]) for goal in GOALS}
    for goal in GOALS:
        print_tiers(goal, weeks[goal], *tiers[goal], "CV")

    if CHECK_ON_HOLDOUT:
        heading("5. Holdout check (thresholds from CV, not refitted)")
        holdout = load("holdout", df)
        holdout_table = week_table(holdout)
        holdout_table.to_csv(OUTPUT_DIR / "thresholds_weeks_holdout.csv", index=False)
        print(f"Holdout: {len(holdout):,} movies, {len(holdout_table)} weeks "
              f"({int(holdout_table['counted'].sum())} with the critic goal).")
        for goal in GOALS:
            goal_part = goal_weeks(holdout_table, goal)
            if goal_part.empty:
                print(f"\n{LABELS[goal].capitalize()} (holdout): no weeks to score.")
                continue
            print_tiers(goal, goal_part, *tiers[goal], "holdout")
        if holdout_table["counted"].any():
            critic_levels(holdout_table, holdout, "holdout")
    print(f"\nSaved each week's picks and margins to {OUTPUT_DIR}/thresholds_weeks_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
