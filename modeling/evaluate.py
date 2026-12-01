"""Compare the gen 1 models against a budget baseline, week by week on the holdout.

The question: a theater has 2 screens for new releases. Each week it wants to
book the week's top grossing movie and the week's most critically acclaimed
one. How often do the models book them, compared with simply booking the
2 biggest-budget movies?

How it works:
    Weeks      every chart_date (release weekend) in the holdout, the same
               movies box_office_tree.py and critic_score_tree.py were scored
               on. The candidates are the movies released that weekend. Weeks
               with 2 or fewer movies are skipped: both sides book all of
               them.
    Model      pick 1: the movie with the highest predicted box office
               (box_office_tree.joblib).
               pick 2: of the other movies, the one with the highest predicted
               critic score (critic_score_tree.joblib).
    Baseline   the 2 movies with the largest inflation_adjusted_production_budget.
               Budgets filled with a year + genre median (budget_missing)
               count as real ones unless ASSUMED_BUDGETS_IN_BASELINE is False,
               which ranks them below every known budget.
    Ties       equal predictions or budgets keep the dataset's row order. If
               several movies share the week's top actual value, any of them
               counts as the top movie.

Points per week (0 to 2 for each side):
    +1 if one of the 2 picks is the week's top grossing movie
       (inflation_adjusted_domestic_box_office),
    +1 if one of the 2 picks is the week's top critic score (critical_score).
    One movie that is top in both earns both points.

Reported:
    Points        total over all weeks, and how often each goal was hit.
    Random        the expected points of booking 2 movies at random (the floor).
                  The ceiling is 2 points a week.
    Skill         (points - random) / (ceiling - random): 0 = random, 1 = perfect.
    Wins          weeks the model scored more / the same / fewer points.
    Mean gap      model minus baseline points per week, with a bootstrap 95%
                  interval over weeks. If it includes 0, the holdout can't tell
                  the two apart.

Outputs (in OUTPUT_DIR, which is not committed):
    evaluation_weeks.csv  one row per week: each side's picks, the week's top
                          movies and each side's points.

Usage (from the repo root), after running box_office_tree.py and
critic_score_tree.py with the same IS_SAMPLE_RUN setting:
    python modeling/evaluate.py
"""

import sys
from math import comb
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import TARGETS, add_derived, dataset_path, heading, holdout_split, load_dataset  # noqa: E402

# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: use data/sample_data/sample_final_dataset.csv instead of data/final_dataset.csv
DATASET_PATH = dataset_path(IS_SAMPLE_RUN)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
ASSUMED_BUDGETS_IN_BASELINE = True  # False: median-filled budgets rank below every known budget
BOOTSTRAP_SAMPLES = 10_000
RANDOM_STATE = 42
# ------------------------------------------------------------------------------

PICKS = 2  # one per model; the baseline gets the same number
BUDGET = "inflation_adjusted_production_budget"
GOALS = {"box_office": TARGETS["box_office"], "critic_score": TARGETS["critic_score"]}
MODEL_FILES = {"box_office": "box_office_tree.joblib", "critic_score": "critic_score_tree.joblib"}
SIDES = ["model", "baseline"]


def highest(week: pd.DataFrame, column: str):
    """Index of the row with the highest `column`; ties keep row order."""
    return week[column].sort_values(ascending=False, kind="stable").index[0]


def random_hit_chance(movies: int, tops: int) -> float:
    """Chance that PICKS random movies of `movies` include at least one of `tops`."""
    return 1 - comb(movies - tops, PICKS) / comb(movies, PICKS)


def bootstrap_interval(gaps: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of the mean of gaps, resampling weeks."""
    means = rng.choice(gaps, size=(BOOTSTRAP_SAMPLES, len(gaps))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_models() -> dict:
    models = {}
    for goal, filename in MODEL_FILES.items():
        path = OUTPUT_DIR / filename
        if not path.exists():
            sys.exit(f"{path} not found. Run modeling/{filename.replace('.joblib', '.py')} first.")
        models[goal] = joblib.load(path)
    return models


def evaluate_weeks(holdout: pd.DataFrame) -> pd.DataFrame:
    """One row per holdout week with more than PICKS movies."""
    rows = []
    for date, week in holdout.groupby("chart_date", sort=True):
        if len(week) <= PICKS:
            continue
        box_office_pick = highest(week, "predicted_box_office")
        critic_pick = highest(week.drop(index=box_office_pick), "predicted_critic_score")
        budgets = week["baseline_rank"].sort_values(ascending=False, kind="stable")
        picks = {"model": [box_office_pick, critic_pick], "baseline": list(budgets.index[:PICKS])}
        names = week["movie_name"]
        row = {
            "chart_date": date.date(),
            "movies": len(week),
            "model_box_office_pick": names[box_office_pick],
            "model_critic_score_pick": names[critic_pick],
            "baseline_picks": " | ".join(names[picks["baseline"]]),
            "baseline_tie_at_cutoff": bool(budgets.iloc[PICKS - 1] == budgets.iloc[PICKS]),
            "random_points": 0.0,
        }
        for goal, target in GOALS.items():
            tops = set(week.index[week[target] == week[target].max()])
            row[f"top_{goal}"] = " | ".join(names[sorted(tops)])
            row["random_points"] += random_hit_chance(len(week), len(tops))
            for side in SIDES:
                row[f"{side}_{goal}_hit"] = int(bool(tops & set(picks[side])))
        for side in SIDES:
            row[f"{side}_points"] = sum(row[f"{side}_{goal}_hit"] for goal in GOALS)
        rows.append(row)
    return pd.DataFrame(rows)


def report(weeks: pd.DataFrame, rng: np.random.Generator) -> None:
    n = len(weeks)
    ceiling, random = 2 * n, weeks["random_points"].sum()

    heading("3. Points")
    print("1 point a week for booking the top grossing movie, 1 for the top critic score (a movie that is "
          "both earns 2).")
    print(f"\n  {'':10} {'points':>8} {'of':>4} {'top box office':>15} {'top critic':>11} {'skill':>7}")
    for side in SIDES:
        points = weeks[f"{side}_points"].sum()
        print(f"  {side:10} {points:>8} {ceiling:>4} {weeks[f'{side}_box_office_hit'].mean():>15.0%} "
              f"{weeks[f'{side}_critic_score_hit'].mean():>11.0%} {(points - random) / (ceiling - random):>7.2f}")
    print(f"  {'random':10} {random:>8.1f} {ceiling:>4} {'':>15} {'':>11} {0:>7.2f}")
    print("top box office / top critic: share of weeks that side booked the week's top movie.")
    print("skill: (points - random) / (ceiling - random); 0 = random, 1 = both top movies every week.")
    both = weeks["top_box_office"] == weeks["top_critic_score"]
    print(f"In {int(both.sum())} of {n} weeks the top grossing movie was also the top critic score.")

    heading("4. Model vs baseline")
    gaps = (weeks["model_points"] - weeks["baseline_points"]).to_numpy(dtype=float)
    wins, losses = int((gaps > 0).sum()), int((gaps < 0).sum())
    same = weeks.apply(lambda r: {r["model_box_office_pick"], r["model_critic_score_pick"]}
                       == set(r["baseline_picks"].split(" | ")), axis=1)
    low, high = bootstrap_interval(gaps, rng)
    print(f"Week by week: model {wins} won, {n - wins - losses} tied ({int(same.sum())} with the same picks), "
          f"{losses} lost")
    print(f"Mean gap per week (model - baseline): {gaps.mean():+.2f} points, 95% interval {low:+.2f} to {high:+.2f}")
    if low > 0:
        print("  -> the model picks better than the budget baseline.")
    elif high < 0:
        print("  -> the budget baseline picks better than the model.")
    else:
        print("  -> the interval includes 0: the holdout can't tell the two apart.")


def main() -> int:
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    models = load_models()
    df = load_dataset(DATASET_PATH)
    _, holdout, cutoff = holdout_split(df)
    holdout_X = add_derived(holdout)

    holdout["predicted_box_office"] = models["box_office"].predict(holdout_X)  # log scale; only the order matters
    holdout["predicted_critic_score"] = models["critic_score"].predict(holdout_X)
    assumed = holdout["budget_missing"].astype(str).str.lower().eq("true")
    holdout["baseline_rank"] = holdout[BUDGET].astype(float)
    if not ASSUMED_BUDGETS_IN_BASELINE:  # push assumed budgets below the smallest known one
        holdout.loc[assumed, "baseline_rank"] -= holdout[BUDGET].max() + 1

    heading("1. Setup")
    print(f"Read {DATASET_PATH}")
    print(f"Holdout: {len(holdout):,} movies over {holdout['chart_date'].nunique()} weeks, "
          f"{cutoff:%Y-%m-%d} to {holdout['chart_date'].max():%Y-%m-%d}")
    print(f"Models: {', '.join(str(OUTPUT_DIR / f) for f in MODEL_FILES.values())}")
    print("Model picks: the top predicted box office, then the top predicted critic score of the rest.")
    print(f"Baseline picks: the {PICKS} largest {BUDGET} values; "
          + ("median-filled (assumed) budgets count as real ones."
             if ASSUMED_BUDGETS_IN_BASELINE else "median-filled (assumed) budgets rank below every known budget."))
    print(f"{assumed.mean():.0%} of holdout budgets are assumed (budget_missing).")

    weeks = evaluate_weeks(holdout)
    heading("2. Weeks")
    sizes = holdout.groupby("chart_date").size()
    print(f"{len(weeks)} of {len(sizes)} weeks compared; {int((sizes <= PICKS).sum())} skipped with "
          f"{PICKS} or fewer releases (both sides book them all).")
    if weeks.empty:
        sys.exit("No week has enough releases to compare.")
    print(f"Releases per compared week: median {weeks['movies'].median():.0f}, "
          f"range {weeks['movies'].min()} to {weeks['movies'].max()}")
    print(f"{int(weeks['baseline_tie_at_cutoff'].sum())} week(s) had a budget tie for the last baseline pick "
          f"(broken by row order).")

    report(weeks, np.random.default_rng(RANDOM_STATE))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weeks.to_csv(OUTPUT_DIR / "evaluation_weeks.csv", index=False)
    print(f"\nSaved each week's picks and points to {OUTPUT_DIR / 'evaluation_weeks.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
