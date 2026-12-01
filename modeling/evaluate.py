"""Compare the gen 1 models against a budget baseline, week by week on the holdout.

The question: a theater has PICKS_PER_WEEK screens for new releases. Each week
it books the movies it expects to (1) gross the most and (2) be the most
critically acclaimed. How well do the models pick, compared with simply
booking the biggest-budget movies?

How it works:
    Weeks      every chart_date (release weekend) in the holdout, the same
               movies box_office_tree.py and critic_score_tree.py were scored
               on. The candidates are the movies released that weekend. Weeks
               with PICKS_PER_WEEK or fewer movies are skipped: every strategy
               books all of them.
    Model      the PICKS_PER_WEEK movies with the highest predicted box office
               (box_office_tree.joblib) or predicted critic score
               (critic_score_tree.joblib).
    Baseline   the PICKS_PER_WEEK movies with the largest
               inflation_adjusted_production_budget, the same picks for both
               goals. Budgets filled with a year + genre median
               (budget_missing) count as real ones unless
               ASSUMED_BUDGETS_IN_BASELINE is False, which ranks them below
               every known budget. Equal budgets keep the dataset's row order.
    For scale  Random: the expected result of picking at random (the week's
               average movie). Best: the week's actual top PICKS_PER_WEEK,
               known only in hindsight.

Scores per goal:
    Box office    the total actual box office of the picked movies.
    Critic score  the average actual critical_score of the picked movies.
    Wins          weeks the model's picks beat / tie / lose to the baseline's.
    Mean gap      model minus baseline per week, with a bootstrap 95% interval
                  over weeks. If it includes 0, the holdout can't tell them apart.
    Hits          share of picks that were one of the week's actual top movies.
    Skill         (strategy - random) / (best - random) over all weeks:
                  0 = no better than random, 1 = always the best picks.

Outputs (in OUTPUT_DIR, which is not committed):
    evaluation_weeks.csv  one row per week: movies, each strategy's picks and
                          their actual results.

Usage (from the repo root), after running box_office_tree.py and
critic_score_tree.py with the same IS_SAMPLE_RUN setting:
    python modeling/evaluate.py
"""

import sys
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
PICKS_PER_WEEK = 2  # screens the theater fills with new releases each week
ASSUMED_BUDGETS_IN_BASELINE = True  # False: median-filled budgets rank below every known budget
BOOTSTRAP_SAMPLES = 10_000
RANDOM_STATE = 42
# ------------------------------------------------------------------------------

BUDGET = "inflation_adjusted_production_budget"
# Goal -> (model file, target column, how picks are combined, how values are printed)
GOALS = {
    "box_office": ("box_office_tree.joblib", TARGETS["box_office"], "sum",
                   lambda v: f"{'-' if v < 0 else ''}${abs(v):,.0f}"),
    "critic_score": ("critic_score_tree.joblib", TARGETS["critic_score"], "mean", lambda v: f"{v:.1f}"),
}
STRATEGIES = ["model", "budget", "random", "best"]


def top(week: pd.DataFrame, column: str, k: int) -> pd.DataFrame:
    """The k rows with the highest `column`; ties keep row order."""
    return week.sort_values(column, ascending=False, kind="stable").head(k)


def combine(values: pd.Series, how: str) -> float:
    return float(values.sum() if how == "sum" else values.mean())


def bootstrap_interval(gaps: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of the mean of gaps, resampling weeks."""
    means = rng.choice(gaps, size=(BOOTSTRAP_SAMPLES, len(gaps))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_models() -> dict:
    models = {}
    for goal, (filename, *_) in GOALS.items():
        path = OUTPUT_DIR / filename
        if not path.exists():
            sys.exit(f"{path} not found. Run modeling/{filename.replace('.joblib', '.py')} first.")
        models[goal] = joblib.load(path)
    return models


def evaluate_weeks(holdout: pd.DataFrame) -> pd.DataFrame:
    """One row per holdout week with more than PICKS_PER_WEEK movies."""
    k = PICKS_PER_WEEK
    rows = []
    for date, week in holdout.groupby("chart_date", sort=True):
        if len(week) <= k:
            continue
        budget_picks = top(week, "baseline_rank", k)
        budgets = week["baseline_rank"].sort_values(ascending=False)
        row = {"chart_date": date.date(), "movies": len(week),
               "budget_tie_at_cutoff": bool(budgets.iloc[k - 1] == budgets.iloc[k]),
               "budget_picks": " | ".join(budget_picks["movie_name"])}
        for goal, (_, target, how, _) in GOALS.items():
            model_picks = top(week, f"predicted_{goal}", k)
            best_picks = top(week, target, k)
            row[f"{goal}_model_picks"] = " | ".join(model_picks["movie_name"])
            row[f"{goal}_best_picks"] = " | ".join(best_picks["movie_name"])
            row[f"{goal}_model"] = combine(model_picks[target], how)
            row[f"{goal}_budget"] = combine(budget_picks[target], how)
            row[f"{goal}_best"] = combine(best_picks[target], how)
            row[f"{goal}_random"] = week[target].mean() * (k if how == "sum" else 1)
            best_set = set(best_picks.index)
            row[f"{goal}_model_hits"] = len(best_set & set(model_picks.index))
            row[f"{goal}_budget_hits"] = len(best_set & set(budget_picks.index))
            row[f"{goal}_same_picks"] = set(model_picks.index) == set(budget_picks.index)
        rows.append(row)
    return pd.DataFrame(rows)


def report(weeks: pd.DataFrame, rng: np.random.Generator) -> None:
    k = PICKS_PER_WEEK
    for number, (goal, (_, target, how, fmt)) in enumerate(GOALS.items(), start=4):
        heading(f"{number}. {goal.replace('_', ' ').title()} picks")
        combined = "total" if how == "sum" else "average"
        print(f"Score: the {combined} actual {target} of the {k} movies picked each week.")
        totals = {s: weeks[f"{goal}_{s}"].sum() for s in STRATEGIES}
        random, best = totals["random"], totals["best"]
        per_week = "summed over weeks" if how == "sum" else "averaged over weeks"
        print(f"\n  {'strategy':10} {'score (' + per_week + ')':>32} {'hits':>8} {'skill':>7}")
        for strategy in STRATEGIES:
            value = totals[strategy] if how == "sum" else weeks[f"{goal}_{strategy}"].mean()
            skill = (totals[strategy] - random) / (best - random) if best != random else float("nan")
            hits = (f"{weeks[f'{goal}_{strategy}_hits'].sum() / (k * len(weeks)):.0%}"
                    if f"{goal}_{strategy}_hits" in weeks else "")
            print(f"  {strategy:10} {fmt(value):>32} {hits:>8} {skill:>7.2f}")

        gaps = (weeks[f"{goal}_model"] - weeks[f"{goal}_budget"]).to_numpy()
        same = weeks[f"{goal}_same_picks"]
        wins, losses = int((gaps > 0).sum()), int((gaps < 0).sum())
        low, high = bootstrap_interval(gaps, rng)
        print(f"\nModel vs budget, week by week: {wins} won, {len(gaps) - wins - losses} tied "
              f"({int(same.sum())} with the same picks), {losses} lost")
        print(f"Mean gap per week (model - budget): {fmt(gaps.mean())}, "
              f"95% interval {fmt(low)} to {fmt(high)}")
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

    holdout["predicted_box_office"] = np.expm1(models["box_office"].predict(holdout_X))
    holdout["predicted_critic_score"] = models["critic_score"].predict(holdout_X)
    assumed = holdout["budget_missing"].astype(str).str.lower().eq("true")
    # Known budgets first when assumed ones don't count: push assumed ones below the smallest budget.
    holdout["baseline_rank"] = holdout[BUDGET].astype(float)
    if not ASSUMED_BUDGETS_IN_BASELINE:
        holdout.loc[assumed, "baseline_rank"] -= holdout[BUDGET].max() + 1

    heading("1. Setup")
    print(f"Read {DATASET_PATH}")
    print(f"Holdout: {len(holdout):,} movies over {holdout['chart_date'].nunique()} weeks, "
          f"{cutoff:%Y-%m-%d} to {holdout['chart_date'].max():%Y-%m-%d}")
    print(f"Models: {', '.join(str(OUTPUT_DIR / GOALS[g][0]) for g in GOALS)}")
    print(f"The theater books {PICKS_PER_WEEK} new releases a week.")
    print(f"Baseline: the {PICKS_PER_WEEK} largest {BUDGET} values; "
          + ("median-filled (assumed) budgets count as real ones."
             if ASSUMED_BUDGETS_IN_BASELINE else "median-filled (assumed) budgets rank below every known budget."))
    print(f"{assumed.mean():.0%} of holdout budgets are assumed (budget_missing).")

    weeks = evaluate_weeks(holdout)
    heading("2. Weeks")
    sizes = holdout.groupby("chart_date").size()
    print(f"{len(weeks)} of {len(sizes)} weeks compared; {int((sizes <= PICKS_PER_WEEK).sum())} skipped with "
          f"{PICKS_PER_WEEK} or fewer releases (every strategy books them all).")
    print(f"Releases per compared week: median {weeks['movies'].median():.0f}, "
          f"range {weeks['movies'].min()} to {weeks['movies'].max()}")
    if weeks.empty:
        sys.exit("No week has enough releases to compare.")
    print(f"{int(weeks['budget_tie_at_cutoff'].sum())} week(s) had a budget tie at the last baseline pick "
          f"(broken by row order).")

    heading("3. How to read the tables")
    print("model / budget  the two strategies being compared.")
    print("random          expected result of picking at random (the floor).")
    print("best            the week's actual top movies, known only in hindsight (the ceiling).")
    print("hits            share of picks that were one of the week's actual top movies.")
    print("skill           (strategy - random) / (best - random): 0 = random, 1 = perfect.")

    report(weeks, np.random.default_rng(RANDOM_STATE))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weeks.to_csv(OUTPUT_DIR / "evaluation_weeks.csv", index=False)
    print(f"\nSaved each week's picks and results to {OUTPUT_DIR / 'evaluation_weeks.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
