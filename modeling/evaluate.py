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
               rank below every known budget, as a booker would treat a film
               with no reported budget as small. Set
               ASSUMED_BUDGETS_IN_BASELINE to True to count them as real ones.
    Ties       when movies have equal predictions (a decision tree gives every
               movie in a leaf the same value) or equal budgets (assumed
               budgets often match), the one with more opening_theaters is
               picked, for both sides: a booker choosing between two equal
               options would take the wider release. Only if the theater
               counts match too does the dataset's row order decide. If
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
    One pick      box office only, one movie each: the model's box office pick
                  vs the single biggest budget. In the points table the
                  baseline gets two shots at the top grosser (both its picks
                  are big movies), the model mostly one.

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
ASSUMED_BUDGETS_IN_BASELINE = False  # True: median-filled budgets count as real ones; False: they rank last
BOOTSTRAP_SAMPLES = 10_000
RANDOM_STATE = 42
# ------------------------------------------------------------------------------

PICKS = 2  # one per model; the baseline gets the same number
BUDGET = "inflation_adjusted_production_budget"
THEATERS = "opening_theaters"
GOALS = {"box_office": TARGETS["box_office"], "critic_score": TARGETS["critic_score"]}
MODEL_FILES = {"box_office": "box_office_tree.joblib", "critic_score": "critic_score_tree.joblib"}
SIDES = ["model", "baseline"]


def pick(candidates: pd.DataFrame, column: str, n: int) -> tuple[list, str]:
    """(indexes of the n rows with the highest `column`, how the last pick was
    decided). Ties go to more theaters, then row order. How: "clear",
    "theaters" (tied on `column`, theaters decided) or "row order"."""
    order = candidates.sort_values([column, "theaters_rank"], ascending=False, kind="stable")
    chosen = list(order.index[:n])
    if len(order) <= n:
        return chosen, "clear"
    last, runner_up = order.iloc[n - 1], order.iloc[n]
    if last[column] != runner_up[column]:
        return chosen, "clear"
    return chosen, "row order" if last["theaters_rank"] == runner_up["theaters_rank"] else "theaters"


def random_hit_chance(movies: int, tops: int, picks: int = PICKS) -> float:
    """Chance that `picks` random movies of `movies` include at least one of `tops`."""
    return 1 - comb(movies - tops, picks) / comb(movies, picks)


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
        (box_office_pick,), box_office_how = pick(week, "predicted_box_office", 1)
        (critic_pick,), critic_how = pick(week.drop(index=box_office_pick), "predicted_critic_score", 1)
        baseline_picks, baseline_how = pick(week, "baseline_rank", PICKS)
        (biggest_budget,), _ = pick(week, "baseline_rank", 1)
        picks = {"model": [box_office_pick, critic_pick], "baseline": baseline_picks}
        names = week["movie_name"]
        row = {
            "chart_date": date.date(),
            "movies": len(week),
            "model_box_office_pick": names[box_office_pick],
            "model_critic_score_pick": names[critic_pick],
            "baseline_picks": " | ".join(names[baseline_picks]),
            "model_box_office_decided_by": box_office_how,
            "model_critic_score_decided_by": critic_how,
            "baseline_decided_by": baseline_how,
            "same_picks": set(picks["model"]) == set(baseline_picks),
            "one_pick_same": box_office_pick == biggest_budget,
            "random_points": 0.0,
        }
        for goal, target in GOALS.items():
            tops = set(week.index[week[target] == week[target].max()])
            row[f"top_{goal}"] = " | ".join(names[sorted(tops)])
            row["random_points"] += random_hit_chance(len(week), len(tops))
            for side in SIDES:
                row[f"{side}_{goal}_hit"] = int(bool(tops & set(picks[side])))
            if goal == "box_office":
                row["one_pick_model_hit"] = int(box_office_pick in tops)
                row["one_pick_budget_hit"] = int(biggest_budget in tops)
                row["one_pick_random"] = random_hit_chance(len(week), len(tops), picks=1)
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
    same = weeks["same_picks"]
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

    heading("5. One pick, box office only")
    print("The baseline's two picks are both big movies, so it gets two shots at the top grosser; the model aims")
    print("one pick at it. Here each side books a single movie: the model's box office pick vs the biggest budget.")
    model_hits, budget_hits = weeks["one_pick_model_hit"], weeks["one_pick_budget_hit"]
    print(f"\n  {'':16} {'top grosser booked':>19}")
    print(f"  {'model':16} {model_hits.mean():>19.0%}")
    print(f"  {'biggest budget':16} {budget_hits.mean():>19.0%}")
    print(f"  {'random':16} {weeks['one_pick_random'].mean():>19.0%}")
    print(f"Same movie picked: {int(weeks['one_pick_same'].sum())} of {n} weeks. "
          f"Only the model hit: {int((model_hits > budget_hits).sum())}; "
          f"only the biggest budget hit: {int((model_hits < budget_hits).sum())}.")


def main() -> int:
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    models = load_models()
    df = load_dataset(DATASET_PATH)
    if THEATERS not in df.columns:
        sys.exit(f"{DATASET_PATH.name} has no {THEATERS} column. Re-run data/prep/make_final_dataset.py.")
    _, holdout, cutoff = holdout_split(df)
    holdout_X = add_derived(holdout)

    holdout["predicted_box_office"] = models["box_office"].predict(holdout_X)  # log scale; only the order matters
    holdout["predicted_critic_score"] = models["critic_score"].predict(holdout_X)
    holdout["theaters_rank"] = pd.to_numeric(holdout[THEATERS], errors="coerce").fillna(-1)  # missing: last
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
    print(f"Ties (equal predictions or budgets): more {THEATERS} wins, then row order. "
          f"{int(holdout[THEATERS].isna().sum())} holdout movie(s) have no theater count (ranked last).")

    weeks = evaluate_weeks(holdout)
    heading("2. Weeks")
    sizes = holdout.groupby("chart_date").size()
    print(f"{len(weeks)} of {len(sizes)} weeks compared; {int((sizes <= PICKS).sum())} skipped with "
          f"{PICKS} or fewer releases (both sides book them all).")
    if weeks.empty:
        sys.exit("No week has enough releases to compare.")
    print(f"Releases per compared week: median {weeks['movies'].median():.0f}, "
          f"range {weeks['movies'].min()} to {weeks['movies'].max()}")
    print("\nWeeks where a pick was a tie (decided by theaters / still tied, so decided by row order):")
    for label, column in (("model box office pick", "model_box_office_decided_by"),
                          ("model critic score pick", "model_critic_score_decided_by"),
                          ("baseline (last pick)", "baseline_decided_by")):
        how = weeks[column]
        print(f"  {label:24} {int((how == 'theaters').sum()):>4} / {int((how == 'row order').sum())}")

    report(weeks, np.random.default_rng(RANDOM_STATE))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weeks.to_csv(OUTPUT_DIR / "evaluation_weeks.csv", index=False)
    print(f"\nSaved each week's picks and points to {OUTPUT_DIR / 'evaluation_weeks.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
