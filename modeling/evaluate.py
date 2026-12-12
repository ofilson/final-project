"""Compare the models against a budget baseline, week by week.

The question: a theater has 2 screens for new releases. Each week it wants to
book the week's biggest opener and the week's most critically acclaimed one.
How often do the models book them, compared with simply booking the 2
biggest-budget movies?

Which weeks (EVALUATE_ON):
    "cv"       the default while building mk2. The training weekends that the
               cross-validation folds scored, using the out-of-fold predictions
               box_office_model.py and critic_score_model.py saved: every movie
               is predicted by a model trained only on earlier weekends. Use
               this to compare changes.
    "holdout"  the final run only (.kiro/steering/holdout.md): the holdout
               weekends, using the saved models fitted on all training movies.
    The candidates are the movies booked that weekend (booking_date: their first
    weekend, or the weekend an expansion reached 200+ theaters). Weeks with 2 or
    fewer movies are skipped: both sides book all of them.

How it works:
    Model      pick 1: the movie with the highest predicted booking weekend
               gross (BOX_OFFICE_MODEL).
               pick 2: of the other movies, the one with the highest predicted
               critic score (CRITIC_SCORE_MODEL).
    Baseline   the 2 movies with the largest inflation_adjusted_production_budget.
               Budgets filled with a year + genre median (budget_missing)
               rank below every known budget, as a booker would treat a film
               with no reported budget as small. Set
               ASSUMED_BUDGETS_IN_BASELINE to True to count them as real ones.
    Ties       when movies have equal predictions (a decision tree gives every
               movie in a leaf the same value) or equal budgets (assumed
               budgets often match), the one with more booking_theaters is
               picked, for both sides: a booker choosing between two equal
               options would take the wider release. Only if the theater
               counts match too does the dataset's row order decide. If
               several movies share the week's top actual value, any of them
               counts as the top movie.

Points per week (0 to 2 for each side):
    +1 if one of the 2 picks is the week's top booking weekend gross
       (inflation_adjusted_booking_weekend),
    +1 if one of the 2 picks is the week's top critic score (critical_score).
       Only in weeks where no movie is still in release (still_in_release):
       until then a movie's critic scores may change, so the top one isn't
       known yet. Those weeks are worth 1 point. All cv weeks are out of
       release; only the last weeks of the holdout are affected.
    One movie that is top in both earns both points.

Reported:
    Points        total over all weeks, and how often each goal was hit.
    Random        the expected points of booking 2 movies at random (the floor),
                  and per goal the expected share of weeks 2 random movies
                  include the top one (random_top_gross, random_top_critic;
                  one_pick_random for a single random movie).
                  The ceiling is 2 points a week.
    Mean points   points / weeks for each side (*_mean_points).
    Skill         (points - random) / (ceiling - random): 0 = random, 1 = perfect.
    Wins          weeks the model scored more / the same / fewer points.
    Mean gap      model minus baseline points per week, with a bootstrap 95%
                  interval over weeks. If it includes 0, these weeks can't tell
                  the two apart.
    One pick      booking weekend only, one movie each: the model's box office
                  pick vs the single biggest budget. In the points table the
                  baseline gets two shots at the top opener (both its picks
                  are big movies), the model mostly one.

Check, weeks without expansions:
    A movie that opened in a few theaters and expanded later is in the pool of
    the weekend it reached 200 theaters, which is only known afterwards, so the
    weeks are slightly easier than a booker's real choice. This helps neither
    side (the baseline sees the same pool), and the last section repeats the
    comparison with only the movies whose first chart weekend is their booking
    weekend (booking_date = chart_date), which has no such hindsight. If the
    gap between model and baseline is about the same, the hindsight doesn't matter.

Outputs:
    modeling/output/evaluation_weeks_<EVALUATE_ON>.csv (not committed): one row
        per week: each side's picks, the week's top movies and each side's points.
    modeling/results/weekly_picks.csv (committed): one row per real-data run.

Usage (from the repo root), after running box_office_model.py and
critic_score_model.py with the same IS_SAMPLE_RUN, CV_SPLITS and the MODEL
values set below:
    python modeling/evaluate.py
"""

import sys
from math import comb
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (HOLDOUT_START, TARGETS, WEEK, add_derived, dataset_path, heading,  # noqa: E402
                      holdout_split, load_dataset)
from training import OUTPUT_DIR, log_result  # noqa: E402

# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: use data/sample_data/sample_final_dataset.csv instead of data/final_dataset.csv
DATASET_PATH = dataset_path(IS_SAMPLE_RUN)
EVALUATE_ON = "cv"  # "cv" while building; "holdout" only for the final run
BOX_OFFICE_MODEL = "hgb"  # MODEL used in box_office_model.py
CRITIC_SCORE_MODEL = "hgb"  # MODEL used in critic_score_model.py
RUN_NOTE = "mk2 final: holdout"  # what changed in this run, for modeling/results/weekly_picks.csv
ASSUMED_BUDGETS_IN_BASELINE = False  # True: median-filled budgets count as real ones; False: they rank last
BOOTSTRAP_SAMPLES = 10_000
RANDOM_STATE = 42
# ------------------------------------------------------------------------------

PICKS = 2  # one per model; the baseline gets the same number
BUDGET = "inflation_adjusted_production_budget"
THEATERS = "booking_theaters"
GOALS = {"box_office": TARGETS["booking_weekend"], "critic_score": TARGETS["critic_score"]}
GOAL_LABELS = {"box_office": "top booking weekend", "critic_score": "top critic score"}
MODEL_NAMES = {"box_office": f"box_office_{BOX_OFFICE_MODEL}", "critic_score": f"critic_score_{CRITIC_SCORE_MODEL}"}
SCRIPTS = {"box_office": "box_office_model.py", "critic_score": "critic_score_model.py"}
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


def needed(path: Path, goal: str) -> Path:
    if not path.exists():
        setting = "BOX_OFFICE_MODEL" if goal == "box_office" else "CRITIC_SCORE_MODEL"
        model = BOX_OFFICE_MODEL if goal == "box_office" else CRITIC_SCORE_MODEL
        found = sorted(p.name for p in OUTPUT_DIR.glob(f"{goal}_*_cv_predictions.csv"))
        sys.exit(f"{path} not found. Either run modeling/{SCRIPTS[goal]} with MODEL = {model!r}, or set "
                 f"{setting} at the top of this script to the model you ran "
                 f"(found: {', '.join(found) or 'none'}).")
    return path


def cv_movies(train: pd.DataFrame) -> pd.DataFrame:
    """The training movies both models predicted out of fold, with their predictions."""
    movies = train.assign(chart_date_text=train["chart_date"].dt.strftime("%Y-%m-%d"))
    keys = ["movie_key", "chart_date_text"]
    for goal, name in MODEL_NAMES.items():
        predictions = pd.read_csv(needed(OUTPUT_DIR / f"{name}_cv_predictions.csv", goal), dtype={"chart_date": str})
        predictions = predictions.rename(columns={"chart_date": "chart_date_text", "predicted": f"predicted_{goal}",
                                                  "fold": f"fold_{goal}"})
        movies = movies.merge(predictions[[*keys, f"fold_{goal}", f"predicted_{goal}"]], on=keys, how="left")
    both = movies["predicted_box_office"].notna() & movies["predicted_critic_score"].notna()
    either = movies["predicted_box_office"].notna() | movies["predicted_critic_score"].notna()
    if (either & ~both).any() or (both & (movies["fold_box_office"] != movies["fold_critic_score"])).any():
        sys.exit("The two models' out-of-fold predictions cover different movies or folds. Rerun both scripts "
                 "with the same IS_SAMPLE_RUN and CV_SPLITS on the current final_dataset.csv.")
    return movies[both].drop(columns="chart_date_text").reset_index(drop=True)


def holdout_movies(holdout: pd.DataFrame) -> pd.DataFrame:
    holdout = holdout.copy()
    holdout_X = add_derived(holdout)
    for goal, name in MODEL_NAMES.items():
        model = joblib.load(needed(OUTPUT_DIR / f"{name}.joblib", goal))
        holdout[f"predicted_{goal}"] = model.predict(holdout_X)  # only the order within a week matters
    return holdout


def evaluate_weeks(movies: pd.DataFrame) -> pd.DataFrame:
    """One row per week with more than PICKS movies."""
    rows = []
    settled = settled_weeks(movies)
    for date, week in movies.groupby(WEEK, sort=True):
        if len(week) <= PICKS:
            continue
        (box_office_pick,), box_office_how = pick(week, "predicted_box_office", 1)
        (critic_pick,), critic_how = pick(week.drop(index=box_office_pick), "predicted_critic_score", 1)
        baseline_picks, baseline_how = pick(week, "baseline_rank", PICKS)
        (biggest_budget,), _ = pick(week, "baseline_rank", 1)
        picks = {"model": [box_office_pick, critic_pick], "baseline": baseline_picks}
        names = week["movie_name"]
        row = {
            WEEK: date.date(),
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
            "critic_score_counted": date in settled,
        }
        for goal, target in GOALS.items():
            if goal == "critic_score" and not row["critic_score_counted"]:
                row["top_critic_score"] = ""
                row["random_critic_score_hit"] = 0.0
                for side in SIDES:
                    row[f"{side}_critic_score_hit"] = 0
                continue
            tops = set(week.index[week[target] == week[target].max()])
            row[f"top_{goal}"] = " | ".join(names[sorted(tops)])
            row[f"random_{goal}_hit"] = random_hit_chance(len(week), len(tops))
            row["random_points"] += row[f"random_{goal}_hit"]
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


def settled_weeks(movies: pd.DataFrame) -> set:
    """Weeks where no movie is still in release: the critic score goal counts there."""
    return set(movies.groupby(WEEK)["still_in_release"].any().loc[lambda s: ~s].index)


def report(weeks: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Print the comparison; return the numbers for the results log."""
    n = len(weeks)
    counted = weeks["critic_score_counted"]
    ceiling, random = n + int(counted.sum()), weeks["random_points"].sum()
    random_gross = weeks["random_box_office_hit"].mean()
    random_critic = weeks.loc[counted, "random_critic_score_hit"].mean() if counted.any() else float("nan")
    summary = {"weeks": n, "critic_weeks": int(counted.sum()), "random_points": round(random, 1),
               "random_mean_points": round(random / n, 3), "random_top_gross": round(random_gross, 3),
               "random_top_critic": round(random_critic, 3)}

    heading("3. Points")
    print("1 point a week for booking the top booking weekend gross, 1 for the top critic score (a movie that is "
          "both earns 2).")
    if not counted.all():
        print(f"The critic score point is left out of {int((~counted).sum())} week(s) with a movie still in release "
              f"(its scores may change), so the ceiling is {ceiling}, not {2 * n}.")
    print(f"\n  {'':10} {'points':>8} {'of':>4} {'top gross':>12} {'top critic':>11} {'skill':>7}")
    for side in SIDES:
        points = weeks[f"{side}_points"].sum()
        skill = (points - random) / (ceiling - random)
        summary.update({f"{side}_points": int(points), f"{side}_mean_points": round(points / n, 3),
                        f"{side}_skill": round(skill, 3),
                        f"{side}_top_gross": round(weeks[f"{side}_box_office_hit"].mean(), 3),
                        f"{side}_top_critic": round(weeks.loc[counted, f"{side}_critic_score_hit"].mean(), 3)})
        critic = f"{weeks.loc[counted, f'{side}_critic_score_hit'].mean():>11.0%}" if counted.any() else f"{'-':>11}"
        print(f"  {side:10} {points:>8} {ceiling:>4} {weeks[f'{side}_box_office_hit'].mean():>12.0%} "
              f"{critic} {skill:>7.2f}")
    critic = f"{random_critic:>11.0%}" if counted.any() else f"{'-':>11}"
    print(f"  {'random':10} {random:>8.1f} {ceiling:>4} {random_gross:>12.0%} {critic} {0:>7.2f}")
    print("top gross / top critic: share of weeks that side booked the week's top movie (random: the expected share")
    print(f"for {PICKS} movies drawn at random).")
    print(f"Mean points per week: model {summary['model_points'] / n:.2f}, baseline "
          f"{summary['baseline_points'] / n:.2f}, random {random / n:.2f}.")
    print("skill: (points - random) / (ceiling - random); 0 = random, 1 = both top movies every week.")
    both = counted & (weeks["top_box_office"] == weeks["top_critic_score"])
    print(f"In {int(both.sum())} of {int(counted.sum())} weeks the top booking weekend was also the top critic score.")

    heading("4. Model vs baseline")
    gaps = (weeks["model_points"] - weeks["baseline_points"]).to_numpy(dtype=float)
    wins, losses = int((gaps > 0).sum()), int((gaps < 0).sum())
    same = weeks["same_picks"]
    low, high = bootstrap_interval(gaps, rng)
    summary.update({"wins": wins, "ties": n - wins - losses, "losses": losses, "mean_gap": round(gaps.mean(), 3),
                    "gap_low": round(low, 3), "gap_high": round(high, 3)})
    print(f"Week by week: model {wins} won, {n - wins - losses} tied ({int(same.sum())} with the same picks), "
          f"{losses} lost")
    print(f"Mean gap per week (model - baseline): {gaps.mean():+.2f} points, 95% interval {low:+.2f} to {high:+.2f}")
    if low > 0:
        print("  -> the model picks better than the budget baseline.")
    elif high < 0:
        print("  -> the budget baseline picks better than the model.")
    else:
        print("  -> the interval includes 0: these weeks can't tell the two apart.")

    heading("5. One pick, booking weekend only")
    print("The baseline's two picks are both big movies, so it gets two shots at the top opener; the model aims")
    print("one pick at it. Here each side books a single movie: the model's box office pick vs the biggest budget.")
    model_hits, budget_hits = weeks["one_pick_model_hit"], weeks["one_pick_budget_hit"]
    summary.update({"one_pick_model": round(model_hits.mean(), 3), "one_pick_budget": round(budget_hits.mean(), 3),
                    "one_pick_random": round(weeks["one_pick_random"].mean(), 3)})
    print(f"\n  {'':16} {'top movie booked':>18}")
    print(f"  {'model':16} {model_hits.mean():>18.0%}")
    print(f"  {'biggest budget':16} {budget_hits.mean():>18.0%}")
    print(f"  {'random':16} {weeks['one_pick_random'].mean():>18.0%}")
    print(f"Same movie picked: {int(weeks['one_pick_same'].sum())} of {n} weeks. "
          f"Only the model hit: {int((model_hits > budget_hits).sum())}; "
          f"only the biggest budget hit: {int((model_hits < budget_hits).sum())}.")
    return summary


def pool_row(weeks: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Skill and gap numbers of one set of weeks (as in report())."""
    counted = weeks["critic_score_counted"]
    ceiling, random = len(weeks) + int(counted.sum()), weeks["random_points"].sum()
    gaps = (weeks["model_points"] - weeks["baseline_points"]).to_numpy(dtype=float)
    low, high = bootstrap_interval(gaps, rng)
    return {
        "weeks": len(weeks),
        "model_skill": (weeks["model_points"].sum() - random) / (ceiling - random),
        "baseline_skill": (weeks["baseline_points"].sum() - random) / (ceiling - random),
        "mean_gap": gaps.mean(), "gap_low": low, "gap_high": high,
        "one_pick_model": weeks["one_pick_model_hit"].mean(), "one_pick_budget": weeks["one_pick_budget_hit"].mean(),
        "one_pick_random": weeks["one_pick_random"].mean(),
    }


def check_expansions(movies: pd.DataFrame, weeks: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Print the comparison for all weeks and for weeks of movies without an expansion; return the
    second one's numbers for the results log."""
    heading("6. Check: weeks without expansions")
    direct = movies[movies[WEEK] == movies["chart_date"]]
    print(f"Pool without movies that expanded after their first weekend: {len(direct):,} of {len(movies):,} movies "
          f"({len(movies) - len(direct):,} left out).")
    direct_weeks = evaluate_weeks(direct)
    if direct_weeks.empty:
        print("No week has enough releases to compare.")
        return {}
    rows = {"all movies": pool_row(weeks, rng), "no expansions": pool_row(direct_weeks, rng)}
    print(f"\n  {'':14} {'weeks':>6} {'model skill':>12} {'baseline skill':>15} {'mean gap (95% interval)':>27} "
          f"{'one pick: model / budget':>26}")
    for label, row in rows.items():
        print(f"  {label:14} {row['weeks']:>6} {row['model_skill']:>12.2f} {row['baseline_skill']:>15.2f} "
              f"{row['mean_gap']:>+12.2f} ({row['gap_low']:+.2f} to {row['gap_high']:+.2f})"
              f"{row['one_pick_model']:>13.0%} / {row['one_pick_budget']:.0%}")
    return {f"no_expansion_{key}": round(value, 3) for key, value in rows["no expansions"].items()}


def main() -> int:
    if EVALUATE_ON not in ("cv", "holdout"):
        sys.exit(f'EVALUATE_ON must be "cv" or "holdout", not {EVALUATE_ON!r}.')
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = load_dataset(DATASET_PATH)
    if THEATERS not in df.columns:
        sys.exit(f"{DATASET_PATH.name} has no {THEATERS} column. Re-run data/prep/make_final_dataset.py.")
    train, holdout, cutoff = holdout_split(df, is_sample=IS_SAMPLE_RUN)
    movies = cv_movies(train) if EVALUATE_ON == "cv" else holdout_movies(holdout)
    if movies.empty:
        sys.exit("No movies to evaluate.")

    movies["theaters_rank"] = pd.to_numeric(movies[THEATERS], errors="coerce").fillna(-1)  # missing: last
    assumed = movies["budget_missing"].astype(str).str.lower().eq("true")
    movies["baseline_rank"] = movies[BUDGET].astype(float)
    if not ASSUMED_BUDGETS_IN_BASELINE:  # push assumed budgets below the smallest known one
        movies.loc[assumed, "baseline_rank"] -= movies[BUDGET].max() + 1

    heading("1. Setup")
    print(f"Read {DATASET_PATH}")
    if EVALUATE_ON == "cv":
        print(f"Weeks: the cross-validation folds' scoring weekends (booked before {cutoff:%Y-%m-%d}), "
              f"each movie predicted by a model trained on earlier weekends only.")
        source = ", ".join(str(OUTPUT_DIR / f"{name}_cv_predictions.csv") for name in MODEL_NAMES.values())
    else:
        print(f"Weeks: the holdout, from {cutoff:%Y-%m-%d}. This is the final run (.kiro/steering/holdout.md).")
        source = ", ".join(str(OUTPUT_DIR / f"{name}.joblib") for name in MODEL_NAMES.values())
    print(f"{len(movies):,} movies over {movies[WEEK].nunique()} weeks, "
          f"{movies[WEEK].min():%Y-%m-%d} to {movies[WEEK].max():%Y-%m-%d}")
    print(f"Predictions: {source}")
    print("Model picks: the top predicted booking weekend gross, then the top predicted critic score of the rest.")
    print(f"Baseline picks: the {PICKS} largest {BUDGET} values; "
          + ("median-filled (assumed) budgets count as real ones."
             if ASSUMED_BUDGETS_IN_BASELINE else "median-filled (assumed) budgets rank below every known budget."))
    print(f"{assumed.mean():.0%} of these budgets are assumed (budget_missing).")
    print(f"Ties (equal predictions or budgets): more {THEATERS} wins, then row order. "
          f"{int(movies[THEATERS].isna().sum())} movie(s) have no theater count (ranked last).")

    weeks = evaluate_weeks(movies)
    heading("2. Weeks")
    sizes = movies.groupby(WEEK).size()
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

    rng = np.random.default_rng(RANDOM_STATE)
    summary = report(weeks, rng)
    summary.update(check_expansions(movies, weeks, rng))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weeks_path = OUTPUT_DIR / f"evaluation_weeks_{EVALUATE_ON}.csv"
    weeks.to_csv(weeks_path, index=False)
    print(f"\nSaved each week's picks and points to {weeks_path}")
    if not IS_SAMPLE_RUN:
        log_result("weekly_picks.csv", {
            "evaluated_on": EVALUATE_ON, "box_office_model": BOX_OFFICE_MODEL,
            "critic_score_model": CRITIC_SCORE_MODEL, "note": RUN_NOTE, "holdout_start": HOLDOUT_START,
            "assumed_budgets_in_baseline": ASSUMED_BUDGETS_IN_BASELINE, **summary,
        })
    return 0


if __name__ == "__main__":
    sys.exit(main())
