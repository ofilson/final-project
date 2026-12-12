"""Slice analysis: where the models are strong or weak, compared with the budget baseline.

Uses the same movies, predictions and picks as evaluate.py (pick 1: top predicted
booking weekend gross; pick 2: top predicted critic score of the rest; baseline:
the 2 biggest budgets, assumed budgets last) and breaks the results down by
category.

Movie slices (genre, rating, source, creative type, production method, original
language, franchise, budget band, opened limited, distributor, special release):
    Accuracy      per movie in the slice: box office RMSE and bias on the log
                  scale (bias = mean predicted - actual; +0.69 = predicts about
                  2x too high), critic score RMSE and bias in points (settled
                  movies only).
    Top grosser   the weeks whose top booking weekend gross was a movie of the
                  slice: how often the model (2 picks), the baseline (2 picks),
                  the model's box office pick alone, the biggest budget alone
                  and 2 random movies booked it. Gap = model - baseline with a
                  95% interval (normal approximation over weeks).
                  Picks: how often the model's box office pick was from the
                  slice, and how often that pick was the week's top grosser
                  (precision). Compare picks with weeks: more picks than top
                  weeks means the model over-rates the slice.
    Top critic    the same for the week's top critic score (weeks with no movie
                  still in release), with the model's critic score pick.
    A week counts for a slice when one of its top movies (ties included) is in
    the slice. A movie with several distributors counts for each.

Week slices (booking year, season, holiday, movies in the week): all of
evaluate.py's points for the weeks in the slice: points per week for each side,
the gap, and both goals' hit rates.

Rows with fewer than MIN_WEEKS weeks are marked * (too few to read much into).
Categories with fewer than MIN_MOVIES movies are pooled into "other".
The last section lists the largest gaps and biases of slices that aren't marked.

Which weeks (EVALUATE_ON): "cv" (the default) uses the cross-validation folds'
out-of-fold predictions on the training weekends, like evaluate.py. Use it to
decide what to change in mk3 (.kiro/steering/holdout.md). "holdout" reads the
holdout's outcomes: only once the holdout has been scored, to describe it.

Outputs: modeling/output/slices_<EVALUATE_ON>.csv (not committed), every row of
every table.

Usage (from the repo root), after the same model runs as evaluate.py
(box_office_model.py and critic_score_model.py with the same IS_SAMPLE_RUN and
CV_SPLITS; for "holdout", their saved .joblib models):
    python modeling/slices.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (BUDGET, GOALS, MODEL_NAMES, PICKS, THEATERS, cv_movies, holdout_movies,  # noqa: E402
                      pick, random_hit_chance, settled_weeks)
from features import UNKNOWN, WEEK, calendar_columns, dataset_path, heading, holdout_split, load_dataset  # noqa: E402
from training import OUTPUT_DIR  # noqa: E402

# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: use data/sample_data/sample_final_dataset.csv instead of data/final_dataset.csv
DATASET_PATH = dataset_path(IS_SAMPLE_RUN)
EVALUATE_ON = "cv"  # "cv" to find what to change; "holdout" only to describe the scored holdout
ASSUMED_BUDGETS_IN_BASELINE = False  # as in evaluate.py
MIN_MOVIES = 30  # categories with fewer movies in the pool are pooled into "other"
MIN_WEEKS = 15  # rows with fewer weeks are marked *
TOP_DISTRIBUTORS = 12  # distributors with the most movies get their own row
BUDGET_BANDS = 4  # known budgets are split into this many equal-count bands
SHOW_IN_SUMMARY = 8  # rows per list in the last section
# ------------------------------------------------------------------------------

GROSS, CRITIC = GOALS["box_office"], GOALS["critic_score"]
SEASONS = {1: "Jan-Feb", 2: "Jan-Feb", 3: "Mar-Apr", 4: "Mar-Apr", 5: "May-Jun", 6: "May-Jun",
           7: "Jul-Aug", 8: "Jul-Aug", 9: "Sep-Oct", 10: "Sep-Oct", 11: "Nov-Dec", 12: "Nov-Dec"}
POOL_SIZES = [(3, 4), (5, 6), (7, 8), (9, 99)]
SPECIAL_FLAGS = {"is_anime": "anime", "is_performance": "performance", "is_event": "event",
                 "is_re_release": "re-release"}


def flag(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


# --- Picks --------------------------------------------------------------------

def week_records(movies: pd.DataFrame) -> pd.DataFrame:
    """One row per week with more than PICKS movies: the picks and top movies (as movie
    indexes) and each side's hits, as in evaluate.evaluate_weeks."""
    settled = settled_weeks(movies)
    rows = []
    for date, week in movies.groupby(WEEK, sort=True):
        if len(week) <= PICKS:
            continue
        (box_office_pick,), _ = pick(week, "predicted_box_office", 1)
        (critic_pick,), _ = pick(week.drop(index=box_office_pick), "predicted_critic_score", 1)
        baseline_picks, _ = pick(week, "baseline_rank", PICKS)
        (biggest_budget,), _ = pick(week, "baseline_rank", 1)
        model, baseline = {box_office_pick, critic_pick}, set(baseline_picks)
        counted = date in settled
        top_gross = set(week.index[week[GROSS] == week[GROSS].max()])
        top_critic = set(week.index[week[CRITIC] == week[CRITIC].max()]) if counted else set()
        row = {
            WEEK: date, "movies": len(week), "counted": counted,
            "box_office_pick": box_office_pick, "critic_pick": critic_pick, "baseline_picks": baseline,
            "top_gross": top_gross, "top_critic": top_critic,
            "model_gross_hit": bool(top_gross & model), "baseline_gross_hit": bool(top_gross & baseline),
            "one_pick_model_hit": box_office_pick in top_gross, "one_pick_budget_hit": biggest_budget in top_gross,
            "random_gross": random_hit_chance(len(week), len(top_gross)),
            "random_one_pick": random_hit_chance(len(week), len(top_gross), picks=1),
            "model_critic_hit": bool(top_critic & model), "baseline_critic_hit": bool(top_critic & baseline),
            "critic_pick_hit": critic_pick in top_critic,
            "random_critic": random_hit_chance(len(week), len(top_critic)) if counted else 0.0,
        }
        for side in ("model", "baseline"):
            row[f"{side}_points"] = int(row[f"{side}_gross_hit"]) + int(row[f"{side}_critic_hit"])
        row["random_points"] = row["random_gross"] + row["random_critic"]
        rows.append(row)
    return pd.DataFrame(rows)


def gap(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Mean of a - b over weeks and the half-width of its 95% interval."""
    d = a.astype(float).to_numpy() - b.astype(float).to_numpy()
    if len(d) < 2:
        return (float(d.mean()) if len(d) else np.nan), np.nan
    return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def mean(series: pd.Series) -> float:
    return float(series.astype(float).mean()) if len(series) else np.nan


def pick_row(weeks: pd.DataFrame, members: set) -> dict:
    """Top grosser and top critic numbers of the weeks whose top movie is in members."""
    g = weeks[weeks["top_gross"].map(lambda tops: bool(tops & members))]
    c = weeks[weeks["counted"] & weeks["top_critic"].map(lambda tops: bool(tops & members))]
    box_picks = weeks[weeks["box_office_pick"].isin(members)]
    critic_picks = weeks[weeks["counted"] & weeks["critic_pick"].isin(members)]
    gross_gap, gross_ci = gap(g["model_gross_hit"], g["baseline_gross_hit"])
    critic_gap, critic_ci = gap(c["model_critic_hit"], c["baseline_critic_hit"])
    return {
        "gross_weeks": len(g), "gross_model": mean(g["model_gross_hit"]),
        "gross_baseline": mean(g["baseline_gross_hit"]), "gross_gap": gross_gap, "gross_gap_ci": gross_ci,
        "gross_one_pick_model": mean(g["one_pick_model_hit"]), "gross_one_pick_budget": mean(g["one_pick_budget_hit"]),
        "gross_random": mean(g["random_gross"]),
        "box_office_picks": len(box_picks),
        "box_office_pick_precision": mean(box_picks["one_pick_model_hit"]),
        "baseline_picks": int(weeks["baseline_picks"].map(lambda p: len(p & members)).sum()),
        "critic_weeks": len(c), "critic_model": mean(c["model_critic_hit"]),
        "critic_baseline": mean(c["baseline_critic_hit"]), "critic_gap": critic_gap, "critic_gap_ci": critic_ci,
        "critic_random": mean(c["random_critic"]),
        "critic_picks": len(critic_picks), "critic_pick_precision": mean(critic_picks["critic_pick_hit"]),
    }


def accuracy_row(movies: pd.DataFrame, mask: pd.Series) -> dict:
    part = movies[mask]
    box_error = part["log_predicted_gross"] - part["log_gross"]
    reviewed = part[~part["still_in_release"]]
    critic_error = (reviewed["predicted_critic_score"] - reviewed[CRITIC].astype(float)).dropna()
    return {
        "movies": len(part),
        "box_office_rmse": float(np.sqrt((box_error ** 2).mean())) if len(part) else np.nan,
        "box_office_bias": float(box_error.mean()) if len(part) else np.nan,
        "critic_rmse": float(np.sqrt((critic_error ** 2).mean())) if len(critic_error) else np.nan,
        "critic_bias": float(critic_error.mean()) if len(critic_error) else np.nan,
        "mean_critic_score": float(reviewed[CRITIC].astype(float).mean()) if len(reviewed) else np.nan,
    }


def week_row(weeks: pd.DataFrame) -> dict:
    counted = weeks[weeks["counted"]]
    points_gap, points_ci = gap(weeks["model_points"], weeks["baseline_points"])
    return {
        "weeks": len(weeks), "model_points": mean(weeks["model_points"]),
        "baseline_points": mean(weeks["baseline_points"]), "random_points": mean(weeks["random_points"]),
        "points_gap": points_gap, "points_gap_ci": points_ci,
        "gross_model": mean(weeks["model_gross_hit"]), "gross_baseline": mean(weeks["baseline_gross_hit"]),
        "gross_one_pick_model": mean(weeks["one_pick_model_hit"]),
        "gross_one_pick_budget": mean(weeks["one_pick_budget_hit"]),
        "critic_weeks": len(counted), "critic_model": mean(counted["model_critic_hit"]),
        "critic_baseline": mean(counted["baseline_critic_hit"]),
    }


# --- Slices -------------------------------------------------------------------

def pooled(labels: pd.Series, keep: int | None = None) -> pd.Series:
    """labels: a list of labels per movie. Labels with fewer than MIN_MOVIES movies (or
    beyond the `keep` most common) become "other"."""
    counts = labels.explode().value_counts()
    kept = counts[counts >= MIN_MOVIES]
    if keep is not None:
        kept = kept.head(keep)
    other = f"other (each < {MIN_MOVIES})" if keep is None else "other"
    return labels.map(lambda items: sorted({item if item in kept.index else other for item in items}) or [other])


def single(values: pd.Series) -> pd.Series:
    return pooled(values.fillna(UNKNOWN).astype(str).replace("", UNKNOWN).map(lambda v: [v]))


def budget_bands(movies: pd.DataFrame) -> pd.Series:
    assumed = flag(movies["budget_missing"])
    budget = movies[BUDGET].astype(float)
    labels = pd.Series("assumed (no reported budget)", index=movies.index, dtype=object)
    known = budget[~assumed]
    if len(known) >= BUDGET_BANDS:
        bands, edges = pd.qcut(known, BUDGET_BANDS, retbins=True, duplicates="drop")
        names = [f"band {i + 1}: ${edges[i] / 1e6:,.0f}M-${edges[i + 1] / 1e6:,.0f}M" for i in range(len(edges) - 1)]
        labels[~assumed] = bands.cat.rename_categories(names).astype(str)
    return labels.map(lambda v: [v])


def movie_slices(movies: pd.DataFrame) -> dict[str, pd.Series]:
    special = pd.DataFrame({name: flag(movies[col]) for col, name in SPECIAL_FLAGS.items() if col in movies},
                           index=movies.index)
    special_labels = pd.Series([[name for name in special.columns if special.at[i, name]] or ["regular"]
                                for i in movies.index], index=movies.index, dtype=object)
    return {
        "genre": single(movies["genre"]),
        "rating": single(movies["rating"]),
        "source": single(movies["source"]),
        "creative type": single(movies["creative_type"]),
        "production method": single(movies["production_method"]),
        "original language": pooled(movies["tmdb_original_language"].fillna(UNKNOWN).map(
            lambda v: ["English"] if v == "en" else [f"not English ({v})"])),
        "language (2 groups)": movies["tmdb_original_language"].map(
            lambda v: ["English"] if v == "en" else ["not English"]),
        "franchise": movies["franchise_known"].astype(bool).map(
            lambda v: ["franchise (known before release)"] if v else ["no franchise"]),
        "budget": budget_bands(movies),
        "opening": flag(movies["opened_limited"]).map(
            lambda v: ["opened limited, expanded later"] if v else ["opened wide"]),
        "distributor": pooled(movies["distributors"].map(lambda d: list(d) if isinstance(d, list) and d else [UNKNOWN]),
                              keep=TOP_DISTRIBUTORS),
        "special release": special_labels,
    }


def week_slices(weeks: pd.DataFrame) -> dict[str, pd.Series]:
    dates = pd.to_datetime(weeks[WEEK])
    sizes = weeks["movies"].map(lambda n: next(f"{lo}-{hi}" if hi < 99 else f"{lo}+"
                                               for lo, hi in POOL_SIZES if lo <= n <= hi))
    return {
        "booking year": dates.dt.year.astype(str),
        "season": dates.dt.month.map(SEASONS),
        "holiday": calendar_columns(dates)["holiday"],
        "movies in the week": sizes,
    }


# --- Printing -----------------------------------------------------------------

def pct(v: float) -> str:
    return "-" if pd.isna(v) else f"{v:.0%}"


def signed(v: float, ci: float, percent: bool = True) -> str:
    if pd.isna(v):
        return "-"
    if percent:
        return f"{v * 100:+.0f} ±{ci * 100:.0f}" if not pd.isna(ci) else f"{v * 100:+.0f}"
    return f"{v:+.2f} ±{ci:.2f}" if not pd.isna(ci) else f"{v:+.2f}"


def num(v: float, digits: int = 2, sign: bool = False) -> str:
    return "-" if pd.isna(v) else (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}")


def show(table: pd.DataFrame) -> None:
    print(table.to_string(index=False))


def print_movie_slice(name: str, rows: pd.DataFrame) -> None:
    heading(f"Movies by {name}")
    mark = lambda r, weeks: r["label"] + (" *" if r[weeks] < MIN_WEEKS else "")  # noqa: E731
    print("Accuracy (box office on the log scale, critic score in points; bias = predicted - actual):")
    show(pd.DataFrame({
        name: rows["label"], "movies": rows["movies"],
        "box RMSE": rows["box_office_rmse"].map(num), "box bias": rows["box_office_bias"].map(lambda v: num(v, sign=True)),
        "critic RMSE": rows["critic_rmse"].map(lambda v: num(v, 1)),
        "critic bias": rows["critic_bias"].map(lambda v: num(v, 1, sign=True)),
        "mean critic": rows["mean_critic_score"].map(lambda v: num(v, 1)),
    }))
    print("\nTop grosser from this slice (booked %; gap in points of %; picks = model box office picks from it):")
    show(pd.DataFrame({
        name: rows.apply(lambda r: mark(r, "gross_weeks"), axis=1), "weeks": rows["gross_weeks"],
        "model": rows["gross_model"].map(pct), "baseline": rows["gross_baseline"].map(pct),
        "gap": [signed(v, ci) for v, ci in zip(rows["gross_gap"], rows["gross_gap_ci"])],
        "1 pick": rows["gross_one_pick_model"].map(pct), "1 budget": rows["gross_one_pick_budget"].map(pct),
        "random": rows["gross_random"].map(pct),
        "picks": rows["box_office_picks"], "pick hit": rows["box_office_pick_precision"].map(pct),
        "baseline picks": rows["baseline_picks"],
    }))
    print("\nTop critic score from this slice (picks = model critic score picks from it):")
    show(pd.DataFrame({
        name: rows.apply(lambda r: mark(r, "critic_weeks"), axis=1), "weeks": rows["critic_weeks"],
        "model": rows["critic_model"].map(pct), "baseline": rows["critic_baseline"].map(pct),
        "gap": [signed(v, ci) for v, ci in zip(rows["critic_gap"], rows["critic_gap_ci"])],
        "random": rows["critic_random"].map(pct),
        "picks": rows["critic_picks"], "pick hit": rows["critic_pick_precision"].map(pct),
    }))


def print_week_slice(name: str, rows: pd.DataFrame) -> None:
    heading(f"Weeks by {name}")
    print("Points per week (of up to 2), gap = model - baseline; top gross / critic booked %:")
    show(pd.DataFrame({
        name: rows.apply(lambda r: r["label"] + (" *" if r["weeks"] < MIN_WEEKS else ""), axis=1),
        "weeks": rows["weeks"], "model": rows["model_points"].map(num), "baseline": rows["baseline_points"].map(num),
        "random": rows["random_points"].map(num),
        "gap": [signed(v, ci, percent=False) for v, ci in zip(rows["points_gap"], rows["points_gap_ci"])],
        "gross model": rows["gross_model"].map(pct), "gross base": rows["gross_baseline"].map(pct),
        "1 pick": rows["gross_one_pick_model"].map(pct), "1 budget": rows["gross_one_pick_budget"].map(pct),
        "critic model": rows["critic_model"].map(pct), "critic base": rows["critic_baseline"].map(pct),
    }))


def print_summary(movie_rows: pd.DataFrame, week_rows: pd.DataFrame) -> None:
    heading("Summary: largest differences (rows without *)")
    named = lambda t: t["slice"] + ": " + t["label"]  # noqa: E731
    for goal, label in (("gross", "top grosser"), ("critic", "top critic score")):
        rows = movie_rows[movie_rows[f"{goal}_weeks"] >= MIN_WEEKS].sort_values(f"{goal}_gap")
        for title, part in ((f"Weakest vs baseline, {label}", rows.head(SHOW_IN_SUMMARY)),
                            (f"Strongest vs baseline, {label}", rows.tail(SHOW_IN_SUMMARY)[::-1])):
            print(f"\n{title} (gap in points of %, weeks):")
            for _, r in part.iterrows():
                print(f"  {named(r):55} {signed(r[f'{goal}_gap'], r[f'{goal}_gap_ci']):>10}  "
                      f"model {pct(r[f'{goal}_model']):>4} vs {pct(r[f'{goal}_baseline']):>4}  ({r[f'{goal}_weeks']})")
    enough = movie_rows[movie_rows["movies"] >= MIN_MOVIES]
    for column, label, digits in (("box_office_bias", "box office bias (log; +0.69 = 2x too high)", 2),
                                  ("critic_bias", "critic score bias (points)", 1)):
        print(f"\nLargest {label}:")
        part = enough.reindex(enough[column].abs().sort_values(ascending=False).index).head(SHOW_IN_SUMMARY)
        for _, r in part.iterrows():
            print(f"  {named(r):55} {num(r[column], digits, sign=True):>8}  ({r['movies']} movies)")
    weeks = week_rows[week_rows["weeks"] >= MIN_WEEKS].sort_values("points_gap")
    print("\nWeek slices, smallest and largest points gap per week:")
    for _, r in pd.concat([weeks.head(3), weeks.tail(3)]).drop_duplicates(["slice", "label"]).iterrows():
        print(f"  {named(r):55} {signed(r['points_gap'], r['points_gap_ci'], percent=False):>12}  ({r['weeks']} weeks)")


# --- Main ---------------------------------------------------------------------

def main() -> int:
    if EVALUATE_ON not in ("cv", "holdout"):
        sys.exit(f'EVALUATE_ON must be "cv" or "holdout", not {EVALUATE_ON!r}.')
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = load_dataset(DATASET_PATH)
    train, holdout, cutoff = holdout_split(df, is_sample=IS_SAMPLE_RUN)
    movies = cv_movies(train) if EVALUATE_ON == "cv" else holdout_movies(holdout)
    if movies.empty:
        sys.exit("No movies to evaluate.")

    # as evaluate.main
    movies["theaters_rank"] = pd.to_numeric(movies[THEATERS], errors="coerce").fillna(-1)
    assumed = flag(movies["budget_missing"])
    movies["baseline_rank"] = movies[BUDGET].astype(float)
    if not ASSUMED_BUDGETS_IN_BASELINE:
        movies.loc[assumed, "baseline_rank"] -= movies[BUDGET].max() + 1
    # cv predictions are in dollars, the saved models predict log1p dollars
    predicted = movies["predicted_box_office"].astype(float)
    movies["log_predicted_gross"] = np.log1p(predicted) if EVALUATE_ON == "cv" else predicted
    movies["log_gross"] = np.log1p(movies[GROSS].astype(float))

    heading("Setup")
    print(f"Read {DATASET_PATH}; models {', '.join(MODEL_NAMES.values())}")
    which = (f"cross-validation weeks (booked before {cutoff:%Y-%m-%d}, out-of-fold predictions)"
             if EVALUATE_ON == "cv" else f"holdout weeks (from {cutoff:%Y-%m-%d}); describe only, don't tune on it")
    print(f"Weeks: {which}")
    weeks = week_records(movies)
    if weeks.empty:
        sys.exit("No week has enough releases to compare.")
    print(f"{len(movies):,} movies; {len(weeks)} weeks with more than {PICKS} movies "
          f"({int(weeks['counted'].sum())} with the critic point).")
    overall = pick_row(weeks, set(movies.index))
    print(f"All weeks: top grosser booked model {pct(overall['gross_model'])} vs baseline "
          f"{pct(overall['gross_baseline'])}; top critic score {pct(overall['critic_model'])} vs "
          f"{pct(overall['critic_baseline'])}. Rows marked * have fewer than {MIN_WEEKS} weeks.")

    movie_rows = []
    for name, labels in movie_slices(movies).items():
        rows = []
        for label in sorted(labels.explode().dropna().unique(), key=lambda v: (v.startswith("other"), v)):
            mask = labels.map(lambda items, label=label: label in items)
            rows.append({"slice": name, "label": label, **accuracy_row(movies, mask),
                         **pick_row(weeks, set(movies.index[mask]))})
        rows = pd.DataFrame(rows)
        if name not in ("budget",):
            rows = rows.sort_values("movies", ascending=False, kind="stable")
        print_movie_slice(name, rows)
        movie_rows.append(rows)
    movie_rows = pd.concat(movie_rows, ignore_index=True)

    week_rows = []
    for name, labels in week_slices(weeks).items():
        rows = pd.DataFrame([{"slice": name, "label": label, **week_row(weeks[labels == label])}
                             for label in sorted(labels.dropna().unique())])
        print_week_slice(name, rows)
        week_rows.append(rows)
    week_rows = pd.concat(week_rows, ignore_index=True)

    print_summary(movie_rows, week_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"slices_{EVALUATE_ON}.csv"
    pd.concat([movie_rows.assign(kind="movies"), week_rows.assign(kind="weeks")], ignore_index=True).to_csv(
        path, index=False)
    print(f"\nSaved every row to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
