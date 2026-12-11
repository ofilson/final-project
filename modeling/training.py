"""Shared model building, tuning and reporting for the modeling scripts.

box_office_model.py and critic_score_model.py each choose a MODEL and a target;
this module builds the pipeline, tunes it with weekend_folds cross-validation and
reports what the model learned. Nothing here looks at the holdout.

Models (MODELS):
    tree  gen 1: one DecisionTreeRegressor on one-hot categories.
    hgb   gen 2: HistGradientBoostingRegressor with native categories (one
          integer-code column per category, Unknown missing). It also handles
          missing numbers itself.

Steps:
    make_pipeline          preprocessing (features.make_preprocessor) + the model.
    tune                   GridSearchCV over the script's grid, on weekend_folds.
    out_of_fold            the best settings refit on each fold's training part
                           and used to predict its scoring part. These are the
                           predictions evaluate.py scores when EVALUATE_ON = "cv",
                           and the last fold's model gives the importances.
    week_ranking           how well the out-of-fold predictions rank each week's
                           (booking_date) releases against each other, which is what
                           evaluate.py's picks depend on (RMSE averages over
                           all movies, most of them small).
    describe_importances   permutation importance on the last fold's scoring
                           part: how much the CV score drops when one input
                           column is shuffled. Works the same for every model,
                           and is in input columns (genre, not genre=Horror).
    log_result             append a row to modeling/results/cv_scores.csv.
"""

import csv
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from features import WEEK, describe_folds, make_preprocessor, native_category_positions, used_columns

RESULTS_DIR = Path(__file__).resolve().parent / "results"  # committed: the record of every real run
OUTPUT_DIR = Path(__file__).resolve().parent / "output"  # not committed: models and predictions
IMPORTANCE_REPEATS = 5  # shuffles per column in describe_importances
MIN_WEEK_MOVIES = 3  # week_ranking skips smaller weeks, as evaluate.py does (it books 2)
GRID_VERBOSE = 0  # GridSearchCV's verbose; add_to_registry.py sets 2 to count finished fits for its progress bar


def _tree(random_state: int, exclude=()):
    return DecisionTreeRegressor(random_state=random_state)


def _hgb(random_state: int, exclude=()):
    return HistGradientBoostingRegressor(categorical_features=native_category_positions(exclude) or None,
                                         early_stopping=False, random_state=random_state)


# name -> (estimator factory, whether it takes native categories)
MODELS = {
    "tree": (_tree, False),
    "hgb": (_hgb, True),
}


def make_pipeline(model: str, random_state: int, exclude=()) -> Pipeline:
    if model not in MODELS:
        raise SystemExit(f"MODEL must be one of {', '.join(MODELS)}, not {model!r}.")
    estimator, native = MODELS[model]
    return Pipeline([("features", make_preprocessor(native_categories=native, exclude=exclude)),
                     ("model", estimator(random_state, exclude))])


def tune(model: str, grid: dict, X: pd.DataFrame, y: pd.Series, folds: list, random_state: int,
         exclude=()) -> GridSearchCV:
    """Grid search over grid (keys "model__<setting>") on the given folds, refit
    on all of X with the lowest mean RMSE. Columns in exclude aren't used."""
    search = GridSearchCV(
        make_pipeline(model, random_state, exclude),
        grid,
        cv=folds,
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
        refit="rmse",
        n_jobs=-1,
        verbose=GRID_VERBOSE,
    )
    search.fit(X, y)
    return search


def out_of_fold(search: GridSearchCV, X: pd.DataFrame, y: pd.Series, folds: list) -> tuple[pd.DataFrame, Pipeline]:
    """(one row per movie in a fold's scoring part: fold and prediction, the
    model fitted on the last fold's training part)."""
    parts, model = [], None
    for i, (fit_rows, score_rows) in enumerate(folds):
        model = clone(search.best_estimator_).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        parts.append(pd.DataFrame({"row": score_rows, "fold": i + 1, "predicted": model.predict(X.iloc[score_rows])}))
    return pd.concat(parts, ignore_index=True), model


def week_ranking(dates: pd.Series, actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Ranking within each week of MIN_WEEK_MOVIES+ releases:
        week_spearman  mean over weeks of the rank correlation between predicted
                       and actual (1 = the week's order exactly right, 0 = no
                       better than chance). A week where every prediction is
                       equal (a tree leaf) counts as 0; a week where every
                       actual value is equal is skipped.
        week_top1      share of weeks where the top prediction is the week's top
                       movie. When predictions tie for the top, each tied movie
                       counts as a share of the pick.
        weeks          the weeks counted for week_top1."""
    weeks = pd.DataFrame({"week": np.asarray(dates), "actual": np.asarray(actual, dtype=float),
                          "predicted": np.asarray(predicted, dtype=float)})
    correlations, top_hits = [], []
    for _, week in weeks.groupby("week"):
        if len(week) < MIN_WEEK_MOVIES:
            continue
        tops = week["actual"] == week["actual"].max()
        picked = week["predicted"] == week["predicted"].max()
        top_hits.append((tops & picked).sum() / picked.sum())
        if week["actual"].nunique() < 2:
            continue
        if week["predicted"].nunique() < 2:
            correlations.append(0.0)
            continue
        correlations.append(week["actual"].rank().corr(week["predicted"].rank()))
    return {
        "week_spearman": float(np.mean(correlations)) if correlations else float("nan"),
        "week_top1": float(np.mean(top_hits)) if top_hits else float("nan"),
        "weeks": len(top_hits),
    }


def print_week_ranking(result: dict[str, float], what: str) -> None:
    print(f"Ranking within each week ({result['weeks']:,} weeks with {MIN_WEEK_MOVIES}+ releases):")
    print(f"  Rank correlation     {result['week_spearman']:.3f} (1 = each week's order exactly right, 0 = chance)")
    print(f"  Top pick right       {result['week_top1']:.1%} of weeks (the top prediction was the week's top {what})")


def describe_model(model: Pipeline) -> None:
    estimator = model.named_steps["model"]
    if isinstance(estimator, DecisionTreeRegressor):
        print(f"Tree: depth {estimator.get_depth()}, {estimator.get_n_leaves()} leaves")
    elif isinstance(estimator, HistGradientBoostingRegressor):
        print(f"Gradient boosting: {estimator.n_iter_} trees of up to {estimator.max_leaf_nodes} leaves, "
              f"learning rate {estimator.learning_rate}")


def describe_importances(last_fold_model: Pipeline, X: pd.DataFrame, y: pd.Series, folds: list,
                         top: int, random_state: int) -> None:
    """Permutation importance of each input column on the last fold's scoring part."""
    score_rows = folds[-1][1]
    X = X[used_columns(last_fold_model.named_steps["features"])]  # excluded columns aren't shuffled
    result = permutation_importance(last_fold_model, X.iloc[score_rows], y.iloc[score_rows],
                                    scoring="neg_root_mean_squared_error", n_repeats=IMPORTANCE_REPEATS,
                                    random_state=random_state, n_jobs=1)
    importances = pd.DataFrame({"mean": result.importances_mean, "std": result.importances_std}, index=X.columns)
    importances = importances.sort_values("mean", ascending=False)
    print(f"Permutation importance on fold {len(folds)}'s {len(score_rows):,} scoring movies (RMSE increase when "
          f"the column is shuffled, mean ± std of {IMPORTANCE_REPEATS} shuffles; near 0 or below = not used):")
    for name, row in importances.head(top).iterrows():
        print(f"  {name:38} {row['mean']:+.4f} ± {row['std']:.4f}")


def last_fold_rmse(search: GridSearchCV, folds: list) -> float:
    """RMSE of the best settings on the last (most recent) fold."""
    return float(-search.cv_results_[f"split{len(folds) - 1}_test_rmse"][search.best_index_])


def report_tuning(search: GridSearchCV, folds: list, dates: pd.Series, unit: str = "") -> None:
    best, results = search.best_index_, search.cv_results_
    print(f"\nBest settings: {search.best_params_}")
    print(f"Cross-validation: RMSE{unit} {-results['mean_test_rmse'][best]:.3f} "
          f"± {results['std_test_rmse'][best]:.3f}, R2{unit} {results['mean_test_r2'][best]:.3f}")
    print("Best settings, scored on each fold:")
    describe_folds(folds, dates, [f"RMSE{unit} {-results[f'split{i}_test_rmse'][best]:.3f}" for i in range(len(folds))])


def save_outputs(name: str, search: GridSearchCV, train: pd.DataFrame, oof: pd.DataFrame, target: str,
                 predicted: np.ndarray) -> None:
    """Save the fitted model, the grid results and the out-of-fold predictions
    (predicted in the target's own units) to OUTPUT_DIR."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, OUTPUT_DIR / f"{name}.joblib")
    pd.DataFrame(search.cv_results_).drop(columns="params").to_csv(OUTPUT_DIR / f"{name}_cv_results.csv",
                                                                     index=False)
    rows = train.iloc[oof["row"]]
    pd.DataFrame({
        "movie_key": rows["movie_key"].to_numpy(),
        "chart_date": rows["chart_date"].dt.date.to_numpy(),
        WEEK: rows[WEEK].dt.date.to_numpy(),
        "fold": oof["fold"].to_numpy(),
        "actual": rows[target].to_numpy(),
        "predicted": predicted,
    }).to_csv(OUTPUT_DIR / f"{name}_cv_predictions.csv", index=False)
    print(f"\nSaved the model, the grid results and the out-of-fold predictions to {OUTPUT_DIR}")


def log_result(filename: str, row: dict) -> None:
    """Append row (with the time first) to RESULTS_DIR/filename, adding any new
    columns to the header."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    row = {"run_at": datetime.now().strftime("%Y-%m-%d %H:%M"), **row}
    existing = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()
    table = pd.concat([existing, pd.DataFrame([{k: str(v) for k, v in row.items()}])], ignore_index=True)
    table.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"Added this run to {path}")
