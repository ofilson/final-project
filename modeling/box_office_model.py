"""Box office model: predicts the booking weekend gross from what is known before release.

Predicts inflation_adjusted_booking_weekend from the features in features.py
(budget, runtime, release date, rating, genre, source, distributors, studio,
...). None of them are only known after release, so the model could help a
theater choose films to book.

Why the booking weekend: it is the gross on the weekend a theater would book
the movie, which is the weekend chart where it was new, or for a movie that
opened in a few theaters and expanded, the first weekend with 200+ theaters
(booking_date). It is this run's gross for re-releases and events as well as
new releases; the domestic total on The Numbers' movie page is likely a
re-release's lifetime total. See FUTURE_ENHANCEMENTS.md.

How it works:
    Model      MODEL: "tree" (gen 1, one decision tree) or "hgb" (gen 2,
               gradient boosting); see training.py.
    Target     log1p(booking weekend gross). It runs from thousands of dollars to
               hundreds of millions, and on raw dollars the model would mostly
               fit the blockbusters. Predictions are turned back into dollars
               for reporting.
    Tuning     a grid search over PARAM_GRIDS[MODEL] with time-ordered
               cross-validation on whole weekends (features.weekend_folds):
               each fold trains on earlier movies and is scored on the next
               block of releases, the same way the model is used. The best
               settings are then refit on all training movies.
    Metric     RMSE of log booking weekend gross (lower is better). It treats being
               off by 2x the same at $1M and at $100M. Also reported: R2 on the
               log scale, MAE in dollars, and the median error factor (half of
               the movies are predicted within this factor, e.g. 1.8 = within
               1.8x). And how well each week's releases are ranked against
               each other (training.week_ranking), which is what a booker's
               picks depend on.
    Holdout    not scored unless SCORE_HOLDOUT is True: compare runs on the
               cross-validation scores, and score the holdout once at the end
               of mk2 (.kiro/steering/holdout.md).

Outputs:
    modeling/output/ (not committed), with <name> = box_office_<MODEL>:
        <name>.joblib              the fitted pipeline (preprocessing + model)
        <name>_cv_results.csv      every grid setting and its fold scores
        <name>_cv_predictions.csv  out-of-fold predictions, for evaluate.py
        <name>_holdout.csv         holdout predictions (SCORE_HOLDOUT only)
    modeling/results/cv_scores.csv (committed): one row per real-data run,
        with RUN_NOTE, so the effect of each change is on record.

Usage (from the repo root), after adjusting the settings below:
    python modeling/box_office_model.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (HOLDOUT_START, TARGETS, WEEK, add_derived, dataset_path, describe_features,  # noqa: E402
                      describe_preprocessor, heading, holdout_split, load_dataset, weekend_folds)
from training import (OUTPUT_DIR, describe_importances, describe_model, describe_weights, last_fold_rmse,  # noqa: E402
                      log_result, out_of_fold, print_week_ranking, report_tuning, save_outputs, tune, week_ranking)

# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: use data/sample_data/sample_final_dataset.csv instead of data/final_dataset.csv
DATASET_PATH = dataset_path(IS_SAMPLE_RUN)
MODEL = "hgb"  # "tree" (gen 1) or "hgb" (gen 2)
# Input columns (features.FEATURE_COLUMNS) to leave out: the multi-hots replaced by track records, then the
# simplification step's drops (FUTURE_ENHANCEMENTS.md).
EXCLUDE_COLUMNS = ["distributors", "companies", "subgenre", "is_re_release", "is_performance", "is_event", "is_anime",
                   "market_log_gross_52w", "market_releases_52w", "cast3_log_gross", "cast3_critic_score",  # keeps the top-5 cast
                   "social_setting", "geographical_setting", "time_period_setting",
                   "comp_releases_prev", "comp_releases_week", "comp_releases_next", "comp_same_genre",
                   "comp_same_rating", "lead_log_gross", "writer_log_gross", "composer_log_gross", "dist_years_active"]
RUN_NOTE = "gen 2: crew and company track records"  # what changed in this run, for modeling/results/cv_scores.csv
SCORE_HOLDOUT = False  # True only for the final run (see .kiro/steering/holdout.md)
# Fit weights (training.sample_weights): half_life_years None = every year counts the same, or e.g. 8
# (a movie 8 years older than the latest one in the fit counts half); covid_weight scales 2020-2021
# (1.0 = off, 0.0 = left out of fitting). Scores are never weighted.
SAMPLE_WEIGHTS = {"half_life_years": 8, "covid_weight": 1.0}  # chosen on CV ("training data: half-life 8y")
CV_SPLITS = 5  # time-ordered folds; keep the same in critic_score_model.py for evaluate.py
RANDOM_STATE = 42
PARAM_GRIDS = {
    "tree": {
        "model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
        "model__min_samples_leaf": [5, 10, 20, 40, 80],
    },
    # Widened twice: around the simplification step's pinned best (0.03, 500, 15, 40, 1.0), then around the
    # first widened grid's best (0.01, 1000, 15, 40, 1.0), which sat on its edges.
    "hgb": {
        "model__learning_rate": [0.005, 0.01, 0.02],
        "model__max_iter": [1000, 2000],
        "model__max_leaf_nodes": [15, 31],
        "model__min_samples_leaf": [20, 40],
        "model__l2_regularization": [0.3, 1.0],
    },
}
TOP_FEATURES = 40  # permutation importances printed (40 shows every input)
# ------------------------------------------------------------------------------

TARGET = TARGETS["booking_weekend"]
NAME = f"box_office_{MODEL}"


def scores(actual: pd.Series, predicted_log: np.ndarray) -> dict[str, float]:
    """Metrics; actual in dollars, predicted_log on the log1p scale."""
    actual_log = np.log1p(actual.to_numpy(dtype=float))
    log_errors = np.abs(actual_log - predicted_log)
    return {
        "rmse_log": float(np.sqrt(mean_squared_error(actual_log, predicted_log))),
        "r2_log": float(r2_score(actual_log, predicted_log)),
        "mae_dollars": float(mean_absolute_error(actual, np.expm1(predicted_log))),
        "median_error_factor": float(np.exp(np.median(log_errors))),
    }


def print_scores(title: str, result: dict[str, float]) -> None:
    print(title)
    print(f"  RMSE (log)           {result['rmse_log']:.3f}")
    print(f"  R2 (log)             {result['r2_log']:.3f}")
    print(f"  MAE                  ${result['mae_dollars']:,.0f}")
    print(f"  Median error factor  {result['median_error_factor']:.2f}x")


def main() -> int:
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = load_dataset(DATASET_PATH, report=True)
    train, holdout, cutoff = holdout_split(df, is_sample=IS_SAMPLE_RUN, report=True)
    train_X, holdout_X = add_derived(train), add_derived(holdout)
    describe_features(train_X, holdout_X)

    heading("4. Tuning")
    grid = PARAM_GRIDS[MODEL]
    print(f"Model: {MODEL}. Target: log1p({TARGET}). Grid search over {grid}")
    print(f"with {CV_SPLITS} time-ordered folds of whole weekends: each trains on earlier movies and is scored "
          f"on the next block.")
    train_y = np.log1p(train[TARGET])
    folds = weekend_folds(train[WEEK], CV_SPLITS)
    print(f"Fit weights: {describe_weights(SAMPLE_WEIGHTS)}.")
    search = tune(MODEL, grid, train_X, train_y, folds, RANDOM_STATE, EXCLUDE_COLUMNS, SAMPLE_WEIGHTS)
    report_tuning(search, folds, train[WEEK], unit=" (log)")
    describe_preprocessor(search.best_estimator_.named_steps["features"])

    heading("6. Out-of-fold predictions")
    oof, fold_models = out_of_fold(search, train_X, train_y, folds)
    cv_scores = scores(train[TARGET].iloc[oof["row"]], oof["predicted"].to_numpy())
    print_scores(f"Every fold's scoring movies ({len(oof):,}), each predicted by the model of its fold:", cv_scores)
    ranking = week_ranking(train[WEEK].iloc[oof["row"]], train[TARGET].iloc[oof["row"]],
                           oof["predicted"].to_numpy())
    print_week_ranking(ranking, "booking weekend")
    describe_model(search.best_estimator_)
    describe_importances(fold_models, train_X, train_y, folds, TOP_FEATURES, RANDOM_STATE)
    save_outputs(NAME, search, train, oof, TARGET, np.expm1(oof["predicted"].to_numpy()).round())

    heading("7. Holdout")
    if SCORE_HOLDOUT:
        model = search.best_estimator_
        predicted_log = model.predict(holdout_X)
        print_scores("Holdout scores:", scores(holdout[TARGET], predicted_log))
        pd.DataFrame({
            "movie_key": holdout["movie_key"],
            "chart_date": holdout["chart_date"].dt.date,
            WEEK: holdout[WEEK].dt.date,
            "actual": holdout[TARGET],
            "predicted": np.expm1(predicted_log).round(),
        }).to_csv(OUTPUT_DIR / f"{NAME}_holdout.csv", index=False)
        print(f"Saved the holdout predictions to {OUTPUT_DIR / f'{NAME}_holdout.csv'}")
    else:
        print("Not scored (SCORE_HOLDOUT = False). Compare runs on the cross-validation scores above.")

    if not IS_SAMPLE_RUN:
        best = search.best_index_
        log_result("cv_scores.csv", {
            "target": "box_office", "column": TARGET, "model": MODEL, "note": RUN_NOTE,
            "holdout_start": HOLDOUT_START, "train_movies": len(train), "folds": CV_SPLITS,
            "cv_rmse": round(-search.cv_results_["mean_test_rmse"][best], 4),
            "cv_rmse_std": round(search.cv_results_["std_test_rmse"][best], 4),
            "cv_rmse_last_fold": round(last_fold_rmse(search, folds), 4), "excluded": "|".join(EXCLUDE_COLUMNS),
            "sample_weights": describe_weights(SAMPLE_WEIGHTS),
            "cv_r2": round(search.cv_results_["mean_test_r2"][best], 4),
            "oof_median_error_factor": round(cv_scores["median_error_factor"], 3),
            "oof_week_spearman": round(ranking["week_spearman"], 3), "oof_week_top1": round(ranking["week_top1"], 3),
            "best_params": search.best_params_, "holdout_scored": SCORE_HOLDOUT,
        })
    return 0


if __name__ == "__main__":
    sys.exit(main())
