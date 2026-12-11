"""Critic score model: predicts critical_score from what is known before release.

Predicts critical_score (the average percentile rank of imdb_rating,
metascore and rotten_tomatoes, using whichever a movie has; 75 = better
reviewed than about 75% of films; see data/prep/make_final_dataset.py) from
the same features as the box office model (features.py). The three scores
themselves, and critical_score_count, are not inputs.

How it works:
    Model      MODEL: "tree" (gen 1, one decision tree) or "hgb" (gen 2,
               gradient boosting); see training.py.
    Target     critical_score as is (0-100). It is already a rank, so no
               transform is needed, and errors are in percentile points.
               Movies critics didn't review (no Metascore or Rotten
               Tomatoes) have 0, so the model learns to rank them last.
    Tuning     a grid search over PARAM_GRIDS[MODEL] with time-ordered
               cross-validation on whole weekends (features.weekend_folds),
               as in box_office_model.py.
    Metric     RMSE in points (lower is better). Also reported: MAE and R2, the
               share of movies predicted within WITHIN_POINTS points, and the
               mean error (predicted - actual; positive means it predicts too
               high on average). And how well each week's releases are
               ranked against each other (training.week_ranking).
    Holdout    not scored unless SCORE_HOLDOUT is True (.kiro/steering/holdout.md).
               Movies still in release are left out of the holdout scores:
               their critic scores may still change.

Outputs: as in box_office_model.py, with <name> = critic_score_<MODEL>.

Usage (from the repo root), after adjusting the settings below:
    python modeling/critic_score_model.py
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
                   "market_log_gross_52w", "market_releases_52w", "cast_log_gross", "cast3_critic_score",  # uses the top-3 cast
                   "comp_releases_prev", "comp_releases_week", "comp_releases_next", "comp_prev_top_budget",
                   "comp_budget_rank", "comp_same_genre", "comp_same_rating",
                   *[f"{p}_critic_score" for p in ["lead", "cast", "director", "writer", "producer", "composer",
                                                   "cinematographer", "editor"]],
                   "school_status", "holiday", "release_year", "franchise_entries", "is_franchise",
                   "geographical_setting", "time_period_setting", "composer_log_gross", "franchise_log_gross"]
RUN_NOTE = "gen 2: crew and company track records"  # what changed in this run, for modeling/results/cv_scores.csv
SCORE_HOLDOUT = False  # True only for the final run (see .kiro/steering/holdout.md)
# Fit weights (training.sample_weights): half_life_years None = every year counts the same, or e.g. 8
# (a movie 8 years older than the latest one in the fit counts half); covid_weight scales 2020-2021
# (1.0 = off, 0.0 = left out of fitting). Scores are never weighted.
SAMPLE_WEIGHTS = {"half_life_years": None, "covid_weight": 1.0}
CV_SPLITS = 5  # time-ordered folds; keep the same in box_office_model.py for evaluate.py
RANDOM_STATE = 42
PARAM_GRIDS = {
    "tree": {
        "model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
        "model__min_samples_leaf": [5, 10, 20, 40, 80],
    },
    # Widened twice: around the simplification step's pinned best (0.03, 200, 15, 40, 0.0), then around the
    # first widened grid's best (0.03, 400, 15, 80, 0.0), which sat on its edges (L2 can't go below 0).
    "hgb": {
        "model__learning_rate": [0.03, 0.05],
        "model__max_iter": [200, 400, 800],
        "model__max_leaf_nodes": [15, 31],
        "model__min_samples_leaf": [80, 160],
        "model__l2_regularization": [0.0, 1.0],
    },
}
WITHIN_POINTS = 10  # report: share of movies predicted within this many points
TOP_FEATURES = 40  # permutation importances printed (40 shows every input)
# ------------------------------------------------------------------------------

TARGET = TARGETS["critic_score"]
NAME = f"critic_score_{MODEL}"


def scores(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Metrics, all in critic score points except r2 and within."""
    errors = predicted - actual.to_numpy()
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "within": float((np.abs(errors) <= WITHIN_POINTS).mean()),
        "mean_error": float(errors.mean()),
    }


def print_scores(title: str, result: dict[str, float], actual: pd.Series, predicted: np.ndarray) -> None:
    print(title)
    print(f"  RMSE                 {result['rmse']:.2f} points")
    print(f"  MAE                  {result['mae']:.2f} points")
    print(f"  R2                   {result['r2']:.3f}")
    print(f"  Within {WITHIN_POINTS} points      {result['within']:.1%} of movies")
    print(f"  Mean error           {result['mean_error']:+.2f} points (positive = predicts too high)")
    print(f"  For scale: actual scores have a standard deviation of {actual.std():.2f} points; "
          f"predictions range {predicted.min():.1f} to {predicted.max():.1f}")


def main() -> int:
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = load_dataset(DATASET_PATH, report=True)
    train, holdout, cutoff = holdout_split(df, is_sample=IS_SAMPLE_RUN, report=True)
    train_X, holdout_X = add_derived(train), add_derived(holdout)
    describe_features(train_X, holdout_X)

    heading("4. Tuning")
    grid = PARAM_GRIDS[MODEL]
    print(f"Model: {MODEL}. Target: {TARGET} (0-100, no transform). Grid search over {grid}")
    print(f"with {CV_SPLITS} time-ordered folds of whole weekends: each trains on earlier movies and is scored "
          f"on the next block.")
    train_y = train[TARGET]
    folds = weekend_folds(train[WEEK], CV_SPLITS)
    print(f"Fit weights: {describe_weights(SAMPLE_WEIGHTS)}.")
    search = tune(MODEL, grid, train_X, train_y, folds, RANDOM_STATE, EXCLUDE_COLUMNS, SAMPLE_WEIGHTS)
    report_tuning(search, folds, train[WEEK])
    describe_preprocessor(search.best_estimator_.named_steps["features"])

    heading("6. Out-of-fold predictions")
    oof, fold_models = out_of_fold(search, train_X, train_y, folds)
    oof_actual, oof_predicted = train_y.iloc[oof["row"]], oof["predicted"].to_numpy()
    cv_scores = scores(oof_actual, oof_predicted)
    print_scores(f"Every fold's scoring movies ({len(oof):,}), each predicted by the model of its fold:",
                 cv_scores, oof_actual, oof_predicted)
    ranking = week_ranking(train[WEEK].iloc[oof["row"]], oof_actual, oof_predicted)
    print_week_ranking(ranking, "critic score")
    describe_model(search.best_estimator_)
    describe_importances(fold_models, train_X, train_y, folds, TOP_FEATURES, RANDOM_STATE)
    save_outputs(NAME, search, train, oof, TARGET, oof_predicted.round(1))

    heading("7. Holdout")
    if SCORE_HOLDOUT:
        predicted = search.best_estimator_.predict(holdout_X)
        settled = ~holdout["still_in_release"].to_numpy()
        if settled.sum() >= 2:
            print_scores(f"Holdout scores ({int(settled.sum()):,} movies out of release; the "
                         f"{int((~settled).sum()):,} still in release are left out, their scores may still change):",
                         scores(holdout[TARGET][settled], predicted[settled]), holdout[TARGET][settled],
                         predicted[settled])
        else:
            print("Not scored: fewer than 2 holdout movies are out of release.")
        pd.DataFrame({
            "movie_key": holdout["movie_key"],
            "chart_date": holdout["chart_date"].dt.date,
            WEEK: holdout[WEEK].dt.date,
            "still_in_release": holdout["still_in_release"],
            "actual": holdout[TARGET],
            "predicted": predicted.round(1),
        }).to_csv(OUTPUT_DIR / f"{NAME}_holdout.csv", index=False)
        print(f"Saved the holdout predictions to {OUTPUT_DIR / f'{NAME}_holdout.csv'}")
    else:
        print("Not scored (SCORE_HOLDOUT = False). Compare runs on the cross-validation scores above.")

    if not IS_SAMPLE_RUN:
        best = search.best_index_
        log_result("cv_scores.csv", {
            "target": "critic_score", "column": TARGET, "model": MODEL, "note": RUN_NOTE,
            "holdout_start": HOLDOUT_START, "train_movies": len(train), "folds": CV_SPLITS,
            "cv_rmse": round(-search.cv_results_["mean_test_rmse"][best], 4),
            "cv_rmse_std": round(search.cv_results_["std_test_rmse"][best], 4),
            "cv_rmse_last_fold": round(last_fold_rmse(search, folds), 4), "excluded": "|".join(EXCLUDE_COLUMNS),
            "sample_weights": describe_weights(SAMPLE_WEIGHTS),
            "cv_r2": round(search.cv_results_["mean_test_r2"][best], 4),
            "oof_within_points": round(cv_scores["within"], 3),
            "oof_week_spearman": round(ranking["week_spearman"], 3), "oof_week_top1": round(ranking["week_top1"], 3),
            "best_params": search.best_params_, "holdout_scored": SCORE_HOLDOUT,
        })
    return 0


if __name__ == "__main__":
    sys.exit(main())
