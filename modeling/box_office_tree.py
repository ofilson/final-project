"""Gen 1 box office model: a decision tree on what is known before release.

Predicts inflation_adjusted_domestic_box_office from the features in
features.py (budget, runtime, release date, rating, genre, source, studio, ...).
None of them are only known after release, so the model could help a theater
choose films to book.

How it works:
    Target     log1p(box office). Box office runs from about $0.5M to about
               $1B, and on raw dollars the tree would mostly fit the
               blockbusters. Predictions are turned back into dollars for
               reporting.
    Holdout    the most recent HOLDOUT_SHARE of movies (features.py), kept out
               of tuning and scored once at the end.
    Tuning     a grid search over PARAM_GRID with time-ordered cross-validation
               (TimeSeriesSplit): each fold trains on earlier movies and is
               scored on the next block of releases, the same way the model is
               used. The best settings are then refit on all training movies.
    Metric     RMSE of log box office (lower is better). It treats being off by
               2x the same at $5M and at $500M. Also reported: R2 on the log
               scale, MAE in dollars, and the median error factor (half of the
               movies are predicted within this factor of their real box office,
               e.g. 1.8 = within 1.8x).

Outputs (in OUTPUT_DIR, which is not committed):
    box_office_tree.joblib          the fitted pipeline (preprocessing + tree)
    box_office_tree_cv_results.csv  every grid setting and its fold scores
    box_office_tree_holdout.csv     each holdout movie's real and predicted box office

Gen 2 ideas (random forest / gradient boosting, people and studio track
records, ...) are listed in FUTURE_ENHANCEMENTS.md.

Usage (from the repo root), after adjusting the settings below:
    python modeling/box_office_tree.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (TARGETS, add_derived, dataset_path, describe_features, describe_preprocessor,  # noqa: E402
                      heading, holdout_split, load_dataset, make_preprocessor)

# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: use data/sample_data/sample_final_dataset.csv instead of data/final_dataset.csv
DATASET_PATH = dataset_path(IS_SAMPLE_RUN)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CV_SPLITS = 5  # time-ordered folds
RANDOM_STATE = 42
PARAM_GRID = {
    "tree__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
    "tree__min_samples_leaf": [5, 10, 20, 40, 80],
}
TOP_FEATURES = 20  # feature importances printed
# ------------------------------------------------------------------------------

TARGET = TARGETS["box_office"]


def scores(actual: pd.Series, predicted_log: np.ndarray) -> dict[str, float]:
    """Holdout metrics; actual in dollars, predicted_log on the log1p scale."""
    actual_log = np.log1p(actual)
    log_errors = np.abs(actual_log - predicted_log)
    return {
        "rmse_log": float(np.sqrt(mean_squared_error(actual_log, predicted_log))),
        "r2_log": float(r2_score(actual_log, predicted_log)),
        "mae_dollars": float(mean_absolute_error(actual, np.expm1(predicted_log))),
        "median_error_factor": float(np.exp(np.median(log_errors))),
    }


def main() -> int:
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = load_dataset(DATASET_PATH, report=True)
    train, holdout, cutoff = holdout_split(df, report=True)
    train_X, holdout_X = add_derived(train), add_derived(holdout)
    describe_features(train_X, holdout_X)

    heading("4. Tuning")
    print(f"Target: log1p({TARGET}). Grid search over {PARAM_GRID}")
    print(f"with {CV_SPLITS} time-ordered folds: each trains on earlier movies and is scored on the next block.")
    pipeline = Pipeline([
        ("features", make_preprocessor()),
        ("tree", DecisionTreeRegressor(random_state=RANDOM_STATE)),
    ])
    search = GridSearchCV(
        pipeline,
        PARAM_GRID,
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),  # train is sorted by chart_date, so folds follow release order
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
        refit="rmse",
        n_jobs=-1,
    )
    search.fit(train_X, np.log1p(train[TARGET]))

    best = search.best_index_
    results = search.cv_results_
    print(f"\nBest settings: {search.best_params_}")
    print(f"Cross-validation: RMSE (log) {-results['mean_test_rmse'][best]:.3f} "
          f"± {results['std_test_rmse'][best]:.3f}, R2 (log) {results['mean_test_r2'][best]:.3f}")
    print("Best settings, scored on each fold:")
    dates = train["chart_date"]
    for i, (fit_rows, score_rows) in enumerate(TimeSeriesSplit(n_splits=CV_SPLITS).split(train_X)):
        print(f"  fold {i + 1}: trained on {len(fit_rows):>5,} movies to {dates[fit_rows[-1]]:%Y-%m-%d}, scored on "
              f"{len(score_rows):,} from {dates[score_rows[0]]:%Y-%m-%d} to {dates[score_rows[-1]]:%Y-%m-%d}: "
              f"RMSE (log) {-results[f'split{i}_test_rmse'][best]:.3f}")

    model = search.best_estimator_
    describe_preprocessor(model.named_steps["features"])

    heading("6. Holdout")
    predicted_log = model.predict(holdout_X)
    holdout_scores = scores(holdout[TARGET], predicted_log)
    print("Holdout scores:")
    print(f"  RMSE (log)           {holdout_scores['rmse_log']:.3f}")
    print(f"  R2 (log)             {holdout_scores['r2_log']:.3f}")
    print(f"  MAE                  ${holdout_scores['mae_dollars']:,.0f}")
    print(f"  Median error factor  {holdout_scores['median_error_factor']:.2f}x")

    tree = model.named_steps["tree"]
    importances = pd.Series(tree.feature_importances_, index=model.named_steps["features"].get_feature_names_out())
    importances = importances[importances > 0].sort_values(ascending=False)
    heading("7. Tree")
    print(f"Tree: depth {tree.get_depth()}, {tree.get_n_leaves()} leaves, "
          f"{len(importances)} of {tree.n_features_in_} features used")
    print(f"Top {TOP_FEATURES} feature importances:")
    for name, value in importances.head(TOP_FEATURES).items():
        print(f"  {name:45} {value:.3f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_DIR / "box_office_tree.joblib")
    pd.DataFrame(results).drop(columns="params").to_csv(OUTPUT_DIR / "box_office_tree_cv_results.csv", index=False)
    pd.DataFrame({
        "movie_key": holdout["movie_key"],
        "chart_date": holdout["chart_date"].dt.date,
        "actual": holdout[TARGET],
        "predicted": np.expm1(predicted_log).round(),
    }).to_csv(OUTPUT_DIR / "box_office_tree_holdout.csv", index=False)
    print(f"\nSaved the model, cross-validation results and holdout predictions to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
