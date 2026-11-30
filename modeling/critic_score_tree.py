"""Gen 1 critic score model: a decision tree on what is known before release.

Predicts critical_score (the average percentile rank of imdb_rating,
metascore and rotten_tomatoes, using whichever a movie has; 75 = better
reviewed than about 75% of films; see data/prep/make_final_dataset.py) from
the same features as the box office
model (features.py). The three scores themselves, and critical_score_count,
are not inputs.

How it works:
    Target     critical_score as is (0-100). It is already a rank, so no
               transform is needed, and errors are in percentile points.
    Holdout    the most recent HOLDOUT_SHARE of movies (features.py), the same
               movies as every other model, scored once at the end.
    Tuning     a grid search over PARAM_GRID with time-ordered cross-validation
               (TimeSeriesSplit), as in box_office_tree.py.
    Metric     RMSE in points (lower is better). Also reported: MAE and R2, the
               share of movies predicted within WITHIN_POINTS points, and the
               mean error (predicted - actual; positive means it predicts too
               high on average).

Outputs (in OUTPUT_DIR, which is not committed):
    critic_score_tree.joblib          the fitted pipeline (preprocessing + tree)
    critic_score_tree_cv_results.csv  every grid setting and its fold scores
    critic_score_tree_holdout.csv     each holdout movie's real and predicted score

Usage (from the repo root), after adjusting the settings below:
    python modeling/critic_score_tree.py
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
WITHIN_POINTS = 10  # holdout report: share of movies predicted within this many points
TOP_FEATURES = 20  # feature importances printed
# ------------------------------------------------------------------------------

TARGET = TARGETS["critic_score"]


def scores(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Holdout metrics, all in critic score points except r2 and within."""
    errors = predicted - actual.to_numpy()
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "within": float((np.abs(errors) <= WITHIN_POINTS).mean()),
        "mean_error": float(errors.mean()),
    }


def main() -> int:
    if not DATASET_PATH.exists():
        sys.exit(f"{DATASET_PATH} not found. Run data/prep/make_final_dataset.py first.")
    df = load_dataset(DATASET_PATH, report=True)
    train, holdout, cutoff = holdout_split(df, report=True)
    train_X, holdout_X = add_derived(train), add_derived(holdout)
    describe_features(train_X, holdout_X)

    heading("4. Tuning")
    print(f"Target: {TARGET} (0-100, no transform). Grid search over {PARAM_GRID}")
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
    search.fit(train_X, train[TARGET])

    best = search.best_index_
    results = search.cv_results_
    print(f"\nBest settings: {search.best_params_}")
    print(f"Cross-validation: RMSE {-results['mean_test_rmse'][best]:.2f} points "
          f"± {results['std_test_rmse'][best]:.2f}, R2 {results['mean_test_r2'][best]:.3f}")
    print("Best settings, scored on each fold:")
    dates = train["chart_date"]
    for i, (fit_rows, score_rows) in enumerate(TimeSeriesSplit(n_splits=CV_SPLITS).split(train_X)):
        print(f"  fold {i + 1}: trained on {len(fit_rows):>5,} movies to {dates[fit_rows[-1]]:%Y-%m-%d}, scored on "
              f"{len(score_rows):,} from {dates[score_rows[0]]:%Y-%m-%d} to {dates[score_rows[-1]]:%Y-%m-%d}: "
              f"RMSE {-results[f'split{i}_test_rmse'][best]:.2f}")

    model = search.best_estimator_
    describe_preprocessor(model.named_steps["features"])

    heading("6. Holdout")
    predicted = model.predict(holdout_X)
    holdout_scores = scores(holdout[TARGET], predicted)
    print("Holdout scores:")
    print(f"  RMSE                 {holdout_scores['rmse']:.2f} points")
    print(f"  MAE                  {holdout_scores['mae']:.2f} points")
    print(f"  R2                   {holdout_scores['r2']:.3f}")
    print(f"  Within {WITHIN_POINTS} points      {holdout_scores['within']:.1%} of movies")
    print(f"  Mean error           {holdout_scores['mean_error']:+.2f} points (positive = predicts too high)")
    print(f"  For scale: actual scores have a standard deviation of {holdout[TARGET].std():.2f} points; "
          f"predictions range {predicted.min():.1f} to {predicted.max():.1f}")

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
    joblib.dump(model, OUTPUT_DIR / "critic_score_tree.joblib")
    pd.DataFrame(results).drop(columns="params").to_csv(OUTPUT_DIR / "critic_score_tree_cv_results.csv", index=False)
    pd.DataFrame({
        "movie_key": holdout["movie_key"],
        "chart_date": holdout["chart_date"].dt.date,
        "actual": holdout[TARGET],
        "predicted": predicted.round(1),
    }).to_csv(OUTPUT_DIR / "critic_score_tree_holdout.csv", index=False)
    print(f"\nSaved the model, cross-validation results and holdout predictions to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
