# Results

Each real-data run of a modeling script appends one row here (sample runs don't).

- `cv_scores.csv`: `box_office_model.py` and `critic_score_model.py`. Cross-validation
  scores of the best settings, the settings, `EXCLUDE_COLUMNS` and `RUN_NOTE`.
  `cv_rmse_last_fold` is the most recent fold (closest to the holdout).
- `weekly_picks.csv`: `evaluate.py`. Points, skill and the model-vs-baseline gap per
  week. `evaluated_on` is `cv` while building and `holdout` only for the final run.

Rows from step 3 on predict the booking weekend gross and group weeks by `booking_date`, so
their scores can't be compared with the step 1 and 2 rows (different target and weeks).

Compare changes on the `cv` rows. See `.kiro/steering/holdout.md`.
