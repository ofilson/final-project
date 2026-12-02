# Results

Each real-data run of a modeling script appends one row here (sample runs don't).

- `cv_scores.csv`: `box_office_model.py` and `critic_score_model.py`. Cross-validation
  scores of the best settings, the settings, and `RUN_NOTE`.
- `weekly_picks.csv`: `evaluate.py`. Points, skill and the model-vs-baseline gap per
  week. `evaluated_on` is `cv` while building and `holdout` only for the final run.

Compare changes on the `cv` rows. See `.kiro/steering/holdout.md`.
