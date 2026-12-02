# Holdout and model selection

The holdout (the most recent `HOLDOUT_SHARE` of movies, from `holdout_split` in
`modeling/features.py`) is scored once, at the end of each generation (mk2 next).
Its score is only a fair estimate of new-movie performance if nothing was chosen
by looking at it.

When building or changing features, targets or models:

- Decide with cross-validation on the training movies only (`TimeSeriesSplit` in the
  modeling scripts). Compare changes by their CV scores, never by holdout scores.
- Don't print, read or summarize holdout scores, holdout predictions
  (`modeling/output/*_holdout.csv`) or `evaluate.py` results while mk2 is being built,
  unless the user asks for the final run.
- To test the week-by-week evaluation logic during development, run it on CV folds
  or on the sample data (`IS_SAMPLE_RUN = True`), not on the real holdout.
- Keep the holdout cutoff fixed. Don't change `HOLDOUT_SHARE` or the split to make
  room for a new idea.
- Track-record and competition features may use movies from before the cutoff and
  must only use movies released before the one being predicted (with the 12-week
  gap described in FUTURE_ENHANCEMENTS.md), so they are the same whether or not a
  movie is in the holdout.
- Fixing a data error (a wrong budget, a bad match) is fine wherever it was found,
  as long as the fix is a general rule or a correction to the source data, not a
  tweak chosen because it raises a holdout score.
