# Future Enhancements

Planned for mk2 unless marked otherwise. Finished items are listed first.

## Done in mk2
- **Step 1, setup:**
  - **Opening weekend target:** `box_office_model.py` predicts `inflation_adjusted_opening_weekend`, and `evaluate.py` scores the week's top opening weekend. The movie page's total is likely a re-release's lifetime total; the opening weekend is this run's.
  - **Holdout pinned to a date** (`HOLDOUT_START`), with cross-validation folds on whole weekends. Movies still in release are kept for the holdout only; their critic scores are left out until settled.
  - **Gradient boosting** (`MODEL = "hgb"`); `"tree"` is the gen 1 reference.
  - **Results table** (`modeling/results/`), CV-based weekly picks (`EVALUATE_ON = "cv"`) and a within-week ranking score.
- **Step 2, data fixes:**
  - Movie category flags `is_re_release`, `is_performance`, `is_event`, `is_anime` (`data/prep/categories.py`, fixes in `category_overrides.csv`), as model inputs.
  - Re-entries (same movie within a year) dropped.
  - Impossible budgets treated as missing (re-releases, events, TMDB placeholders, `budget_overrides.csv`); gradient boosting sees median-filled budgets as blank.
  - `EXCLUDE_COLUMNS` and `cv_rmse_last_fold` for comparisons. Dropping `subgenre` made box office worse, including on the latest fold, so it stays.
  - Result: weekly points 1,156 -> 1,188 and gap vs baseline +0.17 -> +0.21 per week.

## Box office rescrape (next)
- **Save every weekend chart row**, not only "(new)" ones: movie, distributor, weekend gross, theaters, weeks in release. Written to a new file; existing data isn't overwritten.
- **Wide weekend target:** the first weekend a movie plays 600+ theaters, instead of its first weekend. Platform releases (Frozen opening in 1 theater) get their real booking weekend; films that never go wide keep their first weekend. Also save the largest weekend, to compare.
- **Booking week follows the wide weekend:** `evaluate.py` and competition use that date. Add an `opened_limited` input (limited first, then wide), since that plan is announced ahead.
- **Distributor** as a model input; it also helps spot event screenings (Fathom, Trafalgar).
- **Release type and dates** from the movie page's "Domestic Releases" line, if it lists them; this could be a cleaner source for the wide date.
- Also helps: re-release and event detection (chart history), and the legs and total box office targets later.

## Data
- **Accurate budgets:** TMDB budgets of non-English films (354) may be in local currency, though most large ones look plausible. Compare against a second source such as Wikidata (P2130, which records the currency) and flag disagreements of 2x or more.
- **More critic scores:** find another source of Metascore and Rotten Tomatoes scores for movies with only IMDb (`critical_score_count` = 1).
- **Budget fill for the tree:** the year + genre median still gives small anime and kids' films blockbuster budgets. Only the gen 1 tree and the baseline use it now.

## Gen 2 features
- **Track records:** earlier opening weekends (and critic scores) of each movie's cast, directors, writers, production companies and franchise. Only movies released earlier count (critic scores 12+ weeks earlier); add a count of earlier movies; franchise is likely strongest.
- **Competition:** wide releases in the previous, current and next weekend, plus movie-relative versions (budget rank among them, competitors for the same audience), since a count shared by the whole week can't change the weekly pick.
- **Production detail allowlist:** labels known before release (Remake, Reboot, Legacy Sequel, ...).
- **Holiday window flag:** Thanksgiving, Christmas, July 4th, etc.

## Training data
- **COVID years:** drop 2020-2021 from training or flag them.
- **Weight recent years more** (`sample_weight`).
- **Critic score target:** the holdout median is higher than training (56.7 vs 49.2). Check drift by year and source, and the fan-driven releases (concerts, anime) with only IMDb scores. Options: rank scores within release year, require Metascore or Rotten Tomatoes, weight by `critical_score_count`, adjust IMDb by film age. Leave re-releases out of the target.

## Holdout
- **Score the holdout once, at the end of mk2.** Choose everything on cross-validation; see `.kiro/steering/holdout.md`.
- **Fresh test set:** movies released after November 2026, scraped later.

## More targets (later)
- **Total box office** and **legs** models, new releases only. They show what opening weekend misses: films that open modestly and hold for weeks.

## Gen 2 models
- Random forest as another `MODEL` option, if needed for comparison.
- Widen the `hgb` grid once the features settle.

## Code
- **Deduplicate the import scripts:** shared `read_csv`, `write_csv`, `data_file`, `movie_year` and `extract_imdb_id`.

## Not planned for mk2
- **Pre-release interest:** Wikipedia page views before release (from July 2015 on).
