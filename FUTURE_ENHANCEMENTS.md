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
- **Data fixes (after the rescrape):**
  - **Budgets:** `data/prep/check_budgets_wikidata.py` checks non-English TMDB budgets against Wikidata's currency-tagged ones (high/low review tiers). Fixes are in `budget_overrides.csv`, in US dollars of the movie's year (`make_final_dataset.py` adjusts them for inflation). `review_data.py`'s `big_narrow` list was checked (platform releases, fine).
  - **Critic scores:** `data/import/get_critic_scores_wikidata.py` filled 508 of 940 Rotten Tomatoes blanks and 27 of 744 Metascore blanks; `find_missing_critic_scores.py` lists the rest, and hand finds go in `critic_score_overrides.csv`. Movies critics didn't review (no Metascore or Rotten Tomatoes, about 386) get `critical_score` 0 and are kept, and the percentile ranks use reviewed movies only.
  - **Budget fill:** medians by year + genre + kind (English, non-English, anime): $21.2M, $9.7M and $17.1M on the full data. Only the tree and the baseline use them.
  - Result (CV): `hgb` weekly points 1,204 -> 1,205; gap vs baseline +0.257 -> +0.240, because the baseline's critic hits rose (0.285 -> 0.301) once fan films couldn't be the week's top. This run is the new reference; earlier critic scores aren't comparable. Tree: 1,120 points, +0.147.

## Box office rescrape (done)
Data collected, joined into `movie_data_cleaned.csv` and `final_dataset.csv`, and used by the models and `evaluate.py`; the first real-data CV runs are in `modeling/results/`. Left over: run `evaluate.py` once on the real data to see section 6 (the no-expansions check); revisit the pending movies (dropped) after the next scrape.
- **Done, every weekend chart row** (`get_weekend_charts.py` -> `weekend_charts.csv`): rank, gross, theaters, total gross and days in release for every movie on every chart from 2000. The charts have no distributor column.
- **Done, release lines** (`get_release_info.py` -> `release_info.csv`): each movie's Domestic Releases dates, types (Limited, Wide, Expands Wide, ...) and distributors.
- **Done, wide weekend data** (`data/prep/make_wide_weekends.py` -> `wide_weekends.csv`): `booking_date` (the first weekend within 12 weeks of the first chart weekend with 200+ theaters, else the first weekend; 200 is when a regular cinema could book it, and `check_wide_threshold.py` shows how the cutoff changes the dates), its theaters and gross, the biggest weekend over the movie's whole history, `opened_limited`, `distributor` and `pending`. The release-type ("label") wide weekend is computed alongside, and the report lists where the two differ. `chart_date` stays the movie's key.
- **Done, booking week follows the wide weekend:** `features.WEEK = "booking_date"` is the week of a movie: the holdout cutoff (`HOLDOUT_START` stays 2024-01-01, now compared with `booking_date`), the CV folds, `release_year`/`release_month`, the weekly picks in `evaluate.py` and the within-week ranking all use it. `chart_date` stays the key. Pending movies are dropped in `make_final_dataset.py`. A few movies that first charted in late 2023 but were booked in 2024 are now in the holdout; the split report prints how many.
- **Done, wide weekend target:** `box_office_model.py` predicts `inflation_adjusted_booking_weekend` (log scale), `evaluate.py` scores the week's top booking weekend gross and breaks ties on `booking_theaters`. Optional, not done: the inflation factors in `initial_cleaning.py` could use the real biggest weekend instead of assuming it is the opening weekend, and the booking gross could use the booking date's year instead of `chart_date`'s (only matters for expansions that cross a year).
- **Done, model inputs:** `opened_limited` and `distributors`, both already in `final_dataset.csv`; `opened_limited` is a 0/1 input and `distributors` is multi-hot in `features.py`. `distributors` is a JSON list: a co-release ("Miramax/Dimension") counts for each distributor, renamed ones are merged and short names expanded through `data/prep/distributor_aliases.csv` (specialty arms like Sony Pictures Classics stay apart from their studio), and a blank is "Unknown". In `features.py`, a distributor with fewer than 5 training movies (`MIN_DISTRIBUTOR_COUNT`, counted on the training part of each fold) shares an `Other` column; "Unknown" keeps its own column (the split report compares its share in training and holdout).
- **Done, weekly pool check:** `evaluate.py` section 6 repeats the comparison without movies that expanded after their first weekend, to see whether the hindsight in the weekly pools matters (it is logged as `no_expansion_*` in `weekly_picks.csv`).

## Data (optional, later)
- **Budgets:** a few foreign TMDB budgets with no reported figure (Mr. Six, Tunnel); Wikipedia infoboxes as a second source for the 276 foreign movies Wikidata has no budget for.
- **Critic scores:** movies with very few reviews (a concert film at 100% from five reviews) have the same fan problem as unreviewed ones; OMDb and Wikidata don't give review counts.
- **Budget fill:** kids' films still get their genre's median; a finer key (rating G/PG, or the original language where there are enough movies) if the tree comparison stays.

## Gen 2 features
- **Track records:** earlier opening weekends (and critic scores) of each movie's cast, directors, writers, production companies and franchise. Only movies released earlier count (critic scores 12+ weeks earlier); add a count of earlier movies; franchise is likely strongest.
  - **Distributors** (planned together with these): each movie's distributors' average log booking weekend gross and critic score over their earlier movies, to replace the 102 `distributors` multi-hot columns. Details: use movies booked in earlier weeks only (critic scores 12+ weeks after booking); pull a distributor's average toward the all-movie average until it has about 10 movies; give a co-release the mean of its distributors' averages; use movies in the last 3 years instead of an all-time count (a count since 2000 only grows with time); cap years since the first movie at about 10, since the data starts in 2000 and big studios look new then. Try a rolling or decayed average so recent years count more. The same function could serve production companies (the `companies` multi-hot has about zero importance).
- **Market trend (done, kept):** against the allowlist run, both models' RMSE got worse, while weekly points rose. With `release_year`: box office CV RMSE 1.0969 -> 1.1070, latest fold 1.1607 -> 1.2028; critic 22.177 -> 22.289; weekly points 1,195 -> 1,210 (gap +0.232 -> +0.249, the best so far). Without `release_year`: box office 1.1062 (latest fold 1.1713), critic 22.259, weekly points 1,202 (+0.240). A likely cause: the latest fold (about the last 4 years before 2024) holds the COVID years, where the 52-week market level drops far below anything its training part saw; see COVID years under Training data. `add_to_registry.py`'s fold list will show the dates. `release_year` is kept for now; decide in the simplification step.
- **Market trend (details):** `market_log_gross_52w` (mean log1p booking weekend gross) and `market_releases_52w` (number of movies) of the movies booked in the 52 weeks before a movie's week, its own week left out (`features.add_market_trend`, `MARKET_WEEKS`). Built in `load_dataset` from every movie in the file, so a movie gets the same values in training and the holdout. In the data's first 52 weeks the window holds the weeks seen so far, with the release count scaled to a 52-week rate; only the first week is blank. Run 1 keeps `release_year`, run 2 drops it (`EXCLUDE_COLUMNS = ["release_year"]`). The window ends the week before (a 1-week gap, chosen on purpose).
- **Production detail allowlist (done, kept):** run `gen 2: production_detail allowlist`, all 29 labels got a column. Within noise: box office CV RMSE 1.0980 -> 1.0969 (latest fold 1.1676 -> 1.1607), critic 22.193 -> 22.177, weekly points 1,201 -> 1,195 (gap +0.239 -> +0.232).
- **Competition:** wide releases in the previous, current and next weekend, plus movie-relative versions (budget rank among them, competitors for the same audience), since a count shared by the whole week can't change the weekly pick.
- **Production detail allowlist (details):** `production_detail` is a multi-hot list input in `features.py`, keeping only the labels in `PRODUCTION_DETAIL_LABELS` (known from the announcement, credits or marketing). Rare labels of one kind are merged: `Remake Variant` (director remaking their own movie, different genre, returning cast, shot-for-shot, reimagining), `Sequel Recast` (without original stars, lead recast) and `Sequel Variant` (returning stars, standalone, inbetwequel, midquel, secret, shot concurrently, franchise crossover), `Compilations` (compilations, short film) and `Family Affair` (with relatives playing relatives). Left out: labels from watching the film, reception or later events (Famously Bad, Remade, Studio Sinkers, ...), Anime (`is_anime`), Triple (unclear) and Digital Cinematography.
- **Holiday window and school breaks (done, kept for the simplification step):** runs `gen 2: holiday`, `gen 2: school_status` and `gen 2: holiday + school_status` were all within noise of the reference (box office CV RMSE 1.0961 -> 1.0965 / 1.0962 / 1.0980, weekly points 1,205 -> 1,193 / 1,205 / 1,201); the latest fold improved slightly for both models with either column. two categorical inputs from `booking_date` in `features.py` (Calendar settings). `holiday` names the holiday between the Wednesday before and the Tuesday after the booking Friday (`mlk_day`, `presidents_day`, `easter`, `memorial_day`, `july_4th`, `labor_day`, `halloween`, `thanksgiving`, `christmas`, `new_year`, else `none`). `school_status` is a best guess for US schools: `winter_break` (christmas and new_year weekends), `thanksgiving_break`, `spring_break` (Fridays Mar 7 to Apr 18, plus easter), `summer_break` (Fridays May 30 to Aug 16), else `in_school`. Run 1 is holiday only (`EXCLUDE_COLUMNS = ["school_status"]`), run 2 adds school_status. Both values are shared by every movie of a week, so they mostly help RMSE; weekly picks change only through interactions (horror at Halloween, family films at Thanksgiving).

## Simplifying the inputs (after step 3)
Compare each on CV only, one change at a time, and keep the two models' input lists separate if they differ (`EXCLUDE_COLUMNS` in each script).
- **Drop what has no effect.** Step 3's importance lists (last fold only, so noisy) had these at or below 0: for box office `is_uk`, `is_performance`, `is_anime`, `genres`, `social_setting`, `geographical_setting`, `companies` and `source`; for critic score `is_franchise`, `is_event`, `is_anime`, `social_setting`, `geographical_setting`, `time_period_setting`, `num_languages` and `source`. `opened_limited` barely helps box office (+0.015 ± 0.011) but is the third input for critic score.
- **Combine the rare category flags.** `is_re_release` (about 6 training movies), `is_event` (about 23) and `is_performance` (about 41) are fewer than the minimum leaf size (40), so a tree can never split on them. One `is_special_release` flag (any of the three, about 70 movies) could be used.
- **Widen the `hgb` grids.** Every best setting in step 3 was on the edge of its grid (learning rate 0.03, 500 iterations, 15 leaves, minimum leaf 40, L2 1.0), so the best may lie outside. Do it after the inputs are simplified.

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
