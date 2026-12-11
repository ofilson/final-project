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

## Gen 2 features (done)
Every input is built in `modeling/features.py` from what is known before release; the ones that use other movies
(market trend, competition, track records) are built in `load_dataset` before the holdout split, from earlier
movies only. Runs are in `modeling/results/` (`gen 2: ...` notes), made with `modeling/add_to_registry.py` from the
market trend on. All columns are kept; the simplification step trims them.

| Run | Box office CV RMSE (latest fold) | Critic CV RMSE | Weekly points (gap) |
|---|---|---|---|
| Reference (`data updates: unreviewed = 0, Wikidata RT`) | 1.0961 (1.1702) | 22.183 | 1,205 (+0.240) |
| holiday + school_status | 1.0980 (1.1676) | 22.193 | 1,201 (+0.239) |
| production_detail allowlist | 1.0969 (1.1607) | 22.177 | 1,195 (+0.232) |
| market trend | 1.1070 (1.2028) | 22.289 | 1,210 (+0.249) |
| competition | 1.1080 (1.1988) | 22.272 | 1,205 (+0.243) |
| distributor track record, no multi-hot | 1.0769 (1.2064) | 22.062 | 1,220 (+0.261) |
| franchise track record | 1.0774 (1.2081) | 22.093 | 1,218 (+0.258) |
| is_franchise without hindsight | 1.0847 (1.2244) | 22.094 | 1,201 (+0.239) |
| crew and company track records | 1.0782 (1.1458) | 22.359 | 1,227 (+0.268) |

Current inputs: `EXCLUDE_COLUMNS = ["distributors", "companies"]` (both replaced by track records).

- **Holiday window and school breaks (done, kept for the simplification step):** runs `gen 2: holiday`, `gen 2: school_status` and `gen 2: holiday + school_status` were all within noise of the reference (box office CV RMSE 1.0961 -> 1.0965 / 1.0962 / 1.0980, weekly points 1,205 -> 1,193 / 1,205 / 1,201); the latest fold improved slightly for both models with either column. two categorical inputs from `booking_date` in `features.py` (Calendar settings). `holiday` names the holiday between the Wednesday before and the Tuesday after the booking Friday (`mlk_day`, `presidents_day`, `easter`, `memorial_day`, `july_4th`, `labor_day`, `halloween`, `thanksgiving`, `christmas`, `new_year`, else `none`). `school_status` is a best guess for US schools: `winter_break` (christmas and new_year weekends), `thanksgiving_break`, `spring_break` (Fridays Mar 7 to Apr 18, plus easter), `summer_break` (Fridays May 30 to Aug 16), else `in_school`. Run 1 is holiday only (`EXCLUDE_COLUMNS = ["school_status"]`), run 2 adds school_status. Both values are shared by every movie of a week, so they mostly help RMSE; weekly picks change only through interactions (horror at Halloween, family films at Thanksgiving).
- **Production detail allowlist (done, kept):** run `gen 2: production_detail allowlist`, all 29 labels got a column. Within noise: box office CV RMSE 1.0980 -> 1.0969 (latest fold 1.1676 -> 1.1607), critic 22.193 -> 22.177, weekly points 1,201 -> 1,195 (gap +0.239 -> +0.232).
- **Production detail allowlist (details):** `production_detail` is a multi-hot list input in `features.py`, keeping only the labels in `PRODUCTION_DETAIL_LABELS` (known from the announcement, credits or marketing). Rare labels of one kind are merged: `Remake Variant` (director remaking their own movie, different genre, returning cast, shot-for-shot, reimagining), `Sequel Recast` (without original stars, lead recast) and `Sequel Variant` (returning stars, standalone, inbetwequel, midquel, secret, shot concurrently, franchise crossover), `Compilations` (compilations, short film) and `Family Affair` (with relatives playing relatives). Left out: labels from watching the film, reception or later events (Famously Bad, Remade, Studio Sinkers, ...), Anime (`is_anime`), Triple (unclear) and Digital Cinematography.
- **Market trend (done, kept):** against the allowlist run, both models' RMSE got worse, while weekly points rose. With `release_year`: box office CV RMSE 1.0969 -> 1.1070, latest fold 1.1607 -> 1.2028; critic 22.177 -> 22.289; weekly points 1,195 -> 1,210 (gap +0.232 -> +0.249, the best so far). Without `release_year`: box office 1.1062 (latest fold 1.1713), critic 22.259, weekly points 1,202 (+0.240). A likely cause: the latest fold (about the last 4 years before 2024) holds the COVID years, where the 52-week market level drops far below anything its training part saw; see COVID years under Training data. `add_to_registry.py`'s fold list will show the dates. `release_year` is kept for now; decide in the simplification step.
- **Market trend (details):** `market_log_gross_52w` (mean log1p booking weekend gross) and `market_releases_52w` (number of movies) of the movies booked in the 52 weeks before a movie's week, its own week left out (`features.add_market_trend`, `MARKET_WEEKS`). Built in `load_dataset` from every movie in the file, so a movie gets the same values in training and the holdout. In the data's first 52 weeks the window holds the weeks seen so far, with the release count scaled to a 52-week rate; only the first week is blank. Run 1 keeps `release_year`, run 2 drops it (`EXCLUDE_COLUMNS = ["release_year"]`). The window ends the week before (a 1-week gap, chosen on purpose).
- **Competition (done, kept):** run `gen 2: competition` was within noise of `gen 2: market trend`: box office CV RMSE 1.1070 -> 1.1080 (latest fold 1.2028 -> 1.1988), critic 22.289 -> 22.272, weekly points 1,210 -> 1,205. Only `comp_budget_vs_top` is used (rank 7 box office, 15 critic); the others are near 0. The fold dates confirm the latest fold is 2019-09 to 2023-12 (COVID), the worst fold for both models.
- **Competition (details):** 8 numeric `comp_*` inputs from `features.add_competition`, built in `load_dataset` before the split from the other movies booked in the same and nearby weeks, using only budgets, genre and rating (release slates are known months ahead). Week-level: `comp_releases_prev`, `comp_releases_week` (others), `comp_releases_next`, `comp_prev_top_budget` (strongest holdover). Movie-relative, which can change the weekly pick: `comp_budget_rank` (1 = the week's largest known budget), `comp_budget_vs_top` (log of own budget over the largest other one), `comp_same_genre`, `comp_same_rating`. Median-filled budgets count as unknown (blank rank and ratio); the weeks before the first and after the last week of data are blank. All movies booked that week count, not only wide ones (theater counts come too late), and the pool has the same expansion hindsight as `evaluate.py`'s weeks. Run: `add_to_registry.py`, `RUN_NOTE = "gen 2: competition"`.
- **Distributor track record (done, multi-hot replaced):** run 1 (`distributors` excluded) vs `gen 2: competition`: box office CV RMSE 1.1080 -> 1.0769, critic 22.272 -> 22.062, weekly points 1,205 -> 1,220 (gap +0.261, the best so far). Folds 1-4 improved, the COVID fold didn't (box office 1.1988 -> 1.2064). `dist_log_gross` is box office's 2nd input, `dist_critic_score` critic's 1st. Keeping the multi-hot too (run 2) didn't help (1.0760, 22.028, 1,215 points), so `distributors` stays excluded.
- **Distributor track record (details):** `features.track_record` (general, for the other track records later) and `add_track_records`, built in `load_dataset` from earlier movies only. `dist_log_gross`: the distributors' decayed average log1p booking gross over movies booked in earlier weeks. `dist_critic_score`: the same for critic scores, reviewed movies (`critical_score` > 0) out of release and booked 12+ weeks earlier. Both use a 3-year half-life and are pulled toward the all-movie average as if the distributor had 10 more movies; a co-release gets the mean of its distributors' averages. `dist_movies_recent`: the most movies any of its distributors booked in the 3 years before; `dist_years_active`: years since its distributors' first movie, capped at 10. An `Unknown`-only distributor is blank (it isn't one company). Settings: `TRACK_*` and `CRITIC_SCORE_GAP_WEEKS` in `features.py`. Run 1 replaces the multi-hot (`EXCLUDE_COLUMNS = ["distributors"]`), run 2 keeps both.
- **Franchise track record (done):** `TRACK_GROUPS` in `features.py` lists the track record groups; `franchise` adds `franchise_log_gross`, `franchise_critic_score` (same rules as the distributors) and `franchise_entries` (earlier entries in the data, 0 for no franchise). Entries before 2000 aren't in the data, so a legacy sequel can count 0. A franchise tag can be added after a hit original gets a sequel, so `is_franchise` with 0 earlier entries may partly mark "originals that later got sequels" (hindsight); the load report prints how many franchise movies have no earlier entry. Result (`gen 2: franchise track record`): within noise of distributor run 1 (box office 1.0769 -> 1.0774, critic 22.062 -> 22.093, weekly points 1,220 -> 1,218); only `franchise_critic_score` is used (critic rank 10), `franchise_entries` is 0 for both models. Fix: `features.franchise_known` keeps a tag only when it could be known before release: an earlier entry in the data, a sequel number in the title, a sequel label in `production_detail` or source Spin-Off. Other tagged movies (likely originals that got sequels later) get `is_franchise` 0 and blank `franchise_*`.
- **Franchise hindsight fix (done, kept):** `gen 2: franchise track record, is_franchise without hindsight` vs the franchise run: box office CV RMSE 1.0774 -> 1.0847 (latest fold 1.2081 -> 1.2244), critic 22.093 -> 22.094, weekly points 1,218 -> 1,201 (gap +0.258 -> +0.239). The drop is the hindsight the tag carried; the scores are now honest. `is_franchise` importance +0.0085 -> +0.0034.
- **Crew and company track records (done):** rows of `TRACK_GROUPS` in `features.py`, averages only (`<prefix>_log_gross`, `<prefix>_critic_score`, same rules as the distributors): `lead` (first billed), `cast` (mean over the top 5 billed), `director`, `writer`, `producer`, `composer`, `cinematographer`, `editor` (TMDB ids) and `company` (replaces the `companies` multi-hot: `EXCLUDE_COLUMNS = ["distributors", "companies"]`). One run with every group, then trim. If cast doesn't help, try the top 3. Result vs the hindsight run: box office CV RMSE 1.0847 -> 1.0782, latest (COVID) fold 1.2244 -> 1.1458 (the best yet); critic 22.094 -> 22.359 with fold std 0.55 -> 1.26 (folds 1-2 better, 3-4 worse by 1-2 points) while its within-week ranking rose (0.561 -> 0.581); weekly points 1,201 -> 1,227 (gap +0.268, the best of mk2). No single crew column stands out for box office (top: director_critic_score +0.003); for critic score cinematographer, producer and editor critic scores rank 7-9.

## Simplifying the inputs (after step 3)
Compare each on CV only, one change at a time, and keep the two models' input lists separate if they differ (`EXCLUDE_COLUMNS` in each script).
- **Setup (done):** `add_to_registry.py` pins both grids to the best settings of the crew and company run (one fit per
  fold; widen them again at the end). Permutation importances are now the mean over all 5 folds (each fold's own
  model), with the last fold and the number of folds above 0 alongside, and the runner's summary lists the lowest 20.
  Related columns are dropped as a group, and a group is split only if dropping it hurts.
- **Keep/drop rule:** drop when box office CV RMSE is at most about 0.003 worse, critic score at most about 0.05 worse,
  the latest fold isn't clearly worse, and weekly points stay inside the bootstrap gap interval. Ties go to the simpler
  model.
- **Round 1 (queued in `add_to_registry.py`'s `RUNS`):** candidates from the all-fold importances of the half-life
  runs. Every run is compared with `simplify: reference (box office half-life 8y)`, not with the run before, so the
  groups are independent; the winners are combined in one confirming run afterwards. A run can drop a different group
  for each model. Groups: `is_special_release` (new in `features.py`: re-release, performance or event) replacing the
  four flags, which score 0 in every fold for both models; unused columns (`release_year` is 0 in every fold for
  both models); `comp_*` except `comp_budget_vs_top`; weak track records (box office: every crew and company
  `*_critic_score`, `lead`/`writer`/`composer_log_gross`, `dist_years_active`; critic score: the crew
  `*_critic_score` columns, which is also the fold spread check below); `market_*`; `school_status` vs `holiday`.
  Not candidates: `budget_missing` (it marks the median-filled budgets that `hgb` blanks).
- **Round 1 results** (each against the reference: box office 1.0800, latest fold 1.1325; critic 22.477, latest fold
  23.297; weekly points 1,222, gap +0.263 [0.212, 0.314]). Latest fold limit: about twice the mean limit (0.006 box
  office, 0.1 critic score).

  | Group dropped | Box office CV (latest fold) | Critic CV (latest fold) | Points | Verdict |
  |---|---|---|---|---|
  | 4 flags (`is_special_release` in) | 1.0800 (1.1325) | 22.477 (23.297) | 1,222 | drop all 5 flags, both |
  | unused columns | 1.0828 (1.1474) | 22.701 (23.652) | 1,245 | fails both: split |
  | weak `comp_*` | 1.0843 (1.1471) | **22.457 (23.352)** | 1,235 | box office keeps; critic drops |
  | weak track records | 1.0938 (1.1849) | **21.832 (22.841)** | 1,218 | box office keeps; critic drops |
  | `market_*` | **1.0729 (1.1180)** | **22.381 (22.967)** | 1,221 | drop, both |
  | `school_status` | 1.0818 (1.1443) | **22.444 (23.194)** | 1,228 | box office keeps; critic drops |
  | `holiday` | 1.0825 (1.1482) | 22.473 (23.166) | 1,222 | box office keeps; critic: see round 2 |

  - **Permutation importance is a poor guide to what can be dropped here.** Columns at or near 0 in every fold
    (box office crew critic scores, the unused group) still raised RMSE when dropped: the model trains differently
    without them, and correlated columns share their effect. `release_year` scores exactly 0 by design: every
    scoring year is later than every training year, so all scoring movies fall on the same side of any year split
    and shuffling them changes nothing. Only drop runs can judge it.
  - **Critic fold spread solved:** without the crew `*_critic_score` columns, critic CV RMSE 22.48 -> 21.83 and fold
    std 1.23 -> 0.63 (fold 3 23.82 -> 21.46, fold 4 23.13 -> 22.19; fold 2 20.46 -> 21.02). Week spearman fell
    0.577 -> 0.563, but top1 (what the pick uses) is flat (0.543 -> 0.540), so they are dropped.
  - **Market trend:** confirms what its gen 2 run showed (RMSE worse when it came in); both models are better
    without it.
  - Weekly points stay inside the reference's gap interval in every run (the unused run's 1,245 included).
- **Round 2 (queued in `RUNS`):** run 1 combines round 1's drops (both models: the 4 flags and `market_*`; critic
  score also the weak `comp_*`, the crew `*_critic_score` columns and `school_status`). These are now the base
  settings in the runner and in each model script's `EXCLUDE_COLUMNS`. Runs 2-5 split the groups that failed, each
  compared with run 1: unused part 1 (box office `release_year`, `franchise_entries`, `has_non_english`; critic
  `release_year`, `franchise_entries`, `is_franchise`, geographical and time period settings), unused part 2 (box
  office the 3 settings lists; critic `composer_log_gross`, `franchise_log_gross`), box office release and
  same-genre/rating counts (keeping `comp_budget_rank`, `comp_prev_top_budget`) with critic `holiday`, and box office
  `lead`/`writer`/`composer_log_gross` with `dist_years_active`.
- **Round 2 results:** run 1 (round 1 combined): box office 1.0800 -> 1.0729 (latest fold 1.1325 -> 1.1180), critic
  22.477 -> 21.827 (23.297 -> 22.885), weekly points 1,211 (gap +0.250 [0.199, 0.303]). Against run 1:

  | Run | Box office change (latest fold) | Critic change (latest fold) | Verdict |
  |---|---|---|---|
  | unused part 1 | +0.0042 (+0.013) | -0.004 (+0.049) | box office keeps; critic drops |
  | unused part 2 | -0.0008 (+0.0025) | +0.018 (+0.047) | both drop |
  | comp counts / critic `holiday` | -0.0013 (+0.0003) | -0.013 (+0.016) | both drop |
  | box office weak track records | -0.0013 (+0.0005) | (same as run 1) | box office drops |

  Box office's 3 settings lists were 55 of its 156 encoded columns, and `geographical_setting` was the input flagged
  for a training vs holdout gap (17.7% vs 30.8%); neither model uses it now.
- **Round 3, the last input round (queued in `RUNS`):** run 1 combines round 2's passes (now the base settings in
  the runner and the model scripts: box office leaves out 22 columns, critic score 34) and is compared with round
  2's reference. Run 2 is the fallback with critic keeping `composer_log_gross` and `franchise_log_gross`, in case
  critic's two small latest-fold losses (+0.05 each) add up. Run 3 swaps the top-5 cast track record for the top 3
  (new `cast3` group in `TRACK_GROUPS`, left out of the other runs), against run 1. After this: widen the grids.
- **Round 3 results:** run 1 (combined) passes against round 2's reference: box office 1.0729 -> 1.0739 (latest fold
  1.1180 -> 1.1185), critic 21.827 -> 21.852 (22.885 -> 22.936), weekly points 1,216 (gap +0.256 [0.204, 0.309]).
  The fallback (critic keeps `composer_log_gross`, `franchise_log_gross`) was a little better for critic
  (21.847, 22.898) but within noise of run 1, so the simpler run 1 stays. Top 3 cast vs top 5 (against run 1): box
  office 1.0761 (1.1225), slightly worse, so it keeps the top 5; critic 21.852 (22.798), same mean, latest fold
  -0.14 and fold std 0.68 -> 0.61, so critic score uses the top 3 (`cast3_log_gross`).
- **Final inputs (done):** box office 47 inputs (92 encoded columns, from 162), critic score 35 (104 encoded
  columns, from 162), in each model script's `EXCLUDE_COLUMNS` and the runner. From the start of the step (pinned
  reference, box office unweighted): box office CV RMSE 1.0846 -> 1.0739 with the 8-year half-life, critic score
  22.477 -> 21.852 with fold std 1.23 -> 0.61. Weekly points stayed within noise throughout (1,216 -> 1,216-1,218).
- **Not settled, for later:** `subgenre` is box office's top input by far (+0.63, the next is +0.20), and its
  Unknown share is 27% in training but 6% in the holdout (the "<- check" line; `geographical_setting`'s line there
  is only the report, neither model uses it now). `hgb` treats Unknown as missing, so the model partly learned what
  a blank subgenre means in older films. A training-only check: does a blank subgenre track the year, or the movie's
  size within a year?
- **Widened grid (done):** box office CV RMSE 1.0739 -> 1.0659 (latest fold 1.1185 -> 1.1141), best learning rate
  0.01, 1,000 iterations, 15 leaves, minimum leaf 40, L2 1.0; critic 21.852 -> 21.736 (22.798 -> 22.694), best
  0.03, 400, 15, 80, L2 0.0; weekly points 1,215 -> 1,224 (gap +0.265 [0.214, 0.319]). Several bests are on the new
  grid's edges again (box office learning rate and minimum leaf; critic iterations, leaves and minimum leaf), so
  one more widening is due once the subgenre question is settled.
- **Subgenre (done, dropped from both models):** the blank is hindsight. Unknown-subgenre movies grossed 0.02x
  known ones of the same year, and still 0.14x within the same year and known-budget band (0.04-0.07x in the top
  two bands). The flag alone explains 49% of within-year log gross variance (budget bands 57%, genre 27%, the
  known subgenres 24% of theirs). Blanks fade from 30-40% in the early 2000s to 7-11% in 2021-2023 and 0.9% in 2026,
  so the holdout would have few. Dropping it: box office CV RMSE 1.0659 -> 1.2028 (latest fold 1.1141 -> 1.2040),
  the honest level, with `dist_log_gross` and the budget now the top inputs; critic 21.736 -> 21.817 (22.694 ->
  22.802); weekly points 1,224 -> 1,213 and box office top1 0.684 -> 0.680, so the leak inflated RMSE but hardly
  helped the picks (blank-subgenre films are never a week's top). The box office choices made earlier in this step
  (half-life, drops) were judged with the leak in; the picks never moved, so they stand.
- **Blank inputs check (`modeling/check_blanks.py`, was `check_subgenre.py`):** the same checks for each blank in
  `BLANKS`: subgenre, median-filled budget (`budget_missing`), Unknown-only distributor, and Unknown source,
  production method or creative type. Training outcomes only.
- **Blank inputs results:** a missing budget also marks small films (0.14x within year and genre; the flag alone
  explains 29.6% of within-year variance), but unlike subgenre it doesn't fade: 17-25% before 2020, 28-34% in
  2020-2023, and 32.0%, 32.6%, 32.5% in the holdout's 2024, 2025, 2026. Films from 2024 have had two more years to
  get a budget reported than 2026's, yet are blank as often, so budgets aren't filled in later for the ones that
  did well: the blank is set around release, when a booker can see it (no reported budget = a small or foreign
  release), and the latest CV fold already has the holdout's share. Unknown-only distributor: 4.1% of training
  (9% in 2000-04, then 1.5-4.5%), 2.7% of the holdout, explains 6.4%; kept (only the `dist_*` track records are
  blank for it). Unknown source, production method or creative type: 3.0% of training, none since 2020 and none in
  the holdout, explains 5.4%; kept, as the holdout can't hit that branch.
- **Budget without the flag (done, flag kept):** against `subgenre: dropped (both models)`. Leaving out
  `budget_missing` (the model gets the median-filled budget as if real): box office 1.2028 -> 1.2053 (latest fold
  1.2040 -> 1.2138), but `comp_budget_vs_top` jumped to the second input (+0.196), because it is still blank for
  filled budgets, so the flag only moved. With the `comp_*` columns ranking filled budgets too (no input shows a
  filled budget): box office 1.2410 (1.2343), critic 21.817 -> 21.858, weekly points 1,213 -> 1,196 (gap +0.233,
  the lowest of the step). The blank is knowable before release and costs 0.04 RMSE to hide, so `budget_missing`
  and the blanked budgets stay as they were. (The `COMPETITION_FILLED_BUDGETS` option used for run 2 was removed.)
- **Grid 2 (queued):** both scripts' `PARAM_GRIDS["hgb"]` widened again around the first widened grid's best (box
  office: learning rate 0.005/0.01/0.02, 1000/2000 iterations, 15/31 leaves, minimum leaf 20/40, L2 0.3/1.0;
  critic: 0.03/0.05, 200/400/800, 15/31, 80/160, L2 0/1; 48 settings each), against `subgenre: dropped (both
  models)`.
- **Grid 2 results (done):** box office CV RMSE 1.2028 -> 1.1996 (latest fold 1.2040 -> 1.2017), critic 21.817 ->
  21.811 (22.802 -> 22.672), weekly points 1,213 -> 1,222 (gap +0.263 [0.212, 0.314]). Within noise of the first
  widened grid, so tuning is done. These are the mk2 models: the scripts' `EXCLUDE_COLUMNS`, `SAMPLE_WEIGHTS` and
  `PARAM_GRIDS` as committed. Next: score the holdout once (scripts, not the runner).
- **Drop what has no effect.** Step 3's importance lists (last fold only, so noisy) had these at or below 0: for box office `is_uk`, `is_performance`, `is_anime`, `genres`, `social_setting`, `geographical_setting`, `companies` and `source`; for critic score `is_franchise`, `is_event`, `is_anime`, `social_setting`, `geographical_setting`, `time_period_setting`, `num_languages` and `source`. `opened_limited` barely helps box office (+0.015 ± 0.011) but is the third input for critic score.
- **Combine the rare category flags (done, dropped instead).** `is_re_release` (about 6 training movies), `is_event` (about 23) and `is_performance` (about 41) are fewer than the minimum leaf size (40), so a tree can never split on them. The combined `is_special_release` flag scored 0 in every fold too (round 1), so it was removed from `features.py` and all four flags are left out. The flags stay in the data for the budget rules and the critic score target.
- **Gen 2 follow-ups.** Candidates from the gen 2 runs (importances are the latest fold only, so noisy):
  `comp_*` except `comp_budget_vs_top` (near 0), `franchise_entries` (0), `dist_movies_recent` and
  `dist_years_active` for box office (below 0), `company_log_gross`, `composer_log_gross` and
  `cinematographer_log_gross` for box office (below 0), `lead_*`/`cast_*` (small; try the top 3 cast),
  `market_*` with and without `release_year`, `holiday` vs `school_status`.
- **Critic score fold spread.** With the crew track records, critic CV RMSE rose (22.09 -> 22.36) and its fold std
  doubled (folds 3-4 worse by 1-2 points) while its within-week ranking improved. Checked: on reviewed movies only
  (`actual > 0`) the folds are 20.05, 19.36, 22.16, 21.53, 20.85 (all folds: 21.28, 20.45, 23.63, 23.35, 23.09), with
  45, 49, 31, 44, 49 unreviewed movies. The 0s add 1-2 points to every fold, but folds 3-4 stay the worst and don't
  have more unreviewed movies, so they don't explain the spread. Next: rerun without the crew critic columns
  (`<group>_critic_score` for the crew groups) and compare the per-fold RMSE; also note the critic grid's best L2
  moved from 1.0 to 0.0 in this run.
- **Franchise hindsight check.** Look at the movies `franchise_known` treats as originals for real sequels the rule
  misses. All of them are now written to `modeling/output/franchise_originals.csv` on every model run. The sample
  data already shows one: "Return to Silent Hill" (no number in the title, no sequel label).
- **Widen the `hgb` grids.** Every best setting in step 3 was on the edge of its grid (learning rate 0.03, 500 iterations, 15 leaves, minimum leaf 40, L2 1.0), so the best may lie outside. Do it after the inputs are simplified. Queued: each model script's `PARAM_GRIDS["hgb"]` is now 48 settings around the pinned best (box office: learning rate 0.01/0.03, 500/1000/2000 iterations, 7/15 leaves, minimum leaf 40/80, L2 1/3; critic: 0.01/0.03, 100/200/400, 7/15, 40/80, L2 0/1). The runner runs the final inputs pinned first (the reference), then with these grids. If a best is on an edge again, widen once more.

## Training data
Done first, before the simplification runs. Fit weights are `SAMPLE_WEIGHTS` in each model script and
`BOX_OFFICE_WEIGHTS`/`CRITIC_SCORE_WEIGHTS` in `add_to_registry.py` (`training.sample_weights`): only fitting is weighted,
the scores stay unweighted, and the registry logs them (`sample_weights`).
- **COVID years:** drop 2020-2021 from training or flag them. `covid_weight` (0 = left out of fitting). Note: no CV
  fold trains on 2020-2021 (the latest fold trains to 2019-09 and scores 2019-09 to 2023-12), so CV can't measure this
  setting or a COVID flag; only the final model's refit sees those years. Needs its own check (e.g. one extra fold that
  trains to 2021-12 and scores 2022-2023) or a decision on principle.
  Skipped for now.
- **Weight recent years more** (`sample_weight`). `half_life_years`, counted back from each fit's latest movie, weights
  scaled to mean 1 so `l2_regularization` keeps its strength. **Done: box office 8 years, critic score none.**

  | Run (both models weighted) | Box office CV RMSE (latest fold) | Critic CV RMSE (latest fold) | Critic week spearman | Weekly points (gap) |
  |---|---|---|---|---|
  | Reference, no weights | 1.0846 (1.1394) | 22.477 (23.297) | 0.577 | 1,216 (+0.256) |
  | half-life 16y | 1.0848 (1.1571) | 22.553 (23.266) | 0.582 | 1,222 (+0.263) |
  | half-life 8y | **1.0800 (1.1325)** | 22.579 (23.257) | 0.582 | 1,227 (+0.268) |
  | half-life 4y | 1.0847 (1.1437) | 22.586 (23.392) | 0.588 | 1,226 (+0.267) |

  Box office: 8 years is the only half-life past the keep rule (-0.0046), better on folds 2-5 and slightly worse on
  fold 1 (1.179 -> 1.188), where the fits cover only about 4 years. 16 and 4 are flat, so part of the gain may be
  noise, but it is the best on both the mean and the latest fold. Critic score: every half-life raised CV RMSE by
  0.08-0.11 (over the 0.05 limit), while the within-week ranking rose a little (+0.005 to +0.011), the same pattern as
  the crew track records. Kept unweighted. Weekly point changes are all inside the reference's gap interval
  [0.205, 0.307]. `box_office_model.py`'s `SAMPLE_WEIGHTS` and the runner use 8 years for box office from here on.
- **Re-releases out of the critic score target (done in code, needs `make_final_dataset.py` rerun):** a re-release's
  reviews are the original film's, so it now gets `critical_score` 0 like an unreviewed movie (it can't be the week's
  critic top) and is left out of the percentile ranks. Metascore or Rotten Tomatoes was already required (unreviewed
  movies get 0). 11 movies in the full data (`make_final_dataset.py` report); track records that use critic scores
  change slightly too. Rebuilt and run as `simplify: reference (pinned grid, all-fold importances, re-releases out of
  critic target)`: against the crew and company run (same pinned settings, same 5,860 training movies) box office CV
  RMSE 1.0782 -> 1.0846 (latest fold 1.1458 -> 1.1394), critic 22.359 -> 22.477, weekly points 1,227 -> 1,216. That
  is the new baseline. The box office shift is larger than 11 re-releases alone would explain, so the rebuild may have
  picked up other edits made since the last `final_dataset.csv` (overrides, aliases).
- **Critic score target:** the holdout median is higher than training (56.7 vs 49.2). Check drift by year and source, and the fan-driven releases (concerts, anime) with only IMDb scores. Options: rank scores within release year, require Metascore or Rotten Tomatoes, weight by `critical_score_count`, adjust IMDb by film age. Leave re-releases out of the target.

## Holdout
- **Score the holdout once, at the end of mk2 (done, `mk2 final: holdout`).** 704 movies, 2024-01-05 to 2026-11-06.

  | | CV (latest fold) | Holdout |
  |---|---|---|
  | Box office RMSE (log) | 1.1996 (1.2017) | 1.001 |
  | Box office R2 (log) | 0.744 | 0.695 |
  | Box office median error factor | 1.93x | 1.81x |
  | Critic RMSE | 21.81 (22.67) | 26.57 (640 settled movies) |
  | Critic R2 | 0.408 | 0.231 |
  | Critic mean error | | +5.05 (predicts too high) |

  Weekly picks (134 weeks): model 182 of 257 points vs baseline 156 (skill 0.48 vs 0.30), won 37, tied 84, lost
  13, gap +0.19 per week [+0.07, +0.31] (CV: +0.26). Top critic score booked 66% of weeks vs 37%; top grosser 75%
  vs the baseline's 83% (two big-budget shots), but with one pick each the model's 69% beats the biggest budget's
  59%. Without expansions: the same gap (+0.19 [+0.06, +0.31]).
  - Box office held up: lower RMSE than CV with a slightly lower R2, so the holdout's grosses are less spread out
    (fewer micro-releases) and the model explains about the same share.
  - Critic score's level is off (RMSE +5, mean error +5), but its within-week ranking still won the critic point
    far more often than the baseline. Likely causes, to check in mk3 (holdout outcomes may be read now): more
    unreviewed movies (score 0) the model doesn't predict as 0, and the score drift by year noted under Training
    data. Compare the error on reviewed and unreviewed holdout movies.
  - No mk1 holdout score is on record (mk1's registry rows are CV on the opening weekend target, not comparable).

- **Fresh test set:** movies released after November 2026, scraped later.

## mk3
- **Minimal models.** The weekly picks never left the noise band in the simplification step (1,196-1,245 points),
  and many kept columns were kept on differences of about 0.003, a thirtieth of the fold spread. On CV only: a box
  office model on its top ~10 inputs (distributor track record, budget, `budget_missing`, `opened_limited`,
  `comp_budget_vs_top`, ...) and a critic model on its top ~12, against the mk2 models. Switch if RMSE stays
  within the keep/drop limits and the weekly points inside the gap interval. Fewer inputs also means fewer places
  for hindsight like `subgenre`'s to hide. Also test `release_year` alone (its importance is 0 by construction) and
  critic's `social_setting`, never tested on its own.
- **Critic score level:** see the holdout notes above (overpredicts by 5 points).

## More targets (later)
- **Total box office** and **legs** models, new releases only. They show what opening weekend misses: films that open modestly and hold for weeks.

## Gen 2 models
- Random forest as another `MODEL` option, if needed for comparison.
- Widen the `hgb` grid once the features settle.

## Code
- **Deduplicate the import scripts:** shared `read_csv`, `write_csv`, `data_file`, `movie_year` and `extract_imdb_id`.

## Not planned for mk2
- **Pre-release interest:** Wikipedia page views before release (from July 2015 on).
