# Future Enhancements

Planned for mk2 unless marked otherwise. Finished items are listed first.

## Done in mk2
- **Opening weekend target:** `box_office_model.py` predicts `inflation_adjusted_opening_weekend`, and `evaluate.py` scores the week's top opening weekend. It is the gross on the weekend chart where the movie was new, so it is this run's for re-releases and events too; the movie page's total is likely a re-release's lifetime total. Accepted downsides: limited releases that expand later open small (rarely the week's top grosser, and more likely caught by the critic score model), films that hold for weeks are undervalued (see the legs model under More targets), and one-night weekday events may show little for the weekend.
- **Holdout pinned to a date:** `HOLDOUT_START` in `features.py`. Cross-validation folds now split on whole weekends too (`weekend_folds`).
- **Gradient boosting:** `MODEL = "hgb"` in both model scripts (`HistGradientBoostingRegressor` with native categories); `"tree"` is the gen 1 baseline.
- **Step 2, data fixes** (checked against `data/prep/review_data.py` on the real data):
  - Movie category flags `is_re_release`, `is_performance`, `is_event`, `is_anime` (`data/prep/categories.py`), model inputs. Re-release needs a key year 5+ years old (2-4 were mostly late US releases of foreign films) or the same `movie_key` opening a year+ later. Music documentaries without a concert word in the title aren't performances; compilations only count as events with mixed genres (Oscar shorts, not Movie 43). Single fixes go in `data/prep/category_overrides.csv`.
  - Re-entries dropped: the same `movie_key` opening again within a year (e.g. Gemma Bovery three times) is the same film with the same scores.
  - Budgets treated as missing: re-releases and events (the original film's budget, or a wrong match such as the Harry Potter IMAX Marathon), TMDB placeholders under $10,000, and `data/prep/budget_overrides.csv`.
  - Gradient boosting sees median-filled budgets as blank; the tree and the baseline still use the median.
  - `EXCLUDE_COLUMNS` in both model scripts, and `cv_rmse_last_fold` (2019-2023) in the results, for comparisons like dropping `subgenre`, which is blank for 20-39% of movies before 2020 and 1-10% after.
  - Left for step 4: TMDB budgets of non-English films (354) may be in local currency, but most large ones look plausible (RRR, Kalki); check them against Wikidata.
- **Within-week ranking score:** both model scripts report and log how well each week's releases are ranked against each other (rank correlation and top pick right), since the weekly picks depend on that rather than on RMSE over all movies.
- **Results table:** real-data runs append to `modeling/results/cv_scores.csv` and `modeling/results/weekly_picks.csv`. `evaluate.py` scores out-of-fold predictions on training weekends by default (`EVALUATE_ON = "cv"`), so weekly picks can be compared without the holdout.

- **Movies still in release kept:** their opening weekend is final, so `make_final_dataset.py` keeps them with `still_in_release` = True. They all fall after `HOLDOUT_START`, so they only add to the holdout; training is unchanged (critic score ranks and budget/runtime medians are computed from movies out of release, and these movies are placed against them). Their critic scores may still change, so they are left out of the critic score holdout metrics, and `evaluate.py` only scores the critic score goal in weeks where every movie is out of release.

Track-record features built on opening weekends only need the earlier movie to have opened, not the 12-week gap (critic score track records still need it).

## Data
- **Budget fill:** `make_final_dataset.py` fills a missing budget with the year + genre median, and TMDB's Animation and Family map to Adventure, whose median is a blockbuster budget. Small anime imports and kids' films end up "big budget" (in the sample, three Adventure films with no budget, including a Slime anime and Charlie the Wonderdog, get $110M). Options: fill from a closer group (e.g. year + genre + original language, or only other films that are also missing a budget), or for gen 2 leave it blank: `HistGradientBoostingRegressor` handles missing values itself, and `budget_missing` still marks them.

- **Accurate budgets:** some known budgets look wrong in the holdout picks (Eephus above Mickey 17, YOLO above Kung Fu Panda 4, The Oath above The Boy and the Heron). Check for bad TMDB matches and budgets in a foreign currency (TMDB's are often in the local currency). A second source to compare against, such as Wikidata's cost property (P2130, which records the currency), would let disagreements of 2x or more be flagged for review.

- **More critic scores:** OMDb is the only source of Metascore and Rotten Tomatoes scores, and many movies have neither (`critical_score_count` = 1, IMDb only). Look for another source of those two scores (for example Wikidata, or the sites themselves if their terms allow it), so more movies have a real critic score. This matters most for the critic score target below.

- **Movie category:** label each movie as a new release, a re-release (anniversary or return to theaters), a concert or performance film, or an event screening (fan events, anime TV compilations, one-night showings). Today these are mixed together: re-releases carry a classic film's IMDb rating, and concert films get high scores from a small fan audience. Possible signals, all from data already collected:
  - Re-release: the year in `movie_key` well before `chart_date` (e.g. `...(1977)` on a 2026 chart).
  - Concert or performance: The Numbers' genre (Concert/Performance), TMDB genres Music with Documentary.
  - Event screening: event companies in `companies` (e.g. Fathom Events, Trafalgar Releasing) if TMDB lists them, title patterns ("Oscar Shorts", "Anniversary", "Live"), and few opening theaters with a short runtime or a TV-series source.

  Use it as a model input and to decide which movies count for each target (e.g. leave re-releases out of the critic score target). Re-releases and events stay in the data: they are real booking options for a theater.

## Gen 2 features
- **Track records:** average earlier opening weekend (and critic score) of each movie's cast, directors and writers (TMDB person ids), production companies, and franchise. Franchise is likely the strongest of these. All of it comes from data already collected.
  - Only count movies released before the one being predicted, and for critic scores at least 12 weeks before (`STILL_IN_RELEASE_WEEKS`), since recent scores are still settling. Using later movies leaks the answer.
  - Add a count of earlier movies next to each average, and leave the average blank when there are none. The data starts in 2000, so early movies have little history.
  - Compute them on the whole dataset in date order, before the holdout split.
- **Competition:** the number of other wide releases in a 3-week window (the previous, current and next weekend). Wide releases are dated months ahead (dates can still move), while small limited releases are often set only weeks ahead, so count only wide ones.
  - "Wide" here is The Numbers' usual cutoff of 600+ opening theaters. `opening_theaters` itself is announced late, but whether a film goes wide is known long before.
  - A count shared by every movie in a week can't change which of them ranks first, so on its own it helps the box office estimate (RMSE) more than `evaluate.py`'s weekly picks. For the picks, add movie-relative versions: this movie's budget rank among the wide releases in the window, and the number of competitors aimed at the same audience (same genre, or G/PG films for family films).
- **Production detail allowlist:** `production_detail` is dropped in gen 1 because many labels are only known after release ("Famously Bad"). A hand-picked list of labels known before release (Remake, Reboot, Legacy Sequel, Live Action Remake, Found Footage, Anime, ...) could bring the useful part back.
- **Holiday window flag:** release near Thanksgiving, Christmas, July 4th, etc. (gen 1 only has the month).

## Training data
- **COVID years:** drop 2020–2021 from training, or add a flag for them. Those years have 88 and 132 movies (about 250 in a normal year), and their box office reflects theater closures, not the films.
- **Weight recent years more:** give newer movies more weight in training (`sample_weight`), since the recent market (smaller films, shorter theatrical windows) differs from the 2000s.
- **Critic score target:** the gen 1 critic score tree predicts 5 points too low on the holdout (median `critical_score` 49.2 in training, 56.7 in the holdout). Likely causes, to check together:
  - Drift by year: print the median score per year, split by source (IMDb, Metascore, Rotten Tomatoes). Early IMDb voters are mostly fans, so recent films may start high and fall over the following years.
  - Source: many weekly top `critical_score` movies are concert films, fan-driven releases and anime with only an IMDb rating, so the model partly learns "pick the concert film". The movie category above helps here.

  Options: rank each score among movies from the same release year instead of across all years; require a Metascore or Rotten Tomatoes score for the target; weight the sources by `critical_score_count`; leave out IMDb for recent films or adjust it by film age.

## Holdout
- **Score the holdout once, at the end of mk2.** Choose features and settings on cross-validation scores only. If the holdout is checked after every change, the changes that happen to suit those 10% of movies get kept, and its score stops being a fair estimate. The working rule is in `.kiro/steering/holdout.md`; the final run sets `SCORE_HOLDOUT = True` in both model scripts and `EVALUATE_ON = "holdout"` in `evaluate.py`.
- **Fresh test set:** movies released after the current data ends (November 2026), scraped later, were never seen during development. Scoring on them is the cleanest final check.

## More targets (later)
- **Total box office model:** `inflation_adjusted_domestic_box_office`, the gen 1 target, for new releases only (re-releases carry lifetime totals).
- **Legs model:** `legs` (domestic total / opening weekend, about 1 to 11), a separate script. Not heavily skewed, so it can be modeled directly. New releases only, for the same reason.

How they help the comparison: opening weekend shows how big a film opens (how many screens to give it on day one) but not how long it holds (whether to keep it in week 2, 3, 4). A front-loaded franchise film and a slow word-of-mouth hit can open very differently and end with the same total. A legs model would show which films the opening weekend model undervalues, and whether pre-release data can see that at all.

## Gen 2 models
- Random forest as another `MODEL` option, if gradient boosting needs a comparison.
- Widen the `hgb` grid once the features settle (it is small for now so runs stay quick).

## Code
- **Deduplicate the import scripts:** `get_ratings.py`, `get_movie_info.py`, `fix_matches.py` and `get_box_office.py` each have their own copies of `read_csv`, `write_csv`, `data_file`, `movie_year` and `extract_imdb_id`. Move them into one shared module.

## Not planned for mk2
- **Distributor and release type:** both would need a re-scrape of every weekend. The Numbers' weekend chart lists the distributor, and the movie page's "Domestic Releases" line may give the release type (Wide, Limited, IMAX, ...). Worth adding to `get_box_office.py` for data scraped from now on (a fresh test set, later updates), since it costs nothing extra there.
- **Pre-release interest:** Wikipedia page views in the weeks before release (Wikimedia pageviews API, from July 2015 on; articles found from IMDb ids through Wikidata). A measure of interest before release rather than a description of the film.
