# Future Enhancements

Planned for mk2 unless marked otherwise.

## Data
- **Distributor and release type:** add them to `data/import/get_box_office.py`. The Numbers' weekend chart lists the distributor, and the movie page's "Domestic Releases" line may also give the release type (Wide, Limited, IMAX, ...); check the page. Distributor should be one of the strongest box office predictors, and release type is known months before release, unlike `opening_theaters`. Both need a re-scrape, since the page cache is cleared after each weekend.

- **Budget fill:** `make_final_dataset.py` fills a missing budget with the year + genre median, and TMDB's Animation and Family map to Adventure, whose median is a blockbuster budget. Small anime imports and kids' films end up "big budget" (in the sample, three Adventure films with no budget, including a Slime anime and Charlie the Wonderdog, get $110M). Options: fill from a closer group (e.g. year + genre + original language, or only other films that are also missing a budget), or for gen 2 leave it blank: `HistGradientBoostingRegressor` handles missing values itself, and `budget_missing` still marks them.

- **Accurate budgets:** some known budgets look wrong in the holdout picks (Eephus above Mickey 17, YOLO above Kung Fu Panda 4, The Oath above The Boy and the Heron). Check for bad TMDB matches and budgets in a foreign currency (TMDB's are often in the local currency). A second source to compare against, such as Wikidata's cost property (P2130, which records the currency), would let disagreements of 2x or more be flagged for review.

- **More critic scores:** OMDb is the only source of Metascore and Rotten Tomatoes scores, and many movies have neither (`critical_score_count` = 1, IMDb only). Look for another source of those two scores (for example Wikidata, or the sites themselves if their terms allow it), so more movies have a real critic score. This matters most for the critic score target below.

- **Movie category:** label each movie as a new release, a re-release (anniversary or return to theaters), a concert or performance film, or an event screening (fan events, anime TV compilations, one-night showings). Today these are mixed together: re-releases carry a classic film's IMDb rating, and concert films get high scores from a small fan audience. Possible signals:
  - Re-release: the year in `movie_key` well before `chart_date` (e.g. `...(1977)` on a 2026 chart). The Numbers' inflation-adjusted box office for these is likely the film's lifetime total, not the re-release run; see the box office target below.
  - Concert or performance: The Numbers' genre (Concert/Performance), TMDB genres Music with Documentary.
  - Event screening: distributor (e.g. Fathom Events, Trafalgar Releasing), very short runs, few theaters.

  Use it as a model input and to decide which movies count for each target (e.g. leave re-releases out of the critic score target). Re-releases and events stay in the data: they are real booking options for a theater.

- **Box office target: first 3 weekends from the weekend charts.** The movie page's total doesn't fit re-releases (lifetime total) and is also not what a booker needs (a film's whole run, including weeks after a theater has moved on). Instead, have `get_box_office.py` save every row of every weekend chart (not only the "(new)" ones) to a second file: movie, chart date, weekend gross, theaters. The chart pages are already fetched for the walk, so this costs no extra requests. Then the target is the sum of a movie's weekend grosses on its first 3 charts from `chart_date`, inflation-adjusted with the yearly factor from `initial_cleaning.py`.
  - Re-releases: counts only this run, since it starts from the re-release's `chart_date`.
  - Events: a one-weekend event counts its one weekend, which is all a theater could earn from it.
  - Limited releases that expand later: score low, which is right for a booker, who can't get a platform release in its first weeks anyway.
  - Weekend grosses leave out weekdays, which is fine for ranking movies against each other. Week 2 and 3 theater counts are outcomes, so they are only for building the target, never inputs.

  Check against the current target on movies where both should agree (new wide releases): the two should rank them almost the same. `opening_weekend` alone was considered, but it misses holds (a film that opens second and then leads for weeks), and it has the same limited-release problem with no way out of it.

## Gen 2 features
- **Track records:** average earlier box office (and critic score) of each movie's cast, directors and writers (TMDB person ids), production companies, and franchise. Franchise is likely the strongest of these. All of it comes from data already collected.
  - Only count movies released at least 12 weeks before the one being predicted (`STILL_IN_RELEASE_WEEKS`), since a movie released 3 weeks earlier doesn't have its final box office yet. Using later movies leaks the answer.
  - Add a count of earlier movies next to each average, and leave the average blank when there are none. The data starts in 2000, so early movies have little history.
  - Compute them on the whole dataset in date order, before the holdout split.
- **Competition:** the number of other wide releases in a 3-week window (the previous, current and next weekend). Wide releases are dated months ahead (dates can still move), while small limited releases are often set only weeks ahead, so count only wide ones.
  - "Wide" needs a definition known before release: the release type from the re-scrape (Data above) if it has one, else The Numbers' usual cutoff of 600+ opening theaters. `opening_theaters` itself is announced late, but whether a film goes wide is known long before.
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
- **Score the holdout once, at the end of mk2.** Choose features and settings on cross-validation scores only. If the holdout is checked after every change, the changes that happen to suit those 10% of movies get kept, and its score stops being a fair estimate. The working rule is in `.kiro/steering/holdout.md`.
- **Fresh test set:** movies released after the current data ends (November 2026), scraped once their runs finish (12+ weeks), were never seen during development. Scoring on them is the cleanest final check.

## More targets (later)
- **Opening weekend model:** `inflation_adjusted_opening_weekend`, a separate script like `box_office_tree.py`. It is skewed the same way, so predict its log.
- **Legs model:** `legs` (domestic total / opening weekend, about 1 to 11), a separate script. Not heavily skewed, so it can be modeled directly.

How they help the comparison: total box office mixes two things a booker decides separately, how big a film opens (how many screens to give it on day one) and how long it holds (whether to keep it in week 2, 3, 4). A front-loaded franchise film and a slow word-of-mouth hit can end with the same total. Separate models would show which part the box office model gets wrong, e.g. whether its misses are films that won on legs, which pre-release data can't easily see. `evaluate.py` could also score a "top opening weekend" goal, which is closer to what a booker sees first.

## Gen 2 models
- Random forest and gradient boosting (e.g. `HistGradientBoostingRegressor`, which handles categories and missing values natively) in place of the single decision tree.
- Re-run `modeling/evaluate.py` (week-by-week picks vs the biggest-budget baseline) for each new model.
- Keep a results table: the cross-validation score and `evaluate.py` points after each feature group or model is added, to show what each change contributed.

## Code
- **Deduplicate the import scripts:** `get_ratings.py`, `get_movie_info.py`, `fix_matches.py` and `get_box_office.py` each have their own copies of `read_csv`, `write_csv`, `data_file`, `movie_year` and `extract_imdb_id`. Move them into one shared module.

## Not planned for mk2
- **Pre-release interest:** Wikipedia page views in the weeks before release (Wikimedia pageviews API, from July 2015 on; articles found from IMDb ids through Wikidata). A measure of interest before release rather than a description of the film.
