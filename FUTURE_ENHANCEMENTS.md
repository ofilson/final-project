# Future Enhancements

## Data
- **Distributor:** add it to `data/import/get_box_office.py`. The Numbers' weekend chart already lists it, and it should be one of the strongest box office predictors.

- **Budget fill:** `make_final_dataset.py` fills a missing budget with the year + genre median, and TMDB's Animation and Family map to Adventure, whose median is a blockbuster budget. Small anime imports and kids' films end up "big budget" (in the sample, three Adventure films with no budget, including a Slime anime and Charlie the Wonderdog, get $110M). Fill from a closer group instead, e.g. year + genre + original language, or only from other films that are also missing a budget. Some known budgets also look wrong in the holdout picks (Eephus above Mickey 17, YOLO above Kung Fu Panda 4, The Oath above The Boy and the Heron): check for bad TMDB matches or budgets in a foreign currency.

## Gen 2 features
- **Star power:** average earlier box office of each movie's cast, directors and writers, using TMDB person ids. Could do this for awards/critic score in addition to box office or combine into one. 
- **Studio track record:** the same for production companies.
- **Franchise track record:** how earlier movies in the franchise did.
- **Production detail allowlist:** `production_detail` is dropped in gen 1 because many labels are only known after release ("Famously Bad"). A hand-picked list of labels known before release (Remake, Reboot, Legacy Sequel, Live Action Remake, Found Footage, Anime, ...) could bring the useful part back.
- **Keywords:** a few hand-picked `tmdb_keywords` flags. They are user-tagged and many appear after release, so pick with care. Unlikely to do anything with these, but feel free to take a look.
- **Holiday window flag:** release near Thanksgiving, Christmas, July 4th, etc. (gen 1 only has the month).

Track-record features must only use movies released *before* the one being predicted, or they leak the answer.

## Training data
- **COVID years:** drop 2020–2021 from training, or add a flag for them. Those years have 88 and 132 movies (about 250 in a normal year), and their box office reflects theater closures, not the films.
- **Weight recent years more:** give newer movies more weight in training (`sample_weight`), since the recent market (smaller films, shorter theatrical windows) differs from the 2000s.
- **Critic score by year:** the gen 1 critic score tree predicts 5 points too low on the holdout (median `critical_score` 49.2 in training, 56.7 in the holdout). Print the median score per year, split by source (IMDb, Metascore, Rotten Tomatoes), to see why.
- **Critic score source:** many weekly top `critical_score` movies are concert films, fan-driven releases and anime with only an IMDb rating (`critical_score_count` = 1), so a high percentile from a small fan audience counts as critical acclaim. The critic score model partly learns "pick the concert film". Options: require a Metascore or Rotten Tomatoes score for the target, or weight the sources by `critical_score_count`.
- **IMDb rating drift:** early IMDb voters are mostly fans, so ratings of recent films may start high and fall over the following years. If the per-year check shows this, options are to leave out IMDb for recent films, adjust ratings by film age, or re-pull ratings later.

## More targets
- **Opening weekend model:** `inflation_adjusted_opening_weekend`, a separate script like `box_office_tree.py`. It is skewed the same way, so predict its log.
- **Legs model:** `legs` (domestic total / opening weekend, about 1 to 11), a separate script. Not heavily skewed, so it can be modeled directly.

## Gen 2 models
- Random forest and gradient boosting (e.g. `HistGradientBoostingRegressor`, which handles categories natively) in place of the single decision tree.
- Re-run `modeling/evaluate.py` (week-by-week picks vs the biggest-budget baseline) for each new model.
