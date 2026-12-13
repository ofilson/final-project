# Movie booking models

Predicts, before release, how a movie will do at the domestic box office and with critics, so a
theater can choose which new releases to book. Each week the models pick 2 of that weekend's new
releases (the likely top grosser and the likely best reviewed), and `modeling/evaluate.py` compares
those picks with simply booking the 2 biggest budgets.

Data covers new releases on The Numbers' weekend charts from 2000 on, with ratings from OMDb
(IMDb, Metascore, Rotten Tomatoes) and details, cast and crew from TMDB.

## How to reproduce the main results

The report's results need only `data/final_dataset.csv`. It is not committed (see `.gitignore`), so either
put the copy submitted with the report at that path, or rebuild it with steps 1-6 of the pipeline below
(API keys needed; OMDb's free tier makes step 2 take several days).

1. **Environment.** `docker compose run --rm app` (Python 3.12, the pinned `requirements.txt`), or
   `pip install -r requirements.txt` in a Python 3.12 environment. Run everything from the repo root.
2. **Train both models and score the holdout.** In `modeling/box_office_model.py` and
   `modeling/critic_score_model.py` set `SCORE_HOLDOUT = True`, then run:
   ```bash
   python modeling/box_office_model.py
   python modeling/critic_score_model.py
   ```
   Each runs a grid search with 5 time-ordered folds on the movies booked before 2024-01-01, refits on
   all of them and scores the holdout (2024-01-01 on). Expected: box office CV RMSE (log) 1.1996, holdout
   1.001; critic score CV RMSE 21.81, holdout 26.57.
3. **Compare with the budget baseline on the holdout (report Table 1).** In `modeling/evaluate.py` set
   `EVALUATE_ON = "holdout"`, then run `python modeling/evaluate.py`. Expected over 134 weeks: model 182
   points, baseline (the 2 biggest budgets) 156, random 112.3; mean gap +0.19 points a week, 95% interval
   +0.07 to +0.31; top critic score booked 66% vs 37%, top grosser 75% vs 83% (2 picks) and 69% vs 59%
   (1 pick each). With `EVALUATE_ON = "cv"` (the default) it scores the cross-validation weeks instead:
   1,222 vs 991 points over 879 weeks.
4. **Slices (report Tables 2-3).** `python modeling/slices.py` (cross-validation weeks by default).
5. **Recommendation confidence tiers.** `python modeling/thresholds.py`, with `CHECK_ON_HOLDOUT = True`
   to check the tiers on the holdout.

The committed results to compare against are in `modeling/results/`: `cv_scores.csv` (rows
`mk2 final: holdout`) and `weekly_picks.csv` (rows `grid 2: widened again (no subgenre)` for CV and
`mk2 final: holdout (random rates)` for the holdout). Real-data runs append rows to these files; `git
restore modeling/results/` undoes that. Console output and predictions go to `modeling/output/` (not
committed). To check that the code runs without the real data, set `IS_SAMPLE_RUN = True` in the scripts
above: they then use the small committed `data/sample_data/sample_final_dataset.csv` (the numbers won't
match the report).

How the choices behind these models were made (every run, what was kept or dropped, and why) is in
`FUTURE_ENHANCEMENTS.md`.

## Setup

Everything runs in a Docker container (Python 3.12):

```bash
docker compose run --rm app
```

The repo is mounted at `/app`, so edits on your machine show up in the container. VS Code can also
open the folder in the dev container (`.devcontainer/`).

To add a package, add it to `requirements.txt` with a pinned version, then run
`docker compose build`.

API keys go in a `.env` file in the repo root (it is not committed):

```
OMDB_API_KEY=...
TMDB_READ_ACCESS_TOKEN=...   # or TMDB_API_KEY=...
```

## Pipeline

Run the scripts from the repo root, in this order. Each has a settings block at the top; set
`IS_SAMPLE_RUN = True` to use the small committed copies in `data/sample_data/` instead of the real
files.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1. Box office | `data/import/get_box_office.py` | The Numbers | `data/box_office.csv` |
| 1b. Weekend charts | `data/import/get_weekend_charts.py` | The Numbers | `data/weekend_charts.csv` |
| 2. Ratings | `data/import/get_ratings.py` | `box_office.csv`, OMDb | `ratings.csv`, `movie_data.csv`, `skipped.csv`, `not-found.csv` |
| 2b. Release info | `data/import/get_release_info.py` | `movie_data.csv`, The Numbers | `release_info.csv` |
| 2c. Wide weekends | `data/prep/make_wide_weekends.py` | `movie_data.csv`, `weekend_charts.csv`, `release_info.csv` | `wide_weekends.csv` |
| 3. Movie info | `data/import/get_movie_info.py` | `movie_data.csv`, TMDB | `info.csv`, `tmdb_not_found.csv`, `movie_data.csv` |
| 3b. Critic scores | `data/import/get_critic_scores_wikidata.py` | `movie_data.csv`, Wikidata | `wikidata_scores.csv` |
| 4. Clean | `data/prep/initial_cleaning.py` | `movie_data.csv`, `wide_weekends.csv`, `wikidata_scores.csv` | `movie_data_cleaned.csv` |
| 5. Fix matches | `data/import/fix_matches.py` | the import files | `match_review.csv`, then the fixed import files |
| 6. Final dataset | `data/prep/make_final_dataset.py` | `movie_data_cleaned.csv` | `final_dataset.csv` |
| 7. Models | `modeling/box_office_model.py`, `modeling/critic_score_model.py` | `final_dataset.csv` | `modeling/output/`, `modeling/results/cv_scores.csv` |
| 8. Evaluate | `modeling/evaluate.py` | `final_dataset.csv`, step 7's predictions | `modeling/output/`, `modeling/results/weekly_picks.csv` |

Notes on the steps:

- **1.** Can be stopped and rerun; finished weekends are skipped.
- **1b.** Saves every movie on every weekend chart, not only the new releases (about half an hour). Can be
  stopped and rerun. It shares the page cache with step 1, so don't run both at once. Nothing reads its
  output yet; it is the source for each movie's wide weekend (see FUTURE_ENHANCEMENTS.md).
- **2.** OMDb's free tier allows 1,000 requests a day, so this takes several days. Rerun it each day.
  Between runs, review `skipped.csv` (see the script's docstring).
- **2b.** Saves each movie's Domestic Releases lines (dates, release types, distributors) from its page, one
  page per movie (about a second each; 6,600 movies take around 2 hours). Run it after step 2; rerun it later to
  pick up movies added since. Can be stopped and rerun. Some movies have a new address on the site
  since step 1 ("Frequency" is now "Frequency-(2000)"); the script finds those through `weekend_charts.csv`, and a rerun
  tries pages saved as not found (`page_found` False) again. Movies it can't match go in
  `data/prep/key_overrides.csv` (movie_key, chart_date and the key the site uses now); steps 2b and 2c read it.
- **2c.** Finds each movie's wide weekend (the first weekend with 200+ theaters within 12 weeks) and booking
  weekend, its biggest weekend, whether it opened limited, and its distributor. Rebuilt on every run; the
  report shows where the theaters rule and the release-type rule disagree. Movies whose key changed on the
  site are matched to their chart rows by title (`chart_key` column). Step 4 joins its output.
- **4.** Adds the booking columns from `wide_weekends.csv` next to the opening weekend ones
  (`booking_date`, `booking_rule`, `booking_theaters`, `inflation_adjusted_booking_weekend`, `opened_limited`,
  `distributor`, `pending`). Run step 2c first; a movie missing from it gets blanks and a warning.
- **3b.** Optional. Looks up Rotten Tomatoes and Metacritic scores on Wikidata (by IMDb ID) for the movies OMDb
  has none for. Step 4 uses them where OMDb's are blank (`metascore_source`, `rotten_tomatoes_source`).
- **5.** Lists the movies step 4 flagged as possible wrong matches. Fill in the fixes, rerun this
  script, then rerun step 4.
- **6.** Drops movies without a booking weekend gross, pending movies and re-entries, and fills blanks. Movies
  with no Metascore and no Rotten Tomatoes score (not reviewed by critics) are kept with `critical_score` 0, and so
  are re-releases (their reviews are the original film's). Distributors become a list (`distributors`); `data/prep/distributor_aliases.csv` merges renamed ones and
  splits co-releases.
- **7.** `MODEL` picks `"hgb"` (gradient boosting, gen 2) or `"tree"` (the gen 1 decision tree). The box
  office model predicts the booking weekend gross (the first weekend with 200+ theaters, see step 2c). Set `RUN_NOTE` to say what changed; each real-data run adds a
  row to `modeling/results/`, which is committed.
- **8.** Scores out-of-fold predictions on the training weekends by default (`EVALUATE_ON = "cv"`). Set
  `BOX_OFFICE_MODEL` and `CRITIC_SCORE_MODEL` to the models step 7 ran.
- **7 + 8 in one go:** `python modeling/add_to_registry.py` runs both models (side by side) and then
  `evaluate.py` with one settings block (`RUN_NOTE`, models, excluded columns, grids, folds), without editing
  the scripts. It shows a progress line, saves the full output to `modeling/output/logs/`, and ends with a
  short summary: the change against the previous registry rows, each fold's RMSE, the top and lowest
  importances and the `WATCH_COLUMNS`. `RUNS` queues several runs with all summaries printed at the end.
  Cross-validation only; the final holdout run uses the scripts themselves.
- `modeling/slices.py` (after step 8's model runs) breaks the model vs baseline comparison down by genre,
  rating, source, creative type, production method, language, franchise, budget band, opening, distributor and
  special release (accuracy, top grosser and top critic hit rates, picks), and by booking year, season, holiday
  and week size (points per week). `EVALUATE_ON` as in step 8; writes `modeling/output/slices_<EVALUATE_ON>.csv`.
- `modeling/thresholds.py` (after step 8's model runs) finds confidence thresholds for booker recommendations:
  how often each pick is right by how clearly it leads the week (predicted gross ratio, critic score points),
  suggested high/medium/low tiers chosen on CV, and (`CHECK_ON_HOLDOUT`) the same tiers on the holdout.
- `data/prep/review_data.py` checks `final_dataset.csv` for blanks by year, movie category candidates
  (re-releases, concerts, events) and budgets that may be wrong. It only looks at inputs, never outcomes.
- `data/prep/check_budgets_wikidata.py` compares TMDB budgets of non-English films with Wikidata's
  (matched on IMDb ID, which records the currency) and suggests `budget_overrides.csv` lines.
- Category and budget fixes for single movies go in `data/prep/category_overrides.csv` and
  `data/prep/budget_overrides.csv` (match on `chart_date` and `movie_name`, `chart_date` as YYYY-MM-DD), then
  rerun step 6. A budget there is in US dollars of the movie's year (step 6 adjusts it for inflation).
- `data/prep/find_missing_critic_scores.py` lists the movies missing a Metascore or Rotten Tomatoes score
  (`missing_critic_scores.csv`, with search links). Scores found by hand go in
  `data/prep/critic_score_overrides.csv`, then rerun steps 4 and 6.
- `data/prep/find_nulls.py` counts the empty values in a cleaned file, to check steps 4 and 6.

Every script prints a report of what it did. The details of each step are in its docstring.

## Holdout rule

Every weekend from `HOLDOUT_START` (in `modeling/features.py`) on is the holdout, about the most
recent 10% of movies. It is scored once, at the end of each model generation: set
`SCORE_HOLDOUT = True` in both model scripts and `EVALUATE_ON = "holdout"` in `evaluate.py`. While
building, choose features and settings on the cross-validation scores and the `EVALUATE_ON = "cv"`
weekly picks. The full rule is in
[.kiro/steering/holdout.md](.kiro/steering/holdout.md).

## Further work

See [FUTURE_ENHANCEMENTS.md](FUTURE_ENHANCEMENTS.md).
