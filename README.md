# Movie booking models

Predicts, before release, how a movie will do at the domestic box office and with critics, so a
theater can choose which new releases to book. Each week the models pick 2 of that weekend's new
releases (the likely top grosser and the likely best reviewed), and `modeling/evaluate.py` compares
those picks with simply booking the 2 biggest budgets.

Data covers new releases on The Numbers' weekend charts from 2000 on, with ratings from OMDb
(IMDb, Metascore, Rotten Tomatoes) and details, cast and crew from TMDB.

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
| 2. Ratings | `data/import/get_ratings.py` | `box_office.csv`, OMDb | `ratings.csv`, `movie_data.csv`, `skipped.csv`, `not-found.csv` |
| 3. Movie info | `data/import/get_movie_info.py` | `movie_data.csv`, TMDB | `info.csv`, `tmdb_not_found.csv`, `movie_data.csv` |
| 4. Clean | `data/prep/initial_cleaning.py` | `movie_data.csv` | `movie_data_cleaned.csv` |
| 5. Fix matches | `data/import/fix_matches.py` | the import files | `match_review.csv`, then the fixed import files |
| 6. Final dataset | `data/prep/make_final_dataset.py` | `movie_data_cleaned.csv` | `final_dataset.csv` |
| 7. Models | `modeling/box_office_tree.py`, `modeling/critic_score_tree.py` | `final_dataset.csv` | `modeling/output/` |
| 8. Evaluate | `modeling/evaluate.py` | `final_dataset.csv`, the saved models | `modeling/output/evaluation_weeks.csv` |

Notes on the steps:

- **1.** Can be stopped and rerun; finished weekends are skipped.
- **2.** OMDb's free tier allows 1,000 requests a day, so this takes several days. Rerun it each day.
  Between runs, review `skipped.csv` (see the script's docstring).
- **5.** Lists the movies step 4 flagged as possible wrong matches. Fill in the fixes, rerun this
  script, then rerun step 4.
- `data/prep/find_nulls.py` counts the empty values in a cleaned file, to check steps 4 and 6.

Every script prints a report of what it did. The details of each step are in its docstring.

## Holdout rule

The most recent 10% of movies are the holdout. It is scored once, at the end of each model
generation. While building, choose features and settings on the cross-validation scores the
modeling scripts print, not on holdout scores or `evaluate.py` results. The full rule is in
[.kiro/steering/holdout.md](.kiro/steering/holdout.md).

## Further work

See [FUTURE_ENHANCEMENTS.md](FUTURE_ENHANCEMENTS.md).
