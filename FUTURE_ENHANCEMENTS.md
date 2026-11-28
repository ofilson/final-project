# Future Enhancements

## Data
- **Distributor:** add it to `data/import/get_box_office.py`. The Numbers' weekend chart already lists it, and it should be one of the strongest box office predictors.
- **Budget median leak (accepted for now):** missing budgets are filled with medians that can include holdout years (the genre-wide fallback in `make_final_dataset.py`). These could be computed inside the model pipeline from training movies only.

## Gen 2 features
- **Star power:** average earlier box office of each movie's cast, directors and writers, using TMDB person ids.
- **Studio track record:** the same for production companies.
- **Franchise track record:** how earlier movies in the franchise did.
- **Production detail allowlist:** `production_detail` is dropped in gen 1 because many labels are only known after release ("Famously Bad"). A hand-picked list of labels known before release (Remake, Reboot, Legacy Sequel, Live Action Remake, Found Footage, Anime, ...) could bring the useful part back.
- **Keywords:** a few hand-picked `tmdb_keywords` flags. They are user-tagged and many appear after release, so pick with care.
- **Holiday window flag:** release near Thanksgiving, Christmas, July 4th, etc. (gen 1 only has the month).

Track-record features must only use movies released *before* the one being predicted, or they leak the answer.

## Gen 2 models
- Random forest and gradient boosting (e.g. `HistGradientBoostingRegressor`, which handles categories natively) in place of the single decision tree.
- Baselines (planned for a later part of the project) to compare the models against.
