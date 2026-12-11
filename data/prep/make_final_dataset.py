"""Make final_dataset.csv: drop unusable movies and fill the empty values with defaults.

Reads CLEANED_PATH (movie_data_cleaned.csv, made by initial_cleaning.py) and
writes FINAL_PATH (final_dataset.csv). The input file is never modified.
data/prep/find_nulls.py counts what is still empty; set its CLEANED_PATH to
FINAL_PATH to check this script's output.

Rows dropped (before anything is filled, so medians only use the movies kept):
    suspect match      tmdb_suspect_match is True: its tmdb_ columns may
                       describe another movie. Review them with
                       data/import/fix_matches.py to keep the movie.
    no booking weekend inflation_adjusted_booking_weekend is blank: it is the
                       box office model's target.
    pending            the movie opened in under 200 theaters less than 12 weeks
                       ago and may still expand (see make_wide_weekends.py), so
                       its booking_date and booking weekend gross aren't final.
                       They are all recent movies, in the holdout period.
    re-entry           the same movie_key opened less than a year earlier (a
                       film coming back onto the chart): the same film with the
                       same scores, so only its first appearance is kept. See
                       data/prep/categories.py.

Movies still in release (opened fewer than 12 weeks before they were scraped)
are kept, with still_in_release = True. Their booking weekend gross, the box
office target, is final (the ones where it isn't are the pending movies, dropped
above); their total box office, legs and critic scores may still change. They are the most recent movies, so they fall in the holdout (after
HOLDOUT_START in modeling/features.py), never in training. They aren't used as
a reference for anything else here: the critic score percentiles and the
budget and runtime medians come from the movies that are out of release, and
these movies are placed against them. So adding them changes no other movie's
values.

What changes (columns not listed are kept as they are, in the same order):
    Critics      critical_score (after rotten_tomatoes): the average of the
                 percentile ranks of imdb_rating, metascore and
                 rotten_tomatoes, using whichever a movie has. A percentile
                 rank is the share of the reviewed movies (below) with that
                 score that score lower (0-100; ties share the average rank), so 75
                 means better reviewed than about 75% of films on that site.
                 Ranks are used because the three are spread very
                 differently: IMDb ratings bunch together while Rotten
                 Tomatoes (a percent of positive reviews) spreads out and
                 piles up near 100, so a plain average would mostly follow
                 Rotten Tomatoes and depend on which sites a movie has.
                 critical_score_count says how many (0-3). The three raw
                 scores are kept as they are and left blank when
                 missing: they are what the model predicts, so they aren't
                 filled.
                 Movies critics didn't review (no Metascore and no Rotten
                 Tomatoes score; mostly concerts, events, fan and small
                 foreign releases, whose IMDb ratings come from fans) get
                 critical_score UNREVIEWED_SCORE (0, the lowest rank): the
                 critic pick is for a reviewed film, so the model should learn
                 to rank these last, and one can't be the week's top. They
                 are kept (not dropped) so they stay in the box office pools.
                 The percentile ranks are computed among the reviewed movies
                 only, so these films' fan-driven IMDb ratings don't move
                 other movies' ranks. Movies still in release are the
                 exception: their scores may still arrive, so they keep the
                 average of what they have, or stay blank if they have none.
                 Re-releases (is_re_release) also get UNREVIEWED_SCORE and
                 are left out of the ranks: their reviews are the original
                 film's, and the critic pick is for a new film.
    Categories   is_re_release, is_performance, is_event and is_anime (at the
                 end): see data/prep/categories.py. category_overrides.csv
                 corrects single movies.
    Budget       Budgets that can't be right are treated as missing first:
                 a re-release's or event's (it belongs to the original film, or
                 to a wrong TMDB match), a TMDB budget under MIN_TMDB_BUDGET
                 (TMDB placeholders like $25), and the movies in
                 budget_overrides.csv (blank budget = unknown; a number replaces
                 it: US dollars of the movie's year, as reported, adjusted
                 here with that year's factor, which is read off
                 MOVIE_DATA_PATH's nominal budgets).
                 inflation_adjusted_production_budget, when missing, is the
                 median budget of movies from the same year, genre and kind
                 (English, non-English or anime; see "Medians" below). budget_missing (after it) is True on those
                 rows, so the model can still tell the budget was unknown,
                 which mostly means small and international films.
                 budget_source is "median" there.
    Genre        genre (The Numbers' single label), when missing, comes from
                 genres (TMDB): the first one with a match in TMDB_TO_NUMBERS_GENRE,
                 or "Romantic Comedy" when genres has both Romance and Comedy.
                 Science Fiction, Fantasy and Family (creative types on The
                 Numbers) are used only when no other genre matches.
                 genre_source (after genre) says which: "the-numbers", "tmdb"
                 or "default" (Unknown).
    Unknown      genre (when TMDB has none either), subgenre, source,
                 production_method and creative_type: blank becomes "Unknown".
    Distributors distributor becomes distributors, a JSON list. A release with
                 several distributors ("Miramax/Dimension") counts for each of
                 them: the text is split on "/", so ["Miramax", "Dimension
                 Films"]. distributor_aliases.csv renames variants of one
                 distributor ("Fox Searchlight" -> "Searchlight Pictures"),
                 expands short names in a split ("Focus" -> "Focus Features")
                 and splits the few multi-distributor names that don't use "/"
                 (a name with several results joins them with "|"). Specialty
                 arms stay separate from their studio (Sony Pictures Classics
                 vs Sony Pictures). A blank distributor, which is an event
                 screening with no release line (Met Opera, concert films),
                 is ["Unknown"]. Grouping the small ones as "Other" is done in
                 modeling/features.py, on the training movies only.
    Runtime      running_time, when missing, is the median runtime of movies
                 of the same genre; runtime_source is "median" there.
    Language     tmdb_original_language, when missing, is the first code in
                 languages, else DEFAULT_LANGUAGE.
    Sources      blank genres_source, languages_source, companies_source and
                 countries_source become "none" (no source had a value).
    Dropped      max_theaters, avg_theater_run: only known after release.
                 budget_multiplier: box office / budget, an outcome, and
                 meaningless where the budget is a median.
                 tmdb_suspect_match: always False once those rows are dropped.
                 pending: the same, always False.
                 awards_score: incomplete for recent movies (awards season
                 comes later) and it mostly follows the critic scores. It is
                 still in movie_data_cleaned.csv.
    Kept         inflation_adjusted_booking_weekend, inflation_adjusted_opening_weekend
                 and legs are outcomes (known only after release), kept as
                 prediction targets, not inputs. booking_date is the weekend
                 the first one is for; booking_rule and booking_theaters say how
                 it was found and how many theaters it played in.
                 opening_theaters and booking_theaters: announced only days
                 before release, so they aren't model inputs; modeling/evaluate.py
                 uses them to break ties between equally ranked movies.
                 opened_limited (the movie opened before booking_date) is known
                 before booking and is a model input.
    Kept blank   tmdb_id and tmdb_original_title (11 or so movies never found
                 on TMDB; ids aren't model inputs).
    Kept as []   list columns (franchise, the settings, the tmdb_ crew lists,
                 ...). An empty list already means "none".

Medians:
    Taken over the movies that have a value and are out of release. A group is
    used only when it has at least MIN_GROUP_SIZE such movies; otherwise the
    next, wider one is. Year comes from chart_date; genre is the filled genre
    above.
        budget    year + genre + kind, then genre + kind, then kind, then all
                  movies. kind is "anime" (is_anime), else "English" or
                  "non-English" by original language (budget_kind), so a
                  foreign or anime film isn't given a Hollywood-sized median.
        runtime   genre, then all movies.
    Only the gen 1 tree and the baseline see the filled budgets: gradient
    boosting (hgb) sees them as blank (budget_missing), and evaluate.py's
    baseline ranks them below every known budget by default.

Usage (from the repo root), after adjusting the settings below:
    python data/prep/make_final_dataset.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import categories  # noqa: E402
from find_nulls import empty_counts  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
CLEANED_PATH = data_file("movie_data_cleaned.csv")
MOVIE_DATA_PATH = data_file("movie_data.csv")  # nominal budgets, for the inflation factor of budget_overrides.csv
FINAL_PATH = data_file("final_dataset.csv")
MIN_GROUP_SIZE = 5  # movies with a value needed before a group's median is used
DEFAULT_LANGUAGE = "en"  # tmdb_original_language when languages is empty too
MIN_TMDB_BUDGET = 10_000  # inflation-adjusted; smaller TMDB budgets are placeholders, treated as missing
BUDGET_OVERRIDES_PATH = Path(__file__).resolve().parent / "budget_overrides.csv"
DISTRIBUTOR_ALIASES_PATH = Path(__file__).resolve().parent / "distributor_aliases.csv"
UNKNOWN = "Unknown"
# ------------------------------------------------------------------------------

CRITIC_SCORES = ["imdb_rating", "metascore", "rotten_tomatoes"]  # all out of 100 after initial_cleaning.py
CRITIC_REVIEW_SCORES = ["metascore", "rotten_tomatoes"]  # a movie with neither wasn't reviewed by critics
UNREVIEWED_SCORE = 0.0  # critical_score of a settled movie with neither (see "Critics" in the docstring)
UNKNOWN_COLUMNS = ["subgenre", "source", "production_method", "creative_type"]
NONE_SOURCE_COLUMNS = ["genres_source", "languages_source", "companies_source", "countries_source"]
DROPPED_COLUMNS = ["max_theaters", "avg_theater_run", "budget_multiplier",
                   "awards_score", "tmdb_suspect_match", "pending"]

# TMDB genre -> The Numbers' genre. TV Movie has no match and is skipped.
TMDB_TO_NUMBERS_GENRE = {
    "Action": "Action",
    "Adventure": "Adventure",
    "Animation": "Adventure",  # The Numbers files most animated family films under Adventure
    "Comedy": "Comedy",
    "Crime": "Thriller/Suspense",
    "Documentary": "Documentary",
    "Drama": "Drama",
    "Family": "Adventure",
    "Fantasy": "Adventure",
    "History": "Drama",
    "Horror": "Horror",
    "Music": "Musical",
    "Mystery": "Thriller/Suspense",
    "Romance": "Drama",
    "Science Fiction": "Action",  # The Numbers puts science fiction in creative_type
    "Thriller": "Thriller/Suspense",
    "War": "Drama",
    "Western": "Western",
}
# The Numbers has these as creative types, not genres: ["Science Fiction", "Horror"] -> Horror.
WEAK_TMDB_GENRES = {"Science Fiction", "Fantasy", "Family"}

REQUIRED_COLUMNS = [
    "movie_key",
    "movie_name",
    "chart_date",
    "companies",
    "production_method",
    "inflation_adjusted_booking_weekend",
    "booking_date",
    "booking_theaters",
    "opened_limited",
    "distributor",
    "pending",
    "still_in_release",
    "tmdb_suspect_match",
    "genre",
    "genres",
    "languages",
    "inflation_adjusted_production_budget",
    "budget_source",
    "running_time",
    "runtime_source",
    "tmdb_original_language",
    *CRITIC_SCORES,
    *UNKNOWN_COLUMNS,
    *NONE_SOURCE_COLUMNS,
]


# ---------------------------------------------------------------------------
# Single columns
# ---------------------------------------------------------------------------
def json_items(cell) -> list:
    """'["a", "b"]' -> ["a", "b"]; blank or unreadable -> []."""
    if pd.isna(cell):
        return []
    try:
        items = json.loads(cell)
    except ValueError:
        return []
    return items if isinstance(items, list) else []


def load_distributor_aliases() -> dict[str, list[str]]:
    """distributor_aliases.csv: a name (a whole value, or one part of a value split on "/")
    -> the names it becomes."""
    if not DISTRIBUTOR_ALIASES_PATH.exists():
        return {}
    table = pd.read_csv(DISTRIBUTOR_ALIASES_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return {name.strip(): [part.strip() for part in becomes.split("|") if part.strip()]
            for name, becomes in zip(table["name"], table["becomes"])}


def distributor_names(cell, aliases: dict[str, list[str]]) -> list[str]:
    """"Miramax/Dimension" -> ["Miramax", "Dimension Films"]; blank -> ["Unknown"]."""
    text = " ".join(str(cell).split()) if pd.notna(cell) else ""
    if not text:
        return [UNKNOWN]
    parts = [text] if text in aliases else [part.strip() for part in text.split("/")]
    names: list[str] = []
    for part in parts:
        for name in aliases.get(part, [part]):
            if name and name not in names:
                names.append(name)
    return names or [UNKNOWN]


def numbers_genre(tmdb_genres: list) -> str | None:
    """The Numbers' genre closest to a movie's TMDB genres; None if none match.
    TMDB lists the main genre first, but WEAK_TMDB_GENRES are only used when
    nothing more specific is listed."""
    if "Romance" in tmdb_genres and "Comedy" in tmdb_genres:
        return "Romantic Comedy"
    for name in sorted(tmdb_genres, key=lambda n: n in WEAK_TMDB_GENRES):  # stable: keeps TMDB's order otherwise
        if name in TMDB_TO_NUMBERS_GENRE:
            return TMDB_TO_NUMBERS_GENRE[name]
    return None


def filled_genre(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(genre, genre_source): The Numbers' genre, else one from TMDB's genres, else Unknown."""
    numbers = df["genre"]
    tmdb = df["genres"].map(lambda cell: numbers_genre(json_items(cell)))
    genre = numbers.fillna(tmdb).fillna(UNKNOWN)
    source = pd.Series("default", index=df.index, dtype="string")
    source[tmdb.notna()] = "tmdb"
    source[numbers.notna()] = "the-numbers"
    return genre.astype("string"), source


def critical_score(df: pd.DataFrame, settled: pd.Series,
                   re_release: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """(critical_score, critical_score_count, which movies got UNREVIEWED_SCORE for having no
    review, which re-releases got it). See "Critics" in the module docstring: each score is
    ranked among the settled movies critics reviewed (a Metascore or a Rotten Tomatoes score)
    that have it, re-releases left out; a settled movie critics didn't review gets
    UNREVIEWED_SCORE, and so does every re-release (its reviews are the original film's); a
    movie still in release keeps the average of what it has (blank if nothing)."""
    scores = df[CRITIC_SCORES].apply(pd.to_numeric, errors="coerce")
    reviewed = scores[CRITIC_REVIEW_SCORES].notna().any(axis=1)
    ranks = scores.apply(lambda column: percentile_rank(column, settled & reviewed & ~re_release))
    unreviewed = settled & ~reviewed & ~re_release
    score = ranks.mean(axis=1).round(1).mask(unreviewed | re_release, UNREVIEWED_SCORE)
    return score, scores.notna().sum(axis=1).astype("Int64"), unreviewed, re_release


def percentile_rank(values: pd.Series, reference: pd.Series) -> pd.Series:
    """0-100: the share of the other reference values that are lower, ties
    counting half. The lowest reference score is 0 and the highest 100; blanks
    stay blank. Rows outside reference (movies still in release) are placed
    among the reference values as if added to them, and don't move their ranks."""
    ranked = values.where(reference)
    count = int(ranked.notna().sum())
    if count < 2:
        return values.where(values.isna(), 50.0)
    result = (ranked.rank(method="average") - 1) / (count - 1) * 100
    others = ~reference & values.notna()
    if others.any():
        known = np.sort(ranked.dropna().to_numpy())
        new = values[others].to_numpy(dtype=float)
        below = np.searchsorted(known, new, side="left")
        equal = np.searchsorted(known, new, side="right") - below
        result[others] = np.clip((below + equal / 2) / count * 100, 0, 100)
    return result


def group_median(values: pd.Series, groupings: list[list[pd.Series]], reference: pd.Series) -> pd.Series:
    """For each row, the median of the reference rows' values in its group, trying
    each grouping in turn (narrowest first) and falling back to the median of all
    reference values. A group counts only when it has at least MIN_GROUP_SIZE
    reference values."""
    values = values.where(reference)
    result = pd.Series(float("nan"), index=values.index)
    for keys in groupings:
        grouped = values.groupby(keys, dropna=False)
        size = grouped.transform("count")
        median = grouped.transform("median")
        result = result.fillna(median.where(size >= MIN_GROUP_SIZE))
    return result.fillna(values.median())


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
def kept_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return (the movies kept, how many were dropped for each reason). A movie
    dropped for more than one reason is counted under the first."""
    suspect = df["tmdb_suspect_match"].fillna("").str.strip().str.lower() == "true"
    no_booking = pd.to_numeric(df["inflation_adjusted_booking_weekend"], errors="coerce").isna()
    pending = df["pending"].fillna("").str.strip().str.lower() == "true"
    re_entry = categories.re_entries(df)
    dropped = {
        "suspect match": int(suspect.sum()),
        "no booking weekend": int((no_booking & ~suspect).sum()),
        "pending": int((pending & ~no_booking & ~suspect).sum()),
        "re-entry": int((re_entry & ~pending & ~no_booking & ~suspect).sum()),
    }
    return df[~suspect & ~no_booking & ~pending & ~re_entry], dropped


def first_number(series: pd.Series) -> pd.Series:
    """The first number in each cell, ignoring "$" and thousands commas (as initial_cleaning.py)."""
    text = series.astype("string").str.replace(r"(?<=\d),(?=\d)", "", regex=True)
    return pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")


def inflation_factors(df: pd.DataFrame) -> pd.Series:
    """chart_date year -> the factor initial_cleaning.py applied to that year's budgets:
    inflation_adjusted_production_budget / the nominal budget in MOVIE_DATA_PATH (every
    movie of a year shares one factor, so the median is that factor)."""
    if not MOVIE_DATA_PATH.exists():
        sys.exit(f"{MOVIE_DATA_PATH} not found; it is needed to inflation-adjust budget_overrides.csv.")
    raw = pd.read_csv(MOVIE_DATA_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                      usecols=["movie_key", "chart_date", "production_budget", "tmdb_budget"])
    joined = df[["movie_key", "chart_date", "inflation_adjusted_production_budget"]].merge(
        raw.drop_duplicates(["movie_key", "chart_date"]), how="left", on=["movie_key", "chart_date"])
    nominal = first_number(joined["production_budget"]).fillna(first_number(joined["tmdb_budget"]))
    ratio = pd.to_numeric(joined["inflation_adjusted_production_budget"], errors="coerce") / nominal
    ratio = ratio.where(nominal > 0)
    return ratio.groupby(joined["chart_date"].astype("string").str[:4]).median().dropna()


def budget_overrides(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(rows budget_overrides.csv names, the inflation-adjusted budget it gives them: NaN =
    unknown). The file's budget is in US dollars of the movie's year (as reported); it is
    adjusted with the year's factor from inflation_factors."""
    named = pd.Series(False, index=df.index)
    value = pd.Series(float("nan"), index=df.index)
    if not BUDGET_OVERRIDES_PATH.exists():
        return named, value
    overrides = pd.read_csv(BUDGET_OVERRIDES_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    dates = df["chart_date"].astype("string").str[:10]
    names = df["movie_name"].fillna("").astype(str).str.strip()
    factors = None
    unmatched, bad_dates = [], []
    for row in overrides.itertuples(index=False):
        date = row.chart_date.strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            bad_dates.append(f"{row.movie_name} ({date})")
            continue
        match = (dates == date) & (names == row.movie_name.strip())
        if not match.any():
            same_name = sorted(set(dates[names == row.movie_name.strip()].dropna()))
            hint = f", the movie's chart_date is {' or '.join(same_name)}" if same_name else ""
            unmatched.append(f"{row.movie_name} ({date}{hint})")
            continue
        named |= match
        budget = pd.to_numeric(row.budget.replace(",", "").replace("$", "").strip(), errors="coerce")
        if pd.notna(budget):
            factors = inflation_factors(df) if factors is None else factors
            if date[:4] not in factors.index:
                sys.exit(f"No inflation factor for {date[:4]} ({row.movie_name} in {BUDGET_OVERRIDES_PATH.name}).")
            budget = round(budget * factors[date[:4]])
        value[match] = budget
    if bad_dates:
        sys.exit(f"{BUDGET_OVERRIDES_PATH.name}: chart_date must be YYYY-MM-DD (a spreadsheet may have "
                 f"changed it): {', '.join(bad_dates)}")
    if unmatched:
        print(f"WARNING: {len(unmatched)} row(s) in {BUDGET_OVERRIDES_PATH.name} match no movie kept: "
              f"{', '.join(unmatched[:10])}")
    return named, value


BUDGET_KINDS = ["English", "non-English", "anime"]


def budget_kind(df: pd.DataFrame, flags: pd.DataFrame) -> pd.Series:
    """The budget median group a movie belongs to besides year and genre: "anime"
    (is_anime), else "English" or "non-English" by original language (as filled in
    fill: tmdb_original_language, else the first of languages, else DEFAULT_LANGUAGE).
    A foreign or anime film's budget is usually far below a Hollywood film's of the same genre."""
    first_language = df["languages"].map(lambda cell: next(iter(json_items(cell)), None))
    language = df["tmdb_original_language"].fillna(first_language).fillna(DEFAULT_LANGUAGE)
    kind = language.eq("en").map({True: "English", False: "non-English"})
    return kind.mask(flags["is_anime"].astype(bool), "anime")


def in_release(df: pd.DataFrame) -> pd.Series:
    """True for movies still in release (blank counts as False, as before)."""
    return df["still_in_release"].fillna("").str.strip().str.lower() == "true"


def fill(df: pd.DataFrame, flags: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return (filled data, how many cells each step filled). flags: categories.flags for df's rows."""
    filled: dict[str, int] = {}
    settled = ~in_release(df)  # the reference for medians and critic score ranks

    genre, genre_source = filled_genre(df)
    filled["genre from TMDB"] = int((genre_source == "tmdb").sum())
    filled["genre Unknown"] = int((genre_source == "default").sum())
    year = df["chart_date"].astype("string").str[:4]

    budget = pd.to_numeric(df["inflation_adjusted_production_budget"], errors="coerce")
    known = budget.notna()
    rejected = {
        "re-release or event": known & (flags["is_re_release"] | flags["is_event"]),
        f"TMDB under ${MIN_TMDB_BUDGET:,}": known & (df["budget_source"] == "tmdb") & (budget < MIN_TMDB_BUDGET),
    }
    overridden, override_value = budget_overrides(df)
    rejected["budget_overrides.csv"] = overridden
    for reason, rows in rejected.items():
        filled[f"budget rejected: {reason}"] = int(rows.sum())
        budget = budget.mask(rows)
    budget = budget.fillna(override_value.where(overridden))
    budget_missing = budget.isna()
    kind = budget_kind(df, flags)
    budget = budget.fillna(group_median(budget, [[year, genre, kind], [genre, kind], [kind]], settled))
    budget = budget.round().astype("Int64")
    budget_source = df["budget_source"].mask(overridden & ~budget_missing, "override").mask(budget_missing, "median")
    for name in BUDGET_KINDS:
        filled[f"budget (median), {name}"] = int((budget_missing & (kind == name)).sum())

    runtime = pd.to_numeric(df["running_time"], errors="coerce")
    runtime_missing = runtime.isna()
    runtime = runtime.fillna(group_median(runtime, [[genre]], settled)).round().astype("Int64")
    runtime_source = df["runtime_source"].mask(runtime_missing, "median")
    filled["running_time (median)"] = int(runtime_missing.sum())

    first_language = df["languages"].map(lambda cell: next(iter(json_items(cell)), None))
    language = df["tmdb_original_language"].fillna(first_language).fillna(DEFAULT_LANGUAGE)
    filled["tmdb_original_language"] = int(df["tmdb_original_language"].isna().sum())

    score, score_count, unreviewed, re_release = critical_score(df, settled, flags["is_re_release"].astype(bool))
    filled[f"critical_score {UNREVIEWED_SCORE:g} (no Metascore or Rotten Tomatoes)"] = int(unreviewed.sum())
    filled[f"critical_score {UNREVIEWED_SCORE:g} (re-release)"] = int(re_release.sum())
    filled["critical_score blank (in release, no score yet)"] = int(score.isna().sum())

    aliases = load_distributor_aliases()
    distributors = df["distributor"].map(lambda cell: json.dumps(distributor_names(cell, aliases), ensure_ascii=False))
    filled["distributors Unknown"] = int(df["distributor"].isna().sum())
    seen = {" ".join(str(cell).split()) for cell in df["distributor"].dropna()}
    seen |= {part.strip() for text in seen for part in text.split("/")}
    unused = [name for name in aliases if name not in seen]
    if unused:
        print(f"WARNING: {len(unused)} name(s) in {DISTRIBUTOR_ALIASES_PATH.name} match no movie kept: "
              f"{', '.join(unused[:10])}")

    # Each input column -> the column(s) that replace it, in the same position.
    replacements: dict[str, dict[str, pd.Series]] = {
        "inflation_adjusted_production_budget": {
            "inflation_adjusted_production_budget": budget,
            "budget_missing": budget_missing,
        },
        "budget_source": {"budget_source": budget_source},
        "running_time": {"running_time": runtime},
        "runtime_source": {"runtime_source": runtime_source},
        "genre": {"genre": genre, "genre_source": genre_source},
        "tmdb_original_language": {"tmdb_original_language": language},
        "distributor": {"distributors": distributors},
        "still_in_release": {"still_in_release": ~settled},
        "rotten_tomatoes": {
            "rotten_tomatoes": df["rotten_tomatoes"],
            "critical_score": score,
            "critical_score_count": score_count,
        },
    }
    for name in UNKNOWN_COLUMNS:
        filled[f"{name} Unknown"] = int(df[name].isna().sum())
        replacements[name] = {name: df[name].fillna(UNKNOWN)}
    for name in NONE_SOURCE_COLUMNS:
        filled[f"{name} none"] = int(df[name].isna().sum())
        replacements[name] = {name: df[name].fillna("none")}

    columns: dict[str, pd.Series] = {}
    for name in df.columns:
        if name in DROPPED_COLUMNS:
            continue
        columns.update(replacements.get(name, {name: df[name]}))
    for flag in categories.FLAGS:
        columns[flag] = flags[flag].astype(bool)
    return pd.DataFrame(columns, index=df.index), filled


def print_summary(raw: pd.DataFrame, result: pd.DataFrame, dropped: dict[str, int], filled: dict[str, int]) -> None:
    print(f"{len(raw):,} rows in, {len(result):,} out; {len(raw.columns)} columns in, {len(result.columns)} out")
    print("Rows dropped:", ", ".join(f"{reason} {count:,}" for reason, count in dropped.items()))
    kept = result["still_in_release"]
    if kept.any():
        dates = pd.to_datetime(result.loc[kept, "chart_date"])
        print(f"Still in release (kept, flagged; booking weekend final, critic scores may change): {int(kept.sum()):,}, "
              f"released {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
    print(f"Dropped: {', '.join(c for c in raw.columns if c not in result.columns)}")
    print(f"Added:   {', '.join(c for c in result.columns if c not in raw.columns)}")

    print("\nCells filled:")
    width = max(len(name) for name in filled)
    for name, count in filled.items():
        print(f"  {name:{width}}  {count:>6,}")

    print("\ncritical_score_count (how many of imdb_rating, metascore, rotten_tomatoes):",
          {int(k): int(v) for k, v in result["critical_score_count"].value_counts().sort_index().items()})
    missing = result[result["budget_missing"]]
    kind = missing["tmdb_original_language"].eq("en").map({True: "English", False: "non-English"}).mask(
        missing["is_anime"].astype(bool), "anime")
    medians = missing["inflation_adjusted_production_budget"].astype(float).groupby(kind).median()
    print("Median-filled budgets, median by kind:", {k: f"${v / 1e6:,.1f}M" for k, v in medians.items()})
    print("genre_source:", result["genre_source"].value_counts().to_dict())
    names = result["distributors"].map(json.loads)
    several = names[names.map(len) > 1].map(" + ".join).value_counts()
    print(f"distributors: {names.explode().nunique():,} names; {int(several.sum()):,} movie(s) with more than one:",
          dict(several.head(15)))
    print("Category flags:", {flag: int(result[flag].sum()) for flag in categories.FLAGS})

    # String columns so empty_counts can check them for blanks and [] the same way find_nulls.py does.
    counts = empty_counts(result.astype("string"))
    still_blank = counts[counts["blank"] > 0]
    if len(still_blank):
        print("\nStill blank (on purpose; empty lists [] aren't listed):")
        for row in still_blank.sort_values("blank", ascending=False, kind="stable").itertuples():
            print(f"  {row.Index}: {row.blank:,}")


def main() -> int:
    if not CLEANED_PATH.exists():
        sys.exit(f"{CLEANED_PATH} not found. Run data/prep/initial_cleaning.py first, or change CLEANED_PATH.")
    if CLEANED_PATH.resolve() == FINAL_PATH.resolve():
        sys.exit("FINAL_PATH must be a different file from CLEANED_PATH.")

    raw = pd.read_csv(CLEANED_PATH, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    missing = [name for name in REQUIRED_COLUMNS if name not in raw.columns]
    if missing:
        sys.exit(f"{CLEANED_PATH.name} has no {', '.join(missing)} column(s).")

    flags = categories.flags(raw)  # on every row, so a re-release sees appearances dropped below
    kept, dropped = kept_rows(raw)
    result, filled = fill(kept, flags.loc[kept.index])
    FINAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(FINAL_PATH, index=False, encoding="utf-8")  # replaces any earlier output
    print(f"Wrote {FINAL_PATH}\n")
    print_summary(raw, result, dropped, filled)
    return 0


if __name__ == "__main__":
    sys.exit(main())
