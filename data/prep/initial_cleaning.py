"""First cleaning pass over movie_data.csv.

Reads MOVIE_DATA_PATH (movie_data.csv, made by the import scripts) and writes a
cleaned copy to CLEANED_PATH (movie_data_cleaned.csv). The input file is never
modified, and no other file is read or written.

What changes (columns not listed are kept as they are, in the same order):
    Numbers      legs, inflation_adjusted_domestic_box_office, metascore and
                 rotten_tomatoes become plain numbers. imdb_rating is multiplied
                 by 10 so all three scores are out of 100.
    Inflation    opening_weekend and production_budget become
                 inflation_adjusted_opening_weekend and
                 inflation_adjusted_production_budget, in the same dollars as
                 inflation_adjusted_domestic_box_office (see "Inflation" below).
    Budget       production_budget comes from The Numbers; when it is missing,
                 tmdb_budget is used instead. budget_source says which one
                 ("the-numbers" or "tmdb"). budget_multiplier is domestic box
                 office / production budget.
    Booking      Joined from WIDE_WEEKENDS_PATH (wide_weekends.csv, made by
                 make_wide_weekends.py) on movie_key and chart_date, and put
                 after inflation_adjusted_opening_weekend: booking_date (the
                 weekend a theater would book the movie; chart_date stays the
                 key), booking_rule, booking_theaters (theaters that weekend),
                 inflation_adjusted_booking_weekend (that weekend's gross times
                 the same yearly factor as the opening weekend, the factor of
                 chart_date's year), opened_limited, distributor and pending
                 (the movie may still expand, so booking_date isn't final). A
                 movie with no row there gets blanks, and the summary says how
                 many. Nothing is dropped here and the old opening weekend
                 columns are kept.
    Theaters     theater_counts becomes opening_theaters, max_theaters and
                 avg_theater_run (weeks).
    One source   Where sources overlap, one column is kept, filled from the first
                 source that has a value, plus a <name>_source column saying
                 which ("the-numbers", "omdb", "tmdb" or "default"; blank if
                 none had it). The other sources' columns are dropped; they are
                 still in the import files.
    Rating       just the rating: G, PG, PG-13, R, NC-17 or NR. TV and old
                 ratings are mapped to the closest one (TV-MA -> R, ...).
                 Order: a real MPA rating from The Numbers (rating), then from
                 OMDb (omdb_rated), then NR from either, then NR by default (no
                 rating listed means not rated).
    Runtime      running_time in minutes: OMDb's runtime (omdb_runtime), else The
                 Numbers' running_time, else tmdb_runtime. The Numbers' runtime
                 is often wrong (Tenet: 110 instead of 150). It is still the one
                 compared for tmdb_suspect_match, because TMDB is usually found
                 from OMDb's IMDb id, so OMDb and TMDB agree even on a wrong match.
    Genres       genres: TMDB's genres, else OMDb's mapped to TMDB's names
                 (Sci-Fi -> Science Fiction; ones TMDB lacks, like Biography,
                 are left out). genre, subgenre and creative_type (The Numbers'
                 single labels) are kept as they are.
    Countries    countries: TMDB, else The Numbers, else OMDb, with names made
                 consistent ("United States of America" -> "United States").
    Languages    languages: codes from TMDB's spoken languages, else The
                 Numbers', else OMDb's. Two-letter ISO 639-1 codes ("en", "ja")
                 where there is one, else three-letter ISO 639-2/3 codes ("arc"
                 Aramaic, "ase" American Sign Language); see language_codes.py.
                 Cantonese is "cn", as TMDB has it. "No Language", "None" and
                 "Silent" are left out; any other name without a code is left
                 out and listed in the summary. tmdb_original_language (already
                 a code) is kept.
    Companies    companies: TMDB, else The Numbers.
    Title        movie_name, else tmdb_title when the box office row has none.
    Lists        list columns become JSON arrays, e.g. ["Action", "Drama"]
                 (read back with json.loads). An empty list is [].
    Critics      metascore and rotten_tomatoes: from CRITIC_SCORE_OVERRIDES_PATH
                 (critic_score_overrides.csv: scores found by hand, matched on
                 chart_date and movie_name; a blank cell changes nothing),
                 else OMDb, else WIKIDATA_SCORES_PATH (wikidata_scores.csv,
                 made by data/import/get_critic_scores_wikidata.py; skipped
                 if it isn't there). metascore_source and
                 rotten_tomatoes_source say which ("override", "omdb",
                 "wikidata"; blank if none had it). imdb_rating is OMDb's only.
    Awards       awards becomes awards_score: 0.2 per nomination + 0.8 per win.
    Flags        still_in_release (replaces scraped_at): True when the movie
                 opened less than STILL_IN_RELEASE_WEEKS before it was scraped,
                 so its box office (and budget_multiplier) may still grow.
                 tmdb_suspect_match (after tmdb_id): True when TMDB's IMDb id
                 differs from imdb_id, or TMDB's runtime is more than
                 TMDB_RUNTIME_TOLERANCE minutes off The Numbers'. The tmdb_
                 columns of those rows may describe the wrong movie. Review
                 and fix them with data/import/fix_matches.py. Movies in its
                 log (REVIEW_LOG_PATH: fixed or kept by hand) are not flagged.
    Dropped      scraped_at, detail_url, tmdb_title, released, tmdb_release_date,
                 year (chart_date is used for dates), tmdb_match, tmdb_imdb_id,
                 tmdb_tagline, tmdb_overview, tmdb_collection, omdb_production,
                 plus the source columns merged above.
                 franchise (The Numbers, as a list) is the only franchise column:
                 tmdb_collection misses shared universes such as DC Universe and
                 Star Wars, and has one-film "collections".

Inflation:
    The Numbers adjusts box office with average ticket prices: gross / ticket
    price in the release year * ticket price today. So every movie released in
    the same year shares one factor. For a wide release the biggest weekend is
    the opening weekend, so
        nominal domestic box office = legs * opening_weekend
        factor = inflation_adjusted_domestic_box_office / nominal domestic
    The factor for a year is the median over that year's wide releases (opening
    theaters at least WIDE_RELEASE_SHARE of max theaters). Platform releases are
    left out because their biggest weekend comes later, which makes
    legs * opening_weekend too small. The yearly factor is then applied to every
    movie that year: opening weekend and budget are multiplied by it.

Usage (from the repo root), after adjusting the settings below:
    python data/prep/initial_cleaning.py
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from language_codes import is_language, join_inverted_names, language_code  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
MOVIE_DATA_PATH = data_file("movie_data.csv")
CLEANED_PATH = data_file("movie_data_cleaned.csv")
WIDE_WEEKENDS_PATH = data_file("wide_weekends.csv")  # made by make_wide_weekends.py; joined for the booking_ columns
REVIEW_LOG_PATH = data_file("match_review_log.csv")  # movies reviewed in fix_matches.py; never flagged
WIKIDATA_SCORES_PATH = data_file("wikidata_scores.csv")  # made by get_critic_scores_wikidata.py; optional
CRITIC_SCORE_OVERRIDES_PATH = Path(__file__).resolve().parent / "critic_score_overrides.csv"  # scores found by hand
WIDE_RELEASE_SHARE = 0.9  # opening theaters / max theaters at or above this counts as a wide release
MIN_MOVIES_FOR_FACTOR = 5  # fewer wide releases than this in a year: use all of that year's movies
NOMINATION_POINTS = 0.2
WIN_POINTS = 0.8
STILL_IN_RELEASE_WEEKS = 12  # opened fewer weeks than this before scraped_at: flagged still_in_release
TMDB_RUNTIME_TOLERANCE = 15  # minutes; a bigger runtime difference flags tmdb_suspect_match
# ------------------------------------------------------------------------------

DROPPED_COLUMNS = [
    "detail_url",
    "tmdb_title",
    "released",
    "tmdb_release_date",
    "languages",
    "production_companies",
    "production_countries",
    "tmdb_match",
    "tmdb_imdb_id",
    "tmdb_tagline",
    "tmdb_overview",
    "tmdb_budget",  # used as the backup for production_budget
    "tmdb_runtime",  # used as the backup for running_time
    "omdb_runtime",  # used for running_time
    "omdb_rated",  # used as the backup for rating
    "omdb_genre",  # used as the backup for genres
    "omdb_country",  # used as the backup for countries
    "omdb_language",  # used as the backup for languages
    "omdb_production",  # almost always blank; companies comes from TMDB and The Numbers
    "tmdb_collection",  # franchise (The Numbers) is used instead
    "year",  # OMDb's year; chart_date is used instead
]

# Columns made from several sources: the input column whose position they take,
# and the sources in order of preference (column, list separator).
GENRE_SOURCES = [("tmdb", "tmdb_genres", "|"), ("omdb", "omdb_genre", ",")]
COUNTRY_SOURCES = [("tmdb", "tmdb_production_countries", "|"), ("the-numbers", "production_countries", ","),
                   ("omdb", "omdb_country", ",")]
LANGUAGE_SOURCES = [("tmdb", "tmdb_spoken_languages", "|"), ("the-numbers", "languages", ","),
                    ("omdb", "omdb_language", ",")]
COMPANY_SOURCES = [("tmdb", "tmdb_production_companies", "|"), ("the-numbers", "production_companies", ",")]

# OMDb genre -> TMDB genre. OMDb genres TMDB doesn't have (Biography, Sport,
# Short, ...) are left out, so genres only ever holds TMDB's genre names.
TMDB_GENRES = {"Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family",
               "Fantasy", "History", "Horror", "Music", "Mystery", "Romance", "Science Fiction", "TV Movie",
               "Thriller", "War", "Western"}
OMDB_GENRES = {"Sci-Fi": "Science Fiction", "Musical": "Music", "Film-Noir": "Crime"}
COUNTRY_ALIASES = {
    "United States of America": "United States",
    "USA": "United States",
    "UK": "United Kingdom",
    "Republic of Korea": "South Korea",
    "Korea, Republic of": "South Korea",
    "Occupied Palestinian Territory": "Palestinian Territory",
}

# The Numbers separates list items with ", ", TMDB (get_movie_info.py) with "|".
COMMA_LIST_COLUMNS = [
    "franchise",
    "production_detail",
    "geographical_setting",
    "social_setting",
    "time_period_setting",
]
PIPE_LIST_COLUMNS = [
    "tmdb_keywords",
    "tmdb_cast",
    "tmdb_directors",
    "tmdb_producers",
    "tmdb_composers",
    "tmdb_writers",
    "tmdb_cinematographers",
    "tmdb_editors",
]
PIPE_ID_LIST_COLUMNS = [
    "tmdb_cast_ids",
    "tmdb_director_ids",
    "tmdb_producer_ids",
    "tmdb_composer_ids",
    "tmdb_writer_ids",
    "tmdb_cinematographer_ids",
    "tmdb_editor_ids",
]

REQUIRED_COLUMNS = [
    "movie_key",
    "chart_date",
    "scraped_at",
    "imdb_id",
    "tmdb_id",
    "tmdb_imdb_id",
    "opening_weekend",
    "legs",
    "production_budget",
    "theater_counts",
    "inflation_adjusted_domestic_box_office",
    "rating",
    "running_time",
    "imdb_rating",
    "metascore",
    "rotten_tomatoes",
    "awards",
    "tmdb_budget",
    "tmdb_runtime",
]

WIDE_WEEKENDS_COLUMNS = [  # what wide_weekends.csv must have
    "movie_key",
    "chart_date",
    "booking_date",
    "booking_rule",
    "wide_theaters",
    "wide_gross",
    "opened_limited",
    "distributor",
    "pending",
]

MPA_RATINGS = ["NC-17", "PG-13", "PG", "G", "R"]  # longest first, so "PG-13" isn't read as "PG"
OTHER_RATINGS = {
    "TV-MA": "R",
    "TV-14": "PG-13",
    "TV-PG": "PG",
    "TV-G": "G",
    "TV-Y": "G",
    "TV-Y7": "G",
    "TV-Y7-FV": "G",
    "X": "NC-17",
    "M": "PG",
    "GP": "PG",
    "M/PG": "PG",
    "NOT RATED": "NR",
    "UNRATED": "NR",
    "OPEN": "NR",  # The Numbers: released without an MPA rating
    "13+": "PG-13",  # OMDb, streaming-style age ratings
    "16+": "R",
    "NR": "NR",
    "APPROVED": "NR",
    "PASSED": "NR",
}


# ---------------------------------------------------------------------------
# Parsing single columns
# ---------------------------------------------------------------------------
def first_number(series: pd.Series) -> pd.Series:
    """The first number in each cell, ignoring "$" and thousands commas: "$1,234 (...)" -> 1234."""
    text = series.astype("string").str.replace(r"(?<=\d),(?=\d)", "", regex=True)
    return pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")


def theater_counts(series: pd.Series) -> pd.DataFrame:
    """"3,254 opening theaters/3,254 max. theaters, 2.0 weeks average run per theater"."""
    text = series.astype("string").str.replace(r"(?<=\d),(?=\d)", "", regex=True)

    def grab(pattern: str) -> pd.Series:
        return pd.to_numeric(text.str.extract(pattern, expand=False), errors="coerce")

    return pd.DataFrame({
        "opening_theaters": grab(r"(\d+) opening theaters?").astype("Int64"),
        "max_theaters": grab(r"(\d+) max\. theaters?").astype("Int64"),
        "avg_theater_run": grab(r"(\d+(?:\.\d+)?) weeks? average run"),
    })


def simple_rating(text) -> str | None:
    """"R for language. | (Rating bulletin ...)" -> "R". A real MPA rating anywhere in
    the cell wins ("Not Rated | ... | R for ..." -> "R"); otherwise the closest
    match for TV and old ratings; None if nothing is recognised."""
    if pd.isna(text):
        return None
    parts = [part.strip() for part in str(text).split("|")]
    for part in parts:
        for rating in MPA_RATINGS:
            if re.match(rf"{re.escape(rating)}(?![\w-])", part):
                return rating
    # "Open Previously rated NC-17": released unrated, but it had an MPA rating before.
    previous = re.search(r"previously rated (NC-17|PG-13|PG|G|R)(?![\w-])", str(text), re.IGNORECASE)
    if previous:
        return previous.group(1).upper()
    for part in parts:
        upper = part.upper()
        for other in sorted(OTHER_RATINGS, key=len, reverse=True):
            if re.match(rf"{re.escape(other)}(?![\w-])", upper):
                return OTHER_RATINGS[other]
    return None


def running_minutes(series: pd.Series) -> pd.Series:
    """"135 minutes" -> 135; also reads "2 hr 15 min"."""
    text = series.astype("string").str.lower()
    hours = pd.to_numeric(text.str.extract(r"(\d+)\s*(?:h|hr|hrs|hour|hours)\b", expand=False), errors="coerce")
    minutes = pd.to_numeric(text.str.extract(r"(\d+)\s*(?:m|min|mins|minute|minutes)\b", expand=False),
                            errors="coerce")
    total = hours.fillna(0) * 60 + minutes.fillna(0)
    return total.where(hours.notna() | minutes.notna())


def awards_score(text) -> float:
    """OMDb awards text -> NOMINATION_POINTS per nomination + WIN_POINTS per win.

    The "N wins & M nominations total" part already includes any Oscars named
    before it. The older OMDb wording, "Won 2 Oscars. Another 5 wins & ...",
    doesn't, so there the Oscars are added. Blank (no awards) is 0.
    """
    if pd.isna(text) or not str(text).strip():
        return 0.0
    text = str(text)
    wins = sum(int(n) for n in re.findall(r"(\d+) wins?\b", text, re.IGNORECASE))
    nominations = sum(int(n) for n in re.findall(r"(\d+) nominations?\b", text, re.IGNORECASE))
    if re.search(r"\banother\b", text, re.IGNORECASE):
        headline = re.match(r"\s*(won|nominated for) (\d+)", text, re.IGNORECASE)
        if headline and headline.group(1).lower() == "won":
            wins += int(headline.group(2))
        elif headline:
            nominations += int(headline.group(2))
    return round(NOMINATION_POINTS * nominations + WIN_POINTS * wins, 1)


def json_list(series: pd.Series, separator: str, as_int: bool = False) -> pd.Series:
    """"a|b" -> '["a", "b"]'. Blank cells become "[]"."""
    def convert(cell) -> str:
        if pd.isna(cell):
            return "[]"
        items = [item.strip() for item in str(cell).split(separator) if item.strip()]
        if as_int:
            items = [int(item) if item.isdigit() else item for item in items]
        return json.dumps(items, ensure_ascii=False)

    return series.map(convert)


# ---------------------------------------------------------------------------
# One column from several sources
# ---------------------------------------------------------------------------
def optional(df: pd.DataFrame, name: str) -> pd.Series:
    """A column, or all blanks if this movie_data.csv doesn't have it."""
    return df[name] if name in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")


def split_list(series: pd.Series, separator: str, convert=None) -> pd.Series:
    """"a|b" -> ["a", "b"]. convert maps each item (None drops it); duplicates are dropped."""
    def items(cell) -> list:
        if pd.isna(cell):
            return []
        result = []
        for item in str(cell).split(separator):
            item = " ".join(item.split())
            item = convert(item) if convert and item else item
            if item and item not in result:
                result.append(item)
        return result

    return series.map(items)


def first_filled(candidates: list[tuple[str, pd.Series]]) -> tuple[pd.Series, pd.Series]:
    """(value, source) per row from the first candidate that has one. A value is
    "missing" when it is NA or an empty list. Rows with none get NA / NA."""
    def present(series: pd.Series) -> pd.Series:
        return series.map(lambda v: len(v) > 0 if isinstance(v, list) else pd.notna(v))

    value = pd.Series([pd.NA] * len(candidates[0][1]), index=candidates[0][1].index, dtype=object)
    source = pd.Series(pd.NA, index=value.index, dtype="string")
    for name, series in candidates:
        take = source.isna() & present(series)
        value[take] = series[take]
        source[take] = name
    return value, source


def source_text(df: pd.DataFrame, column: str, separator: str) -> pd.Series:
    """A source column ready to split. Comma-separated language columns first get
    ISO's inverted names rejoined ("Greek, Ancient" -> "Ancient Greek")."""
    text = optional(df, column)
    if separator == "," and column in {c for _, c, _ in LANGUAGE_SOURCES}:
        text = text.map(lambda t: t if pd.isna(t) else join_inverted_names(t))
    return text


def merged_list(df: pd.DataFrame, sources: list[tuple[str, str, str]], convert=None) -> tuple[pd.Series, pd.Series]:
    """A JSON list column (and its source) from the first source with any items."""
    value, source = first_filled([(name, split_list(source_text(df, column, sep), sep, convert))
                                  for name, column, sep in sources])
    return value.map(lambda items: json.dumps(items if isinstance(items, list) else [], ensure_ascii=False)), source


def omdb_genre(name: str) -> str | None:
    name = OMDB_GENRES.get(name, name)
    return name if name in TMDB_GENRES else None


def merged_rating(numbers: pd.Series, omdb: pd.Series) -> tuple[pd.Series, pd.Series]:
    """A real MPA rating from The Numbers, else from OMDb, else NR from either,
    else NR by default (no rating listed means not rated)."""
    numbers, omdb = numbers.map(simple_rating), omdb.map(simple_rating)
    real = lambda s: s.where(s.notna() & (s != "NR"))  # noqa: E731
    not_rated = lambda s: s.where(s == "NR")  # noqa: E731
    default = pd.Series("NR", index=numbers.index)
    return first_filled([("the-numbers", real(numbers)), ("omdb", real(omdb)), ("the-numbers", not_rated(numbers)),
                         ("omdb", not_rated(omdb)), ("default", default)])


# ---------------------------------------------------------------------------
# Inflation
# ---------------------------------------------------------------------------
def inflation_factors(years: pd.Series, opening: pd.Series, legs: pd.Series, adjusted_domestic: pd.Series,
                      opening_theaters: pd.Series, max_theaters: pd.Series) -> pd.DataFrame:
    """One factor per year: inflation_adjusted_domestic / (legs * opening_weekend), the
    median over that year's wide releases (see the module docstring)."""
    ratio = adjusted_domestic / (legs * opening)
    usable = ratio.notna() & (legs > 0) & (opening > 0) & (adjusted_domestic > 0)
    wide = usable & (opening_theaters.astype("Float64") >= WIDE_RELEASE_SHARE * max_theaters.astype("Float64"))
    wide = wide.fillna(False).astype(bool)

    rows = []
    for year in sorted(years.dropna().unique()):
        in_year = years == year
        sample, basis = ratio[wide & in_year], "wide releases"
        if len(sample) < MIN_MOVIES_FOR_FACTOR:
            sample, basis = ratio[usable & in_year], "all movies"
        rows.append({
            "year": year,
            "factor": sample.median() if len(sample) else float("nan"),
            "movies": len(sample),
            "basis": basis,
            "spread_25_75": f"{sample.quantile(0.25):.3f}-{sample.quantile(0.75):.3f}" if len(sample) else "",
        })
    return pd.DataFrame(rows).set_index("year")


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
def tmdb_suspect_reasons(imdb_id: pd.Series, tmdb_imdb_id: pd.Series, numbers_runtime: pd.Series,
                         tmdb_runtime: pd.Series) -> pd.Series:
    """Why each row's TMDB match looks wrong; "" when it looks fine."""
    ids_differ = imdb_id.notna() & tmdb_imdb_id.notna() & (imdb_id.str.lower() != tmdb_imdb_id.str.lower())
    runtime_gap = (numbers_runtime - tmdb_runtime).abs()
    runtime_off = (runtime_gap > TMDB_RUNTIME_TOLERANCE).fillna(False)

    id_text = ("IMDb id " + imdb_id.astype("string") + " vs TMDB's " + tmdb_imdb_id.astype("string")).where(
        ids_differ, "")
    runtime_text = ("runtime " + numbers_runtime.astype("Int64").astype("string") + " vs TMDB's "
                    + tmdb_runtime.astype("Int64").astype("string") + " min").where(runtime_off, "")
    separator = ((id_text != "") & (runtime_text != "")).map({True: ", ", False: ""})
    return id_text + separator + runtime_text


def reviewed_rows(df: pd.DataFrame, path: Path) -> pd.Series:
    """True for movies in fix_matches.py's log (fixed or kept by hand). They are
    matched on movie_key and chart_date, or on movie_key alone when it is unique,
    in case a spreadsheet reformatted chart_date."""
    reviewed = pd.Series(False, index=df.index)
    if not path.exists():
        return reviewed
    log = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"movie_key", "chart_date"} <= set(log.columns):
        print(f"WARNING: {path.name} has no movie_key/chart_date columns; ignoring it.")
        return reviewed
    keys = set(zip(log["movie_key"].str.strip(), log["chart_date"].str.strip()))
    reviewed |= pd.Series([key in keys for key in zip(df["movie_key"], df["chart_date"])], index=df.index)
    unique_keys = df["movie_key"][~df["movie_key"].duplicated(keep=False)]
    reviewed |= df["movie_key"].isin(set(log["movie_key"].str.strip())) & df.index.isin(unique_keys.index)
    return reviewed


def load_wide_weekends(path: Path) -> pd.DataFrame:
    """wide_weekends.csv as text, one row per (movie_key, chart_date)."""
    wide = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    missing = [name for name in WIDE_WEEKENDS_COLUMNS if name not in wide.columns]
    if missing:
        sys.exit(f"{path.name} has no {', '.join(missing)} column(s). Rerun data/prep/make_wide_weekends.py.")
    repeated = wide.duplicated(["movie_key", "chart_date"], keep=False)
    if repeated.any():
        sys.exit(f"{path.name} has {int(repeated.sum())} rows sharing a movie_key and chart_date. "
                 f"Rerun data/prep/make_wide_weekends.py.")
    return wide


def booking_columns(df: pd.DataFrame, wide: pd.DataFrame, factor: pd.Series) -> dict[str, pd.Series]:
    """The booking columns for each row of df, from the wide_weekends row with the same
    movie_key and chart_date (blank when there is none)."""
    joined = df[["movie_key", "chart_date"]].merge(wide, how="left", on=["movie_key", "chart_date"])
    joined.index = df.index  # a left merge on unique keys keeps df's row order
    flag = lambda name: joined[name].map({"True": True, "False": False}).astype("boolean")  # noqa: E731
    return {
        "booking_date": joined["booking_date"],
        "booking_rule": joined["booking_rule"],
        "booking_theaters": pd.to_numeric(joined["wide_theaters"], errors="coerce").astype("Int64"),
        "inflation_adjusted_booking_weekend": (pd.to_numeric(joined["wide_gross"], errors="coerce")
                                               * factor).round().astype("Int64"),
        "opened_limited": flag("opened_limited"),
        "distributor": joined["distributor"],
        "pending": flag("pending"),
    }


CRITIC_COLUMNS = ["metascore", "rotten_tomatoes"]  # the ones Wikidata and the overrides file can fill


def load_extra_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Wikidata's scores, the hand-found ones) for each row of df, blank where there is
    none. Both are optional files."""
    wikidata = pd.DataFrame(index=df.index, columns=CRITIC_COLUMNS, dtype=float)
    if WIKIDATA_SCORES_PATH.exists():
        found = pd.read_csv(WIKIDATA_SCORES_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        found = found.drop_duplicates(["movie_key", "chart_date"])
        joined = df[["movie_key", "chart_date"]].merge(found, how="left", on=["movie_key", "chart_date"])
        joined.index = df.index
        for column in CRITIC_COLUMNS:
            wikidata[column] = pd.to_numeric(joined[f"wikidata_{column}"], errors="coerce")
    else:
        print(f"({WIKIDATA_SCORES_PATH.name} not found; critic scores are OMDb's only. "
              f"data/import/get_critic_scores_wikidata.py makes it.)")

    overrides = pd.DataFrame(index=df.index, columns=CRITIC_COLUMNS, dtype=float)
    if CRITIC_SCORE_OVERRIDES_PATH.exists():
        table = pd.read_csv(CRITIC_SCORE_OVERRIDES_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        dates = df["chart_date"].astype("string").str[:10]
        names = df["movie_name"].fillna(optional(df, "tmdb_title")).fillna("").astype(str).str.strip()
        unmatched = []
        for row in table.itertuples(index=False):
            date, name = row.chart_date.strip(), row.movie_name.strip()
            match = (dates == date) & (names == name)
            if not match.any():
                same_name = sorted(set(dates[names == name].dropna()))
                hint = f", the movie's chart_date is {' or '.join(same_name)}" if same_name else ""
                unmatched.append(f"{name} ({date}{hint})")
                continue
            for column in CRITIC_COLUMNS:
                value = pd.to_numeric(getattr(row, column).replace("%", "").split("/")[0].strip(), errors="coerce")
                if pd.notna(value):
                    overrides.loc[match, column] = value
        if unmatched:
            print(f"WARNING: {len(unmatched)} row(s) in {CRITIC_SCORE_OVERRIDES_PATH.name} match no movie "
                  f"(chart_date must be YYYY-MM-DD): {', '.join(unmatched[:10])}")
    return wikidata, overrides


def critic_columns(df: pd.DataFrame, wikidata: pd.DataFrame, overrides: pd.DataFrame) -> dict[str, dict[str, pd.Series]]:
    """The replacements for metascore and rotten_tomatoes (see "Critics" in the module docstring)."""
    out = {}
    for column in CRITIC_COLUMNS:
        value, source = first_filled([("override", overrides[column]), ("omdb", first_number(df[column])),
                                      ("wikidata", wikidata[column])])
        out[column] = {column: pd.to_numeric(value, errors="coerce"), f"{column}_source": source}
    return out


def clean(df: pd.DataFrame, wide: pd.DataFrame, reviewed: pd.Series | None = None,
          extra_scores: tuple[pd.DataFrame, pd.DataFrame] | None = None
          ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (cleaned data, inflation factor per year, why each TMDB match looks wrong).
    wide is wide_weekends.csv (see load_wide_weekends). Movies marked in reviewed aren't
    flagged (their reason is "")."""
    opening = first_number(df["opening_weekend"])
    legs = first_number(df["legs"])
    adjusted_domestic = first_number(df["inflation_adjusted_domestic_box_office"])
    theaters = theater_counts(df["theater_counts"])

    numbers_budget = first_number(df["production_budget"])
    tmdb_budget = first_number(df["tmdb_budget"])
    budget = numbers_budget.fillna(tmdb_budget)
    budget_source = pd.Series(pd.NA, index=df.index, dtype="string")
    budget_source[tmdb_budget.notna()] = "tmdb"
    budget_source[numbers_budget.notna()] = "the-numbers"

    years = df["chart_date"].astype("string").str[:4]
    factors = inflation_factors(years, opening, legs, adjusted_domestic,
                                theaters["opening_theaters"], theaters["max_theaters"])
    factor = years.map(factors["factor"]).astype(float)
    adjusted_opening = (opening * factor).round()
    adjusted_budget = (budget * factor).round()
    # Both sides in the same dollars, so this equals nominal domestic / nominal budget.
    budget_multiplier = (adjusted_domestic / adjusted_budget).round(2)

    numbers_runtime = running_minutes(df["running_time"])
    tmdb_runtime = first_number(df["tmdb_runtime"])
    if "omdb_runtime" in df.columns:
        omdb_runtime = running_minutes(df["omdb_runtime"])
    else:  # older movie_data.csv files (e.g. the sample) don't have it
        omdb_runtime = pd.Series(float("nan"), index=df.index)
    running_time = omdb_runtime.astype(float).fillna(numbers_runtime.astype(float)).fillna(tmdb_runtime.astype(float))
    _, runtime_source = first_filled([("omdb", omdb_runtime), ("the-numbers", numbers_runtime),
                                      ("tmdb", tmdb_runtime)])

    rating, rating_source = merged_rating(df["rating"], optional(df, "omdb_rated"))
    genres, genres_source = merged_list(df, GENRE_SOURCES, omdb_genre)
    countries, countries_source = merged_list(df, COUNTRY_SOURCES, lambda c: COUNTRY_ALIASES.get(c, c))
    languages, languages_source = merged_list(df, LANGUAGE_SOURCES, language_code)
    companies, companies_source = merged_list(df, COMPANY_SOURCES)
    movie_name = df["movie_name"].fillna(optional(df, "tmdb_title"))

    suspect = tmdb_suspect_reasons(df["imdb_id"], df["tmdb_imdb_id"], numbers_runtime, tmdb_runtime)
    if reviewed is not None:
        suspect = suspect.mask(reviewed.reindex(df.index, fill_value=False), "")
    scraped = pd.to_datetime(df["scraped_at"], errors="coerce").fillna(pd.Timestamp.today().normalize())
    weeks_out = (scraped - pd.to_datetime(df["chart_date"], errors="coerce")).dt.days / 7
    still_in_release = (weeks_out < STILL_IN_RELEASE_WEEKS).astype("boolean").mask(weeks_out.isna())

    # Each input column -> the column(s) that replace it, in the same position.
    replacements: dict[str, dict[str, pd.Series]] = {
        "scraped_at": {"still_in_release": still_in_release},
        "tmdb_id": {"tmdb_id": df["tmdb_id"], "tmdb_suspect_match": suspect != ""},
        "opening_weekend": {"inflation_adjusted_opening_weekend": adjusted_opening.astype("Int64"),
                            **booking_columns(df, wide, factor)},
        "legs": {"legs": legs},
        "production_budget": {
            "inflation_adjusted_production_budget": adjusted_budget.astype("Int64"),
            "budget_source": budget_source,
            "budget_multiplier": budget_multiplier,
        },
        "theater_counts": {name: theaters[name] for name in theaters.columns},
        "inflation_adjusted_domestic_box_office": {
            "inflation_adjusted_domestic_box_office": adjusted_domestic.round().astype("Int64"),
        },
        "movie_name": {"movie_name": movie_name},
        "rating": {"rating": rating.astype("string"), "rating_source": rating_source},
        "running_time": {"running_time": running_time.round().astype("Int64"), "runtime_source": runtime_source},
        "tmdb_genres": {"genres": genres, "genres_source": genres_source},
        "tmdb_production_countries": {"countries": countries, "countries_source": countries_source},
        "tmdb_spoken_languages": {"languages": languages, "languages_source": languages_source},
        "tmdb_production_companies": {"companies": companies, "companies_source": companies_source},
        "imdb_rating": {"imdb_rating": (first_number(df["imdb_rating"]) * 10).round(1)},
        **critic_columns(df, *(extra_scores or load_extra_scores(df))),
        "awards": {"awards_score": df["awards"].map(awards_score)},
    }
    for name in COMMA_LIST_COLUMNS:
        replacements[name] = {name: json_list(df[name], ",")}
    for name in PIPE_LIST_COLUMNS:
        replacements[name] = {name: json_list(df[name], "|")}
    for name in PIPE_ID_LIST_COLUMNS:
        replacements[name] = {name: json_list(df[name], "|", as_int=True)}

    columns: dict[str, pd.Series] = {}
    for name in df.columns:
        if name in DROPPED_COLUMNS:
            continue
        columns.update(replacements.get(name, {name: df[name]}))
    return pd.DataFrame(columns, index=df.index), factors, suspect


def print_summary(raw: pd.DataFrame, cleaned: pd.DataFrame, factors: pd.DataFrame, suspect: pd.Series) -> None:
    print(f"{len(cleaned):,} rows, {len(raw.columns)} columns in, {len(cleaned.columns)} out")
    print(f"Dropped: {', '.join(c for c in raw.columns if c not in cleaned.columns)}")
    print(f"Added:   {', '.join(c for c in cleaned.columns if c not in raw.columns)}")

    print("\nInflation factor per year (adjusted / nominal; 1.0 = the year The Numbers adjusts to):")
    print(factors.to_string(float_format=lambda x: f"{x:.3f}"))
    missing = factors.index[factors["factor"].isna()].tolist()
    if missing:
        print(f"WARNING: no factor for {', '.join(missing)}; their adjusted opening weekend, booking weekend and budget are blank.")

    print("\nSource of each merged column (<NA> = no source had it):")
    for name in ("budget", "rating", "runtime", "genres", "countries", "languages", "companies",
                 *CRITIC_COLUMNS):
        print(f"  {name + '_source:':19}", cleaned[f"{name}_source"].value_counts(dropna=False).to_dict())
    print("Rating:", cleaned["rating"].value_counts(dropna=False).to_dict())
    for column in ("rating", "omdb_rated"):
        text = optional(raw, column)
        unknown = text[text.notna() & text.map(simple_rating).isna()]
        if len(unknown):
            print(f"WARNING: {len(unknown)} {column} value(s) not recognised (the next source was used): "
                  f"{sorted(unknown.unique())[:10]}")
    unknown_languages = set()
    for _, column, separator in LANGUAGE_SOURCES:
        names = split_list(source_text(raw, column, separator), separator).explode().dropna()
        unknown_languages |= {n for n in names.unique() if is_language(n) and language_code(n) is None}
    if unknown_languages:
        print(f"WARNING: languages with no code (left out of languages; add them to "
              f"data/prep/language_codes.py): {sorted(unknown_languages)}")
    no_booking = int(cleaned["booking_date"].isna().sum())
    if no_booking:
        print(f"WARNING: {no_booking} movie(s) have no row in {WIDE_WEEKENDS_PATH.name} (booking columns blank). "
              f"Rerun data/prep/make_wide_weekends.py.")
    later = cleaned["booking_date"].notna() & (cleaned["booking_date"] != cleaned["chart_date"])
    print(f"Booking weekend: {int(later.sum())} movie(s) booked after their first weekend, "
          f"{int(cleaned['opened_limited'].sum())} opened limited, {int(cleaned['pending'].sum())} pending, "
          f"{int(cleaned['inflation_adjusted_booking_weekend'].isna().sum())} with no booking weekend gross")
    print("Running time blank:", int(cleaned["running_time"].isna().sum()))
    print(f"Still in release (opened under {STILL_IN_RELEASE_WEEKS} weeks before scraping):",
          int(cleaned["still_in_release"].sum()))

    flagged = suspect[suspect != ""]
    print(f"\ntmdb_suspect_match: {len(flagged)} movie(s)")
    for index, reason in flagged.items():
        print(f"  - {raw.at[index, 'movie_name']} -> TMDB {raw.at[index, 'tmdb_id']} "
              f"\"{raw.at[index, 'tmdb_title']}\": {reason}")


def main() -> int:
    if not MOVIE_DATA_PATH.exists():
        sys.exit(f"{MOVIE_DATA_PATH} not found. Run the import scripts first, or change MOVIE_DATA_PATH.")
    if MOVIE_DATA_PATH.resolve() == CLEANED_PATH.resolve():
        sys.exit("CLEANED_PATH must be a different file from MOVIE_DATA_PATH.")
    if not WIDE_WEEKENDS_PATH.exists():
        sys.exit(f"{WIDE_WEEKENDS_PATH} not found. Run data/prep/make_wide_weekends.py first "
                 f"(it needs weekend_charts.csv and release_info.csv), or change WIDE_WEEKENDS_PATH.")

    raw = pd.read_csv(MOVIE_DATA_PATH, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    missing = [name for name in REQUIRED_COLUMNS if name not in raw.columns]
    if missing:
        sys.exit(f"{MOVIE_DATA_PATH.name} has no {', '.join(missing)} column(s).")

    reviewed = reviewed_rows(raw, REVIEW_LOG_PATH)
    cleaned, factors, suspect = clean(raw, load_wide_weekends(WIDE_WEEKENDS_PATH), reviewed)
    CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEANED_PATH, index=False, encoding="utf-8")  # replaces any earlier output
    print(f"Wrote {CLEANED_PATH}\n")
    print_summary(raw, cleaned, factors, suspect)
    if reviewed.any():
        print(f"({int(reviewed.sum())} movie(s) in {REVIEW_LOG_PATH.name} were reviewed by hand and aren't flagged.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
