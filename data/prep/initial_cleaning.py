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
    Theaters     theater_counts becomes opening_theaters, max_theaters and
                 avg_theater_run (weeks).
    Rating       just the rating: G, PG, PG-13, R, NC-17 or NR. TV and old
                 ratings are mapped to the closest one (TV-MA -> R, ...). A
                 blank rating (none listed) is NR as well.
    Runtime      running_time in minutes: OMDb's runtime (omdb_runtime), else The
                 Numbers' running_time, else tmdb_runtime. The Numbers' runtime
                 is often wrong (Tenet: 110 instead of 150). It is still the one
                 compared for tmdb_suspect_match, because TMDB is usually found
                 from OMDb's IMDb id, so OMDb and TMDB agree even on a wrong match.
    Lists        list columns become JSON arrays, e.g. ["Action", "Drama"]
                 (read back with json.loads). An empty list is [].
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
    Dropped      scraped_at, detail_url, tmdb_title (movie_name is kept), released,
                 tmdb_release_date, languages, production_companies,
                 production_countries, tmdb_match, tmdb_imdb_id, tmdb_tagline,
                 tmdb_overview, plus the columns replaced above.
                 franchise is kept (as a list): tmdb_collection misses shared
                 universes such as DC Universe and Star Wars.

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

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
MOVIE_DATA_PATH = data_file("movie_data.csv")
CLEANED_PATH = data_file("movie_data_cleaned.csv")
REVIEW_LOG_PATH = data_file("match_review_log.csv")  # movies reviewed in fix_matches.py; never flagged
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
]

# The Numbers separates list items with ", ", TMDB (get_movie_info.py) with "|".
COMMA_LIST_COLUMNS = [
    "franchise",
    "production_detail",
    "geographical_setting",
    "social_setting",
    "time_period_setting",
]
PIPE_LIST_COLUMNS = [
    "tmdb_collection",
    "tmdb_production_countries",
    "tmdb_genres",
    "tmdb_spoken_languages",
    "tmdb_production_companies",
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


def clean(df: pd.DataFrame, reviewed: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (cleaned data, inflation factor per year, why each TMDB match looks wrong).
    Movies marked in reviewed aren't flagged (their reason is "")."""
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
    runtime_source = pd.Series("tmdb", index=df.index).where(tmdb_runtime.notna(), "none")
    runtime_source = runtime_source.mask(numbers_runtime.notna(), "the-numbers").mask(omdb_runtime.notna(), "omdb")
    print("Runtime source:", runtime_source.value_counts().to_dict())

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
        "opening_weekend": {"inflation_adjusted_opening_weekend": adjusted_opening.astype("Int64")},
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
        # Blank means The Numbers lists no MPA rating, i.e. not rated. A rating that
        # is there but isn't recognised stays blank, so print_summary warns about it.
        "rating": {"rating": df["rating"].map(simple_rating).astype("string").mask(df["rating"].isna(), "NR")},
        "running_time": {"running_time": running_time.round().astype("Int64")},
        "imdb_rating": {"imdb_rating": (first_number(df["imdb_rating"]) * 10).round(1)},
        "metascore": {"metascore": first_number(df["metascore"])},
        "rotten_tomatoes": {"rotten_tomatoes": first_number(df["rotten_tomatoes"])},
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
        print(f"WARNING: no factor for {', '.join(missing)}; their adjusted opening weekend and budget are blank.")

    print("\nBudget source:", cleaned["budget_source"].value_counts(dropna=False).to_dict())
    print("Rating:", cleaned["rating"].value_counts(dropna=False).to_dict())
    unknown = raw["rating"][raw["rating"].notna() & cleaned["rating"].isna()]
    if len(unknown):
        print(f"WARNING: {len(unknown)} rating(s) not recognised (left blank): {sorted(unknown.unique())[:10]}")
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

    raw = pd.read_csv(MOVIE_DATA_PATH, dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")
    missing = [name for name in REQUIRED_COLUMNS if name not in raw.columns]
    if missing:
        sys.exit(f"{MOVIE_DATA_PATH.name} has no {', '.join(missing)} column(s).")

    reviewed = reviewed_rows(raw, REVIEW_LOG_PATH)
    cleaned, factors, suspect = clean(raw, reviewed)
    CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEANED_PATH, index=False, encoding="utf-8")  # replaces any earlier output
    print(f"Wrote {CLEANED_PATH}\n")
    print_summary(raw, cleaned, factors, suspect)
    if reviewed.any():
        print(f"({int(reviewed.sum())} movie(s) in {REVIEW_LOG_PATH.name} were reviewed by hand and aren't flagged.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
