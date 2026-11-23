"""Add OMDb ratings to the box office data, a day's worth of requests at a time.

Reads the box office CSV (INPUT_PATH) and looks up every movie whose
inflation-adjusted domestic box office is at least MIN_BOX_OFFICE. Files:
    RATINGS_PATH     one row per matched movie: its key, name and year, then what
                     OMDb returned (ratings, awards, ...).
    MOVIE_DATA_PATH  the box office rows of the matched movies, plus every
                     OMDb column from the ratings file. Nothing is merged or
                     filled in, so duplicate-looking columns (e.g. rating and
                     omdb_rated) are left for later cleaning.
    SKIPPED_PATH     movies that need a human look (see below). You edit this.
    NOT_FOUND_PATH   movies given up on, so they aren't looked up again. The
                     script maintains this; delete a row to try that movie again.
Both CSVs are rebuilt in box office order on every save, so a movie added or
removed later always lands in the right place.

OMDb's free tier allows 1000 requests a day. The script just runs until OMDb
says the limit is reached (or an error occurs), saves, and tells you where it
got to. Rerun it the next day to continue; anything already in one of the
files above is not looked up again.

If a title isn't found, other forms of the title are tried (each side of a colon
or dash, e.g. "John Wick: Ballerina" -> "John Wick", "Ballerina") and nearby
years (up to MAX_YEAR_OFFSET away), up to MAX_ATTEMPTS requests. A match found
2 or more years off is marked suspicious. A movie that is never found can use
all MAX_ATTEMPTS requests.

Reviewing SKIPPED_PATH
    A run writes two kinds of rows there:
      not_found   No match. Fill in imdb_id (a "tt..." ID or an IMDb URL) to
                  include the movie, or leave it blank to give up on it.
      suspicious  A match whose release date doesn't fit (more than
                  SUSPICIOUS_DAYS after the chart date, far from its year, or
                  found by searching 2+ years off).
                  It is kept in the CSVs by default (keep = TRUE). Set keep to
                  FALSE to remove it, or fill in imdb_id to replace it.
    At the start of the next run the script applies your edits (an ID costs one
    request) and empties the file, apart from rows with an imdb_id that OMDb
    didn't return. Those are left exactly as you wrote them and tried again
    next run; a row with an ID is only ever removed once its movie is found.
    Rows with no ID that would be given up on are listed first and you are
    asked to confirm, so a rerun without reviewing can't drop them.

Usage (from the repo root), after adjusting the settings below:
    python data/import/get_ratings.py

The API key is read from OMDB_API_KEY (set it in .env).
"""

import csv
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

DATA_DIR = Path(__file__).resolve().parent.parent

def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
INPUT_PATH = data_file("box_office.csv")
RATINGS_PATH = data_file("ratings.csv")
MOVIE_DATA_PATH = data_file("movie_data.csv")
SKIPPED_PATH = data_file("skipped.csv")
NOT_FOUND_PATH = data_file("not-found.csv")
MIN_BOX_OFFICE = 500_000  # movies below this inflation-adjusted domestic total aren't looked up
SUSPICIOUS_DAYS = 200  # flag a match released more than this many days after its chart date
MAX_ATTEMPTS = 25  # most requests spent on one movie before calling it not found
MAX_YEAR_OFFSET = 3  # also search this many years either side (2+ years off is flagged suspicious)
# ------------------------------------------------------------------------------

OMDB_URL = "https://www.omdbapi.com/"
TIMEOUT_SECONDS = 10
SAVE_EVERY = 25  # movies between saves (a save also happens on exit)

BOX_OFFICE_COLUMN = "inflation_adjusted_domestic_box_office"

REASON_NOT_FOUND = "not_found"
REASON_SUSPICIOUS = "suspicious"
REASON_WRONG_MATCH = "wrong_match"  # a suspicious match you set keep = FALSE on

# Columns that identify a movie in ratings.csv. movie_data.csv already has these
# from the box office file, so they aren't added to it again.
IDENTITY_COLUMNS = ["movie_key", "chart_date", "movie_name"]

# Columns built from OMDb's response.
OMDB_COLUMNS = [
    "year",
    "released",
    "imdb_id",
    "imdb_rating",
    "metascore",
    "rotten_tomatoes",
    "awards",
]

# OMDb fields kept as they are. The omdb_ prefix marks them as OMDb's version of
# something the box office file may also have (rating, runtime, genre, ...).
# ratings.csv column -> OMDb field
OMDB_FIELD_COLUMNS = {
    "omdb_rated": "Rated",
    "omdb_runtime": "Runtime",
    "omdb_genre": "Genre",
    "omdb_country": "Country",
    "omdb_language": "Language",
    "omdb_production": "Production",
}

RATINGS_FIELDNAMES = [*IDENTITY_COLUMNS, *OMDB_COLUMNS, *OMDB_FIELD_COLUMNS]
SKIPPED_FIELDNAMES = [
    "movie_name", "year", "movie_key", "chart_date", "box_office",
    "reason", "detail", "imdb_id", "keep", "note",
]
NOT_FOUND_FIELDNAMES = ["movie_key", "chart_date", "movie_name", "reason"]

Key = tuple[str, str]  # (movie_key, chart_date)


def row_key(row: dict) -> Key:
    return (row["movie_key"], row["chart_date"])


def label(row: dict) -> str:
    """A movie's name for the console; some box office rows have a blank name."""
    return row.get("movie_name") or row.get("movie_key", "?")


# Spreadsheets often rewrite "2026-11-06" as "11/6/2026" or "11-06-26" when saving a CSV.
DATE_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%y-%m-%d",
    "%m/%d/%Y", "%m/%d/%y", "%m-%d-%Y", "%m-%d-%y",  # month first
    "%d/%m/%Y", "%d-%m-%Y", "%d-%m-%y",              # day first
    "%d-%b-%y", "%d-%b-%Y", "%b %d, %Y",
)


def date_readings(text: str) -> set[str]:
    """Every YYYY-MM-DD date the text could mean. "03-04-15" is ambiguous (March 4
    or April 3, 2015, ...), so all readings are returned and the caller picks the
    one that matches a real chart date."""
    text = text.strip()
    readings = set()
    for fmt in DATE_FORMATS:
        try:
            readings.add(datetime.strptime(text, fmt).date().isoformat())
        except ValueError:
            continue
    return readings


# ---------------------------------------------------------------------------
# Stopping conditions
# ---------------------------------------------------------------------------
class OmdbError(Exception):
    """OMDb or the network failed in a way that should stop the run."""


class RequestLimitReached(OmdbError):
    """OMDb says the daily limit is used up."""


# ---------------------------------------------------------------------------
# OMDb
# ---------------------------------------------------------------------------
class OmdbClient:
    """Makes OMDb requests. requests_made is only used for the console display."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.requests_made = 0
        self.last_error = ""  # OMDb's message for the most recent "not found"
        self.session = requests.Session()

    def redact(self, text: str) -> str:
        """Hide the API key; request errors often include the full URL."""
        return text.replace(self.api_key, "***")

    def fetch(self, params: dict) -> dict | None:
        """Return OMDb's data for a query, or None if OMDb doesn't know it."""
        self.requests_made += 1
        try:
            response = self.session.get(
                OMDB_URL, params={**params, "apikey": self.api_key}, timeout=TIMEOUT_SECONDS
            )
        except requests.RequestException as error:
            raise OmdbError(self.redact(f"request failed: {error}")) from None
        try:
            data = response.json()
        except ValueError:
            raise OmdbError(f"HTTP {response.status_code}, response was not JSON") from None

        if data.get("Response") == "True":
            return data
        message = str(data.get("Error", f"HTTP {response.status_code}"))
        lowered = message.lower()
        if "limit" in lowered:  # "Request limit reached!"
            raise RequestLimitReached(message)
        if "not found" in lowered or "incorrect imdb id" in lowered:
            self.last_error = message
            return None
        raise OmdbError(message)  # e.g. "Invalid API key!"

    def lookup(self, title: str, year: int | None) -> dict | None:
        params = {"t": title}
        if year:
            params["y"] = str(year)
        return self.fetch(params)

    def lookup_id(self, imdb_id: str) -> dict | None:
        return self.fetch({"i": imdb_id})


def normalize_title(title: str) -> str:
    """Straighten curly quotes and tidy spaces."""
    title = title.replace("\u2018", "'").replace("\u2019", "'")
    title = title.replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(title.split())


TITLE_SEPARATOR = re.compile(r"\s*[:\u2013\u2014]\s*|\s+-\s+")  # colon, en/em dash, spaced hyphen
MIN_PART_LENGTH = 3  # skip tiny pieces of a title; they would match unrelated movies


def title_candidates(name: str) -> list[str]:
    """Titles to try, full first: the whole title, without (...), then each side
    of a colon or dash ("John Wick: Ballerina" -> "John Wick", "Ballerina")."""
    full = normalize_title(name)
    no_parentheses = re.sub(r"\s*\([^)]*\)", "", full).strip()
    parts = [part.strip() for part in TITLE_SEPARATOR.split(no_parentheses)]
    candidates = []
    for title in (full, no_parentheses, *(p for p in parts if len(p) >= MIN_PART_LENGTH)):
        if title and title not in candidates:
            candidates.append(title)
    return candidates


def movie_year(row: dict) -> int | None:
    """Release year: the "(2026...)" part of movie_key, else the chart's year."""
    match = re.search(r"\((\d{4})", row.get("movie_key", ""))
    if match:
        return int(match.group(1))
    match = re.match(r"(\d{4})", row.get("chart_date", ""))
    return int(match.group(1)) if match else None


def year_offsets() -> list[int]:
    """0, +1, -1, +2, -2, ... out to MAX_YEAR_OFFSET."""
    return [0] + [step for n in range(1, MAX_YEAR_OFFSET + 1) for step in (n, -n)]


def attempts_for(row: dict) -> list[tuple[str, int | None, int]]:
    """(title, year, offset) to try in order: every title at the year, then at
    year+1, year-1, year+2, ... Without a year, just the titles."""
    titles = title_candidates(row["movie_name"])
    year = movie_year(row)
    if year is None:
        return [(title, None, 0) for title in titles]
    return [(title, year + offset, offset) for offset in year_offsets() for title in titles]


def find_movie(client: OmdbClient, row: dict) -> tuple[dict | None, int]:
    """Try the title/year fallbacks in turn.

    Returns (OMDb's data, how many years off the search was), or (None, 0) if
    nothing matched.
    """
    for title, year, offset in attempts_for(row)[:MAX_ATTEMPTS]:
        data = client.lookup(title, year)
        if data is not None:
            return data, offset
    return None, 0


def clean(value: str | None) -> str:
    """OMDb uses "N/A" for missing values."""
    value = (value or "").strip()
    return "" if value == "N/A" else value


def first_number(text: str) -> str:
    """'57%' -> '57', '55/100' -> '55', '6.1/10' -> '6.1'."""
    match = re.match(r"\s*(\d+(?:\.\d+)?)", text)
    return match.group(1) if match else ""


def year_of(text: str | None) -> int | None:
    """First four digits: '2025' and the series range '2025–' both give 2025."""
    match = re.match(r"\s*(\d{4})", text or "")
    return int(match.group(1)) if match else None


def parse_release(text: str) -> date | None:
    try:
        return datetime.strptime(text, "%d %b %Y").date()
    except ValueError:
        return None


def make_ratings_row(box: dict, data: dict) -> dict:
    """Build a ratings.csv row from a box office row and an OMDb response."""
    by_source = {item.get("Source"): item.get("Value", "") for item in data.get("Ratings", [])}
    year = year_of(data.get("Year")) or movie_year(box)
    row = {
        "movie_key": box["movie_key"],
        "chart_date": box["chart_date"],
        "movie_name": box["movie_name"],
        "year": year or "",
        "released": clean(data.get("Released")),
        "imdb_id": clean(data.get("imdbID")),
        "imdb_rating": clean(data.get("imdbRating")) or first_number(by_source.get("Internet Movie Database", "")),
        "metascore": clean(data.get("Metascore")) or first_number(by_source.get("Metacritic", "")),
        "rotten_tomatoes": first_number(by_source.get("Rotten Tomatoes", "")),
        "awards": clean(data.get("Awards")),
    }
    for column, omdb_field in OMDB_FIELD_COLUMNS.items():
        row[column] = clean(data.get(omdb_field))
    return row


def suspicious_reason(box: dict, data: dict, year_offset: int = 0) -> str | None:
    """Why a match looks wrong, or None. Only automatic (title) matches are checked."""
    reasons = []
    if abs(year_offset) >= 2:
        reasons.append(f"found searching {abs(year_offset)} years off the box office year")
    released = parse_release(clean(data.get("Released")))
    if released is not None:
        days = (released - date.fromisoformat(box["chart_date"])).days
        year = year_of(data.get("Year"))
        if days > SUSPICIOUS_DAYS:
            reasons.append(f"released {released}, {days} days after the chart date")
        elif year and abs(released.year - year) > 1:
            reasons.append(f"released {released}, far from its year {year}")
    return "; ".join(reasons) or None


def money(text: str | None) -> int:
    """'$50,778,654' -> 50778654; blank -> 0."""
    digits = re.sub(r"\D", "", text or "")
    return int(digits) if digits else 0


def extract_imdb_id(text: str) -> str | None:
    """Find the tt... ID in a bare ID or a pasted IMDb URL."""
    match = re.search(r"tt\d+", text, re.IGNORECASE)
    return match.group(0).lower() if match else None


# ---------------------------------------------------------------------------
# CSV files
# ---------------------------------------------------------------------------
def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    """Read a CSV; cells missing from short rows come back as empty strings."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = [{name: (row.get(name) or "") for name in fieldnames} for row in reader]
    return fieldnames, rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write through a temp file so an interrupted save can't corrupt the CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    try:
        temp.replace(path)
    except PermissionError:
        # Replacing can fail while another program (an editor, a spreadsheet) has
        # the file open. Writing into the existing file sometimes still works.
        shutil.copyfile(temp, path)  # raises PermissionError again if it is really locked
        temp.unlink(missing_ok=True)


def read_optional(path: Path, required: list[str]) -> list[dict]:
    """Rows of a CSV this script wrote earlier; [] if it doesn't exist yet."""
    if not path.exists():
        return []
    fieldnames, rows = read_csv(path)
    missing = [c for c in required if c not in fieldnames]
    if missing and (rows or fieldnames):
        sys.exit(
            f"{path} has no {', '.join(missing)} column, so it comes from an older version of "
            "this script. Delete it (and the other output files) to start over, or point "
            "the output settings at new file names."
        )
    return rows


class Data:
    """Everything the script tracks, keyed by (movie_key, chart_date)."""

    def __init__(self, box_fields: list[str], box_rows: list[dict]):
        self.box_fields = box_fields
        self.box_rows = box_rows
        self.box_by_key = {row_key(row): row for row in box_rows}
        self.order = {key: i for i, key in enumerate(self.box_by_key)}
        self.keys_by_movie_key: dict[str, list[Key]] = defaultdict(list)
        for key in self.box_by_key:
            self.keys_by_movie_key[key[0]].append(key)
        self.ratings: dict[Key, dict] = {}
        self.not_found: dict[Key, dict] = {}
        self.skipped: list[dict] = []

    def load(self) -> None:
        for row in read_optional(RATINGS_PATH, ["movie_key", "chart_date"]):
            self.ratings[row_key(row)] = row
        for row in read_optional(NOT_FOUND_PATH, ["movie_key", "chart_date"]):
            self.not_found[row_key(row)] = row
        self.skipped = read_optional(SKIPPED_PATH, ["movie_key", "chart_date"])
        stray = {
            RATINGS_PATH.name: sum(1 for k in self.ratings if k not in self.box_by_key),
            NOT_FOUND_PATH.name: sum(1 for k in self.not_found if k not in self.box_by_key),
            SKIPPED_PATH.name: sum(1 for r in self.skipped if self.match_key(r) is None),
        }
        if any(stray.values()):
            counts = ", ".join(f"{n} in {name}" for name, n in stray.items() if n)
            print(f"WARNING: some movies aren't in {INPUT_PATH.name} ({counts}); "
                  "is INPUT_PATH the file these were made from?")

    def match_key(self, row: dict) -> Key | None:
        """The box office key for a row from skipped.csv, or None if there isn't one.

        Tries the exact key first. If a spreadsheet changed the chart_date, the
        movie_key alone is enough when it is unique. A movie that appears on more
        than one chart date is matched by reading the date every way it could mean.
        """
        key = row_key(row)
        if key in self.box_by_key:
            return key
        candidates = self.keys_by_movie_key.get(row["movie_key"].strip(), [])
        if len(candidates) == 1:
            return candidates[0]
        readings = date_readings(row["chart_date"])
        matches = [k for k in candidates if k[1] in readings]
        return matches[0] if len(matches) == 1 else None

    def why_unmatched(self, row: dict) -> str:
        candidates = self.keys_by_movie_key.get(row["movie_key"].strip(), [])
        if not candidates:
            return f"no movie with movie_key {row['movie_key']!r} in {INPUT_PATH.name}"
        dates = ", ".join(k[1] for k in candidates)
        return f"{len(candidates)} entries with this movie_key (chart dates {dates}); couldn't tell which one {row['chart_date']!r} means"

    def known_keys(self) -> set[Key]:
        skipped = (self.match_key(row) for row in self.skipped)
        return {*self.ratings, *self.not_found, *(k for k in skipped if k)}

    def in_box_order(self, rows) -> list[dict]:
        return sorted(rows, key=lambda row: self.order.get(row_key(row), len(self.order)))

    def movie_data(self) -> tuple[list[str], list[dict]]:
        """Box office rows of matched movies, in box office order, with every
        ratings.csv column the box office file doesn't already have."""
        new_columns = [c for c in RATINGS_FIELDNAMES if c not in self.box_fields]
        rows = []
        for box in self.box_rows:
            rating = self.ratings.get(row_key(box))
            if rating is None:
                continue
            rows.append({**box, **{column: rating.get(column, "") for column in new_columns}})
        return self.box_fields + new_columns, rows

    def save(self) -> list[Path]:
        """Write all four files and return the ones that couldn't be written.

        The order matters if a save is cut short: not-found.csv and ratings.csv
        come before skipped.csv, so a movie leaving skipped.csv is already
        recorded somewhere else and is never searched for again by mistake.
        One locked file doesn't stop the others from being saved.
        """
        fieldnames, movie_rows = self.movie_data()
        files = [
            (NOT_FOUND_PATH, NOT_FOUND_FIELDNAMES, self.in_box_order(self.not_found.values())),
            (RATINGS_PATH, RATINGS_FIELDNAMES, self.in_box_order(self.ratings.values())),
            (MOVIE_DATA_PATH, fieldnames, movie_rows),
            (SKIPPED_PATH, SKIPPED_FIELDNAMES, self.skipped),  # as is: your rows keep their order
        ]
        failed = []
        for path, names, rows in files:
            try:
                write_csv(path, names, rows)
            except OSError as error:
                failed.append(path)
                print(f"\nWARNING: couldn't save {path} ({error}). If it is open in an editor or "
                      "spreadsheet, close it. It is safe to rerun: nothing is lost.")
        return failed


def skipped_row(box: dict, reason: str, detail: str) -> dict:
    return {
        "movie_name": box["movie_name"],
        "year": movie_year(box) or "",
        "movie_key": box["movie_key"],
        "chart_date": box["chart_date"],
        "box_office": box.get(BOX_OFFICE_COLUMN, ""),
        "reason": reason,
        "detail": detail,
        "imdb_id": "",
        "keep": "TRUE" if reason == REASON_SUSPICIOUS else "",
        "note": "",
    }


def not_found_row(row: dict, reason: str) -> dict:
    """row is a box office row (or any row with these three columns)."""
    return {
        "movie_key": row["movie_key"],
        "chart_date": row["chart_date"],
        "movie_name": row["movie_name"],
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Reviewing skipped.csv
# ---------------------------------------------------------------------------
def wants_keep(row: dict) -> bool:
    """keep column: anything but FALSE/NO/0 (including blank) means keep."""
    return row.get("keep", "").strip().lower() not in ("false", "f", "no", "n", "0")


def rows_to_give_up(skipped: list[dict]) -> list[dict]:
    """not_found rows with no imdb_id: reviewing them means giving up on them."""
    return [r for r in skipped if r["reason"] == REASON_NOT_FOUND and not r["imdb_id"].strip()]


def confirm_give_up(rows: list[dict]) -> None:
    """Ask before dropping unreviewed rows for good; exit without changing anything unless confirmed."""
    print(f"{len(rows)} not-found movie(s) in {SKIPPED_PATH.name} have no imdb_id and will be")
    print(f"given up on for good (they move to {NOT_FOUND_PATH.name}):")
    for row in rows[:15]:
        print(f"  - {label(row)}")
    if len(rows) > 15:
        print(f"  ... and {len(rows) - 15} more")
    try:
        answer = input("Continue? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        sys.exit("Nothing was changed. Fill in imdb_id for the movies you want, then rerun.")


def check_skipped_ids(data: Data) -> None:
    """Exit before any request if a row with an imdb_id can't be matched to the box
    office file. Such rows would otherwise be dropped and their movies searched
    for by name instead of by the ID you gave."""
    unmatched = [r for r in data.skipped if r["imdb_id"].strip() and data.match_key(r) is None]
    if not unmatched:
        return
    print(f"{len(unmatched)} row(s) in {SKIPPED_PATH.name} have an imdb_id but can't be matched to a movie in "
          f"{INPUT_PATH.name} (by movie_key and chart_date):")
    for row in unmatched[:30]:
        print(f"  - {label(row)!r} {row['imdb_id'].strip()}: {data.why_unmatched(row)}")
    if len(unmatched) > 30:
        print(f"  ... and {len(unmatched) - 30} more")
    sys.exit("Nothing was changed and no requests were made. Make sure movie_key and chart_date "
             "weren't altered when you edited the file (spreadsheets often reformat them), and "
             "that INPUT_PATH is the file these rows came from.")


def review_skipped(data: Data, client: OmdbClient) -> None:
    """Apply your edits to skipped.csv.

    Rows with an imdb_id are looked up by that ID. They are only removed from the
    file once OMDb returns the movie; otherwise they are left exactly as they are
    (also if a request fails partway), to be tried again next run.
    """
    if not data.skipped:
        return
    id_rows = []
    for row in data.skipped:
        key = data.match_key(row)
        if row["imdb_id"].strip():
            id_rows.append(row)  # unmatched ones were ruled out by check_skipped_ids
        elif key is None:
            print(f"  ignoring {label(row)}: not in {INPUT_PATH.name}")
        elif row["reason"] == REASON_SUSPICIOUS:
            if not wants_keep(row):
                data.ratings.pop(key, None)
                data.not_found[key] = not_found_row(data.box_by_key[key], REASON_WRONG_MATCH)
                print(f"  removed wrong match: {label(row)}")
        else:
            data.not_found[key] = not_found_row(data.box_by_key[key], REASON_NOT_FOUND)
    data.skipped = list(id_rows)  # rows that need a request stay until they succeed

    if id_rows:
        print(f"  looking up {len(id_rows)} movie(s) by IMDb ID")
    results: dict[str, tuple[dict | None, str]] = {}  # ID -> (data, OMDb's error); repeats cost no request
    for row in id_rows:
        text = row["imdb_id"].strip()
        imdb_id = extract_imdb_id(text)
        if imdb_id is None:
            print(f"  {label(row)}: couldn't read an IMDb ID from {text!r} (left in {SKIPPED_PATH.name})")
            continue
        key = data.match_key(row)
        if data.ratings.get(key, {}).get("imdb_id", "").lower() == imdb_id:
            # Already added (e.g. an earlier run was cut off before skipped.csv was saved).
            data.not_found.pop(key, None)
            data.skipped.remove(row)
            print(f"  already added: {label(row)} -> {imdb_id}")
            continue
        if imdb_id not in results:
            data_for_id = client.lookup_id(imdb_id)
            results[imdb_id] = (data_for_id, "" if data_for_id else client.last_error)
        found, error = results[imdb_id]
        if found is None:
            print(f"  {label(row)}: {imdb_id} -> OMDb said {error!r} (left in {SKIPPED_PATH.name})")
            continue
        data.ratings[key] = make_ratings_row(data.box_by_key[key], found)
        data.not_found.pop(key, None)
        data.skipped.remove(row)
        print(f"  added by ID: {label(row)} -> {imdb_id} ({found.get('Title', '?')})")


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    mins, secs = divmod(rest, 60)
    return f"{hours}h{mins:02d}m" if hours else f"{mins}m{secs:02d}s"


def describe(row: dict) -> str:
    parts = [row["imdb_id"]]
    for label, key in (("IMDb", "imdb_rating"), ("RT", "rotten_tomatoes"), ("MC", "metascore")):
        parts.append(f"{label} {row[key] or '-'}")
    return "  ".join(parts)


def progress_line(done, total, client, started, name, year, outcome) -> str:
    rate = client.requests_made / max(time.monotonic() - started, 1e-9)
    return (
        f"[{done:>6,}/{total:,} {done / total:6.1%}] "
        f"req {client.requests_made:>5,} {rate:4.1f}/s | {name} ({year or '?'}) | {outcome}"
    )


def print_summary(reason, client, started, counts, eligible, data, flagged_rows) -> None:
    done = sum(1 for key in data.known_keys() if key in eligible)
    remaining = len(eligible) - done
    elapsed = time.monotonic() - started
    print()
    print("=" * 72)
    print(f"Stopped: {reason}")
    print(
        f"This run: {counts['processed']:,} movies ({counts['ok']:,} matched, {counts['flagged']:,} suspicious, "
        f"{counts['missed']:,} not found), {client.requests_made:,} requests in {fmt_duration(elapsed)} "
        f"({client.requests_made / max(elapsed, 1e-9):.1f} requests/s)"
    )
    print(f"Overall:  {done:,} of {len(eligible):,} eligible movies done ({done / max(len(eligible), 1):.1%}), {remaining:,} left")
    print("All eligible movies have been looked up." if not remaining else "Rerun to continue.")

    new_missed = [r for r in flagged_rows if r["reason"] == REASON_NOT_FOUND]
    new_suspicious = [r for r in flagged_rows if r["reason"] == REASON_SUSPICIOUS]
    if new_missed:
        print(f"\nNot found this run ({len(new_missed)}):")
        for row in new_missed:
            print(f"  - {label(row)} ({row['year']})")
    if new_suspicious:
        print(f"\nSuspicious matches this run ({len(new_suspicious)}):")
        for row in new_suspicious:
            print(f"  - {label(row)} ({row['year']}): {row['detail']}")
    if data.skipped:
        print(f"\n{len(data.skipped)} row(s) in {SKIPPED_PATH.name} to review before the next run "
              "(fill in imdb_id, or set keep = FALSE on a suspicious match).")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
def main() -> int:
    load_dotenv()
    api_key = os.getenv("OMDB_API_KEY")
    if not api_key:
        sys.exit("OMDB_API_KEY is not set. Put it in .env.")
    if not INPUT_PATH.exists():
        sys.exit(f"{INPUT_PATH} not found. Run get_box_office.py first, or change INPUT_PATH.")

    data = Data(*read_csv(INPUT_PATH))
    data.load()
    check_skipped_ids(data)
    give_up = rows_to_give_up(data.skipped)
    if give_up:
        confirm_give_up(give_up)  # exits without changing anything unless confirmed

    eligible = {row_key(b) for b in data.box_rows if money(b.get(BOX_OFFICE_COLUMN)) >= MIN_BOX_OFFICE}
    print(f"Input:   {INPUT_PATH} ({len(data.box_rows):,} movies; "
          f"{len(data.box_rows) - len(eligible):,} under ${MIN_BOX_OFFICE:,} are not looked up)")
    print(f"Output:  {RATINGS_PATH}, {MOVIE_DATA_PATH}")
    print(f"Files:   {SKIPPED_PATH}, {NOT_FOUND_PATH}")

    client = OmdbClient(api_key)
    started = time.monotonic()
    counts = {"processed": 0, "ok": 0, "flagged": 0, "missed": 0}
    flagged_rows: list[dict] = []
    reason, exit_code = "all eligible movies looked up", 0

    try:
        if data.skipped:
            print(f"\nApplying your edits to {SKIPPED_PATH.name}:")
            review_skipped(data, client)

        known = data.known_keys()
        pending = [b for b in data.box_rows if row_key(b) in eligible and row_key(b) not in known]
        already = len(eligible) - len(pending)
        print(f"\nDone: {already:,}   To do: {len(pending):,}\n")

        for box in pending:
            requests_before = client.requests_made
            found, year_offset = find_movie(client, box)
            if found is None:
                attempts = client.requests_made - requests_before
                detail = f"no match after {attempts} request{'s' if attempts != 1 else ''}"
                row = skipped_row(box, REASON_NOT_FOUND, detail)
                counts["missed"] += 1
                outcome = f"MISS ({detail})"
            else:
                data.ratings[row_key(box)] = ratings_row = make_ratings_row(box, found)
                counts["ok"] += 1
                why = suspicious_reason(box, found, year_offset)
                outcome = "OK  " + describe(ratings_row)
                row = None
                if why:
                    detail = f"matched '{found.get('Title', '?')}' {ratings_row['imdb_id']}: {why}"
                    row = skipped_row(box, REASON_SUSPICIOUS, detail)
                    counts["flagged"] += 1
                    outcome = f"CHECK {why} | " + describe(ratings_row)
            if row:
                data.skipped.append(row)
                flagged_rows.append(row)
            counts["processed"] += 1
            print(
                progress_line(already + counts["processed"], len(eligible), client, started,
                              label(box), movie_year(box), outcome),
                flush=True,
            )
            if counts["processed"] % SAVE_EVERY == 0:
                data.save()
    except RequestLimitReached as error:
        reason = f"OMDb daily limit reached ({error}); the current movie will be retried next run"
    except OmdbError as error:
        reason, exit_code = f"error: {error}", 1
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        failed_saves = data.save()

    print_summary(reason, client, started, counts, eligible, data, flagged_rows)
    if failed_saves:
        print("NOT SAVED: " + ", ".join(path.name for path in failed_saves))
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
