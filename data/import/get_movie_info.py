"""Add general movie information from TMDB (The Movie Database) to the movie data.

Reads MOVIE_DATA_PATH (movie_data.csv, made by get_ratings.py) and finds every
movie on TMDB:
    1. By its imdb_id (one /find request). This is the reliable way.
    2. If it has no imdb_id, or TMDB doesn't know it, by searching for the title.
       A search result is only accepted if its title matches exactly (ignoring
       case and punctuation) and it was released within a year of the movie.
Then one more request fetches the details, credits and keywords together.

Files:
    INFO_PATH        one row per matched movie: its key, name and chart date, then
                     what TMDB returned. All columns except the first three start
                     with tmdb_.
    MOVIE_DATA_PATH  rewritten with the same rows plus every info.csv column. The
                     columns are replaced each time the script runs, so it is
                     safe to rerun. get_ratings.py rebuilds movie_data.csv from
                     scratch, which drops these columns; rerunning this script
                     puts them back from info.csv without any new requests.
    NOT_FOUND_PATH   movies no match was found for. You can edit this: fill in
                     tmdb_id (a number, or a themoviedb.org/movie/... URL) and
                     the next run looks that movie up by ID. Rows left blank are
                     not tried again; delete a row to make the script retry it.

What is collected for each movie:
    Details    title, release date, runtime, genres, original language, spoken
               languages, production companies and countries, collection
               (franchise), budget, tagline, overview, TMDB and IMDb IDs
    People     top MAX_CAST actors (in billing order), directors, up to
               MAX_PRODUCERS producers, composers, up to MAX_WRITERS writers,
               cinematographers and editors.
               Each has a names column and an _ids column (TMDB person IDs, in
               the same order) so people can be joined to other data later.
    Keywords   all of TMDB's keyword tags for the movie (it doesn't rank them)

Lists are written in one cell, separated by "|" (names can contain commas).

A rerun skips anything already in INFO_PATH or NOT_FOUND_PATH, so it can be
stopped (Ctrl+C) and continued at any time.

Usage (from the repo root), after adjusting the settings below:
    python data/import/get_movie_info.py

Credentials are read from .env: TMDB_READ_ACCESS_TOKEN (preferred) or TMDB_API_KEY.
"""

import csv
import os
import re
import shutil
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

DATA_DIR = Path(__file__).resolve().parent.parent

# --- Settings: edit these before a run ---------------------------------------
MOVIE_DATA_PATH = DATA_DIR / "movie_data.csv"  # or DATA_DIR / "sample_movie_data.csv"
INFO_PATH = DATA_DIR / "info.csv"  # e.g. DATA_DIR / "sample_info.csv"
NOT_FOUND_PATH = DATA_DIR / "tmdb_not_found.csv"  # e.g. DATA_DIR / "sample_tmdb_not_found.csv"
MAX_MOVIES = None  # look up at most this many movies per run; e.g. 10 for a trial run
MAX_CAST = 5  # actors per movie
MAX_PRODUCERS = 5
MAX_WRITERS = 5
MAX_YEAR_DIFFERENCE = 1  # a searched movie may be released this many years off the box office year
# ------------------------------------------------------------------------------

TMDB_URL = "https://api.themoviedb.org/3"
TIMEOUT_SECONDS = 15
REQUEST_DELAY = 0.05  # seconds between requests; TMDB allows roughly 50 per second
MAX_RETRIES = 4  # for rate limiting (429), server errors and dropped connections
SAVE_EVERY = 25  # movies between saves (a save also happens on exit)
LIST_SEPARATOR = "|"

# Job titles (in TMDB's crew list) that count for each role. When a movie has more
# people than the MAX_ limit, people with earlier jobs in each tuple are kept first.
DIRECTOR_JOBS = ("Director",)
PRODUCER_JOBS = (
    "Producer", "Executive Producer", "Co-Producer", "Co-Executive Producer", "Associate Producer", "Line Producer",
)
COMPOSER_JOBS = ("Original Music Composer", "Composer")
WRITER_JOBS = ("Screenplay", "Writer", "Story", "Teleplay")
CINEMATOGRAPHER_JOBS = ("Director of Photography",)
EDITOR_JOBS = ("Editor",)

IDENTITY_COLUMNS = ["movie_key", "chart_date", "movie_name"]
INFO_COLUMNS = [
    "tmdb_id",
    "tmdb_match",  # how it was found: imdb_id, search or manual (tmdb_id typed into the not-found file)
    "tmdb_imdb_id",
    "tmdb_title",
    "tmdb_original_title",
    "tmdb_release_date",
    "tmdb_runtime",
    "tmdb_genres",
    "tmdb_original_language",
    "tmdb_spoken_languages",
    "tmdb_production_companies",
    "tmdb_production_countries",
    "tmdb_collection",
    "tmdb_budget",
    "tmdb_keywords",
    "tmdb_cast",
    "tmdb_cast_ids",
    "tmdb_directors",
    "tmdb_director_ids",
    "tmdb_producers",
    "tmdb_producer_ids",
    "tmdb_composers",
    "tmdb_composer_ids",
    "tmdb_writers",
    "tmdb_writer_ids",
    "tmdb_cinematographers",
    "tmdb_cinematographer_ids",
    "tmdb_editors",
    "tmdb_editor_ids",
    "tmdb_tagline",
    "tmdb_overview",
]
INFO_FIELDNAMES = [*IDENTITY_COLUMNS, *INFO_COLUMNS]
NOT_FOUND_FIELDNAMES = [*IDENTITY_COLUMNS, "reason", "tmdb_id"]

MATCH_IMDB, MATCH_SEARCH, MATCH_MANUAL = "imdb_id", "search", "manual"

Key = tuple[str, str]  # (movie_key, chart_date)


def row_key(row: dict) -> Key:
    return (row["movie_key"], row["chart_date"])


def label(row: dict) -> str:
    """A movie's name for the console; some rows have a blank name."""
    return row.get("movie_name") or row.get("movie_key", "?")


# ---------------------------------------------------------------------------
# TMDB
# ---------------------------------------------------------------------------
class TmdbError(Exception):
    """TMDB or the network failed in a way that should stop the run."""


class TmdbClient:
    """Makes TMDB requests, with rate-limit handling. requests_made is for the console."""

    def __init__(self, read_token: str | None, api_key: str | None):
        self.requests_made = 0
        self.session = requests.Session()
        self.params: dict = {}
        self.secrets = [s for s in (read_token, api_key) if s]
        if read_token:
            self.session.headers["Authorization"] = f"Bearer {read_token}"
        elif api_key:
            self.params["api_key"] = api_key
        self.session.headers["Accept"] = "application/json"
        self._last_request = 0.0

    def redact(self, text: str) -> str:
        """Hide credentials; request errors often include the full URL."""
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return text

    def get(self, path: str, params: dict | None = None) -> dict | None:
        """GET a TMDB path; returns the JSON, or None if TMDB says 404."""
        for attempt in range(1, MAX_RETRIES + 1):
            wait = REQUEST_DELAY - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            self.requests_made += 1
            try:
                response = self.session.get(
                    f"{TMDB_URL}{path}", params={**self.params, **(params or {})}, timeout=TIMEOUT_SECONDS
                )
            except requests.RequestException as error:
                if attempt == MAX_RETRIES:
                    raise TmdbError(self.redact(f"request failed: {error}")) from None
                time.sleep(2 * attempt)
                continue

            status = response.status_code
            if status == 200:
                try:
                    return response.json()
                except ValueError:
                    raise TmdbError("HTTP 200, but the response was not JSON") from None
            if status == 404:
                return None
            if status == 401:
                raise TmdbError(f"TMDB rejected the credentials (HTTP 401): {self.message(response)}")
            if status == 429 or status >= 500:
                if attempt == MAX_RETRIES:
                    raise TmdbError(f"HTTP {status} after {MAX_RETRIES} tries: {self.message(response)}")
                try:
                    delay = float(response.headers.get("Retry-After", ""))
                except ValueError:
                    delay = 2.0 * attempt
                time.sleep(min(delay, 60))
                continue
            raise TmdbError(f"HTTP {status}: {self.message(response)}")
        raise TmdbError("unreachable")  # pragma: no cover

    @staticmethod
    def message(response: requests.Response) -> str:
        try:
            return str(response.json().get("status_message", response.text[:200]))
        except ValueError:
            return response.text[:200]

    def find_by_imdb_id(self, imdb_id: str) -> int | None:
        data = self.get(f"/find/{imdb_id}", {"external_source": "imdb_id"})
        results = (data or {}).get("movie_results") or []
        return results[0]["id"] if results else None

    def search(self, title: str) -> list[dict]:
        data = self.get("/search/movie", {"query": title, "include_adult": "false", "language": "en-US"})
        return (data or {}).get("results") or []

    def details(self, tmdb_id: int) -> dict | None:
        """Movie details with credits and keywords included in the same response."""
        return self.get(f"/movie/{tmdb_id}", {"append_to_response": "credits,keywords", "language": "en-US"})


# ---------------------------------------------------------------------------
# Finding the movie
# ---------------------------------------------------------------------------
def movie_year(row: dict) -> int | None:
    """Release year: the "(2026...)" part of movie_key, else the chart's year."""
    match = re.search(r"\((\d{4})", row.get("movie_key", ""))
    if match:
        return int(match.group(1))
    match = re.match(r"(\d{4})", row.get("chart_date", ""))
    return int(match.group(1)) if match else None


def extract_imdb_id(text: str) -> str | None:
    match = re.search(r"tt\d+", text or "", re.IGNORECASE)
    return match.group(0).lower() if match else None


def extract_tmdb_id(text: str) -> int | None:
    """A bare ID ("1234") or a pasted URL (".../movie/1234-some-title")."""
    match = re.fullmatch(r"\s*(\d+)\s*", text or "") or re.search(r"/movie/(\d+)", text or "")
    return int(match.group(1)) if match else None


def comparable(title: str) -> str:
    """Lowercase letters and digits only, so "Spider-Man: Homecoming" == "spider man homecoming"."""
    title = title.replace("&", " and ").replace("\u2019", "'")
    return re.sub(r"[\W_]+", " ", title.casefold()).strip()


def title_candidates(name: str) -> list[str]:
    """The full title, and without any (...) part."""
    full = " ".join(name.replace("\u2019", "'").split())
    no_parentheses = re.sub(r"\s*\([^)]*\)", "", full).strip()
    candidates = []
    for title in (full, no_parentheses):
        if title and title not in candidates:
            candidates.append(title)
    return candidates


def release_year(result: dict) -> int | None:
    match = re.match(r"(\d{4})", result.get("release_date") or "")
    return int(match.group(1)) if match else None


def search_for_id(client: TmdbClient, row: dict) -> int | None:
    """Search by title; accept only an exact title match released near the movie's year.
    Among several, the most popular wins."""
    year = movie_year(row)
    for title in title_candidates(row["movie_name"]):
        wanted = comparable(title)
        matches = []
        for result in client.search(title):
            names = {comparable(result.get("title", "")), comparable(result.get("original_title", ""))}
            released = release_year(result)
            year_ok = year is None or (released is not None and abs(released - year) <= MAX_YEAR_DIFFERENCE)
            if wanted in names and year_ok:
                matches.append(result)
        if matches:
            return max(matches, key=lambda r: r.get("popularity", 0))["id"]
    return None


def find_tmdb_id(client: TmdbClient, row: dict) -> tuple[int | None, str]:
    """(TMDB id, how it was found) for a movie_data row, or (None, "")."""
    imdb_id = extract_imdb_id(row.get("imdb_id", ""))
    if imdb_id:
        tmdb_id = client.find_by_imdb_id(imdb_id)
        if tmdb_id:
            return tmdb_id, MATCH_IMDB
    tmdb_id = search_for_id(client, row)
    return (tmdb_id, MATCH_SEARCH) if tmdb_id else (None, "")


# ---------------------------------------------------------------------------
# Turning TMDB's response into a row
# ---------------------------------------------------------------------------
def joined(values) -> str:
    return LIST_SEPARATOR.join(str(v) for v in values)


def positive(value) -> str:
    """TMDB uses 0 for an unknown budget or runtime."""
    return str(value) if isinstance(value, (int, float)) and value > 0 else ""


def people(entries: list[dict], limit: int | None = None) -> tuple[str, str]:
    """(names, ids) of the people, in order, each person once."""
    seen, names, ids = set(), [], []
    for person in entries:
        if person.get("id") in seen or not person.get("name"):
            continue
        seen.add(person["id"])
        names.append(person["name"])
        ids.append(person["id"])
        if limit is not None and len(names) >= limit:
            break
    return joined(names), joined(ids)


def crew_with(crew: list[dict], jobs: tuple[str, ...]) -> list[dict]:
    """People whose job is in jobs, earlier jobs first (TMDB's order is kept within a job)."""
    rank = {job: i for i, job in enumerate(jobs)}
    return sorted((p for p in crew if p.get("job") in rank), key=lambda p: rank[p["job"]])



def make_info_row(movie: dict, data: dict, method: str) -> dict:
    credits = data.get("credits") or {}
    cast = sorted(credits.get("cast") or [], key=lambda p: p.get("order", 10**6))
    crew = credits.get("crew") or []
    cast_names, cast_ids = people(cast, MAX_CAST)
    director_names, director_ids = people(crew_with(crew, DIRECTOR_JOBS))
    producer_names, producer_ids = people(crew_with(crew, PRODUCER_JOBS), MAX_PRODUCERS)
    composer_names, composer_ids = people(crew_with(crew, COMPOSER_JOBS))
    writer_names, writer_ids = people(crew_with(crew, WRITER_JOBS), MAX_WRITERS)
    cinematographer_names, cinematographer_ids = people(crew_with(crew, CINEMATOGRAPHER_JOBS))
    editor_names, editor_ids = people(crew_with(crew, EDITOR_JOBS))
    keywords = [k["name"] for k in (data.get("keywords") or {}).get("keywords") or [] if k.get("name")]
    collection = data.get("belongs_to_collection") or {}

    return {
        "movie_key": movie["movie_key"],
        "chart_date": movie["chart_date"],
        "movie_name": movie["movie_name"],
        "tmdb_id": data["id"],
        "tmdb_match": method,
        "tmdb_imdb_id": data.get("imdb_id") or "",
        "tmdb_title": data.get("title") or "",
        "tmdb_original_title": data.get("original_title") or "",
        "tmdb_release_date": data.get("release_date") or "",
        "tmdb_runtime": positive(data.get("runtime")),
        "tmdb_genres": joined(g["name"] for g in data.get("genres") or []),
        "tmdb_original_language": data.get("original_language") or "",
        "tmdb_spoken_languages": joined(
            lang.get("english_name") or lang.get("name") or "" for lang in data.get("spoken_languages") or []
        ),
        "tmdb_production_companies": joined(c["name"] for c in data.get("production_companies") or []),
        "tmdb_production_countries": joined(c["name"] for c in data.get("production_countries") or []),
        "tmdb_collection": collection.get("name") or "",
        "tmdb_budget": positive(data.get("budget")),
        "tmdb_keywords": joined(keywords),
        "tmdb_cast": cast_names,
        "tmdb_cast_ids": cast_ids,
        "tmdb_directors": director_names,
        "tmdb_director_ids": director_ids,
        "tmdb_producers": producer_names,
        "tmdb_producer_ids": producer_ids,
        "tmdb_composers": composer_names,
        "tmdb_composer_ids": composer_ids,
        "tmdb_writers": writer_names,
        "tmdb_writer_ids": writer_ids,
        "tmdb_cinematographers": cinematographer_names,
        "tmdb_cinematographer_ids": cinematographer_ids,
        "tmdb_editors": editor_names,
        "tmdb_editor_ids": editor_ids,
        "tmdb_tagline": " ".join((data.get("tagline") or "").split()),
        "tmdb_overview": " ".join((data.get("overview") or "").split()),
    }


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
        # Replacing can fail while an editor or spreadsheet has the file open.
        shutil.copyfile(temp, path)  # raises PermissionError again if it is really locked
        temp.unlink(missing_ok=True)


def read_optional(path: Path) -> list[dict]:
    """Rows of a CSV this script wrote earlier; [] if it doesn't exist yet."""
    if not path.exists():
        return []
    fieldnames, rows = read_csv(path)
    if "movie_key" not in fieldnames or "chart_date" not in fieldnames:
        sys.exit(f"{path} has no movie_key/chart_date columns, so it isn't a file this script made.")
    return rows


class Data:
    """Everything the script tracks, keyed by (movie_key, chart_date)."""

    def __init__(self, fields: list[str], rows: list[dict]):
        self.fields = fields
        self.rows = rows
        self.by_key = {row_key(row): row for row in rows}
        self.order = {key: i for i, key in enumerate(self.by_key)}
        self.keys_by_movie_key: dict[str, list[Key]] = {}
        for movie_key, chart_date in self.by_key:
            self.keys_by_movie_key.setdefault(movie_key, []).append((movie_key, chart_date))
        self.info: dict[Key, dict] = {}
        self.not_found: dict[Key, dict] = {}

    def match_key(self, row: dict) -> Key | None:
        """The movie_data key for a row of a file we wrote. If a spreadsheet changed
        the chart_date, the movie_key alone is enough when it is unique."""
        key = row_key(row)
        if key in self.by_key:
            return key
        candidates = self.keys_by_movie_key.get(row["movie_key"].strip(), [])
        return candidates[0] if len(candidates) == 1 else None

    def load(self) -> None:
        stray = 0
        for row in read_optional(INFO_PATH):
            key = self.match_key(row)
            if key:
                self.info[key] = {**row, "movie_key": key[0], "chart_date": key[1]}
            else:
                stray += 1
        for row in read_optional(NOT_FOUND_PATH):
            key = self.match_key(row)
            if key:
                self.not_found[key] = {**row, "movie_key": key[0], "chart_date": key[1]}
            else:
                stray += 1
        if stray:
            print(f"WARNING: {stray} row(s) in {INFO_PATH.name} / {NOT_FOUND_PATH.name} aren't in "
                  f"{MOVIE_DATA_PATH.name}; is MOVIE_DATA_PATH the file these were made from?")

    def in_order(self, rows) -> list[dict]:
        return sorted(rows, key=lambda row: self.order.get(row_key(row), len(self.order)))

    def merged_movie_data(self) -> tuple[list[str], list[dict]]:
        """Every movie_data row, with the info columns replaced (blank if not looked up)."""
        kept = [name for name in self.fields if name not in INFO_COLUMNS]
        rows = []
        for movie in self.rows:
            info = self.info.get(row_key(movie), {})
            rows.append({**{name: movie.get(name, "") for name in kept},
                         **{name: info.get(name, "") for name in INFO_COLUMNS}})
        return kept + INFO_COLUMNS, rows

    def save(self) -> list[Path]:
        """Write all three files and return the ones that couldn't be written.

        info.csv is written first, so what was looked up is never lost if a later
        file can't be saved. A locked file doesn't stop the others being saved.
        """
        fieldnames, movie_rows = self.merged_movie_data()
        files = [
            (INFO_PATH, INFO_FIELDNAMES, self.in_order(self.info.values())),
            (NOT_FOUND_PATH, NOT_FOUND_FIELDNAMES, self.in_order(self.not_found.values())),
            (MOVIE_DATA_PATH, fieldnames, movie_rows),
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


def not_found_row(movie: dict, reason: str, tmdb_id: str = "") -> dict:
    return {
        "movie_key": movie["movie_key"],
        "chart_date": movie["chart_date"],
        "movie_name": movie["movie_name"],
        "reason": reason,
        "tmdb_id": tmdb_id,
    }


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    mins, secs = divmod(rest, 60)
    return f"{hours}h{mins:02d}m" if hours else f"{mins}m{secs:02d}s"


def progress_line(done, total, client, started, movie, outcome) -> str:
    rate = client.requests_made / max(time.monotonic() - started, 1e-9)
    return (
        f"[{done:>6,}/{total:,} {done / max(total, 1):6.1%}] "
        f"req {client.requests_made:>5,} {rate:4.1f}/s | {label(movie)} ({movie_year(movie) or '?'}) | {outcome}"
    )


def print_summary(reason, client, started, counts, data, missed) -> None:
    done = sum(1 for key in data.by_key if key in data.info or key in data.not_found)
    remaining = len(data.by_key) - done
    print()
    print("=" * 72)
    print(f"Stopped: {reason}")
    print(f"This run: {counts['processed']:,} movies ({counts['found']:,} found, {counts['missed']:,} not found), "
          f"{client.requests_made:,} requests in {fmt_duration(time.monotonic() - started)}")
    print(f"Overall:  {len(data.info):,} movies in {INFO_PATH.name}, {len(data.not_found):,} in "
          f"{NOT_FOUND_PATH.name}, {remaining:,} not looked up yet")
    if missed:
        print(f"\nNot found this run ({len(missed)}):")
        for movie, why in missed[:30]:
            print(f"  - {label(movie)} ({movie_year(movie) or '?'}): {why}")
        if len(missed) > 30:
            print(f"  ... and {len(missed) - 30} more (see {NOT_FOUND_PATH.name})")
        print(f"Fill in tmdb_id in {NOT_FOUND_PATH.name} for any you want, then rerun.")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
def lookup(client: TmdbClient, movie: dict, manual_id: int | None, cache: dict[int, dict | None]):
    """Return (TMDB details or None, how it was found, why not if it wasn't)."""
    if manual_id is not None:
        method, tmdb_id = MATCH_MANUAL, manual_id
    else:
        tmdb_id, method = find_tmdb_id(client, movie)
        if tmdb_id is None:
            return None, "", "no match on TMDB (by imdb_id or by title and year)"
    if tmdb_id not in cache:
        cache[tmdb_id] = client.details(tmdb_id)  # repeated appearances of a movie cost nothing
    details = cache[tmdb_id]
    if details is None:
        return None, method, f"TMDB has no movie with id {tmdb_id}"
    return details, method, ""


def main() -> int:
    load_dotenv()
    read_token = os.getenv("TMDB_READ_ACCESS_TOKEN")
    api_key = os.getenv("TMDB_API_KEY")
    if not (read_token or api_key):
        sys.exit("Neither TMDB_READ_ACCESS_TOKEN nor TMDB_API_KEY is set. Put one in .env.")
    if not MOVIE_DATA_PATH.exists():
        sys.exit(f"{MOVIE_DATA_PATH} not found. Run get_ratings.py first, or change MOVIE_DATA_PATH.")

    fields, rows = read_csv(MOVIE_DATA_PATH)
    missing = [c for c in IDENTITY_COLUMNS if c not in fields]
    if missing:
        sys.exit(f"{MOVIE_DATA_PATH.name} has no {', '.join(missing)} column.")
    data = Data(fields, rows)
    data.load()

    client = TmdbClient(read_token, api_key)
    counts = {"processed": 0, "found": 0, "missed": 0}
    missed: list[tuple[dict, str]] = []
    cache: dict[int, dict | None] = {}
    started = time.monotonic()
    reason, exit_code = "all movies looked up", 0

    # Movies still to look up, plus not-found rows where you filled in a tmdb_id.
    todo = []
    for movie in data.rows:
        key = row_key(movie)
        if key in data.info:
            continue
        previous = data.not_found.get(key)
        manual = extract_tmdb_id(previous["tmdb_id"]) if previous else None
        if previous and manual is None:
            if previous["tmdb_id"].strip():
                print(f"  can't read a TMDB id from {previous['tmdb_id']!r} for {label(movie)}; ignoring it")
            continue  # given up on earlier
        todo.append((movie, manual))
    if MAX_MOVIES is not None:
        todo = todo[:MAX_MOVIES]
    print(f"{len(todo):,} movie(s) to look up ({len(data.info):,} already done).")

    try:
        for movie, manual in todo:
            key = row_key(movie)
            details, method, why = lookup(client, movie, manual, cache)
            counts["processed"] += 1
            if details is None:
                counts["missed"] += 1
                data.not_found[key] = not_found_row(movie, why, str(manual or ""))
                missed.append((movie, why))
                outcome = f"NOT FOUND: {why}"
            else:
                counts["found"] += 1
                data.info[key] = make_info_row(movie, details, method)
                data.not_found.pop(key, None)
                outcome = f"{details.get('title', '?')} (tmdb {details['id']}, via {method})"
            print(progress_line(counts["processed"], len(todo), client, started, movie, outcome))
            if counts["processed"] % SAVE_EVERY == 0:
                data.save()
    except TmdbError as error:
        reason, exit_code = f"error: {error}", 1
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        failed_saves = data.save()  # also merges info.csv into movie_data.csv when nothing new was looked up

    print_summary(reason, client, started, counts, data, missed)
    if failed_saves:
        print("NOT SAVED: " + ", ".join(path.name for path in failed_saves))
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
