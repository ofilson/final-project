"""Add OMDb ratings to the box office data, a day's worth of requests at a time.

Reads data/box_office.csv and writes two files next to it:
    ratings.csv     one row per box office row, in the same order, holding what
                    OMDb returned (ratings, awards, year, ...).
    movie_data.csv  box_office.csv plus the OMDb columns that box office doesn't
                    already have. Movies not fetched yet have blank OMDb columns.

OMDb's free tier allows 1000 requests a day, so the script is built to be
stopped and continued on later days:
    * ratings.csv is the progress record. A row with a blank `status` has not
      been looked up yet, so every run continues with the first of those.
    * The script stops cleanly when the request budget (--limit) is used up,
      when OMDb says its daily limit is reached, or when any error occurs. It
      prints how many movies are done and where the next run will start.
    * Both files are saved every few movies and again on exit, including Ctrl-C.

Each lookup can take several requests: if a title isn't found, shorter titles
(e.g. "Ramayana: Rise of a Legend" -> "Ramayana") and neighbouring years are
tried, up to --max-attempts requests per movie. The budget counts requests, not
movies. A movie where every attempt says "not found" is marked `not_found` and
isn't retried unless you pass --retry-not-found.

Usage (from the repo root):
    python data/import/get_ratings.py                    # up to 1000 requests
    python data/import/get_ratings.py --limit 600        # only 600 requests left today
    python data/import/get_ratings.py --input data/sample_box_office.csv --output-dir /tmp/sample
    python data/import/get_ratings.py --retry-not-found  # look up the misses again

The API key is read from OMDB_API_KEY (set it in .env).
"""

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

DATA_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = DATA_DIR / "box_office.csv"

OMDB_URL = "https://www.omdbapi.com/"
DEFAULT_LIMIT = 1000  # OMDb free tier, requests per day
DEFAULT_MAX_ATTEMPTS = 5  # requests spent on one movie before calling it not found
TIMEOUT_SECONDS = 10
SAVE_EVERY = 25  # movies between saves (a save also happens on exit)

STATUS_OK = "ok"
STATUS_NOT_FOUND = "not_found"

# Columns that exist only in OMDb. They go into movie_data.csv as they are.
OMDB_ONLY_COLUMNS = [
    "year",
    "released",
    "imdb_id",
    "imdb_rating",
    "metascore",
    "rotten_tomatoes",
    "awards",
]

# OMDb fields that box office already has under a similar name. Box office wins
# in movie_data.csv; the OMDb value is only used to fill a blank. They are kept
# in ratings.csv (with an omdb_ prefix) so a fill-in survives between runs.
# ratings.csv column -> (OMDb field, movie_data.csv column)
FILL_COLUMNS = {
    "omdb_rated": ("Rated", "rating"),
    "omdb_runtime": ("Runtime", "running_time"),
    "omdb_genre": ("Genre", "genre"),
    "omdb_country": ("Country", "production_countries"),
    "omdb_language": ("Language", "languages"),
    "omdb_production": ("Production", "production_companies"),
}

RATINGS_FIELDNAMES = [*OMDB_ONLY_COLUMNS, *FILL_COLUMNS, "status"]


# ---------------------------------------------------------------------------
# Stopping conditions
# ---------------------------------------------------------------------------
class OmdbError(Exception):
    """OMDb or the network failed in a way that should stop the run."""


class RequestLimitReached(OmdbError):
    """OMDb says the daily limit is used up."""


class BudgetExhausted(Exception):
    """This run's --limit has been spent."""


# ---------------------------------------------------------------------------
# OMDb
# ---------------------------------------------------------------------------
class OmdbClient:
    """Makes OMDb requests and counts them against this run's budget."""

    def __init__(self, api_key: str, limit: int):
        self.api_key = api_key
        self.limit = limit
        self.requests_used = 0
        self.session = requests.Session()

    def redact(self, text: str) -> str:
        """Hide the API key; request errors often include the full URL."""
        return text.replace(self.api_key, "***")

    def lookup(self, title: str, year: int | None) -> dict | None:
        """Return OMDb's data for a title, or None if OMDb doesn't know it."""
        if self.requests_used >= self.limit:
            raise BudgetExhausted
        params = {"t": title, "type": "movie", "apikey": self.api_key}
        if year:
            params["y"] = str(year)
        self.requests_used += 1
        try:
            response = self.session.get(OMDB_URL, params=params, timeout=TIMEOUT_SECONDS)
        except requests.RequestException as error:
            raise OmdbError(self.redact(f"request failed: {error}")) from None
        try:
            data = response.json()
        except ValueError:
            raise OmdbError(f"HTTP {response.status_code}, response was not JSON") from None

        if data.get("Response") == "True":
            return data
        message = str(data.get("Error", f"HTTP {response.status_code}"))
        if "limit" in message.lower():  # "Request limit reached!"
            raise RequestLimitReached(message)
        if "not found" in message.lower():  # "Movie not found!"
            return None
        raise OmdbError(message)  # e.g. "Invalid API key!"


def normalize_title(title: str) -> str:
    """Straighten curly quotes and tidy spaces."""
    title = title.replace("\u2018", "'").replace("\u2019", "'")
    title = title.replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(title.split())


def title_candidates(name: str) -> list[str]:
    """Titles to try, longest first: full, without (...), before ':' or ' - '."""
    full = normalize_title(name)
    no_parentheses = re.sub(r"\s*\([^)]*\)", "", full).strip()
    before_subtitle = re.split(r"\s*[:\u2013\u2014]\s*|\s+-\s+", no_parentheses, maxsplit=1)[0]
    candidates = []
    for title in (full, no_parentheses, before_subtitle):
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


def attempts_for(row: dict) -> list[tuple[str, int | None]]:
    """The (title, year) pairs to try in order: every title at the year, then at year+1, then year-1."""
    titles = title_candidates(row["movie_name"])
    year = movie_year(row)
    years = [year, year + 1, year - 1] if year else [None]
    return [(title, y) for y in years for title in titles]


def clean(value: str | None) -> str:
    """OMDb uses "N/A" for missing values."""
    value = (value or "").strip()
    return "" if value == "N/A" else value


def first_number(text: str) -> str:
    """'57%' -> '57', '55/100' -> '55', '6.1/10' -> '6.1'."""
    match = re.match(r"\s*(\d+(?:\.\d+)?)", text)
    return match.group(1) if match else ""


def parse_omdb(data: dict) -> dict:
    """Turn an OMDb response into a ratings.csv row."""
    by_source = {item.get("Source"): item.get("Value", "") for item in data.get("Ratings", [])}
    row = {
        "year": clean(data.get("Year")),
        "released": clean(data.get("Released")),
        "imdb_id": clean(data.get("imdbID")),
        "imdb_rating": clean(data.get("imdbRating")) or first_number(by_source.get("Internet Movie Database", "")),
        "metascore": clean(data.get("Metascore")) or first_number(by_source.get("Metacritic", "")),
        "rotten_tomatoes": first_number(by_source.get("Rotten Tomatoes", "")),
        "awards": clean(data.get("Awards")),
        "status": STATUS_OK,
    }
    for column, (omdb_field, _) in FILL_COLUMNS.items():
        row[column] = clean(data.get(omdb_field))
    return row


def find_movie(client: OmdbClient, row: dict, max_attempts: int) -> dict | None:
    """Try the title/year fallbacks in turn; return OMDb's data or None if none matched."""
    for title, year in attempts_for(row)[:max_attempts]:
        data = client.lookup(title, year)
        if data is not None:
            return data
    return None


# ---------------------------------------------------------------------------
# CSV files
# ---------------------------------------------------------------------------
def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write through a temp file so an interrupted save can't corrupt the CSV."""
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def blank_ratings_row() -> dict:
    return {column: "" for column in RATINGS_FIELDNAMES}


def load_ratings(path: Path, expected_rows: int) -> list[dict]:
    """Read ratings.csv, or start an empty one with a row per box office row."""
    if not path.exists():
        return [blank_ratings_row() for _ in range(expected_rows)]
    _, rows = read_csv(path)
    if len(rows) != expected_rows:
        sys.exit(
            f"{path} has {len(rows)} rows but the input has {expected_rows}. "
            "ratings.csv is matched to the input row by row, so they must be "
            "the same file. Delete ratings.csv and movie_data.csv to start over, "
            "or use --output-dir to keep this input's results separate."
        )
    return [{**blank_ratings_row(), **row} for row in rows]


def minutes(runtime: str) -> str:
    """'136 min' -> '136 minutes', the format box office uses."""
    match = re.fullmatch(r"(\d+)\s*min", runtime.strip())
    return f"{match.group(1)} minutes" if match else runtime


def build_movie_data(box_fields: list[str], box_rows: list[dict], ratings: list[dict]):
    """Combine box office and ratings rows. Box office values always win;
    OMDb only fills blanks and adds the columns box office lacks."""
    new_columns = [c for c in OMDB_ONLY_COLUMNS if c not in box_fields]
    fieldnames = box_fields + new_columns
    rows = []
    for box, rating in zip(box_rows, ratings):
        row = dict(box)
        for column, (_, target) in FILL_COLUMNS.items():
            value = rating[column]
            if target == "running_time":
                value = minutes(value)
            if target in box_fields and not row.get(target) and value:
                row[target] = value
        for column in new_columns:
            row[column] = rating[column]
        rows.append(row)
    return fieldnames, rows


def save(output_dir: Path, box_fields, box_rows, ratings) -> None:
    write_csv(output_dir / "ratings.csv", RATINGS_FIELDNAMES, ratings)
    fieldnames, rows = build_movie_data(box_fields, box_rows, ratings)
    write_csv(output_dir / "movie_data.csv", fieldnames, rows)


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes_, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes_:02d}m"
    return f"{minutes_}m{secs:02d}s"


def describe(result: dict) -> str:
    parts = [result["imdb_id"]]
    for label, key in (("IMDb", "imdb_rating"), ("RT", "rotten_tomatoes"), ("MC", "metascore")):
        parts.append(f"{label} {result[key] or '-'}")
    return "  ".join(parts)


def progress_line(done, total, client, started, name, year, result, attempts) -> str:
    elapsed = max(time.monotonic() - started, 1e-9)
    rate = client.requests_used / elapsed
    if result["status"] == STATUS_OK:
        outcome = "OK  " + describe(result)
    else:
        outcome = f"MISS (not found after {attempts} request{'s' if attempts != 1 else ''})"
    return (
        f"[{done:>6,}/{total:,} {done / total:6.1%}] "
        f"req {client.requests_used:>4}/{client.limit} {rate:4.1f}/s | "
        f"{name} ({year or '?'}) | {outcome}"
    )


def print_summary(reason, client, started, processed, ok, missed, ratings) -> None:
    total = len(ratings)
    done = sum(1 for r in ratings if r["status"])
    remaining = total - done
    elapsed = time.monotonic() - started
    per_movie = client.requests_used / processed if processed else 1.0
    days = remaining * per_movie / client.limit if client.limit else 0
    first_pending = next((i + 1 for i, r in enumerate(ratings) if not r["status"]), None)

    print()
    print("=" * 72)
    print(f"Stopped: {reason}")
    print(
        f"This run: {processed:,} movies ({ok:,} found, {missed:,} not found), "
        f"{client.requests_used:,} requests in {fmt_duration(elapsed)} "
        f"({client.requests_used / max(elapsed, 1e-9):.1f} requests/s)"
    )
    print(f"Overall:  {done:,} of {total:,} movies done ({done / total:.1%}), {remaining:,} left")
    if remaining:
        print(f"Next run: starts at input row {first_pending:,}; roughly {days:.1f} more day(s) of requests")
    else:
        print("All movies have been looked up.")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add OMDb ratings to box office data.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="box office CSV (default: data/box_office.csv)")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR, help="where ratings.csv and movie_data.csv go (default: data/)")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="most requests to make this run (default: %(default)s)")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS, help="most requests per movie (default: %(default)s)")
    parser.add_argument("--retry-not-found", action="store_true", help="look up movies previously marked not_found again")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()
    api_key = os.getenv("OMDB_API_KEY")
    if not api_key:
        sys.exit("OMDB_API_KEY is not set. Put it in .env.")
    if not args.input.exists():
        sys.exit(f"{args.input} not found. Run get_box_office.py first, or pass --input.")

    box_fields, box_rows = read_csv(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ratings = load_ratings(args.output_dir / "ratings.csv", len(box_rows))
    if args.retry_not_found:
        for row in ratings:
            if row["status"] == STATUS_NOT_FOUND:
                row["status"] = ""

    pending = [i for i, row in enumerate(ratings) if not row["status"]]
    total = len(ratings)
    print(f"Input:   {args.input} ({total:,} movies)")
    print(f"Output:  {args.output_dir}/ratings.csv, movie_data.csv")
    print(f"Done:    {total - len(pending):,}   To do: {len(pending):,}   Request budget this run: {args.limit:,}")
    print()

    client = OmdbClient(api_key, args.limit)
    started = time.monotonic()
    processed = ok = missed = 0
    reason, exit_code = "all movies looked up", 0

    try:
        for index in pending:
            row = box_rows[index]
            requests_before = client.requests_used
            data = find_movie(client, row, args.max_attempts)
            if data is None:
                ratings[index] = {**blank_ratings_row(), "status": STATUS_NOT_FOUND}
                missed += 1
            else:
                ratings[index] = parse_omdb(data)
                ok += 1
            processed += 1
            done = total - len(pending) + processed
            print(
                progress_line(
                    done, total, client, started, row["movie_name"], movie_year(row),
                    ratings[index], client.requests_used - requests_before,
                ),
                flush=True,
            )
            if processed % SAVE_EVERY == 0:
                save(args.output_dir, box_fields, box_rows, ratings)
    except BudgetExhausted:
        reason = f"request budget of {args.limit:,} used (the current movie will be retried next run)"
    except RequestLimitReached as error:
        reason = f"OMDb daily limit reached ({error})"
    except OmdbError as error:
        reason, exit_code = f"error: {error}", 1
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        save(args.output_dir, box_fields, box_rows, ratings)

    print_summary(reason, client, started, processed, ok, missed, ratings)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
