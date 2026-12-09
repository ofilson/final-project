"""Save each movie's "Domestic Releases" lines from its page on The Numbers.

A movie's page lists its US releases, one per line, for example:
    November 22nd, 2013 (Limited) by Walt Disney | November 27th, 2013 (Expands Wide) by
    Walt Disney | November 25th, 2020 (Wide) by Walt Disney
Each line has a date, a release type (Wide, Expands Wide, Limited, Special Engagement,
IMAX, ...), usually a distributor, and sometimes a note. They tell when a film
opened limited and when it went wide, and who released it. This script only
saves the lines as the page shows them, joined with " | ". Reading them is left
to data/prep/make_wide_weekends.py, so the rules can change without visiting
the pages again.

Reads INPUT_PATH (movie_data.csv, made by get_ratings.py) and writes OUTPUT_PATH,
one row per movie_key + chart_date. A movie that opened twice (the same
movie_key on two dates) is visited once and gets a row for each date.

Columns:
    movie_key, chart_date    as in the input
    scraped_at               when the page was read
    page_found               False if the movie's page was missing (404)
    domestic_releases        the lines, joined with " | "; blank if the page has
                             no Domestic Releases row

Files:
    INPUT_PATH   data/movie_data.csv, or data/sample_data/sample_movie_data.csv
                 when IS_SAMPLE_RUN is True.
    OUTPUT_PATH  data/release_info.csv, or data/sample_data/sample_release_info.csv.
    CHARTS_PATH  data/weekend_charts.csv, only read when a page isn't found (below).
    No pages are cached: they are large and only one line is kept.

Visiting a page takes about a second, so 6,600 movies take around 2 hours. Rows
are saved as they are read and movies already in OUTPUT_PATH are skipped, so the
script can be stopped and rerun. A page that fails to load (not a 404) is not
saved, so a rerun tries it again. The run stops after MAX_CONSECUTIVE_FAILURES
failures in a row, or after the same number of pages without a Summary section
in a row, which means the page layout changed.

Pages that moved: The Numbers gave some movies new addresses after box_office.csv
was made ("Frequency" is now "Frequency-(2000)"), so the saved address gives a
404. For those the script looks up the address the weekend charts use for the
same movie (data/prep/chart_keys.py) and tries that. A few movies can't be matched
that way; data/prep/key_overrides.csv gives their address by hand. With RETRY_NOT_FOUND on, a
rerun also visits the rows saved earlier as not found (page_found False) again and
replaces them.

Usage (from the repo root), after adjusting the settings below:
    python data/import/get_release_info.py
"""

import csv
import logging
import sys
import time
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prep"))
import get_box_office as box  # noqa: E402  (the label matching and page settings live there)
from chart_keys import load_overrides, load_weekend_keys, resolve_key  # noqa: E402

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
INPUT_PATH = data_file("movie_data.csv")
OUTPUT_PATH = data_file("release_info.csv")
CHARTS_PATH = data_file("weekend_charts.csv")
RETRY_NOT_FOUND = True  # visit movies saved as page_found False again (a rerun replaces their rows)
# ------------------------------------------------------------------------------

MAX_CONSECUTIVE_FAILURES = box.MAX_CONSECUTIVE_FAILURES
LABEL = "domestic releases"  # as box.normalize_label writes it
FIELDNAMES = ["movie_key", "chart_date", "scraped_at", "page_found", "domestic_releases"]
PROGRESS_EVERY = 10  # movies between progress lines (about every 10 seconds)


class NoSummaryError(Exception):
    """A movie page has no Summary section."""


def load_movies(path: Path) -> dict[str, tuple[str, list[str]]]:
    """movie_key -> (page URL, the chart_dates it appears on), in file order."""
    if not path.exists():
        sys.exit(f"{path} not found. Run get_ratings.py first, or change INPUT_PATH.")
    movies: dict[str, tuple[str, list[str]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key, chart_date = row["movie_key"], row["chart_date"]
            url = row.get("detail_url") or f"{box.SITE_URL}/movie/{key}"
            dates = movies.setdefault(key, (url, []))[1]
            if chart_date not in dates:
                dates.append(chart_date)
    return movies


def load_done(path: Path) -> set[tuple[str, str]]:
    """The movie_key + chart_date rows already saved, so a rerun skips them."""
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {(row["movie_key"], row["chart_date"]) for row in csv.DictReader(f)}


def forget_not_found(path: Path) -> int:
    """Remove the rows saved as page_found False, so those movies are visited again. Returns how many."""
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kept = [row for row in rows if row["page_found"] == "True"]
    if len(kept) < len(rows):
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(kept)
        temporary.replace(path)
    return len(rows) - len(kept)


class ChartAddresses:
    """The address the weekend charts use for a movie, read from CHARTS_PATH the first time it's needed."""

    def __init__(self, path: Path):
        self.path = path
        self.weekend_keys = None
        self.overrides = load_overrides()

    def url_for(self, key: str, chart_date: str) -> str | None:
        """The page address from the charts, or None if there is none or it is the saved one."""
        if self.weekend_keys is None:
            if not self.path.exists():
                logger.warning("%s not found, so moved pages can't be looked up. Run get_weekend_charts.py.", self.path)
            self.weekend_keys = load_weekend_keys(self.path) if self.path.exists() else {}
        chart_key = resolve_key(key, chart_date, self.weekend_keys, self.overrides)
        return f"{box.SITE_URL}/movie/{chart_key}" if chart_key and chart_key != key else None


def fetch_movie_page(url: str) -> BeautifulSoup:
    """Download a movie page (no cache)."""
    response = requests.get(url, headers=box.HEADERS, timeout=box.TIMEOUT_SECONDS)
    response.raise_for_status()
    time.sleep(box.REQUEST_DELAY_SECONDS)
    return BeautifulSoup(response.text, "lxml")


def read_domestic_releases(page: BeautifulSoup) -> str:
    """The Domestic Releases lines, joined with " | ", or "" if the page has none.

    Raises NoSummaryError if the page has no Summary section.
    """
    # The page repeats the summary for mobile, so only read the desktop tab.
    summary = page.find(id="summary")
    if summary is None:
        raise NoSummaryError("no #summary section")
    for label_tag in summary.find_all("b"):
        if box.normalize_label(label_tag.get_text()) == LABEL:
            label_cell = label_tag.find_parent("td")
            value_cell = label_cell.find_next_sibling("td") if label_cell else None
            return box.cell_value(value_cell) if value_cell else ""
    return ""


def time_left(started: float, finished: int, total: int) -> str:
    """" (about 5 min left)" from how long the first `finished` movies took, or "" at the start."""
    if finished < 1:
        return ""
    seconds = (time.monotonic() - started) / finished * (total - finished)
    if seconds < 90:
        return f" (about {seconds:.0f} sec left)"
    if seconds < 5400:
        return f" (about {seconds / 60:.0f} min left)"
    return f" (about {seconds / 3600:.1f} hours left)"


def save_rows(rows: list[dict], path: Path) -> None:
    """Append rows to the CSV, writing the header for a new file."""
    write_header = not path.exists() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    movies = load_movies(INPUT_PATH)
    if RETRY_NOT_FOUND:
        retried = forget_not_found(OUTPUT_PATH)
        if retried:
            print(f"Trying {retried:,} pages again that were not found last time.", flush=True)
    done = load_done(OUTPUT_PATH)
    todo = []
    for key, (url, dates) in movies.items():
        pending = [d for d in dates if (key, d) not in done]
        if pending:
            todo.append((key, url, pending))
    scraped_at = date.today().isoformat()
    print(f"{len(movies):,} movies in {INPUT_PATH.name}; {len(movies) - len(todo):,} already saved, {len(todo):,} to visit.",
          flush=True)

    chart_addresses = ChartAddresses(CHARTS_PATH)
    saved_rows = not_found = no_releases = 0
    moved: list[str] = []  # found at the address the charts use
    still_missing: list[str] = []
    failed: list[str] = []  # not saved, so a rerun tries them again
    no_summary: list[str] = []  # likewise
    failures_in_a_row = no_summary_in_a_row = 0
    problem = None

    started = time.monotonic()
    for number, (key, url, pending) in enumerate(todo, start=1):
        if number == 1 or number % PROGRESS_EVERY == 0:
            logger.info("Movie %d of %d: %s%s", number, len(todo), key, time_left(started, number - 1, len(todo)))
        page_found = True
        try:
            try:
                page = fetch_movie_page(url)
            except requests.HTTPError as error:
                new_url = chart_addresses.url_for(key, pending[0]) if box.is_not_found(error) else None
                if new_url is None:
                    raise
                page = fetch_movie_page(new_url)  # a 404 here is handled below like any other
                moved.append(key)
                logger.info("%s: found at %s", key, new_url.rsplit("/", 1)[-1])
            releases = read_domestic_releases(page)
            failures_in_a_row = no_summary_in_a_row = 0
        except NoSummaryError:
            logger.warning("%s: no Summary section on the page", key)
            no_summary.append(key)
            no_summary_in_a_row += 1
            failures_in_a_row = 0
            if no_summary_in_a_row >= MAX_CONSECUTIVE_FAILURES:
                problem = (f"{no_summary_in_a_row} pages in a row have no Summary section (last: {url}). "
                           "The page layout may have changed.")
                break
            continue
        except requests.RequestException as error:
            if not box.is_not_found(error):
                logger.error("%s: could not load (%s)", key, error)
                failed.append(key)
                failures_in_a_row += 1
                no_summary_in_a_row = 0
                if failures_in_a_row >= MAX_CONSECUTIVE_FAILURES:
                    problem = f"{failures_in_a_row} pages failed to load in a row. Rerun to resume."
                    break
                continue
            logger.warning("%s: movie page not found", key)
            still_missing.append(key)
            releases, page_found = "", False
            failures_in_a_row = no_summary_in_a_row = 0

        if page_found and not releases:
            no_releases += 1
        not_found += not page_found
        rows = [{"movie_key": key, "chart_date": d, "scraped_at": scraped_at,
                 "page_found": page_found, "domestic_releases": releases} for d in pending]
        save_rows(rows, OUTPUT_PATH)
        saved_rows += len(rows)

    print()
    print(f"Saved {saved_rows:,} rows to {OUTPUT_PATH}")
    if moved:
        print(f"{len(moved):,} pages had moved: found at the address the charts use.")
    if not_found:
        print(f"{not_found:,} movie pages were not found (404): saved with no releases. "
              f"They are the rows with page_found False in {OUTPUT_PATH.name}: {', '.join(still_missing[:10])}"
              f"{' ...' if len(still_missing) > 10 else ''}")
    if no_releases:
        print(f"{no_releases:,} pages have no Domestic Releases row.")
    for label, keys in (("failed to load", failed), ("have no Summary section", no_summary)):
        if keys:
            print(f"{len(keys):,} pages {label} and were not saved; rerun to try them again: "
                  f"{', '.join(keys[:10])}{' ...' if len(keys) > 10 else ''}")
    if problem:
        sys.exit(f"STOPPED: {problem}")


if __name__ == "__main__":
    main()
