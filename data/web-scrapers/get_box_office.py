"""Scrape box office data and save it to a CSV file.

Walks backwards through the weekend charts, one weekend at a time, and for
each weekend works in two passes:
    1. Read the chart and collect the "(new)" releases, including each movie's link.
    2. Visit each movie's page and add its details (budget, rating, genre, ...).

Pages are cached on disk while a weekend is being scraped, and the cache is
cleared once the weekend is finished. Rows are saved after every weekend, and
weekends already in the CSV are skipped, so the script can be stopped and
rerun.

Usage:
    python data/web-scrapers/get_box_office.py
"""

import csv
import hashlib
import logging
import shutil
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

SITE_URL = "https://www.the-numbers.com"
WEEKEND_URL = SITE_URL + "/box-office-chart/weekend/{day:%Y}/{day:%m}/{day:%d}"

# The scrape starts at START_DATE and walks back one weekend at a time.
START_DATE = date(2026, 11, 6)  # must be a Friday (weekend charts are dated by Friday)
# It stops when it reaches this year, so weekends in STOP_YEAR are NOT scraped.
# 1999 -> the last weekend scraped is 2000-01-07. Use 2025 to test on 2026 only.
STOP_YEAR = 1999

MAX_CONSECUTIVE_FAILURES = 5  # stop instead of hammering the site if it keeps failing
OUTPUT_PATH = Path(__file__).parent / "box_office.csv"
CACHE_DIR = Path(__file__).parent / "cache"  # cleared after every weekend
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; final-project-scraper/0.1)"}
REQUEST_DELAY_SECONDS = 1.0  # pause between requests to be polite to the server
TIMEOUT_SECONDS = 10

# Label on the movie page -> column name in the CSV.
# Matching ignores case, extra spaces, &nbsp; and a trailing colon.
DETAIL_FIELDS = {
    "Legs": "legs",
    "Production Budget": "production_budget",
    "Theater counts": "theater_counts",
    "Infl. Adj. Dom. BO": "inflation_adjusted_domestic_box_office",
    "MPA Rating": "rating",
    "Running Time": "running_time",
    "Franchise": "franchise",
    "Cast, crew, or production detail": "production_detail",
    "Geographical setting": "geographical_setting",
    "Social setting": "social_setting",
    "Subgenre": "subgenre",
    "Time period setting": "time_period_setting",
    "Source": "source",
    "Genre": "genre",
    "Production Method": "production_method",
    "Creative Type": "creative_type",
    "Production/Financing Companies": "production_companies",
    "Production Countries": "production_countries",
    "Languages": "languages",
}

FIELDNAMES = [
    "movie_key",
    "chart_date",
    "scraped_at",  # when the row was scraped; legs, theater counts etc. keep changing
    "movie_name",
    "opening_weekend",
    "detail_url",
    *DETAIL_FIELDS.values(),
]


def cache_path(url: str) -> Path:
    """Return the cache file for a URL."""
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{digest}.html"


def clear_cache() -> None:
    """Delete every cached page."""
    shutil.rmtree(CACHE_DIR, ignore_errors=True)


def fetch_page(url: str) -> BeautifulSoup:
    """Return a page parsed as BeautifulSoup, using the cache when possible."""
    path = cache_path(url)
    if path.exists():
        html = path.read_text(encoding="utf-8")
    else:
        response = requests.get(url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        html = response.text
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
        time.sleep(REQUEST_DELAY_SECONDS)  # only wait after real requests
    return BeautifulSoup(html, "lxml")


def weekend_dates(start: date, stop_year: int):
    """Yield weekend (Friday) dates, newest first, until the year reaches stop_year."""
    if start.weekday() != 4:
        raise ValueError(f"{start} is not a Friday; weekend charts are dated by Friday")
    day = start
    while day.year > stop_year:
        yield day
        day -= timedelta(days=7)  # the previous weekend's chart


# ---------------------------------------------------------------------------
# Pass 1: weekend chart
# ---------------------------------------------------------------------------
def parse_box_office(soup: BeautifulSoup, chart_date: str) -> list[dict]:
    """Extract the "(new)" releases from a weekend chart."""
    rows = []
    for tr in soup.select("table tr"):
        cells = tr.find_all("td")
        if len(cells) < 4 or "(new)" not in cells[1].get_text():
            continue
        row = parse_row(cells, chart_date)
        if row:
            rows.append(row)
    return rows


def parse_row(cells: list[Tag], chart_date: str) -> dict | None:
    """Build a row from a chart row's cells.

    The detail page URL is saved so pass 2 can visit it later.
    """
    link = cells[2].find("a")
    if link is None or not link.get("href"):
        logger.warning("No movie link in row: %s", cells[2].get_text(strip=True))
        return None

    href = link["href"]  # e.g. "/movie/Mela"
    return {
        # Key: the movie's id in the URL, plus the week it opened.
        "movie_key": urlparse(href).path.rstrip("/").split("/")[-1],
        "chart_date": chart_date,
        "movie_name": link.get_text(strip=True),
        "opening_weekend": cells[3].get_text(strip=True),
        "detail_url": urljoin(SITE_URL, href),
    }


# ---------------------------------------------------------------------------
# Pass 2: movie pages
# ---------------------------------------------------------------------------
def normalize_label(text: str) -> str:
    """Make a label comparable: "MPA&nbsp;Rating:" -> "mpa rating".

    str.split() also splits on non-breaking spaces (&nbsp;), which the site
    uses inside some labels.
    """
    return " ".join(text.split()).rstrip(":").strip().lower()


LABEL_LOOKUP = {normalize_label(label): column for label, column in DETAIL_FIELDS.items()}
LIST_SEPARATOR = " | "  # joins values that the page puts on separate lines


def cell_value(cell: Tag) -> str:
    """Return a cell's text, joining separate lines with LIST_SEPARATOR.

    Values like "Domestic Releases" can hold several entries split by <br>.
    Comma-separated lists are left as they are.
    """
    for br in cell.find_all("br"):
        br.replace_with("\n")
    lines = (" ".join(line.split()) for line in cell.get_text().split("\n"))
    return LIST_SEPARATOR.join(line for line in lines if line)


def parse_movie_details(soup: BeautifulSoup) -> dict:
    """Read labelled values (e.g. "Genre:") from a movie page's Summary tab.

    Each label is a <b> inside a <td>, and its value is in the next <td>.
    Labels that aren't on the page stay as empty strings.
    """
    details = {column: "" for column in DETAIL_FIELDS.values()}
    # The page repeats the summary for mobile, so only read the desktop tab.
    container = soup.find(id="summary") or soup
    for label_tag in container.find_all("b"):
        column = LABEL_LOOKUP.get(normalize_label(label_tag.get_text()))
        label_cell = label_tag.find_parent("td")
        value_cell = label_cell.find_next_sibling("td") if label_cell else None
        if column and value_cell:
            details[column] = cell_value(value_cell)
    return details


def is_not_found(error: requests.RequestException) -> bool:
    """True if the error is an HTTP 404."""
    return error.response is not None and error.response.status_code == 404


def enrich_row(row: dict) -> dict:
    """Add the movie page details to a row.

    A missing page (404) leaves the details blank. Any other failure is raised,
    so the weekend isn't saved with blank rows and is retried on the next run.
    """
    try:
        soup = fetch_page(row["detail_url"])
    except requests.HTTPError as error:
        if not is_not_found(error):
            raise
        logger.warning("Movie page not found: %s", row["detail_url"])
        row.update({column: "" for column in DETAIL_FIELDS.values()})
        return row

    details = parse_movie_details(soup)
    if not any(details.values()):
        logger.warning("No details found on %s (selectors may be wrong)", row["detail_url"])
    row.update(details)
    return row


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
def scrape_week(day: date, seen: set[tuple[str, str]]) -> list[dict]:
    """Scrape one weekend chart and its movie pages, then clear the cache."""
    chart_date = day.isoformat()
    try:
        chart = fetch_page(WEEKEND_URL.format(day=day))
    except requests.HTTPError as error:
        if not is_not_found(error):
            raise
        logger.warning("%s: no chart found, skipping", chart_date)
        return []

    rows = []
    for row in parse_box_office(chart, chart_date):
        key = (row["movie_key"], row["chart_date"])
        if key in seen:
            continue
        seen.add(key)
        row["scraped_at"] = date.today().isoformat()
        rows.append(row)

    for row in rows:  # pass 2
        enrich_row(row)

    clear_cache()  # only reached if the weekend finished, so a failure keeps its cache
    logger.info("%s: %d new releases", chart_date, len(rows))
    return rows


def load_seen(path: Path) -> set[tuple[str, str]]:
    """Read the keys already saved in the CSV, so a rerun skips them."""
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and reader.fieldnames != FIELDNAMES:
            raise ValueError(
                f"{path} has different columns than this script writes. "
                "Delete or move it before running."
            )
        return {(row["movie_key"], row["chart_date"]) for row in reader}


def save_to_csv(rows: list[dict], path: Path) -> None:
    """Append scraped rows to a CSV file, writing the header for a new file."""
    if not rows:
        logger.warning("No rows to save.")
        return
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved %d rows to %s", len(rows), path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    seen = load_seen(OUTPUT_PATH)
    done_dates = {chart_date for _, chart_date in seen}  # weekends saved by an earlier run
    failed = []
    consecutive_failures = 0

    for day in weekend_dates(START_DATE, STOP_YEAR):
        if day.isoformat() in done_dates:
            continue
        try:
            rows = scrape_week(day, seen)
        except requests.RequestException as error:
            # Rows are only saved once a whole weekend succeeds, so rerunning retries it.
            logger.error("%s: failed (%s)", day, error)
            failed.append(day.isoformat())
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                logger.error("Stopping after %d failures in a row.", consecutive_failures)
                break
            continue
        consecutive_failures = 0
        save_to_csv(rows, OUTPUT_PATH)  # save after every weekend

    if failed:
        logger.warning("Weekends to retry (just rerun the script): %s", ", ".join(failed))


if __name__ == "__main__":
    main()
