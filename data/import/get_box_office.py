"""Scrape box office data and save it to a CSV file.

Walks backwards through the weekend charts by following each chart's link to
the previous weekend, and for each weekend works in two passes:
    1. Read the chart and collect the "(new)" releases, including each movie's link.
    2. Visit each movie's page and add its details (budget, rating, genre, ...).

Pages are cached on disk while a weekend is being scraped, and the cache is
cleared once the weekend is finished. Rows are saved after every weekend, and
weekends already in the CSV are skipped, so the script can be stopped and
rerun.

Files:
    OUTPUT_PATH  data/box_office.csv (read by get_ratings.py), or
                 data/sample_data/sample_box_office.csv when IS_SAMPLE_RUN is True.
    CACHE_DIR    data/import/cache/, pages of the weekend being scraped.

Usage (from the repo root), after adjusting the settings below:
    python data/import/get_box_office.py
"""

import csv
import hashlib
import logging
import re
import shutil
import time
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

SITE_URL = "https://www.the-numbers.com"

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: write the sample file (data/sample_data/sample_<name>) instead of the real one
OUTPUT_PATH = data_file("box_office.csv")
# The scrape starts at START_URL and follows each chart's "previous weekend" link.
START_URL = SITE_URL + "/box-office-chart/weekend/2026/11/06"
# It stops when it reaches this year, so charts in STOP_YEAR are NOT scraped.
# Use 2025 to test on 2026 only.
STOP_YEAR = 1999
# ------------------------------------------------------------------------------

MAX_CONSECUTIVE_FAILURES = 5  # stop instead of hammering the site if it keeps failing
CACHE_DIR = Path(__file__).resolve().parent / "cache"  # cleared after every weekend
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


def get_chart_date(url: str) -> str:
    """Turn '.../weekend/2000/01/07' into '2000-01-07'."""
    match = re.search(r"/weekend/(\d{4})/(\d{2})/(\d{2})", url)
    if not match:
        raise ValueError(f"Could not find a date in {url}")
    return "-".join(match.groups())


def get_previous_url(chart: BeautifulSoup) -> str | None:
    """Return the link to the previous weekend's chart, or None if there isn't one.

    The chart page shows "<- Oct 30, 2026" on the left, only when an earlier
    chart exists.
    """
    link = chart.select_one("div.justify-content-start a[href*='/box-office-chart/weekend/']")
    return urljoin(SITE_URL, link["href"]) if link else None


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
def scrape_week(chart: BeautifulSoup, chart_date: str, seen: set[tuple[str, str]]) -> list[dict]:
    """Scrape one weekend's new releases and their movie pages, then clear the cache."""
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
        return {(row["movie_key"], row["chart_date"]) for row in csv.DictReader(f)}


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
    chart_url = None
    next_url = START_URL

    try:
        while next_url and int(get_chart_date(next_url)[:4]) > STOP_YEAR:
            chart_url = next_url
            chart_date = get_chart_date(chart_url)
            chart = fetch_page(chart_url)
            next_url = get_previous_url(chart)  # read first, so a failed weekend doesn't end the walk
            if next_url is None:
                logger.info("%s has no earlier chart, so it is the last weekend.", chart_date)

            if chart_date in done_dates:
                clear_cache()
                continue
            try:
                rows = scrape_week(chart, chart_date, seen)
            except requests.RequestException as error:
                # Rows are only saved once a whole weekend succeeds, so rerunning retries it.
                logger.error("%s: failed (%s)", chart_date, error)
                failed.append(chart_date)
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    logger.error("Stopping after %d failures in a row.", consecutive_failures)
                    break
                continue
            consecutive_failures = 0
            save_to_csv(rows, OUTPUT_PATH)  # save after every weekend
    except requests.RequestException as error:
        # Without the chart there is no link to the previous weekend, so the walk ends here.
        logger.error("Could not load the chart %s (%s). Rerun to resume.", chart_url, error)

    if failed:
        logger.warning("Weekends to retry (just rerun the script): %s", ", ".join(failed))


if __name__ == "__main__":
    main()
