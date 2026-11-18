"""Scrape box office data and save it to a CSV file.

Works in two passes for each weekly chart:
    1. Read the chart and collect the "(new)" releases, including each movie's link.
    2. Visit each movie's page and add its details (budget, rating, genre, ...).

Pages are cached on disk while a week is being scraped, and the cache is
cleared once the week is finished.

Usage:
    python data/web-scrapers/get_box_office.py
"""

import csv
import hashlib
import logging
import re
import shutil
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

SITE_URL = "https://www.the-numbers.com"
BASE_URL = "https://www.the-numbers.com/box-office-chart/weekly/2000/01/07"
WEEK_URLS = [BASE_URL]  # weekly charts to scrape, one after another
OUTPUT_PATH = Path(__file__).parent / "box_office.csv"
CACHE_DIR = Path(__file__).parent / "cache"  # cleared after every week
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; final-project-scraper/0.1)"}
REQUEST_DELAY_SECONDS = 1.0  # pause between requests to be polite to the server
TIMEOUT_SECONDS = 10

# Label on the movie page -> column name in the CSV.
# Matching ignores case, extra spaces, &nbsp; and a trailing colon.
DETAIL_FIELDS = {
    "Opening Weekend": "opening_weekend",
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
    "movie_name",
    "opening_week",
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
    """Turn '.../weekly/2000/01/07' into '2000-01-07'."""
    match = re.search(r"/weekly/(\d{4})/(\d{2})/(\d{2})", url)
    if not match:
        raise ValueError(f"Could not find a date in {url}")
    return "-".join(match.groups())


# ---------------------------------------------------------------------------
# Pass 1: weekly chart
# ---------------------------------------------------------------------------
def parse_box_office(soup: BeautifulSoup, chart_date: str) -> list[dict]:
    """Extract the "(new)" releases from a weekly chart."""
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
        "opening_week": cells[3].get_text(strip=True),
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


def enrich_row(row: dict) -> dict:
    """Add the movie page details to a row."""
    try:
        soup = fetch_page(row["detail_url"])
    except requests.RequestException as error:
        logger.warning("Could not fetch %s: %s", row["detail_url"], error)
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
def scrape_week(url: str, seen: set[tuple[str, str]]) -> list[dict]:
    """Scrape one weekly chart and its movie pages, then clear the cache."""
    chart_date = get_chart_date(url)
    rows = []
    for row in parse_box_office(fetch_page(url), chart_date):
        key = (row["movie_key"], row["chart_date"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)

    for row in rows:  # pass 2
        enrich_row(row)

    clear_cache()  # only reached if the week finished, so a crash keeps its cache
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
    for url in WEEK_URLS:
        save_to_csv(scrape_week(url, seen), OUTPUT_PATH)  # save after every week


if __name__ == "__main__":
    main()
