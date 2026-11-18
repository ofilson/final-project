"""Scrape box office data and save it to a CSV file.

Usage:
    python data/web-scrapers/get_box_office.py
"""

import csv
import logging
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# TODO: set the site you want to scrape.
BASE_URL = "https://www.the-numbers.com/box-office-chart/weekly/2000/01/07"
OUTPUT_PATH = Path(__file__).parent / "box_office.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; final-project-scraper/0.1)"}
REQUEST_DELAY_SECONDS = 1.0  # pause between requests to be polite to the server
TIMEOUT_SECONDS = 10


def fetch_page(url: str) -> BeautifulSoup:
    """Download a page and return it parsed as BeautifulSoup."""
    response = requests.get(url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return BeautifulSoup(response.text, "lxml")


def parse_box_office(soup: BeautifulSoup) -> list[dict]:
    """Extract box office rows from a parsed page.

    TODO: replace the selectors below with ones that match the target site.
    """
    rows = []
    for row in soup.select("table tr"):
        cells = [cell.get_text(strip=True) for cell in row.find_all("td")]
        if not cells:
            continue
        if("(new)" in cells[1]):
            rows.append(parse_row(cells))
    return rows

def parse_row(cell):
    row = {}
    row["movie_name"] = cell[2]
    row["opening_weekend"] = cell[3]
    # possible to open new tab and get movie specific information from page? Either do asynch or save url from link and return later? 
    return row

def save_to_csv(rows: list[dict], path: Path) -> None:
    """Write scraped rows to a CSV file."""
    if not rows:
        logger.warning("No rows to save.")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved %d rows to %s", len(rows), path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    soup = fetch_page(BASE_URL)
    rows = parse_box_office(soup)
    save_to_csv(rows, OUTPUT_PATH)
    time.sleep(REQUEST_DELAY_SECONDS)


if __name__ == "__main__":
    main()
