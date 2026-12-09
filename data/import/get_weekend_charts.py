"""Save every row of every weekend chart to a CSV file.

get_box_office.py keeps only the "(new)" releases. This script walks the same
weekend charts, from START_URL back through each chart's "previous weekend"
link, and keeps every movie on every chart: its rank, gross, theaters, total
gross and days in release for that weekend. A film's theater counts over time
show when it went wide, which weekend was its biggest, and whether it is a
re-release. Nothing is cleaned here: values are saved as the page shows them
("$30,637,997", "(new)", "20,205"), like box_office.csv.

Files:
    OUTPUT_PATH  data/weekend_charts.csv, or data/sample_data/sample_weekend_charts.csv
                 when IS_SAMPLE_RUN is True. One row per movie per weekend.
    CACHE_DIR    data/import/cache/, shared with get_box_office.py. The page of
                 the weekend being read is kept there and the folder is emptied
                 after every weekend, so don't run both scripts at the same time.

Rows are saved after every weekend, and weekends already in the file are
skipped, so the script can be stopped and rerun. (A rerun still downloads each
finished weekend's chart, about a second each, to find the link to the weekend
before it.)

Checks, so a page that changed layout is noticed instead of misread:
    - the table's column headers must be the 9 columns listed in EXPECTED_HEADERS,
      and every row must have 9 cells and a movie link;
    - the number of rows read is compared with the "Reporting movies: N" line at
      the bottom of the chart. A difference is listed at the end of the run.
A header or row problem stops the run with the weekend's URL. The weekends
before it are already saved. Rerunning after a fix picks up where it stopped.

Usage (from the repo root), after adjusting the settings below:
    python data/import/get_weekend_charts.py
For the committed sample file, set IS_SAMPLE_RUN = True and STOP_YEAR = 2025:
that reads every 2026 weekend, the same weekends as sample_box_office.csv.
"""

import csv
import logging
import re
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup, Tag

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_box_office as box  # noqa: E402  (the walk and page helpers live there)

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: write the sample file (data/sample_data/sample_<name>) instead of the real one
OUTPUT_PATH = data_file("weekend_charts.csv")
# The scrape starts at START_URL and follows each chart's "previous weekend" link.
START_URL = box.SITE_URL + "/box-office-chart/weekend/2026/11/13"
# It stops when it reaches this year, so charts in STOP_YEAR are NOT scraped.
STOP_YEAR = 1999
# ------------------------------------------------------------------------------

FIELDNAMES = [
    "chart_date",  # the weekend's Friday, e.g. 2026-11-06
    "scraped_at",  # when the row was read; recent weekends' numbers may still be estimates
    "movie_key",  # the id in the movie's URL, same as box_office.csv
    "movie_name",
    "rank",  # "-" for movies below the numbered ranks
    "prev",  # last weekend's rank in brackets, "(new)", or "(-)" for a movie back after a gap
    "gross",
    "gross_is_estimate",
    "weekly_change",
    "theaters",
    "theater_average",
    "total_gross",
    "days_in_release",
]

EXPECTED_HEADERS = [
    "Rank",
    "Prev",
    "Title",
    "Gross",
    "Weekly Change",
    "Theaters",
    "Theater Average",
    "Total Gross",
    "Days in Release",
]


class LayoutError(Exception):
    """A weekend chart doesn't look like the layout this script reads."""


def clean(text: str) -> str:
    """Collapse whitespace, including &nbsp;, to single spaces."""
    return " ".join(text.split())


def parse_chart_row(cells: list[Tag], chart_date: str, scraped_at: str) -> dict:
    """Build a row from the 9 cells of one movie on a chart."""
    link = cells[2].find("a")
    if link is None or not link.get("href"):
        raise LayoutError(f"no movie link in the row for {clean(cells[2].get_text())!r}")
    gross_classes = cells[3].get("class") or []
    return {
        "chart_date": chart_date,
        "scraped_at": scraped_at,
        "movie_key": urlparse(link["href"]).path.rstrip("/").split("/")[-1],
        "movie_name": clean(link.get_text()),
        "rank": clean(cells[0].get_text()),
        "prev": clean(cells[1].get_text()),
        "gross": clean(cells[3].get_text()),
        "gross_is_estimate": any("estimate" in name for name in gross_classes),
        "weekly_change": clean(cells[4].get_text()),
        "theaters": clean(cells[5].get_text()),
        "theater_average": clean(cells[6].get_text()),
        "total_gross": clean(cells[7].get_text()),
        "days_in_release": clean(cells[8].get_text()),
    }


def reporting_count(table: Tag) -> int | None:
    """The N in the chart's "Reporting movies: N" line, or None if it isn't there."""
    footer = table.select_one("tfoot")
    match = re.search(r"Reporting movies:\s*([\d,]+)", footer.get_text(" ") if footer else "")
    return int(match.group(1).replace(",", "")) if match else None


def parse_chart(chart: BeautifulSoup, chart_date: str, scraped_at: str) -> tuple[list[dict], int | None]:
    """Return every row of a weekend chart, and the page's own count of movies.

    Raises LayoutError if the table isn't the layout this script reads.
    """
    table = chart.select_one("table.chart-desktop")
    if table is None:
        raise LayoutError("no table.chart-desktop on the page")
    headers = [clean(th.get_text(" ")) for th in table.select("thead th")]
    if headers != EXPECTED_HEADERS:
        raise LayoutError(f"columns are {headers}, expected {EXPECTED_HEADERS}")

    rows = []
    for tr in table.select("tbody tr"):
        cells = tr.find_all("td")
        if len(cells) != len(EXPECTED_HEADERS):
            raise LayoutError(f"a row has {len(cells)} cells, expected {len(EXPECTED_HEADERS)}: "
                              f"{clean(tr.get_text(' '))[:80]!r}")
        rows.append(parse_chart_row(cells, chart_date, scraped_at))
    if not rows:
        raise LayoutError("the chart table has no rows")
    return rows, reporting_count(table)


def load_done_dates(path: Path) -> set[str]:
    """The weekends already saved in the CSV, so a rerun skips them."""
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {row["chart_date"] for row in csv.DictReader(f)}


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
    done = load_done_dates(OUTPUT_PATH)
    scraped_at = date.today().isoformat()
    saved_dates: list[str] = []
    saved_rows = 0
    skipped = 0
    count_mismatches: list[str] = []
    problem = None
    chart_url = None
    next_url = START_URL

    try:
        while next_url and int(box.get_chart_date(next_url)[:4]) > STOP_YEAR:
            chart_url = next_url
            chart_date = box.get_chart_date(chart_url)
            chart = box.fetch_page(chart_url)
            next_url = box.get_previous_url(chart)
            if next_url is None:
                logger.info("%s has no earlier chart, so it is the last weekend.", chart_date)

            if chart_date in done:
                skipped += 1
            else:
                rows, expected = parse_chart(chart, chart_date, scraped_at)
                if expected is None:
                    logger.warning("%s: no 'Reporting movies' line to check the %d rows against", chart_date, len(rows))
                elif expected != len(rows):
                    logger.warning("%s: read %d rows but the page says %d reporting movies", chart_date, len(rows), expected)
                    count_mismatches.append(chart_date)
                save_rows(rows, OUTPUT_PATH)
                saved_dates.append(chart_date)
                saved_rows += len(rows)
                logger.info("%s: %d movies", chart_date, len(rows))
            box.clear_cache()
    except LayoutError as error:
        problem = f"{chart_url} doesn't match the expected layout: {error}"
    except requests.RequestException as error:
        # Without the chart there is no link to the previous weekend, so the walk ends here.
        problem = f"could not load {chart_url} ({error}). Rerun to resume."

    print()
    if saved_dates:
        print(f"Saved {saved_rows:,} rows for {len(saved_dates):,} weekend{'s' if len(saved_dates) != 1 else ''} "
              f"({saved_dates[0]} back to {saved_dates[-1]}) in {OUTPUT_PATH}")
    else:
        print("No new weekends saved.")
    if skipped:
        print(f"Skipped {skipped:,} weekend{'s' if skipped != 1 else ''} already in the file.")
    if count_mismatches:
        print(f"Row count differs from the page's 'Reporting movies' line on: {', '.join(count_mismatches)}")
    if problem:
        sys.exit(f"STOPPED: {problem}")


if __name__ == "__main__":
    main()
