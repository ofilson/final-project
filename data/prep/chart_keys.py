"""Match a movie_key to the key the weekend charts use for the same movie.

The Numbers changed some movie addresses after box_office.csv was scraped. A
movie that was "Frequency" is now "Frequency-(2000)", and "Churchill-(UK)" is now
"Churchill-(2017-United-Kingdom)". Such a movie_key no longer finds its page
(404) or its rows in weekend_charts.csv.

The title part of the address doesn't change, so a movie is matched on the weekend
it first charted: the chart movie_key with the same title part, ignoring case and
any "-(...)" ending. It is only a match if exactly one film on that weekend's
chart has that title part (or the movie_key is on the chart as it is), so it never
guesses between two films with the same title.

Used by data/import/get_release_info.py and data/prep/make_wide_weekends.py.
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

ENDING = re.compile(r"-\([^)]*\)$")


def title_part(movie_key: str) -> str:
    """"Churchill-(UK)" -> "churchill"; "vie-d-Adele-La" -> "vie-d-adele-la"."""
    return ENDING.sub("", movie_key).lower()


def load_weekend_keys(path: Path) -> dict[str, dict[str, list[str]]]:
    """chart_date -> title part -> the movie_keys on that weekend's chart with it."""
    keys: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bucket = keys[row["chart_date"]][title_part(row["movie_key"])]
            if row["movie_key"] not in bucket:
                bucket.append(row["movie_key"])
    return keys


def resolve_key(movie_key: str, chart_date: str, weekend_keys: dict[str, dict[str, list[str]]]) -> str | None:
    """The chart's key for this movie on that weekend, or None if there isn't exactly one."""
    candidates = weekend_keys.get(chart_date, {}).get(title_part(movie_key), [])
    if movie_key in candidates:
        return movie_key
    return candidates[0] if len(candidates) == 1 else None
