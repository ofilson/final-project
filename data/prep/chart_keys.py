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

Some movies can't be matched that way (The Numbers retitled one, or the chart still
links to an address that no longer exists). OVERRIDES_PATH (key_overrides.csv,
committed, edit by hand) gives the key for one movie_key + chart_date. The key is the
movie's address on the site now: the scripts use it for the page, and for the movie's
rows in weekend_charts.csv when the movie_key isn't on that chart as it is.

Used by data/import/get_release_info.py and data/prep/make_wide_weekends.py.
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

ENDING = re.compile(r"-\([^)]*\)$")
OVERRIDES_PATH = Path(__file__).resolve().parent / "key_overrides.csv"


def load_overrides(path: Path = OVERRIDES_PATH) -> dict[tuple[str, str], str]:
    """(movie_key, chart_date) -> the key to use instead, from key_overrides.csv."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        return {(row["movie_key"].strip(), row["chart_date"].strip()): row["key"].strip()
                for row in csv.DictReader(f) if (row.get("key") or "").strip()}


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


def resolve_key(movie_key: str, chart_date: str, weekend_keys: dict[str, dict[str, list[str]]],
                overrides: dict[tuple[str, str], str] | None = None) -> str | None:
    """The movie's current key on that weekend, or None if there isn't exactly one.

    An override for this movie_key + chart_date wins; otherwise it is the chart key
    with the same title part.
    """
    if overrides and (movie_key, chart_date) in overrides:
        return overrides[(movie_key, chart_date)]
    candidates = weekend_keys.get(chart_date, {}).get(title_part(movie_key), [])
    if movie_key in candidates:
        return movie_key
    return candidates[0] if len(candidates) == 1 else None
