"""Get Rotten Tomatoes and Metacritic scores from Wikidata, for the movies OMDb has none for.

Reads MOVIE_DATA_PATH (movie_data.csv, made by get_ratings.py) and looks up every
movie missing OMDb's metascore or rotten_tomatoes on Wikidata, by IMDb ID
(Wikidata P345), so there is no title guessing. Writes SCORES_PATH
(wikidata_scores.csv): one row per movie Wikidata has a score for.
initial_cleaning.py uses those scores where OMDb's are blank
(metascore_source / rotten_tomatoes_source = "wikidata").

What is taken (Wikidata "review score", P444, with "review score by", P447):
    rotten_tomatoes   by Rotten Tomatoes, determination method "Tomatometer
                      score" (or no method and a "94%" value), as a number 0-100.
                      The "8.7/10" average rating is left out: OMDb's
                      rotten_tomatoes is the Tomatometer.
    metascore         by Metacritic, method "Metascore" (or no method and a
                      "68/100" value), as a number 0-100.
    Several values    the latest by "point in time" (P585); a value without a
                      date counts as oldest. Preferred-rank values win over
                      normal ones; deprecated ones are left out.

Every run looks all movies up again (about 1 query per BATCH_SIZE movies), so
newer Wikidata scores are picked up. Then rerun initial_cleaning.py and
make_final_dataset.py.

The summary only prints counts (how many blanks Wikidata fills) and, where OMDb
and Wikidata both have a score, how far apart they are, as a check that the
two mean the same thing.

Usage (from the repo root), after adjusting the settings below:
    python data/import/get_critic_scores_wikidata.py
"""

import csv
import re
import sys
import time
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
MOVIE_DATA_PATH = data_file("movie_data.csv")
SCORES_PATH = data_file("wikidata_scores.csv")
ONLY_MISSING = True  # False: look up every movie (to compare OMDb and Wikidata on all of them)
# ------------------------------------------------------------------------------

WIKIDATA_URL = "https://query.wikidata.org/sparql"
HEADERS = {"User-Agent": "final-project-critic-scores/0.1 (box office research; python requests)"}
BATCH_SIZE = 200  # IMDb IDs per query
TIMEOUT_SECONDS = 90
REQUEST_DELAY = 1.0  # seconds between queries
MAX_RETRIES = 4

ROTTEN_TOMATOES, METACRITIC = "Q105584", "Q150248"
TOMATOMETER, METASCORE = "Q108403393", "Q106515043"
# score column -> (reviewer, its method, the value pattern used when there is no method)
SCORES = {
    "rotten_tomatoes": (ROTTEN_TOMATOES, TOMATOMETER, re.compile(r"^\s*(\d+(?:\.\d+)?)\s*%\s*$")),
    "metascore": (METACRITIC, METASCORE, re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*100\s*$")),
}
NUMBER = re.compile(r"(\d+(?:\.\d+)?)")
COLUMNS = ["movie_key", "chart_date", "movie_name", "imdb_id", "wikidata_url",
           "wikidata_rotten_tomatoes", "wikidata_rotten_tomatoes_date",
           "wikidata_metascore", "wikidata_metascore_date"]

QUERY = """
SELECT ?imdb ?film ?score ?by ?method ?date ?rank WHERE {
  VALUES ?imdb { %s }
  VALUES ?by { wd:%s wd:%s }
  ?film wdt:P345 ?imdb ; p:P444 ?statement .
  ?statement ps:P444 ?score ; pq:P447 ?by ; wikibase:rank ?rank .
  FILTER(?rank != wikibase:DeprecatedRank)
  OPTIONAL { ?statement pq:P459 ?method . }
  OPTIONAL { ?statement pq:P585 ?date . }
}
"""


def first_number(text: str) -> float | None:
    """As initial_cleaning.py reads OMDb's scores: "94%" -> 94, "68/100" -> 68."""
    match = NUMBER.search((text or "").replace(",", ""))
    return float(match.group(1)) if match else None


def get(session: requests.Session, params: dict) -> dict:
    problem = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(WIKIDATA_URL, params=params, headers=HEADERS, timeout=TIMEOUT_SECONDS)
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = type(error).__name__
        else:
            if response.ok:
                return response.json()
            problem = f"{response.status_code}: {response.text[:200].strip()}"
            if not (response.status_code == 429 or response.status_code >= 500):
                break
        print(f"  {problem.splitlines()[0] if problem else 'error'}, retrying in {5 * attempt}s")
        time.sleep(5 * attempt)
    sys.exit(f"Wikidata failed: {problem}\nRerun later.")


def score_value(column: str, score: str, method: str) -> float | None:
    """The 0-100 number of a Wikidata review score, or None if it isn't this kind of score."""
    _, wanted, pattern = SCORES[column]
    if method:
        if not method.endswith(wanted):
            return None
        value = first_number(score)
    else:
        match = pattern.match(score)
        value = float(match.group(1)) if match else None
    return value if value is not None and 0 <= value <= 100 else None


def wikidata_scores(imdb_ids: list[str]) -> dict[str, dict]:
    """IMDb ID -> {"wikidata_url", "<column>", "<column>_date"} for the scores found."""
    session = requests.Session()
    best: dict[tuple[str, str], tuple] = {}  # (imdb_id, column) -> (preferred, date, value)
    urls: dict[str, str] = {}
    batches = [imdb_ids[i:i + BATCH_SIZE] for i in range(0, len(imdb_ids), BATCH_SIZE)]
    for number, batch in enumerate(batches, 1):
        print(f"Wikidata query {number}/{len(batches)} ({len(batch)} IMDb IDs)")
        values = " ".join(f'"{imdb_id}"' for imdb_id in batch)
        data = get(session, {"query": QUERY % (values, ROTTEN_TOMATOES, METACRITIC), "format": "json"})
        for row in data["results"]["bindings"]:
            imdb_id = row["imdb"]["value"]
            reviewer = row["by"]["value"].rsplit("/", 1)[-1]
            column = "rotten_tomatoes" if reviewer == ROTTEN_TOMATOES else "metascore"
            value = score_value(column, row["score"]["value"], row.get("method", {}).get("value", ""))
            if value is None:
                continue
            urls[imdb_id] = row["film"]["value"]
            key = (row["rank"]["value"].endswith("PreferredRank"), row.get("date", {}).get("value", "")[:10], value)
            if (imdb_id, column) not in best or key > best[(imdb_id, column)]:
                best[(imdb_id, column)] = key
        time.sleep(REQUEST_DELAY)
    found: dict[str, dict] = {}
    for (imdb_id, column), (_, date, value) in best.items():
        entry = found.setdefault(imdb_id, {"wikidata_url": urls[imdb_id]})
        entry[f"wikidata_{column}"] = f"{value:g}"
        entry[f"wikidata_{column}_date"] = date
    return found


def main() -> int:
    if not MOVIE_DATA_PATH.exists():
        sys.exit(f"{MOVIE_DATA_PATH} not found. Run the import scripts up to get_ratings.py first.")
    with MOVIE_DATA_PATH.open(encoding="utf-8-sig", newline="") as file:
        movies = list(csv.DictReader(file))
    for movie in movies:
        movie["omdb"] = {column: first_number(movie.get(column, "")) for column in SCORES}
        movie["omdb_imdb"] = first_number(movie.get("imdb_rating", ""))
    wanted = [m for m in movies if re.fullmatch(r"tt\d+", (m.get("imdb_id") or "").strip())
              and (not ONLY_MISSING or any(v is None for v in m["omdb"].values()))]
    imdb_ids = sorted({m["imdb_id"].strip() for m in wanted})
    print(f"Read {MOVIE_DATA_PATH}: {len(movies):,} movies, {len(imdb_ids):,} to look up "
          f"({'missing a score' if ONLY_MISSING else 'all with an IMDb ID'})")
    found = wikidata_scores(imdb_ids)

    rows = []
    for movie in wanted:
        entry = found.get(movie["imdb_id"].strip())
        if entry:
            rows.append({**{c: movie.get(c, "") for c in COLUMNS[:4]}, **entry})
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SCORES_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)

    by_movie = {(r["movie_key"], r["chart_date"]): r for r in rows}
    print(f"\nWikidata has a score for {len(rows):,} of the {len(wanted):,} movies looked up.")
    print("OMDb blanks Wikidata fills:")
    for column in SCORES:
        blank = [m for m in movies if m["omdb"][column] is None]
        filled = sum(bool(by_movie.get((m["movie_key"], m["chart_date"]), {}).get(f"wikidata_{column}"))
                     for m in blank)
        print(f"  {column:16} {filled:,} of {len(blank):,} blanks")

    def critic_count(movie: dict, with_wikidata: bool) -> int:
        extra = by_movie.get((movie["movie_key"], movie["chart_date"]), {}) if with_wikidata else {}
        count = movie["omdb_imdb"] is not None
        return count + sum(movie["omdb"][c] is not None or bool(extra.get(f"wikidata_{c}")) for c in SCORES)

    print("Movies by number of critic scores (IMDb, Metascore, Rotten Tomatoes), before -> after:")
    for count in range(4):
        before = sum(critic_count(m, False) == count for m in movies)
        after = sum(critic_count(m, True) == count for m in movies)
        print(f"  {count}: {before:,} -> {after:,}")

    for column in SCORES:
        pairs = [(m["omdb"][column], float(by_movie[(m["movie_key"], m["chart_date"])][f"wikidata_{column}"]))
                 for m in movies if m["omdb"][column] is not None
                 and by_movie.get((m["movie_key"], m["chart_date"]), {}).get(f"wikidata_{column}")]
        if pairs:
            gaps = sorted(abs(a - b) for a, b in pairs)
            print(f"Where both have {column} ({len(pairs):,} movies): median gap {gaps[len(gaps) // 2]:g} points, "
                  f"{sum(g > 10 for g in gaps):,} over 10 apart")
    if ONLY_MISSING:
        print("(Set ONLY_MISSING = False to compare OMDb and Wikidata on every movie.)")
    print(f"\nWrote {SCORES_PATH}. Next: rerun data/prep/initial_cleaning.py, then make_final_dataset.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
