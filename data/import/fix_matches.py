"""Review and fix wrong OMDb / TMDB matches by hand.

get_ratings.py finds each movie on OMDb (which gives its IMDb id) and
get_movie_info.py then finds it on TMDB. Sometimes either one picks the wrong
movie, e.g. a 9-minute short with the same name. initial_cleaning.py flags these
as tmdb_suspect_match; this script lists them in one file and applies your fixes
to every file that holds the match.

How to use it:
    1. Run this script. It writes REVIEW_PATH (match_review.csv): one row per
       flagged movie, with what each source says (runtime, genre, budget, ...) and
       the best TMDB match it could find by searching (the suggested_ columns).
       "row" is the row number in a spreadsheet (the header is row 1) and
       "check" says what the row most likely needs, most urgent first:
         use suggestion: OMDb wrong   TMDB is right, OMDb matched another title
         use suggestion: wrong movie  both matched another title; the suggestion fits
         look up by hand              likely wrong, and no better match was found
         check suggestion             a suggestion that isn't clearly better
         probably fine                usually The Numbers' runtime is just off
       Open it as comma-separated, UTF-8. Save it back as CSV with the same columns.
    2. Edit the file. For each movie that is wrong, either
         - set use_suggestion to TRUE to take the suggested ids, or
         - fill in new_imdb_id and/or new_tmdb_id yourself (an id or a URL).
       new_imdb_id corrects the OMDb data (ratings, awards, ...). If you leave
       new_tmdb_id blank, the TMDB match is redone from the new IMDb id.
       "none" removes that source's data but keeps the movie and its box office.
       use_suggestion is only used when both new_ columns are blank. Movies that
       are fine can be left alone.
    3. Run this script again. It looks up the new ids (one OMDb request; one or
       two TMDB requests) and writes the result to
           RATINGS_PATH         (ratings.csv, read by get_ratings.py)
           INFO_PATH            (info.csv, read by get_movie_info.py)
           TMDB_NOT_FOUND_PATH  (tmdb_not_found.csv, for "none" on TMDB)
           MOVIE_DATA_PATH      (movie_data.csv, the same rows updated in place)
       so the fix survives reruns of the import scripts. Copies of these files
       from before the run are saved in BACKUP_DIR first.
    4. Rerun data/prep/initial_cleaning.py.

Set use_suggestion to KEEP on a row whose current match is right (most
"probably fine" rows). It changes nothing and stops the movie being listed.

Finished rows (fixed or kept) move from the review file to LOG_PATH
(match_review_log.csv), so the review file only holds what still needs you.
A movie in the log isn't listed again, even if it is still flagged; delete its
row from the log to review it again. Rows with an error stay in the review
file. Untouched rows are dropped once the movie is no longer flagged, and newly
flagged movies are added. Suggestions are only searched for once per movie;
clear suggestion_notes to search again.

Usage (from the repo root), after adjusting the settings below:
    python data/import/fix_matches.py

Credentials are read from .env: TMDB_READ_ACCESS_TOKEN or TMDB_API_KEY for
suggestions and TMDB fixes, OMDB_API_KEY for IMDb fixes.
"""

import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent
sys.path[:0] = [str(SCRIPT_DIR), str(DATA_DIR / "prep")]
import get_movie_info as tmdb  # noqa: E402  (TMDB client and info.csv rows)
import get_ratings as omdb  # noqa: E402  (OMDb client and ratings.csv rows)
import initial_cleaning as cleaning  # noqa: E402  (the tmdb_suspect_match rule)


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
MOVIE_DATA_PATH = data_file("movie_data.csv")
RATINGS_PATH = data_file("ratings.csv")
INFO_PATH = data_file("info.csv")
TMDB_NOT_FOUND_PATH = data_file("tmdb_not_found.csv")
REVIEW_PATH = data_file("match_review.csv")
LOG_PATH = data_file("match_review_log.csv")  # finished rows (fixed or kept) are moved here
BACKUP_DIR = MOVIE_DATA_PATH.parent / "backups"  # a dated folder of copies is made here before files are changed
MAX_CANDIDATES = 5  # TMDB search results looked at in detail per flagged movie
SUGGESTION_YEAR_RANGE = 1  # search results released more than this many years off are ignored
MIN_SUGGESTION_SCORE = 4  # weaker best matches aren't suggested (see score_candidate)
# ------------------------------------------------------------------------------

NONE = "none"  # typed into new_imdb_id / new_tmdb_id: remove that source's data
KEEP = "keep"  # typed into use_suggestion: the current match is right
FROM_IMDB = "from imdb"  # internal: redo the TMDB match from the new IMDb id

SHOWN_COLUMNS = [  # rewritten from the current data on every run
    "row", "check", "status", "movie_name", "chart_date", "reason",
    "numbers_runtime", "omdb_runtime", "tmdb_runtime", "omdb_genre", "tmdb_title", "tmdb_year",
]
SUGGESTION_COLUMNS = [  # searched for once per movie
    "suggested_title", "suggested_year", "suggested_runtime",
    "suggested_imdb_id", "suggested_tmdb_id", "suggestion_notes",
]
YOUR_COLUMNS = ["use_suggestion", "new_imdb_id", "new_tmdb_id", "note"]
# movie_key goes last: the script needs it to find the movie, but you don't need to read it.
REVIEW_FIELDNAMES = [*SHOWN_COLUMNS, *SUGGESTION_COLUMNS, *YOUR_COLUMNS, "movie_key"]

# The check column, from most to least urgent.
CHECK_OMDB_WRONG = "use suggestion: OMDb wrong"  # TMDB is right; OMDb matched another title
CHECK_WRONG_MOVIE = "use suggestion: wrong movie"  # the suggestion fits far better than the current match
CHECK_BY_HAND = "look up by hand"  # likely wrong, and the search found nothing better
CHECK_SUGGESTION = "check suggestion"  # there is a suggestion, but it isn't clearly better
CHECK_FINE = "probably fine"  # usually just The Numbers' runtime being off
STRONG_SUGGESTION_SCORE = 6  # a suggestion needs at least this score to be marked "use suggestion"
WEAK_CURRENT_SCORE = 3  # ... and the current match at most this one
CURRENT_BY_HAND_SCORE = 1  # with no suggestion, a current match scoring this or less is "look up by hand"

OMDB_DATA_COLUMNS = [c for c in [*omdb.OMDB_COLUMNS, *omdb.OMDB_FIELD_COLUMNS] if c != "year"]

# Words in The Numbers' genre columns -> the TMDB genre word they correspond to.
GENRE_SYNONYMS = {"musical": "music", "concert": "music", "suspense": "thriller", "romantic": "romance",
                  "historical": "history", "kids": "family", "animated": "animation"}
GENRE_STOP_WORDS = {"and", "the", "of", "fiction", "contemporary", "performance"}

Key = tuple[str, str]


class FixError(Exception):
    """A fix that couldn't be applied; reported in the row's status."""


def row_key(row: dict) -> Key:
    return (row["movie_key"], row["chart_date"])


def is_true(text: str) -> bool:
    return text.strip().lower() in ("true", "t", "yes", "y", "1")


def dollars(text: str) -> int | None:
    """"$15,000,000 (worldwide box office is ...)" -> 15000000; "15000000" -> 15000000."""
    match = re.search(r"\$?(\d[\d,]*)", text or "")
    return int(match.group(1).replace(",", "")) if match else None


def minutes(text: str) -> int | None:
    value = cleaning.running_minutes(pd.Series([text or None], dtype="string")).iloc[0]
    return None if pd.isna(value) else int(value)


# ---------------------------------------------------------------------------
# The files
# ---------------------------------------------------------------------------
class Files:
    """movie_data.csv plus the import files that hold each movie's matches."""

    def __init__(self):
        if not MOVIE_DATA_PATH.exists():
            sys.exit(f"{MOVIE_DATA_PATH} not found. Run the import scripts first, or change MOVIE_DATA_PATH.")
        self.movie_fields, self.movies = tmdb.read_csv(MOVIE_DATA_PATH)
        missing = [c for c in ("movie_key", "chart_date", "movie_name", "imdb_id", "tmdb_id", "tmdb_imdb_id",
                               "tmdb_runtime", "running_time") if c not in self.movie_fields]
        if missing:
            sys.exit(f"{MOVIE_DATA_PATH.name} has no {', '.join(missing)} column(s). "
                     "Run get_ratings.py and get_movie_info.py first.")
        self.by_key = {row_key(m): m for m in self.movies}
        self.order = {key: i for i, key in enumerate(self.by_key)}
        self.ratings_fields, self.ratings = self.load(RATINGS_PATH, omdb.RATINGS_FIELDNAMES)
        self.info_fields, self.info = self.load(INFO_PATH, tmdb.INFO_FIELDNAMES)
        self.not_found_fields, self.not_found = self.load(TMDB_NOT_FOUND_PATH, tmdb.NOT_FOUND_FIELDNAMES)
        self.changed: set[Key] = set()

    @staticmethod
    def load(path: Path, default_fields: list[str]) -> tuple[list[str], dict[Key, dict]]:
        if not path.exists():
            return default_fields, {}
        fields, rows = tmdb.read_csv(path)
        for name in default_fields:  # keep the file's own column order; add anything missing at the end
            if name not in fields:
                fields.append(name)
        return fields, {row_key(row): row for row in rows}

    def match_key(self, row: dict) -> Key | None:
        """The movie_data key for a review row. If a spreadsheet changed the
        chart_date, the movie_key alone is enough when it is unique."""
        key = row_key(row)
        if key in self.by_key:
            return key
        candidates = [k for k in self.by_key if k[0] == row["movie_key"].strip()]
        return candidates[0] if len(candidates) == 1 else None

    def current_imdb_id(self, key: Key) -> str:
        return self.ratings.get(key, {}).get("imdb_id", "").strip().lower()

    def current_tmdb_id(self, key: Key) -> str:
        return str(self.info.get(key, {}).get("tmdb_id", "")).strip()  # an int in rows made by make_info_row

    def sync_movie_row(self, key: Key) -> None:
        """Copy the fixed OMDb and TMDB values into the movie_data.csv row."""
        movie = self.by_key[key]
        rating = self.ratings.get(key, {})
        for column in OMDB_DATA_COLUMNS:
            if column in movie:
                movie[column] = rating.get(column, "")
        info = self.info.get(key, {})
        for column in tmdb.INFO_COLUMNS:
            if column in movie:
                movie[column] = info.get(column, "")

    def in_order(self, rows) -> list[dict]:
        return sorted(rows, key=lambda row: self.order.get(row_key(row), len(self.order)))

    def save(self) -> None:
        """Back up, then write every file that holds a match (only if something changed)."""
        if not self.changed:
            return
        for key in self.changed:
            self.sync_movie_row(key)
        files = [
            (RATINGS_PATH, self.ratings_fields, self.in_order(self.ratings.values())),
            (INFO_PATH, self.info_fields, self.in_order(self.info.values())),
            (TMDB_NOT_FOUND_PATH, self.not_found_fields, self.in_order(self.not_found.values())),
            (MOVIE_DATA_PATH, self.movie_fields, self.movies),
        ]
        backup = BACKUP_DIR / datetime.now().strftime("fix_matches_%Y-%m-%d_%H%M%S")
        backup.mkdir(parents=True, exist_ok=True)
        for path, _, _ in files:
            if path.exists():
                shutil.copy2(path, backup / path.name)
        print(f"Backed up the files to {backup}")
        for path, fields, rows in files:
            tmdb.write_csv(path, fields, rows)
            print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# Applying fixes
# ---------------------------------------------------------------------------
class Clients:
    """OMDb and TMDB clients, made when first needed so a run that only needs
    one of them works without the other's credentials."""

    def __init__(self):
        self._omdb = self._tmdb = None

    def omdb(self) -> "omdb.OmdbClient":
        if self._omdb is None:
            key = os.getenv("OMDB_API_KEY")
            if not key:
                raise FixError("OMDB_API_KEY is not set in .env")
            self._omdb = omdb.OmdbClient(key)
        return self._omdb

    def tmdb(self) -> "tmdb.TmdbClient":
        if self._tmdb is None:
            token, key = os.getenv("TMDB_READ_ACCESS_TOKEN"), os.getenv("TMDB_API_KEY")
            if not (token or key):
                raise FixError("neither TMDB_READ_ACCESS_TOKEN nor TMDB_API_KEY is set in .env")
            self._tmdb = tmdb.TmdbClient(token, key)
        return self._tmdb


def requested(row: dict) -> tuple[str | None, str | None]:
    """(IMDb request, TMDB request) for a review row. Each is an id, NONE, or None for no change."""
    imdb_text, tmdb_text = row["new_imdb_id"].strip(), row["new_tmdb_id"].strip()
    if not imdb_text and not tmdb_text and is_true(row["use_suggestion"]):
        imdb_text, tmdb_text = row["suggested_imdb_id"].strip(), row["suggested_tmdb_id"].strip()
        if not imdb_text and not tmdb_text:
            raise FixError("use_suggestion is TRUE but there is no suggestion")

    imdb_request = None
    if imdb_text.lower() == NONE:
        imdb_request = NONE
    elif imdb_text:
        imdb_request = omdb.extract_imdb_id(imdb_text)
        if imdb_request is None:
            raise FixError(f"can't read an IMDb id from {imdb_text!r}")

    tmdb_request = None
    if tmdb_text.lower() == NONE:
        tmdb_request = NONE
    elif tmdb_text:
        tmdb_id = tmdb.extract_tmdb_id(tmdb_text)
        if tmdb_id is None:
            raise FixError(f"can't read a TMDB id from {tmdb_text!r}")
        tmdb_request = str(tmdb_id)
    return imdb_request, tmdb_request


def is_done(files: Files, key: Key, imdb_request: str | None, tmdb_request: str | None) -> bool:
    """Whether the files already hold what the row asks for."""
    if imdb_request == NONE:
        imdb_ok = not files.current_imdb_id(key)
    else:
        imdb_ok = imdb_request in (None, files.current_imdb_id(key))
    if tmdb_request == NONE:
        tmdb_ok = key not in files.info
    else:
        tmdb_ok = tmdb_request in (None, files.current_tmdb_id(key))
    return imdb_ok and tmdb_ok


def wants_change(row: dict) -> bool:
    return any(row[c].strip() for c in ("use_suggestion", "new_imdb_id", "new_tmdb_id"))


def is_keep(row: dict) -> bool:
    """use_suggestion = KEEP: the current match is right, nothing to change."""
    return row["use_suggestion"].strip().lower() == KEEP and not row["new_imdb_id"].strip() \
        and not row["new_tmdb_id"].strip()


def apply_fix(files: Files, clients: Clients, key: Key, imdb_request: str | None,
              tmdb_request: str | None) -> list[str]:
    """Change the files as the row asks; returns notes for the console. Raises FixError."""
    movie = files.by_key[key]
    notes = []

    if imdb_request == NONE and files.current_imdb_id(key):
        rating = files.ratings.setdefault(key, {"movie_key": key[0], "chart_date": key[1],
                                                "movie_name": movie["movie_name"]})
        for column in OMDB_DATA_COLUMNS:
            rating[column] = ""
        files.changed.add(key)
        notes.append("removed the OMDb data")
    elif imdb_request not in (None, NONE) and imdb_request != files.current_imdb_id(key):
        found = clients.omdb().lookup_id(imdb_request)
        if found is None:
            raise FixError(f"OMDb has no movie with IMDb id {imdb_request}")
        files.ratings[key] = {**files.ratings.get(key, {}), **omdb.make_ratings_row(movie, found)}
        files.changed.add(key)
        notes.append(f"OMDb: {imdb_request} ({found.get('Title', '?')}, {found.get('Runtime', '?')})")
        if tmdb_request is None:
            tmdb_request = FROM_IMDB

    if tmdb_request == FROM_IMDB:
        tmdb_id = clients.tmdb().find_by_imdb_id(imdb_request)
        if tmdb_id is None:
            notes.append(f"TMDB has no movie for {imdb_request}; fill in new_tmdb_id (or none) to fix TMDB")
            return notes
        tmdb_request, method = str(tmdb_id), tmdb.MATCH_IMDB
    else:
        method = tmdb.MATCH_MANUAL

    if tmdb_request == NONE and key in files.info:
        del files.info[key]
        files.not_found[key] = {"movie_key": key[0], "chart_date": key[1], "movie_name": movie["movie_name"],
                                "reason": "wrong match, removed by fix_matches.py", "tmdb_id": ""}
        files.changed.add(key)
        notes.append("removed the TMDB data")
    elif tmdb_request not in (None, NONE) and tmdb_request != files.current_tmdb_id(key):
        details = clients.tmdb().details(int(tmdb_request))
        if details is None:
            raise FixError(f"TMDB has no movie with id {tmdb_request}")
        files.info[key] = tmdb.make_info_row(movie, details, method)
        files.not_found.pop(key, None)
        files.changed.add(key)
        notes.append(f"TMDB: {tmdb_request} ({details.get('title', '?')}, {details.get('runtime') or '?'} min)")
    return notes


# ---------------------------------------------------------------------------
# Suggestions
# ---------------------------------------------------------------------------
def genre_words(*texts: str) -> set[str]:
    """"Thriller/Suspense", "Science Fiction" -> {"thriller", "science"}."""
    words = {GENRE_SYNONYMS.get(word, word) for text in texts for word in re.findall(r"[a-z]+", (text or "").lower())}
    return words - GENRE_STOP_WORDS


def score_candidate(movie: dict, details: dict) -> tuple[int, list[str]]:
    """How well a TMDB movie fits the box office row, and why.
        title    same title +3, one contains the other +1
        year     same year +2, one year off +1, further -2
        runtime  within 5 min +3, within 15 +1, more than 30 off -3
        budget   within 25% of The Numbers' budget +2
        genre    any genre in common +1
    """
    score, why = 0, []
    wanted = tmdb.comparable(movie["movie_name"])
    titles = {tmdb.comparable(details.get("title") or ""), tmdb.comparable(details.get("original_title") or "")}
    if wanted in titles:
        score += 3
        why.append("same title")
    elif any(wanted and title and (wanted in title or title in wanted) for title in titles):
        score += 1
        why.append("similar title")

    year, released = tmdb.movie_year(movie), tmdb.release_year(details)
    if year and released:
        gap = abs(year - released)
        score += 2 if gap == 0 else 1 if gap == 1 else -2
        why.append(f"released {released}")

    runtime, theirs = minutes(movie.get("running_time", "")), details.get("runtime") or None
    if runtime and theirs:
        gap = abs(runtime - theirs)
        score += 3 if gap <= 5 else 1 if gap <= 15 else -3 if gap > 30 else 0
        why.append(f"runtime {theirs} vs {runtime}")

    budget, their_budget = dollars(movie.get("production_budget", "")), details.get("budget") or None
    if budget and their_budget and 0.75 <= their_budget / budget <= 1 / 0.75:
        score += 2
        why.append("budget matches")

    ours = genre_words(movie.get("genre", ""), movie.get("subgenre", ""), movie.get("creative_type", ""))
    if "animation" in movie.get("production_method", "").lower():
        ours.add("animation")
    shared = ours & genre_words(*(g.get("name", "") for g in details.get("genres") or []))
    if shared:
        score += 1
        why.append(f"genre {', '.join(sorted(shared))}")
    return score, why


def suggest(client: "tmdb.TmdbClient", movie: dict, current_tmdb_id: str, current_imdb_id: str) -> dict:
    """Search TMDB for the movie and return the suggestion columns."""
    year = tmdb.movie_year(movie)
    found: dict[int, dict] = {}
    for title in tmdb.title_candidates(movie["movie_name"]):
        for result in client.search(title):
            released = tmdb.release_year(result)
            if year and released and abs(released - year) > SUGGESTION_YEAR_RANGE:
                continue
            found.setdefault(result["id"], result)
    wanted = tmdb.comparable(movie["movie_name"])
    ranked = sorted(found.values(), key=lambda r: (tmdb.comparable(r.get("title", "")) == wanted,
                                                   r.get("popularity", 0)), reverse=True)
    ids = [r["id"] for r in ranked[:MAX_CANDIDATES]]
    if current_tmdb_id.isdigit() and int(current_tmdb_id) not in ids:
        ids.append(int(current_tmdb_id))

    scored = []
    for tmdb_id in ids:
        details = client.get(f"/movie/{tmdb_id}", {"language": "en-US"})
        if details:
            scored.append((*score_candidate(movie, details), details))
    if not scored:
        return {"suggestion_notes": "no TMDB search results"}
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_why, best = scored[0]
    current = next((s for s, _, d in scored if str(d["id"]) == current_tmdb_id), None)
    current_text = f"current match scores {current}" if current is not None else "current match not scored"

    best_imdb = (best.get("imdb_id") or "").lower()
    if best_score < MIN_SUGGESTION_SCORE:
        return {"suggestion_notes": f"no good match found (best scores {best_score}, {current_text})"}
    if str(best["id"]) == current_tmdb_id and best_imdb in ("", current_imdb_id):
        return {"suggestion_notes": f"current match is the best TMDB result (scores {best_score})"}
    return {
        "suggested_imdb_id": best_imdb,
        "suggested_tmdb_id": str(best["id"]),
        "suggested_title": best.get("title") or "",
        "suggested_year": str(tmdb.release_year(best) or ""),
        "suggested_runtime": str(best.get("runtime") or ""),
        "suggestion_notes": f"score {best_score}: {', '.join(best_why)} ({current_text})",
    }


def note_score(notes: str, pattern: str) -> int | None:
    match = re.search(pattern, notes or "")
    return int(match.group(1)) if match else None


def check(files: Files, key: Key, row: dict) -> str:
    """How urgent a review row is (see the CHECK_ constants)."""
    notes = row["suggestion_notes"]
    if not notes.strip():
        return "not searched yet (rerun)"
    suggestion_score = note_score(notes, r"^score (-?\d+)")
    current_score = note_score(notes, r"current match scores (-?\d+)")
    if current_score is None:  # "current match is the best TMDB result (scores N)"
        current_score = note_score(notes, r"best TMDB result \(scores (-?\d+)\)")
    ids_differ = "IMDb id" in row["reason"]
    suggested_tmdb = row["suggested_tmdb_id"].strip()

    if suggested_tmdb and row["suggested_imdb_id"].strip():
        if ids_differ and suggested_tmdb == files.current_tmdb_id(key):
            return CHECK_OMDB_WRONG
        if ((suggestion_score or 0) >= STRONG_SUGGESTION_SCORE and current_score is not None
                and current_score <= WEAK_CURRENT_SCORE):
            return CHECK_WRONG_MOVIE
        return CHECK_SUGGESTION
    if ids_differ or (current_score is not None and current_score <= CURRENT_BY_HAND_SCORE):
        return CHECK_BY_HAND
    return CHECK_FINE


# ---------------------------------------------------------------------------
# The review file
# ---------------------------------------------------------------------------
def flag_reasons(files: Files) -> dict[Key, str]:
    """tmdb_suspect_match from initial_cleaning.py, worked out on the current movie_data rows."""
    df = pd.DataFrame(files.movies, columns=files.movie_fields).replace("", pd.NA).astype("string")
    reasons = cleaning.tmdb_suspect_reasons(df["imdb_id"], df["tmdb_imdb_id"], cleaning.running_minutes(df["running_time"]),
                                            cleaning.first_number(df["tmdb_runtime"]))
    return {row_key(movie): reason for movie, reason in zip(files.movies, reasons) if reason}


def shown_values(files: Files, key: Key, reason: str) -> dict:
    movie, rating, info = files.by_key[key], files.ratings.get(key, {}), files.info.get(key, {})
    runtime = minutes(movie.get("running_time", ""))
    return {
        "movie_name": movie["movie_name"],
        "chart_date": key[1],
        "movie_key": key[0],
        "reason": reason,
        "numbers_runtime": str(runtime or ""),
        "omdb_runtime": rating.get("omdb_runtime", ""),
        "tmdb_runtime": info.get("tmdb_runtime", ""),
        "omdb_genre": rating.get("omdb_genre", ""),
        "tmdb_title": info.get("tmdb_title", ""),
        "tmdb_year": info.get("tmdb_release_date", "")[:4],
    }


def no_semicolons(row: dict) -> dict:
    """Some spreadsheets split CSV cells on ";" as well as ",", which shifts every
    later cell into the wrong column, so none are written."""
    return {name: str(value).replace(";", ",") for name, value in row.items()}


def status(files: Files, key: Key, row: dict, reason: str, error: str | None) -> str:
    """to review / fixed / pending / error: ..."""
    if error:
        return f"error: {error}"
    if is_keep(row):
        return "kept"
    if not wants_change(row):
        return "to review"
    try:
        done = is_done(files, key, *requested(row))
    except FixError as problem:
        return f"error: {problem}"
    if not done:
        return "pending (rerun to apply)"
    return "fixed, still flagged" if reason else "fixed"


def read_review(files: Files) -> tuple[dict[Key, dict], list[dict]]:
    """(rows matched to a movie, rows that couldn't be matched)."""
    if not REVIEW_PATH.exists():
        return {}, []
    _, rows = tmdb.read_csv(REVIEW_PATH)
    matched, stray = {}, []
    for row in rows:
        row = {name: row.get(name, "") for name in REVIEW_FIELDNAMES}
        key = files.match_key(row)
        if key is None:
            row["status"] = f"error: not in {MOVIE_DATA_PATH.name} (was movie_key or chart_date changed?)"
            stray.append(row)
        else:
            matched[key] = row
    return matched, stray


def read_log(files: Files) -> dict[Key, dict]:
    """Rows finished on earlier runs, by movie."""
    if not LOG_PATH.exists():
        return {}
    _, rows = tmdb.read_csv(LOG_PATH)
    log = {}
    for row in rows:
        row = {name: row.get(name, "") for name in REVIEW_FIELDNAMES}
        log[files.match_key(row) or row_key(row)] = row
    return log


def main() -> int:
    load_dotenv()
    files = Files()
    review, stray = read_review(files)
    clients = Clients()
    errors: dict[Key, str] = {}
    fixed = 0

    # 1. Apply your edits.
    try:
        for key, row in review.items():
            if not wants_change(row) or is_keep(row):
                continue
            try:
                imdb_request, tmdb_request = requested(row)
                if is_done(files, key, imdb_request, tmdb_request):
                    continue
                notes = apply_fix(files, clients, key, imdb_request, tmdb_request)
                fixed += 1
                print(f"Fixed {row['movie_name']}: {'; '.join(notes)}")
            except FixError as error:
                errors[key] = str(error)
                print(f"NOT fixed {row['movie_name']}: {error}")
    except (omdb.OmdbError, tmdb.TmdbError) as error:
        print(f"\nStopped applying fixes: {error}. The fixes made so far are saved; rerun to continue.")
    finally:
        files.save()

    # 2. Rebuild the review file from the (fixed) data. Finished rows (fixed or
    #    kept) move to the log, and movies in the log aren't listed again.
    log = read_log(files)
    logged_now = 0
    reasons = flag_reasons(files)
    rows, row_keys, to_suggest = [], [], []
    for movie in files.movies:
        key = row_key(movie)
        row, reason = review.get(key), reasons.get(key, "")
        if row is None and key in log:
            continue  # reviewed on an earlier run
        has_input = row is not None and any(row[c].strip() for c in YOUR_COLUMNS)
        if not reason and not has_input:
            continue
        row = row or {name: "" for name in REVIEW_FIELDNAMES}
        row.update(shown_values(files, key, reason))
        row["status"] = status(files, key, row, reason, errors.get(key))
        if row["status"].startswith(("fixed", "kept")):
            row["check"], row["row"] = "done", ""
            log[key] = row
            logged_now += 1
            continue
        if reason and not row["suggestion_notes"].strip():
            to_suggest.append((key, row))
        rows.append(row)
        row_keys.append(key)

    # 3. Search for suggestions for newly flagged movies.
    if to_suggest:
        print(f"\nSearching TMDB for {len(to_suggest)} flagged movie(s)...")
        try:
            client = clients.tmdb()
            for key, row in to_suggest:
                row.update(suggest(client, files.by_key[key], files.current_tmdb_id(key), files.current_imdb_id(key)))
        except FixError as error:
            print(f"No suggestions: {error}")
        except tmdb.TmdbError as error:
            print(f"Stopped searching: {error}. Rerun to search for the rest.")

    for key, row in zip(row_keys, rows):
        row["check"] = check(files, key, row)
    for number, row in enumerate(rows + stray, start=2):  # row 1 is the header
        row["row"] = str(number)
    tmdb.write_csv(REVIEW_PATH, REVIEW_FIELDNAMES, [no_semicolons(r) for r in rows + stray])
    if logged_now:
        tmdb.write_csv(LOG_PATH, REVIEW_FIELDNAMES, [no_semicolons(r) for r in files.in_order(log.values())])

    statuses = pd.Series([r["status"].split(":")[0].split(",")[0] for r in rows + stray]).value_counts().to_dict()
    checks = pd.Series([r["check"] for r in rows]).value_counts().to_dict()
    print(f"\n{fixed} movie(s) fixed this run. {logged_now} finished row(s) moved to {LOG_PATH.name} "
          f"({len(log)} in total).")
    print(f"Wrote {REVIEW_PATH}: {len(rows) + len(stray)} row(s) still to review")
    if rows or stray:
        print(f"  status: {statuses}")
        print(f"  check:  {checks}")
    if errors or stray:
        print("Rows with status \"error\" need another look.")
    return 1 if errors or stray else 0


if __name__ == "__main__":
    sys.exit(main())
