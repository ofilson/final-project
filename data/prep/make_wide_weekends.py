"""Find each movie's wide weekend and booking weekend, from the weekend charts.

Reads MOVIE_DATA_PATH (the movies, one row per movie_key + chart_date, made by
get_ratings.py), CHARTS_PATH (every movie on every weekend chart, made by
get_weekend_charts.py) and RELEASE_INFO_PATH (each movie's Domestic Releases
lines, made by get_release_info.py), and writes OUTPUT_PATH, one row per movie.
The input files are never modified, and OUTPUT_PATH is rebuilt on every run.

chart_date stays the key: it is the weekend the movie first appeared on a chart.
A movie that opens in a few theaters and expands later has a later "wide weekend",
and that is the weekend a theater books it, so it is the booking_date.

Wide weekend (two ways, both computed; WIDE_RULE says which one sets booking_date):
    theaters   the first weekend, from chart_date to WINDOW_WEEKS weeks later, with
               at least WIDE_THEATERS theaters. This is what booking_date uses.
    label      the first release line typed "Wide" or "Expands Wide" (WIDE_TYPES)
               within WINDOW_WEEKS weeks either side of chart_date, moved to the
               weekend it falls in (see "Release lines").
    Neither rule looks past the window, so a later re-release or Oscar-bump
    expansion isn't mistaken for the opening. A movie with no wide weekend in the
    window keeps its first weekend (booking_rule says which rule was used).

Release lines:
    "November 27th, 2013 (Expands Wide) by Walt Disney" is a date, a type and a
    distributor (optional). The date is moved to the chart weekend it belongs to:
    the first Friday on or after the date minus 2 days, so Sunday 3/17/24 is the
    weekend of 3/15/24 and Wednesday 11/27/13 is the weekend of 11/29/13.

Chart keys: The Numbers changed some movie addresses after box_office.csv was
made ("Frequency" is now "Frequency-(2000)"), so a movie_key can differ from the
key its rows have in weekend_charts.csv. When a movie isn't on the chart as it
is, it is matched to the chart key with the same title part on that weekend
(data/prep/chart_keys.py; key_overrides.csv covers the few that can't be matched
that way), and chart_key says which key was used. movie_key
stays as it is.

Columns:
    movie_key, chart_date    as in the input
    chart_key                the movie's key in weekend_charts.csv (blank if there isn't one)
    first_theaters           theaters on chart_date's weekend (blank if the movie isn't
    first_gross              on that chart: see on_chart), and its gross
    theaters_wide_date       the wide weekend by each rule (blank if none in the window)
    label_wide_date
    rules_agree              both rules give the same weekend (a movie with no wide
                             weekend counts as its first weekend); blank without release lines
    booking_date             the weekend to book, by WIDE_RULE, else chart_date
    booking_rule             "theaters", "label" or "first_weekend"
    wide_theaters            theaters and gross on booking_date (blank if the movie
    wide_gross               isn't on that weekend's chart)
    biggest_weekend_date     the biggest weekend over the movie's whole chart history,
    biggest_weekend_gross    which is how The Numbers works out legs
    opened_limited           the movie opened before booking_date: chart_date, or an earlier
                             "Limited", "Wide" or "Expands Wide" release line in the window,
                             is before it. Known before booking, so not a leak.
    distributor              the distributor of the release line for booking_date
    pending                  opened in under WIDE_THEATERS theaters, no wide weekend yet,
                             and it is under WINDOW_WEEKS weeks since: it may still expand,
                             so booking_date isn't final
    has_release_info         the movie has release lines
    on_chart                 the movie is on the chart for chart_date

The report printed at the end shows how many movies fall in each case, where
the two rules disagree, the release types seen, lines that couldn't be read, and a
check that the charts give The Numbers' own legs (domestic total / biggest weekend).

Usage (from the repo root), after adjusting the settings below:
    python data/prep/make_wide_weekends.py
"""

import csv
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chart_keys import load_overrides, load_weekend_keys, resolve_key  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
MOVIE_DATA_PATH = data_file("movie_data.csv")
CHARTS_PATH = data_file("weekend_charts.csv")
RELEASE_INFO_PATH = data_file("release_info.csv")
OUTPUT_PATH = data_file("wide_weekends.csv")
WIDE_RULE = "theaters"  # "theaters" or "label": which wide weekend sets booking_date
# Theaters a weekend needs to count as "wide": when a regular cinema could book the movie. 200 rather than
# the industry's 600 because 600 leaves many expansions on a tiny first weekend (377 movies, against 177 at
# 200); lower than 200 moves many more movies (data/prep/check_wide_threshold.py shows the trade-off).
WIDE_THEATERS = 200
WINDOW_WEEKS = 12  # how far from the first weekend a wide weekend can be
# ------------------------------------------------------------------------------

WIDE_TYPES = {"wide", "expands wide"}  # release types (lower case) that mean a wide release
OPENING_TYPES = WIDE_TYPES | {"limited"}  # types that count as a movie's opening
MAX_EXAMPLES = 12  # examples shown for each problem in the report
LEGS_TOLERANCE = 0.05  # legs from the charts may differ this much from The Numbers' legs

FIELDNAMES = [
    "movie_key",
    "chart_date",
    "chart_key",
    "first_theaters",
    "first_gross",
    "theaters_wide_date",
    "label_wide_date",
    "rules_agree",
    "booking_date",
    "booking_rule",
    "wide_theaters",
    "wide_gross",
    "biggest_weekend_date",
    "biggest_weekend_gross",
    "opened_limited",
    "distributor",
    "pending",
    "has_release_info",
    "on_chart",
]

RELEASE_LINE = re.compile(
    r"^(?P<month>[A-Za-z]+) (?P<day>\d{1,2})(?:st|nd|rd|th), (?P<year>\d{4}) \((?P<type>[^)]*)\)(?P<rest>.*)$"
)


def to_int(text: str) -> int | None:
    """"$11,214,503" or "2,979" -> the number; "" or "-" -> None."""
    digits = re.sub(r"\D", "", text or "")
    return int(digits) if digits else None


def chart_weekend(released: date) -> date:
    """The weekend chart (its Friday) a release date belongs to."""
    shifted = released - timedelta(days=2)
    return shifted + timedelta(days=(4 - shifted.weekday()) % 7)


def parse_release_lines(text: str) -> tuple[list[dict], list[str]]:
    """Read the lines saved by get_release_info.py.

    Returns (entries, lines that couldn't be read). Each entry has the date, the
    chart weekend it belongs to, the type (lower case) and the distributor ("" if none).
    """
    entries, unparsed = [], []
    for part in text.split(" | "):
        line = " ".join(part.split())
        if not line:
            continue
        match = RELEASE_LINE.match(line)
        released = None
        if match:
            try:
                released = datetime.strptime(f"{match['month']} {match['day']} {match['year']}", "%B %d %Y").date()
            except ValueError:
                pass
        if released is None:
            unparsed.append(line)
            continue
        rest = match["rest"].strip()
        distributor = ""
        if rest.startswith("by "):
            # "by GKIDS, released as ..." and "by GKIDS (note)" both end the name early
            distributor = re.split(r", released as | \(", rest[3:], maxsplit=1)[0].strip()
        entries.append({
            "date": released,
            "weekend": chart_weekend(released),
            "type": match["type"].strip().lower(),
            "distributor": distributor,
        })
    return entries, unparsed


def load_movies(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"{path} not found. Run get_ratings.py first, or change MOVIE_DATA_PATH.")
    with path.open(newline="", encoding="utf-8") as f:
        return [{"movie_key": r["movie_key"], "chart_date": r["chart_date"][:10], "movie_name": r.get("movie_name", ""),
                 "legs": r.get("legs", "")} for r in csv.DictReader(f)]


def load_charts(path: Path) -> tuple[dict[str, dict[date, tuple]], date]:
    """movie_key -> {weekend: (theaters, gross, total_gross)}, and the newest weekend in the file."""
    if not path.exists():
        sys.exit(f"{path} not found. Run get_weekend_charts.py first, or change CHARTS_PATH.")
    charts: dict[str, dict[date, tuple]] = defaultdict(dict)
    latest = date.min
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            weekend = date.fromisoformat(row["chart_date"])
            latest = max(latest, weekend)
            charts[row["movie_key"]].setdefault(
                weekend, (to_int(row["theaters"]), to_int(row["gross"]), to_int(row["total_gross"])))
    return charts, latest


def load_release_info(path: Path) -> dict[tuple[str, str], str]:
    """(movie_key, chart_date) -> the saved release lines."""
    if not path.exists():
        print(f"WARNING: {path} not found. The label rule, distributor and opened_limited will be blank. "
              "Run get_release_info.py to fill them in.")
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["movie_key"], r["chart_date"][:10]): r["domestic_releases"] for r in csv.DictReader(f)}


def pick_distributor(entries: list[dict], booking: date) -> str:
    """The distributor on the release line for the booking weekend, else the earliest opening line."""
    named = [e for e in entries if e["type"] in OPENING_TYPES and e["distributor"]]
    named.sort(key=lambda e: (e["weekend"] != booking, e["type"] not in WIDE_TYPES, e["weekend"]))
    return named[0]["distributor"] if named else ""


def analyze(movie: dict, weekends: dict[date, tuple], entries: list[dict], latest_chart: date) -> dict:
    """One output row for a movie."""
    first = date.fromisoformat(movie["chart_date"])
    window = timedelta(weeks=WINDOW_WEEKS)
    first_row = weekends.get(first)
    first_theaters, first_gross = (first_row[0], first_row[1]) if first_row else (None, None)

    theaters_wide = next((w for w in sorted(weekends)
                          if first <= w <= first + window and (weekends[w][0] or 0) >= WIDE_THEATERS), None)

    entries_in = [e for e in entries if first - window <= e["weekend"] <= first + window]
    label_weekends = sorted(e["weekend"] for e in entries_in if e["type"] in WIDE_TYPES)
    label_wide = max(label_weekends[0], first) if label_weekends else None
    has_release_info = bool(entries)
    rules_agree = (theaters_wide or first) == (label_wide or first) if has_release_info else None

    chosen = theaters_wide if WIDE_RULE == "theaters" else label_wide
    booking, booking_rule = (chosen, WIDE_RULE) if chosen else (first, "first_weekend")
    booking_row = weekends.get(booking)

    gross_rows = [(g, w) for w, (_, g, _) in weekends.items() if g is not None]
    biggest = max(gross_rows, key=lambda gw: (gw[0], -gw[1].toordinal())) if gross_rows else None

    earliest = min([first] + [e["weekend"] for e in entries_in if e["type"] in OPENING_TYPES])
    pending = (theaters_wide is None and first_theaters is not None and first_theaters < WIDE_THEATERS
               and (latest_chart - first) < window)

    return {
        "movie_key": movie["movie_key"],
        "chart_date": movie["chart_date"],
        "first_theaters": first_theaters,
        "first_gross": first_gross,
        "theaters_wide_date": theaters_wide,
        "label_wide_date": label_wide,
        "rules_agree": rules_agree,
        "booking_date": booking,
        "booking_rule": booking_rule,
        "wide_theaters": booking_row[0] if booking_row else None,
        "wide_gross": booking_row[1] if booking_row else None,
        "biggest_weekend_date": biggest[1] if biggest else None,
        "biggest_weekend_gross": biggest[0] if biggest else None,
        "opened_limited": booking > earliest,
        "distributor": pick_distributor(entries_in, booking),
        "pending": pending,
        "has_release_info": has_release_info,
        "on_chart": first_row is not None,
    }


def legs_from_charts(weekends: dict[date, tuple], biggest_gross: int | None) -> float | None:
    """Domestic total / biggest weekend, the way The Numbers works out legs."""
    totals = [t for _, _, t in weekends.values() if t is not None]
    return max(totals) / biggest_gross if totals and biggest_gross else None


def main() -> None:
    movies = load_movies(MOVIE_DATA_PATH)
    charts, latest = load_charts(CHARTS_PATH)
    weekend_keys = load_weekend_keys(CHARTS_PATH)
    key_overrides = load_overrides()
    release_info = load_release_info(RELEASE_INFO_PATH)

    rows, unparsed, type_counts = [], [], Counter()
    legs_high, legs_low = [], []  # (movie, legs on the page, legs from the charts), above or below the page's
    legs_checked = 0
    for movie in movies:
        entries, bad_lines = parse_release_lines(release_info.get((movie["movie_key"], movie["chart_date"]), ""))
        unparsed += [(movie["movie_key"], line) for line in bad_lines]
        type_counts.update(e["type"] for e in entries)
        chart_key = movie["movie_key"]
        weekends = charts.get(chart_key, {})
        if date.fromisoformat(movie["chart_date"]) not in weekends:
            # not on the chart as it is: use the key the chart has for this movie, if there is one
            chart_key = resolve_key(movie["movie_key"], movie["chart_date"], weekend_keys, key_overrides) or ""
            weekends = charts.get(chart_key, {})
        row = analyze(movie, weekends, entries, latest)
        row["chart_key"] = chart_key
        rows.append(row)

        page_legs = re.match(r"\s*([\d.]+)", movie["legs"])
        chart_legs = legs_from_charts(weekends, row["biggest_weekend_gross"])
        if page_legs and chart_legs:
            legs_checked += 1
            difference = chart_legs / float(page_legs.group(1)) - 1
            if abs(difference) > LEGS_TOLERANCE:
                (legs_high if difference > 0 else legs_low).append(
                    (movie["movie_key"], float(page_legs.group(1)), round(chart_legs, 2)))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    report(rows, latest, type_counts, unparsed, legs_high, legs_low, legs_checked)


def show(items: list[tuple], template: str) -> None:
    """Print the first MAX_EXAMPLES items, each filled into the template."""
    for item in items[:MAX_EXAMPLES]:
        print("    " + template.format(*item))
    if len(items) > MAX_EXAMPLES:
        print(f"    ... and {len(items) - MAX_EXAMPLES:,} more")


def report(rows, latest, type_counts, unparsed, legs_high, legs_low, legs_checked) -> None:
    total = len(rows)
    with_info = [r for r in rows if r["has_release_info"]]
    print(f"Read {total:,} movies; the charts run to {latest}; {len(with_info):,} movies have release lines.")
    print(f"Wrote {OUTPUT_PATH}")
    print(f"\nBooking weekend (rule: {WIDE_RULE}, {WIDE_THEATERS}+ theaters within {WINDOW_WEEKS} weeks of the first weekend):")
    later = [r for r in rows if r["booking_date"] != date.fromisoformat(r["chart_date"])]
    print(f"  first weekend        {total - len(later):,}")
    print(f"  later wide weekend   {len(later):,}")
    print(f"  opened_limited       {sum(r['opened_limited'] for r in rows):,}")
    print(f"  pending (may still expand, booking_date not final)  {sum(r['pending'] for r in rows):,}")

    renamed = [(r["movie_key"], r["chart_key"]) for r in rows if r["chart_key"] and r["chart_key"] != r["movie_key"]]
    print(f"\nMovies whose key on the charts differs from movie_key (matched by title part): {len(renamed):,}")
    show(renamed, "{}  ->  {}")
    missing = [(r["movie_key"], r["chart_date"]) for r in rows if not r["on_chart"]]
    print(f"\nMovies not on the chart for their chart_date, even after matching: {len(missing):,}")
    show(missing, "{} {}")

    if with_info:
        disagree = [r for r in with_info if not r["rules_agree"]]
        print(f"\nTheaters rule vs label rule, on movies with release lines: "
              f"{len(with_info) - len(disagree):,} agree, {len(disagree):,} differ")
        show([(r["movie_key"], r["chart_date"], r["theaters_wide_date"] or "-", r["label_wide_date"] or "-",
               r["first_theaters"]) for r in disagree],
             "{}  first {}  theaters-wide {}  label-wide {}  (first weekend theaters: {})")
        print("\nRelease types seen (" + ", ".join(sorted(WIDE_TYPES)) + " count as wide):")
        for kind, count in type_counts.most_common(15):
            print(f"  {kind:20} {count:,}")
        print(f"\nRelease lines that could not be read: {len(unparsed):,}")
        show(unparsed, "{}: {}")

    print(f"\nLegs check: the charts' domestic total / biggest weekend vs The Numbers' legs, "
          f"{legs_checked:,} movies compared (more than {LEGS_TOLERANCE:.0%} apart counts as different)")
    print(f"  Charts' legs lower in {len(legs_low):,}. Expected for small films: the page's total also counts "
          "money earned after the movie's last charted weekend.")
    print(f"  Charts' legs higher in {len(legs_high):,}. These need a look: the biggest weekend or the chart rows may be wrong.")
    show(legs_high, "{}  page legs {}  from charts {}")


if __name__ == "__main__":
    main()
