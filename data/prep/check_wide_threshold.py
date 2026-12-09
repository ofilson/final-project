"""Show how the wide-weekend theater cutoff changes the booking weekends.

make_wide_weekends.py books a movie on the first weekend, within WINDOW_WEEKS weeks
of its first chart weekend, with at least WIDE_THEATERS theaters. This script runs
that rule again with each cutoff in THRESHOLDS and prints one row for each:
    opened at or above it   movies whose first weekend already has that many theaters
    booked later            movies moved to a later weekend
    left small              movies that stay on a first weekend of under SMALL_FIRST_THEATERS
                            theaters although a weekend BIGGER_FACTOR times bigger followed
                            within the window: expansions to a few hundred theaters that a
                            cutoff of 600 does not see
    pending                 movies that may still expand (booking date not final)
It reads the same files as make_wide_weekends.py and writes nothing. To check the
sample files, set IS_SAMPLE_RUN = True here.

Usage (from the repo root):
    python data/prep/check_wide_threshold.py
"""

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_wide_weekends as m  # noqa: E402
from chart_keys import load_overrides, load_weekend_keys, resolve_key  # noqa: E402

# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read the sample files (data/sample_data/sample_<name>) instead of the real ones
THRESHOLDS = (600, 500, 400, 300, 200, 100)
SMALL_FIRST_THEATERS = 100
BIGGER_FACTOR = 5
# ------------------------------------------------------------------------------


def main() -> None:
    if IS_SAMPLE_RUN:
        m.IS_SAMPLE_RUN = True
        m.MOVIE_DATA_PATH, m.CHARTS_PATH = m.data_file("movie_data.csv"), m.data_file("weekend_charts.csv")
    movies = m.load_movies(m.MOVIE_DATA_PATH)
    charts, latest = m.load_charts(m.CHARTS_PATH)
    keys, overrides = load_weekend_keys(m.CHARTS_PATH), load_overrides()

    def weekends_for(movie: dict) -> dict:
        found = charts.get(movie["movie_key"], {})
        if date.fromisoformat(movie["chart_date"]) not in found:
            found = charts.get(resolve_key(movie["movie_key"], movie["chart_date"], keys, overrides) or "", {})
        return found

    movie_weekends = [(movie, weekends_for(movie)) for movie in movies]
    window_days = 7 * m.WINDOW_WEEKS
    print(f"{len(movies):,} movies; window {m.WINDOW_WEEKS} weeks. 'Left small' = first weekend under "
          f"{SMALL_FIRST_THEATERS} theaters, booked there, but a weekend {BIGGER_FACTOR}x bigger followed in the window.\n")
    print("cutoff | opened at or above it | booked later | left small | pending")
    for threshold in THRESHOLDS:
        m.WIDE_THEATERS = threshold
        rows = [m.analyze(movie, weekends, [], latest) for movie, weekends in movie_weekends]
        opened_wide = sum((r["first_theaters"] or 0) >= threshold for r in rows)
        later = sum(r["booking_date"].isoformat() != r["chart_date"] for r in rows)
        left_small = sum(
            r["booking_rule"] == "first_weekend" and not r["pending"]
            and 0 < (r["first_theaters"] or 0) < SMALL_FIRST_THEATERS and (r["first_gross"] or 0) > 0
            and r["biggest_weekend_date"] is not None
            and 0 <= (r["biggest_weekend_date"] - date.fromisoformat(r["chart_date"])).days <= window_days
            and (r["biggest_weekend_gross"] or 0) >= BIGGER_FACTOR * r["first_gross"]
            for r in rows)
        print(f"{threshold:>6} | {opened_wide:>21,} | {later:>12,} | {left_small:>10,} | {sum(r['pending'] for r in rows):>7,}")


if __name__ == "__main__":
    main()
