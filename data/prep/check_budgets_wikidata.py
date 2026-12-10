"""Check budgets against Wikidata, which records each budget's currency.

TMDB budgets of films not originally in English are sometimes in the local
currency but read as dollars. Wikidata's budget (P2130) has a unit, so a
non-USD Wikidata budget shows what currency the number was in. Agreement is
weak confirmation only: Wikidata often has the same number as TMDB (both copy
from the same places), so the useful signal is a currency, not a second vote.

Reads FINAL_PATH (final_dataset.csv) for the movies and MOVIE_DATA_PATH
(movie_data.csv) for their budgets before inflation adjustment, and writes
REVIEW_PATH: one row per checked movie, the ones to review first. Only inputs
(budgets, names, theaters) are used, so it is safe on every movie, holdout
included (see .kiro/steering/holdout.md).

Which movies (ONLY_FOREIGN_TMDB):
    True    budgets from TMDB (The Numbers had none) for movies not originally
            in English: review_data.py's foreign_tmdb check
    False   every known budget (The Numbers and TMDB)
Median-filled budgets and budget_overrides.csv movies are skipped.

How a movie is matched and compared:
    Matching   by IMDb ID (Wikidata P345), so there is no title guessing.
    Currency   Wikidata's amount is converted to dollars with the World Bank's
               yearly average exchange rate (PA.NUS.FCRF) for the chart_date
               year, or the nearest earlier year it has. Euro-area currencies
               from before the euro (francs, marks, ...) use their fixed euro
               rate. Taiwan isn't in the World Bank data ("no exchange rate").
    Several    preferred-rank Wikidata values are used when there are any;
    values     of those, the one closest to our budget. All are listed in
               wikidata_all.

status (review = True for the ones to look at):
    currency           Wikidata's budget is in another currency and ours is 2x
                       or more off its dollar value: suggested_override is that
                       dollar value, inflation-adjusted like our budgets
    disagrees          Wikidata's budget is in dollars and ours is 2x or more off
    no exchange rate   Wikidata's currency has no rate here
    wikidata too small Wikidata's budget is under MIN_WIKIDATA_USD (bad data;
                       ignored, reviewed only if ours is big, as below)
    agrees             within 2x (note says when ours is Wikidata's local
                       currency number read as dollars, which is harmless
                       within 2x)
    no wikidata budget the movie is on Wikidata without a budget
    not on wikidata    no Wikidata item has the IMDb ID
Movies without a usable Wikidata budget are reviewed when their budget is
BIG_FOREIGN_BUDGET or more and they aren't originally in English.
if_local_currency is our number read as the local currency of the first
non-US production country, in dollars: what the budget would be if TMDB had
the local amount.

Fixes go in budget_overrides.csv (chart_date, movie_name, budget, note;
budget in inflation-adjusted dollars, blank = unknown), then rerun
make_final_dataset.py. The script prints ready-to-paste lines for the
currency rows; check each before pasting.

Usage (from the repo root), after adjusting the settings below:
    python data/prep/check_budgets_wikidata.py
"""

import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent


def data_file(name: str) -> Path:
    """data/<name>, or data/sample_data/sample_<name> when IS_SAMPLE_RUN is True."""
    return DATA_DIR / "sample_data" / f"sample_{name}" if IS_SAMPLE_RUN else DATA_DIR / name


# --- Settings: edit these before a run ---------------------------------------
IS_SAMPLE_RUN = False  # True: read and write the sample files (data/sample_data/sample_<name>) instead of the real ones
FINAL_PATH = data_file("final_dataset.csv")
MOVIE_DATA_PATH = data_file("movie_data.csv")
REVIEW_PATH = data_file("budget_wikidata_review.csv")
ONLY_FOREIGN_TMDB = True  # False: check every known budget, The Numbers' too
DISAGREE_RATIO = 2.0  # ours / Wikidata's (in dollars) at or beyond this, either way, is a disagreement
BIG_FOREIGN_BUDGET = 40_000_000  # inflation-adjusted; review a non-English movie this big when Wikidata can't confirm it
MIN_WIKIDATA_USD = 10_000  # smaller Wikidata budgets are bad data (as make_final_dataset.py's MIN_TMDB_BUDGET)
# ------------------------------------------------------------------------------

WIKIDATA_URL = "https://query.wikidata.org/sparql"
WORLD_BANK_URL = "https://api.worldbank.org/v2/country/{countries}/indicator/PA.NUS.FCRF"
HEADERS = {"User-Agent": "final-project-budget-check/0.1 (box office research; python requests)"}
BATCH_SIZE = 200  # IMDb IDs per Wikidata query
TIMEOUT_SECONDS = 90
REQUEST_DELAY = 1.0  # seconds between Wikidata queries
MAX_RETRIES = 4

# ISO 4217 code -> World Bank country code whose rate is used.
WORLD_BANK_COUNTRY = {
    "EUR": "XC", "GBP": "GB", "CNY": "CN", "HKD": "HK", "INR": "IN", "JPY": "JP", "KRW": "KR",
    "SEK": "SE", "NOK": "NO", "DKK": "DK", "ISK": "IS", "CHF": "CH", "CAD": "CA", "AUD": "AU",
    "NZD": "NZ", "BRL": "BR", "MXN": "MX", "ARS": "AR", "CLP": "CL", "COP": "CO", "PEN": "PE",
    "RUB": "RU", "UAH": "UA", "PLN": "PL", "CZK": "CZ", "HUF": "HU", "RON": "RO", "TRY": "TR",
    "ILS": "IL", "IRR": "IR", "EGP": "EG", "SAR": "SA", "AED": "AE", "ZAR": "ZA", "NGN": "NG",
    "PKR": "PK", "BDT": "BD", "LKR": "LK", "NPR": "NP", "THB": "TH", "VND": "VN", "PHP": "PH",
    "IDR": "ID", "MYR": "MY", "SGD": "SG",
}
# Pre-euro currencies: units per euro, fixed in 1999 (Greece 2001).
EURO_LEGACY = {
    "FRF": 6.55957, "DEM": 1.95583, "ITL": 1936.27, "ESP": 166.386, "NLG": 2.20371, "BEF": 40.3399,
    "ATS": 13.7603, "FIM": 5.94573, "PTE": 200.482, "IEP": 0.787564, "GRD": 340.750,
}
EURO_CASH_YEAR = 2002  # films charting before this may have pre-euro budgets
# TMDB production country name -> local currency (EURO_LEGACY entry before EURO_CASH_YEAR).
COUNTRY_CURRENCY = {
    "United Kingdom": "GBP", "China": "CNY", "Hong Kong": "HKD", "India": "INR", "Japan": "JPY",
    "South Korea": "KRW", "Sweden": "SEK", "Norway": "NOK", "Denmark": "DKK", "Iceland": "ISK",
    "Switzerland": "CHF", "Canada": "CAD", "Australia": "AUD", "New Zealand": "NZD", "Brazil": "BRL",
    "Mexico": "MXN", "Argentina": "ARS", "Chile": "CLP", "Colombia": "COP", "Peru": "PEN",
    "Russia": "RUB", "Ukraine": "UAH", "Poland": "PLN", "Czech Republic": "CZK", "Hungary": "HUF",
    "Romania": "RON", "Turkey": "TRY", "Israel": "ILS", "Iran": "IRR", "Egypt": "EGP",
    "Saudi Arabia": "SAR", "United Arab Emirates": "AED", "South Africa": "ZAR", "Nigeria": "NGN",
    "Pakistan": "PKR", "Bangladesh": "BDT", "Sri Lanka": "LKR", "Nepal": "NPR", "Thailand": "THB",
    "Vietnam": "VND", "Philippines": "PHP", "Indonesia": "IDR", "Malaysia": "MYR", "Singapore": "SGD",
    "France": "EUR", "Germany": "EUR", "Italy": "EUR", "Spain": "EUR", "Netherlands": "EUR",
    "Belgium": "EUR", "Austria": "EUR", "Finland": "EUR", "Portugal": "EUR", "Ireland": "EUR",
    "Greece": "EUR", "Luxembourg": "EUR",
}
PRE_EURO = {
    "France": "FRF", "Germany": "DEM", "Italy": "ITL", "Spain": "ESP", "Netherlands": "NLG",
    "Belgium": "BEF", "Austria": "ATS", "Finland": "FIM", "Portugal": "PTE", "Ireland": "IEP",
    "Greece": "GRD",
}
USD = "USD"
REVIEW_STATUSES = {"currency", "disagrees", "no exchange rate"}


def first_number(series: pd.Series) -> pd.Series:
    """The first number in each cell, ignoring "$" and thousands commas (as initial_cleaning.py)."""
    text = series.astype("string").str.replace(r"(?<=\d),(?=\d)", "", regex=True)
    return pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")


def items(cell) -> list:
    try:
        value = json.loads(cell) if isinstance(cell, str) else []
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def money(amount: float) -> str:
    return "" if amount is None or pd.isna(amount) else f"${amount / 1e6:,.1f}M"


def get(session: requests.Session, url: str, params: dict) -> dict:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(url, params=params, headers=HEADERS, timeout=TIMEOUT_SECONDS)
            if response.status_code == 429 or response.status_code >= 500:
                wait = int(response.headers.get("Retry-After", 0) or 0) or 5 * attempt
                print(f"  {response.status_code} from {url}, waiting {wait}s")
                time.sleep(min(wait, 120))
                continue
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout) as error:
            print(f"  {type(error).__name__} from {url}, retrying")
            time.sleep(5 * attempt)
    sys.exit(f"{url} failed {MAX_RETRIES} times. Rerun later.")


# --- Wikidata -----------------------------------------------------------------

QUERY = """
SELECT ?imdb ?film ?amount ?code ?currencyLabel ?rank WHERE {
  VALUES ?imdb { %s }
  ?film wdt:P345 ?imdb .
  OPTIONAL {
    ?film p:P2130 ?statement .
    ?statement wikibase:rank ?rank .
    FILTER(?rank != wikibase:DeprecatedRank)
    ?statement psv:P2130 ?value .
    ?value wikibase:quantityAmount ?amount ; wikibase:quantityUnit ?currency .
    OPTIONAL { ?currency wdt:P498 ?code . }
  }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""


def wikidata_budgets(imdb_ids: list[str]) -> tuple[set[str], dict[str, list[dict]]]:
    """(IMDb IDs on Wikidata, IMDb ID -> its budget values)."""
    session = requests.Session()
    found: set[str] = set()
    budgets: dict[str, list[dict]] = {}
    batches = [imdb_ids[i:i + BATCH_SIZE] for i in range(0, len(imdb_ids), BATCH_SIZE)]
    for number, batch in enumerate(batches, 1):
        print(f"Wikidata query {number}/{len(batches)} ({len(batch)} IMDb IDs)")
        values = " ".join(f'"{imdb_id}"' for imdb_id in batch)
        data = get(session, WIKIDATA_URL, {"query": QUERY % values, "format": "json"})
        for row in data["results"]["bindings"]:
            imdb_id = row["imdb"]["value"]
            found.add(imdb_id)
            if "amount" not in row:
                continue
            value = {
                "amount": float(row["amount"]["value"]),
                "code": row.get("code", {}).get("value", ""),
                "currency": row.get("currencyLabel", {}).get("value", ""),
                "preferred": row["rank"]["value"].endswith("PreferredRank"),
                "url": row["film"]["value"],
            }
            if value not in budgets.setdefault(imdb_id, []):
                budgets[imdb_id].append(value)
        time.sleep(REQUEST_DELAY)
    return found, budgets


# --- Exchange rates -------------------------------------------------------------

class Rates:
    """Local currency units per US dollar, yearly averages from the World Bank."""

    def __init__(self, first_year: int, last_year: int):
        countries = sorted(set(WORLD_BANK_COUNTRY.values()))
        url = WORLD_BANK_URL.format(countries=";".join(countries))
        print(f"World Bank exchange rates {first_year}-{last_year} ({len(countries)} countries)")
        data = get(requests.Session(), url, {"date": f"{first_year}:{last_year}", "format": "json",
                                             "per_page": 20000})
        self.by_country: dict[str, dict[int, float]] = {}
        for row in data[1] if len(data) > 1 and data[1] else []:
            if row["value"]:
                code = row["country"]["id"]
                self.by_country.setdefault(code, {})[int(row["date"])] = float(row["value"])

    def per_usd(self, code: str, year: int) -> tuple[float | None, int | None]:
        """(units of code per dollar, the year of the rate used), or (None, None)."""
        if code == USD:
            return 1.0, year
        if code in EURO_LEGACY:
            euro, used = self.per_usd("EUR", year)
            return (euro * EURO_LEGACY[code], used) if euro else (None, None)
        years = self.by_country.get(WORLD_BANK_COUNTRY.get(code, ""), {})
        if not years:
            return None, None
        earlier = [y for y in years if y <= year]
        used = max(earlier) if earlier else min(years)
        return years[used], used


def local_currency(countries_cell, year: int) -> str | None:
    for country in items(countries_cell):
        if country == "United States":
            continue
        if year < EURO_CASH_YEAR and country in PRE_EURO:
            return PRE_EURO[country]
        return COUNTRY_CURRENCY.get(country)
    return None


# --- Checks ---------------------------------------------------------------------

def load() -> pd.DataFrame:
    for path in (FINAL_PATH, MOVIE_DATA_PATH):
        if not path.exists():
            sys.exit(f"{path} not found. Run the pipeline up to make_final_dataset.py first (README.md).")
    df = pd.read_csv(FINAL_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw = pd.read_csv(MOVIE_DATA_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                      usecols=["movie_key", "chart_date", "production_budget", "tmdb_budget"])
    raw = raw.drop_duplicates(["movie_key", "chart_date"])
    df = df.merge(raw, how="left", on=["movie_key", "chart_date"])
    df["our_budget"] = first_number(df["production_budget"]).where(
        df["budget_source"] == "the-numbers", first_number(df["tmdb_budget"]))
    df["our_adjusted_budget"] = pd.to_numeric(df["inflation_adjusted_production_budget"], errors="coerce")
    df["year"] = df["chart_date"].str[:4].astype(int)

    known = df["budget_missing"].str.lower().ne("true") & df["budget_source"].isin(["the-numbers", "tmdb"])
    if ONLY_FOREIGN_TMDB:
        known &= (df["budget_source"] == "tmdb") & (df["tmdb_original_language"] != "en")
    checked = df[known & df["our_budget"].gt(0)].copy()
    print(f"Read {FINAL_PATH}: {len(df):,} movies, {len(checked):,} budgets to check "
          f"({'foreign TMDB only' if ONLY_FOREIGN_TMDB else 'every known budget'})")
    return checked


def check(movie: pd.Series, found: set[str], budgets: dict[str, list[dict]], rates: Rates) -> dict:
    ours, adjusted, year = movie["our_budget"], movie["our_adjusted_budget"], movie["year"]
    factor = adjusted / ours  # the inflation factor make_final_dataset.py's budget carries
    out = {"status": "", "wikidata_budget": None, "wikidata_currency": "", "wikidata_usd": None,
           "rate_year": None, "ratio": None, "suggested_override": None, "wikidata_all": "",
           "wikidata_url": "", "note": ""}

    local = local_currency(movie["countries"], year)
    if local and local != USD:
        rate, _ = rates.per_usd(local, year)
        out["if_local_currency"] = f"{local}: {money(adjusted / rate)}" if rate else f"{local}: no rate"
    else:
        out["if_local_currency"] = ""

    imdb_id = movie["imdb_id"]
    values = budgets.get(imdb_id, [])
    if not values:
        out["status"] = "no wikidata budget" if imdb_id in found else "not on wikidata"
        return out
    out["wikidata_url"] = values[0]["url"]
    out["wikidata_all"] = "; ".join(f"{v['amount']:,.0f} {v['code'] or v['currency']}" for v in values)
    preferred = [v for v in values if v["preferred"]] or values
    for value in preferred:
        value["rate"], value["rate_year"] = rates.per_usd(value["code"], year) if value["code"] else (None, None)
        value["usd"] = value["amount"] / value["rate"] if value["rate"] else None
    convertible = [v for v in preferred if v["usd"]]
    if not convertible:
        value = preferred[0]
        out.update(status="no exchange rate", wikidata_budget=value["amount"],
                   wikidata_currency=value["code"] or value["currency"])
        return out
    value = min(convertible, key=lambda v: abs(math.log(ours / v["usd"])) if v["usd"] > 0 else math.inf)
    ratio = ours / value["usd"] if value["usd"] > 0 else math.inf
    out.update(wikidata_budget=value["amount"], wikidata_currency=value["code"], wikidata_usd=round(value["usd"]),
               rate_year=value["rate_year"], ratio=round(ratio, 2))
    same_number = abs(ours - value["amount"]) <= 0.01 * value["amount"]
    if value["usd"] < MIN_WIKIDATA_USD:
        out["status"] = "wikidata too small"
    elif 1 / DISAGREE_RATIO < ratio < DISAGREE_RATIO:
        out["status"] = "agrees"
        if value["code"] != USD and same_number:
            out["note"] = f"ours is Wikidata's {value['code']} amount read as dollars (within {DISAGREE_RATIO:g}x)"
    elif value["code"] != USD:
        out["status"] = "currency"
        out["suggested_override"] = round(value["usd"] * factor)
        out["note"] = (f"ours is Wikidata's {value['code']} amount read as dollars" if same_number
                       else f"Wikidata: {value['amount']:,.0f} {value['code']} = {money(value['usd'])}")
    else:
        out["status"] = "disagrees"
    if value["rate_year"] is not None and value["rate_year"] != year:
        out["note"] = "; ".join(filter(None, [out["note"], f"{year} rate not out yet, used {value['rate_year']}"]))
    return out


def main() -> int:
    movies = load()
    if movies.empty:
        print("Nothing to check.")
        return 0
    imdb_ids = sorted({i for i in movies["imdb_id"] if re.fullmatch(r"tt\d+", i)})
    found, budgets = wikidata_budgets(imdb_ids)
    rates = Rates(int(movies["year"].min()) - 1, int(movies["year"].max()))

    results = pd.DataFrame([check(movie, found, budgets, rates) for _, movie in movies.iterrows()],
                           index=movies.index)
    out = movies[["chart_date", "movie_name", "tmdb_original_title", "tmdb_original_language", "countries",
                  "opening_theaters", "budget_source", "our_budget", "our_adjusted_budget"]].join(results)
    out = out.join(movies[["imdb_id", "tmdb_id"]])
    no_confirmation = out["status"].isin(["no wikidata budget", "not on wikidata", "wikidata too small"])
    big_foreign = (out["our_adjusted_budget"] >= BIG_FOREIGN_BUDGET) & (out["tmdb_original_language"] != "en")
    out.insert(0, "review", out["status"].isin(REVIEW_STATUSES) | (no_confirmation & big_foreign))
    order = {"currency": 0, "disagrees": 1, "no exchange rate": 2}
    out = out.assign(_order=out["status"].map(order).fillna(9)).sort_values(
        ["review", "_order", "our_adjusted_budget"], ascending=[False, True, False]).drop(columns="_order")
    for column in ["our_budget", "our_adjusted_budget", "wikidata_budget", "wikidata_usd", "suggested_override",
                   "rate_year"]:
        out[column] = pd.to_numeric(out[column], errors="coerce").round().astype("Int64")
    out.to_csv(REVIEW_PATH, index=False, encoding="utf-8")

    print(f"\nStatus of {len(out):,} budgets:")
    print(out["status"].value_counts().to_string())
    review = out[out["review"]]
    print(f"\nTo review ({len(review):,}):")
    for _, row in review.iterrows():
        wikidata = (f"Wikidata {row['wikidata_budget']:,} {row['wikidata_currency']}"
                    if pd.notna(row["wikidata_budget"]) else row["status"])
        local = f"; as {row['if_local_currency']}" if row["if_local_currency"] else ""
        print(f"  {row['chart_date']}  {row['movie_name']}  ours {money(row['our_adjusted_budget'])}  "
              f"[{row['status']}] {wikidata}{local}  ({row['tmdb_original_language']}; "
              f"{row['opening_theaters']} theaters)")
    currency = out[out["status"] == "currency"]
    if not currency.empty:
        print("\nbudget_overrides.csv lines for the currency rows (check each before pasting):")
        writer = csv.writer(sys.stdout, lineterminator="\n")
        for _, row in currency.iterrows():
            note = (f"TMDB budget {row['our_budget']} read as dollars; Wikidata has "
                    f"{row['wikidata_budget']} {row['wikidata_currency']}")
            writer.writerow([row["chart_date"], row["movie_name"], row["suggested_override"], note])
    print(f"\nWrote every checked budget to {REVIEW_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
