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
               year, or the nearest earlier year it has, one request per
               country (a long multi-country request sometimes gets a 400).
               Euro-area currencies from before the euro (francs, marks, ...)
               use their fixed euro rate. Taiwan isn't in the World Bank data
               ("no exchange rate").
    Several    preferred-rank Wikidata values are used when there are any;
    values     of those, the one closest to our budget. All are listed in
               wikidata_all.

status:
    currency           Wikidata's budget is in another currency and ours is 2x
                       or more off its dollar value: suggested_override is that
                       dollar value (the year's dollars, not adjusted). The
                       note says whether TMDB has the local number as dollars,
                       or is too high or too low.
    wikidata too big   as currency, but Wikidata's dollar value is above every
                       non-English The Numbers budget (likely a typo, e.g. extra
                       zeros): no suggestion
    disagrees          Wikidata's budget is in dollars and ours is 2x or more off
    no exchange rate   Wikidata's currency has no rate here (Taiwan, or a
                       World Bank request that failed; rerun to fill it in)
    wikidata too small Wikidata's budget is under MIN_WIKIDATA_USD (bad data;
                       ignored, so the suspect checks below decide)
    agrees             within 2x (note says when ours is Wikidata's local
                       currency number read as dollars, which is harmless
                       within 2x)
    no wikidata budget the movie is on Wikidata without a budget
    not on wikidata    no Wikidata item has the IMDb ID

suspect: a foreign TMDB budget that Wikidata doesn't give in another currency
(no Wikidata budget, or one in dollars, which may be copied from TMDB) is
checked for size, from inputs only:
    big for <language> films   above the LANGUAGE_PERCENTILE point of The
                               Numbers' budgets (in dollars) for movies in the
                               same original language; languages with fewer
                               than MIN_LANGUAGE_MOVIES use all non-English ones
    big for a N-theater        NARROW_BUDGET or more, opening in fewer than
    opening                    NARROW_THEATERS theaters
The limits per language are printed at the start.

if_local_currency is our number read as the local currency, in dollars: what
the budget would be if TMDB had the local amount. The local currency is the
film's language's country among its production countries (Hindi -> India,
Norwegian -> Norway, ...), else that language's main country, else the first
non-US production country.
currency_possible is False when a currency mistake is ruled out or wouldn't
matter: the local currency is within DISAGREE_RATIO of the dollar (euro, pound,
...), or reading our number as local currency gives under MIN_LOCAL_BUDGET
(a Hindi film's $30M as rupees would be $0.4M: TMDB's number is already in
dollars). True when it's possible or the currency is unknown.

review (rows sorted by it):
    high   status currency, wikidata too big, disagrees or no exchange rate; or
           suspect with currency_possible
    low    suspect, but currency_possible is False: only the size is in
           question (e.g. a reported budget that may be inflated)
    blank  nothing to check

Fixes go in budget_overrides.csv (chart_date, movie_name, budget, note;
budget in US dollars of the movie's year, converted at that year's average
rate; make_final_dataset.py adjusts it for inflation; blank = unknown), then rerun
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
REFRESH_RATES = False  # True: fetch every exchange rate again instead of using the cache (e.g. once a new year is out)
MIN_WIKIDATA_USD = 10_000  # smaller Wikidata budgets are bad data (as make_final_dataset.py's MIN_TMDB_BUDGET)
# Suspect checks, for budgets Wikidata doesn't give in another currency (all inflation-adjusted):
LANGUAGE_PERCENTILE = 0.9  # "big for its language": above this share of The Numbers' budgets in the same language
MIN_LANGUAGE_MOVIES = 10  # fewer The Numbers budgets in a language: compare with all non-English ones instead
NARROW_BUDGET = 20_000_000  # "big for its release": this budget or more...
NARROW_THEATERS = 600  # ...opening in fewer theaters (The Numbers' usual line for a wide release)
MIN_LOCAL_BUDGET = 1_000_000  # inflation-adjusted; our number read as local currency below this rules a mix-up out
# ------------------------------------------------------------------------------

WIKIDATA_URL = "https://query.wikidata.org/sparql"
WORLD_BANK_URL = "https://api.worldbank.org/v2/country/{countries}/indicator/PA.NUS.FCRF"
HEADERS = {"User-Agent": "final-project-budget-check/0.1 (box office research; python requests)"}
BATCH_SIZE = 200  # IMDb IDs per Wikidata query
TIMEOUT_SECONDS = 90  # Wikidata queries can be slow
WORLD_BANK_TIMEOUT = 20
RATES_CACHE_PATH = DATA_DIR / "import" / "cache" / "world_bank_rates.json"  # gitignored with the other caches
REQUEST_DELAY = 1.0  # seconds between Wikidata queries
WORLD_BANK_DELAY = 0.2  # seconds between World Bank requests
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
    "Greece": "EUR", "Luxembourg": "EUR", "Taiwan": "TWD",
}
# TMDB original language -> its countries, main one first (for the local currency).
LANGUAGE_COUNTRIES = {
    "hi": ["India"], "te": ["India"], "ta": ["India"], "ml": ["India"], "kn": ["India"], "bn": ["India", "Bangladesh"],
    "mr": ["India"], "pa": ["India", "Pakistan"], "gu": ["India"], "ur": ["Pakistan", "India"],
    "zh": ["China", "Hong Kong", "Taiwan"], "cn": ["Hong Kong", "China"], "ja": ["Japan"], "ko": ["South Korea"],
    "th": ["Thailand"], "vi": ["Vietnam"], "id": ["Indonesia"], "ms": ["Malaysia"], "tl": ["Philippines"],
    "fr": ["France", "Belgium", "Canada", "Switzerland"], "de": ["Germany", "Austria", "Switzerland"],
    "it": ["Italy"], "es": ["Spain", "Mexico", "Argentina", "Chile", "Colombia", "Peru"],
    "pt": ["Brazil", "Portugal"], "nl": ["Netherlands", "Belgium"], "da": ["Denmark"], "no": ["Norway"],
    "nb": ["Norway"], "sv": ["Sweden"], "fi": ["Finland"], "is": ["Iceland"], "pl": ["Poland"],
    "cs": ["Czech Republic"], "hu": ["Hungary"], "ro": ["Romania"], "ru": ["Russia"], "uk": ["Ukraine"],
    "tr": ["Turkey"], "el": ["Greece"], "he": ["Israel"], "fa": ["Iran"], "ar": ["Egypt", "Saudi Arabia",
    "United Arab Emirates"], "ga": ["Ireland"], "ne": ["Nepal"], "si": ["Sri Lanka"],
}
PRE_EURO = {
    "France": "FRF", "Germany": "DEM", "Italy": "ITL", "Spain": "ESP", "Netherlands": "NLG",
    "Belgium": "BEF", "Austria": "ATS", "Finland": "FIM", "Portugal": "PTE", "Ireland": "IEP",
    "Greece": "GRD",
}
USD = "USD"
REVIEW_STATUSES = {"currency", "wikidata too big", "disagrees", "no exchange rate"}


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
    if amount is None or pd.isna(amount):
        return ""
    return f"${amount / 1e6:,.1f}M" if amount >= 100_000 else f"${amount:,.0f}"


class RequestFailed(Exception):
    pass


def get(session: requests.Session, url: str, params: dict, retry_statuses: set[int] = frozenset(),
        timeout: float = TIMEOUT_SECONDS) -> object:
    """The JSON response, retrying rate limits, server errors, dropped connections and
    retry_statuses. Raises RequestFailed after MAX_RETRIES attempts."""
    problem = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(url, params=params, headers=HEADERS, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = type(error).__name__
        else:
            if response.ok:
                return response.json()
            problem = f"{response.status_code}: {response.text[:200].strip()}"
            if not (response.status_code == 429 or response.status_code >= 500
                    or response.status_code in retry_statuses):
                break
        wait = 5 * attempt
        print(f"  {problem.splitlines()[0] if problem else 'error'} ({url}), retrying in {wait}s")
        time.sleep(wait)
    raise RequestFailed(f"{url} failed: {problem}")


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
        try:
            data = get(session, WIKIDATA_URL, {"query": QUERY % values, "format": "json"})
        except RequestFailed as error:
            sys.exit(f"{error}\nRerun later.")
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

    def __init__(self, first_year: int, last_year: int, codes: set[str]):
        """Rates for the currencies in codes. One request per country: the API sometimes
        rejects (400) long multi-country requests. Rates are cached in RATES_CACHE_PATH;
        a country is fetched again when its cached years don't cover first_year-last_year
        or REFRESH_RATES is True. A country that still fails is skipped with a warning;
        its currency then has no rate ("no exchange rate")."""
        codes = {"EUR" if code in EURO_LEGACY else code for code in codes}
        countries = sorted({WORLD_BANK_COUNTRY[code] for code in codes if code in WORLD_BANK_COUNTRY})
        cache = {}
        if RATES_CACHE_PATH.exists() and not REFRESH_RATES:
            cache = json.loads(RATES_CACHE_PATH.read_text(encoding="utf-8"))
        covered = lambda c: c in cache and cache[c]["first"] <= first_year and cache[c]["last"] >= last_year  # noqa: E731
        to_fetch = [country for country in countries if not covered(country)]
        print(f"World Bank exchange rates {first_year}-{last_year}: {len(countries)} countries, "
              f"{len(to_fetch)} to fetch ({len(countries) - len(to_fetch)} cached)")
        session = requests.Session()
        self.by_country: dict[str, dict[int, float]] = {
            country: {int(year): rate for year, rate in cache[country]["rates"].items()}
            for country in countries if covered(country)}
        failed = []
        for country in to_fetch:
            params = {"date": f"{first_year}:{last_year}", "format": "json", "per_page": 1000}
            try:
                data = get(session, WORLD_BANK_URL.format(countries=country), params, retry_statuses={400},
                           timeout=WORLD_BANK_TIMEOUT)
            except RequestFailed as error:
                failed.append(country)
                print(f"  WARNING: {error}")
                continue
            if not isinstance(data, list) or len(data) < 2 or not data[1]:
                failed.append(country)  # e.g. [{"message": [...]}] for an unknown country or no data
                continue
            rates = {int(row["date"]): float(row["value"]) for row in data[1] if row["value"]}
            self.by_country[country] = rates
            cache[country] = {"first": first_year, "last": last_year, "rates": rates}
            time.sleep(WORLD_BANK_DELAY)
        if to_fetch:
            RATES_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            RATES_CACHE_PATH.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        if failed:
            print(f"  WARNING: no rates for {', '.join(failed)}; rerun later to fill them in.")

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


def local_currency(countries_cell, language: str, year: int) -> str | None:
    """The currency a local-currency TMDB budget would be in: the language's country among
    the production countries, else the language's main country, else the first non-US
    production country."""
    countries = [c for c in items(countries_cell) if c != "United States"]
    candidates = LANGUAGE_COUNTRIES.get(language, [])
    country = next((c for c in candidates if c in countries), None)
    country = country or (candidates[0] if candidates else next(iter(countries), None))
    if country is None:
        return None
    if year < EURO_CASH_YEAR and country in PRE_EURO:
        return PRE_EURO[country]
    return COUNTRY_CURRENCY.get(country)


# --- Checks ---------------------------------------------------------------------

def language_references(df: pd.DataFrame) -> tuple[dict[str, float], float, float, pd.DataFrame]:
    """(language -> the LANGUAGE_PERCENTILE budget of its The Numbers movies, the same for
    all non-English ones, the largest non-English one, a table to print). The Numbers'
    budgets are in dollars, so they show how big a film in that language usually is."""
    numbers = df[(df["budget_source"] == "the-numbers") & df["budget_missing"].str.lower().ne("true")]
    budget = pd.to_numeric(numbers["inflation_adjusted_production_budget"], errors="coerce")
    foreign = numbers["tmdb_original_language"] != "en"
    overall = float(budget[foreign].quantile(LANGUAGE_PERCENTILE)) if foreign.any() else math.inf
    ceiling = float(budget[foreign].max()) if foreign.any() else math.inf
    grouped = budget[foreign].groupby(numbers.loc[foreign, "tmdb_original_language"])
    table = pd.DataFrame({"movies": grouped.size(), "limit": grouped.quantile(LANGUAGE_PERCENTILE)})
    by_language = table.loc[table["movies"] >= MIN_LANGUAGE_MOVIES, "limit"].to_dict()
    return by_language, overall, ceiling, table.sort_values("movies", ascending=False)


def suspect_reasons(movie: pd.Series, by_language: dict[str, float], overall: float) -> str:
    """Why a budget looks too big, from inputs only (budget, language, opening theaters)."""
    reasons = []
    budget, language = movie["our_adjusted_budget"], movie["tmdb_original_language"]
    limit = by_language.get(language, overall)
    if budget > limit:
        which = language if language in by_language else "non-English"
        reasons.append(f"big for {which} films (over {money(limit)})")
    theaters = pd.to_numeric(movie["opening_theaters"], errors="coerce")
    if budget >= NARROW_BUDGET and theaters < NARROW_THEATERS:
        reasons.append(f"big for a {int(theaters)}-theater opening")
    return "; ".join(reasons)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the movies to check, every movie in final_dataset.csv)."""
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
    return checked, df


def check(movie: pd.Series, found: set[str], budgets: dict[str, list[dict]], rates: Rates,
          ceiling: float) -> dict:
    ours, adjusted, year = movie["our_budget"], movie["our_adjusted_budget"], movie["year"]
    factor = adjusted / ours  # the inflation factor make_final_dataset.py's budget carries
    out = {"status": "", "wikidata_budget": None, "wikidata_currency": "", "wikidata_usd": None,
           "rate_year": None, "ratio": None, "suggested_override": None, "wikidata_all": "",
           "wikidata_url": "", "note": ""}

    local = local_currency(movie["countries"], movie["tmdb_original_language"], year)
    out["if_local_currency"], out["currency_possible"] = "", True
    if local == USD:
        out["currency_possible"] = False
    elif local:
        rate, _ = rates.per_usd(local, year)
        if rate:
            out["if_local_currency"] = f"{local}: {money(adjusted / rate)}"
            out["currency_possible"] = rate >= DISAGREE_RATIO and adjusted / rate >= MIN_LOCAL_BUDGET
        else:
            out["if_local_currency"] = f"{local}: no rate"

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
            out["note"] = f"TMDB has Wikidata's {value['code']} amount as dollars (within {DISAGREE_RATIO:g}x)"
    elif value["code"] != USD:
        wikidata = f"Wikidata {value['amount']:,.0f} {value['code']} = {money(value['usd'] * factor)}"
        if value["usd"] * factor > ceiling:
            out["status"] = "wikidata too big"
            out["note"] = f"{wikidata}, above every non-English The Numbers budget ({money(ceiling)}); likely a typo"
        else:
            out["status"] = "currency"
            out["suggested_override"] = round(value["usd"])  # the year's dollars, as budget_overrides.csv takes
            out["note"] = (f"TMDB has Wikidata's {value['code']} amount as dollars" if same_number
                           else f"TMDB too {'high' if ratio > 1 else 'low'}: {wikidata}")
    else:
        out["status"] = "disagrees"
    if value["rate_year"] is not None and value["rate_year"] != year:
        out["note"] = "; ".join(filter(None, [out["note"], f"{year} rate not out yet, used {value['rate_year']}"]))
    return out


def main() -> int:
    movies, every_movie = load()
    if movies.empty:
        print("Nothing to check.")
        return 0
    by_language, overall, ceiling, table = language_references(every_movie)
    print(f"\nSuspect limits: the {LANGUAGE_PERCENTILE:.0%} point of The Numbers' budgets per original language "
          f"(languages with under {MIN_LANGUAGE_MOVIES} movies use the non-English one, {money(overall)}):")
    print(table.assign(limit=table["limit"].map(money)).head(15).to_string())
    if table["movies"].sum() < MIN_LANGUAGE_MOVIES:
        print(f"  WARNING: only {table['movies'].sum()} non-English The Numbers budgets; the limit is unreliable.")
    imdb_ids = sorted({i for i in movies["imdb_id"] if re.fullmatch(r"tt\d+", i)})
    found, budgets = wikidata_budgets(imdb_ids)
    codes = {value["code"] for values in budgets.values() for value in values if value["code"]}
    codes |= {local_currency(movie["countries"], movie["tmdb_original_language"], movie["year"])
              for _, movie in movies.iterrows()} - {None}
    rates = Rates(int(movies["year"].min()) - 1, int(movies["year"].max()), codes)

    results = pd.DataFrame([check(movie, found, budgets, rates, ceiling) for _, movie in movies.iterrows()],
                           index=movies.index)
    out = movies[["chart_date", "movie_name", "tmdb_original_title", "tmdb_original_language", "countries",
                  "opening_theaters", "budget_source", "our_budget", "our_adjusted_budget"]].join(results)
    out = out.join(movies[["imdb_id", "tmdb_id"]])
    # Wikidata giving the budget in another currency settles it (agrees or currency). Otherwise
    # (no Wikidata budget, or one in dollars that may be copied from TMDB) a foreign TMDB
    # budget is checked for size.
    currency_given = out["wikidata_currency"].ne("") & out["wikidata_currency"].ne(USD) & out["status"].isin(
        ["agrees", "currency"])
    unsettled = (out["budget_source"] == "tmdb") & (out["tmdb_original_language"] != "en") & ~currency_given
    out["suspect"] = ""
    out.loc[unsettled, "suspect"] = [suspect_reasons(movie, by_language, overall)
                                     for _, movie in out[unsettled].iterrows()]
    suspect = out["suspect"].ne("")
    high = out["status"].isin(REVIEW_STATUSES) | (suspect & out["currency_possible"])
    out.insert(0, "review", "")
    out.loc[suspect, "review"] = "low"
    out.loc[high, "review"] = "high"
    order = {"currency": 0, "wikidata too big": 1, "disagrees": 2, "no exchange rate": 3}
    out = out.assign(_tier=out["review"].map({"high": 0, "low": 1}).fillna(2),
                     _order=out["status"].map(order).fillna(9)).sort_values(
        ["_tier", "_order", "our_adjusted_budget"], ascending=[True, True, False]).drop(columns=["_tier", "_order"])
    first = ["review", "chart_date", "movie_name", "suspect", "currency_possible", "if_local_currency"]
    out = out[first + [c for c in out.columns if c not in first]]
    for column in ["our_budget", "our_adjusted_budget", "wikidata_budget", "wikidata_usd", "suggested_override",
                   "rate_year"]:
        out[column] = pd.to_numeric(out[column], errors="coerce").round().astype("Int64")
    out.to_csv(REVIEW_PATH, index=False, encoding="utf-8")

    print(f"\nStatus of {len(out):,} budgets:")
    print(out["status"].value_counts().to_string())
    high = out[out["review"] == "high"]
    print(f"\nTo review, high: a currency mistake is possible or Wikidata disagrees ({len(high):,}):")
    for _, row in high.iterrows():
        wikidata = (f"Wikidata {row['wikidata_budget']:,} {row['wikidata_currency']}"
                    if pd.notna(row["wikidata_budget"]) else row["status"])
        local = f"; as {row['if_local_currency']}" if row["if_local_currency"] else ""
        suspect = f"; suspect: {row['suspect']}" if row["suspect"] else ""
        note = f"; {row['note']}" if row["note"] else ""
        print(f"  {row['chart_date']}  {row['movie_name']}  ours {money(row['our_adjusted_budget'])}  "
              f"[{row['status']}] {wikidata}{local}{suspect}{note}  ({row['tmdb_original_language']}; "
              f"{row['opening_theaters']} theaters)")
    low = out[out["review"] == "low"]
    if not low.empty:
        print(f"\nTo review, low: big, but a currency mistake is ruled out, so only the size is in question "
              f"({len(low):,}):")
        for _, row in low.iterrows():
            print(f"  {row['chart_date']}  {row['movie_name']}  ours {money(row['our_adjusted_budget'])}  "
                  f"(as {row['if_local_currency'] or 'local currency: unknown'})")
    currency = out[out["status"] == "currency"]
    if not currency.empty:
        print("\nbudget_overrides.csv lines for the currency rows (check each before pasting):")
        writer = csv.writer(sys.stdout, lineterminator="\n")
        for _, row in currency.iterrows():
            writer.writerow([row["chart_date"], row["movie_name"], row["suggested_override"],
                             f"TMDB {row['our_budget']} USD; Wikidata {row['wikidata_budget']} "
                             f"{row['wikidata_currency']}"])
    print(f"\nWrote every checked budget to {REVIEW_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
