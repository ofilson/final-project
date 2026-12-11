"""One registry run: both models, then evaluate.py, with one set of settings.

Runs box_office_model.py and critic_score_model.py (side by side when PARALLEL
is True), then evaluate.py on their out-of-fold predictions, all with the
settings below. The scripts' own settings blocks are left as they are; this
script sets them for its run only. Each real-data run adds its rows to
modeling/results/ as the scripts do on their own (sample runs add none).

While it runs, a progress line shows each script's stage, and the grid search's
finished fits. The scripts' full output goes to modeling/output/logs/ (not
committed). At the end it prints a short summary to paste back: the change
against the previous registry rows, each fold's RMSE, the top and lowest
permutation importances (mean over the folds), the WATCH_COLUMNS and any
train/holdout input gaps ("<- check").

Cross-validation only: the holdout (SCORE_HOLDOUT, EVALUATE_ON = "holdout") is
for the final run of mk2, done with the scripts themselves
(.kiro/steering/holdout.md).

RUNS queues several runs (each changes a few settings), one after another, and
prints all their summaries together at the end; their logs go to
modeling/output/logs/run<n>/.

Usage (from the repo root), after adjusting the settings below:
    python modeling/add_to_registry.py
"""

import contextlib
import importlib
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_COLUMNS, dataset_path  # noqa: E402
from training import MODELS, NO_WEIGHTS, OUTPUT_DIR, RESULTS_DIR, describe_weights  # noqa: E402

# --- Settings: edit these before a run ---------------------------------------
RUN_NOTE = "simplify: reference (box office half-life 8y)"  # what changed in this run (required), for every row this run adds to modeling/results/
IS_SAMPLE_RUN = False  # True: the sample data, nothing is added to modeling/results/
BOX_OFFICE_MODEL = "hgb"  # "tree" (gen 1) or "hgb" (gen 2)
CRITIC_SCORE_MODEL = "hgb"
EXCLUDE_COLUMNS = ["distributors", "companies", "is_special_release"]  # input columns (features.FEATURE_COLUMNS) left out of both models, e.g. ["release_year"]
BOX_OFFICE_EXCLUDE = []  # left out of the box office model only (on top of EXCLUDE_COLUMNS)
CRITIC_SCORE_EXCLUDE = []  # left out of the critic score model only
# None: the script's PARAM_GRIDS for the model. Or a grid of its own, e.g.
# {"model__learning_rate": [0.01, 0.03], "model__max_iter": [500, 1000], ...}
# Simplification step: pinned to the best settings of "gen 2: crew and company track records" (one fit per
# fold, much faster). Widen the grids again once the inputs are settled.
BOX_OFFICE_GRID = {"model__learning_rate": [0.03], "model__max_iter": [500], "model__max_leaf_nodes": [15],
                   "model__min_samples_leaf": [40], "model__l2_regularization": [1.0]}
CRITIC_SCORE_GRID = {"model__learning_rate": [0.03], "model__max_iter": [200], "model__max_leaf_nodes": [15],
                     "model__min_samples_leaf": [40], "model__l2_regularization": [0.0]}
# Fit weights (training.sample_weights), per model: half_life_years None = off, or e.g. 8 (a movie 8 years
# older than the fit's latest counts half); covid_weight scales 2020-2021 (1.0 = off). Scores stay unweighted.
BOX_OFFICE_WEIGHTS = {"half_life_years": 8, "covid_weight": 1.0}  # chosen in "training data: half-life 8y"
CRITIC_SCORE_WEIGHTS = {"half_life_years": None, "covid_weight": 1.0}  # every half-life raised CV RMSE
CV_SPLITS = 5  # time-ordered folds, the same for both models
ASSUMED_BUDGETS_IN_BASELINE = False  # evaluate.py: True counts median-filled budgets as real ones
WATCH_COLUMNS = ["is_special_release", "comp_budget_vs_top", "release_year"]  # inputs to always report (importance, encoding), e.g. the ones this run adds
PARALLEL = True  # run the two models at the same time (each still uses every core for its grid search)
TOP_IMPORTANCES = 8  # permutation importances in the summary, per model
BOTTOM_IMPORTANCES = 20  # the lowest ones too (drop candidates), per model
# The registry run the summary compares with (its RUN_NOTE, the latest row with that note and the same
# models). None: the latest earlier row with the same models.
COMPARE_TO = "training data: half-life 8y"
# Several runs in one go: each dict changes some of the settings above for one run (the others stay as set),
# run in order, with every summary printed together at the end. [] = one run with the settings above.
# A COMPARE_TO may name an earlier run's RUN_NOTE in this list.
# Simplification, round 1: each run drops one group (box office and critic score can drop different ones in
# the same run, as the models are independent) and is compared with the reference. Winning groups are then
# combined in one confirming run; a group that hurts is split.
REFERENCE_NOTE = RUN_NOTE
BASE_EXCLUDE = ["distributors", "companies"]
FLAGS = ["is_re_release", "is_performance", "is_event", "is_anime"]
WEAK_COMPETITION = ["comp_releases_prev", "comp_releases_week", "comp_releases_next", "comp_prev_top_budget",
                    "comp_budget_rank", "comp_same_genre", "comp_same_rating"]  # all comp_* but comp_budget_vs_top
CREW = ["lead", "cast", "director", "writer", "producer", "composer", "cinematographer", "editor"]
RUNS = [
    {"RUN_NOTE": REFERENCE_NOTE},
    {"RUN_NOTE": "simplify: is_special_release replaces the 4 category flags", "COMPARE_TO": REFERENCE_NOTE,
     "EXCLUDE_COLUMNS": BASE_EXCLUDE + FLAGS, "WATCH_COLUMNS": ["is_special_release"]},
    {"RUN_NOTE": "simplify: drop unused (box office: release_year, franchise_entries, settings, has_non_english; "
                 "critic: release_year, franchise_entries, is_franchise, settings, composer/franchise log gross)",
     "COMPARE_TO": REFERENCE_NOTE,
     "BOX_OFFICE_EXCLUDE": ["release_year", "franchise_entries", "social_setting", "geographical_setting",
                            "time_period_setting", "has_non_english"],
     "CRITIC_SCORE_EXCLUDE": ["release_year", "franchise_entries", "is_franchise", "geographical_setting",
                              "time_period_setting", "composer_log_gross", "franchise_log_gross"]},
    {"RUN_NOTE": "simplify: drop comp_* except comp_budget_vs_top", "COMPARE_TO": REFERENCE_NOTE,
     "EXCLUDE_COLUMNS": EXCLUDE_COLUMNS + WEAK_COMPETITION},
    {"RUN_NOTE": "simplify: drop weak track records (box office: crew/company critic scores, lead/writer/composer "
                 "log gross, dist_years_active; critic: crew critic scores)",
     "COMPARE_TO": REFERENCE_NOTE,
     "BOX_OFFICE_EXCLUDE": [f"{p}_critic_score" for p in CREW + ["company"]]
                           + ["lead_log_gross", "writer_log_gross", "composer_log_gross", "dist_years_active"],
     "CRITIC_SCORE_EXCLUDE": [f"{p}_critic_score" for p in CREW]},
    {"RUN_NOTE": "simplify: drop market_* (release_year kept)", "COMPARE_TO": REFERENCE_NOTE,
     "EXCLUDE_COLUMNS": EXCLUDE_COLUMNS + ["market_log_gross_52w", "market_releases_52w"]},
    {"RUN_NOTE": "simplify: drop school_status (holiday kept)", "COMPARE_TO": REFERENCE_NOTE,
     "EXCLUDE_COLUMNS": EXCLUDE_COLUMNS + ["school_status"]},
    {"RUN_NOTE": "simplify: drop holiday (school_status kept)", "COMPARE_TO": REFERENCE_NOTE,
     "EXCLUDE_COLUMNS": EXCLUDE_COLUMNS + ["holiday"]},
]
# ------------------------------------------------------------------------------

SETTING_NAMES = ["RUN_NOTE", "IS_SAMPLE_RUN", "BOX_OFFICE_MODEL", "CRITIC_SCORE_MODEL", "EXCLUDE_COLUMNS",
                 "BOX_OFFICE_EXCLUDE", "CRITIC_SCORE_EXCLUDE", "BOX_OFFICE_GRID", "CRITIC_SCORE_GRID",
                 "BOX_OFFICE_WEIGHTS", "CRITIC_SCORE_WEIGHTS", "CV_SPLITS", "ASSUMED_BUDGETS_IN_BASELINE",
                 "WATCH_COLUMNS", "PARALLEL", "TOP_IMPORTANCES", "BOTTOM_IMPORTANCES", "COMPARE_TO"]
SNAPSHOT_ENV = "ADD_TO_REGISTRY_SETTINGS"
# A worker uses the settings main() read at launch (passed as JSON), not the file as it is when the worker
# starts, so editing this file during a run can't change the run (evaluate.py starts minutes later).
if SNAPSHOT_ENV in os.environ:
    globals().update(json.loads(os.environ[SNAPSHOT_ENV]))

REPO_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = OUTPUT_DIR / "logs"
RUN_LOG_DIR = LOG_DIR  # this run's logs: LOG_DIR, or LOG_DIR/run<n> when RUNS has several
MODEL_JOBS = ["box_office", "critic_score"]
LABELS = {"box_office": "box office", "critic_score": "critic score", "evaluate": "evaluate"}
SETTINGS, WEIGHTS = {}, {}


def apply_settings(changes: dict) -> None:
    """Set the settings in changes (one entry of RUNS) and rebuild SETTINGS and WEIGHTS from them."""
    globals().update(changes)
    SETTINGS.update({
        "box_office": (BOX_OFFICE_MODEL, EXCLUDE_COLUMNS + BOX_OFFICE_EXCLUDE, BOX_OFFICE_GRID),
        "critic_score": (CRITIC_SCORE_MODEL, EXCLUDE_COLUMNS + CRITIC_SCORE_EXCLUDE, CRITIC_SCORE_GRID),
    })
    WEIGHTS.update({"box_office": BOX_OFFICE_WEIGHTS, "critic_score": CRITIC_SCORE_WEIGHTS})


apply_settings({})
FIT_DONE = re.compile(r"\[CV[^\]]*\] END")
FIT_TOTAL = re.compile(r"totalling (\d+) fits")
HEADING = re.compile(r"^=== (\d+)\. ([^=]+?) =", re.M)


# ---------------------------------------------------------------------------
# Worker: one script in its own process, with this file's settings
# ---------------------------------------------------------------------------
def run_worker(job: str) -> int:
    import training
    training.GRID_VERBOSE = 2  # one "[CV] END" line per finished fit, counted by the progress line
    if job == "evaluate":
        script = importlib.import_module("evaluate")
        script.EVALUATE_ON = "cv"
        script.BOX_OFFICE_MODEL, script.CRITIC_SCORE_MODEL = BOX_OFFICE_MODEL, CRITIC_SCORE_MODEL
        script.MODEL_NAMES = {goal: f"{goal}_{SETTINGS[goal][0]}" for goal in MODEL_JOBS}
        script.ASSUMED_BUDGETS_IN_BASELINE = ASSUMED_BUDGETS_IN_BASELINE
    else:
        script = importlib.import_module(f"{job}_model")
        model, exclude, grid = SETTINGS[job]
        script.MODEL, script.NAME = model, f"{job}_{model}"
        script.EXCLUDE_COLUMNS = list(exclude)
        script.SCORE_HOLDOUT = False
        script.CV_SPLITS = CV_SPLITS
        script.SAMPLE_WEIGHTS = {**NO_WEIGHTS, **WEIGHTS[job]}
        script.TOP_FEATURES = len(FEATURE_COLUMNS)  # every input, so WATCH_COLUMNS are always in the log
        if grid is not None:
            script.PARAM_GRIDS = {**script.PARAM_GRIDS, model: grid}
    script.IS_SAMPLE_RUN, script.DATASET_PATH = IS_SAMPLE_RUN, dataset_path(IS_SAMPLE_RUN)
    script.RUN_NOTE = RUN_NOTE
    return script.main()


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------
class Job:
    def __init__(self, name: str):
        self.name, self.log = name, RUN_LOG_DIR / f"{name}.log"
        self.process, self.started, self.finished = None, None, None

    def start(self) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1",  # the grid search's workers write their lines at once
               SNAPSHOT_ENV: json.dumps({name: globals()[name] for name in SETTING_NAMES})}
        with open(self.log, "w", encoding="utf-8") as out:
            self.process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", self.name],
                                            stdout=out, stderr=subprocess.STDOUT, cwd=REPO_DIR, env=env)
        self.started = time.time()

    @property
    def code(self):
        return None if self.process is None else self.process.poll()

    def text(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace") if self.log.exists() else ""

    def status(self) -> tuple[float, str]:
        """(share done, what it is doing)."""
        if self.process is None:
            return 0.0, "waiting"
        if self.code is not None:
            return (1.0, "done") if self.code == 0 else (1.0, f"FAILED (exit {self.code})")
        text = self.text()
        headings = HEADING.findall(text)
        if not headings:
            return 0.01, "starting"
        number, title = int(headings[-1][0]), headings[-1][1].strip().lower()
        if self.name == "evaluate":
            return min(number / 6, 0.95), title
        if number < 4:
            return 0.02 * number, title
        if number == 4:
            total = FIT_TOTAL.search(text)
            done = len(FIT_DONE.findall(text))
            if not total:
                return 0.08, "tuning"
            return 0.08 + 0.67 * done / int(total.group(1)), f"tuning {done}/{total.group(1)} fits"
        if number == 5:
            return 0.76, title
        if "Saved the model" in text:
            return 0.97, "saving"
        if re.search(r"^(Gradient boosting|Tree):", text, re.M):
            return 0.85, "permutation importances"
        return 0.78, "out-of-fold refits"


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def bar(share: float, width: int = 10) -> str:
    filled = int(round(share * width))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def show(jobs: list[Job], started: float, last: dict, live: bool) -> None:
    states = {job.name: job.status() for job in jobs}
    if live:
        parts = [f"{LABELS[name]} {bar(share)} {share:4.0%} {what}" for name, (share, what) in states.items()]
        line = " | ".join(parts) + f" | {clock(time.time() - started)}"
        print("\r" + line[:200].ljust(last.get("width", 0)), end="", flush=True)
        last["width"] = len(line[:200])
    for name, (share, what) in states.items():
        stage = re.sub(r"\d+/\d+ fits", "", what).strip()
        if not live and last.get(name) != stage:
            print(f"[{clock(time.time() - started)}] {LABELS[name]}: {stage}", flush=True)
        last[name] = stage


def run_all() -> dict[str, Job]:
    jobs = {name: Job(name) for name in [*MODEL_JOBS, "evaluate"]}
    live = sys.stdout.isatty()
    started, last = time.time(), {}
    queue = [MODEL_JOBS] if PARALLEL else [[name] for name in MODEL_JOBS]
    queue.append(["evaluate"])
    try:
        for step in queue:
            if step == ["evaluate"] and any(jobs[name].code != 0 for name in MODEL_JOBS):
                break
            for name in step:
                jobs[name].start()
            while any(jobs[name].finished is None for name in step):
                show(list(jobs.values()), started, last, live)
                for name in step:
                    job = jobs[name]
                    if job.finished is None and job.code is not None:
                        job.finished = time.time()
                        outcome = "done" if job.code == 0 else f"FAILED (exit {job.code})"
                        print(("\n" if live else "") + f"{LABELS[name]}: {outcome} in "
                              f"{clock(job.finished - job.started)}", flush=True)
                        last["width"] = 0
                time.sleep(1)
        if live:
            print()
    except KeyboardInterrupt:
        for job in jobs.values():
            if job.code is None and job.process is not None:
                job.process.terminate()
        print("\nStopped. The rows of scripts that finished are in modeling/results/.")
        raise SystemExit(1)
    return jobs


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def registry(filename: str) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()


def number(row, column: str, digits: int = 4) -> str:
    try:
        return f"{float(row[column]):.{digits}f}"
    except (KeyError, TypeError, ValueError):
        return "-"


def change(new, old, column: str, digits: int = 4) -> str:
    """'new (was old)' for a registry column."""
    if old is None:
        return f"{number(new, column, digits)}"
    return f"{number(new, column, digits)} (was {number(old, column, digits)})"


def new_and_previous(table: pd.DataFrame, rows_before: int, keep) -> tuple:
    """(the row this run added, the last earlier row) among the rows keep() accepts."""
    if table.empty:
        return None, None
    added = table.iloc[rows_before:]
    added = added[added.apply(keep, axis=1)]
    earlier = table.iloc[:rows_before]
    earlier = earlier[earlier.apply(keep, axis=1)]
    if COMPARE_TO is not None:
        earlier = earlier[earlier.get("note", pd.Series(dtype=str)) == COMPARE_TO]
    return (added.iloc[-1] if len(added) else None), (earlier.iloc[-1] if len(earlier) else None)


def fold_lines(text: str) -> list[str]:
    """'1 1.023 (2004-01-02..2007-12-28)' per fold, from report_tuning's output."""
    folds = re.findall(r"fold (\d+): trained on .*?, scored on [\d,]+ from (\S+) to (\S+): RMSE\S*(?: \(log\))? "
                       r"([\d.]+)", text)
    return [f"{fold} {score} ({first[:7]}..{last[:7]})" for fold, first, last, score in folds]


def importances(text: str) -> list[tuple[str, float, float, str]]:
    """(column, mean, std, folds above 0 like '3/5' or '') of the permutation importances, highest first."""
    block = text.split("Permutation importance", 1)
    if len(block) < 2:
        return []
    rows = re.findall(r"^  (\S+)\s+([+-][\d.]+) ± ([\d.]+)(?:.*?above 0 in (\d+/\d+))?", block[1], re.M)
    return [(name, float(mean), float(std), positive) for name, mean, std, positive in rows]


def model_summary(job: Job, new, old) -> list[str]:
    text = job.text()
    model, exclude, grid = SETTINGS[job.name]
    lines = [f"{LABELS[job.name]} ({model}, {clock(job.finished - job.started)}"
             + (", own grid" if grid is not None else "") + f", weights: {describe_weights(WEIGHTS[job.name])}"
             + f", excluded: {', '.join(exclude) or 'none'})"]
    if new is not None:
        if job.name == "box_office":
            extra = f"  median error factor {change(new, old, 'oof_median_error_factor', 3)}"
        else:
            extra = f"  within points {change(new, old, 'oof_within_points', 3)}"
        lines.append(f"  CV RMSE {change(new, old, 'cv_rmse')}, std {number(new, 'cv_rmse_std')}, last fold "
                     f"{change(new, old, 'cv_rmse_last_fold')}")
        lines.append(f"  week spearman {change(new, old, 'oof_week_spearman', 3)}, top1 "
                     f"{change(new, old, 'oof_week_top1', 3)},{extra}")
    folds = fold_lines(text)
    if folds:
        lines.append("  folds: " + " | ".join(folds))
    ranked = importances(text)
    if ranked:
        lines.append("  top importances: " + ", ".join(f"{name} {mean:+.3f}" for name, mean, _, _ in
                                                       ranked[:TOP_IMPORTANCES]))
        if BOTTOM_IMPORTANCES:
            lowest = ranked[-BOTTOM_IMPORTANCES:][::-1]  # lowest first: "column +mean (folds above 0)"
            lines.append(f"  lowest importances (of {len(ranked)}): " + ", ".join(
                f"{name} {mean:+.4f}" + (f" ({positive})" if positive else "") for name, mean, _, positive in lowest))
        names = [name for name, _, _, _ in ranked]
        if len(WATCH_COLUMNS) > 4:  # many: one compact line, "column +mean (rank)"
            found = [(names.index(c), c) for c in WATCH_COLUMNS if c in names]
            lines.append(f"  watch (of {len(names)}): " + ", ".join(
                f"{c} {ranked[r][1]:+.3f} (#{r + 1})" for r, c in sorted(found)))
            missing = [c for c in WATCH_COLUMNS if c not in names]
            if missing:
                lines.append(f"  watch, not in the importances (excluded?): {', '.join(missing)}")
        for column in (WATCH_COLUMNS if len(WATCH_COLUMNS) <= 4 else []):
            if column in names:
                _, mean, std, _ = ranked[names.index(column)]
                lines.append(f"  watch {column}: {mean:+.4f} ± {std:.4f} (rank {names.index(column) + 1} of "
                             f"{len(names)})")
            else:
                lines.append(f"  watch {column}: not in the importances (excluded?)")
    section5 = text.split("=== 5. Encoded columns", 1)[-1].split("=== 6.", 1)[0] if "=== 5." in text else ""
    for column in WATCH_COLUMNS:
        found = re.search(rf"^  {re.escape(column)} +(\d+ (?:codes|columns).*)$", section5, re.M)
        if found:
            lines.append(f"  encoding {column}: {found.group(1)[:150]}")
    total = re.search(r"Total: (\d+) columns go into the model", text)
    if total:
        lines.append(f"  {total.group(1)} encoded columns")
    return lines


def summary(jobs: dict[str, Job], rows_before: dict[str, int]) -> None:
    print("\n=== Summary (paste this back) " + "=" * 48)
    print(f'Run: "{RUN_NOTE}"' + (" (sample data, nothing added to the registry)" if IS_SAMPLE_RUN else ""))
    if not IS_SAMPLE_RUN:
        print("'was' = " + (f'the run "{COMPARE_TO}"' if COMPARE_TO else "the latest earlier run with the same models"))
    scores = registry("cv_scores.csv")
    for name in MODEL_JOBS:
        job = jobs[name]
        if job.finished is None:
            print(f"{LABELS[name]}: not run")
            continue
        new = old = None
        if not IS_SAMPLE_RUN:
            model = SETTINGS[name][0]
            new, old = new_and_previous(scores, rows_before["cv_scores.csv"],
                                        lambda r: r.get("target") == name and r.get("model") == model
                                        and r.get("holdout_scored") != "True")
        for line in model_summary(job, new, old):
            print(line)

    job = jobs["evaluate"]
    if job.finished is None:
        print("evaluate: not run (a model failed)")
    elif not IS_SAMPLE_RUN:
        new, old = new_and_previous(registry("weekly_picks.csv"), rows_before["weekly_picks.csv"],
                                    lambda r: r.get("evaluated_on") == "cv"
                                    and r.get("box_office_model") == BOX_OFFICE_MODEL
                                    and r.get("critic_score_model") == CRITIC_SCORE_MODEL)
        if new is not None:
            print(f"weekly picks: points {change(new, old, 'model_points', 0)}, gap "
                  f"{change(new, old, 'mean_gap', 3)} [{number(new, 'gap_low', 3)}, {number(new, 'gap_high', 3)}], "
                  f"W/T/L {new.get('wins')}/{new.get('ties')}/{new.get('losses')}, no-expansion gap "
                  f"{change(new, old, 'no_expansion_mean_gap', 3)}")
    else:
        points = re.search(r"^  model\s+(\d+)\s+(\d+)", job.text(), re.M)
        print(f"weekly picks (sample): model {points.group(1)} of {points.group(2)} points" if points
              else "weekly picks (sample): see the log")

    checks = sorted({line.strip() for name in MODEL_JOBS for line in jobs[name].text().splitlines()
                     if line.rstrip().endswith("<- check")})
    print("train/holdout input gaps: " + ("; ".join(re.sub(r"\s+", " ", c) for c in checks) if checks else "none"))
    warnings = sorted({line.strip()[:160] for job in jobs.values() for line in job.text().splitlines()
                       if re.search(r"Warning:", line)})
    if warnings:
        print(f"warnings ({len(warnings)}): " + " | ".join(warnings[:3]))
    for job in jobs.values():
        if job.code not in (0, None):
            print(f"\n{LABELS[job.name]} failed; the end of its log:")
            print("\n".join(job.text().splitlines()[-25:]))
    print(f"Full logs: {RUN_LOG_DIR}")
    if not IS_SAMPLE_RUN:
        print("Commit modeling/results/cv_scores.csv and weekly_picks.csv to keep this run on record.")


def check_settings(later_notes: set[str] = frozenset()) -> list[str]:
    """Problems with the current settings. later_notes: RUN_NOTEs that earlier entries of RUNS will add,
    so a COMPARE_TO may name them."""
    problems = []
    if not RUN_NOTE.strip() and not IS_SAMPLE_RUN:
        problems.append("RUN_NOTE is empty")
    for name, (model, exclude, grid) in SETTINGS.items():
        if model not in MODELS:
            problems.append(f"{name} model {model!r} isn't one of {', '.join(MODELS)}")
        unknown = [c for c in exclude if c not in FEATURE_COLUMNS]
        if unknown:
            problems.append(f"{name} excludes unknown column(s) {', '.join(unknown)}")
        if grid is not None and not all(key.startswith("model__") for key in grid):
            problems.append(f"{name} grid keys must start with model__")
        unknown = [key for key in WEIGHTS[name] if key not in NO_WEIGHTS]
        if unknown:
            problems.append(f"{name} weights have unknown key(s) {', '.join(unknown)} (use {', '.join(NO_WEIGHTS)})")
    unknown = [c for c in WATCH_COLUMNS if c not in FEATURE_COLUMNS]
    if unknown:
        problems.append(f"WATCH_COLUMNS has unknown column(s) {', '.join(unknown)}")
    if COMPARE_TO is not None and not IS_SAMPLE_RUN:
        notes = set(registry("cv_scores.csv").get("note", pd.Series(dtype=str)))
        if COMPARE_TO not in notes | set(later_notes):
            problems.append(f"COMPARE_TO {COMPARE_TO!r} isn't a RUN_NOTE in cv_scores.csv")
    if not dataset_path(IS_SAMPLE_RUN).exists():
        problems.append(f"{dataset_path(IS_SAMPLE_RUN)} not found")
    return problems


def check_runs(base: dict) -> None:
    """Check every entry of RUNS (or the settings as they are) before anything runs."""
    problems, notes = [], set()
    for number, changes in enumerate(RUNS or [{}], start=1):
        unknown = [name for name in changes if name not in SETTING_NAMES]
        if unknown:
            problems.append(f"run {number} sets unknown setting(s) {', '.join(unknown)}")
            continue
        apply_settings({**base, **changes})
        problems += [f"run {number}: {problem}" if RUNS else problem for problem in check_settings(notes)]
        notes.add(RUN_NOTE)
    run_notes = [changes["RUN_NOTE"] for changes in RUNS if "RUN_NOTE" in changes]
    if len(run_notes) < len(RUNS) or len(set(run_notes)) < len(run_notes):
        problems.append("every RUNS entry needs a RUN_NOTE of its own")
    if problems:
        raise SystemExit("Settings: " + "; ".join(problems) + f". Input columns: {', '.join(FEATURE_COLUMNS)}")


def main() -> int:
    global RUN_LOG_DIR
    base = {name: globals()[name] for name in SETTING_NAMES}
    check_runs(base)
    runs = RUNS or [{}]
    summaries, code = [], 0
    for number, changes in enumerate(runs, start=1):
        apply_settings({**base, **changes})
        RUN_LOG_DIR = LOG_DIR / f"run{number}" if len(runs) > 1 else LOG_DIR
        if len(runs) > 1:
            print(f"\n##### Run {number} of {len(runs)} " + "#" * 50)
        code = run_one()
        summaries.append(LAST_SUMMARY[0])
        if code != 0:
            print(f"Run {number} failed; the runs after it were not started.")
            break
    if len(runs) > 1:
        print("\n".join(summaries))
    return code


LAST_SUMMARY = [""]  # run_one's summary, printed again at the end of several runs


def run_one() -> int:
    print(f'Registry run "{RUN_NOTE}"' + (" on the sample data" if IS_SAMPLE_RUN else ""))
    for name in MODEL_JOBS:
        model, exclude, grid = SETTINGS[name]
        print(f"  {LABELS[name]:13} {model}, weights: {describe_weights(WEIGHTS[name])}, "
              f"excluded: {', '.join(exclude) or 'none'}"
              + (f", grid {grid}" if grid is not None else ", the script's grid"))
    print(f"  then evaluate.py on the cross-validation weeks. Logs: {RUN_LOG_DIR}")
    rows_before = {name: len(registry(name)) for name in ("cv_scores.csv", "weekly_picks.csv")}
    jobs = run_all()
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        summary(jobs, rows_before)
    LAST_SUMMARY[0] = text.getvalue()
    print(LAST_SUMMARY[0], end="")
    return 0 if all(job.code == 0 for job in jobs.values()) else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sys.exit(run_worker(sys.argv[2]))
    sys.exit(main())
