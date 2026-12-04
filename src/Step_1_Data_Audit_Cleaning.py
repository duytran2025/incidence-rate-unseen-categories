#!/usr/bin/env python3
r"""
Step 1: Data audit and cleaning (Tracksuit incidence take-home)
================================================================

Inputs  (CSV, or an Excel workbook whose sheet is named incidence_dataset / prediction_set)
    incidence_dataset   833 training rows (has weight_3, base_weight_3, percentage_3)
    prediction_set      110 held-out rows  (no outcome columns)

Outputs (all CSV, written to --out-dir)
    train_clean.csv           cleaned training table with the recomputed target and parsed options
    pred_clean.csv            cleaned prediction table with parsed options
    data_quality_log.csv      one line per issue found (step, severity, row, detail)
    wording_diff_audit.csv    same category asked in several geographies: how different is the wording?
    name_neighbour_check.csv  nearest training category name for every prediction category

Processing steps (each one is a function below)
    1  Load both files
    2  Validate schema and basic types
    3  Recompute the target (weight_3 / base_weight_3) and check it against percentage_3
    4  Parse and de-duplicate qualifying / disqualifying options
    5  Flag oddities (placeholders, mismatched text, mixed currencies, option conflicts)
    6  Compare wording across geographies within a category
    7  Tag duplicate category-geography groups
    8  Check train / prediction category overlap and nearest names
    9  Reconcile row counts against the brief
    10 Save outputs

Usage
    python step1_data_audit.py
        The script asks for the incidence dataset path, then the prediction set path, then the
        folder for the output files (press Enter to use the folder where this script is saved).
    G:\My Drive\5.Job\Applied Jobs\Tracksuit\Take Home Test\Raw_Data\incidence_dataset.csv
    G:\My Drive\5.Job\Applied Jobs\Tracksuit\Take Home Test\Raw_Data\prediction_set.csv

    python step1_data_audit.py --train incidence_dataset.csv --pred prediction_set.csv --out-dir other_folder
        Passing both paths skips the questions (useful for re-runs and scripts).  

    python step1_data_audit.py --train incidence_dataset.csv --pred prediction_set.csv --out-dir clean
        Passing both paths skips the questions (useful for re-runs and scripts).       

Requires: pandas, numpy (openpyxl only if you read .xlsx files).
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------
TRAIN_REQUIRED = [
    "category_name", "geography_name", "wave_date", "question_text",
    "qualifying_options", "disqualifying_options",
    "weight_3", "base_weight_3", "percentage_3",
]
PRED_REQUIRED = [
    "prediction_id", "category_name", "geography_name", "wave_date", "question_text",
    "qualifying_options", "disqualifying_options",
]
TEXT_COLS = ["category_name", "geography_name", "question_text",
             "qualifying_options", "disqualifying_options"]
ANALYST_COLS = ["incidence_rate_3", "difference_check"]   # helper columns found in the workbook

# Counts stated in the brief (used only to warn, never to stop)
EXPECTED_TRAIN_ROWS = 833
EXPECTED_PRED_ROWS = 110
EXPECTED_TRAIN_GEO = {"Australia": 329, "United States": 204, "New Zealand": 200,
                      "United Kingdom": 88, "Canada": 12}

PLACEHOLDER_TOKENS = {"[remove]"}
ROUNDING_TOL_2DP = 0.005 + 1e-9    # percentage_3 rounded to 2 decimals
ROUNDING_TOL_FULL = 1e-4           # percentage_3 stored with more decimals
NEAR_NAME_THRESHOLD = 0.85         # similarity at which two category names count as "near"
COSMETIC_THRESHOLD = 0.93          # question-text similarity treated as cosmetic difference

# A qualifying option such as "No, but I am open or likely to in the near future".
# Deliberately broad; review matches by hand (see open_likely_matches column).
OPEN_LIKELY_RE = re.compile(
    r"^no\b.*\b(open|likely|consider|interested|planning|hoping|would|investigated|researched)\b")

# US spellings mapped to one form (UK/AU/NZ) so wording can be compared across geographies
SPELLING_MAP = {
    "personalized": "personalised", "customized": "customised", "organized": "organised",
    "jewelry": "jewellery", "color": "colour", "center": "centre", "tire": "tyre",
    "tires": "tyres", "yogurt": "yoghurt", "diapers": "nappies", "diaper": "nappy",
    "candy": "lollies", "chips": "crisps", "cellular": "mobile", "cafe": "cafe",
    "favor": "favour", "skeptical": "sceptical", "license": "licence",
}

# Currency tags that should only appear in one geography
CURRENCY_BY_GEO = {
    "United States": "USD", "Australia": "AUD", "Canada": "CAD", "United Kingdom": "GBP",
}
CURRENCY_PATTERNS = {"USD": r"usd", "AUD": r"aud", "CAD": r"cad", "GBP": r"£"}


# ----------------------------------------------------------------------------------------
# Data-quality log
# ----------------------------------------------------------------------------------------
class QualityLog:
    """Collects one record per issue; written to data_quality_log.csv at the end."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, step: str, severity: str, table: str, issue: str, detail: str = "",
            row_id=None, category=None, geography=None) -> None:
        self.records.append({
            "step": step, "severity": severity, "table": table, "row_id": row_id,
            "category_name": category, "geography_name": geography,
            "issue": issue, "detail": detail,
        })

    def add_rows(self, step: str, severity: str, table: str, df: pd.DataFrame,
                 mask: pd.Series, issue: str, detail_col: str | None = None) -> None:
        """Log one record for every row where mask is True."""
        for _, r in df[mask].iterrows():
            detail = str(r[detail_col]) if detail_col else ""
            self.add(step, severity, table, issue, detail,
                     r["row_id"], r["category_name"], r["geography_name"])

    def frame(self) -> pd.DataFrame:
        cols = ["step", "severity", "table", "row_id", "category_name",
                "geography_name", "issue", "detail"]
        out = pd.DataFrame(self.records, columns=cols)
        out["row_id"] = out["row_id"].map(                    # 12.0 -> "12"; "P012" stays as is
            lambda v: "" if pd.isna(v) else (str(int(v)) if isinstance(v, (int, float)) else str(v)))
        return out


# ----------------------------------------------------------------------------------------
# Small text helpers
# ----------------------------------------------------------------------------------------

def strip_accents(s: str) -> str:
    """Remove accents from a string, e.g. "Café" -> "Cafe"."""
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

# Normalize a string for case-insensitive comparison
def norm_name(s: str) -> str:
    """Case-insensitive category key, e.g. "Premium X (Female only)" -> "premium x (female only)"""
    return re.sub(r"\s+", " ", strip_accents(str(s)).casefold().strip())


def core_name(s: str) -> str:
    """Category key with brackets and punctuation removed: 'Premium X (Female only)' -> 'premium x'."""
    s = norm_name(s)
    s = re.sub(r"\(.*?\)", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def core_question(s: str) -> str:
    """Question text without the '(Note: ...)' part, spelling unified, punctuation removed."""
    s = strip_accents(str(s)).replace("’", "'").lower()
    s = re.sub(r"\(\s*note.*?\)", " ", s, flags=re.S)
    s = re.sub(r"[^a-z0-9$£ ]", " ", s)
    words = [SPELLING_MAP.get(w, w) for w in s.split()]
    return " ".join(words)


def skeleton(core: str) -> str:
    """Question with numbers, units and currency tags masked: detects 'parameter' changes only."""
    s = re.sub(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve)\b", "#", core)
    s = re.sub(r"[$£]?\d+\+?", "#", s)
    s = re.sub(r"\b(months?|years?)\b", "unit", s)
    s = re.sub(r"\b(usd|aud|nzd|cad|gbp)\b", "", s)
    s = s.replace("$", "").replace("£", "")
    return re.sub(r"\s+", " ", s).strip()


def norm_option(opt: str) -> str:
    """Option text for comparison; every 'No, but open or likely...' variant becomes one token."""
    o = strip_accents(opt).replace("’", "'").lower().strip()
    o = o.replace("i'm", "i am")
    if OPEN_LIKELY_RE.search(re.sub(r"[^a-z0-9' ]", " ", o).strip()):
        return "<open_likely>"
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", o)).strip()


# ----------------------------------------------------------------------------------------
# STEP 1: load
# ----------------------------------------------------------------------------------------
def ask_for_path(prompt: str) -> Path:
    """Ask the user for a file path until an existing file is given."""
    while True:
        raw = input(prompt).strip().strip('"').strip("'")     # tolerates drag-and-drop quotes
        path = Path(raw).expanduser()
        if path.is_file():
            return path
        print(f"  File not found: {path}\n  Please enter the full path to the file, e.g. C:/data/incidence_dataset.csv")


def ask_for_output_dir() -> Path:
    """Ask for the output folder; Enter (blank) means the folder where this script is saved."""
    default = Path(__file__).resolve().parent / "Step_1_Cleaned_Data"
    raw = input(f"Folder to save the output files (Enter = {default}): ").strip().strip('"').strip("'")
    return Path(raw).expanduser() if raw else default


def load_table(path: Path, sheet: str) -> pd.DataFrame:
    """Read a CSV, or the named sheet of an Excel workbook (first sheet if the name is not found)."""
    if path.suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
        sheets = pd.ExcelFile(path).sheet_names
        if sheet not in sheets:
            print(f"  Sheet '{sheet}' not found in {path.name}; using the first sheet '{sheets[0]}'.")
            sheet = sheets[0]
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_csv(path)
    df = df.dropna(how="all")                        # drop fully blank rows
    df.columns = [str(c).strip() for c in df.columns]
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# STEP 2: validate schema and basic types
# ----------------------------------------------------------------------------------------
def validate_schema(df: pd.DataFrame, required: list[str], table: str,
                    log: QualityLog) -> pd.DataFrame:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{table}: missing required columns {missing}")

    df = df.copy()
    for c in TEXT_COLS:
        df[c] = df[c].fillna("").astype(str).str.strip()

    # Empty text in key fields
    for c in ["category_name", "geography_name", "question_text", "qualifying_options"]:
        n = int((df[c] == "").sum())
        if n:
            log.add("2_schema", "error", table, f"empty {c}", f"{n} rows")

    # Single wave date expected
    waves = pd.to_datetime(df["wave_date"], errors="coerce")
    if waves.isna().any():
        log.add("2_schema", "error", table, "unparseable wave_date", f"{int(waves.isna().sum())} rows")
    if waves.nunique() != 1:
        log.add("2_schema", "warning", table, "wave_date is not constant", str(waves.unique()))
    df["wave_date"] = waves.dt.strftime("%Y-%m-%d")

    # Helper columns added by the analyst in the workbook are not part of the data
    extra = [c for c in ANALYST_COLS if c in df.columns]
    if extra:
        log.add("2_schema", "info", table, "analyst helper columns dropped", ", ".join(extra))
        df = df.drop(columns=extra)
    return df


# ----------------------------------------------------------------------------------------
# STEP 3: recompute the target and check it against percentage_3
# ----------------------------------------------------------------------------------------
def recompute_target(train: pd.DataFrame, log: QualityLog) -> pd.DataFrame:
    df = train.copy()
    for c in ["weight_3", "base_weight_3", "percentage_3"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        n = int(df[c].isna().sum())
        if n:
            log.add("3_target", "error", "train", f"non-numeric {c}", f"{n} rows")

    df["n"] = df["base_weight_3"]                                  # respondents (approximately)
    df["incidence"] = df["weight_3"] / df["base_weight_3"]         # the target

    bad_weights = ~(df["weight_3"] > 0) | ~(df["base_weight_3"] > 0) | (df["weight_3"] > df["base_weight_3"])
    log.add_rows("3_target", "error", "train", df, bad_weights, "invalid weights (need 0 < weight_3 <= base_weight_3)")

    ok = (df["incidence"] > 0) & (df["incidence"] < 1)
    df["logit_incidence"] = np.where(ok, np.log(df["incidence"] / (1 - df["incidence"])), np.nan)
    # Sampling variance on the logit scale (simple random sampling; replicate noise added in Step 2)
    df["sampling_var_logit"] = np.where(ok, 1.0 / (df["n"] * df["incidence"] * (1 - df["incidence"])), np.nan)

    # percentage_3 is sometimes rounded to 2 decimals: tolerate rounding, flag anything larger
    df["percentage_rounded_2dp"] = np.isclose(df["percentage_3"], df["percentage_3"].round(2), atol=1e-9)
    df["target_diff"] = df["percentage_3"] - df["incidence"]
    tol = np.where(df["percentage_rounded_2dp"], ROUNDING_TOL_2DP, ROUNDING_TOL_FULL)
    mismatch = df["target_diff"].abs() > tol
    df["target_mismatch"] = mismatch
    log.add_rows("3_target", "warning", "train", df, mismatch,
                 "percentage_3 differs from weight_3/base_weight_3 by more than rounding", "target_diff")
    log.add("3_target", "info", "train", "rounding summary",
            f"{int(df['percentage_rounded_2dp'].sum())} rows carry percentage_3 rounded to 2dp; "
            f"max |diff| = {df['target_diff'].abs().max():.5f}")
    return df


# ----------------------------------------------------------------------------------------
# STEP 4: parse and de-duplicate options
# ----------------------------------------------------------------------------------------
def split_options(raw: str) -> tuple[list[str], int, list[str]]:
    """'A | B | A' -> (['A', 'B'], n_duplicates_removed, placeholders_found)."""
    items = [re.sub(r"\s+", " ", x).strip() for x in str(raw).split("|")]
    items = [x for x in items if x]
    placeholders = [x for x in items if x.lower() in PLACEHOLDER_TOKENS]
    items = [x for x in items if x.lower() not in PLACEHOLDER_TOKENS]
    seen: set[str] = set()
    clean: list[str] = []
    for x in items:
        key = strip_accents(x).replace("’", "'").lower()
        if key not in seen:
            seen.add(key)
            clean.append(x)
    return clean, len(items) - len(clean), placeholders


def parse_options(df: pd.DataFrame, table: str, log: QualityLog) -> pd.DataFrame:
    df = df.copy()
    q = df["qualifying_options"].map(split_options)
    dq = df["disqualifying_options"].map(split_options)

    q_list = q.map(lambda t: t[0])
    dq_list = dq.map(lambda t: t[0])
    df["q_opts_clean"] = q_list.map(" | ".join)
    df["dq_opts_clean"] = dq_list.map(" | ".join)
    df["n_q"] = q_list.map(len)
    df["n_dq"] = dq_list.map(len)
    df["n_dup_removed"] = q.map(lambda t: t[1]) + dq.map(lambda t: t[1])
    df["had_placeholder"] = q.map(lambda t: len(t[2]) > 0) | dq.map(lambda t: len(t[2]) > 0)

    # Forward-looking option, e.g. "No, but I am open or likely to in the near future"
    matches = q_list.map(lambda opts: [o for o in opts if norm_option(o) == "<open_likely>"])
    df["includes_open_likely"] = matches.map(len) > 0
    df["open_likely_matches"] = matches.map(" | ".join)

    log.add_rows("4_options", "warning", table, df, df["n_dup_removed"] > 0,
                 "repeated options removed", "qualifying_options")
    log.add_rows("4_options", "warning", table, df, df["had_placeholder"],
                 "placeholder token in options (e.g. [remove]) removed", "disqualifying_options")
    log.add("4_options", "info", table, "open-or-likely flag summary",
            f"{int(df['includes_open_likely'].sum())} of {len(df)} rows flagged; review open_likely_matches by hand")
    return df


# ----------------------------------------------------------------------------------------
# STEP 5: flag oddities
# ----------------------------------------------------------------------------------------
def flag_oddities(df: pd.DataFrame, table: str, log: QualityLog) -> pd.DataFrame:
    df = df.copy()
    all_text = (df["question_text"] + " | " + df["q_opts_clean"] + " | " + df["dq_opts_clean"]).str.lower()

    # 5a. no qualifying option
    log.add_rows("5_oddities", "error", table, df, df["n_q"] == 0, "no qualifying options")

    # 5b. the same option listed as both qualifying and disqualifying
    def conflict(r) -> bool:
        q = {norm_option(o) for o in r["q_opts_clean"].split(" | ") if o}
        d = {norm_option(o) for o in r["dq_opts_clean"].split(" | ") if o}
        return bool(q & d)
    log.add_rows("5_oddities", "error", table, df, df.apply(conflict, axis=1),
                 "option is both qualifying and disqualifying")

    # 5c. option text that seems to belong to another category (e.g. Hay Fever -> erection problems)
    other_topic = all_text.str.contains("erection|erectile") & ~df["category_name"].str.lower().str.contains("erect")
    df["wording_mismatch_flag"] = other_topic
    log.add_rows("5_oddities", "warning", table, df, other_topic,
                 "qualifier text mentions a topic unrelated to the category name", "q_opts_clean")

    # 5d. currency tags that do not match the geography (e.g. '$' options in a UK row)
    def currency_issue(r) -> str:
        text = (r["question_text"] + " " + r["q_opts_clean"] + " " + r["dq_opts_clean"]).lower()
        geo = r["geography_name"]
        issues = []
        for code, pat in CURRENCY_PATTERNS.items():
            if re.search(pat, text) and CURRENCY_BY_GEO.get(geo) != code:
                issues.append(code)
        if geo == "United Kingdom" and "$" in text:
            issues.append("$ in UK row")
        return ", ".join(issues)
    df["currency_issue"] = df.apply(currency_issue, axis=1)
    log.add_rows("5_oddities", "warning", table, df, df["currency_issue"] != "",
                 "currency tag does not match geography", "currency_issue")

    # 5e. broad multi-option screeners behave differently from simple Yes/No questions
    log.add_rows("5_oddities", "info", table, df, df["n_q"] >= 6,
                 "broad screener (6+ qualifying options)", "n_q")
    return df


# ----------------------------------------------------------------------------------------
# STEP 6: wording differences across geographies within a category
# ----------------------------------------------------------------------------------------
def option_signature(q_opts: str, dq_opts: str) -> tuple:
    q = frozenset(norm_option(o) for o in q_opts.split(" | ") if o)
    d = frozenset(norm_option(o) for o in dq_opts.split(" | ") if o)
    return q, d


def params(core: str) -> tuple:
    """Numbers, time units and currency tags in a question (what a 'parameter' change alters)."""
    found = re.findall(r"\d+\+?|months?|years?|usd|aud|cad|gbp|\$|£", core)
    return tuple(x.rstrip("s") if x.startswith(("month", "year")) else x for x in found)


def compare_wording(df: pd.DataFrame, table: str, log: QualityLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Level per row, versus the most common wording in its category:
        identical        same question and same options
        cosmetic         spelling / punctuation only (similarity >= COSMETIC_THRESHOLD)
        parameter        same question with a different number, unit or currency (e.g. 12 vs 6 months)
        substantive      different question structure, options or product
        single_geography category only appears in one geography, so there is nothing to compare
    """
    df = df.copy()
    core = df["question_text"].map(core_question)
    skel = core.map(skeleton)
    sig = df.apply(lambda r: option_signature(r["q_opts_clean"], r["dq_opts_clean"]), axis=1)
    cat = df["category_name"].map(norm_name)

    level = pd.Series("single_geography", index=df.index)
    sim = pd.Series(np.nan, index=df.index)
    opts_match = pd.Series(pd.NA, index=df.index, dtype="object")

    for _, idx in df.groupby(cat).groups.items():
        idx = list(idx)
        if df.loc[idx, "geography_name"].nunique() < 2:
            continue
        ref_core = Counter(core[idx]).most_common(1)[0][0]          # ties: first listed
        ref_i = next(i for i in idx if core[i] == ref_core)
        for i in idx:
            s = SequenceMatcher(None, core[i], ref_core).ratio()
            same_opts = sig[i] == sig[ref_i]
            sim[i], opts_match[i] = round(s, 3), bool(same_opts)
            if core[i] == ref_core and same_opts:
                level[i] = "identical"
            elif same_opts and skel[i] == skel[ref_i] and params(core[i]) != params(ref_core):
                level[i] = "parameter"          # same question, different number / unit / currency
            elif same_opts and s >= COSMETIC_THRESHOLD:
                level[i] = "cosmetic"
            else:
                level[i] = "substantive"

    df["wording_diff_level"] = level
    df["wording_similarity"] = sim
    log.add_rows("6_wording", "warning", table, df, df["wording_diff_level"] == "substantive",
                 "wording differs substantively from the same category in other rows", "question_text")
    audit = df.loc[level != "single_geography",
                   ["row_id", "category_name", "geography_name", "wording_diff_level",
                    "wording_similarity", "n_q", "includes_open_likely", "question_text"]]
    audit = audit.sort_values(["category_name", "geography_name"]).reset_index(drop=True)
    return df, audit


# ----------------------------------------------------------------------------------------
# STEP 7: tag duplicate category-geography groups
# ----------------------------------------------------------------------------------------
def tag_duplicates(df: pd.DataFrame, table: str, log: QualityLog) -> pd.DataFrame:
    df = df.copy()
    key = df["category_name"].map(norm_name) + " || " + df["geography_name"].map(norm_name)
    df["dup_group_id"] = key.factorize()[0]
    df["dup_group_size"] = key.map(key.value_counts())
    df["replicate_index"] = df.groupby(key).cumcount() + 1
    df["is_replicate"] = df["dup_group_size"] > 1

    groups = (df[df["is_replicate"]].groupby(["category_name", "geography_name"]).size()
              .reset_index(name="rows"))
    for _, g in groups.iterrows():
        log.add("7_duplicates", "info", table, "repeated category-geography",
                f"{g['rows']} rows", category=g["category_name"], geography=g["geography_name"])

    # Exact repeats of the full record (same weights too) would be accidental copies
    if "weight_3" in df.columns:
        exact = df.duplicated(subset=["category_name", "geography_name", "weight_3", "base_weight_3"], keep="first")
        log.add_rows("7_duplicates", "warning", table, df, exact, "exact duplicate record")
    return df


# ----------------------------------------------------------------------------------------
# STEP 8: train / prediction overlap and nearest names
# ----------------------------------------------------------------------------------------
def check_overlap(train: pd.DataFrame, pred: pd.DataFrame, log: QualityLog) -> pd.DataFrame:
    train_names = sorted(train["category_name"].unique())
    pred_names = sorted(pred["category_name"].unique())
    train_norm = {norm_name(n) for n in train_names}
    train_core = {core_name(n): n for n in train_names}

    rows = []
    for p in pred_names:
        scores = [(SequenceMatcher(None, core_name(p), core_name(t)).ratio(), t) for t in train_names]
        best_score, best_name = max(scores)
        if norm_name(p) in train_norm:
            status = "exact_overlap"
            log.add("8_overlap", "error", "pred", "prediction category also in training data", p, category=p)
        elif core_name(p) in train_core:
            status = "same_after_removing_brackets"
            log.add("8_overlap", "warning", "pred", "category matches a training category once brackets are removed",
                    f"'{p}' vs '{train_core[core_name(p)]}'", category=p)
        elif best_score >= NEAR_NAME_THRESHOLD:
            status = "near_name"
            log.add("8_overlap", "info", "pred", "very similar training category name",
                    f"'{p}' vs '{best_name}' ({best_score:.2f})", category=p)
        else:
            status = "no_close_name"
        rows.append({"prediction_category": p, "nearest_training_category": best_name,
                     "name_similarity": round(best_score, 3), "status": status})
    return pd.DataFrame(rows).sort_values("name_similarity", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# STEP 9: reconcile counts with the brief
# ----------------------------------------------------------------------------------------
def reconcile_counts(train: pd.DataFrame, pred: pd.DataFrame, log: QualityLog) -> None:
    if len(train) != EXPECTED_TRAIN_ROWS:
        log.add("9_counts", "warning", "train", "row count differs from brief", f"{len(train)} vs {EXPECTED_TRAIN_ROWS}")
    if len(pred) != EXPECTED_PRED_ROWS:
        log.add("9_counts", "warning", "pred", "row count differs from brief", f"{len(pred)} vs {EXPECTED_PRED_ROWS}")
    geo = train["geography_name"].value_counts().to_dict()
    for g, n in EXPECTED_TRAIN_GEO.items():
        if geo.get(g, 0) != n:
            log.add("9_counts", "warning", "train", "geography count differs from brief",
                    f"{g}: {geo.get(g, 0)} vs {n}")
    if pred["prediction_id"].duplicated().any():
        log.add("9_counts", "error", "pred", "duplicate prediction_id values")
    log.add("9_counts", "info", "train", "summary",
            f"{len(train)} rows, {train['category_name'].nunique()} categories, "
            f"n range {train['n'].min():.0f} to {train['n'].max():.0f}")
    log.add("9_counts", "info", "pred", "summary",
            f"{len(pred)} rows, {pred['category_name'].nunique()} categories")


# ----------------------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Step 1: data audit and cleaning")
    ap.add_argument("--train", type=Path, default=None, help="path to the incidence dataset")
    ap.add_argument("--pred", type=Path, default=None, help="path to the prediction set")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="folder for the output CSVs (default: ask; blank answer = folder of this script)")
    args = ap.parse_args(argv)

    log = QualityLog()

    # 1. Read the input files (ask for the incidence dataset first, then the prediction set)
    train_path = args.train or ask_for_path("Path to the incidence dataset: ")
    pred_path = args.pred or ask_for_path("Path to the prediction set:    ")
    out_dir = args.out_dir or ask_for_output_dir()
    train = load_table(train_path, "incidence_dataset")
    pred = load_table(pred_path, "prediction_set")
    print(f"[1] loaded train {train.shape}, pred {pred.shape}")

    # 2. Validate schema
    train = validate_schema(train, TRAIN_REQUIRED, "train", log)
    pred = validate_schema(pred, PRED_REQUIRED, "pred", log)
    train.insert(0, "row_id", range(len(train)))
    pred["row_id"] = pred["prediction_id"]
    print("[2] schema validated")

    # 3. Target
    train = recompute_target(train, log)
    print("[3] target recomputed")

    # 4. Options
    train = parse_options(train, "train", log)
    pred = parse_options(pred, "pred", log)
    print("[4] options parsed and de-duplicated")

    # 5. Oddities
    train = flag_oddities(train, "train", log)
    pred = flag_oddities(pred, "pred", log)
    print("[5] oddities flagged")

    # 6. Wording differences
    train, wording_train = compare_wording(train, "train", log)
    pred, wording_pred = compare_wording(pred, "pred", log)
    wording_audit = pd.concat([wording_train.assign(table="train"),
                               wording_pred.assign(table="pred")], ignore_index=True)
    print("[6] wording compared across geographies")

    # 7. Duplicate groups
    train = tag_duplicates(train, "train", log)
    pred = tag_duplicates(pred, "pred", log)
    print("[7] duplicate groups tagged")

    # 8. Overlap
    neighbours = check_overlap(train, pred, log)
    print("[8] train/prediction overlap checked")

    # 9. Reconcile
    reconcile_counts(train, pred, log)
    print("[9] counts reconciled")

    # 10. Save
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train_clean.csv", index=False)
    pred.to_csv(out_dir / "pred_clean.csv", index=False)
    wording_audit.to_csv(out_dir / "wording_diff_audit.csv", index=False)
    neighbours.to_csv(out_dir / "name_neighbour_check.csv", index=False)
    qlog = log.frame()
    qlog.to_csv(out_dir / "data_quality_log.csv", index=False)
    print(f"[10] wrote 5 CSV files to {out_dir.resolve()}")

    print("\nData-quality log summary")
    print(qlog.groupby(["severity", "issue"]).size().to_string())
    n_err = int((qlog["severity"] == "error").sum())
    if n_err:
        print(f"\n{n_err} error(s) found: review data_quality_log.csv before modelling.")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())