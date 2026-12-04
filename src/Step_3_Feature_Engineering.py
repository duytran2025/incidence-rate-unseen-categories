#!/usr/bin/env python3
r"""
Step 3: Feature engineering (Tracksuit incidence take-home)
===========================================================

Idea
    The 110 prediction categories have never been surveyed, so everything the model knows about them
    must come from the qualifier itself: how the question is built, what kind of category it is,
    where it is asked, and how it relates to categories we have measured. This script turns that
    information into numeric columns.

    IMPORTANT: no feature in this script uses an incidence value (the outcome). So nothing here can
    leak the answer into validation. The one outcome-based idea in the plan (nearest-neighbour target
    encoding) is only prepared here as a target-free neighbour list; compute the encoding itself in
    Step 5 inside each cross-validation fold.

Inputs (from the earlier steps)
    train_clean.csv            Step 1   833 training rows
    pred_clean.csv             Step 1   110 prediction rows
    train_noise_weights.csv    Step 2   optional: row weights, copied onto the training feature table

Outputs (all CSV, written to a folder called "Step_3_Feature_Engineering" that sits NEXT TO the Step 1 and
Step 2 output folders, e.g.  <base>/Step_1_Cleaned_Data, <base>/Step_2_Noise_Analysis, <base>/Step_3_Feature_Engineering)
    features_train.csv         ids + features + outcome columns + Step 2 weights   (model-ready, train)
    features_pred.csv          ids + the same features                             (model-ready, predict)
    feature_dictionary.csv     what every feature means, how it is built, how gaps are handled
    neighbour_lookup.csv       the 5 most similar TRAINING categories for every category (no outcomes)
    llm_prior_requests.csv     one prompt per unique question, to fill in an LLM prior (optional)
    feature_qa_report.csv      missing values, constant columns, train-vs-prediction shift
    feature_high_correlations.csv   feature pairs that are nearly duplicates
    parse_check.csv            rows to spot-check by hand (recall windows, prices, location flags)

Processing steps (each one is a function below)
    1   Load the Step 1 / Step 2 tables
    2   Identifiers: category key and category family
    3   Wording features        (recall window, open-or-likely, option counts, question type, ...)
    4   Category-name and price features   (gender, premium / luxury, location-specific, price)
    5   Geography features      (one-hot)
    6   Semantic features       (text embedding reduced to 20 columns)
    7   Neighbour features      (similar training categories; family siblings)
    8   LLM prior               (prompts out; answers in; used as a feature, never as the answer)
    9   Assemble the training and prediction tables
    10  Quality checks and hand-check lists
    11  Save

Usage
    python Step_3_Feature_Engineering.py
        Asks for the path of train_clean.csv (Step 1), then for pred_clean.csv, the optional
        train_noise_weights.csv (Step 2) and the output folder. Those default to the neighbouring
        Step 1 / Step 2 folders, so after the first answer you can usually just press Enter.
    python Step_3_Feature_Engineering.py --train-clean A.csv --pred-clean B.csv --weights C.csv
    Options: --out-dir FOLDER   --embeddings tfidf|sbert   --llm-responses FILE

Requires: pandas, numpy, scikit-learn. Optional: sentence-transformers (for --embeddings sbert).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

# ----------------------------------------------------------------------------------------
# Configuration (everything you might want to tweak lives here)
# ----------------------------------------------------------------------------------------
SEED = 42
OUT_FOLDER_NAME = "Step_3_Feature_Engineering"
DEFAULT_TRAIN = Path("Step_1_Cleaned_Data") / "train_clean.csv"             # Step 1 output (relative to this script)
STEP2_FOLDER = "Step_2_Noise_Analysis"                                      # Step 2 output folder name
WEIGHTS_NAME = "train_noise_weights.csv"

N_EMB_COMPONENTS = 20       # number of embedding columns (emb_01 ... emb_20)
N_NEIGHBOURS = 5            # similar training categories kept per category
HIGH_CORR = 0.90            # report feature pairs with |correlation| at or above this
SHIFT_FLAG = 0.5            # flag a feature if train and prediction means differ by > 0.5 train SDs
LLM_PRIOR_CLIP = (0.01, 0.99)   # keep the LLM prior away from 0 and 1 before taking the logit
LLM_RESPONSES_NAME = "llm_prior_responses.csv"

# Rough exchange rates, used ONLY to put price thresholds on one rough scale.
# These are approximations (late 2024); they are not data. Adjust if you prefer.
FX_TO_USD = {"USD": 1.00, "AUD": 0.67, "NZD": 0.62, "CAD": 0.74, "GBP": 1.31}
CURRENCY_BY_GEO = {"United States": "USD", "Australia": "AUD", "New Zealand": "NZD",
                   "Canada": "CAD", "United Kingdom": "GBP"}

TRAIN_REQUIRED = ["row_id", "category_name", "geography_name", "question_text", "q_opts_clean",
                  "dq_opts_clean", "n_q", "n_dq", "includes_open_likely", "open_likely_matches",
                  "dup_group_size", "replicate_index", "n", "incidence", "logit_incidence",
                  "sampling_var_logit"]
PRED_REQUIRED = ["prediction_id", "category_name", "geography_name", "question_text", "q_opts_clean",
                 "dq_opts_clean", "n_q", "n_dq", "includes_open_likely", "open_likely_matches",
                 "dup_group_size", "replicate_index"]
SHARED_COLS = ["table", "row_id", "category_name", "geography_name", "question_text", "q_opts_clean",
               "dq_opts_clean", "n_q", "n_dq", "includes_open_likely", "open_likely_matches",
               "dup_group_size", "replicate_index"]
TARGET_COLS = ["n", "incidence", "logit_incidence", "sampling_var_logit"]
WEIGHT_COLS = ["weight_inv_var", "weight_category_equal", "tau2_used"]


# ----------------------------------------------------------------------------------------
# Feature registry: every feature is described here as it is created, which becomes
# feature_dictionary.csv. The script stops if a column has no description (or vice versa).
# ----------------------------------------------------------------------------------------
class FeatureRegistry:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, name: str, group: str, kind: str, description: str, source: str,
            missing: str = "never missing") -> None:
        self.rows.append({"feature": name, "group": group, "kind": kind, "description": description,
                          "source": source, "missing_values": missing, "uses_outcome": "no"})

    def names(self) -> list[str]:
        return [r["feature"] for r in self.rows]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


# ----------------------------------------------------------------------------------------
# Small text helpers (same logic as Step 1, so category keys and families match)
# ----------------------------------------------------------------------------------------
def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm_name(s: str) -> str:
    """Case-insensitive category key: 'Skincare (Female Only)' -> 'skincare (female only)'."""
    return re.sub(r"\s+", " ", strip_accents(str(s)).casefold().strip())


def core_name(s: str) -> str:
    """Category family: brackets and punctuation removed: 'Skincare (Female Only)' -> 'skincare'."""
    s = norm_name(s)
    s = re.sub(r"\(.*?\)", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def ask_for_file(prompt: str, default: Path) -> Path:
    """Ask for a file path (Enter = default). Repeats until the file exists."""
    while True:
        raw = input(prompt).strip().strip('"').strip("'")
        path = Path(raw).expanduser() if raw else default
        if path.is_file():
            return path
        print(f"  File not found: {path}")


def ask_optional_file(prompt: str, default: Path) -> Path | None:
    """Like ask_for_file, but Enter with no default file means 'skip'."""
    while True:
        raw = input(prompt).strip().strip('"').strip("'")
        if not raw:
            return default if default.is_file() else None
        path = Path(raw).expanduser()
        if path.is_file():
            return path
        print(f"  File not found: {path} (press Enter to skip)")


# ----------------------------------------------------------------------------------------
# STEP 1: load the Step 1 (and optional Step 2) tables
# ----------------------------------------------------------------------------------------
def load_inputs(train_path: Path, pred_path: Path, weights_path: Path | None):
    """
    Returns
        df        train and prediction rows stacked (shared columns only; the 'table' column says which)
        targets   training-only columns: respondents, incidence, logit, sampling variance (+ weights)
    """
    train, pred = pd.read_csv(train_path), pd.read_csv(pred_path)
    for name, frame, need in [("train_clean.csv", train, TRAIN_REQUIRED), ("pred_clean.csv", pred, PRED_REQUIRED)]:
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing columns {missing}. Run Step 1 first.")

    train["table"], pred["table"] = "train", "pred"
    pred["row_id"] = pred["prediction_id"]                     # prediction rows are identified by P001...
    df = pd.concat([train[SHARED_COLS], pred[SHARED_COLS]], ignore_index=True)
    df["row_id"] = df["row_id"].astype(str)
    for c in ["question_text", "q_opts_clean", "dq_opts_clean", "open_likely_matches"]:
        df[c] = df[c].fillna("").astype(str)
    df["includes_open_likely"] = df["includes_open_likely"].astype(str).str.lower().isin(["true", "1"])

    targets = train[["row_id"] + TARGET_COLS].copy()
    targets["row_id"] = targets["row_id"].astype(str)
    if weights_path is not None:                               # optional Step 2 weights
        w = pd.read_csv(weights_path)
        w["row_id"] = w["row_id"].astype(str)
        keep = ["row_id"] + [c for c in WEIGHT_COLS if c in w.columns]
        targets = targets.merge(w[keep], on="row_id", how="left")
        print(f"    Step 2 weights merged ({int(targets['weight_inv_var'].notna().sum())} of {len(targets)} rows)")
    else:
        print("    no Step 2 weights file: training table will have no weight columns")
    print(f"    {int((df.table == 'train').sum())} training rows, {int((df.table == 'pred').sum())} prediction rows")
    return df, targets


# ----------------------------------------------------------------------------------------
# STEP 2: identifiers used to link categories
# ----------------------------------------------------------------------------------------
def add_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    """
    category_key     case-insensitive category name (same category = same key, in every geography)
    category_family  name with brackets removed, so 'Skincare (Female Only)' and 'Skincare (Both Genders)'
                     share a family. Step 4 can group cross-validation folds by this to stop siblings
                     from being split between training and validation.
    """
    df = df.copy()
    df["category_key"] = df["category_name"].map(norm_name)
    df["category_family"] = df["category_name"].map(core_name)
    print(f"    {df['category_key'].nunique()} categories in {df['category_family'].nunique()} families")
    return df


# ----------------------------------------------------------------------------------------
# STEP 3: wording features
# ----------------------------------------------------------------------------------------
WORD_TO_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
               "eight": 8, "nine": 9, "ten": 10, "twelve": 12}
UNIT_IN_MONTHS = {"week": 12 / 52, "month": 1.0, "year": 12.0}
# '12 months', 'two years', ...  (the lookahead skips ages such as '5 years old')
WINDOW_RE = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s*"
                       r"(week|month|year)s?\b(?![- ]old)")
LAST_RE = re.compile(r"\b(?:past|last)\s+(week|month|year)\b")          # 'past year', 'last month'
WHICH_APPLY_RE = re.compile(r"which of the following|which (?:best )?describes|which statements?|"
                            r"which (?:one )?(?:apply|applies)|select all|best describes", re.I)
FUTURE_RE = re.compile(r"\b(?:next|plan(?:ning)? to|intend|going to|likely to|considering|consider)\b", re.I)


def find_windows(text: str) -> list[float]:
    """All time windows in a text, in months, in the order they appear."""
    t = str(text).lower().replace("’", "'")
    found: list[tuple[int, float]] = []
    if "typical month" in t:
        found.append((t.index("typical month"), 1.0))
    for m in WINDOW_RE.finditer(t):
        value = float(WORD_TO_NUM.get(m.group(1), m.group(1)))
        found.append((m.start(), value * UNIT_IN_MONTHS[m.group(2)]))
    for m in LAST_RE.finditer(t):
        found.append((m.start(), UNIT_IN_MONTHS[m.group(1)]))
    return [v for _, v in sorted(found)]


def add_wording_features(df: pd.DataFrame, reg: FeatureRegistry) -> pd.DataFrame:
    df = df.copy()
    q, opts = df["question_text"], df["q_opts_clean"]
    q_win, o_win = q.map(find_windows), opts.map(find_windows)

    # --- recall window (how far back the question asks) ---
    # first window in the question; if the question has none, first window in the options
    df["recall_months"] = [w[0] if w else (o[0] if o else np.nan) for w, o in zip(q_win, o_win)]
    # longest window anywhere (matters for 'which apply' questions that mix e.g. 6 months and 2 years)
    df["recall_months_max"] = [max(w + o) if (w or o) else np.nan for w, o in zip(q_win, o_win)]
    df["log_recall_months"] = np.log(df["recall_months"])
    df["recall_known"] = df["recall_months"].notna().astype(int)
    df["n_windows_in_question"] = q_win.map(lambda w: len(set(w)))
    reg.add("recall_months", "wording", "numeric", "How far back the question asks, in months (first window found).",
            "regex on question_text, then on qualifying options", "blank when no window is stated; see recall_known")
    reg.add("recall_months_max", "wording", "numeric", "Longest window found anywhere in the question or options, in months.",
            "regex on question_text and qualifying options", "blank when no window is stated")
    reg.add("log_recall_months", "wording", "numeric", "Natural log of recall_months (windows span 1 month to 5 years).",
            "log(recall_months)", "blank when recall_months is blank")
    reg.add("recall_known", "wording", "binary", "1 if a recall window could be read from the text.", "recall_months is not blank")
    reg.add("n_windows_in_question", "wording", "count", "Number of different time windows stated in the question text.",
            "regex on question_text")

    # --- answer options ---
    n_open = df["open_likely_matches"].map(lambda s: len([x for x in s.split("|") if x.strip()]))
    df["includes_open_likely"] = df["includes_open_likely"].astype(int)
    df["n_q_core"] = (df["n_q"] - n_open).clip(lower=0)
    df["multi_option_flag"] = (df["n_q_core"] >= 3).astype(int)
    df["which_apply_flag"] = q.str.contains(WHICH_APPLY_RE).astype(int)
    df["grocery_conditional_flag"] = opts.str.lower().str.contains("grocery").astype(int)
    reg.add("includes_open_likely", "wording", "binary",
            "1 if a 'No, but I am open or likely to...' answer also qualifies (expected to raise incidence).",
            "Step 1 column includes_open_likely")
    reg.add("n_q", "wording", "count", "Number of distinct qualifying options (after removing repeats).", "Step 1 column n_q")
    reg.add("n_dq", "wording", "count", "Number of distinct disqualifying options.", "Step 1 column n_dq")
    reg.add("n_q_core", "wording", "count", "Qualifying options excluding the open-or-likely ones.", "n_q minus open-or-likely options")
    reg.add("multi_option_flag", "wording", "binary", "1 if three or more core qualifying options (broad 'any of these' screener).", "n_q_core >= 3")
    reg.add("which_apply_flag", "wording", "binary", "1 if the question is a 'which of the following apply / best describes you' type.",
            "regex on question_text")
    reg.add("grocery_conditional_flag", "wording", "binary",
            "1 if qualifying requires being a household grocery shopper (caps incidence).", "'grocery' in qualifying options")

    # --- other wording characteristics ---
    df["has_note"] = q.str.lower().str.contains(r"\(\s*note").astype(int)
    df["question_n_words"] = q.str.split().str.len()
    df["mentions_future_flag"] = q.str.contains(FUTURE_RE).astype(int)
    reg.add("has_note", "wording", "binary", "1 if the question carries a '(Note: ...)' definition.", "'(note' in question_text")
    reg.add("question_n_words", "wording", "count", "Number of words in the question text including the note.", "question_text")
    reg.add("mentions_future_flag", "wording", "binary", "1 if the question text itself talks about future intent (next, plan to, intend...).",
            "regex on question_text")
    return df


# ----------------------------------------------------------------------------------------
# STEP 4: category-name and price features
# ----------------------------------------------------------------------------------------
PREMIUM_RE = re.compile(r"\b(?:premium|luxury|luxurious|designer|high[- ]end|upmarket|boutique)\b", re.I)
MIDPRICE_RE = re.compile(r"\b(?:mid[- ]?priced|mid[- ]?range|mid[- ]?tier|mid[- ]?market)\b", re.I)
WOMEN_RE = re.compile(r"\b(?:women|womens|ladies|female|girls?)\b", re.I)
MEN_RE = re.compile(r"\b(?:men|mens|male|gents|boys?)\b", re.I)
LOCATION_RE = re.compile(r"\b(?:domestic|local|locally|regional|australia|australian|aussie|new zealand|nz|kiwi|"
                         r"kiwisaver|tasmania|tasmanian|british|britain|uk|u\.s\.|usa|united states|"
                         r"american|canada|canadian)\b", re.I)
# '$50USD', 'USD$5000', '£10', '$20' ...
PRICE_RE = re.compile(r"(?:\b(usd|aud|nzd|cad|gbp)\s*)?([$£])\s?(\d[\d,]*(?:\.\d+)?)(?:\s*(usd|aud|nzd|cad|gbp)\b)?", re.I)
UPPER_LIMIT_RE = re.compile(r"(less than|under|below|up to|no more than|at most)", re.I)


def parse_price(question: str, options: str, geography: str):
    """First price threshold in the question (else the options): (amount, currency, is_upper_limit)."""
    for text in (question, options):
        m = PRICE_RE.search(str(text))
        if not m:
            continue
        amount = float(m.group(3).replace(",", ""))
        tag = (m.group(1) or m.group(4) or "").upper()
        if m.group(2) == "£":
            currency = "GBP"
        elif tag:
            currency = tag
        else:                                   # a bare '$': use the geography's own dollar
            geo_currency = CURRENCY_BY_GEO.get(geography, "USD")
            currency = geo_currency if geo_currency != "GBP" else "USD"
        before = str(text)[max(0, m.start() - 30):m.start()]
        return amount, currency, int(bool(UPPER_LIMIT_RE.search(before)))
    return np.nan, "", 0


def add_name_and_price_features(df: pd.DataFrame, reg: FeatureRegistry) -> pd.DataFrame:
    df = df.copy()
    name = df["category_name"].str.lower().str.replace("’", "'", regex=False)
    name_no_brackets = name.str.replace(r"\(.*?\)", " ", regex=True)
    q = df["question_text"]

    # --- gender ---
    df["gender_female_only"] = name.str.contains(r"\(\s*female only\s*\)").astype(int)
    df["gender_male_only"] = name.str.contains(r"\(\s*male only\s*\)").astype(int)
    df["gender_both_genders"] = name.str.contains(r"\(\s*both genders\s*\)").astype(int)
    df["name_mentions_women"] = name_no_brackets.str.contains(WOMEN_RE).astype(int)
    df["name_mentions_men"] = name_no_brackets.str.contains(MEN_RE).astype(int)
    reg.add("gender_female_only", "category_name", "binary", "Category name is tagged '(Female only)'.", "regex on category_name")
    reg.add("gender_male_only", "category_name", "binary", "Category name is tagged '(Male only)'.", "regex on category_name")
    reg.add("gender_both_genders", "category_name", "binary", "Category name is tagged '(Both genders)'.", "regex on category_name")
    reg.add("name_mentions_women", "category_name", "binary", "Name mentions women/ladies/female outside any bracket tag.", "regex on category_name")
    reg.add("name_mentions_men", "category_name", "binary", "Name mentions men/male outside any bracket tag.", "regex on category_name")

    # --- price positioning (words) ---
    df["premium_luxury_flag"] = name.str.contains(PREMIUM_RE).astype(int)
    df["premium_in_question_flag"] = q.str.contains(PREMIUM_RE).astype(int)
    df["midprice_flag"] = name.str.contains(MIDPRICE_RE).astype(int)
    reg.add("premium_luxury_flag", "category_name", "binary", "Name says premium / luxury / designer / high-end.", "regex on category_name")
    reg.add("premium_in_question_flag", "category_name", "binary", "Question or note says premium / luxury / designer.", "regex on question_text")
    reg.add("midprice_flag", "category_name", "binary", "Name says mid-priced / mid-range.", "regex on category_name")

    # --- location-specific wording ---
    df["location_specific_flag"] = (name + " " + q.str.lower()).str.contains(LOCATION_RE).astype(int)
    reg.add("location_specific_flag", "category_name", "binary",
            "Category or question names a place or says domestic/local (narrows the audience). Heuristic: spot-check parse_check.csv.",
            "regex on category_name and question_text")

    # --- price thresholds written in the question (e.g. 'USD$5000 per person', 'AUD$20+') ---
    parsed = [parse_price(a, b, g) for a, b, g in zip(q, df["q_opts_clean"], df["geography_name"])]
    df["price_amount_local"] = [p[0] for p in parsed]
    df["price_currency"] = [p[1] for p in parsed]
    df["has_price_threshold"] = df["price_amount_local"].notna().astype(int)
    fx = df["price_currency"].map(FX_TO_USD)
    df["price_threshold_usd_approx"] = df["price_amount_local"] * fx
    df["log_price_threshold_usd"] = np.log(df["price_threshold_usd_approx"])
    df["price_is_upper_limit"] = [p[2] for p in parsed]
    reg.add("has_price_threshold", "price", "binary", "1 if a price threshold is written in the question.", "regex on question_text / options")
    reg.add("price_threshold_usd_approx", "price", "numeric",
            "The threshold converted to USD with rough fixed rates (for ordering only).", "regex + FX_TO_USD in this script",
            "blank when no price is written")
    reg.add("log_price_threshold_usd", "price", "numeric", "Natural log of price_threshold_usd_approx.", "log(price_threshold_usd_approx)",
            "blank when no price is written")
    reg.add("price_is_upper_limit", "price", "binary", "1 if the threshold is a ceiling ('less than $400'), 0 if a floor or absent.",
            "regex near the price")
    print(f"    price thresholds found in {int(df['has_price_threshold'].sum())} rows; "
          f"location-specific flag on {int(df['location_specific_flag'].sum())} rows")
    return df


# ----------------------------------------------------------------------------------------
# STEP 5: geography
# ----------------------------------------------------------------------------------------
def add_geography_features(df: pd.DataFrame, reg: FeatureRegistry) -> pd.DataFrame:
    """One 0/1 column per country. (Drop one of them in linear models to avoid a redundant column.)"""
    df = df.copy()
    for geo in sorted(df["geography_name"].unique()):
        col = "geo_" + re.sub(r"[^a-z0-9]+", "_", geo.lower()).strip("_")
        df[col] = (df["geography_name"] == geo).astype(int)
        reg.add(col, "geography", "binary", f"1 if the row is for {geo}.", "geography_name")
    return df


# ----------------------------------------------------------------------------------------
# STEP 6: semantic features (what is this category about?)
# ----------------------------------------------------------------------------------------
def load_sbert():
    from sentence_transformers import SentenceTransformer           # optional dependency
    return SentenceTransformer("all-MiniLM-L6-v2")


def add_semantic_features(df: pd.DataFrame, method: str, reg: FeatureRegistry) -> pd.DataFrame:
    """
    Turns 'category name + question text' into 20 numbers that place similar categories close together.
        tfidf  words and word pairs, weighted by rarity, compressed with TruncatedSVD (always available)
        sbert  a sentence-embedding model, compressed with PCA (better meaning; needs sentence-transformers)
    No incidence values are used, and the compression is fitted on the text of all 943 rows, which is
    allowed because the prediction text is known at prediction time.
    """
    df = df.copy()
    texts = (df["category_name"] + ". " + df["question_text"]).tolist()
    if method == "sbert":
        try:
            vectors = load_sbert().encode(texts, normalize_embeddings=True, show_progress_bar=False)
            reducer = PCA(n_components=min(N_EMB_COMPONENTS, vectors.shape[1] - 1), random_state=SEED)
        except Exception as e:                                     # not installed / no internet
            print(f"    sbert unavailable ({type(e).__name__}); falling back to tfidf")
            method = "tfidf"
    if method == "tfidf":
        # max_df=0.5 drops words in over half the rows ('past', 'months', 'purchased'), so what is left is topic
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_df=0.5, min_df=2)
        vectors = tfidf.fit_transform(texts)
        reducer = TruncatedSVD(n_components=min(N_EMB_COMPONENTS, vectors.shape[1] - 1), random_state=SEED)
    Z = reducer.fit_transform(vectors)
    explained = float(np.sum(reducer.explained_variance_ratio_))
    for i in range(Z.shape[1]):
        col = f"emb_{i + 1:02d}"
        df[col] = Z[:, i]
        reg.add(col, "semantic", "numeric",
                f"Component {i + 1} of a {Z.shape[1]}-component {method} text embedding of category name + question.",
                f"{method} embedding of category_name + question_text (no outcomes used)")
    print(f"    {Z.shape[1]} {method} components, explaining {explained:.0%} of the text variation")
    df.attrs["embedding_method"] = method
    return df


# ----------------------------------------------------------------------------------------
# STEP 7: neighbour features (which measured categories does this one resemble?)
# ----------------------------------------------------------------------------------------
def name_vectors(names: list[str], method: str):
    """Unit-length vectors for category names, so that a dot product is the cosine similarity."""
    if method == "sbert":
        try:
            return load_sbert().encode(names, normalize_embeddings=True, show_progress_bar=False)
        except Exception:
            pass
    # character 3-5-grams cope with plurals and word forms ('spirit' ~ 'spirits')
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(names)


def add_neighbour_features(df: pd.DataFrame, method: str, reg: FeatureRegistry):
    """
    For every category, find the most similar TRAINING categories by name (a training category is never
    its own neighbour). This is target-free: it lists neighbours but does not look at their incidence.
    Step 5 can use the list to build a neighbour-average outcome INSIDE each fold.
    Also returns simple features: how close the nearest neighbour is, and whether a family sibling exists.

    Limit: the default (tfidf) similarity compares LETTERS in names, so 'Premium Cat Food' finds
    'Cat Food' and 'Premium Dog Food', but 'White Spirits' cannot find 'Gin' or 'Vodka'. Run with
    --embeddings sbert for similarity by meaning, and use nn_top1_similarity as a warning light:
    a low value means the neighbour list is not trustworthy for that category.
    """
    df = df.copy()
    cats = (df.groupby("category_key", as_index=False)
              .agg(category_name=("category_name", "first"), category_family=("category_family", "first"),
                   table=("table", "first")))
    V = name_vectors(cats["category_family"].tolist(), method)           # family name: brackets ignored
    train_pos = np.where(cats["table"] == "train")[0]                    # row numbers of training categories
    S = V @ V[train_pos].T
    S = S.toarray() if sparse.issparse(S) else np.asarray(S)
    own_col = {cat_i: j for j, cat_i in enumerate(train_pos)}            # where a training category sits in S

    lookup, feats = [], []
    train_family = cats.iloc[train_pos]["category_family"].to_numpy()
    train_key = cats.iloc[train_pos]["category_key"].to_numpy()
    for i, c in cats.iterrows():
        sims = S[i].copy()
        if i in own_col:
            sims[own_col[i]] = -np.inf                                   # exclude itself
        top = np.argsort(-sims)[:N_NEIGHBOURS]
        for rank, j in enumerate(top, start=1):
            lookup.append({"category_name": c["category_name"], "category_key": c["category_key"],
                           "table": c["table"], "category_family": c["category_family"], "rank": rank,
                           "neighbour_category": cats.iloc[train_pos[j]]["category_name"],
                           "neighbour_family": train_family[j], "similarity": round(float(sims[j]), 4),
                           "same_family": bool(train_family[j] == c["category_family"])})
        siblings = int(np.sum((train_family == c["category_family"]) & (train_key != c["category_key"])))
        feats.append({"category_key": c["category_key"], "nn_top1_similarity": float(sims[top[0]]),
                      "nn_topk_mean_similarity": float(np.mean(sims[top])),
                      "family_siblings_in_train": siblings, "has_family_sibling_in_train": int(siblings > 0)})

    df = df.merge(pd.DataFrame(feats), on="category_key", how="left")
    reg.add("nn_top1_similarity", "neighbour", "numeric",
            "Name similarity (0 to 1) to the single most similar OTHER training category. Low = no close relative.",
            "cosine similarity of category-family names")
    reg.add("nn_topk_mean_similarity", "neighbour", "numeric", f"Mean similarity to the {N_NEIGHBOURS} most similar other training categories.",
            "cosine similarity of category-family names")
    reg.add("family_siblings_in_train", "neighbour", "count",
            "Number of other training categories in the same family (e.g. 'Skincare' for 'Skincare (Female Only)').",
            "category_family match")
    reg.add("has_family_sibling_in_train", "neighbour", "binary", "1 if at least one other training category shares the family.",
            "family_siblings_in_train > 0")
    n_pred = (cats["table"] == "pred").sum()
    with_sib = int(df.loc[df["table"] == "pred", ["category_key", "has_family_sibling_in_train"]]
                   .drop_duplicates("category_key")["has_family_sibling_in_train"].sum())
    print(f"    {int(n_pred)} prediction categories; {with_sib} of them have a family sibling in the training set")
    return df, pd.DataFrame(lookup)


# ----------------------------------------------------------------------------------------
# STEP 8: LLM prior (prompts out, answers in)
# ----------------------------------------------------------------------------------------
def make_prior_key(category_key: str, geography: str, question: str) -> str:
    """A short stable id for 'this category + country + question wording'."""
    return hashlib.md5(f"{category_key}||{geography}||{question}".encode("utf-8")).hexdigest()[:12]


SCI_RE = re.compile(r"^(\d)(?:\.(\d+))?[eE]([+-]?\d+)$")        # e.g. 4.38E+95


def repair_prior_keys(keys: pd.Series, expected: set[str]) -> tuple[pd.Series, int]:
    """
    A prior_key is a 12-character hex code. If it happens to contain only digits, or digits with a single
    'e', Google Sheets / Excel turn it into a NUMBER when the file is opened and saved:
        '006951394493' -> '6951394493'   (leading zeros lost)
        '438455794e87' -> '4.38E+95'     (read as scientific notation, digits lost)
    This puts such keys back by matching them to the keys this run expects. A key is only repaired
    when exactly one expected key fits; anything else is left alone and reported as unmatched.
    Returns the repaired keys and how many were repaired.
    """
    keys = keys.astype(str).str.strip()
    unused = [e for e in expected if e not in set(keys)]            # expected keys with no answer yet
    mapping: dict[str, str] = {}
    for k in keys[~keys.isin(expected)].unique():
        candidates = []
        if k.isdigit() and len(k) < 12:                              # lost leading zeros
            candidates = [e for e in unused if e == k.zfill(12)]
        m = SCI_RE.match(k)
        if m:                                                        # scientific notation
            decimals = len(m.group(2) or "")
            target = f"{m.group(1)}.{m.group(2)}E{int(m.group(3)):+03d}" if decimals else f"{m.group(1)}E{int(m.group(3)):+03d}"
            candidates = [e for e in unused if re.fullmatch(r"\d+e\d+", e)
                          and f"{float(e):.{decimals}E}" == target]
        if len(candidates) == 1:
            mapping[k] = candidates[0]
    return keys.replace(mapping), len(mapping)


def build_prompt(r: pd.Series) -> str:
    return (f"Adults in {r['geography_name']} are asked a screening question in a market-research survey.\n"
            f"Category: {r['category_name']}\n"
            f"Question: {r['question_text']}\n"
            f"Answers that qualify: {r['q_opts_clean']}\n"
            f"Answers that do not qualify: {r['dq_opts_clean']}\n\n"
            f"Roughly what percentage of adults in {r['geography_name']} would give a qualifying answer? "
            f"Reply with a single number from 0 to 100 and nothing else.")


def add_llm_prior(df: pd.DataFrame, responses_path: Path | None, reg: FeatureRegistry):
    """
    Writes one prompt per unique question. The prompts contain NO incidence numbers from the data, so the
    prior stays independent of the outcomes. Answer the prompts with any LLM (a one-off API key, or by
    hand), save them as llm_prior_responses.csv with columns  prior_key, llm_prior_pct  (0 to 100), and
    re-run: the answers are then added as features. Keeping them in a file makes the run reproducible.
    """
    df = df.copy()
    df["prior_key"] = [make_prior_key(k, g, q) for k, g, q in zip(df["category_key"], df["geography_name"], df["question_text"])]
    requests = df.drop_duplicates("prior_key")[["prior_key", "category_name", "geography_name", "question_text",
                                                "q_opts_clean", "dq_opts_clean"]].copy()
    requests["prompt"] = requests.apply(build_prompt, axis=1)

    if responses_path is None or not responses_path.is_file():
        print(f"    no {LLM_RESPONSES_NAME} found: {len(requests)} prompts written, LLM-prior features skipped this run")
        return df, requests
    resp = pd.read_csv(responses_path, dtype={"prior_key": str})     # read keys as text, never as numbers
    if not {"prior_key", "llm_prior_pct"} <= set(resp.columns):
        raise ValueError(f"{responses_path.name} needs the columns prior_key and llm_prior_pct")
    resp["prior_key"], n_repaired = repair_prior_keys(resp["prior_key"], set(requests["prior_key"]))
    if n_repaired:
        print(f"    repaired {n_repaired} prior_key(s) that a spreadsheet had turned into numbers")
    unmatched = int((~resp["prior_key"].isin(set(requests["prior_key"]))).sum())
    unanswered = int((~requests["prior_key"].isin(set(resp["prior_key"]))).sum())
    if unmatched or unanswered:
        print(f"    WARNING: {unmatched} answer key(s) match no prompt; {unanswered} prompt(s) have no answer "
              f"(see llm_prior_requests.csv; keys must be saved as plain text)")
    resp = resp.drop_duplicates("prior_key")[["prior_key", "llm_prior_pct"]]
    resp["llm_prior_pct"] = pd.to_numeric(resp["llm_prior_pct"], errors="coerce")
    df = df.merge(resp, on="prior_key", how="left")
    df["llm_prior"] = (df["llm_prior_pct"] / 100).clip(*LLM_PRIOR_CLIP)
    df["llm_prior_logit"] = np.log(df["llm_prior"] / (1 - df["llm_prior"]))
    df["llm_prior_available"] = df["llm_prior"].notna().astype(int)
    reg.add("llm_prior", "llm_prior", "numeric", "An LLM's guess (0 to 1) of the share of adults in that country who qualify.",
            f"{LLM_RESPONSES_NAME} (model answers to llm_prior_requests.csv)", "blank when no answer was supplied")
    reg.add("llm_prior_logit", "llm_prior", "numeric", "Logit of llm_prior.", "logit(llm_prior)", "blank when no answer was supplied")
    reg.add("llm_prior_available", "llm_prior", "binary", "1 if an LLM prior was supplied for the row.", "llm_prior is not blank")
    print(f"    LLM prior found for {int(df['llm_prior_available'].sum())} of {len(df)} rows")
    return df, requests


# ----------------------------------------------------------------------------------------
# STEP 9: assemble the training and prediction tables
# ----------------------------------------------------------------------------------------
ID_COLS = ["row_id", "category_name", "geography_name", "category_family", "dup_group_size", "replicate_index", "prior_key"]


def assemble(df: pd.DataFrame, targets: pd.DataFrame, reg: FeatureRegistry):
    feats = [f for f in reg.names() if f in df.columns]
    # every feature must be documented, and every documented feature must exist
    undocumented = [c for c in df.columns if c in feats and c not in reg.names()]
    missing = [f for f in reg.names() if f not in df.columns]
    assert not undocumented and not missing, f"dictionary mismatch: undocumented={undocumented}, missing={missing}"

    train = df[df["table"] == "train"][ID_COLS + feats].merge(targets, on="row_id", how="left")
    pred = df[df["table"] == "pred"][ID_COLS + feats].copy()
    pred.insert(0, "prediction_id", pred["row_id"])
    print(f"    {len(feats)} features; training table {train.shape}, prediction table {pred.shape}")
    return train, pred, feats


# ----------------------------------------------------------------------------------------
# STEP 10: quality checks and hand-check lists
# ----------------------------------------------------------------------------------------
def quality_report(train: pd.DataFrame, pred: pd.DataFrame, reg: FeatureRegistry):
    rows = []
    for f in reg.names():
        a, b = train[f].astype(float), pred[f].astype(float)
        sd = a.std()
        smd = (b.mean() - a.mean()) / sd if sd and sd > 0 else np.nan
        flags = []
        if a.nunique(dropna=True) <= 1:
            flags.append("constant_in_train")
        if max(a.isna().mean(), b.isna().mean()) > 0.20:
            flags.append("over_20pct_missing")
        if pd.notna(smd) and abs(smd) > SHIFT_FLAG:
            flags.append("train_vs_pred_shift")
        rows.append({"feature": f, "group": next(r["group"] for r in reg.rows if r["feature"] == f),
                     "missing_train": int(a.isna().sum()), "missing_pred": int(b.isna().sum()),
                     "pct_missing_train": round(100 * a.isna().mean(), 1), "pct_missing_pred": round(100 * b.isna().mean(), 1),
                     "n_unique_train": int(a.nunique(dropna=True)), "mean_train": a.mean(), "sd_train": sd,
                     "mean_pred": b.mean(), "shift_in_train_sds": smd, "flags": ", ".join(flags)})
    report = pd.DataFrame(rows).round(4)

    # near-duplicate features (embedding and country columns are excluded: they are built to be separate)
    cols = [f for f in reg.names() if not f.startswith(("emb_", "geo_")) and train[f].astype(float).std() > 0]
    corr = train[cols].astype(float).corr()
    pairs = [{"feature_a": a, "feature_b": b, "correlation": round(corr.loc[a, b], 3)}
             for i, a in enumerate(cols) for b in cols[i + 1:] if abs(corr.loc[a, b]) >= HIGH_CORR]
    pairs = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "correlation"])
    flagged = report[report["flags"] != ""]
    print(f"    {len(flagged)} feature(s) flagged in feature_qa_report.csv; {len(pairs)} highly correlated pair(s)")
    return report, pairs


def build_parse_check(df: pd.DataFrame) -> pd.DataFrame:
    """Rows to read by hand: the parsers are rule-based, so check what they actually did."""
    base = ["table", "row_id", "category_name", "geography_name"]
    parts = []

    def take(mask, check_type, value_col, n=None):
        sub = df.loc[mask, base + [value_col, "question_text"]].drop_duplicates(["category_name", "geography_name", "question_text"])
        if n and len(sub) > n:
            sub = sub.sample(n, random_state=SEED)
        sub = sub.rename(columns={value_col: "parsed_value"})
        sub.insert(0, "check_type", check_type)
        parts.append(sub)

    take(df["recall_known"] == 0, "recall_window_not_found", "recall_months")
    take(df["recall_known"] == 1, "recall_window_sample", "recall_months", 25)
    take(df["has_price_threshold"] == 1, "price_found", "price_threshold_usd_approx")
    take(df["location_specific_flag"] == 1, "location_specific_flag", "location_specific_flag", 40)
    take(df["which_apply_flag"] == 1, "which_apply_flag", "which_apply_flag", 20)
    out = pd.concat(parts, ignore_index=True)
    out["question_text"] = out["question_text"].str.slice(0, 300)
    print(f"    recall window not found for {int((df['recall_known'] == 0).sum())} rows "
          f"({df.loc[df['recall_known'] == 0, 'category_name'].nunique()} categories): read them in parse_check.csv")
    return out


# ----------------------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Step 3: feature engineering")
    ap.add_argument("--train-clean", type=Path, default=None, help="train_clean.csv from Step 1")
    ap.add_argument("--pred-clean", type=Path, default=None, help="pred_clean.csv from Step 1")
    ap.add_argument("--weights", type=Path, default=None, help="train_noise_weights.csv from Step 2 (optional)")
    ap.add_argument("--out-dir", type=Path, default=None, help=f"output folder (default: '{OUT_FOLDER_NAME}' next to the Step 1 output folder)")
    ap.add_argument("--embeddings", choices=["tfidf", "sbert"], default="tfidf", help="text embedding method")
    ap.add_argument("--llm-responses", type=Path, default=None, help=f"answers to the LLM prompts (default: <out-dir>/{LLM_RESPONSES_NAME})")
    args = ap.parse_args(argv)

    here = Path(__file__).resolve().parent

    # The Step 1 file is the anchor: the other files and the output folder are found relative to it.
    #   <base>/Step_1_Cleaned_Data/train_clean.csv         (Step 1)
    #   <base>/Step_2_Noise_Analysis/train_noise_weights.csv  (Step 2)
    #   <base>/Step_3_Feature_Engineering/                 (this step: created next to the two above)
    default_train = here / DEFAULT_TRAIN
    train_path = args.train_clean or ask_for_file(f"Path to train_clean.csv from Step 1 (Enter = {default_train}): ", default_train)
    base_dir = train_path.resolve().parent.parent
    default_pred = train_path.parent / "pred_clean.csv"
    default_weights = base_dir / STEP2_FOLDER / WEIGHTS_NAME
    pred_path = args.pred_clean or ask_for_file(f"Path to pred_clean.csv from Step 1  (Enter = {default_pred}): ", default_pred)
    weights_path = args.weights or ask_optional_file(
        f"Path to train_noise_weights.csv from Step 2 (Enter = {default_weights}, or skip if absent): ", default_weights)
    default_out = base_dir / OUT_FOLDER_NAME
    if args.out_dir:
        out_dir = args.out_dir
    else:
        raw = input(f"Folder to save the output files (Enter = {default_out}): ").strip().strip('"').strip("'")
        out_dir = Path(raw).expanduser() if raw else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = args.llm_responses or out_dir / LLM_RESPONSES_NAME
    reg = FeatureRegistry()

    print("[1] load");                  df, targets = load_inputs(train_path, pred_path, weights_path)
    print("[2] identifiers");           df = add_identifiers(df)
    print("[3] wording features");      df = add_wording_features(df, reg)
    print("[4] name and price features"); df = add_name_and_price_features(df, reg)
    print("[5] geography");             df = add_geography_features(df, reg)
    print("[6] semantic features");     df = add_semantic_features(df, args.embeddings, reg)
    print("[7] neighbour features");    df, neighbours = add_neighbour_features(df, df.attrs.get("embedding_method", args.embeddings), reg)
    print("[8] LLM prior");             df, llm_requests = add_llm_prior(df, responses_path, reg)
    print("[9] assemble");              train, pred, feats = assemble(df, targets, reg)
    print("[10] quality checks");       qa, corr_pairs = quality_report(train, pred, reg); parse_check = build_parse_check(df)

    print("[11] save")
    train.to_csv(out_dir / "features_train.csv", index=False)
    pred.to_csv(out_dir / "features_pred.csv", index=False)
    reg.frame().to_csv(out_dir / "feature_dictionary.csv", index=False)
    neighbours.to_csv(out_dir / "neighbour_lookup.csv", index=False)
    llm_requests.to_csv(out_dir / "llm_prior_requests.csv", index=False)
    qa.to_csv(out_dir / "feature_qa_report.csv", index=False)
    corr_pairs.to_csv(out_dir / "feature_high_correlations.csv", index=False)
    parse_check.to_csv(out_dir / "parse_check.csv", index=False)
    print(f"    wrote 8 CSV files to {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
