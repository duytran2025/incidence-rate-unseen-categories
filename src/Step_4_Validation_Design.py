#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
==============================================================================================
STEP 4 - VALIDATION DESIGN
Tracksuit Senior Data Scientist take-home: predict incidence for unseen category-geographies
==============================================================================================

WHY THIS STEP EXISTS
--------------------
The prediction set contains ONLY categories that never appear in the training data. So the
only honest test of a model is one where whole categories are hidden from it. A random split
of rows would put sibling rows (same category in another country, repeat measurements of the
same category-geography) on both sides of the split. The model would then look far better than
it will on the real task. Choosing and justifying the split is itself assessed in the brief.

WHAT THE SCRIPT DOES (8 steps, each prints what it did and what it saved)
-------------------------------------------------------------------------
  1. LOAD          read the Step 3 feature table (+ feature dictionary, neighbour lookup)
  2. GROUPS        decide which rows belong together:  category  /  family cluster  /  geography
  3. FOLDS         build the cross-validation folds ONCE and store the fold IDs
  4. LEAK CHECK    prove that no category (or cluster) sits on both sides of a split
  5. PRE-REGISTER  write down the expected error BEFORE any model is scored
  6. BASELINES     score simple baselines on every scheme, with 80% intervals
  7. SCORECARD     MAE, RMSE, coverage, width, interval score, threshold accuracy
  8. DIAGNOSE      where is the error large? does it beat the noise floor? check the hypotheses

THE FOUR SPLIT SCHEMES
----------------------
  primary_category   Repeated grouped K-fold, group = category. Mirrors the real task exactly.
  family_cluster     Group = cluster of similar category names (e.g. Premium Dog Food + Premium
                     Cat Food). Stress test: how much does accuracy rely on a close sibling?
  geography_holdout  Hold out one whole country at a time. Tests transfer across geographies.
                     (The same categories still appear in other countries, so this is a test of
                     geography transfer, not of unseen categories.)
  random_row_LEAKY   Ordinary random row split. NOT a valid test. It is run only to SHOW how much
                     a leaky split flatters a model, which is the argument for grouping.

INPUTS  (from Step 3, folder "Step_3_Feature_Engineering")
  features_train.csv      one row per training category-geography, with features, target, weights
  feature_dictionary.csv  which column is which kind of feature
  neighbour_lookup.csv    name-similar categories (used to build the family clusters)

OUTPUTS (folder "Step_4_Validation_Design")
  fold_assignments.csv    THE fold IDs (one column per scheme/repeat). Step 5 and 6 must reuse it.
  fold_summary.csv        rows and categories in every fold
  leakage_check.csv       proof that grouped schemes share no category / cluster across the split
  representativeness_check.csv  is the validation population as hard as the prediction set?
  noise_floor.csv         the best MAE any model could reach, from the Step 2 noise estimate
  pre_registration.csv    the expected error, written before scoring (with timestamp + hash)
  cv_predictions.csv      every out-of-fold prediction and interval, per scheme/repeat/model
  cv_scorecard.csv        the scorecard per scheme and model
  error_breakdown.csv     error by neighbour similarity, geography, sample size, and so on
  hypothesis_check.csv    pre-registered hypotheses vs what the baselines show
  validation_report.txt   plain-English summary of the design and the result

HOW TO RUN
  python Step_4_Validation_Design.py
  (it asks for the path to features_train.csv, then the output folder; Enter accepts a default)
  or:  python Step_4_Validation_Design.py --features-train "<path>" --out-dir "<folder>"
==============================================================================================
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import unicodedata
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------------------------------
# SETTINGS - everything you might want to change is here
# ----------------------------------------------------------------------------------------------
SEED = 42                      # master random seed (fold building and the inner interval folds)
N_FOLDS = 5                    # K in K-fold
N_REPEATS_PRIMARY = 5          # repeats of the primary scheme (more repeats = steadier estimate)
N_REPEATS_OTHER = 3            # repeats for the family-cluster and leaky random schemes
INNER_FOLDS = 3                # inner folds used to measure residuals for the baseline intervals
INTERVAL_LEVEL = 0.80          # the brief asks for 80% intervals
CLUSTER_SIMILARITY = 0.60      # name similarity at or above this joins two categories in a cluster
MIN_GEO_ROWS = 30              # geographies with fewer rows are listed but not held out (Canada = 12)
SALES_THRESHOLDS = [0.10, 0.25, 0.50]   # brief's example: 10% is "too low to sell"; real cutoff unknown
RIDGE_ALPHA = 30.0             # fixed ridge strength for the reference models (Step 5 tunes it properly)
MAE_FACTOR = float(np.sqrt(2 / np.pi))  # 0.798: mean absolute value of a normal = 0.798 x its SD

# Pre-registered expectations, taken from the plan. They are written to disk BEFORE scoring.
EXPECTED_MAE_LOW = 0.08        # hypothesis: final model grouped-CV MAE lands between 0.08 ...
EXPECTED_MAE_HIGH = 0.10       # ... and 0.10
NAIVE_MAE = 0.17               # hypothesis: predicting the global mean gives MAE of about 0.17
NAIVE_TOLERANCE = 0.02         # how close the observed naive MAE must be for "supported"

SCHEME_PRIMARY = "primary_category"
SCHEME_FAMILY = "family_cluster"
SCHEME_GEO = "geography_holdout"
SCHEME_RANDOM = "random_row_LEAKY"
SCHEME_ORDER = {SCHEME_PRIMARY: 0, SCHEME_FAMILY: 1, SCHEME_GEO: 2, SCHEME_RANDOM: 3}

REQUIRED_COLS = ["row_id", "category_name", "geography_name", "category_family", "incidence",
                 "logit_incidence", "n", "sampling_var_logit", "weight_inv_var", "tau2_used",
                 "nn_top1_similarity", "has_family_sibling_in_train"]


# ----------------------------------------------------------------------------------------------
# SMALL HELPERS
# ----------------------------------------------------------------------------------------------
def banner(num: int, title: str, purpose: str) -> None:
    print("\n" + "=" * 94)
    print(f"STEP {num}: {title}")
    print(f"  Purpose: {purpose}")
    print("=" * 94)


def norm_name(s: str) -> str:
    """Same normalisation as Steps 1 and 3: strip accents, lower-case, collapse spaces."""
    s = "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.casefold().strip())


def clean_path(raw: str) -> Path:
    return Path(raw.strip().strip('"').strip("'")).expanduser()


def ask_for_file(prompt: str, default: Path) -> Path:
    """Ask for a file path; Enter accepts the default; keep asking until the file exists."""
    while True:
        raw = input(prompt).strip()
        path = clean_path(raw) if raw else default
        if path.is_file():
            return path
        print(f"    File not found: {path}\n    Please try again.")


def save(df: pd.DataFrame, out_dir: Path, name: str, note: str) -> None:
    df.to_csv(out_dir / name, index=False)
    print(f"    saved {name:<24} {len(df):>6} rows  - {note}")


# ==============================================================================================
# STEP 1 - LOAD
# ==============================================================================================
def load_inputs(features_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    banner(1, "LOAD", "read the Step 3 feature table, its dictionary and the neighbour lookup")
    df = pd.read_csv(features_path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"features_train.csv is missing columns {missing}. Re-run Step 3 first.")
    df = df.reset_index(drop=True)
    print(f"    features_train.csv       : {len(df)} rows, {df['category_name'].nunique()} categories, "
          f"{df['geography_name'].nunique()} geographies")

    dict_path = features_path.parent / "feature_dictionary.csv"
    if not dict_path.is_file():
        raise FileNotFoundError(f"feature_dictionary.csv not found next to features_train.csv ({dict_path})")
    fdict = pd.read_csv(dict_path)
    print(f"    feature_dictionary.csv   : {len(fdict)} features in groups {sorted(fdict['group'].unique())}")

    nb_path = features_path.parent / "neighbour_lookup.csv"
    nb = pd.read_csv(nb_path) if nb_path.is_file() else None
    print("    neighbour_lookup.csv     : " + (f"{len(nb)} pairs" if nb is not None
                                               else "NOT FOUND - family clusters will use category_family only"))
    print("  Output of this step: the three tables in memory (nothing saved yet).")
    return df, fdict, nb


# ==============================================================================================
# STEP 2 - GROUPS
# ==============================================================================================
def build_groups(df: pd.DataFrame, nb: pd.DataFrame | None) -> pd.DataFrame:
    banner(2, "GROUPS", "decide which rows must always stay on the same side of a split")
    df = df.copy()

    # (a) category group: every row of one category (all geographies, all repeat measurements)
    df["category_key"] = df["category_name"].map(norm_name)

    # (b) family cluster: categories whose NAMES are alike are joined, so a near-twin such as
    #     "Premium Cat Food" cannot sit in training while "Premium Dog Food" is being tested.
    #     Method: union-find over (i) shared category_family and (ii) name pairs from the
    #     neighbour lookup with similarity >= CLUSTER_SIMILARITY.
    cats = sorted(df["category_key"].unique())
    parent = {c: c for c in cats}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for _, g in df.groupby("category_family"):                 # (i) same family
        keys = g["category_key"].unique()
        for k in keys[1:]:
            union(keys[0], k)
    n_pairs = 0
    if nb is not None:                                          # (ii) similar names
        nb = nb.copy()
        nb["a"] = nb["category_name"].map(norm_name)
        nb["b"] = nb["neighbour_category"].map(norm_name)
        close = nb[(nb["similarity"] >= CLUSTER_SIMILARITY) & nb["a"].isin(parent) & nb["b"].isin(parent)]
        for a, b in zip(close["a"], close["b"]):
            union(a, b)
        n_pairs = len(close)
    df["cluster_id"] = df["category_key"].map(find)

    sizes = df.groupby("cluster_id").size()
    n_clusters = df["cluster_id"].nunique()
    multi = df.groupby("cluster_id")["category_key"].nunique()
    print(f"    category groups          : {df['category_key'].nunique()}  (rows per category: "
          f"median {df.groupby('category_key').size().median():.0f}, max {df.groupby('category_key').size().max()})")
    print(f"    family clusters          : {n_clusters}  (name pairs >= {CLUSTER_SIMILARITY} used: {n_pairs})")
    print(f"      clusters holding 2+ categories: {int((multi > 1).sum())}; "
          f"largest cluster = {sizes.max()} rows ({sizes.max() / len(df):.1%} of the data)")
    big = multi[multi > 1].sort_values(ascending=False).head(3)
    for cid in big.index:
        names = sorted(df.loc[df["cluster_id"] == cid, "category_name"].unique())
        print(f"      e.g. cluster of {len(names)}: {', '.join(names[:4])}{' ...' if len(names) > 4 else ''}")
    geo = df["geography_name"].value_counts()
    print("    geography groups         : " + ", ".join(f"{g} {n}" for g, n in geo.items()))
    print("  Output of this step: columns category_key and cluster_id added in memory.")
    return df


# ==============================================================================================
# STEP 3 - FOLDS
# ==============================================================================================
def assign_group_folds(groups: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Give every GROUP a fold number so all rows of a group share it, and fold sizes stay balanced.
    Groups are visited largest-first (with a little random jitter so repeats differ) and each goes to
    the fold that currently holds the fewest rows.
    """
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.argsort(-(counts + rng.uniform(0, 1.5, len(counts))))
    load = np.zeros(k)
    fold_of_group = np.zeros(len(labels), dtype=int)
    for gi in order:
        f = int(np.argmin(load + rng.uniform(0, 1e-6, k)))     # tiny noise breaks exact ties randomly
        fold_of_group[gi] = f
        load[f] += counts[gi]
    return fold_of_group[inverse]


def build_folds(df: pd.DataFrame) -> dict[str, list[np.ndarray]]:
    banner(3, "FOLDS", "build every split ONCE, store the fold IDs, and reuse them for every model")
    rng = np.random.default_rng(SEED)
    folds: dict[str, list[np.ndarray]] = {}

    folds[SCHEME_PRIMARY] = [assign_group_folds(df["category_key"].to_numpy(), N_FOLDS, rng)
                             for _ in range(N_REPEATS_PRIMARY)]
    folds[SCHEME_FAMILY] = [assign_group_folds(df["cluster_id"].to_numpy(), N_FOLDS, rng)
                            for _ in range(N_REPEATS_OTHER)]
    folds[SCHEME_RANDOM] = [assign_group_folds(df["row_id"].to_numpy(), N_FOLDS, rng)   # each row its own group
                            for _ in range(N_REPEATS_OTHER)]

    geo_counts = df["geography_name"].value_counts()
    held = [g for g, n in geo_counts.items() if n >= MIN_GEO_ROWS]
    skipped = [g for g in geo_counts.index if g not in held]
    geo_fold = df["geography_name"].map({g: i for i, g in enumerate(held)}).fillna(-1).astype(int).to_numpy()
    folds[SCHEME_GEO] = [geo_fold]          # -1 = geography too small to hold out (always stays in training)

    print(f"    {SCHEME_PRIMARY:<18}: {N_REPEATS_PRIMARY} repeats x {N_FOLDS} folds, whole CATEGORIES held out")
    print(f"    {SCHEME_FAMILY:<18}: {N_REPEATS_OTHER} repeats x {N_FOLDS} folds, whole FAMILY CLUSTERS held out")
    print(f"    {SCHEME_GEO:<18}: 1 repeat x {len(held)} folds, one GEOGRAPHY held out at a time ({', '.join(held)})")
    if skipped:
        print(f"      not held out (under {MIN_GEO_ROWS} rows, too few to score): {', '.join(skipped)}")
    print(f"    {SCHEME_RANDOM:<18}: {N_REPEATS_OTHER} repeats x {N_FOLDS} folds, plain random rows (demonstration only)")
    print(f"  Output of this step: the fold IDs, in memory. They are saved after the leakage check.")
    return folds


def folds_to_tables(df: pd.DataFrame, folds: dict[str, list[np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide fold-ID table (one column per scheme/repeat) and a size summary of every fold."""
    wide = df[["row_id", "category_name", "geography_name", "category_family", "cluster_id"]].copy()
    summary = []
    short = {SCHEME_PRIMARY: "primary", SCHEME_FAMILY: "family", SCHEME_RANDOM: "random", SCHEME_GEO: "geography"}
    for scheme, reps in folds.items():
        for r, fid in enumerate(reps, start=1):
            col = f"{short[scheme]}_r{r}" if scheme != SCHEME_GEO else "geography_holdout"
            wide[col] = fid if scheme != SCHEME_GEO else df["geography_name"].where(fid >= 0, "(always in training)")
            for f in sorted(set(fid) - {-1}):
                m = fid == f
                summary.append({"scheme": scheme, "repeat": r, "fold": f if scheme != SCHEME_GEO
                                else df.loc[m, "geography_name"].iloc[0],
                                "test_rows": int(m.sum()), "train_rows": int((~m).sum()),
                                "test_categories": df.loc[m, "category_key"].nunique(),
                                "test_share": round(m.mean(), 3)})
    return wide, pd.DataFrame(summary)


# ==============================================================================================
# STEP 4 - LEAKAGE CHECK
# ==============================================================================================
def leakage_check(df: pd.DataFrame, folds: dict[str, list[np.ndarray]]) -> pd.DataFrame:
    banner(4, "LEAKAGE CHECK", "prove that held-out categories (or clusters) never appear in training")
    rows = []
    for scheme, reps in folds.items():
        for r, fid in enumerate(reps, start=1):
            shared_cat, shared_clu, shared_rep, affected = set(), set(), set(), 0
            for f in sorted(set(fid) - {-1}):
                te, tr = fid == f, fid != f
                sc = set(df.loc[te, "category_key"]) & set(df.loc[tr, "category_key"])
                scl = set(df.loc[te, "cluster_id"]) & set(df.loc[tr, "cluster_id"])
                key = df["category_key"] + "|" + df["geography_name"]
                sr = set(key[te]) & set(key[tr])
                shared_cat |= sc
                shared_clu |= scl
                shared_rep |= sr
                affected += int(df.loc[te, "category_key"].isin(sc).sum())
            rows.append({"scheme": scheme, "repeat": r,
                         "categories_in_both_train_and_test": len(shared_cat),
                         "clusters_in_both_train_and_test": len(shared_clu),
                         "category_geographies_in_both": len(shared_rep),
                         "test_rows_with_a_seen_category": affected})
    out = pd.DataFrame(rows)

    # Hard assertions: the two grouped schemes MUST be clean, or the whole validation is invalid.
    assert out.loc[out.scheme == SCHEME_PRIMARY, "categories_in_both_train_and_test"].eq(0).all(), \
        "LEAK: a category appears in both train and test in the primary scheme"
    assert out.loc[out.scheme == SCHEME_FAMILY, "clusters_in_both_train_and_test"].eq(0).all(), \
        "LEAK: a family cluster appears in both train and test"
    for scheme in out["scheme"].unique():
        o = out[out.scheme == scheme]
        print(f"    {scheme:<18}: categories shared across split = {int(o.categories_in_both_train_and_test.max()):>4}, "
              f"clusters shared = {int(o.clusters_in_both_train_and_test.max()):>4}, "
              f"category-geography rows shared = {int(o.category_geographies_in_both.max()):>4}")
    print("  Reading this: 0 CATEGORIES shared for the primary scheme and 0 CLUSTERS for the family scheme = passed.")
    print("  (The primary scheme does share name-similar clusters on purpose: the real prediction set also has")
    print("  some close siblings in training. The family scheme removes them to show the harder case.)")
    print("  The geography scheme is expected to share categories (they exist in other countries);")
    print("  the random scheme shares almost everything - which is exactly why it is not a valid test.")
    return out


def representativeness(df: pd.DataFrame, feat_path: Path) -> pd.DataFrame | None:
    """
    Is the validation set as hard as the real prediction set? The main way it could differ is how
    name-similar each category is to something already seen. If the prediction set has FEWER close
    neighbours than the training categories do, grouped-CV error will be a little optimistic.
    """
    pred_path = feat_path.parent / "features_pred.csv"
    if not pred_path.is_file():
        print("    features_pred.csv not found - representativeness check skipped")
        return None
    pr = pd.read_csv(pred_path)
    rows = []
    for name, d in [("training rows (validation population)", df), ("prediction rows", pr)]:
        sim = d["nn_top1_similarity"]
        rows.append({"population": name, "rows": len(d), "median_nn_similarity": sim.median(),
                     "mean_nn_similarity": sim.mean(), f"share_with_neighbour_ge_{CLUSTER_SIMILARITY}": (sim >= CLUSTER_SIMILARITY).mean()})
    out = pd.DataFrame(rows).round(3)
    a, b = out.iloc[0], out.iloc[1]
    key = f"share_with_neighbour_ge_{CLUSTER_SIMILARITY}"
    print(f"    share of rows with a name-neighbour >= {CLUSTER_SIMILARITY}: training {a[key]:.1%} vs prediction set {b[key]:.1%}")
    print("    " + ("The prediction set has FEWER close neighbours, so expect real error to be a little HIGHER than the CV error."
                    if b[key] < a[key] - 0.03 else "The two populations look similar on this measure."))
    return out


# ==============================================================================================
# STEP 5 - PRE-REGISTRATION
# ==============================================================================================
def noise_floor(df: pd.DataFrame) -> pd.DataFrame:
    """
    The best MAE ANY model could reach. Even a model that knew every category's true rate would be
    wrong by sampling noise (binomial, shrinks with n) plus replicate noise (tau2 from Step 2).
    Row SD on the logit scale = sqrt(sampling_var + tau2). Delta method: SD on the probability scale
    = p(1-p) x SD_logit. A normal error has mean absolute value 0.798 x SD.
    """
    p = df["incidence"].to_numpy()
    sd_logit = np.sqrt(df["sampling_var_logit"].to_numpy() + df["tau2_used"].to_numpy())
    sd_p = p * (1 - p) * sd_logit
    out = df[["row_id"]].copy()
    out["noise_sd_logit"] = sd_logit
    out["noise_sd_prob"] = sd_p
    out["floor_mae_prob"] = MAE_FACTOR * sd_p
    out["floor_mae_logit"] = MAE_FACTOR * sd_logit
    return out


def pre_register(df: pd.DataFrame, floor: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    banner(5, "PRE-REGISTER", "write down the expected error BEFORE any model is scored")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    items = [
        ("created_at", stamp, "Written before any model was evaluated in this script"),
        ("training_rows", str(len(df)), "Data fingerprint"),
        ("training_categories", str(df["category_key"].nunique()), "Data fingerprint"),
        ("seed", str(SEED), "Folds are reproducible"),
        ("primary_scheme", f"{N_REPEATS_PRIMARY} x {N_FOLDS}-fold, grouped by category",
         "Mirrors the prediction set, which has no category seen in training"),
        ("H1_expected_mae_low", f"{EXPECTED_MAE_LOW}", "Final model, grouped-CV MAE, lower end (probability scale)"),
        ("H1_expected_mae_high", f"{EXPECTED_MAE_HIGH}", "Final model, grouped-CV MAE, upper end (probability scale)"),
        ("H2_naive_baseline_mae", f"{NAIVE_MAE}", f"Predicting the global mean should score about this (+/- {NAIVE_TOLERANCE})"),
        ("H3_sibling_effect", "error is larger for categories with no close name-neighbour",
         "Tested using nn_top1_similarity terciles"),
        ("H4_leakage_demo", "random row split gives a LOWER error than grouped split",
         "Shows why grouping is needed"),
        ("H5_noise_floor", "no honest model beats the noise floor",
         f"Mean floor MAE = {floor['floor_mae_prob'].mean():.4f} (probability scale); "
         "a score below it points to leakage"),
        ("H6_interval_coverage", f"80% intervals should cover roughly {int(INTERVAL_LEVEL*100)}% of held-out rows",
         "Baseline intervals are checked here; the final calibrated intervals are built in Step 6"),
    ]
    reg = pd.DataFrame(items, columns=["item", "value", "note"])
    digest = hashlib.sha256("\n".join(f"{a}={b}" for a, b, _ in items[1:]).encode()).hexdigest()[:16]
    reg.loc[len(reg)] = ["content_hash", digest, "Fingerprint of the expectations above (the timestamp is excluded)"]
    save(reg, out_dir, "pre_registration.csv", "expected error, fixed before scoring")
    print(f"    Expected final-model MAE: {EXPECTED_MAE_LOW:.2f} to {EXPECTED_MAE_HIGH:.2f}; "
          f"naive baseline about {NAIVE_MAE:.2f}; noise floor about {floor['floor_mae_prob'].mean():.3f}")
    print("  Output of this step: pre_registration.csv. Do not edit these numbers after seeing results;")
    print("  if the results disagree, report the disagreement in the write-up instead.")
    return reg


# ==============================================================================================
# STEP 6 - BASELINES  (models, intervals, cross-validation loop)
# ==============================================================================================
def build_models(df: pd.DataFrame, fdict: pd.DataFrame) -> dict:
    """
    Four simple reference models. Each is a function fit_predict(train_idx, test_idx) -> logit predictions.
      global_mean         the same weighted-average logit for every row (the 'know nothing' baseline)
      geography_mean      weighted-average logit of the row's country
      wording_ridge       ridge regression on wording, price and geography features only
                          (no text embeddings, no name neighbours, no LLM prior)
      all_features_ridge  ridge on every Step 3 feature. A REFERENCE, not the final model: Step 5 will
                          tune and compare stronger models against it.
    """
    y = df["logit_incidence"].to_numpy(float)
    w = df["weight_inv_var"].to_numpy(float)
    geo = df["geography_name"].to_numpy()

    def wmean(idx):
        return float(np.average(y[idx], weights=w[idx]))

    def global_mean(tr, te):
        return np.full(len(te), wmean(tr))

    def geography_mean(tr, te):
        g_mean = {g: np.average(y[tr][geo[tr] == g], weights=w[tr][geo[tr] == g]) for g in np.unique(geo[tr])}
        fallback = wmean(tr)                      # a geography unseen in training falls back to the global mean
        return np.array([g_mean.get(g, fallback) for g in geo[te]])

    def ridge_on(cols):
        X = df[cols].astype(float).to_numpy()

        def fit_predict(tr, te):
            pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),   # blanks -> median + flag
                                 StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
            pipe.fit(X[tr], y[tr], ridge__sample_weight=w[tr])
            return pipe.predict(X[te])
        return fit_predict

    feats = [f for f in fdict["feature"] if f in df.columns]
    wording_groups = {"wording", "price", "geography"}
    wording = [f for f, g in zip(fdict["feature"], fdict["group"]) if g in wording_groups and f in df.columns]
    print(f"    global_mean         : weighted mean logit (no features)")
    print(f"    geography_mean      : weighted mean logit per country")
    print(f"    wording_ridge       : ridge on {len(wording)} wording / price / geography features")
    print(f"    all_features_ridge  : ridge on all {len(feats)} Step 3 features (reference only)")
    return {"global_mean": global_mean, "geography_mean": geography_mean,
            "wording_ridge": ridge_on(wording), "all_features_ridge": ridge_on(feats)}


def predict_with_interval(fn, tr: np.ndarray, te: np.ndarray, y: np.ndarray, inner_groups: np.ndarray,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Point prediction + an 80% interval for the test rows, using ONLY the training rows:
      1. predict the test rows with the model fitted on all training rows;
      2. inside the training rows, run a small grouped CV (INNER_FOLDS) to get honest out-of-fold residuals;
      3. interval = prediction + the 10th and 90th percentile of those residuals (logit scale),
         then back-transformed to probabilities with expit so the bounds stay inside (0, 1).
    Step 6 of the plan replaces this with conformal intervals scaled by predicted difficulty.
    """
    pred = fn(tr, te)
    inner = assign_group_folds(inner_groups[tr], INNER_FOLDS, rng)
    resid = np.full(len(tr), np.nan)
    for f in range(INNER_FOLDS):
        a, b = tr[inner != f], tr[inner == f]
        if len(a) and len(b):
            resid[inner == f] = y[b] - fn(a, b)
    q_lo, q_hi = np.nanquantile(resid, [(1 - INTERVAL_LEVEL) / 2, 1 - (1 - INTERVAL_LEVEL) / 2])
    return pred, pred + q_lo, pred + q_hi


def run_cv(df: pd.DataFrame, folds: dict, models: dict) -> pd.DataFrame:
    y = df["logit_incidence"].to_numpy(float)
    cat = df["category_key"].to_numpy()
    rowid = df["row_id"].to_numpy()
    records = []
    for scheme, reps in folds.items():
        inner_groups = rowid if scheme == SCHEME_RANDOM else cat     # leaky scheme stays leaky inside, too
        for r, fid in enumerate(reps, start=1):
            for f in sorted(set(fid) - {-1}):
                te = np.where(fid == f)[0]
                tr = np.where(fid != f)[0]
                rng = np.random.default_rng([SEED, SCHEME_ORDER[scheme], r, f if scheme != SCHEME_GEO else 99])   # deterministic
                for name, fn in models.items():
                    pred, lo, hi = predict_with_interval(fn, tr, te, y, inner_groups, rng)
                    records.append(pd.DataFrame({
                        "scheme": scheme, "repeat": r, "fold": f, "model": name, "row_id": rowid[te],
                        "y": df["incidence"].to_numpy()[te],
                        "pred": expit(pred), "lower_80": expit(lo), "upper_80": expit(hi),
                        "y_logit": y[te], "pred_logit": pred}))
    return pd.concat(records, ignore_index=True)


# ==============================================================================================
# STEP 7 - SCORECARD
# ==============================================================================================
def score_block(d: pd.DataFrame) -> dict:
    """All metrics for one block of out-of-fold predictions."""
    err = d["pred"] - d["y"]
    inside = (d["y"] >= d["lower_80"]) & (d["y"] <= d["upper_80"])
    alpha = 1 - INTERVAL_LEVEL
    width = d["upper_80"] - d["lower_80"]
    # Winkler / interval score: width + penalty (2/alpha) x how far outside the interval the truth fell.
    winkler = width + (2 / alpha) * np.clip(d["lower_80"] - d["y"], 0, None) \
        + (2 / alpha) * np.clip(d["y"] - d["upper_80"], 0, None)
    out = {"n_rows": len(d), "MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
           "MAE_logit": (d["pred_logit"] - d["y_logit"]).abs().mean(),
           "RMSE_logit": float(np.sqrt(((d["pred_logit"] - d["y_logit"]) ** 2).mean())),
           "coverage_80": inside.mean(), "mean_width_80": width.mean(), "interval_score": winkler.mean()}
    for t in SALES_THRESHOLDS:
        out[f"correct_side_of_{int(t * 100)}pct"] = ((d["pred"] >= t) == (d["y"] >= t)).mean()
    return out


def build_scorecard(cv: pd.DataFrame) -> pd.DataFrame:
    banner(7, "SCORECARD", "score every model on every scheme; average over repeats and show the spread")
    per_rep = []
    for (scheme, model, r), d in cv.groupby(["scheme", "model", "repeat"]):
        per_rep.append({"scheme": scheme, "model": model, "repeat": r, **score_block(d)})
    per_rep = pd.DataFrame(per_rep)
    metrics = [c for c in per_rep.columns if c not in ("scheme", "model", "repeat", "n_rows")]
    mean = per_rep.groupby(["scheme", "model"])[metrics + ["n_rows"]].mean()
    sd = per_rep.groupby(["scheme", "model"])[["MAE", "coverage_80"]].std().add_suffix("_sd_across_repeats")
    card = mean.join(sd).reset_index().fillna({"MAE_sd_across_repeats": 0, "coverage_80_sd_across_repeats": 0})
    card["n_repeats"] = card.set_index(["scheme", "model"]).index.map(per_rep.groupby(["scheme", "model"]).size())
    card = card.sort_values(by=["scheme", "MAE"], key=lambda s: s.map(SCHEME_ORDER) if s.name == "scheme" else s)
    card = card.round(4)

    show = card[["scheme", "model", "MAE", "RMSE", "coverage_80", "mean_width_80", "interval_score"]]
    print(show.to_string(index=False))
    print("  Metrics: MAE/RMSE on the probability scale (0.05 = 5 percentage points); coverage_80 should be near 0.80;")
    print("  interval_score is lower-is-better and punishes intervals that are too wide OR miss the truth.")
    return card


# ==============================================================================================
# STEP 8 - DIAGNOSE
# ==============================================================================================
def error_breakdown(df: pd.DataFrame, cv: pd.DataFrame, floor: pd.DataFrame) -> pd.DataFrame:
    """Where is the error large? Row-level error is averaged over repeats first, so each row counts once."""
    info = df[["row_id", "geography_name", "nn_top1_similarity", "n", "has_family_sibling_in_train",
               "dup_group_size"]].merge(floor[["row_id", "floor_mae_prob"]], on="row_id")
    info["neighbour_similarity"] = pd.qcut(info["nn_top1_similarity"], 3, labels=["low", "mid", "high"])
    info["sample_size"] = pd.qcut(info["n"], 3, labels=["small n", "mid n", "large n"])
    info["family_sibling_in_training"] = np.where(info["has_family_sibling_in_train"] > 0, "yes", "no")
    info["measured_more_than_once"] = np.where(info["dup_group_size"] > 1, "yes", "no")
    dims = ["neighbour_similarity", "geography_name", "sample_size", "family_sibling_in_training",
            "measured_more_than_once"]
    rows = []
    for (scheme, model), d in cv[cv.scheme.isin([SCHEME_PRIMARY, SCHEME_FAMILY])].groupby(["scheme", "model"]):
        per_row = d.assign(abs_err=(d.pred - d.y).abs(),
                           inside=((d.y >= d.lower_80) & (d.y <= d.upper_80)).astype(float),
                           width=d.upper_80 - d.lower_80
                           ).groupby("row_id")[["abs_err", "inside", "width"]].mean().reset_index().merge(info, on="row_id")
        for dim in dims:
            for level, g in per_row.groupby(dim, observed=True):
                rows.append({"scheme": scheme, "model": model, "dimension": dim, "level": str(level),
                             "n_rows": len(g), "MAE": g.abs_err.mean(), "coverage_80": g.inside.mean(),
                             "mean_width_80": g.width.mean(), "noise_floor_MAE": g.floor_mae_prob.mean(),
                             "MAE_minus_floor": g.abs_err.mean() - g.floor_mae_prob.mean()})
    return pd.DataFrame(rows).round(4)


def check_hypotheses(card: pd.DataFrame, breakdown: pd.DataFrame, floor: pd.DataFrame) -> pd.DataFrame:
    def mae(scheme, model):
        return float(card[(card.scheme == scheme) & (card.model == model)]["MAE"].iloc[0])

    ref = "all_features_ridge"
    naive = mae(SCHEME_PRIMARY, "global_mean")
    ref_mae = mae(SCHEME_PRIMARY, ref)
    leaky = mae(SCHEME_RANDOM, ref)
    floor_mae = float(floor["floor_mae_prob"].mean())
    best = card[card.scheme == SCHEME_PRIMARY]["MAE"].min()
    nn = breakdown[(breakdown.scheme == SCHEME_PRIMARY) & (breakdown.model == ref)
                   & (breakdown.dimension == "neighbour_similarity")].set_index("level")["MAE"]
    cov = card[(card.scheme == SCHEME_PRIMARY)]["coverage_80"]

    rows = [
        ("H1", f"Final-model grouped-CV MAE between {EXPECTED_MAE_LOW} and {EXPECTED_MAE_HIGH}",
         f"{ref} (reference ridge) MAE = {ref_mae:.4f}",
         "PENDING STEP 5 - " + ("reference sits inside the range" if EXPECTED_MAE_LOW <= ref_mae <= EXPECTED_MAE_HIGH
                                else ("reference is BELOW the range (better than expected; confirm no leakage)"
                                      if ref_mae < EXPECTED_MAE_LOW else "reference is ABOVE the range; Step 5 must close the gap"))),
        ("H2", f"Naive (global mean) MAE about {NAIVE_MAE} (+/- {NAIVE_TOLERANCE})",
         f"global_mean MAE = {naive:.4f}",
         "SUPPORTED" if abs(naive - NAIVE_MAE) <= NAIVE_TOLERANCE else "NOT SUPPORTED - update the write-up with the observed value"),
        ("H3", "Error is larger for categories with no close name-neighbour",
         f"{ref} MAE by neighbour similarity: low {nn.get('low', np.nan):.4f}, mid {nn.get('mid', np.nan):.4f}, high {nn.get('high', np.nan):.4f}",
         "SUPPORTED" if nn.get("low", 0) > nn.get("high", 1) else "NOT SUPPORTED"),
        ("H4", "A random row split gives a lower error than the grouped split (leakage)",
         f"{ref} MAE: random {leaky:.4f} vs grouped {ref_mae:.4f}",
         "SUPPORTED" if leaky < ref_mae else "NOT SUPPORTED - leakage via siblings is small here"),
        ("H5", "No honest model beats the noise floor",
         f"best grouped MAE = {best:.4f}; noise floor = {floor_mae:.4f}",
         "SUPPORTED" if best > floor_mae else "VIOLATED - investigate leakage"),
        ("H6", f"80% intervals cover about {int(INTERVAL_LEVEL * 100)}% of held-out rows",
         f"baseline coverage range {cov.min():.3f} to {cov.max():.3f}",
         "SUPPORTED" if (cov.between(0.72, 0.88)).all() else "PARTLY - Step 6 conformal calibration is needed"),
    ]
    return pd.DataFrame(rows, columns=["hypothesis", "pre_registered_statement", "observed", "status"])


def write_report(out_dir, df, card, hyp, floor, breakdown, leak, held_geos, rep=None) -> None:
    prim = card[card.scheme == SCHEME_PRIMARY].set_index("model")
    lines = [
        "STEP 4 - VALIDATION DESIGN: REPORT", "=" * 60,
        f"Generated {datetime.now():%Y-%m-%d %H:%M}.  {len(df)} training rows, {df['category_key'].nunique()} categories.", "",
        "1. WHAT WE ARE TRYING TO ESTIMATE",
        "   The prediction set contains only categories that never appear in training. The validation must",
        "   therefore hide WHOLE categories from the model, otherwise the error estimate is too optimistic.", "",
        "2. THE DESIGN",
        f"   Primary    : {N_REPEATS_PRIMARY} x {N_FOLDS}-fold, grouped by category. Mirrors the real task.",
        f"   Stress     : {N_REPEATS_OTHER} x {N_FOLDS}-fold, grouped by family cluster (name-similar categories kept together).",
        f"   Geography  : leave one country out ({', '.join(held_geos)}).",
        f"   Leaky demo : {N_REPEATS_OTHER} x {N_FOLDS}-fold random rows, shown only to quantify the optimism of a naive split.",
        "   Folds are built once (fold_assignments.csv) and every model is scored on the same folds.", "",
        "3. LEAKAGE CHECK",
        "   The primary and family schemes share no category / cluster between train and test (asserted in code).", "",
        "4. WHAT WAS EXPECTED BEFORE SCORING (pre_registration.csv)",
        f"   Final model MAE {EXPECTED_MAE_LOW:.2f} to {EXPECTED_MAE_HIGH:.2f}; naive baseline about {NAIVE_MAE:.2f};",
        f"   noise floor about {floor['floor_mae_prob'].mean():.3f} (sampling + replicate noise from Step 2).", "",
        "5. WHAT THE BASELINES SHOW (primary scheme, probability scale)"]
    for m, r in prim.sort_values("MAE").iterrows():
        lines.append(f"   {m:<20} MAE {r.MAE:.4f}   RMSE {r.RMSE:.4f}   coverage {r.coverage_80:.3f}   width {r.mean_width_80:.3f}")
    lines += ["", "6. HYPOTHESIS CHECK"]
    for _, h in hyp.iterrows():
        lines.append(f"   {h.hypothesis}: {h.status}")
        lines.append(f"       expected: {h.pre_registered_statement}")
        lines.append(f"       observed: {h.observed}")
    if rep is not None:
        k = [c for c in rep.columns if c.startswith("share_with")][0]
        lines += ["", f"   Representativeness: share of rows with a close name-neighbour is {rep[k].iloc[0]:.1%} in training vs "
                      f"{rep[k].iloc[1]:.1%} in the prediction set (see representativeness_check.csv)."]
    lines += ["", "7. HOW TO READ THIS AND WHAT COMES NEXT",
              "   - Every later model must be scored on fold_assignments.csv, using the primary scheme as the headline.",
              "   - The ridge models are references, not the final model. Step 5 builds and compares stronger models.",
              "   - The baseline intervals here are simple residual quantiles. Step 6 replaces them with calibrated",
              "     conformal intervals and re-checks coverage by subgroup.",
              "   - Limits of this design: a category's true incidence is only observed with noise, so scores are",
              "     compared against the noise floor; the geography scheme is not an unseen-category test; Canada",
              "     (12 rows) is too small to hold out; the real sales threshold is not known, so three are reported.",
              ]
    (out_dir / "validation_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"    saved validation_report.txt     - plain-English summary")


# ==============================================================================================
# MAIN
# ==============================================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Step 4 - validation design", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-train", type=Path, default=None, help="features_train.csv from Step 3")
    ap.add_argument("--out-dir", type=Path, default=None, help="output folder (default: <base>/Step_4_Validation_Design)")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    print("STEP 4 - VALIDATION DESIGN")
    default_feat = here / "Step_3_Feature_Engineering" / "features_train.csv"
    feat_path = args.features_train or ask_for_file(
        f"Path to features_train.csv from Step 3 (Enter = {default_feat}): ", default_feat)
    base_dir = feat_path.resolve().parent.parent              # same parent as Step_1_Cleaned_Data / Step_2_Noise_Analysis
    default_out = base_dir / "Step_4_Validation_Design"
    if args.out_dir:
        out_dir = args.out_dir
    else:
        raw = input(f"Folder to save the output files (Enter = {default_out}): ").strip()
        out_dir = clean_path(raw) if raw else default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    df, fdict, nb = load_inputs(feat_path)                                    # Step 1
    df = build_groups(df, nb)                                                 # Step 2
    folds = build_folds(df)                                                   # Step 3
    wide, fold_summary = folds_to_tables(df, folds)
    leak = leakage_check(df, folds)                                           # Step 4
    print("  Saving the fold IDs and the leakage check:")
    save(wide, out_dir, "fold_assignments.csv", "THE fold IDs; reuse in Steps 5 and 6")
    save(fold_summary, out_dir, "fold_summary.csv", "size of every fold")
    save(leak, out_dir, "leakage_check.csv", "proof of no category/cluster leakage")
    print("  Is the validation population as hard as the prediction set?")
    rep = representativeness(df, feat_path)
    if rep is not None:
        save(rep, out_dir, "representativeness_check.csv", "training vs prediction neighbour similarity")

    floor = noise_floor(df)                                                   # Step 5
    pre_register(df, floor, out_dir)
    fl = df[["geography_name"]].join(floor).groupby("geography_name")["floor_mae_prob"].agg(["count", "mean"])
    nf = pd.concat([pd.DataFrame([{"scope": "all rows", "rows": len(df), "floor_mae_prob": floor.floor_mae_prob.mean(),
                                   "floor_mae_logit": floor.floor_mae_logit.mean()}]),
                    fl.reset_index().rename(columns={"geography_name": "scope", "count": "rows", "mean": "floor_mae_prob"})],
                   ignore_index=True).round(4)
    save(nf, out_dir, "noise_floor.csv", "best achievable MAE from Step 2 noise")

    banner(6, "BASELINES", "score simple reference models on every scheme, with 80% intervals")
    models = build_models(df, fdict)
    print("  Running cross-validation (this takes under a minute) ...")
    cv = run_cv(df, folds, models)
    save(cv.round(5), out_dir, "cv_predictions.csv", "every out-of-fold prediction and interval")

    card = build_scorecard(cv)                                                # Step 7
    save(card, out_dir, "cv_scorecard.csv", "the scorecard per scheme and model")

    banner(8, "DIAGNOSE", "where is the error large, does it respect the noise floor, are the hypotheses borne out?")
    bd = error_breakdown(df, cv, floor)
    save(bd, out_dir, "error_breakdown.csv", "error by neighbour similarity, geography, sample size ...")
    hyp = check_hypotheses(card, bd, floor)
    save(hyp, out_dir, "hypothesis_check.csv", "pre-registered hypotheses vs observed")
    for _, h in hyp.iterrows():
        print(f"    {h.hypothesis}: {h.status}\n        observed: {h.observed}")
    held = [g for g, n in df["geography_name"].value_counts().items() if n >= MIN_GEO_ROWS]
    write_report(out_dir, df, card, hyp, floor, bd, leak, held, rep)

    print("\n" + "=" * 94)
    print(f"DONE. 11 files written to: {out_dir}")
    print("  Start with validation_report.txt, then cv_scorecard.csv and hypothesis_check.csv.")
    print("  Steps 5 and 6 must read fold_assignments.csv so every model is scored on identical folds.")
    print("=" * 94)


if __name__ == "__main__":
    main()
