#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
==============================================================================================
STEP 7 - FINAL FIT, PREDICTION AND FILE VALIDATION
Tracksuit Senior Data Scientist take-home: predict incidence for unseen category-geographies
==============================================================================================

WHY THIS STEP EXISTS
--------------------
Steps 1-6 produced a chosen model (Step 5) and a calibrated interval recipe (Step 6), both tested only on
held-out parts of the training data. This step does the real job: it refits on ALL 833 training rows,
predicts the 110 prediction rows, attaches the 80% intervals, and makes sure the deliverable file is
perfectly formed. The file is scored automatically, so a parsing error or a missing row would be costly.

WHAT THE SCRIPT DOES (8 steps; each prints its purpose and what it saved)
  1. LOAD       training and prediction features, Step 4 clusters, Step 5 choices, Step 6 interval function
  2. PREPARE    stack the 833 training rows and the 110 prediction rows into one table; rebuild the name-
                neighbour structure for the prediction categories
  3. FIT        repeat Step 5's procedure on ALL training rows: tune each model by an inner grouped CV, fit
                it, predict the prediction rows, and (for the ensemble) learn the blend weights
  4. INTERVALS  apply Step 6's calibrated interval function; force 0 <= lower < point < upper <= 1
  5. VALIDATE   assert-based checks on the file (110 unique ids matching the prediction set, columns,
                bounds), write predictions.csv, then re-read it from disk and test it again
  6. REVIEW     flag rows to read by hand (e.g. 1-month windows, "which apply" questions, unusual
                qualifier sets) and compare the same category across geographies
  7. SALES      optional separate file: probability that incidence is above each sales threshold
  8. REPORT     plain-English summary: final model, expected error, what the interval means, checks

SAME PROCEDURE AS STEP 5
  The model code below is copied from Step 5 (same models, same settings grid, same nested tuning, same
  neighbour target encoding, same capped weights). The ONLY difference: the training rows are all 833 rows
  and the "test" rows are the 110 prediction rows. The tuning is done by the same inner grouped CV, so the
  settings are chosen without ever looking at the prediction rows. If you change Step 5, change it here too.

INPUTS
  Step_3_Feature_Engineering/features_train.csv, features_pred.csv, feature_dictionary.csv,
      neighbour_lookup.csv, llm_prior_requests.csv                                 (Step 3)
  Step_4_Validation_Design/fold_assignments.csv, pre_registration.csv                      (Step 4)
  Step_5_Model_Development_Selection/model_selection.csv, model_scorecard.csv,
      chosen_hyperparameters.csv, stack_weights.csv                                 (Step 5)
  Step_6_Uncertainty_Quatification_Interval_Calibration/interval_function.py,
      interval_parameters.csv                                                       (Step 6)
  prediction_set.csv and predictions_example.csv from the brief (optional but recommended: the file
      check against the original ids and the example format is only as strong as these)

OUTPUTS (folder "Step_7_Fit_Prediction_Validation")
  predictions.csv                 THE DELIVERABLE: prediction_id, point_estimate, lower_80, upper_80
  predictions_detailed.csv        the same plus category, geography, every model's prediction, disagreement ...
  validation_checks.csv           every file check with PASS / WARN / FAIL
  final_model_settings.csv        settings chosen on the full fit vs the most common choice in Step 5 CV
  sanity_review.csv               rows to read by hand, with the reasons and the wording
  geography_consistency.csv       the same category across geographies, with the spread
  repeated_rows_check.csv         repeated category-geographies (same wording -> same prediction)
  probability_above_threshold.csv OPTIONAL file for Sales: P(incidence > threshold)
  fit_report.txt                  plain-English summary

HOW TO RUN
  python Step_7_Final_Fit_Prediction_Validation.py
  (asks for the path to features_train.csv, the original prediction_set.csv and predictions_example.csv
   (Enter skips either), then the output folder; Enter accepts each default)
==============================================================================================
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import math
import re
import unicodedata
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------------------------
SEED = 42
INNER_FOLDS = 3                  # same as Step 5
WEIGHT_CAP_QUANTILE = 0.95       # same as Step 5
OUT_FOLDER_NAME = "Step_7_Fit_Prediction_Validation"
STEP6_FOLDER_NAMES = ["Step_6_Uncertainty_Quatification_Interval_Calibration", "Step_6_Uncertainty_Quantification_Interval_Calibration"]
EXPECTED_ROWS = 110              # the brief: 110 prediction rows
CLUSTER_SIMILARITY = 0.60        # same name-similarity cut-off Step 4 used to build family clusters
EPS = 1e-4                       # smallest gap enforced between lower < point < upper
PROB_FLOOR, PROB_CEIL = 0.001, 0.999
SALES_THRESHOLDS = [0.10, 0.25, 0.50]     # the brief's example is 10%; the real cut-off is not given
PLAN_REVIEW_IDS = {"P011": "'which apply' question (from the plan)", "P048": "'which apply' question (from the plan)",
                   "P019": "1-month recall window (from the plan)", "P021": "unusual qualifier set (from the plan)",
                   "P022": "unusual qualifier set (from the plan)"}
GEO_SPREAD_FLAG = 0.20           # same category differing by more than 20 points across countries is flagged
EXTREME_LOW, EXTREME_HIGH = 0.05, 0.95
LOW_SIMILARITY = 0.20
PRIOR_GAP_LOGIT = 1.0            # final prediction more than 1.0 logit away from the LLM prior is flagged
RARE_QUALIFIER_SHARE = 0.02      # a qualifier-set shape seen in under 2% of training rows is "unusual"

# ==============================================================================================
# MODEL CODE COPIED FROM STEP 5 (identical): grids, neighbour target encoding, the nine models, nested tuning
# ==============================================================================================
RIDGE_ALPHAS = [3, 10, 30, 100, 300, 1000]
ENET_GRID = [{"alpha": a, "l1": l} for a in (0.01, 0.03, 0.1) for l in (0.3, 0.7)]
GBM_GRID = [{"lr": 0.05, "iters": 150, "leaves": 4, "min_leaf": 20},
            {"lr": 0.05, "iters": 300, "leaves": 8, "min_leaf": 20},
            {"lr": 0.03, "iters": 300, "leaves": 4, "min_leaf": 40},
            {"lr": 0.05, "iters": 150, "leaves": 3, "min_leaf": 40}]
RF_GRID = [{"mtry": 0.3, "min_leaf": 5}, {"mtry": 0.6, "min_leaf": 5}, {"mtry": 0.3, "min_leaf": 15}]
KNN_GRID = [{"k": k} for k in (5, 10, 20, 40)]
HIER_GRID = [{"alpha": a} for a in (10, 30, 100)]



def assign_group_folds(groups: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Balanced grouped folds (same routine as Step 4): all rows of a group share a fold."""
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.argsort(-(counts + rng.uniform(0, 1.5, len(counts))))
    load = np.zeros(k)
    fold_of_group = np.zeros(len(labels), dtype=int)
    for gi in order:
        f = int(np.argmin(load + rng.uniform(0, 1e-6, k)))
        fold_of_group[gi] = f
        load[f] += counts[gi]
    return fold_of_group[inverse]


# ==============================================================================================
# DATA CONTAINER (everything the models need, in plain arrays)
# ==============================================================================================
class Data:
    """Holds the arrays and feature sets. It is passed to every model function."""
    pass


# ==============================================================================================
# THE MODELS.  Every model is a function  fp_xxx(D, tr, te, params) -> logit predictions for rows te,
# using ONLY rows tr for fitting.  tr / te are positional row indices.
# ==============================================================================================
def nbr_features(D: Data, tr: np.ndarray) -> np.ndarray:
    """
    NEIGHBOUR TARGET ENCODING (uses outcomes, so it is rebuilt from `tr` every time it is needed).
    For each category: look at its most name-similar categories (neighbour_lookup.csv) that are in `tr`,
    and take their similarity-weighted average logit incidence.  A category never sees itself.
    Returns 3 columns per row: nbr_mean_logit, nbr_max_similarity, nbr_count.
    """
    C = D.n_cat
    sw = np.bincount(D.cat_idx[tr], weights=D.w[tr], minlength=C)
    swy = np.bincount(D.cat_idx[tr], weights=D.w[tr] * D.y[tr], minlength=C)
    cat_mean = np.where(sw > 0, swy / np.maximum(sw, 1e-12), np.nan)
    out = np.full((C, 3), np.nan)
    out[:, 2] = 0
    for c in range(C):
        nb, sim = D.nb_idx[c], D.nb_sim[c]
        if len(nb) == 0:
            continue
        ok = ~np.isnan(cat_mean[nb]) & (nb != c)
        if ok.any():
            out[c, 0] = np.average(cat_mean[nb[ok]], weights=sim[ok] + 1e-6)
            out[c, 1] = sim[ok].max()
            out[c, 2] = ok.sum()
    return out[D.cat_idx]


def design(D: Data, fs: str, tr: np.ndarray) -> np.ndarray:
    """Feature matrix for a named feature set; appends the neighbour encoding if the set asks for it."""
    cols, with_nbr = D.featsets[fs]
    X = D.df[cols].to_numpy(float) if cols else np.zeros((len(D.df), 0))
    return np.hstack([X, nbr_features(D, tr)]) if with_nbr else X


def fp_global(D, tr, te, p):
    return np.full(len(te), np.average(D.y[tr], weights=D.w[tr]))


def fp_geography(D, tr, te, p):
    fallback = np.average(D.y[tr], weights=D.w[tr])
    m = {g: np.average(D.y[tr][D.geo[tr] == g], weights=D.w[tr][D.geo[tr] == g]) for g in np.unique(D.geo[tr])}
    return np.array([m.get(g, fallback) for g in D.geo[te]])


def _fit_linear(model, D, tr, te, fs):
    """Impute blanks (median + missing flag), standardise, fit weighted, predict."""
    X = design(D, fs, tr)
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), model)
    pipe.fit(X[tr], D.y[tr], **{pipe.steps[-1][0] + "__sample_weight": D.w[tr]})
    return pipe.predict(X[te]), pipe


def fp_ridge(D, tr, te, p):
    return _fit_linear(Ridge(alpha=p["alpha"]), D, tr, te, p["fs"])[0]


def fp_enet(D, tr, te, p):
    return _fit_linear(ElasticNet(alpha=p["alpha"], l1_ratio=p["l1"], max_iter=3000), D, tr, te, p["fs"])[0]


def fp_gbm(D, tr, te, p):
    X = design(D, p["fs"], tr)               # trees handle blanks natively, no imputation needed
    m = HistGradientBoostingRegressor(max_iter=p["iters"], learning_rate=p["lr"], max_leaf_nodes=p["leaves"],
                                      min_samples_leaf=p["min_leaf"], l2_regularization=1.0, random_state=SEED)
    m.fit(X[tr], D.y[tr], sample_weight=D.w[tr])
    return m.predict(X[te])


def fp_rf(D, tr, te, p):
    """Random forest: many deep trees on random feature subsets, averaged (low variance, few assumptions)."""
    X = design(D, p["fs"], tr)               # sklearn forests accept blanks natively
    m = RandomForestRegressor(n_estimators=200, max_features=p["mtry"], min_samples_leaf=p["min_leaf"],
                              random_state=SEED, n_jobs=1)
    m.fit(X[tr], D.y[tr], sample_weight=D.w[tr])
    return m.predict(X[te])


def fp_knn(D, tr, te, p):
    """Predict a category from its nearest neighbours in text-embedding space, after removing the country mean."""
    base_tr, base_te = fp_geography(D, tr, tr, {}), fp_geography(D, tr, te, {})
    E = D.df[D.emb_cols].to_numpy(float)
    k = min(p["k"], len(tr))
    m = KNeighborsRegressor(n_neighbors=k, weights="distance", metric="cosine")
    m.fit(E[tr], D.y[tr] - base_tr)
    return base_te + m.predict(E[te])


def fp_hier(D, tr, te, p):
    """
    HIERARCHICAL EMPIRICAL-BAYES MODEL (partial pooling):
        logit = ridge(features) + geography effect + family-cluster effect + noise
    The two effects are the average ridge residual of each geography / cluster, SHRUNK toward zero by
    B = sigma2_group / (sigma2_group + error_variance / group_size): a group with little evidence is pulled
    to 0, a group with a lot of evidence is trusted. A cluster never seen in training gets effect 0.
    (A full Bayesian version, e.g. in PyMC, would estimate the same quantities with posterior uncertainty.)
    """
    base_te, pipe = _fit_linear(Ridge(alpha=p["alpha"]), D, tr, te, "all_nbr")
    X = design(D, "all_nbr", tr)
    resid = D.y[tr] - pipe.predict(X[tr])
    w = 1.0 / (D.sv[tr] + D.tau2)                              # noise precision of each row

    # geography effect (few groups, many rows each)
    u_geo = {}
    gm, gv = {}, {}
    for g in np.unique(D.geo[tr]):
        m = D.geo[tr] == g
        gm[g], gv[g] = np.average(resid[m], weights=w[m]), 1.0 / w[m].sum()
    if len(gm) > 1:
        var_between = np.var(list(gm.values()), ddof=1) - np.mean(list(gv.values()))
        s2g = float(np.clip(var_between, 0, 0.25))
        for g in gm:
            u_geo[g] = s2g / (s2g + gv[g]) * gm[g]
    resid2 = resid - np.array([u_geo.get(g, 0.0) for g in D.geo[tr]])

    # family-cluster effect, estimated at category level
    cat, cl = D.cat_idx[tr], D.cluster[tr]
    cats_u, first = np.unique(cat, return_index=True)
    rho = (np.bincount(cat, weights=D.w[tr] * resid2)[cats_u] / np.bincount(cat, weights=D.w[tr])[cats_u])
    per_cat = pd.DataFrame({"cl": cl[first], "rho": rho})                 # one row per training category
    grp = per_cat.groupby("cl")["rho"]
    k_of = grp.transform("count").to_numpy()
    dev2 = ((per_cat["rho"] - grp.transform("mean")) ** 2).to_numpy()
    multi = k_of > 1
    dof = (grp.count() - 1).clip(lower=0).sum()
    s2w = float(dev2[multi].sum() / dof) if dof > 0 else float(per_cat["rho"].var())   # category-level error variance
    s2c = float(max(per_cat["rho"].var() - s2w, 0.0)) if len(per_cat) > 2 else 0.0    # between-cluster variance
    u_cl = {cid: (s2c / (s2c + s2w / len(g)) * g.mean() if (s2c + s2w) > 0 else 0.0) for cid, g in grp}

    return (base_te + np.array([u_geo.get(g, 0.0) for g in D.geo[te]])
            + np.array([u_cl.get(c, 0.0) for c in D.cluster[te]]))


# name -> (function, hyperparameter grid, complexity rank, plain-English description)
SPECS = {
    "global_mean": (fp_global, [{}], 0, "same value for every row"),
    "geography_mean": (fp_geography, [{}], 1, "country average"),
    "ridge_structured": (fp_ridge, [{"alpha": a, "fs": "structured"} for a in RIDGE_ALPHAS], 2, "ridge on wording/price/geography/name features"),
    "ridge_all": (fp_ridge, [{"alpha": a, "fs": "all"} for a in RIDGE_ALPHAS], 3, "ridge on all features"),
    "ridge_all_nbr": (fp_ridge, [{"alpha": a, "fs": "all_nbr"} for a in RIDGE_ALPHAS], 4, "ridge on all features + neighbour target encoding"),
    "enet_all_nbr": (fp_enet, [{**g, "fs": "all_nbr"} for g in ENET_GRID], 4, "elastic net on all features + neighbour encoding"),
    "knn_embedding": (fp_knn, KNN_GRID, 4, "nearest categories in embedding space"),
    "hierarchical_EB": (fp_hier, HIER_GRID, 5, "ridge + shrunken geography and family-cluster effects"),
    "rf_all_nbr": (fp_rf, [{**g, "fs": "all_nbr"} for g in RF_GRID], 6, "random forest on all features + neighbour encoding"),
    "gbm_all_nbr": (fp_gbm, [{**g, "fs": "all_nbr"} for g in GBM_GRID], 6, "gradient-boosted trees on all features + neighbour encoding"),
}
STACK_MEMBERS = ["ridge_structured", "ridge_all", "ridge_all_nbr", "enet_all_nbr", "knn_embedding",
                 "hierarchical_EB", "rf_all_nbr", "gbm_all_nbr"]
COMPLEXITY = {**{k: v[2] for k, v in SPECS.items()}, "stack_ensemble": 7}


def tune_and_predict(D, name, tr, te, inner, need_oof):
    """
    NESTED TUNING for one model inside one outer fold.
      1. for every setting in the grid, predict the inner folds (only rows in `tr` are used);
      2. keep the setting with the lowest inner MAE (probability scale);
      3. refit that setting on all of `tr` and predict the held-out rows `te`.
    Returns the test predictions, the chosen setting, and the inner out-of-fold predictions (for stacking).
    """
    fn, grid, _, _ = SPECS[name]
    if len(grid) == 1 and not need_oof:
        return fn(D, tr, te, grid[0]), grid[0], None
    best, best_score, best_oof = None, np.inf, None
    for params in grid:
        oof = np.full(len(tr), np.nan)
        for f in range(INNER_FOLDS):
            a, b = tr[inner != f], tr[inner == f]
            oof[inner == f] = fn(D, a, b, params)
        score = np.mean(np.abs(expit(oof) - D.p[tr]))
        if score < best_score:
            best, best_score, best_oof = params, score, oof
    return fn(D, tr, te, best), best, best_oof


# ----------------------------------------------------------------------------------------------
# SMALL HELPERS
# ----------------------------------------------------------------------------------------------
def banner(num: int, title: str, purpose: str) -> None:
    print("\n" + "=" * 94)
    print(f"STEP {num}: {title}\n  Purpose: {purpose}")
    print("=" * 94)


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def norm_name(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.casefold().strip())


def clean_path(raw: str) -> Path:
    return Path(raw.strip().strip('"').strip("'")).expanduser()


def ask_for_file(prompt: str, default: Path) -> Path:
    while True:
        raw = input(prompt).strip()
        path = clean_path(raw) if raw else default
        if path.is_file():
            return path
        print(f"    File not found: {path}\n    Please try again.")


def ask_optional_file(prompt: str) -> Path | None:
    """Ask for a file; Enter skips it. Keeps asking only if a path is typed but does not exist."""
    while True:
        raw = input(prompt).strip()
        if not raw:
            return None
        path = clean_path(raw)
        if path.is_file():
            return path
        print(f"    File not found: {path}\n    Try again, or press Enter to skip.")


def find_or_ask(candidates: list[Path], label: str) -> Path:
    for c in candidates:
        if c.is_file():
            return c
    return ask_for_file(f"Could not find {label} (looked in {candidates[0].parent}). Path to it: ", candidates[0])


def save(df: pd.DataFrame, out_dir: Path, name: str, note: str) -> None:
    df.to_csv(out_dir / name, index=False)
    print(f"    saved {name:<32} {len(df):>6} rows  - {note}")


# ==============================================================================================
# STEP 1 - LOAD
# ==============================================================================================
def load_inputs(feat_path: Path, pred_set_path: Path | None, example_path: Path | None, model_arg: str | None):
    banner(1, "LOAD", "read the training and prediction features and the choices made in Steps 4, 5 and 6")
    fe = feat_path.parent
    base = feat_path.resolve().parent.parent
    train = pd.read_csv(fe / feat_path.name)
    pred = pd.read_csv(find_or_ask([fe / "features_pred.csv"], "features_pred.csv"))
    fdict = pd.read_csv(find_or_ask([fe / "feature_dictionary.csv"], "feature_dictionary.csv"))
    nb_path = fe / "neighbour_lookup.csv"
    nb = pd.read_csv(nb_path) if nb_path.is_file() else None
    req_path = fe / "llm_prior_requests.csv"
    req = pd.read_csv(req_path) if req_path.is_file() else None
    folds = pd.read_csv(find_or_ask([base / "Step_4_Validation_Design" / "fold_assignments.csv"], "fold_assignments.csv"))
    s5 = base / "Step_5_Model_Development_Selection"
    sel = pd.read_csv(find_or_ask([s5 / "model_selection.csv"], "model_selection.csv"))
    card_p, hp_p, sw_p = s5 / "model_scorecard.csv", s5 / "chosen_hyperparameters.csv", s5 / "stack_weights.csv"
    card = pd.read_csv(card_p) if card_p.is_file() else None
    hp = pd.read_csv(hp_p) if hp_p.is_file() else None
    sw = pd.read_csv(sw_p) if sw_p.is_file() else None
    s6_candidates = [base / n / "interval_function.py" for n in STEP6_FOLDER_NAMES]
    fn_path = find_or_ask(s6_candidates, "interval_function.py (Step 6 output)")
    par_path = fn_path.parent / "interval_parameters.csv"
    params = pd.read_csv(par_path).set_index("parameter")["value"]
    prereg_p = base / "Step_4_Validation_Design" / "pre_registration.csv"
    prereg = pd.read_csv(prereg_p).set_index("item")["value"] if prereg_p.is_file() else None

    rec = model_arg or (sel.loc[sel["recommended_final"], "model"].iloc[0] if sel["recommended_final"].any()
                        else sel.sort_values("MAE_primary").iloc[0]["model"])
    competent = [m for m in str(params["competent_models"]).split(";") if m]
    expected_ids = None
    if pred_set_path:
        raw = pd.read_csv(pred_set_path)
        expected_ids = raw["prediction_id"].tolist()
    else:
        raw = None
    example_cols = example_ids = None
    if example_path:
        ex = pd.read_csv(example_path)
        example_cols, example_ids = list(ex.columns), ex["prediction_id"].tolist()

    print(f"    features_train.csv          : {len(train)} rows, {train['category_name'].nunique()} categories")
    print(f"    features_pred.csv           : {len(pred)} rows, {pred['category_name'].nunique()} categories")
    print(f"    original prediction_set.csv : " + (f"{len(raw)} rows" if raw is not None else "not given (id check will use features_pred.csv only)"))
    print(f"    predictions_example.csv     : " + (f"columns {example_cols}" if example_cols else "not given (the required columns are built in)"))
    print(f"    recommended model (Step 5)  : {rec}")
    print(f"    interval function (Step 6)  : {fn_path.parent.name}/{fn_path.name}; method {params['method']}")
    print(f"    models whose spread = disagreement: {', '.join(competent)}")
    print("  Output of this step: tables in memory (nothing saved yet).")
    return dict(train=train, pred=pred, fdict=fdict, nb=nb, req=req, folds=folds, sel=sel, card=card, hp=hp, sw=sw,
                rec=rec, competent=competent, fn_path=fn_path, params=params, prereg=prereg, raw=raw,
                expected_ids=expected_ids, example_cols=example_cols, example_ids=example_ids)


# ==============================================================================================
# STEP 2 - PREPARE
# ==============================================================================================
def assign_prediction_clusters(pred, train, folds, nb, cmap_train):
    """
    Family clusters were defined in Step 4 on the TRAINING categories. A prediction category joins an existing
    cluster when (a) it shares a category_family with a training row, or (b) its closest training neighbour has
    name similarity >= CLUSTER_SIMILARITY. Otherwise it is alone (an unseen cluster gets effect 0 in the
    hierarchical model). Only the 'hierarchical_EB' model uses clusters.
    """
    tr_cluster = train[["row_id"]].merge(folds[["row_id", "cluster_id"]], on="row_id", how="left")["cluster_id"]
    fam_to_cl = dict(zip(train["category_family"], tr_cluster))
    key_to_cl = dict(zip(train["category_name"].map(norm_name), tr_cluster))
    top = {}
    if nb is not None:
        t = nb[(nb["table"] == "pred") & (nb["similarity"] >= CLUSTER_SIMILARITY)].copy()
        t["a"], t["b"] = t["category_name"].map(norm_name), t["neighbour_category"].map(norm_name)
        t = t[t["b"].isin(key_to_cl)].sort_values("similarity", ascending=False).drop_duplicates("a")
        top = dict(zip(t["a"], t["b"]))
    out, joined = [], 0
    for cat, fam in zip(pred["category_name"], pred["category_family"]):
        k = norm_name(cat)
        if fam in fam_to_cl and isinstance(fam_to_cl[fam], str):
            out.append(fam_to_cl[fam]); joined += 1
        elif k in top:
            out.append(key_to_cl[top[k]]); joined += 1
        else:
            out.append("pred_only|" + k)
    return np.array(out, dtype=object), joined


def prepare(P: dict):
    banner(2, "PREPARE", "stack training and prediction rows into one table and rebuild the neighbour structure")
    train, pred, fdict, nb, folds = P["train"].reset_index(drop=True), P["pred"].reset_index(drop=True), P["fdict"], P["nb"], P["folds"]
    n_tr, n_pr = len(train), len(pred)
    al = pd.concat([train, pred], ignore_index=True)
    D = Data()
    D.df = al
    D.row_id = np.arange(len(al))
    D.y = np.r_[train["logit_incidence"].to_numpy(float), np.full(n_pr, np.nan)]
    D.p = np.r_[train["incidence"].to_numpy(float), np.full(n_pr, np.nan)]
    D.sv = np.r_[train["sampling_var_logit"].to_numpy(float), np.zeros(n_pr)]
    D.tau2 = float(train["tau2_used"].iloc[0])
    D.geo = al["geography_name"].to_numpy()
    cat_key = al["category_name"].map(norm_name)
    cats = sorted(cat_key.unique())
    cmap = {c: i for i, c in enumerate(cats)}
    D.cat_idx = cat_key.map(cmap).to_numpy()
    D.n_cat = len(cats)

    w = train["weight_inv_var"].to_numpy(float)
    cap = np.quantile(w, WEIGHT_CAP_QUANTILE)
    wc = np.minimum(w, cap)
    D.w = np.r_[wc / wc.mean(), np.ones(n_pr)]
    print(f"    training weights capped at the {int(WEIGHT_CAP_QUANTILE * 100)}th percentile ({(w > cap).sum()} rows)")

    grp = fdict[fdict["feature"].isin(al.columns)].groupby("group")["feature"].apply(list).to_dict()
    missing = [f for f in fdict["feature"] if f not in pred.columns]
    if missing:
        raise ValueError(f"features_pred.csv lacks these features used in training: {missing[:5]} ... Re-run Step 3.")
    D.groups = grp
    D.emb_cols = grp.get("semantic", [])
    structured = [c for g in ("wording", "price", "geography", "category_name") for c in grp.get(g, [])]
    everything = [c for g in grp for c in grp[g]]
    D.featsets = {"structured": (structured, False), "all": (everything, False), "all_nbr": (everything, True)}
    print(f"    {len(everything)} features in {len(grp)} groups; prediction rows have all of them")

    # name-neighbour structure: training categories use their 'train' neighbours, prediction categories their 'pred' neighbours
    D.nb_idx = [np.array([], dtype=int) for _ in range(D.n_cat)]
    D.nb_sim = [np.array([]) for _ in range(D.n_cat)]
    if nb is not None:
        t = nb.copy()
        t["a"], t["b"] = t["category_name"].map(norm_name), t["neighbour_category"].map(norm_name)
        t = t[t["a"].isin(cmap) & t["b"].isin(cmap)]
        for a, g in t.groupby("a"):
            D.nb_idx[cmap[a]] = g["b"].map(cmap).to_numpy()
            D.nb_sim[cmap[a]] = g["similarity"].to_numpy(float)
        print(f"    neighbour structure: {len(t)} category-neighbour pairs (training and prediction categories)")
    tr_cl = train[["row_id"]].merge(folds[["row_id", "cluster_id"]], on="row_id", how="left")["cluster_id"].to_numpy(dtype=object)
    pr_cl, joined = assign_prediction_clusters(pred, train, folds, nb, cmap)
    D.cluster = np.r_[tr_cl, pr_cl]
    print(f"    family clusters: {joined} of {n_pr} prediction rows belong to an existing training cluster; the rest are unseen")
    D.tr, D.te = np.arange(n_tr), np.arange(n_tr, n_tr + n_pr)

    # LLM prior availability: the Step 5 ablation showed this feature carries most of the accuracy
    share_tr, share_pr = float(train["llm_prior_available"].mean()), float(pred["llm_prior_available"].mean())
    print(f"    LLM prior available: training {share_tr:.1%}, prediction rows {share_pr:.1%}")
    if share_pr < 1.0:
        print("    WARNING: some prediction rows have NO LLM prior. Step 5 showed the models rely on it, so those rows will be")
        print("             much less accurate. Fill llm_prior_responses.csv and re-run Step 3 before trusting predictions.csv.")
    print("  Output of this step: one Data object holding all 943 rows, with training rows and prediction rows marked.")
    return D


# ==============================================================================================
# STEP 3 - FIT
# ==============================================================================================
def fit_all(D: Data, P: dict):
    banner(3, "FIT", "tune every model on ALL training rows (inner grouped CV), then predict the prediction rows")
    tr, te = D.tr, D.te
    rng = np.random.default_rng([SEED, 777])
    inner = assign_group_folds(D.cat_idx[tr], INNER_FOLDS, rng)        # inner folds hold out whole categories
    preds, hps, oofs = {}, {}, {}
    for name in SPECS:
        pr, params, oof = tune_and_predict(D, name, tr, te, inner, need_oof=name in STACK_MEMBERS)
        preds[name], hps[name], oofs[name] = pr, params, oof
        print(f"    {name:<18} settings chosen: {params}")
    M = np.column_stack([oofs[m] for m in STACK_MEMBERS])
    wts, _ = nnls(M, D.y[tr])
    wts = wts / wts.sum() if wts.sum() > 0 else np.full(len(STACK_MEMBERS), 1 / len(STACK_MEMBERS))
    preds["stack_ensemble"] = np.column_stack([preds[m] for m in STACK_MEMBERS]) @ wts
    print("    stack_ensemble weights: " + ", ".join(f"{m} {w:.2f}" for m, w in zip(STACK_MEMBERS, wts) if w > 0.005))

    rec = P["rec"]
    if rec not in preds:
        raise ValueError(f"Recommended model '{rec}' is not one of {list(preds)}")
    print(f"  FINAL MODEL: {rec}. Its predictions for the {len(te)} prediction rows (logit scale) become the point estimates.")

    # compare the full-fit choices with what Step 5's outer folds usually chose (a consistency check)
    rows = []
    for name in SPECS:
        common = ""
        if P["hp"] is not None:
            h = P["hp"][(P["hp"]["model"] == name) & (P["hp"]["scheme"] == "primary_category")]["chosen"]
            common = Counter(h).most_common(1)[0][0] if len(h) else ""
        rows.append({"model": name, "chosen_on_full_fit": str(hps[name]), "most_common_in_step5_cv": common,
                     "same": str(hps[name]) == common if common else ""})
    for m, w in zip(STACK_MEMBERS, wts):
        mean_w = P["sw"][(P["sw"]["model"] == m) & (P["sw"]["scheme"] == "primary_category")]["weight"].mean() if P["sw"] is not None else np.nan
        rows.append({"model": f"stack weight: {m}", "chosen_on_full_fit": round(float(w), 4),
                     "most_common_in_step5_cv": round(float(mean_w), 4) if not np.isnan(mean_w) else "", "same": ""})
    settings = pd.DataFrame(rows)
    print("  Output of this step: a logit prediction from every model for each prediction row.")
    return preds, hps, wts, settings


# ==============================================================================================
# STEP 4 - INTERVALS
# ==============================================================================================
def load_interval_function(path: Path):
    spec = importlib.util.spec_from_file_location("interval_function_from_step6", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_intervals(D: Data, P: dict, preds: dict):
    banner(4, "INTERVALS", "apply Step 6's calibrated interval function and enforce 0 <= lower < point < upper <= 1")
    te = D.te
    pred_logit = preds[P["rec"]]
    missing = [m for m in P["competent"] if m not in preds]
    if missing:
        raise ValueError(f"Competent models from Step 6 not found among the fitted models: {missing}")
    dis = np.std(np.column_stack([preds[m] for m in P["competent"]]), axis=1, ddof=0)     # disagreement (logit SD)
    sim = D.df["nn_top1_similarity"].to_numpy(float)[te]
    geo = D.geo[te]
    mod = load_interval_function(P["fn_path"])
    lo, hi = mod.predict_interval(pred_logit, sim, dis, geo)
    point = np.clip(expit(pred_logit), PROB_FLOOR + EPS, PROB_CEIL - EPS)
    lo0, hi0 = lo.copy(), hi.copy()
    lo = np.clip(np.minimum(lo, point - EPS), 0.0, None)
    hi = np.clip(np.maximum(hi, point + EPS), None, 1.0)
    n_adj = int(((lo != lo0) | (hi != hi0)).sum())
    print(f"    interval method {mod.METHOD}; level {mod.LEVEL:.0%}; typical n {mod.N_TYPICAL:,.0f}; tau^2 {mod.TAU2:.4f}")
    print(f"    point estimates: min {point.min():.3f}, median {np.median(point):.3f}, max {point.max():.3f}")
    print(f"    interval width : min {np.min(hi - lo):.3f}, median {np.median(hi - lo):.3f}, max {np.max(hi - lo):.3f}")
    print(f"    rows adjusted to enforce lower < point < upper inside [0, 1]: {n_adj}")
    print("  Output of this step: point_estimate, lower_80, upper_80 for every prediction row.")
    return point, lo, hi, pred_logit, dis


# ==============================================================================================
# STEP 5 - VALIDATE THE FILE, THEN WRITE IT
# ==============================================================================================
REQUIRED_COLS = ["prediction_id", "point_estimate", "lower_80", "upper_80"]


def check(rows, name, ok, detail, critical=True):
    rows.append({"check": name, "status": "PASS" if ok else ("FAIL" if critical else "WARN"), "detail": detail})
    return ok


def file_checks(df: pd.DataFrame, expected_ids, example_cols, example_ids) -> list[dict]:
    """The assert-style tests. Critical checks (FAIL) stop predictions.csv from being written."""
    r: list[dict] = []
    check(r, "columns are exactly prediction_id, point_estimate, lower_80, upper_80 (in that order)",
          list(df.columns) == REQUIRED_COLS, f"found {list(df.columns)}")
    if example_cols:
        check(r, "columns match predictions_example.csv", list(df.columns) == example_cols, f"example has {example_cols}")
    check(r, f"exactly {EXPECTED_ROWS} rows", len(df) == EXPECTED_ROWS, f"{len(df)} rows")
    check(r, "prediction_ids are unique", df["prediction_id"].is_unique, f"{df['prediction_id'].nunique()} unique of {len(df)}")
    if expected_ids is not None:
        check(r, "prediction_ids match the original prediction_set.csv exactly", set(df["prediction_id"]) == set(expected_ids)
              and len(df) == len(expected_ids), f"missing {sorted(set(expected_ids) - set(df['prediction_id']))[:5]}, "
                                              f"extra {sorted(set(df['prediction_id']) - set(expected_ids))[:5]}")
        check(r, "rows are in the same order as prediction_set.csv", list(df["prediction_id"]) == list(expected_ids), "order compared")
    if example_ids is not None:
        check(r, "ids include those in predictions_example.csv", set(example_ids) <= set(df["prediction_id"]), "example ids covered")
    nums = df[REQUIRED_COLS[1:]]
    check(r, "all three numeric columns are numeric", all(pd.api.types.is_float_dtype(nums[c]) for c in nums), str(dict(nums.dtypes.astype(str))))
    check(r, "no missing or infinite values", bool(np.isfinite(nums.to_numpy(float)).all()), f"{int((~np.isfinite(nums.to_numpy(float))).sum())} bad cells")
    check(r, "0 <= lower_80", bool((df["lower_80"] >= 0).all()), f"min lower {df['lower_80'].min():.4f}")
    check(r, "lower_80 < point_estimate", bool((df["lower_80"] < df["point_estimate"]).all()),
          f"{int((df['lower_80'] >= df['point_estimate']).sum())} violations")
    check(r, "point_estimate < upper_80", bool((df["point_estimate"] < df["upper_80"]).all()),
          f"{int((df['point_estimate'] >= df['upper_80']).sum())} violations")
    check(r, "upper_80 <= 1", bool((df["upper_80"] <= 1).all()), f"max upper {df['upper_80'].max():.4f}")
    return r


def write_predictions(out_dir: Path, final: pd.DataFrame, P: dict):
    banner(5, "VALIDATE", "assert-based checks on the deliverable, write predictions.csv, re-read it and test it again")
    checks = file_checks(final, P["expected_ids"], P["example_cols"], P["example_ids"])
    for c in checks:
        print(f"    [{c['status']}] {c['check']}")
    failed = [c for c in checks if c["status"] == "FAIL"]
    out = pd.DataFrame(checks)
    if failed:
        out.to_csv(out_dir / "validation_checks.csv", index=False)
        print(f"\n  {len(failed)} critical check(s) FAILED. predictions.csv was NOT written. See validation_checks.csv.")
        raise SystemExit(1)
    path = out_dir / "predictions.csv"
    final.to_csv(path, index=False, float_format="%.6f")
    again = pd.read_csv(path)                              # the parse test: read the file back from disk
    post = file_checks(again, P["expected_ids"], P["example_cols"], P["example_ids"])
    post.append({"check": "file read back from disk equals the in-memory table (to 6 decimals)",
                 "status": "PASS" if np.allclose(again[REQUIRED_COLS[1:]].to_numpy(), final[REQUIRED_COLS[1:]].to_numpy(), atol=1e-6) else "FAIL",
                 "detail": "re-read with pandas"})
    for c in post[len(checks):]:
        print(f"    [{c['status']}] {c['check']}")
    allc = pd.DataFrame(checks + [{"check": "RE-READ FROM DISK: " + c["check"], "status": c["status"], "detail": c["detail"]}
                                  for c in post[:len(checks)]] + post[len(checks):])
    assert not (allc["status"] == "FAIL").any(), "a check failed after re-reading predictions.csv"
    print(f"    saved predictions.csv                {len(final):>6} rows  - THE DELIVERABLE (all checks passed, also after re-reading)")
    return allc


# ==============================================================================================
# STEP 6 - REVIEW (manual sanity review and cross-geography consistency)
# ==============================================================================================
def wording_table(P: dict) -> pd.DataFrame:
    """Question text and options for each prediction row (from the original file if given, else the Step 3 prompts)."""
    pred = P["pred"][["prediction_id", "category_name", "geography_name"] + (["prior_key"] if "prior_key" in P["pred"].columns else [])]
    if P["raw"] is not None:
        cols = [c for c in ("prediction_id", "question_text", "qualifying_options", "disqualifying_options") if c in P["raw"].columns]
        return pred[["prediction_id"]].merge(P["raw"][cols], on="prediction_id", how="left")
    if P["req"] is not None:
        rq = P["req"].rename(columns={"q_opts_clean": "qualifying_options", "dq_opts_clean": "disqualifying_options"})
        keep = ["question_text", "qualifying_options", "disqualifying_options"]
        if "prior_key" in pred.columns and "prior_key" in rq.columns:
            return pred.merge(rq[["prior_key"] + keep].drop_duplicates("prior_key"), on="prior_key", how="left")[["prediction_id"] + keep]
        return pred.merge(rq[["category_name", "geography_name"] + keep].drop_duplicates(["category_name", "geography_name"]),
                          on=["category_name", "geography_name"], how="left")[["prediction_id"] + keep]
    return pred[["prediction_id"]]


def review_rows(D: Data, P: dict, detailed: pd.DataFrame) -> pd.DataFrame:
    banner(6, "REVIEW", "flag rows to read by hand and compare the same category across geographies")
    pred, train = P["pred"].reset_index(drop=True), P["train"]
    d = detailed.copy()
    n_total = len(d)
    # how common is each qualifier-set shape (n qualifying options, n disqualifying options, open/likely) in training?
    shape = lambda df: (df["n_q"].astype(int).astype(str) + "/" + df["n_dq"].astype(int).astype(str) + "/" + df["includes_open_likely"].astype(int).astype(str))
    freq = shape(train).value_counts(normalize=True)
    p_shape = shape(pred)
    flags = [[] for _ in range(n_total)]

    def add(mask, text):
        for i in np.where(np.asarray(mask))[0]:
            flags[i].append(text)

    rm = pred["recall_months"].to_numpy(float)
    add(rm <= 1, "very short recall window (1 month)")
    add(pred["which_apply_flag"].to_numpy() == 1, "'which apply' multi-option question")
    add(p_shape.map(freq).fillna(0).to_numpy() < RARE_QUALIFIER_SHARE, "unusual qualifier set (rare combination of options)")
    add(pred["has_price_threshold"].to_numpy() == 1, "price threshold in the question")
    add(pred["recall_known"].to_numpy() == 0, "no recall window stated")
    add(pred["llm_prior_available"].to_numpy() == 0, "NO LLM prior (prediction relies on other features only)")
    add((d["point_estimate"] < EXTREME_LOW) | (d["point_estimate"] > EXTREME_HIGH), "extreme prediction (<5% or >95%)")
    add(d["model_disagreement_sd"] >= d["model_disagreement_sd"].quantile(0.95), "models disagree most (top 5%)")
    add(d["width"] >= d["width"].quantile(0.95), "widest intervals (top 5%)")
    add(d["nn_top1_similarity"] < LOW_SIMILARITY, "no similar category in training (similarity < 0.2)")
    prior = pred["llm_prior"].to_numpy(float)
    add(np.abs(np.nan_to_num(logit(prior), nan=0.0) - d["pred_logit"].to_numpy()) > PRIOR_GAP_LOGIT, "final prediction far from the LLM prior")
    for pid, why in PLAN_REVIEW_IDS.items():
        add(d["prediction_id"].to_numpy() == pid, f"listed for review in the plan: {why}")
    d["n_flags"] = [len(f) for f in flags]
    d["review_reasons"] = ["; ".join(f) for f in flags]
    must = np.array([any(t.startswith(("listed for review", "NO LLM prior", "extreme prediction")) for t in f) for f in flags])
    d["priority"] = np.where(must | (d["n_flags"] >= 3), "high", np.where(d["n_flags"] == 2, "medium", "low"))
    rev = d[d["n_flags"] > 0].merge(wording_table(P), on="prediction_id", how="left")
    rev["_p"] = rev["priority"].map({"high": 0, "medium": 1, "low": 2})
    rev = rev.sort_values(["_p", "n_flags", "width"], ascending=[True, False, False])
    cols = ["prediction_id", "category_name", "geography_name", "priority", "point_estimate", "lower_80", "upper_80", "n_flags", "review_reasons"]
    extra = [c for c in ("question_text", "qualifying_options", "disqualifying_options") if c in rev.columns]
    rev = rev[cols + extra].round(4)
    pc = rev["priority"].value_counts()
    print(f"    {len(rev)} of {n_total} prediction rows have at least one flag (high {pc.get('high', 0)}, medium {pc.get('medium', 0)}, "
          f"low {pc.get('low', 0)}); the five ids named in the plan are included. Read the high-priority rows first.")
    for _, r in rev.head(6).iterrows():
        print(f"      {r.prediction_id} {r.category_name} ({r.geography_name}): {r.point_estimate:.3f}  <- {r.review_reasons[:110]}")
    return rev


def geography_consistency(pred: pd.DataFrame, detailed: pd.DataFrame):
    d = detailed.merge(pred[["prediction_id", "recall_months", "has_price_threshold"]], on="prediction_id")
    rows = []
    for cat, g in d.groupby("category_name"):
        per_geo = g.groupby("geography_name")["point_estimate"].mean()
        if len(per_geo) < 2:
            continue
        spread = per_geo.max() - per_geo.min()
        rm = g.groupby("geography_name")["recall_months"].first()
        rows.append({"category_name": cat, "n_geographies": len(per_geo), "min_point": per_geo.min(), "max_point": per_geo.max(),
                     "spread": spread, "highest_in": per_geo.idxmax(), "lowest_in": per_geo.idxmin(),
                     "predictions": "; ".join(f"{k} {v:.3f}" for k, v in per_geo.sort_values(ascending=False).items()),
                     "recall_window_differs": bool(rm.nunique() > 1),
                     "price_threshold_differs": bool(g.groupby("geography_name")["has_price_threshold"].first().nunique() > 1),
                     "flag": "check wording" if spread > GEO_SPREAD_FLAG else "ok"})
    out = pd.DataFrame(rows).sort_values("spread", ascending=False).round(4) if rows else pd.DataFrame()
    n_flag = int((out["flag"] != "ok").sum()) if len(out) else 0
    print(f"    {len(out)} categories appear in 2+ geographies; {n_flag} differ by more than {GEO_SPREAD_FLAG:.0%} (flagged 'check wording')")
    if len(out):
        top = out.iloc[0]
        print(f"      widest spread: {top.category_name} {top.min_point:.3f} to {top.max_point:.3f} ({top.predictions})")
    return out


def repeated_rows(D: Data, P: dict, detailed: pd.DataFrame) -> pd.DataFrame:
    pred = P["pred"].reset_index(drop=True)
    d = detailed.merge(pred[["prediction_id", "dup_group_size"]], on="prediction_id")
    d["key"] = d["category_name"] + " | " + d["geography_name"]
    rows = []
    for key, g in d.groupby("key"):
        if len(g) > 1:
            same = bool(np.allclose(g[["point_estimate", "lower_80", "upper_80"]].to_numpy(), g[["point_estimate", "lower_80", "upper_80"]].to_numpy()[0]))
            rows.append({"category_geography": key, "n_rows": len(g), "prediction_ids": ", ".join(g["prediction_id"]),
                         "point_estimate": g["point_estimate"].iloc[0], "lower_80": g["lower_80"].iloc[0], "upper_80": g["upper_80"].iloc[0],
                         "identical_across_rows": same,
                         "note": "same wording -> same prediction by design; the interval already includes the replicate noise "
                                 "that makes repeat surveys differ"})
    out = pd.DataFrame(rows).round(4)
    print(f"    {len(out)} category-geographies are repeated in the prediction set (e.g. repeat surveys of one category); "
          f"all rows of a repeated group get an identical, appropriately wide interval")
    return out


# ==============================================================================================
# STEP 7 - SALES FILE
# ==============================================================================================
def probability_above(detailed: pd.DataFrame, pred_logit: np.ndarray, thresholds: list[float]) -> pd.DataFrame:
    """
    P(incidence > t), approximated with a normal distribution on the logit scale whose spread is read off the 80%
    interval: SD = (logit(upper) - logit(lower)) / (2 x 1.2816). This is a convenience read-out of the interval,
    not a separately calibrated probability.
    """
    banner(7, "SALES FILE", "optional separate file: probability that incidence is above each sales threshold")
    sd = (logit(detailed["upper_80"]) - logit(detailed["lower_80"])) / (2 * norm.ppf(0.9))
    out = detailed[["prediction_id", "category_name", "geography_name", "point_estimate", "lower_80", "upper_80"]].copy()
    for t in thresholds:
        out[f"P_above_{int(round(t * 100))}pct"] = 1 - norm.cdf((logit(t) - pred_logit) / sd)
    out = out.round(4)
    low = [c for c in out.columns if c.startswith("P_above_")][0]
    print(f"    thresholds {', '.join(f'{t:.0%}' for t in thresholds)} (the brief's example: below 10% a category cannot be sold)")
    print(f"    rows with P(incidence > {thresholds[0]:.0%}) below 90%: {int((out[low] < 0.9).sum())}")
    return out


# ==============================================================================================
# STEP 8 - REPORT
# ==============================================================================================
def write_report(out_dir, P, D, final, detailed, checks, review, geo, rep, hps, wts):
    rec = P["rec"]
    card = P["card"]
    exp = ""
    if card is not None:
        c = card.set_index(["scheme", "model"])["MAE"]
        prim, fam = c.get(("primary_category", rec), np.nan), c.get(("family_cluster", rec), np.nan)
        exp = (f"   Cross-validated MAE of {rec} on held-out categories (Step 5): {prim:.3f} (primary scheme) and {fam:.3f} when no\n"
               f"   name-similar category is in training. So the typical miss on the probability scale is about {100 * prim:.1f} to {100 * max(prim, fam):.1f}\n"
               "   percentage points. The prediction set has fewer close name-neighbours than the training set (Step 4), so the\n"
               "   higher figure is the safer planning number; the noise floor from Step 2 is about 3 points.")
    pre = ""
    if P["prereg"] is not None and "H1_expected_mae_low" in P["prereg"].index:
        pre = f"   Pre-registered expectation (Step 4, H1): MAE {P['prereg']['H1_expected_mae_low']} to {P['prereg']['H1_expected_mae_high']}."
    fails = int((checks["status"] == "FAIL").sum())
    warns = int((checks["status"] == "WARN").sum())
    by_geo = final.merge(P["pred"][["prediction_id", "geography_name"]], on="prediction_id").groupby("geography_name")["point_estimate"].agg(["count", "mean", "min", "max"]).round(3)
    tr_geo = P["train"].groupby("geography_name")["incidence"].mean().round(3)
    L = ["STEP 7 - FINAL FIT, PREDICTION AND FILE VALIDATION: REPORT", "=" * 66,
         f"Generated {datetime.now():%Y-%m-%d %H:%M}.", "",
         "1. WHAT WAS DONE",
         f"   The {rec} (chosen in Step 5) was refitted on all {len(P['train'])} training rows, with settings tuned by an inner",
         f"   grouped cross-validation that never saw the prediction rows, and used to predict the {len(final)} prediction rows.",
         f"   80% intervals come from the Step 6 interval function (method {P['params']['method']}).", "",
         "2. EXPECTED ERROR (stated before seeing any true values for the prediction set)", exp, pre, "",
         "3. WHAT THE INTERVAL REPRESENTS",
         "   An 80% prediction interval for the incidence a NEW real survey of that category-geography would return at a typical",
         "   sample size. It covers sampling noise (shrinks with more respondents), replicate / wording noise (does not shrink)",
         "   and model uncertainty (shrinks with more training categories and better features). It is NOT uncertainty about the",
         "   long-run true population rate. Cross-validated coverage in Step 6 was close to 80%.", "",
         "4. THE FILE",
         f"   predictions.csv has {len(final)} rows and the columns {', '.join(REQUIRED_COLS)}.",
         f"   Checks: {int((checks['status'] == 'PASS').sum())} passed, {warns} warnings, {fails} failures (see validation_checks.csv).", "",
         "5. PREDICTIONS BY GEOGRAPHY (prediction set) vs TRAINING MEAN INCIDENCE"]
    for g, r in by_geo.iterrows():
        L.append(f"   {g:<16} rows {int(r['count']):>3}   mean {r['mean']:.3f} (range {r['min']:.3f} to {r['max']:.3f})   training mean {tr_geo.get(g, float('nan')):.3f}")
    L += ["", "6. TO READ BY HAND BEFORE SUBMITTING",
          f"   sanity_review.csv lists {len(review)} flagged rows ({int((review['priority'] == 'high').sum())} high priority) with reasons and wording, including the ids named in the plan",
          f"   (P019, P011, P048, P021, P022). geography_consistency.csv compares the same category across countries;",
          f"   {int((geo['flag'] != 'ok').sum()) if len(geo) else 0} categories differ by more than {GEO_SPREAD_FLAG:.0%} and may reflect different wording.", "",
          "7. LIMITS",
          "   - The Step 5 ablation showed that most of the accuracy comes from the LLM prior. Its quality, and giving it to the",
          "     prediction rows in exactly the same way as to the training rows, is the main dependency.",
          "   - Intervals assume a typical sample size; a real test with a very small n would be noisier than shown.",
          "   - Error will be larger for categories unlike anything in training.",
          "   - The 'probability above threshold' file is a read-out of the interval, not a separately calibrated model."]
    (out_dir / "fit_report.txt").write_text("\n".join(L), encoding="utf-8")
    print("    saved fit_report.txt                 - plain-English summary")


# ==============================================================================================
# MAIN
# ==============================================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Step 7 - final fit, prediction and file validation")
    ap.add_argument("--features-train", type=Path, default=None)
    ap.add_argument("--prediction-set", type=Path, default=None, help="the ORIGINAL prediction_set.csv from the brief")
    ap.add_argument("--predictions-example", type=Path, default=None, help="predictions_example.csv from the brief")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--model", type=str, default=None, help="override the model recommended by Step 5")
    ap.add_argument("--thresholds", type=float, nargs="+", default=SALES_THRESHOLDS)
    ap.add_argument("--no-prompt", action="store_true", help="never ask for optional files")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    print("STEP 7 - FINAL FIT, PREDICTION AND FILE VALIDATION")
    default_feat = here / "Step_3_Feature_Engineering" / "features_train.csv"
    feat_path = args.features_train or ask_for_file(f"Path to features_train.csv from Step 3 (Enter = {default_feat}): ", default_feat)
    base_dir = feat_path.resolve().parent.parent
    pred_set = args.prediction_set
    example = args.predictions_example
    if not args.no_prompt:
        if pred_set is None:
            pred_set = ask_optional_file("Path to the ORIGINAL prediction_set.csv from the brief (Enter to skip): ")
        if example is None:
            example = ask_optional_file("Path to predictions_example.csv from the brief (Enter to skip): ")
    default_out = base_dir / OUT_FOLDER_NAME
    if args.out_dir:
        out_dir = args.out_dir
    else:
        raw = input(f"Folder to save the output files (Enter = {default_out}): ").strip()
        out_dir = clean_path(raw) if raw else default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    P = load_inputs(feat_path, pred_set, example, args.model)                      # Step 1
    D = prepare(P)                                                                 # Step 2
    preds, hps, wts, settings = fit_all(D, P)                                      # Step 3
    save(settings, out_dir, "final_model_settings.csv", "settings of the full fit vs Step 5 CV")
    point, lo, hi, pred_logit, dis = make_intervals(D, P, preds)                   # Step 4

    pred = P["pred"].reset_index(drop=True)
    final = pd.DataFrame({"prediction_id": pred["prediction_id"], "point_estimate": point, "lower_80": lo, "upper_80": hi})
    detailed = pred[["prediction_id", "category_name", "geography_name"]].copy()
    detailed["point_estimate"], detailed["lower_80"], detailed["upper_80"] = point, lo, hi
    detailed["width"] = hi - lo
    detailed["pred_logit"] = pred_logit
    detailed["model_disagreement_sd"] = dis
    detailed["nn_top1_similarity"] = pred["nn_top1_similarity"].to_numpy()
    detailed["llm_prior"] = pred["llm_prior"].to_numpy()
    for m, v in preds.items():
        detailed[f"pred_{m}"] = expit(v)
    checks = write_predictions(out_dir, final, P)                                  # Step 5
    save(checks, out_dir, "validation_checks.csv", "every file check with PASS / WARN / FAIL")
    save(detailed.round(5), out_dir, "predictions_detailed.csv", "predictions plus every model's output")

    review = review_rows(D, P, detailed)                                           # Step 6
    save(review, out_dir, "sanity_review.csv", "rows to read by hand, with reasons and wording")
    geo = geography_consistency(pred, detailed)
    save(geo, out_dir, "geography_consistency.csv", "same category across geographies")
    rep = repeated_rows(D, P, detailed)
    save(rep, out_dir, "repeated_rows_check.csv", "repeated category-geographies")
    # soft checks are appended after the review (warnings, they never block the file)
    soft: list[dict] = []
    check(soft, "LLM prior available for every prediction row", bool((pred["llm_prior_available"] == 1).all()),
          f"{int((pred['llm_prior_available'] == 0).sum())} rows without it", critical=False)
    tr_inc = P["train"]["incidence"]
    check(soft, "all point estimates lie inside the range seen in training", bool(final["point_estimate"].between(tr_inc.min(), tr_inc.max()).all()),
          f"training range {tr_inc.min():.3f} to {tr_inc.max():.3f}", critical=False)
    check(soft, "no category differs by more than 20 points across geographies", bool(len(geo) == 0 or (geo["flag"] == "ok").all()),
          f"{int((geo['flag'] != 'ok').sum()) if len(geo) else 0} flagged in geography_consistency.csv", critical=False)
    check(soft, "repeated category-geographies get identical predictions", bool(len(rep) == 0 or rep["identical_across_rows"].all()), "same wording", critical=False)
    checks = pd.concat([checks, pd.DataFrame(soft)], ignore_index=True)
    save(checks, out_dir, "validation_checks.csv", "every file check with PASS / WARN / FAIL (updated)")
    for c in soft:
        print(f"    [{c['status']}] {c['check']}")

    prob = probability_above(detailed, pred_logit, args.thresholds)                # Step 7
    save(prob, out_dir, "probability_above_threshold.csv", "OPTIONAL: P(incidence > threshold) for Sales")

    banner(8, "REPORT", "plain-English summary of the final model, the expected error and the checks")
    write_report(out_dir, P, D, final, detailed, checks, review, geo, rep, hps, wts)

    print("\n" + "=" * 94)
    print(f"DONE. Files written to: {out_dir}")
    print(f"  predictions.csv is the deliverable ({len(final)} rows). Read sanity_review.csv and geography_consistency.csv before submitting.")
    print("  Next: Step 8 (method and validation write-up) and Step 9 (Air Conditioners, Australia to US).")
    print("=" * 94)


if __name__ == "__main__":
    main()
