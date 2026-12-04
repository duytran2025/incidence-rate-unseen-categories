#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
==============================================================================================
STEP 5 - MODEL DEVELOPMENT AND SELECTION
Tracksuit Senior Data Scientist take-home: predict incidence for unseen category-geographies
==============================================================================================

WHY THIS STEP EXISTS
--------------------
The brief has no preferred model family: it assesses the ARGUMENT for the approach and its measured
performance. So we climb a "ladder" of models from very simple to rich, score every rung on the SAME
held-out-category folds from Step 4, and keep what actually earns its place.

All models work on the logit scale (logit = ln(p / (1-p))). This keeps predictions inside (0, 1) after
back-transforming and makes the noise roughly even across low and high incidence rates.

THE MODEL LADDER (each rung adds one idea)
------------------------------------------
  1. global_mean        the same value for every row (the "know nothing" baseline)
  2. geography_mean     the average of the row's country
  3. ridge_structured   regularised linear model on wording, price, geography and category-name features
  4. ridge_all          the same, plus the text embeddings, name-neighbour similarity and the LLM prior
  5. ridge_all_nbr      the same, plus a NEIGHBOUR TARGET ENCODING: the similarity-weighted average
                        incidence of the most name-similar categories found in the training folds
  6. enet_all_nbr       elastic net (ridge + feature selection) on the same inputs
  7. gbm_all_nbr        gradient-boosted trees on the same inputs (can capture interactions)
  7b. rf_all_nbr        random forest on the same inputs (many trees on random feature subsets, averaged)
  8. knn_embedding      average of the nearest categories in text-embedding space ("closest siblings")
  9. hierarchical_EB    ridge + shrunken geography effect + shrunken family-cluster effect
                        (partial pooling, an empirical-Bayes version of a hierarchical model)
 10. stack_ensemble     non-negative blend of rungs 3-9 (including the random forest), with blend weights learned inside each fold

RULES THAT KEEP THE RESULTS HONEST
  * Same folds for every model (fold_assignments.csv from Step 4); whole categories are held out.
  * NESTED tuning: hyperparameters are chosen by a second, inner grouped CV that only sees the
    training part of each outer fold, so the held-out categories never influence any choice.
  * The neighbour target encoding and the stacking weights are also computed inside the training
    part of each fold (they use outcomes, so they must never see held-out rows).
  * Observations are weighted by inverse sampling variance (Step 2), capped at the 95th percentile so a few
    huge-sample rows cannot dominate.

WHAT THE SCRIPT DOES (8 steps; each prints its purpose and what it saved)
  1. LOAD          read the feature table, the Step 4 folds and the neighbour lookup
  2. PREPARE       feature groups, capped weights, neighbour structures, folds
  3. FIT           run the ladder with nested tuning on every scheme, producing out-of-fold predictions
  4. SCORECARD     MAE, RMSE, threshold accuracy; gain over the naive baseline; gap to the noise floor
  5. SELECT        rank the models, test if differences are real (paired bootstrap), pick the final model
  6. CALIBRATE     are the point predictions biased or over/under-confident? (predicted vs observed)
  7. ABLATE        what does each feature group add? (does the LLM prior or the embedding help?)
  8. INTERPRET     ridge coefficients, the pre-registered error check and a plain-English report

INPUTS
  Step_3_Feature_Engineering/features_train.csv, feature_dictionary.csv, neighbour_lookup.csv   (Step 3)
  Step_4_Validation_Design/fold_assignments.csv, pre_registration.csv                            (Step 4)

OUTPUTS (folder "Step_5_Model_Development_Selection")
  model_scorecard.csv        every model on every scheme (headline = primary_category)
  model_selection.csv        ranking, paired comparison against the best, the recommended model
  cv_predictions_models.csv  every out-of-fold point prediction (Step 6 builds intervals from these)
  chosen_hyperparameters.csv what the inner CV selected in each outer fold
  stack_weights.csv          blend weights of the ensemble, per outer fold
  calibration_summary.csv    bias and calibration slope per model
  calibration_bins.csv       predicted vs observed by decile for the recommended model
  ablation_table.csv         what each feature group contributes
  ridge_coefficients.csv     standardised coefficients of ridge_all_nbr fitted on all rows
  model_report.txt           plain-English summary of the method and the result

HOW TO RUN
  python Step_5_Model_Development_Selection.py
  (asks for the path to features_train.csv, the fold file, then the output folder; Enter = default)
  Options:  --quick (fewer repeats, much faster)   --n-jobs 6   --skip-ablation
==============================================================================================
"""
from __future__ import annotations

import argparse
import ast
import re
import time
import unicodedata
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls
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
INNER_FOLDS = 3                  # folds of the inner (tuning) cross-validation
WEIGHT_CAP_QUANTILE = 0.95       # cap row weights at this quantile, then rescale to mean 1
SALES_THRESHOLDS = [0.10, 0.25, 0.50]
N_BOOT = 1000                    # bootstrap draws for the paired model comparison
ABLATION_REPEATS = 3             # repeats of the primary scheme used for the ablation
NEIGHBOUR_GROUP = "neighbour"    # feature_dictionary group of the outcome-free neighbour features
SCHEME_PRIMARY, SCHEME_FAMILY, SCHEME_GEO = "primary_category", "family_cluster", "geography_holdout"
SCHEME_ORDER = {SCHEME_PRIMARY: 0, SCHEME_FAMILY: 1, SCHEME_GEO: 2}
NO_FOLD = "(always in training)"

RIDGE_ALPHAS = [3, 10, 30, 100, 300, 1000]
ENET_GRID = [{"alpha": a, "l1": l} for a in (0.01, 0.03, 0.1) for l in (0.3, 0.7)]
GBM_GRID = [{"lr": 0.05, "iters": 150, "leaves": 4, "min_leaf": 20},
            {"lr": 0.05, "iters": 300, "leaves": 8, "min_leaf": 20},
            {"lr": 0.03, "iters": 300, "leaves": 4, "min_leaf": 40},
            {"lr": 0.05, "iters": 150, "leaves": 3, "min_leaf": 40}]
RF_GRID = [{"mtry": 0.3, "min_leaf": 5}, {"mtry": 0.6, "min_leaf": 5}, {"mtry": 0.3, "min_leaf": 15}]
KNN_GRID = [{"k": k} for k in (5, 10, 20, 40)]
HIER_GRID = [{"alpha": a} for a in (10, 30, 100)]


# ----------------------------------------------------------------------------------------------
# SMALL HELPERS
# ----------------------------------------------------------------------------------------------
def banner(num: int, title: str, purpose: str) -> None:
    print("\n" + "=" * 94)
    print(f"STEP {num}: {title}\n  Purpose: {purpose}")
    print("=" * 94)


def norm_name(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.casefold().strip())


def expit(x):
    """Inverse logit: turns a logit back into a probability (kept local so parallel workers can pickle it)."""
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def clean_path(raw: str) -> Path:
    return Path(raw.strip().strip('"').strip("'")).expanduser()


def ask_for_file(prompt: str, default: Path) -> Path:
    while True:
        raw = input(prompt).strip()
        path = clean_path(raw) if raw else default
        if path.is_file():
            return path
        print(f"    File not found: {path}\n    Please try again.")


def save(df: pd.DataFrame, out_dir: Path, name: str, note: str) -> None:
    df.to_csv(out_dir / name, index=False)
    print(f"    saved {name:<28} {len(df):>6} rows  - {note}")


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


def run_split(D, scheme, rep, fold, tr, te, seed):
    """One outer split: fit every model (with nested tuning), then the stacked ensemble."""
    rng = np.random.default_rng([seed, SCHEME_ORDER[scheme], rep, fold])
    inner = assign_group_folds(D.cat_idx[tr], INNER_FOLDS, rng)
    preds, hps, oofs = {}, [], {}
    for name in SPECS:
        pr, params, oof = tune_and_predict(D, name, tr, te, inner, need_oof=name in STACK_MEMBERS)
        preds[name] = pr
        oofs[name] = oof
        hps.append({"scheme": scheme, "repeat": rep, "fold": fold, "model": name, "chosen": str(params)})
    # STACK: non-negative least squares on the inner out-of-fold predictions, weights rescaled to sum to 1
    M = np.column_stack([oofs[m] for m in STACK_MEMBERS])
    wts, _ = nnls(M, D.y[tr])
    wts = wts / wts.sum() if wts.sum() > 0 else np.full(len(STACK_MEMBERS), 1 / len(STACK_MEMBERS))
    preds["stack_ensemble"] = np.column_stack([preds[m] for m in STACK_MEMBERS]) @ wts
    sw = [{"scheme": scheme, "repeat": rep, "fold": fold, "model": m, "weight": float(w_)}
          for m, w_ in zip(STACK_MEMBERS, wts)]
    recs = [pd.DataFrame({"scheme": scheme, "repeat": rep, "fold": fold, "model": m, "row_id": D.row_id[te],
                          "y": D.p[te], "y_logit": D.y[te], "pred_logit": pr, "pred": expit(pr)})
            for m, pr in preds.items()]
    return pd.concat(recs, ignore_index=True), hps, sw


def run_ablation_split(D, rep, fold, tr, te, jobs):
    """One outer split of the ablation: a fixed-setting ridge and GBM on each feature set."""
    out = []
    for fs in jobs["featsets"]:
        for model, fn, params in (("ridge", fp_ridge, {"alpha": jobs["ridge_alpha"], "fs": fs}),
                                  ("gbm", fp_gbm, {**jobs["gbm_params"], "fs": fs})):
            pr = fn(D, tr, te, params)
            out.append(pd.DataFrame({"featset": fs, "model": model, "repeat": rep, "fold": fold,
                                     "row_id": D.row_id[te], "abs_err": np.abs(expit(pr) - D.p[te])}))
    return pd.concat(out, ignore_index=True)


# ==============================================================================================
# STEP 1 - LOAD
# ==============================================================================================
def load_inputs(feat_path: Path, fold_path: Path):
    banner(1, "LOAD", "read the feature table, the feature dictionary, the neighbour lookup and the Step 4 folds")
    df = pd.read_csv(feat_path)
    need = ["row_id", "category_name", "geography_name", "incidence", "logit_incidence", "sampling_var_logit",
            "weight_inv_var", "tau2_used", "llm_prior_available"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"features_train.csv is missing {miss}. Re-run Step 3.")
    fdict = pd.read_csv(feat_path.parent / "feature_dictionary.csv")
    nb_path = feat_path.parent / "neighbour_lookup.csv"
    nb = pd.read_csv(nb_path) if nb_path.is_file() else None
    fa = pd.read_csv(fold_path)
    print(f"    features_train.csv     : {len(df)} rows, {df['category_name'].nunique()} categories")
    print(f"    feature_dictionary.csv : {len(fdict)} features")
    print(f"    neighbour_lookup.csv   : " + (f"{len(nb)} pairs" if nb is not None else "NOT FOUND (neighbour encoding disabled)"))
    print(f"    fold_assignments.csv   : {fa.shape[1] - 5} fold columns")
    share = df["llm_prior_available"].mean()
    print(f"    LLM prior available for {share:.1%} of training rows")
    if share < 0.95:
        print("    WARNING: the LLM prior is missing for many rows. Check llm_prior_responses.csv and re-run Step 3;")
        print("             the 'does the LLM prior help?' answer below is only meaningful when the prior is filled in.")
    print("  Output of this step: tables in memory (nothing saved yet).")
    return df, fdict, nb, fa


# ==============================================================================================
# STEP 2 - PREPARE
# ==============================================================================================
def prepare(df, fdict, nb, fa):
    banner(2, "PREPARE", "feature groups, capped weights, neighbour structure and the Step 4 folds")
    D = Data()
    fa = fa.set_index("row_id").loc[df["row_id"]].reset_index()      # same row order as df
    D.df = df.reset_index(drop=True)
    D.row_id = df["row_id"].to_numpy()
    D.y = df["logit_incidence"].to_numpy(float)
    D.p = df["incidence"].to_numpy(float)
    D.sv = df["sampling_var_logit"].to_numpy(float)
    D.tau2 = float(df["tau2_used"].iloc[0])
    D.geo = df["geography_name"].to_numpy()
    cat_key = df["category_name"].map(norm_name)
    cats = sorted(cat_key.unique())
    cmap = {c: i for i, c in enumerate(cats)}
    D.cat_idx = cat_key.map(cmap).to_numpy()
    D.n_cat = len(cats)
    D.cluster = fa["cluster_id"].to_numpy()

    # weights: inverse sampling variance + replicate variance (Step 2), capped, rescaled to mean 1
    w = df["weight_inv_var"].to_numpy(float)
    cap = np.quantile(w, WEIGHT_CAP_QUANTILE)
    D.w = np.minimum(w, cap) / np.minimum(w, cap).mean()
    print(f"    weights: capped at the {int(WEIGHT_CAP_QUANTILE * 100)}th percentile; "
          f"{(w > cap).sum()} rows capped; max/min ratio {D.w.max() / D.w.min():.1f}")

    # feature sets from the Step 3 dictionary
    grp = fdict[fdict["feature"].isin(df.columns)].groupby("group")["feature"].apply(list).to_dict()
    D.groups = grp
    D.emb_cols = grp.get("semantic", [])
    structured = [c for g in ("wording", "price", "geography", "category_name") for c in grp.get(g, [])]
    everything = [c for g in grp for c in grp[g]]
    D.featsets = {"structured": (structured, False), "all": (everything, False), "all_nbr": (everything, True)}
    for g, cols in grp.items():
        print(f"    feature group {g:<14}: {len(cols):>2} features")

    # neighbour structure for the target encoding (training categories only)
    D.nb_idx = [np.array([], dtype=int) for _ in range(D.n_cat)]
    D.nb_sim = [np.array([]) for _ in range(D.n_cat)]
    if nb is not None:
        t = nb[nb["table"] == "train"].copy()
        t["a"], t["b"] = t["category_name"].map(norm_name), t["neighbour_category"].map(norm_name)
        t = t[t["a"].isin(cmap) & t["b"].isin(cmap)]
        for a, g in t.groupby("a"):
            D.nb_idx[cmap[a]] = g["b"].map(cmap).to_numpy()
            D.nb_sim[cmap[a]] = g["similarity"].to_numpy(float)
        print(f"    neighbour structure: {int((t.shape[0]))} category-neighbour pairs (all in the training set)")
    else:
        D.featsets["all_nbr"] = (everything, False)

    # folds from Step 4
    folds = {}
    for scheme, prefix in ((SCHEME_PRIMARY, "primary_r"), (SCHEME_FAMILY, "family_r")):
        cols = sorted([c for c in fa.columns if c.startswith(prefix)], key=lambda c: int(c.split("_r")[-1]))
        folds[scheme] = [fa[c].to_numpy(int) for c in cols]
    g = fa["geography_holdout"]
    codes = {v: i for i, v in enumerate(sorted(set(g) - {NO_FOLD}))}
    folds[SCHEME_GEO] = [g.map(lambda v: codes.get(v, -1)).to_numpy(int)]
    print("    folds: " + ", ".join(f"{s} {len(r)} repeat(s)" for s, r in folds.items()))
    print("  Output of this step: the Data object (arrays, feature sets, folds) in memory.")
    return D, folds


# ==============================================================================================
# STEP 3 - FIT
# ==============================================================================================
def run_ladder(D, folds, n_jobs, max_rep):
    banner(3, "FIT", "run the model ladder with nested tuning on every scheme (this is the slow step)")
    for name, (_, grid, cx, desc) in SPECS.items():
        print(f"    {name:<18} {len(grid):>2} setting(s) tried  - {desc}")
    print(f"    {'stack_ensemble':<18} non-negative blend of {len(STACK_MEMBERS)} models, weights learned inside each fold")
    tasks = []
    for scheme, reps in folds.items():
        for r, fid in enumerate(reps[:max_rep.get(scheme, 99)], start=1):
            for f in sorted(set(fid) - {-1}):
                tasks.append((scheme, r, f, np.where(fid != f)[0], np.where(fid == f)[0]))
    print(f"  Running {len(tasks)} outer splits on {n_jobs} worker(s) ...")
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(run_split)(D, s, r, f, tr, te, SEED) for s, r, f, tr, te in tasks)
    print(f"  Finished in {time.time() - t0:.0f} s.")
    cv = pd.concat([r[0] for r in res], ignore_index=True)
    hp = pd.DataFrame([h for r in res for h in r[1]])
    sw = pd.DataFrame([s for r in res for s in r[2]])
    print("  Output of this step: out-of-fold predictions for every model, scheme, repeat and row.")
    return cv, hp, sw


# ==============================================================================================
# STEP 4 - SCORECARD
# ==============================================================================================
def score_block(d: pd.DataFrame) -> dict:
    err = d["pred"] - d["y"]
    out = {"n_rows": len(d), "MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
           "MAE_logit": (d["pred_logit"] - d["y_logit"]).abs().mean(),
           "RMSE_logit": float(np.sqrt(((d["pred_logit"] - d["y_logit"]) ** 2).mean()))}
    for t in SALES_THRESHOLDS:
        out[f"correct_side_of_{int(t * 100)}pct"] = ((d["pred"] >= t) == (d["y"] >= t)).mean()
    return out


def build_scorecard(cv: pd.DataFrame, floor_mae: float) -> pd.DataFrame:
    banner(4, "SCORECARD", "score every model on every scheme; compare with the naive baseline and the noise floor")
    per = pd.DataFrame([{"scheme": s, "model": m, "repeat": r, **score_block(d)}
                        for (s, m, r), d in cv.groupby(["scheme", "model", "repeat"])])
    metrics = [c for c in per.columns if c not in ("scheme", "model", "repeat")]
    card = per.groupby(["scheme", "model"])[metrics].mean()
    card["MAE_sd_across_repeats"] = per.groupby(["scheme", "model"])["MAE"].std().fillna(0)
    card = card.reset_index()
    naive = card[card.model == "global_mean"].set_index("scheme")["MAE"]
    card["gain_vs_global_mean_pct"] = 100 * (1 - card["MAE"] / card["scheme"].map(naive))
    card["gap_to_noise_floor"] = card["MAE"] - floor_mae
    card["complexity"] = card["model"].map(COMPLEXITY)
    card = card.sort_values(["scheme", "MAE"], key=lambda s: s.map(SCHEME_ORDER) if s.name == "scheme" else s).round(4)
    prim = card[card.scheme == SCHEME_PRIMARY][["model", "MAE", "RMSE", "MAE_sd_across_repeats", "gain_vs_global_mean_pct"]]
    print(prim.to_string(index=False))
    print(f"  (primary scheme, probability scale; MAE 0.08 = 8 points; noise floor = {floor_mae:.3f})")
    return card


# ==============================================================================================
# STEP 5 - SELECT
# ==============================================================================================
def select_model(cv: pd.DataFrame, card: pd.DataFrame, D: Data):
    banner(5, "SELECT", "rank the models and test whether the differences are real (paired bootstrap over categories)")
    prim = cv[cv.scheme == SCHEME_PRIMARY].copy()
    prim["abs_err"] = (prim["pred"] - prim["y"]).abs()
    per_row = prim.groupby(["model", "row_id"])["abs_err"].mean().reset_index()      # average over repeats
    cat_of = pd.Series(D.cat_idx, index=D.row_id)
    per_row["cat"] = per_row["row_id"].map(cat_of)
    models = sorted(per_row["model"].unique())
    cat_sum = {m: per_row[per_row.model == m].groupby("cat")["abs_err"].sum() for m in models}
    cat_n = per_row[per_row.model == models[0]].groupby("cat")["abs_err"].count()
    cats = cat_n.index.to_numpy()
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(cats), size=(N_BOOT, len(cats)))
    n_b = cat_n.to_numpy()[draws].sum(axis=1)
    boot = {m: cat_sum[m].reindex(cats).to_numpy()[draws].sum(axis=1) / n_b for m in models}

    pc = card[card.scheme == SCHEME_PRIMARY].set_index("model")
    best = pc["MAE"].idxmin()
    rows = []
    for m in pc.sort_values("MAE").index:
        diff = boot[m] - boot[best]
        rows.append({"rank": 0, "model": m, "MAE_primary": pc.loc[m, "MAE"],
                     "MAE_se_bootstrap": float(boot[m].std()),
                     "MAE_family_cluster": card[(card.scheme == SCHEME_FAMILY) & (card.model == m)]["MAE"].squeeze(),
                     "MAE_geography_holdout": card[(card.scheme == SCHEME_GEO) & (card.model == m)]["MAE"].squeeze(),
                     "gain_vs_global_mean_pct": pc.loc[m, "gain_vs_global_mean_pct"],
                     "diff_vs_best": pc.loc[m, "MAE"] - pc.loc[best, "MAE"],
                     "diff_ci95_low": float(np.percentile(diff, 2.5)), "diff_ci95_high": float(np.percentile(diff, 97.5)),
                     "complexity": COMPLEXITY[m]})
    sel = pd.DataFrame(rows)
    sel["rank"] = np.arange(1, len(sel) + 1)
    sel["clearly_worse_than_best"] = (sel["diff_ci95_low"] > 0) & (sel["model"] != best)
    se_best = sel.loc[sel.model == best, "MAE_se_bootstrap"].iloc[0]
    within = sel[sel["MAE_primary"] <= pc.loc[best, "MAE"] + se_best]
    parsimonious = within.sort_values(["complexity", "MAE_primary"]).iloc[0]["model"]
    sel["within_1se_of_best"] = sel["model"].isin(within["model"])
    sel["recommended_final"] = sel["model"] == best
    sel["parsimonious_alternative"] = sel["model"] == parsimonious
    sel = sel.round(4)
    print(sel[["rank", "model", "MAE_primary", "MAE_se_bootstrap", "diff_vs_best", "clearly_worse_than_best",
               "within_1se_of_best"]].to_string(index=False))
    print(f"  Best by primary MAE : {best}")
    print(f"  Simplest model within 1 standard error of the best: {parsimonious}")
    print("  'clearly_worse_than_best' = the 95% bootstrap interval of the MAE difference excludes zero.")
    return sel, best, parsimonious


# ==============================================================================================
# STEP 6 - CALIBRATE (point predictions)
# ==============================================================================================
def calibrate(cv: pd.DataFrame, best: str):
    banner(6, "CALIBRATE", "are the point predictions biased, or too extreme / too timid? (predicted vs observed)")
    prim = cv[cv.scheme == SCHEME_PRIMARY]
    rows, bins = [], None
    for m, d in prim.groupby("model"):
        r = d.groupby("row_id")[["y", "y_logit", "pred", "pred_logit"]].mean().reset_index()   # average over repeats
        if r["pred_logit"].std() < 0.05:                       # (near-)constant predictions: a slope is meaningless
            slope, intercept = np.nan, np.nan
        else:
            slope, intercept = np.polyfit(r["pred_logit"], r["y_logit"], 1)
        rows.append({"model": m, "mean_bias_pred_minus_obs": (r["pred"] - r["y"]).mean(),
                     "calibration_slope": slope, "calibration_intercept": intercept,
                     "correlation_pred_obs": np.corrcoef(r["pred"], r["y"])[0, 1]})
        if m == best:
            r["decile"] = pd.qcut(r["pred"], 10, labels=False, duplicates="drop") + 1
            bins = r.groupby("decile").agg(n=("y", "size"), mean_predicted=("pred", "mean"), mean_observed=("y", "mean")).reset_index()
            bins["gap_pred_minus_obs"] = bins["mean_predicted"] - bins["mean_observed"]
    summ = pd.DataFrame(rows).round(4).sort_values("calibration_slope")
    print(summ.to_string(index=False))
    print("  (global_mean predicts almost the same value everywhere, so its slope is left blank.)")
    print("  Calibration slope = 1 is ideal. Below 1: predictions are too extreme (over-confident about spread).")
    print("  Above 1: predictions are too timid (pulled too hard toward the average). Bias near 0 is ideal.")
    return summ, bins.round(4)


# ==============================================================================================
# STEP 7 - ABLATE
# ==============================================================================================
def ablation(D, folds, hp, n_jobs, max_rep):
    banner(7, "ABLATE", "what does each feature group add? (drop one group at a time, and add one group to a base)")
    groups = {g: c for g, c in D.groups.items()}
    groups["neighbour_target_encoding"] = []                       # the outcome-based neighbour encoding
    everything = D.featsets["all"][0]
    base_cols = [c for g in ("wording", "price", "geography") for c in D.groups.get(g, [])]
    fs = {"FULL": (everything, True), "BASE (wording+price+geography)": (base_cols, False)}
    for g, cols in groups.items():
        if g == "neighbour_target_encoding":
            fs[f"drop {g}"] = (everything, False)
            fs[f"add {g}"] = (base_cols, True)
        else:
            fs[f"drop {g}"] = ([c for c in everything if c not in cols], True)
            fs[f"add {g}"] = (list(dict.fromkeys(base_cols + cols)), False)
    D.featsets.update({k: v for k, v in fs.items()})
    ra = [ast.literal_eval(c)["alpha"] for c in hp[hp.model == "ridge_all_nbr"]["chosen"]]
    gb = Counter(hp[hp.model == "gbm_all_nbr"]["chosen"]).most_common(1)[0][0]
    jobs = {"featsets": list(fs), "ridge_alpha": float(np.median(ra)), "gbm_params": ast.literal_eval(gb)}
    jobs["gbm_params"].pop("fs", None)
    print(f"    fixed settings for the ablation: ridge alpha {jobs['ridge_alpha']:.0f}; GBM {jobs['gbm_params']}")
    tasks = []
    for r, fid in enumerate(folds[SCHEME_PRIMARY][:min(ABLATION_REPEATS, max_rep.get(SCHEME_PRIMARY, 99))], start=1):
        for f in sorted(set(fid)):
            tasks.append((r, f, np.where(fid != f)[0], np.where(fid == f)[0]))
    print(f"  Running {len(tasks)} splits x {len(fs)} feature sets x 2 models ...")
    t0 = time.time()
    res = pd.concat(Parallel(n_jobs=n_jobs)(delayed(run_ablation_split)(D, r, f, tr, te, jobs) for r, f, tr, te in tasks),
                    ignore_index=True)
    print(f"  Finished in {time.time() - t0:.0f} s.")
    mae = res.groupby(["featset", "model"])["abs_err"].mean().unstack("model")
    full, base = mae.loc["FULL"], mae.loc["BASE (wording+price+geography)"]
    rows = []
    for g in groups:
        d_ridge, d_gbm = mae.loc[f"drop {g}", "ridge"] - full["ridge"], mae.loc[f"drop {g}", "gbm"] - full["gbm"]
        a_ridge, a_gbm = mae.loc[f"add {g}", "ridge"] - base["ridge"], mae.loc[f"add {g}", "gbm"] - base["gbm"]
        avg_drop = (d_ridge + d_gbm) / 2
        rows.append({"feature_group": g,
                     "ridge_MAE_without": mae.loc[f"drop {g}", "ridge"], "ridge_change_when_dropped": d_ridge,
                     "gbm_MAE_without": mae.loc[f"drop {g}", "gbm"], "gbm_change_when_dropped": d_gbm,
                     "ridge_change_when_added_to_base": a_ridge, "gbm_change_when_added_to_base": a_gbm,
                     "verdict": "helps" if avg_drop > 0.0015 else ("no clear effect" if avg_drop > -0.0015 else "hurts")})
    tab = pd.DataFrame(rows).sort_values("ridge_change_when_dropped", ascending=False).round(4)
    ref = pd.DataFrame([{"feature_group": "(reference) FULL model MAE", "ridge_MAE_without": full["ridge"], "gbm_MAE_without": full["gbm"]},
                        {"feature_group": "(reference) BASE model MAE", "ridge_MAE_without": base["ridge"], "gbm_MAE_without": base["gbm"]}]).round(4)
    tab = pd.concat([ref, tab], ignore_index=True)
    print(tab[["feature_group", "ridge_change_when_dropped", "gbm_change_when_dropped", "verdict"]].to_string(index=False))
    print(f"  FULL MAE: ridge {full['ridge']:.4f}, gbm {full['gbm']:.4f}.  BASE: ridge {base['ridge']:.4f}, gbm {base['gbm']:.4f}.")
    print("  'change_when_dropped' > 0 means the model got WORSE without that group (the group helps).")
    return tab


# ==============================================================================================
# STEP 8 - INTERPRET and REPORT
# ==============================================================================================
def ridge_coefficients(D, hp) -> pd.DataFrame:
    alpha = float(np.median([ast.literal_eval(c)["alpha"] for c in hp[hp.model == "ridge_all_nbr"]["chosen"]]))
    allidx = np.arange(len(D.df))
    cols, _ = D.featsets["all_nbr"]
    X = design(D, "all_nbr", allidx)
    _, pipe = _fit_linear(Ridge(alpha=alpha), D, allidx, allidx[:5], "all_nbr")
    names = list(cols) + ["nbr_mean_logit", "nbr_max_similarity", "nbr_count"]
    imp = pipe.steps[0][1]
    out_names = list(imp.get_feature_names_out(names))
    coef = pipe.steps[-1][1].coef_
    return pd.DataFrame({"feature": out_names, "standardised_coefficient": coef,
                         "abs_coefficient": np.abs(coef)}).sort_values("abs_coefficient", ascending=False).round(4)


def read_h1(fold_path: Path):
    p = fold_path.parent / "pre_registration.csv"
    if not p.is_file():
        return None
    r = pd.read_csv(p).set_index("item")["value"]
    try:
        return float(r["H1_expected_mae_low"]), float(r["H1_expected_mae_high"])
    except KeyError:
        return None


def write_report(out_dir, df, card, sel, best, parsimonious, calib, abl, floor_mae, h1, coefs, llm_share):
    pc = card[card.scheme == SCHEME_PRIMARY].set_index("model")
    fam = card[card.scheme == SCHEME_FAMILY].set_index("model")
    geo = card[card.scheme == SCHEME_GEO].set_index("model")
    L = ["STEP 5 - MODEL DEVELOPMENT AND SELECTION: REPORT", "=" * 64,
         f"Generated {datetime.now():%Y-%m-%d %H:%M}.  {len(df)} training rows, {df['category_name'].nunique()} categories.", "",
         "1. METHOD",
         "   Eleven models were fitted from simple to rich (see model_scorecard.csv). Every model was scored on the same",
         "   held-out-category folds from Step 4, with hyperparameters, the neighbour target encoding and the ensemble",
         "   weights all chosen inside the training part of each fold (nested), so held-out categories never leak in.", "",
         "2. RESULT (primary scheme, whole categories held out; probability scale)"]
    for m, r in pc.sort_values("MAE").iterrows():
        L.append(f"   {m:<18} MAE {r.MAE:.4f}   RMSE {r.RMSE:.4f}   {r.gain_vs_global_mean_pct:5.1f}% better than the naive baseline")
    L += ["", f"   Naive baseline (global mean): {pc.loc['global_mean', 'MAE']:.4f}.   Noise floor: {floor_mae:.4f}.",
          f"   Recommended final model: {best}  (MAE {pc.loc[best, 'MAE']:.4f}).",
          f"   Simplest model within 1 standard error of the best: {parsimonious} (MAE {pc.loc[parsimonious, 'MAE']:.4f}).", "",
          "3. STRESS TESTS FOR THE RECOMMENDED MODEL",
          f"   Family-cluster scheme (no name-similar sibling in training): MAE {fam.loc[best, 'MAE']:.4f}",
          f"   Geography hold-out (a country the model never saw)        : MAE {geo.loc[best, 'MAE']:.4f}",
          f"   Expected error on the prediction set: between {pc.loc[best, 'MAE']:.3f} (primary) and {fam.loc[best, 'MAE']:.3f} (family-cluster),",
          "   because the prediction set has fewer close name-neighbours than the training set (see Step 4).", ""]
    if h1:
        v = pc.loc[best, "MAE"]
        verdict = "INSIDE" if h1[0] <= v <= h1[1] else ("BELOW (better than)" if v < h1[0] else "ABOVE (worse than)")
        L += ["4. PRE-REGISTERED EXPECTATION (H1 from Step 4)",
              f"   Expected final-model MAE {h1[0]:.2f} to {h1[1]:.2f}; observed {v:.4f}, which is {verdict} the expected range.",
              "   The pre-registration is left unchanged; report the difference in the write-up.", ""]
    b = calib[calib.model == best].iloc[0]
    L += ["5. CALIBRATION OF THE POINT PREDICTIONS",
          f"   {best}: mean bias {b.mean_bias_pred_minus_obs:+.4f}, calibration slope {b.calibration_slope:.2f} (1.00 is ideal).", "",
          "6. WHAT EACH FEATURE GROUP ADDS (ablation; positive change when dropped = the group helps)"]
    if abl is not None:
        for _, r in abl[~abl.feature_group.str.startswith("(reference)")].iterrows():
            L.append(f"   {r.feature_group:<28} ridge {r.ridge_change_when_dropped:+.4f}   gbm {r.gbm_change_when_dropped:+.4f}   -> {r.verdict}")
    else:
        L.append("   (ablation skipped)")
    if abl is not None:
        g = abl[~abl.feature_group.str.startswith("(reference)")].copy()
        g["avg"] = (g["ridge_change_when_dropped"] + g["gbm_change_when_dropped"]) / 2
        top = g.sort_values("avg", ascending=False).iloc[0]
        rest = g.drop(top.name)["avg"].clip(lower=0).sum()
        if top["avg"] > 0.01 and top["avg"] > 3 * rest:
            L += ["", f"   KEY FINDING: most of the accuracy gain comes from one group, '{top.feature_group}' (MAE rises by about",
                  f"   {top['avg']:.3f} without it, against {rest:.3f} for all other groups combined). The quality and provenance of",
                  "   that feature is now the main risk: the prediction set must receive it in exactly the same way (same prompt,",
                  "   same model, no access to the training outcomes), and the write-up should say so."]
    if llm_share < 0.95:
        L += ["", f"   CAUTION: the LLM prior was available for only {llm_share:.0%} of rows, so its verdict above is unreliable."]
    L += ["", "7. NOTES AND LIMITS",
          "   - Intervals are NOT built here; Step 6 uses cv_predictions_models.csv to build calibrated intervals.",
          "   - hierarchical_EB is an empirical-Bayes version of the hierarchical model (partial pooling) written with",
          "     numpy because PyMC/Stan are not assumed to be installed; a full Bayesian fit is a possible extension.",
          "   - Differences smaller than the bootstrap standard error (model_selection.csv) should not be over-interpreted.",
          "   - The top ridge coefficients are in ridge_coefficients.csv for the interpretability argument."]
    (out_dir / "model_report.txt").write_text("\n".join(L), encoding="utf-8")
    print("    saved model_report.txt            - plain-English summary")


# ==============================================================================================
# MAIN
# ==============================================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Step 5 - model development and selection")
    ap.add_argument("--features-train", type=Path, default=None)
    ap.add_argument("--fold-assignments", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--quick", action="store_true", help="2 primary repeats, 1 repeat for other schemes, 1 ablation repeat")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    print("STEP 5 - MODEL DEVELOPMENT AND SELECTION")
    default_feat = here / "Step_3_Feature_Engineering" / "features_train.csv"
    if not default_feat.is_file() and (here / "Feature_Engineering" / "features_train.csv").is_file():
        default_feat = here / "Feature_Engineering" / "features_train.csv"      # older folder name (before the Step_N_ prefix)
    feat_path = args.features_train or ask_for_file(f"Path to features_train.csv from Step 3 (Enter = {default_feat}): ", default_feat)
    base_dir = feat_path.resolve().parent.parent
    default_fold = base_dir / "Step_4_Validation_Design" / "fold_assignments.csv"
    fold_path = args.fold_assignments or ask_for_file(f"Path to fold_assignments.csv from Step 4 (Enter = {default_fold}): ", default_fold)
    default_out = base_dir / "Step_5_Model_Development_Selection"
    if args.out_dir:
        out_dir = args.out_dir
    else:
        raw = input(f"Folder to save the output files (Enter = {default_out}): ").strip()
        out_dir = clean_path(raw) if raw else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    max_rep = {SCHEME_PRIMARY: 2, SCHEME_FAMILY: 1, SCHEME_GEO: 1} if args.quick else {}

    df, fdict, nb, fa = load_inputs(feat_path, fold_path)                       # Step 1
    D, folds = prepare(df, fdict, nb, fa)                                       # Step 2
    p = D.p
    floor_mae = float(np.mean(np.sqrt(2 / np.pi) * p * (1 - p) * np.sqrt(D.sv + D.tau2)))

    cv, hp, sw = run_ladder(D, folds, args.n_jobs, max_rep)                     # Step 3
    print("  Saving the raw outputs of the fit:")
    save(cv.round(5), out_dir, "cv_predictions_models.csv", "every out-of-fold point prediction")
    save(hp, out_dir, "chosen_hyperparameters.csv", "setting chosen by the inner CV, per outer fold")
    save(sw.round(4), out_dir, "stack_weights.csv", "ensemble blend weights, per outer fold")

    card = build_scorecard(cv, floor_mae)                                       # Step 4
    save(card, out_dir, "model_scorecard.csv", "every model on every scheme")

    sel, best, parsimonious = select_model(cv, card, D)                         # Step 5
    save(sel, out_dir, "model_selection.csv", "ranking, paired comparison, recommended model")

    calib, bins = calibrate(cv, best)                                           # Step 6
    save(calib, out_dir, "calibration_summary.csv", "bias and slope per model")
    save(bins, out_dir, "calibration_bins.csv", f"predicted vs observed by decile ({best})")

    abl = None
    if not args.skip_ablation:                                                  # Step 7
        abl = ablation(D, folds, hp, args.n_jobs, {SCHEME_PRIMARY: 1} if args.quick else {})
        save(abl, out_dir, "ablation_table.csv", "what each feature group contributes")

    banner(8, "INTERPRET", "ridge coefficients, the pre-registered error check and the plain-English report")
    coefs = ridge_coefficients(D, hp)
    save(coefs, out_dir, "ridge_coefficients.csv", "standardised coefficients (ridge_all_nbr, all rows)")
    print("    largest coefficients: " + ", ".join(f"{r.feature} ({r.standardised_coefficient:+.2f})" for r in coefs.head(5).itertuples()))
    write_report(out_dir, df, card, sel, best, parsimonious, calib, abl, floor_mae, read_h1(fold_path), coefs,
                 float(df["llm_prior_available"].mean()))

    print("\n" + "=" * 94)
    print(f"DONE. Files written to: {out_dir}")
    print(f"  Recommended final model: {best}.  Start with model_report.txt, then model_scorecard.csv and model_selection.csv.")
    print("  Step 6 builds calibrated 80% intervals from cv_predictions_models.csv.")
    print("=" * 94)


if __name__ == "__main__":
    main()
