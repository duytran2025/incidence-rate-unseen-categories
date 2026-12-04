#!/usr/bin/env python3
"""
STEP 9 - APPLICATION: AIR CONDITIONERS IN THE UNITED STATES
===========================================================
Question
    Australia measured 34.6% for Air Conditioners ("In the past 2 years have you purchased an air conditioner
    for your home?", n about 1,966). What incidence would the same question return in the United States,
    and how far can we trust that number?

Why this is a different problem from Step 7
    Step 7 predicted categories nobody had measured anywhere. Here the category HAS been measured, in another
    market. The question is how much a category's incidence moves when it crosses from Australia to the US.
    We can learn that from the 79 categories already observed in both countries.

What the script does (each step prints what it did and what it produced)
    STEP 1  LOAD          read the training features, Step 5's out-of-fold predictions and the Air Conditioners row.
    STEP 2  PAIRS         build the table of categories observed in BOTH Australia and the US with the SAME wording
                          window, and the observed AU -> US shift on the logit scale. Tag each category by type.
    STEP 3  SHIFT MODELS  four ways to predict the shift (constant; by category type; by AU level; level + home
                          durable). Score each by leave-one-category-out error and pick one by a rule fixed here.
    STEP 4  MODEL-ONLY    predict the US value from wording alone, with the AU observation REMOVED from training
                          (reuses Step 7's fitting code), as an independent cross-check.
    STEP 5  COMBINE       test whether blending the anchor estimate with the model-only estimate beats the anchor
                          alone, by leave-one-category-out error, and pick the weight the data support.
    STEP 6  INTERVAL      80% interval from the leave-one-category-out errors (conformal), widened to span every
                          plausible shift model; uncertainty broken down by source.
    STEP 7  WHAT IF       scenarios, probability of exceeding sales thresholds, and what the data cannot see.
    STEP 8  REPORT        plain-English report with a trust statement and a recommendation.

Outputs (default folder: Step_9_Prediction_AirCon_USA, next to Step_3_Feature_Engineering)
    aircon_us_prediction.csv       the answer: point estimate and 80% interval, with the main ingredients
    methods_comparison.csv         every estimate side by side, with its validation error
    shift_model_validation.csv     leave-one-category-out scores of the four shift models
    combination_weights.csv        validation error against the weight given to the model-only estimate
    uncertainty_breakdown.csv      where the interval comes from
    sensitivity_scenarios.csv      what the estimate becomes under other assumed shifts
    probability_above_threshold.csv   chance the US incidence exceeds each sales threshold
    paired_categories.csv          every AU/US pair, included or excluded, with the reason
    category_type_map.csv          the type given to each category (edit it and re-run with --type-map)
    fig_shift_vs_au_level.png, fig_estimates.png, aircon_us_report.txt

Needs: Python 3.9+, numpy, pandas, scipy, scikit-learn (as Steps 5-7), matplotlib for the two pictures,
and Step_7_Final_Fit_Prediction_Validation.py in the same folder for the model-only estimate (optional).

Run:  python Step_9_Prediction_AirCon_USA.py          (asks where to read and save; Enter = default)
      python Step_9_Prediction_AirCon_USA.py --features-train path/features_train.csv --out-dir path/out --no-prompt
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# SETTINGS (everything that could change the answer is here, in one place)
# ----------------------------------------------------------------------------------------------
OUT_FOLDER_NAME = "Step_9_Prediction_AirCon_USA"
CATEGORY = "Air Conditioners"
SRC_GEO, DST_GEO = "Australia", "United States"
DST_DUMMY = "geo_united_states"          # the geography column that marks a US row in features_train.csv
BRIEF_AU_INCIDENCE = 0.346               # figures quoted in the brief; the script checks the data against them
BRIEF_AU_N = 1966
LEVEL = 0.80                             # interval level required by the brief
Z80 = 1.2815515655446004                 # normal quantile for the central 80% interval
MAX_PRICE_RATIO = 1.5                    # a pair is dropped if its price thresholds differ by more than this
MIN_PAIRS = 20                           # stop if fewer comparable pairs than this
THRESHOLDS = [0.10, 0.25, 0.50]          # example sales thresholds (the real one is not given)
WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)    # weight given to the anchor estimate
EB_FLOOR = 0.003                         # smallest between-type variance allowed in the type-shrinkage model
SHIFT_ORDER = ["S0_constant", "S1_by_type", "S2_by_AU_level", "S3_level_plus_home"]   # simplest first
SHIFT_TEXT = {
    "S0_constant": "same logit shift for every category (the average AU->US move)",
    "S1_by_type": "shift depends on category type (home durables, food and care, finance, digital, apparel), shrunk toward the average",
    "S2_by_AU_level": "shift depends on how common the category already is in Australia",
    "S3_level_plus_home": "shift depends on the AU level and on whether the category is a home durable",
}

# category type = first rule that matches the lower-cased category name (editable through category_type_map.csv)
TYPE_RULES = [
    ("home_durable", r"air condition|flooring|\brugs?\b|household appliance|bedding|mattress|homeware|cookware|bonding|sealing|real estate|furniture|heating|appliance"),
    ("services_finance", r"insurance|banking|\bbank|loan|mortgage|pay later|money transfer|airline|cruise|charit|fitness|accounting"),
    ("digital_media", r"\bapps?\b|streaming|social media|gambling|dating|audio|music|virtual assistant|creative tools|gaming|artists"),
    ("apparel_accessories", r"clothing|apparel|wear\b|hats|sandals|footwear|underwear|socks|streetwear|bags|leather|sportswear|merchandise"),
    ("fmcg_care", r"food|snack|chocolate|confection|wine|beer|spirits|drink|beverage|coffee|yoghurt|cheese|spice|condiment|vitamin|supplement|care\b|skin|hair|cosmetic|tan\b|fragrance|laundry|pest|treats|pet|soft drinks|suncare|body"),
]
DEFAULT_TYPE = "other"


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def banner(num, title, purpose):
    print("\n" + "=" * 94)
    print(f"STEP {num}: {title}\n  Purpose: {purpose}")
    print("=" * 94)


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def clean_path(raw: str) -> Path:
    return Path(raw.strip().strip('"').strip("'"))


def ask(prompt: str, default: Path) -> Path:
    try:
        raw = input(f"{prompt}\n  [Enter = {default}]: ").strip()
    except EOFError:
        raw = ""
    return clean_path(raw) if raw else default


def save(df: pd.DataFrame, out_dir: Path, name: str, note: str) -> None:
    df.to_csv(out_dir / name, index=False)
    print(f"    saved {name:<34} {note}")


def conformal_quantile(abs_err: np.ndarray, level: float = LEVEL) -> float:
    """Finite-sample-corrected quantile of absolute errors: the ceil((n+1)*level)-th smallest."""
    a = np.sort(np.asarray(abs_err, dtype=float))
    k = math.ceil((len(a) + 1) * level)
    return float(a[min(k, len(a)) - 1])


def category_type(name: str, override: dict | None = None) -> str:
    if override and name in override:
        return override[name]
    low = name.lower()
    for t, pat in TYPE_RULES:
        if re.search(pat, low):
            return t
    return DEFAULT_TYPE


# ----------------------------------------------------------------------------------------------
# STEP 1 - LOAD
# ----------------------------------------------------------------------------------------------
def load_inputs(feat_path: Path):
    banner(1, "LOAD", "read the training features, the cleaned table (for sample sizes) and Step 5's out-of-fold predictions")
    base = feat_path.resolve().parent.parent
    train = pd.read_csv(feat_path)
    clean_p = base / "Step_1_Cleaned_Data" / "train_clean.csv"
    if clean_p.is_file():
        clean = pd.read_csv(clean_p, usecols=lambda c: c in ("row_id", "n"))
        if "n" in train.columns:              # features_train.csv already carries n: keep it
            clean = clean.drop(columns=["n"])
        if clean.shape[1] > 1:
            train = train.merge(clean, on="row_id", how="left")
    if "n" not in train.columns:
        print(f"    note: no sample size column found (looked in features_train.csv and {clean_p}); sample sizes shown as n/a")
        train["n"] = np.nan
    need = {"row_id", "category_name", "geography_name", "logit_incidence", "incidence", "sampling_var_logit", "recall_months", "tau2_used"}
    miss = need - set(train.columns)
    if miss:
        raise SystemExit(f"features_train.csv lacks columns {sorted(miss)}; re-run Step 3.")

    sel_p = base / "Step_5_Model_Development_Selection" / "model_selection.csv"
    cv_p = base / "Step_5_Model_Development_Selection" / "cv_predictions_models.csv"
    rec, oof = None, None
    if sel_p.is_file() and cv_p.is_file():
        sel = pd.read_csv(sel_p)
        rec = sel.loc[sel["recommended_final"], "model"].iloc[0] if sel["recommended_final"].any() else sel.sort_values("MAE_primary").iloc[0]["model"]
        cv = pd.read_csv(cv_p)
        cv = cv[(cv["scheme"] == "primary_category") & (cv["model"] == rec)]
        oof = cv.groupby("row_id")["pred_logit"].mean().rename("oof_logit").reset_index()
        train = train.merge(oof, on="row_id", how="left")
        print(f"    Step 5 out-of-fold predictions of '{rec}' attached to {train['oof_logit'].notna().sum()} rows")
        print("    (an out-of-fold prediction was made WITHOUT seeing that row's category, so it is an honest model-only estimate)")
    else:
        train["oof_logit"] = np.nan
        print("    Step 5 files not found: the model-only comparison and the combination step will be skipped")

    p7 = base / "Step_7_Fit_Prediction_Validation" / "predictions.csv"
    step7_width = float((lambda d: (d["upper_80"] - d["lower_80"]).median())(pd.read_csv(p7))) if p7.is_file() else np.nan

    ac = train[(train["category_name"] == CATEGORY) & (train["geography_name"] == SRC_GEO)]
    if len(ac) != 1:
        raise SystemExit(f"Expected exactly one '{CATEGORY}' row in {SRC_GEO}, found {len(ac)}.")
    ac = ac.iloc[0]
    n_ac = ac["n"] if pd.notna(ac.get("n")) else float("nan")
    print(f"\n    {CATEGORY}, {SRC_GEO}: incidence {ac['incidence']:.4f} (brief: {BRIEF_AU_INCIDENCE}), n {n_ac:,.0f} (brief: about {BRIEF_AU_N:,})")
    if abs(ac["incidence"] - BRIEF_AU_INCIDENCE) > 0.002:
        print("    WARNING: the incidence in the data differs from the 34.6% quoted in the brief. Check Step 1.")
    if pd.notna(n_ac) and abs(n_ac - BRIEF_AU_N) > 0.05 * BRIEF_AU_N:
        print("    WARNING: the sample size differs from the brief by more than 5%.")
    exists_us = ((train["category_name"] == CATEGORY) & (train["geography_name"] == DST_GEO)).any()
    if exists_us:
        print(f"    WARNING: {CATEGORY} already has a {DST_GEO} row in training. This step assumes it does not; check the data.")
    print(f"    {DST_GEO} training rows: {(train['geography_name'] == DST_GEO).sum()}; typical n there: "
          f"{train.loc[train['geography_name'] == DST_GEO, 'n'].median():,.0f}")
    print("  Output of this step: training table with sample sizes and out-of-fold model predictions; the Air Conditioners AU row.")
    return dict(train=train, ac=ac, rec=rec, base=base, step7_width=step7_width)


# ----------------------------------------------------------------------------------------------
# STEP 2 - PAIRS
# ----------------------------------------------------------------------------------------------
def build_pairs(train: pd.DataFrame, type_override: dict | None):
    banner(2, "PAIRS", "find categories observed in BOTH Australia and the US with comparable wording, and measure the AU -> US shift")
    g = (train.groupby(["category_name", "geography_name"])
         .agg(lg=("logit_incidence", "mean"), k=("row_id", "size"), sv=("sampling_var_logit", "mean"),
              rm=("recall_months", "first"), pt=("price_threshold_usd_approx", "first") if "price_threshold_usd_approx" in train else ("recall_months", "first"),
              oof=("oof_logit", "mean"), n=("n", "mean")).reset_index())
    if "price_threshold_usd_approx" not in train:
        g["pt"] = np.nan
    a = g[g["geography_name"] == SRC_GEO].set_index("category_name")
    u = g[g["geography_name"] == DST_GEO].set_index("category_name")
    p = a.join(u, lsuffix="_a", rsuffix="_u", how="inner").reset_index()
    p["d"] = p["lg_u"] - p["lg_a"]

    reasons = []
    for r in p.itertuples():
        why = []
        if not (pd.isna(r.rm_a) and pd.isna(r.rm_u)) and r.rm_a != r.rm_u:
            why.append(f"recall window differs ({r.rm_a:g} vs {r.rm_u:g} months)")
        if pd.notna(r.pt_a) and pd.notna(r.pt_u) and max(r.pt_a, r.pt_u) / max(min(r.pt_a, r.pt_u), 1e-9) > MAX_PRICE_RATIO:
            why.append("price threshold differs")
        if (pd.notna(r.pt_a) != pd.notna(r.pt_u)):
            why.append("price threshold in only one country")
        reasons.append("; ".join(why))
    p["excluded_because"] = reasons
    p["included"] = p["excluded_because"] == ""
    p["ctype"] = [category_type(c, type_override) for c in p["category_name"]]
    p["home"] = p["ctype"] == "home_durable"
    p["ra"] = p["lg_a"] - p["oof_a"]           # model error in Australia (observed - out-of-fold prediction)
    p["ru"] = p["lg_u"] - p["oof_u"]

    inc = p[p["included"]].reset_index(drop=True)
    print(f"    categories observed in both {SRC_GEO} and {DST_GEO}: {len(p)}")
    print(f"    comparable (same recall window, no price-threshold mismatch): {len(inc)}; excluded: {len(p) - len(inc)}")
    if len(inc) < MIN_PAIRS:
        raise SystemExit(f"Only {len(inc)} comparable pairs; at least {MIN_PAIRS} are needed to learn a shift.")
    print(f"    AU -> US shift (logit): mean {inc['d'].mean():+.3f}, SD {inc['d'].std():.3f}, median {inc['d'].median():+.3f}")
    print(f"    in percentage points at 35% incidence, the average shift is about {100 * (expit(logit(0.35) + inc['d'].mean()) - 0.35):+.1f}")
    print("    category types among comparable pairs: " + ", ".join(f"{t} {n}" for t, n in inc["ctype"].value_counts().items()))
    h = inc[inc["home"]]
    if len(h):
        print(f"    home durables ({len(h)}): mean shift {h['d'].mean():+.3f}, SD {h['d'].std():.3f}  -> " + ", ".join(h["category_name"]))
    tmap = pd.DataFrame({"category_name": sorted(set(g["category_name"]))})
    tmap["category_type"] = [category_type(c, type_override) for c in tmap["category_name"]]
    print("  Output of this step: one row per comparable category with the observed shift d = logit(US) - logit(AU).")
    return p, inc, tmap


# ----------------------------------------------------------------------------------------------
# STEP 3 - SHIFT MODELS (each is fitted on training pairs and predicts the shift for a held-out row)
# ----------------------------------------------------------------------------------------------
def fit_s0(tr):
    m = float(tr["d"].mean())
    return lambda r: m


def fit_s1(tr):
    o = float(tr["d"].mean())
    grp = tr.groupby("ctype")["d"].agg(["mean", "count", "var"])
    w_var = float((tr["d"] - tr["ctype"].map(grp["mean"])).pow(2).sum() / max(len(tr) - len(grp), 1))
    multi = grp[grp["count"] >= 2]
    between = float(max(multi["mean"].var(ddof=1) - np.mean(w_var / multi["count"]), EB_FLOOR)) if len(multi) >= 2 else EB_FLOOR
    shrunk = {t: o + between / (between + w_var / row["count"]) * (row["mean"] - o) for t, row in grp.iterrows()}
    return lambda r: shrunk.get(r["ctype"], o)


def fit_s2(tr):
    b = np.polyfit(tr["lg_a"], tr["d"], 1)
    return lambda r: float(b[0] * r["lg_a"] + b[1])


def fit_s3(tr):
    X = np.c_[np.ones(len(tr)), tr["lg_a"], tr["home"].astype(float)]
    b = np.linalg.lstsq(X, tr["d"].to_numpy(float), rcond=None)[0]
    return lambda r: float(b[0] + b[1] * r["lg_a"] + b[2] * float(r["home"]))


FITTERS = {"S0_constant": fit_s0, "S1_by_type": fit_s1, "S2_by_AU_level": fit_s2, "S3_level_plus_home": fit_s3}


def loo_errors(inc: pd.DataFrame, fit):
    """Leave one CATEGORY out: fit on the others, predict the held-out shift. Error = observed shift - predicted shift."""
    e = np.empty(len(inc))
    pred = np.empty(len(inc))
    for i in range(len(inc)):
        f = fit(inc.drop(index=i))
        pred[i] = f(inc.iloc[i])
        e[i] = inc.loc[i, "d"] - pred[i]
    return e, pred


def cross_conformal_cover(e: np.ndarray, half_fn=conformal_quantile) -> float:
    """Coverage of |e_i| <= q computed from the OTHER errors (an honest check of the interval rule)."""
    hit = [abs(e[i]) <= half_fn(np.delete(np.abs(e), i)) for i in range(len(e))]
    return float(np.mean(hit))


def select_shift_model(inc: pd.DataFrame, ac_row: pd.Series):
    banner(3, "SHIFT MODELS", "choose how to predict the AU -> US shift, judged only on categories the shift model did not see")
    rows, errs = [], {}
    for name in SHIFT_ORDER:
        e, _ = loo_errors(inc, FITTERS[name])
        errs[name] = e
    best = min(SHIFT_ORDER, key=lambda s: np.mean(errs[s] ** 2))
    for name in SHIFT_ORDER:
        e = errs[name]
        diff = e ** 2 - errs[best] ** 2
        se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        rows.append(dict(shift_model=name, description=SHIFT_TEXT[name], n_pairs=len(e), loo_rmse_logit=float(np.sqrt(np.mean(e ** 2))),
                         loo_mae_logit=float(np.mean(np.abs(e))), q80_abs_error=conformal_quantile(np.abs(e)),
                         cross_conformal_coverage=cross_conformal_cover(e), mse_gap_vs_best=float(diff.mean()), mse_gap_se=se,
                         within_1se_of_best=bool(diff.mean() <= se)))
    val = pd.DataFrame(rows)
    ok = val[val["within_1se_of_best"]]["shift_model"].tolist()
    chosen = next(s for s in SHIFT_ORDER if s in ok)       # simplest model whose error is within 1 SE of the best (the Step 5 rule)
    val["chosen"] = val["shift_model"] == chosen
    ac_shift = {name: FITTERS[name](inc)(ac_row) for name in SHIFT_ORDER}
    val["shift_for_air_conditioners"] = val["shift_model"].map(ac_shift)
    print("    Leave-one-category-out error of the predicted shift (logit scale; smaller is better):")
    for r in val.itertuples():
        print(f"      {r.shift_model:<20} RMSE {r.loo_rmse_logit:.3f}   80% half-width {r.q80_abs_error:.3f}   coverage {r.cross_conformal_coverage:.0%}   "
              f"shift for {CATEGORY}: {r.shift_for_air_conditioners:+.3f}" + ("   <- CHOSEN" if r.chosen else ""))
    print(f"    Rule: pick the simplest shift model whose error is within 1 standard error of the best ({best}). Chosen: {chosen}.")
    print(f"    Home durables are only {int(inc['home'].sum())} of {len(inc)} pairs, so type effects are shrunk and treated with caution.")
    print("  Output of this step: shift_model_validation.csv and the chosen shift model.")
    return val, chosen, errs, ac_shift


# ----------------------------------------------------------------------------------------------
# STEP 4 - MODEL-ONLY ESTIMATE (reuses Step 7's fit; the AU observation is removed from training)
# ----------------------------------------------------------------------------------------------
def model_only_estimate(feat_path: Path, ac: pd.Series, train: pd.DataFrame, step7_path: Path | None):
    banner(4, "MODEL-ONLY", "predict the US value from wording alone, with the Australian observation removed from training")
    if step7_path is None or not step7_path.is_file():
        print("    Step_7_Final_Fit_Prediction_Validation.py not found next to this script: the model-only estimate is skipped.")
        return None
    spec = importlib.util.spec_from_file_location("step7_module", step7_path)
    s7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s7)
    print("    fitting every model without the Air Conditioners AU row (about 1-2 minutes) ...")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P = s7.load_inputs(feat_path, None, None, None)
        tr = P["train"]
        drop = tr["row_id"] == ac["row_id"]
        row = tr[drop].copy()
        row["geography_name"] = DST_GEO
        for c in [c for c in row.columns if c.startswith("geo_")]:
            row[c] = 0
        row[DST_DUMMY] = 1
        row["prediction_id"] = "AC_US"
        cols = list(P["pred"].columns)
        for c in cols:
            if c not in row.columns:
                row[c] = np.nan
        P["train"] = tr[~drop].reset_index(drop=True)
        P["pred"] = row[cols].reset_index(drop=True)
        D = s7.prepare(P)
        preds, _hps, _w, _s = s7.fit_all(D, P)
        point, lo, hi, pl, dis = s7.make_intervals(D, P, preds)
    out = dict(point=float(point[0]), lo=float(lo[0]), hi=float(hi[0]), logit=float(pl[0]), disagreement=float(dis[0]),
               by_model={k: float(expit(v[0])) for k, v in preds.items()}, model=P["rec"])
    print(f"    model-only US estimate ({out['model']}): {out['point']:.3f}  (80% interval {out['lo']:.3f} to {out['hi']:.3f})")
    spread = np.array(list(out["by_model"].values()))
    print(f"    individual models range from {spread.min():.3f} to {spread.max():.3f}; this estimate never saw the Australian 34.6%")
    print("    ASSUMPTION: the LLM prior for the US row is the Australian row's prior (the same wording and category); check llm_prior_responses.csv if you want a US-specific one.")
    print("  Output of this step: a wording-only US estimate and interval, used as a cross-check and as a candidate for blending.")
    return out


# ----------------------------------------------------------------------------------------------
# STEP 5 - COMBINE
# ----------------------------------------------------------------------------------------------
def choose_weight(inc: pd.DataFrame, chosen: str, mo: dict | None):
    banner(5, "COMBINE", "test whether adding the model-only estimate to the anchor estimate lowers error on held-out categories")
    e_shift, shift_pred = loo_errors(inc, FITTERS[chosen])
    anchor = inc["lg_a"].to_numpy() + shift_pred
    have_model = mo is not None and inc["oof_u"].notna().all()
    rows = []
    if not have_model:
        print("    model-only comparison unavailable; the anchor estimate is used alone (weight 1.0).")
        return 1.0, pd.DataFrame(), anchor, (np.nan, np.nan)
    model = inc["oof_u"].to_numpy()
    y = inc["lg_u"].to_numpy()
    for w in WEIGHT_GRID:
        e = y - (w * anchor + (1 - w) * model)
        rows.append(dict(weight_on_anchor=float(w), weight_on_model_only=float(1 - w), loo_rmse_logit=float(np.sqrt(np.mean(e ** 2))),
                         loo_mae_logit=float(np.mean(np.abs(e)))))
    tab = pd.DataFrame(rows)
    ea, em = y - anchor, y - model
    rho = float(np.corrcoef(ea, em)[0, 1])
    # parsimony rule (as in Step 5 and Section 3): the weight closest to 'anchor only' whose squared error is within 1 SE of the best weight
    sq = {float(w): (y - (w * anchor + (1 - w) * model)) ** 2 for w in WEIGHT_GRID}
    w_best = min(sq, key=lambda w: sq[w].mean())
    ok = []
    for w, v in sq.items():
        d = v - sq[w_best]
        se = float(d.std(ddof=1) / math.sqrt(len(d)))
        if d.mean() <= se:
            ok.append(w)
    best_w = max(ok)
    tab["chosen"] = tab["weight_on_anchor"] == best_w
    # does the anchor's error grow when the anchor and the wording-only model disagree?
    dis_corr = float(np.corrcoef(np.abs(ea), np.abs(model - anchor))[0, 1])
    print(f"    anchor estimate error (RMSE, logit):      {np.sqrt(np.mean(ea ** 2)):.3f}")
    print(f"    model-only estimate error (RMSE, logit):  {np.sqrt(np.mean(em ** 2)):.3f}")
    print(f"    correlation between the two errors:       {rho:.2f}  (the closer to 1, the less a blend can help)")
    print(f"    lowest error at weight {w_best:.1f}; rule: use the weight closest to 'anchor only' within 1 standard error of that -> {best_w:.1f}  "
          f"(RMSE {tab.loc[tab['chosen'], 'loo_rmse_logit'].iloc[0]:.3f})")
    print(f"    does the anchor's error grow when anchor and model disagree? correlation of the two sizes: {dis_corr:+.2f} (near 0 = no)")
    if best_w >= 0.99:
        print("    Meaning: blending in the wording-only model does not improve held-out accuracy; the model-only estimate is kept as a cross-check, not as an input.")
    print("  Output of this step: combination_weights.csv and the blend weight.")
    return best_w, tab, anchor, (rho, dis_corr)


# ----------------------------------------------------------------------------------------------
# STEP 6 - INTERVAL
# ----------------------------------------------------------------------------------------------
def build_interval(inc, train, ac, chosen, weight, mo, val, ac_shift, errs):
    banner(6, "INTERVAL", "turn held-out errors into an 80% interval, widen it to span every plausible shift model, and split it by source")
    lg_ac = float(ac["logit_incidence"])
    # 6a: chosen predictor (anchor, possibly blended) and its held-out errors
    e_shift, shift_pred = loo_errors(inc, FITTERS[chosen])
    anchor_i = inc["lg_a"].to_numpy() + shift_pred
    if weight < 0.99 and mo is not None:
        comb_i = weight * anchor_i + (1 - weight) * inc["oof_u"].to_numpy()
        e = inc["lg_u"].to_numpy() - comb_i
        centre = weight * (lg_ac + ac_shift[chosen]) + (1 - weight) * mo["logit"]
    else:
        e = e_shift
        centre = lg_ac + ac_shift[chosen]
    q = conformal_quantile(np.abs(e))
    cover = cross_conformal_cover(e)
    lo_c, hi_c = float(expit(centre - q)), float(expit(centre + q))
    # 6b: the same interval for every shift model, then the envelope that spans them all
    cand = {}
    for s in SHIFT_ORDER:
        c = lg_ac + ac_shift[s]
        qs = conformal_quantile(np.abs(errs[s]))
        cand[s] = (float(expit(c)), float(expit(c - qs)), float(expit(c + qs)))
    lows = [lo_c] + [v[1] for v in cand.values()]
    highs = [hi_c] + [v[2] for v in cand.values()]
    point = float(expit(centre))
    lower, upper = min(lows), max(highs)
    lower, upper = min(lower, point - 1e-4), max(upper, point + 1e-4)
    print(f"    chosen predictor: logit {centre:+.3f}  ->  point estimate {point:.3f}")
    print(f"    held-out 80% half-width on the logit scale: {q:.3f}  (cross-conformal coverage on the {len(inc)} pairs: {cover:.1%})")
    print(f"    interval from the chosen predictor alone: {lo_c:.3f} to {hi_c:.3f}")
    print(f"    widened to span all four shift models:    {lower:.3f} to {upper:.3f}   <- REPORTED 80% interval")
    # 6c: breakdown by source (variance on the logit scale)
    tau2 = float(train["tau2_used"].iloc[0])
    us = train[train["geography_name"] == DST_GEO]
    sv_us = float(us["sampling_var_logit"].median())
    sv_ac = float(ac["sampling_var_logit"])
    pair_noise = float((inc["sv_a"] + inc["sv_u"]).mean() + 2 * tau2)
    total = float(np.mean(e ** 2))
    shift_part = max(total - pair_noise, 0.0)
    parts = [
        ("Sampling noise on the Australian anchor", sv_ac, "shrinks with more AU respondents (fixed here: the AU survey is done)"),
        ("Replicate noise on the anchor (same wording surveyed again differs)", tau2, "does not shrink with more respondents (Step 2)"),
        ("Sampling noise in a new US survey", sv_us, "shrinks with more US respondents (typical US n)"),
        ("Replicate noise in a new US survey", tau2, "does not shrink with more respondents (Step 2)"),
        (f"Category-specific shift and shift-model error (what the {len(inc)} pairs cannot explain)", shift_part,
         "shrinks with more AU/US pairs, better category descriptors, or one real US measurement of this category"),
    ]
    tot = sum(v for _, v, _ in parts)
    brk = pd.DataFrame([dict(source=s, variance_logit=v, share=v / tot, sd_logit=math.sqrt(v), behaviour_with_more_data=b) for s, v, b in parts])
    brk.loc[len(brk)] = dict(source="TOTAL (variances add; model-based, close to the held-out error)", variance_logit=tot, share=1.0,
                             sd_logit=math.sqrt(tot), behaviour_with_more_data=f"held-out MSE on pairs is {total:.3f}")
    print("    Where the uncertainty comes from (variance share):")
    for r in brk.iloc[:-1].itertuples():
        print(f"      {r.share:5.0%}  {r.source}")
    print("  Output of this step: point estimate, 80% interval, uncertainty_breakdown.csv.")
    return dict(point=point, lower=lower, upper=upper, centre=centre, q=q, cover=cover, lo_c=lo_c, hi_c=hi_c, cand=cand, breakdown=brk,
                heldout_mse=total, tau2=tau2)


# ----------------------------------------------------------------------------------------------
# STEP 7 - WHAT IF, THRESHOLDS
# ----------------------------------------------------------------------------------------------
def what_if(ac, res, inc, ac_shift, mo, thresholds):
    banner(7, "WHAT IF", "show how the answer moves under other shifts, and the chance of exceeding sales thresholds")
    lg = float(ac["logit_incidence"])
    sc = [("No shift (US behaves like Australia)", 0.0),
          ("Average AU->US shift of all comparable categories", float(inc["d"].mean())),
          ("Average shift of home durables only", float(inc.loc[inc["home"], "d"].mean()) if inc["home"].any() else np.nan),
          ("Chosen shift model", ac_shift[res['chosen']]),
          ("Largest shift seen in any comparable pair", float(inc["d"].max())),
          ("Smallest shift seen in any comparable pair", float(inc["d"].min()))]
    rows = [dict(scenario=n, assumed_logit_shift=s, us_incidence=float(expit(lg + s))) for n, s in sc if pd.notna(s)]
    if mo is not None:
        rows.append(dict(scenario="Model-only estimate (ignores the Australian value)", assumed_logit_shift=mo["logit"] - lg, us_incidence=mo["point"]))
    sens = pd.DataFrame(rows)
    print(sens.assign(us_incidence=sens["us_incidence"].map("{:.3f}".format), assumed_logit_shift=sens["assumed_logit_shift"].map("{:+.2f}".format)).to_string(index=False))
    sd = (logit(res["upper"]) - logit(res["lower"])) / (2 * Z80)
    pr = []
    for t in thresholds:
        z = (logit(t) - res["centre"]) / sd
        p_above = float(0.5 * math.erfc(z / math.sqrt(2)))
        pr.append(dict(threshold=t, probability_incidence_above=p_above, threshold_inside_80_interval=bool(res["lower"] <= t <= res["upper"]),
                       note="normal approximation on the logit scale using the reported interval"))
    prob = pd.DataFrame(pr)
    print("\n    Chance the US incidence exceeds a threshold:")
    for r in prob.itertuples():
        print(f"      above {r.threshold:.0%}: {r.probability_incidence_above:.0%}" + ("   (threshold lies inside the interval)" if r.threshold_inside_80_interval else ""))
    print("  Output of this step: sensitivity_scenarios.csv and probability_above_threshold.csv.")
    return sens, prob


# ----------------------------------------------------------------------------------------------
# Pictures
# ----------------------------------------------------------------------------------------------
def make_charts(out_dir, inc, ac, res, ac_shift, chosen, mo):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("    matplotlib not installed: the two pictures are skipped.")
        return
    ink, mute, blue, orange, aqua = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": ink, "text.color": ink,
                         "xtick.color": mute, "ytick.color": mute})
    # picture 1: shift against AU level
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(0, color="#cccccc", lw=1)
    h = inc["home"]
    ax.scatter(inc.loc[~h, "lg_a"], inc.loc[~h, "d"], s=26, color=blue, alpha=0.55, label="other categories")
    ax.scatter(inc.loc[h, "lg_a"], inc.loc[h, "d"], s=40, color=orange, label="home durables")
    xs = np.linspace(inc["lg_a"].min(), inc["lg_a"].max(), 50)
    b = np.polyfit(inc["lg_a"], inc["d"], 1)
    ax.plot(xs, np.polyval(b, xs), color=mute, lw=1.5, ls="--")
    lg = float(ac["logit_incidence"])
    ax.axvline(lg, color=aqua, lw=1.2)
    ax.scatter([lg], [ac_shift[chosen]], s=120, marker="D", color=aqua, edgecolor=ink, zorder=5)
    ax.annotate(f"{CATEGORY}: predicted shift {ac_shift[chosen]:+.2f}", (lg, ac_shift[chosen]), xytext=(14, 110), textcoords="offset points", color=ink, arrowprops=dict(arrowstyle="-", color=mute))
    ax.set_xlabel("Logit incidence in Australia (0 = 50%)")
    ax.set_ylabel("Shift to the US (logit)")
    ax.set_title(f"How much incidence moves from Australia to the US ({len(inc)} comparable categories)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_shift_vs_au_level.png", dpi=160)
    plt.close(fig)
    # picture 2: estimates side by side
    rows = [("Australia (observed)", float(ac["incidence"]), None, None, mute)]
    for s in SHIFT_ORDER:
        p, lo, hi = res["cand"][s]
        rows.append((f"Anchor + {s}", p, lo, hi, blue))
    if mo is not None:
        rows.append(("Model-only (wording, no AU value)", mo["point"], mo["lo"], mo["hi"], orange))
    rows.append(("REPORTED US estimate", res["point"], res["lower"], res["upper"], aqua))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (lab, p, lo, hi, col) in enumerate(rows[::-1]):
        if lo is not None:
            ax.plot([lo, hi], [i, i], color=col, lw=5 if lab.startswith("REPORTED") else 3, solid_capstyle="round")
        ax.scatter([p], [i], s=60, color=col, edgecolor=ink, zorder=4)
        ax.text(1.0, i, f"{p:.1%}", va="center", ha="left", transform=ax.get_yaxis_transform(), color=ink, fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Incidence (bars are 80% intervals)")
    ax.set_title(f"{CATEGORY}, United States: estimates and 80% intervals", loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_estimates.png", dpi=160)
    plt.close(fig)
    print("    saved fig_shift_vs_au_level.png, fig_estimates.png")


# ----------------------------------------------------------------------------------------------
# STEP 8 - REPORT
# ----------------------------------------------------------------------------------------------
def write_report(out_dir, ac, inc, val, chosen, weight, rho_pair, res, mo, sens, prob, step7_width, rec):
    banner(8, "REPORT", "write the plain-English answer, the trust statement and the recommendation")
    p, lo, hi = res["point"], res["lower"], res["upper"]
    width = hi - lo
    v = val.set_index("shift_model")
    gap = None if mo is None else abs(logit(mo["point"]) - res["centre"])
    inside = [t for t in prob["threshold"][prob["threshold_inside_80_interval"]]]
    near = [t for t in prob["threshold"] if t not in inside and (abs(t - lo) <= 0.03 or abs(t - hi) <= 0.03)]
    lines = []
    A = lines.append
    A("STEP 9 REPORT - AIR CONDITIONERS, UNITED STATES")
    A("=" * 72)
    A("")
    A("THE ANSWER")
    A(f"  Estimated US incidence: {p:.1%}   (80% interval {lo:.1%} to {hi:.1%}, width {100 * width:.0f} points)")
    A(f"  Australian observation it starts from: {ac['incidence']:.1%}  (n about {ac['n']:,.0f})" if pd.notna(ac.get("n")) else f"  Australian observation: {ac['incidence']:.1%}")
    A("")
    A("HOW IT WAS BUILT")
    A(f"  1. Anchor: the Australian value, 34.6%, taken as the starting point on the logit scale (logit {ac['logit_incidence']:+.2f}).")
    A(f"  2. Shift: {len(inc)} categories were measured in both countries with the same wording window. Their incidence moved on average by "
      f"{inc['d'].mean():+.2f} logit points (SD {inc['d'].std():.2f}) from Australia to the US.")
    A(f"     Four ways to predict a category's shift were compared on held-out categories; the rule (simplest within 1 standard error of the best)")
    A(f"     chose {chosen}: {SHIFT_TEXT[chosen]}. Its shift for {CATEGORY}: {v.loc[chosen, 'shift_for_air_conditioners']:+.2f} logit.")
    if weight < 0.99 and mo is not None:
        A(f"  3. Blend: the data supported giving {weight:.0%} weight to the anchor and {1 - weight:.0%} to the wording-only model estimate.")
    else:
        A("  3. Blend: adding the wording-only model estimate did not improve accuracy on held-out categories, so the final number is the anchor estimate.")
        if mo is not None:
            A(f"     The wording-only model, which never saw the Australian value, says {mo['point']:.1%} (80% interval {mo['lo']:.1%} to {mo['hi']:.1%}).")
    A(f"  4. Interval: the spread of held-out errors gives a half-width of {res['q']:.2f} logit points; the interval is then widened so it spans the")
    A(f"     predictions of all four shift models (they differ from one another by {100 * (max(c[0] for c in res['cand'].values()) - min(c[0] for c in res['cand'].values())):.0f} points).")
    A("")
    A("HOW TO READ THE INTERVAL")
    A("  It is the range in which a new, real US survey with this question would return its result about 80% of the time, if Air Conditioners")
    A("  behaves like the comparable categories. It is NOT an interval for the long-run share of US households. It includes the Australian")
    A("  survey's own noise and a new US survey's noise as well as uncertainty about the shift.")
    A(f"  Check on the method: on the {len(inc)} comparable categories, the same recipe applied to each in turn would have covered the truth {res['cover']:.0%} of the time.")
    if not np.isnan(step7_width):
        A(f"  Compared with Step 7: the median Step 7 interval is {100 * step7_width:.0f} points wide; this one is {100 * width:.0f} points wide.")
    A("")
    A("WHERE THE UNCERTAINTY COMES FROM")
    for r in res["breakdown"].iloc[:-1].itertuples():
        A(f"  {r.share:4.0%}  {r.source}")
    A("  Survey noise (the replicate and sampling lines) will not go away with more data. Only the last line can be reduced.")
    A("")
    A("TRUST STATEMENT")
    if gap is not None and gap > 0.5:
        A(f"  Moderate. The two independent sources disagree: the wording-only model expects {mo['point']:.0%}, the Australian anchor implies {p:.0%}.")
        A(f"  The anchor is favoured because on held-out categories it was more accurate (error {np.sqrt(np.mean(res['anchor_err'] ** 2)):.2f} against {np.sqrt(np.mean(res['model_err'] ** 2)):.2f} logit points).")
        if rho_pair is not None and abs(rho_pair[1]) < 0.3:
            A("  On the comparable categories the anchor's error did not grow when the two sources disagreed, which is why the disagreement is not used to widen the interval.")
        A("  Treat the gap as a warning, not a resolution: if the US differs from Australia for reasons peculiar to this product (see below), the anchor is the one that fails.")
    elif gap is not None:
        A("  Reasonable. The anchor and the wording-only model broadly agree, and the anchor method was validated on comparable categories.")
    else:
        A("  Reasonable but unchecked against a wording-only model (that step was skipped).")
    A("  The interval is calibrated on typical comparable categories. The factors listed below cannot be tested with those pairs, so for this")
    A("  product the true uncertainty is probably somewhat larger than the interval shows; read it as a floor, not a ceiling.")
    if mo is not None:
        A(f"  It is narrower than the model-only interval ({100 * (mo['hi'] - mo['lo']):.0f} points) because a measured value in a neighbouring market tells us more than wording alone.")
    A("")
    A("WHAT THE ESTIMATE DOES NOT SEE")
    A("  * Climate and housing stock: a large share of US homes already have air conditioning, so purchases are mostly replacements, which")
    A("    could move the incidence away from the average category's shift in either direction.")
    A("  * Owner versus renter mix and who buys the unit (a landlord, a tenant, a builder) differ between the countries.")
    A("  * Price points and product mix (window units, portable, central systems) differ, and the question says 'for your home' over 2 years.")
    A(f"  * The pairs: only {int(inc['home'].sum())} are home durables, so a home-durable-specific shift rests on very few categories.")
    A("  * One survey wave and one question wording: nothing here describes change over time.")
    A("  * The US LLM prior is assumed equal to the Australian one.")
    A("")
    A("RECOMMENDATION")
    if inside or near:
        A("  The sales threshold(s) " + ", ".join(f"{t:.0%}" for t in sorted(inside + near)) + " lie inside or within 3 points of the interval. If the real cut-off is among them, run a real US incidence test:")
        A("  it would replace the largest remaining uncertainty (the category-specific shift) with a measurement, leaving only survey noise.")
    else:
        A("  None of the example thresholds (" + ", ".join(f"{t:.0%}" for t in prob['threshold']) + ") lies inside the interval, so the decision would be the same")
        A("  anywhere in the interval for those thresholds. If your real threshold is close to the interval, a real test is still the safe choice.")
    A("")
    A("FILES")
    A("  aircon_us_prediction.csv, methods_comparison.csv, shift_model_validation.csv, combination_weights.csv, uncertainty_breakdown.csv,")
    A("  sensitivity_scenarios.csv, probability_above_threshold.csv, paired_categories.csv, category_type_map.csv, two pictures.")
    (out_dir / "aircon_us_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("    saved aircon_us_report.txt")
    print("\n".join("    " + l for l in lines[:6]))


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Step 9 - Air Conditioners, Australia to United States")
    ap.add_argument("--features-train", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--step7-script", type=Path, help="path to Step_7_Final_Fit_Prediction_Validation.py (default: next to this script)")
    ap.add_argument("--type-map", type=Path, help="CSV with columns category_name, category_type to override the automatic types")
    ap.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    ap.add_argument("--skip-model-only", action="store_true", help="skip Step 4 (the 1-2 minute model-only fit)")
    ap.add_argument("--no-prompt", action="store_true")
    a = ap.parse_args()

    here = Path(__file__).resolve().parent
    print("STEP 9 - AIR CONDITIONERS IN THE UNITED STATES (anchor and shift)")
    default_feat = here / "Step_3_Feature_Engineering" / "features_train.csv"
    feat = a.features_train or (default_feat if a.no_prompt else ask("Path to features_train.csv from Step 3?", default_feat))
    base = feat.resolve().parent.parent
    default_out = base / OUT_FOLDER_NAME
    out_dir = a.out_dir or (default_out if a.no_prompt else ask("Folder to save the output files?", default_out))
    out_dir.mkdir(parents=True, exist_ok=True)
    s7 = a.step7_script or (here / "Step_7_Final_Fit_Prediction_Validation.py")
    override = None
    if a.type_map and a.type_map.is_file():
        tm = pd.read_csv(a.type_map)
        override = dict(zip(tm["category_name"], tm["category_type"]))

    I = load_inputs(feat)                                                               # Step 1
    train, ac = I["train"], I["ac"]
    pairs, inc, tmap = build_pairs(train, override)                                     # Step 2
    ac_row = pd.Series({"lg_a": float(ac["logit_incidence"]), "ctype": category_type(CATEGORY, override),
                        "home": category_type(CATEGORY, override) == "home_durable"})
    print(f"    {CATEGORY} is typed '{ac_row['ctype']}'")
    save(pairs.drop(columns=["oof_a", "oof_u"], errors="ignore").round(5), out_dir, "paired_categories.csv", "every AU/US pair with inclusion reason and shift")
    save(tmap, out_dir, "category_type_map.csv", "category types (edit and pass with --type-map)")
    val, chosen, errs, ac_shift = select_shift_model(inc, ac_row)                       # Step 3
    save(val.round(5), out_dir, "shift_model_validation.csv", "held-out error of each shift model")
    mo = None if a.skip_model_only else model_only_estimate(feat, ac, train, s7)       # Step 4
    weight, wtab, anchor_i, rho = choose_weight(inc, chosen, mo)                        # Step 5
    if len(wtab):
        save(wtab.round(5), out_dir, "combination_weights.csv", "held-out error against blend weight")
    res = build_interval(inc, train, ac, chosen, weight, mo, val, ac_shift, errs)      # Step 6
    res["chosen"] = chosen
    res["anchor_err"] = inc["lg_u"].to_numpy() - anchor_i
    res["model_err"] = (inc["lg_u"] - inc["oof_u"]).to_numpy()
    save(res["breakdown"].round(5), out_dir, "uncertainty_breakdown.csv", "interval variance by source")
    sens, prob = what_if(ac, res, inc, ac_shift, mo, a.thresholds)                      # Step 7
    save(sens.round(5), out_dir, "sensitivity_scenarios.csv", "answer under other assumed shifts")
    save(prob.round(5), out_dir, "probability_above_threshold.csv", "chance of exceeding each threshold")

    cmp_rows = [dict(estimate=f"Australia observed", incidence=float(ac["incidence"]), lower_80=np.nan, upper_80=np.nan, loo_rmse_logit=np.nan, role="anchor")]
    for s in SHIFT_ORDER:
        p, lo, hi = res["cand"][s]
        cmp_rows.append(dict(estimate=f"anchor + {s}", incidence=p, lower_80=lo, upper_80=hi, loo_rmse_logit=float(val.set_index('shift_model').loc[s, 'loo_rmse_logit']),
                             role="chosen" if s == chosen else "alternative"))
    if mo is not None:
        em = (inc["lg_u"] - inc["oof_u"]).dropna()
        cmp_rows.append(dict(estimate="model-only (no AU value)", incidence=mo["point"], lower_80=mo["lo"], upper_80=mo["hi"],
                             loo_rmse_logit=float(np.sqrt((em ** 2).mean())), role="cross-check"))
    cmp_rows.append(dict(estimate="REPORTED", incidence=res["point"], lower_80=res["lower"], upper_80=res["upper"], loo_rmse_logit=float(np.sqrt(res["heldout_mse"])), role="final"))
    save(pd.DataFrame(cmp_rows).round(5), out_dir, "methods_comparison.csv", "all estimates side by side")

    final = pd.DataFrame([dict(category_name=CATEGORY, geography_name=DST_GEO, point_estimate=res["point"], lower_80=res["lower"], upper_80=res["upper"],
                               width=res["upper"] - res["lower"], au_anchor_incidence=float(ac["incidence"]), chosen_shift_model=chosen,
                               shift_logit=ac_shift[chosen], weight_on_anchor=weight,
                               model_only_estimate=np.nan if mo is None else mo["point"], heldout_coverage_check=res["cover"], pairs_used=len(inc))])
    assert 0 <= final.loc[0, "lower_80"] < final.loc[0, "point_estimate"] < final.loc[0, "upper_80"] <= 1, "interval ordering check failed"
    save(final.round(5), out_dir, "aircon_us_prediction.csv", "THE ANSWER")
    make_charts(out_dir, inc, ac, res, ac_shift, chosen, mo)
    write_report(out_dir, ac, inc, val, chosen, weight, rho, res, mo, sens, prob, I["step7_width"], I["rec"])   # Step 8

    print("\n" + "=" * 94)
    print(f"DONE. Files written to: {out_dir}")
    print(f"  US estimate {res['point']:.1%}, 80% interval {res['lower']:.1%} to {res['upper']:.1%}. Read aircon_us_report.txt first.")
    print("  Next: Step 10 (reproducible repository and submission).")
    print("=" * 94)


if __name__ == "__main__":
    main()
