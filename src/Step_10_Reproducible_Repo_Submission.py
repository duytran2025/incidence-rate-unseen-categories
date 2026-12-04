#!/usr/bin/env python3
"""
STEP 10 - REPRODUCIBILITY AND SUBMISSION
========================================
Purpose
    Package Steps 1-9 into ONE clean folder from which every number can be regenerated, and prepare what
    the brief asks you to submit: the repository, predictions.csv, the write-up and the Application answer.

    The brief says: "ensure your full solution is reproducible from your code" and "you are responsible for the
    quality of your code and your results". This step turns that into checks you can run.

What this script does (each step prints what it did and what it produced)
    STEP 1  LOCATE      find the step scripts, the output folders of Steps 1-9, and (optionally) the raw data.
    STEP 2  CHECK       confirm every deliverable exists and is valid, and that nothing downstream is older than
                        what it was built from (a stale output would not match the code).
    STEP 3  ASSEMBLE    copy code, results, the cached LLM answers and the reports into the repository layout.
    STEP 4  ENVIRONMENT write requirements.txt with the exact installed versions, the Python version and a table
                        of every random seed found in the code.
    STEP 5  RUNNER      write run_pipeline.py (regenerates everything from the raw data), check_submission.py
                        (validates the files to submit) and a Makefile.
    STEP 6  DOCUMENTS   write README.md, APPLICATION.md, EXPLAIN_YOUR_WORK.md, SUBMISSION_CHECKLIST.md, .gitignore.
    STEP 7  MANIFEST    list every file with its SHA-256 fingerprint.
    STEP 8  VERIFY      (optional, --verify) rerun the whole pipeline from the raw data in a scratch folder and
                        compare the new predictions with the shipped ones.
    STEP 9  GIT         (optional, --git) initialise a git repository and make the first commit.

What it cannot do for you
    Creating the GitHub repository from the template, pushing, adding the `tracksuit-technical-test` user as a
    collaborator and emailing the talent manager need your GitHub account. SUBMISSION_CHECKLIST.md lists them.

Run:  python Step_10_Reproducible_Repo_Submission.py            (asks where to read and save; Enter = default)
      python Step_10_Reproducible_Repo_Submission.py --project-root PATH --raw-data-dir PATH --verify --git --no-prompt
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata as md
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_FOLDER_NAME = "Step_10_Reproducible_Repo_Submission"

# (step number, folder written by that step, what it holds) - the names are exactly those used by Steps 1-9
STEP_FOLDERS = [
    (1, "Step_1_Cleaned_Data", "clean training and prediction tables, data-quality log"),
    (2, "Step_2_Noise_Analysis", "sampling and replicate noise, noise budget, row weights"),
    (3, "Step_3_Feature_Engineering", "feature tables, feature dictionary, LLM prior requests and answers"),
    (4, "Step_4_Validation_Design", "folds, leakage checks, pre-registered expectations, baselines"),
    (5, "Step_5_Model_Development_Selection", "model ladder, selection, calibration, ablation"),
    (6, "Step_6_Uncertainty_Quatification_Interval_Calibration", "interval function, coverage checks, uncertainty decomposition"),
    (7, "Step_7_Fit_Prediction_Validation", "predictions.csv and the checks on it"),
    (8, "Step_8_Method_Reports", "METHOD.md, the three reports, flow charts"),
    (9, "Step_9_Prediction_AirCon_USA", "Air Conditioners United States estimate and report"),
]
RAW_FILES = ["incidence_dataset.csv", "prediction_set.csv", "predictions_example.csv"]
SCRIPT_RE = re.compile(r"^[Ss]tep_?(\d+)[_a-zA-Z0-9\-]*\.py$")
IGNORE_DIRS = {"__pycache__", ".ipynb_checkpoints"}
PIP_NAMES = {"sklearn": "scikit-learn", "PIL": "pillow", "yaml": "pyyaml", "cv2": "opencv-python"}


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def banner(num, title, purpose):
    print("\n" + "=" * 94)
    print(f"STEP {num}: {title}\n  Purpose: {purpose}")
    print("=" * 94)


def clean_path(raw: str) -> Path:
    return Path(raw.strip().strip('"').strip("'"))


def ask(prompt: str, default: Path | None, optional: bool = False) -> Path | None:
    shown = f"Enter = {default}" if default else "Enter to skip"
    try:
        raw = input(f"{prompt}\n  [{shown}]: ").strip()
    except EOFError:
        raw = ""
    if raw:
        return clean_path(raw)
    return default


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_tree(src: Path, dst: Path) -> int:
    n = 0
    for p in sorted(src.rglob("*")):
        if p.is_dir() or any(part in IGNORE_DIRS for part in p.parts) or p.suffix == ".pyc":
            continue
        target = dst / p.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        n += 1
    return n


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"    wrote {path.name:<26} {len(text.splitlines())} lines")


def read_csv(p: Path):
    return pd.read_csv(p) if p.is_file() else None


# ----------------------------------------------------------------------------------------------
# STEP 1 - LOCATE
# ----------------------------------------------------------------------------------------------
def locate(scripts_dir: Path, root: Path, raw_dir: Path | None):
    banner(1, "LOCATE", "find the code, the outputs of Steps 1-9 and the raw data")
    scripts = {}
    for p in sorted(scripts_dir.glob("*.py")):
        m = SCRIPT_RE.match(p.name)
        if m and int(m.group(1)) <= 9:
            scripts.setdefault(int(m.group(1)), p)
    for n in range(1, 10):
        print(f"    step {n} script : {scripts[n].name if n in scripts else 'NOT FOUND'}")
    missing_s = [n for n in range(1, 10) if n not in scripts]
    if missing_s:
        raise SystemExit(f"Missing script(s) for step(s) {missing_s} in {scripts_dir}. Put all Step_<n>_*.py files in one folder.")
    folders, missing_f = {}, []
    for n, name, what in STEP_FOLDERS:
        p = root / name
        if p.is_dir():
            folders[n] = p
            print(f"    step {n} output : {name}/  ({sum(1 for _ in p.rglob('*') if _.is_file())} files)")
        else:
            missing_f.append(name)
            old = re.sub(r"^Step_\d+_", "", name)
            hint = f"  (an older folder called '{old}' exists: rename it to '{name}' or rerun step {n})" if (root / old).is_dir() else ""
            print(f"    step {n} output : {name}/  NOT FOUND{hint}")
    if missing_f:
        raise SystemExit(f"Output folder(s) not found under {root}: {missing_f}. Run the earlier steps first, or pass --project-root.")
    raw = {}
    if raw_dir:
        for f in RAW_FILES:
            if (raw_dir / f).is_file():
                raw[f] = raw_dir / f
        print(f"    raw data        : {', '.join(raw) if raw else 'none found'} in {raw_dir}")
    else:
        print("    raw data        : not given (the repository will expect it in data/, as in the template)")
    print("  Output of this step: the list of scripts, output folders and raw files to package.")
    return scripts, folders, raw


# ----------------------------------------------------------------------------------------------
# STEP 2 - CHECK
# ----------------------------------------------------------------------------------------------
def check_outputs(root: Path, folders: dict):
    banner(2, "CHECK", "confirm the deliverables are present and valid, and that outputs are not older than their inputs")
    rows = []

    def add(name, ok, detail, critical=True):
        rows.append(dict(check=name, status="PASS" if ok else ("FAIL" if critical else "WARN"), detail=detail))
        print(f"    [{rows[-1]['status']}] {name}: {detail}")

    pred = read_csv(root / "Step_7_Fit_Prediction_Validation" / "predictions.csv")
    add("predictions.csv exists", pred is not None, "Step_7_Fit_Prediction_Validation/predictions.csv")
    if pred is not None:
        cols = list(pred.columns)
        add("predictions.csv has the required columns", cols == ["prediction_id", "point_estimate", "lower_80", "upper_80"], str(cols))
        add("predictions.csv has 110 unique ids", len(pred) == 110 and pred["prediction_id"].is_unique, f"{len(pred)} rows")
        ok_b = bool(((pred["lower_80"] >= 0) & (pred["lower_80"] < pred["point_estimate"]) & (pred["point_estimate"] < pred["upper_80"]) & (pred["upper_80"] <= 1)).all())
        add("0 <= lower < point < upper <= 1 for every row", ok_b, "all rows" if ok_b else "violations found")
    m = root / "Step_8_Method_Reports" / "METHOD.md"
    add("METHOD.md exists", m.is_file(), str(m.relative_to(root)))
    a = read_csv(root / "Step_9_Prediction_AirCon_USA" / "aircon_us_prediction.csv")
    add("Application answer exists", a is not None, "Step_9_Prediction_AirCon_USA/aircon_us_prediction.csv")
    llm = root / "Step_3_Feature_Engineering" / "llm_prior_responses.csv"
    add("cached LLM answers exist", llm.is_file(), "Step_3_Feature_Engineering/llm_prior_responses.csv (without it the LLM prior cannot be regenerated)")
    if llm.is_file():
        r = pd.read_csv(llm, dtype=str)
        ok = {"prior_key", "llm_prior_pct"} <= set(r.columns) and bool(r["llm_prior_pct"].notna().all())
        add("every cached LLM answer is filled in", ok, f"{len(r)} answers" if ok else "blank answers or missing columns", critical=False)

    # staleness: a downstream file older than the file it was built from means the outputs were not produced by the current chain
    chain = [("Step_1_Cleaned_Data/train_clean.csv", "Step_2_Noise_Analysis/replicate_noise_summary.csv"),
             ("Step_2_Noise_Analysis/replicate_noise_summary.csv", "Step_3_Feature_Engineering/features_train.csv"),
             ("Step_3_Feature_Engineering/features_train.csv", "Step_4_Validation_Design/fold_assignments.csv"),
             ("Step_4_Validation_Design/fold_assignments.csv", "Step_5_Model_Development_Selection/model_selection.csv"),
             ("Step_5_Model_Development_Selection/cv_predictions_models.csv", "Step_6_Uncertainty_Quatification_Interval_Calibration/interval_function.py"),
             ("Step_6_Uncertainty_Quatification_Interval_Calibration/interval_function.py", "Step_7_Fit_Prediction_Validation/predictions.csv"),
             ("Step_7_Fit_Prediction_Validation/predictions.csv", "Step_8_Method_Reports/METHOD.md"),
             ("Step_3_Feature_Engineering/features_train.csv", "Step_9_Prediction_AirCon_USA/aircon_us_prediction.csv")]
    for up, down in chain:
        pu, pd_ = root / up, root / down
        if pu.is_file() and pd_.is_file():
            stale = pd_.stat().st_mtime + 1 < pu.stat().st_mtime
            add(f"{Path(down).name} is newer than {Path(up).name}", not stale,
                "up to date" if not stale else "OLDER than its input: rerun the later steps before submitting", critical=False)
    n_fail = sum(r["status"] == "FAIL" for r in rows)
    if n_fail:
        raise SystemExit(f"{n_fail} critical check(s) failed; fix them (rerun the relevant step) and run Step 10 again.")
    print(f"  Output of this step: {sum(r['status'] == 'PASS' for r in rows)} checks passed, {sum(r['status'] == 'WARN' for r in rows)} warnings.")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# STEP 3 - ASSEMBLE
# ----------------------------------------------------------------------------------------------
def assemble(repo: Path, scripts: dict, folders: dict, raw: dict, root: Path, step10_path: Path):
    banner(3, "ASSEMBLE", "copy code, results, cached LLM answers and reports into the repository layout")
    repo.mkdir(parents=True, exist_ok=True)
    src = repo / "src"
    src.mkdir(exist_ok=True)
    for n, p in scripts.items():
        shutil.copy2(p, src / p.name)
    shutil.copy2(step10_path, src / step10_path.name)
    print(f"    code        : {len(scripts) + 1} scripts -> src/")
    total = 0
    for n, name, _ in STEP_FOLDERS:
        total += copy_tree(folders[n], repo / "outputs" / name)
    print(f"    results     : {total} files -> outputs/<step folders>/  (exactly what the code produced)")
    cache = repo / "llm_cache"
    cache.mkdir(exist_ok=True)
    for f in ("llm_prior_requests.csv", "llm_prior_responses.csv"):
        s = root / "Step_3_Feature_Engineering" / f
        if s.is_file():
            shutil.copy2(s, cache / f)
    print(f"    LLM cache   : {', '.join(p.name for p in sorted(cache.glob('*.csv')))} -> llm_cache/  (Step 3 reads these; no API call is needed to rerun)")
    shutil.copy2(root / "Step_7_Fit_Prediction_Validation" / "predictions.csv", repo / "predictions.csv")
    shutil.copy2(root / "Step_8_Method_Reports" / "METHOD.md", repo / "METHOD.md")
    print("    deliverables: predictions.csv and METHOD.md at the top level")
    data = repo / "data"
    data.mkdir(exist_ok=True)
    for f, p in raw.items():
        shutil.copy2(p, data / f)
    write(data / "README.md", "# data/\n\nPlace the three files from the take-home template here (or pass `--data-dir` to `run_pipeline.py`):\n\n"
          "* `incidence_dataset.csv`\n* `prediction_set.csv`\n* `predictions_example.csv`\n\n"
          "The files are Tracksuit's. " + ("They were copied here from your project." if raw else "They are not copied by Step 10 unless you pass `--raw-data-dir`.") + "\n")
    print("  Output of this step: the repository folder with src/, outputs/, llm_cache/, data/, predictions.csv, METHOD.md.")


# ----------------------------------------------------------------------------------------------
# STEP 4 - ENVIRONMENT
# ----------------------------------------------------------------------------------------------
def environment(repo: Path):
    banner(4, "ENVIRONMENT", "pin package versions and list every random seed so the run can be repeated")
    stdlib = set(sys.stdlib_module_names)
    mods = set()
    for p in sorted((repo / "src").glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
    third = sorted(m for m in mods if m not in stdlib and m != "__future__")
    dist_map = md.packages_distributions()
    lines, optional = [], []
    for m in third:
        dists = dist_map.get(m) or ([PIP_NAMES[m]] if m in PIP_NAMES else [])
        if not dists:
            optional.append(m)
            continue
        d = dists[0]
        lines.append(f"{d}=={md.version(d)}")
        print(f"    {d:<18} {md.version(d)}   (imported as '{m}')")
    for m in optional:
        print(f"    {m:<18} not installed here: treated as OPTIONAL (only needed for the non-default option that uses it)")
    body = "# Exact versions used to produce the shipped results. Install with: pip install -r requirements.txt\n" + "\n".join(sorted(set(lines))) + "\n"
    if optional:
        body += "# Optional, only for non-default options (not used for the shipped results): " + ", ".join(optional) + "\n"
    write(repo / "requirements.txt", body)
    py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    write(repo / ".python-version", py + "\n")
    rows = []
    for p in sorted((repo / "src").glob("*.py")):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bSEED\s*=\s*\d+|random_state\s*=\s*\d+|default_rng\(|np\.random\.seed|random\.seed", line):
                rows.append(dict(file=p.name, line=i, code=line.strip()[:110]))
    seeds = pd.DataFrame(rows)
    seeds.to_csv(repo / "seeds.csv", index=False)
    print(f"    wrote seeds.csv           {len(seeds)} places where a seed or random generator is set (master seed 42 throughout)")
    print(f"    Python used: {py}")
    print("  Output of this step: requirements.txt, .python-version, seeds.csv.")
    return py, seeds


# ----------------------------------------------------------------------------------------------
# STEP 5 - RUNNER (the files below are written into the repository as they are)
# ----------------------------------------------------------------------------------------------
RUNNER = r'''#!/usr/bin/env python3
"""
run_pipeline.py - regenerate every result from the raw data, in order, without any prompt.

    python run_pipeline.py                       # runs steps 1-9 (roughly 10-15 minutes; step 5 is most of it)
    python run_pipeline.py --from-step 4         # rerun from step 4 onwards (earlier outputs must exist)
    python run_pipeline.py --data-dir path/to/data --work-dir path/to/new_outputs

Every step is a script in src/. Their outputs go into <work-dir>/<step folder>. The LLM prior is read from
llm_cache/llm_prior_responses.csv, so no API call is made. A log of each step is kept in logs/.
At the end predictions.csv is copied to the top level of the repository.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
F = {1: "Step_1_Cleaned_Data", 2: "Step_2_Noise_Analysis", 3: "Step_3_Feature_Engineering", 4: "Step_4_Validation_Design", 5: "Step_5_Model_Development_Selection",
     6: "Step_6_Uncertainty_Quatification_Interval_Calibration", 7: "Step_7_Fit_Prediction_Validation", 8: "Step_8_Method_Reports", 9: "Step_9_Prediction_AirCon_USA"}
TITLES = {1: "Data audit and cleaning", 2: "Noise characterisation", 3: "Feature engineering", 4: "Validation design",
          5: "Model development and selection", 6: "Uncertainty and interval calibration", 7: "Final fit and predictions",
          8: "Method write-up", 9: "Air Conditioners, Australia to United States"}


def script(n):
    for pat in (f"Step_{n}_*.py", f"step_{n}_*.py", f"step{n}_*.py"):
        hits = sorted(SRC.glob(pat))
        if hits:
            return hits[0]
    raise SystemExit(f"No script for step {n} in {SRC}")


def commands(n, W, D, a):
    t = lambda k: str(W / F[k])
    if n == 1:
        return ["--train", str(D / "incidence_dataset.csv"), "--pred", str(D / "prediction_set.csv"), "--out-dir", t(1)]
    if n == 2:
        return ["--train-clean", t(1) + "/train_clean.csv", "--out-dir", t(2)]
    if n == 3:
        return ["--train-clean", t(1) + "/train_clean.csv", "--pred-clean", t(1) + "/pred_clean.csv",
                "--weights", t(2) + "/train_noise_weights.csv", "--out-dir", t(3),
                "--llm-responses", str(ROOT / "llm_cache" / "llm_prior_responses.csv")]
    if n == 4:
        return ["--features-train", t(3) + "/features_train.csv", "--out-dir", t(4)]
    if n == 5:
        extra = ["--skip-ablation"] if a.skip_ablation else []
        return ["--features-train", t(3) + "/features_train.csv", "--fold-assignments", t(4) + "/fold_assignments.csv",
                "--out-dir", t(5), "--n-jobs", str(a.n_jobs)] + extra
    if n == 6:
        return ["--features-train", t(3) + "/features_train.csv", "--cv-predictions", t(5) + "/cv_predictions_models.csv",
                "--fold-assignments", t(4) + "/fold_assignments.csv", "--out-dir", t(6)]
    if n == 7:
        ex = D / "predictions_example.csv"
        return (["--features-train", t(3) + "/features_train.csv", "--prediction-set", str(D / "prediction_set.csv"), "--out-dir", t(7), "--no-prompt"]
                + (["--predictions-example", str(ex)] if ex.is_file() else []))
    if n == 8:
        return ["--root", str(W), "--no-prompt"]
    if n == 9:
        return ["--features-train", t(3) + "/features_train.csv", "--out-dir", t(9), "--no-prompt"]


def main():
    ap = argparse.ArgumentParser(description="Regenerate all results from the raw data")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data", help="folder with incidence_dataset.csv, prediction_set.csv, predictions_example.csv")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "outputs", help="where the step folders are written (default: outputs/)")
    ap.add_argument("--from-step", type=int, default=1)
    ap.add_argument("--to-step", type=int, default=9)
    ap.add_argument("--n-jobs", type=int, default=2, help="CPU workers for step 5 (the shipped results used 2; results do not depend on it)")
    ap.add_argument("--skip-ablation", action="store_true", help="faster step 5, but the ablation table is not regenerated")
    a = ap.parse_args()
    W, D = a.work_dir.resolve(), a.data_dir.resolve()
    for f in ("incidence_dataset.csv", "prediction_set.csv"):
        if not (D / f).is_file():
            raise SystemExit(f"Missing {D / f}. Put the template's data files in data/ or pass --data-dir.")
    if not (ROOT / "llm_cache" / "llm_prior_responses.csv").is_file():
        raise SystemExit("llm_cache/llm_prior_responses.csv is missing: the LLM prior cannot be regenerated without it.")
    (ROOT / "logs").mkdir(exist_ok=True)
    W.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n in range(a.from_step, a.to_step + 1):
        s = script(n)
        cmd = [sys.executable, str(s)] + commands(n, W, D, a)
        print(f"[step {n}] {TITLES[n]} ...", flush=True)
        t1 = time.time()
        log = ROOT / "logs" / f"step_{n}.log"
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
        if r.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            print("\n".join("    " + l for l in tail))
            raise SystemExit(f"Step {n} failed (see {log}).")
        print(f"[step {n}] done in {time.time() - t1:.0f}s", flush=True)
    p = W / F[7] / "predictions.csv"
    if a.from_step <= 7 <= a.to_step and p.is_file():
        shutil.copy2(p, ROOT / "predictions.csv")
        print("predictions.csv copied to the top level of the repository")
    print(f"All requested steps finished in {(time.time() - t0) / 60:.1f} minutes. Outputs: {W}")


if __name__ == "__main__":
    main()
'''

CHECKER = r'''#!/usr/bin/env python3
"""
check_submission.py - validate the files to submit. Exit code 0 means every check passed.

    python check_submission.py [--predictions predictions.csv] [--prediction-set data/prediction_set.csv]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, default=ROOT / "predictions.csv")
    ap.add_argument("--prediction-set", type=Path, default=ROOT / "data" / "prediction_set.csv")
    ap.add_argument("--example", type=Path, default=ROOT / "data" / "predictions_example.csv")
    a = ap.parse_args()
    bad = []

    def chk(name, ok, detail=""):
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
        if not ok:
            bad.append(name)

    p = pd.read_csv(a.predictions)
    chk("columns are prediction_id, point_estimate, lower_80, upper_80", list(p.columns) == ["prediction_id", "point_estimate", "lower_80", "upper_80"], str(list(p.columns)))
    chk("no missing or non-numeric values", p[["point_estimate", "lower_80", "upper_80"]].apply(pd.to_numeric, errors="coerce").notna().all().all())
    chk("prediction_id is unique", p["prediction_id"].is_unique, f"({len(p)} rows)")
    chk("0 <= lower < point < upper <= 1 for every row",
        bool(((p.lower_80 >= 0) & (p.lower_80 < p.point_estimate) & (p.point_estimate < p.upper_80) & (p.upper_80 <= 1)).all()))
    if a.prediction_set.is_file():
        ids = pd.read_csv(a.prediction_set)["prediction_id"].tolist()
        chk("ids match prediction_set.csv exactly and in order", p["prediction_id"].tolist() == ids, f"({len(ids)} expected)")
    else:
        print(f"[SKIP] ids vs prediction_set.csv ({a.prediction_set} not found)")
    if a.example.is_file():
        chk("columns match predictions_example.csv", list(pd.read_csv(a.example).columns) == list(p.columns))
    for f in ("METHOD.md", "APPLICATION.md", "README.md", "requirements.txt"):
        chk(f"{f} present", (ROOT / f).is_file())
    ap_ = ROOT / "outputs" / "Step_9_Prediction_AirCon_USA" / "aircon_us_prediction.csv"
    if ap_.is_file():
        r = pd.read_csv(ap_).iloc[0]
        chk("Air Conditioners US interval is valid", 0 <= r.lower_80 < r.point_estimate < r.upper_80 <= 1,
            f"({r.point_estimate:.3f}, {r.lower_80:.3f} to {r.upper_80:.3f})")
    print("\nALL CHECKS PASSED" if not bad else f"\n{len(bad)} CHECK(S) FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
'''

MAKEFILE = '''# Convenience targets. On Windows without make, run the python commands directly.
PY ?= python

setup:      ## install the pinned packages
\t$(PY) -m pip install -r requirements.txt

all:        ## regenerate every result from the raw data (roughly 10-15 minutes)
\t$(PY) run_pipeline.py

check:      ## validate the files to submit
\t$(PY) check_submission.py

quick:      ## rerun from the model steps only (needs outputs/ from steps 1-4)
\t$(PY) run_pipeline.py --from-step 5

.PHONY: setup all check quick
'''


def runner(repo: Path):
    banner(5, "RUNNER", "write the scripts that regenerate and validate everything")
    write(repo / "run_pipeline.py", RUNNER)
    write(repo / "check_submission.py", CHECKER)
    write(repo / "Makefile", MAKEFILE)
    print("  Output of this step: run_pipeline.py (steps 1-9 in order, no prompts), check_submission.py, Makefile.")


# ----------------------------------------------------------------------------------------------
# STEP 6 - DOCUMENTS
# ----------------------------------------------------------------------------------------------
def numbers(root: Path) -> dict:
    v = {}
    sel = read_csv(root / "Step_5_Model_Development_Selection" / "model_selection.csv")
    if sel is not None:
        b = sel[sel["recommended_final"]].iloc[0]
        v["best"], v["mae"], v["se"] = b["model"], f"{b['MAE_primary']:.4f}", f"{b['MAE_se_bootstrap']:.4f}"
        g = sel[sel["model"] == "global_mean"]
        v["naive"] = f"{g['MAE_primary'].iloc[0]:.3f}" if len(g) else "n/a"
        s = sel[sel["parsimonious_alternative"]] if "parsimonious_alternative" in sel else sel.iloc[0:0]
        v["simple"] = s["model"].iloc[0] if len(s) else "n/a"
    nf = read_csv(root / "Step_4_Validation_Design" / "noise_floor.csv")
    v["floor"] = f"{nf.iloc[0]['floor_mae_prob']:.3f}" if nf is not None else "n/a"
    pr = read_csv(root / "Step_4_Validation_Design" / "pre_registration.csv")
    if pr is not None:
        m = dict(zip(pr["item"], pr["value"]))
        v["h1"] = f"{float(m['H1_expected_mae_low']):.2f} to {float(m['H1_expected_mae_high']):.2f}"
    mc = read_csv(root / "Step_6_Uncertainty_Quatification_Interval_Calibration" / "method_comparison.csv")
    if mc is not None:
        c = mc[mc["chosen"]].iloc[0]
        v["cov"], v["imethod"] = f"{c['coverage_80']:.1%}", c["method"]
    dec = read_csv(root / "Step_6_Uncertainty_Quatification_Interval_Calibration" / "uncertainty_decomposition.csv")
    if dec is not None:
        for k, nm in (("samp", "Sampling"), ("rep", "Replicate"), ("mod", "Model")):
            v[k] = f"{dec[dec['source'].str.startswith(nm)]['share_of_total'].iloc[0]:.0%}"
    cv = read_csv(root / "Step_4_Validation_Design" / "cv_scorecard.csv")
    if cv is not None:
        r = cv[(cv["scheme"] == "random_row_LEAKY") & (cv["model"] == "all_features_ridge")]
        g = cv[(cv["scheme"] == "primary_category") & (cv["model"] == "all_features_ridge")]
        v["rand"] = f"{r['MAE'].iloc[0]:.3f}" if len(r) else "n/a"
        v["grouped"] = f"{g['MAE'].iloc[0]:.3f}" if len(g) else "n/a"
    ab = read_csv(root / "Step_5_Model_Development_Selection" / "ablation_table.csv")
    if ab is not None:
        x = ab[ab["feature_group"] == "llm_prior"]
        v["llm"] = f"{x['ridge_change_when_dropped'].iloc[0]:.3f}" if len(x) else "n/a"
    p = read_csv(root / "Step_7_Fit_Prediction_Validation" / "predictions.csv")
    if p is not None:
        v["n_pred"], v["width"] = str(len(p)), f"{(p['upper_80'] - p['lower_80']).median():.2f}"
    sr = read_csv(root / "Step_7_Fit_Prediction_Validation" / "sanity_review.csv")
    v["flags"] = str(len(sr)) if sr is not None else "n/a"
    a = read_csv(root / "Step_9_Prediction_AirCon_USA" / "aircon_us_prediction.csv")
    if a is not None:
        r = a.iloc[0]
        v["ac"], v["ac_lo"], v["ac_hi"] = f"{r['point_estimate']:.1%}", f"{r['lower_80']:.1%}", f"{r['upper_80']:.1%}"
        v["ac_model"] = f"{r['model_only_estimate']:.1%}" if pd.notna(r["model_only_estimate"]) else "n/a"
        v["ac_pairs"] = str(int(r["pairs_used"]))
    return v


def section(text: str, head: str, nxt: str) -> str:
    """Return the lines of one section of a Step 9 report, with the report's 2-space indent removed (so Markdown renders them as text)."""
    m = re.search(rf"^{re.escape(head)}\n(.*?)(?=^{re.escape(nxt)}|\Z)", text, flags=re.S | re.M)
    body = m.group(1).rstrip() if m else ""
    return "\n".join(l[2:] if l.startswith("  ") else l for l in body.splitlines())


def documents(repo: Path, root: Path, py: str):
    banner(6, "DOCUMENTS", "write the README, the Application answer, the interview notes and the submission checklist")
    v = numbers(root)
    g = lambda k: v.get(k, "n/a")
    step_rows = "\n".join(f"| {n} | `src/` step {n} script | {what} | `outputs/{name}/` |" for n, name, what in STEP_FOLDERS)

    readme = f"""# Predicting category incidence for unseen categories

Given a category qualifier (the wording of a survey question), this repository predicts the incidence rate a real
incidence test would return, with an 80% prediction interval, and answers the Air Conditioners (Australia to
United States) question.

## Headline results

| Item | Result |
|---|---|
| Final model (held-out by category) | `{g('best')}`; mean absolute error **{g('mae')}** (bootstrap SE {g('se')}); the simplest model within one SE is `{g('simple')}` |
| Naive baseline (predict the overall mean) | {g('naive')} |
| Expected error written down before any model was scored | {g('h1')}; observed error is better than the range, see METHOD.md |
| Noise floor (error nobody can beat) | about {g('floor')} |
| Interval coverage on held-out categories | {g('cov')} (target 80%), method `{g('imethod')}` |
| Interval variance by source | sampling {g('samp')}, replicate noise {g('rep')}, model {g('mod')} |
| Predictions | `predictions.csv`, {g('n_pred')} rows, median interval width {g('width')} |
| Air Conditioners, United States | **{g('ac')}** (80% interval {g('ac_lo')} to {g('ac_hi')}); see `APPLICATION.md` |

The write-up is `METHOD.md`; the process overview, step-by-step guide and the report on the validation split are in
`outputs/Step_8_Method_Reports/`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt                        # exact versions used (Python {py})
# put incidence_dataset.csv, prediction_set.csv, predictions_example.csv in data/ (or use --data-dir)
python run_pipeline.py                                 # regenerates steps 1-9 into outputs/, roughly 10-15 minutes
python check_submission.py                             # validates predictions.csv and the other files
```

`make all` and `make check` do the same where `make` is available. `python run_pipeline.py --from-step 5` reruns only
the model steps. Logs of each step are written to `logs/`.

## What is where

| Path | Contents |
|---|---|
| `predictions.csv` | the deliverable: prediction_id, point_estimate, lower_80, upper_80 |
| `METHOD.md` | the method and validation write-up |
| `APPLICATION.md` | the Air Conditioners (Australia to US) answer and trust statement |
| `EXPLAIN_YOUR_WORK.md` | the decision behind each step and questions to rehearse |
| `src/` | one script per step (steps 1-9) plus the packaging script (step 10) |
| `outputs/` | everything the scripts produced, one folder per step |
| `llm_cache/` | the LLM prior prompts and the answers used; step 3 reads them, so no API call is needed |
| `data/` | raw data from the template (not modified) |
| `requirements.txt`, `.python-version`, `seeds.csv` | exact environment and every place a random seed is set |
| `run_pipeline.py`, `check_submission.py`, `Makefile` | regenerate and validate |
| `MANIFEST.csv` | SHA-256 fingerprint of every file shipped |

## The pipeline

| Step | Script | What it does | Output |
|---|---|---|---|
{step_rows}

The overview flow chart and the detailed chart (input, process, output and question answered by each step) are in
`outputs/Step_8_Method_Reports/fig/`.

## Reproducibility

* **Determinism.** One master seed (42) drives folds, model fitting and conformal calibration; `seeds.csv` lists every
  place it is set. The number of CPU workers in step 5 does not change the results.
* **LLM prior.** The only external input beyond the raw data is the LLM prior estimate used as a feature. Its prompts and the
  answers used are in `llm_cache/`; step 3 reads them and never calls an API. To regenerate it, step 3 writes
  `llm_prior_requests.csv`; fill `llm_prior_responses.csv` with the answers and rerun from step 3.
  The prior must be produced for the prediction rows in the same way and without any access to training outcomes.
* **Versions.** `requirements.txt` pins the packages used; `.python-version` records the interpreter.
* **Checks.** Every step stops with a message if its inputs are inconsistent. Step 4 asserts that no category appears on both
  sides of a split; step 7 asserts the structure of `predictions.csv` before and after writing it.
* **Provenance.** `MANIFEST.csv` lists a fingerprint of every shipped file. Floating-point results can differ in the last digits
  across operating systems and package versions, so compare with a tolerance rather than byte for byte.

## Use of AI

This work was built with AI assistance (Claude) for code and drafting. Every method choice, number and assumption is documented in
`EXPLAIN_YOUR_WORK.md` and can be traced to a file in `outputs/`. Edit this paragraph so it states, in your own words, what you
reviewed and changed.

## Known limitations

See Section 5 of `METHOD.md`: unknown test sample size at prediction time, a single survey wave, noisy wording differences between
categories, thin Canadian data, prediction-set neighbours that differ from the validation ones, and dependence on the LLM prior.
"""
    write(repo / "README.md", readme)

    rep = (root / "Step_9_Prediction_AirCon_USA" / "aircon_us_report.txt")
    rep_text = rep.read_text(encoding="utf-8") if rep.is_file() else ""
    trust = section(rep_text, "TRUST STATEMENT", "WHAT THE ESTIMATE DOES NOT SEE")
    notsee = section(rep_text, "WHAT THE ESTIMATE DOES NOT SEE", "RECOMMENDATION")
    reco = section(rep_text, "RECOMMENDATION", "FILES")
    how = section(rep_text, "HOW IT WAS BUILT", "HOW TO READ THE INTERVAL")
    app = f"""# Application: Air Conditioners in the United States

**What incidence would we predict, and how much would we trust it?**

| | |
|---|---|
| Predicted US incidence | **{g('ac')}** |
| 80% interval | {g('ac_lo')} to {g('ac_hi')} |
| Australian observation used as the anchor | 34.6% (n about 1,966) |
| Wording-only model estimate (never saw the Australian value) | {g('ac_model')} |
| Comparable AU/US category pairs used to learn the shift | {g('ac_pairs')} |

## How it was built
{how}

## Trust statement
{trust}

## What the estimate does not see
{notsee}

## Recommendation
{reco}

Full report, tables and pictures: `outputs/Step_9_Prediction_AirCon_USA/`.
"""
    write(repo / "APPLICATION.md", app)

    explain = f"""# Explaining the work

For each step: the decision, why it was made, what was rejected, and one number to remember. Use it to prepare for the technical
interview; the brief says you must be able to explain every line of code and every assumption.

| Step | Decision | Why | Rejected alternative | Number to remember |
|---|---|---|---|---|
| 1 Audit | Recompute the target as weight_3 / base_weight_3 | `percentage_3` is rounded in some rows; the ratio is exact | Using `percentage_3` as given | 833 training rows, 110 prediction rows, no category overlap |
| 2 Noise | Treat repeat rows of the same wording as survey noise (as Tracksuit's reply suggested) and estimate the replicate variance | It sets the best achievable error and feeds the intervals | Dropping duplicates or averaging them away | Noise floor about {g('floor')} MAE |
| 3 Features | Wording flags, geography, text embeddings, name-neighbour similarity and an LLM prior, none using the row's own outcome | The prediction set has unseen categories, so only wording and meaning are available | Using category identity | The LLM prior is the biggest single feature |
| 4 Validation | Repeated 5x5 grouped K-fold by category, plus family-cluster and leave-one-country-out stress tests | The prediction set shares no category with training | Random row split | Random {g('rand')} vs grouped {g('grouped')} for the same model: the gap is leakage |
| 4 Expectation | Wrote the expected error down before scoring | Honest comparison afterwards | Adjusting the expectation after the results | Expected {g('h1')}; observed {g('mae')} |
| 5 Models | A ladder from the overall mean up to a stack, with nested tuning and a one-standard-error rule | Shows what each addition buys and avoids overfitting the choice | Picking the lowest score | Final `{g('best')}` {g('mae')}; naive {g('naive')} |
| 5 Ablation | Drop each feature group and retrain | Shows where the accuracy comes from | Assuming all features matter | Removing the LLM prior costs about {g('llm')} MAE |
| 6 Intervals | Conformal intervals in logit space on out-of-fold errors, width scaled by sampling, replicate and model uncertainty; chosen on subgroup coverage | The brief tests calibration; too wide is as bad as too narrow | Constant-width or normal-theory intervals | Coverage {g('cov')}; variance shares: sampling {g('samp')}, replicate {g('rep')}, model {g('mod')} |
| 7 Final fit | Refit with the same nested procedure on all rows; enforce 0 <= lower < point < upper <= 1; assert the file format | Format errors would lose the deliverable | Fitting once with hand-picked settings | {g('flags')} rows flagged for manual review |
| 8 Write-up | Expected error, validation logic, model comparison, what the interval means, limitations | Part of the brief | A results-only note | See METHOD.md |
| 9 Application | Anchor on the Australian 34.6%, add a shift learned from {g('ac_pairs')} categories seen in both countries, cross-check against a wording-only model | The category is measured in a neighbouring market, which is more informative than wording alone | Model-only prediction ({g('ac_model')}) | Estimate {g('ac')}, interval {g('ac_lo')} to {g('ac_hi')} |
| 10 Reproducibility | Pinned versions, one seed, cached LLM answers, a run script, a checker | The brief requires a reproducible solution | Notebooks run by hand | `python run_pipeline.py` |

## Ten questions to rehearse

1. **Why not a random train/validation split?** The prediction set has no category from training; a random split lets siblings of each validation row into training and understates the error ({g('rand')} vs {g('grouped')}).
2. **What error did you expect and why?** {g('h1')}, because wording explains part of the spread between categories but a noise floor of about {g('floor')} remains. The observed error was better; I did not edit the expectation, and the main reason is the LLM prior.
3. **What does the interval represent?** The range a new real survey of that category and geography would return about 80% of the time, at a typical sample size. It is not an interval for the long-run population rate.
4. **Which sources of uncertainty does it capture?** Sampling noise (shrinks with respondents), replicate noise (a floor), model uncertainty (shrinks with more categories and better features). Not captured: change over time, a new survey design, a failure of the LLM prior.
5. **Which source dominates and what does that imply?** Model uncertainty ({g('mod')}): more respondents barely help; more categories or better features do.
6. **How do you know the intervals are calibrated?** Cross-conformal coverage on held-out categories ({g('cov')}), checked by geography, predicted level and neighbour similarity, and under the family-cluster and country hold-out stress tests.
7. **What is your biggest risk?** The LLM prior: it carries most of the accuracy and must be generated for the prediction rows exactly as for training, without any training outcome.
8. **Why not use the model alone for Air Conditioners?** On categories seen in both countries, the Australian anchor plus shift was clearly more accurate than the wording-only model, and blending did not improve it.
9. **How much do you trust the Air Conditioners number?** Moderately: the two sources disagree strongly; climate, the share of homes already with air conditioning, tenure and price points are not captured; a real US test is recommended if a threshold is near the interval.
10. **What would you do with more time?** More waves for drift, richer and ensembled LLM priors, and a real test only when the interval straddles the sales threshold.
"""
    write(repo / "EXPLAIN_YOUR_WORK.md", explain)

    checklist = """# Submission checklist

Do these yourself; they need your GitHub account. Tick them as you go.

## Before you push
- [ ] Read `README.md` and rewrite the "Use of AI" paragraph in your own words.
- [ ] Read `METHOD.md` and `EXPLAIN_YOUR_WORK.md`; be able to explain every step and assumption.
- [ ] If you can, run `python run_pipeline.py` on your own machine and then `python check_submission.py`. The shipped outputs came from the same code.
- [ ] Confirm `data/` holds the template's three CSV files (or that `--data-dir` points to them).
- [ ] Make sure no API key is in any file (`.env` and `*.key` are ignored by `.gitignore`).

## Create and submit the repository
- [ ] On the template page click **Use this template**, then **Create a new repository**, under your GitHub account. Choose **Private**: the data are Tracksuit's.
- [ ] Copy this folder's contents into the new repository. If the template already has a `README.md`, keep its setup and submit sections at the bottom of ours.
- [ ] `git add -A`, commit, and push to the new repository.
- [ ] In the repository: **Settings, Collaborators, Add people**, and add the GitHub user `tracksuit-technical-test`.
- [ ] Send the repository link to the talent manager.

## Final check
- [ ] Open the repository in a private window or as a collaborator and confirm `predictions.csv`, `METHOD.md` and `APPLICATION.md` are there.
"""
    write(repo / "SUBMISSION_CHECKLIST.md", checklist)
    write(repo / ".gitignore", "__pycache__/\n*.pyc\n.venv/\nvenv/\n.env\n*.key\n.DS_Store\nscratch/\nlogs/\n.ipynb_checkpoints/\n")
    print("  Output of this step: README.md, APPLICATION.md, EXPLAIN_YOUR_WORK.md, SUBMISSION_CHECKLIST.md, .gitignore.")
    return v


def stamp_readme(repo: Path) -> None:
    """If a rerun check exists, record its result in the README (so a reviewer can see it was done)."""
    chk = read_csv(repo / "REPRODUCIBILITY_CHECK.csv")
    rd = repo / "README.md"
    if chk is None or not rd.is_file() or not (chk["status"] == "PASS").all():
        return
    line = (f"* **Rerun check.** A complete rerun from the raw data (`REPRODUCIBILITY_CHECK.csv`) reproduced predictions.csv, the model scores, "
            f"the interval coverage and the Air Conditioners answer; the largest difference was {chk['max_abs_difference'].max():.1e} "
            f"(tolerance {chk['tolerance'].iloc[0]:.0e}); the rerun took {chk['minutes'].iloc[0]:.0f} minutes.\n")
    t = rd.read_text(encoding="utf-8")
    if "**Rerun check.**" not in t:
        rd.write_text(t.replace("\n## Use of AI", line + "\n## Use of AI", 1), encoding="utf-8")
        print("    README.md updated with the rerun-check result")


# ----------------------------------------------------------------------------------------------
# STEP 7 - MANIFEST
# ----------------------------------------------------------------------------------------------
def manifest(repo: Path):
    banner(7, "MANIFEST", "fingerprint every shipped file so changes can be detected later")
    rows = []
    for p in sorted(repo.rglob("*")):
        if p.is_dir() or any(part in IGNORE_DIRS or part == ".git" for part in p.parts) or p.name == "MANIFEST.csv" or p.suffix == ".pyc":
            continue
        rows.append(dict(path=p.relative_to(repo).as_posix(), bytes=p.stat().st_size, sha256=sha256(p)))
    pd.DataFrame(rows).to_csv(repo / "MANIFEST.csv", index=False)
    print(f"    wrote MANIFEST.csv        {len(rows)} files fingerprinted")
    print("  Output of this step: MANIFEST.csv.")


# ----------------------------------------------------------------------------------------------
# STEP 8 - VERIFY
# ----------------------------------------------------------------------------------------------
def verify(repo: Path, data_dir: Path, tol: float):
    banner(8, "VERIFY", "rerun the whole pipeline from the raw data in a scratch folder and compare with the shipped results")
    scratch = repo / "scratch_verify"
    if scratch.exists():
        shutil.rmtree(scratch)
    t0 = time.time()
    cmd = [sys.executable, str(repo / "run_pipeline.py"), "--work-dir", str(scratch), "--data-dir", str(data_dir)]
    print("    running run_pipeline.py (roughly 10-15 minutes) ...")
    r = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True)
    print(r.stdout[-600:])
    if r.returncode != 0:
        print(r.stderr[-800:])
        raise SystemExit("The rerun failed; see logs/ in the repository.")
    rows = []

    def compare(name, shipped: Path, new: Path, cols):
        a, b = read_csv(shipped), read_csv(new)
        if a is None or b is None:
            rows.append(dict(file=name, max_abs_difference=np.nan, status="MISSING"))
            return
        same_shape = a.shape == b.shape
        diff = float(np.max([np.max(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))) for c in cols])) if same_shape else np.nan
        rows.append(dict(file=name, max_abs_difference=diff, status="PASS" if same_shape and diff <= tol else "DIFFERENT"))

    sh = repo / "outputs"
    compare("predictions.csv (point, lower, upper)", sh / "Step_7_Fit_Prediction_Validation" / "predictions.csv", scratch / "Step_7_Fit_Prediction_Validation" / "predictions.csv",
            ["point_estimate", "lower_80", "upper_80"])
    compare("model_selection.csv (primary MAE)", sh / "Step_5_Model_Development_Selection" / "model_selection.csv", scratch / "Step_5_Model_Development_Selection" / "model_selection.csv", ["MAE_primary"])
    compare("method_comparison.csv (coverage, width)", sh / "Step_6_Uncertainty_Quatification_Interval_Calibration" / "method_comparison.csv",
            scratch / "Step_6_Uncertainty_Quatification_Interval_Calibration" / "method_comparison.csv", ["coverage_80", "mean_width"])
    compare("aircon_us_prediction.csv", sh / "Step_9_Prediction_AirCon_USA" / "aircon_us_prediction.csv", scratch / "Step_9_Prediction_AirCon_USA" / "aircon_us_prediction.csv",
            ["point_estimate", "lower_80", "upper_80"])
    res = pd.DataFrame(rows)
    res["tolerance"] = tol
    res["minutes"] = round((time.time() - t0) / 60, 1)
    res.to_csv(repo / "REPRODUCIBILITY_CHECK.csv", index=False)
    print(res.to_string(index=False))
    ok = bool((res["status"] == "PASS").all())
    print("\n  RESULT: " + ("the rerun reproduces the shipped results." if ok else "the rerun DIFFERS from the shipped results: investigate before submitting."))
    shutil.rmtree(scratch, ignore_errors=True)
    shutil.rmtree(repo / "logs", ignore_errors=True)
    print("  Output of this step: REPRODUCIBILITY_CHECK.csv.")
    return ok


# ----------------------------------------------------------------------------------------------
# STEP 9 - GIT
# ----------------------------------------------------------------------------------------------
def git_init(repo: Path, message: str):
    banner(9, "GIT", "initialise a local git repository and make the first commit (nothing is pushed)")
    if shutil.which("git") is None:
        print("    git is not installed: skipped. Install git, then run `git init` in the repository folder.")
        return
    run = lambda *a: subprocess.run(["git", *a], cwd=str(repo), capture_output=True, text=True)
    if not (repo / ".git").exists():
        run("init", "-b", "main")
    run("add", "-A")
    r = run("commit", "-m", message)
    if r.returncode == 0:
        print("    committed: " + run("log", "--oneline", "-1").stdout.strip())
    else:
        print("    commit not made: " + (r.stderr or r.stdout).strip().splitlines()[-1])
        print("    (set your identity with `git config user.name` and `git config user.email`, then commit)")
    print("  Output of this step: a local git repository. Push it to the repository you create from the template.")


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Step 10 - reproducible repository and submission package")
    ap.add_argument("--project-root", type=Path, help="folder that holds the output folders of Steps 1-9 (default: this script's folder)")
    ap.add_argument("--scripts-dir", type=Path, help="folder holding the Step_<n>_*.py scripts (default: this script's folder)")
    ap.add_argument("--raw-data-dir", type=Path, help="folder with incidence_dataset.csv, prediction_set.csv, predictions_example.csv (optional)")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--verify", action="store_true", help="rerun the whole pipeline in a scratch folder and compare (roughly 10-15 minutes)")
    ap.add_argument("--tolerance", type=float, default=1e-6, help="largest allowed difference when comparing numbers in --verify")
    ap.add_argument("--git", action="store_true", help="initialise git and make the first commit")
    ap.add_argument("--commit-message", default="Initial commit: reproducible take-home pipeline")
    ap.add_argument("--no-prompt", action="store_true")
    a = ap.parse_args()

    here = Path(__file__).resolve().parent
    print("STEP 10 - REPRODUCIBILITY AND SUBMISSION")
    root = a.project_root or (here if a.no_prompt else ask("Folder that holds the output folders of Steps 1-9 (Step_1_Cleaned_Data, Step_2_Noise_Analysis, ...)?", here))
    scripts_dir = a.scripts_dir or (here if a.no_prompt else ask("Folder that holds the Step_<n>_*.py scripts?", here))
    raw_dir = a.raw_data_dir
    if raw_dir is None and not a.no_prompt:
        raw_dir = ask("Folder with incidence_dataset.csv and prediction_set.csv, to include a copy of the raw data?", None)
    out = a.out_dir or (root / OUT_FOLDER_NAME if a.no_prompt else ask("Folder to save the repository?", root / OUT_FOLDER_NAME))
    root, scripts_dir, out = root.resolve(), scripts_dir.resolve(), out.resolve()
    if out.exists() and any(out.iterdir()):
        print(f"\n  Note: {out} already has files; they will be overwritten where names match.")

    scripts, folders, raw = locate(scripts_dir, root, raw_dir)                         # Step 1
    checks = check_outputs(root, folders)                                              # Step 2
    assemble(out, scripts, folders, raw, root, Path(__file__).resolve())               # Step 3
    py, seeds = environment(out)                                                       # Step 4
    runner(out)                                                                        # Step 5
    documents(out, root, py)                                                           # Step 6
    stamp_readme(out)
    manifest(out)                                                                      # Step 7
    ok = True
    if a.verify:
        data_dir = (raw_dir if raw_dir else out / "data")
        if not (data_dir / "incidence_dataset.csv").is_file():
            print("\n  --verify needs the raw data: pass --raw-data-dir (skipped).")
        else:
            ok = verify(out, data_dir.resolve(), a.tolerance)                          # Step 8
            stamp_readme(out)
            manifest(out)
    else:
        print("\n  (Step 8, the full rerun check, was not requested. Use --verify to run it.)")
    if a.git:
        git_init(out, a.commit_message)                                                # Step 9

    print("\n" + "=" * 94)
    print(f"DONE. Repository folder: {out}")
    print("  Start with SUBMISSION_CHECKLIST.md. Then python check_submission.py inside that folder.")
    print("  The GitHub steps (create from template, push, add tracksuit-technical-test, send the link) are yours to do.")
    print("=" * 94)


if __name__ == "__main__":
    main()
