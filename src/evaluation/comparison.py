"""The final comparison table: every metric for every model and dataset.

Reads only existing result files (predictions CSVs and ``inference.csv``); it
never trains a model or calls an API.
"""

import warnings

import numpy as np
import pandas as pd

from src.evaluation.abstention import coverage_at_accuracy
from src.evaluation.calibration import calibration_summary
from src.evaluation.classification import evaluate
from src.experiments.low_data import LOW_DATA_DIR
from src.utils.results import PREDICTIONS_DIR, REPO_ROOT, load_predictions

FULL_DATA_MODELS = ("logreg", "linearsvc", "naive_bayes", "distilbert", "jev")
DEFAULT_INFERENCE_FILE = REPO_ROOT / "results" / "metrics" / "inference.csv"
COVERAGE_TARGET = 0.95
COLUMNS = [
    "dataset",
    "model",
    "setting",
    "n_seeds",
    "accuracy",
    "macro_f1",
    "ece",
    "brier",
    "coverage_at_95",
    "p95_ms",
    "throughput_docs_s",
    "cost_per_1000_usd",
]


def _quality(preds):
    """Accuracy, Macro-F1, ECE, Brier and coverage at 95% accuracy for one run."""
    scores = evaluate(preds)
    calibration = calibration_summary(preds)
    return {
        "accuracy": scores["accuracy"],
        "macro_f1": scores["macro_f1"],
        "ece": calibration.ece,
        "brier": calibration.brier,
        "coverage_at_95": coverage_at_accuracy(preds, COVERAGE_TARGET).coverage,
    }


def _read(path):
    if not path.exists():
        raise FileNotFoundError(f"missing results file: {path}")
    return load_predictions(path)


def build_comparison(
    datasets,
    predictions_dir=PREDICTIONS_DIR,
    inference_file=DEFAULT_INFERENCE_FILE,
    low_data_dir=LOW_DATA_DIR,
    shots=100,
    seeds=(0, 1, 2),
):
    """One row per (dataset, model): quality, speed and cost.

    The five full-data models (Jev is zero-shot) come from ``predictions_dir``.
    SetFit is the mean over seeds of its ``shots``-per-class runs in
    ``low_data_dir`` and has no speed numbers (it is not in notebook 07).
    """
    inference = pd.read_csv(inference_file)
    rows = []
    for dataset in datasets:
        for model in FULL_DATA_MODELS:
            preds = _read(predictions_dir / f"{model}_{dataset}.csv")
            speed = inference[
                (inference["dataset"] == dataset) & (inference["model"] == model)
            ]
            best = speed.loc[speed["p95_ms"].idxmin()] if not speed.empty else None
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "setting": "full data",
                    "n_seeds": 1,
                    **_quality(preds),
                    "p95_ms": best["p95_ms"] if best is not None else np.nan,
                    "throughput_docs_s": (
                        best["throughput_docs_s"] if best is not None else np.nan
                    ),
                    "cost_per_1000_usd": (
                        best["cost_per_1000_usd"] if best is not None else np.nan
                    ),
                }
            )
        found_seeds = []
        files = []
        for s in seeds:
            csv_path = low_data_dir / f"setfit_{dataset}_k{shots}_s{s}.csv"
            if csv_path.exists() and csv_path.with_suffix(".meta.json").exists():
                found_seeds.append(s)
                files.append(csv_path)

        if not files:
            raise FileNotFoundError(
                f"missing results file: {low_data_dir}/setfit_{dataset}_k{shots}_s*.csv"
            )
        if len(files) < len(seeds):
            missing = [s for s in seeds if s not in found_seeds]
            warnings.warn(
                f"SetFit results for dataset '{dataset}' incomplete: "
                f"found seeds {found_seeds}, expected {list(seeds)} "
                f"(missing seeds: {missing})",
                UserWarning,
                stacklevel=2,
            )
        runs = pd.DataFrame([_quality(load_predictions(f)) for f in files])
        rows.append(
            {
                "dataset": dataset,
                "model": "setfit",
                "setting": f"k={shots} per class",
                "n_seeds": len(files),
                **runs.mean().to_dict(),
                "p95_ms": np.nan,
                "throughput_docs_s": np.nan,
                "cost_per_1000_usd": 0.0,
            }
        )
    return pd.DataFrame(rows)[COLUMNS]
