"""Calibration metrics: Expected Calibration Error and Brier Score.

Both work on any model's predictions DataFrame (see ``src.utils.results``):
ECE uses ``max_prob`` (the confidence of the predicted class) and Brier uses the
full distribution in ``probs_json``. Failed rows are excluded, as in ``evaluate``.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_N_BINS = 15  # the common choice in the calibration literature (Guo et al. 2017)


@dataclass(frozen=True)
class CalibrationSummary:
    """How well a model's confidence matches its accuracy."""

    accuracy: float
    mean_confidence: float
    ece: float
    brier: float


def successful(preds):
    """Rows that have a prediction and no ``error`` (same rule as ``evaluate``)."""
    failed = preds["pred"].isna()
    if "error" in preds.columns:
        failed |= preds["error"].notna()
    ok = preds[~failed]
    if ok.empty:
        raise ValueError("no successful predictions to score")
    return ok


def reliability_table(preds, n_bins=DEFAULT_N_BINS):
    """Confidence vs. accuracy in equal-width confidence bins.

    One row per non-empty bin: ``bin_lower``, ``bin_upper``, ``count``, mean
    ``confidence``, ``accuracy`` and ``gap`` (accuracy - confidence; negative
    means overconfident). This is the data behind a reliability diagram.
    """
    ok = successful(preds)
    conf = ok["max_prob"].astype(float).to_numpy()
    correct = (ok["true"] == ok["pred"]).to_numpy()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bin i holds confidences in (edges[i], edges[i+1]]; a confidence of 0 goes in bin 0
    bins = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)

    rows = []
    for i in range(n_bins):
        mask = bins == i
        if mask.any():
            rows.append(
                {
                    "bin_lower": edges[i],
                    "bin_upper": edges[i + 1],
                    "count": int(mask.sum()),
                    "confidence": float(conf[mask].mean()),
                    "accuracy": float(correct[mask].mean()),
                }
            )
    table = pd.DataFrame(rows)
    table["gap"] = table["accuracy"] - table["confidence"]
    return table


def ece(preds, n_bins=DEFAULT_N_BINS):
    """Expected Calibration Error: the count-weighted mean |accuracy - confidence|."""
    table = reliability_table(preds, n_bins)
    weights = table["count"] / table["count"].sum()
    return float((weights * table["gap"].abs()).sum())


def brier(preds):
    """Multiclass Brier Score: mean over documents of sum_k (p_k - y_k)^2.

    Ranges from 0 (perfect) to 2 (all mass on a wrong class). Uses the full
    probability distribution in ``probs_json``, so it also rewards how the
    remaining probability is spread, not just the top confidence.
    """
    ok = successful(preds)
    scores = []
    for true, probs_json in zip(ok["true"], ok["probs_json"], strict=True):
        probs = json.loads(probs_json)
        sq = sum(p**2 for label, p in probs.items() if label != true)
        sq += (1.0 - probs.get(true, 0.0)) ** 2  # true class missing -> prob 0
        scores.append(sq)
    return float(np.mean(scores))


def calibration_summary(preds, n_bins=DEFAULT_N_BINS) -> CalibrationSummary:
    """Accuracy, mean confidence, ECE and Brier for a predictions DataFrame."""
    ok = successful(preds)
    return CalibrationSummary(
        accuracy=float((ok["true"] == ok["pred"]).mean()),
        mean_confidence=float(ok["max_prob"].astype(float).mean()),
        ece=ece(preds, n_bins),
        brier=brier(preds),
    )
