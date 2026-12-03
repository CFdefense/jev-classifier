"""Selective prediction: accuracy when a model abstains on low-confidence inputs.

The model answers only when ``max_prob`` is at or above a threshold. Lowering the
threshold raises coverage (the share of documents answered) and usually lowers
accuracy on the answered ones. Failed rows are excluded, as in ``evaluate``.
"""

import numpy as np
import pandas as pd

from src.evaluation.calibration import successful


def coverage_curve(preds):
    """Selective accuracy at every confidence threshold the model produces.

    One row per distinct ``max_prob`` value, highest first: answering every
    document with confidence >= ``threshold`` gives ``coverage`` and
    ``selective_accuracy``. Documents with equal confidence are kept or
    dropped together, since no threshold can separate them.
    """
    ok = successful(preds)
    conf = ok["max_prob"].astype(float).to_numpy()
    correct = (ok["true"] == ok["pred"]).to_numpy()
    order = np.argsort(-conf, kind="stable")
    conf, correct = conf[order], correct[order]

    answered = np.arange(1, len(conf) + 1)
    cum_correct = np.cumsum(correct)
    # Last position of each distinct confidence value = a valid cut point
    is_cut = np.append(conf[1:] != conf[:-1], True)
    return pd.DataFrame(
        {
            "threshold": conf[is_cut],
            "coverage": answered[is_cut] / len(conf),
            "selective_accuracy": cum_correct[is_cut] / answered[is_cut],
        }
    ).reset_index(drop=True)


def coverage_at_accuracy(preds, target):
    """Largest coverage whose selective accuracy is at least ``target``.

    Returns a dict with ``coverage``, ``threshold`` and ``selective_accuracy``;
    coverage is 0.0 (threshold None) if no threshold reaches the target.
    """
    curve = coverage_curve(preds)
    reached = curve[curve["selective_accuracy"] >= target]
    if reached.empty:
        return {"coverage": 0.0, "threshold": None, "selective_accuracy": None}
    best = reached.loc[reached["coverage"].idxmax()]
    return {
        "coverage": float(best["coverage"]),
        "threshold": float(best["threshold"]),
        "selective_accuracy": float(best["selective_accuracy"]),
    }


def aurc(preds):
    """Area under the risk-coverage curve (risk = 1 - selective accuracy).

    One number summarizing the whole curve: lower is better. A model whose
    confidence ranks its correct answers above its mistakes scores low.
    """
    curve = coverage_curve(preds)
    coverage = np.concatenate([[0.0], curve["coverage"].to_numpy()])
    risk = 1.0 - curve["selective_accuracy"].to_numpy()
    # Step function: each threshold's risk holds over the coverage it adds
    return float(np.sum(np.diff(coverage) * risk))
