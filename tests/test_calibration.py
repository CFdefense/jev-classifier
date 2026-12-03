import json

import pandas as pd
import pytest

from src.evaluation.calibration import (
    brier,
    calibration_summary,
    ece,
    reliability_table,
)


def make_preds(rows):
    """rows: (true, pred, {label: prob}) tuples -> predictions DataFrame."""
    return pd.DataFrame(
        {
            "true": [r[0] for r in rows],
            "pred": [r[1] for r in rows],
            "max_prob": [max(r[2].values()) for r in rows],
            "probs_json": [json.dumps(r[2]) for r in rows],
        }
    )


def test_perfectly_calibrated_has_zero_ece():
    # Confidence 1.0 and always right
    preds = make_preds([("a", "a", {"a": 1.0, "b": 0.0})] * 4)
    assert ece(preds) == pytest.approx(0.0)
    assert brier(preds) == pytest.approx(0.0)


def test_overconfident_model_has_ece_equal_to_gap():
    # All at confidence 0.9, but only half right -> ECE = |0.5 - 0.9| = 0.4
    preds = make_preds(
        [("a", "a", {"a": 0.9, "b": 0.1})] * 2 + [("b", "a", {"a": 0.9, "b": 0.1})] * 2
    )
    assert ece(preds) == pytest.approx(0.4)
    table = reliability_table(preds)
    assert len(table) == 1
    assert table.loc[0, "gap"] == pytest.approx(-0.4)  # negative = overconfident


def test_ece_weights_bins_by_count():
    # 3 docs at 0.95 all right (gap .05), 1 doc at 0.55 wrong (gap .55)
    preds = make_preds(
        [("a", "a", {"a": 0.95, "b": 0.05})] * 3 + [("b", "a", {"a": 0.55, "b": 0.45})]
    )
    assert ece(preds, n_bins=10) == pytest.approx(0.75 * 0.05 + 0.25 * 0.55)


def test_brier_multiclass():
    # true=a with probs a=.7 b=.2 c=.1 -> (.3)^2 + .2^2 + .1^2 = .14
    preds = make_preds([("a", "a", {"a": 0.7, "b": 0.2, "c": 0.1})])
    assert brier(preds) == pytest.approx(0.14)


def test_failed_rows_are_excluded():
    preds = make_preds([("a", "a", {"a": 1.0, "b": 0.0})] * 2)
    preds.loc[1, "pred"] = float("nan")
    summary = calibration_summary(preds)
    assert summary["accuracy"] == 1.0 and summary["ece"] == pytest.approx(0.0)


def test_raises_when_nothing_succeeded():
    preds = make_preds([("a", "a", {"a": 1.0})])
    preds["pred"] = float("nan")
    with pytest.raises(ValueError, match="no successful"):
        ece(preds)
