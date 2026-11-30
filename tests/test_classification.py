import pandas as pd
import pytest

from src.evaluation.classification import evaluate


def test_evaluate_accuracy_and_macro_f1():
    preds = pd.DataFrame({"true": ["a", "a", "b", "b"], "pred": ["a", "b", "b", "b"]})
    result = evaluate(preds)
    assert result["n"] == 4 and result["errors"] == 0
    assert result["accuracy"] == pytest.approx(0.75)
    # a: P=1 R=.5 F1=2/3; b: P=2/3 R=1 F1=.8 -> macro = (2/3 + .8) / 2
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_evaluate_excludes_error_rows_and_counts_them():
    preds = pd.DataFrame(
        {
            "true": ["a", "b", "b"],
            "pred": ["a", "b", ""],
            "error": [float("nan"), float("nan"), "RuntimeError('x')"],
        }
    )
    result = evaluate(preds)
    assert (result["n"], result["errors"]) == (3, 1)
    assert result["accuracy"] == 1.0


def test_evaluate_treats_missing_pred_as_failed_without_error_column():
    preds = pd.DataFrame({"true": ["a", "b"], "pred": ["a", float("nan")]})
    result = evaluate(preds)
    assert (result["n"], result["errors"], result["accuracy"]) == (2, 1, 1.0)


def test_evaluate_raises_when_nothing_succeeded():
    preds = pd.DataFrame({"true": ["a"], "pred": [float("nan")]})
    with pytest.raises(ValueError, match="no successful"):
        evaluate(preds)
