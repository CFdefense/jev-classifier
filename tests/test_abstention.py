import pandas as pd
import pytest

from src.evaluation.abstention import aurc, coverage_at_accuracy, coverage_curve


def make_preds(conf_correct):
    """conf_correct: (max_prob, is_correct) pairs -> predictions DataFrame."""
    return pd.DataFrame(
        {
            "true": ["a"] * len(conf_correct),
            "pred": ["a" if ok else "b" for _, ok in conf_correct],
            "max_prob": [c for c, _ in conf_correct],
        }
    )


def test_curve_ends_at_full_coverage_and_overall_accuracy():
    preds = make_preds([(0.9, True), (0.8, True), (0.7, False), (0.6, True)])
    curve = coverage_curve(preds)
    assert curve["coverage"].tolist() == [0.25, 0.5, 0.75, 1.0]
    assert curve["selective_accuracy"].tolist() == pytest.approx([1, 1, 2 / 3, 0.75])
    assert curve["threshold"].tolist() == [0.9, 0.8, 0.7, 0.6]


def test_tied_confidences_are_one_cut_point():
    preds = make_preds([(0.9, True), (0.9, False), (0.5, True)])
    curve = coverage_curve(preds)
    assert curve["coverage"].tolist() == pytest.approx([2 / 3, 1.0])
    assert curve["selective_accuracy"].tolist() == pytest.approx([0.5, 2 / 3])


def test_coverage_at_accuracy_picks_largest_coverage():
    preds = make_preds([(0.9, True), (0.8, True), (0.7, False), (0.6, True)])
    result = coverage_at_accuracy(preds, target=0.95)
    assert result.coverage == 0.5 and result.threshold == 0.8


def test_coverage_at_accuracy_when_target_unreachable():
    preds = make_preds([(0.9, False), (0.8, False)])
    result = coverage_at_accuracy(preds, target=0.9)
    assert result.coverage == 0.0 and result.threshold is None


def test_aurc_is_zero_when_mistakes_have_lowest_confidence():
    # Risk only appears at the last cut point: (1.0 - 0.75) coverage * 0.25 risk
    preds = make_preds([(0.9, True), (0.8, True), (0.7, True), (0.1, False)])
    assert aurc(preds) == pytest.approx(0.25 * 0.25)
    worse = make_preds([(0.9, False), (0.8, True), (0.7, True), (0.1, True)])
    assert aurc(worse) > aurc(preds)
