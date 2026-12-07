import json
import warnings

import pandas as pd
import pytest

from src.evaluation.comparison import build_comparison


def _write_preds(path, correct):
    rows = []
    for i in range(10):
        pred = "a" if (i < correct) else "b"
        rows.append(
            {
                "idx": i,
                "true": "a",
                "pred": pred,
                "max_prob": 0.9,
                "probs_json": json.dumps({"a": 0.9, "b": 0.1}),
                "latency_s": 0.001,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def results(tmp_path):
    preds = tmp_path / "predictions"
    low = preds / "lowdata"
    low.mkdir(parents=True)
    for model in ("logreg", "linearsvc", "naive_bayes", "distilbert", "jev"):
        _write_preds(preds / f"{model}_toy.csv", correct=8)
    for seed, correct in [(0, 6), (1, 8), (2, 7)]:
        _write_preds(low / f"setfit_toy_k100_s{seed}.csv", correct=correct)
        (low / f"setfit_toy_k100_s{seed}.meta.json").write_text(
            json.dumps({"n_train": 20, "train_seconds": 1.0})
        )
    inference = tmp_path / "inference.csv"
    pd.DataFrame(
        [
            {
                "dataset": "toy",
                "model": "logreg",
                "device": "cpu",
                "p95_ms": 2.0,
                "throughput_docs_s": 900.0,
                "cost_per_1000_usd": 0.0,
            },
            {
                "dataset": "toy",
                "model": "distilbert",
                "device": "cpu",
                "p95_ms": 30.0,
                "throughput_docs_s": 40.0,
                "cost_per_1000_usd": 0.0,
            },
            {
                "dataset": "toy",
                "model": "distilbert",
                "device": "mps",
                "p95_ms": 20.0,
                "throughput_docs_s": 80.0,
                "cost_per_1000_usd": 0.0,
            },
            {
                "dataset": "toy",
                "model": "jev",
                "device": "API",
                "p95_ms": 130.0,
                "throughput_docs_s": 11.0,
                "cost_per_1000_usd": 0.03,
            },
        ]
    ).to_csv(inference, index=False)
    return preds, inference, low


def test_one_row_per_model_with_setting(results):
    preds, inference, low = results
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        table = build_comparison(["toy"], preds, inference, low)
    assert len(record) == 0
    assert set(table["model"]) == {
        "logreg",
        "linearsvc",
        "naive_bayes",
        "distilbert",
        "jev",
        "setfit",
    }
    cols = list(table.columns)
    assert cols.index("n_seeds") == cols.index("setting") + 1

    setfit = table[table["model"] == "setfit"].iloc[0]
    assert setfit["setting"] == "k=100 per class"
    assert setfit["n_seeds"] == 3
    assert setfit["accuracy"] == pytest.approx(0.7)  # mean of 0.6, 0.8, 0.7

    for model in ("logreg", "linearsvc", "naive_bayes", "distilbert", "jev"):
        row = table[table["model"] == model].iloc[0]
        assert row["setting"] == "full data"
        assert row["n_seeds"] == 1


def test_uses_fastest_device_and_keeps_cost(results):
    preds, inference, low = results
    table = build_comparison(["toy"], preds, inference, low).set_index("model")
    assert table.loc["distilbert", "p95_ms"] == 20.0
    assert table.loc["jev", "cost_per_1000_usd"] == 0.03
    assert pd.isna(table.loc["setfit", "p95_ms"])


def test_missing_predictions_file_is_named(results):
    preds, inference, low = results
    (preds / "logreg_toy.csv").unlink()
    with pytest.raises(FileNotFoundError, match="logreg_toy.csv"):
        build_comparison(["toy"], preds, inference, low)


def test_partial_seeds_warns_and_returns_mean_with_n_seeds(results):
    preds, inference, low = results
    # Remove meta for seed 2 so only seeds 0 and 1 are complete
    (low / "setfit_toy_k100_s2.meta.json").unlink()
    with pytest.warns(UserWarning, match=r"toy.*seed.*2|toy.*\[0, 1\].*\[0, 1, 2\]"):
        table = build_comparison(["toy"], preds, inference, low)
    setfit = table[table["model"] == "setfit"].iloc[0]
    assert setfit["n_seeds"] == 2
    assert setfit["accuracy"] == pytest.approx(0.7)  # mean of 0.6 and 0.8


def test_stray_seed_is_ignored(results):
    preds, inference, low = results
    # Add seed 7 with meta outside expected seeds=(0, 1, 2)
    _write_preds(low / "setfit_toy_k100_s7.csv", correct=0)
    (low / "setfit_toy_k100_s7.meta.json").write_text(
        json.dumps({"n_train": 20, "train_seconds": 1.0})
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        table = build_comparison(["toy"], preds, inference, low, seeds=(0, 1, 2))
    assert len(record) == 0
    setfit = table[table["model"] == "setfit"].iloc[0]
    assert setfit["n_seeds"] == 3
    # Mean of 0.6, 0.8, 0.7 (seed 7 excluded)
    assert setfit["accuracy"] == pytest.approx(0.7)


def test_no_complete_file_raises_filenotfounderror(results):
    preds, inference, low = results
    (low / "setfit_toy_k100_s0.meta.json").unlink()
    (low / "setfit_toy_k100_s1.meta.json").unlink()
    (low / "setfit_toy_k100_s2.meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="setfit_toy_k100_s"):
        build_comparison(["toy"], preds, inference, low)
