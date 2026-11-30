import json

import pandas as pd
import pytest

from src.evaluation.classification import evaluate
from src.models.classical import KINDS, ClassicalClassifier
from src.utils.results import load_predictions

TRAIN = pd.DataFrame(
    {
        "text": ["good great fine"] * 6 + ["bad awful poor"] * 6 + ["meh so so"] * 6,
        "label": ["pos"] * 6 + ["neg"] * 6 + ["mid"] * 6,
    }
)
TEST = pd.DataFrame(
    {"text": ["great fine", "awful poor", "meh so"], "label": ["pos", "neg", "mid"]},
    index=[5, 7, 9],
)


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "max_chars: 8000\n"
        "tfidf: {ngram_range: [1, 1], min_df: 1}\n"
        "logreg: {C: 10.0, max_iter: 200, random_state: 0}\n"
        "linearsvc: {C: 1.0, calibration_cv: 3, random_state: 0}\n"
        "naive_bayes: {alpha: 0.1}\n"
    )
    return path


@pytest.mark.parametrize("kind", KINDS)
def test_run_writes_jev_compatible_predictions(kind, config_file, tmp_path):
    model = ClassicalClassifier(kind, config_file=config_file, out_dir=tmp_path)
    preds = model.fit(TRAIN).run("toy", TEST)

    path = tmp_path / f"{kind}_toy.csv"
    assert path.exists()
    assert list(preds.columns) == [
        "idx",
        "true",
        "pred",
        "max_prob",
        "probs_json",
        "latency_s",
    ]
    assert preds["idx"].tolist() == [5, 7, 9]  # keyed by the test DataFrame index

    probs = json.loads(preds.loc[0, "probs_json"])
    assert set(probs) == {"mid", "neg", "pos"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert preds.loc[0, "max_prob"] == pytest.approx(max(probs.values()), abs=1e-5)

    scores = evaluate(load_predictions(path))
    assert scores["accuracy"] == 1.0 and scores["macro_f1"] == 1.0


@pytest.mark.parametrize("kind", KINDS)
def test_pred_is_argmax_of_probs_and_latency_is_constant(kind, config_file, tmp_path):
    model = ClassicalClassifier(kind, config_file=config_file, out_dir=tmp_path)
    preds = model.fit(TRAIN).run("toy", TEST)
    for _, row in preds.iterrows():
        probs = json.loads(row["probs_json"])
        assert row["pred"] == max(probs, key=probs.get)
    assert preds["latency_s"].nunique() == 1 and preds["latency_s"].iloc[0] > 0


def test_text_is_truncated_to_max_chars(config_file, tmp_path):
    short = tmp_path / "short.yaml"
    short.write_text(config_file.read_text().replace("max_chars: 8000", "max_chars: 4"))
    model = ClassicalClassifier("naive_bayes", config_file=short, out_dir=tmp_path)
    model.fit(TRAIN)
    vocab = model.pipeline.named_steps["tfidfvectorizer"].vocabulary_
    assert set(vocab) == {"good", "bad", "meh"}  # nothing after the 4th character


def test_unknown_kind_is_rejected(config_file):
    with pytest.raises(ValueError, match="kind"):
        ClassicalClassifier("svm", config_file=config_file)


def test_default_config_file_defines_every_kind():
    for kind in KINDS:
        ClassicalClassifier(kind)  # reads configs/models.yaml
