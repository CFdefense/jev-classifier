import json

import pandas as pd
import pytest
import yaml
from transformers import (
    BertTokenizerFast,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

from src.evaluation.classification import evaluate
from src.models.distilbert import DistilBertClassifier
from src.utils.results import load_predictions

WORDS = ["good", "great", "fine", "bad", "awful", "poor"]
TRAIN = pd.DataFrame(
    {
        "text": ["good great fine"] * 8 + ["bad awful poor"] * 8,
        "label": ["pos"] * 8 + ["neg"] * 8,
    }
)
TEST = pd.DataFrame(
    {"text": ["great fine", "awful poor"], "label": ["pos", "neg"]}, index=[3, 8]
)


@pytest.fixture
def config_file(tmp_path):
    """A tiny randomly initialised DistilBERT saved locally, so no download."""
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
    BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}).save_pretrained(
        tmp_path
    )
    tiny = DistilBertConfig(
        vocab_size=len(vocab),
        dim=16,
        hidden_dim=32,
        n_layers=1,
        n_heads=2,
        dropout=0.0,
        attention_dropout=0.0,
        seq_classif_dropout=0.0,
    )
    DistilBertForSequenceClassification(tiny).save_pretrained(tmp_path)

    path = tmp_path / "models.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "max_chars": 8000,
                "distilbert": {
                    "model_name": str(tmp_path),
                    "max_length": 8,
                    "epochs": 10,
                    "batch_size": 4,
                    "eval_batch_size": 4,
                    "learning_rate": 1.0e-2,
                    "warmup_ratio": 0.1,
                    "weight_decay": 0.0,
                    "seed": 0,
                },
            }
        )
    )
    return path


def test_run_writes_jev_compatible_predictions(config_file, tmp_path):
    model = DistilBertClassifier(config_file, out_dir=tmp_path, device="cpu")
    preds = model.fit(TRAIN).run("toy", TEST)

    path = tmp_path / "distilbert_toy.csv"
    assert path.exists()
    assert list(preds["idx"]) == [3, 8]
    assert set(preds["pred"]) <= {"pos", "neg"}
    assert preds["max_prob"].between(0, 1).all()
    for _, row in preds.iterrows():
        probs = json.loads(row["probs_json"])
        assert set(probs) == {"pos", "neg"}
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)

    scores = evaluate(load_predictions(path))
    assert scores["n"] == 2 and scores["errors"] == 0


def test_fit_learns_a_separable_toy_problem(config_file, tmp_path):
    model = DistilBertClassifier(config_file, out_dir=tmp_path, device="cpu")
    preds = model.fit(TRAIN).run("toy", TEST)
    assert evaluate(preds)["accuracy"] == 1.0


def test_untrained_builds_a_head_for_the_labels(config_file):
    # The tiny fixture model is saved with a 2-class head, so use 2 labels
    model = DistilBertClassifier.untrained(["pos", "neg"], config_file, "cpu")
    assert model.classes == ["neg", "pos"]  # sorted, like fit()
    probs = model.predict_proba(["good great", "bad", "fine", "poor", "awful"])
    assert probs.shape == (5, 2)  # more texts than eval_batch_size (4)
    assert probs.sum(axis=1) == pytest.approx([1.0] * 5, abs=1e-5)


def test_predict_proba_matches_run(config_file, tmp_path):
    model = DistilBertClassifier(config_file, out_dir=tmp_path, device="cpu")
    model.fit(TRAIN)
    probs = model.predict_proba(TEST["text"].tolist())
    preds = model.run("toy", TEST)
    assert preds["max_prob"].to_numpy() == pytest.approx(probs.max(axis=1))
