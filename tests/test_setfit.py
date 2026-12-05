import json

import pandas as pd
import pytest
import setfit.trainer
import yaml
from transformers import BertConfig, BertModel, BertTokenizerFast

from src.evaluation.classification import evaluate
from src.models.setfit import (
    SetFitClassifier,
    effective_iterations,
    max_steps_for_budget,
)
from src.utils.results import load_predictions

WORDS = ["good", "great", "fine", "bad", "awful", "poor"]
TRAIN = pd.DataFrame(
    {
        "text": ["good great fine", "great good", "fine good great", "good fine"]
        + ["bad awful poor", "awful bad", "poor bad awful", "bad poor"],
        "label": ["pos"] * 4 + ["neg"] * 4,
    }
)
TEST = pd.DataFrame(
    {"text": ["great fine", "awful poor"], "label": ["pos", "neg"]}, index=[3, 8]
)


def test_small_training_sets_use_the_full_iterations():
    assert effective_iterations(n_train=100, num_iterations=20, max_pairs=20000) == 20


def test_large_training_sets_are_capped_by_the_pair_budget():
    # 2 * 1000 * 20 = 40000 pairs > 20000, so 20000 // 2000 = 10 iterations
    assert effective_iterations(n_train=1000, num_iterations=20, max_pairs=20000) == 10


def test_effective_iterations_never_drops_below_one():
    assert effective_iterations(n_train=7700, num_iterations=20, max_pairs=20000) == 1


def test_max_steps_cover_exactly_the_pairs_that_are_used():
    # 2 * 8 * 2 = 32 pairs in batches of 4 -> 8 steps per epoch
    assert max_steps_for_budget(8, 2, batch_size=4, epochs=1) == 8
    # a partial last batch still needs a step: 2 * 10 * 3 = 60 pairs / 16 -> 4
    assert max_steps_for_budget(10, 3, batch_size=16, epochs=1) == 4
    # max_steps is the total over epochs
    assert max_steps_for_budget(8, 2, batch_size=4, epochs=3) == 24


@pytest.fixture
def config_file(tmp_path):
    """A tiny randomly initialised BERT saved locally, so no download."""
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
    BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}).save_pretrained(
        tmp_path
    )
    tiny = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
    )
    BertModel(tiny).save_pretrained(tmp_path)
    path = tmp_path / "models.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "max_chars": 8000,
                "setfit": {
                    "model_name": str(tmp_path),
                    "batch_size": 4,
                    "eval_batch_size": 4,
                    "epochs": 1,
                    "learning_rate": 1.0e-3,
                    "num_iterations": 2,
                    "max_pairs": 1000,
                    "seed": 0,
                },
            }
        )
    )
    return path


def test_run_writes_predictions_in_the_shared_format(config_file, tmp_path):
    model = SetFitClassifier(config_file, out_dir=tmp_path, device="cpu")
    preds = model.fit(TRAIN).run("toy", TEST)

    path = tmp_path / "setfit_toy.csv"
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


def test_predict_proba_columns_follow_sorted_classes(config_file, tmp_path):
    model = SetFitClassifier(config_file, out_dir=tmp_path, device="cpu")
    model.fit(TRAIN)
    assert model.classes == ["neg", "pos"]
    probs = model.predict_proba(["good", "bad", "fine", "poor", "awful"])
    assert probs.shape == (5, 2)
    assert probs.sum(axis=1) == pytest.approx([1.0] * 5, abs=1e-5)


def test_fit_builds_no_more_pairs_than_the_budget(config_file, tmp_path, monkeypatch):
    built = []

    class Spy(setfit.trainer.ContrastiveDataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(len(self.pos_pairs) + len(self.neg_pairs))

    monkeypatch.setattr(setfit.trainer, "ContrastiveDataset", Spy)
    SetFitClassifier(config_file, out_dir=tmp_path, device="cpu").fit(TRAIN)
    # 8 documents, 2 iterations: 2 * 8 * 2 = 32 pairs used; all 36 possible
    # pairs would be built without the max_steps bound
    assert built == [32]


def test_fit_leaves_no_checkpoints_folder_in_the_working_directory(
    config_file, tmp_path, monkeypatch
):
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    SetFitClassifier(config_file, out_dir=tmp_path / "out", device="cpu").fit(TRAIN)
    assert list(workdir.iterdir()) == []
