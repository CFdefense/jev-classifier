import types

import pandas as pd
import pytest

from src.data.datasets import (
    DATASETS,
    AGNews,
    Dataset,
    IMDb,
    Newsgroups20,
    get_labels,
    summarize,
)


class Toy(Dataset):
    name = "toy"

    def load(self):
        return pd.DataFrame(
            {
                "text": ["a", "b", 3, "d"],
                "label": ["x", "y", "x", "y"],
                "split": ["train", "train", "test", "test"],
            }
        )


def test_prepare_returns_clean_train_test_frames():
    out = Toy().prepare()
    assert set(out) == {"train", "test"}
    assert list(out["test"].columns) == ["text", "label"]
    assert out["test"]["text"].tolist() == ["3", "d"]
    assert out["test"].index.tolist() == [0, 1]  # per-split 0..n-1 index


def test_registry_names_match_classes():
    assert set(DATASETS) == {"20newsgroups", "ag_news", "banking77", "imdb"}
    assert all(name == cls.name for name, cls in DATASETS.items())


def test_newsgroups_reads_folder_structure(tmp_path):
    for part in ("train", "test"):
        for cat in ("sci.space", "alt.atheism"):
            d = tmp_path / f"20news-bydate-{part}" / cat
            d.mkdir(parents=True)
            (d / "1").write_text(f"{part} {cat}")

    data = Newsgroups20(raw_dir=tmp_path, download=False).prepare()
    assert data["train"]["label"].tolist() == ["alt.atheism", "sci.space"]
    assert data["test"]["text"].tolist() == ["test alt.atheism", "test sci.space"]
    assert get_labels({"n": data}, "n") == ["alt.atheism", "sci.space"]


def test_clean_rejects_null_text_and_keeps_empty_documents():
    class Nulls(Toy):
        def load(self):
            return pd.DataFrame(
                {"text": ["", None], "label": ["x", "y"], "split": ["train", "test"]}
            )

    with pytest.raises(ValueError, match="null"):
        Nulls().prepare()

    class Empty(Toy):
        def load(self):
            return pd.DataFrame({"text": [""], "label": ["x"], "split": ["train"]})

    assert Empty().prepare()["train"]["text"].tolist() == [""]


def test_newsgroups_row_order_is_sorted_by_category_then_filename(tmp_path):
    # Jev prediction CSVs are keyed by this order, so it must stay stable.
    for cat, files in {"b": ["2", "1"], "a": ["9"]}.items():
        d = tmp_path / "20news-bydate-test" / cat
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_text(f"{cat}{f}")
    (tmp_path / "20news-bydate-train" / "a").mkdir(parents=True)
    (tmp_path / "20news-bydate-train" / "a" / "1").write_text("t")

    test = Newsgroups20(raw_dir=tmp_path, download=False).prepare()["test"]
    assert test["text"].tolist() == ["a9", "b1", "b2"]


class FakeSplit:
    def __init__(self, df, names):
        self._df = df
        self.features = {"label": types.SimpleNamespace(names=names)}

    def to_pandas(self):
        return self._df


def test_huggingface_dataset_maps_labels_and_falls_back_to_next_id(
    tmp_path, monkeypatch
):
    names = ["World", "Sports"]
    ds = {
        "train": FakeSplit(pd.DataFrame({"text": ["t1"], "label": [1]}), names),
        "test": FakeSplit(pd.DataFrame({"text": ["t2", "t3"], "label": [0, 1]}), names),
    }
    tried = []

    def load_dataset(hf_id, cache_dir):
        tried.append(hf_id)
        if hf_id == AGNews.hf_ids[0]:
            raise ConnectionError("moved")
        return ds

    monkeypatch.setattr("src.data.datasets.load_dataset", load_dataset)

    data = AGNews(raw_dir=tmp_path).prepare()
    assert tried == list(AGNews.hf_ids)
    assert data["train"]["label"].tolist() == ["Sports"]
    assert data["test"]["label"].tolist() == ["World", "Sports"]
    assert summarize({"ag_news": data}).loc["ag_news"].tolist() == [1, 2, 1]


def test_imdb_clean_spells_out_label_names(tmp_path, monkeypatch):
    names = ["neg", "pos"]
    ds = {
        "train": FakeSplit(pd.DataFrame({"text": ["bad"], "label": [0]}), names),
        "test": FakeSplit(pd.DataFrame({"text": ["good"], "label": [1]}), names),
    }
    monkeypatch.setattr("src.data.datasets.load_dataset", lambda *a, **k: ds)

    data = IMDb(raw_dir=tmp_path).prepare()
    assert data["train"]["label"].tolist() == ["negative"]
    assert data["test"]["label"].tolist() == ["positive"]


def test_imdb_clean_rejects_unknown_label(tmp_path, monkeypatch):
    names = ["neg", "mixed"]
    ds = {
        "train": FakeSplit(pd.DataFrame({"text": ["a"], "label": [1]}), names),
        "test": FakeSplit(pd.DataFrame({"text": ["b"], "label": [0]}), names),
    }
    monkeypatch.setattr("src.data.datasets.load_dataset", lambda *a, **k: ds)
    with pytest.raises(KeyError):
        IMDb(raw_dir=tmp_path).prepare()


def test_newsgroups_strips_header_block_by_default(tmp_path):
    post = "From: a@b.com\nOrganization: X\nLines: 2\n\nthe body\n\nsecond paragraph"
    for part in ("train", "test"):
        d = tmp_path / f"20news-bydate-{part}" / "sci.space"
        d.mkdir(parents=True)
        (d / "1").write_text(post)
        (d / "2").write_text("no blank line here")

    stripped = Newsgroups20(raw_dir=tmp_path, download=False).prepare()["test"]
    assert stripped["text"].tolist() == [
        "the body\n\nsecond paragraph",
        "no blank line here",
    ]

    raw = Newsgroups20(raw_dir=tmp_path, download=False, strip_headers=False)
    assert raw.prepare()["test"]["text"].iloc[0] == post
