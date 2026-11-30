import pandas as pd

from src.data.datasets import DATASETS, Dataset, Newsgroups20, get_labels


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
    assert set(DATASETS) == {"20newsgroups", "ag_news", "banking77"}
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
