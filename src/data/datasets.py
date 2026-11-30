"""Dataset loading for the JEV benchmark.

Each dataset is a subclass of :class:`Dataset` and implements three steps:

* ``load()``  - read the raw data into one DataFrame with ``text``, ``label``
  (str label name) and ``split`` ("train" / "test") columns.
* ``clean()`` - dataset-specific text/label cleanup (the base class does the
  minimal normalisation every dataset needs).
* ``split()`` - break the cleaned DataFrame into ``{"train": df, "test": df}``.

``prepare()`` runs all three, so every dataset hands models the same format:
``{"train": DataFrame, "test": DataFrame}`` with columns ``text`` and ``label``.
To add a dataset, subclass :class:`Dataset` and register it in ``DATASETS``.
"""

import os
import tarfile
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from src.utils.results import REPO_ROOT

RAW_DIR = REPO_ROOT / "data" / "raw"

COLUMNS = ["text", "label"]


class Dataset(ABC):
    """Base class for a benchmark dataset (load -> clean -> split)."""

    name: str

    def __init__(self, raw_dir=RAW_DIR):
        self.raw_dir = Path(raw_dir)

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Return every document as a DataFrame: text, label, split."""

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and normalise ``text``/``label``. Override for dataset cleaning.

        Null text or labels are an error rather than being turned into the
        string "nan". Empty documents are kept on purpose so split sizes match
        the published train/test splits.
        """
        if df[COLUMNS].isna().any().any():
            raise ValueError(f"{self.name}: null text or label in raw data")
        df = df.copy()
        df["text"] = df["text"].astype(str)
        df["label"] = df["label"].astype(str)
        return df

    def split(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Split on the ``split`` column into train/test DataFrames.

        Each split gets its own 0..n-1 index, which Jev uses as the row id in
        its prediction CSVs.
        """
        return {
            part: df[df["split"] == part][COLUMNS].reset_index(drop=True)
            for part in ("train", "test")
        }

    def prepare(self) -> dict[str, pd.DataFrame]:
        """Load, clean and split: ``{"train": df, "test": df}``."""
        return self.split(self.clean(self.load()))


class Newsgroups20(Dataset):
    name = "20newsgroups"
    url = "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz"

    def __init__(self, raw_dir=RAW_DIR, download=True, strip_headers=True):
        super().__init__(raw_dir)
        self.download = download
        self.strip_headers = strip_headers

    def load(self):
        """Download 20news-bydate if needed, then walk its folders into a DataFrame."""
        if self.download and not (self.raw_dir / "20news-bydate-train").exists():
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            archive = self.raw_dir / "20news-bydate.tar.gz"
            if not archive.exists():
                urllib.request.urlretrieve(self.url, archive)
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(self.raw_dir)

        # Each split is main_dir/<category>/<file>
        datalist = []
        for part in ("train", "test"):
            main_dir = self.raw_dir / f"20news-bydate-{part}"
            # Read the main directory's contents: the list of 20 category folders
            listdir = sorted(d for d in os.listdir(main_dir) if (main_dir / d).is_dir())
            for dirname in listdir:
                # Read the category folder's contents: the list of document files
                listfiles = sorted(os.listdir(main_dir / dirname))
                for filename in listfiles:
                    path = main_dir / dirname / filename
                    with open(path, encoding="latin1", errors="ignore") as f:
                        text = f.read()
                    datalist.append((text, dirname, part))

        return pd.DataFrame(datalist, columns=[*COLUMNS, "split"])

    def clean(self, df):
        """Drop each post's header block (everything before the first blank line).

        The headers (From, Organization, Lines, ...) identify the poster and
        group, so models could score well from them instead of the content.
        """
        df = super().clean(df)
        if self.strip_headers:
            df["text"] = df["text"].str.split("\n\n", n=1).str[-1]
        return df


class HuggingFaceDataset(Dataset):
    """A Hugging Face dataset with ``train``/``test`` splits and a ClassLabel."""

    # Hub IDs to try in order, in case a dataset gets moved or renamed
    hf_ids: tuple[str, ...]
    text_col = "text"

    def load(self):
        last_err = None
        for hf_id in self.hf_ids:
            try:
                ds = load_dataset(hf_id, cache_dir=str(self.raw_dir / "hf"))
                break
            except Exception as e:  # try the next ID
                last_err = e
        else:
            raise last_err

        # Convert integer labels to label names
        label_names = ds["train"].features["label"].names
        parts = []
        for part in ("train", "test"):
            df = ds[part].to_pandas()
            parts.append(
                pd.DataFrame(
                    {
                        "text": df[self.text_col],
                        "label": [label_names[i] for i in df["label"]],
                        "split": part,
                    }
                )
            )
        return pd.concat(parts, ignore_index=True)


class AGNews(HuggingFaceDataset):
    name = "ag_news"
    hf_ids = ("fancyzhx/ag_news", "ag_news")


class Banking77(HuggingFaceDataset):
    name = "banking77"
    hf_ids = ("PolyAI/banking77", "legacy-datasets/banking77")


class IMDb(HuggingFaceDataset):
    name = "imdb"
    hf_ids = ("stanfordnlp/imdb", "imdb")
    LABEL_NAMES = {"neg": "negative", "pos": "positive"}

    def clean(self, df):
        """Spell out the label names (Jev reads them as the class criteria)."""
        df = super().clean(df)
        df["label"] = [self.LABEL_NAMES[label] for label in df["label"]]
        return df


DATASETS = {cls.name: cls for cls in (Newsgroups20, AGNews, Banking77, IMDb)}


def load_all(raw_dir=RAW_DIR):
    """Return {dataset_name: {"train": df, "test": df}} for every dataset."""
    return {name: cls(raw_dir).prepare() for name, cls in DATASETS.items()}


def get_labels(data, name):
    """Sorted label names for a dataset, taken from its training split."""
    return sorted(data[name]["train"]["label"].unique())


def summarize(data):
    """One row per dataset: train/test sizes and number of classes."""
    rows = [
        {
            "dataset": name,
            "train": len(s["train"]),
            "test": len(s["test"]),
            "classes": s["train"]["label"].nunique(),
        }
        for name, s in data.items()
    ]
    return pd.DataFrame(rows).set_index("dataset")
