"""TF-IDF + Logistic Regression / LinearSVC / Naive Bayes baselines.

``ClassicalClassifier(kind)`` fits a TF-IDF pipeline on a training split and
``run`` writes one predictions CSV per dataset in the same format as Jev
(see ``src.utils.results``), so every model is scored the same way.
"""

import json
import time
from pathlib import Path

import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.utils.results import PREDICTIONS_DIR, REPO_ROOT

KINDS = ("logreg", "linearsvc", "naive_bayes")


class ClassicalClassifier:
    """A TF-IDF classical baseline: ``kind`` is one of ``KINDS``.

    Hyperparameters come from ``configs/models.yaml`` (``DEFAULT_CONFIG_FILE``,
    overridable per instance with ``config_file``).
    """

    DEFAULT_CONFIG_FILE = REPO_ROOT / "configs" / "models.yaml"
    DEFAULT_OUT_DIR = PREDICTIONS_DIR

    def __init__(self, kind, config_file=None, out_dir=None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        with open(config_file or self.DEFAULT_CONFIG_FILE) as f:
            config = yaml.safe_load(f)

        tfidf = dict(config["tfidf"])
        tfidf["ngram_range"] = tuple(tfidf["ngram_range"])  # YAML gives a list
        params = dict(config[kind])
        if kind == "logreg":
            estimator = LogisticRegression(**params)
        elif kind == "linearsvc":
            # LinearSVC has no predict_proba, so wrap it in a calibrator that
            # learns probabilities by cross-validation
            cv = params.pop("calibration_cv")
            estimator = CalibratedClassifierCV(LinearSVC(**params), cv=cv)
        else:
            estimator = MultinomialNB(**params)

        self.kind = kind
        self.max_chars = config["max_chars"]  # same truncation as other models
        self.out_dir = Path(out_dir or self.DEFAULT_OUT_DIR)
        # Vectorizer and classifier are fit together, so test text uses train vocabulary
        self.pipeline = make_pipeline(TfidfVectorizer(**tfidf), estimator)

    def fit(self, train_df):
        """Fit on a DataFrame with ``text`` and ``label`` columns."""
        self.pipeline.fit(train_df["text"].str[: self.max_chars], train_df["label"])
        return self

    def run(self, name, test_df):
        """Predict a test set and write ``<kind>_<name>.csv``; returns the DataFrame.

        ``latency_s`` is the batch prediction time divided by the number of
        documents (the same for every row), not a per-request latency.
        """
        t0 = time.perf_counter()
        probs = self.pipeline.predict_proba(test_df["text"].str[: self.max_chars])
        latency = (time.perf_counter() - t0) / len(test_df)

        classes = self.pipeline.classes_  # column order of ``probs``
        # One row per document, in the same columns as every other model's CSV
        preds = pd.DataFrame(
            {
                "idx": test_df.index,
                "true": test_df["label"].to_numpy(),
                "pred": classes[probs.argmax(axis=1)],
                "max_prob": probs.max(axis=1),
                "probs_json": [
                    json.dumps(
                        {
                            c: round(float(p), 6)
                            for c, p in zip(classes, row, strict=True)
                        }
                    )
                    for row in probs
                ],
                "latency_s": latency,
            }
        )

        self.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.out_dir / f"{self.kind}_{name}.csv"
        preds.to_csv(out_path, index=False)
        print(f"{self.kind} on {name}: saved {len(preds)} rows -> {out_path}")
        return preds
