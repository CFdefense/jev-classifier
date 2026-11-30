"""Paths and prediction-file helpers shared by every model.

Each model writes one CSV per dataset to ``PREDICTIONS_DIR``. Every file has the
core columns ``idx, true, pred, max_prob, probs_json, latency_s``; API models
add ``input_tokens``, ``output_tokens`` and ``error``.
"""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS_DIR = REPO_ROOT / "results" / "predictions"


def load_predictions(path):
    """Read a predictions CSV, keeping the latest successful row per document."""
    df = pd.read_csv(path)
    if "error" not in df.columns:
        return df.sort_values("idx").reset_index(drop=True)
    ok = df[df["error"].isna()].drop_duplicates("idx", keep="last")
    failed = df[~df["idx"].isin(ok["idx"])].drop_duplicates("idx", keep="last")
    return pd.concat([ok, failed]).sort_values("idx").reset_index(drop=True)
