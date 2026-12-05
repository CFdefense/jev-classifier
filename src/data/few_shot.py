"""Seeded few-shot sampling shared by every trained model.

The same (dataset, k, seed) always gives the same training sample, so every
model in the low-data experiments sees identical documents.
"""

import hashlib

import numpy as np
import pandas as pd


def sample_few_shot(train_df: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """Draw up to ``k`` examples per label from a training split.

    A label with fewer than ``k`` examples contributes all of them (this only
    happens for Banking77 at k=100). The original index is kept.
    """
    rng = np.random.default_rng(seed)
    parts = [
        group.sample(n=min(k, len(group)), random_state=rng)
        for _, group in train_df.groupby("label", sort=True)
    ]
    return pd.concat(parts)


def sample_hash(sample: pd.DataFrame) -> str:
    """Short sha256 of the sample's sorted index values.

    Stored with each low-data run so samples can be compared across machines.
    """
    ids = ",".join(str(i) for i in sorted(sample.index))
    return hashlib.sha256(ids.encode()).hexdigest()[:16]
