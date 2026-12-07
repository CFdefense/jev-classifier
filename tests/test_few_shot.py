import pandas as pd

from src.data.few_shot import sample_few_shot, sample_hash

TRAIN = pd.DataFrame(
    {
        "text": [f"doc {i}" for i in range(60)],
        "label": ["a"] * 30 + ["b"] * 20 + ["c"] * 10,
    },
    index=range(1000, 1060),
)


def test_k_examples_per_class():
    sample = sample_few_shot(TRAIN, k=5, seed=0)
    assert sample["label"].value_counts().to_dict() == {"a": 5, "b": 5, "c": 5}


def test_same_seed_gives_same_sample():
    first = sample_few_shot(TRAIN, k=5, seed=1)
    second = sample_few_shot(TRAIN, k=5, seed=1)
    assert list(first.index) == list(second.index)


def test_different_seeds_give_different_samples():
    first = sample_few_shot(TRAIN, k=5, seed=0)
    second = sample_few_shot(TRAIN, k=5, seed=1)
    assert set(first.index) != set(second.index)


def test_short_class_contributes_all_its_examples():
    sample = sample_few_shot(TRAIN, k=15, seed=0)
    counts = sample["label"].value_counts().to_dict()
    assert counts == {"a": 15, "b": 15, "c": 10}


def test_original_index_and_columns_are_kept():
    sample = sample_few_shot(TRAIN, k=3, seed=0)
    assert list(sample.columns) == ["text", "label"]
    assert sample.index.isin(TRAIN.index).all()
    assert (TRAIN.loc[sample.index, "text"] == sample["text"]).all()


def test_sample_hash_depends_on_the_chosen_documents_not_their_order():
    sample = sample_few_shot(TRAIN, k=5, seed=0)
    shuffled = sample.sample(frac=1, random_state=3)
    assert sample_hash(sample) == sample_hash(shuffled)
    assert sample_hash(sample) != sample_hash(sample_few_shot(TRAIN, k=5, seed=1))
    assert len(sample_hash(sample)) == 16
