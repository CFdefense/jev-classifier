import os
from types import SimpleNamespace

import pandas as pd
import pytest

from src.models.jev import JevClient, quick_summary
from src.utils.results import load_predictions


class FakeSDK:
    def __init__(self):
        self.texts = []

    def system_one(self, text, schema):
        self.texts.append(text)
        if text == "boom":
            raise RuntimeError("api down")
        ans = SimpleNamespace(choice="a", probabilities={"a": 0.9, "b": 0.1})
        usage = SimpleNamespace(input_tokens=5, output_tokens=2)
        return SimpleNamespace(choices={"label": ans}, usage=usage)


@pytest.fixture(autouse=True)
def fake_typesafe_sdk(monkeypatch):
    monkeypatch.setattr("src.models.jev.Choice", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr("src.models.jev.TypeSafeClient", FakeSDK)


def test_defaults_come_from_class_and_can_be_overridden(tmp_path):
    jev = JevClient(FakeSDK(), out_dir=tmp_path)
    assert jev.instructions == JevClient.DEFAULT_INSTRUCTIONS
    assert jev.max_chars == JevClient.DEFAULT_MAX_CHARS
    assert JevClient(FakeSDK(), max_chars=3).max_chars == 3


def test_create_client_requires_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        JevClient.create_client(env_file=tmp_path / "missing.env")


def test_create_client_reads_key_from_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nTYPESAFE_API_KEY='from-file'\n")
    assert isinstance(JevClient.create_client(env_file=env_file), FakeSDK)
    assert os.environ["TYPESAFE_API_KEY"] == "from-file"
    monkeypatch.delenv("TYPESAFE_API_KEY")  # undo the setdefault for later tests


def test_constructor_creates_client_when_none_given(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    assert isinstance(JevClient().client, FakeSDK)
    sdk = FakeSDK()
    assert JevClient(sdk).client is sdk


def test_subclass_can_override_class_defaults():
    class Short(JevClient):
        DEFAULT_MAX_CHARS = 5
        DEFAULT_INSTRUCTIONS = "pick one"

    jev = Short(FakeSDK())
    assert (jev.max_chars, jev.instructions) == (5, "pick one")


def test_classify_truncates_input():
    sdk = FakeSDK()
    pred, probs, latency, usage = JevClient(sdk, max_chars=4).classify(
        "abcdefgh", ["a", "b"]
    )
    assert sdk.texts == ["abcd"]
    assert pred == "a" and probs["a"] == 0.9 and latency >= 0
    assert usage.input_tokens == 5


def test_run_writes_csv_and_resumes_retrying_errors(tmp_path):
    df = pd.DataFrame({"text": ["x", "boom"], "label": ["a", "b"]})
    jev = JevClient(FakeSDK(), out_dir=tmp_path)

    preds = jev.run("toy", df, ["a", "b"], log_every=0)
    assert preds["error"].notna().sum() == 1
    assert (tmp_path / "jev_toy.csv").exists()

    sdk = FakeSDK()
    JevClient(sdk, out_dir=tmp_path).run("toy", df, ["a", "b"], log_every=0)
    assert sdk.texts == ["boom"]  # only the failed row is retried

    ok = load_predictions(tmp_path / "jev_toy.csv")
    assert len(ok) == 2
    summary = quick_summary(ok.iloc[:1])
    assert summary["accuracy"] == 1.0 and summary["macro_f1"] == 1.0


def test_run_keys_rows_by_dataframe_index_and_names_sampled_file(tmp_path):
    df = pd.DataFrame(
        {"text": ["a", "b", "c", "d"], "label": ["a"] * 4}, index=[10, 11, 12, 13]
    )
    preds = JevClient(FakeSDK(), out_dir=tmp_path).run(
        "toy", df, ["a", "b"], n=2, log_every=0
    )
    assert len(preds) == 2
    assert set(preds["idx"]) <= {10, 11, 12, 13}
    assert (tmp_path / "jev_toy_n2.csv").exists()
