import pandas as pd
import pytest

from src.evaluation.cost import api_cost


def test_api_cost_uses_token_prices(tmp_path):
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text("jev: {input_per_million: 2.0, output_per_million: 10.0}\n")
    preds = pd.DataFrame(
        {"input_tokens": [500_000, 500_000], "output_tokens": [100_000, float("nan")]}
    )

    cost = api_cost(preds, pricing_file=pricing)

    assert cost["n"] == 2
    assert cost["cost_usd"] == pytest.approx(3.0)
    assert cost["cost_per_1000_usd"] == pytest.approx(1500.0)
