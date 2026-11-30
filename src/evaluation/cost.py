"""Dollar cost of API predictions, from the token counts Jev records."""

import yaml

from src.utils.results import REPO_ROOT

DEFAULT_PRICING_FILE = REPO_ROOT / "configs" / "pricing.yaml"


def api_cost(preds, model="jev", pricing_file=None):
    """Cost of a predictions DataFrame with ``input_tokens`` / ``output_tokens``.

    Prices come from ``configs/pricing.yaml``. Returns the total cost in USD and
    the cost per 1,000 predictions over all rows in ``preds``.
    """
    with open(pricing_file or DEFAULT_PRICING_FILE) as f:
        prices = yaml.safe_load(f)[model]
    total = (
        preds["input_tokens"].sum() * prices["input_per_million"]
        + preds["output_tokens"].sum() * prices["output_per_million"]
    ) / 1e6
    return {
        "n": len(preds),
        "cost_usd": float(total),
        "cost_per_1000_usd": float(total / len(preds) * 1000),
    }
