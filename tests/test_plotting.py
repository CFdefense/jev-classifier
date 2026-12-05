import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.plotting import low_data_panel  # noqa: E402


def test_low_data_panel_draws_one_line_per_model_plus_references():
    rows = [
        {"model": m, "dataset": "d", "k": k, "seed": s, "macro_f1": 0.5 + 0.1 * s}
        for m in ("logreg", "setfit")
        for k in (8, 16)
        for s in (0, 1)
    ]
    fig, ax = plt.subplots()
    low_data_panel(
        ax,
        pd.DataFrame(rows),
        "d",
        jev_f1=0.8,
        full_data_f1={"logreg": 0.9},
        title="d",
    )
    labels = ax.get_legend_handles_labels()[1]
    assert "TF-IDF + LogReg" in labels and "SetFit" in labels
    assert "Jev (zero-shot)" in labels
    assert ax.get_xscale() == "log"
    plt.close(fig)
