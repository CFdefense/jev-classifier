"""Shared plotting functions for the evaluation notebooks.

Every model keeps the same color and marker in every figure (``MODEL_STYLES``),
so a reader can follow one model across slides. The colors are a colorblind-safe
categorical palette; markers give a second, non-color cue for each model.
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Fixed per model (never by rank), so colors never change between figures
MODEL_STYLES = {
    "jev": {"color": "#257de0", "marker": "o", "label": "Jev (zero-shot)"},
    "logreg": {"color": "#f47230", "marker": "s", "label": "TF-IDF + LogReg"},
    "linearsvc": {"color": "#00b894", "marker": "^", "label": "TF-IDF + LinearSVC"},
    "naive_bayes": {"color": "#f2a600", "marker": "D", "label": "TF-IDF + Naive Bayes"},
    "distilbert": {"color": "#ee7fac", "marker": "v", "label": "DistilBERT"},
    "setfit": {"color": "#7c5cd8", "marker": "P", "label": "SetFit"},
}
OTHER_STYLE = {"color": "#8a8a8a", "marker": "x"}

GRID = {"color": "#e6e6e6", "linewidth": 0.8}
REFERENCE = {"color": "#9c9c9c", "linewidth": 1, "linestyle": "--"}


def style(model):
    """Color, marker and display label for a model name."""
    return MODEL_STYLES.get(model, {**OTHER_STYLE, "label": model})


def _tidy(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def reliability_diagram(ax, tables, title="", min_count=20):
    """Plot confidence vs. accuracy for several models on one axis.

    tables: {model: reliability_table(...)}. Points below the diagonal are
    overconfident; above it, underconfident. Bins with fewer than ``min_count``
    documents are hidden, since their accuracy is too noisy to read (they still
    count toward ECE).
    """
    ax.plot([0, 1], [0, 1], label="Perfect calibration", **REFERENCE)
    for model, table in tables.items():
        table = table[table["count"] >= min_count]
        s = style(model)
        ax.plot(
            table["confidence"],
            table["accuracy"],
            color=s["color"],
            marker=s["marker"],
            markersize=5,
            linewidth=2,
            label=s["label"],
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    _tidy(ax, title, "Confidence", "Accuracy")


def coverage_plot(ax, curves, title="", targets=(0.90, 0.95)):
    """Plot selective accuracy vs. coverage for several models on one axis.

    curves: {model: coverage_curve(...)}. Dashed lines mark the target accuracies.
    """
    for target in targets:
        ax.axhline(target, **REFERENCE)
        ax.annotate(
            f"{target:.0%}",
            xy=(0.0, target),
            xytext=(2, 2),
            textcoords="offset points",
            fontsize=8,
            color=REFERENCE["color"],
        )
    for model, curve in curves.items():
        s = style(model)
        # One marker at full coverage so each line is identifiable without color
        ax.plot(
            curve["coverage"],
            curve["selective_accuracy"],
            color=s["color"],
            linewidth=2,
            marker=s["marker"],
            markersize=7,
            markevery=[len(curve) - 1],
            label=s["label"],
        )
    ax.set_xlim(0, 1.02)
    _tidy(ax, title, "Coverage (share of documents answered)", "Selective accuracy")


def model_grid(n_panels, ncols=2, panel_size=4.5):
    """A figure with one square panel per dataset and a shared legend slot."""
    nrows = -(-n_panels // ncols)  # ceiling division
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows), squeeze=False
    )
    for ax in axes.flat[n_panels:]:
        ax.set_visible(False)
    return fig, axes.flat[:n_panels]


def shared_legend(fig, axes):
    """One legend for the whole figure, below the panels."""
    by_label = {}  # first handle for each label, in plotting order
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            by_label.setdefault(label, handle)
    handles = list(by_label.values())
    fig.legend(
        handles,
        list(by_label.keys()),
        loc="lower center",
        ncol=min(len(handles), 3),
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))


def latency_plot(ax, table, title=""):
    """P50 and P95 latency per model on a log scale, one row per model.

    table: rows with ``label``, ``model``, ``p50_ms`` and ``p95_ms``. The filled
    marker is P50, the hollow one P95; the line between them shows the spread.
    """
    table = table.sort_values("p50_ms").reset_index(drop=True)
    for y, row in table.iterrows():
        s = style(row["model"])
        ax.plot([row["p50_ms"], row["p95_ms"]], [y, y], color=s["color"], linewidth=2)
        ax.plot(row["p50_ms"], y, color=s["color"], marker=s["marker"], markersize=8)
        ax.plot(
            row["p95_ms"],
            y,
            color=s["color"],
            marker=s["marker"],
            markersize=8,
            markerfacecolor="white",
        )
    ax.set_yticks(range(len(table)), table["label"])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))  # 0.1, 1, 10
    _tidy(ax, title, "Latency per document (ms, log scale)", "")
    ax.grid(False, axis="y")
    # Key for the two marker styles, using a neutral color
    ax.plot([], [], color="#5a5a5a", marker="o", linestyle="none", label="P50")
    ax.plot(
        [],
        [],
        color="#5a5a5a",
        marker="o",
        markerfacecolor="white",
        linestyle="none",
        label="P95",
    )


def low_data_panel(ax, summary, dataset, jev_f1=None, full_data_f1=None, title=""):
    """Macro-F1 against training examples per class for one dataset.

    summary: rows with ``model, dataset, k, seed, macro_f1`` (see
    ``src.experiments.low_data.build_summary``). Lines are the mean over seeds
    with a min-max band. ``jev_f1`` draws Jev's zero-shot score as a horizontal
    line; ``full_data_f1`` ({model: score}) draws each model's full-data score
    as a dashed line in the model's color.
    """
    data = summary[summary["dataset"] == dataset]
    for model, group in data.groupby("model"):
        s = style(model)
        stats = group.groupby("k")["macro_f1"].agg(["mean", "min", "max"])
        ax.fill_between(
            stats.index, stats["min"], stats["max"], color=s["color"], alpha=0.15
        )
        ax.plot(
            stats.index,
            stats["mean"],
            color=s["color"],
            marker=s["marker"],
            label=s["label"],
        )
        if full_data_f1 and model in full_data_f1:
            ax.axhline(
                full_data_f1[model], color=s["color"], linestyle="--", linewidth=1
            )
    if jev_f1 is not None:
        s = style("jev")
        ax.axhline(jev_f1, color=s["color"], linewidth=2, label=s["label"])
    shots = sorted(data["k"].unique())
    ax.set_xscale("log")
    ax.set_xticks(shots, [str(k) for k in shots])
    ax.minorticks_off()
    _tidy(ax, title, "Training examples per class", "Macro-F1")
