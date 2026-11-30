"""Accuracy and Macro-F1 for any model's predictions DataFrame."""

from sklearn.metrics import accuracy_score, f1_score


def evaluate(preds):
    """Score a predictions DataFrame (see ``src.utils.results``).

    Rows with an ``error`` (API failures) are excluded from the scores and
    counted in ``errors``.
    """
    errors = preds["error"].notna() if "error" in preds.columns else None
    ok = preds if errors is None else preds[~errors]
    return {
        "n": len(preds),
        "errors": 0 if errors is None else int(errors.sum()),
        "accuracy": float(accuracy_score(ok["true"], ok["pred"])),
        "macro_f1": float(f1_score(ok["true"], ok["pred"], average="macro")),
    }
