"""Accuracy and Macro-F1 for any model's predictions DataFrame."""

from sklearn.metrics import accuracy_score, f1_score


def evaluate(preds):
    """Score a predictions DataFrame (see ``src.utils.results``).

    Rows with no prediction or an ``error`` (API failures) are excluded from the
    scores and counted in ``errors``. Raises ValueError if no row succeeded.
    """
    failed = preds["pred"].isna()
    if "error" in preds.columns:
        failed |= preds["error"].notna()
    ok = preds[~failed]
    if ok.empty:
        raise ValueError("no successful predictions to score")
    return {
        "n": len(preds),
        "errors": int(failed.sum()),
        "accuracy": float(accuracy_score(ok["true"], ok["pred"])),
        "macro_f1": float(f1_score(ok["true"], ok["pred"], average="macro")),
    }
