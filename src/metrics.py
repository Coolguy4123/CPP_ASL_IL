import numpy as np


def average_precision(y_true, score):
    """PR-AUC (average precision). y_true is 0/1, higher score = more likely positive."""
    order = np.argsort(-score, kind="stable")
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / max(y.sum(), 1))


def f1_score(y_true, y_pred):
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))
