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


def score_predictions(move_true, stop_score, steer_true, steer_pred, threshold=0.5):
    """
    The stop class is the positive class (stop = 1 - move_stop).
    Steering is only scored on frames where the vehicle is moving.
    """
    stop_true = 1 - move_true
    moving = move_true == 1
    turning = moving & (np.abs(steer_true) > 0.05)

    return {
        "stop_prauc": average_precision(stop_true, stop_score),
        "stop_f1": f1_score(stop_true, (stop_score >= threshold).astype(int)),
        "steer_mae": float(np.abs(steer_true - steer_pred)[moving].mean()),
        "steer_mae_turn": float(np.abs(steer_true - steer_pred)[turning].mean()),
    }
