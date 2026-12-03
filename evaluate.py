"""
Trains the model with 3 seeds and compares it with simple baselines, for each future step.

  python evaluate.py
"""
import numpy as np

from src.metrics import average_precision, f1_score
from train import train, predict, tune_threshold

SEEDS = [0, 1, 2]
HORIZON = 5
STEP_LABELS = [f"+{0.2 * h:.1f}s" for h in range(HORIZON)]


def score_steps(move_true, steer_true, stop_score, steer_pred, threshold):
    """Stop F1, stop PR-AUC and steering error for each future step. Arrays are (N, horizon)."""
    f1, prauc, mae = [], [], []
    for h in range(HORIZON):
        stop_true = 1 - move_true[:, h]
        stop_pred = (stop_score[:, h] >= threshold).astype(int)
        moving = move_true[:, h] == 1
        f1.append(f1_score(stop_true, stop_pred))
        prauc.append(average_precision(stop_true, stop_score[:, h]))
        mae.append(np.abs(steer_pred[:, h] - steer_true[:, h])[moving].mean())
    return {"stop F1": f1, "stop PR-AUC": prauc, "steering MAE": mae}


def baselines(train_loader, test_loader):
    """
    speed rule             : predict stop for every step if the last measured speed is low (deployable)
    predict-zero steering  : always steer straight (deployable)
    persistence            : repeat the operator's last command for every step. NOT deployable: needs the operator.
    """
    t_ds, ds = train_loader.dataset, test_loader.dataset

    t_move, _ = t_ds.future()
    _, _, t_speed = t_ds.previous()
    thr_speed = (t_speed[t_move[:, 0] == 1].mean() + t_speed[t_move[:, 0] == 0].mean()) / 2

    move, steer = ds.future()
    prev_move, prev_steer, prev_speed = ds.previous()
    ones = np.ones((len(ds), HORIZON))

    stop_speed = (prev_speed < thr_speed)[:, None] * ones
    zeros = np.zeros_like(ones)
    results = {
        "speed rule": score_steps(move, steer, stop_speed, zeros, 0.5),
        "predict-zero steering": score_steps(move, steer, zeros, zeros, 0.5),
        "PERSISTENCE (not deployable)": score_steps(move, steer, (1 - prev_move)[:, None] * ones,
                                                    prev_steer[:, None] * ones, 0.5),
    }
    results["predict-zero steering"]["stop F1"] = results["predict-zero steering"]["stop PR-AUC"] = None   # it never predicts stops
    results["speed rule"]["steering MAE"] = None                                                              # it does not steer
    return results


def print_table(title, rows):
    print(f"\n{title}")
    print(f"{'':32s}" + "".join(f"{label:>14s}" for label in STEP_LABELS))
    for name, values in rows.items():
        if values is None:
            continue
        values = np.atleast_2d(values)                               # (runs, horizon)
        cells = [f"{m:.3f}±{s:.3f}" if len(values) > 1 else f"{m:.3f}"
                 for m, s in zip(values.mean(0), values.std(0))]
        print(f"{name:32s}" + "".join(f"{c:>14s}" for c in cells))


if __name__ == "__main__":
    runs = []
    for seed in SEEDS:
        print(f"training seed {seed} ...", flush=True)
        model, steer_std, train_loader, val_loader, test_loader = train(seed, HORIZON)

        val_prob, _ = predict(model, val_loader, steer_std)
        val_move, _ = val_loader.dataset.future()
        threshold = tune_threshold(val_prob, 1 - val_move)           # tuned on the validation set

        test_prob, test_steer = predict(model, test_loader, steer_std)
        move, steer = test_loader.dataset.future()
        runs.append(score_steps(move, steer, test_prob, test_steer, threshold))
        print(f"  stop threshold from validation: {threshold:.2f}")

    base = baselines(train_loader, test_loader)

    for metric in ["stop F1", "stop PR-AUC", "steering MAE"]:
        rows = {name: (None if r[metric] is None else np.array(r[metric])) for name, r in base.items()}
        rows["IMU + state -> TCN -> MLP"] = np.array([r[metric] for r in runs])
        print_table(f"{metric} on the test set (model: mean ± std over {len(SEEDS)} seeds)", rows)
