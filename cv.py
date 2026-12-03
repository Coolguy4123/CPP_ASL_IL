"""
Blocked time-series cross-validation for the action-chunk model
(IMU + state -> stop and steering for the next 5 steps).

  python cv.py 0           # one seed, 5 folds. Run it for seeds 0, 1, 2 (they can run at the same time)
  python cv.py baselines   # speed rule and current-turn steering (no training)

Every sample is predicted once, by a model that never saw it or its neighbours (a gap separates the blocks).
The predictions of all folds are pooled and saved to results/, evaluate.py reads them.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from src.dataset import get_fold
from train import train_model, predict

torch.set_num_threads(2)         # several seeds run at the same time on one machine

N_FOLDS = 5
HORIZON = 5


def run_seed(seed):
    rows, stop_prob, steer = [], [], []
    for fold in range(N_FOLDS):
        train_loader, val_loader, test_loader, _ = get_fold(fold, horizon=HORIZON, verbose=False)
        model, steer_std = train_model(train_loader, val_loader, seed, HORIZON)
        p, s = predict(model, test_loader, steer_std)
        rows.append(test_loader.dataset.rows)
        stop_prob.append(p)
        steer.append(s)
        print(f"seed {seed} fold {fold} done", flush=True)
    save(f"chunk_seed{seed}", rows=np.concatenate(rows), stop_prob=np.concatenate(stop_prob),
         steer=np.concatenate(steer))


def baselines():
    """
    speed rule    : predict stop for every step if the last measured speed is below a threshold
                    (midpoint between the average speed when moving and when stopped, from the train frames)
    current turn  : predict that the vehicle keeps turning as it does right now: steering = c * gyro z at t,
                    with c fitted on the train frames (least squares through zero)
    Both are fitted on the training frames of each fold only.
    """
    rows, speed_stop, turn_steer = [], [], []
    for fold in range(N_FOLDS):
        train_loader, _, test_loader, _ = get_fold(fold, horizon=HORIZON, verbose=False)
        tr, te = train_loader.dataset, test_loader.dataset

        move, steer = tr.future()
        _, _, speed = tr.previous()
        thr = (speed[move[:, 0] == 1].mean() + speed[move[:, 0] == 0].mean()) / 2

        gyro, moving = tr.current_turn(), move[:, 0] == 1
        c = (gyro[moving] * steer[moving, 0]).sum() / (gyro[moving] ** 2).sum()

        ones = np.ones((len(te), HORIZON))
        _, _, te_speed = te.previous()
        rows.append(te.rows)
        speed_stop.append((te_speed < thr)[:, None] * ones)
        turn_steer.append(np.clip(c * te.current_turn(), -1, 1)[:, None] * ones)
        print(f"fold {fold}: speed threshold {thr:.3f} m/s, steering = {c:.3f} * gyro z")

    save("baselines", rows=np.concatenate(rows), speed_stop=np.concatenate(speed_stop),
         turn_steer=np.concatenate(turn_steer))


def save(name, **arrays):
    Path("results").mkdir(exist_ok=True)
    np.savez(f"results/cv_{name}.npz", **arrays)
    print("saved", name)


if __name__ == "__main__":
    baselines() if sys.argv[1] == "baselines" else run_seed(int(sys.argv[1]))
