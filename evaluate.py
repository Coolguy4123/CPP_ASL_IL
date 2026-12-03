"""
Compares models on the same splits, over several seeds.

  python evaluate.py          # part 1: persistence baseline, IMU only, IMU + controls
  python evaluate.py images   # part 2: adds RGB and thermal
"""
import sys

import numpy as np

from src.dataset import get_dataloaders
from src.metrics import score_predictions
from train import train, score_model

SEEDS = [0, 1, 2]
METRICS = ["stop_prauc", "stop_f1", "steer_mae", "steer_mae_turn"]

PART1 = {
    "IMU only": ("imu",),
    "IMU + controls": ("imu", "ctrl"),
}
PART2 = {
    "IMU only": ("imu",),
    "+ controls": ("imu", "ctrl"),
    "+ RGB": ("imu", "ctrl", "rgb"),
    "+ thermal": ("imu", "ctrl", "rgb", "thermal"),
}


def persistence_baseline(loader):
    """Predict the previous frame's value: stop = previous stop, steering = previous steering."""
    ds = loader.dataset
    y, prev = ds.targets(), ds.previous_targets()
    stop_score = 1 - prev[:, 0]
    return score_predictions(y[:, 0].astype(int), stop_score, y[:, 1], prev[:, 1])


def mean_std(runs, key):
    values = [r[key] for r in runs]
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def print_table(title, rows):
    print(f"\n{title}")
    print(f"{'model':<18}" + "".join(f"{m:>20}" for m in METRICS))
    for name, runs in rows.items():
        print(f"{name:<18}" + "".join(f"{mean_std(runs, m):>20}" for m in METRICS))


if __name__ == "__main__":
    configs = PART2 if "images" in sys.argv else PART1

    _, val_loader, test_loader, _ = get_dataloaders(verbose=False)
    baseline = {"val": persistence_baseline(val_loader), "test": persistence_baseline(test_loader)}

    results = {}      # name -> {"val": [per seed], "test": [per seed]}
    for name, branches in configs.items():
        results[name] = {"val": [], "test": []}
        for seed in SEEDS:
            print(f"training {name}, seed {seed} ...", flush=True)
            model, val_loader, test_loader = train(branches, seed=seed, verbose=False)
            results[name]["val"].append(score_model(model, val_loader))
            results[name]["test"].append(score_model(model, test_loader))

    for split in ["val", "test"]:
        rows = {"persistence": [baseline[split]]}
        rows.update({name: results[name][split] for name in configs})
        print_table(f"{split.upper()}  (mean ± std over {len(SEEDS)} seeds)", rows)
