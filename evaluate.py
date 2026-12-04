import argparse

import numpy as np
import torch

from src.dataset import get_dataloaders
from src.model import MultiTaskTCN


def mae(pred, y):
    return float(np.abs(pred - y).mean())


def rmse(pred, y):
    return float(np.sqrt(((pred - y) ** 2).mean()))


def f1(pred, y, cls):
    tp = ((pred == cls) & (y == cls)).sum()
    fp = ((pred == cls) & (y != cls)).sum()
    fn = ((pred != cls) & (y == cls)).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


@torch.no_grad()
def predict(model, loader):
    action, future = [], []
    for imu, ctrl, _, _ in loader:
        a, f = model(imu, ctrl)
        action.append(a)
        future.append(f)
    return torch.cat(action).numpy(), torch.cat(future).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/IL_ready.csv")
    p.add_argument("--ckpt", default="checkpoints/best.pt")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, weights_only=True)
    model = MultiTaskTCN(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {args.ckpt} (epoch {ckpt['epoch']}, val loss {ckpt['val_loss']:.4f})")

    # the splits and stats are recomputed from the train split, same as in training
    _, _, test_loader, stats = get_dataloaders(args.csv, window=ckpt["window"])
    saved = {k: np.asarray(v) for k, v in ckpt["stats"].items()}
    assert all(np.allclose(saved[k], np.asarray(v)) for k, v in stats.items()), \
        "normalization stats differ from the checkpoint, data changed since training"

    ds = test_loader.dataset
    action_out, future_out = predict(model, test_loader)
    y_action, y_future = ds.targets()

    # back to original units
    steer_pred = action_out[:, 1] * stats["steer_std"] + stats["steer_mean"]
    steer_true = y_action[:, 1] * stats["steer_std"] + stats["steer_mean"]
    future_pred = future_out * stats["future_std"] + stats["future_mean"]
    future_true = y_future * stats["future_std"] + stats["future_mean"]

    # move_stop
    ms_true = y_action[:, 0].astype(int)
    ms_pred = (action_out[:, 0] > 0).astype(int)
    print(f"\n=== TEST ({len(ds)} windows) ===")
    print("\nmove_stop")
    print(f"  accuracy  {(ms_pred == ms_true).mean():.4f}")
    print(f"  F1 stop   {f1(ms_pred, ms_true, 0):.4f}")
    print(f"  F1 move   {f1(ms_pred, ms_true, 1):.4f}")
    print("  confusion matrix (rows = true, cols = pred)")
    print("              stop   move")
    for cls, name in [(0, "stop"), (1, "move")]:
        row = [((ms_true == cls) & (ms_pred == c)).sum() for c in (0, 1)]
        print(f"    true {name} {row[0]:6d} {row[1]:6d}")

    # persistence baseline: last known steering, current speed, no heading change
    steer_prev, speed_now = ds.persistence()
    rows = [
        ("steering", steer_pred, steer_true, steer_prev),
        ("future_speed (m/s)", future_pred[:, 0], future_true[:, 0], speed_now),
        ("future_heading_change (rad)", future_pred[:, 1], future_true[:, 1],
         np.zeros_like(future_true[:, 1])),
    ]
    print("\nregression          model MAE   base MAE | model RMSE  base RMSE | beats baseline")
    all_beat = True
    for name, pred, y, base in rows:
        m_mae, b_mae, m_rmse, b_rmse = mae(pred, y), mae(base, y), rmse(pred, y), rmse(base, y)
        beat = m_mae < b_mae and m_rmse < b_rmse
        all_beat &= beat
        print(f"  {name}\n  {'':18s}{m_mae:9.4f}  {b_mae:9.4f} | {m_rmse:10.4f} {b_rmse:10.4f} | "
              f"{'yes' if beat else 'NO'}")

    h_pred, h_true = future_pred[:, 1], future_true[:, 1]
    print(f"\n  future_heading_change MAE in degrees: model {np.degrees(mae(h_pred, h_true)):.3f}, "
          f"baseline {np.degrees(mae(np.zeros_like(h_true), h_true)):.3f}")
    print("  (steering baseline = steering at t-1, which the model never sees as input)")
    print(f"\nmodel beats persistence on every regression output: {'YES' if all_beat else 'NO'}")


if __name__ == "__main__":
    main()
