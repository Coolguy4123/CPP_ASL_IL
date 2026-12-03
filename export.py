"""
Trains the final IMU + state model on the whole recording and exports it.

  python export.py
  -> models/policy.pt           checkpoint: weights + normalization stats + steering scale + stop thresholds
  -> models/policy_script.pt    TorchScript, takes RAW imu / state, no source code needed to load it

Load the checkpoint:
  ckpt = torch.load("models/policy.pt", weights_only=False)
  model = Model(ckpt["horizon"]); model.load_state_dict(ckpt["state_dict"])

Load the TorchScript (raw inputs in, real units out):
  net = torch.jit.load("models/policy_script.pt")
  stop_prob, steering = net(imu_raw, state_raw)       # (B, 10, 6), (B, 10, 2) -> (B, 5), (B, 5)
  move = (stop_prob < net.threshold).long()           # hard 0/1 per step, 1 = move
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.dataset import load_table, make_loaders, IMU_COLS, STATE_COLS
from src.model import Model
from train import train_model, predict

WINDOW, HORIZON = 10, 5
VAL_FRAC = 0.12
# stop thresholds from the cross-validation (5% false alarms on pooled out-of-fold predictions), one per step
THRESHOLD = [0.15, 0.19, 0.20, 0.25, 0.25]


class Deployed(nn.Module):
    """Raw sensor numbers in -> stop probability and steering (real units, in [-1, 1]) out."""

    def __init__(self, model, stats, steer_std, threshold):
        super().__init__()
        self.model = model.eval()
        t = lambda a: torch.tensor(a, dtype=torch.float32)
        self.register_buffer("imu_mean", t(stats["imu_mean"]))
        self.register_buffer("imu_std", t(stats["imu_std"]))
        self.register_buffer("state_mean", t(stats["state_mean"]))
        self.register_buffer("state_std", t(stats["state_std"]))
        self.register_buffer("threshold", t(threshold))
        self.steer_std = float(steer_std)

    def forward(self, imu, state):
        stop_logit, steer = self.model((imu - self.imu_mean) / self.imu_std,
                                       (state - self.state_mean) / self.state_std)
        return torch.sigmoid(stop_logit), (steer * self.steer_std).clamp(-1, 1)


if __name__ == "__main__":
    df = load_table()
    n = len(df)
    gap = WINDOW + HORIZON
    cut = int(n * (1 - VAL_FRAC))
    parts = {"train": df[: cut - gap], "val": df[cut:].reset_index(drop=True), "test": df[cut:].reset_index(drop=True)}
    train_loader, val_loader, _, stats = make_loaders(parts, WINDOW, HORIZON, 64, verbose=True)

    model, steer_std = train_model(train_loader, val_loader, seed=0, horizon=HORIZON)
    model.eval()

    Path("models").mkdir(exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "horizon": HORIZON, "window": WINDOW,
        "stats": stats, "steer_std": steer_std, "threshold": THRESHOLD,
        "imu_cols": IMU_COLS, "state_cols": STATE_COLS,
    }, "models/policy.pt")

    # TorchScript with normalization inside, and a check that it gives the same answer as the python model
    deployed = Deployed(model, stats, steer_std, THRESHOLD)
    imu = torch.tensor(df[IMU_COLS].to_numpy()[:WINDOW][None], dtype=torch.float32).repeat(4, 1, 1)
    state = torch.tensor(df[STATE_COLS].to_numpy()[:WINDOW][None], dtype=torch.float32).repeat(4, 1, 1)
    script = torch.jit.trace(deployed, (imu, state))
    script.save("models/policy_script.pt")

    loaded = torch.jit.load("models/policy_script.pt")
    imu2, state2 = imu + torch.randn_like(imu) * 0.1, state + torch.randn_like(state) * 0.1     # different input than traced
    with torch.no_grad():
        a, b = deployed(imu2, state2), loaded(imu2, state2)
    print("TorchScript matches python model:", all(torch.allclose(x, y, atol=1e-5) for x, y in zip(a, b)))
    print("saved models/policy.pt and models/policy_script.pt")
