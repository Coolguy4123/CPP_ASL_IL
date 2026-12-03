import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

IMU_COLS = [
    "linear_acceleration_x_filtered", "linear_acceleration_y_filtered", "linear_acceleration_z_filtered",
    "angular_velocity_x_filtered", "angular_velocity_y_filtered", "angular_velocity_z_filtered",
]
STATE_COLS = ["speed_mps", "yaw_rate_rps"]     # what the vehicle measures about itself


class ILDataset(Dataset):
    """
    One sample, at time t:

    input
      imu   : the IMU of frames t-window+1 .. t               -> (window, 6)
      state : measured speed and yaw rate of frames t-window .. t-1   -> (window, 2)
              (one frame older than the IMU on purpose, so the speed of "now" cannot give the answer away)
              The operator's commands are NOT an input: the robot will not have them.

    output (the same question for the next `horizon` frames, 0.2 s apart)
      move  : move_stop at t, t+1, ..., t+horizon-1   (1 = move, 0 = stop)  -> (horizon,)
      steer : steering  at t, t+1, ..., t+horizon-1                         -> (horizon,)
    """

    def __init__(self, df, window, horizon, stats):
        self.window = window
        self.horizon = horizon

        # normalize the inputs with the train statistics
        imu = (df[IMU_COLS].to_numpy() - stats["imu_mean"]) / stats["imu_std"]
        state = (df[STATE_COLS].to_numpy() - stats["state_mean"]) / stats["state_std"]
        self.imu = imu.astype(np.float32)
        self.state = state.astype(np.float32)
        self.move = df["move_stop"].to_numpy(dtype=np.float32)
        self.steer = df["steering"].to_numpy(dtype=np.float32)
        self.speed_raw = df["speed_mps"].to_numpy()

        # a sample needs frames t-window .. t+horizon-1, all in the same block (no time gap inside)
        block = df["block_id"].to_numpy()
        self.ends = [
            t for t in range(window, len(df) - horizon + 1)
            if block[t - window] == block[t + horizon - 1]
        ]

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        t = self.ends[i]
        future = slice(t, t + self.horizon)
        return {
            "imu": torch.from_numpy(self.imu[t - self.window + 1 : t + 1]),
            "state": torch.from_numpy(self.state[t - self.window : t]),
            "move": torch.from_numpy(self.move[future]),
            "steer": torch.from_numpy(self.steer[future]),
        }

    def future(self):
        """True move and steering of every sample, shape (N, horizon). For evaluation."""
        idx = np.array(self.ends)[:, None] + np.arange(self.horizon)
        return self.move[idx], self.steer[idx]

    def previous(self):
        """Move, steering and raw speed of the frame before t. For the baselines."""
        prev = np.array(self.ends) - 1
        return self.move[prev], self.steer[prev], self.speed_raw[prev]


def get_stats(train_df):
    """Mean/std from the train split only."""
    return {
        "imu_mean": train_df[IMU_COLS].mean().to_numpy(),
        "imu_std": train_df[IMU_COLS].std().to_numpy() + 1e-6,
        "state_mean": train_df[STATE_COLS].mean().to_numpy(),
        "state_std": train_df[STATE_COLS].std().to_numpy() + 1e-6,
    }


def get_dataloaders(csv_path="data/IL_ready.csv", window=10, horizon=5, batch_size=64,
                    train_frac=0.70, val_frac=0.15, verbose=True):
    """
    Splits the recording in time order (train | val | test), so no sample can touch two splits.
    Returns train/val/test loaders and the normalization stats.
    """
    df = pd.read_csv(csv_path).sort_values("time").reset_index(drop=True)

    n = len(df)
    a = int(n * train_frac)
    b = int(n * (train_frac + val_frac))
    parts = {"train": df[:a], "val": df[a:b].reset_index(drop=True), "test": df[b:].reset_index(drop=True)}

    stats = get_stats(parts["train"])
    sets = {name: ILDataset(part, window, horizon, stats) for name, part in parts.items()}

    if verbose:
        for name, ds in sets.items():
            move, _ = ds.future()
            print(f"{name}: {len(ds)} samples | stop share per step: {np.round(1 - move.mean(0), 3)}")

    train_loader = DataLoader(sets["train"], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(sets["val"], batch_size=batch_size)
    test_loader = DataLoader(sets["test"], batch_size=batch_size)
    return train_loader, val_loader, test_loader, stats


if __name__ == "__main__":
    train_loader, _, _, _ = get_dataloaders()
    batch = next(iter(train_loader))
    print({k: tuple(v.shape) for k, v in batch.items()})
